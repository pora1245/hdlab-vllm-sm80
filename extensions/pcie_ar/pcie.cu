// SPDX-License-Identifier: Apache-2.0
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <algorithm>
#include <climits>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <unordered_map>
#include <vector>
#include "layout.h"
#include "bfly_codec.h"

using BF = __nv_bfloat16;
using Gen = unsigned long long;
using namespace pcie;
constexpr int block_scale = 128;
constexpr int max_blocks = max_elements / block_scale;
constexpr int q8_blk = 32;
constexpr int q8_vec_blk = 64;
constexpr int q8_large_rows = 3072;
constexpr int q8_large_elems = q8_large_rows * hidden;
constexpr int q8_large_shard_elems = q8_large_elems / ranks;
constexpr int q8_large_shard_blocks = q8_large_shard_elems / q8_vec_blk;
constexpr int q8_large_shard_bytes = q8_large_shard_elems + q8_large_shard_blocks * 4;  // 4,177,920 B (256B aligned)
constexpr int q8_half_rows = q8_large_rows / 2;                                         // 1536
constexpr int q8_half_elems = q8_half_rows * hidden;                                    // 7,864,320
constexpr int q8_half_shard_elems = q8_half_elems / ranks;                              // 1,966,080
constexpr int q8_half_shard_bytes = q8_large_shard_bytes / 2;                           // 2,088,960 B (256B aligned)
static_assert(q8_half_shard_bytes % 256 == 0 && 24 * q8_half_shard_bytes == 12 * q8_large_shard_bytes,
              "2-bank 1536-row ping-pong must exactly partition Workspace::q8_large");
constexpr int q8_pp_shard_elems = max_elements / ranks;                                 // 327,680
constexpr int q8_pp_shard_blocks = q8_pp_shard_elems / q8_vec_blk;                      // 5,120
constexpr int q8_pp_shard_bytes = q8_pp_shard_elems + q8_pp_shard_blocks * 4;           // 348,160 B (256B aligned)
constexpr int max_q8_call_rows = 4096;
constexpr int max_q8_call_elems = max_q8_call_rows * hidden;
constexpr int q8_oneshot_max_rows = 64;
constexpr int q8_oneshot_max_elems = q8_oneshot_max_rows * hidden;

struct alignas(128) Flag {
    Gen value;
};
struct Workspace {
    alignas(128) Gen generation;
    Flag ready[flag_rows][ranks];
    union {
        struct {
            alignas(128) BF input[max_elements];
            BF received[ranks][max_elements];
            BF result[max_elements];
            float pair[max_elements];
            float other_pair[max_elements];
            unsigned char quantized[max_elements];
            float scales[max_blocks];
        };
        // Union with legacy buffers saves 27.5 MiB/GPU while enabling single-shot
        // 3072-row prefill (50.1 MiB) and 2-bank pingpong decode (8.4 MiB).
        alignas(128) unsigned char q8_large[12 * q8_large_shard_bytes];
    };
    alignas(128) Gen v2_generation;
    Flag v2_scattered[ranks];
    Flag v2_gathered[ranks];
    Flag v2_done[ranks];
    alignas(128) unsigned int v2_retired;
    alignas(128) unsigned int v2_reduced;
    alignas(128) Gen q8_gen;
    alignas(128) Gen q8_last_large_gen;
    alignas(128) Gen q8_last_bank_gen[2];
    Flag q8_scatter[2][ranks];
    Flag q8_gather[2][ranks];
    Flag q8_done[2][ranks];
    alignas(128) unsigned int q8_retired[2];
    alignas(128) Gen sf32_gen;
    Flag sf32_ready[ranks];
    Flag sf32_done[ranks];
    alignas(128) float small_f32[ranks][512];
    alignas(128) Gen sag_gen;
    Flag sag_ready[ranks];
    Flag sag_done[ranks];
    alignas(128) uint4 small_ag[ranks][8192];
    // 2-hop sentinel butterfly (butterfly.cuh), outside the union on purpose: nothing else ever
    // writes here. A mapped host page carries the four ranks' phase tickets.
    alignas(128) uint4 bfly_slot[2][2][bfly::max_vecs];  // [hop][call parity][packet], 320 KiB
    alignas(128) Gen bfly_epoch;  // even ticket of the current call
    unsigned bfly_active;
};
struct Peers {
    Workspace* ptr[ranks];
};
static_assert(sizeof(cudaIpcMemHandle_t) == 64);
static_assert(sizeof(Flag) == 128);

#define CHECK(call) do { cudaError_t status = (call); if (status != cudaSuccess) return status; } while (0)

__device__ void publish(Flag* flag, Gen generation) {
    asm volatile("st.release.sys.global.u64 [%0], %1;" :: "l"(&flag->value), "l"(generation) : "memory");
}

__device__ void await(Flag* flag, Gen generation) {
    unsigned long long started;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(started));
    for (;;) {
        Gen observed;
        asm volatile("ld.acquire.sys.global.u64 %0, [%1];" : "=l"(observed) : "l"(&flag->value) : "memory");
        if (observed >= generation) return;
        unsigned long long now;
        asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(now));
        if (now - started > 5000000000ULL) asm volatile("trap;");
        __nanosleep(128);
    }
}

__global__ void begin(Workspace* self) {
    Gen previous = self->generation;
    #pragma unroll
    for (int peer = 0; peer < ranks; ++peer) await(&self->ready[0][peer], previous);
    self->generation = previous + 1;
}

__global__ void signal(Peers peers, int rank, int slot, int mask) {
    int peer = threadIdx.x;
    if (mask & (1 << peer)) {
        publish(&peers.ptr[peer]->ready[slot][rank], peers.ptr[rank]->generation);
    }
}

__global__ void wait_for(Workspace* self, int slot, int mask) {
    int peer = threadIdx.x;
    if (mask & (1 << peer)) await(&self->ready[slot][peer], self->generation);
}

// Each writing thread fences its own remote writes before the following signal kernel.
__global__ void bulk_copy(const uint4* src, uint4* dst, int vectors,
                          bool remote_read, bool remote_write) {
    int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= vectors) return;
    for (int i = index; i < vectors; i += blockDim.x * gridDim.x) {
        uint4 value = remote_read ? __ldcg(src + i) : src[i];
        if (remote_write) __stwt(dst + i, value);
        else dst[i] = value;
    }
    if (remote_write) __threadfence_system();
}

__device__ float read_bf(const BF* ptr) {
    return __bfloat162float(__ldcg(ptr));
}

__global__ void make_pair(Workspace* self, const BF* src, int peer, int count) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) self->pair[i] = __bfloat162float(src[i]) + read_bf(&self->received[peer][i]);
}

__global__ void finish_pair(Workspace* self, BF* out, int count) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) out[i] = __float2bfloat16_rn(self->pair[i] + __ldcg(&self->other_pair[i]));
}

__global__ void reduce_shard(Workspace* self, const BF* src, int rank, int start, int end) {
    int i = start + blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= end) return;
    float value[ranks];
    #pragma unroll
    for (int peer = 0; peer < ranks; ++peer)
        value[peer] = peer == rank ? __bfloat162float(src[i]) : read_bf(&self->received[peer][i]);
    self->result[i] = __float2bfloat16_rn((value[0] + value[1]) + (value[2] + value[3]));
}

__global__ void reduce_shard_vec(Workspace* self, const BF* __restrict__ src,
                                 int rank, int start, int end) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int nvec = (end - start) >> 3;
    if (idx >= nvec) return;
    const int base = start + (idx << 3);
    uint4 u[ranks];
    #pragma unroll
    for (int peer = 0; peer < ranks; ++peer) {
        const uint4* ptr = reinterpret_cast<const uint4*>(
            peer == rank ? (src + base) : (&self->received[peer][base]));
        u[peer] = (peer == rank) ? *ptr : __ldcg(ptr);
    }
    uint4 out_u;
    BF* out_bf = reinterpret_cast<BF*>(&out_u);
    const BF* b0 = reinterpret_cast<const BF*>(&u[0]);
    const BF* b1 = reinterpret_cast<const BF*>(&u[1]);
    const BF* b2 = reinterpret_cast<const BF*>(&u[2]);
    const BF* b3 = reinterpret_cast<const BF*>(&u[3]);
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        float s = (__bfloat162float(b0[k]) + __bfloat162float(b1[k])) +
                  (__bfloat162float(b2[k]) + __bfloat162float(b3[k]));
        out_bf[k] = __float2bfloat16_rn(s);
    }
    *reinterpret_cast<uint4*>(&self->result[base]) = out_u;
}

__global__ void pack(Workspace* self, const BF* src) {
    __shared__ float maximum[block_scale];
    int lane = threadIdx.x;
    int i = blockIdx.x * block_scale + lane;
    float value = __bfloat162float(src[i]);
    maximum[lane] = fabsf(value);
    __syncthreads();
    for (int stride = block_scale / 2; stride; stride /= 2) {
        if (lane < stride) maximum[lane] = fmaxf(maximum[lane], maximum[lane + stride]);
        __syncthreads();
    }
    float scale = maximum[0] / 448.0f;
    if (scale == 0.f) scale = 1.f;
    if (lane == 0) self->scales[blockIdx.x] = scale;
    self->quantized[i] = __nv_cvt_float_to_fp8(value / scale, __NV_SATFINITE, __NV_E4M3);
}

__device__ float unpack(Workspace* peer, int i) {
    auto half_bits = __nv_cvt_fp8_to_halfraw(__ldcg(&peer->quantized[i]), __NV_E4M3);
    return __half2float(__half(half_bits)) * __ldcg(&peer->scales[i / block_scale]);
}

template<bool compressed>
__global__ void pull_reduce(Peers peers, BF* out, int offset, int count) {
    int i = offset + blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= offset + count) return;
    float value[ranks];
    #pragma unroll
    for (int peer = 0; peer < ranks; ++peer) {
        Workspace* pointer = peers.ptr[peer];
        value[peer] = compressed ? unpack(pointer, i) : read_bf(&pointer->input[i]);
    }
    out[i] = __float2bfloat16_rn((value[0] + value[1]) + (value[2] + value[3]));
}

static cudaError_t vector_copy(const void* src, void* dst, int bytes, cudaStream_t stream,
                               bool remote_read, bool remote_write) {
    const int vectors = bytes / 16;
    bulk_copy<<<std::min(96, (vectors + 127) / 128), 128, 0, stream>>>(
        static_cast<const uint4*>(src), static_cast<uint4*>(dst), vectors, remote_read, remote_write);
    return cudaGetLastError();
}

static cudaError_t ship(const void* src, int src_device, void* dst, int dst_device, int bytes,
                        cudaStream_t stream, bool ce, bool peer_api = false) {
    // Use mapped UVA pointers in the stream's CUDA context during graph capture.
    if (peer_api) return cudaMemcpyPeerAsync(dst, dst_device, src, src_device, bytes, stream);
    if (ce) return cudaMemcpyAsync(dst, src, bytes, cudaMemcpyDeviceToDevice, stream);
    return vector_copy(src, dst, bytes, stream, false, true);
}

static void q8_host_state_erase(void* ptr);
static cudaError_t bfly_host_state_erase(void* ptr);

extern "C" {
const char* pcie_error(int error) { return cudaGetErrorString(static_cast<cudaError_t>(error)); }
size_t pcie_workspace_bytes() { return sizeof(Workspace); }
int pcie_alloc(void** ptr, size_t bytes) {
    CHECK(cudaMalloc(ptr, bytes));
    cudaError_t status = cudaMemset(*ptr, 0, bytes);
    if (status == cudaSuccess) status = cudaDeviceSynchronize();
    if (status != cudaSuccess) {
        cudaFree(*ptr);
        *ptr = nullptr;
    }
    return status;
}
int pcie_free(void* ptr) {
    q8_host_state_erase(ptr);
    CHECK(bfly_host_state_erase(ptr));
    return cudaFree(ptr);
}
int pcie_export(void* ptr, cudaIpcMemHandle_t* handle) { return cudaIpcGetMemHandle(handle, ptr); }
int pcie_open(void** ptr, const cudaIpcMemHandle_t* handle) {
    return cudaIpcOpenMemHandle(ptr, *handle, cudaIpcMemLazyEnablePeerAccess);
}
int pcie_close(void* ptr) { return cudaIpcCloseMemHandle(ptr); }

// Transfer primitive used by the diagnostics. CE traffic must be confirmed in the GPU trace.
int pcie_copy(const void* src, int src_device, void* dst, int dst_device,
              int bytes, int mode, cudaStream_t stream) {
    if (bytes <= 0 || bytes % 16 || mode < 0 || mode > 2) return cudaErrorInvalidValue;
    if (mode == 2) return ship(src, src_device, dst, dst_device, bytes, stream, true);
    return vector_copy(src, dst, bytes, stream, mode == 1, mode == 0);
}
}

template<int bytes>
__global__ void granular(const uint4* src, uint4* dst, int units) {
    int thread = blockIdx.x * blockDim.x + threadIdx.x;
    constexpr int vectors = bytes / 16;
    constexpr int lanes = vectors < 32 ? vectors : 32;
    int lane = thread % lanes;
    // Each cooperating group writes a contiguous span. A stride separates neighboring
    // groups at sub-256 B sizes, so adjacent groups cannot fill the same 256 B region.
    constexpr int stride = vectors < 16 ? 16 : vectors;
    for (int item = thread / lanes; item < units; item += gridDim.x * blockDim.x / lanes) {
        for (int position = lane; position < vectors; position += lanes)
            __stwt(dst + item * stride + position, __ldcg(src + item * stride + position));
    }
    __threadfence_system();
}

extern "C" int pcie_granular(const void* src, void* dst, int count, int granularity, cudaStream_t stream) {
    auto input = static_cast<const uint4*>(src);
    auto output = static_cast<uint4*>(dst);
    switch (granularity) {
        case 16: granular<16><<<96, 128, 0, stream>>>(input, output, count); break;
        case 64: granular<64><<<96, 128, 0, stream>>>(input, output, count); break;
        case 256: granular<256><<<96, 128, 0, stream>>>(input, output, count); break;
        case 4096: granular<4096><<<96, 128, 0, stream>>>(input, output, count); break;
        default: return cudaErrorInvalidValue;
    }
    return cudaGetLastError();
}


// --- Block-32 8-bit compressed CE All-Reduce (impl=6: INT8, impl=7: FP8 E4M3) ---
constexpr int q8_max_shard_elems = max_elements / ranks;                  // 256 * 1280 = 327,680
constexpr int q8_max_shard_blocks = q8_max_shard_elems / q8_blk;          // 10,240
constexpr int q8_max_shard_bytes = q8_max_shard_elems + q8_max_shard_blocks * 4;  // 368,640 (256B aligned)
static_assert(q8_max_shard_bytes * 24 <= sizeof(BF) * ranks * max_elements,
              "2-bank ping-pong q8 scratch must fit inside Workspace::received");

__host__ __device__ inline unsigned char* q8_slot_ptr(Workspace* ws, int slot_idx) {
    return reinterpret_cast<unsigned char*>(ws->received) + static_cast<size_t>(slot_idx) * q8_max_shard_bytes;
}

__host__ __device__ inline unsigned char* q8_pingpong_ptr(Workspace* ws, int bank, int slot_idx) {
    return ws->q8_large + static_cast<size_t>(bank * 12 + slot_idx) * q8_pp_shard_bytes;
}

__host__ __device__ inline unsigned char* q8_large_slot_ptr(Workspace* ws, int slot_idx) {
    return ws->q8_large + static_cast<size_t>(slot_idx) * q8_large_shard_bytes;
}

// 2-bank 1536-row ping-pong inside Workspace::q8_large (0 extra VRAM):
//   bank < 0      -> full 3072-row single-shot (12 x 4,177,920 B)
//   bank in {0,1} -> half 1536-row ping-pong bank (12 x 2,088,960 B per bank)
__host__ __device__ inline unsigned char* q8_bank_slot_ptr(Workspace* ws, int bank, int slot_idx) {
    if (bank < 0) return ws->q8_large + static_cast<size_t>(slot_idx) * q8_large_shard_bytes;
    return ws->q8_large + static_cast<size_t>(bank * 12 + slot_idx) * q8_half_shard_bytes;
}

__device__ inline float warp_max_abs(float v) {
    float m = fabsf(v);
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, off));
    }
    return m;
}

__device__ inline float subwarp16_max_abs(float m) {
    #pragma unroll
    for (int off = 8; off > 0; off >>= 1) {
        m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, off));
    }
    return m;
}

template <bool use_fp8>
__device__ inline unsigned char q8_quantize(float val, float inv_scale) {
    if constexpr (use_fp8) {
        return __nv_cvt_float_to_fp8(val * inv_scale, __NV_SATFINITE, __NV_E4M3);
    } else {
        int q = __float2int_rn(val * inv_scale);
        q = max(-127, min(127, q));
        return static_cast<unsigned char>(static_cast<signed char>(q));
    }
}

template <bool use_fp8>
__device__ inline float q8_dequantize(unsigned char q, float scale) {
    if constexpr (use_fp8) {
        auto half_bits = __nv_cvt_fp8_to_halfraw(q, __NV_E4M3);
        return __half2float(__half(half_bits)) * scale;
    } else {
        return static_cast<float>(static_cast<signed char>(q)) * scale;
    }
}

// Generation step for both 2-bank (bank in {0, 1}, M <= 1536) and full single-shot
// (bank < 0, M > 1536) collectives inside Workspace::q8_large.
// Awaits ALL ranks (0..3, including self) so cross-stream unpack retirement is strictly ordered
// before any bank slot is overwritten, then publishes generation into q8_last_bank_gen[bank].
// Must run in exactly ONE thread per collective and complete before the first scatter CE copy.
__device__ inline void q8_begin_bank(Workspace* self, int rank, int bank) {
    (void)rank;
    const Gen gen = self->q8_gen + 1;
    if (bank < 0) {
        const Gen need0 = self->q8_last_bank_gen[0];
        const Gen need1 = self->q8_last_bank_gen[1];
        #pragma unroll
        for (int peer = 0; peer < ranks; ++peer) {
            if (need0 > 0) await(&self->q8_done[0][peer], need0);
            if (need1 > 0) await(&self->q8_done[1][peer], need1);
        }
        self->q8_last_large_gen = gen;
        self->q8_last_bank_gen[0] = gen;
        self->q8_last_bank_gen[1] = gen;
    } else {
        const Gen need_b = self->q8_last_bank_gen[bank];
        const Gen need = (self->q8_last_large_gen > need_b) ? self->q8_last_large_gen : need_b;
        if (need > 0) {
            #pragma unroll
            for (int peer = 0; peer < ranks; ++peer) {
                await(&self->q8_done[bank][peer], need);
            }
        }
        self->q8_last_bank_gen[bank] = gen;
    }
    self->q8_gen = gen;
}

// Standalone generation kernel (used when HDLAB_PCIE_Q8_BEGIN_FUSE=0).
__global__ void q8_begin_pingpong(Workspace* self, int rank, int bank) {
    q8_begin_bank(self, rank, bank);
}

__global__ void q8_sync_scatter(Peers peers, int rank, int bank) {
    const int peer = threadIdx.x;
    if (peer < ranks && peer != rank) {
        Workspace* self = peers.ptr[rank];
        const int b = (bank < 0) ? 0 : bank;
        const Gen gen = self->q8_last_bank_gen[b];
        publish(&peers.ptr[peer]->q8_scatter[b][rank], gen);
        await(&self->q8_scatter[b][peer], gen);
    }
}

__global__ void q8_sync_gather(Peers peers, int rank, int bank) {
    const int peer = threadIdx.x;
    if (peer < ranks && peer != rank) {
        Workspace* self = peers.ptr[rank];
        const int b = (bank < 0) ? 0 : bank;
        const Gen gen = self->q8_last_bank_gen[b];
        publish(&peers.ptr[peer]->q8_gather[b][rank], gen);
        await(&self->q8_gather[b][peer], gen);
    }
}

// Vectorized 16-thread sub-warp Block-64 packer:
// Each thread loads uint2 (4xBF16) and stores uint32_t (4xINT8/FP8).
// `fuse_begin`: block 0 / thread 0 runs q8_begin_bank() after its own stores so the peer
// wait overlaps the rest of the grid (no other block reads q8_gen / q8_last_bank_gen).
template <bool use_fp8>
__global__ void q8_pack_remote_shards(Workspace* self, const BF* __restrict__ input,
                                      int rank, int piece, int bank, bool fuse_begin) {
    const int nblocks = piece / q8_vec_blk;
    const int subwarp = (blockIdx.x * blockDim.x + threadIdx.x) >> 4;  // 16 threads per Block-64
    const int slane = threadIdx.x & 15;
    const int total_subwarps = (ranks - 1) * nblocks;
    if (subwarp >= total_subwarps) return;

    const int step = (subwarp / nblocks) + 1;
    const int blk = subwarp - (step - 1) * nblocks;
    const int peer = (rank + step) % ranks;

    const int local_vec = blk * 16 + slane;  // in units of 4 elements
    const uint2 raw = reinterpret_cast<const uint2*>(input + peer * piece)[local_vec];
    const __nv_bfloat162 b01 = *reinterpret_cast<const __nv_bfloat162*>(&raw.x);
    const __nv_bfloat162 b23 = *reinterpret_cast<const __nv_bfloat162*>(&raw.y);
    const float2 f01 = __bfloat1622float2(b01);
    const float2 f23 = __bfloat1622float2(b23);

    float mx = fmaxf(fmaxf(fabsf(f01.x), fabsf(f01.y)), fmaxf(fabsf(f23.x), fabsf(f23.y)));
    const float maxabs = subwarp16_max_abs(mx);
    constexpr float qmax = use_fp8 ? 448.0f : 127.0f;
    const float scale = (maxabs > 0.0f) ? (maxabs * (1.0f / qmax)) : 1.0f;
    const float inv_scale = (maxabs > 0.0f) ? (qmax / maxabs) : 0.0f;

    unsigned char* base = q8_bank_slot_ptr(self, bank, peer);
    const uint32_t q0 = q8_quantize<use_fp8>(f01.x, inv_scale);
    const uint32_t q1 = q8_quantize<use_fp8>(f01.y, inv_scale);
    const uint32_t q2 = q8_quantize<use_fp8>(f23.x, inv_scale);
    const uint32_t q3 = q8_quantize<use_fp8>(f23.y, inv_scale);
    reinterpret_cast<uint32_t*>(base)[local_vec] = q0 | (q1 << 8) | (q2 << 16) | (q3 << 24);
    if (slane == 0) {
        reinterpret_cast<float*>(base + piece)[blk] = scale;
    }
    if (fuse_begin && blockIdx.x == 0 && threadIdx.x == 0) q8_begin_bank(self, rank, bank);
}

// 2-round fused MoE epilogue: this rank's own shard enters the reduce as exact BF16 (it is
// never quantized before the reduce). It is parked in the two bank slots the 2-round
// protocol leaves untouched on this rank -- send slot `rank` and receive slot `4 + rank`
// (full: 816 >= 768 rows; half-bank: 408 >= 384 rows) -- zero extra VRAM.
constexpr int q8_own_slot_vecs = q8_large_shard_bytes / 8;  // uint2 (4 x BF16) per full slot
constexpr int q8_own_half_vecs = q8_half_shard_bytes / 8;   // uint2 (4 x BF16) per half slot
static_assert(q8_large_shard_bytes % 8 == 0 && 2 * q8_own_slot_vecs >= q8_large_shard_elems / 4,
              "own-shard BF16 scratch must fit in q8_large slots rank and 4 + rank");
static_assert(q8_half_shard_bytes % 8 == 0 && 2 * q8_own_half_vecs >= q8_half_shard_elems / 4,
              "own-shard BF16 scratch must fit in q8_large half-bank slots rank and 4 + rank");

__device__ inline uint2* q8_own_vec_ptr(Workspace* ws, int bank, int rank, int local_vec) {
    const int slot_vecs = (bank < 0) ? q8_own_slot_vecs : q8_own_half_vecs;
    return local_vec < slot_vecs
        ? reinterpret_cast<uint2*>(q8_bank_slot_ptr(ws, bank, rank)) + local_vec
        : reinterpret_cast<uint2*>(q8_bank_slot_ptr(ws, bank, 4 + rank)) + (local_vec - slot_vecs);
}

// `own_ws`: read the own shard from q8_own_vec_ptr() (written by q8_moe_sum_pack) instead of
// `input`; everything after the load is the identical reduce + repack.
template <bool use_fp8, bool own_ws = false>
__global__ void q8_reduce_and_pack(Workspace* self, const BF* __restrict__ input,
                                   BF* __restrict__ output, int rank, int piece, int bank) {
    const int nblocks = piece / q8_vec_blk;
    const int blk = (blockIdx.x * blockDim.x + threadIdx.x) >> 4;
    const int slane = threadIdx.x & 15;
    if (blk >= nblocks) return;

    const int local_vec = blk * 16 + slane;
    const int global_vec = (rank * piece >> 2) + local_vec;

    float v0[ranks], v1[ranks], v2[ranks], v3[ranks];
    #pragma unroll
    for (int p = 0; p < ranks; ++p) {
        if (p == rank) {
            uint2 raw;
            if constexpr (own_ws) raw = *q8_own_vec_ptr(self, bank, rank, local_vec);
            else raw = reinterpret_cast<const uint2*>(input)[global_vec];
            const float2 f01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.x));
            const float2 f23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.y));
            v0[p] = f01.x; v1[p] = f01.y; v2[p] = f23.x; v3[p] = f23.y;
        } else {
            const unsigned char* base = q8_bank_slot_ptr(self, bank, 4 + p);
            const float sc = reinterpret_cast<const float*>(base + piece)[blk];
            const uint32_t qp = reinterpret_cast<const uint32_t*>(base)[local_vec];
            v0[p] = q8_dequantize<use_fp8>(static_cast<unsigned char>(qp & 0xFFu), sc);
            v1[p] = q8_dequantize<use_fp8>(static_cast<unsigned char>((qp >> 8) & 0xFFu), sc);
            v2[p] = q8_dequantize<use_fp8>(static_cast<unsigned char>((qp >> 16) & 0xFFu), sc);
            v3[p] = q8_dequantize<use_fp8>(static_cast<unsigned char>((qp >> 24) & 0xFFu), sc);
        }
    }
    const float s0 = (v0[0] + v0[1]) + (v0[2] + v0[3]);
    const float s1 = (v1[0] + v1[1]) + (v1[2] + v1[3]);
    const float s2 = (v2[0] + v2[1]) + (v2[2] + v2[3]);
    const float s3 = (v3[0] + v3[1]) + (v3[2] + v3[3]);

    float mx = fmaxf(fmaxf(fabsf(s0), fabsf(s1)), fmaxf(fabsf(s2), fabsf(s3)));
    const float maxabs = subwarp16_max_abs(mx);
    constexpr float qmax = use_fp8 ? 448.0f : 127.0f;
    const float scale = (maxabs > 0.0f) ? (maxabs * (1.0f / qmax)) : 1.0f;
    const float inv_scale = (maxabs > 0.0f) ? (qmax / maxabs) : 0.0f;

    const unsigned char q0 = q8_quantize<use_fp8>(s0, inv_scale);
    const unsigned char q1 = q8_quantize<use_fp8>(s1, inv_scale);
    const unsigned char q2 = q8_quantize<use_fp8>(s2, inv_scale);
    const unsigned char q3 = q8_quantize<use_fp8>(s3, inv_scale);

    unsigned char* gbase = q8_bank_slot_ptr(self, bank, 8 + rank);
    reinterpret_cast<uint32_t*>(gbase)[local_vec] =
        static_cast<uint32_t>(q0) | (static_cast<uint32_t>(q1) << 8) |
        (static_cast<uint32_t>(q2) << 16) | (static_cast<uint32_t>(q3) << 24);
    if (slane == 0) {
        reinterpret_cast<float*>(gbase + piece)[blk] = scale;
    }
    // Bit-identical across all 4 ranks (prevents TP4 routing/argmax divergence).
    // When output == nullptr (fused unpack+mHC path), skip HBM BF16 write completely!
    if (output != nullptr) {
        const __nv_bfloat162 o01 = __floats2bfloat162_rn(
            q8_dequantize<use_fp8>(q0, scale), q8_dequantize<use_fp8>(q1, scale));
        const __nv_bfloat162 o23 = __floats2bfloat162_rn(
            q8_dequantize<use_fp8>(q2, scale), q8_dequantize<use_fp8>(q3, scale));
        uint2 out_u;
        out_u.x = *reinterpret_cast<const uint32_t*>(&o01);
        out_u.y = *reinterpret_cast<const uint32_t*>(&o23);
        reinterpret_cast<uint2*>(output)[global_vec] = out_u;
    }
}

template <bool use_fp8>
__global__ void q8_unpack_and_signal(Peers peers, BF* __restrict__ output,
                                     int rank, int piece, int bank) {
    Workspace* self = peers.ptr[rank];
    const int b = (bank < 0) ? 0 : bank;
    const Gen gen = self->q8_last_bank_gen[b];
    const int nblocks = piece / q8_vec_blk;
    const int subwarp = (blockIdx.x * blockDim.x + threadIdx.x) >> 4;
    const int slane = threadIdx.x & 15;
    const int total_subwarps = (ranks - 1) * nblocks;

    if (subwarp < total_subwarps) {
        const int step = (subwarp / nblocks) + 1;
        const int blk = subwarp - (step - 1) * nblocks;
        const int peer = (rank + step) % ranks;

        const unsigned char* gbase = q8_bank_slot_ptr(self, bank, 8 + peer);
        const float sc = reinterpret_cast<const float*>(gbase + piece)[blk];
        const int local_vec = blk * 16 + slane;
        const uint32_t qp = reinterpret_cast<const uint32_t*>(gbase)[local_vec];
        const __nv_bfloat162 o01 = __floats2bfloat162_rn(
            q8_dequantize<use_fp8>(static_cast<unsigned char>(qp & 0xFFu), sc),
            q8_dequantize<use_fp8>(static_cast<unsigned char>((qp >> 8) & 0xFFu), sc));
        const __nv_bfloat162 o23 = __floats2bfloat162_rn(
            q8_dequantize<use_fp8>(static_cast<unsigned char>((qp >> 16) & 0xFFu), sc),
            q8_dequantize<use_fp8>(static_cast<unsigned char>((qp >> 24) & 0xFFu), sc));
        uint2 out_u;
        out_u.x = *reinterpret_cast<const uint32_t*>(&o01);
        out_u.y = *reinterpret_cast<const uint32_t*>(&o23);
        reinterpret_cast<uint2*>(output + peer * piece)[local_vec] = out_u;
    }

    // Fused completion signal: last retiring block notifies ALL ranks (including self) that this bank is free.
    __syncthreads();
    if (threadIdx.x < ranks) {
        unsigned int last = 0;
        if (threadIdx.x == 0) {
            __threadfence();
            last = (atomicInc(&self->q8_retired[b], gridDim.x - 1) == (gridDim.x - 1)) ? 1u : 0u;
        }
        last = __shfl_sync((1u << ranks) - 1, last, 0, ranks);
        if (last) {
            if (bank >= 0) {
                publish(&peers.ptr[threadIdx.x]->q8_done[bank][rank], gen);
            } else {
                publish(&peers.ptr[threadIdx.x]->q8_done[0][rank], gen);
                publish(&peers.ptr[threadIdx.x]->q8_done[1][rank], gen);
            }
        }
    }
}

// 1-round One-Shot CE-DMA Block-64 INT8/FP8 kernels for small decode M <= 64:
// Packs local [M, 5120] into local-only slot `rank`, copies to 3 peers' slots `4+rank`
// via hardware CE DMA (1 PCIe round-trip instead of 2 -> 41.7-85.8 us, 0-bit cross-rank diff,
// and single quantization -> 22% better accuracy than 2-round INT8).
template <bool use_fp8>
__global__ void q8_oneshot_pack_local(Workspace* self, const BF* __restrict__ input,
                                      int rank, int count, int bank, bool fuse_begin) {
    const int nblocks = count / q8_vec_blk;
    const int blk = (blockIdx.x * blockDim.x + threadIdx.x) >> 4;
    const int slane = threadIdx.x & 15;
    if (blk >= nblocks) return;
    const int vec = blk * 16 + slane;
    const uint2 raw = reinterpret_cast<const uint2*>(input)[vec];
    const float2 f01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.x));
    const float2 f23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.y));
    float mx = fmaxf(fmaxf(fabsf(f01.x), fabsf(f01.y)), fmaxf(fabsf(f23.x), fabsf(f23.y)));
    const float maxabs = subwarp16_max_abs(mx);
    constexpr float qmax = use_fp8 ? 448.0f : 127.0f;
    const float scale = (maxabs > 0.0f) ? (maxabs * (1.0f / qmax)) : 1.0f;
    const float inv_scale = (maxabs > 0.0f) ? (qmax / maxabs) : 0.0f;
    const uint32_t q0 = q8_quantize<use_fp8>(f01.x, inv_scale);
    const uint32_t q1 = q8_quantize<use_fp8>(f01.y, inv_scale);
    const uint32_t q2 = q8_quantize<use_fp8>(f23.x, inv_scale);
    const uint32_t q3 = q8_quantize<use_fp8>(f23.y, inv_scale);
    unsigned char* base = q8_bank_slot_ptr(self, bank, rank);
    reinterpret_cast<uint32_t*>(base)[vec] = q0 | (q1 << 8) | (q2 << 16) | (q3 << 24);
    if (slane == 0) {
        reinterpret_cast<float*>(base + count)[blk] = scale;
    }
    if (fuse_begin && blockIdx.x == 0 && threadIdx.x == 0) q8_begin_bank(self, rank, bank);
}

template <bool use_fp8>
__global__ void q8_oneshot_reduce_and_signal(Peers peers, BF* __restrict__ output,
                                             int rank, int count, int bank) {
    Workspace* self = peers.ptr[rank];
    const int b = (bank < 0) ? 0 : bank;
    const Gen gen = self->q8_last_bank_gen[b];
    const int nblocks = count / q8_vec_blk;
    const int blk = (blockIdx.x * blockDim.x + threadIdx.x) >> 4;
    const int slane = threadIdx.x & 15;
    if (blk < nblocks) {
        const int vec = blk * 16 + slane;
        float v0[ranks], v1[ranks], v2[ranks], v3[ranks];
        #pragma unroll
        for (int p = 0; p < ranks; ++p) {
            const unsigned char* base = q8_bank_slot_ptr(self, bank, (p == rank) ? rank : (4 + p));
            const float sc = reinterpret_cast<const float*>(base + count)[blk];
            const uint32_t qp = reinterpret_cast<const uint32_t*>(base)[vec];
            v0[p] = q8_dequantize<use_fp8>(static_cast<unsigned char>(qp & 0xFFu), sc);
            v1[p] = q8_dequantize<use_fp8>(static_cast<unsigned char>((qp >> 8) & 0xFFu), sc);
            v2[p] = q8_dequantize<use_fp8>(static_cast<unsigned char>((qp >> 16) & 0xFFu), sc);
            v3[p] = q8_dequantize<use_fp8>(static_cast<unsigned char>((qp >> 24) & 0xFFu), sc);
        }
        const float s0 = (v0[0] + v0[1]) + (v0[2] + v0[3]);
        const float s1 = (v1[0] + v1[1]) + (v1[2] + v1[3]);
        const float s2 = (v2[0] + v2[1]) + (v2[2] + v2[3]);
        const float s3 = (v3[0] + v3[1]) + (v3[2] + v3[3]);
        const __nv_bfloat162 o01 = __floats2bfloat162_rn(s0, s1);
        const __nv_bfloat162 o23 = __floats2bfloat162_rn(s2, s3);
        uint2 out_u;
        out_u.x = *reinterpret_cast<const uint32_t*>(&o01);
        out_u.y = *reinterpret_cast<const uint32_t*>(&o23);
        reinterpret_cast<uint2*>(output)[vec] = out_u;
    }
    __syncthreads();
    if (threadIdx.x < ranks) {
        unsigned int last = 0;
        if (threadIdx.x == 0) {
            __threadfence();
            last = (atomicInc(&self->q8_retired[b], gridDim.x - 1) == (gridDim.x - 1)) ? 1u : 0u;
        }
        last = __shfl_sync((1u << ranks) - 1, last, 0, ranks);
        if (last) {
            if (bank >= 0) {
                publish(&peers.ptr[threadIdx.x]->q8_done[bank][rank], gen);
            } else {
                publish(&peers.ptr[threadIdx.x]->q8_done[0][rank], gen);
                publish(&peers.ptr[threadIdx.x]->q8_done[1][rank], gen);
            }
        }
    }
}

// --- Front-end epilogue fusion: moe_sum (+ shared_out) + Block-64 q8 pack in ONE kernel ---
// Replaces   W2 -> ic3[M, topk, H] -> moe_sum -> BF16[M, H] (+ shared_out) -> q8 pack -> workspace
// with       W2 -> ic3[M, topk, H] ------------- q8_moe_sum_pack -------------------> workspace
// The [M, H] sum lives in registers only: no BF16 [M, H] HBM write + read and no separate
// moe_sum / add / q8_begin launches. Values are rounded to BF16 at exactly the points where the
// unfused path stores BF16 (after the top-k sum, after the shared add), so the quantized
// payload -- and therefore the AllReduce result on all four ranks -- is bit-identical to
// moe_sum -> (+ shared_out) -> q8_pack_remote_shards / q8_oneshot_pack_local.
enum MoeFlag : int {
    moe_ids_i64 = 1,   // topk_ids is int64 (default int32)
    moe_map_i64 = 2,   // expert_map is int64 (default int32)
    moe_acc_bf16 = 4,  // round the running sum to BF16 after every add (BF16 `x += v` kernels);
                       // default: FP32 accumulation in ascending k, one final rounding (torch.sum)
};
constexpr int q8_moe_max_topk = 32;
constexpr int q8_row_ctas = hidden / (q8_vec_blk * 16);  // 5 CTAs of 256 threads per token row
static_assert(hidden % (q8_vec_blk * 16) == 0, "a 256-thread CTA must stay inside one token row");

struct MoeSrc {
    const BF* ic3;           // [M, topk, hidden] per-(token, slot) expert outputs
    const BF* shared;        // [M, hidden] shared-expert output added after the sum, or nullptr
    const void* topk_ids;    // [M, topk] global expert ids (expert-parallel only)
    const void* expert_map;  // [num_experts] local index, < 0 = not on this rank; nullptr = sum all
    int num_experts;
    int topk;
    int flags;
};

// Grid: M * q8_row_ctas blocks of 256 threads, i.e. one 16-lane sub-warp per Block-64 of the
// virtual [M, hidden] sum in row-major order. `oneshot` (M <= 64) writes the whole tensor into
// local slot `rank`; otherwise (2-round) the three remote shards go to local slots `peer` and
// this rank's own shard is parked as exact BF16 for q8_reduce_and_pack<.., own_ws = true>.
// Expert-parallel: ic3 rows of experts hosted on other ranks are never written by the W2 GEMM,
// so only slots with expert_map[topk_ids[m, k]] >= 0 are accumulated (one mask per CTA).
template <bool use_fp8, bool oneshot>
__global__ void q8_moe_sum_pack(Workspace* self, MoeSrc src, int rank, int count, int bank, bool fuse_begin) {
    __shared__ unsigned s_keep;
    constexpr int row_vecs = hidden / 4;
    const int row = blockIdx.x / q8_row_ctas;

    unsigned keep = src.topk >= 32 ? 0xffffffffu : ((1u << src.topk) - 1u);
    if (src.expert_map != nullptr) {
        if (threadIdx.x < 32) {
            unsigned bit = 0u;
            if (static_cast<int>(threadIdx.x) < src.topk) {
                const size_t at = static_cast<size_t>(row) * src.topk + threadIdx.x;
                const long long expert = (src.flags & moe_ids_i64)
                    ? static_cast<const long long*>(src.topk_ids)[at]
                    : static_cast<long long>(static_cast<const int*>(src.topk_ids)[at]);
                if (expert >= 0 && expert < src.num_experts) {
                    const long long local = (src.flags & moe_map_i64)
                        ? static_cast<const long long*>(src.expert_map)[expert]
                        : static_cast<long long>(static_cast<const int*>(src.expert_map)[expert]);
                    if (local >= 0) bit = 1u << threadIdx.x;
                }
            }
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) bit |= __shfl_xor_sync(0xffffffffu, bit, off);
            if (threadIdx.x == 0) s_keep = bit;
        }
        __syncthreads();
        keep = s_keep;
    }

    const int sub = (blockIdx.x * blockDim.x + threadIdx.x) >> 4;  // Block-64 of [M, hidden]
    const int slane = threadIdx.x & 15;
    const int vec = sub * 16 + slane;                              // 4-element vector of [M, hidden]
    const uint2* cell = reinterpret_cast<const uint2*>(src.ic3)
        + static_cast<size_t>(row) * src.topk * row_vecs + (vec - row * row_vecs);
    const bool acc_bf16 = (src.flags & moe_acc_bf16) != 0;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    for (int k = 0; k < src.topk; ++k) {
        if ((keep >> k) & 1u) {
            const uint2 raw = cell[static_cast<size_t>(k) * row_vecs];
            const float2 f01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.x));
            const float2 f23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.y));
            a0 += f01.x; a1 += f01.y; a2 += f23.x; a3 += f23.y;
            if (acc_bf16) {
                const float2 r01 = __bfloat1622float2(__floats2bfloat162_rn(a0, a1));
                const float2 r23 = __bfloat1622float2(__floats2bfloat162_rn(a2, a3));
                a0 = r01.x; a1 = r01.y; a2 = r23.x; a3 = r23.y;
            }
        }
    }
    // BF16 rounding point #1: what moe_sum would have stored.
    __nv_bfloat162 s01 = __floats2bfloat162_rn(a0, a1);
    __nv_bfloat162 s23 = __floats2bfloat162_rn(a2, a3);
    if (src.shared != nullptr) {
        // BF16 rounding point #2: what `moe_out + shared_out` would have stored.
        const uint2 raw = reinterpret_cast<const uint2*>(src.shared)[vec];
        const float2 h01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.x));
        const float2 h23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.y));
        const float2 m01 = __bfloat1622float2(s01);
        const float2 m23 = __bfloat1622float2(s23);
        s01 = __floats2bfloat162_rn(m01.x + h01.x, m01.y + h01.y);
        s23 = __floats2bfloat162_rn(m23.x + h23.x, m23.y + h23.y);
    }

    // From here on: the exact Block-64 quantizer of q8_pack_remote_shards / q8_oneshot_pack_local.
    const float2 f01 = __bfloat1622float2(s01);
    const float2 f23 = __bfloat1622float2(s23);
    float mx = fmaxf(fmaxf(fabsf(f01.x), fabsf(f01.y)), fmaxf(fabsf(f23.x), fabsf(f23.y)));
    const float maxabs = subwarp16_max_abs(mx);
    constexpr float qmax = use_fp8 ? 448.0f : 127.0f;
    const float scale = (maxabs > 0.0f) ? (maxabs * (1.0f / qmax)) : 1.0f;
    const float inv_scale = (maxabs > 0.0f) ? (qmax / maxabs) : 0.0f;
    const uint32_t q0 = q8_quantize<use_fp8>(f01.x, inv_scale);
    const uint32_t q1 = q8_quantize<use_fp8>(f01.y, inv_scale);
    const uint32_t q2 = q8_quantize<use_fp8>(f23.x, inv_scale);
    const uint32_t q3 = q8_quantize<use_fp8>(f23.y, inv_scale);
    const uint32_t packed = q0 | (q1 << 8) | (q2 << 16) | (q3 << 24);

    if constexpr (oneshot) {
        unsigned char* base = q8_bank_slot_ptr(self, bank, rank);
        reinterpret_cast<uint32_t*>(base)[vec] = packed;
        if (slane == 0) {
            reinterpret_cast<float*>(base + count)[sub] = scale;
        }
    } else {
        const int piece = count / ranks;
        const int nblocks = piece / q8_vec_blk;
        const int peer = sub / nblocks;  // shard owner of this Block-64
        const int blk = sub - peer * nblocks;
        const int local_vec = blk * 16 + slane;
        if (peer == rank) {
            uint2 own;
            own.x = *reinterpret_cast<const uint32_t*>(&s01);
            own.y = *reinterpret_cast<const uint32_t*>(&s23);
            *q8_own_vec_ptr(self, bank, rank, local_vec) = own;
        } else {
            unsigned char* base = q8_bank_slot_ptr(self, bank, peer);
            reinterpret_cast<uint32_t*>(base)[local_vec] = packed;
            if (slane == 0) {
                reinterpret_cast<float*>(base + piece)[blk] = scale;
            }
        }
    }
    if (fuse_begin && blockIdx.x == 0 && threadIdx.x == 0) q8_begin_bank(self, rank, bank);
}

// Process-wide A/B switches, read once from the environment of this rank's process:
//   HDLAB_PCIE_Q8_BEGIN_FUSE=0 -> launch the standalone q8_begin_pingpong kernel again
//   HDLAB_PCIE_CE_FANOUT=1     -> fork every CE phase onto the caller's three `par_streams`
//   HDLAB_PCIE_Q8_PINGPONG=0   -> disable 2-bank M<=1536 ping-pong (revert to single-bank)
static bool q8_env_equals(const char* name, const char* expected) {
    const char* value = std::getenv(name);
    return value != nullptr && std::strcmp(value, expected) == 0;
}

static bool q8_fuse_begin() {
    static const bool enabled = !q8_env_equals("HDLAB_PCIE_Q8_BEGIN_FUSE", "0");
    return enabled;
}

static bool q8_ce_fanout() {
    static const bool enabled = q8_env_equals("HDLAB_PCIE_CE_FANOUT", "1");
    return enabled;
}

static bool q8_pingpong_enabled() {
    static const bool enabled = !q8_env_equals("HDLAB_PCIE_Q8_PINGPONG", "0");
    return enabled;
}

struct Q8HostBankState {
    int next_bank = 0;
    int pending_banks[2] = {-1, -1};
    int pending_head = 0;
    int pending_count = 0;
};

static std::mutex& q8_host_state_mutex() {
    static std::mutex mu;
    return mu;
}

static std::unordered_map<Workspace*, Q8HostBankState>& q8_host_states() {
    static std::unordered_map<Workspace*, Q8HostBankState> states;
    return states;
}

static int q8_select_bank(Workspace* self, int count, bool gather_only) {
    std::lock_guard<std::mutex> lock(q8_host_state_mutex());
    auto& st = q8_host_states()[self];
    int bank = -1;
    if (q8_pingpong_enabled() && count <= q8_half_elems) {
        bank = st.next_bank;
        st.next_bank ^= 1;
    }
    if (gather_only) {
        if (st.pending_count < 2) {
            st.pending_banks[(st.pending_head + st.pending_count) & 1] = bank;
            st.pending_count++;
        } else {
            st.pending_banks[st.pending_head] = bank;
        }
    }
    return bank;
}

static int q8_consume_unpack_bank(Workspace* self) {
    std::lock_guard<std::mutex> lock(q8_host_state_mutex());
    auto& st = q8_host_states()[self];
    if (st.pending_count <= 0) return -1;
    int bank = st.pending_banks[st.pending_head];
    st.pending_banks[st.pending_head] = -1;
    st.pending_head ^= 1;
    st.pending_count--;
    return bank;
}

static void q8_host_state_erase(void* ptr) {
    if (ptr == nullptr) return;
    std::lock_guard<std::mutex> lock(q8_host_state_mutex());
    q8_host_states().erase(static_cast<Workspace*>(ptr));
}

// No-op unless the fused generation step is disabled; then it keeps the legacy
// pack -> begin -> scatter kernel order on `stream`.
static cudaError_t q8_begin_standalone(Workspace* self, int rank, int bank, cudaStream_t stream) {
    if (q8_fuse_begin()) return cudaSuccess;
    q8_begin_pingpong<<<1, 1, 0, stream>>>(self, rank, bank);
    return cudaGetLastError();
}

// One CE phase: this rank's compressed payload -> slot `dst_slot` of the three peers
// (contention-free Latin-square steps). `q8_src_per_peer` ships local slot `peer` (2-round
// scatter); any other `src_slot` ships that one local slot to everybody.
constexpr int q8_src_per_peer = -1;

static cudaError_t q8_ce_phase(Peers peers, const int* devices, int rank, int bank, int src_slot,
                               int dst_slot, int bytes, cudaStream_t root,
                               cudaStream_t const* par_streams, cudaEvent_t const* par_events) {
    Workspace* self = peers.ptr[rank];
    auto copy = [&](int step, cudaStream_t stream) -> cudaError_t {
        const int peer = (rank + step) % ranks;
        return ship(q8_bank_slot_ptr(self, bank, src_slot == q8_src_per_peer ? peer : src_slot),
                    devices[rank], q8_bank_slot_ptr(peers.ptr[peer], bank, dst_slot), devices[peer],
                    bytes, stream, true, false);
    };
    if (par_streams == nullptr || par_events == nullptr || !q8_ce_fanout()) {
        for (int step = 1; step < ranks; ++step) CHECK(copy(step, root));
        return cudaSuccess;
    }
    CHECK(cudaEventRecord(par_events[0], root));
    for (int step = 1; step < ranks; ++step) {
        cudaStream_t stream = par_streams[step - 1];
        CHECK(cudaStreamWaitEvent(stream, par_events[0], 0));
        CHECK(copy(step, stream));
        CHECK(cudaEventRecord(par_events[step], stream));
    }
    for (int step = 1; step < ranks; ++step) CHECK(cudaStreamWaitEvent(root, par_events[step], 0));
    return cudaSuccess;
}

template <bool use_fp8>
static int pcie_reduce_ce_q8_impl(Peers peers, Workspace* self, const int* devices,
                                  int rank, int count, const BF* input, BF* output,
                                  cudaStream_t root,
                                  cudaStream_t const* par_streams,
                                  cudaEvent_t const* par_events) {
    const bool fuse_begin = q8_fuse_begin();
    const int bank = q8_select_bank(self, count, false);

    // 1-round One-Shot CE-DMA fastpath for small decode batches (M <= 64):
    if (count <= q8_oneshot_max_elems && (count & (q8_vec_blk - 1)) == 0) {
        const int nblocks = count / q8_vec_blk;
        const int payload_bytes = count + nblocks * 4;
        const int grid = (nblocks * 16 + 255) / 256;
        q8_oneshot_pack_local<use_fp8><<<grid, 256, 0, root>>>(self, input, rank, count, bank, fuse_begin);
        CHECK(cudaGetLastError());
        CHECK(q8_begin_standalone(self, rank, bank, root));
        CHECK(q8_ce_phase(peers, devices, rank, bank, rank, 4 + rank, payload_bytes, root,
                          par_streams, par_events));
        q8_sync_scatter<<<1, ranks, 0, root>>>(peers, rank, bank);
        q8_oneshot_reduce_and_signal<use_fp8><<<grid, 256, 0, root>>>(peers, output, rank, count, bank);
        return cudaGetLastError();
    }

    const int piece = count / ranks;  // exact multiple of 1280 (divisible by 64)
    const int nblocks = piece / q8_vec_blk;
    const int shard_bytes = piece + nblocks * 4;
    const int pack_threads = (ranks - 1) * nblocks * 16;
    const int pack_blocks = (pack_threads + 255) / 256;
    const int red_blocks = (nblocks * 16 + 255) / 256;

    q8_pack_remote_shards<use_fp8><<<pack_blocks, 256, 0, root>>>(self, input, rank, piece, bank, fuse_begin);
    CHECK(cudaGetLastError());
    CHECK(q8_begin_standalone(self, rank, bank, root));

    CHECK(q8_ce_phase(peers, devices, rank, bank, q8_src_per_peer, 4 + rank, shard_bytes, root,
                      par_streams, par_events));
    q8_sync_scatter<<<1, ranks, 0, root>>>(peers, rank, bank);

    q8_reduce_and_pack<use_fp8><<<red_blocks, 256, 0, root>>>(self, input, output, rank, piece, bank);
    CHECK(cudaGetLastError());

    CHECK(q8_ce_phase(peers, devices, rank, bank, 8 + rank, 8 + rank, shard_bytes, root,
                      par_streams, par_events));
    q8_sync_gather<<<1, ranks, 0, root>>>(peers, rank, bank);

    q8_unpack_and_signal<use_fp8><<<pack_blocks, 256, 0, root>>>(peers, output, rank, piece, bank);
    return cudaGetLastError();
}

template <bool use_fp8>
static int pcie_reduce_ce_q8(Peers peers, Workspace* self, const int* devices,
                             int rank, int count, const BF* input, BF* output,
                             cudaStream_t root) {
    return pcie_reduce_ce_q8_impl<use_fp8>(peers, self, devices, rank, count, input, output, root, nullptr, nullptr);
}


// --- Dual-PEX (PXB) 2-stage hierarchical CE INT8 All-Reduce (impl=8) ---
// Pairs: intra-PEX near = rank ^ 1 (0<->1, 2<->3), cross-PEX far = rank ^ 2 (0<->2, 1<->3).
// Stage 1: Intra-PEX BF16 reduce-scatter (zero root-complex traffic).
// Stage 2: Cross-PEX INT8 half-tensor exchange (4x less cross-RC traffic than BF16) + deterministic bit-exact sum.
// Stage 3: Intra-PEX BF16 all-gather (zero root-complex traffic).
static_assert(q8_max_shard_bytes * 12 <= sizeof(BF) * ranks * max_elements,
              "hier q8 slots 8..11 must fit in Workspace::received");
static_assert(q8_max_shard_bytes * 8 >= sizeof(BF) * (max_elements / 2),
              "hier q8 slots 8..11 must not overlap received[0] half buffer");

__global__ void q8_hier_local_reduce_pack(Workspace* self, const BF* __restrict__ input,
                                          int own_half, int half) {
    const int nblocks = half / q8_blk;
    const int blk = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int lane = threadIdx.x & 31;
    if (blk >= nblocks) return;

    const int local_idx = blk * q8_blk + lane;
    const float a = __bfloat162float(input[own_half * half + local_idx]);
    const float b = __bfloat162float(self->received[0][local_idx]);
    const float sum = a + b;

    const float maxabs = warp_max_abs(sum);
    constexpr float qmax = 127.0f;
    const float scale = (maxabs > 0.0f) ? (maxabs * (1.0f / qmax)) : 1.0f;
    const float inv_scale = (maxabs > 0.0f) ? (qmax / maxabs) : 0.0f;

    unsigned char* q_send = q8_slot_ptr(self, 8);  // slots 8..9
    q_send[local_idx] = q8_quantize<false>(sum, inv_scale);
    if (lane == 0) {
        reinterpret_cast<float*>(q_send + half)[blk] = scale;
    }
}

__global__ void q8_hier_cross_reduce(Workspace* self, BF* __restrict__ output,
                                     int rank, int far, int own_half, int half) {
    const int nblocks = half / q8_blk;
    const int blk = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int lane = threadIdx.x & 31;
    if (blk >= nblocks) return;

    const int local_idx = blk * q8_blk + lane;
    const unsigned char* q_own = q8_slot_ptr(self, 8);   // slots 8..9
    const unsigned char* q_far = q8_slot_ptr(self, 10);  // slots 10..11

    float sc_own = 0.0f, sc_far = 0.0f;
    if (lane == 0) {
        sc_own = reinterpret_cast<const float*>(q_own + half)[blk];
        sc_far = reinterpret_cast<const float*>(q_far + half)[blk];
    }
    sc_own = __shfl_sync(0xffffffffu, sc_own, 0);
    sc_far = __shfl_sync(0xffffffffu, sc_far, 0);

    // Explicit IEEE-754 __fmul_rn / __fadd_rn prevents NVCC FMA contraction asymmetry
    // between (rank < far) and (rank > far), guaranteeing 0-bit divergence across all 4 ranks.
    const float v_own = __fmul_rn(static_cast<float>(static_cast<signed char>(q_own[local_idx])), sc_own);
    const float v_far = __fmul_rn(static_cast<float>(static_cast<signed char>(q_far[local_idx])), sc_far);
    const float sum = __fadd_rn(v_own, v_far);
    const BF bf = __float2bfloat16_rn(sum);
    output[own_half * half + local_idx] = bf;
    self->result[local_idx] = bf;
}

static int pcie_reduce_ce_q8_hier(Peers peers, Workspace* self, const int* devices,
                                  int rank, int count, const BF* input, BF* output,
                                  cudaStream_t root) {
    constexpr int all = (1 << ranks) - 1;
    const int me = devices[rank];
    const int near = rank ^ 1;
    const int far = rank ^ 2;
    const int own_half = rank & 1;
    const int near_half = near & 1;
    const int half = count / 2;
    const int nblocks = half / q8_blk;
    const int half_q8_bytes = half + nblocks * 4;
    const int grid_blocks = (nblocks * 32 + 255) / 256;

    // Stage 1: Intra-PEX BF16 reduce-scatter
    CHECK(ship(input + near_half * half, me, peers.ptr[near]->received[0], devices[near],
               half * static_cast<int>(sizeof(BF)), root, true, false));
    signal<<<1, ranks, 0, root>>>(peers, rank, 1, 1 << near);
    wait_for<<<1, ranks, 0, root>>>(self, 1, 1 << near);
    q8_hier_local_reduce_pack<<<grid_blocks, 256, 0, root>>>(self, input, own_half, half);
    CHECK(cudaGetLastError());

    // Stage 2: Cross-PEX INT8 half-tensor exchange + deterministic sum
    CHECK(ship(q8_slot_ptr(self, 8), me, q8_slot_ptr(peers.ptr[far], 10), devices[far],
               half_q8_bytes, root, true, false));
    signal<<<1, ranks, 0, root>>>(peers, rank, 2, 1 << far);
    wait_for<<<1, ranks, 0, root>>>(self, 2, 1 << far);
    q8_hier_cross_reduce<<<grid_blocks, 256, 0, root>>>(self, output, rank, far, own_half, half);
    CHECK(cudaGetLastError());

    // Stage 3: Intra-PEX BF16 all-gather (use upper half of received[0] to avoid Stage 1 WAR race)
    constexpr int stage3_off = max_elements / 2;
    CHECK(ship(self->result, me, peers.ptr[near]->received[0] + stage3_off, devices[near],
               half * static_cast<int>(sizeof(BF)), root, true, false));
    signal<<<1, ranks, 0, root>>>(peers, rank, 3, 1 << near);
    wait_for<<<1, ranks, 0, root>>>(self, 3, 1 << near);
    CHECK(cudaMemcpyAsync(output + near_half * half, self->received[0] + stage3_off,
                          half * static_cast<size_t>(sizeof(BF)), cudaMemcpyDeviceToDevice, root));
    signal<<<1, ranks, 0, root>>>(peers, rank, 0, all);
    return cudaGetLastError();
}

extern "C" int pcie_reduce(void* const* pointers, const int* devices, int rank, int impl, int count,
                            const BF* input, BF* output, cudaStream_t root, cudaStream_t aux,
                            cudaEvent_t fork, cudaEvent_t join) {
    const int max_allowed = (impl == 6 || impl == 7) ? max_q8_call_elems : max_elements;
    if (rank < 0 || rank >= ranks || impl < 0 || impl > 8 || count <= 0 || count > max_allowed ||
        count % hidden || reinterpret_cast<uintptr_t>(input) % 16 ||
        reinterpret_cast<uintptr_t>(output) % 16) return cudaErrorInvalidValue;
    Peers peers{};
    for (int p = 0; p < ranks; ++p) peers.ptr[p] = static_cast<Workspace*>(pointers[p]);
    Workspace* self = peers.ptr[rank];
    const int me = devices[rank];
    constexpr int all = (1 << ranks) - 1;
    const int others = all ^ (1 << rank);
    const int grid = (count + 255) / 256;

    if (impl == 6 || impl == 7) {
        // Support up to max_q8_call_rows (4096) in 1-3 large shots of up to 1536 rows each
        for (int off = 0; off < count; off += q8_large_elems) {
            const int chunk = std::min(q8_large_elems, count - off);
            int rc = (impl == 6)
                ? pcie_reduce_ce_q8<false>(peers, self, devices, rank, chunk, input + off, output + off, root)
                : pcie_reduce_ce_q8<true>(peers, self, devices, rank, chunk, input + off, output + off, root);
            if (rc != cudaSuccess) return rc;
        }
        return cudaSuccess;
    }

    begin<<<1, 1, 0, root>>>(self);
    CHECK(cudaGetLastError());

    if (impl == 8) {
        return pcie_reduce_ce_q8_hier(peers, self, devices, rank, count, input, output, root);
    } else if (impl == 0) {
        const int near = rank ^ 1;
        const int far = rank ^ 2;
        CHECK(ship(input, me, peers.ptr[near]->received[rank], devices[near], count * 2, root, false));
        signal<<<1, ranks, 0, root>>>(peers, rank, 1, 1 << near);
        wait_for<<<1, ranks, 0, root>>>(self, 1, 1 << near);
        make_pair<<<grid, 256, 0, root>>>(self, input, near, count);
        CHECK(cudaGetLastError());
        CHECK(ship(self->pair, me, peers.ptr[far]->other_pair, devices[far], count * 4, root, false));
        signal<<<1, ranks, 0, root>>>(peers, rank, 2, 1 << far);
        wait_for<<<1, ranks, 0, root>>>(self, 2, 1 << far);
        finish_pair<<<grid, 256, 0, root>>>(self, output, count);
    } else if (impl == 3 || impl == 4) {
        if (impl == 4) pack<<<count / block_scale, block_scale, 0, root>>>(self, input);
        else CHECK(vector_copy(input, self->input, count * 2, root, false, false));
        signal<<<1, ranks, 0, root>>>(peers, rank, 1, others);
        wait_for<<<1, ranks, 0, root>>>(self, 1, others);
        if (impl == 4) pull_reduce<true><<<grid, 256, 0, root>>>(peers, output, 0, count);
        else pull_reduce<false><<<grid, 256, 0, root>>>(peers, output, 0, count);
    } else {
        const bool ce = impl == 2 || impl == 5;
        const bool peer_api = impl == 5;
        const int piece = piece_elements(count, ce);
        const int num_waves = wave_count(count, piece);
        if (num_waves > 1) {
            CHECK(cudaEventRecord(fork, root));
            CHECK(cudaStreamWaitEvent(aux, fork, 0));
        }
        for (int wave = 0; wave < num_waves; ++wave) {
            cudaStream_t stream = wave % 2 ? aux : root;
            const int base = shard_start(wave, 0, piece);
            const int scatter = rs_slot(wave);
            const int gather = ag_slot(wave);
            int active = 0;
            for (int step = 0; step < ranks; ++step) {
                const int peer = (rank + step) % ranks;
                const int start = base + peer * piece;
                const int length = std::min(piece, count - start);
                if (length <= 0) continue;
                active |= 1 << peer;
                if (peer != rank)
                    CHECK(ship(input + start, me, peers.ptr[peer]->received[rank] + start,
                               devices[peer], length * 2, stream, ce, peer_api));
            }
            signal<<<1, ranks, 0, stream>>>(peers, rank, scatter, active & others);
            const int own = base + rank * piece;
            const int length = std::min(piece, count - own);
            if (length > 0) {
                wait_for<<<1, ranks, 0, stream>>>(self, scatter, others);
                if (((own | length) & 7) == 0) {
                    const int nvec = length >> 3;
                    reduce_shard_vec<<<(nvec + 255) / 256, 256, 0, stream>>>(self, input, rank, own, own + length);
                } else {
                    reduce_shard<<<(length + 255) / 256, 256, 0, stream>>>(self, input, rank, own, own + length);
                }
                for (int step = 1; step < ranks; ++step) {
                    const int peer = (rank + step) % ranks;
                    CHECK(ship(self->result + own, me, peers.ptr[peer]->result + own,
                               devices[peer], length * 2, stream, ce, peer_api));
                }
                signal<<<1, ranks, 0, stream>>>(peers, rank, gather, others);
            }
            wait_for<<<1, ranks, 0, stream>>>(self, gather, active & others);
            const int output_bytes = std::min(count - base, ranks * piece) * 2;
            if (ce) {
                CHECK(cudaMemcpyAsync(output + base, self->result + base, output_bytes,
                                      cudaMemcpyDeviceToDevice, stream));
            } else {
                CHECK(vector_copy(self->result + base, output + base, output_bytes, stream, true, false));
            }
        }
        if (num_waves > 1) {
            CHECK(cudaEventRecord(join, aux));
            CHECK(cudaStreamWaitEvent(root, join, 0));
        }
    }
    CHECK(cudaGetLastError());
    signal<<<1, ranks, 0, root>>>(peers, rank, 0, all);
    return cudaGetLastError();
}

extern "C" int pcie_reduce_q8(void* const* pointers, const int* devices, int rank, int use_fp8,
                              int count, const BF* input, BF* output, cudaStream_t root,
                              cudaStream_t const* par_streams, cudaEvent_t const* par_events) {
    if (rank < 0 || rank >= ranks || (use_fp8 != 0 && use_fp8 != 1) ||
        count <= 0 || count > max_q8_call_elems || count % hidden ||
        reinterpret_cast<uintptr_t>(input) % 16 || reinterpret_cast<uintptr_t>(output) % 16 ||
        (par_streams == nullptr) != (par_events == nullptr)) {
        return cudaErrorInvalidValue;
    }
    Peers peers{};
    for (int p = 0; p < ranks; ++p) peers.ptr[p] = static_cast<Workspace*>(pointers[p]);
    Workspace* self = peers.ptr[rank];
    for (int off = 0; off < count; off += q8_large_elems) {
        const int chunk = std::min(q8_large_elems, count - off);
        int rc = use_fp8
            ? pcie_reduce_ce_q8_impl<true>(peers, self, devices, rank, chunk, input + off, output + off,
                                           root, par_streams, par_events)
            : pcie_reduce_ce_q8_impl<false>(peers, self, devices, rank, chunk, input + off, output + off,
                                            root, par_streams, par_events);
        if (rc != cudaSuccess) return rc;
    }
    return cudaSuccess;
}

// Split-stream async CE-INT8/FP8 AllReduce for Compute<->CE-DMA overlap:
// Runs q8_pack_remote_shards (+ fused generation step) on `comp_stream` (18 us) BEFORE
// signaling `pack_done` to high-priority `comm_stream`, so hardware Copy Engine
// Scatter DMAs launch at t=0 without waiting behind persistent compute kernels.
template <bool use_fp8>
static int pcie_reduce_ce_q8_split_impl(Peers peers, Workspace* self, const int* devices,
                                        int rank, int count, const BF* input, BF* output,
                                        cudaStream_t comp_stream, cudaStream_t comm_stream,
                                        cudaEvent_t pack_done,
                                        cudaStream_t const* par_streams,
                                        cudaEvent_t const* par_events) {
    const int bank = q8_select_bank(self, count, false);
    const int piece = count / ranks;
    const int nblocks = piece / q8_vec_blk;
    const int shard_bytes = piece + nblocks * 4;
    const int pack_blocks = (3 * nblocks * 16 + 255) / 256;
    const int red_blocks = (nblocks * 16 + 255) / 256;

    // 1. Pack + pingpong wait on compute stream so Scatter CE DMAs start immediately at t=0
    q8_pack_remote_shards<use_fp8><<<pack_blocks, 256, 0, comp_stream>>>(self, input, rank, piece, bank,
                                                                         q8_fuse_begin());
    CHECK(cudaGetLastError());
    CHECK(q8_begin_standalone(self, rank, bank, comp_stream));
    CHECK(cudaEventRecord(pack_done, comp_stream));
    CHECK(cudaStreamWaitEvent(comm_stream, pack_done, 0));

    // 2. Scatter via hardware Copy Engine on comm_stream (0 SMs)
    CHECK(q8_ce_phase(peers, devices, rank, bank, q8_src_per_peer, 4 + rank, shard_bytes, comm_stream,
                      par_streams, par_events));
    q8_sync_scatter<<<1, ranks, 0, comm_stream>>>(peers, rank, bank);

    // 3. Reduce + pack gather shard on high-priority comm_stream
    q8_reduce_and_pack<use_fp8><<<red_blocks, 256, 0, comm_stream>>>(self, input, output, rank, piece, bank);
    CHECK(cudaGetLastError());

    // 4. Gather via hardware Copy Engine on comm_stream (0 SMs)
    CHECK(q8_ce_phase(peers, devices, rank, bank, 8 + rank, 8 + rank, shard_bytes, comm_stream,
                      par_streams, par_events));
    q8_sync_gather<<<1, ranks, 0, comm_stream>>>(peers, rank, bank);

    // 5. Unpack 3 remote shards + signal done
    q8_unpack_and_signal<use_fp8><<<pack_blocks, 256, 0, comm_stream>>>(peers, output, rank, piece, bank);
    return cudaGetLastError();
}

// Fused q8_unpack + signal(q8_done) + mHC post-residual update + pre-mix collapse + RMSNorm!
// Eliminates 77 q8_unpack_and_signal kernel launches AND 77x [M, 5120] BF16 HBM round-trips
// per forward step across BOTH decode CUDA Graphs (M=48..192) and eager prefill (M=1536..3072).
// Requires M % 4 == 0 and H == 5120 (each peer shard holds M/4 contiguous tokens).
template <bool use_fp8>
__global__ void q8_unpack_mhc_post_collapse_rmsnorm_kernel(
    Peers peers,
    int rank,
    int piece,
    int bank,
    const __nv_bfloat16* __restrict__ res_ptr,        // [M, 4, H]
    const float* __restrict__ post_ptr,               // [M, 4]
    const float* __restrict__ comb_ptr,               // [M, 4, 4]
    const float* __restrict__ pre_ptr,                // [M, 4]
    const __nv_bfloat16* __restrict__ norm_w_ptr,     // [H]
    __nv_bfloat16* __restrict__ res_out_ptr,          // [M, 4, H]
    __nv_bfloat16* __restrict__ layer_in_ptr,         // [M, H]
    float* __restrict__ inv_rms_ptr,                  // [M]
    int M,
    float rms_eps,
    float norm_eps) {
    extern __shared__ __nv_bfloat16 s_col[];
    __shared__ float s_warp_a[8];
    __shared__ float s_warp_b[8];

    const int t = blockIdx.x;
    if (t >= M) return;

    Workspace* self = peers.ptr[rank];
    const int b = (bank < 0) ? 0 : bank;
    const Gen gen = self->q8_last_bank_gen[b];
    const int rows_per_rank = M >> 2;
    const int peer = t / rows_per_rank;
    const int local_t = t - peer * rows_per_rank;
    const unsigned char* gbase = q8_bank_slot_ptr(self, bank, 8 + peer);
    const float* gscales = reinterpret_cast<const float*>(gbase + piece);

    const float* pm = post_ptr + (size_t)t * 4;
    const float p0 = pm[0], p1 = pm[1], p2 = pm[2], p3 = pm[3];
    const float* cm = comb_ptr + (size_t)t * 16;
    const float c00 = cm[0],  c01 = cm[1],  c02 = cm[2],  c03 = cm[3];
    const float c10 = cm[4],  c11 = cm[5],  c12 = cm[6],  c13 = cm[7];
    const float c20 = cm[8],  c21 = cm[9],  c22 = cm[10], c23 = cm[11];
    const float c30 = cm[12], c31 = cm[13], c32 = cm[14], c33 = cm[15];
    const float* qm = pre_ptr + (size_t)t * 4;
    const float q0 = qm[0], q1 = qm[1], q2 = qm[2], q3 = qm[3];

    constexpr int H = hidden;        // 5120
    constexpr int vec_n = H >> 3;    // 640 uint4 (8 bf16 each)
    const size_t r_base = (size_t)t * 4 * vec_n;
    const uint4* r0_in = reinterpret_cast<const uint4*>(res_ptr) + r_base;
    const uint4* r1_in = r0_in + vec_n;
    const uint4* r2_in = r1_in + vec_n;
    const uint4* r3_in = r2_in + vec_n;

    uint4* r0_out = reinterpret_cast<uint4*>(res_out_ptr) + r_base;
    uint4* r1_out = r0_out + vec_n;
    uint4* r2_out = r1_out + vec_n;
    uint4* r3_out = r2_out + vec_n;

    uint4* s_col_v = reinterpret_cast<uint4*>(s_col);
    uint4* li_out = reinterpret_cast<uint4*>(layer_in_ptr) + (size_t)t * vec_n;

    const int tok_elem_base = local_t * H;
    float res_sq = 0.0f;
    float col_sq = 0.0f;

    for (int vi = threadIdx.x; vi < vec_n; vi += 256) {
        const int elem_off = tok_elem_base + (vi << 3);
        const int blk = elem_off >> 6;  // block-64 scale (5120 % 64 == 0, 8 elems inside 1 block)
        const float sc = gscales[blk];
        const uint2 qp = *reinterpret_cast<const uint2*>(gbase + elem_off);

        // Exact BF16 rounding point matching standalone q8_unpack_and_signal (0-bit diff!)
        __nv_bfloat162 bx[4];
        bx[0] = __floats2bfloat162_rn(
            q8_dequantize<use_fp8>(static_cast<unsigned char>(qp.x & 0xFFu), sc),
            q8_dequantize<use_fp8>(static_cast<unsigned char>((qp.x >> 8) & 0xFFu), sc));
        bx[1] = __floats2bfloat162_rn(
            q8_dequantize<use_fp8>(static_cast<unsigned char>((qp.x >> 16) & 0xFFu), sc),
            q8_dequantize<use_fp8>(static_cast<unsigned char>((qp.x >> 24) & 0xFFu), sc));
        bx[2] = __floats2bfloat162_rn(
            q8_dequantize<use_fp8>(static_cast<unsigned char>(qp.y & 0xFFu), sc),
            q8_dequantize<use_fp8>(static_cast<unsigned char>((qp.y >> 8) & 0xFFu), sc));
        bx[3] = __floats2bfloat162_rn(
            q8_dequantize<use_fp8>(static_cast<unsigned char>((qp.y >> 16) & 0xFFu), sc),
            q8_dequantize<use_fp8>(static_cast<unsigned char>((qp.y >> 24) & 0xFFu), sc));

        uint4 v0 = r0_in[vi];
        uint4 v1 = r1_in[vi];
        uint4 v2 = r2_in[vi];
        uint4 v3 = r3_in[vi];
        const __nv_bfloat162* b0 = reinterpret_cast<const __nv_bfloat162*>(&v0);
        const __nv_bfloat162* b1 = reinterpret_cast<const __nv_bfloat162*>(&v1);
        const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&v2);
        const __nv_bfloat162* b3 = reinterpret_cast<const __nv_bfloat162*>(&v3);

        uint4 o0, o1, o2, o3, oc;
        __nv_bfloat162* bo0 = reinterpret_cast<__nv_bfloat162*>(&o0);
        __nv_bfloat162* bo1 = reinterpret_cast<__nv_bfloat162*>(&o1);
        __nv_bfloat162* bo2 = reinterpret_cast<__nv_bfloat162*>(&o2);
        __nv_bfloat162* bo3 = reinterpret_cast<__nv_bfloat162*>(&o3);
        __nv_bfloat162* boc = reinterpret_cast<__nv_bfloat162*>(&oc);

        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            float2 f0 = __bfloat1622float2(b0[k]);
            float2 f1 = __bfloat1622float2(b1[k]);
            float2 f2 = __bfloat1622float2(b2[k]);
            float2 f3 = __bfloat1622float2(b3[k]);
            float2 fx = __bfloat1622float2(bx[k]);

            __nv_bfloat162 t0 = __float22bfloat162_rn(make_float2(
                c00 * f0.x + c10 * f1.x + c20 * f2.x + c30 * f3.x + p0 * fx.x,
                c00 * f0.y + c10 * f1.y + c20 * f2.y + c30 * f3.y + p0 * fx.y));
            __nv_bfloat162 t1 = __float22bfloat162_rn(make_float2(
                c01 * f0.x + c11 * f1.x + c21 * f2.x + c31 * f3.x + p1 * fx.x,
                c01 * f0.y + c11 * f1.y + c21 * f2.y + c31 * f3.y + p1 * fx.y));
            __nv_bfloat162 t2 = __float22bfloat162_rn(make_float2(
                c02 * f0.x + c12 * f1.x + c22 * f2.x + c32 * f3.x + p2 * fx.x,
                c02 * f0.y + c12 * f1.y + c22 * f2.y + c32 * f3.y + p2 * fx.y));
            __nv_bfloat162 t3 = __float22bfloat162_rn(make_float2(
                c03 * f0.x + c13 * f1.x + c23 * f2.x + c33 * f3.x + p3 * fx.x,
                c03 * f0.y + c13 * f1.y + c23 * f2.y + c33 * f3.y + p3 * fx.y));
            bo0[k] = t0; bo1[k] = t1; bo2[k] = t2; bo3[k] = t3;

            float2 g0 = __bfloat1622float2(t0);
            float2 g1 = __bfloat1622float2(t1);
            float2 g2 = __bfloat1622float2(t2);
            float2 g3 = __bfloat1622float2(t3);
            res_sq += g0.x * g0.x + g0.y * g0.y + g1.x * g1.x + g1.y * g1.y
                    + g2.x * g2.x + g2.y * g2.y + g3.x * g3.x + g3.y * g3.y;

            __nv_bfloat162 col_bf16 = __float22bfloat162_rn(make_float2(
                q0 * g0.x + q1 * g1.x + q2 * g2.x + q3 * g3.x,
                q0 * g0.y + q1 * g1.y + q2 * g2.y + q3 * g3.y));
            boc[k] = col_bf16;
            float2 fc = __bfloat1622float2(col_bf16);
            col_sq += fc.x * fc.x + fc.y * fc.y;
        }

        r0_out[vi] = o0;
        r1_out[vi] = o1;
        r2_out[vi] = o2;
        r3_out[vi] = o3;
        s_col_v[vi] = oc;
    }

    // Block reductions (256 threads = 8 warps)
    const int lane = threadIdx.x & 31;
    const int wid = threadIdx.x >> 5;
    auto block_sum = [&](float v, float* sw) {
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffffu, v, off);
        if (lane == 0) sw[wid] = v;
        __syncthreads();
        float s = (threadIdx.x < 8) ? sw[threadIdx.x] : 0.0f;
        if (wid == 0) {
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) s += __shfl_xor_sync(0xffffffffu, s, off);
            if (lane == 0) sw[0] = s;
        }
        __syncthreads();
        return sw[0];
    };

    const float total_res_sq = block_sum(res_sq, s_warp_a);
    if (threadIdx.x == 0) {
        inv_rms_ptr[t] = rsqrtf(total_res_sq / (float)(4 * H) + rms_eps);
    }
    const float total_col_sq = block_sum(col_sq, s_warp_b);
    const float inv_col = rsqrtf(total_col_sq / (float)H + norm_eps);

    const uint4* nw_v = reinterpret_cast<const uint4*>(norm_w_ptr);
    for (int vi = threadIdx.x; vi < vec_n; vi += 256) {
        uint4 vc = s_col_v[vi];
        uint4 vw = nw_v[vi];
        const __nv_bfloat162* bc = reinterpret_cast<const __nv_bfloat162*>(&vc);
        const __nv_bfloat162* bw = reinterpret_cast<const __nv_bfloat162*>(&vw);
        uint4 vo;
        __nv_bfloat162* bvo = reinterpret_cast<__nv_bfloat162*>(&vo);
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            float2 fc = __bfloat1622float2(bc[k]);
            float2 fw = __bfloat1622float2(bw[k]);
            bvo[k] = __float22bfloat162_rn(make_float2(
                fc.x * inv_col * fw.x,
                fc.y * inv_col * fw.y));
        }
        li_out[vi] = vo;
    }

    // Fused completion signal: all gbase reads in this CTA completed before block_sum;
    // last retiring CTA signals ALL ranks (including self) that this bank is free for next AR.
    __syncthreads();
    if (threadIdx.x < ranks) {
        unsigned int last = 0;
        if (threadIdx.x == 0) {
            __threadfence();
            last = (atomicInc(&self->q8_retired[b], gridDim.x - 1) == (gridDim.x - 1)) ? 1u : 0u;
        }
        last = __shfl_sync((1u << ranks) - 1, last, 0, ranks);
        if (last) {
            if (bank >= 0) {
                publish(&peers.ptr[threadIdx.x]->q8_done[bank][rank], gen);
            } else {
                publish(&peers.ptr[threadIdx.x]->q8_done[0][rank], gen);
                publish(&peers.ptr[threadIdx.x]->q8_done[1][rank], gen);
            }
        }
    }
}

// Fused 1-round One-Shot INT8/FP8 reduce + signal(q8_done) + mHC post-collapse + RMSNorm
// for small decode batches (M <= 64): combines 1R-CE (-1.2 ms/step) with fused mHC (-0.5 ms/step).
template <bool use_fp8>
__global__ void q8_oneshot_reduce_mhc_post_collapse_rmsnorm_kernel(
    Peers peers,
    int rank,
    int count,
    int bank,
    const __nv_bfloat16* __restrict__ res_ptr,
    const float* __restrict__ post_ptr,
    const float* __restrict__ comb_ptr,
    const float* __restrict__ pre_ptr,
    const __nv_bfloat16* __restrict__ norm_w_ptr,
    __nv_bfloat16* __restrict__ res_out_ptr,
    __nv_bfloat16* __restrict__ layer_in_ptr,
    float* __restrict__ inv_rms_ptr,
    int M,
    float rms_eps,
    float norm_eps) {
    extern __shared__ __nv_bfloat16 s_col[];
    __shared__ float s_warp_a[8];
    __shared__ float s_warp_b[8];

    const int t = blockIdx.x;
    if (t >= M) return;

    Workspace* self = peers.ptr[rank];
    const int b = (bank < 0) ? 0 : bank;
    const Gen gen = self->q8_last_bank_gen[b];

    const float* pm = post_ptr + (size_t)t * 4;
    const float p0 = pm[0], p1 = pm[1], p2 = pm[2], p3 = pm[3];
    const float* cm = comb_ptr + (size_t)t * 16;
    const float c00 = cm[0],  c01 = cm[1],  c02 = cm[2],  c03 = cm[3];
    const float c10 = cm[4],  c11 = cm[5],  c12 = cm[6],  c13 = cm[7];
    const float c20 = cm[8],  c21 = cm[9],  c22 = cm[10], c23 = cm[11];
    const float c30 = cm[12], c31 = cm[13], c32 = cm[14], c33 = cm[15];
    const float* qm = pre_ptr + (size_t)t * 4;
    const float q0 = qm[0], q1 = qm[1], q2 = qm[2], q3 = qm[3];

    constexpr int H = hidden;
    constexpr int vec_n = H >> 3;  // 640 uint4 (8 bf16 each)
    const size_t r_base = (size_t)t * 4 * vec_n;
    const uint4* r0_in = reinterpret_cast<const uint4*>(res_ptr) + r_base;
    const uint4* r1_in = r0_in + vec_n;
    const uint4* r2_in = r1_in + vec_n;
    const uint4* r3_in = r2_in + vec_n;

    uint4* r0_out = reinterpret_cast<uint4*>(res_out_ptr) + r_base;
    uint4* r1_out = r0_out + vec_n;
    uint4* r2_out = r1_out + vec_n;
    uint4* r3_out = r2_out + vec_n;

    uint4* s_col_v = reinterpret_cast<uint4*>(s_col);
    uint4* li_out = reinterpret_cast<uint4*>(layer_in_ptr) + (size_t)t * vec_n;

    const unsigned char* base0 = q8_bank_slot_ptr(self, bank, (rank == 0) ? 0 : 4);
    const unsigned char* base1 = q8_bank_slot_ptr(self, bank, (rank == 1) ? 1 : 5);
    const unsigned char* base2 = q8_bank_slot_ptr(self, bank, (rank == 2) ? 2 : 6);
    const unsigned char* base3 = q8_bank_slot_ptr(self, bank, (rank == 3) ? 3 : 7);
    const float* sc0p = reinterpret_cast<const float*>(base0 + count);
    const float* sc1p = reinterpret_cast<const float*>(base1 + count);
    const float* sc2p = reinterpret_cast<const float*>(base2 + count);
    const float* sc3p = reinterpret_cast<const float*>(base3 + count);

    const int tok_elem_base = t * H;
    float res_sq = 0.0f;
    float col_sq = 0.0f;

    for (int vi = threadIdx.x; vi < vec_n; vi += 256) {
        const int elem_off = tok_elem_base + (vi << 3);
        const int blk = elem_off >> 6;
        const float sc0 = sc0p[blk], sc1 = sc1p[blk], sc2 = sc2p[blk], sc3 = sc3p[blk];
        const uint2 qp0 = *reinterpret_cast<const uint2*>(base0 + elem_off);
        const uint2 qp1 = *reinterpret_cast<const uint2*>(base1 + elem_off);
        const uint2 qp2 = *reinterpret_cast<const uint2*>(base2 + elem_off);
        const uint2 qp3 = *reinterpret_cast<const uint2*>(base3 + elem_off);

        auto red_pair = [&](uint32_t w0, uint32_t w1, uint32_t w2, uint32_t w3, int sh) {
            float a0 = q8_dequantize<use_fp8>(static_cast<unsigned char>((w0 >> sh) & 0xFFu), sc0);
            float a1 = q8_dequantize<use_fp8>(static_cast<unsigned char>((w1 >> sh) & 0xFFu), sc1);
            float a2 = q8_dequantize<use_fp8>(static_cast<unsigned char>((w2 >> sh) & 0xFFu), sc2);
            float a3 = q8_dequantize<use_fp8>(static_cast<unsigned char>((w3 >> sh) & 0xFFu), sc3);
            float b0 = q8_dequantize<use_fp8>(static_cast<unsigned char>((w0 >> (sh + 8)) & 0xFFu), sc0);
            float b1 = q8_dequantize<use_fp8>(static_cast<unsigned char>((w1 >> (sh + 8)) & 0xFFu), sc1);
            float b2 = q8_dequantize<use_fp8>(static_cast<unsigned char>((w2 >> (sh + 8)) & 0xFFu), sc2);
            float b3 = q8_dequantize<use_fp8>(static_cast<unsigned char>((w3 >> (sh + 8)) & 0xFFu), sc3);
            return __floats2bfloat162_rn((a0 + a1) + (a2 + a3), (b0 + b1) + (b2 + b3));
        };

        __nv_bfloat162 bx[4];
        bx[0] = red_pair(qp0.x, qp1.x, qp2.x, qp3.x, 0);
        bx[1] = red_pair(qp0.x, qp1.x, qp2.x, qp3.x, 16);
        bx[2] = red_pair(qp0.y, qp1.y, qp2.y, qp3.y, 0);
        bx[3] = red_pair(qp0.y, qp1.y, qp2.y, qp3.y, 16);

        uint4 v0 = r0_in[vi];
        uint4 v1 = r1_in[vi];
        uint4 v2 = r2_in[vi];
        uint4 v3 = r3_in[vi];
        const __nv_bfloat162* b0 = reinterpret_cast<const __nv_bfloat162*>(&v0);
        const __nv_bfloat162* b1 = reinterpret_cast<const __nv_bfloat162*>(&v1);
        const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&v2);
        const __nv_bfloat162* b3 = reinterpret_cast<const __nv_bfloat162*>(&v3);

        uint4 o0, o1, o2, o3, oc;
        __nv_bfloat162* bo0 = reinterpret_cast<__nv_bfloat162*>(&o0);
        __nv_bfloat162* bo1 = reinterpret_cast<__nv_bfloat162*>(&o1);
        __nv_bfloat162* bo2 = reinterpret_cast<__nv_bfloat162*>(&o2);
        __nv_bfloat162* bo3 = reinterpret_cast<__nv_bfloat162*>(&o3);
        __nv_bfloat162* boc = reinterpret_cast<__nv_bfloat162*>(&oc);

        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            float2 f0 = __bfloat1622float2(b0[k]);
            float2 f1 = __bfloat1622float2(b1[k]);
            float2 f2 = __bfloat1622float2(b2[k]);
            float2 f3 = __bfloat1622float2(b3[k]);
            float2 fx = __bfloat1622float2(bx[k]);

            __nv_bfloat162 t0 = __float22bfloat162_rn(make_float2(
                c00 * f0.x + c10 * f1.x + c20 * f2.x + c30 * f3.x + p0 * fx.x,
                c00 * f0.y + c10 * f1.y + c20 * f2.y + c30 * f3.y + p0 * fx.y));
            __nv_bfloat162 t1 = __float22bfloat162_rn(make_float2(
                c01 * f0.x + c11 * f1.x + c21 * f2.x + c31 * f3.x + p1 * fx.x,
                c01 * f0.y + c11 * f1.y + c21 * f2.y + c31 * f3.y + p1 * fx.y));
            __nv_bfloat162 t2 = __float22bfloat162_rn(make_float2(
                c02 * f0.x + c12 * f1.x + c22 * f2.x + c32 * f3.x + p2 * fx.x,
                c02 * f0.y + c12 * f1.y + c22 * f2.y + c32 * f3.y + p2 * fx.y));
            __nv_bfloat162 t3 = __float22bfloat162_rn(make_float2(
                c03 * f0.x + c13 * f1.x + c23 * f2.x + c33 * f3.x + p3 * fx.x,
                c03 * f0.y + c13 * f1.y + c23 * f2.y + c33 * f3.y + p3 * fx.y));
            bo0[k] = t0; bo1[k] = t1; bo2[k] = t2; bo3[k] = t3;

            float2 g0 = __bfloat1622float2(t0);
            float2 g1 = __bfloat1622float2(t1);
            float2 g2 = __bfloat1622float2(t2);
            float2 g3 = __bfloat1622float2(t3);
            res_sq += g0.x * g0.x + g0.y * g0.y + g1.x * g1.x + g1.y * g1.y
                    + g2.x * g2.x + g2.y * g2.y + g3.x * g3.x + g3.y * g3.y;

            __nv_bfloat162 col_bf16 = __float22bfloat162_rn(make_float2(
                q0 * g0.x + q1 * g1.x + q2 * g2.x + q3 * g3.x,
                q0 * g0.y + q1 * g1.y + q2 * g2.y + q3 * g3.y));
            boc[k] = col_bf16;
            float2 fc = __bfloat1622float2(col_bf16);
            col_sq += fc.x * fc.x + fc.y * fc.y;
        }

        r0_out[vi] = o0;
        r1_out[vi] = o1;
        r2_out[vi] = o2;
        r3_out[vi] = o3;
        s_col_v[vi] = oc;
    }

    const int lane = threadIdx.x & 31;
    const int wid = threadIdx.x >> 5;
    auto block_sum = [&](float v, float* sw) {
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffffu, v, off);
        if (lane == 0) sw[wid] = v;
        __syncthreads();
        float s = (threadIdx.x < 8) ? sw[threadIdx.x] : 0.0f;
        if (wid == 0) {
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) s += __shfl_xor_sync(0xffffffffu, s, off);
            if (lane == 0) sw[0] = s;
        }
        __syncthreads();
        return sw[0];
    };

    const float total_res_sq = block_sum(res_sq, s_warp_a);
    if (threadIdx.x == 0) {
        inv_rms_ptr[t] = rsqrtf(total_res_sq / (float)(4 * H) + rms_eps);
    }
    const float total_col_sq = block_sum(col_sq, s_warp_b);
    const float inv_col = rsqrtf(total_col_sq / (float)H + norm_eps);

    const uint4* nw_v = reinterpret_cast<const uint4*>(norm_w_ptr);
    for (int vi = threadIdx.x; vi < vec_n; vi += 256) {
        uint4 vc = s_col_v[vi];
        uint4 vw = nw_v[vi];
        const __nv_bfloat162* bc = reinterpret_cast<const __nv_bfloat162*>(&vc);
        const __nv_bfloat162* bw = reinterpret_cast<const __nv_bfloat162*>(&vw);
        uint4 vo;
        __nv_bfloat162* bvo = reinterpret_cast<__nv_bfloat162*>(&vo);
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            float2 fc = __bfloat1622float2(bc[k]);
            float2 fw = __bfloat1622float2(bw[k]);
            bvo[k] = __float22bfloat162_rn(make_float2(
                fc.x * inv_col * fw.x,
                fc.y * inv_col * fw.y));
        }
        li_out[vi] = vo;
    }

    __syncthreads();
    if (threadIdx.x < ranks) {
        unsigned int last = 0;
        if (threadIdx.x == 0) {
            __threadfence();
            last = (atomicInc(&self->q8_retired[b], gridDim.x - 1) == (gridDim.x - 1)) ? 1u : 0u;
        }
        last = __shfl_sync((1u << ranks) - 1, last, 0, ranks);
        if (last) {
            if (bank >= 0) {
                publish(&peers.ptr[threadIdx.x]->q8_done[bank][rank], gen);
            } else {
                publish(&peers.ptr[threadIdx.x]->q8_done[0][rank], gen);
                publish(&peers.ptr[threadIdx.x]->q8_done[1][rank], gen);
            }
        }
    }
}

template <bool use_fp8>
static int pcie_reduce_ce_q8_gather_only_impl(Peers peers, Workspace* self, const int* devices,
                                              int rank, int count, const BF* input,
                                              cudaStream_t comp_stream, cudaStream_t comm_stream,
                                              cudaEvent_t pack_done,
                                              cudaStream_t const* par_streams,
                                              cudaEvent_t const* par_events) {
    const bool fuse_begin = q8_fuse_begin();
    const bool split = (comm_stream != nullptr && comm_stream != comp_stream && pack_done != nullptr);
    cudaStream_t run_s = split ? comm_stream : comp_stream;
    const int bank = q8_select_bank(self, count, true);

    // 1-round One-Shot CE-DMA gather-only fastpath for small decode M <= 64
    if (!split && count <= q8_oneshot_max_elems && (count & (q8_vec_blk - 1)) == 0) {
        const int nblocks = count / q8_vec_blk;
        const int payload_bytes = count + nblocks * 4;
        const int grid = (nblocks * 16 + 255) / 256;
        q8_oneshot_pack_local<use_fp8><<<grid, 256, 0, comp_stream>>>(self, input, rank, count, bank,
                                                                      fuse_begin);
        CHECK(cudaGetLastError());
        CHECK(q8_begin_standalone(self, rank, bank, comp_stream));
        CHECK(q8_ce_phase(peers, devices, rank, bank, rank, 4 + rank, payload_bytes, comp_stream,
                          par_streams, par_events));
        q8_sync_scatter<<<1, ranks, 0, comp_stream>>>(peers, rank, bank);
        return cudaGetLastError();
    }

    const int piece = count / ranks;
    const int nblocks = piece / q8_vec_blk;
    const int shard_bytes = piece + nblocks * 4;
    const int pack_blocks = (3 * nblocks * 16 + 255) / 256;
    const int red_blocks = (nblocks * 16 + 255) / 256;

    q8_pack_remote_shards<use_fp8><<<pack_blocks, 256, 0, comp_stream>>>(self, input, rank, piece, bank,
                                                                         fuse_begin);
    CHECK(cudaGetLastError());
    CHECK(q8_begin_standalone(self, rank, bank, comp_stream));
    if (split) {
        CHECK(cudaEventRecord(pack_done, comp_stream));
        CHECK(cudaStreamWaitEvent(comm_stream, pack_done, 0));
    }
    CHECK(q8_ce_phase(peers, devices, rank, bank, q8_src_per_peer, 4 + rank, shard_bytes, run_s,
                      par_streams, par_events));
    q8_sync_scatter<<<1, ranks, 0, run_s>>>(peers, rank, bank);
    q8_reduce_and_pack<use_fp8><<<red_blocks, 256, 0, run_s>>>(self, input, nullptr, rank, piece, bank);
    CHECK(cudaGetLastError());
    CHECK(q8_ce_phase(peers, devices, rank, bank, 8 + rank, 8 + rank, shard_bytes, run_s,
                      par_streams, par_events));
    q8_sync_gather<<<1, ranks, 0, run_s>>>(peers, rank, bank);
    return cudaGetLastError();
}

// `par_streams`/`par_events` (3 streams, 4 events; both or neither) enable the CE fanout when
// HDLAB_PCIE_CE_FANOUT=1; pcie_reduce_q8_gather_only keeps its ABI and never fans out.
extern "C" int pcie_reduce_q8_gather_only_fanout(void* const* pointers, const int* devices, int rank,
                                                 int use_fp8, int count, const BF* input,
                                                 cudaStream_t comp_stream, cudaStream_t comm_stream,
                                                 cudaEvent_t pack_done,
                                                 cudaStream_t const* par_streams,
                                                 cudaEvent_t const* par_events) {
    const bool is_split = (comm_stream != nullptr && comm_stream != comp_stream && pack_done != nullptr);
    const bool is_oneshot = !is_split && (count <= q8_oneshot_max_elems) && ((count % hidden) == 0);
    if (rank < 0 || rank >= ranks || (use_fp8 != 0 && use_fp8 != 1) ||
        count <= 0 || count > q8_large_elems ||
        (is_split && count <= q8_oneshot_max_elems) ||
        (!is_oneshot && (count % (hidden * ranks)) != 0) ||
        reinterpret_cast<uintptr_t>(input) % 16 ||
        (par_streams == nullptr) != (par_events == nullptr)) {
        return cudaErrorInvalidValue;
    }
    Peers peers{};
    for (int p = 0; p < ranks; ++p) peers.ptr[p] = static_cast<Workspace*>(pointers[p]);
    Workspace* self = peers.ptr[rank];
    return use_fp8
        ? pcie_reduce_ce_q8_gather_only_impl<true>(peers, self, devices, rank, count, input,
                                                   comp_stream, comm_stream, pack_done,
                                                   par_streams, par_events)
        : pcie_reduce_ce_q8_gather_only_impl<false>(peers, self, devices, rank, count, input,
                                                    comp_stream, comm_stream, pack_done,
                                                    par_streams, par_events);
}

extern "C" int pcie_reduce_q8_gather_only(void* const* pointers, const int* devices, int rank, int use_fp8,
                                          int count, const BF* input,
                                          cudaStream_t comp_stream, cudaStream_t comm_stream,
                                          cudaEvent_t pack_done) {
    return pcie_reduce_q8_gather_only_fanout(pointers, devices, rank, use_fp8, count, input,
                                             comp_stream, comm_stream, pack_done, nullptr, nullptr);
}

extern "C" int pcie_q8_unpack_mhc_post_collapse_rmsnorm(
    void* const* pointers, int rank, int use_fp8, int M,
    const void* res_ptr, const void* post_ptr, const void* comb_ptr,
    const void* pre_ptr, const void* norm_w_ptr,
    void* res_out_ptr, void* layer_in_ptr, void* inv_rms_ptr,
    float rms_eps, float norm_eps, cudaStream_t stream) {
    if (rank < 0 || rank >= ranks || (use_fp8 != 0 && use_fp8 != 1) ||
        M <= 0 || M > q8_large_rows || (M > q8_oneshot_max_rows && (M & 3) != 0)) {
        return cudaErrorInvalidValue;
    }
    Peers peers{};
    for (int p = 0; p < ranks; ++p) peers.ptr[p] = static_cast<Workspace*>(pointers[p]);
    const int bank = q8_consume_unpack_bank(peers.ptr[rank]);
    const size_t smem = static_cast<size_t>(hidden) * sizeof(__nv_bfloat16);  // 10 KiB
    if (M <= q8_oneshot_max_rows) {
        const int count = M * hidden;
        if (use_fp8) {
            q8_oneshot_reduce_mhc_post_collapse_rmsnorm_kernel<true><<<M, 256, smem, stream>>>(
                peers, rank, count, bank,
                reinterpret_cast<const __nv_bfloat16*>(res_ptr),
                reinterpret_cast<const float*>(post_ptr),
                reinterpret_cast<const float*>(comb_ptr),
                reinterpret_cast<const float*>(pre_ptr),
                reinterpret_cast<const __nv_bfloat16*>(norm_w_ptr),
                reinterpret_cast<__nv_bfloat16*>(res_out_ptr),
                reinterpret_cast<__nv_bfloat16*>(layer_in_ptr),
                reinterpret_cast<float*>(inv_rms_ptr),
                M, rms_eps, norm_eps);
        } else {
            q8_oneshot_reduce_mhc_post_collapse_rmsnorm_kernel<false><<<M, 256, smem, stream>>>(
                peers, rank, count, bank,
                reinterpret_cast<const __nv_bfloat16*>(res_ptr),
                reinterpret_cast<const float*>(post_ptr),
                reinterpret_cast<const float*>(comb_ptr),
                reinterpret_cast<const float*>(pre_ptr),
                reinterpret_cast<const __nv_bfloat16*>(norm_w_ptr),
                reinterpret_cast<__nv_bfloat16*>(res_out_ptr),
                reinterpret_cast<__nv_bfloat16*>(layer_in_ptr),
                reinterpret_cast<float*>(inv_rms_ptr),
                M, rms_eps, norm_eps);
        }
        return cudaGetLastError();
    }
    const int piece = (M * hidden) / ranks;
    if (use_fp8) {
        q8_unpack_mhc_post_collapse_rmsnorm_kernel<true><<<M, 256, smem, stream>>>(
            peers, rank, piece, bank,
            reinterpret_cast<const __nv_bfloat16*>(res_ptr),
            reinterpret_cast<const float*>(post_ptr),
            reinterpret_cast<const float*>(comb_ptr),
            reinterpret_cast<const float*>(pre_ptr),
            reinterpret_cast<const __nv_bfloat16*>(norm_w_ptr),
            reinterpret_cast<__nv_bfloat16*>(res_out_ptr),
            reinterpret_cast<__nv_bfloat16*>(layer_in_ptr),
            reinterpret_cast<float*>(inv_rms_ptr),
            M, rms_eps, norm_eps);
    } else {
        q8_unpack_mhc_post_collapse_rmsnorm_kernel<false><<<M, 256, smem, stream>>>(
            peers, rank, piece, bank,
            reinterpret_cast<const __nv_bfloat16*>(res_ptr),
            reinterpret_cast<const float*>(post_ptr),
            reinterpret_cast<const float*>(comb_ptr),
            reinterpret_cast<const float*>(pre_ptr),
            reinterpret_cast<const __nv_bfloat16*>(norm_w_ptr),
            reinterpret_cast<__nv_bfloat16*>(res_out_ptr),
            reinterpret_cast<__nv_bfloat16*>(layer_in_ptr),
            reinterpret_cast<float*>(inv_rms_ptr),
            M, rms_eps, norm_eps);
    }
    return cudaGetLastError();
}

extern "C" int pcie_reduce_q8_split_fanout(void* const* pointers, const int* devices, int rank,
                                           int use_fp8, int count, const BF* input, BF* output,
                                           cudaStream_t comp_stream, cudaStream_t comm_stream,
                                           cudaEvent_t pack_done,
                                           cudaStream_t const* par_streams,
                                           cudaEvent_t const* par_events) {
    if (rank < 0 || rank >= ranks || (use_fp8 != 0 && use_fp8 != 1) ||
        count <= 0 || count > q8_large_elems || count % hidden ||
        reinterpret_cast<uintptr_t>(input) % 16 || reinterpret_cast<uintptr_t>(output) % 16 ||
        (par_streams == nullptr) != (par_events == nullptr)) {
        return cudaErrorInvalidValue;
    }
    Peers peers{};
    for (int p = 0; p < ranks; ++p) peers.ptr[p] = static_cast<Workspace*>(pointers[p]);
    Workspace* self = peers.ptr[rank];
    return use_fp8
        ? pcie_reduce_ce_q8_split_impl<true>(peers, self, devices, rank, count, input, output,
                                             comp_stream, comm_stream, pack_done,
                                             par_streams, par_events)
        : pcie_reduce_ce_q8_split_impl<false>(peers, self, devices, rank, count, input, output,
                                              comp_stream, comm_stream, pack_done,
                                              par_streams, par_events);
}

extern "C" int pcie_reduce_q8_split(void* const* pointers, const int* devices, int rank, int use_fp8,
                                    int count, const BF* input, BF* output,
                                    cudaStream_t comp_stream, cudaStream_t comm_stream,
                                    cudaEvent_t pack_done) {
    return pcie_reduce_q8_split_fanout(pointers, devices, rank, use_fp8, count, input, output,
                                       comp_stream, comm_stream, pack_done, nullptr, nullptr);
}

// Fused MoE epilogue AllReduce. `output == nullptr` is the gather-only form: it stops after the
// (1-round) scatter / (2-round) gather barrier exactly like pcie_reduce_q8_gather_only and must
// be completed by pcie_q8_unpack_mhc_post_collapse_rmsnorm on the same stream.
// ic3 / shared / topk_ids are fully consumed by the single q8_moe_sum_pack grid on
// `comp_stream`, i.e. they need the same lifetime as for a plain moe_sum kernel.
template <bool use_fp8>
static int pcie_q8_from_moe_impl(Peers peers, Workspace* self, const int* devices, int rank,
                                 int rows, const MoeSrc& src, BF* output,
                                 cudaStream_t comp_stream, cudaStream_t comm_stream,
                                 cudaEvent_t pack_done,
                                 cudaStream_t const* par_streams, cudaEvent_t const* par_events) {
    const bool fuse_begin = q8_fuse_begin();
    const bool split = (comm_stream != nullptr && comm_stream != comp_stream && pack_done != nullptr);
    cudaStream_t run_s = split ? comm_stream : comp_stream;
    const int count = rows * hidden;
    const int sum_grid = rows * q8_row_ctas;
    const int bank = q8_select_bank(self, count, output == nullptr);

    if (!split && rows <= q8_oneshot_max_rows) {
        const int nblocks = count / q8_vec_blk;
        const int payload_bytes = count + nblocks * 4;
        q8_moe_sum_pack<use_fp8, true><<<sum_grid, 256, 0, comp_stream>>>(self, src, rank, count, bank,
                                                                         fuse_begin);
        CHECK(cudaGetLastError());
        CHECK(q8_begin_standalone(self, rank, bank, comp_stream));
        CHECK(q8_ce_phase(peers, devices, rank, bank, rank, 4 + rank, payload_bytes, comp_stream,
                          par_streams, par_events));
        q8_sync_scatter<<<1, ranks, 0, comp_stream>>>(peers, rank, bank);
        if (output != nullptr) {
            q8_oneshot_reduce_and_signal<use_fp8><<<sum_grid, 256, 0, comp_stream>>>(peers, output,
                                                                                    rank, count, bank);
        }
        return cudaGetLastError();
    }

    const int piece = count / ranks;
    const int nblocks = piece / q8_vec_blk;
    const int shard_bytes = piece + nblocks * 4;
    const int pack_blocks = (3 * nblocks * 16 + 255) / 256;
    const int red_blocks = (nblocks * 16 + 255) / 256;

    q8_moe_sum_pack<use_fp8, false><<<sum_grid, 256, 0, comp_stream>>>(self, src, rank, count, bank,
                                                                      fuse_begin);
    CHECK(cudaGetLastError());
    CHECK(q8_begin_standalone(self, rank, bank, comp_stream));
    if (split) {
        CHECK(cudaEventRecord(pack_done, comp_stream));
        CHECK(cudaStreamWaitEvent(comm_stream, pack_done, 0));
    }
    CHECK(q8_ce_phase(peers, devices, rank, bank, q8_src_per_peer, 4 + rank, shard_bytes, run_s,
                      par_streams, par_events));
    q8_sync_scatter<<<1, ranks, 0, run_s>>>(peers, rank, bank);
    q8_reduce_and_pack<use_fp8, true><<<red_blocks, 256, 0, run_s>>>(self, nullptr, output,
                                                                     rank, piece, bank);
    CHECK(cudaGetLastError());
    CHECK(q8_ce_phase(peers, devices, rank, bank, 8 + rank, 8 + rank, shard_bytes, run_s,
                      par_streams, par_events));
    q8_sync_gather<<<1, ranks, 0, run_s>>>(peers, rank, bank);
    if (output != nullptr) {
        q8_unpack_and_signal<use_fp8><<<pack_blocks, 256, 0, run_s>>>(peers, output, rank, piece, bank);
    }
    return cudaGetLastError();
}

static int pcie_q8_from_moe_entry(void* const* pointers, const int* devices, int rank, int use_fp8,
                                  int rows, int topk, const BF* moe_ic3, const BF* shared_out,
                                  const void* topk_ids, const void* expert_map, int num_experts,
                                  int flags, BF* output, bool gather_only,
                                  cudaStream_t comp_stream, cudaStream_t comm_stream,
                                  cudaEvent_t pack_done,
                                  cudaStream_t const* par_streams, cudaEvent_t const* par_events) {
    const bool split = (comm_stream != nullptr && comm_stream != comp_stream && pack_done != nullptr);
    const bool oneshot = !split && rows <= q8_oneshot_max_rows;
    // The completing mHC kernel reads the 1-round slot layout whenever M <= 64, which a
    // split-stream (always 2-round) collective does not produce: reject that pairing here.
    const bool unpackable = !(split && rows <= q8_oneshot_max_rows) && (oneshot || (rows % ranks) == 0);
    const uintptr_t ids_align = (flags & moe_ids_i64) ? 8 : 4;
    const uintptr_t map_align = (flags & moe_map_i64) ? 8 : 4;
    if (pointers == nullptr || devices == nullptr || rank < 0 || rank >= ranks ||
        (use_fp8 != 0 && use_fp8 != 1) || rows <= 0 || rows > q8_large_rows ||
        topk <= 0 || topk > q8_moe_max_topk ||
        (flags & ~(moe_ids_i64 | moe_map_i64 | moe_acc_bf16)) != 0 ||
        moe_ic3 == nullptr || reinterpret_cast<uintptr_t>(moe_ic3) % 16 ||
        reinterpret_cast<uintptr_t>(shared_out) % 16 ||
        (topk_ids == nullptr) != (expert_map == nullptr) ||
        (expert_map != nullptr && num_experts <= 0) ||
        reinterpret_cast<uintptr_t>(topk_ids) % ids_align ||
        reinterpret_cast<uintptr_t>(expert_map) % map_align ||
        (gather_only ? (output != nullptr || !unpackable)
                     : (output == nullptr || reinterpret_cast<uintptr_t>(output) % 16 ||
                        (split && !unpackable))) ||
        (par_streams == nullptr) != (par_events == nullptr)) {
        return cudaErrorInvalidValue;
    }
    Peers peers{};
    for (int p = 0; p < ranks; ++p) peers.ptr[p] = static_cast<Workspace*>(pointers[p]);
    Workspace* self = peers.ptr[rank];
    const MoeSrc src{moe_ic3, shared_out, topk_ids, expert_map, num_experts, topk, flags};
    return use_fp8
        ? pcie_q8_from_moe_impl<true>(peers, self, devices, rank, rows, src, output,
                                      comp_stream, comm_stream, pack_done, par_streams, par_events)
        : pcie_q8_from_moe_impl<false>(peers, self, devices, rank, rows, src, output,
                                       comp_stream, comm_stream, pack_done, par_streams, par_events);
}

// Gather-only fused MoE epilogue (drop-in for pcie_reduce_q8_gather_only when the AllReduce
// input would have been moe_sum(moe_ic3) (+ shared_out)):
//   moe_ic3     [M, topk, 5120] BF16, 16 B aligned
//   shared_out  [M, 5120] BF16 or nullptr
//   topk_ids    [M, topk] int32 (int64 with flag 1) and expert_map [num_experts] int32 (int64
//               with flag 2): both nullptr = sum every slot (TP); both set = expert-parallel mask
//   flags       MoeFlag bits (4 = BF16-rounded running sum)
//   M <= 64 -> 1-round (single stream only); M > 64 -> 2-round and M % 4 == 0.
// `comm_stream` / `pack_done` (optional, M > 64) select the split-stream form; `par_*` the CE fanout.
extern "C" int pcie_ar_q8_from_moe_start(void* const* pointers, const int* devices, int rank,
                                         int use_fp8, int M, int topk,
                                         const BF* moe_ic3, const BF* shared_out,
                                         const void* topk_ids, const void* expert_map,
                                         int num_experts, int flags,
                                         cudaStream_t comp_stream, cudaStream_t comm_stream,
                                         cudaEvent_t pack_done,
                                         cudaStream_t const* par_streams,
                                         cudaEvent_t const* par_events) {
    return pcie_q8_from_moe_entry(pointers, devices, rank, use_fp8, M, topk, moe_ic3, shared_out,
                                  topk_ids, expert_map, num_experts, flags, nullptr, true,
                                  comp_stream, comm_stream, pack_done, par_streams, par_events);
}

// Complete fused MoE epilogue AllReduce into `output` [M, 5120] BF16 (1 <= M <= 4096, any M;
// 1-round for M <= 64). Bit-identical to pcie_reduce_q8 on moe_sum(moe_ic3) (+ shared_out).
extern "C" int pcie_ar_q8_from_moe(void* const* pointers, const int* devices, int rank,
                                   int use_fp8, int M, int topk,
                                   const BF* moe_ic3, const BF* shared_out,
                                   const void* topk_ids, const void* expert_map,
                                   int num_experts, int flags, BF* output, cudaStream_t stream,
                                   cudaStream_t const* par_streams,
                                   cudaEvent_t const* par_events) {
    return pcie_q8_from_moe_entry(pointers, devices, rank, use_fp8, M, topk, moe_ic3, shared_out,
                                  topk_ids, expert_map, num_experts, flags, output, false,
                                  stream, nullptr, nullptr, par_streams, par_events);
}

// Split-stream complete fused MoE epilogue AllReduce (for prefill TBO Edge 3/4):
// q8_moe_sum_pack consumes moe_ic3/shared_out/topk_ids on comp_stream before signaling pack_done;
// CE scatter/reduce/gather/unpack run asynchronously on comm_stream and write `output`.
extern "C" int pcie_ar_q8_from_moe_split(void* const* pointers, const int* devices, int rank,
                                         int use_fp8, int M, int topk,
                                         const BF* moe_ic3, const BF* shared_out,
                                         const void* topk_ids, const void* expert_map,
                                         int num_experts, int flags, BF* output,
                                         cudaStream_t comp_stream, cudaStream_t comm_stream,
                                         cudaEvent_t pack_done,
                                         cudaStream_t const* par_streams,
                                         cudaEvent_t const* par_events) {
    return pcie_q8_from_moe_entry(pointers, devices, rank, use_fp8, M, topk, moe_ic3, shared_out,
                                  topk_ids, expert_map, num_experts, flags, output, false,
                                  comp_stream, comm_stream, pack_done, par_streams, par_events);
}

extern "C" int pcie_fill(void* ptr, int size, int value, cudaStream_t stream) {
    return cudaMemsetAsync(ptr, value, size, stream);
}

__global__ void check_bytes(const unsigned char* ptr, int units, int width, int stride,
                            unsigned char expected, int* errors) {
    int index = blockIdx.x * blockDim.x + threadIdx.x;
    int mismatch = 0;
    for (int i = index; i < units * width; i += gridDim.x * blockDim.x)
        mismatch += ptr[(i / width) * stride + i % width] != expected;
    if (mismatch) atomicAdd(errors, mismatch);
}

extern "C" int pcie_check(const void* ptr, int units, int width, int expected, int* errors,
                           cudaStream_t stream) {
    check_bytes<<<96, 256, 0, stream>>>(static_cast<const unsigned char*>(ptr), units, width,
                                       std::max(width, 256), expected, errors);
    return cudaGetLastError();
}

__global__ void hbm(uint4* buffer, int vectors, unsigned long long duration_ns) {
    unsigned long long start, now;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(start));
    do {
        int i = blockIdx.x * blockDim.x + threadIdx.x;
        for (; i < vectors; i += gridDim.x * blockDim.x) {
            uint4 value = __ldcg(buffer + i);
            value.x += 1;
            __stcg(buffer + i, value);
        }
        asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(now));
    } while (now - start < duration_ns);
}

extern "C" int pcie_hbm(void* ptr, int bytes, int blocks, int milliseconds, cudaStream_t stream) {
    if (bytes < 16 || bytes % 16 || blocks <= 0 || milliseconds <= 0)
        return cudaErrorInvalidValue;
    hbm<<<blocks, 128, 0, stream>>>(static_cast<uint4*>(ptr), bytes / 16,
                                    static_cast<unsigned long long>(milliseconds) * 1000000ULL);
    return cudaGetLastError();
}

extern "C" int pcie_gap(void* ptr, int bytes, cudaStream_t stream) {
    if (bytes <= 0 || bytes % 16) return cudaErrorInvalidValue;
    hbm<<<108, 128, 0, stream>>>(static_cast<uint4*>(ptr), bytes / 16, 0);
    return cudaGetLastError();
}

namespace {
constexpr int v2_blocks = 108;
constexpr int v2_threads = 256;

__device__ void notify(Peers peers, int rank, Flag (Workspace::*field)[ranks], Gen gen) {
    #pragma unroll
    for (int peer = 0; peer < ranks; ++peer)
        if (peer != rank) publish(&(peers.ptr[peer]->*field)[rank], gen);
}

// This kernel follows the three inbound writes on the originating rank and
// publishes their visibility. Pull scatter instead publishes staged input.
__global__ void v2_announce(Peers peers, int rank) {
    Workspace* self = peers.ptr[rank];
    const Gen gen = ++self->v2_generation;
    notify(peers, rank, &Workspace::v2_scattered, gen);
}

__global__ void v2_stage(const BF* input, Workspace* self, int count) {
    auto source = reinterpret_cast<const uint4*>(input);
    auto staging = reinterpret_cast<uint4*>(self->input);
    for (int vec = blockIdx.x * blockDim.x + threadIdx.x; vec < count / 8;
         vec += gridDim.x * blockDim.x)
        __stcg(staging + vec, source[vec]);
}

__global__ void v2_wait_input(Workspace* self, int rank) {
    int peer = threadIdx.x;
    if (peer != rank) await(&self->v2_scattered[peer], self->v2_generation);
}

template<bool pull_scatter, bool pull_gather>
__global__ void v2_reduce(Peers peers, int rank, const BF* input, BF* output, int count) {
    Workspace* self = peers.ptr[rank];
    const Gen gen = self->v2_generation;
    if (threadIdx.x < ranks && threadIdx.x != rank) {
        const int peer = threadIdx.x;
        if (!pull_scatter) await(&self->v2_scattered[peer], gen);
        // All readers of our prior result must finish before it is overwritten.
        await(&self->v2_done[peer], gen - 1);
    }
    __syncthreads();

    const int shard = count / ranks;
    const int own = rank * shard;
    for (int i = own + blockIdx.x * blockDim.x + threadIdx.x; i < own + shard;
         i += gridDim.x * blockDim.x) {
        float v[ranks];
        #pragma unroll
        for (int p = 0; p < ranks; ++p)
            v[p] = p == rank ? __bfloat162float(input[i]) : read_bf(&self->received[p][i]);
        const BF value = __float2bfloat16_rn((v[0] + v[1]) + (v[2] + v[3]));
        self->result[i] = value;
        output[i] = value;
    }
    if (pull_gather) {
        // Establish system visibility for every result store before the last
        // block publishes. The device-scoped counter elects exactly one block.
        __threadfence_system();
        __syncthreads();
        if (threadIdx.x == 0 && atomicInc(&self->v2_reduced, gridDim.x - 1) == gridDim.x - 1)
            notify(peers, rank, &Workspace::v2_gathered, gen);
    }
}

__global__ void v2_send(Peers peers, int rank) {
    notify(peers, rank, &Workspace::v2_gathered, peers.ptr[rank]->v2_generation);
}

__global__ void v2_wait_result(Workspace* self, int rank) {
    const int peer = threadIdx.x;
    if (peer != rank) await(&self->v2_gathered[peer], self->v2_generation);
}

__global__ void v2_complete(Peers peers, int rank) {
    notify(peers, rank, &Workspace::v2_done, peers.ptr[rank]->v2_generation);
}

__global__ void v2_finish_push(Peers peers, int rank, BF* output, int count) {
    Workspace* self = peers.ptr[rank];
    const Gen gen = self->v2_generation;
    if (threadIdx.x < ranks && threadIdx.x != rank)
        await(&self->v2_gathered[threadIdx.x], gen);
    __syncthreads();
    const int vectors = count / 8;
    const int shard = vectors / ranks;
    auto target = reinterpret_cast<uint4*>(output);
    auto results = reinterpret_cast<const uint4*>(self->result);
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < vectors;
         i += gridDim.x * blockDim.x) {
        if (i / shard != rank) target[i] = __ldcg(results + i);
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        __threadfence();
        if (atomicInc(&self->v2_retired, gridDim.x - 1) == gridDim.x - 1)
            notify(peers, rank, &Workspace::v2_done, gen);
    }
}

// The control lane from the original v2 serialized three system stores.
// Here lanes publish independently and the output kernel visits only peer shards.
__global__ void v2_announce_warp(Peers peers, int rank) {
    const int lane = threadIdx.x;
    Workspace* self = peers.ptr[rank];
    Gen gen = lane == 0 ? ++self->v2_generation : 0;
    gen = __shfl_sync((1u << ranks) - 1, gen, 0, ranks);
    if (lane != rank) publish(&peers.ptr[lane]->v2_scattered[rank], gen);
}

__global__ void v2_send_warp(Peers peers, int rank) {
    const int peer = threadIdx.x;
    if (peer != rank)
        publish(&peers.ptr[peer]->v2_gathered[rank], peers.ptr[rank]->v2_generation);
}

__global__ void v2_finish_warp(Peers peers, int rank, BF* output, int count) {
    Workspace* self = peers.ptr[rank];
    const Gen gen = self->v2_generation;
    if (threadIdx.x < ranks && threadIdx.x != rank)
        await(&self->v2_gathered[threadIdx.x], gen);
    __syncthreads();
    const int shard = count / (8 * ranks);
    const int own = rank * shard;
    auto target = reinterpret_cast<uint4*>(output);
    auto results = reinterpret_cast<const uint4*>(self->result);
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < shard * (ranks - 1);
         i += gridDim.x * blockDim.x) {
        const int index = i < own ? i : i + shard;
        target[index] = __ldcg(results + index);
    }
    __syncthreads();
    if (threadIdx.x < ranks) {
        unsigned int retire = 0;
        if (threadIdx.x == 0)
            retire = atomicInc(&self->v2_retired, gridDim.x - 1) == gridDim.x - 1;
        retire = __shfl_sync((1u << ranks) - 1, retire, 0, ranks);
        if (retire && threadIdx.x != rank)
            publish(&peers.ptr[threadIdx.x]->v2_done[rank], gen);
    }
}

template<class Enqueue>
cudaError_t v2_transfers(cudaStream_t root, cudaStream_t const* streams,
                         cudaEvent_t const* events, Enqueue enqueue) {
    if (!streams) {
        for (int flow = 0; flow < ranks - 1; ++flow) CHECK(enqueue(flow, root));
        return cudaSuccess;
    }
    CHECK(cudaEventRecord(events[0], root));
    for (int flow = 0; flow < ranks - 1; ++flow) {
        CHECK(cudaStreamWaitEvent(streams[flow], events[0], 0));
        CHECK(enqueue(flow, streams[flow]));
        CHECK(cudaEventRecord(events[flow + 1], streams[flow]));
    }
    for (int flow = 0; flow < ranks - 1; ++flow)
        CHECK(cudaStreamWaitEvent(root, events[flow + 1], 0));
    return cudaSuccess;
}
}  // namespace

extern "C" int pcie_v2(void* const* pointers, int rank, int mode, int count,
                        const BF* input, BF* output, cudaStream_t root,
                        cudaStream_t const* streams, cudaEvent_t const* events) {
    if (rank < 0 || rank >= ranks || mode < 0 || mode > 4 || count <= 0 ||
        count > max_elements || count % hidden || !input || !output ||
        (reinterpret_cast<uintptr_t>(input) | reinterpret_cast<uintptr_t>(output)) % 16 ||
        (streams == nullptr) != (events == nullptr))
        return cudaErrorInvalidValue;
    Peers peers{};
    for (int i = 0; i < ranks; ++i) peers.ptr[i] = static_cast<Workspace*>(pointers[i]);
    Workspace* self = peers.ptr[rank];
    const int shard = count / ranks;
    const int own = rank * shard;
    const bool push = mode == 0 || mode >= 3;
    const bool warp = mode >= 3;
    if (mode == 1) {
        v2_stage<<<v2_blocks, v2_threads, 0, root>>>(input, self, count);
        CHECK(cudaGetLastError());
        v2_announce<<<1, 1, 0, root>>>(peers, rank);
        v2_wait_input<<<1, ranks, 0, root>>>(self, rank);
        CHECK(cudaGetLastError());
    }

    CHECK(v2_transfers(root, streams, events, [&](int flow, cudaStream_t stream) {
        const int peer = mode == 4 ? rank ^ (flow + 1) : (rank + flow + 1) % ranks;
        const int offset = peer * shard;
        BF* dst = mode == 1 ? self->received[peer] + own : peers.ptr[peer]->received[rank] + offset;
        const BF* src = mode == 1 ? peers.ptr[peer]->input + own : input + offset;
        return cudaMemcpyAsync(dst, src, shard * sizeof(BF), cudaMemcpyDeviceToDevice, stream);
    }));
    if (warp) v2_announce_warp<<<1, ranks, 0, root>>>(peers, rank);
    else if (mode != 1) v2_announce<<<1, 1, 0, root>>>(peers, rank);

    if (push) {
        // Wait for prior readers before pushing into their result buffer.
        // This can share the first phase with the inbound wait in the reducer.
        v2_reduce<false, false><<<v2_blocks, v2_threads, 0, root>>>(peers, rank, input, output, count);
    } else if (mode == 1) {
        v2_reduce<true, true><<<v2_blocks, v2_threads, 0, root>>>(peers, rank, input, output, count);
    } else {
        v2_reduce<false, true><<<v2_blocks, v2_threads, 0, root>>>(peers, rank, input, output, count);
    }
    CHECK(cudaGetLastError());

    if (!push) {
        v2_wait_result<<<1, ranks, 0, root>>>(self, rank);
        CHECK(cudaGetLastError());
    }
    CHECK(v2_transfers(root, streams, events, [&](int flow, cudaStream_t stream) {
        const int peer = mode == 4 ? rank ^ (flow + 1) : (rank + flow + 1) % ranks;
        const int offset = peer * shard;
        BF* dst = push ? peers.ptr[peer]->result + own : output + offset;
        const BF* src = push ? self->result + own : peers.ptr[peer]->result + offset;
        return cudaMemcpyAsync(dst, src, shard * sizeof(BF), cudaMemcpyDeviceToDevice, stream);
    }));
    if (warp) {
        v2_send_warp<<<1, ranks, 0, root>>>(peers, rank);
        v2_finish_warp<<<v2_blocks, v2_threads, 0, root>>>(peers, rank, output, count);
    } else if (push) {
        v2_send<<<1, 1, 0, root>>>(peers, rank);
        v2_finish_push<<<v2_blocks, v2_threads, 0, root>>>(peers, rank, output, count);
    } else {
        v2_complete<<<1, 1, 0, root>>>(peers, rank);
    }
    return cudaGetLastError();
}

#include "ce_gap.cuh"
#include "butterfly.cuh"


// --- Fast single-kernel IPC collectives for small DSpark / Engram / Greedy tensors ---

__global__ void small_f32_ar_kernel(Peers peers, int rank, int count,
                                    const float* __restrict__ src,
                                    float* __restrict__ dst) {
    Workspace* self = peers.ptr[rank];
    const int tid = threadIdx.x;
    __shared__ Gen s_gen;
    if (tid == 0) {
        Gen prev = self->sf32_gen;
        #pragma unroll
        for (int p = 0; p < ranks; ++p)
            if (p != rank) await(&self->sf32_done[p], prev);
        s_gen = prev + 1;
        self->sf32_gen = s_gen;
    }
    __syncthreads();
    const Gen gen = s_gen;

    for (int i = tid; i < count; i += blockDim.x) {
        float v = src[i];
        #pragma unroll
        for (int p = 0; p < ranks; ++p) {
            if (p != rank) __stwt(&peers.ptr[p]->small_f32[rank][i], v);
        }
    }
    __threadfence_system();
    __syncthreads();

    if (tid < ranks && tid != rank) {
        publish(&peers.ptr[tid]->sf32_ready[rank], gen);
    }
    if (tid < ranks && tid != rank) {
        await(&self->sf32_ready[tid], gen);
    }
    __syncthreads();

    for (int i = tid; i < count; i += blockDim.x) {
        float v0 = (rank == 0) ? src[i] : __ldcg(&self->small_f32[0][i]);
        float v1 = (rank == 1) ? src[i] : __ldcg(&self->small_f32[1][i]);
        float v2 = (rank == 2) ? src[i] : __ldcg(&self->small_f32[2][i]);
        float v3 = (rank == 3) ? src[i] : __ldcg(&self->small_f32[3][i]);
        dst[i] = (v0 + v1) + (v2 + v3);
    }
    __syncthreads();

    if (tid < ranks && tid != rank) {
        publish(&peers.ptr[tid]->sf32_done[rank], gen);
    }
}

__global__ void small_ag_lastdim_kernel(Peers peers, int rank, int rows, int row_vecs,
                                        const uint4* __restrict__ src,
                                        uint4* __restrict__ dst) {
    Workspace* self = peers.ptr[rank];
    const int tid = threadIdx.x;
    __shared__ Gen s_gen;
    if (tid == 0) {
        Gen prev = self->sag_gen;
        #pragma unroll
        for (int p = 0; p < ranks; ++p)
            if (p != rank) await(&self->sag_done[p], prev);
        s_gen = prev + 1;
        self->sag_gen = s_gen;
    }
    __syncthreads();
    const Gen gen = s_gen;

    const int total_vecs = rows * row_vecs;
    for (int i = tid; i < total_vecs; i += blockDim.x) {
        uint4 v = src[i];
        #pragma unroll
        for (int p = 0; p < ranks; ++p) {
            if (p != rank) __stwt(&peers.ptr[p]->small_ag[rank][i], v);
        }
    }
    __threadfence_system();
    __syncthreads();

    if (tid < ranks && tid != rank) {
        publish(&peers.ptr[tid]->sag_ready[rank], gen);
    }
    if (tid < ranks && tid != rank) {
        await(&self->sag_ready[tid], gen);
    }
    __syncthreads();

    const int out_stride = ranks * row_vecs;
    for (int i = tid; i < total_vecs; i += blockDim.x) {
        const int r = i / row_vecs;
        const int c = i - r * row_vecs;
        const int base = r * out_stride;
        dst[base + rank * row_vecs + c] = src[i];
        #pragma unroll
        for (int p = 0; p < ranks; ++p) {
            if (p != rank) {
                dst[base + p * row_vecs + c] = __ldcg(&self->small_ag[p][i]);
            }
        }
    }
    __syncthreads();

    if (tid < ranks && tid != rank) {
        publish(&peers.ptr[tid]->sag_done[rank], gen);
    }
}

extern "C" int pcie_small_f32_ar(void* const* pointers, int rank, int count,
                                 const float* input, float* output, cudaStream_t stream) {
    if (rank < 0 || rank >= ranks || count <= 0 || count > 512) return cudaErrorInvalidValue;
    Peers peers{};
    for (int p = 0; p < ranks; ++p) peers.ptr[p] = static_cast<Workspace*>(pointers[p]);
    small_f32_ar_kernel<<<1, 256, 0, stream>>>(peers, rank, count, input, output);
    return cudaGetLastError();
}

extern "C" int pcie_small_ag_lastdim(void* const* pointers, int rank, int rows, int row_bytes,
                                     const void* input, void* output, cudaStream_t stream) {
    if (rank < 0 || rank >= ranks || rows <= 0 || row_bytes <= 0 || (row_bytes & 15) != 0 ||
        static_cast<size_t>(rows) * static_cast<size_t>(row_bytes) > 131072 ||
        (reinterpret_cast<uintptr_t>(input) & 15) != 0 ||
        (reinterpret_cast<uintptr_t>(output) & 15) != 0) {
        return cudaErrorInvalidValue;
    }
    Peers peers{};
    for (int p = 0; p < ranks; ++p) peers.ptr[p] = static_cast<Workspace*>(pointers[p]);
    const int row_vecs = row_bytes >> 4;
    small_ag_lastdim_kernel<<<1, 512, 0, stream>>>(
        peers, rank, rows, row_vecs,
        static_cast<const uint4*>(input), static_cast<uint4*>(output));
    return cudaGetLastError();
}
