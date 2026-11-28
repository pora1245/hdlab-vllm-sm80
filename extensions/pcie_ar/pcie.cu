#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <algorithm>
#include <cstdint>
#include <vector>
#include "layout.h"

using BF = __nv_bfloat16;
using Gen = unsigned long long;
using namespace pcie;
constexpr int block_scale = 128;
constexpr int max_blocks = max_elements / block_scale;
constexpr int q8_blk = 32;
constexpr int q8_large_rows = 1536;
constexpr int q8_large_elems = q8_large_rows * hidden;
constexpr int q8_large_shard_elems = q8_large_elems / ranks;
constexpr int q8_large_shard_blocks = q8_large_shard_elems / q8_blk;
constexpr int q8_large_shard_bytes = q8_large_shard_elems + q8_large_shard_blocks * 4;  // 2,211,840 B (256B aligned)
constexpr int max_q8_call_rows = 4096;
constexpr int max_q8_call_elems = max_q8_call_rows * hidden;

struct alignas(128) Flag {
    Gen value;
};
struct Workspace {
    alignas(128) Gen generation;
    Flag ready[flag_rows][ranks];
    alignas(128) BF input[max_elements];
    BF received[ranks][max_elements];
    BF result[max_elements];
    float pair[max_elements];
    float other_pair[max_elements];
    unsigned char quantized[max_elements];
    float scales[max_blocks];
    alignas(128) unsigned char q8_large[12 * q8_large_shard_bytes];  // ~26.5 MiB for up to 1536 rows/shot
    alignas(128) Gen v2_generation;
    Flag v2_scattered[ranks];
    Flag v2_gathered[ranks];
    Flag v2_done[ranks];
    alignas(128) unsigned int v2_retired;
    alignas(128) unsigned int v2_reduced;
    alignas(128) Gen sf32_gen;
    Flag sf32_ready[ranks];
    Flag sf32_done[ranks];
    alignas(128) float small_f32[ranks][512];
    alignas(128) Gen sag_gen;
    Flag sag_ready[ranks];
    Flag sag_done[ranks];
    alignas(128) uint4 small_ag[ranks][8192];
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
int pcie_free(void* ptr) { return cudaFree(ptr); }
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
static_assert(q8_max_shard_bytes * 12 <= sizeof(BF) * ranks * max_elements,
              "q8 scratch must fit inside Workspace::received");

__host__ __device__ inline unsigned char* q8_slot_ptr(Workspace* ws, int slot_idx) {
    return reinterpret_cast<unsigned char*>(ws->received) + static_cast<size_t>(slot_idx) * q8_max_shard_bytes;
}

__host__ __device__ inline unsigned char* q8_large_slot_ptr(Workspace* ws, int slot_idx) {
    return ws->q8_large + static_cast<size_t>(slot_idx) * q8_large_shard_bytes;
}

__device__ inline float warp_max_abs(float v) {
    float m = fabsf(v);
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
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

template <bool use_fp8>
__global__ void q8_pack_remote_shards(Workspace* self, const BF* __restrict__ input,
                                      int rank, int piece) {
    const int nblocks = piece / q8_blk;
    const int warp_global = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int lane = threadIdx.x & 31;
    const int total_warps = (ranks - 1) * nblocks;
    if (warp_global >= total_warps) return;

    const int step = (warp_global / nblocks) + 1;
    const int blk = warp_global % nblocks;
    const int peer = (rank + step) % ranks;

    const int src_idx = peer * piece + blk * q8_blk + lane;
    const float val = __bfloat162float(input[src_idx]);
    const float maxabs = warp_max_abs(val);
    constexpr float qmax = use_fp8 ? 448.0f : 127.0f;
    const float scale = (maxabs > 0.0f) ? (maxabs * (1.0f / qmax)) : 1.0f;
    const float inv_scale = (maxabs > 0.0f) ? (qmax / maxabs) : 0.0f;

    unsigned char* base = q8_large_slot_ptr(self, peer);  // q_send[peer]
    base[blk * q8_blk + lane] = q8_quantize<use_fp8>(val, inv_scale);
    if (lane == 0) {
        reinterpret_cast<float*>(base + piece)[blk] = scale;
    }
}

template <bool use_fp8>
__global__ void q8_reduce_and_pack(Workspace* self, const BF* __restrict__ input,
                                   BF* __restrict__ output, int rank, int piece) {
    const int nblocks = piece / q8_blk;
    const int blk = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int lane = threadIdx.x & 31;
    if (blk >= nblocks) return;

    const int local_idx = blk * q8_blk + lane;
    const int global_idx = rank * piece + local_idx;

    float v[ranks];
    #pragma unroll
    for (int p = 0; p < ranks; ++p) {
        if (p == rank) {
            v[p] = __bfloat162float(input[global_idx]);
        } else {
            const unsigned char* base = q8_large_slot_ptr(self, 4 + p);  // q_recv[p]
            float sc = 0.0f;
            if (lane == 0) sc = reinterpret_cast<const float*>(base + piece)[blk];
            sc = __shfl_sync(0xffffffffu, sc, 0);
            v[p] = q8_dequantize<use_fp8>(base[local_idx], sc);
        }
    }
    const float sum = (v[0] + v[1]) + (v[2] + v[3]);

    const float maxabs = warp_max_abs(sum);
    constexpr float qmax = use_fp8 ? 448.0f : 127.0f;
    const float scale = (maxabs > 0.0f) ? (maxabs * (1.0f / qmax)) : 1.0f;
    const float inv_scale = (maxabs > 0.0f) ? (qmax / maxabs) : 0.0f;

    unsigned char q = q8_quantize<use_fp8>(sum, inv_scale);
    unsigned char* gbase = q8_large_slot_ptr(self, 8 + rank);  // q_gather[rank]
    gbase[local_idx] = q;
    if (lane == 0) {
        reinterpret_cast<float*>(gbase + piece)[blk] = scale;
    }
    // Bit-identical across all 4 ranks (prevents TP4 routing/argmax divergence)
    output[global_idx] = __float2bfloat16_rn(q8_dequantize<use_fp8>(q, scale));
}

template <bool use_fp8>
__global__ void q8_unpack_remote_shards(Workspace* self, BF* __restrict__ output,
                                        int rank, int piece) {
    const int nblocks = piece / q8_blk;
    const int warp_global = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int lane = threadIdx.x & 31;
    const int total_warps = (ranks - 1) * nblocks;
    if (warp_global >= total_warps) return;

    const int step = (warp_global / nblocks) + 1;
    const int blk = warp_global % nblocks;
    const int peer = (rank + step) % ranks;

    const unsigned char* gbase = q8_large_slot_ptr(self, 8 + peer);  // q_gather[peer]
    float sc = 0.0f;
    if (lane == 0) sc = reinterpret_cast<const float*>(gbase + piece)[blk];
    sc = __shfl_sync(0xffffffffu, sc, 0);

    const int local_idx = blk * q8_blk + lane;
    const float val = q8_dequantize<use_fp8>(gbase[local_idx], sc);
    output[peer * piece + local_idx] = __float2bfloat16_rn(val);
}

template <bool use_fp8>
static int pcie_reduce_ce_q8(Peers peers, Workspace* self, const int* devices,
                             int rank, int count, const BF* input, BF* output,
                             cudaStream_t root) {
    constexpr int all = (1 << ranks) - 1;
    const int others = all ^ (1 << rank);
    const int me = devices[rank];
    const int piece = count / ranks;  // exact multiple of 1280
    const int nblocks = piece / q8_blk;
    const int shard_bytes = piece + nblocks * 4;
    const int scatter_slot = rs_slot(0);
    const int gather_slot = ag_slot(0);

    // 1. Pack 3 remote shards locally
    const int pack_warps = (ranks - 1) * nblocks;
    const int pack_blocks = (pack_warps * 32 + 255) / 256;
    q8_pack_remote_shards<use_fp8><<<pack_blocks, 256, 0, root>>>(self, input, rank, piece);
    CHECK(cudaGetLastError());

    // 2. Scatter compressed shards via hardware DMA CE
    for (int step = 1; step < ranks; ++step) {
        const int peer = (rank + step) % ranks;
        CHECK(ship(q8_large_slot_ptr(self, peer), me, q8_large_slot_ptr(peers.ptr[peer], 4 + rank),
                   devices[peer], shard_bytes, root, true, false));
    }
    signal<<<1, ranks, 0, root>>>(peers, rank, scatter_slot, others);
    wait_for<<<1, ranks, 0, root>>>(self, scatter_slot, others);

    // 3. Fused dequant + tree-reduce -> output[own] + pack gather shard
    const int red_blocks = (nblocks * 32 + 255) / 256;
    q8_reduce_and_pack<use_fp8><<<red_blocks, 256, 0, root>>>(self, input, output, rank, piece);
    CHECK(cudaGetLastError());

    // 4. Gather compressed reduced shards via hardware DMA CE
    for (int step = 1; step < ranks; ++step) {
        const int peer = (rank + step) % ranks;
        CHECK(ship(q8_large_slot_ptr(self, 8 + rank), me, q8_large_slot_ptr(peers.ptr[peer], 8 + rank),
                   devices[peer], shard_bytes, root, true, false));
    }
    signal<<<1, ranks, 0, root>>>(peers, rank, gather_slot, others);
    wait_for<<<1, ranks, 0, root>>>(self, gather_slot, others);

    // 5. Unpack 3 remote shards directly into output
    q8_unpack_remote_shards<use_fp8><<<pack_blocks, 256, 0, root>>>(self, output, rank, piece);
    CHECK(cudaGetLastError());
    signal<<<1, ranks, 0, root>>>(peers, rank, 0, all);
    return cudaGetLastError();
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
            begin<<<1, 1, 0, root>>>(self);
            CHECK(cudaGetLastError());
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
    if (threadIdx.x == 0 && atomicInc(&self->v2_retired, gridDim.x - 1) == gridDim.x - 1)
        notify(peers, rank, &Workspace::v2_done, gen);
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
