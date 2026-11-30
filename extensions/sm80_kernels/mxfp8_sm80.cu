// SPDX-License-Identifier: Apache-2.0
// Clean-room SM80+ MXFP8 linear kernels (Marlin unrepack/dequant + single-launch decode GEMM).

#include <cublasLt.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <atomic>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <type_traits>
#include <unordered_map>
#include "sm80_common.cuh"

namespace {

// CUDA ordinals are process-local. Concurrent first callers may repeat this
// read-only query. Only a successful device property is published.
int get_sm_count(int device) {
    static std::atomic<int> sm_counts[16]{};
    const bool cached = device >= 0 && device < 16;
    if (cached) {
        const int count = sm_counts[device].load(std::memory_order_relaxed);
        if (count > 0) return count;
    }
    int count = 0;
    if (cudaDeviceGetAttribute(&count, cudaDevAttrMultiProcessorCount, device) != cudaSuccess || count <= 0) {
        (void)cudaGetLastError();
        return 0;
    }
    if (cached) sm_counts[device].store(count, std::memory_order_relaxed);
    return count;
}

}  // namespace

// ===========================================================================
// Part 1: mxfp8_sm80.cu
// ===========================================================================
namespace hdlab_mxfp8_dequant {

namespace {

// Exact IEEE-754 / OCP FP8 E4M3FN x E8M0 -> BF16 bit-level conversion (ZERO LUT, ZERO FP mul)
__device__ __forceinline__ uint16_t fp8_e4m3_e8m0_to_bf16_bits(uint8_t b, uint32_t e8m0) {
    const uint32_t sign = ((uint32_t)(b & 0x80u)) << 8;
    const uint32_t exp  = (b >> 3) & 0xFu;
    const uint32_t mant = b & 0x7u;

    if (__builtin_expect((exp == 0xFu && mant == 0x7u) || e8m0 == 0xFFu, 0)) {
        return (uint16_t)(sign | 0x7FC0u);
    }
    if (__builtin_expect(exp != 0u, 1)) {
        int bf_exp = (int)exp + (int)e8m0 - 7;
        if (__builtin_expect(bf_exp <= 0, 0)) {
            const int shift = 1 - bf_exp;
            if (shift > 7) return (uint16_t)sign;
            const uint32_t sub = (0x80u | (mant << 4)) >> shift;
            return (uint16_t)(sign | sub);
        }
        if (__builtin_expect(bf_exp >= 255, 0)) return (uint16_t)(sign | 0x7F7Fu);
        return (uint16_t)(sign | ((uint32_t)bf_exp << 7) | (mant << 4));
    }
    if (mant == 0u) {
        return (uint16_t)sign;
    }
    const int lz = __clz(mant) - 29;  // 4..7->0, 2..3->1, 1->2
    const uint32_t norm_m = (mant << (lz + 1)) & 0x7u;
    const int bf_exp = (int)e8m0 - 7 - lz;
    if (bf_exp <= 0) {
        const int shift = 1 - bf_exp;
        if (shift > 7) return (uint16_t)sign;
        const uint32_t sub = (0x80u | (norm_m << 4)) >> shift;
        return (uint16_t)(sign | sub);
    }
    if (bf_exp >= 255) return (uint16_t)(sign | 0x7F7Fu);
    return (uint16_t)(sign | ((uint32_t)bf_exp << 7) | (norm_m << 4));
}

__device__ __forceinline__ uint32_t fp8x2_e8m0_to_bf16x2(uint32_t b0, uint32_t b1, uint32_t e8m0) {
    uint32_t lo = fp8_e4m3_e8m0_to_bf16_bits((uint8_t)b0, e8m0);
    uint32_t hi = fp8_e4m3_e8m0_to_bf16_bits((uint8_t)b1, e8m0);
    return lo | (hi << 16);
}

// ---------------------------------------------------------------------------
// Kernel 1: Raw MXFP8 [N, K] + E8M0 [N, K/32] -> BF16 [N, K]
// ---------------------------------------------------------------------------
__global__ void mxfp8_dequant_bf16_kernel(
    const uint8_t* __restrict__ w_fp8,
    const uint8_t* __restrict__ s_e8m0,
    __nv_bfloat16* __restrict__ out_bf16,
    int N,
    int K) {
    const int chunks_per_row = K >> 4;
    const int total_chunks = N * chunks_per_row;
    const int stride = gridDim.x * blockDim.x;
    const int scale_stride = K >> 5;

    for (int idx = blockIdx.x * blockDim.x + threadIdx.x; idx < total_chunks; idx += stride) {
        const int row = idx / chunks_per_row;
        const int chunk = idx - row * chunks_per_row;
        const int col = chunk << 4;

        const uint4 raw = reinterpret_cast<const uint4*>(w_fp8 + (size_t)row * K + col)[0];
        const uint32_t e8m0 = (uint32_t)s_e8m0[(size_t)row * scale_stride + (chunk >> 1)];

        uint32_t words[4] = {raw.x, raw.y, raw.z, raw.w};
        uint32_t out_u32[8];
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            uint32_t w = words[i];
            out_u32[2 * i]     = fp8x2_e8m0_to_bf16x2(w & 0xFFu, (w >> 8) & 0xFFu, e8m0);
            out_u32[2 * i + 1] = fp8x2_e8m0_to_bf16x2((w >> 16) & 0xFFu, (w >> 24) & 0xFFu, e8m0);
        }

        uint4* dst = reinterpret_cast<uint4*>(out_bf16 + (size_t)row * K + col);
        dst[0] = make_uint4(out_u32[0], out_u32[1], out_u32[2], out_u32[3]);
        dst[1] = make_uint4(out_u32[4], out_u32[5], out_u32[6], out_u32[7]);
    }
}

// ---------------------------------------------------------------------------
// Bank-conflict-free SMEM transpose tile shared by the two Marlin unrepack kernels.
// The [64 N, 32 K] BF16 tile is held as s_tile[64][16] uint32 words (one word = BF16 pair
// (2*kw, 2*kw + 1) = exactly one SMEM bank word), 4096 B with no padding. Word kw of row n
// lives at s_tile[n][kw ^ marlin_tile_swz(n)], so its bank is 16 * (n & 1) + (kw ^ swz(n)).
// With n = n5 n4 n3 n2 n1 n0 (bits), swz(n) = [n5, n1, n3, n2]:
//   - stores: one warp-wide store instruction covers rows 8 * {w, w + 4} + {b .. b + 3} and
//     4 consecutive kw starting at a multiple of 4. n0 picks the bank half, (n5, n1) XOR into
//     kw bits 3:2 (4 distinct values) and kw bits 1:0 run over all 4 values -> 32 distinct banks.
//   - loads: one warp-wide load instruction covers 16 consecutive rows and kw in {j, j + 8}.
//     n0 picks the bank half, (n1, n3, n2) is a bijection of the 8 rows of each parity onto
//     kw bits 2:0 and the {j, j + 8} pair covers bit 3 -> 32 distinct banks.
// (A padded row stride cannot do this: rows n and n + 32 always land on the same bank.)
// ---------------------------------------------------------------------------
__device__ __forceinline__ uint32_t marlin_tile_swz(uint32_t n) {
    return ((n >> 2) & 0x8u) | ((n << 1) & 0x4u) | ((n >> 2) & 0x3u);
}

// Per-row float scale slot: XOR bit 2 with n5 so rows n and n + 32, read by the same warp-wide
// load instruction, sit 4 words apart instead of 32 (= same bank).
__device__ __forceinline__ uint32_t marlin_scale_slot(uint32_t n) {
    return n ^ ((n >> 3) & 0x4u);
}

// ---------------------------------------------------------------------------
// Kernel 2: Direct Marlin-repacked MXFP8 -> BF16 [N, K] (ZERO extra weight VRAM!)
// Marlin 8-bit repacked layout:
//   w_marlin: [padded_k / 16, padded_n * 16] uint8 (stored as [padded_k/16, padded_n*4] int32)
//   s_marlin: [padded_k / 32, padded_n] uint8 (float8_e8m0fnu)
// Each CTA processes one [BN=64, BK=32] output tile (2 Marlin k_tiles x 1024B = 2048B read,
// 64B scale read, 4096B BF16 write) with 128 threads:
//   - 100% coalesced 128-bit HBM reads from w_marlin
//   - Zero-bank-conflict SMEM transpose through the XOR-swizzled s_tile[64][16] (32-bit words)
//   - 100% coalesced 128-bit HBM writes to out_bf16[n0..n0+63, k0..k0+31]
// ---------------------------------------------------------------------------
__global__ void marlin_mxfp8_unrepack_dequant_bf16_kernel(
    const uint8_t* __restrict__ w_marlin,  // [padded_k / 16, padded_n * 16] uint8
    const uint8_t* __restrict__ s_marlin,  // [padded_k / 32, padded_n] uint8
    __nv_bfloat16* __restrict__ out_bf16,  // [out_n, out_k] bf16
    int padded_n,
    int padded_k,
    int out_n,
    int out_k) {
    // 128 threads per CTA, each CTA handles 1 tile [64 N x 32 K]
    __shared__ uint8_t s_e8m0[64];
    __shared__ __align__(16) uint32_t s_tile[64][16];  // XOR-swizzled BF16-pair words (4096 B)

    const int n_tiles = padded_n >> 6;
    const int k_tiles32 = padded_k >> 5;
    const int total_tiles = n_tiles * k_tiles32;
    const int tid = threadIdx.x;  // 0..127

    const size_t w_row_stride = (size_t)padded_n * 16;

    for (int tile_id = blockIdx.x; tile_id < total_tiles; tile_id += gridDim.x) {
        const int nt = tile_id % n_tiles;
        const int kt32 = tile_id / n_tiles;
        const int n0 = nt << 6;
        const int k0 = kt32 << 5;
        if (n0 >= out_n || k0 >= out_k) continue;

        // 1. Load 64 scales for this [64 N, 32 K] block in natural n_local order
        if (tid < 64) {
            const int n_lo = tid & 7;
            const int n_hi = tid >> 3;
            const int swapped_hi = (n_hi & 4) | ((n_hi & 1) << 1) | ((n_hi & 2) >> 1);
            const int s_col = (n_lo << 3) | swapped_hi;
            s_e8m0[tid] = s_marlin[(size_t)kt32 * padded_n + n0 + s_col];
        }
        __syncthreads();

        // 2. Coalesced 128-bit load: 128 threads x 16B = 2048B = 2 Marlin k_tiles (k0..k0+15 and k0+16..k0+31)
        const int half = tid >> 6;       // 0 -> k0..k0+15, 1 -> k0+16..k0+31
        const int chunk = tid & 63;      // 0..63 (each chunk = 16 bytes inside the 1024B tile)
        const int byte_base = chunk << 4;
        const int kt16 = (kt32 << 1) + half;

        const uint4 raw = reinterpret_cast<const uint4*>(
            w_marlin + (size_t)kt16 * w_row_stride + (size_t)nt * 1024 + byte_base)[0];

        // All 16 bytes in a 16-byte aligned chunk share the same n_lo and k_pair!
        // n_lo = (i >> 7) & 7, k_pair = (i >> 5) & 3, n_hi = (i >> 2) & 7, k_sub = i & 3
        const int n_lo = (byte_base >> 7) & 7;
        const int k_pair = (byte_base >> 5) & 3;
        const int n_hi_base = (byte_base >> 2) & 7;  // either 0 or 4
        const int kw_base = (half << 3) + k_pair;    // tile word of BF16 pair (k, k + 1), k = 2 * kw_base

        uint32_t words[4] = {raw.x, raw.y, raw.z, raw.w};
        #pragma unroll
        for (int w_idx = 0; w_idx < 4; ++w_idx) {
            const int n_local = ((n_hi_base + w_idx) << 3) | n_lo;
            const uint32_t e8m0 = (uint32_t)s_e8m0[n_local];
            const uint32_t w = words[w_idx];
            const uint32_t swz = marlin_tile_swz((uint32_t)n_local);
            // Marlin k_sub order: byte 0 -> k, byte 1 -> k + 8, byte 2 -> k + 1, byte 3 -> k + 9,
            // i.e. bytes (0, 2) fill word kw_base and bytes (1, 3) fill word kw_base + 4 (<= 15).
            s_tile[n_local][(uint32_t)kw_base ^ swz] =
                (uint32_t)fp8_e4m3_e8m0_to_bf16_bits((uint8_t)(w & 0xFFu), e8m0) |
                ((uint32_t)fp8_e4m3_e8m0_to_bf16_bits((uint8_t)((w >> 16) & 0xFFu), e8m0) << 16);
            s_tile[n_local][(uint32_t)(kw_base + 4) ^ swz] =
                (uint32_t)fp8_e4m3_e8m0_to_bf16_bits((uint8_t)((w >> 8) & 0xFFu), e8m0) |
                ((uint32_t)fp8_e4m3_e8m0_to_bf16_bits((uint8_t)((w >> 24) & 0xFFu), e8m0) << 16);
        }
        __syncthreads();

        // 3. Coalesced 128-bit HBM store: 128 threads -> 64 rows x 2 halves (16 BF16 = 32B each)
        const int rn = tid >> 1;          // 0..63
        const int kh = (tid & 1) << 4;    // 0 or 16
        const int gn = n0 + rn;
        const int gk = k0 + kh;
        const uint32_t* src = s_tile[rn];
        const uint32_t src_swz = marlin_tile_swz((uint32_t)rn);
        const uint32_t kw0 = (uint32_t)(kh >> 1);  // first tile word of this half: 0 or 8
        __nv_bfloat16* row_dst = out_bf16 + (size_t)gn * out_k + gk;
        if (gn < out_n && gk + 16 <= out_k && ((reinterpret_cast<uintptr_t>(row_dst) & 15u) == 0u)) {
            uint4* dst = reinterpret_cast<uint4*>(row_dst);
            dst[0] = make_uint4(
                src[(kw0 + 0u) ^ src_swz], src[(kw0 + 1u) ^ src_swz],
                src[(kw0 + 2u) ^ src_swz], src[(kw0 + 3u) ^ src_swz]);
            dst[1] = make_uint4(
                src[(kw0 + 4u) ^ src_swz], src[(kw0 + 5u) ^ src_swz],
                src[(kw0 + 6u) ^ src_swz], src[(kw0 + 7u) ^ src_swz]);
        } else if (gn < out_n) {
            for (int j = 0; j < 16 && gk + j < out_k; ++j) {
                const uint32_t pair = src[(kw0 + (uint32_t)(j >> 1)) ^ src_swz];
                reinterpret_cast<uint16_t*>(out_bf16)[(size_t)gn * out_k + gk + j] =
                    (uint16_t)(pair >> ((j & 1) << 4));
            }
        }
        __syncthreads();
    }
}

// Exact FP8 E4M3FN -> float32 (ZERO LUT, branchless bit arithmetic)
__device__ __forceinline__ float fp8_e4m3_to_f32(uint8_t b) {
    const uint32_t sign = ((uint32_t)(b & 0x80u)) << 24;
    const uint32_t exp  = (b >> 3) & 0xFu;
    const uint32_t mant = b & 0x7u;
    if (__builtin_expect(exp != 0u, 1)) {
        const uint32_t f_exp = (exp + 120u) << 23;  // bias 127 - 7 = 120
        return __uint_as_float(sign | f_exp | (mant << 20));
    }
    if (mant == 0u) return __uint_as_float(sign);
    const int lz = __clz(mant) - 29;
    const uint32_t norm_m = (mant << (lz + 1)) & 0x7u;
    const uint32_t f_exp = (uint32_t)(120 - lz) << 23;
    return __uint_as_float(sign | f_exp | (norm_m << 20));
}

// ---------------------------------------------------------------------------
// Kernel 3: Direct Marlin-repacked FP8 + BF16 group scales -> BF16 [N, K]
// Matches MarlinFP8ScaledMMLinearKernel (group_size = 32 or 128, BF16 scales
// permuted by marlin_permute_scales without e8m0 0-2-1-3 swap).
// ---------------------------------------------------------------------------
__global__ void marlin_fp8_bf16scale_unrepack_dequant_bf16_kernel(
    const uint8_t* __restrict__ w_marlin,     // [padded_k / 16, padded_n * 16] uint8
    const __nv_bfloat16* __restrict__ s_bf16, // [padded_k / group_size, padded_n] bf16
    __nv_bfloat16* __restrict__ out_bf16,     // [out_n, out_k] bf16
    int padded_n,
    int padded_k,
    int out_n,
    int out_k,
    int group_size) {
    __shared__ float s_sc[64];                         // indexed by marlin_scale_slot(n_local)
    __shared__ __align__(16) uint32_t s_tile[64][16];  // XOR-swizzled BF16-pair words (4096 B)

    const int n_tiles = padded_n >> 6;
    const int k_tiles32 = padded_k >> 5;
    const int total_tiles = n_tiles * k_tiles32;
    const int tid = threadIdx.x;  // 0..127
    const size_t w_row_stride = (size_t)padded_n * 16;
    const int g_shift = (group_size == 128) ? 2 : 0;  // 32 -> 0, 128 -> 2 (in units of 32)

    for (int tile_id = blockIdx.x; tile_id < total_tiles; tile_id += gridDim.x) {
        const int nt = tile_id % n_tiles;
        const int kt32 = tile_id / n_tiles;
        const int n0 = nt << 6;
        const int k0 = kt32 << 5;
        if (n0 >= out_n || k0 >= out_k) continue;

        // marlin_permute_scales (scale_perm): s_col = (n_lo * 8) + n_hi
        if (tid < 64) {
            const int n_lo = tid & 7;
            const int n_hi = tid >> 3;
            const int s_col = (n_lo << 3) | n_hi;
            const int kg = kt32 >> g_shift;
            s_sc[marlin_scale_slot((uint32_t)tid)] = __bfloat162float(s_bf16[(size_t)kg * padded_n + n0 + s_col]);
        }
        __syncthreads();

        const int half = tid >> 6;
        const int chunk = tid & 63;
        const int byte_base = chunk << 4;
        const int kt16 = (kt32 << 1) + half;

        const uint4 raw = reinterpret_cast<const uint4*>(
            w_marlin + (size_t)kt16 * w_row_stride + (size_t)nt * 1024 + byte_base)[0];

        const int n_lo = (byte_base >> 7) & 7;
        const int k_pair = (byte_base >> 5) & 3;
        const int n_hi_base = (byte_base >> 2) & 7;
        const int kw_base = (half << 3) + k_pair;    // tile word of BF16 pair (k, k + 1), k = 2 * kw_base

        uint32_t words[4] = {raw.x, raw.y, raw.z, raw.w};
        #pragma unroll
        for (int w_idx = 0; w_idx < 4; ++w_idx) {
            const int n_local = ((n_hi_base + w_idx) << 3) | n_lo;
            const float sc = s_sc[marlin_scale_slot((uint32_t)n_local)];
            const uint32_t w = words[w_idx];
            const uint32_t swz = marlin_tile_swz((uint32_t)n_local);
            // Marlin k_sub order: byte 0 -> k, byte 1 -> k + 8, byte 2 -> k + 1, byte 3 -> k + 9,
            // i.e. bytes (0, 2) fill word kw_base and bytes (1, 3) fill word kw_base + 4 (<= 15).
            s_tile[n_local][(uint32_t)kw_base ^ swz] =
                (uint32_t)__bfloat16_as_ushort(__float2bfloat16_rn(fp8_e4m3_to_f32((uint8_t)(w & 0xFFu)) * sc)) |
                ((uint32_t)__bfloat16_as_ushort(__float2bfloat16_rn(fp8_e4m3_to_f32((uint8_t)((w >> 16) & 0xFFu)) * sc)) << 16);
            s_tile[n_local][(uint32_t)(kw_base + 4) ^ swz] =
                (uint32_t)__bfloat16_as_ushort(__float2bfloat16_rn(fp8_e4m3_to_f32((uint8_t)((w >> 8) & 0xFFu)) * sc)) |
                ((uint32_t)__bfloat16_as_ushort(__float2bfloat16_rn(fp8_e4m3_to_f32((uint8_t)((w >> 24) & 0xFFu)) * sc)) << 16);
        }
        __syncthreads();

        const int rn = tid >> 1;
        const int kh = (tid & 1) << 4;
        const int gn = n0 + rn;
        const int gk = k0 + kh;
        const uint32_t* src = s_tile[rn];
        const uint32_t src_swz = marlin_tile_swz((uint32_t)rn);
        const uint32_t kw0 = (uint32_t)(kh >> 1);  // first tile word of this half: 0 or 8
        __nv_bfloat16* row_dst = out_bf16 + (size_t)gn * out_k + gk;
        if (gn < out_n && gk + 16 <= out_k && ((reinterpret_cast<uintptr_t>(row_dst) & 15u) == 0u)) {
            uint4* dst = reinterpret_cast<uint4*>(row_dst);
            dst[0] = make_uint4(
                src[(kw0 + 0u) ^ src_swz], src[(kw0 + 1u) ^ src_swz],
                src[(kw0 + 2u) ^ src_swz], src[(kw0 + 3u) ^ src_swz]);
            dst[1] = make_uint4(
                src[(kw0 + 4u) ^ src_swz], src[(kw0 + 5u) ^ src_swz],
                src[(kw0 + 6u) ^ src_swz], src[(kw0 + 7u) ^ src_swz]);
        } else if (gn < out_n) {
            for (int j = 0; j < 16 && gk + j < out_k; ++j) {
                const uint32_t pair = src[(kw0 + (uint32_t)(j >> 1)) ^ src_swz];
                reinterpret_cast<uint16_t*>(out_bf16)[(size_t)gn * out_k + gk + j] =
                    (uint16_t)(pair >> ((j & 1) << 4));
            }
        }
        __syncthreads();
    }
}

static int get_aligned_sm_count(int device) {
    const int sm = get_sm_count(device);
    return sm >= 16 ? sm - sm % 4 : sm;
}

// ---------------------------------------------------------------------------
// Per-device cached cublasLtMatmul BF16 NT auto-tuner for high-M prefill.
// Avoids PyTorch/cuBLAS default heuristic wave-quantization losses on SM80
// GPUs with asymmetric SM counts (e.g. 108/110/126 SMs -> +14% to +37% at M=1536).
// ---------------------------------------------------------------------------
struct LtShapeKey {
    int m, n, k;
    bool operator==(const LtShapeKey& o) const {
        return m == o.m && n == o.n && k == o.k;
    }
};

struct LtShapeHash {
    size_t operator()(const LtShapeKey& s) const {
        return (static_cast<size_t>(s.m) * 1315423911ULL) ^
               (static_cast<size_t>(s.n) * 2654435761ULL) ^
               static_cast<size_t>(s.k);
    }
};

struct LtPlan {
    cublasLtMatmulDesc_t op = nullptr;
    cublasLtMatrixLayout_t b_desc = nullptr;
    cublasLtMatrixLayout_t a_desc = nullptr;
    cublasLtMatrixLayout_t c_desc = nullptr;
    cublasLtMatmulAlgo_t algo{};
    size_t ws_needed = 0;
    bool ok = false;
};

struct LtDevState {
    std::mutex mu;
    cublasLtHandle_t handle = nullptr;
    void* workspace = nullptr;
    size_t ws_bytes = 0;
    bool init_done = false;
    std::unordered_map<LtShapeKey, LtPlan, LtShapeHash> cache;
};

static LtDevState g_lt_devs[16];

}  // namespace

extern "C" {

// Computes row-major C[M, N] = A[M, K] @ B[N, K]^T in BF16 (FP32 accumulate)
// using per-(device, M, N, K) auto-tuned cublasLtMatmul heuristic plans.
// Uses at most 256 KiB per-device workspace (0 extra VRAM if allocation fails).
int sm80_bf16_gemm_lt_nt(
    const void* a_bf16,
    const void* b_bf16,
    void* c_bf16,
    int M,
    int N,
    int K,
    cudaStream_t stream) {
    if (M <= 0 || N <= 0 || K <= 0 || (N & 7) != 0 || (K & 7) != 0) return -1;
    if (((reinterpret_cast<uintptr_t>(a_bf16) |
          reinterpret_cast<uintptr_t>(b_bf16) |
          reinterpret_cast<uintptr_t>(c_bf16)) & 15u) != 0u) {
        return -2;
    }
    int dev = -1;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 16) return -3;

    LtDevState& st = g_lt_devs[dev];
    LtPlan plan{};
    cublasLtHandle_t handle = nullptr;
    void* ws = nullptr;
    size_t ws_bytes = 0;
    bool need_tune = false;

    {
        std::lock_guard<std::mutex> lock(st.mu);
        if (!st.init_done) {
            st.init_done = true;
            if (cublasLtCreate(&st.handle) != CUBLAS_STATUS_SUCCESS) {
                st.handle = nullptr;
            } else {
                constexpr size_t kWsBytes = 256 * 1024;
                if (cudaMalloc(&st.workspace, kWsBytes) == cudaSuccess) {
                    st.ws_bytes = kWsBytes;
                } else {
                    (void)cudaGetLastError();
                    st.workspace = nullptr;
                    st.ws_bytes = 0;
                }
            }
        }
        handle = st.handle;
        ws = st.workspace;
        ws_bytes = st.ws_bytes;
        if (handle == nullptr) return -4;

        LtShapeKey key{M, N, K};
        auto it = st.cache.find(key);
        if (it != st.cache.end()) {
            plan = it->second;
            if (!plan.ok) return -5;
        } else {
            need_tune = true;
        }
    }

    const float alpha = 1.0f;
    const float beta = 0.0f;

    if (need_tune) {
        cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
        if (cudaStreamIsCapturing(stream, &cap) == cudaSuccess &&
            cap != cudaStreamCaptureStatusNone) {
            return -6;
        }

        LtPlan new_plan{};
        cublasLtMatmulPreference_t pref = nullptr;
        cublasOperation_t trans_b = CUBLAS_OP_T;
        cublasOperation_t trans_a = CUBLAS_OP_N;
        bool desc_ok =
            cublasLtMatmulDescCreate(&new_plan.op, CUBLAS_COMPUTE_32F, CUDA_R_32F) == CUBLAS_STATUS_SUCCESS &&
            cublasLtMatmulDescSetAttribute(new_plan.op, CUBLASLT_MATMUL_DESC_TRANSA, &trans_b, sizeof(trans_b)) == CUBLAS_STATUS_SUCCESS &&
            cublasLtMatmulDescSetAttribute(new_plan.op, CUBLASLT_MATMUL_DESC_TRANSB, &trans_a, sizeof(trans_a)) == CUBLAS_STATUS_SUCCESS &&
            cublasLtMatrixLayoutCreate(&new_plan.b_desc, CUDA_R_16BF, K, N, K) == CUBLAS_STATUS_SUCCESS &&
            cublasLtMatrixLayoutCreate(&new_plan.a_desc, CUDA_R_16BF, K, M, K) == CUBLAS_STATUS_SUCCESS &&
            cublasLtMatrixLayoutCreate(&new_plan.c_desc, CUDA_R_16BF, N, M, N) == CUBLAS_STATUS_SUCCESS &&
            cublasLtMatmulPreferenceCreate(&pref) == CUBLAS_STATUS_SUCCESS &&
            cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ws_bytes, sizeof(ws_bytes)) == CUBLAS_STATUS_SUCCESS;

        int returned = 0;
        cublasLtMatmulHeuristicResult_t results[16];
        if (desc_ok) {
            if (cublasLtMatmulAlgoGetHeuristic(
                    handle, new_plan.op, new_plan.b_desc, new_plan.a_desc,
                    new_plan.c_desc, new_plan.c_desc, pref, 16, results, &returned) != CUBLAS_STATUS_SUCCESS) {
                returned = 0;
            }
        }
        if (pref != nullptr) cublasLtMatmulPreferenceDestroy(pref);

        int best_idx = -1;
        if (returned == 1 && results[0].state == CUBLAS_STATUS_SUCCESS) {
            best_idx = 0;
        } else if (returned > 1) {
            cudaEvent_t ev0 = nullptr, ev1 = nullptr;
            if (cudaEventCreate(&ev0) == cudaSuccess && cudaEventCreate(&ev1) == cudaSuccess) {
                float best_ms = 1.0e30f;
                for (int i = 0; i < returned; ++i) {
                    if (results[i].state != CUBLAS_STATUS_SUCCESS) continue;
                    if (results[i].workspaceSize > ws_bytes) continue;
                    void* run_ws = (results[i].workspaceSize > 0) ? ws : nullptr;
                    size_t run_ws_b = (results[i].workspaceSize > 0) ? ws_bytes : 0;
                    if (cublasLtMatmul(handle, new_plan.op, &alpha,
                                       b_bf16, new_plan.b_desc,
                                       a_bf16, new_plan.a_desc,
                                       &beta,
                                       c_bf16, new_plan.c_desc,
                                       c_bf16, new_plan.c_desc,
                                       &results[i].algo, run_ws, run_ws_b, stream) != CUBLAS_STATUS_SUCCESS) {
                        continue;
                    }
                    cudaEventRecord(ev0, stream);
                    bool iter_ok = true;
                    for (int it = 0; it < 3; ++it) {
                        if (cublasLtMatmul(handle, new_plan.op, &alpha,
                                           b_bf16, new_plan.b_desc,
                                           a_bf16, new_plan.a_desc,
                                           &beta,
                                           c_bf16, new_plan.c_desc,
                                           c_bf16, new_plan.c_desc,
                                           &results[i].algo, run_ws, run_ws_b, stream) != CUBLAS_STATUS_SUCCESS) {
                            iter_ok = false;
                            break;
                        }
                    }
                    if (!iter_ok) continue;
                    cudaEventRecord(ev1, stream);
                    if (cudaEventSynchronize(ev1) != cudaSuccess) {
                        (void)cudaGetLastError();
                        continue;
                    }
                    float ms = 0.0f;
                    if (cudaEventElapsedTime(&ms, ev0, ev1) == cudaSuccess && ms < best_ms) {
                        best_ms = ms;
                        best_idx = i;
                    }
                }
            }
            if (ev0 != nullptr) cudaEventDestroy(ev0);
            if (ev1 != nullptr) cudaEventDestroy(ev1);
        }

        if (best_idx >= 0) {
            new_plan.algo = results[best_idx].algo;
            new_plan.ws_needed = results[best_idx].workspaceSize;
            new_plan.ok = true;
            std::lock_guard<std::mutex> lock(st.mu);
            LtShapeKey key{M, N, K};
            auto [it, inserted] = st.cache.emplace(key, new_plan);
            if (!inserted) {
                // Another thread raced us; destroy our duplicate descriptors and use cached plan
                cublasLtMatrixLayoutDestroy(new_plan.c_desc);
                cublasLtMatrixLayoutDestroy(new_plan.a_desc);
                cublasLtMatrixLayoutDestroy(new_plan.b_desc);
                cublasLtMatmulDescDestroy(new_plan.op);
                plan = it->second;
            } else {
                plan = new_plan;
            }
        } else {
            if (new_plan.c_desc) cublasLtMatrixLayoutDestroy(new_plan.c_desc);
            if (new_plan.a_desc) cublasLtMatrixLayoutDestroy(new_plan.a_desc);
            if (new_plan.b_desc) cublasLtMatrixLayoutDestroy(new_plan.b_desc);
            if (new_plan.op) cublasLtMatmulDescDestroy(new_plan.op);
            return -7;
        }
    }

    void* run_ws = (plan.ws_needed > 0) ? ws : nullptr;
    size_t run_ws_b = (plan.ws_needed > 0) ? ws_bytes : 0;
    cublasStatus_t rc = cublasLtMatmul(
        handle, plan.op, &alpha,
        b_bf16, plan.b_desc,
        a_bf16, plan.a_desc,
        &beta,
        c_bf16, plan.c_desc,
        c_bf16, plan.c_desc,
        &plan.algo, run_ws, run_ws_b, stream);
    return (rc == CUBLAS_STATUS_SUCCESS) ? 0 : -8;
}

int sm80_aligned_sm_count(int device) {
    return get_aligned_sm_count(device);
}

int sm80_mxfp8_dequant_bf16(
    const void* w_fp8,
    const void* s_e8m0,
    void* out_bf16,
    int N,
    int K,
    cudaStream_t stream) {
    if (N <= 0 || K <= 0 || (K & 31) != 0) return -1;
    int dev = -1;
    if (cudaGetDevice(&dev) != cudaSuccess) return -3;
    const int sm = get_aligned_sm_count(dev);
    if (sm <= 0) return -3;
    const int total_chunks = N * (K >> 4);
    const int threads = 256;
    const int blocks = min(sm * 8, (total_chunks + threads - 1) / threads);
    mxfp8_dequant_bf16_kernel<<<blocks, threads, 0, stream>>>(
        reinterpret_cast<const uint8_t*>(w_fp8),
        reinterpret_cast<const uint8_t*>(s_e8m0),
        reinterpret_cast<__nv_bfloat16*>(out_bf16),
        N, K);
    return (int)cudaGetLastError();
}

int sm80_marlin_mxfp8_unrepack_dequant_bf16(
    const void* w_marlin,
    const void* s_marlin,
    void* out_bf16,
    int padded_n,
    int padded_k,
    int out_n,
    int out_k,
    cudaStream_t stream) {
    if (padded_n <= 0 || padded_k <= 0 || (padded_n & 63) != 0 || (padded_k & 31) != 0) return -1;
    int dev = -1;
    if (cudaGetDevice(&dev) != cudaSuccess) return -3;
    const int sm = get_aligned_sm_count(dev);
    if (sm <= 0) return -3;
    const int total_tiles = (padded_n >> 6) * (padded_k >> 5);
    const int blocks = min(sm * 16, total_tiles);
    marlin_mxfp8_unrepack_dequant_bf16_kernel<<<blocks, 128, 0, stream>>>(
        reinterpret_cast<const uint8_t*>(w_marlin),
        reinterpret_cast<const uint8_t*>(s_marlin),
        reinterpret_cast<__nv_bfloat16*>(out_bf16),
        padded_n, padded_k, out_n, out_k);
    return (int)cudaGetLastError();
}

int sm80_marlin_fp8_bf16scale_unrepack_dequant_bf16(
    const void* w_marlin,
    const void* s_bf16,
    void* out_bf16,
    int padded_n,
    int padded_k,
    int out_n,
    int out_k,
    int group_size,
    cudaStream_t stream) {
    if (padded_n <= 0 || padded_k <= 0 || (padded_n & 63) != 0 || (padded_k & 31) != 0) return -1;
    if (group_size != 32 && group_size != 128) return -2;
    int dev = -1;
    if (cudaGetDevice(&dev) != cudaSuccess) return -3;
    const int sm = get_aligned_sm_count(dev);
    if (sm <= 0) return -3;
    const int total_tiles = (padded_n >> 6) * (padded_k >> 5);
    const int blocks = min(sm * 16, total_tiles);
    marlin_fp8_bf16scale_unrepack_dequant_bf16_kernel<<<blocks, 128, 0, stream>>>(
        reinterpret_cast<const uint8_t*>(w_marlin),
        reinterpret_cast<const __nv_bfloat16*>(s_bf16),
        reinterpret_cast<__nv_bfloat16*>(out_bf16),
        padded_n, padded_k, out_n, out_k, group_size);
    return (int)cudaGetLastError();
}

}  // extern "C"

}  // namespace hdlab_mxfp8_dequant

// ===========================================================================
// Part 2: mxfp8_decode_sm80.cu
// ===========================================================================
namespace hdlab_mxfp8_decode {

namespace {

constexpr int ENGRAM_K = 6144;
constexpr int ENGRAM_N = 25600;

// ---------------------------------------------------------------------------
// SM80 PTX Intrinsics
// ---------------------------------------------------------------------------
__device__ __forceinline__ uint32_t smem_u32(const void* ptr) {
    return static_cast<uint32_t>(__cvta_generic_to_shared(ptr));
}

__device__ __forceinline__ void cp_async_cg_16(
    uint32_t smem_addr, const void* gmem_ptr, int src_bytes) {
    asm volatile(
        "cp.async.cg.shared.global.L2::128B [%0], [%1], 16, %2;\n"
        :
        : "r"(smem_addr), "l"(gmem_ptr), "r"(src_bytes));
}

__device__ __forceinline__ void cp_async_cg_16_full(
    uint32_t smem_addr, const void* gmem_ptr) {
    asm volatile(
        "cp.async.cg.shared.global.L2::128B [%0], [%1], 16;\n"
        :
        : "r"(smem_addr), "l"(gmem_ptr));
}

__device__ __forceinline__ void cp_async_commit() {
    asm volatile("cp.async.commit_group;\n" ::: "memory");
}

template <int N>
__device__ __forceinline__ void cp_async_wait() {
    asm volatile("cp.async.wait_group %0;\n" : : "n"(N) : "memory");
}

__device__ __forceinline__ void ldmatrix_x4(
    uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, uint32_t smem_addr) {
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
        : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
        : "r"(smem_addr));
}

__device__ __forceinline__ void mma_m16n8k16_bf16(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

__device__ __forceinline__ uint32_t lop3_ea(uint32_t a, uint32_t b, uint32_t c) {
    uint32_t r;
    asm("lop3.b32 %0, %1, %2, %3, 0xEA;" : "=r"(r) : "r"(a), "r"(b), "r"(c));
    return r;
}

__device__ __forceinline__ uint32_t pack_bf16x2(float lo, float hi) {
    __nv_bfloat162 v = __floats2bfloat162_rn(lo, hi);
    return *reinterpret_cast<const uint32_t*>(&v);
}

__device__ __forceinline__ float4 ldcg_f4(const float4* ptr) {
    float4 v;
    asm volatile(
        "ld.global.cg.v4.f32 {%0, %1, %2, %3}, [%4];\n"
        : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w)
        : "l"(ptr) : "memory");
    return v;
}

__device__ __forceinline__ void stcg_f2(float2* ptr, float a, float b) {
    asm volatile(
        "st.global.cg.v2.f32 [%0], {%1, %2};\n"
        :
        : "l"(ptr), "f"(a), "f"(b) : "memory");
}

// ---------------------------------------------------------------------------
// FP8 E4M3FN x E8M0 -> BF16x2 Dequantization (Marlin 8-bit word order)
// ---------------------------------------------------------------------------
__device__ __forceinline__ bool sc_word_has_hi(uint32_t sc_word) {
    const uint32_t msb = sc_word & 0x80808080u;
    return ((((sc_word & 0x7F7F7F7Fu) + 0x79797979u) & msb) != 0u);
}

__device__ __forceinline__ uint32_t e8m0_fast_mul_bf16x2(uint32_t e) {
    const uint32_t s = (e + 120u) << 7;
    return s | (s << 16);
}

template <int BYTE>
__device__ __forceinline__ uint32_t broadcast_scale(uint32_t biased) {
    return __byte_perm(biased, 0u, 0x4040 + BYTE * 0x0101) << 7;
}

__device__ __forceinline__ uint32_t e8m0_safe_mul_bf16x2(uint32_t e) {
    const uint32_t s = ((e <= 134u) ? (e + 120u) : 247u) << 7;
    return s | (s << 16);
}

__device__ __forceinline__ void apply_hi_e8m0(uint32_t& b0, uint32_t& b1, uint32_t e) {
    if (e > 134u) {
        const uint32_t sc2 = (e << 7) | (e << 23);
        const uint32_t nz = 0x80008000u;
        asm("fma.rn.bf16x2 %0, %1, %2, %3;" : "+r"(b0) : "r"(b0), "r"(sc2), "r"(nz));
        asm("fma.rn.bf16x2 %0, %1, %2, %3;" : "+r"(b1) : "r"(b1), "r"(sc2), "r"(nz));
    }
}

__device__ __forceinline__ void unpack_marlin_fp8_u32(
    uint32_t w, uint32_t sc_bf16x2, uint32_t& b0, uint32_t& b1) {
    const uint32_t s0 = w << 8;
    const uint32_t m0 = (w << 4) & 0x07F007F0u;
    b0 = lop3_ea(s0, 0x80008000u, m0);

    const uint32_t m1 = (w >> 4) & 0x07F007F0u;
    b1 = lop3_ea(w, 0x80008000u, m1);

    const uint32_t nz = 0x80008000u;
    asm("fma.rn.bf16x2 %0, %1, %2, %3;" : "+r"(b0) : "r"(b0), "r"(sc_bf16x2), "r"(nz));
    asm("fma.rn.bf16x2 %0, %1, %2, %3;" : "+r"(b1) : "r"(b1), "r"(sc_bf16x2), "r"(nz));
}

// ---------------------------------------------------------------------------
// Workspace Layout Helpers
// ---------------------------------------------------------------------------
constexpr size_t MAX_COUNTER_BYTES = 64u * 1024u;  // 16384 tiles

static inline size_t align_up_256(size_t n) {
    return (n + 255u) & ~static_cast<size_t>(255u);
}

static inline size_t compute_workspace_bytes(int max_m, int max_padded_n) {
    const int max_sk = 16;
    const size_t padded_m = align_up_256(static_cast<size_t>(max_m));
    const size_t bytes_per_column = max_sk * padded_m * sizeof(float);
    constexpr size_t cap = 64u * 1024u * 1024u;
    return MAX_COUNTER_BYTES + (static_cast<size_t>(max_padded_n) > cap / bytes_per_column
        ? cap : max_padded_n * bytes_per_column);
}

static int bounded_splits(void* workspace, int requested, int k_units, size_t tiles,
                          int tile_floats, int m, int padded_n) {
    if (!workspace || requested <= 1 || tiles > MAX_COUNTER_BYTES / sizeof(unsigned)) return 1;
    const size_t available = compute_workspace_bytes(m, padded_n) - MAX_COUNTER_BYTES;
    const size_t slice_bytes = tiles * tile_floats * sizeof(float);
    return max(1, min(min(requested, k_units), static_cast<int>(available / slice_bytes)));
}

static bool asymmetric_sm_partition(int sm) {
    return sm == 108 || sm == 110 || sm == 126 || sm == 128;
}

struct WaveConfig {
    int sm = 0;
    bool tune = false;
};

static bool asym_wave_enabled(int sm) {
    static const bool enabled = [] {
        const char* value = std::getenv("HDLAB_MXFP8_ASYM_WAVE");
        return value && std::strcmp(value, "1") == 0;
    }();
    return enabled && asymmetric_sm_partition(sm);
}

// Kernel instantiations have fixed thread and dynamic shared-memory sizes.
// Query after configuring opt-in shared memory, and retry failed lookups.
template <auto Kernel>
static int resident_wave(int sm, int threads, int smem) {
    static std::atomic<int> blocks_per_sm[16]{};
    int dev = 0;
    int blocks = 0;
    if (cudaGetDevice(&dev) == cudaSuccess) {
        const bool cached = dev >= 0 && dev < 16;
        if (cached) blocks = blocks_per_sm[dev].load(std::memory_order_relaxed);
        if (blocks > 0) return sm * blocks;
        if (cudaOccupancyMaxActiveBlocksPerMultiprocessor(&blocks, Kernel, threads, smem)
                == cudaSuccess && blocks > 0) {
            if (cached) blocks_per_sm[dev].store(blocks, std::memory_order_relaxed);
            return sm * blocks;
        }
    }
    (void)cudaGetLastError();
    return 0;
}

static int choose_split_k(int num_tiles, int total_k_tiles, int sm_count, int min_kt_per_cta, int wave_ctas) {
    if (total_k_tiles <= min_kt_per_cta) return 1;
    const int target_ctas = 2 * (wave_ctas > 0 ? wave_ctas : sm_count);
    if (num_tiles >= target_ctas) return 1;
    if (wave_ctas > 0) {
        // K remainders are distributed over the first splits by the kernel.
        return min(target_ctas / num_tiles, total_k_tiles / min_kt_per_cta);
    }
    int sk = (target_ctas + num_tiles - 1) / num_tiles;
    const int max_sk = total_k_tiles / min_kt_per_cta;
    if (sk > max_sk) sk = max_sk;
    if (sk < 1) sk = 1;
    if (sk > 1 && (total_k_tiles % sk) != 0) {
        for (int delta = 1; delta <= 2; ++delta) {
            if (sk + delta <= max_sk && (total_k_tiles % (sk + delta)) == 0) {
                sk = sk + delta;
                break;
            }
            if (sk - delta >= 2 && (total_k_tiles % (sk - delta)) == 0) {
                sk = sk - delta;
                break;
            }
        }
    }
    return sk;
}

static int trim_split_tail(int splits, size_t tiles, int k_units, size_t wave) {
    if (splits <= 1 || wave == 0) return splits;
    const size_t blocks = tiles * splits;
    const size_t tail = blocks % wave;
    if (blocks <= wave || tail == 0 || tail * 4 > wave)
        return splits;
    const int shorter = static_cast<int>((blocks - tail) / tiles);
    if (shorter < 1) return splits;
    const size_t waves = (blocks + wave - 1) / wave;
    const size_t shorter_waves = (tiles * shorter + wave - 1) / wave;
    const size_t shorter_depth = shorter_waves * ((k_units + shorter - 1) / shorter);
    const size_t original_depth = waves * ((k_units + splits - 1) / splits);
    return shorter_depth < original_depth ? shorter : splits;
}

template <typename KernelT>
static int ensure_dynamic_smem(KernelT kernel, int smem_bytes, bool (&configured)[16]) {
    if (smem_bytes <= 48 * 1024) return 0;
    int dev = 0;
    cudaGetDevice(&dev);
    const bool cached_device = dev >= 0 && dev < 16;
    if (!cached_device || !configured[dev]) {
        cudaError_t err = cudaFuncSetAttribute(
            kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, smem_bytes);
        if (err != cudaSuccess) return static_cast<int>(err);
        if (cached_device) configured[dev] = true;
    }
    return 0;
}

// ---------------------------------------------------------------------------
// Unified Direct Marlin MXFP8 Decode Kernel (Hoisted Fast Path + Linear B)
// ---------------------------------------------------------------------------
// Every producer fences its own .cg stores before thread zero signals. atomicInc
// wraps on the last ticket; only that CTA reads the partials (bypassing L1).
__device__ __forceinline__ bool retire_tile(unsigned* counter, unsigned splits) {
    __shared__ unsigned last;
    __threadfence();
    __syncthreads();
    if (threadIdx.x == 0) last = atomicInc(counter, splits - 1) == splits - 1;
    __syncthreads();
    return last != 0;
}

template <int BM, int BN, int THREADS>
__device__ __forceinline__ void reduce_partials(
    const float* tile_partials, const __nv_bfloat16* bias, __nv_bfloat16* C,
    int m0, int n0, int valid_rows, int size_n, int split_k) {
    constexpr int SLICE_FLOATS = BM * BN;
    const int tid = threadIdx.x;
    constexpr int VEC_COLS = BN / 4;
    const int total_vecs = valid_rows * VEC_COLS;
    for (int idx = tid; idx < total_vecs; idx += THREADS) {
        const int r_loc = idx / VEC_COLS;
        const int vc    = idx - r_loc * VEC_COLS;
        const int off_f4 = r_loc * VEC_COLS + vc;
        float4 sum = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        for (int ks = 0; ks < split_k; ++ks) {
            const float4* ptr = reinterpret_cast<const float4*>(
                tile_partials + static_cast<size_t>(ks) * SLICE_FLOATS) + off_f4;
            const float4 v = ldcg_f4(ptr);
            sum.x += v.x;
            sum.y += v.y;
            sum.z += v.z;
            sum.w += v.w;
        }
        const int row = m0 + r_loc;
        const int col = n0 + (vc << 2);
        if (col + 3 < size_n) {
            float b0 = 0.0f, b1 = 0.0f, b2 = 0.0f, b3 = 0.0f;
            if (bias != nullptr) {
                b0 = __bfloat162float(bias[col + 0]);
                b1 = __bfloat162float(bias[col + 1]);
                b2 = __bfloat162float(bias[col + 2]);
                b3 = __bfloat162float(bias[col + 3]);
            }
            const uint32_t p0 = pack_bf16x2(sum.x + b0, sum.y + b1);
            const uint32_t p1 = pack_bf16x2(sum.z + b2, sum.w + b3);
            *reinterpret_cast<uint2*>(C + static_cast<size_t>(row) * size_n + col) = make_uint2(p0, p1);
        } else {
            const float vals[4] = {sum.x, sum.y, sum.z, sum.w};
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                if (col + j < size_n) {
                    const float bj = (bias != nullptr) ? __bfloat162float(bias[col + j]) : 0.0f;
                    C[static_cast<size_t>(row) * size_n + col + j] = __float2bfloat16_rn(vals[j] + bj);
                }
            }
        }
    }
}

template <int BM, int BN, int WARPS_M, int WARPS_N, int WARPS_K, int STAGES, int MIN_BLKS,
          bool K_ALIGNED, int FIXED_K = 0, int FIXED_N = 0, int BK = 64, bool CHECK_SCALE_TILE = false>
__global__ __launch_bounds__(WARPS_M * WARPS_N * WARPS_K * 32, MIN_BLKS)
void mxfp8_decode_gemm_kernel(
    const __nv_bfloat16* __restrict__ A,
    const uint4* __restrict__ B_marlin,
    const uint8_t* __restrict__ S_marlin,
    const __nv_bfloat16* __restrict__ bias,
    __nv_bfloat16* __restrict__ C,
    int32_t* __restrict__ ws_counters,
    float* __restrict__ ws_partials,
    int size_m,
    int size_n,
    int size_k,
    int padded_n,
    int padded_k,
    int split_k) {
    if constexpr (FIXED_K != 0) {
        size_k = padded_k = FIXED_K;
        size_n = padded_n = FIXED_N;
        split_k = 1;
    }
    static_assert(BK == 32 || BK == 64, "K stages cover one or two scale groups");
    static_assert(BK % (16 * WARPS_K) == 0, "Each K warp needs a whole MMA step");
    static_assert(!CHECK_SCALE_TILE || (FIXED_K == ENGRAM_K && FIXED_N == ENGRAM_N), "Scale preflight requires the fixed Engram strides");
    static_assert(BN == WARPS_N * 32, "Each N-warp owns 32 columns");
    static_assert(BM % (WARPS_M * 16) == 0, "BM must be divisible by WARPS_M * 16");
    static_assert(WARPS_K == 1 || WARPS_K == 2 || WARPS_K == 4, "WARPS_K must be 1, 2, or 4");

    constexpr int NUM_WARPS = WARPS_M * WARPS_N * WARPS_K;
    constexpr int THREADS = NUM_WARPS * 32;
    constexpr int WM_TILES = (BM / WARPS_M) / 16;
    constexpr int N_MARLIN_BLKS = BN < 64 ? 1 : BN / 64;

    const int num_m_blks = (size_m + BM - 1) / BM;
    const int tile_id = blockIdx.x;
    const int k_slice = blockIdx.y;
    const int m_blk = tile_id % num_m_blks;
    const int n_blk = tile_id / num_m_blks;

    const int total_k_tiles = padded_k / BK;
    const int base_kt = total_k_tiles / split_k;
    const int rem_kt  = total_k_tiles - base_kt * split_k;
    const int kt_start = k_slice * base_kt + min(k_slice, rem_kt);
    const int my_k_tiles = base_kt + ((k_slice < rem_kt) ? 1 : 0);
    if (my_k_tiles <= 0) return;

    constexpr int A_STAGE_BYTES = BM * BK * 2;
    constexpr int B_STAGE_U4    = (BK / 16) * N_MARLIN_BLKS * 64;
    constexpr int B_STAGE_BYTES = B_STAGE_U4 * 16;
    constexpr int S_STAGE_BYTES = (BK / 32) * N_MARLIN_BLKS * 64;

    extern __shared__ uint8_t smem_raw[];
    uint16_t* s_A_base = reinterpret_cast<uint16_t*>(smem_raw);
    uint4*    s_B_base = reinterpret_cast<uint4*>(smem_raw + STAGES * A_STAGE_BYTES);
    uint8_t*  s_S_base = smem_raw + STAGES * (A_STAGE_BYTES + B_STAGE_BYTES);

    const int tid     = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane    = tid & 31;

    const int m0 = m_blk * BM;
    const int n0 = n_blk * BN;
    const int nt64_base = BN == 32 ? n_blk / 2 : n_blk * N_MARLIN_BLKS;

    const size_t w_row_stride_u4 = static_cast<size_t>(padded_n);
    const size_t w_tile_stride_u4 = w_row_stride_u4 * (BK / 16);
    const size_t s_row_stride_u8 = static_cast<size_t>(padded_n);
    const size_t s_tile_stride_u8 = s_row_stride_u8 * (BK / 32);

    // Dead rows have no DMA descriptor; their ldmatrix lanes alias the last live row.
    constexpr int A_CHUNKS = BM * (BK / 8);
    constexpr int A_ITERS  = (A_CHUNKS + THREADS - 1) / THREADS;
    const __nv_bfloat16* a_ptrs[A_ITERS];
    uint32_t a_dsts[A_ITERS];
    bool a_valid[A_ITERS];
    int a_c8_arr[A_ITERS];
    #pragma unroll
    for (int it = 0; it < A_ITERS; ++it) {
        const int idx = it * THREADS + tid;
        if (idx < A_CHUNKS) {
            const int r  = idx / (BK / 8);
            const int c8 = idx % (BK / 8);
            const int sw = c8 ^ (r % (BK / 8));
            const int gm = m0 + r;
            a_valid[it] = gm < size_m;
            a_c8_arr[it] = c8;
            a_dsts[it] = smem_u32(s_A_base + r * BK + (sw << 3));
            a_ptrs[it] = A + static_cast<size_t>(min(gm, size_m - 1)) * size_k + (kt_start * BK) + (c8 << 3);
        } else {
            a_valid[it] = false;
            a_c8_arr[it] = 0;
            a_ptrs[it] = nullptr;
            a_dsts[it] = 0;
        }
    }

    // Coalesced global loads; the shared-memory half-sector swizzle is undone at LDS.
    constexpr int B_ITERS = (B_STAGE_U4 + THREADS - 1) / THREADS;
    const uint4* b_ptrs[B_ITERS];
    uint32_t b_dsts[B_ITERS];
    #pragma unroll
    for (int it = 0; it < B_ITERS; ++it) {
        const int idx = it * THREADS + tid;
        if (idx < B_STAGE_U4) {
            const int c64    = idx & 63;
            const int blk_id = idx >> 6;
            const int nb     = blk_id % N_MARLIN_BLKS;
            const int kt_sub = blk_id / N_MARLIN_BLKS;
            b_ptrs[it] = B_marlin +
                static_cast<size_t>((kt_start * (BK / 16)) + kt_sub) * w_row_stride_u4 +
                static_cast<size_t>(BN >= 128 ? min(nt64_base + nb, padded_n / 64 - 1) : nt64_base + nb) * 64 + c64;
            b_dsts[it] = smem_u32(s_B_base + (idx ^ ((idx >> 3) & 1)));
        } else {
            b_ptrs[it] = nullptr;
            b_dsts[it] = 0;
        }
    }

    // S cp.async descriptors
    constexpr int S_CHUNKS = (BK / 32) * N_MARLIN_BLKS * 4;
    const uint8_t* s_ptr = nullptr;
    uint32_t s_dst = 0;
    if (tid < S_CHUNKS) {
        const int c4 = tid & 3;
        const int sb = tid >> 2;
        const int nb = sb % N_MARLIN_BLKS;
        const int ks = sb / N_MARLIN_BLKS;
        s_ptr = S_marlin +
            static_cast<size_t>((kt_start * (BK / 32)) + ks) * s_row_stride_u8 +
            static_cast<size_t>(BN >= 128 ? min(nt64_base + nb, padded_n / 64 - 1) : nt64_base + nb) * 64 + (c4 << 4);
        s_dst = smem_u32(s_S_base + ((ks * N_MARLIN_BLKS + nb) * 64) + (c4 << 4));
    }

    int k_loaded = kt_start * BK;
    auto issue_stage = [&](int stage) {
        const uint32_t ao = static_cast<uint32_t>(stage * A_STAGE_BYTES);
        #pragma unroll
        for (int it = 0; it < A_ITERS; ++it) {
            if (a_valid[it]) {
                if constexpr (K_ALIGNED) {
                    cp_async_cg_16_full(a_dsts[it] + ao, a_ptrs[it]);
                } else {
                    const int k_col = k_loaded + (a_c8_arr[it] << 3);
                    const int rem = size_k - k_col;
                    const int bytes = (rem >= 8) ? 16 : ((rem > 0) ? (rem * 2) : 0);
                    cp_async_cg_16(a_dsts[it] + ao, a_ptrs[it], bytes);
                }
                a_ptrs[it] += BK;
            }
        }
        const uint32_t bo = static_cast<uint32_t>(stage * B_STAGE_BYTES);
        #pragma unroll
        for (int it = 0; it < B_ITERS; ++it) {
            if (it * THREADS + tid < B_STAGE_U4) {
                cp_async_cg_16_full(b_dsts[it] + bo, b_ptrs[it]);
                b_ptrs[it] += w_tile_stride_u4;
            }
        }
        if (tid < S_CHUNKS) {
            cp_async_cg_16_full(s_dst + static_cast<uint32_t>(stage * S_STAGE_BYTES), s_ptr);
            s_ptr += s_tile_stride_u8;
        }
        if constexpr (!K_ALIGNED) k_loaded += BK;
    };

    #pragma unroll
    for (int st = 0; st < STAGES - 1; ++st) {
        if (st < my_k_tiles) issue_stage(st);
        cp_async_commit();
    }

    const int wk  = warp_id % WARPS_K;
    const int wmn = warp_id / WARPS_K;
    const int wn  = wmn % WARPS_N;
    const int wm  = wmn / WARPS_N;

    const int my_nb      = wn >> 1;
    const int my_nhalf   = BN == 32 ? (n_blk & 1) : (wn & 1);
    const int n_lo       = lane >> 2;
    // Flip the 16-byte half-sector for every other group of eight chunks:
    // the eight lanes of an LDS.128 transaction now cover all 32 banks.
    const int b_lane_off = ((lane << 1) + my_nhalf) ^ ((lane >> 2) & 1);

    const int ld_r  = lane & 15;
    const int ld_cs = lane >> 4;
    constexpr int K_STEPS_PER_WARP = (BK / 16) / WARPS_K;
    uint32_t ld_a_off[WM_TILES][K_STEPS_PER_WARP];
    #pragma unroll
    for (int mt = 0; mt < WM_TILES; ++mt) {
        // Dead rows alias a live row for ldmatrix and need no DMA or initialization.
        const int r = min((wm * WM_TILES + mt) * 16 + ld_r, size_m - 1 - m0);
        #pragma unroll
        for (int step = 0; step < K_STEPS_PER_WARP; ++step) {
            const int k_step = wk * K_STEPS_PER_WARP + step;
            const int swiz_c = ((k_step << 1) + ld_cs) ^ (r % (BK / 8));
            ld_a_off[mt][step] = smem_u32(s_A_base + r * BK + (swiz_c << 3));
        }
    }

    float acc[WM_TILES][4][4];
    #pragma unroll
    for (int mt = 0; mt < WM_TILES; ++mt) {
        #pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            acc[mt][nt][0] = 0.0f;
            acc[mt][nt][1] = 0.0f;
            acc[mt][nt][2] = 0.0f;
            acc[mt][nt][3] = 0.0f;
        }
    }

    // Helper lambda for straight-line branchless MMA of one kt16 sub-step
    auto mma_substep_fast = [&](const uint4& qw, const uint32_t (&scv)[4], uint32_t ao, int step_idx) {
        if constexpr (FIXED_K == ENGRAM_K && BM == 48) {
            const uint32_t words[] = {qw.x, qw.y, qw.z, qw.w};
            uint32_t lo[4], hi[4];
            #pragma unroll
            for (int j = 0; j < 4; ++j)
                unpack_marlin_fp8_u32(words[j], scv[j], lo[j], hi[j]);
            #pragma unroll
            for (int mt = 0; mt < WM_TILES; ++mt) {
                uint32_t a0, a1, a2, a3;
                ldmatrix_x4(a0, a1, a2, a3, ld_a_off[mt][step_idx] + ao);
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    auto& v = acc[mt][j];
                    mma_m16n8k16_bf16(v[0], v[1], v[2], v[3], a0, a1, a2, a3, lo[j], hi[j]);
                }
            }
        } else {
            uint32_t a0[WM_TILES], a1[WM_TILES], a2[WM_TILES], a3[WM_TILES];
            #pragma unroll
            for (int mt = 0; mt < WM_TILES; ++mt) {
                ldmatrix_x4(a0[mt], a1[mt], a2[mt], a3[mt], ld_a_off[mt][step_idx] + ao);
            }
            const uint32_t wv[4] = {qw.x, qw.y, qw.z, qw.w};
            // Software-pipeline unpack(nt+1) with MMA(nt) for max Tensor Core + ALU overlap
            uint32_t b0_cur, b1_cur;
            unpack_marlin_fp8_u32(wv[0], scv[0], b0_cur, b1_cur);
            #pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                uint32_t b0_nxt = 0, b1_nxt = 0;
                if (nt < 3) {
                    unpack_marlin_fp8_u32(wv[nt + 1], scv[nt + 1], b0_nxt, b1_nxt);
                }
                #pragma unroll
                for (int mt = 0; mt < WM_TILES; ++mt) {
                    mma_m16n8k16_bf16(
                        acc[mt][nt][0], acc[mt][nt][1], acc[mt][nt][2], acc[mt][nt][3],
                        a0[mt], a1[mt], a2[mt], a3[mt], b0_cur, b1_cur);
                }
                b0_cur = b0_nxt;
                b1_cur = b1_nxt;
            }
        }
    };

    auto mma_substep_hi = [&](const uint4& qw, const uint32_t (&scv)[4], const uint32_t (&ev)[4], uint32_t ao, int step_idx) {
        uint32_t a0[WM_TILES], a1[WM_TILES], a2[WM_TILES], a3[WM_TILES];
        #pragma unroll
        for (int mt = 0; mt < WM_TILES; ++mt) {
            ldmatrix_x4(a0[mt], a1[mt], a2[mt], a3[mt], ld_a_off[mt][step_idx] + ao);
        }
        const uint32_t wv[4] = {qw.x, qw.y, qw.z, qw.w};
        #pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            uint32_t b0, b1;
            unpack_marlin_fp8_u32(wv[nt], scv[nt], b0, b1);
            apply_hi_e8m0(b0, b1, ev[nt]);
            #pragma unroll
            for (int mt = 0; mt < WM_TILES; ++mt) {
                mma_m16n8k16_bf16(
                    acc[mt][nt][0], acc[mt][nt][1], acc[mt][nt][2], acc[mt][nt][3],
                    a0[mt], a1[mt], a2[mt], a3[mt], b0, b1);
            }
        }
    };

    auto accumulate = [&](auto fast) {
        int cur_stage = 0;
        int wr_stage  = STAGES - 1;

        constexpr int UNROLL = FIXED_K ? STAGES : 1;
        #pragma unroll UNROLL
        for (int kt = 0; kt < my_k_tiles; ++kt) {
            cp_async_wait<STAGES - 2>();
            __syncthreads();

            if (kt + (STAGES - 1) < my_k_tiles) issue_stage(wr_stage);
            cp_async_commit();

            const uint32_t ao = static_cast<uint32_t>(cur_stage * A_STAGE_BYTES);
            const uint4* s_B = s_B_base + cur_stage * B_STAGE_U4;
            const uint8_t* s_S = s_S_base + cur_stage * S_STAGE_BYTES;

            if constexpr (K_STEPS_PER_WARP == 1) {
                const int ks = wk >> 1;
                const int k_step = wk;
                const uint32_t sc_word = *reinterpret_cast<const uint32_t*>(
                    s_S + (ks * N_MARLIN_BLKS + my_nb) * 64 + (n_lo << 3) + (my_nhalf << 2));
                const uint4 qw = s_B[(k_step * N_MARLIN_BLKS + my_nb) * 64 + b_lane_off];
                const uint32_t ev[4] = {
                     sc_word        & 0xFFu,
                    (sc_word >> 16) & 0xFFu,
                    (sc_word >>  8) & 0xFFu,
                    (sc_word >> 24) & 0xFFu,
                };
                if (__builtin_expect((CHECK_SCALE_TILE ? decltype(fast)::value : !__any_sync(0xffffffffu, sc_word_has_hi(sc_word))), 1)) {
                    const uint32_t biased = sc_word + 0x78787878u;
                    const uint32_t scv[4] = {
                        broadcast_scale<0>(biased), broadcast_scale<2>(biased),
                        broadcast_scale<1>(biased), broadcast_scale<3>(biased),
                    };
                    mma_substep_fast(qw, scv, ao, 0);
                } else {
                    const uint32_t scv[4] = {
                        e8m0_safe_mul_bf16x2(ev[0]), e8m0_safe_mul_bf16x2(ev[1]),
                        e8m0_safe_mul_bf16x2(ev[2]), e8m0_safe_mul_bf16x2(ev[3]),
                    };
                    mma_substep_hi(qw, scv, ev, ao, 0);
                }
            } else {
                constexpr int KS_ITERS = K_STEPS_PER_WARP / 2;
                #pragma unroll
                for (int ks_i = 0; ks_i < KS_ITERS; ++ks_i) {
                    const int ks = wk * KS_ITERS + ks_i;
                    const uint32_t sc_word = *reinterpret_cast<const uint32_t*>(
                        s_S + (ks * N_MARLIN_BLKS + my_nb) * 64 + (n_lo << 3) + (my_nhalf << 2));
                    const uint4 qw0 = s_B[((ks * 2 + 0) * N_MARLIN_BLKS + my_nb) * 64 + b_lane_off];
                    const uint4 qw1 = s_B[((ks * 2 + 1) * N_MARLIN_BLKS + my_nb) * 64 + b_lane_off];
                    const uint32_t ev[4] = {
                         sc_word        & 0xFFu,
                        (sc_word >> 16) & 0xFFu,
                        (sc_word >>  8) & 0xFFu,
                        (sc_word >> 24) & 0xFFu,
                    };
                    if (__builtin_expect((CHECK_SCALE_TILE ? decltype(fast)::value : !__any_sync(0xffffffffu, sc_word_has_hi(sc_word))), 1)) {
                        const uint32_t biased = sc_word + 0x78787878u;
                        const uint32_t scv[4] = {
                            broadcast_scale<0>(biased), broadcast_scale<2>(biased),
                            broadcast_scale<1>(biased), broadcast_scale<3>(biased),
                        };
                        mma_substep_fast(qw0, scv, ao, ks_i * 2 + 0);
                        mma_substep_fast(qw1, scv, ao, ks_i * 2 + 1);
                    } else {
                        const uint32_t scv[4] = {
                            e8m0_safe_mul_bf16x2(ev[0]), e8m0_safe_mul_bf16x2(ev[1]),
                            e8m0_safe_mul_bf16x2(ev[2]), e8m0_safe_mul_bf16x2(ev[3]),
                        };
                        mma_substep_hi(qw0, scv, ev, ao, ks_i * 2 + 0);
                        mma_substep_hi(qw1, scv, ev, ao, ks_i * 2 + 1);
                    }
                }
            }

            cur_stage = (cur_stage + 1 == STAGES) ? 0 : (cur_stage + 1);
            wr_stage  = (wr_stage  + 1 == STAGES) ? 0 : (wr_stage  + 1);
        }

    };
    // For the longer register tiles, one cooperative scan removes the
    // scale-range vote from the common K loop. Large scales use two factors.
    if constexpr (CHECK_SCALE_TILE) {
        constexpr int VECTORS = BN / 16;
        bool high = false;
        for (int idx = tid; idx < (ENGRAM_K / 32) * VECTORS; idx += THREADS) {
            auto v = __ldg(reinterpret_cast<const uint4*>(S_marlin) +
                           (idx / VECTORS) * (ENGRAM_N / 16) + n0 / 16 + idx % VECTORS);
            high |= sc_word_has_hi(v.x) || sc_word_has_hi(v.y) || sc_word_has_hi(v.z) || sc_word_has_hi(v.w);
        }
        if (__syncthreads_or(high)) accumulate(std::false_type{});
        else accumulate(std::true_type{});
    } else {
        accumulate(std::false_type{});
    }
    cp_async_wait<0>();
    __syncthreads();

    // Reduce WARPS_K > 1 in shared memory (reusing smem_raw)
    if constexpr (WARPS_K > 1) {
        float* s_red = reinterpret_cast<float*>(smem_raw);
        const int warp_mn = wm * WARPS_N + wn;
        constexpr int PER_WARP_FLOATS = WM_TILES * 4 * 4 * 32;
        constexpr int MN_STRIDE = (WARPS_K - 1) * PER_WARP_FLOATS;
        if (wk > 0) {
            float* my_buf = s_red + warp_mn * MN_STRIDE + (wk - 1) * PER_WARP_FLOATS;
            #pragma unroll
            for (int mt = 0; mt < WM_TILES; ++mt) {
                #pragma unroll
                for (int nt = 0; nt < 4; ++nt) {
                    const int base = ((mt * 4 + nt) * 32 + lane) * 4;
                    my_buf[base + 0] = acc[mt][nt][0];
                    my_buf[base + 1] = acc[mt][nt][1];
                    my_buf[base + 2] = acc[mt][nt][2];
                    my_buf[base + 3] = acc[mt][nt][3];
                }
            }
        }
        __syncthreads();
        if (wk == 0) {
            #pragma unroll
            for (int k_other = 0; k_other < WARPS_K - 1; ++k_other) {
                const float* src_buf = s_red + warp_mn * MN_STRIDE + k_other * PER_WARP_FLOATS;
                #pragma unroll
                for (int mt = 0; mt < WM_TILES; ++mt) {
                    #pragma unroll
                    for (int nt = 0; nt < 4; ++nt) {
                        const int base = ((mt * 4 + nt) * 32 + lane) * 4;
                        acc[mt][nt][0] += src_buf[base + 0];
                        acc[mt][nt][1] += src_buf[base + 1];
                        acc[mt][nt][2] += src_buf[base + 2];
                        acc[mt][nt][3] += src_buf[base + 3];
                    }
                }
            }
        }
    }

    const int gid      = lane >> 2;
    const int tid_in_g = lane & 3;
    const int valid_rows = min(BM, size_m - m0);

    if (split_k == 1) {
        if (wk == 0) {
            #pragma unroll
            for (int mt = 0; mt < WM_TILES; ++mt) {
                #pragma unroll
                for (int nt = 0; nt < 4; ++nt) {
                    const int col = n0 + wn * 32 + nt * 8 + tid_in_g * 2;
                    if (col >= size_n) continue;
                    float2 b = {};
                    if (bias) b = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(bias + col));
                    #pragma unroll
                    for (int h = 0; h < 2; ++h) {
                        const int row = m0 + (wm * WM_TILES + mt) * 16 + gid + 8 * h;
                        if (row < size_m) {
                            *reinterpret_cast<__nv_bfloat162*>(C + static_cast<size_t>(row) * size_n + col) =
                                __floats2bfloat162_rn(acc[mt][nt][2*h] + b.x, acc[mt][nt][2*h+1] + b.y);
                        }
                    }
                }
            }
        }
        return;
    }

    // Every slice owns disjoint FP32 storage until the tile retires.
    constexpr size_t SLICE_FLOATS = static_cast<size_t>(BM) * static_cast<size_t>(BN);
    float* tile_partials = ws_partials + static_cast<size_t>(tile_id) * split_k * SLICE_FLOATS;
    float* my_partial = tile_partials + static_cast<size_t>(k_slice) * SLICE_FLOATS;

    if (wk == 0) {
        #pragma unroll
        for (int mt = 0; mt < WM_TILES; ++mt) {
            const int lr0 = (wm * WM_TILES + mt) * 16 + gid;
            const int lr1 = lr0 + 8;
            const bool v0 = (lr0 < valid_rows);
            const bool v1 = (lr1 < valid_rows);
            #pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                const int lc = wn * 32 + (nt << 3) + (tid_in_g << 1);
                if (v0) {
                    stcg_f2(reinterpret_cast<float2*>(my_partial + lr0 * BN + lc),
                            acc[mt][nt][0], acc[mt][nt][1]);
                }
                if (v1) {
                    stcg_f2(reinterpret_cast<float2*>(my_partial + lr1 * BN + lc),
                            acc[mt][nt][2], acc[mt][nt][3]);
                }
            }
        }
    }

    if (retire_tile(reinterpret_cast<unsigned*>(ws_counters) + tile_id, split_k)) {
        reduce_partials<BM, BN, THREADS>(tile_partials, bias, C, m0, n0, valid_rows, size_n, split_k);
    }
}


template <int BM, int BN, int WARPS_M, int WARPS_N, int WARPS_K, int STAGES, int MIN_BLKS,
          int FIXED_K = 0, int FIXED_N = 0, int BK = 64, bool CHECK_SCALE_TILE = false>
static int launch_mxfp8_decode(
    const void* a_bf16,
    const void* w_marlin,
    const void* s_marlin,
    const void* bias_bf16,
    void* c_bf16,
    void* workspace,
    int size_m,
    int size_n,
    int size_k,
    int padded_n,
    int padded_k,
    int split_k,
    cudaStream_t stream, WaveConfig config = {}, int min_k_tiles = 0) {
    if constexpr (FIXED_K != 0) {
        if (size_k != FIXED_K || padded_k != FIXED_K || size_n != FIXED_N || padded_n != FIXED_N ||
            split_k != 1 || size_m > 192) return -3;
    }
    static thread_local bool cfg_aligned[16] = {false};
    static thread_local bool cfg_unaligned[16] = {false};
    constexpr int N_MARLIN_BLKS = BN < 64 ? 1 : BN / 64;
    constexpr int PIPE_BYTES = STAGES * (BM * BK * 2 + (BK / 16) * N_MARLIN_BLKS * 64 * 16 + (BK / 32) * N_MARLIN_BLKS * 64);
    constexpr int RED_BYTES  = (WARPS_K > 1) ? ((WARPS_K - 1) * BM * BN * 4) : 0;
    constexpr int SMEM_BYTES = PIPE_BYTES > RED_BYTES ? PIPE_BYTES : RED_BYTES;

    const int num_m_blks = (size_m + BM - 1) / BM;
    const int num_n_blks = (padded_n + BN - 1) / BN;
    const int total_k_tiles = padded_k / BK;
    const size_t tiles = static_cast<size_t>(num_m_blks) * num_n_blks;
    constexpr int THREADS = WARPS_M * WARPS_N * WARPS_K * 32;
    auto launch = [&](auto aligned, bool (&configured)[16]) {
        constexpr bool ALIGNED = decltype(aligned)::value;
        constexpr auto kernel = mxfp8_decode_gemm_kernel<BM, BN, WARPS_M, WARPS_N, WARPS_K,
            STAGES, MIN_BLKS, ALIGNED, FIXED_K, FIXED_N, BK, CHECK_SCALE_TILE>;
        int rc = ensure_dynamic_smem(kernel, SMEM_BYTES, configured);
        if (rc != 0) return rc;
        int wave = 0;
        if (workspace && config.tune && (min_k_tiles || split_k > 1))
            wave = resident_wave<kernel>(config.sm, THREADS, SMEM_BYTES);
        if (min_k_tiles)
            split_k = choose_split_k(tiles, total_k_tiles, config.sm, min_k_tiles, wave);
        split_k = bounded_splits(workspace, split_k, total_k_tiles, tiles, BM * BN, size_m, padded_n);
        if (!min_k_tiles && wave)
            split_k = trim_split_tail(split_k, tiles, total_k_tiles, wave);
        float* partials = split_k > 1 ? reinterpret_cast<float*>(
            reinterpret_cast<uint8_t*>(workspace) + MAX_COUNTER_BYTES) : nullptr;
        const dim3 grid(num_m_blks * num_n_blks, split_k);
        kernel<<<grid, THREADS, SMEM_BYTES, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(a_bf16),
            reinterpret_cast<const uint4*>(w_marlin),
            reinterpret_cast<const uint8_t*>(s_marlin),
            reinterpret_cast<const __nv_bfloat16*>(bias_bf16),
            reinterpret_cast<__nv_bfloat16*>(c_bf16),
            split_k > 1 ? reinterpret_cast<int32_t*>(workspace) : nullptr, partials,
            size_m, size_n, size_k, padded_n, padded_k, split_k);
        return static_cast<int>(cudaGetLastError());
    };
    if constexpr (!FIXED_K) {
        if (size_k != padded_k) return launch(std::false_type{}, cfg_unaligned);
    }
    return launch(std::true_type{}, cfg_aligned);
}

// A Marlin K16 tile already contains the two B registers of every MMA
// lane. Load the words into their consuming warps; only output fragments
// cross warp boundaries. Each warp visits a disjoint set of K32 groups.
template <int MT, int HALVES, int WK, bool SHORT_M>
__global__ void __launch_bounds__(32 * WK)
direct_decode(const __nv_bfloat16 *__restrict__ a, const uint4 *__restrict__ w,
                  const uint32_t *__restrict__ scales, const __nv_bfloat16 *__restrict__ bias,
                  __nv_bfloat16 *__restrict__ c, unsigned *counters, float *partials, int m, int n, int k,
                  int pn, int splits) {
    static_assert(!SHORT_M || MT == 1, "An eight-row tile uses one MMA fragment along M");
    constexpr int BN = 32 * HALVES;
    constexpr int BM = SHORT_M ? 8 : 16 * MT;
    constexpr int ROW_PAIRS = SHORT_M ? 1 : 2;
    constexpr int FRAGMENTS = MT * HALVES * 4;
    constexpr int TILE_FLOATS = BM * BN;
    const int wk = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int q = lane >> 2, t = lane & 3;
    const int tile = blockIdx.y * gridDim.x + blockIdx.x;
    const int n0 = blockIdx.x * BN, m0 = blockIdx.y * BM;
    const int half = (n0 >> 5) & 1;
    const int groups = k / 32;
    const int slice = blockIdx.z;
    const int base_groups = groups / splits;
    const int remainder = groups % splits;
    const int first = slice * base_groups + min(slice, remainder);
    const int end = first + base_groups + (slice < remainder);
    const int g0 = first + wk;
    const uint4 *weight_ptr = w + (size_t)g0 * 2 * pn + (n0 & ~63) + 2 * lane + half;
    const uint32_t *scale_ptr = scales + (size_t)g0 * (pn / 4) + ((n0 & ~63) / 4) + 2 * q + half;
    const uint32_t *activation_ptr[MT][ROW_PAIRS];
#pragma unroll
    for (int i = 0; i < MT; ++i) {
#pragma unroll
        for (int h = 0; h < ROW_PAIRS; ++h) {
            int row = min(m0 + i * 16 + 8 * h + q, m - 1);
            activation_ptr[i][h] = reinterpret_cast<const uint32_t *>(a + (size_t)row * k) + 16 * g0 + t;
        }
    }
    float acc[MT][HALVES][4][4] = {};
    for (int g = g0; g < end; g += WK) {
        uint32_t a_frag[2][MT][4];
#pragma unroll
        for (int i = 0; i < MT; ++i) {
#pragma unroll
            for (int h = 0; h < ROW_PAIRS; ++h) {
                const uint32_t *p = activation_ptr[i][h];
                a_frag[0][i][h] = __ldg(p);
                a_frag[0][i][h + 2] = __ldg(p + 4);
                a_frag[1][i][h] = __ldg(p + 8);
                a_frag[1][i][h + 2] = __ldg(p + 12);
                activation_ptr[i][h] += 16 * WK;
            }
            if constexpr (SHORT_M) {
                a_frag[0][i][1] = a_frag[0][i][3] = a_frag[1][i][1] = a_frag[1][i][3] = 0;
            }
        }
#pragma unroll
        for (int h = 0; h < HALVES; ++h) {
            const uint32_t sw = __ldg(scale_ptr + h);
            uint32_t ev[4] = {sw & 255, (sw >> 16) & 255, (sw >> 8) & 255, sw >> 24};
            const uint4 v0 = __ldg(weight_ptr + h), v1 = __ldg(weight_ptr + pn + h);
            const uint32_t words[2][4] = {{v0.x, v0.y, v0.z, v0.w}, {v1.x, v1.y, v1.z, v1.w}};
            const bool hi = sc_word_has_hi(sw);
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const uint32_t mul = hi ? e8m0_safe_mul_bf16x2(ev[j]) : e8m0_fast_mul_bf16x2(ev[j]);
#pragma unroll
                for (int step = 0; step < 2; ++step) {
                    uint32_t b0, b1;
                    unpack_marlin_fp8_u32(words[step][j], mul, b0, b1);
                    if (__builtin_expect(hi, 0))
                        apply_hi_e8m0(b0, b1, ev[j]);
#pragma unroll
                    for (int i = 0; i < MT; ++i) {
                        auto &v = acc[i][h][j];
                        auto &x = a_frag[step][i];
                        mma_m16n8k16_bf16(v[0], v[1], v[2], v[3], x[0], x[1], x[2], x[3], b0, b1);
                    }
                }
            }
        }
        weight_ptr += (size_t)WK * 2 * pn;
        scale_ptr += (size_t)WK * (pn / 4);
    }

    // Redistribute output pairs among the K warps for coalesced shared loads.
    __shared__ float2 red[WK][FRAGMENTS * ROW_PAIRS][32];
#pragma unroll
    for (int f = 0; f < FRAGMENTS; ++f) {
        auto &v = acc[f / (4 * HALVES)][(f / 4) % HALVES][f % 4];
#pragma unroll
        for (int r = 0; r < ROW_PAIRS; ++r)
            red[wk][f * ROW_PAIRS + r][lane] = make_float2(v[2 * r], v[2 * r + 1]);
    }
    __syncthreads();
    float2 *scratch =
        splits > 1 ? reinterpret_cast<float2 *>(partials) + (size_t)tile * splits * (TILE_FLOATS / 2) : nullptr;
    auto store = [&](int plane, float2 v) {
        const int f = plane / ROW_PAIRS;
        const int row = m0 + 16 * (f / (4 * HALVES)) + 8 * (plane % ROW_PAIRS) + q;
        const int col = n0 + 8 * (f % (4 * HALVES)) + 2 * t;
        if (row < m && col < n) {
            if (bias) {
                const float2 b = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(bias + col));
                v.x += b.x;
                v.y += b.y;
            }
            *reinterpret_cast<__nv_bfloat162 *>(c + (size_t)row * n + col) = __floats2bfloat162_rn(v.x, v.y);
        }
    };
    for (int p = wk; p < FRAGMENTS * ROW_PAIRS; p += WK) {
        float2 v = red[0][p][lane];
#pragma unroll
        for (int other = 1; other < WK; ++other) {
            const float2 u = red[other][p][lane];
            v.x += u.x;
            v.y += u.y;
        }
        if (splits == 1)
            store(p, v);
        else
            stcg_f2(scratch + (size_t)blockIdx.z * (TILE_FLOATS / 2) + p * 32 + lane, v.x, v.y);
    }
    if (splits == 1)
        return;
    if (!retire_tile(counters + tile, splits))
        return;
    for (int p = wk; p < FRAGMENTS * ROW_PAIRS; p += WK) {
        float2 sum = {};
        for (int z = 0; z < splits; ++z) {
            float2 v;
            asm volatile("ld.global.cg.v2.f32 {%0,%1}, [%2];"
                         : "=f"(v.x), "=f"(v.y)
                         : "l"(scratch + (size_t)z * (TILE_FLOATS / 2) + p * 32 + lane)
                         : "memory");
            sum.x += v.x;
            sum.y += v.y;
        }
        store(p, sum);
    }
}

template <int MT, int HALVES, int WK, bool SHORT_M = false>
int launch_direct(const void *a, const void *w, const void *s, const void *bias, void *c, void *ws, int m,
                  int n, int k, int pn, int pk, int splits, cudaStream_t stream, WaveConfig config = {}) {
    if (k != pk)
        return -3;
    constexpr int BM = SHORT_M ? 8 : 16 * MT, BN = 32 * HALVES;
    const int mb = (m + BM - 1) / BM, nb = pn / BN;
    const size_t tiles = static_cast<size_t>(mb) * nb;
    splits = bounded_splits(ws, splits, k / 32, tiles, BM * BN, m, pn);
    if (splits > 1 && config.tune) {
        const int wave = resident_wave<direct_decode<MT, HALVES, WK, SHORT_M>>(config.sm, 32 * WK, 0);
        splits = trim_split_tail(splits, tiles, k / 32, wave);
    }
    float *partials =
        splits > 1 ? reinterpret_cast<float *>(static_cast<char *>(ws) + MAX_COUNTER_BYTES) : nullptr;
    const dim3 grid(nb, mb, splits);
    direct_decode<MT, HALVES, WK, SHORT_M><<<grid, 32 * WK, 0, stream>>>(
        static_cast<const __nv_bfloat16 *>(a), static_cast<const uint4 *>(w),
        static_cast<const uint32_t *>(s), static_cast<const __nv_bfloat16 *>(bias),
        static_cast<__nv_bfloat16 *>(c), static_cast<unsigned *>(ws), partials, m, n, k, pn, splits);
    return (int)cudaGetLastError();
}

// For short Engram batches, transpose the MMA: sixteen weight columns form
// operand A and eight activation rows form operand B. M=6 and M=24 then
// occupy one and three M8 fragments respectively.
template <int BM, int BN>
__global__ void engram_m8(const __nv_bfloat16* __restrict__ a, const uint4* __restrict__ w,
                          const uint8_t* __restrict__ s, const __nv_bfloat16* bias,
                          __nv_bfloat16* __restrict__ out, int m) {
    constexpr int WK = 2, BK = 64, STAGES = 3;
    constexpr int K = ENGRAM_K, N = ENGRAM_N, WN = BN / 32, THREADS = 32 * WN * WK, MT = BM / 8;
    constexpr int STEPS = BK / 16, A_CHUNKS = BK / 8, A_VECTORS = BM * A_CHUNKS, W_VECTORS = STEPS * BN,
                  S_VECTORS = (BK / 32) * (BN / 16);
    static_assert(BM % 8 == 0 && BN % 64 == 0 && N % BN == 0 && BK % 32 == 0 && STEPS % WK == 0);
    int tid = threadIdx.x, lane = tid % 32, warp = tid / 32;
    int wn = warp % WN, wk = (warp / WN) % WK;
    int mtiles = (m + BM - 1) / BM, n0 = (blockIdx.x / mtiles) * BN, m0 = (blockIdx.x % mtiles) * BM;
    extern __shared__ uint4 storage[];
    auto* sa = reinterpret_cast<uint16_t*>(storage);
    auto* sb = storage + STAGES * A_VECTORS;
    auto* ss = reinterpret_cast<uint8_t*>(sb + STAGES * W_VECTORS);
    auto issue = [&](int kt, int st) {
        #pragma unroll
        for (int i = 0; i < (A_VECTORS + THREADS - 1) / THREADS; ++i) {
            int idx = tid + i * THREADS, row = idx / A_CHUNKS, col = idx % A_CHUNKS;
            if (idx < A_VECTORS && m0 + row < m)
                cp_async_cg_16_full(smem_u32(sa + (st * BM + row) * BK + 8 * (col ^ (row % A_CHUNKS))),
                                    a + (size_t)(m0 + row) * K + kt * BK + 8 * col);
        }
        #pragma unroll
        for (int i = 0; i < (W_VECTORS + THREADS - 1) / THREADS; ++i) {
            int idx = tid + i * THREADS;
            if (idx < W_VECTORS)
                cp_async_cg_16_full(smem_u32(sb + st * W_VECTORS + (idx ^ ((idx >> 3) & 1))),
                                    w + (size_t)(kt * STEPS + idx / BN) * N + n0 + idx % BN);
        }
        if (tid < S_VECTORS)
            cp_async_cg_16_full(smem_u32(ss + 16 * (st * S_VECTORS + tid)),
                                s + (size_t)(kt * (BK / 32) + tid / (BN / 16)) * N + n0 +
                                    16 * (tid % (BN / 16)));
    };
    // ldmatrix.x2 gathers an activation M8 row group for the MMA B operand.
    uint32_t a_addr[MT][STEPS / WK];
    #pragma unroll
    for (int i = 0; i < MT; ++i) {
        int row = min(i * 8 + lane % 8, m - 1 - m0);
        #pragma unroll
        for (int t = 0; t < STEPS / WK; ++t)
            a_addr[i][t] = smem_u32(sa + row * BK +
                                    8 * (((wk * (STEPS / WK) + t) * 2 + ((lane / 8) % 2)) ^ (row % A_CHUNKS)));
    }
    float4 acc[MT][2] = {};
    #pragma unroll
    for (int i = 0; i < STAGES - 1; ++i) {
        issue(i, i);
        cp_async_commit();
    }
    // Unroll one full pipeline cycle so each shared stage has a constant offset.
    for (int base = 0; base < K / BK; base += STAGES) {
        #pragma unroll
        for (int slot = 0; slot < STAGES; ++slot) {
            int kt = base + slot;
            if (kt >= K / BK)
                break;
            cp_async_wait<STAGES - 2>();
            __syncthreads();
            if (kt + STAGES - 1 < K / BK)
                issue(kt + STAGES - 1, (slot + STAGES - 1) % STAGES);
            cp_async_commit();
            #pragma unroll
            for (int t = 0; t < STEPS / WK; ++t) {
                int step = wk * (STEPS / WK) + t;
                uint32_t x[MT][2];
                #pragma unroll
                for (int i = 0; i < MT; ++i)
                    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];"
                                 : "=r"(x[i][0]), "=r"(x[i][1])
                                 : "r"(a_addr[i][t] + slot * A_VECTORS * 16));
                int half = wn;
                int idx = step * BN + (half / 2) * 64 + 2 * lane + half % 2;
                uint4 v = sb[slot * W_VECTORS + (idx ^ ((idx >> 3) & 1))];
                uint32_t word[] = {v.x, v.y, v.z, v.w};
                uint32_t sw =
                    *reinterpret_cast<const uint32_t*>(ss + slot * S_VECTORS * 16 + (step / 2) * BN +
                                                       (half / 2) * 64 + (lane / 4) * 8 + 4 * (half % 2));
                uint32_t b[4][2], biased = sw + 0x78787878u;
                if (__builtin_expect(!__any_sync(0xffffffffu, sc_word_has_hi(sw)), 1)) {
                    uint32_t mul[] = {broadcast_scale<0>(biased), broadcast_scale<2>(biased),
                                      broadcast_scale<1>(biased), broadcast_scale<3>(biased)};
                    #pragma unroll
                    for (int j = 0; j < 4; ++j)
                        unpack_marlin_fp8_u32(word[j], mul[j], b[j][0], b[j][1]);
                } else {
                    uint32_t e[] = {sw & 255, (sw >> 16) & 255, (sw >> 8) & 255, sw >> 24};
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        unpack_marlin_fp8_u32(word[j], e8m0_safe_mul_bf16x2(e[j]), b[j][0], b[j][1]);
                        apply_hi_e8m0(b[j][0], b[j][1], e[j]);
                    }
                }
                #pragma unroll
                for (int j = 0; j < 2; ++j) {
                    #pragma unroll
                    for (int i = 0; i < MT; ++i) {
                        auto& c = acc[i][j];
                        const auto& activation = x[i];
                        mma_m16n8k16_bf16(c.x, c.y, c.z, c.w, b[2 * j][0], b[2 * j + 1][0], b[2 * j][1],
                                          b[2 * j + 1][1], activation[0], activation[1]);
                    }
                }
            }
        }
    }
    // K warps own disjoint K16 steps. Sum fragments in warp order before transposing the output.
    auto* red = reinterpret_cast<float4*>(storage);
    constexpr int FRAGMENTS = MT * 2;

    if constexpr (WK > 1) {
        cp_async_wait<0>();
        __syncthreads();
        if (wk > 0) {
            #pragma unroll
            for (int f = 0; f < FRAGMENTS; ++f)
                red[(((wk - 1) * WN + wn) * FRAGMENTS + f) * 32 + lane] = acc[f / 2][f % 2];
        }
        __syncthreads();
    }
    if (wk == 0) {
        #pragma unroll
        for (int f = 0; f < FRAGMENTS; ++f) {
            int i = f / 2, j = f % 2;
            float4 v = acc[f / 2][f % 2];
            #pragma unroll
            for (int z = 0; z < WK - 1; ++z) {
                float4 p = red[((z * WN + wn) * FRAGMENTS + f) * 32 + lane];
                v.x += p.x;
                v.y += p.y;
                v.z += p.z;
                v.w += p.w;
            }
            int col = n0 + wn * 32 + 16 * j + lane / 4;
            int row = m0 + i * 8 + 2 * (lane % 4);
            float b0 = bias ? __bfloat162float(bias[col]) : 0.0f;
            float b1 = bias ? __bfloat162float(bias[col + 8]) : 0.0f;
            if (row < m) {
                out[(size_t)row * N + col] = __float2bfloat16_rn(v.x + b0);
                out[(size_t)row * N + col + 8] = __float2bfloat16_rn(v.z + b1);
            }
            if (row + 1 < m) {
                out[(size_t)(row + 1) * N + col] = __float2bfloat16_rn(v.y + b0);
                out[(size_t)(row + 1) * N + col + 8] = __float2bfloat16_rn(v.w + b1);
            }
        }
    }
}
template <int BM, int BN>
static int launch_engram_m8(const void* a, const void* w, const void* s, const void* bias, void* out, int m,
                            cudaStream_t stream) {
    constexpr int WK = 2, BK = 64, STAGES = 3;
    constexpr int pipe = STAGES * (BM * BK * 2 + BN * BK + BN * (BK / 32));
    constexpr int red = 4 * (WK - 1) * BM * BN, bytes = pipe > red ? pipe : red;
    static thread_local bool configured[16] = {};
    int rc = ensure_dynamic_smem(engram_m8<BM, BN>, bytes, configured);
    if (rc)
        return rc;
    engram_m8<BM, BN><<<(ENGRAM_N / BN) * ((m + BM - 1) / BM), BN * WK, bytes, stream>>>(
        static_cast<const __nv_bfloat16*>(a), static_cast<const uint4*>(w), static_cast<const uint8_t*>(s),
        static_cast<const __nv_bfloat16*>(bias), static_cast<__nv_bfloat16*>(out), m);
    return static_cast<int>(cudaGetLastError());
}

struct DecodePlan {
    int cfg;
    int splits;
    int workspace_free_cfg;
};

// The two Engram projections and the six recurring projections have different
// weight working sets. Plans use distinct packed weights during graph replay.
struct ShapePlans {
    int k, n;
    DecodePlan by_m[8];  // M <= 8, 16, 32, 48, 80, 96, 160, 192
    const DecodePlan* small_sm;  // optional overrides for M <= 48, 96, 192 above M=32
};

// Measured on 108- and 110-SM partitions. Tile residency and K work per CTA
// both affect the tail, so the fastest grid can span more than one wave.
constexpr DecodePlan small_sm_5120_1792[] = {{24, 3, 22}, {4, 4, 3}, {7, 3, 26}};

constexpr DecodePlan small_sm_2048_5120[] = {{36, 1, 36}, {36, 1, 36}, {36, 1, 36}};

constexpr DecodePlan small_sm_576_5120[] = {{39, 1, 39}, {39, 1, 39}, {39, 1, 39}};

constexpr ShapePlans tuned_shapes[] = {
    {5120, 1792, {{18, 8, 18}, {1, 8, 18}, {25, 8, 15}, {24, 4, 22},
                  {7, 8, 3}, {7, 8, 3}, {7, 4, 26}, {7, 4, 26}}, small_sm_5120_1792},
    {1280, 8192, {{18, 1, 18}, {0, 1, 0}, {3, 1, 3}, {34, 1, 34},
                  {35, 1, 35}, {34, 1, 34}, {35, 1, 35}, {34, 1, 34}}, nullptr},
    {2048, 5120, {{17, 4, 18}, {2, 3, 0}, {4, 3, 3}, {36, 1, 36},
                  {37, 1, 37}, {37, 1, 37}, {38, 1, 38}, {38, 1, 38}}, small_sm_2048_5120},
    {5120, 1152, {{17, 16, 18}, {1, 12, 18}, {3, 8, 15}, {24, 6, 22},
                  {24, 3, 3}, {24, 3, 3}, {9, 4, 3}, {9, 4, 3}}, nullptr},
    {576, 5120, {{0, 1, 0}, {0, 1, 0}, {3, 1, 3}, {39, 1, 39},
                  {40, 1, 40}, {40, 1, 40}, {39, 1, 39}, {39, 1, 39}}, small_sm_576_5120},
    {1280, 4096, {{17, 4, 18}, {18, 1, 18}, {4, 4, 21}, {41, 1, 41},
                  {42, 1, 42}, {42, 1, 42}, {43, 1, 43}, {43, 1, 43}}, nullptr},
    {6144, 25600, {{27, 1, 27}, {28, 1, 28}, {29, 1, 29}, {30, 1, 30},
                  {31, 1, 31}, {32, 1, 32}, {31, 1, 31}, {33, 1, 33}}, nullptr},
};

// Explicit M ranges for small-SM ranks (100-119 SMs, i.e. the 108/110-SM partitions),
// checked before tuned_shapes. Each row is the winner of paired CUDA Graph replays on a
// native 108-SM GPU against the plan it replaces (three processes of 31 trials, outputs
// within 2e-2 of the replaced plan). Within a range, the new tile and the replaced tile
// keep the M-block counts they had at the measured M, so each launch grid matches the
// measured one. Comments give the replaced cfg/split and the change per call.
struct SmallSmRange {
    int k, n;
    int m_lo, m_hi;
    DecodePlan plan;
    bool tune;  // outside the M=128 bucket and the DSpark rows
};

constexpr SmallSmRange small_sm_ranges[] = {
    // M=128 bucket. On 97..128, BM=48 tiles span three M blocks and BM=64/80 tiles two.
    {5120, 1792, 97, 128, {7, 5, 26}, false},     // 7/3: -9.6 us
    {1280, 8192, 97, 128, {34, 1, 34}, false},    // 35/1: -2.4 us
    {2048, 5120, 97, 128, {38, 1, 38}, false},    // 36/1: -2.8 us (cfg 38 costs +21 us at M=160/192)
    {5120, 1152, 97, 128, {7, 4, 3}, false},      // 9/4: -3.8 us
    {1280, 4096, 97, 128, {41, 1, 41}, false},    // 43/1: -3.3 us
    {6144, 25600, 97, 128, {33, 1, 33}, false},   // 31/1: -61 us
    // DSpark 5120x15360 input projection (eager, any M). M 17..32 and 49..64 stay generic.
    {15360, 5120, 1, 8, {17, 6, 2}, false},       // 2/6: -23 us
    {15360, 5120, 9, 16, {21, 4, 2}, false},      // 2/6: -26 us
    {15360, 5120, 33, 48, {7, 5, 7}, false},      // 7/6: -33 us
    {15360, 5120, 65, 96, {11, 5, 9}, false},     // 9/3: -97 us
    {15360, 5120, 97, 128, {8, 4, 9}, false},     // 9/3: -79 us
    {15360, 5120, 129, 160, {8, 8, 9}, false},    // 9/2: -114 us
    {15360, 5120, 161, 192, {11, 4, 9}, false},   // 9/2: -121 us
    // HDLAB_MXFP8_SMALL_SM_TUNE rows.
    {5120, 1792, 1, 8, {17, 8, 18}, true},        // 18/8: -2.1 us
    {5120, 1792, 9, 16, {1, 6, 18}, true},        // 1/8: -2.9 us
    {5120, 1792, 145, 160, {4, 3, 26}, true},     // 7/3: -2.6 us
    {1280, 8192, 9, 16, {2, 1, 2}, true},         // 0/1: -1.7 us
    {1280, 4096, 9, 16, {0, 1, 0}, true},         // 18/1: -1.9 us
    {6144, 25600, 161, 192, {32, 1, 32}, true},   // 33/1: -31 us
};

constexpr bool small_sm_ranges_valid() {
    constexpr size_t count = sizeof(small_sm_ranges) / sizeof(small_sm_ranges[0]);
    for (size_t i = 0; i < count; ++i) {
        const SmallSmRange& a = small_sm_ranges[i];
        if (a.m_lo < 1 || a.m_lo > a.m_hi || a.m_hi > 192 || a.plan.splits < 1 || a.plan.splits > 16)
            return false;
        for (size_t j = i + 1; j < count; ++j) {
            const SmallSmRange& b = small_sm_ranges[j];
            if (a.k == b.k && a.n == b.n && a.m_lo <= b.m_hi && b.m_lo <= a.m_hi) return false;
        }
    }
    return true;
}
static_assert(small_sm_ranges_valid(), "Small-SM rows need disjoint M ranges within 1..192");

static bool env_default_on(const char* name) {
    const char* value = std::getenv(name);
    return !value || std::strcmp(value, "0") != 0;
}

// HDLAB_MXFP8_SMALL_SM_M128 (read once per process, default on): "0" disables every row
// above and restores the previous small-SM plans. HDLAB_MXFP8_SMALL_SM_TUNE (default on):
// "0" disables only the rows marked tune.
static const DecodePlan* small_sm_range_plan(int m, int n, int k) {
    static const bool rows = env_default_on("HDLAB_MXFP8_SMALL_SM_M128");
    static const bool tune_rows = rows && env_default_on("HDLAB_MXFP8_SMALL_SM_TUNE");
    if (!rows) return nullptr;
    for (const auto& row : small_sm_ranges) {
        if (row.k == k && row.n == n && m >= row.m_lo && m <= row.m_hi)
            return row.tune && !tune_rows ? nullptr : &row.plan;
    }
    return nullptr;
}

static const DecodePlan* tuned_plan(int m, int n, int k, int sm_count) {
    if (m <= 0 || m > 192) return nullptr;
    if (sm_count >= 100 && sm_count < 120) {
        if (const DecodePlan* plan = small_sm_range_plan(m, n, k)) return plan;
    }
    for (const auto& shape : tuned_shapes) {
        if (shape.k != k || shape.n != n) continue;
        if (sm_count < 120 && m > 32 && shape.small_sm) {
            return &shape.small_sm[m <= 48 ? 0 : m <= 96 ? 1 : 2];
        }
        const int bucket = m <= 8 ? 0 : m <= 16 ? 1 : m <= 32 ? 2 : m <= 48 ? 3 :
                           m <= 80 ? 4 : m <= 96 ? 5 : m <= 160 ? 6 : 7;
        return &shape.by_m[bucket];
    }
    return nullptr;
}

}  // namespace

extern "C" {

size_t sm80_mxfp8_decode_workspace_bytes(int max_m, int max_padded_n) {
    if (max_m <= 0 || max_padded_n <= 0) return 0;
    return compute_workspace_bytes(max_m, max_padded_n);
}

static int dispatch_decode_cfg(
    const void* a_bf16,
    const void* w_marlin,
    const void* s_marlin,
    const void* bias_bf16,
    void* c_bf16,
    void* workspace,
    int size_m,
    int size_n,
    int size_k,
    int padded_n,
    int padded_k,
    int cfg_id,
    int split_k,
    cudaStream_t stream, WaveConfig config) {
    if (size_m <= 0 || size_n <= 0 || size_k <= 0 || padded_n <= 0 || padded_k <= 0) return -1;
    if ((padded_n & 63) != 0 || (padded_k & 63) != 0 || (size_n & 3) != 0 ||
        (size_k & 7) != 0 || size_n > padded_n || size_k > padded_k) return -2;

    // Staged arguments: BM, BN, warps in M/N/K, pipeline stages, residency bound.
    // Direct arguments: M16 tiles, N32 halves, K warps, eight-row output tile.
#define STAGED(...) launch_mxfp8_decode<__VA_ARGS__>(a_bf16, w_marlin, s_marlin, bias_bf16, c_bf16, workspace, \
        size_m, size_n, size_k, padded_n, padded_k, split_k, stream, config)
#define DIRECT(...) launch_direct<__VA_ARGS__>(a_bf16, w_marlin, s_marlin, bias_bf16, c_bf16, workspace, \
        size_m, size_n, size_k, padded_n, padded_k, split_k, stream, config)
    // The transposed kernels read full Engram tiles with fixed packed strides.
    if ((cfg_id == 27 || cfg_id == 29) &&
        (size_k != ENGRAM_K || padded_k != ENGRAM_K || size_n != ENGRAM_N ||
         padded_n != ENGRAM_N || split_k != 1 || size_m > 192)) return -3;
    switch (cfg_id) {
        case 0: return STAGED(16, 64, 1, 2, 2, 4, 4);
        case 1: return STAGED(16, 64, 1, 2, 4, 4, 2);
        case 2: return (padded_n & 127) ? -3 : STAGED(16, 128, 1, 4, 2, 3, 2);
        case 3: return STAGED(32, 64, 1, 2, 2, 4, 3);
        case 4: return (padded_n & 127) ? -3 : STAGED(32, 128, 1, 4, 2, 3, 2);
        case 5: return STAGED(48, 64, 1, 2, 2, 3, 2);
        case 6: return (padded_n & 127) ? -3 : STAGED(48, 128, 1, 4, 1, 3, 2);
        case 7: return (padded_n & 127) ? -3 : STAGED(48, 128, 1, 4, 2, 3, 2);
        case 8: return (padded_n & 127) ? -3 : STAGED(64, 128, 1, 4, 1, 3, 2);
        case 9: return (padded_n & 127) ? -3 : STAGED(64, 128, 1, 4, 2, 3, 1);
        case 10: return (padded_n & 127) ? -3 : STAGED(64, 128, 2, 4, 1, 3, 2);
        case 11: return (padded_n & 127) ? -3 : STAGED(96, 128, 2, 4, 1, 3, 2);
        case 12: return STAGED(64, 64, 1, 2, 2, 3, 2);
        case 13: return STAGED(64, 256, 1, 8, 1, 3, 1);
        case 14: return STAGED(16, 32, 1, 1, 4, 4, 4);
        case 15: return STAGED(32, 32, 1, 1, 4, 4, 3);
        case 16: return STAGED(48, 32, 1, 1, 4, 3, 2);
        case 17: return DIRECT(1, 1, 4, true);
        case 18: return DIRECT(1, 1, 8, true);
        case 19: return DIRECT(1, 2, 4, true);
        case 20: return DIRECT(1, 2, 8, true);
        case 21: return DIRECT(1, 2, 8, false);
        case 22: return DIRECT(2, 1, 8, false);
        case 23: return STAGED(96, 128, 1, 4, 2, 3, 1);
        case 24: return STAGED(48, 64, 1, 2, 4, 3, 1);
        case 25: return STAGED(32, 64, 2, 2, 2, 3, 2);
        case 26: return STAGED(48, 64, 1, 2, 2, 4, 2);
        case 27: return launch_engram_m8<8, 256>(a_bf16, w_marlin, s_marlin, bias_bf16, c_bf16, size_m, stream);
        case 28: return STAGED(16, 256, 1, 8, 2, 4, 1, ENGRAM_K, ENGRAM_N);
        case 29: return launch_engram_m8<24, 128>(a_bf16, w_marlin, s_marlin, bias_bf16, c_bf16, size_m, stream);
        case 30: return STAGED(48, 128, 1, 4, 2, 3, 1, ENGRAM_K, ENGRAM_N);
        case 31: return STAGED(80, 64, 1, 2, 2, 5, 1, ENGRAM_K, ENGRAM_N, 64, true);
        case 32: return STAGED(96, 128, 1, 4, 1, 6, 1, ENGRAM_K, ENGRAM_N, 32);
        case 33: return STAGED(64, 64, 1, 2, 2, 4, 1, ENGRAM_K, ENGRAM_N, 64, true);
        case 34: return STAGED(48, 64, 1, 2, 2, 4, 1, 1280, 8192);
        case 35: return STAGED(80, 64, 1, 2, 2, 4, 1, 1280, 8192);
        case 36: return STAGED(48, 64, 1, 2, 2, 4, 1, 2048, 5120);
        case 37: return STAGED(32, 128, 1, 4, 2, 3, 1, 2048, 5120);
        case 38: return STAGED(64, 128, 1, 4, 2, 3, 1, 2048, 5120);
        case 39: return STAGED(48, 64, 1, 2, 2, 4, 1, 576, 5120);
        case 40: return STAGED(32, 128, 1, 4, 2, 3, 1, 576, 5120);
        case 41: return STAGED(48, 64, 1, 2, 2, 4, 1, 1280, 4096);
        case 42: return STAGED(32, 128, 1, 4, 2, 3, 1, 1280, 4096);
        case 43: return STAGED(64, 128, 1, 4, 2, 3, 1, 1280, 4096);
        default: return -4;
    }
#undef DIRECT
#undef STAGED
}

int sm80_mxfp8_decode_gemm_cfg(
    const void* a_bf16,
    const void* w_marlin,
    const void* s_marlin,
    const void* bias_bf16,
    void* c_bf16,
    void* workspace,
    int size_m,
    int size_n,
    int size_k,
    int padded_n,
    int padded_k,
    int cfg_id,
    int split_k,
    cudaStream_t stream) {
    return dispatch_decode_cfg(a_bf16, w_marlin, s_marlin, bias_bf16, c_bf16, workspace,
                               size_m, size_n, size_k, padded_n, padded_k, cfg_id, split_k, stream, {});
}

static int decode_gemm(
    const void* a_bf16,
    const void* w_marlin,
    const void* s_marlin,
    const void* bias_bf16,
    void* c_bf16,
    void* workspace,
    int size_m,
    int size_n,
    int size_k,
    int padded_n,
    int padded_k,
    cudaStream_t stream, bool replicated) {
    if (size_m <= 0 || size_n <= 0 || size_k <= 0 || padded_n <= 0 || padded_k <= 0) return -1;
    if ((padded_n & 63) != 0 || (padded_k & 63) != 0 || (size_n & 3) != 0 ||
        (size_k & 7) != 0 || size_n > padded_n || size_k > padded_k) return -2;

    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) return -3;
    const int local_sm = get_sm_count(dev);
    if (local_sm <= 0) return -3;
    // A replicated projection can feed indexer top-k or the drafter. Use one
    // common launch plan across ranks when asymmetric tuning is requested.
    const int sm = replicated ? 128 : local_sm;
    const WaveConfig config{sm, !replicated && asym_wave_enabled(sm)};
    if (sm >= 100 && size_n == padded_n && size_k == padded_k) {
        if (const DecodePlan* plan = tuned_plan(size_m, size_n, size_k, sm)) {
            return dispatch_decode_cfg(
                a_bf16, w_marlin, s_marlin, bias_bf16, c_bf16, workspace,
                size_m, size_n, size_k, padded_n, padded_k,
                workspace ? plan->cfg : plan->workspace_free_cfg, workspace ? plan->splits : 1, stream, config);
        }
    }
    const bool n128 = ((padded_n & 127) == 0);

    // With no split-K workspace, a 32-column tile gives narrow matrices
    // twice as many independent CTAs. Marlin stores 64-column blocks, so
    // each CTA stages the containing block and consumes its selected half.
    if (workspace == nullptr && padded_n <= 2048 && padded_k >= 4096 && size_m <= 48) {
        if (size_m <= 16) {
            return launch_mxfp8_decode<16, 32, 1, 1, 4, 4, 4>(
                a_bf16, w_marlin, s_marlin, bias_bf16, c_bf16, workspace,
                size_m, size_n, size_k, padded_n, padded_k, 1, stream);
        }
        if (size_m <= 32) {
            return launch_mxfp8_decode<32, 32, 1, 1, 4, 4, 3>(
                a_bf16, w_marlin, s_marlin, bias_bf16, c_bf16, workspace,
                size_m, size_n, size_k, padded_n, padded_k, 1, stream);
        }
        return launch_mxfp8_decode<48, 32, 1, 1, 4, 3, 2>(
            a_bf16, w_marlin, s_marlin, bias_bf16, c_bf16, workspace,
            size_m, size_n, size_k, padded_n, padded_k, 1, stream);
    }

    if (size_m <= 16) {
        if (n128) {
            return launch_mxfp8_decode<16, 128, 1, 4, 2, 3, 2>(
                a_bf16, w_marlin, s_marlin, bias_bf16, c_bf16, workspace,
                size_m, size_n, size_k, padded_n, padded_k, 1, stream, config, 3);
        }
        return launch_mxfp8_decode<16, 64, 1, 2, 2, 4, 4>(
            a_bf16, w_marlin, s_marlin, bias_bf16, c_bf16, workspace,
            size_m, size_n, size_k, padded_n, padded_k, 1, stream, config, 3);
    }

    if (size_m <= 32) {
        return launch_mxfp8_decode<32, 64, 1, 2, 2, 4, 3>(
            a_bf16, w_marlin, s_marlin, bias_bf16, c_bf16, workspace,
            size_m, size_n, size_k, padded_n, padded_k, 1, stream, config, 4);
    }

    if (size_m <= 48) {
        if (n128 && (padded_n >> 7) >= 32) {
            return launch_mxfp8_decode<48, 128, 1, 4, 2, 3, 2>(
                a_bf16, w_marlin, s_marlin, bias_bf16, c_bf16, workspace,
                size_m, size_n, size_k, padded_n, padded_k, 1, stream, config, 4);
        }
        return launch_mxfp8_decode<48, 64, 1, 2, 2, 3, 2>(
            a_bf16, w_marlin, s_marlin, bias_bf16, c_bf16, workspace,
            size_m, size_n, size_k, padded_n, padded_k, 1, stream, config, 4);
    }

    if (n128) {
        return launch_mxfp8_decode<64, 128, 1, 4, 2, 3, 1>(
            a_bf16, w_marlin, s_marlin, bias_bf16, c_bf16, workspace,
            size_m, size_n, size_k, padded_n, padded_k, 1, stream, config, 4);
    }
    return launch_mxfp8_decode<64, 64, 1, 2, 2, 3, 2>(
        a_bf16, w_marlin, s_marlin, bias_bf16, c_bf16, workspace,
        size_m, size_n, size_k, padded_n, padded_k, 1, stream, config, 4);
}

int sm80_mxfp8_decode_gemm(const void* a, const void* w, const void* scales,
                           const void* bias, void* c, void* workspace, int m, int n,
                           int k, int padded_n, int padded_k, cudaStream_t stream) {
    return decode_gemm(a, w, scales, bias, c, workspace, m, n, k, padded_n, padded_k, stream, false);
}

int sm80_mxfp8_decode_gemm_replicated(const void* a, const void* w, const void* scales,
                           const void* bias, void* c, void* workspace, int m, int n,
                           int k, int padded_n, int padded_k, cudaStream_t stream) {
    return decode_gemm(a, w, scales, bias, c, workspace, m, n, k, padded_n, padded_k, stream, true);
}

}  // extern "C"

}  // namespace hdlab_mxfp8_decode
#undef STAGED
#undef DIRECT
