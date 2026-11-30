// SPDX-License-Identifier: Apache-2.0
// Clean-room SM80+ FP8 Indexer MQA Logits & Top-K kernels (paged decode + direct-FP8 TC prefill).

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>
#include <atomic>
#include "sm80_common.cuh"

// ===========================================================================
// Part 1: mqa_sm80.cu
// ===========================================================================
namespace hdlab_mqa_paged {

namespace {

__device__ __forceinline__ uint16_t e4m3fn_to_bf16_bits(uint8_t b) {
    uint32_t sign = (uint32_t)(b & 0x80u) << 8;
    uint32_t body = b & 0x7Fu;
    if (body == 0u) return (uint16_t)sign;
    if (body == 0x7Fu) return (uint16_t)(sign | 0x7FC0u);
    uint32_t exp = body >> 3;
    uint32_t mant = body & 0x7u;
    if (exp == 0u) {
        int lz = __clz(mant) - 29;
        uint32_t m_norm = (mant << (lz + 1)) & 0x7u;
        uint32_t bf_exp = (uint32_t)(127 - 7 - lz);
        return (uint16_t)(sign | (bf_exp << 7) | (m_norm << 4));
    }
    uint32_t bf_exp = exp + 120u;
    return (uint16_t)(sign | (bf_exp << 7) | (mant << 4));
}

__global__ void fp8_e4m3_to_bf16_vec_kernel(
    const uint8_t* __restrict__ src,
    uint16_t* __restrict__ dst,
    size_t n_elems) {
    size_t idx = ((size_t)blockIdx.x * blockDim.x + threadIdx.x) * 8;
    if (idx + 7 < n_elems) {
        uint2 packed = *reinterpret_cast<const uint2*>(src + idx);
        uint16_t out[8];
        uint32_t p0 = packed.x, p1 = packed.y;
        out[0] = e4m3fn_to_bf16_bits((uint8_t)(p0 & 0xFFu));
        out[1] = e4m3fn_to_bf16_bits((uint8_t)((p0 >> 8) & 0xFFu));
        out[2] = e4m3fn_to_bf16_bits((uint8_t)((p0 >> 16) & 0xFFu));
        out[3] = e4m3fn_to_bf16_bits((uint8_t)((p0 >> 24) & 0xFFu));
        out[4] = e4m3fn_to_bf16_bits((uint8_t)(p1 & 0xFFu));
        out[5] = e4m3fn_to_bf16_bits((uint8_t)((p1 >> 8) & 0xFFu));
        out[6] = e4m3fn_to_bf16_bits((uint8_t)((p1 >> 16) & 0xFFu));
        out[7] = e4m3fn_to_bf16_bits((uint8_t)((p1 >> 24) & 0xFFu));
        *reinterpret_cast<uint4*>(dst + idx) = *reinterpret_cast<const uint4*>(out);
    } else {
        for (size_t i = idx; i < n_elems; ++i) {
            dst[i] = e4m3fn_to_bf16_bits(src[i]);
        }
    }
}

__device__ __forceinline__ void mma_m16n8k16_bf16(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
#endif
}

__device__ __forceinline__ void ldmatrix_x4(
    uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, uint32_t smem_addr) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
        : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
        : "r"(smem_addr));
#endif
}

__device__ __forceinline__ void cp_async_16(uint32_t smem_addr, const void* gmem_ptr, bool pred) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    int src_in_bytes = pred ? 16 : 0;
    asm volatile(
        "cp.async.ca.shared.global [%0], [%1], 16, %2;\n"
        :: "r"(smem_addr), "l"(gmem_ptr), "r"(src_in_bytes));
#endif
}

__device__ __forceinline__ void cp_async_commit() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("cp.async.commit_group;\n" ::);
#endif
}

template <int N_WAIT>
__device__ __forceinline__ void cp_async_wait() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("cp.async.wait_group %0;\n" :: "n"(N_WAIT) : "memory");
#endif
}

// 4-warp (128 threads, 2 CTAs/SM) Q-stationary N-split SM80 TensorCore MQA logits kernel (H=32, D=128).
// - BM=4 query tokens/CTA -> s_k[2][64][128] (32 KB) + s_q[4][32][128] (32 KB) = 64 KB/CTA
// - 2 CTAs/SM (8 warps/SM) hides __syncthreads() & cp.async latency across CTAs!
// - XOR-swizzled bank-conflict-free SMEM + ldmatrix.x4 feeding 8 mma.sync.m16n8k16 per K-step
static constexpr int MQA_BM = 4;
static constexpr int MQA_BN = 64;
static constexpr int MQA_D = 128;

__device__ __forceinline__ uint32_t mqa_swz_byte_off(int row, int chunk16) {
    return (uint32_t)(((row << 4) | (chunk16 ^ (row & 7))) << 4);
}

__global__ __launch_bounds__(128, 2) void mqa_logits_tc_h32_d128_kernel(
    const uint16_t* __restrict__ q_bf16,      // [M, 32, 128]
    const uint16_t* __restrict__ k_bf16,      // [N, 128]
    const float* __restrict__ k_scale,        // [N]
    const float* __restrict__ weights,        // [M, 32]
    const int32_t* __restrict__ cu_ks,        // [M]
    const int32_t* __restrict__ cu_ke,        // [M]
    float* __restrict__ logits,               // [M, N]
    int M,
    int N,
    int logits_stride_m,
    int num_splits) {
    // 16-byte aligned base: every cp.async 16 B destination and every ldmatrix row below is a
    // multiple of 16 B from smem_raw, so the alignment of the base must not depend on how the
    // static __shared__ scalars happen to be laid out in front of it.
    extern __shared__ __align__(16) uint8_t smem_raw[];
    // Layout: s_k[2][64*128*2] (32768 B) | s_q[4][32*128*2] (32768 B) | s_ksc[2][64] (512 B)
    const uint32_t smem_base = static_cast<uint32_t>(__cvta_generic_to_shared(smem_raw));
    const uint32_t sk_base0 = smem_base;
    const uint32_t sk_base1 = smem_base + (MQA_BN * MQA_D * 2);
    const uint32_t sq_base  = smem_base + (2 * MQA_BN * MQA_D * 2);
    float* s_ksc_all = reinterpret_cast<float*>(smem_raw + (2 * MQA_BN * MQA_D * 2) + (MQA_BM * 32 * MQA_D * 2));

    __shared__ int32_t s_ks[MQA_BM];
    __shared__ int32_t s_ke[MQA_BM];

    const int m_base = blockIdx.x * MQA_BM;
    const int tid = threadIdx.x;
    const int wid = tid >> 5;   // 0..3
    const int lane = tid & 31;

    if (tid < MQA_BM) {
        int mi = m_base + tid;
        if (mi < M) {
            s_ks[tid] = cu_ks[mi];
            s_ke[tid] = cu_ke[mi];
        } else {
            s_ks[tid] = N;
            s_ke[tid] = 0;
        }
    }
    __syncthreads();

    int32_t min_ks = min(min(s_ks[0], s_ks[1]), min(s_ks[2], s_ks[3]));
    int32_t max_ke = max(max(s_ke[0], s_ke[1]), max(s_ke[2], s_ke[3]));
    min_ks = max(0, min_ks);
    max_ke = min(N, max_ke);

    const int m_idx = m_base + wid;
    const int32_t ks_i = s_ks[wid];
    const int32_t ke_i = s_ke[wid];

    // Partition ONLY the active window [active_t0, active_t1) evenly across num_splits CTAs!
    // Block y == 0 also fills leading [0, min_ks) and trailing [max_ke, N) with -inf (vectorized float4!).
    const int total_tiles = (N + MQA_BN - 1) / MQA_BN;
    const int active_t0 = (min_ks < max_ke) ? (min_ks / MQA_BN) : total_tiles;
    const int active_t1 = (min_ks < max_ke) ? ((max_ke + MQA_BN - 1) / MQA_BN) : total_tiles;
    const int active_tiles = max(0, active_t1 - active_t0);

    // Fill out-of-window prefix/suffix cleanly across all splits (tiny HBM write)
    if (m_idx < M) {
        float* lrow = logits + (size_t)m_idx * logits_stride_m;
        const int inactive_tail = N - active_t1 * MQA_BN;
        if (inactive_tail > 0) {
            int base_t = active_t1 * MQA_BN;
            int chunk = (inactive_tail + num_splits - 1) / num_splits;
            int lo = base_t + blockIdx.y * chunk;
            int hi = min(N, lo + chunk);
            for (int c = lo + lane; c < hi; c += 32) lrow[c] = -INFINITY;
        }
        const int inactive_head = min(N, active_t0 * MQA_BN);
        if (inactive_head > 0) {
            int chunk = (inactive_head + num_splits - 1) / num_splits;
            int lo = blockIdx.y * chunk;
            int hi = min(inactive_head, lo + chunk);
            for (int c = lo + lane; c < hi; c += 32) lrow[c] = -INFINITY;
        }
    }

    const int tiles_per_split = (active_tiles + num_splits - 1) / num_splits;
    const int tile_start = active_t0 + blockIdx.y * tiles_per_split;
    const int tile_end = min(active_t1, tile_start + tiles_per_split);
    if (tile_start >= tile_end) return;

    // Load Q[4][32][128] bf16 ONCE via cp.async into XOR-swizzled SMEM
    const uint32_t sq_w_base = sq_base + (uint32_t)(wid * (32 * MQA_D * 2));
    if (m_idx < M) {
        const uint16_t* qm = q_bf16 + (size_t)m_idx * (32 * MQA_D);
        #pragma unroll
        for (int idx = lane; idx < (32 * 16); idx += 32) {
            int h = idx >> 4;
            int ch = idx & 15;
            cp_async_16(sq_w_base + mqa_swz_byte_off(h, ch), qm + h * MQA_D + (ch << 3), true);
        }
    }

    // Helper to issue async load of K_tile into stage 0 or 1 (128 threads -> 8 cp.async/thread)
    auto issue_k_tile = [&](int tile_idx, int stage) {
        const int n_base = tile_idx * MQA_BN;
        const uint32_t sk_dst = (stage == 0) ? sk_base0 : sk_base1;
        #pragma unroll
        for (int step = 0; step < 8; ++step) {
            int idx = tid + step * 128;
            int kn = idx >> 4;
            int ch = idx & 15;
            int gn = n_base + kn;
            cp_async_16(sk_dst + mqa_swz_byte_off(kn, ch), k_bf16 + (size_t)gn * MQA_D + (ch << 3), gn < N);
        }
        if (tid < MQA_BN) {
            int gn = n_base + tid;
            s_ksc_all[stage * MQA_BN + tid] = (gn < N) ? k_scale[gn] : 0.0f;
        }
    };

    const int gid = lane >> 2;
    const int tid_g = lane & 3;
    float w0 = 0.f, w1 = 0.f, w2 = 0.f, w3 = 0.f;
    if (m_idx < M) {
        const float* wrow = weights + (size_t)m_idx * 32;
        w0 = wrow[gid];
        w1 = wrow[gid + 8];
        w2 = wrow[gid + 16];
        w3 = wrow[gid + 24];
    }

    const int a_mat = lane >> 3;
    const int a_row_off = (lane & 7) + ((a_mat & 1) << 3);
    const int a_ch_off = (a_mat >> 1);
    const int b_row_off = (lane & 7) + ((a_mat >> 1) << 3);
    const int b_ch_off = (a_mat & 1);

    int stage = 0;
    issue_k_tile(tile_start, stage);
    cp_async_commit();

    for (int cur_tile = tile_start; cur_tile < tile_end; ++cur_tile) {
        const int next_tile = cur_tile + 1;
        if (next_tile < tile_end) {
            issue_k_tile(next_tile, stage ^ 1);
            cp_async_commit();
            cp_async_wait<1>();
        } else {
            cp_async_wait<0>();
        }
        __syncthreads();

        const int n_base = cur_tile * MQA_BN;
        const uint32_t sk_cur = (stage == 0) ? sk_base0 : sk_base1;
        const float* s_ksc = s_ksc_all + stage * MQA_BN;

        if (m_idx < M) {
            float* lrow = logits + (size_t)m_idx * logits_stride_m + n_base;
            if (n_base >= ke_i || (n_base + MQA_BN) <= ks_i) {
                int c0 = lane << 1;
                if (n_base + c0 < N) lrow[c0] = -INFINITY;
                if (n_base + c0 + 1 < N) lrow[c0 + 1] = -INFINITY;
            } else {
                #pragma unroll
                for (int nt_grp = 0; nt_grp < 2; ++nt_grp) {
                    const int n_off = nt_grp * 32;
                    if ((n_base + n_off) >= ke_i || (n_base + n_off + 32) <= ks_i) {
                        if (gid == 0) {
                            #pragma unroll
                            for (int j = 0; j < 4; ++j) {
                                int a0 = n_base + n_off + j * 8 + tid_g * 2;
                                if (a0 < N) lrow[n_off + j * 8 + tid_g * 2] = -INFINITY;
                                if (a0 + 1 < N) lrow[n_off + j * 8 + tid_g * 2 + 1] = -INFINITY;
                            }
                        }
                        continue;
                    }

                    float c0[4][4] = {{0.f}};
                    float c1[4][4] = {{0.f}};

                    const int br0 = n_off + b_row_off;
                    const int br1 = n_off + 16 + b_row_off;
                    const int ar0 = a_row_off;
                    const int ar1 = 16 + a_row_off;

                    #pragma unroll
                    for (int ks_step = 0; ks_step < 8; ++ks_step) {
                        uint32_t a0, a1, a2, a3;
                        uint32_t d0, d1, d2, d3;
                        uint32_t b00, b01, b10, b11;
                        uint32_t b20, b21, b30, b31;

                        const int ac = (ks_step << 1) + a_ch_off;
                        const int bc = (ks_step << 1) + b_ch_off;
                        ldmatrix_x4(a0, a1, a2, a3, sq_w_base + mqa_swz_byte_off(ar0, ac));
                        ldmatrix_x4(b00, b01, b10, b11, sk_cur + mqa_swz_byte_off(br0, bc));
                        ldmatrix_x4(b20, b21, b30, b31, sk_cur + mqa_swz_byte_off(br1, bc));

                        mma_m16n8k16_bf16(c0[0][0], c0[0][1], c0[0][2], c0[0][3], a0, a1, a2, a3, b00, b01);
                        mma_m16n8k16_bf16(c0[1][0], c0[1][1], c0[1][2], c0[1][3], a0, a1, a2, a3, b10, b11);
                        mma_m16n8k16_bf16(c0[2][0], c0[2][1], c0[2][2], c0[2][3], a0, a1, a2, a3, b20, b21);
                        mma_m16n8k16_bf16(c0[3][0], c0[3][1], c0[3][2], c0[3][3], a0, a1, a2, a3, b30, b31);

                        ldmatrix_x4(d0, d1, d2, d3, sq_w_base + mqa_swz_byte_off(ar1, ac));
                        mma_m16n8k16_bf16(c1[0][0], c1[0][1], c1[0][2], c1[0][3], d0, d1, d2, d3, b00, b01);
                        mma_m16n8k16_bf16(c1[1][0], c1[1][1], c1[1][2], c1[1][3], d0, d1, d2, d3, b10, b11);
                        mma_m16n8k16_bf16(c1[2][0], c1[2][1], c1[2][2], c1[2][3], d0, d1, d2, d3, b20, b21);
                        mma_m16n8k16_bf16(c1[3][0], c1[3][1], c1[3][2], c1[3][3], d0, d1, d2, d3, b30, b31);
                    }

                    #pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        float s0 = fmaxf(0.f, c0[j][0]) * w0 + fmaxf(0.f, c0[j][2]) * w1
                                 + fmaxf(0.f, c1[j][0]) * w2 + fmaxf(0.f, c1[j][2]) * w3;
                        float s1 = fmaxf(0.f, c0[j][1]) * w0 + fmaxf(0.f, c0[j][3]) * w1
                                 + fmaxf(0.f, c1[j][1]) * w2 + fmaxf(0.f, c1[j][3]) * w3;
                        s0 += __shfl_xor_sync(0xffffffffu, s0, 4);
                        s0 += __shfl_xor_sync(0xffffffffu, s0, 8);
                        s0 += __shfl_xor_sync(0xffffffffu, s0, 16);
                        s1 += __shfl_xor_sync(0xffffffffu, s1, 4);
                        s1 += __shfl_xor_sync(0xffffffffu, s1, 8);
                        s1 += __shfl_xor_sync(0xffffffffu, s1, 16);
                        if (gid == 0) {
                            int loff = n_off + j * 8 + tid_g * 2;
                            int gn0 = n_base + loff;
                            int gn1 = gn0 + 1;
                            if (gn0 < N) lrow[loff]     = (gn0 >= ks_i && gn0 < ke_i) ? (s0 * s_ksc[loff])     : -INFINITY;
                            if (gn1 < N) lrow[loff + 1] = (gn1 >= ks_i && gn1 < ke_i) ? (s1 * s_ksc[loff + 1]) : -INFINITY;
                        }
                    }
                }
            }
        }
        __syncthreads();
        stage ^= 1;
    }
}

// ---------------------------------------------------------------------------
// Fast 2-Pass 11-bit Coarse Histogram + SMEM Candidate Buffer Exact TopK-K
// Pass 0: aligned float4 top-11-bit coarse histogram (2048 bins = 8 KB SMEM).
// Pass 1: aligned float4 scan emits strictly greater elements (> chosen_b) to
//         s_out[512] AND records (idx, key) for chosen_b into SMEM candidate
//         buffers (s_cand_idx[2048] + s_cand_key[2048] = 16 KB) alongside the
//         fine 11-bit histogram. When chosen_cnt <= 2048 (99.99% of rows),
//         fine selection + exact 10-bit tie-break run purely in SMEM (0 extra
//         HBM reads -> 2 total HBM scans, bit-exact on all 32 float32 bits).
//         Only falls back to HBM Pass 2+ if chosen_cnt > 2048.
// ---------------------------------------------------------------------------
static constexpr uint32_t TOPK_CAND_CAP = 2048u;

__device__ __forceinline__ uint32_t float_to_ordered_u32(float f) {
    uint32_t u = __float_as_uint(f);
    if (u == 0x80000000u) u = 0u;  // canonicalize -0.0f to +0.0f for deterministic tie-breaks
    uint32_t mask = (uint32_t)(-(int32_t)(u >> 31)) | 0x80000000u;
    return u ^ mask;
}

template <int THREADS>
__global__ __launch_bounds__(THREADS, (THREADS == 512 ? 2 : 4)) void topk_per_row_radix11_kernel(
    const float* __restrict__ logits,
    const int32_t* __restrict__ cu_ks,
    const int32_t* __restrict__ cu_ke,
    int32_t* __restrict__ out_indices,
    int M,
    int N,
    int logits_stride_m,
    int K) {
    static_assert(THREADS == 256 || THREADS == 512, "THREADS must be 256 or 512");
    constexpr int WARPS = THREADS >> 5;
    constexpr int H2048_PER_T = 2048 / THREADS;
    constexpr int H1024_PER_T = 1024 / THREADS;
    constexpr int H2048_PER_W = 2048 / WARPS;
    constexpr int H2048_W_ITERS = H2048_PER_W >> 5;
    constexpr int H1024_PER_W = 1024 / WARPS;
    constexpr int H1024_W_ITERS = H1024_PER_W >> 5;

    __shared__ uint32_t s_hist[2048];
    __shared__ int32_t s_cand_idx[TOPK_CAND_CAP];
    __shared__ uint32_t s_cand_key[TOPK_CAND_CAP];
    __shared__ int32_t s_out[512];
    __shared__ uint32_t s_chunk_sum[WARPS];
    __shared__ uint32_t s_chosen;
    __shared__ uint32_t s_k_rem;
    __shared__ uint32_t s_chosen_cnt;
    __shared__ uint32_t s_out_cnt;
    __shared__ uint32_t s_cand_cnt;
    __shared__ uint32_t s_fine_thresh;
    __shared__ uint32_t s_fine_rem;
    __shared__ uint32_t s_fine_cnt;
    __shared__ uint32_t s_exact_key;
    __shared__ uint32_t s_low_cnt;
    __shared__ uint32_t s_any_nonfin;
    __shared__ uint32_t s_tie_bin;
    __shared__ uint32_t s_tie_below;
    __shared__ uint32_t s_tie_in_bin;

    const int row = blockIdx.x;
    if (row >= M) return;
    const int tid = threadIdx.x;

    const int32_t ks = max(0, cu_ks[row]);
    const int32_t ke = min(N, cu_ke[row]);
    const int32_t len = max(0, ke - ks);
    int32_t* dst = out_indices + (size_t)row * K;

    if (len <= K) {
        // Only emit finite entries (e.g. after candidate block masking), ascending, -1 padded
        uint32_t out_cnt = 0;
        if (tid == 0) {
            s_out_cnt = 0u;
            s_any_nonfin = 0u;
        }
        __syncthreads();
        const float* lrow0 = logits + (size_t)row * logits_stride_m + ks;
        for (int i = tid; i < len; i += THREADS) {
            if (!isfinite(lrow0[i])) atomicExch(&s_any_nonfin, 1u);
        }
        __syncthreads();
        if (s_any_nonfin == 0u) {
            for (int i = tid; i < K; i += THREADS) dst[i] = (i < len) ? i : -1;
            return;
        }
        if (tid == 0) {
            for (int i = 0; i < len; ++i) {
                if (isfinite(lrow0[i])) dst[out_cnt++] = i;
            }
            while ((int)out_cnt < K) dst[out_cnt++] = -1;
        }
        return;
    }

    const float* lrow = logits + (size_t)row * logits_stride_m + ks;
    int32_t* out_buf = (K <= 512) ? s_out : dst;

    // Alignment peel so every row gets vectorized 16-byte float4 HBM loads regardless of ks
    uintptr_t addr = reinterpret_cast<uintptr_t>(lrow);
    int lead = (int)(((16u - (addr & 15u)) & 15u) >> 2);
    if (lead > len) lead = len;
    int body_len = (len - lead) & ~3;
    int tail_start = lead + body_len;

    auto scan_lrow = [&](auto&& fn) {
        if (tid < lead) fn(tid, lrow[tid]);
        const float4* lv = reinterpret_cast<const float4*>(lrow + lead);
        int nv = body_len >> 2;
        for (int vi = tid; vi < nv; vi += THREADS) {
            float4 v = lv[vi];
            int base_i = lead + (vi << 2);
            fn(base_i + 0, v.x);
            fn(base_i + 1, v.y);
            fn(base_i + 2, v.z);
            fn(base_i + 3, v.w);
        }
        for (int i = tail_start + tid; i < len; i += THREADS) {
            fn(i, lrow[i]);
        }
    };

    // Clear 2048-bin histogram
#pragma unroll
    for (int i = 0; i < H2048_PER_T; ++i) s_hist[tid + i * THREADS] = 0u;
    if (tid == 0) {
        s_out_cnt = 0u;
        s_cand_cnt = 0u;
    }
    __syncthreads();

    // Pass 0: vectorized float4 scan for top 11 bits (shift=21), finite values only
    scan_lrow([&](int /*idx*/, float v) {
        if (isfinite(v)) atomicAdd(&s_hist[float_to_ordered_u32(v) >> 21], 1u);
    });
    __syncthreads();

    // WARPS warps reduce H2048_PER_W bins each, then tid 0 finds the exact coarse bucket
    {
        int wid = tid >> 5;
        int lane = tid & 31;
        uint32_t my_sum = 0u;
        int base = wid * H2048_PER_W;
#pragma unroll
        for (int k = 0; k < H2048_W_ITERS; ++k) my_sum += s_hist[base + lane + k * 32];
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) my_sum += __shfl_xor_sync(0xffffffffu, my_sum, off);
        if (lane == 0) s_chunk_sum[wid] = my_sum;
    }
    __syncthreads();

    if (tid == 0) {
        uint32_t total_fin = 0u;
        for (int c = 0; c < WARPS; ++c) total_fin += s_chunk_sum[c];
        if (total_fin <= (uint32_t)K) {
            // Fewer than K finite elements (e.g. candidate masking) -> emit all finite!
            s_chosen = 0u;
            s_k_rem = 0xFFFFFFFFu;
            s_chosen_cnt = 0u;
        } else {
            uint32_t acc = 0u;
            int chosen_chunk = 0;
            for (int c = WARPS - 1; c >= 0; --c) {
                if (acc + s_chunk_sum[c] >= (uint32_t)K) {
                    chosen_chunk = c;
                    break;
                }
                acc += s_chunk_sum[c];
            }
            uint32_t chosen = 0u;
            uint32_t c_cnt = 0u;
            for (int b = chosen_chunk * H2048_PER_W + (H2048_PER_W - 1); b >= chosen_chunk * H2048_PER_W; --b) {
                uint32_t cnt = s_hist[b];
                if (acc + cnt >= (uint32_t)K) {
                    chosen = (uint32_t)b;
                    s_k_rem = (uint32_t)K - acc;
                    c_cnt = cnt;
                    break;
                }
                acc += cnt;
            }
            s_chosen = chosen;
            s_chosen_cnt = c_cnt;
        }
    }
    __syncthreads();

    const uint32_t chosen_b = s_chosen;
    const uint32_t k_rem = s_k_rem;
    const uint32_t chosen_cnt = s_chosen_cnt;

    auto sort_and_store_out = [&]() {
        if (K == 512) {
            uint32_t* s_idx = s_hist;  // reuse 2048-uint32 SMEM!
            if constexpr (THREADS == 512) {
                int32_t v0 = s_out[tid];
                s_idx[tid] = (v0 < 0) ? 0x7FFFFFFFu : (uint32_t)v0;
                __syncthreads();
                for (int size = 2; size <= 512; size <<= 1) {
                    for (int stride = size >> 1; stride > 0; stride >>= 1) {
                        if (tid < 256) {
                            int pos = 2 * tid - (tid & (stride - 1));
                            uint32_t a = s_idx[pos];
                            uint32_t b = s_idx[pos + stride];
                            bool asc = ((pos & size) == 0);
                            if ((a > b) == asc) {
                                s_idx[pos] = b;
                                s_idx[pos + stride] = a;
                            }
                        }
                        __syncthreads();
                    }
                }
                uint32_t r0 = s_idx[tid];
                dst[tid] = (r0 == 0x7FFFFFFFu) ? -1 : (int32_t)r0;
            } else {
                int32_t v0 = s_out[tid];
                int32_t v1 = s_out[tid + 256];
                s_idx[tid]       = (v0 < 0) ? 0x7FFFFFFFu : (uint32_t)v0;
                s_idx[tid + 256] = (v1 < 0) ? 0x7FFFFFFFu : (uint32_t)v1;
                __syncthreads();
                for (int size = 2; size <= 512; size <<= 1) {
                    for (int stride = size >> 1; stride > 0; stride >>= 1) {
                        int pos = 2 * tid - (tid & (stride - 1));
                        uint32_t a = s_idx[pos];
                        uint32_t b = s_idx[pos + stride];
                        bool asc = ((pos & size) == 0);
                        if ((a > b) == asc) {
                            s_idx[pos] = b;
                            s_idx[pos + stride] = a;
                        }
                        __syncthreads();
                    }
                }
                uint32_t r0 = s_idx[tid], r1 = s_idx[tid + 256];
                dst[tid]       = (r0 == 0x7FFFFFFFu) ? -1 : (int32_t)r0;
                dst[tid + 256] = (r1 == 0x7FFFFFFFu) ? -1 : (int32_t)r1;
            }
        } else if (K < 512) {
            for (int i = tid; i < K; i += THREADS) dst[i] = s_out[i];
        }
    };

    if (k_rem == 0xFFFFFFFFu) {
        // Emit every finite index, then sort ascending with -1 at end
        scan_lrow([&](int idx, float v) {
            if (isfinite(v)) {
                uint32_t pos = atomicAdd(&s_out_cnt, 1u);
                if (pos < (uint32_t)K) out_buf[pos] = idx;
            }
        });
        __syncthreads();
        uint32_t written = s_out_cnt;
        for (uint32_t i = written + tid; i < (uint32_t)K; i += THREADS) out_buf[i] = -1;
        __syncthreads();
        sort_and_store_out();
        return;
    }

    // Pass 1: emit all strictly greater elements (> chosen_b) AND (when needed) build
    // fine 11-bit histogram + record (idx, key) in SMEM for elements inside chosen_b!
    const bool exact_bucket_fit = (k_rem == chosen_cnt);
    const bool use_smem_cand = (!exact_bucket_fit) && (chosen_cnt <= TOPK_CAND_CAP);

    if (!exact_bucket_fit) {
#pragma unroll
        for (int i = 0; i < H2048_PER_T; ++i) s_hist[tid + i * THREADS] = 0u;
    }
    __syncthreads();

    scan_lrow([&](int idx, float v) {
        if (!isfinite(v)) return;
        uint32_t key = float_to_ordered_u32(v);
        uint32_t b = key >> 21;
        if (b > chosen_b) {
            uint32_t pos = atomicAdd(&s_out_cnt, 1u);
            if (pos < (uint32_t)K) out_buf[pos] = idx;
        } else if (b == chosen_b) {
            if (exact_bucket_fit) {
                uint32_t pos = atomicAdd(&s_out_cnt, 1u);
                if (pos < (uint32_t)K) out_buf[pos] = idx;
            } else {
                uint32_t fb = (key >> 10) & 0x7FFu;
                atomicAdd(&s_hist[fb], 1u);
                if (use_smem_cand) {
                    uint32_t cpos = atomicAdd(&s_cand_cnt, 1u);
                    if (cpos < TOPK_CAND_CAP) {
                        s_cand_idx[cpos] = idx;
                        s_cand_key[cpos] = key;
                    }
                }
            }
        }
    });
    __syncthreads();

    // ---- Barrier-uniformity contract for the rest of the kernel -------------------------------
    // Every branch below that contains a __syncthreads() is decided ONLY by
    //   (a) kernel arguments / values derived from them,
    //   (b) values tid 0 published before a barrier and that are never written again, or
    //   (c) a snapshot of s_out_cnt / s_cand_cnt taken directly after a barrier B1 whose next
    //       writer sits behind a later barrier B2 that every thread has to pass first.
    // No thread can therefore observe a counter that another warp is already bumping, so all
    // threads of the CTA take identical branches and reach an identical __syncthreads() sequence
    // (a late warp skipping a barrier-carrying branch would hang the whole CTA).
    const uint32_t out_p1 = s_out_cnt;    // next writer: behind the two fine-select barriers below
    const uint32_t cand_p1 = s_cand_cnt;  // next writer: fallback reset, behind the same two barriers

    if (out_p1 < (uint32_t)K) {
        // Find fine 11-bit threshold inside chosen_b
        {
            int wid = tid >> 5;
            int lane = tid & 31;
            uint32_t my_sum = 0u;
            int base = wid * H2048_PER_W;
#pragma unroll
            for (int k = 0; k < H2048_W_ITERS; ++k) my_sum += s_hist[base + lane + k * 32];
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) my_sum += __shfl_xor_sync(0xffffffffu, my_sum, off);
            if (lane == 0) s_chunk_sum[wid] = my_sum;
        }
        __syncthreads();

        if (tid == 0) {
            uint32_t acc = 0u;
            int chosen_chunk = 0;
            for (int c = WARPS - 1; c >= 0; --c) {
                if (acc + s_chunk_sum[c] >= k_rem) {
                    chosen_chunk = c;
                    break;
                }
                acc += s_chunk_sum[c];
            }
            uint32_t fine = 0u;
            uint32_t f_cnt = 0u;
            for (int b = chosen_chunk * H2048_PER_W + (H2048_PER_W - 1); b >= chosen_chunk * H2048_PER_W; --b) {
                uint32_t cnt = s_hist[b];
                if (acc + cnt >= k_rem) {
                    fine = (uint32_t)b;
                    s_fine_rem = k_rem - acc;
                    f_cnt = cnt;
                    break;
                }
                acc += cnt;
            }
            s_fine_thresh = (chosen_b << 11) | fine;
            s_fine_cnt = f_cnt;
        }
        __syncthreads();

        const uint32_t ft = s_fine_thresh;  // top 22 bits (sign + 8 exp + 13 mantissa bits)
        const uint32_t fine_rem = s_fine_rem;
        const uint32_t fine_cnt = s_fine_cnt;
        const bool exact_fine_fit = (fine_rem == fine_cnt);

        auto find_exact_low10 = [&]() {
            int wid = tid >> 5;
            int lane = tid & 31;
            uint32_t my_sum = 0u;
            int base = wid * H1024_PER_W;
#pragma unroll
            for (int k = 0; k < H1024_W_ITERS; ++k) my_sum += s_hist[base + lane + k * 32];
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) my_sum += __shfl_xor_sync(0xffffffffu, my_sum, off);
            if (lane == 0) s_chunk_sum[wid] = my_sum;
            __syncthreads();
            if (tid == 0) {
                uint32_t acc = 0u;
                int chosen_chunk = 0;
                for (int c = WARPS - 1; c >= 0; --c) {
                    if (acc + s_chunk_sum[c] >= fine_rem) {
                        chosen_chunk = c;
                        break;
                    }
                    acc += s_chunk_sum[c];
                }
                uint32_t low_b = 0u;
                uint32_t l_cnt = 0u;
                for (int b = chosen_chunk * H1024_PER_W + (H1024_PER_W - 1); b >= chosen_chunk * H1024_PER_W; --b) {
                    uint32_t cnt = s_hist[b];
                    if (acc + cnt >= fine_rem) {
                        low_b = (uint32_t)b;
                        l_cnt = cnt;
                        break;
                    }
                    acc += cnt;
                }
                s_exact_key = (ft << 10) | low_b;
                s_low_cnt = l_cnt;
            }
            __syncthreads();
        };

        // ---- Ties on the full 32-bit key (key == exact_key) -----------------------------------
        // `need = K - out_before` slots are still open and they all go to ties. If every tie fits,
        // all of them are emitted; otherwise the `need` LOWEST row indices win, so the selected
        // set no longer depends on which warp reaches atomicAdd first (deterministic output).
        // Both helpers must be entered right after a __syncthreads() that follows the last
        // "> exact_key" emit, and both snapshot s_out_cnt and then pass one more barrier before
        // any thread bumps it again (rule (c) above).

        // Tie candidates held in SMEM (s_cand_idx / s_cand_key, cand_cnt <= TOPK_CAND_CAP).
        auto emit_ties_smem = [&](uint32_t cand_cnt, uint32_t exact_key) {
            const uint32_t out_before = s_out_cnt;
            const uint32_t tie_cnt = s_low_cnt;
            __syncthreads();
            if (out_before < (uint32_t)K) {
                const uint32_t need = (uint32_t)K - out_before;
                if (tie_cnt <= need) {
                    // Every tie is taken: the set is fixed, only the (later sorted) slot order varies.
                    for (uint32_t i = tid; i < cand_cnt; i += THREADS) {
                        if (s_cand_key[i] == exact_key) {
                            uint32_t pos = atomicAdd(&s_out_cnt, 1u);
                            if (pos < (uint32_t)K) out_buf[pos] = s_cand_idx[i];
                        }
                    }
                } else {
                    // More ties than open slots: rank = number of ties with a smaller row index.
                    // Row indices are unique, so ranks are unique and rank < need selects exactly
                    // the `need` lowest indices into the disjoint slots [out_before, K).
                    for (uint32_t i = tid; i < cand_cnt; i += THREADS) {
                        if (s_cand_key[i] != exact_key) continue;
                        const int32_t my_idx = s_cand_idx[i];
                        uint32_t rank = 0u;
                        for (uint32_t j = 0; j < cand_cnt; ++j) {
                            rank += (uint32_t)(s_cand_key[j] == exact_key && s_cand_idx[j] < my_idx);
                        }
                        if (rank < need) {
                            out_buf[out_before + rank] = my_idx;
                            atomicAdd(&s_out_cnt, 1u);
                        }
                    }
                }
            }
            __syncthreads();
        };

        // Scan row indices [w_lo, w_lo + w_span): the full row reuses the vectorized float4 scan.
        auto scan_window = [&](uint32_t w_lo, uint32_t w_span, auto&& fn) {
            if (w_lo == 0u && w_span == (uint32_t)len) {
                scan_lrow(fn);
                return;
            }
            const uint32_t w_end = w_lo + w_span;
            for (uint32_t i = w_lo + (uint32_t)tid; i < w_end; i += THREADS) fn((int)i, lrow[i]);
        };

        // Ties that only live in HBM (fine bucket larger than the SMEM candidate buffer).
        // With more ties than open slots, an ascending 11-bit-per-level radix select over the ROW
        // INDEX finds idx_limit such that exactly `need` ties have index < idx_limit. Level 0 is
        // one vectorized row scan; deeper levels only rescan a single <= len/2048-wide window.
        // float_to_ordered_u32 is a bijection on bit patterns, so key == exact_key implies finite.
        auto emit_ties_hbm = [&](uint32_t exact_key) {
            const uint32_t out_before = s_out_cnt;
            const uint32_t tie_cnt = s_low_cnt;
            __syncthreads();
            if (out_before < (uint32_t)K) {
                const uint32_t need = (uint32_t)K - out_before;
                uint32_t idx_limit = (uint32_t)len;  // ties with row index < idx_limit are emitted
                if (tie_cnt > need) {
                    uint32_t win_lo = 0u;            // index window [win_lo, win_lo + win_span)
                    uint32_t win_span = (uint32_t)len;
                    uint32_t need_rem = need;        // ties still wanted from the window (>= 1)
                    bool resolved = false;
                    // <= 3 levels for len < 2^31. win_lo / win_span / need_rem / resolved only ever
                    // change from values tid 0 published before a barrier -> CTA-uniform loop.
                    while (!resolved) {
                        int shift = 0;
                        while (((win_span - 1u) >> shift) >= 2048u) ++shift;
#pragma unroll
                        for (int i = 0; i < H2048_PER_T; ++i) s_hist[tid + i * THREADS] = 0u;
                        __syncthreads();
                        scan_window(win_lo, win_span, [&](int idx, float v) {
                            if (float_to_ordered_u32(v) == exact_key) {
                                atomicAdd(&s_hist[((uint32_t)idx - win_lo) >> shift], 1u);
                            }
                        });
                        __syncthreads();
                        {
                            int wid = tid >> 5;
                            int lane = tid & 31;
                            uint32_t my_sum = 0u;
                            int base = wid * H2048_PER_W;
#pragma unroll
                            for (int k = 0; k < H2048_W_ITERS; ++k) my_sum += s_hist[base + lane + k * 32];
#pragma unroll
                            for (int off = 16; off > 0; off >>= 1) my_sum += __shfl_xor_sync(0xffffffffu, my_sum, off);
                            if (lane == 0) s_chunk_sum[wid] = my_sum;
                        }
                        __syncthreads();
                        if (tid == 0) {
                            // First (lowest) bin whose cumulative tie count reaches need_rem.
                            uint32_t acc = 0u;
                            int c = 0;
                            while (c < WARPS - 1 && acc + s_chunk_sum[c] < need_rem) {
                                acc += s_chunk_sum[c];
                                ++c;
                            }
                            int b = c * H2048_PER_W;
                            const int b_last = b + H2048_PER_W - 1;
                            while (b < b_last && acc + s_hist[b] < need_rem) {
                                acc += s_hist[b];
                                ++b;
                            }
                            s_tie_bin = (uint32_t)b;
                            s_tie_below = acc;  // ties in lower bins, always < need_rem
                            s_tie_in_bin = s_hist[b];
                        }
                        __syncthreads();
                        const uint32_t in_bin = s_tie_in_bin;
                        need_rem -= s_tie_below;
                        win_lo += s_tie_bin << shift;
                        if (need_rem >= in_bin || shift == 0) {
                            // The whole bin is taken (always true at shift 0: one index per bin).
                            idx_limit = win_lo + (1u << shift);
                            resolved = true;
                        } else {
                            win_span = min(1u << shift, (uint32_t)len - win_lo);
                        }
                    }
                }
                scan_lrow([&](int idx, float v) {
                    if (float_to_ordered_u32(v) == exact_key && (uint32_t)idx < idx_limit) {
                        uint32_t pos = atomicAdd(&s_out_cnt, 1u);
                        if (pos < (uint32_t)K) out_buf[pos] = idx;
                    }
                });
            }
            __syncthreads();
        };

        if (use_smem_cand && cand_p1 <= TOPK_CAND_CAP) {
            // Fast path (99.99% of rows): collect directly from SMEM candidate buffer (0 HBM reads!)
            const uint32_t cand_cnt = cand_p1;
            for (uint32_t i = tid; i < cand_cnt; i += THREADS) {
                uint32_t k22 = s_cand_key[i] >> 10;
                if (k22 > ft || (exact_fine_fit && k22 == ft)) {
                    uint32_t pos = atomicAdd(&s_out_cnt, 1u);
                    if (pos < (uint32_t)K) out_buf[pos] = s_cand_idx[i];
                }
            }
            __syncthreads();
            const uint32_t out_p2 = s_out_cnt;  // next writer: behind the two histogram barriers below

            if (!exact_fine_fit && out_p2 < (uint32_t)K) {
                // Exact 10-bit tie-break in SMEM over bottom 10 mantissa bits (0 HBM reads!)
#pragma unroll
                for (int i = 0; i < H1024_PER_T; ++i) s_hist[tid + i * THREADS] = 0u;
                __syncthreads();
                for (uint32_t i = tid; i < cand_cnt; i += THREADS) {
                    uint32_t key = s_cand_key[i];
                    if ((key >> 10) == ft) atomicAdd(&s_hist[key & 0x3FFu], 1u);
                }
                __syncthreads();
                find_exact_low10();
                const uint32_t exact_key = s_exact_key;

                for (uint32_t i = tid; i < cand_cnt; i += THREADS) {
                    uint32_t key = s_cand_key[i];
                    if ((key >> 10) == ft && key > exact_key) {
                        uint32_t pos = atomicAdd(&s_out_cnt, 1u);
                        if (pos < (uint32_t)K) out_buf[pos] = s_cand_idx[i];
                    }
                }
                __syncthreads();
                emit_ties_smem(cand_cnt, exact_key);
            }
        } else {
            // Fallback (chosen_cnt > 2048): HBM Pass 2 collects > ft and resolves bottom 10 bits
            const bool cache_fine_cand = (!exact_fine_fit) && (fine_cnt <= TOPK_CAND_CAP);
            if (!exact_fine_fit) {
#pragma unroll
                for (int i = 0; i < H1024_PER_T; ++i) s_hist[tid + i * THREADS] = 0u;
                if (tid == 0) s_cand_cnt = 0u;  // every thread took its cand_p1 snapshot two barriers ago
            }
            __syncthreads();

            scan_lrow([&](int idx, float v) {
                if (!isfinite(v)) return;
                uint32_t key = float_to_ordered_u32(v);
                if ((key >> 21) == chosen_b) {
                    uint32_t k22 = key >> 10;
                    if (k22 > ft || (exact_fine_fit && k22 == ft)) {
                        uint32_t pos = atomicAdd(&s_out_cnt, 1u);
                        if (pos < (uint32_t)K) out_buf[pos] = idx;
                    } else if (k22 == ft) {
                        atomicAdd(&s_hist[key & 0x3FFu], 1u);
                        if (cache_fine_cand) {
                            uint32_t cpos = atomicAdd(&s_cand_cnt, 1u);
                            if (cpos < TOPK_CAND_CAP) {
                                s_cand_idx[cpos] = idx;
                                s_cand_key[cpos] = key;
                            }
                        }
                    }
                }
            });
            __syncthreads();
            const uint32_t out_p2 = s_out_cnt;    // next writer: behind find_exact_low10()'s barriers
            const uint32_t cand_p2 = s_cand_cnt;  // never written again

            if (!exact_fine_fit && out_p2 < (uint32_t)K) {
                find_exact_low10();
                const uint32_t exact_key = s_exact_key;

                if (cache_fine_cand && cand_p2 <= TOPK_CAND_CAP) {
                    for (uint32_t i = tid; i < cand_p2; i += THREADS) {
                        if (s_cand_key[i] > exact_key) {
                            uint32_t pos = atomicAdd(&s_out_cnt, 1u);
                            if (pos < (uint32_t)K) out_buf[pos] = s_cand_idx[i];
                        }
                    }
                    __syncthreads();
                    emit_ties_smem(cand_p2, exact_key);
                } else {
                    if (s_low_cnt < fine_cnt) {  // published by tid 0, never rewritten -> uniform
                        scan_lrow([&](int idx, float v) {
                            if (!isfinite(v)) return;
                            uint32_t key = float_to_ordered_u32(v);
                            if ((key >> 10) == ft && key > exact_key) {
                                uint32_t pos = atomicAdd(&s_out_cnt, 1u);
                                if (pos < (uint32_t)K) out_buf[pos] = idx;
                            }
                        });
                        __syncthreads();
                    }
                    emit_ties_hbm(exact_key);
                }
            }
        }

        // Every path above ends in a __syncthreads() with no s_out_cnt writer left.
        uint32_t written = s_out_cnt;
        for (uint32_t i = written + tid; i < (uint32_t)K; i += THREADS) {
            out_buf[i] = -1;
        }
        __syncthreads();
    }  // end if (out_p1 < K)

    // Sort 512 output indices ascending (with -1 at end), matching upstream contract & coalescing attention!
    sort_and_store_out();
}

// Per-device one-time opt-in to > 48 KiB dynamic SMEM for the MQA logits kernel.
// cudaFuncSetAttribute applies to the current device's context only, so the "done" state is one
// bit per device ordinal (lock-free, safe for concurrent host threads) and a bit is set only
// after the attribute call succeeded - a failed or skipped call is retried on the next launch.
// Device ordinals >= 64 are not cached and simply re-apply the (idempotent) attribute each time.
static int mqa_ensure_dynamic_smem(int smem_bytes) {
    static std::atomic<uint64_t> configured_mask{0};
    int dev = -1;
    if (cudaGetDevice(&dev) != cudaSuccess) {
        (void)cudaGetLastError();
        return -2;
    }
    const uint64_t bit = (dev >= 0 && dev < 64) ? (1ULL << dev) : 0ULL;
    if ((configured_mask.load(std::memory_order_acquire) & bit) != 0ULL) return 0;
    if (cudaFuncSetAttribute(
            mqa_logits_tc_h32_d128_kernel,
            cudaFuncAttributeMaxDynamicSharedMemorySize,
            smem_bytes) != cudaSuccess) {
        (void)cudaGetLastError();  // clear the sticky error so it is not blamed on a later launch
        return -2;
    }
    if (bit != 0ULL) configured_mask.fetch_or(bit, std::memory_order_release);
    return 0;
}

}  // namespace

extern "C" {

int hdlab_fp8_e4m3_to_bf16(
    const void* src_u8,
    void* dst_bf16,
    int64_t n_elems,
    void* stream_ptr) {
    if (n_elems <= 0) return 0;
    // Each thread reads 8 source bytes as one uint2 and writes 16 destination bytes as one uint4.
    if (!src_u8 || !dst_bf16 || (reinterpret_cast<uintptr_t>(src_u8) & 7u) != 0u ||
        (reinterpret_cast<uintptr_t>(dst_bf16) & 15u) != 0u) return -1;
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    if (n_elems > int64_t(0x7fffffff) * 256 * 8) return -1;
    int64_t n_vec = (n_elems + 7) / 8;
    int threads = 256;
    int blocks = (int)((n_vec + threads - 1) / threads);
    fp8_e4m3_to_bf16_vec_kernel<<<blocks, threads, 0, stream>>>(
        reinterpret_cast<const uint8_t*>(src_u8),
        reinterpret_cast<uint16_t*>(dst_bf16),
        (size_t)n_elems);
    return (cudaGetLastError() == cudaSuccess) ? 0 : -2;
}

int hdlab_mqa_logits_tc_h32_d128(
    const void* q_bf16,
    const void* k_bf16,
    const void* k_scale,
    const void* weights,
    const void* cu_ks,
    const void* cu_ke,
    void* logits,
    int M,
    int N,
    int logits_stride_m,
    void* stream_ptr) {
    if (M <= 0 || N <= 0) return 0;
    // cp.async copies Q and K in 16-byte chunks; the other arrays use 4-byte accesses.
    // Rows of `logits` must not overlap: the kernel writes all N columns of every row.
    if (!q_bf16 || !k_bf16 || !k_scale || !weights || !cu_ks || !cu_ke || !logits ||
        ((reinterpret_cast<uintptr_t>(q_bf16) | reinterpret_cast<uintptr_t>(k_bf16)) & 15u) != 0u ||
        ((reinterpret_cast<uintptr_t>(k_scale) | reinterpret_cast<uintptr_t>(weights) |
          reinterpret_cast<uintptr_t>(cu_ks) | reinterpret_cast<uintptr_t>(cu_ke) |
          reinterpret_cast<uintptr_t>(logits)) & 3u) != 0u ||
        logits_stride_m < N) return -1;
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    const size_t smem_bytes =
        (2 * MQA_BN * MQA_D + MQA_BM * 32 * MQA_D) * sizeof(uint16_t) +
        (2 * MQA_BN) * sizeof(float);  // 66,048 B (~64.5 KiB -> 2 CTAs/SM!)
    if (mqa_ensure_dynamic_smem((int)smem_bytes) != 0) return -2;
    int total_tiles = (N + MQA_BN - 1) / MQA_BN;
    int m_blocks = (M + MQA_BM - 1) / MQA_BM;
    // Target ~384-768 CTAs across 98-128 SMs (2 CTAs/SM -> 2-4 waves)
    int target_splits = (m_blocks >= 64) ? 6 : ((m_blocks >= 32) ? 12 : 24);
    int num_splits = (total_tiles < target_splits) ? total_tiles : target_splits;
    if (num_splits < 1) num_splits = 1;
    dim3 grid(m_blocks, num_splits);
    mqa_logits_tc_h32_d128_kernel<<<grid, 128, smem_bytes, stream>>>(
        reinterpret_cast<const uint16_t*>(q_bf16),
        reinterpret_cast<const uint16_t*>(k_bf16),
        reinterpret_cast<const float*>(k_scale),
        reinterpret_cast<const float*>(weights),
        reinterpret_cast<const int32_t*>(cu_ks),
        reinterpret_cast<const int32_t*>(cu_ke),
        reinterpret_cast<float*>(logits),
        M, N, logits_stride_m, num_splits);
    return (cudaGetLastError() == cudaSuccess) ? 0 : -2;
}

int hdlab_topk_per_row_sm80(
    const void* logits,
    const void* cu_ks,
    const void* cu_ke,
    void* out_indices,
    int M,
    int N,
    int logits_stride_m,
    int K,
    void* stream_ptr) {
    if (M <= 0 || K <= 0) return 0;
    // 4-byte element accesses (the float4 row scan peels to 16 B itself); row offsets are unsigned.
    if (!logits || !cu_ks || !cu_ke || !out_indices || logits_stride_m < 0 ||
        ((reinterpret_cast<uintptr_t>(logits) | reinterpret_cast<uintptr_t>(cu_ks) |
          reinterpret_cast<uintptr_t>(cu_ke) | reinterpret_cast<uintptr_t>(out_indices)) & 3u) != 0u)
        return -1;
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    if (M <= 512) {
        topk_per_row_radix11_kernel<512><<<M, 512, 0, stream>>>(
            reinterpret_cast<const float*>(logits),
            reinterpret_cast<const int32_t*>(cu_ks),
            reinterpret_cast<const int32_t*>(cu_ke),
            reinterpret_cast<int32_t*>(out_indices),
            M, N, logits_stride_m, K);
    } else {
        topk_per_row_radix11_kernel<256><<<M, 256, 0, stream>>>(
            reinterpret_cast<const float*>(logits),
            reinterpret_cast<const int32_t*>(cu_ks),
            reinterpret_cast<const int32_t*>(cu_ke),
            reinterpret_cast<int32_t*>(out_indices),
            M, N, logits_stride_m, K);
    }
    return (cudaGetLastError() == cudaSuccess) ? 0 : -2;
}

}  // extern "C"

}  // namespace hdlab_mqa_paged

// ===========================================================================
// Part 2: mqa_logits_tc_sm80.cu
// ===========================================================================
namespace hdlab_mqa_tc_prefill {

namespace {
__device__ __forceinline__ unsigned unpack(unsigned x) {
    unsigned p=__byte_perm(x,0,0x4140), v=(p & 0x007f007fU)<<4, r;
    // Interpret the E4M3 exponent with BF16 bias, then multiply by 2^120.
    // BF16 FMA preserves subnormal inputs; all finite E4M3 values are exact.
    asm("fma.rn.bf16x2 %0, %1, %2, %3;" : "=r"(r) : "r"(v), "r"(0x7b807b80U), "r"(0U));
    return r | ((p & 0x00800080U)<<8);
}
__device__ __forceinline__ unsigned ld(const uint8_t* p) {
    return unpack(*reinterpret_cast<const uint16_t*>(p));
}
__device__ __forceinline__ void mma(float* c, unsigned a0,unsigned a1,unsigned a2,unsigned a3,unsigned b0,unsigned b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
      : "+f"(c[0]),"+f"(c[1]),"+f"(c[2]),"+f"(c[3]) : "r"(a0),"r"(a1),"r"(a2),"r"(a3),"r"(b0),"r"(b1));
}
__device__ __forceinline__ int off16(int row,int col){return row*256+(col^((row&7)*16));}
// sm_86 and sm_89 keep more values live in this kernel than sm_80. At four CTAs per SM
// (128 registers) ptxas spilled five loop-invariant ldmatrix addresses (20 B) there.
// Three CTAs per SM leave room for them; sm_80 keeps four and its machine code is unchanged.
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 860
#define HDLAB_MQA_KS_MIN_CTAS 3
#else
#define HDLAB_MQA_KS_MIN_CTAS 4
#endif
template<bool CLEAN>
__global__ __launch_bounds__(128,HDLAB_MQA_KS_MIN_CTAS) void mqa_tc_key_stationary(const uint8_t* q,const uint8_t* k,const float* sc,const float* w,
 const int* ks,const int* ke,float* out,int M,int N,int64_t qs,int64_t kst,int64_t ws,int64_t os){
    __shared__ __align__(16) uint8_t sq[8192];
    __shared__ float sw[32];
    int t=threadIdx.x,l=t&31,warp=t/32,g=l/4,c=(l&3)*2;
    if constexpr (!CLEAN) {
        int m0 = blockIdx.x * 32;
        int m1 = min(M, m0 + 32);
        int k_lo = int(blockIdx.y) * 128;
        int k_hi = k_lo + 128;
        bool any_hit = false;
        if (m0 + t < m1) {
            int lo = max(0, min(N, ks[m0 + t]));
            int hi = max(lo, min(N, ke[m0 + t]));
            if (k_lo < hi && k_hi > lo) any_hit = true;
        }
        if (!__syncthreads_or(any_hit)) return;
    }
    int nb=blockIdx.y*128+warp*32;
    unsigned br[8][4][2];
    #pragma unroll
    for(int d=0;d<8;d++){
        #pragma unroll
        for(int n=0;n<4;n++){
            int gn=nb+n*8+g;
            br[d][n][0]=gn<N?ld(k+(int64_t)gn*kst+d*16+c):0;
            br[d][n][1]=gn<N?ld(k+(int64_t)gn*kst+d*16+c+8):0;
        }
    }
    uint4 cur0=*reinterpret_cast<const uint4*>(q+(int64_t)(blockIdx.x*32)*qs+t*16);
    uint4 cur1=*reinterpret_cast<const uint4*>(q+(int64_t)(blockIdx.x*32)*qs+(t+128)*16);
    #pragma unroll 1
    for(int qi=0;qi<32;qi++){
        int m=blockIdx.x*32+qi;
        if(m>=M)break;
        uint4 nxt0=m+1<M?*reinterpret_cast<const uint4*>(q+(int64_t)(m+1)*qs+t*16):make_uint4(0,0,0,0);
        uint4 nxt1=m+1<M?*reinterpret_cast<const uint4*>(q+(int64_t)(m+1)*qs+(t+128)*16):make_uint4(0,0,0,0);
        int lo=max(0,min(N,ks[m])),hi=max(lo,min(N,ke[m]));
        if(int(blockIdx.y)*128>=hi || int(blockIdx.y)*128+128<=lo){
            if constexpr(CLEAN)if(int(blockIdx.y)*128+t<N)out[(int64_t)m*os+blockIdx.y*128+t]=-INFINITY;
            cur0=nxt0;cur1=nxt1;continue;
        }
        #pragma unroll
        for(int i=t;i<256;i+=128){
            int row=i/8,col=(i%8)*16;
            uint4 r=(i<128)?cur0:cur1;
            uint4 u0=make_uint4(unpack(r.x),unpack(r.x>>16),unpack(r.y),unpack(r.y>>16));
            uint4 u1=make_uint4(unpack(r.z),unpack(r.z>>16),unpack(r.w),unpack(r.w>>16));
            *reinterpret_cast<uint4*>(sq+off16(row,col*2))=u0;
            *reinterpret_cast<uint4*>(sq+off16(row,col*2+16))=u1;
        }
        if(t<32)sw[t]=w[(int64_t)m*ws+t];
        __syncthreads();
        float acc[2][4][4]={};
        #pragma unroll
        for(int d=0;d<8;d++){
            #pragma unroll
            for(int h=0;h<2;h++){
                unsigned a0,a1,a2,a3;
                int rr=h*16+(l&7)+((l&8)?8:0),cc=d*32+((l&16)?16:0);
                unsigned addr=static_cast<unsigned>(__cvta_generic_to_shared(sq+off16(rr,cc)));
                asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];" : "=r"(a0),"=r"(a1),"=r"(a2),"=r"(a3):"r"(addr));
                #pragma unroll
                for(int n=0;n<4;n++)mma(acc[h][n],a0,a1,a2,a3,br[d][n][0],br[d][n][1]);
            }
        }
        float ww0=sw[g],ww1=sw[g+8],ww2=sw[g+16],ww3=sw[g+24];
        float v0=0,v1=0;
        #pragma unroll
        for(int n=0;n<4;n++){
            float a=fmaxf(acc[0][n][0],0)*ww0+fmaxf(acc[0][n][2],0)*ww1;
            a+=fmaxf(acc[1][n][0],0)*ww2+fmaxf(acc[1][n][2],0)*ww3;
            float b=fmaxf(acc[0][n][1],0)*ww0+fmaxf(acc[0][n][3],0)*ww1;
            b+=fmaxf(acc[1][n][1],0)*ww2+fmaxf(acc[1][n][3],0)*ww3;
            a+=__shfl_xor_sync(0xffffffff,a,4);a+=__shfl_xor_sync(0xffffffff,a,8);a+=__shfl_xor_sync(0xffffffff,a,16);
            b+=__shfl_xor_sync(0xffffffff,b,4);b+=__shfl_xor_sync(0xffffffff,b,8);b+=__shfl_xor_sync(0xffffffff,b,16);
            if(g==n){v0=a;v1=b;}
        }
        if(g<4){
            int gn=nb+g*8+c;
            if(gn>=lo && gn+1<hi){
                // Scale views may be only four-byte aligned.
                float2 scale=make_float2(sc[gn],sc[gn+1]);
                if((((uintptr_t)(out+(int64_t)m*os+gn))&7)==0)*reinterpret_cast<float2*>(out+(int64_t)m*os+gn)=make_float2(v0*scale.x,v1*scale.y);
                else {out[(int64_t)m*os+gn]=v0*scale.x;out[(int64_t)m*os+gn+1]=v1*scale.y;}
            }else{
                if(gn>=lo && gn<hi)out[(int64_t)m*os+gn]=v0*sc[gn];else if(CLEAN && gn<N)out[(int64_t)m*os+gn]=-INFINITY;
                if(gn+1>=lo && gn+1<hi)out[(int64_t)m*os+gn+1]=v1*sc[gn+1];else if(CLEAN && gn+1<N)out[(int64_t)m*os+gn+1]=-INFINITY;
            }
        }
        __syncthreads();
        cur0=nxt0;cur1=nxt1;
    }
}
#undef HDLAB_MQA_KS_MIN_CTAS

}
extern "C" int sm80_fp8_mqa_logits_tc_h32_d128(const void* q,const void* k,const void* k_scale,const void* weights,
 const void* cu_ks,const void* cu_ke,void* logits,int M,int N,int64_t q_stride_m,int64_t k_stride_n,
 int64_t w_stride_m,int64_t logits_stride_m,int clean_logits,void* stream_ptr){
    if(M<=0||N<=0)return 0;
    if(!q||!k||!k_scale||!weights||!cu_ks||!cu_ke||!logits)return -1;
    if(q_stride_m<=0)q_stride_m=4096;if(k_stride_n<=0)k_stride_n=128;
    if(w_stride_m<=0)w_stride_m=32;if(logits_stride_m<=0)logits_stride_m=N;
    if(((uintptr_t)q&15)||((uintptr_t)k&15)||(q_stride_m&15)||(k_stride_n&15))return -1;
    if (logits_stride_m < N || M > 0x7fffffff - 128 ||
        ((reinterpret_cast<uintptr_t>(k_scale) | reinterpret_cast<uintptr_t>(weights) |
          reinterpret_cast<uintptr_t>(cu_ks) | reinterpret_cast<uintptr_t>(cu_ke) |
          reinterpret_cast<uintptr_t>(logits)) & 3u)) return -1;
    if(N>65535*128)return -1;  // grid.y holds one 128-key slab per CTA row
    dim3 grid((M+31)/32,(N+127)/128);cudaStream_t stream=(cudaStream_t)stream_ptr;
    if(clean_logits)mqa_tc_key_stationary<true><<<grid,128,0,stream>>>((const uint8_t*)q,(const uint8_t*)k,(const float*)k_scale,(const float*)weights,(const int*)cu_ks,(const int*)cu_ke,(float*)logits,M,N,q_stride_m,k_stride_n,w_stride_m,logits_stride_m);
    else mqa_tc_key_stationary<false><<<grid,128,0,stream>>>((const uint8_t*)q,(const uint8_t*)k,(const float*)k_scale,(const float*)weights,(const int*)cu_ks,(const int*)cu_ke,(float*)logits,M,N,q_stride_m,k_stride_n,w_stride_m,logits_stride_m);
    return cudaGetLastError()==cudaSuccess?0:-2;
}
extern "C" int sm80_fp8_mqa_logits_tc(const void* q,const void* k,const void* k_scale,const void* weights,
 const void* cu_ks,const void* cu_ke,void* logits,int M,int N,int64_t q_stride_m,int64_t k_stride_n,
 int64_t w_stride_m,int64_t logits_stride_m,int clean_logits,void* stream_ptr){
 return sm80_fp8_mqa_logits_tc_h32_d128(q,k,k_scale,weights,cu_ks,cu_ke,logits,M,N,q_stride_m,k_stride_n,w_stride_m,logits_stride_m,clean_logits,stream_ptr);
}

}  // namespace hdlab_mqa_tc_prefill

// Packed indexer decode. One CTA owns disjoint KV tiles of a query group.
namespace hdlab_mqa_decode {
namespace {

constexpr int kTile = 64;
constexpr int kThreads = 128;
constexpr int kGroup = 6;

struct PagedLogits {
    const uint8_t* q;
    const uint8_t* cache;
    const float* weights;
    const int32_t* lens;
    const int32_t* table;
    float* logits;
    int batch, next_n, width, page_size, table_cols;
    int64_t q_batch_stride, q_query_stride, page_stride, weight_stride;
    int64_t lens_stride, table_row_stride, table_col_stride, logits_stride;
};

// off16 swizzles 16-byte BF16 chunks. unpack implements the indexer LUT,
// including the signed finite replacements for byte codes 0x7f and 0xff.
using hdlab_mqa_tc_prefill::off16;
using hdlab_mqa_tc_prefill::unpack;

__device__ __forceinline__ void stage_vector(uint8_t* dst, int row, int chunk, uint4 v) {
    uint4 lo = make_uint4(unpack(v.x), unpack(v.x >> 16), unpack(v.y), unpack(v.y >> 16));
    uint4 hi = make_uint4(unpack(v.z), unpack(v.z >> 16), unpack(v.w), unpack(v.w >> 16));
    *reinterpret_cast<uint4*>(dst + off16(row, chunk * 32)) = lo;
    *reinterpret_cast<uint4*>(dst + off16(row, chunk * 32 + 16)) = hi;
}

template<int Tokens = kTile>
__device__ __forceinline__ void stage_keys(
    const uint8_t* page, int page_size, int offset, int count, uint8_t* keys, float* scales) {
    const uint8_t* src = page + int64_t(offset) * 128;
    const bool aligned = (reinterpret_cast<uintptr_t>(src) & 15) == 0;
    for (int i = threadIdx.x; i < Tokens * 8; i += kThreads) {
        int row = i / 8;
        uint4 v = make_uint4(0, 0, 0, 0);
        if (row < count) {
            if (aligned) {
                v = reinterpret_cast<const uint4*>(src)[i];
            } else {
                // A compact odd-sized page can start on a four-byte boundary.
                const uint32_t* p = reinterpret_cast<const uint32_t*>(src) + 4 * i;
                v = make_uint4(p[0], p[1], p[2], p[3]);
            }
        }
        stage_vector(keys, row, i % 8, v);
    }
    if (threadIdx.x < Tokens) {
        const float* sc = reinterpret_cast<const float*>(page + int64_t(page_size) * 128);
        scales[threadIdx.x] = threadIdx.x < count ? sc[int64_t(offset) + threadIdx.x] : 0.f;
    }
}

__device__ __forceinline__ unsigned matrix_address(const uint8_t* base, int row, int col) {
    return static_cast<unsigned>(__cvta_generic_to_shared(base + off16(row, col)));
}

__device__ __forceinline__ void score_tile(
    const uint8_t* query, const uint8_t* keys, const float* scales,
    const float* weights, float* dst, int count, int key_base) {
    const int lane = threadIdx.x % 32;
    const int col = key_base + (lane % 4) * 2;
    float acc[2][2][4] = {};  // [head half][eight keys][MMA accumulators]
    #pragma unroll
    for (int d = 0; d < 8; ++d) {
        unsigned b[4];
        const int kr = key_base + lane % 8 + (lane / 16) * 8;
        sm80_common::ldmatrix_x4(b[0], b[1], b[2], b[3],
            matrix_address(keys, kr, 32 * d + ((lane / 8) % 2) * 16));
        #pragma unroll
        for (int h = 0; h < 2; ++h) {
            unsigned a[4];
            sm80_common::ldmatrix_x4(a[0], a[1], a[2], a[3],
                matrix_address(query, h * 16 + lane % 16, 32 * d + (lane / 16) * 16));
            #pragma unroll
            for (int n = 0; n < 2; ++n) {
                hdlab_mqa_tc_prefill::mma(acc[h][n], a[0], a[1], a[2], a[3], b[2 * n], b[2 * n + 1]);
            }
        }
    }
    #pragma unroll
    for (int n = 0; n < 2; ++n) {
        #pragma unroll
        for (int i = 0; i < 2; ++i) {
            int t = col + n * 8 + i;
            float scale = scales[t], positive[4];
            #pragma unroll
            for (int h = 0; h < 4; ++h) {
                float dot = acc[h / 2][n][2 * (h % 2) + i];
                // Keep the FP32 scale before ordered ReLU and weighting, even
                // for NaN, negative or zero scales. Match the paged reference.
                asm("mul.rn.f32 %0, %1, %2; max.f32 %0, %0, 0f00000000;"
                    : "=f"(positive[h]) : "f"(dot), "f"(scale));
            }
            // Paged reduction order. Explicit FP32 instructions preserve
            // subnormal scales and weights under the project fast-math flags.
            const float* w = weights + lane / 4;
            float sum;
            asm("mul.rn.f32 %0, %1, %2;" : "=f"(sum) : "f"(positive[1]), "f"(w[8]));
            asm("fma.rn.f32 %0, %1, %2, %0;" : "+f"(sum) : "f"(positive[0]), "f"(w[0]));
            asm("fma.rn.f32 %0, %1, %2, %0;" : "+f"(sum) : "f"(positive[2]), "f"(w[16]));
            asm("fma.rn.f32 %0, %1, %2, %0;" : "+f"(sum) : "f"(positive[3]), "f"(w[24]));
            #pragma unroll
            for (int delta = 16; delta >= 4; delta /= 2) {
                float other = __shfl_xor_sync(0xffffffffu, sum, delta);
                asm("add.rn.f32 %0, %0, %1;" : "+f"(sum) : "f"(other));
            }
            if (lane < 4 && t < count) dst[t] = sum;
        }
    }
}

// Cooperatively fill [lo, width) across all x-CTAs for this group. Wide
// vector stores keep empty graph-padding rows out of the MMA/page-table path.
__device__ __forceinline__ void mask_suffix(float* row, int lo, int width) {
    int64_t i = int64_t(blockIdx.x) * kThreads + threadIdx.x;
    int64_t step = int64_t(gridDim.x) * kThreads;
    int n = width - lo;
    float* dst = row + lo;
    int prefix = min(n, int((-(reinterpret_cast<uintptr_t>(dst) / 4)) & 3));
    if (i < prefix) dst[i] = -INFINITY;
    int vecs = (n - prefix) / 4;
    for (int64_t v = i; v < vecs; v += step)
        reinterpret_cast<float4*>(dst + prefix)[v] =
            make_float4(-INFINITY, -INFINITY, -INFINITY, -INFINITY);
    int tail = prefix + 4 * vecs;
    if (i < n - tail) dst[tail + i] = -INFINITY;
}

template<int Threads = kThreads>
__device__ __forceinline__ void stage_query(
    const uint8_t* src, const float* w, uint8_t* query, float* weights) {
    const int tid = Threads == kThreads ? int(threadIdx.x) : int(threadIdx.x) % Threads;
    #pragma unroll
    for (int i = tid; i < 32 * 8; i += Threads)
        stage_vector(query, i / 8, i % 8, reinterpret_cast<const uint4*>(src)[i]);
    if (tid < 32) weights[tid] = w[tid];
}

// A small packed batch has too few 64-key tiles to fill the device. Here a
// warp scores one query against 16 shared keys. Four queries can run together.
__global__ __launch_bounds__(kThreads) void paged_logits_short(PagedLogits p) {
    constexpr int tokens = 16;
    __shared__ __align__(16) uint8_t keys[tokens * 256], queries[4][32 * 256];
    __shared__ float scales[tokens], weights[4][32];
    __shared__ int physical_page;

    const int b = blockIdx.y, warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    const int parts = 1 + (p.page_size - 1) / tokens;
    const int page_col = int(blockIdx.x) / parts;
    const int offset = (int(blockIdx.x) % parts) * tokens;
    const int start = page_col * p.page_size + offset;
    const int span = min(tokens, min(p.page_size - offset, p.width - start));
    const int ctx = max(0, p.lens[int64_t(b) * p.lens_stride]);
    const int live = page_col < p.table_cols ? min(span, ctx - start) : 0;
    if (live > 0) {
        if (threadIdx.x == 0)
            physical_page = p.table[int64_t(b) * p.table_row_stride + int64_t(page_col) * p.table_col_stride];
        __syncthreads();
        stage_keys<tokens>(p.cache + int64_t(physical_page) * p.page_stride, p.page_size,
                           offset, live, keys, scales);
        __syncthreads();
    }
    for (int j = warp; j < p.next_n; j += 4) {
        int64_t row = int64_t(b) * p.next_n + j;
        float* dst = p.logits + row * p.logits_stride + start;
        int count = max(0, min(live, ctx - (p.next_n - 1 - j) - start));
        if (lane >= count && lane < span) dst[lane] = -INFINITY;
        if (!count) continue;
        const uint8_t* q = p.q + int64_t(b) * p.q_batch_stride + int64_t(j) * p.q_query_stride;
        stage_query<32>(q, p.weights + row * p.weight_stride, queries[warp], weights[warp]);
        __syncwarp();
        score_tile(queries[warp], keys, scales, weights[warp], dst, count, 0);
        __syncwarp();
    }
}

int tile_count(int width, int page_size, int tokens) {
    int tiles_per_page = 1 + (page_size - 1) / tokens;
    int last = width - 1;
    return (last / page_size) * tiles_per_page + (last % page_size) / tokens + 1;
}

enum class QueryLayout { Single, Packed, Flattened };

// Flattened groups adjacent single-query requests. Rows may belong to unrelated
// requests: only the physical page ID for this logical tile establishes reuse.
template<QueryLayout Layout>
__global__ __launch_bounds__(kThreads) void paged_logits_h32_d128(PagedLogits p) {
    __shared__ __align__(16) uint8_t keys[kTile * 256], query[32 * 256];
    __shared__ float scales[kTile], weights[32];
    __shared__ int bounds[kGroup], pages[kGroup];

    constexpr bool flat = Layout == QueryLayout::Flattened;
    constexpr bool single = Layout == QueryLayout::Single;
    const int first = flat ? int(blockIdx.y) * kGroup : int(blockIdx.y);
    const int rows = single ? 1 : (flat ? min(kGroup, p.batch - first) : p.next_n);
    const int tid = threadIdx.x;
    if (tid < rows) {
        int req = first + (flat ? tid : 0);
        int ctx = max(0, p.lens[int64_t(req) * p.lens_stride]);
        int end = ctx - (flat ? 0 : rows - 1 - tid);
        int64_t capacity = int64_t(p.table_cols) * p.page_size;
        bounds[tid] = min(max(0, end), int(min(capacity, int64_t(p.width))));
    }
    __syncthreads();
    const int64_t row0 = int64_t(first) * p.next_n;
    int max_end = 0;
    for (int j = 0; j < rows; ++j) {
        int end = bounds[j];
        max_end = max(max_end, end);
        if (end < p.width) mask_suffix(p.logits + (row0 + j) * p.logits_stride, end, p.width);
    }
    if (!max_end) return;
    const int tiles_per_page = 1 + (p.page_size - 1) / kTile;
    const int last = max_end - 1;
    const int last_tile = (last / p.page_size) * tiles_per_page + (last % p.page_size) / kTile;
    if (int(blockIdx.x) > last_tile) return;
    if constexpr (single)
        stage_query(p.q + int64_t(first) * p.q_batch_stride, p.weights + row0 * p.weight_stride, query, weights);
    for (int64_t tile = blockIdx.x; tile <= last_tile; tile += gridDim.x) {
        int page_col = int(tile) / tiles_per_page;
        int offset = (int(tile) % tiles_per_page) * kTile;
        int start = page_col * p.page_size + offset;
        int span = min(kTile, p.page_size - offset);
        if (tid < (flat ? rows : 1)) {
            int req = first + (flat ? tid : 0);
            pages[tid] = (!flat || start < bounds[tid]) ?
                p.table[int64_t(req) * p.table_row_stride + int64_t(page_col) * p.table_col_stride] : -1;
        }
        __syncthreads();
        int cached = -1;
        for (int j = 0; j < rows; ++j) {
            int count = min(span, bounds[j] - start);
            if (count <= 0) continue;
            int page = pages[flat ? j : 0];
            if (page != cached) {
                int end = max_end;
                if constexpr (flat) {
                    end = bounds[j];
                    for (int k = j + 1; k < rows; ++k)
                        if (pages[k] == page) end = max(end, bounds[k]);
                }
                stage_keys(p.cache + int64_t(page) * p.page_stride, p.page_size, offset,
                           min(span, end - start), keys, scales);
                cached = page;
            }
            if constexpr (!single) {
                const uint8_t* q = p.q + int64_t(first + (flat ? j : 0)) * p.q_batch_stride
                                       + int64_t(flat ? 0 : j) * p.q_query_stride;
                stage_query(q, p.weights + (row0 + j) * p.weight_stride, query, weights);
            }
            __syncthreads();
            score_tile(query, keys, scales, weights, p.logits + (row0 + j) * p.logits_stride + start,
                       count, int(threadIdx.x / 32) * 16);
            __syncthreads();  // all warps consumed Q, K, scale and weight storage
        }
    }
}
}  // namespace

extern "C" int sm80_fp8_paged_mqa_logits(
    const void* q, const void* kv_cache, const void* weights, const void* context_lens,
    const void* block_table, void* logits, int batch, int next_n, int width, int page_size,
    int table_cols, int64_t q_stride_b, int64_t q_stride_n, int64_t page_stride,
    int64_t weight_stride, int64_t lens_stride, int64_t table_stride_b,
    int64_t table_stride_col, int64_t logits_stride, void* stream_ptr) {
    if (batch < 0 || width < 0 || next_n < 1 || next_n > kGroup ||
        page_size <= 0 || table_cols < 0) return -1;
    if (!batch || !width) return 0;
    if (!q || !weights || !context_lens || !logits || (table_cols && (!kv_cache || !block_table)) ||
        (reinterpret_cast<uintptr_t>(q) & 15) || (q_stride_b & 15) || (q_stride_n & 15) ||
        ((reinterpret_cast<uintptr_t>(kv_cache) | reinterpret_cast<uintptr_t>(weights) |
          reinterpret_cast<uintptr_t>(context_lens) | reinterpret_cast<uintptr_t>(block_table) |
          reinterpret_cast<uintptr_t>(logits) | page_stride) & 3) ||
        q_stride_b < 0 || q_stride_n < 0 || page_stride < int64_t(page_size) * 132 ||
        weight_stride < 0 || lens_stride < 0 || table_stride_b < 0 ||
        table_stride_col < 0 || logits_stride < width) return -1;
    // Small single-token batches need independent CTAs for latency. Large
    // flattened graph buckets have enough rows to share a CTA across six.
    const bool flat = next_n == 1 && batch >= 64 && width >= 32768;
    int groups = flat ? 1 + (batch - 1) / kGroup : batch;
    if (groups > 65535) return -1;
    int tiles = tile_count(width, page_size, kTile);
    // Cap the cost of graph-padding tiles while exposing independent work for short batches.
    dim3 grid(min(tiles, max(16, (1024 + groups - 1) / groups)), groups);
    PagedLogits p{static_cast<const uint8_t*>(q), static_cast<const uint8_t*>(kv_cache),
        static_cast<const float*>(weights), static_cast<const int32_t*>(context_lens),
        static_cast<const int32_t*>(block_table), static_cast<float*>(logits),
        batch, next_n, width, page_size, table_cols, q_stride_b, q_stride_n, page_stride,
        weight_stride, lens_stride, table_stride_b, table_stride_col, logits_stride};
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    if (next_n > 1 && int64_t(tiles) * batch <= 128) {
        dim3 short_grid(tile_count(width, page_size, 16), batch);
        paged_logits_short<<<short_grid, kThreads, 0, stream>>>(p);
    } else if (flat) paged_logits_h32_d128<QueryLayout::Flattened><<<grid, kThreads, 0, stream>>>(p);
    else if (next_n == 1) paged_logits_h32_d128<QueryLayout::Single><<<grid, kThreads, 0, stream>>>(p);
    else paged_logits_h32_d128<QueryLayout::Packed><<<grid, kThreads, 0, stream>>>(p);
    return cudaGetLastError() == cudaSuccess ? 0 : -2;
}

}  // namespace hdlab_mqa_decode
