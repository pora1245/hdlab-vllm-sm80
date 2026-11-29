// SPDX-License-Identifier: Apache-2.0
// Clean-Room SM80 (Ampere) Fused MoE Gate GEMM + SqrtSoftplus TopK + Block Align
//
// Replaces 5 separate decode kernels:
//   1. router_partial (split-K gate GEMM)
//   2. router_reduce  (split-K reduction)
//   3. topk_kernel    (sqrtsoftplus + bias + deterministic top-k + renorm)
//   4. moe_align_block_size_kernel
//   5. count_and_sort_expert_tokens_kernel
//
// SM80 two-kernel pipeline. The K=5120/E=384 EP4 specialization groups
// tokens by local expert; intra-expert order is unspecified, as in v6 align.
// Other shapes retain the stable sorting path. Initialize before graph capture.
// Original general-purpose path:
//   1. router_gemm_bk128_kernel:
//      4-warp (128-thread) SM80 TensorCore mma.sync.aligned.m16n8k16 with
//      BK=128, cp.async.cg/ca pipelining, double-buffered ldmatrix/mma,
//      XOR-swizzled bank-conflict-free SMEM (164 KiB carveout -> 3 CTAs/SM),
//      and adaptive split-K (SPLIT_K=8 for M<=64, SPLIT_K=4 for M>64 -> 2x
//      smaller partial buffer and 1-wave scheduling on 108 SMs!).
//   2. router_reduce_topk_align_fast_kernel:
//      Compile-time-unrolled concurrent split-K reduction + branchless FMNMX
//      1-barrier cooperative 128-thread deterministic TopK (only ceil(E/128)<=4
//      experts/thread!), fused with last-CTA 4-barrier register-cached in-SMEM
//      deterministic Block Align (branchless register sorting networks for c<=8,
//      zero global-memory RMW sorting!).

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>
#include <atomic>
#include <cstdlib>
#include <mutex>
#include <type_traits>

namespace {

static constexpr int MAX_EXPERTS = 512;
static constexpr int MAX_TOPK = 8;
static constexpr int MAX_M_FUSED = 512;
static constexpr int MAX_SMEM_SORT_ITEMS = 4096;
// Per-device barrier block (int32): [0] last-CTA align barrier,
// [TICKET_BASE, TICKET_BASE + 16) small-M router tickets. Zero between launches.
static constexpr int TICKET_BASE = 16;
static constexpr int TICKET_GLOBAL = 15;                // relative to TICKET_BASE
static constexpr size_t BARRIER_BYTES = 256;

// ---------------------------------------------------------------------------
// SM80 PTX Primitives
// ---------------------------------------------------------------------------

__device__ __forceinline__ uint32_t swz128_byte_off(int row, int ch) {
    return (uint32_t)(((row << 4) | (ch ^ (row & 7))) << 4);
}

__device__ __forceinline__ uint32_t swz64_byte_off(int row, int ch) {
    return (uint32_t)(((row << 3) | (ch ^ (row & 7))) << 4);
}

__device__ __forceinline__ void cp_async_cg_16(uint32_t smem_addr, const void* gmem_ptr, bool pred) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    int src_bytes = pred ? 16 : 0;
    asm volatile(
        "cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
        :: "r"(smem_addr), "l"(gmem_ptr), "r"(src_bytes));
#endif
}

__device__ __forceinline__ void cp_async_ca_16(uint32_t smem_addr, const void* gmem_ptr, bool pred) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    int src_bytes = pred ? 16 : 0;
    asm volatile(
        "cp.async.ca.shared.global [%0], [%1], 16, %2;\n"
        :: "r"(smem_addr), "l"(gmem_ptr), "r"(src_bytes));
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

__device__ __forceinline__ void ldmatrix_x4(
    uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, uint32_t smem_addr) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
        : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
        : "r"(smem_addr));
#endif
}

__device__ __forceinline__ void ldmatrix_x2(
    uint32_t& r0, uint32_t& r1, uint32_t smem_addr) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0, %1}, [%2];\n"
        : "=r"(r0), "=r"(r1)
        : "r"(smem_addr));
#endif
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

__device__ __forceinline__ float eval_sqrtsoftplus(float x) {
    float sp = (x > 20.0f) ? x : ((x < -16.0f) ? expf(x) : log1pf(expf(x)));
    return sqrtf(sp);
}

__device__ __forceinline__ void cmp_swap(uint16_t& a, uint16_t& b) {
    uint16_t lo = (a < b) ? a : b;
    uint16_t hi = (a < b) ? b : a;
    a = lo;
    b = hi;
}

// ---------------------------------------------------------------------------
// Kernel 1: 4-Warp BK=128 SM80 TensorCore Split-K Gate GEMM
//   Double-buffered ldmatrix + mma pipeline, grid = (N_blks, SPLIT_K, M_blks)
// ---------------------------------------------------------------------------
template <int BM, int BN, int STAGES>
struct RouterGemmShape {
    static constexpr int BK = 128;
    static constexpr size_t STAGE_A = (size_t)BM * BK * 2;
    static constexpr size_t STAGE_B = (size_t)BN * BK * 2;
    static constexpr size_t SMEM_BYTES = STAGES * (STAGE_A + STAGE_B);
};

// One (BN expert tile, K split, BM token tile) of the split-K gate GEMM.
// Writes part_logits[bid_k, m0.., n0..]. smem_raw: SMEM_BYTES, 16B aligned.
template <int BM, int BN, int STAGES>
__device__ __forceinline__ void router_gemm_bk128_tile(
    const __nv_bfloat16* __restrict__ x_ptr,
    const __nv_bfloat16* __restrict__ w_ptr,
    float* __restrict__ part_logits,
    int M, int K, int E, int split_k,
    int n0, int bid_k, int m0,
    uint8_t* smem_raw) {
    static constexpr int BK = 128;
    static constexpr int THREADS = 128;
    static constexpr int WM = (BM == 16) ? 1 : 2;
    static constexpr int WN = 4 / WM;
    static constexpr int WARP_M = (BM / 16) / WM;
    static constexpr int WARP_N = (BN / 8) / WN;
    static constexpr size_t STAGE_A = (size_t)BM * BK * 2;
    static constexpr size_t STAGE_B = (size_t)BN * BK * 2;

    const int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;

    const int total_kt = K >> 7;
    const int kt_per_split = (total_kt + split_k - 1) / split_k;
    const int kt_start = bid_k * kt_per_split;
    const int kt_end = min(total_kt, kt_start + kt_per_split);

    const uint32_t smem_base = static_cast<uint32_t>(__cvta_generic_to_shared(smem_raw));
    const uint32_t sa_base = smem_base;
    const uint32_t sb_base = smem_base + (uint32_t)(STAGES * STAGE_A);

    auto issue_stage = [&](int kt, int st) {
        const int k_off = kt << 7;
        const uint32_t sa_dst = sa_base + (uint32_t)(st * STAGE_A);
        const uint32_t sb_dst = sb_base + (uint32_t)(st * STAGE_B);
        static constexpr int A_CH = BM * 16;
        static constexpr int B_CH = BN * 16;
        #pragma unroll
        for (int idx = tid; idx < A_CH; idx += THREADS) {
            int r = idx >> 4, ch = idx & 15, gr = m0 + r;
            cp_async_ca_16(sa_dst + swz128_byte_off(r, ch), x_ptr + (size_t)gr * K + k_off + (ch << 3), gr < M);
        }
        #pragma unroll
        for (int idx = tid; idx < B_CH; idx += THREADS) {
            int r = idx >> 4, ch = idx & 15, gr = n0 + r;
            cp_async_cg_16(sb_dst + swz128_byte_off(r, ch), w_ptr + (size_t)gr * K + k_off + (ch << 3), gr < E);
        }
    };

    const int wn = wid % WN, wm = wid / WN;
    const int warp_m0 = wm * (WARP_M * 16);
    const int warp_n0 = wn * (WARP_N * 8);
    const int a_mat = lane >> 3;
    const int a_row_off = (lane & 7) + ((a_mat & 1) << 3), a_ch_off = (a_mat >> 1);
    const int b_row_x2 = lane & 7, b_ch_x2 = (lane >> 3) & 1;
    const int b_row_x4 = (lane & 7) + ((lane >> 4) << 3), b_ch_x4 = (lane >> 3) & 1;

    float acc[WARP_M][WARP_N][4];
    #pragma unroll
    for (int mi = 0; mi < WARP_M; ++mi)
        #pragma unroll
        for (int ni = 0; ni < WARP_N; ++ni)
            acc[mi][ni][0] = acc[mi][ni][1] = acc[mi][ni][2] = acc[mi][ni][3] = 0.0f;

    auto compute_stage = [&](int st) {
        const uint32_t sa_cur = sa_base + (uint32_t)(st * STAGE_A);
        const uint32_t sb_cur = sb_base + (uint32_t)(st * STAGE_B);

        uint32_t a0[2][WARP_M], a1[2][WARP_M], a2[2][WARP_M], a3[2][WARP_M];
        uint32_t b0[2], b1[2], b2[2], b3[2], b4[2], b5[2], b6[2], b7[2];

        auto load_k = [&](int ks, int buf) {
            const int ch = ks << 1;
            #pragma unroll
            for (int mi = 0; mi < WARP_M; ++mi) {
                ldmatrix_x4(a0[buf][mi], a1[buf][mi], a2[buf][mi], a3[buf][mi],
                            sa_cur + swz128_byte_off(warp_m0 + mi * 16 + a_row_off, ch + a_ch_off));
            }
            if constexpr (WARP_N == 1) {
                ldmatrix_x2(b0[buf], b1[buf], sb_cur + swz128_byte_off(warp_n0 + b_row_x2, ch + b_ch_x2));
            } else {
                ldmatrix_x4(b0[buf], b1[buf], b2[buf], b3[buf],
                            sb_cur + swz128_byte_off(warp_n0 + b_row_x4, ch + b_ch_x4));
                if constexpr(WARP_N==4)ldmatrix_x4(b4[buf],b5[buf],b6[buf],b7[buf],sb_cur+swz128_byte_off(warp_n0+16+b_row_x4,ch+b_ch_x4));
            }
        };

        load_k(0, 0);
        #pragma unroll
        for (int ks = 0; ks < 8; ++ks) {
            int cur = ks & 1;
            if (ks + 1 < 8) load_k(ks + 1, cur ^ 1);
            #pragma unroll
            for (int mi = 0; mi < WARP_M; ++mi) {
                mma_m16n8k16_bf16(acc[mi][0][0], acc[mi][0][1], acc[mi][0][2], acc[mi][0][3],
                                  a0[cur][mi], a1[cur][mi], a2[cur][mi], a3[cur][mi], b0[cur], b1[cur]);
                if constexpr (WARP_N >= 2) {
                    mma_m16n8k16_bf16(acc[mi][1][0], acc[mi][1][1], acc[mi][1][2], acc[mi][1][3],
                                      a0[cur][mi], a1[cur][mi], a2[cur][mi], a3[cur][mi], b2[cur], b3[cur]);
                    if constexpr(WARP_N==4){
                        mma_m16n8k16_bf16(acc[mi][2][0],acc[mi][2][1],acc[mi][2][2],acc[mi][2][3],a0[cur][mi],a1[cur][mi],a2[cur][mi],a3[cur][mi],b4[cur],b5[cur]);
                        mma_m16n8k16_bf16(acc[mi][3][0],acc[mi][3][1],acc[mi][3][2],acc[mi][3][3],a0[cur][mi],a1[cur][mi],a2[cur][mi],a3[cur][mi],b6[cur],b7[cur]);
                    }
                }
            }
        }
    };

    const int num_iters = kt_end - kt_start;
    if (num_iters > 0) {
        if constexpr (STAGES == 3) {
            issue_stage(kt_start, 0); cp_async_commit();
            if (num_iters > 1) issue_stage(kt_start + 1, 1);
            cp_async_commit();
            int read_st = 0, write_st = 2;
            for (int it = 0; it < num_iters; ++it) {
                cp_async_wait<1>();
                __syncthreads();
                if (it + 2 < num_iters) issue_stage(kt_start + it + 2, write_st);
                cp_async_commit();
                compute_stage(read_st);
                read_st = (read_st == 2) ? 0 : (read_st + 1);
                write_st = (write_st == 2) ? 0 : (write_st + 1);
            }
            cp_async_wait<0>();
        } else {
            issue_stage(kt_start, 0); cp_async_commit();
            int st = 0;
            for (int it = 0; it < num_iters; ++it) {
                if (it + 1 < num_iters) { issue_stage(kt_start + it + 1, st ^ 1); cp_async_commit(); cp_async_wait<1>(); }
                else cp_async_wait<0>();
                __syncthreads();
                compute_stage(st);
                __syncthreads();
                st ^= 1;
            }
        }
    }

    const int gid = lane >> 2, tid_g = lane & 3;
    float* out_base = part_logits + (size_t)bid_k * M * E;
    #pragma unroll
    for (int mi = 0; mi < WARP_M; ++mi) {
        int gr0 = m0 + warp_m0 + mi * 16 + gid, gr1 = gr0 + 8;
        #pragma unroll
        for (int ni = 0; ni < WARP_N; ++ni) {
            int gc0 = n0 + warp_n0 + ni * 8 + tid_g * 2;
            if (gr0 < M) { if (gc0 < E) out_base[(size_t)gr0 * E + gc0] = acc[mi][ni][0]; if (gc0 + 1 < E) out_base[(size_t)gr0 * E + gc0 + 1] = acc[mi][ni][1]; }
            if (gr1 < M) { if (gc0 < E) out_base[(size_t)gr1 * E + gc0] = acc[mi][ni][2]; if (gc0 + 1 < E) out_base[(size_t)gr1 * E + gc0 + 1] = acc[mi][ni][3]; }
        }
    }
}

template <int BM, int BN, int STAGES>
__global__ __launch_bounds__(128, (STAGES == 2 && BM == 64) ? 3 : 2) void router_gemm_bk128_kernel(
    const __nv_bfloat16* __restrict__ x_ptr,
    const __nv_bfloat16* __restrict__ w_ptr,
    float* __restrict__ part_logits,
    int M, int K, int E, int split_k) {
    __shared__ __align__(16) uint8_t smem_raw[RouterGemmShape<BM, BN, STAGES>::SMEM_BYTES];
    router_gemm_bk128_tile<BM, BN, STAGES>(x_ptr, w_ptr, part_logits, M, K, E, split_k,
                                           blockIdx.x * BN, blockIdx.y, blockIdx.z * BM, smem_raw);
}

// Fallback BK=64 GEMM for K % 128 != 0
__global__ __launch_bounds__(256, 3) void router_gemm_64x64_bk64_st3_kernel(
    const __nv_bfloat16* __restrict__ x_ptr,
    const __nv_bfloat16* __restrict__ w_ptr,
    float* __restrict__ part_logits,
    int M, int K, int E, int split_k) {
    static constexpr int BM = 64, BN = 64, BK = 64, STAGES = 3, THREADS = 256;
    static constexpr size_t STAGE_A = (size_t)BM * BK * 2, STAGE_B = (size_t)BN * BK * 2;
    __shared__ __align__(16) uint8_t smem_raw[STAGES * (STAGE_A + STAGE_B)];
    const int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
    const int n0 = blockIdx.x * BN, bid_k = blockIdx.y, m0 = blockIdx.z * BM;
    const int total_kt = K >> 6;
    const int kt_per_split = (total_kt + split_k - 1) / split_k;
    const int kt_start = bid_k * kt_per_split, kt_end = min(total_kt, kt_start + kt_per_split);
    const uint32_t smem_base = static_cast<uint32_t>(__cvta_generic_to_shared(smem_raw));
    const uint32_t sa_base = smem_base, sb_base = smem_base + (uint32_t)(STAGES * STAGE_A);
    auto issue_stage = [&](int kt, int st) {
        const int k_off = kt << 6;
        const uint32_t sa_dst = sa_base + (uint32_t)(st * STAGE_A), sb_dst = sb_base + (uint32_t)(st * STAGE_B);
        #pragma unroll
        for (int s = 0; s < 2; ++s) {
            int idx = tid + s * THREADS, r = idx >> 3, ch = idx & 7, gr = m0 + r;
            cp_async_ca_16(sa_dst + swz64_byte_off(r, ch), x_ptr + (size_t)gr * K + k_off + (ch << 3), gr < M);
        }
        #pragma unroll
        for (int s = 0; s < 2; ++s) {
            int idx = tid + s * THREADS, r = idx >> 3, ch = idx & 7, gr = n0 + r;
            cp_async_cg_16(sb_dst + swz64_byte_off(r, ch), w_ptr + (size_t)gr * K + k_off + (ch << 3), gr < E);
        }
    };
    const int wn = wid & 1, wm = wid >> 1;
    const int warp_m0 = wm * 16, warp_n0 = wn * 32;
    const int a_mat = lane >> 3, a_row_off = (lane & 7) + ((a_mat & 1) << 3), a_ch_off = (a_mat >> 1);
    const int b_row_x4 = (lane & 7) + ((lane >> 4) << 3), b_ch_x4 = (lane >> 3) & 1;
    float acc[4][4] = {{0.0f}};
    const int num_iters = kt_end - kt_start;
    if (num_iters > 0) {
        issue_stage(kt_start, 0); cp_async_commit();
        if (num_iters > 1) issue_stage(kt_start + 1, 1);
        cp_async_commit();
        int read_st = 0, write_st = 2;
        for (int it = 0; it < num_iters; ++it) {
            cp_async_wait<1>(); __syncthreads();
            if (it + 2 < num_iters) issue_stage(kt_start + it + 2, write_st);
            cp_async_commit();
            const uint32_t sa_cur = sa_base + (uint32_t)(read_st * STAGE_A), sb_cur = sb_base + (uint32_t)(read_st * STAGE_B);
            #pragma unroll
            for (int ks = 0; ks < 4; ++ks) {
                const int ch = ks << 1;
                uint32_t a0, a1, a2, a3, b00, b01, b10, b11, b20, b21, b30, b31;
                ldmatrix_x4(a0, a1, a2, a3, sa_cur + swz64_byte_off(warp_m0 + a_row_off, ch + a_ch_off));
                ldmatrix_x4(b00, b01, b10, b11, sb_cur + swz64_byte_off(warp_n0 + b_row_x4, ch + b_ch_x4));
                ldmatrix_x4(b20, b21, b30, b31, sb_cur + swz64_byte_off(warp_n0 + 16 + b_row_x4, ch + b_ch_x4));
                mma_m16n8k16_bf16(acc[0][0], acc[0][1], acc[0][2], acc[0][3], a0, a1, a2, a3, b00, b01);
                mma_m16n8k16_bf16(acc[1][0], acc[1][1], acc[1][2], acc[1][3], a0, a1, a2, a3, b10, b11);
                mma_m16n8k16_bf16(acc[2][0], acc[2][1], acc[2][2], acc[2][3], a0, a1, a2, a3, b20, b21);
                mma_m16n8k16_bf16(acc[3][0], acc[3][1], acc[3][2], acc[3][3], a0, a1, a2, a3, b30, b31);
            }
            read_st = (read_st == 2) ? 0 : (read_st + 1);
            write_st = (write_st == 2) ? 0 : (write_st + 1);
        }
        cp_async_wait<0>();
    }
    const int gid = lane >> 2, tid_g = lane & 3;
    float* out_base = part_logits + (size_t)bid_k * M * E;
    int gr0 = m0 + warp_m0 + gid, gr1 = gr0 + 8;
    #pragma unroll
    for (int ni = 0; ni < 4; ++ni) {
        int gc0 = n0 + warp_n0 + ni * 8 + tid_g * 2;
        if (gr0 < M) { if (gc0 < E) out_base[(size_t)gr0 * E + gc0] = acc[ni][0]; if (gc0 + 1 < E) out_base[(size_t)gr0 * E + gc0 + 1] = acc[ni][1]; }
        if (gr1 < M) { if (gc0 < E) out_base[(size_t)gr1 * E + gc0] = acc[ni][2]; if (gc0 + 1 < E) out_base[(size_t)gr1 * E + gc0 + 1] = acc[ni][3]; }
    }
}

// ---------------------------------------------------------------------------
// Shared device helper: In-SMEM Deterministic Block Align (branchless reg-sort c<=8)
// ---------------------------------------------------------------------------
struct AlignSmem {
    int32_t cnt[MAX_EXPERTS];
    int32_t cumsum[MAX_EXPERTS + 4];
    int32_t packed_off[MAX_EXPERTS + 4];
    int32_t cur[MAX_EXPERTS];
    uint16_t packed[MAX_SMEM_SORT_ITEMS];
};

__device__ __forceinline__ void emit_sorted_expert(
    const uint16_t* s_p, uint16_t* s_p_mut, int c, int p0, int g0, int32_t* dst) {
    if (c == 1) {
        dst[g0] = (int32_t)s_p[p0];
    } else if (c == 2) {
        uint16_t v0 = s_p[p0], v1 = s_p[p0 + 1];
        cmp_swap(v0, v1);
        dst[g0] = (int32_t)v0; dst[g0 + 1] = (int32_t)v1;
    } else if (c == 3) {
        uint16_t v0 = s_p[p0], v1 = s_p[p0 + 1], v2 = s_p[p0 + 2];
        cmp_swap(v0, v1); cmp_swap(v1, v2); cmp_swap(v0, v1);
        dst[g0] = (int32_t)v0; dst[g0 + 1] = (int32_t)v1; dst[g0 + 2] = (int32_t)v2;
    } else if (c == 4) {
        uint16_t v0 = s_p[p0], v1 = s_p[p0 + 1], v2 = s_p[p0 + 2], v3 = s_p[p0 + 3];
        cmp_swap(v0, v1); cmp_swap(v2, v3); cmp_swap(v0, v2); cmp_swap(v1, v3); cmp_swap(v1, v2);
        dst[g0] = (int32_t)v0; dst[g0 + 1] = (int32_t)v1; dst[g0 + 2] = (int32_t)v2; dst[g0 + 3] = (int32_t)v3;
    } else if (c <= 8) {
        // Branchless 8-element bitonic sorting network in registers (padding missing slots with 0xFFFF)!
        uint16_t v0 = s_p[p0], v1 = s_p[p0 + 1], v2 = s_p[p0 + 2], v3 = s_p[p0 + 3];
        uint16_t v4 = s_p[p0 + 4];
        uint16_t v5 = (c > 5) ? s_p[p0 + 5] : 0xFFFFu;
        uint16_t v6 = (c > 6) ? s_p[p0 + 6] : 0xFFFFu;
        uint16_t v7 = (c > 7) ? s_p[p0 + 7] : 0xFFFFu;
        cmp_swap(v0, v1); cmp_swap(v2, v3); cmp_swap(v4, v5); cmp_swap(v6, v7);
        cmp_swap(v0, v2); cmp_swap(v1, v3); cmp_swap(v4, v6); cmp_swap(v5, v7);
        cmp_swap(v1, v2); cmp_swap(v5, v6);
        cmp_swap(v0, v4); cmp_swap(v1, v5); cmp_swap(v2, v6); cmp_swap(v3, v7);
        cmp_swap(v2, v4); cmp_swap(v3, v5);
        cmp_swap(v1, v2); cmp_swap(v3, v4); cmp_swap(v5, v6);
        dst[g0] = (int32_t)v0; dst[g0 + 1] = (int32_t)v1; dst[g0 + 2] = (int32_t)v2;
        dst[g0 + 3] = (int32_t)v3; dst[g0 + 4] = (int32_t)v4;
        if (c > 5) dst[g0 + 5] = (int32_t)v5;
        if (c > 6) dst[g0 + 6] = (int32_t)v6;
        if (c > 7) dst[g0 + 7] = (int32_t)v7;
    } else {
        for (int i = 1; i < c; ++i) {
            uint16_t key = s_p_mut[p0 + i];
            int j = i - 1;
            while (j >= 0 && s_p_mut[p0 + j] > key) {
                s_p_mut[p0 + j + 1] = s_p_mut[p0 + j];
                --j;
            }
            s_p_mut[p0 + j + 1] = key;
        }
        for (int i = 0; i < c; ++i) dst[g0 + i] = (int32_t)s_p_mut[p0 + i];
    }
}

template <int THREADS, bool GROUP_ONLY=false, bool PREINITIALIZED=false>
__device__ __forceinline__ void cta_fast_align(
    AlignSmem& al,
    const int32_t* __restrict__ topk_ids,
    const int32_t* __restrict__ expert_map,
    int32_t* __restrict__ sorted_token_ids,
    int32_t* __restrict__ expert_ids,
    int32_t* __restrict__ num_tokens_post_padded,
    int M, int E_cnt, int topk, int block_size,
    int max_num_tokens_padded, int max_num_m_blocks, int ignore_invalid_experts) {
    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const bool has_emap = (expert_map != nullptr);
    const bool filt_inv = has_emap && (ignore_invalid_experts != 0);
    const int total_items = M * topk;
    const int sentinel = total_items;

    for (int e = tid; e < E_cnt; e += THREADS) al.cnt[e] = 0;
    if (tid == 0) { al.cumsum[0] = 0; al.packed_off[0] = 0; }
    if constexpr(!PREINITIALIZED) {
        int4 sv = make_int4(sentinel, sentinel, sentinel, sentinel);
        int n_vec = max_num_tokens_padded >> 2;
        int4* s_vec = reinterpret_cast<int4*>(sorted_token_ids);
        for (int i = tid; i < n_vec; i += THREADS) s_vec[i] = sv;
        for (int i = (n_vec << 2) + tid; i < max_num_tokens_padded; i += THREADS) sorted_token_ids[i] = sentinel;
    }
    __syncthreads();

    int16_t reg_b0 = -1, reg_b1 = -1, reg_b2 = -1, reg_b3 = -1, reg_b4 = -1;
    auto count_one = [&](int idx, int16_t& reg_b) {
        if (idx < total_items) {
            int g = topk_ids[idx];
            int b = filt_inv ? __ldg(expert_map + g) : g;
            if (b >= 0 && b < E_cnt) {
                reg_b = (int16_t)b;
                atomicAdd(&al.cnt[b], 1);
            }
        }
    };
    count_one(tid, reg_b0);
    if (total_items > THREADS) count_one(tid + THREADS, reg_b1);
    if (total_items > 2 * THREADS) count_one(tid + 2 * THREADS, reg_b2);
    if (total_items > 3 * THREADS) count_one(tid + 3 * THREADS, reg_b3);
    if (total_items > 4 * THREADS) count_one(tid + 4 * THREADS, reg_b4);
    for (int idx = tid + 5 * THREADS; idx < total_items; idx += THREADS) {
        int g = topk_ids[idx];
        int b = filt_inv ? __ldg(expert_map + g) : g;
        if (b >= 0 && b < E_cnt) atomicAdd(&al.cnt[b], 1);
    }
    __syncthreads();

    if (wid == 0) {
        int chunk = (E_cnt + 31) >> 5;
        int lo = lane * chunk;
        int hi = min(E_cnt, lo + chunk);
        int local_pad = 0, local_raw = 0;
        for (int e = lo; e < hi; ++e) {
            int c = al.cnt[e];
            int p = (c > 0) ? (((c + block_size - 1) / block_size) * block_size) : 0;
            al.cumsum[e + 1] = p;
            local_pad += p;
            local_raw += c;
        }
        int scan_pad = local_pad, scan_raw = local_raw;
        #pragma unroll
        for (int off = 1; off < 32; off <<= 1) {
            int np = __shfl_up_sync(0xffffffffu, scan_pad, off);
            int nr = __shfl_up_sync(0xffffffffu, scan_raw, off);
            if (lane >= off) { scan_pad += np; scan_raw += nr; }
        }
        int acc_pad = scan_pad - local_pad;
        int acc_raw = scan_raw - local_raw;
        for (int e = lo; e < hi; ++e) {
            al.packed_off[e] = acc_raw;
            al.cur[e] = GROUP_ONLY ? acc_pad : acc_raw;
            acc_pad += al.cumsum[e + 1];
            al.cumsum[e + 1] = acc_pad;
            acc_raw += al.cnt[e];
        }
        if (lane == 31) {
            al.packed_off[E_cnt] = scan_raw;
            num_tokens_post_padded[0] = scan_pad;
        }
    }
    __syncthreads();

    const int total_blocks = al.cumsum[E_cnt] / block_size;
    for (int e = tid; e < E_cnt; e += THREADS) {
        int start = al.cumsum[e], end = al.cumsum[e + 1];
        if (start < end) {
            int b0 = start / block_size, b1 = end / block_size;
            int out_e = filt_inv ? e : (has_emap ? __ldg(expert_map + e) : e);
            for (int b = b0; b < b1; ++b) expert_ids[b] = out_e;
        }
    }
    if constexpr(!PREINITIALIZED)
        for (int b = total_blocks + tid; b < max_num_m_blocks; b += THREADS) expert_ids[b] = -1;

    auto scatter_smem = [&](int idx, int16_t b) {
        if (b >= 0) {int p=atomicAdd(&al.cur[b],1);if constexpr(GROUP_ONLY)sorted_token_ids[p]=idx;else al.packed[p]=(uint16_t)idx;}
    };
    scatter_smem(tid, reg_b0);
    if (total_items > THREADS) scatter_smem(tid + THREADS, reg_b1);
    if (total_items > 2 * THREADS) scatter_smem(tid + 2 * THREADS, reg_b2);
    if (total_items > 3 * THREADS) scatter_smem(tid + 3 * THREADS, reg_b3);
    if (total_items > 4 * THREADS) scatter_smem(tid + 4 * THREADS, reg_b4);
    for (int idx = tid + 5 * THREADS; idx < total_items; idx += THREADS) {
        int g = topk_ids[idx];
        int b = filt_inv ? __ldg(expert_map + g) : g;
        if (b >= 0 && b < E_cnt) {int p=atomicAdd(&al.cur[b],1);if constexpr(GROUP_ONLY)sorted_token_ids[p]=idx;else al.packed[p]=(uint16_t)idx;}
    }
    if constexpr(!GROUP_ONLY){
    __syncthreads();

    for (int e = tid; e < E_cnt; e += THREADS) {
        int c = al.cnt[e];
        if (c > 0) emit_sorted_expert(al.packed, al.packed, c, al.packed_off[e], al.cumsum[e], sorted_token_ids);
    }
    }
}

struct TopkSmem {
    float cand_v[2][32];
    float cand_w[2][32];
    int32_t cand_e[2][32];
};

union TopkAlignSmem {
    TopkSmem tk;
    AlignSmem al;
};

// ---------------------------------------------------------------------------
// Kernel 2: Branchless FMNMX Cooperative 2x128-Thread Unrolled Split-K TopK
//           + Optional Fused Last-CTA In-SMEM Deterministic Align
// ---------------------------------------------------------------------------
template <int ITERS_128, int TOPK_STATIC, int SPLIT_STATIC, bool DO_ALIGN>
__global__ __launch_bounds__(256, 4) void router_reduce_topk_align_fast_kernel(
    const float* __restrict__ part_logits,
    const float* __restrict__ bias_ptr,
    const int32_t* __restrict__ expert_map,
    const float* __restrict__ bias_vl_ptr,
    const int64_t* __restrict__ input_ids,
    int32_t* __restrict__ barrier_cnt,
    float* __restrict__ topk_weights,
    int32_t* __restrict__ topk_ids,
    int32_t* __restrict__ sorted_token_ids,
    int32_t* __restrict__ expert_ids,
    int32_t* __restrict__ num_tokens_post_padded,
    int M, int E, int E_cnt, int topk_rt, int split_rt, int block_size,
    int max_num_tokens_padded, int max_num_m_blocks,
    float routed_scaling_factor, int ignore_invalid_experts, int64_t image_sentinel_lo) {
    const int tid = threadIdx.x;
    const int lane = tid & 31;

    using SmemType = typename std::conditional<DO_ALIGN, TopkAlignSmem, TopkSmem>::type;
    __shared__ SmemType smem;

    auto& tk = [&]() -> TopkSmem& {
        if constexpr (DO_ALIGN) return smem.tk;
        else return smem;
    }();

    const bool has_vl = (bias_vl_ptr != nullptr && input_ids != nullptr && image_sentinel_lo > 0);
    const int topk = (TOPK_STATIC > 0) ? TOPK_STATIC : topk_rt;

    const int team = tid >> 7;
    const int ltid = tid & 127;
    const int lwid = ltid >> 5;
    const int stride_teams = gridDim.x * 2;
    const size_t stride_split = (size_t)M * E;

    for (int m_base = blockIdx.x * 2; m_base < M; m_base += stride_teams) {
        const int m = m_base + team;
        if (m < M) {
            bool is_img = false;
            if (has_vl) {
                int64_t tok_id = __ldg(input_ids + m);
                is_img = (tok_id >= image_sentinel_lo && tok_id < image_sentinel_lo + 5);
            }
            const float* row_bias = is_img ? bias_vl_ptr : bias_ptr;
            const float* row_base = part_logits + (size_t)m * E;

            float reg_w[ITERS_128];
            float reg_cur[ITERS_128];

            #pragma unroll
            for (int it = 0; it < ITERS_128; ++it) {
                int e = ltid + (it << 7);
                if (e < E) {
                    float acc = 0.0f;
                    if constexpr (SPLIT_STATIC == 1) {
                        acc = row_base[e];
                    } else if constexpr (SPLIT_STATIC == 4) {
                        float v0 = row_base[e];
                        float v1 = row_base[stride_split + e];
                        float v2 = row_base[2 * stride_split + e];
                        float v3 = row_base[3 * stride_split + e];
                        acc = (v0 + v1) + (v2 + v3);
                    } else if constexpr (SPLIT_STATIC == 8) {
                        float v0 = row_base[e];
                        float v1 = row_base[stride_split + e];
                        float v2 = row_base[2 * stride_split + e];
                        float v3 = row_base[3 * stride_split + e];
                        float v4 = row_base[4 * stride_split + e];
                        float v5 = row_base[5 * stride_split + e];
                        float v6 = row_base[6 * stride_split + e];
                        float v7 = row_base[7 * stride_split + e];
                        acc = ((v0 + v1) + (v2 + v3)) + ((v4 + v5) + (v6 + v7));
                    } else {
                        acc = row_base[e];
                        for (int s = 1; s < split_rt; ++s) {
                            acc += row_base[(size_t)s * stride_split + e];
                        }
                    }
                    float wv = eval_sqrtsoftplus(acc);
                    float bv = (row_bias != nullptr) ? __ldg(row_bias + e) : 0.0f;
                    float cv = wv + bv;
                    if (isnan(cv)) cv = -1e30f;
                    reg_w[it] = wv;
                    reg_cur[it] = cv;
                } else {
                    reg_w[it] = 0.0f;
                    reg_cur[it] = -INFINITY;
                }
            }

            // Branchless FMNMX max + ballot lowest-expert-id tie-break!
            auto warp_pick_slot = [&](int slot) {
                float best_v = reg_cur[0];
                #pragma unroll
                for (int it = 1; it < ITERS_128; ++it) best_v = fmaxf(best_v, reg_cur[it]);
                #pragma unroll
                for (int off = 16; off > 0; off >>= 1) {
                    best_v = fmaxf(best_v, __shfl_xor_sync(0xffffffffu, best_v, off));
                }
                // Find lowest expert_id matching best_v: check it = 0..ITERS_128-1 in ascending order,
                // lowest lane in the first matching `it` has the strictly smallest expert_id!
                int best_e = E;
                float my_win_w = 0.0f;
                int owner_lane = 0;
                #pragma unroll
                for (int it = 0; it < ITERS_128; ++it) {
                    uint32_t m_it = __ballot_sync(0xffffffffu, reg_cur[it] == best_v);
                    if (best_e == E && m_it != 0u) {
                        owner_lane = __ffs(m_it) - 1;
                        best_e = (lwid << 5) + owner_lane + (it << 7);
                        if (lane == owner_lane) {
                            my_win_w = reg_w[it];
                            reg_cur[it] = -INFINITY;
                        }
                    }
                }
                float win_w = __shfl_sync(0xffffffffu, my_win_w, owner_lane);
                if (lane == 0) {
                    int cidx = lwid * topk + slot;
                    tk.cand_v[team][cidx] = best_v;
                    tk.cand_w[team][cidx] = win_w;
                    tk.cand_e[team][cidx] = best_e;
                }
            };

            if constexpr (TOPK_STATIC > 0) {
                #pragma unroll
                for (int slot = 0; slot < TOPK_STATIC; ++slot) warp_pick_slot(slot);
            } else {
                for (int slot = 0; slot < topk; ++slot) warp_pick_slot(slot);
            }
        }

        __syncthreads();

        if (m < M && lwid == 0) {
            const int n_cand = 4 * topk;
            float cv = (lane < n_cand) ? tk.cand_v[team][lane] : -INFINITY;
            float cw = (lane < n_cand) ? tk.cand_w[team][lane] : 0.0f;
            int32_t ce = (lane < n_cand) ? tk.cand_e[team][lane] : E;

            float my_sel_w = 0.0f;
            int32_t my_sel_id = 0;
            float w_sum = 0.0f;

            auto merge_slot = [&](int slot) {
                float bv = cv;
                #pragma unroll
                for (int off = 16; off > 0; off >>= 1) {
                    bv = fmaxf(bv, __shfl_xor_sync(0xffffffffu, bv, off));
                }
                // Among lanes with cv == bv, pick the one with minimum ce
                int32_t be = (cv == bv) ? ce : E;
                #pragma unroll
                for (int off = 16; off > 0; off >>= 1) {
                    be = min(be, __shfl_xor_sync(0xffffffffu, be, off));
                }
                uint32_t match_mask = __ballot_sync(0xffffffffu, ce == be && lane < n_cand);
                int win_lane = __ffs(match_mask) - 1;
                float win_w = __shfl_sync(0xffffffffu, cw, win_lane);
                if (lane == win_lane) cv = -INFINITY;
                w_sum += win_w;
                if (lane == slot) {
                    my_sel_w = win_w;
                    my_sel_id = be;
                }
            };

            if constexpr (TOPK_STATIC > 0) {
                #pragma unroll
                for (int slot = 0; slot < TOPK_STATIC; ++slot) merge_slot(slot);
            } else {
                for (int slot = 0; slot < topk; ++slot) merge_slot(slot);
            }

            if (lane < topk) {
                float inv_sum = routed_scaling_factor / ((w_sum > 0.0f) ? w_sum : 1.0f);
                topk_ids[m * topk + lane] = my_sel_id;
                topk_weights[m * topk + lane] = my_sel_w * inv_sum;
            }
        }
        if (m_base + stride_teams < M) __syncthreads();
    }

    if constexpr (DO_ALIGN) {
        // Each producer must publish its own top-k writes before the last CTA reads them.
        __threadfence();
        __syncthreads();
        if (gridDim.x > 1) {
            __shared__ int s_is_last;
            if (tid == 0) {
                int done = atomicAdd(barrier_cnt, 1) + 1;
                int is_last = (done == (int)gridDim.x) ? 1 : 0;
                if (is_last) atomicExch(barrier_cnt, 0);
                s_is_last = is_last;
            }
            __syncthreads();
            if (!s_is_last) return;
        }
        cta_fast_align<256>(
            smem.al, topk_ids, expert_map, sorted_token_ids, expert_ids, num_tokens_post_padded,
            M, E_cnt, topk, block_size, max_num_tokens_padded, max_num_m_blocks, ignore_invalid_experts);
    }
}

__global__ __launch_bounds__(512, 2) void router_fast_align_512_kernel(
    const int32_t* __restrict__ topk_ids,
    const int32_t* __restrict__ expert_map,
    int32_t* __restrict__ sorted_token_ids,
    int32_t* __restrict__ expert_ids,
    int32_t* __restrict__ num_tokens_post_padded,
    int M, int E_cnt, int topk, int block_size,
    int max_num_tokens_padded, int max_num_m_blocks, int ignore_invalid_experts) {
    __shared__ AlignSmem al;
    cta_fast_align<512>(
        al, topk_ids, expert_map, sorted_token_ids, expert_ids, num_tokens_post_padded,
        M, E_cnt, topk, block_size, max_num_tokens_padded, max_num_m_blocks, ignore_invalid_experts);
}

// ---------------------------------------------------------------------------
// Per-device state & 164 KiB SMEM carveout opt-in
// ---------------------------------------------------------------------------
struct RouterDeviceState {
    // Calls and graph replays sharing device state must execute in order.
    float* part_buf = nullptr;
    int32_t* barrier = nullptr;
};

static std::mutex g_router_mu;
static RouterDeviceState g_dev_state[64];
static std::atomic<uint64_t> g_smem_cfg_mask{0};

static void ensure_smem_attrs(int dev) {
    uint64_t bit = (dev >= 0 && dev < 64) ? (1ULL << dev) : 0ULL;
    if ((g_smem_cfg_mask.load(std::memory_order_acquire) & bit) != 0ULL) return;
    (void)cudaFuncSetAttribute(
        router_gemm_bk128_kernel<64, 32, 2>,
        cudaFuncAttributePreferredSharedMemoryCarveout,
        cudaSharedmemCarveoutMaxShared);
    (void)cudaFuncSetAttribute(router_gemm_bk128_kernel<32,64,2>,
        cudaFuncAttributePreferredSharedMemoryCarveout,cudaSharedmemCarveoutMaxShared);
    (void)cudaFuncSetAttribute(router_gemm_bk128_kernel<32,32,2>,
        cudaFuncAttributePreferredSharedMemoryCarveout,cudaSharedmemCarveoutMaxShared);
    (void)cudaFuncSetAttribute(
        router_gemm_bk128_kernel<16, 32, 3>,
        cudaFuncAttributePreferredSharedMemoryCarveout,
        cudaSharedmemCarveoutMaxShared);
    (void)cudaFuncSetAttribute(
        router_gemm_64x64_bk64_st3_kernel,
        cudaFuncAttributePreferredSharedMemoryCarveout,
        cudaSharedmemCarveoutMaxShared);
    (void)cudaGetLastError();
    if (bit != 0ULL) g_smem_cfg_mask.fetch_or(bit, std::memory_order_release);
}

static int ensure_device_state(int dev, cudaStream_t stream, bool need_part) {
    if (dev < 0 || dev >= 64) return -1;
    std::lock_guard<std::mutex> lock(g_router_mu);
    RouterDeviceState& st = g_dev_state[dev];
    if (st.barrier && (!need_part || st.part_buf)) return 0;

    cudaStreamCaptureStatus cap_status = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing(stream, &cap_status) != cudaSuccess ||
        cap_status != cudaStreamCaptureStatusNone) {
        return -1;
    }

    int prev_dev = -1;
    if (cudaGetDevice(&prev_dev) != cudaSuccess ||
        (prev_dev != dev && cudaSetDevice(dev) != cudaSuccess)) return -2;

    cudaError_t err = cudaSuccess;
    if (!st.barrier) {
        int32_t* tmp = nullptr;
        err = cudaMalloc(&tmp, BARRIER_BYTES);
        if (err == cudaSuccess) err = cudaMemsetAsync(tmp, 0, BARRIER_BYTES, stream);
        if (err == cudaSuccess) err = cudaStreamSynchronize(stream);
        if (err == cudaSuccess) st.barrier = tmp;
        else if (tmp) cudaFree(tmp);
    }
    if (err == cudaSuccess && need_part && !st.part_buf) {
        float* tmp = nullptr;
        err = cudaMalloc(&tmp, size_t{8} * MAX_M_FUSED * MAX_EXPERTS * sizeof(float));
        if (err == cudaSuccess) st.part_buf = tmp;
    }
    ensure_smem_attrs(dev);
    if (prev_dev != dev && prev_dev >= 0) cudaSetDevice(prev_dev);
    if (err != cudaSuccess) {
        (void)cudaGetLastError();
        return -2;
    }
    return 0;
}

// A warp owns one E=384 row. Hardware integer reductions choose a stable
// floating-point maximum, then the smallest expert index on ties.
// ALIGN=false is the top-k-only variant: no output initialization, no ticket,
// no align pass (consumers read topk_ids / topk_weights directly).
template<int SPLIT,int ROWS,bool ALIGN=true>
__global__ __launch_bounds__(256,4) void router_warp384_kernel(
    const float* part, const float* bias, const int32_t* expert_map,
    const float* bias_vl, const int64_t* input_ids, int32_t* barrier,
    float* weights, int32_t* ids, int32_t* sorted, int32_t* experts, int32_t* padded,
    int M,int E_cnt,int block_size,int max_tokens,int max_blocks,
    float scale,int ignore_invalid,int64_t sentinel) {
    __shared__ AlignSmem al;
    __shared__ int last;
    int t=threadIdx.x,l=t&31,m=blockIdx.x*ROWS+t/32;
    // Distribute full-capacity output initialization across the producer CTAs.
    // Every initializing warp publishes its stores before the last-CTA ticket.
    // The final align pass can then overwrite only the actual routed entries.
    if(ALIGN && t<ROWS*32){
        int i=blockIdx.x*(ROWS*32)+t,stride=gridDim.x*(ROWS*32);
        int4 fill=make_int4(M*6,M*6,M*6,M*6);
        for(int j=i;j<max_tokens/4;j+=stride)reinterpret_cast<int4*>(sorted)[j]=fill;
        if((max_tokens/4)*4+i<max_tokens)sorted[(max_tokens/4)*4+i]=M*6;
        for(int j=i;j<max_blocks;j+=stride)experts[j]=-1;
    }

    if(t/32<ROWS && m<M){
        bool img=bias_vl && input_ids && sentinel>0 && input_ids[m]>=sentinel && input_ids[m]<sentinel+5;
        const float* bp=img?bias_vl:bias;
        float value[12],weight[12];
        #pragma unroll
        for(int i=0;i<12;i++){
            float v=0;
            #pragma unroll
            for(int sp=0;sp<SPLIT;sp++)v+=part[(sp*M+m)*384+i*32+l];
            weight[i]=eval_sqrtsoftplus(v);
            value[i]=weight[i]+(bp?bp[i*32+l]:0);
            if(isnan(value[i]))value[i]=-1e30f;
        }
        float selected=0,sum=0;int selected_id=0;
        #pragma unroll
        for(int rank=0;rank<6;rank++){
            float vmax=value[0];
            #pragma unroll
            for(int i=1;i<12;i++)vmax=fmaxf(vmax,value[i]);
            unsigned u=__float_as_uint(vmax);
            unsigned ordered=u ^ ((int(u)<0)?0xffffffffU:0x80000000U);
            ordered=__reduce_max_sync(0xffffffff,ordered);
            u=ordered ^ ((ordered&0x80000000U)?0x80000000U:0xffffffffU);
            vmax=__uint_as_float(u);
            int winner=384;
            #pragma unroll
            for(int i=0;i<12;i++)if(value[i]==vmax)winner=min(winner,i*32+l);
            winner=__reduce_min_sync(0xffffffff,winner);
            float picked=0;
            #pragma unroll
            for(int i=0;i<12;i++)if(i*32+l==winner){picked=weight[i];value[i]=-INFINITY;}
            picked=__shfl_sync(0xffffffff,picked,winner&31);
            sum+=picked;
            if(l==rank){selected=picked;selected_id=winner;}
        }
        if(l<6){ids[m*6+l]=selected_id;weights[m*6+l]=selected*(scale/(sum>0?sum:1));}
    }
    if constexpr(!ALIGN) return;
    if(t/32<ROWS)__threadfence();__syncthreads();
    if(t==0){last=(atomicAdd(barrier,1)+1)==gridDim.x;if(last)atomicExch(barrier,0);}
    __syncthreads();if(!last)return;
    cta_fast_align<256,true,true>(al,ids,expert_map,sorted,experts,padded,M,E_cnt,6,block_size,max_tokens,max_blocks,ignore_invalid);
}

// ---------------------------------------------------------------------------
// Small-M (M <= 16) single-launch router for E=384, top-6.
//
//   all CTAs : split-K gate GEMM tile (BM=16, BN=32, BK=128, 3 stages), grid
//              (12 expert tiles, split_k); with DO_ALIGN they also prefill the
//              sorted_token_ids sentinels / expert_ids=-1 like router_warp384.
//   last CTA per expert tile (ticket 1): fixed-order split reduction (same
//              order as router_warp384), sqrtsoftplus (log1pf/expf guards) +
//              per-row bias / image bias + NaN guard.  Score and weight are
//              stored in place into the split-0 / split-1 partial slots of the
//              same (row, expert) so no extra workspace is needed.
//   last expert-tile finisher (ticket 2): deterministic top-6 per row (stable
//              float max, smallest expert id on ties), renormalize + scale,
//              write topk_ids / topk_weights; with DO_ALIGN run the group-only
//              in-SMEM align (cta_fast_align<128, true, true>).
// Topk-only mode (DO_ALIGN=false) never touches the align outputs: it is the
// fast path when sm80_mxfp4_moe_small_m consumes topk_ids/topk_weights
// directly and builds its own compact metadata.
// ---------------------------------------------------------------------------
static constexpr int SMALL_M_MAX = 16;
static constexpr int SMALL_E = 384;
static constexpr int SMALL_BN = 32;
static constexpr int SMALL_TILES = SMALL_E / SMALL_BN;   // 12
static constexpr int SMALL_TOPK = 6;
static constexpr int SMALL_SPLIT = 8;
static_assert(SMALL_TILES <= TICKET_GLOBAL, "per-tile tickets overlap the global ticket");
static_assert((TICKET_BASE + TICKET_GLOBAL + 1) * sizeof(int32_t) <= BARRIER_BYTES, "ticket block");

// Ticket pattern (as in CUTLASS semaphores): writes ordered by __syncthreads,
// one thread publishes with a gpu-scope acq_rel atomic (release cumulative over
// the barrier, acquire of earlier arrivals); consumers use L1-bypassing loads.
__device__ __forceinline__ int atom_add_acq_rel_gpu(int* p, int v) {
    int old;
    asm volatile("atom.acq_rel.gpu.global.add.s32 %0, [%1], %2;\n" : "=r"(old) : "l"(p), "r"(v) : "memory");
    return old;
}

using SmallGemm = RouterGemmShape<16, SMALL_BN, 3>;
static constexpr size_t SMALL_SMEM =
    SmallGemm::SMEM_BYTES > sizeof(AlignSmem) ? SmallGemm::SMEM_BYTES : sizeof(AlignSmem);

template <bool DO_ALIGN>
__global__ __launch_bounds__(128, 2) void router_small_m_fused_kernel(
    const __nv_bfloat16* __restrict__ x_ptr,
    const __nv_bfloat16* __restrict__ w_ptr,
    float* part,                                  // [split_k, M, 384] workspace
    const float* __restrict__ bias,
    const float* __restrict__ bias_vl,
    const int64_t* __restrict__ input_ids,
    const int32_t* __restrict__ expert_map,
    int32_t* tickets,                             // [16]: per-tile 0..11, global 15
    float* __restrict__ weights,
    int32_t* ids,
    int32_t* sorted, int32_t* experts, int32_t* padded,
    int M, int K, int E_cnt, int split_k, int block_size, int max_tokens, int max_blocks,
    float scale, int ignore_invalid, int64_t sentinel) {
    __shared__ __align__(16) uint8_t smem_raw[SMALL_SMEM];
    __shared__ int s_flag;
    const int tid = threadIdx.x, lane = tid & 31, wid = tid >> 5;
    const int tile = blockIdx.x;
    const int n0 = tile * SMALL_BN;

    if constexpr (DO_ALIGN) {
        // Distributed full-capacity initialization (see router_warp384_kernel);
        // published by the ticket fences below.
        const int nthreads = gridDim.x * gridDim.y * blockDim.x;
        const int i = (blockIdx.y * gridDim.x + blockIdx.x) * blockDim.x + tid;
        const int fill_v = M * SMALL_TOPK;
        const int4 fill = make_int4(fill_v, fill_v, fill_v, fill_v);
        for (int j = i; j < max_tokens / 4; j += nthreads) reinterpret_cast<int4*>(sorted)[j] = fill;
        if ((max_tokens / 4) * 4 + i < max_tokens) sorted[(max_tokens / 4) * 4 + i] = fill_v;
        for (int j = i; j < max_blocks; j += nthreads) experts[j] = -1;
    }

    router_gemm_bk128_tile<16, SMALL_BN, 3>(x_ptr, w_ptr, part, M, K, SMALL_E, split_k,
                                            n0, blockIdx.y, 0, smem_raw);

    // ---- ticket 1: last K split of this expert tile reduces it --------------
    __syncthreads();
    if (tid == 0) {
        int prev = atom_add_acq_rel_gpu(&tickets[tile], 1);
        int last = (prev == split_k - 1) ? 1 : 0;
        if (last) atomicExch(&tickets[tile], 0);
        s_flag = last;
    }
    __syncthreads();
    if (!s_flag) return;

    const size_t split_stride = (size_t)M * SMALL_E;
    for (int i = tid; i < M * SMALL_BN; i += blockDim.x) {
        const int row = i >> 5;
        const int e = n0 + (i & 31);
        float* p = part + (size_t)row * SMALL_E + e;
        float v = 0;
        for (int sp = 0; sp < split_k; ++sp) v += __ldcg(p + sp * split_stride);
        const bool img = bias_vl && input_ids && sentinel > 0 && input_ids[row] >= sentinel &&
                         input_ids[row] < sentinel + 5;
        const float* bp = img ? bias_vl : bias;
        const float w = eval_sqrtsoftplus(v);
        float value = w + (bp ? bp[e] : 0);
        if (isnan(value)) value = -1e30f;
        __stcg(p, value);                 // split-0 slot -> selection score
        __stcg(p + split_stride, w);      // split-1 slot -> routing weight
    }

    // ---- ticket 2: last finished tile selects top-6 per row ------------------
    __syncthreads();
    if (tid == 0) {
        int prev = atom_add_acq_rel_gpu(&tickets[TICKET_GLOBAL], 1);
        int last = (prev == (int)gridDim.x - 1) ? 1 : 0;
        if (last) atomicExch(&tickets[TICKET_GLOBAL], 0);
        s_flag = last;
    }
    __syncthreads();
    if (!s_flag) return;

    for (int m = wid; m < M; m += (int)(blockDim.x >> 5)) {
        float value[12], weight[12];
        #pragma unroll
        for (int i = 0; i < 12; i++) {
            value[i] = __ldcg(part + (size_t)m * SMALL_E + i * 32 + lane);
            weight[i] = __ldcg(part + split_stride + (size_t)m * SMALL_E + i * 32 + lane);
        }
        float selected = 0, sum = 0;
        int selected_id = 0;
        #pragma unroll
        for (int rank = 0; rank < SMALL_TOPK; rank++) {
            float vmax = value[0];
            #pragma unroll
            for (int i = 1; i < 12; i++) vmax = fmaxf(vmax, value[i]);
            unsigned u = __float_as_uint(vmax);
            unsigned ordered = u ^ ((int(u) < 0) ? 0xffffffffU : 0x80000000U);
            ordered = __reduce_max_sync(0xffffffff, ordered);
            u = ordered ^ ((ordered & 0x80000000U) ? 0x80000000U : 0xffffffffU);
            vmax = __uint_as_float(u);
            int winner = SMALL_E;
            #pragma unroll
            for (int i = 0; i < 12; i++) if (value[i] == vmax) winner = min(winner, i * 32 + lane);
            winner = __reduce_min_sync(0xffffffff, winner);
            float picked = 0;
            #pragma unroll
            for (int i = 0; i < 12; i++) if (i * 32 + lane == winner) { picked = weight[i]; value[i] = -INFINITY; }
            picked = __shfl_sync(0xffffffff, picked, winner & 31);
            sum += picked;
            if (lane == rank) { selected = picked; selected_id = winner; }
        }
        if (lane < SMALL_TOPK) {
            ids[m * SMALL_TOPK + lane] = selected_id;
            weights[m * SMALL_TOPK + lane] = selected * (scale / (sum > 0 ? sum : 1));
        }
    }

    if constexpr (DO_ALIGN) {
        __syncthreads();  // topk_ids visible CTA-wide; GEMM SMEM is free for reuse
        AlignSmem& al = *reinterpret_cast<AlignSmem*>(smem_raw);
        cta_fast_align<128, true, true>(al, ids, expert_map, sorted, experts, padded, M, E_cnt,
                                        SMALL_TOPK, block_size, max_tokens, max_blocks, ignore_invalid);
    }
}

static int router_small_m_max() {
    static const int v = [] {
        const char* e = std::getenv("HDLAB_ROUTER_SMALL_M_MAX");
        int m = e ? std::atoi(e) : 8;
        return m < 0 ? 0 : (m > SMALL_M_MAX ? SMALL_M_MAX : m);
    }();
    return v;
}

static int launch_reduce_topk_align(
    const float* part_buf,
    const float* bias_ptr,
    const int32_t* expert_map,
    const float* bias_vl_ptr,
    const int64_t* input_ids,
    int32_t* barrier_ptr,
    float* topk_weights,
    int32_t* topk_ids,
    int32_t* sorted_token_ids,
    int32_t* expert_ids,
    int32_t* num_tokens_post_padded,
    int M, int E, int E_cnt, int topk, int split_k, int block_size,
    int max_num_tokens_padded, int max_num_m_blocks,
    float routed_scaling_factor, int ignore_invalid_experts, int64_t image_sentinel_lo,
    cudaStream_t stream, bool fast384=false, bool topk_only=false) {
    if(E==384 && topk==6 && M<=192 && split_k==8 && fast384 && barrier_ptr) {
        auto run384=[&](auto rows){
            constexpr int R=decltype(rows)::value;
            auto kern=topk_only ? router_warp384_kernel<8,R,false> : router_warp384_kernel<8,R,true>;
            kern<<<(M+R-1)/R,256,0,stream>>>(
                part_buf,bias_ptr,expert_map,bias_vl_ptr,input_ids,barrier_ptr,
                topk_weights,topk_ids,sorted_token_ids,expert_ids,num_tokens_post_padded,
                M,E_cnt,block_size,max_num_tokens_padded,max_num_m_blocks,routed_scaling_factor,
                ignore_invalid_experts,image_sentinel_lo);
        };
        if(M>=96)run384(std::integral_constant<int,4>{});
        else run384(std::integral_constant<int,1>{});
        return cudaGetLastError()==cudaSuccess?0:-2;
    }
    const bool fuse_align = !topk_only && (M <= 192) && (M <= 2 || barrier_ptr != nullptr);
    int grid_x = (M + 1) / 2;
    if (grid_x > 108) grid_x = 108;

    auto dispatch_all = [&](auto iters_c, auto topk_c, auto align_c) {
        constexpr int IT = iters_c.value;
        constexpr int TK = topk_c.value;
        constexpr bool AL = align_c.value;
        auto run = [&](auto sp_c) {
            constexpr int SP = sp_c.value;
            router_reduce_topk_align_fast_kernel<IT, TK, SP, AL><<<grid_x, 256, 0, stream>>>(
                part_buf, bias_ptr, expert_map, bias_vl_ptr, input_ids,
                (AL && grid_x > 1 ? barrier_ptr : nullptr),
                topk_weights, topk_ids, sorted_token_ids, expert_ids, num_tokens_post_padded,
                M, E, E_cnt, topk, split_k, block_size,
                max_num_tokens_padded, max_num_m_blocks,
                routed_scaling_factor, ignore_invalid_experts, image_sentinel_lo);
        };
        if (split_k == 1) run(std::integral_constant<int, 1>{});
        else if (split_k == 4) run(std::integral_constant<int, 4>{});
        else if (split_k == 8) run(std::integral_constant<int, 8>{});
        else run(std::integral_constant<int, 0>{});
    };

    auto dispatch_topk = [&](auto iters_c) {
        if (fuse_align) {
            if (topk == 6) dispatch_all(iters_c, std::integral_constant<int, 6>{}, std::true_type{});
            else if (topk == 3) dispatch_all(iters_c, std::integral_constant<int, 3>{}, std::true_type{});
            else dispatch_all(iters_c, std::integral_constant<int, 0>{}, std::true_type{});
        } else {
            if (topk == 6) dispatch_all(iters_c, std::integral_constant<int, 6>{}, std::false_type{});
            else if (topk == 3) dispatch_all(iters_c, std::integral_constant<int, 3>{}, std::false_type{});
            else dispatch_all(iters_c, std::integral_constant<int, 0>{}, std::false_type{});
        }
    };

    if (E <= 128) dispatch_topk(std::integral_constant<int, 1>{});
    else if (E <= 256) dispatch_topk(std::integral_constant<int, 2>{});
    else if (E <= 384) dispatch_topk(std::integral_constant<int, 3>{});
    else dispatch_topk(std::integral_constant<int, 4>{});

    if (cudaGetLastError() != cudaSuccess) return -2;

    if (!fuse_align && !topk_only) {
        router_fast_align_512_kernel<<<1, 512, 0, stream>>>(
            topk_ids, expert_map, sorted_token_ids, expert_ids, num_tokens_post_padded,
            M, E_cnt, topk, block_size, max_num_tokens_padded, max_num_m_blocks, ignore_invalid_experts);
        if (cudaGetLastError() != cudaSuccess) return -2;
    }
    return 0;
}

}  // namespace

extern "C" {

int sm80_router_align_init(int device_id) {
    return ensure_device_state(device_id, nullptr, true);
}

size_t sm80_fused_gate_topk_align_workspace_bytes(int M, int num_experts) {
    if (M <= 0 || num_experts <= 0) return 0;
    return (size_t)8 * (size_t)M * (size_t)num_experts * sizeof(float);
}

static int fused_gate_topk_align(
    const void* x_bf16,
    const void* w_gate_bf16,
    const void* e_score_bias_fp32,
    const void* expert_map_i32,
    const void* bias_vl_fp32,
    const void* input_ids_i64,
    void* topk_weights_fp32,
    void* topk_ids_i32,
    void* sorted_token_ids_i32,
    void* expert_ids_i32,
    void* num_tokens_post_padded_i32,
    void* workspace_ptr,
    int M, int K, int num_experts, int num_local_experts, int topk, int block_size,
    int max_num_tokens_padded, int max_num_m_blocks,
    float routed_scaling_factor, int ignore_invalid_experts, int64_t image_sentinel_lo,
    void* stream_ptr, bool ep4_topk_consumer) {
    if (M <= 0 || M > MAX_M_FUSED || K <= 0 || (K & 63) != 0 ||
        num_experts <= 0 || num_experts > MAX_EXPERTS ||
        topk <= 0 || topk > MAX_TOPK || block_size <= 0 ||
        M * topk > MAX_SMEM_SORT_ITEMS) {
        return -1;
    }

    int dev = -1;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) return -2;
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);

    // Null align outputs = top-k only (sm80_mxfp4_moe_small_m reads topk_ids /
    // topk_weights directly); a partial set of align outputs is an error.
    const int n_align_null = (sorted_token_ids_i32 == nullptr) + (expert_ids_i32 == nullptr) +
                             (num_tokens_post_padded_i32 == nullptr);
    if (n_align_null != 0 && n_align_null != 3) return -1;
    const bool topk_only = (n_align_null == 3);

    int E_cnt = (expert_map_i32 != nullptr && ignore_invalid_experts != 0 && num_local_experts > 0)
                    ? num_local_experts
                    : num_experts;
    if (E_cnt > MAX_EXPERTS) return -1;

    if (ensure_device_state(dev, stream, !workspace_ptr) != 0) return -3;
    auto* barrier_ptr = g_dev_state[dev].barrier;
    auto* part_buf = workspace_ptr ? static_cast<float*>(workspace_ptr) : g_dev_state[dev].part_buf;

    // The dedicated top-k API represents the EP4 consumer without an expert map.
    const bool ep4 = K == 5120 && num_experts == SMALL_E && topk == SMALL_TOPK &&
                     ((E_cnt == 96 && expert_map_i32 && ignore_invalid_experts) ||
                      ep4_topk_consumer);
    if (ep4 && M <= router_small_m_max()) {
        ensure_smem_attrs(dev);
        dim3 grid(SMALL_TILES, SMALL_SPLIT);
        auto run = [&](auto align_c) {
            router_small_m_fused_kernel<decltype(align_c)::value><<<grid, 128, 0, stream>>>(
                reinterpret_cast<const __nv_bfloat16*>(x_bf16),
                reinterpret_cast<const __nv_bfloat16*>(w_gate_bf16), part_buf,
                reinterpret_cast<const float*>(e_score_bias_fp32),
                reinterpret_cast<const float*>(bias_vl_fp32),
                reinterpret_cast<const int64_t*>(input_ids_i64),
                reinterpret_cast<const int32_t*>(expert_map_i32),
                barrier_ptr + TICKET_BASE,
                reinterpret_cast<float*>(topk_weights_fp32),
                reinterpret_cast<int32_t*>(topk_ids_i32),
                reinterpret_cast<int32_t*>(sorted_token_ids_i32),
                reinterpret_cast<int32_t*>(expert_ids_i32),
                reinterpret_cast<int32_t*>(num_tokens_post_padded_i32),
                M, K, E_cnt, SMALL_SPLIT, block_size, max_num_tokens_padded, max_num_m_blocks,
                routed_scaling_factor, ignore_invalid_experts, image_sentinel_lo);
        };
        if (topk_only) run(std::false_type{});
        else run(std::true_type{});
        return cudaGetLastError() == cudaSuccess ? 0 : -2;
    }

    const bool k128 = ((K & 127) == 0);
    int split_k = 8;
    int mode = 3;  // 0: 16x32x128(3st), 1: 32x32x128(2st), 2: 64x32x128(2st), 3: 64x64x64(3st)
    if (k128) {
        int total_kt = K >> 7;
        if (M <= 16) {
            mode = 0; split_k = 8;
        } else if (M <= 32) {
            mode = 1; split_k = 8;
        } else if (M <= 64) {
            mode = 2; split_k = 8;
        } else {
            // M=96..192: 64x32x128(2st) with SPLIT_K=4 -> 96..144 CTAs (1 wave @ 3 CTAs/SM), HALF partial traffic!
            mode = 2; split_k = 4;
        }
        if (split_k > total_kt) split_k = total_kt;
    } else {
        mode = 3;
        int total_kt = K >> 6;
        split_k = (total_kt >= 8) ? 8 : total_kt;
    }
    // The actual EP4 router has 384 experts and K=5120. A wider N tile
    // amortizes X loads and halves the CTA count for M>=48.
    if(K==5120 && num_experts==384 && M<=192) {
        split_k=8;
        mode=M<=16?0:(M<=32?1:4);
    }
    if (split_k < 1) split_k = 1;

    ensure_smem_attrs(dev);

    if (mode == 0) {
        dim3 grid((num_experts + 31) / 32, split_k, 1);
        router_gemm_bk128_kernel<16, 32, 3><<<grid, 128, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(x_bf16),
            reinterpret_cast<const __nv_bfloat16*>(w_gate_bf16),
            part_buf, M, K, num_experts, split_k);
    } else if (mode == 1) {
        dim3 grid((num_experts + 31) / 32, split_k, 1);
        router_gemm_bk128_kernel<32, 32, 2><<<grid, 128, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(x_bf16),
            reinterpret_cast<const __nv_bfloat16*>(w_gate_bf16),
            part_buf, M, K, num_experts, split_k);
    } else if (mode == 2) {
        dim3 grid((num_experts + 31) / 32, split_k, (M + 63) / 64);
        router_gemm_bk128_kernel<64, 32, 2><<<grid, 128, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(x_bf16),
            reinterpret_cast<const __nv_bfloat16*>(w_gate_bf16),
            part_buf, M, K, num_experts, split_k);
    } else if(mode==4) {
        dim3 grid((num_experts+63)/64,split_k,(M+31)/32);
        router_gemm_bk128_kernel<32,64,2><<<grid,128,0,stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(x_bf16),
            reinterpret_cast<const __nv_bfloat16*>(w_gate_bf16),part_buf,M,K,num_experts,split_k);
    } else {
        dim3 grid((num_experts + 63) / 64, split_k, (M + 63) / 64);
        router_gemm_64x64_bk64_st3_kernel<<<grid, 256, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(x_bf16),
            reinterpret_cast<const __nv_bfloat16*>(w_gate_bf16),
            part_buf, M, K, num_experts, split_k);
    }
    if (cudaGetLastError() != cudaSuccess) return -2;

    return launch_reduce_topk_align(
        part_buf,
        reinterpret_cast<const float*>(e_score_bias_fp32),
        reinterpret_cast<const int32_t*>(expert_map_i32),
        reinterpret_cast<const float*>(bias_vl_fp32),
        reinterpret_cast<const int64_t*>(input_ids_i64),
        barrier_ptr,
        reinterpret_cast<float*>(topk_weights_fp32),
        reinterpret_cast<int32_t*>(topk_ids_i32),
        reinterpret_cast<int32_t*>(sorted_token_ids_i32),
        reinterpret_cast<int32_t*>(expert_ids_i32),
        reinterpret_cast<int32_t*>(num_tokens_post_padded_i32),
        M, num_experts, E_cnt, topk, split_k, block_size,
        max_num_tokens_padded, max_num_m_blocks,
        routed_scaling_factor, ignore_invalid_experts, image_sentinel_lo, stream,
        ep4, topk_only);
}

int sm80_fused_gate_topk_align(
    const void* x_bf16,
    const void* w_gate_bf16,
    const void* e_score_bias_fp32,
    const void* expert_map_i32,
    const void* bias_vl_fp32,
    const void* input_ids_i64,
    void* topk_weights_fp32,
    void* topk_ids_i32,
    void* sorted_token_ids_i32,
    void* expert_ids_i32,
    void* num_tokens_post_padded_i32,
    void* workspace_ptr,
    int M, int K, int num_experts, int num_local_experts, int topk, int block_size,
    int max_num_tokens_padded, int max_num_m_blocks,
    float routed_scaling_factor, int ignore_invalid_experts, int64_t image_sentinel_lo,
    void* stream_ptr) {
    return fused_gate_topk_align(
        x_bf16, w_gate_bf16, e_score_bias_fp32, expert_map_i32, bias_vl_fp32, input_ids_i64,
        topk_weights_fp32, topk_ids_i32, sorted_token_ids_i32, expert_ids_i32, num_tokens_post_padded_i32,
        workspace_ptr, M, K, num_experts, num_local_experts, topk, block_size,
        max_num_tokens_padded, max_num_m_blocks, routed_scaling_factor, ignore_invalid_experts,
        image_sentinel_lo, stream_ptr, false);
}

int sm80_fused_topk_align_from_logits(
    const void* logits_fp32,
    const void* e_score_bias_fp32,
    const void* expert_map_i32,
    const void* bias_vl_fp32,
    const void* input_ids_i64,
    void* topk_weights_fp32,
    void* topk_ids_i32,
    void* sorted_token_ids_i32,
    void* expert_ids_i32,
    void* num_tokens_post_padded_i32,
    int M, int num_experts, int num_local_experts, int topk, int block_size,
    int max_num_tokens_padded, int max_num_m_blocks,
    float routed_scaling_factor, int ignore_invalid_experts, int64_t image_sentinel_lo,
    void* stream_ptr) {
    if (M <= 0 || M > MAX_M_FUSED ||
        num_experts <= 0 || num_experts > MAX_EXPERTS ||
        topk <= 0 || topk > MAX_TOPK || block_size <= 0 ||
        M * topk > MAX_SMEM_SORT_ITEMS) {
        return -1;
    }
    const int n_align_null = (sorted_token_ids_i32 == nullptr) + (expert_ids_i32 == nullptr) +
                             (num_tokens_post_padded_i32 == nullptr);
    if (n_align_null != 0 && n_align_null != 3) return -1;
    int dev = -1;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) return -2;
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    int E_cnt = (expert_map_i32 != nullptr && ignore_invalid_experts != 0 && num_local_experts > 0)
                    ? num_local_experts
                    : num_experts;
    if (E_cnt > MAX_EXPERTS) return -1;

    if (ensure_device_state(dev, stream, false) != 0) return -3;
    auto* barrier_ptr = g_dev_state[dev].barrier;

    return launch_reduce_topk_align(
        reinterpret_cast<const float*>(logits_fp32),
        reinterpret_cast<const float*>(e_score_bias_fp32),
        reinterpret_cast<const int32_t*>(expert_map_i32),
        reinterpret_cast<const float*>(bias_vl_fp32),
        reinterpret_cast<const int64_t*>(input_ids_i64),
        barrier_ptr,
        reinterpret_cast<float*>(topk_weights_fp32),
        reinterpret_cast<int32_t*>(topk_ids_i32),
        reinterpret_cast<int32_t*>(sorted_token_ids_i32),
        reinterpret_cast<int32_t*>(expert_ids_i32),
        reinterpret_cast<int32_t*>(num_tokens_post_padded_i32),
        M, num_experts, E_cnt, topk, 1, block_size,
        max_num_tokens_padded, max_num_m_blocks,
        routed_scaling_factor, ignore_invalid_experts, image_sentinel_lo, stream,
        false, n_align_null == 3);
}

// Top-k only router (gate GEMM + sqrtsoftplus + bias + deterministic top-k +
// renorm) for consumers that read topk_ids / topk_weights directly, such as
// sm80_mxfp4_moe_small_m.  Equivalent to sm80_fused_gate_topk_align with null
// sorted_token_ids / expert_ids / num_tokens_post_padded; topk_ids are global
// expert ids.  M <= HDLAB_ROUTER_SMALL_M_MAX (default 8, max 16) with E=384,
// topk=6, K == 5120 runs as one launch; other shapes run the two-kernel
// path with no alignment work.
int sm80_router_topk_only(
    const void* x_bf16,
    const void* w_gate_bf16,
    const void* e_score_bias_fp32,
    const void* bias_vl_fp32,
    const void* input_ids_i64,
    void* topk_weights_fp32,
    void* topk_ids_i32,
    void* workspace_ptr,
    int M, int K, int num_experts, int topk,
    float routed_scaling_factor, int64_t image_sentinel_lo,
    void* stream_ptr) {
    return fused_gate_topk_align(
        x_bf16, w_gate_bf16, e_score_bias_fp32, nullptr, bias_vl_fp32, input_ids_i64,
        topk_weights_fp32, topk_ids_i32, nullptr, nullptr, nullptr, workspace_ptr,
        M, K, num_experts, num_experts, topk, 1, 0, 0,
        routed_scaling_factor, 0, image_sentinel_lo, stream_ptr, true);
}

}  // extern "C"
