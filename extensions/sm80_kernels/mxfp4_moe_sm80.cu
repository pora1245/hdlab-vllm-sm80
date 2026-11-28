// SPDX-License-Identifier: Apache-2.0
// Clean-room SM80+ MXFP4 MoE kernels (Adaptive-16 large-M + chunk=8 small-M EP4 decode).

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cstdint>
#include <type_traits>
#include <cstddef>
#include "sm80_common.cuh"

// ===========================================================================
// Part 1: mxfp4_moe_sm80.cu
// ===========================================================================
namespace hdlab_mxfp4_large_m {

namespace {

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

__device__ __forceinline__ uint32_t pack_bf16x2(float lo, float hi) {
    __nv_bfloat162 v = __floats2bfloat162_rn(lo, hi);
    return *reinterpret_cast<const uint32_t*>(&v);
}

// ---------------------------------------------------------------------------
// Branchless LOP3 + Non-FTZ FP32 FP4-E2M1 x UE8M0 -> BF16x2 Dequantization
// ---------------------------------------------------------------------------
// Note: Explicit non-volatile `mul.rn.f32` (WITHOUT `.ftz`) guarantees exact
// conversion of E2M1 subnormal +/-0.5 (raw FP32 0x00400000 = 0.5 * 2^-126)
// even when compiled with --use_fast_math, without blocking instruction scheduling.
__device__ __forceinline__ uint32_t lop3_ea(uint32_t a, uint32_t b, uint32_t c) {
    uint32_t r;
    asm("lop3.b32 %0, %1, %2, %3, 0xEA;" : "=r"(r) : "r"(a), "r"(b), "r"(c));
    return r;
}

__device__ __forceinline__ float mul_rn_f32_noftz(float a, float b) {
    float r;
    asm("mul.rn.f32 %0, %1, %2;" : "=f"(r) : "f"(a), "f"(b));
    return r;
}

__device__ __forceinline__ uint32_t fp4_pair_to_bf16x2_f32(uint32_t raw_bf16x2, float sc) {
    const float f0 = mul_rn_f32_noftz(__uint_as_float(raw_bf16x2 << 16), sc);
    const float f1 = mul_rn_f32_noftz(__uint_as_float(raw_bf16x2 & 0xFFFF0000u), sc);
    return __byte_perm(__float_as_uint(f0), __float_as_uint(f1), 0x7632u);
}

__device__ __forceinline__ uint32_t mul_bf16x2_pow2_hi(uint32_t b, uint32_t e) {
    // Exact scale-up for UE8M0 e in [129, 254]: multiply BF16x2 by 2^(e - 128) = ((e - 1) << 23).
    const float hi = __uint_as_float((e - 1u) << 23);
    const float f0 = mul_rn_f32_noftz(__uint_as_float(b << 16), hi);
    const float f1 = mul_rn_f32_noftz(__uint_as_float(b & 0xFFFF0000u), hi);
    return __byte_perm(__float_as_uint(f0), __float_as_uint(f1), 0x7632u);
}

// Unpacks 1 Marlin-interleaved int32 word (8 FP4 E2M1 nibbles: [0,2,4,6,1,3,5,7])
// directly into 2 full m16n8k16 B-operand fragments:
//   (b0_0, b1_0) for block 0 (n = col + 0), scaled by sc0 = 2^(min(e0, 128) - 1)
//   (b0_1, b1_1) for block 1 (n = col + 8), scaled by sc1 = 2^(min(e1, 128) - 1)
__device__ __forceinline__ void unpack_marlin_fp4_u32_f32(
    uint32_t w,
    float sc0,
    float sc1,
    uint32_t& b0_0,
    uint32_t& b1_0,
    uint32_t& b0_1,
    uint32_t& b1_1) {
    const uint32_t r0 = lop3_ea(w << 6,  0x01C001C0u, (w << 12) & 0x80008000u);
    const uint32_t r1 = lop3_ea(w << 2,  0x01C001C0u, (w << 8)  & 0x80008000u);
    const uint32_t r2 = lop3_ea(w >> 2,  0x01C001C0u, (w << 4)  & 0x80008000u);
    const uint32_t r3 = lop3_ea(w >> 6,  0x01C001C0u, w         & 0x80008000u);
    b0_0 = fp4_pair_to_bf16x2_f32(r0, sc0);
    b1_0 = fp4_pair_to_bf16x2_f32(r1, sc0);
    b0_1 = fp4_pair_to_bf16x2_f32(r2, sc1);
    b1_1 = fp4_pair_to_bf16x2_f32(r3, sc1);
}

__device__ __forceinline__ float e8m0_to_premul_scale(uint32_t e) {
    // Maps UE8M0 exponent e in [0, 128] to FP32 2^(e - 1) = (e + 126) << 23.
    // For e > 128, clamps to 2^127 here and applies exact 2^(e - 128) in mul_bf16x2_pow2_hi.
    const uint32_t ec = (e > 128u) ? 128u : e;
    return __uint_as_float((ec + 126u) << 23);
}

__device__ __forceinline__ float swiglu_clamp_f32(float g, float u, float limit) {
    if (limit > 0.0f) {
        g = fminf(g, limit);
        u = fminf(fmaxf(u, -limit), limit);
    }
    return (g / (1.0f + __expf(-g))) * u;
}

// ---------------------------------------------------------------------------
// Kernel 1 (Prefill Hero): 16-Row Adaptive-M BM=128, BN=128, 8 Warps, 3 Stages
// ---------------------------------------------------------------------------
// - Consumes moe_align_block_size(block_size=128) directly
// - Each warp owns WM = active_rows (16..128) x WN = 16 -> 64 acc regs max,
//   0 bytes stack, 0 bytes spill, 128 regs -> 2 CTAs/SM (16 warps/SM) on SM80
// - Only 1 uint32 weight word unpacked per warp per K=16 (2x less dequant/FLOP!)
template <bool FUSE_SWIGLU>
__global__ __launch_bounds__(256, 2) void mxfp4_moe_adaptive16_bm128_kernel(
    const __nv_bfloat16* __restrict__ A,
    const uint4* __restrict__ B_marlin,
    const uint8_t* __restrict__ S_marlin,
    __nv_bfloat16* __restrict__ C,
    const int32_t* __restrict__ sorted_token_ids,
    const int32_t* __restrict__ expert_ids,
    const int32_t* __restrict__ num_tokens_post_padded,
    const float* __restrict__ topk_weights,
    int size_m,
    int size_n,
    int size_k,
    int top_k,
    int mul_topk_weights,
    float swiglu_limit) {
    constexpr int BM = 128;
    constexpr int BK = 64;
    constexpr int STAGES = 3;
    constexpr int M_GROUP = 4;

    const int num_n_tiles = size_n >> 7;  // N / 128 (standalone: 128 cols; fused: 64 gate + 64 up)
    const int n_pad = num_tokens_post_padded[0];
    const int valid_m_blocks = (n_pad + BM - 1) / BM;
    const int total_valid = valid_m_blocks * num_n_tiles;
    const int pid = blockIdx.x;
    if (pid >= total_valid) return;

    // Swizzle pid across (M_GROUP consecutive m_blocks) x (all num_n_tiles) for dual A + W L2 hit
    const int tiles_per_group = M_GROUP * num_n_tiles;
    const int group_id = pid / tiles_per_group;
    const int first_m = group_id * M_GROUP;
    const int group_m = min(M_GROUP, valid_m_blocks - first_m);
    const int in_group = pid - group_id * tiles_per_group;
    const int m_blk = first_m + (in_group % group_m);
    const int n_tile = in_group / group_m;

    const int expert_id = expert_ids[m_blk];
    if (expert_id < 0) return;

    constexpr int META_BYTES = 1664;                 // 128*12 + 32B flags, 128B aligned
    constexpr int A_STAGE_BYTES = BM * BK * 2;       // 16384 B
    constexpr int B_STAGE_BYTES = 4 * 2 * 32 * 16;   // 4096 B
    constexpr int S_STAGE_BYTES = 2 * 2 * 64;        // 256 B

    extern __shared__ uint8_t smem_raw[];
    int32_t* s_a_row = reinterpret_cast<int32_t*>(smem_raw);
    int32_t* s_c_row = s_a_row + BM;
    float* s_tw = reinterpret_cast<float*>(s_c_row + BM);
    int32_t* s_tile_valid = reinterpret_cast<int32_t*>(s_tw + BM);  // 8 flags (one per 16-row tile)

    uint8_t* pipe_base = smem_raw + META_BYTES;
    uint16_t* s_A_base = reinterpret_cast<uint16_t*>(pipe_base);
    uint4* s_B_base = reinterpret_cast<uint4*>(pipe_base + STAGES * A_STAGE_BYTES);
    uint8_t* s_S_base = pipe_base + STAGES * (A_STAGE_BYTES + B_STAGE_BYTES);

    const int tid = threadIdx.x;       // 0..255
    const int warp_id = tid >> 5;      // 0..7
    const int lane = tid & 31;         // 0..31
    const int num_valid_slots = size_m * top_k;

    if (tid < BM) {
        const int tok_slot = sorted_token_ids[m_blk * BM + tid];
        const bool ok = (tok_slot >= 0 && tok_slot < num_valid_slots);
        if (ok) {
            s_a_row[tid] = (top_k == 1) ? tok_slot : (tok_slot / top_k);
            s_c_row[tid] = tok_slot;
            s_tw[tid] = (mul_topk_weights && topk_weights != nullptr) ? topk_weights[tok_slot] : 1.0f;
        } else {
            s_a_row[tid] = -1;
            s_c_row[tid] = -1;
            s_tw[tid] = 0.0f;
        }
        const unsigned mask = __ballot_sync(0xFFFFFFFFu, ok);
        if (lane == 0) {
            s_tile_valid[warp_id * 2 + 0] = ((mask & 0xFFFFu) != 0u) ? 1 : 0;
            s_tile_valid[warp_id * 2 + 1] = ((mask >> 16) != 0u) ? 1 : 0;
        }
    }
    __syncthreads();

    int active_mt = 0;
    #pragma unroll
    for (int t = 7; t >= 0; --t) {
        if (s_tile_valid[t]) {
            active_mt = t + 1;
            break;
        }
    }
    if (active_mt == 0) return;

    const int num_k_tiles = size_k >> 6;
    const size_t w_row_stride_u4 = static_cast<size_t>(size_n >> 1);
    const size_t w_k64_stride_u4 = w_row_stride_u4 << 2;
    const uint4* B_exp =
        B_marlin + static_cast<size_t>(expert_id) * static_cast<size_t>(size_k >> 4) * w_row_stride_u4;
    const size_t s_row_stride_u8 = static_cast<size_t>(size_n);
    const size_t s_k64_stride_u8 = s_row_stride_u8 << 1;
    const uint8_t* S_exp =
        S_marlin + static_cast<size_t>(expert_id) * static_cast<size_t>(size_k >> 5) * s_row_stride_u8;

    const int inter_n64 = (size_n >> 7);
    const int nt64_0 = FUSE_SWIGLU ? n_tile : (n_tile << 1);
    const int nt64_1 = FUSE_SWIGLU ? (n_tile + inter_n64) : ((n_tile << 1) + 1);

    // Precompute incremental A, B, S pointers (ZERO 64-bit multiplies inside K-loop)
    const int a_r0 = tid >> 3;  // 0..31
    const int a_c8 = tid & 7;
    const int a_swiz = a_c8 ^ (a_r0 & 7);
    const __nv_bfloat16* a_ptrs[4];
    int a_bytes[4];
    uint32_t s_A_dst[4];
    #pragma unroll
    for (int it = 0; it < 4; ++it) {
        const int r = it * 32 + a_r0;
        const int ar = s_a_row[r];
        a_ptrs[it] = (ar >= 0) ? (A + static_cast<size_t>(ar) * size_k + (a_c8 << 3)) : A;
        a_bytes[it] = (ar >= 0) ? 16 : 0;
        s_A_dst[it] = smem_u32(s_A_base + r * BK + (a_swiz << 3));
    }

    const int b_kt_sub = warp_id >> 1;  // 0..3
    const int b_ns = warp_id & 1;       // 0..1
    const uint4* b_ptr =
        B_exp + static_cast<size_t>(b_kt_sub) * w_row_stride_u4 +
        static_cast<size_t>(b_ns ? nt64_1 : nt64_0) * 32 + lane;
    const uint32_t s_B_dst = smem_u32(s_B_base + (b_kt_sub * 2 + b_ns) * 32 + lane);

    const uint8_t* s_ptr = nullptr;
    uint32_t s_S_dst = 0;
    if (tid < 16) {
        const int ks = tid >> 3;
        const int ns = (tid >> 2) & 1;
        const int c16 = tid & 3;
        s_ptr = S_exp + static_cast<size_t>(ks) * s_row_stride_u8 +
                static_cast<size_t>(ns ? nt64_1 : nt64_0) * 64 + (c16 << 4);
        s_S_dst = smem_u32(s_S_base + (ks * 2 + ns) * 64 + (c16 << 4));
    }

    float acc[8][2][4];
    #pragma unroll
    for (int m = 0; m < 8; ++m) {
        acc[m][0][0] = acc[m][0][1] = acc[m][0][2] = acc[m][0][3] = 0.0f;
        acc[m][1][0] = acc[m][1][1] = acc[m][1][2] = acc[m][1][3] = 0.0f;
    }

    const int warp_ns = warp_id >> 2;  // 0..1
    const int warp_j  = warp_id & 3;   // 0..3
    const int col = lane >> 2;
    const int ld_r = lane & 15;
    const int ld_cs = lane >> 4;
    const int s_off0 = col * 8 + ((warp_j & 2) << 1) + (warp_j & 1);
    const int s_off1 = s_off0 + 2;

    auto run_mt = [&](auto mt_tag) {
        constexpr int MT = decltype(mt_tag)::value;
        constexpr int A_CH = (MT + 1) / 2;

        auto issue_next = [&](int stage) {
            const uint32_t ao = stage * A_STAGE_BYTES;
            #pragma unroll
            for (int it = 0; it < A_CH; ++it) {
                cp_async_cg_16(s_A_dst[it] + ao, a_ptrs[it], a_bytes[it]);
                a_ptrs[it] += BK;
            }
            cp_async_cg_16_full(s_B_dst + stage * B_STAGE_BYTES, b_ptr);
            b_ptr += w_k64_stride_u4;
            if (tid < 16) {
                cp_async_cg_16_full(s_S_dst + stage * S_STAGE_BYTES, s_ptr);
                s_ptr += s_k64_stride_u8;
            }
        };

        #pragma unroll
        for (int st = 0; st < STAGES - 1; ++st) {
            if (st < num_k_tiles) issue_next(st);
            cp_async_commit();
        }

        int cur_stage = 0;
        int wr_stage = STAGES - 1;
        for (int kt = 0; kt < num_k_tiles; ++kt) {
            cp_async_wait<STAGES - 2>();
            __syncthreads();
            if (kt + (STAGES - 1) < num_k_tiles) issue_next(wr_stage);
            cp_async_commit();

            const uint16_t* s_A = s_A_base + cur_stage * (BM * BK);
            const uint4* s_B = s_B_base + cur_stage * (4 * 2 * 32);
            const uint8_t* s_S = s_S_base + cur_stage * S_STAGE_BYTES;

            #pragma unroll
            for (int ks = 0; ks < 2; ++ks) {
                const uint8_t* sp = s_S + (ks * 2 + warp_ns) * 64;
                const uint32_t e0_init = sp[s_off0];
                const uint32_t e1_init = sp[s_off1];
                const bool has_hi = ((e0_init | e1_init) > 128u);
                const float f0 = e8m0_to_premul_scale(e0_init);
                const float f1 = e8m0_to_premul_scale(e1_init);
                const uint32_t w0 = reinterpret_cast<const uint32_t*>(
                    s_B + ((ks * 2 + 0) * 2 + warp_ns) * 32 + lane)[warp_j];
                const uint32_t w1 = reinterpret_cast<const uint32_t*>(
                    s_B + ((ks * 2 + 1) * 2 + warp_ns) * 32 + lane)[warp_j];
                uint32_t ws[2] = {w0, w1};

                #pragma unroll
                for (int sub = 0; sub < 2; ++sub) {
                    const int k_step = (ks << 1) + sub;
                    const int swiz_c = ((k_step << 1) + ld_cs) ^ (ld_r & 7);
                    uint32_t a_buf[2][4];
                    ldmatrix_x4(
                        a_buf[0][0], a_buf[0][1], a_buf[0][2], a_buf[0][3],
                        smem_u32(s_A + ld_r * BK + (swiz_c << 3)));

                    uint32_t b0_0, b1_0, b0_1, b1_1;
                    unpack_marlin_fp4_u32_f32(ws[sub], f0, f1, b0_0, b1_0, b0_1, b1_1);
                    if (__builtin_expect(has_hi, 0)) {
                        const uint32_t he0 = sp[s_off0];
                        const uint32_t he1 = sp[s_off1];
                        if (he0 > 128u) {
                            b0_0 = mul_bf16x2_pow2_hi(b0_0, he0);
                            b1_0 = mul_bf16x2_pow2_hi(b1_0, he0);
                        }
                        if (he1 > 128u) {
                            b0_1 = mul_bf16x2_pow2_hi(b0_1, he1);
                            b1_1 = mul_bf16x2_pow2_hi(b1_1, he1);
                        }
                    }

                    #pragma unroll
                    for (int m = 0; m < MT; ++m) {
                        const int cur = m & 1;
                        if (m + 1 < MT) {
                            const int nxt = cur ^ 1;
                            ldmatrix_x4(
                                a_buf[nxt][0], a_buf[nxt][1], a_buf[nxt][2], a_buf[nxt][3],
                                smem_u32(s_A + (((m + 1) << 4) + ld_r) * BK + (swiz_c << 3)));
                        }
                        mma_m16n8k16_bf16(
                            acc[m][0][0], acc[m][0][1], acc[m][0][2], acc[m][0][3],
                            a_buf[cur][0], a_buf[cur][1], a_buf[cur][2], a_buf[cur][3], b0_0, b1_0);
                        mma_m16n8k16_bf16(
                            acc[m][1][0], acc[m][1][1], acc[m][1][2], acc[m][1][3],
                            a_buf[cur][0], a_buf[cur][1], a_buf[cur][2], a_buf[cur][3], b0_1, b1_1);
                    }
                }
            }
            cur_stage = (cur_stage + 1 == STAGES) ? 0 : (cur_stage + 1);
            wr_stage  = (wr_stage  + 1 == STAGES) ? 0 : (wr_stage  + 1);
        }
    };

    switch (active_mt) {
        case 8: run_mt(std::integral_constant<int, 8>{}); break;
        case 7: run_mt(std::integral_constant<int, 7>{}); break;
        case 6: run_mt(std::integral_constant<int, 6>{}); break;
        case 5: run_mt(std::integral_constant<int, 5>{}); break;
        case 4: run_mt(std::integral_constant<int, 4>{}); break;
        case 3: run_mt(std::integral_constant<int, 3>{}); break;
        case 2: run_mt(std::integral_constant<int, 2>{}); break;
        default: run_mt(std::integral_constant<int, 1>{}); break;
    }

    cp_async_wait<0>();
    __syncthreads();

    const int active_rows = active_mt * 16;
    const int gid = lane >> 2;
    const int tid_in_g = lane & 3;

    if constexpr (!FUSE_SWIGLU) {
        constexpr int C_STRIDE = 136;
        uint16_t* s_C = reinterpret_cast<uint16_t*>(pipe_base);
        const int warp_n_off = warp_id * 16;
        #pragma unroll
        for (int m = 0; m < 8; ++m) {
            if (m < active_mt) {
                const int r0 = (m << 4) + gid;
                const int r1 = r0 + 8;
                const float tw0 = mul_topk_weights ? s_tw[r0] : 1.0f;
                const float tw1 = mul_topk_weights ? s_tw[r1] : 1.0f;
                #pragma unroll
                for (int n = 0; n < 2; ++n) {
                    const int c_off = warp_n_off + (n << 3) + (tid_in_g << 1);
                    *reinterpret_cast<uint32_t*>(s_C + r0 * C_STRIDE + c_off) =
                        pack_bf16x2(acc[m][n][0] * tw0, acc[m][n][1] * tw0);
                    *reinterpret_cast<uint32_t*>(s_C + r1 * C_STRIDE + c_off) =
                        pack_bf16x2(acc[m][n][2] * tw1, acc[m][n][3] * tw1);
                }
            }
        }
        __syncthreads();

        const int n_base = n_tile * 128;
        const int rr = tid >> 4;
        const int cc = tid & 15;
        for (int rb = 0; rb < active_rows; rb += 16) {
            const int r = rb + rr;
            const int c_row = s_c_row[r];
            if (c_row >= 0) {
                *reinterpret_cast<uint4*>(C + static_cast<size_t>(c_row) * size_n + n_base + (cc << 3)) =
                    *reinterpret_cast<const uint4*>(s_C + r * C_STRIDE + (cc << 3));
            }
        }
    } else {
        constexpr int G_STRIDE = 66;
        constexpr int O_STRIDE = 72;
        constexpr int GATE_BYTES = ((128 * G_STRIDE * 4 + 127) / 128) * 128;
        float* s_gate = reinterpret_cast<float*>(pipe_base);
        uint16_t* s_out = reinterpret_cast<uint16_t*>(pipe_base + GATE_BYTES);
        const int half_n_off = (warp_id & 3) * 16;

        if (warp_id < 4) {
            #pragma unroll
            for (int m = 0; m < 8; ++m) {
                if (m < active_mt) {
                    const int r0 = (m << 4) + gid;
                    const int r1 = r0 + 8;
                    #pragma unroll
                    for (int n = 0; n < 2; ++n) {
                        const int c_off = half_n_off + (n << 3) + (tid_in_g << 1);
                        s_gate[r0 * G_STRIDE + c_off + 0] = acc[m][n][0];
                        s_gate[r0 * G_STRIDE + c_off + 1] = acc[m][n][1];
                        s_gate[r1 * G_STRIDE + c_off + 0] = acc[m][n][2];
                        s_gate[r1 * G_STRIDE + c_off + 1] = acc[m][n][3];
                    }
                }
            }
        }
        __syncthreads();

        if (warp_id >= 4) {
            #pragma unroll
            for (int m = 0; m < 8; ++m) {
                if (m < active_mt) {
                    const int r0 = (m << 4) + gid;
                    const int r1 = r0 + 8;
                    const float tw0 = mul_topk_weights ? s_tw[r0] : 1.0f;
                    const float tw1 = mul_topk_weights ? s_tw[r1] : 1.0f;
                    #pragma unroll
                    for (int n = 0; n < 2; ++n) {
                        const int c_off = half_n_off + (n << 3) + (tid_in_g << 1);
                        const float g00 = s_gate[r0 * G_STRIDE + c_off + 0] * tw0;
                        const float g01 = s_gate[r0 * G_STRIDE + c_off + 1] * tw0;
                        const float g10 = s_gate[r1 * G_STRIDE + c_off + 0] * tw1;
                        const float g11 = s_gate[r1 * G_STRIDE + c_off + 1] * tw1;
                        *reinterpret_cast<uint32_t*>(s_out + r0 * O_STRIDE + c_off) = pack_bf16x2(
                            swiglu_clamp_f32(g00, acc[m][n][0] * tw0, swiglu_limit),
                            swiglu_clamp_f32(g01, acc[m][n][1] * tw0, swiglu_limit));
                        *reinterpret_cast<uint32_t*>(s_out + r1 * O_STRIDE + c_off) = pack_bf16x2(
                            swiglu_clamp_f32(g10, acc[m][n][2] * tw1, swiglu_limit),
                            swiglu_clamp_f32(g11, acc[m][n][3] * tw1, swiglu_limit));
                    }
                }
            }
        }
        __syncthreads();

        const int inter_size = size_n >> 1;
        const int n_base = n_tile * 64;
        const int rr = tid >> 3;
        const int cc = tid & 7;
        for (int rb = 0; rb < active_rows; rb += 32) {
            const int r = rb + rr;
            if (r < active_rows) {
                const int c_row = s_c_row[r];
                if (c_row >= 0) {
                    *reinterpret_cast<uint4*>(
                        C + static_cast<size_t>(c_row) * inter_size + n_base + (cc << 3)) =
                        *reinterpret_cast<const uint4*>(s_out + r * O_STRIDE + (cc << 3));
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Kernel 2 (Drop-In BM=64/32/16): Zero-64bit-Kloop, 4-Stage cp.async.cg
// ---------------------------------------------------------------------------
template <int BM, int BN, int STAGES, bool FUSE_SWIGLU, int MIN_BLOCKS>
__global__ __launch_bounds__((BN / 32) * 32, MIN_BLOCKS) void mxfp4_moe_standard_kernel(
    const __nv_bfloat16* __restrict__ A,
    const uint4* __restrict__ B_marlin,
    const uint8_t* __restrict__ S_marlin,
    __nv_bfloat16* __restrict__ C,
    const int32_t* __restrict__ sorted_token_ids,
    const int32_t* __restrict__ expert_ids,
    const int32_t* __restrict__ num_tokens_post_padded,
    const float* __restrict__ topk_weights,
    int size_m,
    int size_n,
    int size_k,
    int top_k,
    int mul_topk_weights,
    float swiglu_limit) {
    constexpr int BK = 64;
    constexpr int NUM_WARPS = BN / 32;
    constexpr int THREADS = NUM_WARPS * 32;
    constexpr int N64 = BN / 64;
    constexpr int HALF_N64 = N64 / 2;
    constexpr int M_TILES = BM / 16;
    constexpr int M_GROUP = 8;

    const int num_n_tiles = size_n / BN;
    const int n_pad = num_tokens_post_padded[0];
    const int valid_m_blocks = (n_pad + BM - 1) / BM;
    const int total_valid = valid_m_blocks * num_n_tiles;
    const int pid = blockIdx.x;
    if (pid >= total_valid) return;

    const int tiles_per_group = M_GROUP * num_n_tiles;
    const int group_id = pid / tiles_per_group;
    const int first_m = group_id * M_GROUP;
    const int group_m = min(M_GROUP, valid_m_blocks - first_m);
    const int in_group = pid - group_id * tiles_per_group;
    const int m_blk = first_m + (in_group % group_m);
    const int n_tile = in_group / group_m;

    const int expert_id = expert_ids[m_blk];
    if (expert_id < 0) return;

    constexpr int META_BYTES = ((BM * 12 + 127) / 128) * 128;
    constexpr int A_STAGE_BYTES = BM * BK * 2;
    constexpr int B_STAGE_BYTES = 4 * N64 * 32 * 16;
    constexpr int S_STAGE_BYTES = 2 * N64 * 64;

    extern __shared__ uint8_t smem_raw[];
    int32_t* s_a_row = reinterpret_cast<int32_t*>(smem_raw);
    int32_t* s_c_row = s_a_row + BM;
    float* s_tw = reinterpret_cast<float*>(s_c_row + BM);
    uint8_t* pipe_base = smem_raw + META_BYTES;
    uint16_t* s_A_base = reinterpret_cast<uint16_t*>(pipe_base);
    uint4* s_B_base = reinterpret_cast<uint4*>(pipe_base + STAGES * A_STAGE_BYTES);
    uint8_t* s_S_base = pipe_base + STAGES * (A_STAGE_BYTES + B_STAGE_BYTES);

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int num_valid_slots = size_m * top_k;

    if (tid < BM) {
        const int tok_slot = sorted_token_ids[m_blk * BM + tid];
        if (tok_slot >= 0 && tok_slot < num_valid_slots) {
            s_a_row[tid] = (top_k == 1) ? tok_slot : (tok_slot / top_k);
            s_c_row[tid] = tok_slot;
            s_tw[tid] = (mul_topk_weights && topk_weights != nullptr) ? topk_weights[tok_slot] : 1.0f;
        } else {
            s_a_row[tid] = -1;
            s_c_row[tid] = -1;
            s_tw[tid] = 0.0f;
        }
    }
    __syncthreads();

    const int num_k_tiles = size_k >> 6;
    const size_t w_row_stride_u4 = static_cast<size_t>(size_n >> 1);
    const size_t w_k64_stride_u4 = w_row_stride_u4 << 2;
    const uint4* B_exp =
        B_marlin + static_cast<size_t>(expert_id) * static_cast<size_t>(size_k >> 4) * w_row_stride_u4;
    const size_t s_row_stride_u8 = static_cast<size_t>(size_n);
    const size_t s_k64_stride_u8 = s_row_stride_u8 << 1;
    const uint8_t* S_exp =
        S_marlin + static_cast<size_t>(expert_id) * static_cast<size_t>(size_k >> 5) * s_row_stride_u8;

    const int inter_n64 = (size_n >> 7);
    auto get_nt64 = [&](int ns) -> int {
        if constexpr (!FUSE_SWIGLU) {
            return n_tile * N64 + ns;
        } else {
            const int is_up = (ns >= HALF_N64) ? 1 : 0;
            return n_tile * HALF_N64 + (ns - is_up * HALF_N64) + is_up * inter_n64;
        }
    };

    constexpr int ROWS_PER_ITER = THREADS / 8;
    constexpr int A_ITERS = (BM + ROWS_PER_ITER - 1) / ROWS_PER_ITER;
    const int a_r0 = tid >> 3;
    const int a_c8 = tid & 7;
    const int a_swiz = a_c8 ^ (a_r0 & 7);
    const __nv_bfloat16* a_ptrs[A_ITERS];
    int a_bytes[A_ITERS];
    uint32_t s_A_dst[A_ITERS];
    #pragma unroll
    for (int it = 0; it < A_ITERS; ++it) {
        const int r = it * ROWS_PER_ITER + a_r0;
        if (r < BM) {
            const int ar = s_a_row[r];
            a_ptrs[it] = (ar >= 0) ? (A + static_cast<size_t>(ar) * size_k + (a_c8 << 3)) : A;
            a_bytes[it] = (ar >= 0) ? 16 : 0;
            s_A_dst[it] = smem_u32(s_A_base + r * BK + (a_swiz << 3));
        }
    }

    constexpr int B_TILES_TOTAL = 4 * N64;
    constexpr int B_ITERS = (B_TILES_TOTAL + NUM_WARPS - 1) / NUM_WARPS;
    const uint4* b_ptrs[B_ITERS];
    uint32_t s_B_dst[B_ITERS];
    #pragma unroll
    for (int bi = 0; bi < B_ITERS; ++bi) {
        const int ti = bi * NUM_WARPS + warp_id;
        if (ti < B_TILES_TOTAL) {
            const int kt_sub = ti / N64;
            const int ns = ti - kt_sub * N64;
            b_ptrs[bi] = B_exp + static_cast<size_t>(kt_sub) * w_row_stride_u4 +
                         static_cast<size_t>(get_nt64(ns)) * 32 + lane;
            s_B_dst[bi] = smem_u32(s_B_base + (kt_sub * N64 + ns) * 32 + lane);
        }
    }

    constexpr int S_CHUNKS = 8 * N64;
    const uint8_t* s_ptr = nullptr;
    uint32_t s_S_dst = 0;
    if (tid < S_CHUNKS) {
        const int ks = tid / (N64 * 4);
        const int rem = tid - ks * (N64 * 4);
        const int ns = rem >> 2;
        const int c16 = rem & 3;
        s_ptr = S_exp + static_cast<size_t>(ks) * s_row_stride_u8 +
                static_cast<size_t>(get_nt64(ns)) * 64 + (c16 << 4);
        s_S_dst = smem_u32(s_S_base + (ks * N64 + ns) * 64 + (c16 << 4));
    }

    auto issue_next = [&](int stage) {
        const uint32_t ao = stage * A_STAGE_BYTES;
        #pragma unroll
        for (int it = 0; it < A_ITERS; ++it) {
            if (it * ROWS_PER_ITER + a_r0 < BM) {
                cp_async_cg_16(s_A_dst[it] + ao, a_ptrs[it], a_bytes[it]);
                a_ptrs[it] += BK;
            }
        }
        const uint32_t bo = stage * B_STAGE_BYTES;
        #pragma unroll
        for (int bi = 0; bi < B_ITERS; ++bi) {
            if (bi * NUM_WARPS + warp_id < B_TILES_TOTAL) {
                cp_async_cg_16_full(s_B_dst[bi] + bo, b_ptrs[bi]);
                b_ptrs[bi] += w_k64_stride_u4;
            }
        }
        if (tid < S_CHUNKS) {
            cp_async_cg_16_full(s_S_dst + stage * S_STAGE_BYTES, s_ptr);
            s_ptr += s_k64_stride_u8;
        }
    };

    #pragma unroll
    for (int st = 0; st < STAGES - 1; ++st) {
        if (st < num_k_tiles) issue_next(st);
        cp_async_commit();
    }

    float acc[M_TILES][4][4];
    #pragma unroll
    for (int m = 0; m < M_TILES; ++m)
        #pragma unroll
        for (int n = 0; n < 4; ++n)
            acc[m][n][0] = acc[m][n][1] = acc[m][n][2] = acc[m][n][3] = 0.0f;

    const int warp_ns = warp_id >> 1;
    const int warp_hj = warp_id & 1;
    const int col = lane >> 2;
    const int ld_r = lane & 15;
    const int ld_cs = lane >> 4;
    uint32_t ld_a_off[4][M_TILES];
    #pragma unroll
    for (int k_step = 0; k_step < 4; ++k_step) {
        const int swiz_c = ((k_step << 1) + ld_cs) ^ (ld_r & 7);
        #pragma unroll
        for (int m = 0; m < M_TILES; ++m) {
            ld_a_off[k_step][m] = smem_u32(s_A_base + ((m << 4) + ld_r) * BK + (swiz_c << 3));
        }
    }

    int cur_stage = 0;
    int wr_stage = STAGES - 1;
    for (int kt = 0; kt < num_k_tiles; ++kt) {
        cp_async_wait<STAGES - 2>();
        __syncthreads();
        if (kt + (STAGES - 1) < num_k_tiles) issue_next(wr_stage);
        cp_async_commit();

        const uint32_t ao = cur_stage * A_STAGE_BYTES;
        const uint4* s_B = s_B_base + cur_stage * (4 * N64 * 32);
        const uint8_t* s_S = s_S_base + cur_stage * S_STAGE_BYTES;

        #pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            const uint32_t* sc_ptr = reinterpret_cast<const uint32_t*>(
                s_S + (ks * N64 + warp_ns) * 64 + col * 8 + warp_hj * 4);
            const uint32_t sc_word = *sc_ptr;
            const bool has_hi = ((sc_word & 0x80808080u) != 0u);
            const uint2 qw0 = reinterpret_cast<const uint2*>(
                s_B + ((ks * 2 + 0) * N64 + warp_ns) * 32 + lane)[warp_hj];
            const uint2 qw1 = reinterpret_cast<const uint2*>(
                s_B + ((ks * 2 + 1) * N64 + warp_ns) * 32 + lane)[warp_hj];

            const float f_j0_b0 = e8m0_to_premul_scale(sc_word & 0xFFu);
            const float f_j1_b0 = e8m0_to_premul_scale((sc_word >> 8) & 0xFFu);
            const float f_j0_b1 = e8m0_to_premul_scale((sc_word >> 16) & 0xFFu);
            const float f_j1_b1 = e8m0_to_premul_scale((sc_word >> 24) & 0xFFu);

            uint2 qws[2] = {qw0, qw1};
            #pragma unroll
            for (int sub = 0; sub < 2; ++sub) {
                const int k_step = (ks << 1) + sub;
                uint32_t a_frag[M_TILES][4];
                #pragma unroll
                for (int m = 0; m < M_TILES; ++m) {
                    ldmatrix_x4(
                        a_frag[m][0], a_frag[m][1], a_frag[m][2], a_frag[m][3],
                        ld_a_off[k_step][m] + ao);
                }
                uint32_t b0_0, b1_0, b0_1, b1_1;
                unpack_marlin_fp4_u32_f32(qws[sub].x, f_j0_b0, f_j0_b1, b0_0, b1_0, b0_1, b1_1);
                if (__builtin_expect(has_hi, 0)) {
                    const uint32_t sw = *sc_ptr;
                    const uint32_t e0 = sw & 0xFFu;
                    const uint32_t e1 = (sw >> 16) & 0xFFu;
                    if (e0 > 128u) { b0_0 = mul_bf16x2_pow2_hi(b0_0, e0); b1_0 = mul_bf16x2_pow2_hi(b1_0, e0); }
                    if (e1 > 128u) { b0_1 = mul_bf16x2_pow2_hi(b0_1, e1); b1_1 = mul_bf16x2_pow2_hi(b1_1, e1); }
                }
                #pragma unroll
                for (int m = 0; m < M_TILES; ++m) {
                    mma_m16n8k16_bf16(
                        acc[m][0][0], acc[m][0][1], acc[m][0][2], acc[m][0][3],
                        a_frag[m][0], a_frag[m][1], a_frag[m][2], a_frag[m][3], b0_0, b1_0);
                    mma_m16n8k16_bf16(
                        acc[m][1][0], acc[m][1][1], acc[m][1][2], acc[m][1][3],
                        a_frag[m][0], a_frag[m][1], a_frag[m][2], a_frag[m][3], b0_1, b1_1);
                }
                unpack_marlin_fp4_u32_f32(qws[sub].y, f_j1_b0, f_j1_b1, b0_0, b1_0, b0_1, b1_1);
                if (__builtin_expect(has_hi, 0)) {
                    const uint32_t sw = *sc_ptr;
                    const uint32_t e0 = (sw >> 8) & 0xFFu;
                    const uint32_t e1 = (sw >> 24) & 0xFFu;
                    if (e0 > 128u) { b0_0 = mul_bf16x2_pow2_hi(b0_0, e0); b1_0 = mul_bf16x2_pow2_hi(b1_0, e0); }
                    if (e1 > 128u) { b0_1 = mul_bf16x2_pow2_hi(b0_1, e1); b1_1 = mul_bf16x2_pow2_hi(b1_1, e1); }
                }
                #pragma unroll
                for (int m = 0; m < M_TILES; ++m) {
                    mma_m16n8k16_bf16(
                        acc[m][2][0], acc[m][2][1], acc[m][2][2], acc[m][2][3],
                        a_frag[m][0], a_frag[m][1], a_frag[m][2], a_frag[m][3], b0_0, b1_0);
                    mma_m16n8k16_bf16(
                        acc[m][3][0], acc[m][3][1], acc[m][3][2], acc[m][3][3],
                        a_frag[m][0], a_frag[m][1], a_frag[m][2], a_frag[m][3], b0_1, b1_1);
                }
            }
        }
        cur_stage = (cur_stage + 1) & (STAGES - 1);
        wr_stage  = (wr_stage  + 1) & (STAGES - 1);
    }

    cp_async_wait<0>();
    __syncthreads();

    const int gid = lane >> 2;
    const int tid_in_g = lane & 3;
    if constexpr (!FUSE_SWIGLU) {
        constexpr int C_STRIDE = BN + 8;
        uint16_t* s_C = reinterpret_cast<uint16_t*>(pipe_base);
        const int warp_n_off = warp_id * 32;
        #pragma unroll
        for (int m = 0; m < M_TILES; ++m) {
            const int r0 = (m << 4) + gid;
            const int r1 = r0 + 8;
            const float tw0 = mul_topk_weights ? s_tw[r0] : 1.0f;
            const float tw1 = mul_topk_weights ? s_tw[r1] : 1.0f;
            #pragma unroll
            for (int n = 0; n < 4; ++n) {
                const int c_off = warp_n_off + (n << 3) + (tid_in_g << 1);
                *reinterpret_cast<uint32_t*>(s_C + r0 * C_STRIDE + c_off) =
                    pack_bf16x2(acc[m][n][0] * tw0, acc[m][n][1] * tw0);
                *reinterpret_cast<uint32_t*>(s_C + r1 * C_STRIDE + c_off) =
                    pack_bf16x2(acc[m][n][2] * tw1, acc[m][n][3] * tw1);
            }
        }
        __syncthreads();

        constexpr int C_CHUNKS_PER_ROW = BN / 8;
        constexpr int C_ROWS_PER_ITER = THREADS / C_CHUNKS_PER_ROW;
        const int n_base = n_tile * BN;
        const int rr = tid / C_CHUNKS_PER_ROW;
        const int cc = tid - rr * C_CHUNKS_PER_ROW;
        #pragma unroll
        for (int rb = 0; rb < BM; rb += C_ROWS_PER_ITER) {
            const int r = rb + rr;
            if (r < BM) {
                const int c_row = s_c_row[r];
                if (c_row >= 0) {
                    *reinterpret_cast<uint4*>(
                        C + static_cast<size_t>(c_row) * size_n + n_base + (cc << 3)) =
                        *reinterpret_cast<const uint4*>(s_C + r * C_STRIDE + (cc << 3));
                }
            }
        }
    } else {
        constexpr int BN_OUT = BN / 2;
        constexpr int HALF_WARPS = NUM_WARPS / 2;
        constexpr int G_STRIDE = BN_OUT + 2;
        constexpr int O_STRIDE = BN_OUT + 8;
        constexpr int GATE_BYTES = ((BM * G_STRIDE * 4 + 127) / 128) * 128;
        float* s_gate = reinterpret_cast<float*>(pipe_base);
        uint16_t* s_out = reinterpret_cast<uint16_t*>(pipe_base + GATE_BYTES);
        const int half_n_off = (warp_id & (HALF_WARPS - 1)) * 32;

        if (warp_id < HALF_WARPS) {
            #pragma unroll
            for (int m = 0; m < M_TILES; ++m) {
                const int r0 = (m << 4) + gid;
                const int r1 = r0 + 8;
                #pragma unroll
                for (int n = 0; n < 4; ++n) {
                    const int c_off = half_n_off + (n << 3) + (tid_in_g << 1);
                    s_gate[r0 * G_STRIDE + c_off + 0] = acc[m][n][0];
                    s_gate[r0 * G_STRIDE + c_off + 1] = acc[m][n][1];
                    s_gate[r1 * G_STRIDE + c_off + 0] = acc[m][n][2];
                    s_gate[r1 * G_STRIDE + c_off + 1] = acc[m][n][3];
                }
            }
        }
        __syncthreads();

        if (warp_id >= HALF_WARPS) {
            #pragma unroll
            for (int m = 0; m < M_TILES; ++m) {
                const int r0 = (m << 4) + gid;
                const int r1 = r0 + 8;
                const float tw0 = mul_topk_weights ? s_tw[r0] : 1.0f;
                const float tw1 = mul_topk_weights ? s_tw[r1] : 1.0f;
                #pragma unroll
                for (int n = 0; n < 4; ++n) {
                    const int c_off = half_n_off + (n << 3) + (tid_in_g << 1);
                    const float g00 = s_gate[r0 * G_STRIDE + c_off + 0] * tw0;
                    const float g01 = s_gate[r0 * G_STRIDE + c_off + 1] * tw0;
                    const float g10 = s_gate[r1 * G_STRIDE + c_off + 0] * tw1;
                    const float g11 = s_gate[r1 * G_STRIDE + c_off + 1] * tw1;
                    *reinterpret_cast<uint32_t*>(s_out + r0 * O_STRIDE + c_off) = pack_bf16x2(
                        swiglu_clamp_f32(g00, acc[m][n][0] * tw0, swiglu_limit),
                        swiglu_clamp_f32(g01, acc[m][n][1] * tw0, swiglu_limit));
                    *reinterpret_cast<uint32_t*>(s_out + r1 * O_STRIDE + c_off) = pack_bf16x2(
                        swiglu_clamp_f32(g10, acc[m][n][2] * tw1, swiglu_limit),
                        swiglu_clamp_f32(g11, acc[m][n][3] * tw1, swiglu_limit));
                }
            }
        }
        __syncthreads();

        constexpr int O_CHUNKS_PER_ROW = BN_OUT / 8;
        constexpr int O_ROWS_PER_ITER = THREADS / O_CHUNKS_PER_ROW;
        const int inter_size = size_n >> 1;
        const int n_base = n_tile * BN_OUT;
        const int rr = tid / O_CHUNKS_PER_ROW;
        const int cc = tid - rr * O_CHUNKS_PER_ROW;
        #pragma unroll
        for (int rb = 0; rb < BM; rb += O_ROWS_PER_ITER) {
            const int r = rb + rr;
            if (r < BM) {
                const int c_row = s_c_row[r];
                if (c_row >= 0) {
                    *reinterpret_cast<uint4*>(
                        C + static_cast<size_t>(c_row) * inter_size + n_base + (cc << 3)) =
                        *reinterpret_cast<const uint4*>(s_out + r * O_STRIDE + (cc << 3));
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Kernel 3 (Decode Split-K): BM=16, BN=128, 4 Warps, 4 Stages + Self-Zeroing Finalize
// ---------------------------------------------------------------------------
template <int SPLIT_K>
__global__ __launch_bounds__(128, 4) void mxfp4_moe_decode_splitk_kernel(
    const __nv_bfloat16* __restrict__ A,
    const uint4* __restrict__ B_marlin,
    const uint8_t* __restrict__ S_marlin,
    float* __restrict__ C_fp32,
    const int32_t* __restrict__ sorted_token_ids,
    const int32_t* __restrict__ expert_ids,
    const int32_t* __restrict__ num_tokens_post_padded,
    int size_m,
    int size_n,
    int size_k,
    int top_k) {
    constexpr int BM = 16;
    constexpr int BN = 128;
    constexpr int BK = 64;
    constexpr int STAGES = 4;

    const int num_n_tiles = size_n >> 7;
    const int n_pad = num_tokens_post_padded[0];
    const int valid_m_blocks = (n_pad + BM - 1) / BM;
    const int total_tiles = valid_m_blocks * num_n_tiles;
    const int pid = blockIdx.x;
    const int tile_id = pid / SPLIT_K;
    const int k_slice = pid - tile_id * SPLIT_K;
    if (tile_id >= total_tiles) return;

    const int m_blk = tile_id % valid_m_blocks;
    const int n_tile = tile_id / valid_m_blocks;
    const int expert_id = expert_ids[m_blk];
    if (expert_id < 0) return;

    const int total_k_tiles = size_k >> 6;
    const int kt_per_slice = (total_k_tiles + SPLIT_K - 1) / SPLIT_K;
    const int kt_start = k_slice * kt_per_slice;
    const int kt_end = min(total_k_tiles, kt_start + kt_per_slice);
    const int my_k_tiles = kt_end - kt_start;
    if (my_k_tiles <= 0) return;

    constexpr int META_BYTES = 256;
    constexpr int A_STAGE_BYTES = BM * BK * 2;
    constexpr int B_STAGE_BYTES = 4 * 2 * 32 * 16;
    constexpr int S_STAGE_BYTES = 2 * 2 * 64;

    extern __shared__ uint8_t smem_raw[];
    int32_t* s_a_row = reinterpret_cast<int32_t*>(smem_raw);
    int32_t* s_c_row = s_a_row + BM;
    uint8_t* pipe_base = smem_raw + META_BYTES;
    uint16_t* s_A_base = reinterpret_cast<uint16_t*>(pipe_base);
    uint4* s_B_base = reinterpret_cast<uint4*>(pipe_base + STAGES * A_STAGE_BYTES);
    uint8_t* s_S_base = pipe_base + STAGES * (A_STAGE_BYTES + B_STAGE_BYTES);

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int num_valid_slots = size_m * top_k;

    if (tid < BM) {
        const int tok_slot = sorted_token_ids[m_blk * BM + tid];
        if (tok_slot >= 0 && tok_slot < num_valid_slots) {
            s_a_row[tid] = (top_k == 1) ? tok_slot : (tok_slot / top_k);
            s_c_row[tid] = tok_slot;
        } else {
            s_a_row[tid] = -1;
            s_c_row[tid] = -1;
        }
    }
    __syncthreads();

    const size_t w_row_stride_u4 = static_cast<size_t>(size_n >> 1);
    const size_t w_k64_stride_u4 = w_row_stride_u4 << 2;
    const uint4* B_exp =
        B_marlin + static_cast<size_t>(expert_id) * static_cast<size_t>(size_k >> 4) * w_row_stride_u4;
    const size_t s_row_stride_u8 = static_cast<size_t>(size_n);
    const size_t s_k64_stride_u8 = s_row_stride_u8 << 1;
    const uint8_t* S_exp =
        S_marlin + static_cast<size_t>(expert_id) * static_cast<size_t>(size_k >> 5) * s_row_stride_u8;

    const int nt64_0 = n_tile << 1;
    const int nt64_1 = nt64_0 + 1;

    const int a_r = tid >> 3;
    const int a_c8 = tid & 7;
    const int a_swiz = a_c8 ^ (a_r & 7);
    const int ar = s_a_row[a_r];
    const __nv_bfloat16* a_ptr =
        (ar >= 0) ? (A + static_cast<size_t>(ar) * size_k + (kt_start << 6) + (a_c8 << 3)) : A;
    const int a_bytes = (ar >= 0) ? 16 : 0;
    const uint32_t s_A_dst = smem_u32(s_A_base + a_r * BK + (a_swiz << 3));

    const int b_kt_sub = warp_id;
    const uint4* b_ptr0 =
        B_exp + static_cast<size_t>((kt_start << 2) + b_kt_sub) * w_row_stride_u4 +
        static_cast<size_t>(nt64_0) * 32 + lane;
    const uint4* b_ptr1 =
        B_exp + static_cast<size_t>((kt_start << 2) + b_kt_sub) * w_row_stride_u4 +
        static_cast<size_t>(nt64_1) * 32 + lane;
    const uint32_t s_B_dst0 = smem_u32(s_B_base + (b_kt_sub * 2 + 0) * 32 + lane);
    const uint32_t s_B_dst1 = smem_u32(s_B_base + (b_kt_sub * 2 + 1) * 32 + lane);

    const uint8_t* s_ptr = nullptr;
    uint32_t s_S_dst = 0;
    if (tid < 16) {
        const int ks = tid >> 3;
        const int ns = (tid >> 2) & 1;
        const int c16 = tid & 3;
        s_ptr = S_exp + static_cast<size_t>((kt_start << 1) + ks) * s_row_stride_u8 +
                static_cast<size_t>(ns ? nt64_1 : nt64_0) * 64 + (c16 << 4);
        s_S_dst = smem_u32(s_S_base + (ks * 2 + ns) * 64 + (c16 << 4));
    }

    auto issue_next = [&](int stage) {
        cp_async_cg_16(s_A_dst + stage * A_STAGE_BYTES, a_ptr, a_bytes);
        a_ptr += BK;
        const uint32_t bo = stage * B_STAGE_BYTES;
        cp_async_cg_16_full(s_B_dst0 + bo, b_ptr0);
        b_ptr0 += w_k64_stride_u4;
        cp_async_cg_16_full(s_B_dst1 + bo, b_ptr1);
        b_ptr1 += w_k64_stride_u4;
        if (tid < 16) {
            cp_async_cg_16_full(s_S_dst + stage * S_STAGE_BYTES, s_ptr);
            s_ptr += s_k64_stride_u8;
        }
    };

    #pragma unroll
    for (int st = 0; st < STAGES - 1; ++st) {
        if (st < my_k_tiles) issue_next(st);
        cp_async_commit();
    }

    float acc[4][4];
    #pragma unroll
    for (int n = 0; n < 4; ++n) acc[n][0] = acc[n][1] = acc[n][2] = acc[n][3] = 0.0f;

    const int warp_ns = warp_id >> 1;
    const int warp_hj = warp_id & 1;
    const int col = lane >> 2;
    const int ld_r = lane & 15;
    const int ld_cs = lane >> 4;
    uint32_t ld_a_off[4];
    #pragma unroll
    for (int k_step = 0; k_step < 4; ++k_step) {
        const int swiz_c = ((k_step << 1) + ld_cs) ^ (ld_r & 7);
        ld_a_off[k_step] = smem_u32(s_A_base + ld_r * BK + (swiz_c << 3));
    }

    int cur_stage = 0;
    int wr_stage = STAGES - 1;
    for (int kt = 0; kt < my_k_tiles; ++kt) {
        cp_async_wait<STAGES - 2>();
        __syncthreads();
        if (kt + (STAGES - 1) < my_k_tiles) issue_next(wr_stage);
        cp_async_commit();

        const uint32_t ao = cur_stage * A_STAGE_BYTES;
        const uint4* s_B = s_B_base + cur_stage * (4 * 2 * 32);
        const uint8_t* s_S = s_S_base + cur_stage * S_STAGE_BYTES;

        #pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            const uint32_t* sc_ptr = reinterpret_cast<const uint32_t*>(
                s_S + (ks * 2 + warp_ns) * 64 + col * 8 + warp_hj * 4);
            const uint32_t sc_word = *sc_ptr;
            const bool has_hi = ((sc_word & 0x80808080u) != 0u);
            const uint2 qw0 = reinterpret_cast<const uint2*>(
                s_B + ((ks * 2 + 0) * 2 + warp_ns) * 32 + lane)[warp_hj];
            const uint2 qw1 = reinterpret_cast<const uint2*>(
                s_B + ((ks * 2 + 1) * 2 + warp_ns) * 32 + lane)[warp_hj];
            const float f_j0_b0 = e8m0_to_premul_scale(sc_word & 0xFFu);
            const float f_j1_b0 = e8m0_to_premul_scale((sc_word >> 8) & 0xFFu);
            const float f_j0_b1 = e8m0_to_premul_scale((sc_word >> 16) & 0xFFu);
            const float f_j1_b1 = e8m0_to_premul_scale((sc_word >> 24) & 0xFFu);

            uint2 qws[2] = {qw0, qw1};
            #pragma unroll
            for (int sub = 0; sub < 2; ++sub) {
                uint32_t a0, a1, a2, a3;
                ldmatrix_x4(a0, a1, a2, a3, ld_a_off[(ks << 1) + sub] + ao);
                uint32_t b0_0, b1_0, b0_1, b1_1;
                unpack_marlin_fp4_u32_f32(qws[sub].x, f_j0_b0, f_j0_b1, b0_0, b1_0, b0_1, b1_1);
                if (__builtin_expect(has_hi, 0)) {
                    const uint32_t sw = *sc_ptr;
                    const uint32_t e0 = sw & 0xFFu;
                    const uint32_t e1 = (sw >> 16) & 0xFFu;
                    if (e0 > 128u) { b0_0 = mul_bf16x2_pow2_hi(b0_0, e0); b1_0 = mul_bf16x2_pow2_hi(b1_0, e0); }
                    if (e1 > 128u) { b0_1 = mul_bf16x2_pow2_hi(b0_1, e1); b1_1 = mul_bf16x2_pow2_hi(b1_1, e1); }
                }
                mma_m16n8k16_bf16(acc[0][0], acc[0][1], acc[0][2], acc[0][3], a0, a1, a2, a3, b0_0, b1_0);
                mma_m16n8k16_bf16(acc[1][0], acc[1][1], acc[1][2], acc[1][3], a0, a1, a2, a3, b0_1, b1_1);
                unpack_marlin_fp4_u32_f32(qws[sub].y, f_j1_b0, f_j1_b1, b0_0, b1_0, b0_1, b1_1);
                if (__builtin_expect(has_hi, 0)) {
                    const uint32_t sw = *sc_ptr;
                    const uint32_t e0 = (sw >> 8) & 0xFFu;
                    const uint32_t e1 = (sw >> 24) & 0xFFu;
                    if (e0 > 128u) { b0_0 = mul_bf16x2_pow2_hi(b0_0, e0); b1_0 = mul_bf16x2_pow2_hi(b1_0, e0); }
                    if (e1 > 128u) { b0_1 = mul_bf16x2_pow2_hi(b0_1, e1); b1_1 = mul_bf16x2_pow2_hi(b1_1, e1); }
                }
                mma_m16n8k16_bf16(acc[2][0], acc[2][1], acc[2][2], acc[2][3], a0, a1, a2, a3, b0_0, b1_0);
                mma_m16n8k16_bf16(acc[3][0], acc[3][1], acc[3][2], acc[3][3], a0, a1, a2, a3, b0_1, b1_1);
            }
        }
        cur_stage = (cur_stage + 1) & 3;
        wr_stage  = (wr_stage  + 1) & 3;
    }

    const int gid = lane >> 2;
    const int tid_in_g = lane & 3;
    const int n_base = n_tile * BN + warp_id * 32;
    const int c_row0 = s_c_row[gid];
    const int c_row1 = s_c_row[gid + 8];
    if (c_row0 >= 0) {
        float* dst = C_fp32 + static_cast<size_t>(c_row0) * size_n + n_base + (tid_in_g << 1);
        #pragma unroll
        for (int n = 0; n < 4; ++n) {
            atomicAdd(dst + (n << 3) + 0, acc[n][0]);
            atomicAdd(dst + (n << 3) + 1, acc[n][1]);
        }
    }
    if (c_row1 >= 0) {
        float* dst = C_fp32 + static_cast<size_t>(c_row1) * size_n + n_base + (tid_in_g << 1);
        #pragma unroll
        for (int n = 0; n < 4; ++n) {
            atomicAdd(dst + (n << 3) + 0, acc[n][2]);
            atomicAdd(dst + (n << 3) + 1, acc[n][3]);
        }
    }
}

template <bool FUSE_SWIGLU>
__global__ void mxfp4_moe_splitk_finalize_kernel(
    float* __restrict__ C_fp32,
    __nv_bfloat16* __restrict__ C_bf16,
    const int32_t* __restrict__ sorted_token_ids,
    const int32_t* __restrict__ num_tokens_post_padded,
    const float* __restrict__ topk_weights,
    int num_valid_slots,
    int size_n,
    int mul_topk_weights,
    float swiglu_limit) {
    const int idx = blockIdx.x;
    if (idx >= num_tokens_post_padded[0]) return;
    const int c_row = sorted_token_ids[idx];
    if (c_row < 0 || c_row >= num_valid_slots) return;

    const float tw = (mul_topk_weights && topk_weights != nullptr) ? topk_weights[c_row] : 1.0f;
    float* src = C_fp32 + static_cast<size_t>(c_row) * size_n;
    const float4 z4 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);

    if constexpr (!FUSE_SWIGLU) {
        for (int col = threadIdx.x * 4; col < size_n; col += blockDim.x * 4) {
            float4 v = *reinterpret_cast<const float4*>(src + col);
            *reinterpret_cast<float4*>(src + col) = z4;
            uint32_t p0 = pack_bf16x2(v.x * tw, v.y * tw);
            uint32_t p1 = pack_bf16x2(v.z * tw, v.w * tw);
            *reinterpret_cast<uint2*>(C_bf16 + static_cast<size_t>(c_row) * size_n + col) = make_uint2(p0, p1);
        }
    } else {
        const int inter = size_n >> 1;
        for (int col = threadIdx.x * 4; col < inter; col += blockDim.x * 4) {
            float4 g = *reinterpret_cast<const float4*>(src + col);
            float4 u = *reinterpret_cast<const float4*>(src + inter + col);
            *reinterpret_cast<float4*>(src + col) = z4;
            *reinterpret_cast<float4*>(src + inter + col) = z4;
            uint32_t p0 = pack_bf16x2(
                swiglu_clamp_f32(g.x * tw, u.x * tw, swiglu_limit),
                swiglu_clamp_f32(g.y * tw, u.y * tw, swiglu_limit));
            uint32_t p1 = pack_bf16x2(
                swiglu_clamp_f32(g.z * tw, u.z * tw, swiglu_limit),
                swiglu_clamp_f32(g.w * tw, u.w * tw, swiglu_limit));
            *reinterpret_cast<uint2*>(C_bf16 + static_cast<size_t>(c_row) * inter + col) = make_uint2(p0, p1);
        }
    }
}

// ---------------------------------------------------------------------------
// Per-Device Dynamic SMEM Configuration & Dispatch Helpers
// ---------------------------------------------------------------------------
template <typename KernelT>
static int ensure_dynamic_smem(KernelT kernel, int smem_bytes, bool (&configured)[16]) {
    if (smem_bytes <= 48 * 1024) return 0;
    int dev = 0;
    cudaGetDevice(&dev);
    if (dev >= 0 && dev < 16 && !configured[dev]) {
        cudaError_t err = cudaFuncSetAttribute(
            kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, smem_bytes);
        if (err != cudaSuccess) return static_cast<int>(err);
        configured[dev] = true;
    }
    return 0;
}

template <bool FUSE_SWIGLU>
static int launch_adaptive16_bm128(
    const void* a, const void* b_q_weight, const void* b_scales, void* c,
    const int32_t* sorted_token_ids, const int32_t* expert_ids,
    const int32_t* num_tokens_post_padded, const float* topk_weights,
    int size_m, int size_n, int size_k, int max_m_blocks,
    int top_k, int mul_topk_weights, float swiglu_limit, cudaStream_t stream) {
    static bool configured[16] = {false};
    constexpr int smem_bytes = 1664 + 3 * (16384 + 4096 + 256);  // 63872 B (2 CTAs/SM on SM80)
    int rc = ensure_dynamic_smem(
        mxfp4_moe_adaptive16_bm128_kernel<FUSE_SWIGLU>, smem_bytes, configured);
    if (rc != 0) return rc;
    const int grid = max_m_blocks * (size_n >> 7);
    if (grid <= 0) return 0;
    mxfp4_moe_adaptive16_bm128_kernel<FUSE_SWIGLU><<<grid, 256, smem_bytes, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(a),
        reinterpret_cast<const uint4*>(b_q_weight),
        reinterpret_cast<const uint8_t*>(b_scales),
        reinterpret_cast<__nv_bfloat16*>(c),
        sorted_token_ids, expert_ids, num_tokens_post_padded, topk_weights,
        size_m, size_n, size_k, top_k, mul_topk_weights, swiglu_limit);
    return static_cast<int>(cudaGetLastError());
}

template <int BM, int BN, int STAGES, bool FUSE_SWIGLU, int MIN_BLOCKS>
static int launch_standard(
    const void* a, const void* b_q_weight, const void* b_scales, void* c,
    const int32_t* sorted_token_ids, const int32_t* expert_ids,
    const int32_t* num_tokens_post_padded, const float* topk_weights,
    int size_m, int size_n, int size_k, int max_m_blocks,
    int top_k, int mul_topk_weights, float swiglu_limit, cudaStream_t stream) {
    static bool configured[16] = {false};
    constexpr int META = ((BM * 12 + 127) / 128) * 128;
    constexpr int PIPE = STAGES * (BM * 64 * 2 + 4 * (BN / 64) * 32 * 16 + 2 * (BN / 64) * 64);
    constexpr int BN_OUT = BN / 2;
    constexpr int EPI_G = ((BM * (BN_OUT + 2) * 4 + 127) / 128) * 128 + BM * (BN_OUT + 8) * 2;
    constexpr int EPI_S = BM * (BN + 8) * 2;
    constexpr int EPI = FUSE_SWIGLU ? EPI_G : EPI_S;
    constexpr int smem_bytes = META + (PIPE > EPI ? PIPE : EPI);
    int rc = ensure_dynamic_smem(
        mxfp4_moe_standard_kernel<BM, BN, STAGES, FUSE_SWIGLU, MIN_BLOCKS>, smem_bytes, configured);
    if (rc != 0) return rc;
    const int grid = max_m_blocks * (size_n / BN);
    if (grid <= 0) return 0;
    mxfp4_moe_standard_kernel<BM, BN, STAGES, FUSE_SWIGLU, MIN_BLOCKS>
        <<<grid, (BN / 32) * 32, smem_bytes, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(a),
            reinterpret_cast<const uint4*>(b_q_weight),
            reinterpret_cast<const uint8_t*>(b_scales),
            reinterpret_cast<__nv_bfloat16*>(c),
            sorted_token_ids, expert_ids, num_tokens_post_padded, topk_weights,
            size_m, size_n, size_k, top_k, mul_topk_weights, swiglu_limit);
    return static_cast<int>(cudaGetLastError());
}

}  // namespace

extern "C" {

// Drop-in SM80 MXFP4 MoE GEMM matching ops.moe_wna16_marlin_gemm layout:
//   A              : [size_m, size_k] bfloat16
//   b_q_weight     : [E, size_k / 16, size_n * 2] int32 (Marlin 4-bit FP4 layout)
//   b_scales       : [E, size_k / 32, size_n] uint8 (float8_e8m0fnu, Marlin permuted)
//   C              : [size_m * top_k, size_n] bfloat16
//   moe_block_size : 16, 32, 64, or 128 (128 recommended for prefill via Adaptive-16)
int sm80_mxfp4_moe_gemm(
    const void* a,
    const void* b_q_weight,
    const void* b_scales,
    void* c,
    const int32_t* sorted_token_ids,
    const int32_t* expert_ids,
    const int32_t* num_tokens_post_padded,
    const float* topk_weights,
    int size_m,
    int size_n,
    int size_k,
    int max_m_blocks,
    int moe_block_size,
    int top_k,
    int mul_topk_weights,
    cudaStream_t stream) {
    if (size_m <= 0 || size_n <= 0 || size_k <= 0 || max_m_blocks <= 0 || top_k <= 0) return -1;
    if ((size_n & 127) != 0 || (size_k & 63) != 0) return -2;

    if (moe_block_size == 128) {
        return launch_adaptive16_bm128<false>(
            a, b_q_weight, b_scales, c, sorted_token_ids, expert_ids,
            num_tokens_post_padded, topk_weights, size_m, size_n, size_k,
            max_m_blocks, top_k, mul_topk_weights, 0.0f, stream);
    }
    if (moe_block_size == 64) {
        if ((size_n & 255) == 0) {
            return launch_standard<64, 256, 4, false, 2>(
                a, b_q_weight, b_scales, c, sorted_token_ids, expert_ids,
                num_tokens_post_padded, topk_weights, size_m, size_n, size_k,
                max_m_blocks, top_k, mul_topk_weights, 0.0f, stream);
        }
        return launch_standard<64, 128, 4, false, 3>(
            a, b_q_weight, b_scales, c, sorted_token_ids, expert_ids,
            num_tokens_post_padded, topk_weights, size_m, size_n, size_k,
            max_m_blocks, top_k, mul_topk_weights, 0.0f, stream);
    }
    if (moe_block_size == 32) {
        if ((size_n & 255) == 0) {
            return launch_standard<32, 256, 4, false, 2>(
                a, b_q_weight, b_scales, c, sorted_token_ids, expert_ids,
                num_tokens_post_padded, topk_weights, size_m, size_n, size_k,
                max_m_blocks, top_k, mul_topk_weights, 0.0f, stream);
        }
        return launch_standard<32, 128, 4, false, 4>(
            a, b_q_weight, b_scales, c, sorted_token_ids, expert_ids,
            num_tokens_post_padded, topk_weights, size_m, size_n, size_k,
            max_m_blocks, top_k, mul_topk_weights, 0.0f, stream);
    }
    if (moe_block_size == 16) {
        return launch_standard<16, 128, 4, false, 4>(
            a, b_q_weight, b_scales, c, sorted_token_ids, expert_ids,
            num_tokens_post_padded, topk_weights, size_m, size_n, size_k,
            max_m_blocks, top_k, mul_topk_weights, 0.0f, stream);
    }
    return -3;
}

// Fused SM80 MXFP4 MoE w13 GEMM + SwiGLU (+ optional clamp):
//   A              : [size_m, size_k] bfloat16
//   b_q_weight     : [E, size_k / 16, (2 * I) * 2] int32 (first I cols = gate, second I cols = up)
//   b_scales       : [E, size_k / 32, 2 * I] uint8 (float8_e8m0fnu, Marlin permuted)
//   out_inter2     : [size_m * top_k, I] bfloat16
//   size_n         : 2 * I (must be multiple of 128, i.e., I multiple of 64)
//   moe_block_size : 16, 32, 64, or 128 (128 recommended for prefill via Adaptive-16)
//   swiglu_limit   : <= 0 disables clamp; > 0 clamps gate <= limit and up in [-limit, limit]
int sm80_mxfp4_moe_w13_swiglu(
    const void* a,
    const void* b_q_weight,
    const void* b_scales,
    void* out_inter2,
    const int32_t* sorted_token_ids,
    const int32_t* expert_ids,
    const int32_t* num_tokens_post_padded,
    const float* topk_weights,
    int size_m,
    int size_n,
    int size_k,
    int max_m_blocks,
    int moe_block_size,
    int top_k,
    int mul_topk_weights,
    float swiglu_limit,
    cudaStream_t stream) {
    if (size_m <= 0 || size_n <= 0 || size_k <= 0 || max_m_blocks <= 0 || top_k <= 0) return -1;
    if ((size_n & 127) != 0 || (size_k & 63) != 0) return -2;

    if (moe_block_size == 128) {
        return launch_adaptive16_bm128<true>(
            a, b_q_weight, b_scales, out_inter2, sorted_token_ids, expert_ids,
            num_tokens_post_padded, topk_weights, size_m, size_n, size_k,
            max_m_blocks, top_k, mul_topk_weights, swiglu_limit, stream);
    }
    if (moe_block_size == 64) {
        if ((size_n & 255) == 0) {
            return launch_standard<64, 256, 4, true, 2>(
                a, b_q_weight, b_scales, out_inter2, sorted_token_ids, expert_ids,
                num_tokens_post_padded, topk_weights, size_m, size_n, size_k,
                max_m_blocks, top_k, mul_topk_weights, swiglu_limit, stream);
        }
        return launch_standard<64, 128, 4, true, 3>(
            a, b_q_weight, b_scales, out_inter2, sorted_token_ids, expert_ids,
            num_tokens_post_padded, topk_weights, size_m, size_n, size_k,
            max_m_blocks, top_k, mul_topk_weights, swiglu_limit, stream);
    }
    if (moe_block_size == 32) {
        if ((size_n & 255) == 0) {
            return launch_standard<32, 256, 4, true, 2>(
                a, b_q_weight, b_scales, out_inter2, sorted_token_ids, expert_ids,
                num_tokens_post_padded, topk_weights, size_m, size_n, size_k,
                max_m_blocks, top_k, mul_topk_weights, swiglu_limit, stream);
        }
        return launch_standard<32, 128, 4, true, 4>(
            a, b_q_weight, b_scales, out_inter2, sorted_token_ids, expert_ids,
            num_tokens_post_padded, topk_weights, size_m, size_n, size_k,
            max_m_blocks, top_k, mul_topk_weights, swiglu_limit, stream);
    }
    if (moe_block_size == 16) {
        return launch_standard<16, 128, 4, true, 4>(
            a, b_q_weight, b_scales, out_inter2, sorted_token_ids, expert_ids,
            num_tokens_post_padded, topk_weights, size_m, size_n, size_k,
            max_m_blocks, top_k, mul_topk_weights, swiglu_limit, stream);
    }
    return -3;
}

// Grid Split-K Decode Entrypoint (BM=16, BN=128, 4 Warps, Self-Zeroing FP32 Scratch):
//   fp32_scratch : zero-initialized [size_m * top_k, size_n] float32 buffer; automatically
//                  re-zeroed in-place by finalize kernel so zero cudaMemsetAsync is needed
//                  across calls (100% CUDA-Graph safe).
//   split_k      : 2, 4, or 8 (recommended: 4 for w13 K=5120, 2 for w2 K=1536)
//   fuse_swiglu  : 0 -> standalone GEMM output [size_m*top_k, size_n]
//                  1 -> fused w13 + SwiGLU(+clamp) output [size_m*top_k, size_n/2]
int sm80_mxfp4_moe_decode_splitk(
    const void* a,
    const void* b_q_weight,
    const void* b_scales,
    void* fp32_scratch,
    void* c_out,
    const int32_t* sorted_token_ids,
    const int32_t* expert_ids,
    const int32_t* num_tokens_post_padded,
    const float* topk_weights,
    int size_m,
    int size_n,
    int size_k,
    int max_m_blocks,
    int top_k,
    int split_k,
    int fuse_swiglu,
    int mul_topk_weights,
    float swiglu_limit,
    cudaStream_t stream) {
    if (size_m <= 0 || size_n <= 0 || size_k <= 0 || max_m_blocks <= 0 || top_k <= 0) return -1;
    if ((size_n & 127) != 0 || (size_k & 63) != 0) return -2;
    if (split_k != 2 && split_k != 4 && split_k != 8) return -3;

    constexpr int smem_bytes = 256 + 4 * (2048 + 4096 + 256);  // 25856 B
    const int grid = max_m_blocks * (size_n >> 7) * split_k;
    if (grid <= 0) return 0;

    if (split_k == 4) {
        mxfp4_moe_decode_splitk_kernel<4><<<grid, 128, smem_bytes, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(a),
            reinterpret_cast<const uint4*>(b_q_weight),
            reinterpret_cast<const uint8_t*>(b_scales),
            reinterpret_cast<float*>(fp32_scratch),
            sorted_token_ids, expert_ids, num_tokens_post_padded,
            size_m, size_n, size_k, top_k);
    } else if (split_k == 2) {
        mxfp4_moe_decode_splitk_kernel<2><<<grid, 128, smem_bytes, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(a),
            reinterpret_cast<const uint4*>(b_q_weight),
            reinterpret_cast<const uint8_t*>(b_scales),
            reinterpret_cast<float*>(fp32_scratch),
            sorted_token_ids, expert_ids, num_tokens_post_padded,
            size_m, size_n, size_k, top_k);
    } else {
        mxfp4_moe_decode_splitk_kernel<8><<<grid, 128, smem_bytes, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(a),
            reinterpret_cast<const uint4*>(b_q_weight),
            reinterpret_cast<const uint8_t*>(b_scales),
            reinterpret_cast<float*>(fp32_scratch),
            sorted_token_ids, expert_ids, num_tokens_post_padded,
            size_m, size_n, size_k, top_k);
    }

    const int max_padded_rows = max_m_blocks * 16;
    if (fuse_swiglu) {
        mxfp4_moe_splitk_finalize_kernel<true><<<max_padded_rows, 256, 0, stream>>>(
            reinterpret_cast<float*>(fp32_scratch),
            reinterpret_cast<__nv_bfloat16*>(c_out),
            sorted_token_ids, num_tokens_post_padded, topk_weights,
            size_m * top_k, size_n, mul_topk_weights, swiglu_limit);
    } else {
        mxfp4_moe_splitk_finalize_kernel<false><<<max_padded_rows, 256, 0, stream>>>(
            reinterpret_cast<float*>(fp32_scratch),
            reinterpret_cast<__nv_bfloat16*>(c_out),
            sorted_token_ids, num_tokens_post_padded, topk_weights,
            size_m * top_k, size_n, mul_topk_weights, swiglu_limit);
    }
    return static_cast<int>(cudaGetLastError());
}

}  // extern "C"

}  // namespace hdlab_mxfp4_large_m

// ===========================================================================
// Part 2: mxfp4_moe_decode_sm80.cu
// ===========================================================================
namespace hdlab_mxfp4_small_m {

namespace small_m {
constexpr int MAX_STRIPES = 512;
constexpr int CHUNK = 8;
__device__ __forceinline__ uint32_t lop3_ea(uint32_t a, uint32_t b, uint32_t c) {
    uint32_t r;
    asm("lop3.b32 %0, %1, %2, %3, 0xEA;" : "=r"(r) : "r"(a), "r"(b), "r"(c));
    return r;
}

__device__ __forceinline__ float swiglu_clamp_f32(float g, float u, float limit) {
    if (limit > 0.0f) {
        g = fminf(g, limit);
        u = fminf(fmaxf(u, -limit), limit);
    }
    return (g / (1.0f + __expf(-g))) * u;
}

// With 144 pairs, 96 first chunks cost one pair each and every extra
// chunk costs eight more. All pair indices fit in one byte.
constexpr int MAX_SLOTS = 96 + (144 - 96) / 8;
struct alignas(256) Meta {
    int count;
    uint8_t rows[MAX_SLOTS][CHUNK], expert[MAX_SLOTS], len[MAX_SLOTS];
    unsigned mask[24];
    int completed[80];
    int ready[MAX_SLOTS][18];
};
static_assert(sizeof(Meta) == 8960, "Unexpected metadata layout");

__device__ __forceinline__ int local_expert(int id, const int* map) {
    return unsigned(id) < 384 ? map[id] : -1;
}

// Group 32 pairs at once, then prefix-sum the chunk counts in expert order.
// The six-bit token mask crosses a warp boundary for some tokens.
template <int WARPS> __global__ void build(const int* ids, const int* map, Meta* m, int pairs) {
    int t = threadIdx.x;
    __shared__ int slot_count;
    if (t < 80)
        m->completed[t] = 0;
    __shared__ unsigned members[WARPS][96];
    __shared__ int base[96], warp_chunks[3];
    for (int i = t; i < WARPS * 96; i += blockDim.x)
        members[i / 96][i % 96] = 0;
    __syncthreads();
    int e = t < pairs ? local_expert(ids[t], map) : -1;
    int warp = t >> 5, lane = t & 31;
    unsigned match = __match_any_sync(0xffffffffu, e);
    bool valid = unsigned(e) < 96;
    __shared__ unsigned local_bits[WARPS + 1];
    unsigned routed = __ballot_sync(0xffffffffu, valid);
    if (lane == 0)
        local_bits[warp] = routed;
    if (t == 0)
        local_bits[WARPS] = 0;

    if (valid && lane == __ffs(match) - 1)
        members[warp][e] = match;
    __syncthreads();
    if (t < pairs / 6) {
        int p = t * 6;
        unsigned mask = __funnelshift_r(local_bits[p / 32], local_bits[p / 32 + 1], p % 32);
        m->mask[t] = mask & 63u;
    }
    // Prefix-sum chunk counts in expert order, one thread per expert.
    int prefix = 0, chunks = 0;
    if (t < 96) {
        int count = 0;
#pragma unroll
        for (int w = 0; w < WARPS; ++w)
            count += __popc(members[w][t]);
        chunks = (count + 7) / 8;
        prefix = chunks;
#pragma unroll
        for (int d = 1; d < 32; d *= 2) {
            int prev = __shfl_up_sync(0xffffffffu, prefix, d);
            if (lane >= d)
                prefix += prev;
        }
        if (lane == 31)
            warp_chunks[warp] = prefix;
    }
    __syncthreads();
    if (t < 96) {
        if (warp >= 1)
            prefix += warp_chunks[0];
        if (warp >= 2)
            prefix += warp_chunks[1];
        base[t] = prefix - chunks;
        if (t == 95)
            slot_count = m->count = prefix;
    }
    __syncthreads();
    for (int i = t; i < slot_count * 18; i += blockDim.x)
        m->ready[i / 18][i % 18] = 0;
    if (valid) {
        int rank = __popc(match & ((1u << lane) - 1)), total = 0;
#pragma unroll
        for (int w = 0; w < WARPS; ++w) {
            int n = __popc(members[w][e]);
            if (w < warp)
                rank += n;
            total += n;
        }
        int slot = base[e] + rank / 8;
        if (rank % 8 == 0) {
            m->expert[slot] = e;
            m->len[slot] = min(8, total - rank);
        }
        m->rows[slot][rank % 8] = t;
        if (rank + 1 == total) {
            for (int r = rank % 8 + 1; r < 8; ++r)
                m->rows[slot][r] = t;
        }
    }
}
// The block barrier precedes publication. The last RMW acquires all earlier
// partial writes, including those made by the publishing threads' peers.
__device__ __forceinline__ int publish_partial(int* p) {
    int old;
    asm volatile("atom.acq_rel.gpu.global.add.s32 %0, [%1], 1;" : "=r"(old) : "l"(p) : "memory");
    return old;
}
__device__ __forceinline__ uint4 load4(const void* p) {
    uint4 v;
    asm("ld.global.nc.L1::no_allocate.L2::256B.v4.u32 {%0,%1,%2,%3}, [%4];"
        : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
        : "l"(p));
    return v;
}
__device__ __forceinline__ void mma(float* c, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0,
                                    uint32_t b1) {
    asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
        "{%0,%1,%2,%3};"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
// A power of two makes the packed FMA exact for e <= 128, including
// E2M1 0.5 and signed zero. BF16 subnormal inputs are not flushed here.
// Larger exponents use two exact power-of-two factors before the final BF16 result.
__device__ __forceinline__ uint32_t scale_pair(uint32_t v, uint32_t e) {
    uint32_t sc = (e + 126u) << 7;
    sc |= sc << 16;
    uint32_t r;
    asm("fma.rn.bf16x2 %0, %1, %2, %3;" : "=r"(r) : "r"(v), "r"(sc), "r"(0x80008000u));
    return r;
}
__device__ __forceinline__ void unpack_native(uint32_t w, uint32_t e0, uint32_t e1, uint32_t& a0,
                                              uint32_t& a1, uint32_t& a2, uint32_t& a3) {
    a0 = scale_pair(lop3_ea(w << 6, 0x01C001C0u, (w << 12) & 0x80008000u), e0);
    a2 = scale_pair(lop3_ea(w << 2, 0x01C001C0u, (w << 8) & 0x80008000u), e0);
    a1 = scale_pair(lop3_ea(w >> 2, 0x01C001C0u, (w << 4) & 0x80008000u), e1);
    a3 = scale_pair(lop3_ea(w >> 6, 0x01C001C0u, w & 0x80008000u), e1);
}
__device__ __forceinline__ void unpack(uint32_t w, uint32_t e0, uint32_t e1, uint32_t& a0, uint32_t& a1,
                                       uint32_t& a2, uint32_t& a3) {
    unpack_native(w, min(e0, 128u), min(e1, 128u), a0, a1, a2, a3);
    if (e0 > 128) {
        a0 = scale_pair(a0, e0 - 127);
        a2 = scale_pair(a2, e0 - 127);
    }
    if (e1 > 128) {
        a1 = scale_pair(a1, e1 - 127);
        a3 = scale_pair(a3, e1 - 127);
    }
}
// Transpose the product: sixteen weight columns form the m16 operand;
// up to eight routed rows occupy the n8 operand. Two K=16 steps share one
// UE8M0 scale load. Adjacent gate warps cover adjacent 64-column tiles.
template <int K, int N, int WK, int COLUMN_WARPS = 1>
__device__ __forceinline__ void dot(const __nv_bfloat16* __restrict__ x, const uint4* __restrict__ w,
                                    const uint8_t* __restrict__ s, int nt, float (&a)[4][4], int kb = 0,
                                    int ke = K / 16) {
    int lane = threadIdx.x & 31, wk = (threadIdx.x >> 5) / COLUMN_WARPS, q = lane >> 2, t = lane & 3;
#pragma unroll
    for (int j = 0; j < 4; ++j)
#pragma unroll
        for (int z = 0; z < 4; ++z)
            a[j][z] = 0;

#pragma unroll 2
    for (int k = kb + wk * 2; k < ke; k += WK * 2) {
        uint32_t b0[2], b1[2];
#pragma unroll
        for (int sub = 0; sub < 2; ++sub) {
            b0[sub] = *reinterpret_cast<const uint32_t*>(x + (k + sub) * 16 + 2 * t);
            b1[sub] = *reinterpret_cast<const uint32_t*>(x + (k + sub) * 16 + 2 * t + 8);
        }
        int tile = nt;
        uint4 v0 = load4(w + k * (N / 2) + tile * 32 + lane),
              v1 = load4(w + (k + 1) * (N / 2) + tile * 32 + lane);
        uint2 scales = *reinterpret_cast<const uint2*>(s + (k >> 1) * N + tile * 64 + q * 8);
        uint32_t words[2][4] = {{v0.x, v0.y, v0.z, v0.w}, {v1.x, v1.y, v1.z, v1.w}};
        if (__builtin_expect(((scales.x | scales.y) & 0x80808080u) == 0, 1)) {
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                uint32_t sc = (j < 2 ? scales.x : scales.y) >> ((j & 1) * 8);
#pragma unroll
                for (int sub = 0; sub < 2; ++sub) {
                    uint32_t a0, a1, a2, a3;
                    unpack_native(words[sub][j], sc & 255, (sc >> 16) & 255, a0, a1, a2, a3);
                    mma(a[j], a0, a1, a2, a3, b0[sub], b1[sub]);
                }
            }
        } else {
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                uint32_t sc = (j < 2 ? scales.x : scales.y) >> ((j & 1) * 8);
#pragma unroll
                for (int sub = 0; sub < 2; ++sub) {
                    uint32_t a0, a1, a2, a3;
                    unpack(words[sub][j], sc & 255, (sc >> 16) & 255, a0, a1, a2, a3);
                    mma(a[j], a0, a1, a2, a3, b0[sub], b1[sub]);
                }
            }
        }
    }
}
__device__ __forceinline__ float4 load_partial4(const float* p) {
    float4 v;
    asm volatile("ld.volatile.global.v4.f32 {%0,%1,%2,%3}, [%4];"
                 : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w)
                 : "l"(p)
                 : "memory");
    return v;
}
__device__ __forceinline__ float4 add4(float4 a, float4 b) {
    return make_float4(a.x + b.x, a.y + b.y, a.z + b.z, a.w + b.w);
}
// The XOR puts the four lane subgroups in different shared-memory banks.
__device__ __forceinline__ void store_fragment(float (&tile)[8][64], const float (&a)[4][4]) {
    int q = (threadIdx.x % 32) / 4, t = threadIdx.x % 4;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        int lo = (j * 16 + q) ^ (t * 8), hi = lo ^ 8;
        tile[2 * t][lo] = a[j][0];
        tile[2 * t + 1][lo] = a[j][1];
        tile[2 * t][hi] = a[j][2];
        tile[2 * t + 1][hi] = a[j][3];
    }
}
__device__ __forceinline__ float activate(float gate, float up) {
    return swiglu_clamp_f32(__bfloat162float(__float2bfloat16_rn(gate)),
                            __bfloat162float(__float2bfloat16_rn(up)), 10.f);
}
// Four warps cover 128 output columns and one contiguous reduction interval.
__global__ void gate(const __nv_bfloat16* x, const uint4* w, const uint8_t* s, Meta* m, float* buf,
                     float* extra, __nv_bfloat16* mid, int stripes) {
    constexpr int WIDTH = 2;
    int count = m->count;
    if (!count)
        return;
    // A work unit is 128 output columns by 64 K values. Each stripe
    // intersects disjoint ranges of this flattened (slot, N, K) space.
    int span = (count * 36 * 80 + stripes - 1) / stripes;
    int begin = blockIdx.x * span, end = min(begin + span, count * 36 * 80);
    int lane = threadIdx.x & 31, wk = threadIdx.x / (32 * WIDTH), side = threadIdx.x / 32 % WIDTH;
    __shared__ __align__(16) float red[2][WIDTH][8][64];
    __shared__ int last;
    for (int pos = begin; pos < end;) {
        int tile = pos / 80, slot = tile / 36, tile128 = tile % 36, nt = tile128 * 2 + side;
        int start = pos % 80, stop = min(80, start + end - pos);
        // Only the first tile in a stripe can start in the middle of K.
        // Its stripe number therefore identifies its scratch without collisions.
        bool continuation = start != 0;
        int len = m->len[slot], p = m->rows[slot][lane / 4], e = m->expert[slot];
        float a[4][4];
        dot<5120, 4608, 2, 2>(x + (p / 6) * 5120, w + size_t(e) * 320 * 2304, s + size_t(e) * 160 * 4608, nt,
                              a, start * 4, stop * 4);
        store_fragment(red[wk][side], a);
        __syncthreads();
        for (int i = threadIdx.x; i < len * 32; i += blockDim.x) {
            int r = i / 32, c = (i % 32) * 4, col = (c % 64) ^ ((r / 2) * 8);
            int pair = m->rows[slot][r];
            float* dst =
                continuation ? extra + ((pos / span - 1) * 8 + r) * 128 : buf + pair * 4608 + tile128 * 128;
            *reinterpret_cast<float4*>(dst + c) =
                add4(*reinterpret_cast<const float4*>(&red[0][c / 64][r][col]),
                     *reinterpret_cast<const float4*>(&red[1][c / 64][r][col]));
        }
        int coltile = tile128 % 18, gt = slot * 36 + coltile, ut = gt + 18;
        // Inclusive stripe ranges for the matching gate and up tile.
        int fg = gt * 80 / span, fu = ut * 80 / span;
        int lg = ((gt + 1) * 80 - 1) / span, lu = ((ut + 1) * 80 - 1) / span;
        __syncthreads();
        if (threadIdx.x == 0)
            last = publish_partial(&m->ready[slot][coltile]) == lg - fg + lu - fu + 1;
        __syncthreads();
        if (last) {
            for (int i = threadIdx.x; i < len * 32; i += blockDim.x) {
                int r = i / 32, c = i % 32 * 4, pair = m->rows[slot][r], column = coltile * 128 + c;
                const float* initial = buf + pair * 4608 + column;
                const float* cuts = extra + r * 128 + c;
                float4 g = load_partial4(initial), u = load_partial4(initial + 2304);
#pragma unroll 2
                for (int j = fg; j < lg; ++j)
                    g = add4(g, load_partial4(cuts + j * 1024));
#pragma unroll 2
                for (int j = fu; j < lu; ++j)
                    u = add4(u, load_partial4(cuts + j * 1024));
                auto* output = reinterpret_cast<__nv_bfloat162*>(mid + pair * 2304 + column);
                output[0] = __floats2bfloat162_rn(activate(g.x, u.x), activate(g.y, u.y));
                output[1] = __floats2bfloat162_rn(activate(g.z, u.z), activate(g.w, u.w));
            }
        }
        pos += stop - start;
        if (pos < end)
            __syncthreads();
    }
}
template <int WK>
__global__ __launch_bounds__(WK * 32) void down(const __nv_bfloat16* __restrict__ mid,
                                                const uint4* __restrict__ w, const uint8_t* __restrict__ s,
                                                Meta* __restrict__ m, const float* __restrict__ tw,
                                                const __nv_bfloat16* shared, __nv_bfloat16* out,
                                                __nv_bfloat16* __restrict__ partial, int tokens) {
    int first = blockIdx.y, nt = blockIdx.x, t = threadIdx.x;
    int groups = min(int(gridDim.y), m->count);
    if (first >= max(1, groups))
        return;
    __shared__ int last;
    for (int slot = first; slot < m->count; slot += gridDim.y) {
        int lane = t & 31, wk = t >> 5, q = lane >> 2;
        int p = m->rows[slot][q], e = m->expert[slot];
        __shared__ float red[WK][8][64];

        float a[4][4];
        dot<2304, 5120, WK>(mid + p * 2304, w + size_t(e) * 144 * 2560, s + size_t(e) * 72 * 5120, nt, a);
        store_fragment(red[wk], a);
        __syncthreads();
        for (int i = t; i < m->len[slot] * 64; i += WK * 32) {
            int r = i / 64, c = i % 64, pair = m->rows[slot][r];
            float v = 0;
#pragma unroll
            for (int z = 0; z < WK; ++z)
                v += red[z][r][c ^ ((r / 2) * 8)];
            // Preserve both BF16 rounding boundaries before route weighting.
            __nv_bfloat16 value = __float2bfloat16_rn(__bfloat162float(__float2bfloat16_rn(v)) *
                                                      __bfloat162float(__float2bfloat16_rn(tw[pair])));
            partial[pair * 5120 + nt * 64 + c] = value;
        }
        if (slot + gridDim.y < m->count)
            __syncthreads();
    }
    // One completion per participating CTA and column tile. The last CTA
    // handles all token sums for those columns, including zero-local rows.
    __syncthreads();
    if (groups > 1) {
        if (t == 0)
            last = (publish_partial(&m->completed[nt]) + 1 == groups);
        __syncthreads();
        if (!last)
            return;
    }
    for (int i = t; i < tokens * 32; i += blockDim.x) {
        int row = i / 32, c = i % 32;
        float2 acc = make_float2(0, 0);
        unsigned mask = m->mask[row];
        int idx = row * 2560 + nt * 32 + c;
        if (!mask) {
            reinterpret_cast<uint32_t*>(out)[idx] =
                shared ? reinterpret_cast<const uint32_t*>(shared)[idx] : 0u;
            continue;
        }
#pragma unroll
        for (int j = 0; j < 6; ++j)
            if (mask & (1u << j)) {
                int idx = (row * 6 + j) * 2560 + nt * 32 + c;
                uint32_t bits = reinterpret_cast<volatile uint32_t*>(partial)[idx];
                float2 v = make_float2(__bfloat162float(__ushort_as_bfloat16(bits)),
                                       __bfloat162float(__ushort_as_bfloat16(bits >> 16)));
                acc.x += v.x;
                acc.y += v.y;
            }
        __nv_bfloat162 v = __floats2bfloat162_rn(acc.x, acc.y);
        if (shared)
            v = __hadd2(v, reinterpret_cast<const __nv_bfloat162*>(shared)[idx]);
        reinterpret_cast<__nv_bfloat162*>(out)[idx] = v;
    }
}
} // namespace small_m
extern "C" size_t sm80_mxfp4_moe_small_m_workspace_bytes(int m) {
    return m >= 1 && m <= 24 ? sizeof(small_m::Meta) + size_t(m) * 6 * (2304 * 2 + 4608 * 4) +
                                   (small_m::MAX_STRIPES - 1) * 8 * 128 * sizeof(float)
                             : 0;
}
// Returns cudaErrorInvalidValue for an invalid host argument; otherwise the
// immediate launch status. Asynchronous errors follow normal CUDA semantics.
extern "C" int sm80_mxfp4_moe_small_m(const void* x, const void* w13, const void* s13, const void* w2,
                                      const void* s2, const int32_t* topk_ids, const int32_t* expert_map,
                                      const float* topk_weights, const void* shared_out, void* out,
                                      void* workspace, size_t workspace_bytes, int m, cudaStream_t stream) {
    size_t need = sm80_mxfp4_moe_small_m_workspace_bytes(m);
    if (!need || !x || !w13 || !s13 || !w2 || !s2 || !topk_ids || !expert_map || !topk_weights || !out ||
        !workspace || workspace_bytes < need)
        return int(cudaErrorInvalidValue);
    const uintptr_t vector_alignment = reinterpret_cast<uintptr_t>(w13) | reinterpret_cast<uintptr_t>(w2) |
                                       reinterpret_cast<uintptr_t>(out) |
                                       reinterpret_cast<uintptr_t>(shared_out);
    const uintptr_t scalar_alignment =
        reinterpret_cast<uintptr_t>(x) | reinterpret_cast<uintptr_t>(topk_ids) |
        reinterpret_cast<uintptr_t>(expert_map) | reinterpret_cast<uintptr_t>(topk_weights);
    if ((reinterpret_cast<uintptr_t>(workspace) & 255) || (vector_alignment & 15) || (scalar_alignment & 3) ||
        ((reinterpret_cast<uintptr_t>(s13) | reinterpret_cast<uintptr_t>(s2)) & 7))
        return int(cudaErrorInvalidValue);
    auto meta = static_cast<small_m::Meta*>(workspace);
    auto mid = reinterpret_cast<__nv_bfloat16*>(meta + 1);
    auto shared = static_cast<const __nv_bfloat16*>(shared_out);
    auto output = static_cast<__nv_bfloat16*>(out);
    int device, sm_count;
    cudaError_t status = cudaGetDevice(&device);
    if (status != cudaSuccess)
        return int(status);
    status = cudaDeviceGetAttribute(&sm_count, cudaDevAttrMultiProcessorCount, device);
    if (status != cudaSuccess)
        return int(status);
    const int stripes = sm_count * 4 < small_m::MAX_STRIPES ? sm_count * 4 : small_m::MAX_STRIPES;
    if (m <= 8)
        small_m::build<3><<<1, 96, 0, stream>>>(topk_ids, expert_map, meta, m * 6);
    else
        small_m::build<5><<<1, 160, 0, stream>>>(topk_ids, expert_map, meta, m * 6);
    const int cap = m <= 6 ? 8 : (m <= 8 ? 12 : 32);
    const int slots = m * 6 < cap ? m * 6 : cap;
    auto buf = reinterpret_cast<float*>(mid + m * 6 * 2304);
    small_m::gate<<<stripes, 128, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(x), static_cast<const uint4*>(w13),
        static_cast<const uint8_t*>(s13), meta, buf, buf + m * 6 * 4608, mid, stripes);
    small_m::down<8><<<dim3(80, slots), 256, 0, stream>>>(mid, static_cast<const uint4*>(w2),
                                                          static_cast<const uint8_t*>(s2), meta, topk_weights,
                                                          shared, output, mid + m * 6 * 2304, m);
    return int(cudaGetLastError());
}

}  // namespace hdlab_mxfp4_small_m
