// SPDX-License-Identifier: Apache-2.0
// Clean-room SM80+ MXFP4 MoE kernels for small-M, grouped mid-M and adaptive prefill.

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cstdint>
#include <type_traits>
#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cstdlib>
#include <cstring>
#include "sm80_common.cuh"

// ===========================================================================
// Part 1: mxfp4_moe_sm80.cu
// ===========================================================================
namespace hdlab_mxfp4_large_m {

extern "C" __device__ float __nv_expf(float);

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
// Adaptive 16-row prefill. Four warps compute BN128 and keep corresponding
// gate/up fragments in the same lane. A 128-row alignment spans two BM64 CTAs.
__device__ __forceinline__ uint32_t e8m0_bf16x2(uint32_t e) {
    // UE8M0 byte zero denotes 2^-127 (a BF16 subnormal).
    const uint32_t bits = e == 0 ? 0x40u : (e == 255 ? 0x7fc0u : e << 7);
    return bits | (bits << 16);
}

__device__ __forceinline__ uint32_t mul_bf16x2(uint32_t x, uint32_t y) {
    // Preserve BF16 subnormals and signed zero, including under --use_fast_math.
    uint32_t result;
    asm("fma.rn.bf16x2 %0, %1, %2, %3;"
        : "=r"(result) : "r"(x), "r"(y), "r"(0x80008000u));
    return result;
}

__device__ __forceinline__ uint32_t scale_fp4_pair(uint32_t raw, uint32_t scale) {
    // The unpacked FP4 bits represent the value times 2^-126. Two exact
    // products avoid overflowing a combined multiplier for UE8M0 > 128.
    return mul_bf16x2(mul_bf16x2(raw, 0x7e807e80u), scale);
}

__device__ __forceinline__ uint32_t marlin_output_pair(
    float lo, float hi, uint32_t weight, bool weighted) {
    // Marlin rounds both operands to BF16 before applying the routing weight.
    const uint32_t pair = pack_bf16x2(lo, hi);
    return weighted ? mul_bf16x2(pair, weight) : pair;
}

__device__ __forceinline__ float prefill_swiglu(float g, float up, float limit) {
    if (limit > 0.0f) {
        g = fminf(g, limit);
        up = fminf(fmaxf(up, -limit), limit);
    }
    const float denom = 1.0f + __nv_expf(-g);
    float silu;
    asm("div.rn.f32 %0, %1, %2;" : "=f"(silu) : "f"(g), "f"(denom));
    return mul_rn_f32_noftz(silu, up);
}

__device__ __forceinline__ uint32_t swiglu_pair(uint32_t gate, uint32_t up, float limit) {
    const float lo = prefill_swiglu(__uint_as_float(gate << 16), __uint_as_float(up << 16), limit);
    const float hi = prefill_swiglu(__uint_as_float(gate & 0xffff0000u),
                                      __uint_as_float(up & 0xffff0000u), limit);
    return pack_bf16x2(lo, hi);
}

template <bool Prescaled = false>
__device__ __forceinline__ void unpack_fp4_pairs(
    uint32_t w, uint32_t sc0, uint32_t sc1,
    uint32_t& b0_0, uint32_t& b1_0, uint32_t& b0_1, uint32_t& b1_1) {
    const uint32_t r0 = lop3_ea(w << 6,  0x01C001C0u, (w << 12) & 0x80008000u);
    const uint32_t r1 = lop3_ea(w << 2,  0x01C001C0u, (w << 8)  & 0x80008000u);
    const uint32_t r2 = lop3_ea(w >> 2,  0x01C001C0u, (w << 4)  & 0x80008000u);
    const uint32_t r3 = lop3_ea(w >> 6,  0x01C001C0u, w         & 0x80008000u);
    auto scale = [](uint32_t raw, uint32_t sc) {
        if constexpr (Prescaled) return mul_bf16x2(raw, sc);
        return scale_fp4_pair(raw, sc);
    };
    b0_0 = scale(r0, sc0);
    b1_0 = scale(r1, sc0);
    b0_1 = scale(r2, sc1);
    b1_1 = scale(r3, sc1);
}

template <int BM>
struct AdaptiveTile {
    static_assert(BM == 16 || BM == 32 || BM == 64);
    static constexpr int threads = 128;
    static constexpr int min_ctas = BM == 64 ? 2 : 4;
    static constexpr int stages = BM == 32 ? 4 : 3;
    static constexpr int meta_bytes = ((BM * 12 + (BM / 16) * 4 + 127) / 128) * 128;
    static constexpr int a_bytes = BM * 64 * 2;
    static constexpr int b_bytes = 4 * 2 * 32 * sizeof(uint4);
    static constexpr int scale_bytes = 2 * 128;
    static constexpr int shared_bytes = meta_bytes + stages * (a_bytes + b_bytes + scale_bytes);
};

// The hdlab:v7 Marlin reference for these two shapes uses two CTAs per physical SM.
// Whole waves run data-parallel. Its last wave assigns contiguous K=64
// intervals to CTAs. BF16 rounding can expose even a single changed FP32 sum.
struct ReferenceWave {
    int total_tiles;
    int full_tiles;
    int quota;
};

__device__ __forceinline__ ReferenceWave reference_wave(int blocks, int cols, int k_tiles, int grid) {
    const int total = blocks * cols;
    const int remainder = total % grid;
    int full = total - remainder;
    // A remainder of at most one third of a wave shares work with the preceding wave.
    if (full && remainder && remainder * 3 <= grid) full -= grid;
    return {total, full, max(1, ((total - full) * k_tiles + grid - 1) / grid)};
}

// The reference counts M tiles after padding to its own alignment. Preserve
// the caller's token order when the two block sizes differ.
__device__ __forceinline__ int2 reference_m_tiles(
    const int32_t* sorted, const int32_t* experts, int blocks, int alignment,
    int parent, int valid_slots, int ref_m) {
    if (alignment == ref_m) return make_int2(parent, blocks);
    int before = 0, total = 0;
    if (alignment > ref_m) {
        const int slices = alignment / ref_m;
        for (int i = threadIdx.x % 32; i < blocks * slices; i += 32) {
            const bool valid = static_cast<unsigned>(sorted[i * ref_m]) < static_cast<unsigned>(valid_slots);
            before += valid && i < parent * slices;
            total += valid;
        }
    } else {
        // Two consecutive BM32 blocks of the same expert form one reference
        // BM64 block. Count reference starts and identify the parent's block.
        for (int i = threadIdx.x % 32; i < blocks; i += 32) {
            const int expert = experts[i];
            int first = i;
            while (first > 0 && experts[first - 1] == expert) --first;
            const bool start = expert >= 0 && ((i - first) % 2 == 0);
            total += start;
            before += start && i <= parent;
        }
    }
    for (int d = 16; d; d >>= 1) {
        before += __shfl_down_sync(0xffffffffu, before, d);
        total += __shfl_down_sync(0xffffffffu, total, d);
    }
    return make_int2(__shfl_sync(0xffffffffu, before, 0) - (alignment < ref_m),
                     __shfl_sync(0xffffffffu, total, 0));
}

template <int BM, bool FUSE_SWIGLU>
__device__ __forceinline__ void adaptive16_tile(
    const __nv_bfloat16* __restrict__ A,
    const uint4* __restrict__ B_marlin,
    const uint8_t* __restrict__ S_marlin,
    __nv_bfloat16* __restrict__ C,
    const int32_t* __restrict__ sorted_token_ids,
    int physical_m, int n_tile, int expert_id,
    const float* __restrict__ topk_weights,
    int size_m,
    int size_n,
    int size_k,
    int top_k,
    int mul_topk_weights,
    float swiglu_limit,
    int live_rows = BM) {
    constexpr int M_TILES = BM / 16;
    using Tile = AdaptiveTile<BM>;
    constexpr int STAGES = Tile::stages;
    constexpr int ROWS_PER_COPY = Tile::threads / 8;
    constexpr int A_CHUNKS = BM / ROWS_PER_COPY;
    constexpr int N_FRAGMENTS = 4;
    constexpr int BK = 64;
    constexpr int epilogue_bytes = FUSE_SWIGLU
        ? BM * 72 * sizeof(uint16_t)
        : BM * 136 * sizeof(uint16_t);
    static_assert(epilogue_bytes <= Tile::shared_bytes - Tile::meta_bytes);

    const int num_n_tiles = size_n / 128;
    extern __shared__ uint8_t smem_raw[];
    int32_t* s_a_row = reinterpret_cast<int32_t*>(smem_raw);
    int32_t* s_c_row = s_a_row + BM;
    uint32_t* s_tw = reinterpret_cast<uint32_t*>(s_c_row + BM);
    int32_t* s_tile_valid = reinterpret_cast<int32_t*>(s_tw + BM);

    uint8_t* pipe_base = smem_raw + Tile::meta_bytes;
    uint16_t* s_A_base = reinterpret_cast<uint16_t*>(pipe_base);
    uint4* s_B_base = reinterpret_cast<uint4*>(pipe_base + STAGES * Tile::a_bytes);
    uint8_t* s_S_base = pipe_base + STAGES * (Tile::a_bytes + Tile::b_bytes);

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int num_valid_slots = size_m * top_k;

    if (tid < BM) {
        // Slots at and beyond live_rows belong to another tile and are never read.
        const int tok_slot = tid < live_rows ? sorted_token_ids[physical_m * BM + tid] : -1;
        const bool ok = (tok_slot >= 0 && tok_slot < num_valid_slots);
        if (ok) {
            s_a_row[tid] = (top_k == 1) ? tok_slot : (tok_slot / top_k);
            s_c_row[tid] = tok_slot;
            const float tw = (mul_topk_weights && topk_weights) ? topk_weights[tok_slot] : 1.0f;
            s_tw[tid] = pack_bf16x2(tw, tw);
        } else {
            s_a_row[tid] = -1;
            s_c_row[tid] = -1;
            s_tw[tid] = 0;
        }
        if constexpr (BM > 16) {
            const unsigned mask = __ballot_sync(0xFFFFFFFFu, ok);
            if (lane == 0) {
                s_tile_valid[warp_id * 2] = (mask & 0xFFFFu) != 0;
                s_tile_valid[warp_id * 2 + 1] = (mask >> 16) != 0;
            }
        }
    }
    __syncthreads();

    int active_mt = 1;
    if constexpr (BM > 16) {
        active_mt = 0;
        #pragma unroll
        for (int t = M_TILES - 1; t >= 0; --t) {
            if (s_tile_valid[t]) {
                active_mt = t + 1;
                break;
            }
        }
        if (!active_mt) return;
    }

    const int num_k_tiles = size_k >> 6;
    const size_t w_row_stride_u4 = static_cast<size_t>(size_n >> 1);
    const size_t w_k64_stride_u4 = w_row_stride_u4 << 2;
    const uint4* B_exp =
        B_marlin + static_cast<size_t>(expert_id) * static_cast<size_t>(size_k >> 4) * w_row_stride_u4;
    const size_t s_row_stride_u8 = static_cast<size_t>(size_n);
    const size_t s_k64_stride_u8 = s_row_stride_u8 << 1;
    const uint8_t* S_exp =
        S_marlin + static_cast<size_t>(expert_id) * static_cast<size_t>(size_k >> 5) * s_row_stride_u8;

    const int nt64_0 = FUSE_SWIGLU ? n_tile : n_tile * 2;
    const int nt64_1 = FUSE_SWIGLU ? n_tile + num_n_tiles : n_tile * 2 + 1;

    // Each stage advances A, packed weights and scales by constant strides.
    const int a_r0 = tid >> 3;
    const int a_c8 = tid & 7;
    const int a_swiz = a_c8 ^ (a_r0 & 7);
    const __nv_bfloat16* a_ptrs[A_CHUNKS];
    int a_bytes[A_CHUNKS];
    uint32_t s_A_dst[A_CHUNKS];
    #pragma unroll
    for (int it = 0; it < A_CHUNKS; ++it) {
        const int r = it * ROWS_PER_COPY + a_r0;
        const int ar = s_a_row[r];
        a_ptrs[it] = (ar >= 0) ? (A + static_cast<size_t>(ar) * size_k + (a_c8 << 3)) : A;
        a_bytes[it] = (ar >= 0) ? 16 : 0;
        s_A_dst[it] = smem_u32(s_A_base + r * BK + (a_swiz << 3));
    }

    const int b_kt_sub = warp_id / 2;
    const int b_ns = warp_id % 2;
    const uint4* b_ptr =
        B_exp + static_cast<size_t>(b_kt_sub) * w_row_stride_u4 +
        static_cast<size_t>(b_ns ? nt64_1 : nt64_0) * 32 + lane;
    const uint32_t s_B_dst = smem_u32(s_B_base + (b_kt_sub * 2 + b_ns) * 32 + lane);

    const uint8_t* s_ptr = nullptr;
    uint32_t s_S_dst = 0;
    if (tid < 16) {
        const int ks = tid / 8;
        const int ns = (tid >> 2) % 2;
        const int c16 = tid & 3;
        s_ptr = S_exp + static_cast<size_t>(ks) * s_row_stride_u8 +
                static_cast<size_t>(ns ? nt64_1 : nt64_0) * 64 + (c16 << 4);
        s_S_dst = smem_u32(s_S_base + (ks * 2 + ns) * 64 + (c16 << 4));
    }

    // Marlin accumulates the two K32 stripes independently before rounding.
    float partial[2][M_TILES][N_FRAGMENTS][4] = {};

    const int warp_j = warp_id;
    const int col = lane >> 2;
    const int ld_r = lane & 15;
    const int ld_cs = lane >> 4;
    const int s_off0 = col * 8 + ((warp_j & 2) << 1) + (warp_j & 1);
    const int s_off1 = s_off0 + 2;

    auto run_mt = [&](auto mt_tag) {
        constexpr int MT = decltype(mt_tag)::value;
        constexpr int A_CH = (MT * 16 + ROWS_PER_COPY - 1) / ROWS_PER_COPY;

        auto issue_next = [&](int stage) {
            const uint32_t ao = stage * Tile::a_bytes;
            #pragma unroll
            for (int it = 0; it < A_CH; ++it) {
                cp_async_cg_16(s_A_dst[it] + ao, a_ptrs[it], a_bytes[it]);
                a_ptrs[it] += BK;
            }
            cp_async_cg_16_full(s_B_dst + stage * Tile::b_bytes, b_ptr);
            cp_async_cg_16_full(s_B_dst + stage * Tile::b_bytes + Tile::b_bytes / 2,
                                b_ptr + 2 * w_row_stride_u4);
            b_ptr += w_k64_stride_u4;
            if (tid < 16) {
                cp_async_cg_16_full(s_S_dst + stage * Tile::scale_bytes, s_ptr);
                s_ptr += s_k64_stride_u8;
            }
        };

        #pragma unroll
        for (int st = 0; st < STAGES - 1; ++st) {
            if (st < num_k_tiles) issue_next(st);
            cp_async_commit();
        }

        auto step = [&](int kt, int cur_stage, int wr_stage) {
            cp_async_wait<STAGES - 2>();
            __syncthreads();
            if (kt + (STAGES - 1) < num_k_tiles) issue_next(wr_stage);
            cp_async_commit();

            const uint16_t* s_A = s_A_base + cur_stage * (BM * BK);
            const uint4* s_B = s_B_base + cur_stage * (4 * 2 * 32);
            const uint8_t* s_S = s_S_base + cur_stage * Tile::scale_bytes;

            #pragma unroll
            for (int ks = 0; ks < 2; ++ks) {
                const uint8_t* sp = s_S + ks * 128;
                uint32_t scales[N_FRAGMENTS];
                #pragma unroll
                for (int pair = 0; pair < N_FRAGMENTS / 2; ++pair) {
                    scales[2 * pair]     = e8m0_bf16x2(sp[pair * 64 + s_off0]);
                    scales[2 * pair + 1] = e8m0_bf16x2(sp[pair * 64 + s_off1]);
                }
                #pragma unroll
                for (int sub = 0; sub < 2; ++sub) {
                    const int k_step = (ks << 1) + sub;
                    const int swiz_c = ((k_step << 1) + ld_cs) ^ (ld_r & 7);
                    uint32_t a_buf[2][4];
                    ldmatrix_x4(
                        a_buf[0][0], a_buf[0][1], a_buf[0][2], a_buf[0][3],
                        smem_u32(s_A + ld_r * BK + (swiz_c << 3)));

                    uint32_t b[N_FRAGMENTS][2];
                    #pragma unroll
                    for (int pair = 0; pair < N_FRAGMENTS / 2; ++pair) {
                        const uint4* words = s_B + (k_step * 2 + pair) * 32 + lane;
                        const uint32_t w = reinterpret_cast<const uint32_t*>(words)[warp_j];
                        unpack_fp4_pairs(w, scales[2 * pair], scales[2 * pair + 1],
                                         b[2 * pair][0], b[2 * pair][1],
                                         b[2 * pair + 1][0], b[2 * pair + 1][1]);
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
                        #pragma unroll
                        for (int n = 0; n < N_FRAGMENTS; ++n) {
                            mma_m16n8k16_bf16(
                                partial[ks][m][n][0], partial[ks][m][n][1], partial[ks][m][n][2], partial[ks][m][n][3],
                                a_buf[cur][0], a_buf[cur][1], a_buf[cur][2], a_buf[cur][3],
                                b[n][0], b[n][1]);
                        }
                    }
                }
            }
        };
        // Unroll a ring at a time so the SMEM stage offsets are immediates.
        int kt = 0;
        for (; kt + STAGES <= num_k_tiles; kt += STAGES) {
            #pragma unroll
            for (int st = 0; st < STAGES; ++st)
                step(kt + st, st, (st + STAGES - 1) % STAGES);
        }
        #pragma unroll
        for (int st = 0; st < STAGES - 1; ++st)
            if (kt + st < num_k_tiles)
                step(kt + st, st, (st + STAGES - 1) % STAGES);
    };

    switch (active_mt) {
        case 4: if constexpr (M_TILES >= 4) run_mt(std::integral_constant<int, 4>{}); break;
        case 3: if constexpr (M_TILES >= 3) run_mt(std::integral_constant<int, 3>{}); break;
        case 2: if constexpr (M_TILES >= 2) run_mt(std::integral_constant<int, 2>{}); break;
        default: run_mt(std::integral_constant<int, 1>{}); break;
    }

    cp_async_wait<0>();
    __syncthreads();

    auto& acc = partial[0];
    #pragma unroll
    for (int m = 0; m < M_TILES; ++m) {
        #pragma unroll
        for (int n = 0; n < N_FRAGMENTS; ++n) {
            #pragma unroll
            for (int h = 0; h < 4; ++h) {
                acc[m][n][h] += partial[1][m][n][h];
            }
        }
    }
    const int active_rows = active_mt * 16;
    const int gid = lane >> 2;
    const int tid_in_g = lane & 3;

    constexpr int COLS = FUSE_SWIGLU ? 64 : 128;
    constexpr int STRIDE = COLS + 8;
    uint16_t* out = reinterpret_cast<uint16_t*>(pipe_base);
    const int warp_col = warp_id * 16;
    #pragma unroll
    for (int m = 0; m < M_TILES; ++m) {
        if (m >= active_mt) continue;
        #pragma unroll
        for (int h = 0; h < 2; ++h) {
            const int row = m * 16 + gid + h * 8;
            const uint32_t weight = mul_topk_weights ? s_tw[row] : 0;
            #pragma unroll
            for (int n = 0; n < (FUSE_SWIGLU ? 2 : N_FRAGMENTS); ++n) {
                const int col = warp_col + (n % 2) * 8 + (n / 2) * 64 + tid_in_g * 2;
                uint32_t value = marlin_output_pair(
                    acc[m][n][2 * h], acc[m][n][2 * h + 1], weight, mul_topk_weights);
                if constexpr (FUSE_SWIGLU) {
                    const uint32_t up = marlin_output_pair(
                        acc[m][n + 2][2 * h], acc[m][n + 2][2 * h + 1], weight, mul_topk_weights);
                    value = swiglu_pair(value, up, swiglu_limit);
                }
                *reinterpret_cast<uint32_t*>(out + row * STRIDE + col) = value;
            }
        }
    }
    __syncthreads();

    constexpr int THREADS_PER_ROW = COLS / 8;
    const int out_col = (tid % THREADS_PER_ROW) * 8;
    const int out_cols = FUSE_SWIGLU ? size_n / 2 : size_n;
    for (int r = tid / THREADS_PER_ROW; r < active_rows; r += Tile::threads / THREADS_PER_ROW) {
        const int row = s_c_row[r];
        if (row >= 0) {
            *reinterpret_cast<uint4*>(C + static_cast<size_t>(row) * out_cols + n_tile * COLS + out_col) =
                *reinterpret_cast<const uint4*>(out + r * STRIDE + out_col);
        }
    }
}

template <int BM, bool FUSE_SWIGLU, int ALIGN = BM>
__global__ __launch_bounds__(AdaptiveTile<BM>::threads, AdaptiveTile<BM>::min_ctas)
void mxfp4_moe_adaptive16_kernel(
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
    float swiglu_limit, int ref_grid, int tail_bound, int ref_m) {
    constexpr int M_GROUP = 4;
    const int num_n_tiles = size_n / 128;
    const int n_pad = num_tokens_post_padded[0];
    const int pid = blockIdx.x;
    const int aligned_blocks = (n_pad + ALIGN - 1) / ALIGN;
    const int valid_m_blocks = aligned_blocks * (ALIGN / BM);
    const int total_valid = valid_m_blocks * num_n_tiles;
    if (pid >= total_valid) return;

    // Group nearby M blocks while sweeping across the output columns.
    const int tiles_per_group = M_GROUP * num_n_tiles;
    const int group_id = pid / tiles_per_group;
    const int first_m = group_id * M_GROUP;
    const int group_m = min(M_GROUP, valid_m_blocks - first_m);
    const int in_group = pid - group_id * tiles_per_group;
    const int physical_m = first_m + (in_group % group_m);
    const int m_blk = physical_m / (ALIGN / BM);
    const int n_tile = in_group / group_m;

    if (ref_grid && m_blk >= aligned_blocks - tail_bound) {
        const int2 ref = reference_m_tiles(sorted_token_ids, expert_ids, aligned_blocks, ALIGN, m_blk, size_m * top_k, ref_m);
        const auto wave = reference_wave(ref.y, num_n_tiles, size_k / 64, ref_grid);
        if (wave.full_tiles < wave.total_tiles && (ref.x + max(1, ALIGN / ref_m)) * num_n_tiles > wave.full_tiles)
            return;
    }
    const int expert_id = expert_ids[m_blk];
    if (expert_id < 0) return;

    adaptive16_tile<BM, FUSE_SWIGLU>(
        A, B_marlin, S_marlin, C, sorted_token_ids, physical_m, n_tile, expert_id, topk_weights,
        size_m, size_n, size_k, top_k, mul_topk_weights, swiglu_limit);
}

// ---------------------------------------------------------------------------
struct TailStage {
    static constexpr int count = 3;
    uint16_t a[32][64];
    uint4 b[4][32];
    uint8_t scale[2][64];
};

// Reproduce the serial FP32 reduction of the final Marlin wave. A warp owns
// 16 rows and 16 columns of each projection. Gate and up can have different
// split boundaries, so each visits its K intervals independently, last to first.
template <bool FUSE_SWIGLU>
__global__ __launch_bounds__(128, 3) void mxfp4_moe_reference_tail(
    const __nv_bfloat16* __restrict__ A, const uint4* __restrict__ weights,
    const uint8_t* __restrict__ scales, __nv_bfloat16* __restrict__ C,
    const int32_t* sorted, const int32_t* experts, const int32_t* padded,
    const float* topk_weights, int size_m, int size_n, int size_k,
    int top_k, int weighted, float limit, int alignment, int ref_grid, int tail_bound, int ref_m) {
    const int blocks = (padded[0] + alignment - 1) / alignment;
    const int cols = size_n / 128;
    const int slices = alignment / 32;
    const int local_m = blockIdx.x / cols;
    const int parent = max(0, blocks - tail_bound) + local_m / slices;
    if (parent >= blocks || experts[parent] < 0) return;
    const int slice = local_m % slices;
    const int n_tile = blockIdx.x % cols;
    const int slots = size_m * top_k;
    const int k_tiles = size_k / 64;
    const int2 compact = reference_m_tiles(sorted, experts, blocks, alignment, parent, slots, ref_m);
    const auto wave = reference_wave(compact.y, cols, k_tiles, ref_grid);
    if (wave.full_tiles == wave.total_tiles || (compact.x + max(1, alignment / ref_m)) * cols <= wave.full_tiles) return;

    constexpr int STAGES = TailStage::count;
    extern __shared__ uint8_t smem_raw[];
    auto* pipe = reinterpret_cast<TailStage*>(smem_raw);
    const int tid = threadIdx.x, lane = tid % 32, warp = tid / 32;
    const int base_row = parent * alignment + slice * 32;
    int slots_out[4];
    uint32_t tw[4];
    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        const int slot = sorted[base_row + r * 8 + lane / 4];
        slots_out[r] = static_cast<unsigned>(slot) < static_cast<unsigned>(slots) ? slot : -1;
        const float v = weighted && slots_out[r] >= 0 && topk_weights ? topk_weights[slot] : 1.0f;
        tw[r] = pack_bf16x2(v, v);
    }
    if (!__any_sync(0xffffffffu, slots_out[0] >= 0 || slots_out[1] >= 0 || slots_out[2] >= 0 || slots_out[3] >= 0)) return;
    // All warps inspect identical rows, so the return above is CTA-uniform.
    const __nv_bfloat16* a_src[2];
    int bytes[2];
    const int ar = tid / 8, ac = tid % 8;
    #pragma unroll
    for (int m = 0; m < 2; ++m) {
        int slot = sorted[base_row + m * 16 + ar];
        const bool valid = static_cast<unsigned>(slot) < static_cast<unsigned>(slots);
        a_src[m] = valid ? A + static_cast<size_t>(slot / top_k) * size_k + ac * 8 : A;
        bytes[m] = valid ? 16 : 0;
    }
    const int expert = experts[parent];
    const size_t stride = size_n / 2;
    weights += static_cast<size_t>(expert) * (size_k / 16) * stride;
    scales += static_cast<size_t>(expert) * (size_k / 32) * size_n;
    const int so = (lane / 4) * 8 + ((warp & 2) << 1) + (warp & 1);
    uint32_t gate[2][4];
    #pragma unroll 1
    for (int p = 0; p < 2; ++p) {
        const int n64 = FUSE_SWIGLU ? n_tile + p * cols : 2 * n_tile + p;
        const int tile = (compact.x + slice * 32 / ref_m) * cols + n64 / 2;
        const int offset = (tile - wave.full_tiles) * k_tiles;
        const uint4* b_src = weights + warp * stride + n64 * 32 + lane;
        const uint8_t* s_src = scales + ((tid % 8) / 4) * size_n + n64 * 64 + (tid % 4) * 16;
        auto issue = [&](int st, int kt) {
            #pragma unroll
            for (int m = 0; m < 2; ++m)
                cp_async_cg_16(smem_u32(&pipe[st].a[m * 16 + ar][(ac ^ (ar & 7)) * 8]),
                               a_src[m] + kt * 64, bytes[m]);
            cp_async_cg_16_full(smem_u32(&pipe[st].b[warp][lane]), b_src + kt * 4 * stride);
            if (tid < 8)
                cp_async_cg_16_full(smem_u32(&pipe[st].scale[tid / 4][(tid % 4) * 16]), s_src + kt * 2 * size_n);
        };
        float sum[2][2][4] = {};
        for (int end = k_tiles; end > 0;) {
            const int begin = tile < wave.full_tiles ? 0 :
                max(0, ((offset + end - 1) / wave.quota) * wave.quota - offset);
            float acc[2][2][2][4] = {};
            #pragma unroll
            for (int st = 0; st < STAGES - 1; ++st) {
                if (begin + st < end) issue(st, begin + st);
                cp_async_commit();
            }
            int st = 0;
            for (int kt = begin; kt < end; ++kt) {
                cp_async_wait<STAGES - 2>();
                __syncthreads();
                if (kt + STAGES - 1 < end) issue((st + STAGES - 1) % STAGES, kt + STAGES - 1);
                cp_async_commit();
                #pragma unroll
                for (int ks = 0; ks < 2; ++ks) {
                    const uint32_t f0 = e8m0_bf16x2(pipe[st].scale[ks][so]);
                    const uint32_t f1 = e8m0_bf16x2(pipe[st].scale[ks][so + 2]);
                    #pragma unroll
                    for (int sub = 0; sub < 2; ++sub) {
                        const int k = 2 * ks + sub;
                        uint32_t b[2][2];
                        unpack_fp4_pairs(reinterpret_cast<const uint32_t*>(&pipe[st].b[k][lane])[warp], f0, f1,
                                         b[0][0], b[0][1], b[1][0], b[1][1]);
                        #pragma unroll
                        for (int m = 0; m < 2; ++m) {
                            uint32_t aa[4];
                            const int row = 16 * m + lane % 16;
                            const int col = ((2 * k + lane / 16) ^ (lane % 8)) * 8;
                            ldmatrix_x4(aa[0], aa[1], aa[2], aa[3], smem_u32(&pipe[st].a[row][col]));
                            #pragma unroll
                            for (int n = 0; n < 2; ++n)
                                mma_m16n8k16_bf16(acc[ks][m][n][0], acc[ks][m][n][1], acc[ks][m][n][2], acc[ks][m][n][3],
                                                  aa[0], aa[1], aa[2], aa[3], b[n][0], b[n][1]);
                        }
                    }
                }
                st = (st + 1) % STAGES;
            }
            cp_async_wait<0>();
            __syncthreads();
            #pragma unroll
            for (int m = 0; m < 2; ++m)
                for (int n = 0; n < 2; ++n)
                    for (int h = 0; h < 4; ++h)
                        sum[m][n][h] += acc[0][m][n][h] + acc[1][m][n][h];
            end = begin;
        }
        #pragma unroll
        for (int n = 0; n < 2; ++n) {
            #pragma unroll
            for (int r = 0; r < 4; ++r) {
                const float* pair = &sum[r / 2][n][2 * (r % 2)];
                uint32_t v = marlin_output_pair(pair[0], pair[1], tw[r], weighted);
                if (FUSE_SWIGLU && p == 0) {
                    gate[n][r] = v;
                } else if (slots_out[r] >= 0) {
                    if constexpr (FUSE_SWIGLU) v = swiglu_pair(gate[n][r], v, limit);
                    const int col = (FUSE_SWIGLU ? n_tile : n64) * 64 + warp * 16 + n * 8 + (lane % 4) * 2;
                    const int out_cols = FUSE_SWIGLU ? size_n / 2 : size_n;
                    *reinterpret_cast<uint32_t*>(C + static_cast<size_t>(slots_out[r]) * out_cols + col) = v;
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Kernel 2 (BM16 fallback): Zero-64bit-Kloop, 4-Stage cp.async.cg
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

template <int BM, bool FUSE_SWIGLU>
static int launch_adaptive16(
    const void* a, const void* b_q_weight, const void* b_scales, void* c,
    const int32_t* sorted_token_ids, const int32_t* expert_ids,
    const int32_t* num_tokens_post_padded, const float* topk_weights,
    int size_m, int size_n, int size_k, int max_m_blocks,
    int top_k, int mul_topk_weights, float swiglu_limit, cudaStream_t stream) {
    constexpr int TILE_M = BM == 128 ? 64 : BM;
    const bool reference_shape = FUSE_SWIGLU
        ? size_k == 5120 && size_n == 3072 && top_k == 6 && !mul_topk_weights
        : size_k == 1536 && size_n == 5120 && top_k == 1 && mul_topk_weights;
    // hdlab:v7 caps Marlin's prefill block at 32 for these EP4 shapes
    // through M=2048. w2 sees the flattened six-expert activation.
    const int tokens = FUSE_SWIGLU ? size_m : size_m / 6;
    const int ref_m = tokens > 2048 ? 64 : 32;
    int ref_grid = 0, tail_blocks = 0;
    if (reference_shape) {
        int dev, sms;
        cudaError_t err = cudaGetDevice(&dev);
        if (err != cudaSuccess) return static_cast<int>(err);
        static thread_local int cache[16] = {};
        if (dev < 16 && cache[dev]) {
            sms = cache[dev];
        } else {
            err = cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev);
            if (err != cudaSuccess) return static_cast<int>(err);
            if (dev < 16) cache[dev] = sms;
        }
        ref_grid = 2 * sms;
        // Allow an initial half-tile when two caller blocks share a reference tile.
        const int reference_rows = (2 * ref_grid + size_n / 128 - 1) / (size_n / 128);
        tail_blocks = BM < ref_m ? 2 * reference_rows + 1 : reference_rows;
    }
    static thread_local bool configured[16] = {false};
    constexpr int smem_bytes = AdaptiveTile<TILE_M>::shared_bytes;
    int rc = ensure_dynamic_smem(mxfp4_moe_adaptive16_kernel<TILE_M, FUSE_SWIGLU, BM>, smem_bytes, configured);
    if (rc != 0) return rc;
    const int cols = size_n / 128;
    mxfp4_moe_adaptive16_kernel<TILE_M, FUSE_SWIGLU, BM>
        <<<max_m_blocks * (BM / TILE_M) * cols, AdaptiveTile<TILE_M>::threads, smem_bytes, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(a),
            reinterpret_cast<const uint4*>(b_q_weight),
            reinterpret_cast<const uint8_t*>(b_scales),
            reinterpret_cast<__nv_bfloat16*>(c),
            sorted_token_ids, expert_ids, num_tokens_post_padded, topk_weights,
            size_m, size_n, size_k, top_k, mul_topk_weights, swiglu_limit, ref_grid, tail_blocks, ref_m);
    rc = static_cast<int>(cudaGetLastError());
    if (rc != 0) return rc;
    if (tail_blocks) {
        const int blocks = (max_m_blocks < tail_blocks ? max_m_blocks : tail_blocks) * (BM / 32);
        mxfp4_moe_reference_tail<FUSE_SWIGLU>
            <<<blocks * cols, 128, TailStage::count * sizeof(TailStage), stream>>>(
                reinterpret_cast<const __nv_bfloat16*>(a),
                reinterpret_cast<const uint4*>(b_q_weight),
                reinterpret_cast<const uint8_t*>(b_scales),
                reinterpret_cast<__nv_bfloat16*>(c),
                sorted_token_ids, expert_ids, num_tokens_post_padded, topk_weights,
                size_m, size_n, size_k, top_k, mul_topk_weights, swiglu_limit, BM, ref_grid, tail_blocks, ref_m);
        return static_cast<int>(cudaGetLastError());
    }
    return 0;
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
//   moe_block_size : 16, 32, 64, or 128 (adaptive 16-row prefill for 32/64/128)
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
        return launch_adaptive16<128, false>(
            a, b_q_weight, b_scales, c, sorted_token_ids, expert_ids,
            num_tokens_post_padded, topk_weights, size_m, size_n, size_k,
            max_m_blocks, top_k, mul_topk_weights, 0.0f, stream);
    }
    if (moe_block_size == 64) {
        return launch_adaptive16<64, false>(
            a, b_q_weight, b_scales, c, sorted_token_ids, expert_ids,
            num_tokens_post_padded, topk_weights, size_m, size_n, size_k,
            max_m_blocks, top_k, mul_topk_weights, 0.0f, stream);
    }
    if (moe_block_size == 32) {
        return launch_adaptive16<32, false>(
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
//   moe_block_size : 16, 32, 64, or 128 (adaptive 16-row prefill for 32/64/128)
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
        return launch_adaptive16<128, true>(
            a, b_q_weight, b_scales, out_inter2, sorted_token_ids, expert_ids,
            num_tokens_post_padded, topk_weights, size_m, size_n, size_k,
            max_m_blocks, top_k, mul_topk_weights, swiglu_limit, stream);
    }
    if (moe_block_size == 64) {
        return launch_adaptive16<64, true>(
            a, b_q_weight, b_scales, out_inter2, sorted_token_ids, expert_ids,
            num_tokens_post_padded, topk_weights, size_m, size_n, size_k,
            max_m_blocks, top_k, mul_topk_weights, swiglu_limit, stream);
    }
    if (moe_block_size == 32) {
        return launch_adaptive16<32, true>(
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
// UE8M0 scale load.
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
        uint4 v0 = load4(w + size_t(k) * (N / 2) + tile * 32 + lane),
              v1 = load4(w + size_t(k + 1) * (N / 2) + tile * 32 + lane);
        uint2 scales = *reinterpret_cast<const uint2*>(s + size_t(k >> 1) * N + tile * 64 + q * 8);
        uint32_t words[2][4] = {{v0.x, v0.y, v0.z, v0.w}, {v1.x, v1.y, v1.z, v1.w}};
        const bool fast = __all_sync(0xffffffffu, ((scales.x | scales.y) & 0x80808080u) == 0);
        if (__builtin_expect(fast, 1)) {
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

namespace hdlab_mxfp4_large_m {
namespace {
// Group only live local routes into 16-row tiles. A warp owns a contiguous
// interval of slot IDs. Its private histogram supplies stable within-warp
// ranks; the second pass combines the eight histograms in input order.
namespace mid_m {
constexpr int bm = 16, warps = 8, threads = warps * 32;
constexpr int max_experts = threads, max_pairs = 192 * 8;
// A populated expert costs at most bm-1 padding rows. No empty expert gets a tile.
constexpr int tile_capacity(int pairs, int experts) {
    return (pairs + (bm - 1) * (experts < pairs ? experts : pairs)) / bm;
}
constexpr size_t metadata_bytes(int tiles) {
    return (sizeof(int) * (1 + tiles * (1 + bm)) + 15) & ~size_t(15);
}

__global__ __launch_bounds__(threads) void group_routes(
    const int* ids, const int* map, int pairs, int experts, int map_size,
    int* padded, int* tile_experts, int* sorted) {
    __shared__ int counts[warps][max_experts];
    __shared__ short local[max_pairs], rank[max_pairs];
    __shared__ int tile_base[max_experts], warp_sum[warps];
    const int t = threadIdx.x, lane = t % 32, warp = t / 32;
    for (int i = t; i < warps * max_experts; i += threads)
        counts[i / max_experts][i % max_experts] = 0;
    __syncthreads();

    const int rounds = (pairs + threads - 1) / threads;
    for (int i = 0; i < rounds; ++i) {
        const int slot = (warp * rounds + i) * 32 + lane;
        const int id = slot < pairs ? ids[slot] : -1;
        const int e = unsigned(id) < unsigned(map_size) ? map[id] : -1;
        const unsigned peers = __match_any_sync(0xffffffffu, e);
        if (slot < pairs) local[slot] = unsigned(e) < unsigned(experts) ? e : -1;
        if (unsigned(e) < unsigned(experts)) {
            const int leader = __ffs(peers) - 1;
            int base = 0;
            if (lane == leader) {
                base = counts[warp][e];
                counts[warp][e] = base + __popc(peers);
            }
            rank[slot] = __shfl_sync(peers, base, leader) + __popc(peers & ((1u << lane) - 1));
        }
        __syncwarp();
    }
    __syncthreads();

    int total = 0;
    #pragma unroll
    for (int w = 0; w < warps; ++w) {
        const int n = counts[w][t];
        counts[w][t] = total;
        total += n;
    }
    const int tiles = (total + bm - 1) / bm;
    int prefix = tiles;
    #pragma unroll
    for (int d = 1; d < 32; d *= 2) {
        int prev = __shfl_up_sync(0xffffffffu, prefix, d);
        if (lane >= d) prefix += prev;
    }
    if (lane == 31) warp_sum[warp] = prefix;
    __syncthreads();
    for (int w = 0; w < warp; ++w) prefix += warp_sum[w];
    const int first = prefix - tiles;
    tile_base[t] = first;
    if (t == threads - 1) *padded = prefix * bm;
    for (int b = first; b < prefix; ++b) tile_experts[b] = t;
    for (int r = first * bm + total; r < prefix * bm; ++r) sorted[r] = -1;
    __syncthreads();
    for (int i = 0; i < rounds; ++i) {
        const int slot = (warp * rounds + i) * 32 + lane;
        if (slot < pairs && local[slot] >= 0) {
            const int e = local[slot];
            sorted[tile_base[e] * bm + counts[warp][e] + rank[slot]] = slot;
        }
    }
}

// Four BK64 stages hold eight swizzled activation rows, four K16 weight
// slices for each N64 panel, and the two K32 scale groups for each panel.
struct alignas(16) SparseStage {
    uint16_t a[8][64];
    uint4 w[2][2][2][32];  // K32 stripe, panel, K16, lane
    uint8_t s[2][2][64];
};
constexpr int sparse_stages = 4;
constexpr int sparse_bytes = sparse_stages * sizeof(SparseStage);
using StripeReduction = float[2][2][8][64];
static_assert(AdaptiveTile<16>::shared_bytes >= sizeof(StripeReduction));
static_assert(sparse_bytes >= sizeof(StripeReduction));

template <int Byte>
__device__ __forceinline__ uint32_t broadcast_scale(uint32_t biased) {
    // Duplicate the selected exponent byte in two zero-extended halfwords.
    return __byte_perm(biased, 0, 0x4040 + Byte * 0x101) << 7;
}

template <bool Fast>
__device__ __forceinline__ void sparse_mma(uint4 v0, uint4 v1, uint2 scales,
                                           const uint32_t (&b)[4], float (&frag)[4][4]) {
    namespace decode = hdlab_mxfp4_small_m::small_m;
    if constexpr (Fast) {
        // All bytes are <=127. This packed addition cannot carry into a neighbor.
        scales.x += 0x7e7e7e7eu;
        scales.y += 0x7e7e7e7eu;
    }
    const uint32_t words[2][4] = {{v0.x, v0.y, v0.z, v0.w}, {v1.x, v1.y, v1.z, v1.w}};
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        const uint32_t pair = (j < 2 ? scales.x : scales.y) >> ((j & 1) * 8);
        const uint32_t sc0 = Fast ? broadcast_scale<0>(pair) : e8m0_bf16x2(pair & 255);
        const uint32_t sc1 = Fast ? broadcast_scale<2>(pair) : e8m0_bf16x2((pair >> 16) & 255);
        #pragma unroll
        for (int sub = 0; sub < 2; ++sub) {
            uint32_t a0, a1, a2, a3;
            const uint32_t w = words[sub][j];
            unpack_fp4_pairs<Fast>(w, sc0, sc1, a0, a2, a1, a3);
            decode::mma(frag[j], a0, a1, a2, a3, b[2 * sub], b[2 * sub + 1]);
        }
    }
}

// For <=8 live rows transpose the MMA: eight slot lanes share each packed
// weight load. Two warps split K into even/odd K32 stripes for each N64 panel.
template <bool Gate, bool Prealigned>
__device__ __forceinline__ void sparse_tile(
    const __nv_bfloat16* x, const uint4* w, const uint8_t* scales, __nv_bfloat16* out,
    const int* rows, int expert, int col, int n, int k, int topk,
    const float* weights, float limit, int pairs) {
    namespace decode = hdlab_mxfp4_small_m::small_m;
    const int t = threadIdx.x, panel = (t / 32) % 2, stripe = t / 64;
    const int lane = t & 31, nt = Gate ? col + panel * (n / 128) : 2 * col + panel;
    const int row = (t / 8) & 7, chunk = t % 8;
    const int slot = rows[row];
    const bool valid = Prealigned ? unsigned(slot) < unsigned(pairs) : slot >= 0;
    const size_t extent = size_t(n) * k;
    const auto a = x + size_t((valid ? slot : 0) / topk) * k + chunk * 8;
    const auto weight = w + expert * (extent / 32) + size_t(stripe) * n + nt * 32 + lane;
    const auto scale = scales + expert * (extent / 32) + size_t(stripe) * n + nt * 64 + (lane % 4) * 16;
    extern __shared__ uint8_t smem_raw[];
    auto stages = reinterpret_cast<SparseStage*>(smem_raw);
    const uint32_t adst = smem_u32(&stages[0].a[row][(chunk ^ row) * 8]);
    const uint32_t wdst = smem_u32(&stages[0].w[stripe][panel][0][lane]);
    const uint32_t sdst = smem_u32(&stages[0].s[stripe][panel][(lane % 4) * 16]);

    auto issue = [&](int stage, int kt) {
        const uint32_t off = stage * sizeof(SparseStage);
        if (t < 64) cp_async_cg_16(adst + off, a + kt * 64, valid ? 16 : 0);
        const uint4* wp = weight + size_t(kt) * 2 * n;
        cp_async_cg_16_full(wdst + off, wp);
        cp_async_cg_16_full(wdst + off + 32 * sizeof(uint4), wp + n / 2);
        if (lane < 4) cp_async_cg_16_full(sdst + off, scale + size_t(kt) * 2 * n);
    };
    const int nk = k / 64;
    #pragma unroll
    for (int st = 0; st < sparse_stages - 1; ++st) {
        if (st < nk) issue(st, st);
        cp_async_commit();
    }
    float frag[4][4] = {};
    auto consume = [&](int kt, int st) {
        cp_async_wait<sparse_stages - 2>();
        __syncthreads();
        if (kt + 3 < nk) issue((st + 3) % sparse_stages, kt + 3);
        cp_async_commit();
        const auto& stage = stages[st];
        // Matrix i supplies eight routed rows at K = stripe*32 + i*8.
        const int r = lane & 7, c = (stripe * 4 + lane / 8) ^ r;
        uint32_t b[4];
        ldmatrix_x4(b[0], b[1], b[2], b[3], smem_u32(&stage.a[r][c * 8]));
        const uint2 sc = *reinterpret_cast<const uint2*>(&stage.s[stripe][panel][(lane / 4) * 8]);
        const uint4 v0 = stage.w[stripe][panel][0][lane], v1 = stage.w[stripe][panel][1][lane];
        if (__all_sync(0xffffffffu, ((sc.x | sc.y) & 0x80808080u) == 0)) {
            sparse_mma<true>(v0, v1, sc, b, frag);
        } else {
            sparse_mma<false>(v0, v1, sc, b, frag);
        }
    };
    int kt = 0;
    for (; kt + 4 <= nk; kt += 4) {
        #pragma unroll
        for (int st = 0; st < 4; ++st) consume(kt + st, st);
    }
    #pragma unroll
    for (int st = 0; st < 3; ++st)
        if (kt + st < nk) consume(kt + st, st);
    cp_async_wait<0>();
    __syncthreads();  // every warp has finished reading before the stripe reduction reuses the ring
    auto& red = *reinterpret_cast<StripeReduction*>(smem_raw);
    decode::store_fragment(red[stripe][panel], frag);
    __syncthreads();
    constexpr int width = Gate ? 64 : 128;
    for (int i = t; i < 8 * width / 2; i += 128) {
        const int row = i / (width / 2), c = (i % (width / 2)) * 2;
        const int dst = rows[row];
        if (Prealigned ? unsigned(dst) >= unsigned(pairs) : dst < 0) continue;
        const int swizzled = (c % 64) ^ ((row / 2) * 8);
        auto load = [&](int side) {
            const float2 a = *reinterpret_cast<const float2*>(&red[0][side][row][swizzled]);
            const float2 b = *reinterpret_cast<const float2*>(&red[1][side][row][swizzled]);
            return make_float2(a.x + b.x, a.y + b.y);
        };
        const float2 ab = load(c / 64);
        uint32_t v;
        if constexpr (Gate) {
            const float2 up = load(1);
            v = swiglu_pair(pack_bf16x2(ab.x, ab.y), pack_bf16x2(up.x, up.y), limit);
        } else {
            const float weight = weights[dst];
            v = marlin_output_pair(ab.x, ab.y, pack_bf16x2(weight, weight), true);
        }
        *reinterpret_cast<uint32_t*>(out + size_t(dst) * (Gate ? n / 2 : n) + col * width + c) = v;
    }
}

// Each CTA owns one possible row tile and column pair. Only the GPU-built
// live prefix issues copies or MMAs. Independent CTAs let the SM scheduler
// fill the tail as soon as a previous job finishes.
template <bool Gate, bool Prealigned>
__global__ __launch_bounds__(AdaptiveTile<bm>::threads, AdaptiveTile<bm>::min_ctas) void grouped(
    const __nv_bfloat16* x, const uint4* w, const uint8_t* scales, __nv_bfloat16* out,
    const int* padded, const int* experts, const int* sorted, const float* weights,
    int m, int n, int k, int topk, float limit, int alignment, int local_experts) {
    int block = blockIdx.y;
    const int col = blockIdx.x, stride = Prealigned ? alignment : bm;
    const int live = Prealigned ? min(*padded, int(gridDim.y) * stride) : *padded;
    if (block * stride >= live) return;
    if constexpr (Prealigned) {
        if (stride == 8) {
            const int even_blocks = (live + 8) / 16;
            block = block < even_blocks ? 2 * block : 2 * (block - even_blocks) + 1;
        }
    }
    const int offset = block * stride;
    const int expert = experts[block], pairs = m * topk;
    const int* rows = sorted + offset;
    bool sparse;
    if constexpr (Prealigned) {
        if (unsigned(expert) >= unsigned(local_experts)) return;
        if (stride == 8) {
            // Pair an even block with its odd neighbor only within one
            // expert. A block at an expert boundary can stand on its own.
            const bool odd = block & 1;
            if (odd && experts[block - 1] == expert) return;
            sparse = odd || offset + 8 >= live || experts[block + 1] != expert;
        } else {
            sparse = unsigned(rows[8]) >= unsigned(pairs);
        }
    } else {
        sparse = rows[8] < 0;
    }
    if (sparse) {
        sparse_tile<Gate, Prealigned>(x, w, scales, out, rows, expert, col, n, k,
                                      topk, weights, limit, pairs);
    } else {
        adaptive16_tile<bm, Gate>(x, w, scales, out, rows, 0, col, expert,
                                  weights, m, n, k, topk, !Gate, limit);
    }
}

// HDLAB_SM80_MID_M_BM32=1 widens the dense tile of a hot expert to 32 rows, so
// two 16-row MMA tiles share each packed weight copy and each dequantized
// fragment. A row keeps the arithmetic of grouped(): one FP32 chain per K32
// stripe, the two stripes added, then the same BF16 epilogue.
using WideTile = AdaptiveTile<32>;
constexpr int wide_bm = 32;
constexpr int narrow_smem = std::max(AdaptiveTile<bm>::shared_bytes, sparse_bytes);
constexpr int wide_smem = std::max(WideTile::shared_bytes, narrow_smem);
static_assert(WideTile::threads == AdaptiveTile<bm>::threads && WideTile::min_ctas == AdaptiveTile<bm>::min_ctas);

// Blocks of one expert are adjacent. The number of earlier blocks in that run
// places a block within a wide tile. Lane i inspects the block i + 1 places
// back, so every warp of every CTA derives the same count without shared state.
__device__ __forceinline__ int run_rank(const int* experts, int block, int expert) {
    const int lane = threadIdx.x % 32;
    int rank = 0;
    for (int probe = block - 1 - lane;; probe -= 32) {
        const bool same = probe >= 0 && experts[probe] == expert;
        const unsigned differs = ~__ballot_sync(0xffffffffu, same);
        if (differs) return rank + __ffs(differs) - 1;
        rank += 32;
    }
}

// The wide schedule cuts each run of same-expert blocks into consecutive tiles
// of up to 32 rows, counted from the start of the run. Returns the rows of the
// tile that `block` leads, or 0 when an earlier block of the run covers it. A
// tile ends with its run or with the live prefix, so no later block is read.
__device__ __forceinline__ int wide_rows(const int* experts, int block, int expert, int stride, int live) {
    const int span = wide_bm / stride;
    if (run_rank(experts, block, expert) % span) return 0;
    int blocks = 1;
    while (blocks < span && (block + blocks) * stride < live && experts[block + blocks] == expert)
        ++blocks;
    return blocks * stride;
}

// The first block of a wide tile computes all of its rows and the blocks it
// absorbs exit at once. Tiles of at most 16 rows keep the sparse and 16-row
// paths of grouped().
template <bool Gate, bool Prealigned>
__global__ __launch_bounds__(WideTile::threads, WideTile::min_ctas) void grouped_wide(
    const __nv_bfloat16* x, const uint4* w, const uint8_t* scales, __nv_bfloat16* out,
    const int* padded, const int* experts, const int* sorted, const float* weights,
    int m, int n, int k, int topk, float limit, int alignment, int local_experts) {
    const int block = blockIdx.y, col = blockIdx.x, stride = Prealigned ? alignment : bm;
    const int live = Prealigned ? min(*padded, int(gridDim.y) * stride) : *padded;
    if (block * stride >= live) return;
    const int expert = experts[block], pairs = m * topk;
    if constexpr (Prealigned) {
        if (unsigned(expert) >= unsigned(local_experts)) return;
    }
    const int tile_rows = wide_rows(experts, block, expert, stride, live);
    if (!tile_rows) return;
    const int* rows = sorted + block * stride;
    if (tile_rows > bm) {
        adaptive16_tile<wide_bm, Gate>(x, w, scales, out, rows, 0, col, expert,
                                       weights, m, n, k, topk, !Gate, limit, tile_rows);
        return;
    }
    bool sparse = tile_rows < bm;
    if (stride == bm) {
        if constexpr (Prealigned) sparse = unsigned(rows[8]) >= unsigned(pairs);
        else sparse = rows[8] < 0;
    }
    if (sparse) {
        sparse_tile<Gate, Prealigned>(x, w, scales, out, rows, expert, col, n, k,
                                      topk, weights, limit, pairs);
    } else {
        adaptive16_tile<bm, Gate>(x, w, scales, out, rows, 0, col, expert,
                                  weights, m, n, k, topk, !Gate, limit);
    }
}

// The environment is read once per process. A test can force either choice.
std::atomic<int> wide_override{-1};  // negative follows the environment

bool wide_requested() {
    static const bool enabled = [] {
        const char* value = std::getenv("HDLAB_SM80_MID_M_BM32");
        return value && std::strcmp(value, "1") == 0;
    }();
    const int forced = wide_override.load(std::memory_order_relaxed);
    return forced < 0 ? enabled : forced != 0;
}

template <typename Kernel>
int resident_ctas(Kernel kernel, int smem) {
    int ctas = 0;
    if (cudaOccupancyMaxActiveBlocksPerMultiprocessor(&ctas, kernel, WideTile::threads, smem) != cudaSuccess) {
        cudaGetLastError();
        return 0;
    }
    return ctas;
}

// Registers limit grouped() to four CTAs per SM. Four wide CTAs fit the
// 164 KiB of shared memory of an SM80 SM but not the 100 KiB of SM86 or SM89.
// A device that would lose occupancy keeps grouped().
template <bool Prealigned>
bool wide_tiles() {
    if (!wide_requested()) return false;
    static std::atomic<int> verdict[16]{};  // 0 unknown, 1 wide, 2 narrow
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) {
        cudaGetLastError();  // grouped() needs no device query.
        return false;
    }
    const bool cached = unsigned(dev) < 16;
    int state = cached ? verdict[dev].load(std::memory_order_relaxed) : 0;
    if (!state) {
        const int narrow = std::min(resident_ctas(grouped<true, Prealigned>, narrow_smem),
                                    resident_ctas(grouped<false, Prealigned>, narrow_smem));
        const int wide = std::min(resident_ctas(grouped_wide<true, Prealigned>, wide_smem),
                                  resident_ctas(grouped_wide<false, Prealigned>, wide_smem));
        if (!narrow || !wide) return false;  // A failed query is retried next time.
        state = wide >= narrow ? 1 : 2;
        if (cached) verdict[dev].store(state, std::memory_order_relaxed);
    }
    return state == 1;
}

template <bool Prealigned>
int project(const void* x, const void* w13, const void* s13, const void* w2, const void* s2,
            const float* weights, void* out, __nv_bfloat16* mid, const int* padded,
            const int* tile_experts, const int* sorted, int tiles, int alignment, int experts,
            int m, int topk, int hidden, int inter, float limit, int clear_nonlocal, cudaStream_t stream) {
    const int pairs = m * topk;
    const bool wide = wide_tiles<Prealigned>();
    const int smem = wide ? wide_smem : narrow_smem;
    const auto gate = wide ? grouped_wide<true, Prealigned> : grouped<true, Prealigned>;
    const auto down = wide ? grouped_wide<false, Prealigned> : grouped<false, Prealigned>;
    gate<<<dim3(inter / 64, tiles), 128, smem, stream>>>(
        static_cast<const __nv_bfloat16*>(x), static_cast<const uint4*>(w13),
        static_cast<const uint8_t*>(s13), mid, padded, tile_experts, sorted, nullptr,
        m, 2 * inter, hidden, topk, limit, alignment, experts);
    cudaError_t rc = cudaGetLastError();
    if (rc != cudaSuccess) return int(rc);
    if (clear_nonlocal) {
        rc = cudaMemsetAsync(out, 0, size_t(pairs) * hidden * sizeof(__nv_bfloat16), stream);
        if (rc != cudaSuccess) return int(rc);
    }
    down<<<dim3(hidden / 128, tiles), 128, smem, stream>>>(
        mid, static_cast<const uint4*>(w2), static_cast<const uint8_t*>(s2),
        static_cast<__nv_bfloat16*>(out), padded, tile_experts, sorted, weights,
        pairs, hidden, inter, 1, 0.0f, alignment, experts);
    return int(cudaGetLastError());
}
}  // namespace mid_m
}  // namespace

extern "C" {
// Workspace contains a tile count, local expert IDs, sorted slot IDs and BF16
// [M * topk, inter]. No padding or split-K partials in the activation matrix.
size_t sm80_mxfp4_moe_mid_m_workspace_bytes(int max_m, int topk, int num_local_experts,
                                            int hidden, int inter) {
    if (max_m < 16 || max_m > 192 || topk < 1 || topk > 8 ||
        num_local_experts < 1 || num_local_experts > mid_m::max_experts ||
        hidden != 5120 || inter < 64 || inter % 64 || inter > INT32_MAX / 4)
        return 0;
    const int pairs = max_m * topk;
    const int tiles = mid_m::tile_capacity(pairs, num_local_experts);
    if (int64_t(tiles) * (inter / 64) > INT32_MAX) return 0;
    return mid_m::metadata_bytes(tiles) + size_t(pairs) * inter * sizeof(__nv_bfloat16);
}

// clear_nonlocal=0 leaves off-rank slots untouched. The consumer must mask
// them with the same expert map and routing IDs on every replay.
int sm80_mxfp4_moe_mid_m_v2(
    const void* x, const void* w13, const void* s13, const void* w2, const void* s2,
    const int* ids, const int* map, const float* weights, void* out, void* workspace,
    size_t workspace_bytes, int m, int topk, int experts, int map_size, int hidden,
    int inter, float limit, int clear_nonlocal, cudaStream_t stream) {
    const size_t need = sm80_mxfp4_moe_mid_m_workspace_bytes(m, topk, experts, hidden, inter);
    if ((clear_nonlocal != 0 && clear_nonlocal != 1) || !need || workspace_bytes < need ||
        map_size < 1 || !x || !w13 || !s13 || !w2 || !s2 || !ids || !map || !weights || !out || !workspace)
        return int(cudaErrorInvalidValue);
    const uintptr_t vec = uintptr_t(x) | uintptr_t(w13) | uintptr_t(s13) | uintptr_t(w2) |
                          uintptr_t(s2) | uintptr_t(out) | uintptr_t(workspace);
    if ((vec & 15) || ((uintptr_t(ids) | uintptr_t(map) | uintptr_t(weights)) & 3))
        return int(cudaErrorInvalidValue);

    const int pairs = m * topk, tiles = mid_m::tile_capacity(pairs, experts);
    auto padded = static_cast<int*>(workspace);
    auto tile_experts = padded + 1;
    auto sorted = tile_experts + tiles;
    auto mid = reinterpret_cast<__nv_bfloat16*>(
        static_cast<uint8_t*>(workspace) + mid_m::metadata_bytes(tiles));
    mid_m::group_routes<<<1, mid_m::threads, 0, stream>>>(
        ids, map, pairs, experts, map_size, padded, tile_experts, sorted);
    cudaError_t rc = cudaGetLastError();
    if (rc != cudaSuccess) return int(rc);
    return mid_m::project<false>(x, w13, s13, w2, s2, weights, out, mid, padded, tile_experts, sorted,
                                 tiles, 16, experts, m, topk, hidden, inter, limit, clear_nonlocal, stream);
}

// The production router supplies contiguous blocks in local-expert order.
// Each live slot appears once. Padding slots contain m*topk. capacity is the
// number of complete blocks addressable in BOTH sorted and tile_experts.
int sm80_mxfp4_moe_mid_m_aligned(
    const void* x, const void* w13, const void* s13, const void* w2, const void* s2,
    const int* sorted, const int* tile_experts, const float* weights, void* out, void* workspace,
    size_t workspace_bytes, int m, int topk, int experts, int capacity, int hidden,
    int inter, float limit, int clear_nonlocal, const int* padded, int alignment, cudaStream_t stream) {
    const size_t need = sm80_mxfp4_moe_mid_m_workspace_bytes(m, topk, experts, hidden, inter);
    if (!need || workspace_bytes < need || capacity < 1 || (alignment != 8 && alignment != 16) ||
        (clear_nonlocal != 0 && clear_nonlocal != 1) || !x || !w13 || !s13 || !w2 || !s2 ||
        !sorted || !tile_experts || !weights || !out || !workspace || !padded)
        return int(cudaErrorInvalidValue);
    const uintptr_t vec = uintptr_t(x) | uintptr_t(w13) | uintptr_t(s13) | uintptr_t(w2) |
                          uintptr_t(s2) | uintptr_t(out) | uintptr_t(workspace);
    if ((vec & 15) || ((uintptr_t(sorted) | uintptr_t(tile_experts) | uintptr_t(weights) | uintptr_t(padded)) & 3))
        return int(cudaErrorInvalidValue);
    const int pairs = m * topk;
    const int max_tiles = (pairs + (alignment - 1) * min(pairs, experts)) / alignment;
    return mid_m::project<true>(x, w13, s13, w2, s2, weights, out, static_cast<__nv_bfloat16*>(workspace),
                                padded, tile_experts, sorted, min(capacity, max_tiles), alignment, experts,
                                m, topk, hidden, inter, limit, clear_nonlocal, stream);
}

// The original ABI always zeroes nonlocal slots.
int sm80_mxfp4_moe_mid_m(
    const void* x, const void* w13, const void* s13, const void* w2, const void* s2,
    const int* ids, const int* map, const float* weights, void* out, void* workspace,
    size_t workspace_bytes, int m, int topk, int experts, int map_size, int hidden,
    int inter, float limit, cudaStream_t stream) {
    return sm80_mxfp4_moe_mid_m_v2(x, w13, s13, w2, s2, ids, map, weights, out, workspace,
                                   workspace_bytes, m, topk, experts, map_size, hidden, inter,
                                   limit, 1, stream);
}

// Test and benchmark control for HDLAB_SM80_MID_M_BM32. 0 or 1 forces the tile
// choice of later launches in this process, a negative value restores the
// environment setting and any other value only queries. Captured graphs keep
// the kernels they captured. Returns a mask of the entry points whose launches
// on the current device now use 32-row tiles: 1 for the aligned entry point,
// 2 for sm80_mxfp4_moe_mid_m_v2 and sm80_mxfp4_moe_mid_m.
int sm80_mxfp4_moe_mid_m_bm32(int mode) {
    if (mode <= 1) mid_m::wide_override.store(mode < 0 ? -1 : mode, std::memory_order_relaxed);
    return int(mid_m::wide_tiles<true>()) | int(mid_m::wide_tiles<false>()) << 1;
}

}  // extern "C"
}  // namespace hdlab_mxfp4_large_m
