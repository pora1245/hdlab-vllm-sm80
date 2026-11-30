// SPDX-License-Identifier: Apache-2.0
// Clean-room SM80+ Sparse MLA kernels (prefill H=16 D=512 + decode 8-warp FP8-KV + SWA).

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>
#include <atomic>
#include <type_traits>
#include "sm80_common.cuh"

// ===========================================================================
// Part 1: mla_sm80.cu
// ===========================================================================
namespace hdlab_mla_prefill {

namespace {

__device__ __forceinline__ void mla_mma_m16n8k16_bf16(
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

__device__ __forceinline__ void mla_ldmatrix_x4(
    uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, uint32_t smem_addr) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
        : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
        : "r"(smem_addr));
#endif
}

__device__ __forceinline__ void mla_ldmatrix_x4_trans(
    uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, uint32_t smem_addr) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];\n"
        : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
        : "r"(smem_addr));
#endif
}

// 16 B global -> SMEM copies; src_in_bytes == 0 zero-fills the destination without touching gmem_ptr.
// Two flavours because they hit different SM80 limits (measured on a 108-SM GA100, L2-resident source):
//   .cg (L1 bypass): ~28 GB/s per SM, slows concurrent ldmatrix + MMA work by only ~1.2x.
//   .ca (L1 path)  : ~47 GB/s per SM, but nearly serializes with concurrent ldmatrix (unified L1/SMEM).
__device__ __forceinline__ void mla_cp_async_16_cg(uint32_t smem_addr, const void* gmem_ptr, int src_in_bytes) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile(
        "cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
        :: "r"(smem_addr), "l"(gmem_ptr), "r"(src_in_bytes));
#endif
}

__device__ __forceinline__ void mla_cp_async_16_ca(uint32_t smem_addr, const void* gmem_ptr, int src_in_bytes) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile(
        "cp.async.ca.shared.global [%0], [%1], 16, %2;\n"
        :: "r"(smem_addr), "l"(gmem_ptr), "r"(src_in_bytes));
#endif
}

__device__ __forceinline__ void mla_cp_async_4_ca(uint32_t smem_addr, const void* gmem_ptr) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile(
        "cp.async.ca.shared.global [%0], [%1], 4;\n"
        :: "r"(smem_addr), "l"(gmem_ptr));
#endif
}

__device__ __forceinline__ void mla_cp_async_commit() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("cp.async.commit_group;\n" ::: "memory");
#endif
}

template <int N_WAIT>
__device__ __forceinline__ void mla_cp_async_wait() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("cp.async.wait_group %0;\n" :: "n"(N_WAIT) : "memory");
#endif
}

__device__ __forceinline__ uint32_t pack_bf16x2(float a, float b) {
    __nv_bfloat162 v = __floats2bfloat162_rn(a, b);
    return *reinterpret_cast<const uint32_t*>(&v);
}

// ---------------------------------------------------------------------------------------------------
// SMEM layout (72,192 B = 70.5 KiB -> 2 CTAs/SM on SM80):
//   [2 x KV stage: 32 rows x 1040 B] [s_p: 2 split-K halves x 16 heads x 40 float] [cos|sin row: 128 float]
//
// Skewed rows: row r of a [ROWS, 512] bf16 tile starts at r * 1040 B (1024 + one 16 B chunk). Eight
// consecutive rows at one chunk index land in eight different 16 B bank groups, so every ldmatrix 8x8
// (plain or .trans) is bank-conflict free - and, unlike an XOR swizzle, the address is LINEAR: a per-lane
// base register + a compile-time immediate, i.e. zero integer math per ldmatrix / cp.async in the tile loop.
//
// Why this shape (all measured on the 108-SM card, ~1.45 GHz):
//   * The SM serves ONE 128 B SMEM matrix per cycle (ldmatrix.x4 = 4 cycles) while its tensor cores take one
//     m16n8k16 every 2 cycles, so SMEM reads - not MMAs - bound the compute. Q therefore lives in REGISTERS
//     (64 A-fragment regs per thread) instead of being re-read from SMEM for every tile, and K is loaded as
//     two B operands per ldmatrix.x4: 32 ldmatrix per warp-tile instead of 80.
//   * Dropping Q from SMEM is also what pays for the second KV stage: tile t+1 is gathered while tile t runs
//     QK^T + softmax + PV. BK stays 32 (BK = 16 double-buffered was slower than single-buffered BK = 32:
//     twice the barriers / softmax bookkeeping per key and no gather win, the gather is bandwidth- not
//     latency-bound).
//   * The gather alternates rows between cp.async.cg and cp.async.ca (see above); all-.cg is path-limited,
//     all-.ca stalls the ldmatrix stream.
// ---------------------------------------------------------------------------------------------------
static constexpr int MLA_RS = 1040;                            // skewed SMEM row stride (bytes)
static constexpr int MLA_BK = 32;                              // keys per tile
static constexpr int MLA_SP_STRIDE = 40;                       // 32 keys + 8 float pad -> 2 lanes/bank (float2 minimum)
static constexpr int MLA_SP_HALF = 16 * MLA_SP_STRIDE;         // floats per split-K half
static constexpr int MLA_STAGE_BYTES = MLA_BK * MLA_RS;        // 33,280 B per KV stage
static constexpr int MLA_SP_BYTES = 2 * MLA_SP_HALF * 4;       //  5,120 B
static constexpr int MLA_SCS_FLOATS = 128;                     // max rope_head_dim
static constexpr int MLA_SMEM_BYTES = 2 * MLA_STAGE_BYTES + MLA_SP_BYTES + MLA_SCS_FLOATS * 4;   // 72,192 B

// Issue the cp.async gather of one 32-key tile and return its 32-bit validity mask.
// `slot` holds, per lane, the tile's slot index (lane i <-> key i, -1 beyond kv_len), so validity is one
// ballot kept in a register (no SMEM s_valid -> nothing for the next tile's gather to overwrite). Warp w
// gathers rows [8w, 8w+8): 16 cp.async per thread, every instruction = 512 contiguous bytes of one KV row.
// `g_lane_s` = destination stage + 8*w rows + 16*lane.
__device__ __forceinline__ uint32_t mla_issue_kv_tile(
    const uint8_t* __restrict__ kv_lane_b, int slot, int num_kv, uint32_t kv_stride_b, uint32_t g_lane_s, int wid) {
    const uint32_t vmask = __ballot_sync(0xffffffffu, static_cast<uint32_t>(slot) < static_cast<uint32_t>(num_kv));
    #pragma unroll
    for (int r = 0; r < 8; ++r) {
        const int s = __shfl_sync(0xffffffffu, slot, wid * 8 + r);
        const bool ok = static_cast<uint32_t>(s) < static_cast<uint32_t>(num_kv);
        const uint8_t* src = kv_lane_b + static_cast<uint64_t>(static_cast<uint32_t>(ok ? s : 0)) * kv_stride_b;
        const int nbytes = ok ? 16 : 0;
        if (r & 1) {
            mla_cp_async_16_ca(g_lane_s + r * MLA_RS, src, nbytes);
            mla_cp_async_16_ca(g_lane_s + r * MLA_RS + 512, src + 512, nbytes);
        } else {
            mla_cp_async_16_cg(g_lane_s + r * MLA_RS, src, nbytes);
            mla_cp_async_16_cg(g_lane_s + r * MLA_RS + 512, src + 512, nbytes);
        }
    }
    return vmask;
}

// FUSE_INV_ROPE = true additionally applies the inverse GPT-J RoPE to dims [512 - rope_head_dim, 512) in
// the epilogue (bit-identical NoPE dims, no extra pass over the [T, H, 512] output).
template <bool FUSE_INV_ROPE>
__global__ __launch_bounds__(128, 2) void sparse_mla_prefill_h16_d512_kernel(
    const uint16_t* __restrict__ q_ptr,        // [num_queries, 16, 512]
    const uint16_t* __restrict__ kv_ptr,       // [num_kv, 512]
    const int32_t* __restrict__ indices_ptr,   // [nnz]
    const int32_t* __restrict__ indptr_ptr,    // [num_queries + 1]
    const float* __restrict__ attn_sink_ptr,   // [16] or nullptr
    const void* __restrict__ positions_ptr,    // [num_queries] int64 / int32   (FUSE_INV_ROPE only)
    const float* __restrict__ cos_sin_ptr,     // [max_pos, rope_head_dim]      (FUSE_INV_ROPE only)
    uint16_t* __restrict__ out_ptr,            // [num_queries, 16, 512]
    int64_t q_stride_t,
    int64_t q_stride_h,
    int64_t kv_stride_n,
    int64_t out_stride_t,
    int64_t out_stride_h,
    int64_t cos_sin_stride,
    int num_heads,
    int num_kv,
    int rope_head_dim,
    int pos_is_i32,
    float scale,
    int has_attn_sink,
    int out_vec16) {
    // 16-byte aligned base: every cp.async 16 B destination / ldmatrix row and the float2 accesses into s_p
    // sit at multiples of 16 B / 8 B from smem_raw.
    extern __shared__ __align__(16) uint8_t smem_raw[];
    const uint32_t skv_base = static_cast<uint32_t>(__cvta_generic_to_shared(smem_raw));   // stage 0 | stage 1
    float* s_p = reinterpret_cast<float*>(smem_raw + 2 * MLA_STAGE_BYTES);                 // [2][16][MLA_SP_STRIDE]
    float* s_cs = s_p + 2 * MLA_SP_HALF;                                                   // [MLA_SCS_FLOATS]

    const int q_idx = blockIdx.x;
    const int tid = threadIdx.x;
    const int wid = tid >> 5;   // 0..3
    const int lane = tid & 31;
    const int gid = lane >> 2;  // 0..7
    const int tid_g = lane & 3; // 0..3

    // Inverse-RoPE position: read now (warp 3 only) so the load is long done when the last tile iteration
    // fetches the cos|sin row; pos < 0 skips both the fetch and the rotation.
    int64_t rope_pos = -1;
    if (FUSE_INV_ROPE) {
        if (wid == 3) {
            rope_pos = pos_is_i32
                ? static_cast<int64_t>(reinterpret_cast<const int32_t*>(positions_ptr)[q_idx])
                : reinterpret_cast<const int64_t*>(positions_ptr)[q_idx];
        }
    }

    const int kv_start = indptr_ptr[q_idx];
    const int kv_len = indptr_ptr[q_idx + 1] - kv_start;
    const int32_t* idx_lane = indices_ptr + kv_start + lane;
    const int num_tiles = (kv_len + MLA_BK - 1) >> 5;

    // Per-lane SMEM bases (everything inside the tile loop is base + immediate).
    const int mat = lane >> 3;
    const int a_row = (lane & 7) + ((mat & 1) << 3);   // A-operand / V.trans lane row (0..15)
    const int a_ch = (mat >> 1);                       // A-operand / V.trans lane chunk (0..1)
    const int kh = wid >> 1;                           // QK^T: warps {0,1} -> keys 0..15, warps {2,3} -> keys 16..31
    const int dh = wid & 1;                            //       even warp -> dims 0..255, odd warp -> dims 256..511
    // K as two B operands per ldmatrix.x4: {keys 16kh+0..7 | chunk c, c+1}, {keys 16kh+8..15 | chunk c, c+1}
    const uint32_t k_lane0 = skv_base + (kh * 16 + (lane & 7) + ((lane >> 4) << 3)) * MLA_RS + (dh * 32 + ((lane >> 3) & 1)) * 16;
    const uint32_t v_lane0 = skv_base + a_row * MLA_RS + (wid * 16 + a_ch) * 16;
    const uint32_t g_lane0 = skv_base + (wid * 8) * MLA_RS + lane * 16;       // gather destination in stage 0
    const uint8_t* kv_lane = reinterpret_cast<const uint8_t*>(kv_ptr) + lane * 16;
    const uint32_t kv_stride_b = static_cast<uint32_t>(kv_stride_n) * 2u;     // host: 0 <= kv_stride_n < 2^30
    // (num_kv is clamped to >= 0 by the host, so the unsigned "slot < num_kv" tests reject negative slots.)

    // ---- Prologue: Q (-> stage 1 rows 0..15) and KV tile 0 (-> stage 0) are issued together, ONE wait for
    // both. Slots are read one tile ahead (lane i <-> key i) so the index load never sits in the tile chain.
    int slot_nxt = -1;
    uint32_t vmask;
    {
        int slot_cur = -1;
        if (lane < kv_len) slot_cur = idx_lane[0];
        if (lane < kv_len - MLA_BK) slot_nxt = idx_lane[MLA_BK];
        // Q[q_idx, 0..15, 0..511]: 1024 chunks / 128 threads = 8 cp.async/thread, 512 contiguous bytes per instr
        const uint32_t dst = skv_base + MLA_STAGE_BYTES + (tid >> 6) * MLA_RS + (tid & 63) * 16;
        const uint16_t* q_src = q_ptr + (int64_t)q_idx * q_stride_t + (int64_t)(tid >> 6) * q_stride_h + ((tid & 63) << 3);
        #pragma unroll
        for (int step = 0; step < 8; ++step) {
            mla_cp_async_16_ca(dst + step * 2 * MLA_RS, q_src + (int64_t)(step * 2) * q_stride_h,
                               (((tid >> 6) + step * 2) < num_heads) ? 16 : 0);
        }
        // kv_len <= 0: every slot is -1 -> an all-invalid (zero-filled) tile and vmask == 0.
        vmask = mla_issue_kv_tile(kv_lane, slot_cur, num_kv, kv_stride_b, g_lane0, wid);
    }
    mla_cp_async_commit();
    mla_cp_async_wait<0>();
    __syncthreads();

    // Q A-fragments for this warp's 256 dims -> 64 registers; the tile loop never reads Q from SMEM.
    uint32_t qf[16][4];
    {
        const uint32_t q_lane_s = skv_base + MLA_STAGE_BYTES + a_row * MLA_RS + (dh * 32 + a_ch) * 16;
        #pragma unroll
        for (int i = 0; i < 16; ++i) {
            mla_ldmatrix_x4(qf[i][0], qf[i][1], qf[i][2], qf[i][3], q_lane_s + i * 32);
        }
    }
    __syncthreads();   // every warp holds its Q fragments -> stage 1 may be overwritten by tile 1

    // Per-warp accumulators O_w[16, 128] = 16 n8-tiles x 4 floats = 64 float regs
    float o_acc[16][4];
    #pragma unroll
    for (int j = 0; j < 16; ++j) {
        o_acc[j][0] = 0.f; o_acc[j][1] = 0.f; o_acc[j][2] = 0.f; o_acc[j][3] = 0.f;
    }

    const float NEG_LARGE = -3.4028234663852886e38f;
    float m_lo = NEG_LARGE, m_hi = NEG_LARGE;
    float l_lo = 0.f, l_hi = 0.f;
    const bool h_lo = gid < num_heads;
    const bool h_hi = (gid + 8) < num_heads;
    // Split-K masking: the dims-half-0 warp stores NEG_LARGE for a masked score, the dims-half-1 warp stores 0,
    // so (half0 + half1) is exactly NEG_LARGE for masked entries and the softmax never looks at the mask.
    const float mask_fill = dh ? 0.f : NEG_LARGE;
    float* sp_w = s_p + dh * MLA_SP_HALF + gid * MLA_SP_STRIDE + kh * 16 + tid_g * 2;   // QK^T partial store
    const float* sp_r = s_p + gid * MLA_SP_STRIDE + tid_g * 2;                          // softmax loads
    const int key_sh = kh * 16 + tid_g * 2;
    const uint32_t scs_lane = skv_base + 2 * MLA_STAGE_BYTES + MLA_SP_BYTES + lane * 4;      // cos|sin staging (warp 3)

    for (int tile = 0; tile < num_tiles; ++tile) {
        const uint32_t stage_cur = static_cast<uint32_t>(tile & 1) * MLA_STAGE_BYTES;
        // ---- Prefetch tile+1 into the other stage: it overlaps this tile's QK^T + softmax + PV. Every thread
        // finished reading that stage (PV of tile-1, or the Q fragment load) before the __syncthreads() that
        // closed the previous iteration / the prologue -> no WAR hazard. ----
        uint32_t vmask_nxt = 0u;
        if (tile + 1 < num_tiles) {
            const int slot_use = slot_nxt;
            slot_nxt = -1;
            if (lane < kv_len - (tile + 2) * MLA_BK) slot_nxt = idx_lane[(tile + 2) * MLA_BK];   // slots of tile+2
            vmask_nxt = mla_issue_kv_tile(kv_lane, slot_use, num_kv, kv_stride_b,
                                          g_lane0 + (MLA_STAGE_BYTES - stage_cur), wid);
        } else if (FUSE_INV_ROPE) {
            // Last tile: nothing left to prefetch, so this group carries the cos|sin row of the query's
            // position -> s_cs instead (4 B copies: cache rows are only float-aligned). Its latency hides
            // behind the last tile's compute.
            if (wid == 3 && rope_pos >= 0) {
                const float* cs = cos_sin_ptr + rope_pos * cos_sin_stride;
                #pragma unroll
                for (int i = 0; i < MLA_SCS_FLOATS / 32; ++i) {
                    if (i * 32 + lane < rope_head_dim) mla_cp_async_4_ca(scs_lane + i * 128, cs + i * 32 + lane);
                }
            }
        }
        mla_cp_async_commit();

        // ---- Phase 1: QK^T split-K: this warp = Q[16 heads, 256 dims] @ K[16 keys, 256 dims]^T (32 MMAs).
        // One ldmatrix.x4 feeds TWO MMAs (two 8-key B operands) and the A operand comes from registers. The
        // MMAs are dealt onto 4 independent FP32 accumulator sets (an m16n8k16 result is ~27 cycles away, the
        // tensor core accepts one every 8), added once at the end. ----
        const uint32_t k_lane = k_lane0 + stage_cur;
        float acc[2][2][4];
        #pragma unroll
        for (int g = 0; g < 2; ++g) {
            #pragma unroll
            for (int c = 0; c < 2; ++c) { acc[g][c][0] = 0.f; acc[g][c][1] = 0.f; acc[g][c][2] = 0.f; acc[g][c][3] = 0.f; }
        }
        #pragma unroll
        for (int i = 0; i < 16; ++i) {
            uint32_t k0, k1, k2, k3;
            mla_ldmatrix_x4(k0, k1, k2, k3, k_lane + i * 32);
            mla_mma_m16n8k16_bf16(acc[0][i & 1][0], acc[0][i & 1][1], acc[0][i & 1][2], acc[0][i & 1][3],
                                  qf[i][0], qf[i][1], qf[i][2], qf[i][3], k0, k1);
            mla_mma_m16n8k16_bf16(acc[1][i & 1][0], acc[1][i & 1][1], acc[1][i & 1][2], acc[1][i & 1][3],
                                  qf[i][0], qf[i][1], qf[i][2], qf[i][3], k2, k3);
        }
        // Scaled partial scores -> s_p[dh][16][MLA_SP_STRIDE] (float2: 2 lanes/bank minimum).
        {
            const uint32_t vb = vmask >> key_sh;
            #pragma unroll
            for (int g = 0; g < 2; ++g) {
                const bool v0 = ((vb >> (g * 8)) & 1u) != 0u;
                const bool v1 = ((vb >> (g * 8)) & 2u) != 0u;
                const float s0 = (acc[g][0][0] + acc[g][1][0]) * scale;
                const float s1 = (acc[g][0][1] + acc[g][1][1]) * scale;
                const float s2 = (acc[g][0][2] + acc[g][1][2]) * scale;
                const float s3 = (acc[g][0][3] + acc[g][1][3]) * scale;
                *reinterpret_cast<float2*>(sp_w + g * 8) =
                    make_float2((h_lo && v0) ? s0 : mask_fill, (h_lo && v1) ? s1 : mask_fill);
                *reinterpret_cast<float2*>(sp_w + g * 8 + 8 * MLA_SP_STRIDE) =
                    make_float2((h_hi && v0) ? s2 : mask_fill, (h_hi && v1) ? s3 : mask_fill);
            }
        }
        __syncthreads();

        // ---- Phase 2: Online Softmax in registers (sum the two split-K halves; 16 float2 loads/thread) ----
        float sc[4][4];
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float2 lo0 = *reinterpret_cast<const float2*>(sp_r + j * 8);
            const float2 lo1 = *reinterpret_cast<const float2*>(sp_r + j * 8 + MLA_SP_HALF);
            const float2 hi0 = *reinterpret_cast<const float2*>(sp_r + j * 8 + 8 * MLA_SP_STRIDE);
            const float2 hi1 = *reinterpret_cast<const float2*>(sp_r + j * 8 + 8 * MLA_SP_STRIDE + MLA_SP_HALF);
            sc[j][0] = lo0.x + lo1.x; sc[j][1] = lo0.y + lo1.y;
            sc[j][2] = hi0.x + hi1.x; sc[j][3] = hi0.y + hi1.y;
        }
        float mb_lo = fmaxf(fmaxf(fmaxf(sc[0][0], sc[0][1]), fmaxf(sc[1][0], sc[1][1])),
                            fmaxf(fmaxf(sc[2][0], sc[2][1]), fmaxf(sc[3][0], sc[3][1])));
        float mb_hi = fmaxf(fmaxf(fmaxf(sc[0][2], sc[0][3]), fmaxf(sc[1][2], sc[1][3])),
                            fmaxf(fmaxf(sc[2][2], sc[2][3]), fmaxf(sc[3][2], sc[3][3])));
        mb_lo = fmaxf(mb_lo, __shfl_xor_sync(0xffffffffu, mb_lo, 1));
        mb_lo = fmaxf(mb_lo, __shfl_xor_sync(0xffffffffu, mb_lo, 2));
        mb_hi = fmaxf(mb_hi, __shfl_xor_sync(0xffffffffu, mb_hi, 1));
        mb_hi = fmaxf(mb_hi, __shfl_xor_sync(0xffffffffu, mb_hi, 2));

        const float m_new_lo = fmaxf(m_lo, mb_lo);
        const float m_new_hi = fmaxf(m_hi, mb_hi);
        // alpha needs no "row was empty" select: an empty row has o_acc == 0 and l == 0, so any finite alpha
        // (exp(0) = 1 while it stays empty, exp(-huge) = 0 when it becomes live) leaves both at 0.
        const float alpha_lo = __expf(m_lo - m_new_lo);
        const float alpha_hi = __expf(m_hi - m_new_hi);
        // A still-empty row (no valid key so far) must give p == 0 although score == max == NEG_LARGE:
        // subtract +LARGE instead of the max there (-> exp(-inf) == 0). One select per head, not per score.
        const float msub_lo = (m_new_lo > NEG_LARGE * 0.5f) ? m_new_lo : -NEG_LARGE;
        const float msub_hi = (m_new_hi > NEG_LARGE * 0.5f) ? m_new_hi : -NEG_LARGE;

        float l_add_lo = 0.f, l_add_hi = 0.f;
        float p_f[4][4];
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            p_f[j][0] = __expf(sc[j][0] - msub_lo);
            p_f[j][1] = __expf(sc[j][1] - msub_lo);
            p_f[j][2] = __expf(sc[j][2] - msub_hi);
            p_f[j][3] = __expf(sc[j][3] - msub_hi);
            l_add_lo += p_f[j][0] + p_f[j][1];
            l_add_hi += p_f[j][2] + p_f[j][3];
        }
        l_add_lo += __shfl_xor_sync(0xffffffffu, l_add_lo, 1);
        l_add_lo += __shfl_xor_sync(0xffffffffu, l_add_lo, 2);
        l_add_hi += __shfl_xor_sync(0xffffffffu, l_add_hi, 1);
        l_add_hi += __shfl_xor_sync(0xffffffffu, l_add_hi, 2);

        l_lo = l_lo * alpha_lo + l_add_lo;
        l_hi = l_hi * alpha_hi + l_add_hi;
        m_lo = m_new_lo;
        m_hi = m_new_hi;

        #pragma unroll
        for (int j = 0; j < 16; ++j) {
            o_acc[j][0] *= alpha_lo;
            o_acc[j][1] *= alpha_lo;
            o_acc[j][2] *= alpha_hi;
            o_acc[j][3] *= alpha_hi;
        }

        const uint32_t pa0 = pack_bf16x2(p_f[0][0], p_f[0][1]);
        const uint32_t pa1 = pack_bf16x2(p_f[0][2], p_f[0][3]);
        const uint32_t pa2 = pack_bf16x2(p_f[1][0], p_f[1][1]);
        const uint32_t pa3 = pack_bf16x2(p_f[1][2], p_f[1][3]);
        const uint32_t pb0 = pack_bf16x2(p_f[2][0], p_f[2][1]);
        const uint32_t pb1 = pack_bf16x2(p_f[2][2], p_f[2][3]);
        const uint32_t pb2 = pack_bf16x2(p_f[3][0], p_f[3][1]);
        const uint32_t pb3 = pack_bf16x2(p_f[3][2], p_f[3][3]);

        // ---- Phase 3: PV (warp w owns 128 dims = chunks [16w, 16w+16)). Keys 0..15 first, then keys 16..31:
        // the two MMAs that hit one accumulator are 16 MMAs apart (no read-after-write stall). ----
        const uint32_t v_lane = v_lane0 + stage_cur;
        #pragma unroll
        for (int dp = 0; dp < 8; ++dp) {
            uint32_t v00, v01, v10, v11;
            mla_ldmatrix_x4_trans(v00, v01, v10, v11, v_lane + dp * 32);
            mla_mma_m16n8k16_bf16(o_acc[dp * 2 + 0][0], o_acc[dp * 2 + 0][1],
                                  o_acc[dp * 2 + 0][2], o_acc[dp * 2 + 0][3],
                                  pa0, pa1, pa2, pa3, v00, v01);
            mla_mma_m16n8k16_bf16(o_acc[dp * 2 + 1][0], o_acc[dp * 2 + 1][1],
                                  o_acc[dp * 2 + 1][2], o_acc[dp * 2 + 1][3],
                                  pa0, pa1, pa2, pa3, v10, v11);
        }
        #pragma unroll
        for (int dp = 0; dp < 8; ++dp) {
            uint32_t v20, v21, v30, v31;
            mla_ldmatrix_x4_trans(v20, v21, v30, v31, v_lane + dp * 32 + 16 * MLA_RS);
            mla_mma_m16n8k16_bf16(o_acc[dp * 2 + 0][0], o_acc[dp * 2 + 0][1],
                                  o_acc[dp * 2 + 0][2], o_acc[dp * 2 + 0][3],
                                  pb0, pb1, pb2, pb3, v20, v21);
            mla_mma_m16n8k16_bf16(o_acc[dp * 2 + 1][0], o_acc[dp * 2 + 1][1],
                                  o_acc[dp * 2 + 1][2], o_acc[dp * 2 + 1][3],
                                  pb0, pb1, pb2, pb3, v30, v31);
        }

        // Tile+1 has landed (own copies) and is visible to every warp; this barrier also closes all reads of
        // s_p and of the current stage, which the next iteration's prefetch overwrites.
        mla_cp_async_wait<0>();
        __syncthreads();
        vmask = vmask_nxt;
    }

    // Final normalization + optional attn_sink
    float inv_lo = 0.f, inv_hi = 0.f;
    if (has_attn_sink) {
        float sink_lo = h_lo ? attn_sink_ptr[gid] : NEG_LARGE;
        float sink_hi = h_hi ? attn_sink_ptr[gid + 8] : NEG_LARGE;
        float mf_lo = fmaxf(m_lo, sink_lo);
        float mf_hi = fmaxf(m_hi, sink_hi);
        float a_lo = (m_lo > NEG_LARGE * 0.5f) ? __expf(m_lo - mf_lo) : 0.f;
        float a_hi = (m_hi > NEG_LARGE * 0.5f) ? __expf(m_hi - mf_hi) : 0.f;
        float lf_lo = l_lo * a_lo + (h_lo ? __expf(sink_lo - mf_lo) : 0.f);
        float lf_hi = l_hi * a_hi + (h_hi ? __expf(sink_hi - mf_hi) : 0.f);
        inv_lo = (lf_lo > 0.f) ? (a_lo / fmaxf(lf_lo, 1.0e-30f)) : 0.f;
        inv_hi = (lf_hi > 0.f) ? (a_hi / fmaxf(lf_hi, 1.0e-30f)) : 0.f;
    } else {
        inv_lo = (l_lo > 0.f) ? (1.0f / fmaxf(l_lo, 1.0e-30f)) : 0.f;
        inv_hi = (l_hi > 0.f) ? (1.0f / fmaxf(l_hi, 1.0e-30f)) : 0.f;
    }
    #pragma unroll
    for (int j = 0; j < 16; ++j) {
        o_acc[j][0] *= inv_lo; o_acc[j][1] *= inv_lo;
        o_acc[j][2] *= inv_hi; o_acc[j][3] *= inv_hi;
    }

    if (FUSE_INV_ROPE) {
        // Inverse GPT-J RoPE on dims [512 - rope_head_dim, 512): all inside warp 3 (dims 384..511), and each
        // (even, odd) pair already sits in ONE thread: (o_acc[j][0], o_acc[j][1]) for head gid and
        // (o_acc[j][2], o_acc[j][3]) for head gid + 8. pos < 0 -> identity (no cache row is touched).
        if (wid == 3 && rope_pos >= 0) {
            if (num_tiles <= 0) {         // no tile iteration fetched the cos|sin row
                const float* cs = cos_sin_ptr + rope_pos * cos_sin_stride;
                #pragma unroll
                for (int i = 0; i < MLA_SCS_FLOATS / 32; ++i) {
                    if (i * 32 + lane < rope_head_dim) mla_cp_async_4_ca(scs_lane + i * 128, cs + i * 32 + lane);
                }
                mla_cp_async_commit();
                mla_cp_async_wait<0>();
            }
            const int half = rope_head_dim >> 1;
            const int nope_w = 128 - rope_head_dim;          // first RoPE column inside warp 3
            #pragma unroll
            for (int j = 0; j < 16; ++j) {
                if (j * 8 + 8 > nope_w) {                    // warp-uniform: n8-tile j holds >= 1 RoPE column
                    const int rel = j * 8 + tid_g * 2 - nope_w;
                    const bool rot = rel >= 0;
                    const int k = rot ? (rel >> 1) : 0;
                    const float c = rot ? s_cs[k] : 1.0f;
                    const float s = rot ? s_cs[half + k] : 0.0f;
                    const float a_l = o_acc[j][0], b_l = o_acc[j][1];
                    const float a_h = o_acc[j][2], b_h = o_acc[j][3];
                    o_acc[j][0] = a_l * c + b_l * s;
                    o_acc[j][1] = b_l * c - a_l * s;
                    o_acc[j][2] = a_h * c + b_h * s;
                    o_acc[j][3] = b_h * c - a_h * s;
                }
            }
        }
    }

    if (out_vec16) {
        // Per-thread 4 B stores (8 rows x 16 B per instruction) cost ~4x the time of whole-row stores for the
        // same bytes, so transpose through SMEM first: every thread drops its 32 bf16 pairs into a [16][512]
        // staging tile (KV stage 0 is free now; skewed rows -> conflict-free), then warp w streams rows
        // [4w, 4w+4) out with 16 B per lane = 512 contiguous bytes per store instruction.
        {
            uint32_t* st_lo = reinterpret_cast<uint32_t*>(smem_raw + gid * MLA_RS + (wid * 128 + tid_g * 2) * 2);
            uint32_t* st_hi = reinterpret_cast<uint32_t*>(smem_raw + (gid + 8) * MLA_RS + (wid * 128 + tid_g * 2) * 2);
            #pragma unroll
            for (int j = 0; j < 16; ++j) {
                st_lo[j * 4] = pack_bf16x2(o_acc[j][0], o_acc[j][1]);
                st_hi[j * 4] = pack_bf16x2(o_acc[j][2], o_acc[j][3]);
            }
        }
        __syncthreads();
        const uint8_t* st_lane = smem_raw + (wid * 4) * MLA_RS + lane * 16;
        uint16_t* out_lane = out_ptr + (int64_t)q_idx * out_stride_t + (int64_t)(wid * 4) * out_stride_h + lane * 8;
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            if (wid * 4 + r < num_heads) {
                const uint4 a = *reinterpret_cast<const uint4*>(st_lane + r * MLA_RS);
                const uint4 b = *reinterpret_cast<const uint4*>(st_lane + r * MLA_RS + 512);
                uint16_t* orow = out_lane + (int64_t)r * out_stride_h;
                *reinterpret_cast<uint4*>(orow) = a;
                *reinterpret_cast<uint4*>(orow + 256) = b;
            }
        }
        return;
    }
    // Output rows that are only 4 B aligned: per-thread uint32_t stores.
    uint16_t* out_base = out_ptr + (int64_t)q_idx * out_stride_t + wid * 128;
    if (h_lo) {
        uint16_t* row_lo = out_base + (int64_t)gid * out_stride_h;
        #pragma unroll
        for (int j = 0; j < 16; ++j) {
            int col = j * 8 + tid_g * 2;
            *reinterpret_cast<uint32_t*>(row_lo + col) = pack_bf16x2(o_acc[j][0], o_acc[j][1]);
        }
    }
    if (h_hi) {
        uint16_t* row_hi = out_base + (int64_t)(gid + 8) * out_stride_h;
        #pragma unroll
        for (int j = 0; j < 16; ++j) {
            int col = j * 8 + tid_g * 2;
            *reinterpret_cast<uint32_t*>(row_hi + col) = pack_bf16x2(o_acc[j][2], o_acc[j][3]);
        }
    }
}

// Per-device one-time opt-in to > 48 KiB dynamic SMEM (+ 100% SMEM carveout so 2 CTAs fit per SM).
// cudaFuncSetAttribute applies to ONE kernel symbol in the current device's context, so the "done" state is
// one bit per device ordinal PER template instantiation (the function-local static below is instantiated
// once for <false> and once for <true>). Lock-free and safe for concurrent host threads; a bit is set only
// after the mandatory attribute call succeeded - a failed call is retried on the next launch.
// Device ordinals >= 64 are not cached and simply re-apply the (idempotent) attributes each time.
template <bool FUSE_INV_ROPE>
static int mla_ensure_dynamic_smem(int smem_bytes) {
    static std::atomic<uint64_t> configured_mask{0};
    int dev = -1;
    if (cudaGetDevice(&dev) != cudaSuccess) {
        (void)cudaGetLastError();
        return -2;
    }
    const uint64_t bit = (dev >= 0 && dev < 64) ? (1ULL << dev) : 0ULL;
    if ((configured_mask.load(std::memory_order_acquire) & bit) != 0ULL) return 0;
    if (cudaFuncSetAttribute(
            sparse_mla_prefill_h16_d512_kernel<FUSE_INV_ROPE>,
            cudaFuncAttributeMaxDynamicSharedMemorySize,
            smem_bytes) != cudaSuccess) {
        (void)cudaGetLastError();  // clear the sticky error so it is not blamed on a later launch
        return -2;
    }
    // The carveout is only an occupancy hint: a refusal must not disable the kernel.
    if (cudaFuncSetAttribute(
            sparse_mla_prefill_h16_d512_kernel<FUSE_INV_ROPE>,
            cudaFuncAttributePreferredSharedMemoryCarveout,
            100) != cudaSuccess) {
        (void)cudaGetLastError();
    }
    if (bit != 0ULL) configured_mask.fetch_or(bit, std::memory_order_release);
    return 0;
}

// Shared argument validation of both entry points.
static bool mla_prefill_args_ok(
    const void* q_ptr, const void* kv_ptr, int num_kv, const void* indices_ptr, const void* indptr_ptr, const void* attn_sink_ptr,
    int has_attn_sink, const void* out_ptr,
    int64_t q_stride_t, int64_t q_stride_h, int64_t kv_stride_n,
    int64_t out_stride_t, int64_t out_stride_h, int num_queries, int num_heads) {
    if (num_queries <= 0 || num_heads <= 0 || num_heads > 16) return false;
    // Every query reads its Q row, two indptr entries and writes its output row. KV and indices may
    // be empty (no query has a key), and empty tensors may report a null base pointer.
    if ((num_kv > 0 && kv_ptr == nullptr) ||
        ((reinterpret_cast<uintptr_t>(indices_ptr) | reinterpret_cast<uintptr_t>(indptr_ptr) |
          reinterpret_cast<uintptr_t>(attn_sink_ptr)) & 3u) != 0 ||
        q_stride_t < 0 || q_stride_h < 0 || out_stride_t < 0 || out_stride_h < 0 ||
        q_ptr == nullptr || indptr_ptr == nullptr || out_ptr == nullptr ||
        (has_attn_sink && attn_sink_ptr == nullptr)) {
        return false;
    }
    // cp.async requires 16B-aligned Q/KV row addresses and uint32_t stores require 4B-aligned output rows.
    if (((reinterpret_cast<uintptr_t>(q_ptr) & 15u) != 0u) ||
        ((reinterpret_cast<uintptr_t>(kv_ptr) & 15u) != 0u) ||
        ((reinterpret_cast<uintptr_t>(out_ptr) & 3u) != 0u) ||
        ((q_stride_t & 7) != 0) || ((q_stride_h & 7) != 0) || ((kv_stride_n & 7) != 0) ||
        ((out_stride_t & 1) != 0) || ((out_stride_h & 1) != 0)) {
        return false;
    }
    // The kernel forms KV row offsets as slot (u32) x row bytes (u32).
    if (kv_stride_n < 0 || kv_stride_n > 0x3fffffff) return false;
    return true;
}

// 16B-aligned output rows take the staged whole-row store path, anything else the 4 B fallback.
static int mla_out_vec16(const void* out_ptr, int64_t out_stride_t, int64_t out_stride_h) {
    return (((reinterpret_cast<uintptr_t>(out_ptr) & 15u) == 0u) &&
            ((out_stride_t & 7) == 0) && ((out_stride_h & 7) == 0)) ? 1 : 0;
}

}  // namespace

extern "C" int hdlab_sparse_mla_prefill_h16_d512(
    const void* q_ptr,
    const void* kv_ptr,
    const void* indices_ptr,
    const void* indptr_ptr,
    const void* attn_sink_ptr,
    void* out_ptr,
    int64_t q_stride_t,
    int64_t q_stride_h,
    int64_t kv_stride_n,
    int64_t out_stride_t,
    int64_t out_stride_h,
    int num_queries,
    int num_heads,
    int num_kv,
    float scale,
    int has_attn_sink,
    void* stream_ptr) {
    if (!mla_prefill_args_ok(q_ptr, kv_ptr, num_kv, indices_ptr, indptr_ptr, attn_sink_ptr, has_attn_sink, out_ptr,
                             q_stride_t, q_stride_h, kv_stride_n,
                             out_stride_t, out_stride_h, num_queries, num_heads)) {
        return -1;
    }
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    if (mla_ensure_dynamic_smem<false>(MLA_SMEM_BYTES) != 0) return -2;
    sparse_mla_prefill_h16_d512_kernel<false><<<num_queries, 128, MLA_SMEM_BYTES, stream>>>(
        reinterpret_cast<const uint16_t*>(q_ptr),
        reinterpret_cast<const uint16_t*>(kv_ptr),
        reinterpret_cast<const int32_t*>(indices_ptr),
        reinterpret_cast<const int32_t*>(indptr_ptr),
        reinterpret_cast<const float*>(attn_sink_ptr),
        nullptr, nullptr,
        reinterpret_cast<uint16_t*>(out_ptr),
        q_stride_t, q_stride_h, kv_stride_n, out_stride_t, out_stride_h, 0,
        num_heads, num_kv > 0 ? num_kv : 0, 0, 0, scale, has_attn_sink,
        mla_out_vec16(out_ptr, out_stride_t, out_stride_h));
    return (cudaGetLastError() == cudaSuccess) ? 0 : -2;
}

// Same attention, with the inverse GPT-J RoPE of vLLM's _fused_inverse_rope_gptj folded into the epilogue:
//   NoPE dims [0, 512 - rope_head_dim) are stored unchanged; for k in [0, rope_head_dim / 2), with
//   (a, b) = out[.., NOPE + 2k], out[.., NOPE + 2k + 1] and cos|sin = cos_sin_cache[pos][k], [HALF + k]:
//       out_even = a * cos + b * sin,   out_odd = b * cos - a * sin
// The rotation runs on the FP32 accumulators (one BF16 rounding instead of two). positions[t] < 0 leaves
// row t unrotated. Returns -1 for an unsupported rope_head_dim (must be even, 2..128) or bad pointers.
extern "C" int hdlab_sparse_mla_prefill_h16_d512_inv_rope(
    const void* q_ptr,
    const void* kv_ptr,
    const void* indices_ptr,
    const void* indptr_ptr,
    const void* attn_sink_ptr,
    const void* positions_ptr,      // [num_queries] int64 (or int32 if pos_is_i32 = 1)
    const void* cos_sin_cache_ptr,  // [max_pos, rope_head_dim] float32, row = [cos(HALF) | sin(HALF)]
    void* out_ptr,
    int64_t q_stride_t,
    int64_t q_stride_h,
    int64_t kv_stride_n,
    int64_t out_stride_t,
    int64_t out_stride_h,
    int64_t cos_sin_stride,         // cos_sin_cache.stride(0) in floats (typically 64)
    int num_queries,
    int num_heads,
    int num_kv,
    int rope_head_dim,              // DeepSeek-V4.1: 64 (dims 448..511)
    int pos_is_i32,                 // 0 -> int64_t positions, 1 -> int32_t positions
    float scale,
    int has_attn_sink,
    void* stream_ptr) {
    if (!mla_prefill_args_ok(q_ptr, kv_ptr, num_kv, indices_ptr, indptr_ptr, attn_sink_ptr, has_attn_sink, out_ptr,
                             q_stride_t, q_stride_h, kv_stride_n,
                             out_stride_t, out_stride_h, num_queries, num_heads)) {
        return -1;
    }
    if (rope_head_dim < 2 || rope_head_dim > MLA_SCS_FLOATS || cos_sin_stride < rope_head_dim || (rope_head_dim & 1) != 0 ||
        positions_ptr == nullptr || cos_sin_cache_ptr == nullptr ||
        ((reinterpret_cast<uintptr_t>(cos_sin_cache_ptr) & 3u) != 0u) ||
        ((reinterpret_cast<uintptr_t>(positions_ptr) & (pos_is_i32 ? 3u : 7u)) != 0u)) {
        return -1;
    }
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    if (mla_ensure_dynamic_smem<true>(MLA_SMEM_BYTES) != 0) return -2;
    sparse_mla_prefill_h16_d512_kernel<true><<<num_queries, 128, MLA_SMEM_BYTES, stream>>>(
        reinterpret_cast<const uint16_t*>(q_ptr),
        reinterpret_cast<const uint16_t*>(kv_ptr),
        reinterpret_cast<const int32_t*>(indices_ptr),
        reinterpret_cast<const int32_t*>(indptr_ptr),
        reinterpret_cast<const float*>(attn_sink_ptr),
        positions_ptr,
        reinterpret_cast<const float*>(cos_sin_cache_ptr),
        reinterpret_cast<uint16_t*>(out_ptr),
        q_stride_t, q_stride_h, kv_stride_n, out_stride_t, out_stride_h, cos_sin_stride,
        num_heads, num_kv > 0 ? num_kv : 0, rope_head_dim, pos_is_i32 ? 1 : 0, scale, has_attn_sink,
        mla_out_vec16(out_ptr, out_stride_t, out_stride_h));
    return (cudaGetLastError() == cudaSuccess) ? 0 : -2;
}

}  // namespace hdlab_mla_prefill

// ===========================================================================
// Part 2: mla_decode_sm80.cu
// ===========================================================================
namespace hdlab_mla_decode {

namespace {

// ---------------------------------------------------------------------------
// SM80 PTX Intrinsics
// ---------------------------------------------------------------------------
__device__ __forceinline__ void mladec_mma_m16n8k16_bf16(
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

__device__ __forceinline__ void mladec_ldmatrix_x4(
    uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, uint32_t smem_addr) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
        : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
        : "r"(smem_addr));
#endif
}

__device__ __forceinline__ void mladec_ldmatrix_x2(
    uint32_t& r0, uint32_t& r1, uint32_t smem_addr) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0, %1}, [%2];\n"
        : "=r"(r0), "=r"(r1)
        : "r"(smem_addr));
#endif
}

__device__ __forceinline__ void mladec_ldmatrix_x4_trans(
    uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, uint32_t smem_addr) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];\n"
        : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
        : "r"(smem_addr));
#endif
}

__device__ __forceinline__ void mladec_st_shared_v4(uint32_t smem_addr, uint4 v) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile(
        "st.shared.v4.u32 [%0], {%1, %2, %3, %4};\n"
        :: "r"(smem_addr), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w));
#endif
}

__device__ __forceinline__ uint32_t mladec_lop3_ea(uint32_t a, uint32_t b, uint32_t c) {
    uint32_t r;
    asm("lop3.b32 %0, %1, %2, %3, 0xEA;" : "=r"(r) : "r"(a), "r"(b), "r"(c));
    return r;
}

__device__ __forceinline__ float mladec_mul_rn_f32_noftz(float a, float b) {
    float r;
    asm("mul.rn.f32 %0, %1, %2;" : "=f"(r) : "f"(a), "f"(b));
    return r;
}

// 16-byte-chunk swizzle of a [32 rows x 64 chunks] BF16 tile.
//   * ldmatrix: 8 consecutive rows of one chunk land in 8 distinct 4-bank groups (row & 7 XOR).
//   * gather stores: 8 consecutive lanes write chunks {2c} (then {2c+1}) of one row; folding
//     bit 3 of the chunk into bit 0 makes those 8 chunks hit 8 distinct bank groups as well.
__device__ __forceinline__ uint32_t mladec_swz512(int row, int ch64) {
    return (uint32_t)(((row << 6) | (ch64 ^ (row & 7) ^ ((ch64 >> 3) & 1))) << 4);
}

__device__ __forceinline__ uint32_t mladec_pack_bf16x2(float a, float b) {
    __nv_bfloat162 v = __floats2bfloat162_rn(a, b);
    return *reinterpret_cast<const uint32_t*>(&v);
}

// ---------------------------------------------------------------------------
// Fast Non-FTZ FP32-Pipe FP8-E4M3FN x UE8M0 -> BF16x2 Dequantization
// ---------------------------------------------------------------------------
__device__ __forceinline__ void mladec_dequant_fp8x4_fast(
    uint32_t w, float sc, uint32_t& out_lo, uint32_t& out_hi) {
    const uint32_t s = w & 0x80808080u;
    const float f0 = mladec_mul_rn_f32_noftz(__uint_as_float(mladec_lop3_ea(w << 20, 0x07F00000u, s << 24)), sc);
    const float f1 = mladec_mul_rn_f32_noftz(__uint_as_float(mladec_lop3_ea(w << 12, 0x07F00000u, (s & 0x00008000u) << 16)), sc);
    const float f2 = mladec_mul_rn_f32_noftz(__uint_as_float(mladec_lop3_ea(w << 4,  0x07F00000u, (s & 0x00800000u) << 8)), sc);
    const float f3 = mladec_mul_rn_f32_noftz(__uint_as_float(mladec_lop3_ea(w >> 4,  0x07F00000u, s & 0x80000000u)), sc);
    out_lo = __byte_perm(__float_as_uint(f0), __float_as_uint(f1), 0x7632u);
    out_hi = __byte_perm(__float_as_uint(f2), __float_as_uint(f3), 0x7632u);
}

__device__ __forceinline__ uint32_t mladec_mask_fp8_nan4(uint32_t w) {
    if ((w & 0x0000007Fu) == 0x0000007Fu) w &= 0xFFFFFF00u;
    if ((w & 0x00007F00u) == 0x00007F00u) w &= 0xFFFF00FFu;
    if ((w & 0x007F0000u) == 0x007F0000u) w &= 0xFF00FFFFu;
    if ((w & 0x7F000000u) == 0x7F000000u) w &= 0x00FFFFFFu;
    return w;
}

__device__ __forceinline__ uint32_t mladec_mul_bf16x2_pow2(uint32_t p, float sc_hi) {
    const float f0 = mladec_mul_rn_f32_noftz(__uint_as_float(p << 16), sc_hi);
    const float f1 = mladec_mul_rn_f32_noftz(__uint_as_float(p & 0xFFFF0000u), sc_hi);
    return __byte_perm(__float_as_uint(f0), __float_as_uint(f1), 0x7632u);
}

__device__ __forceinline__ void mladec_dequant_16_fp8(
    uint4 raw, uint32_t e, uint4& o0, uint4& o1) {
    const uint32_t any_nan = (
        ((raw.x & 0x7F7F7F7Fu) + 0x01010101u) |
        ((raw.y & 0x7F7F7F7Fu) + 0x01010101u) |
        ((raw.z & 0x7F7F7F7Fu) + 0x01010101u) |
        ((raw.w & 0x7F7F7F7Fu) + 0x01010101u)) & 0x80808080u;
    if (__builtin_expect(any_nan != 0u, 0)) {
        raw.x = mladec_mask_fp8_nan4(raw.x);
        raw.y = mladec_mask_fp8_nan4(raw.y);
        raw.z = mladec_mask_fp8_nan4(raw.z);
        raw.w = mladec_mask_fp8_nan4(raw.w);
    }

    // UE8M0 edge codes: e == 0 decodes to a zero scale (matches the BF16 reference decode),
    // e == 255 (NaN code) is scrubbed to zero.
    const float sc = __builtin_expect(e == 255u || e == 0u, 0)
        ? 0.0f
        : __uint_as_float(((e > 134u ? 134u : e) + 120u) << 23);

    mladec_dequant_fp8x4_fast(raw.x, sc, o0.x, o0.y);
    mladec_dequant_fp8x4_fast(raw.y, sc, o0.z, o0.w);
    mladec_dequant_fp8x4_fast(raw.z, sc, o1.x, o1.y);
    mladec_dequant_fp8x4_fast(raw.w, sc, o1.z, o1.w);

    if (__builtin_expect(e > 134u && e < 255u, 0)) {
        const float sc_hi = __uint_as_float((e - 7u) << 23);
        o0.x = mladec_mul_bf16x2_pow2(o0.x, sc_hi);
        o0.y = mladec_mul_bf16x2_pow2(o0.y, sc_hi);
        o0.z = mladec_mul_bf16x2_pow2(o0.z, sc_hi);
        o0.w = mladec_mul_bf16x2_pow2(o0.w, sc_hi);
        o1.x = mladec_mul_bf16x2_pow2(o1.x, sc_hi);
        o1.y = mladec_mul_bf16x2_pow2(o1.y, sc_hi);
        o1.z = mladec_mul_bf16x2_pow2(o1.z, sc_hi);
        o1.w = mladec_mul_bf16x2_pow2(o1.w, sc_hi);
    }
}

// ---------------------------------------------------------------------------
// Integer-only (SWAR) fast path: FP8-E4M3FN x UE8M0 -> BF16x2 in 8 integer ops / 4 bytes.
//
// For a normal FP8 byte b = s|eeee|mmm scaled by 2^(E-127) the BF16 pattern is exactly
//   (s << 15) | (((b & 0x7F) << 4) + ((E - 7) << 7))
// whenever 7 <= E <= 246 (the biased BF16 exponent e + E - 7 stays inside [1, 254]).
// Bytes that are zero/subnormal (eeee == 0) or NaN (0x7F / 0xFF) are detected with two
// carry tests per word and routed to the exact FP32-pipe path above.
// ---------------------------------------------------------------------------
__device__ __forceinline__ void mladec_swar_fp8x4(
    uint32_t w, uint32_t u, uint32_t c2, uint32_t& lo, uint32_t& hi) {
    // u = w & 0x7F7F7F7F (magnitude bytes).  Zero-extend byte pairs into 16-bit lanes,
    // multiply-add the exponent offset, then merge the sign bits picked by a second PRMT.
    const uint32_t x0 = __byte_perm(u, 0u, 0x4140u);  // [u0, 0, u1, 0]
    const uint32_t x1 = __byte_perm(u, 0u, 0x4342u);  // [u2, 0, u3, 0]
    const uint32_t s0 = __byte_perm(w, 0u, 0x1000u);  // b0 sign -> bit 15, b1 sign -> bit 31
    const uint32_t s1 = __byte_perm(w, 0u, 0x3222u);  // b2 sign -> bit 15, b3 sign -> bit 31
    lo = mladec_lop3_ea(s0, 0x80008000u, x0 * 16u + c2);
    hi = mladec_lop3_ea(s1, 0x80008000u, x1 * 16u + c2);
}

__device__ __forceinline__ void mladec_dequant_16_fp8_auto(uint4 raw, uint32_t e, uint4& o0, uint4& o1) {
    const uint32_t ux = raw.x & 0x7F7F7F7Fu;
    const uint32_t uy = raw.y & 0x7F7F7F7Fu;
    const uint32_t uz = raw.z & 0x7F7F7F7Fu;
    const uint32_t uw = raw.w & 0x7F7F7F7Fu;
    // Per byte: bit 7 of (u + 0x78) is set iff u >= 8 (normal); bit 7 of (u + 1) iff u == 0x7F (NaN).
    const uint32_t all_normal =
        (ux + 0x78787878u) & (uy + 0x78787878u) & (uz + 0x78787878u) & (uw + 0x78787878u);
    const uint32_t any_nan =
        (ux + 0x01010101u) | (uy + 0x01010101u) | (uz + 0x01010101u) | (uw + 0x01010101u);
    const uint32_t special = (~all_normal | any_nan) & 0x80808080u;
    if (__builtin_expect(special == 0u && (e - 7u) <= 239u, 1)) {
        const uint32_t c2 = ((e - 7u) << 7) * 0x00010001u;
        mladec_swar_fp8x4(raw.x, ux, c2, o0.x, o0.y);
        mladec_swar_fp8x4(raw.y, uy, c2, o0.z, o0.w);
        mladec_swar_fp8x4(raw.z, uz, c2, o1.x, o1.y);
        mladec_swar_fp8x4(raw.w, uw, c2, o1.z, o1.w);
    } else {
        mladec_dequant_16_fp8(raw, e, o0, o1);
    }
}

__device__ __forceinline__ uint32_t mladec_bf16x2_nan_bits(uint32_t p) {
    return (p & 0x7FFF7FFFu) + 0x007F007Fu;  // bit 15 / 31 set iff that lane is NaN
}

__device__ __forceinline__ uint32_t mladec_scrub_bf16x2_nan(uint32_t p) {
    uint32_t lo = p & 0xFFFFu;
    uint32_t hi = p >> 16;
    if ((lo & 0x7FFFu) > 0x7F80u) lo = 0u;
    if ((hi & 0x7FFFu) > 0x7F80u) hi = 0u;
    return lo | (hi << 16);
}

__device__ __forceinline__ void mladec_scrub_16_bf16(uint4& v) {
    const uint32_t any_nan =
        (mladec_bf16x2_nan_bits(v.x) | mladec_bf16x2_nan_bits(v.y) |
         mladec_bf16x2_nan_bits(v.z) | mladec_bf16x2_nan_bits(v.w)) & 0x80008000u;
    if (__builtin_expect(any_nan != 0u, 0)) {
        v.x = mladec_scrub_bf16x2_nan(v.x);
        v.y = mladec_scrub_bf16x2_nan(v.y);
        v.z = mladec_scrub_bf16x2_nan(v.z);
        v.w = mladec_scrub_bf16x2_nan(v.w);
    }
}

template <bool VEC16>
__device__ __forceinline__ uint4 mladec_load16(const uint8_t* ptr) {
    if constexpr (VEC16) {
        return __ldg(reinterpret_cast<const uint4*>(ptr));
    } else {
        const uint2 a = __ldg(reinterpret_cast<const uint2*>(ptr));
        const uint2 b = __ldg(reinterpret_cast<const uint2*>(ptr + 8));
        return make_uint4(a.x, a.y, b.x, b.y);
    }
}

__device__ __forceinline__ void mladec_divmod(int slot, int bs, int shift, int& blk, int& pos) {
    if (shift >= 0) {
        blk = slot >> shift;
        pos = slot & (bs - 1);
    } else {
        blk = slot / bs;
        pos = slot - blk * bs;
    }
}

static inline int mladec_pow2_shift(int x) {
    if (x <= 0 || (x & (x - 1)) != 0) return -1;
    int s = 0;
    while ((1 << s) < x) ++s;
    return s;
}

static constexpr int MLADEC_BK = 32;
static constexpr int MLADEC_SP_STRIDE = 40;
static constexpr int MLADEC_PBF16_STRIDE = 40;
static constexpr int MLADEC_SKV_BYTES = MLADEC_BK * 512 * 2;            // 32,768 B
static constexpr int MLADEC_SP_BYTES = 16 * MLADEC_SP_STRIDE * 4;       //  2,560 B per warp (x8 = 20,480 B)
static constexpr int MLADEC_PBF16_BYTES = 16 * MLADEC_PBF16_STRIDE * 2; //  1,280 B
// Total dynamic SMEM = 55,808 B (54.5 KiB -> 2 CTAs/SM). Q lives in registers.
static constexpr int MLADEC_SMEM_BYTES =
    MLADEC_SKV_BYTES + 8 * MLADEC_SP_BYTES + 2 * MLADEC_PBF16_BYTES;
static constexpr int64_t MLADEC_SPLIT_ACC_STRIDE = 16LL * 512LL;

static constexpr float MLADEC_NEG_LARGE = -3.4028234663852886e38f;
// Softmax reference slack.  0 keeps the classic invariant "the running-max key has P == 1.0
// exactly", which measurably lowers the BF16-P rounding error of the dominant key; the lazy
// machinery still skips the max reduction / O rescale on every tile whose max did not rise.
static constexpr float MLADEC_REF_SLACK = 0.0f;

// ---------------------------------------------------------------------------
// Fused inverse GPT-J RoPE (sm80_sparse_mla_decode_inv_rope)
// ---------------------------------------------------------------------------
// Dims [nope, 512) of every output row are rotated back with the cos|sin row of the query's position:
//   (a, b) = (out[nope + 2k], out[nope + 2k + 1]),  c = cos_sin[pos][k],  s = cos_sin[pos][half + k]
//   out_even = a * c + b * s,   out_odd = b * c - a * s          (k in [0, half), half = rope_dim / 2)
// It runs on the normalized FP32 values right before the one BF16 store of each path (single-split
// kernel epilogue, multi-split reducer), so there is no extra kernel and no extra pass over the output.
// The products are spelled out with __fmaf_rn / __fmul_rn so the rounding sequence is fixed (no
// contraction choice left to the compiler) and identical in both store paths:
//   out_even = fma(a, c, b * s),   out_odd = fma(b, c, -(a * s))
// which is the contraction the LLVM-based reference kernels emit for `a * cos + b * sin` /
// `b * cos - a * sin`.
//   unfused_rounding = 1: a, b are rounded to BF16 first, i.e. exactly what the unfused pipeline
//                         (BF16 attention output -> _fused_inverse_rope_gptj) computes, bit for bit.
//   unfused_rounding = 0: a, b stay FP32 (one BF16 rounding instead of two), the prefill epilogue's mode.
// positions[q] < 0 leaves row q unrotated (no cos|sin row is read).
struct MladecInvRope {
    const void* positions;   // [num_queries] int64 (pos_i32 = 0) or int32 (pos_i32 = 1)
    const float* cos_sin;    // [max_pos, cs_stride] fp32, row = cos[0..half) | sin[0..half)
    int64_t cs_stride;       // floats between consecutive positions
    int nope;                // 512 - rope_dim (even)
    int half;                // rope_dim / 2
    int pos_i32;
    int unfused_rounding;
};

__device__ __forceinline__ int64_t mladec_rope_pos(const MladecInvRope& r, int q_idx) {
    return r.pos_i32 ? static_cast<int64_t>(__ldg(reinterpret_cast<const int32_t*>(r.positions) + q_idx))
                     : static_cast<int64_t>(__ldg(reinterpret_cast<const long long*>(r.positions) + q_idx));
}

__device__ __forceinline__ float mladec_round_bf16(float x) {
    return __bfloat162float(__float2bfloat16_rn(x));
}

__device__ __forceinline__ void mladec_inv_rope_pair(float& a, float& b, float c, float s, int unfused_rounding) {
    if (unfused_rounding) {
        a = mladec_round_bf16(a);
        b = mladec_round_bf16(b);
    }
    const float e = __fmaf_rn(a, c, __fmul_rn(b, s));
    const float o = __fmaf_rn(b, c, -__fmul_rn(a, s));
    a = e;
    b = o;
}

// ---------------------------------------------------------------------------
// 8-Warp (256-Thread) Zero-Spill BK=32 TensorCore Decode Kernel
// ---------------------------------------------------------------------------
// EXACT_P = true : P is fed to the P@V MMA as two BF16 terms, P_hi = bf16(P) and
//                  P_lo = bf16(P - P_hi), so the BF16 rounding of the attention weights (~1.3e-3
//                  rel-L2 on uncorrelated keys) vanishes; only the BF16 output rounding remains.
// EXACT_P = false: P_hi only (single-BF16-P accuracy, 16 fewer MMAs per warp and tile).
// INV_ROPE (single-split only): fuse the inverse GPT-J RoPE into the BF16 epilogue store (see MladecInvRope).
template <bool SINGLE_SPLIT, bool HAS_EXTRA, bool VEC16, bool EXACT_P, bool INV_ROPE = false>
__global__ __launch_bounds__(256, 2) void sm80_sparse_mla_decode_8w_kernel(
    const uint16_t* __restrict__ q_ptr,
    const uint8_t* __restrict__ main_cache_ptr,
    const int32_t* __restrict__ main_indices_ptr,
    const int32_t* __restrict__ main_indptr_ptr,
    const uint8_t* __restrict__ extra_cache_ptr,
    const int32_t* __restrict__ extra_indices_ptr,
    const int32_t* __restrict__ extra_indptr_ptr,
    const float* __restrict__ attn_sink_ptr,
    uint16_t* __restrict__ out_ptr,
    float* __restrict__ part_m_ptr,
    float* __restrict__ part_l_ptr,
    float* __restrict__ part_acc_ptr,
    int64_t q_stride0, int64_t q_stride1,
    int64_t out_stride0, int64_t out_stride1,
    int64_t main_cache_stride0, int64_t extra_cache_stride0,
    int main_num_rows, int extra_num_rows,
    int main_block_size, int extra_block_size,
    int main_bs_shift, int extra_bs_shift,
    int num_heads, float scale, int has_attn_sink, int num_splits,
    MladecInvRope rope) {
    static_assert(SINGLE_SPLIT || !INV_ROPE, "multi-split inverse RoPE runs in the reducer");
    const int q_idx = static_cast<int>(blockIdx.x);
    const int split_id = SINGLE_SPLIT ? 0 : static_cast<int>(blockIdx.y);
    const int tid = static_cast<int>(threadIdx.x);
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int gid = lane >> 2;
    const int tid_g = lane & 3;

    const int main_start = main_indptr_ptr[q_idx];
    const int main_len = main_indptr_ptr[q_idx + 1] - main_start;
    int extra_start = 0, extra_len = 0;
    if constexpr (HAS_EXTRA) {
        extra_start = extra_indptr_ptr[q_idx];
        extra_len = extra_indptr_ptr[q_idx + 1] - extra_start;
    }
    const int total_len = main_len + extra_len;

    int k_lo = 0, k_hi = total_len;
    bool empty_split = false;
    if constexpr (!SINGLE_SPLIT) {
        const int raw_chunk = (total_len + num_splits - 1) / num_splits;
        k_lo = split_id * raw_chunk;
        k_hi = min(k_lo + raw_chunk, total_len);
        if (k_lo >= k_hi) {
            empty_split = true;
            if (tid < 16) {
                const int64_t pm_off = (static_cast<int64_t>(q_idx) * num_splits + split_id) * 16 + tid;
                part_m_ptr[pm_off] = MLADEC_NEG_LARGE;
                part_l_ptr[pm_off] = 0.0f;
            }
            return;
        }
    }

    extern __shared__ __align__(16) uint8_t smem_raw[];
    const uint32_t smem_base = static_cast<uint32_t>(__cvta_generic_to_shared(smem_raw));
    const uint32_t skv_base = smem_base;
    const uint32_t sp0_off = MLADEC_SKV_BYTES;
    // s_part[w] = partial scores (16 heads x 32 keys) contributed by warp w's 64-dim slice.
    float* s_part = reinterpret_cast<float*>(smem_raw + sp0_off);
    constexpr int SP_WARP_FLOATS = 16 * MLADEC_SP_STRIDE;
    uint16_t* s_P = reinterpret_cast<uint16_t*>(smem_raw + sp0_off + 8 * MLADEC_SP_BYTES);
    const uint32_t sP_base = smem_base + sp0_off + 8 * MLADEC_SP_BYTES;
    uint16_t* s_Plo = s_P + 16 * MLADEC_PBF16_STRIDE;                    // BF16 residual of P
    const uint32_t sPlo_base = sP_base + MLADEC_PBF16_BYTES;

    __shared__ float s_alpha[16];
    __shared__ __align__(8) uint8_t s_chg[8];   // per-warp "softmax reference moved this tile" flag
    __shared__ float s_m_out[16];
    __shared__ float s_l_out[16];

    if (!empty_split) {
        const int mat = lane >> 3;
        const int a_row = (lane & 7) + ((mat & 1) << 3);
        const int a_ch = (mat >> 1);
        const int b_row = (lane & 7);
        const int b_ch = wid * 8 + ((lane >> 3) & 1);
        const int v_row_off = a_row;
        const int v_ch_off = a_ch;

        const int seg_len = k_hi - k_lo;
        const int num_tiles = (seg_len + 31) >> 5;

        // ---- Packed, software-pipelined gather ---------------------------------------------
        // A 32-row tile is 32 x 28 FP8 chunks (16 B -> 16 dims) + 32 x 8 BF16 RoPE chunks (16 B ->
        // 8 dims).  Chunks are packed densely over lanes so no warp instruction is wasted:
        //   * 28 "FP8 passes"  : pass p, lane l -> flat chunk f = 32p + l, row = f / 28, col = f % 28
        //   *  8 "RoPE passes" : pass p, lane l -> row = 4p + l / 8, col = l % 8
        // Warps 0..3 own 4 FP8 passes each, warps 4..7 own 3 FP8 + 2 RoPE passes each.
        // Stage 0: lane l of EVERY warp fetches the slot id of row l (so each warp can resolve any row).
        // Stage 1: lane l resolves row l's token pointer once; each pass picks its row pointer up
        //          by shuffle and issues its raw 16 B loads into registers.
        // Stage 2: integer dequant + swizzled SMEM store.
        // Stage 1 of tile t+1 (and stage 0 of tile t+2) are issued BEFORE the QK / softmax / PV
        // work of tile t, so global-memory latency is hidden behind TensorCore work.
        const int n_fp8 = (wid < 4) ? 4 : 3;
        const int fp8_pass0 = (wid < 4) ? (wid * 4) : (16 + (wid - 4) * 3);
        int fp_row[4];
        uint32_t fp_st0[4], fp_st1[4];
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int f = (fp8_pass0 + i) * 32 + lane;
            const int row = (f * 9363) >> 18;          // exact f / 28 for f < 1024
            const int col = f - row * 28;
            fp_row[i] = row & 31;
            fp_st0[i] = skv_base + mladec_swz512(row & 31, col * 2);
            fp_st1[i] = skv_base + mladec_swz512(row & 31, col * 2 + 1);
        }
        // Byte offset of this lane's FP8 chunk inside its 576 B token row (recomputed on demand:
        // two IMADs are cheaper than four long-lived registers).
        auto fp_off = [&](int i) -> int {
            return (((fp8_pass0 + i) * 32 + lane) - fp_row[i] * 28) * 16;
        };
        int rp_row[2];
        uint32_t rp_st[2];
        #pragma unroll
        for (int j = 0; j < 2; ++j) {
            const int row = (((wid - 4) * 2 + j) * 4 + (lane >> 3)) & 31;
            rp_row[j] = row;
            rp_st[j] = skv_base + mladec_swz512(row, 56 + (lane & 7));
        }
        const int rp_off = 448 + (lane & 7) * 16;

        int nx_slot = -1, nx_is_main = 1;
        uint4 fp_raw[4];
        uint32_t fp_e[4];
        uint4 rp_raw[2];
        uint32_t nx_ok = 0u;    // row-valid bitmap of the tile whose raw bytes sit in registers
        uint32_t cur_ok = 0u;   // row-valid bitmap of the tile currently staged in SMEM
        bool nx_half = false;   // prefetched tile holds <= 16 keys -> rows 16..31 are never read

        auto fetch_slots = [&](int tile) {
            nx_slot = -1;
            nx_is_main = 1;
            const int kp = k_lo + (tile << 5) + lane;
            if (kp < k_hi) {
                if (!HAS_EXTRA || kp < main_len) {
                    nx_slot = __ldg(main_indices_ptr + main_start + kp);
                } else {
                    nx_is_main = 0;
                    nx_slot = __ldg(extra_indices_ptr + extra_start + (kp - main_len));
                }
            }
        };

        // Bit i set <=> FP8 pass i of this warp only touches rows >= 16 (uniform across the warp).
        uint32_t fp_hi_mask = 0u;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            if (((((fp8_pass0 + i) * 32) * 9363) >> 18) >= 16) fp_hi_mask |= (1u << i);
        }
        const bool rp_hi = (wid >= 6);   // both RoPE passes of warps 6, 7 cover rows 16..31

        auto issue_raw_loads = [&](int tile) {
            // Rows >= 16 are never read by QK / PV when the tile holds <= 16 keys.
            nx_half = (k_hi - (k_lo + (tile << 5))) <= 16;
            const int slot = nx_slot;
            const bool is_m = (nx_is_main != 0);
            const bool ok_l = (slot >= 0) && (slot < (is_m ? main_num_rows : extra_num_rows));
            unsigned long long tok_l = 0ull;
            int sc_delta_l = 0;
            if (ok_l) {
                int blk, pos;
                if (is_m) mladec_divmod(slot, main_block_size, main_bs_shift, blk, pos);
                else      mladec_divmod(slot, extra_block_size, extra_bs_shift, blk, pos);
                const uint8_t* blk_ptr = is_m
                    ? (main_cache_ptr + static_cast<int64_t>(blk) * main_cache_stride0)
                    : (extra_cache_ptr + static_cast<int64_t>(blk) * extra_cache_stride0);
                tok_l = reinterpret_cast<unsigned long long>(blk_ptr) + static_cast<unsigned long long>(pos) * 576ull;
                // scale byte address = token address + (576 * block_size - 568 * pos) + group
                sc_delta_l = (is_m ? main_block_size : extra_block_size) * 576 - pos * 568;
            }
            nx_ok = __ballot_sync(0xffffffffu, ok_l);
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                if (i < n_fp8 && !(nx_half && ((fp_hi_mask >> i) & 1u))) {
                    // Shuffles stay outside any lane-divergent branch (all 32 lanes participate).
                    const uint8_t* tok = reinterpret_cast<const uint8_t*>(__shfl_sync(0xffffffffu, tok_l, fp_row[i]));
                    const int sc_delta = __shfl_sync(0xffffffffu, sc_delta_l, fp_row[i]);
                    if ((nx_ok >> fp_row[i]) & 1u) {
                        const int off = fp_off(i);
                        fp_raw[i] = mladec_load16<VEC16>(tok + off);
                        fp_e[i] = __ldg(tok + sc_delta + (off >> 6));
                    }
                }
            }
            if (wid >= 4) {
                #pragma unroll
                for (int j = 0; j < 2; ++j) {
                    if (!(nx_half && rp_hi)) {
                        const uint8_t* tok = reinterpret_cast<const uint8_t*>(__shfl_sync(0xffffffffu, tok_l, rp_row[j]));
                        if ((nx_ok >> rp_row[j]) & 1u) {
                            rp_raw[j] = mladec_load16<VEC16>(tok + rp_off);
                        }
                    }
                }
            }
        };

        auto dequant_store = [&]() {
            cur_ok = nx_ok;
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                if (i < n_fp8 && !(nx_half && ((fp_hi_mask >> i) & 1u))) {
                    uint4 o0 = make_uint4(0u, 0u, 0u, 0u);
                    uint4 o1 = make_uint4(0u, 0u, 0u, 0u);
                    if ((nx_ok >> fp_row[i]) & 1u) {
                        mladec_dequant_16_fp8_auto(fp_raw[i], fp_e[i], o0, o1);
                    }
                    mladec_st_shared_v4(fp_st0[i], o0);
                    mladec_st_shared_v4(fp_st1[i], o1);
                }
            }
            if (wid >= 4) {
                #pragma unroll
                for (int j = 0; j < 2; ++j) {
                    if (!(nx_half && rp_hi)) {
                        uint4 o = make_uint4(0u, 0u, 0u, 0u);
                        if ((nx_ok >> rp_row[j]) & 1u) {
                            o = rp_raw[j];
                            mladec_scrub_16_bf16(o);
                        }
                        mladec_st_shared_v4(rp_st[j], o);
                    }
                }
            }
        };

        // Loop-invariant swizzled SMEM addresses for the MMA operand loads.
        uint32_t k_addr[4], v_addr[4];
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            k_addr[i] = skv_base + mladec_swz512(b_row, b_ch + (i << 1));               // + 8192 * nb
            v_addr[i] = skv_base + mladec_swz512(v_row_off, wid * 8 + (i << 1) + v_ch_off);  // + 16384 for rows 16..31
        }

        fetch_slots(0);
        issue_raw_loads(0);  // raw bytes of tile 0
        fetch_slots(1);      // slot ids of tile 1

        // ---- Q operand fragments live in registers for the whole kernel -----------------
        // Warp w owns dims [64w, 64w + 64) for BOTH Q@K^T and P@V (4 MMA k-steps of Q).
        // Thread (gid, tid_g) holds heads {gid, gid + 8} x dims {2t, 2t+1, 2t+8, 2t+9} per step,
        // i.e. exactly the m16n8k16 A-fragment, loaded straight from global memory (no SMEM).
        uint32_t qf[4][4];
        {
            const uint16_t* q_base = q_ptr + static_cast<int64_t>(q_idx) * q_stride0;
            const uint16_t* q_lo = q_base + static_cast<int64_t>(gid) * q_stride1 + wid * 64 + tid_g * 2;
            const uint16_t* q_hi = q_lo + 8 * q_stride1;
            const bool h_lo = gid < num_heads;
            const bool h_hi = (gid + 8) < num_heads;
            #pragma unroll
            for (int ks = 0; ks < 4; ++ks) {
                qf[ks][0] = h_lo ? __ldg(reinterpret_cast<const uint32_t*>(q_lo + ks * 16)) : 0u;
                qf[ks][1] = h_hi ? __ldg(reinterpret_cast<const uint32_t*>(q_hi + ks * 16)) : 0u;
                qf[ks][2] = h_lo ? __ldg(reinterpret_cast<const uint32_t*>(q_lo + ks * 16 + 8)) : 0u;
                qf[ks][3] = h_hi ? __ldg(reinterpret_cast<const uint32_t*>(q_hi + ks * 16 + 8)) : 0u;
            }
        }

        float o_acc[8][4];
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            o_acc[j][0] = 0.0f; o_acc[j][1] = 0.0f; o_acc[j][2] = 0.0f; o_acc[j][3] = 0.0f;
        }

        // Lazy-reference online softmax state: warp w owns heads {2w, 2w + 1}.
        //   m_ref : softmax reference (uniform over the warp).  It only moves when a score exceeds
        //           it by more than MLADEC_REF_SLACK, so P = exp(s - m_ref) <= e^SLACK and the
        //           O / l accumulators are rescaled on that rare event instead of every tile.
        //   l_ln  : per-lane partial sum of P (reduced over the warp once, after the last tile).
        float m_ref0 = MLADEC_NEG_LARGE, m_ref1 = MLADEC_NEG_LARGE;
        float l_ln0 = 0.0f, l_ln1 = 0.0f;

        dequant_store();     // tile 0 -> SMEM
        __syncthreads();

        for (int tile = 0; tile < num_tiles; ++tile) {
            const int k_tile_base = k_lo + (tile << 5);
            const int tile_len = min(32, k_hi - k_tile_base);
            const bool has_next = (tile + 1) < num_tiles;

            // 2. Prefetch: raw bytes of tile+1 and slot ids of tile+2 (latency hidden by 3-5).
            if (has_next) {
                issue_raw_loads(tile + 1);
                fetch_slots(tile + 2);
            }

            // 3. Q @ K^T TensorCore MMA: warp w contracts its 64 dims against all (non-empty)
            //    8-key blocks of the tile -> 4 independent accumulator chains, Q from registers.
            {
                float* s_dst = s_part + wid * SP_WARP_FLOATS;
                #pragma unroll
                for (int nb = 0; nb < 4; ++nb) {
                    if (nb * 8 < tile_len) {
                        float c0 = 0.0f, c1 = 0.0f, c2 = 0.0f, c3 = 0.0f;
                        #pragma unroll
                        for (int ks = 0; ks < 4; ++ks) {
                            uint32_t k0, k1;
                            mladec_ldmatrix_x2(k0, k1, k_addr[ks] + static_cast<uint32_t>(nb * 8192));
                            mladec_mma_m16n8k16_bf16(c0, c1, c2, c3,
                                qf[ks][0], qf[ks][1], qf[ks][2], qf[ks][3], k0, k1);
                        }
                        const int col_w = nb * 8 + tid_g * 2;
                        *reinterpret_cast<float2*>(s_dst + gid * MLADEC_SP_STRIDE + col_w) = make_float2(c0, c1);
                        *reinterpret_cast<float2*>(s_dst + (gid + 8) * MLADEC_SP_STRIDE + col_w) = make_float2(c2, c3);
                    }
                }
            }
            __syncthreads();

            // 4. 8-warp online softmax: 1 lane / key, 2 heads / warp, both heads interleaved so
            //    the two shuffle-reduction chains overlap instead of running back to back.
            {
                const bool v_key = ((cur_ok >> lane) & 1u) != 0u;
                const int h0 = wid * 2;
                const bool ok0 = v_key && (h0 < num_heads);
                const bool ok1 = v_key && ((h0 + 1) < num_heads);
                float sum0 = 0.0f, sum1 = 0.0f;
                if (v_key) {
                    const float* sp = s_part + h0 * MLADEC_SP_STRIDE + lane;
                    #pragma unroll
                    for (int w = 0; w < 8; ++w) {
                        sum0 += sp[w * SP_WARP_FLOATS];
                        sum1 += sp[w * SP_WARP_FLOATS + MLADEC_SP_STRIDE];
                    }
                }
                const float sc0 = ok0 ? (sum0 * scale) : MLADEC_NEG_LARGE;
                const float sc1 = ok1 ? (sum1 * scale) : MLADEC_NEG_LARGE;
                const bool up0 = ok0 && (sc0 > m_ref0 + MLADEC_REF_SLACK);
                const bool up1 = ok1 && (sc1 > m_ref1 + MLADEC_REF_SLACK);
                uint32_t chg = 0u;
                if (__any_sync(0xffffffffu, up0 || up1)) {
                    // Rare path: move the reference of the head(s) that overflowed the slack.
                    float mb0 = sc0, mb1 = sc1;
                    #pragma unroll
                    for (int off = 16; off > 0; off >>= 1) {
                        mb0 = fmaxf(mb0, __shfl_xor_sync(0xffffffffu, mb0, off));
                        mb1 = fmaxf(mb1, __shfl_xor_sync(0xffffffffu, mb1, off));
                    }
                    const float mn0 = (mb0 > m_ref0 + MLADEC_REF_SLACK) ? mb0 : m_ref0;
                    const float mn1 = (mb1 > m_ref1 + MLADEC_REF_SLACK) ? mb1 : m_ref1;
                    const float al0 = (m_ref0 > MLADEC_NEG_LARGE * 0.5f) ? __expf(m_ref0 - mn0) : 0.0f;
                    const float al1 = (m_ref1 > MLADEC_NEG_LARGE * 0.5f) ? __expf(m_ref1 - mn1) : 0.0f;
                    m_ref0 = mn0; m_ref1 = mn1;
                    l_ln0 *= al0; l_ln1 *= al1;
                    if (lane == 0) {
                        s_alpha[h0] = al0;
                        s_alpha[h0 + 1] = al1;
                    }
                    chg = 1u;
                }
                if (lane == 0) s_chg[wid] = static_cast<uint8_t>(chg);
                const float p0 = ok0 ? __expf(sc0 - m_ref0) : 0.0f;
                const float p1 = ok1 ? __expf(sc1 - m_ref1) : 0.0f;
                l_ln0 += p0;
                l_ln1 += p1;
                const float pn0 = __shfl_xor_sync(0xffffffffu, p0, 1);
                const float pn1 = __shfl_xor_sync(0xffffffffu, p1, 1);
                if ((lane & 1) == 0) {
                    *reinterpret_cast<uint32_t*>(s_P + h0 * MLADEC_PBF16_STRIDE + lane) =
                        mladec_pack_bf16x2(p0, pn0);
                    *reinterpret_cast<uint32_t*>(s_P + (h0 + 1) * MLADEC_PBF16_STRIDE + lane) =
                        mladec_pack_bf16x2(p1, pn1);
                }
                if constexpr (EXACT_P) {
                // Residual of the BF16 rounding (exact in FP32), staged as a second BF16 operand.
                const float r0 = p0 - __bfloat162float(__float2bfloat16_rn(p0));
                const float r1 = p1 - __bfloat162float(__float2bfloat16_rn(p1));
                const float rn0 = __shfl_xor_sync(0xffffffffu, r0, 1);
                const float rn1 = __shfl_xor_sync(0xffffffffu, r1, 1);
                if ((lane & 1) == 0) {
                    *reinterpret_cast<uint32_t*>(s_Plo + h0 * MLADEC_PBF16_STRIDE + lane) =
                        mladec_pack_bf16x2(r0, rn0);
                    *reinterpret_cast<uint32_t*>(s_Plo + (h0 + 1) * MLADEC_PBF16_STRIDE + lane) =
                        mladec_pack_bf16x2(r1, rn1);
                }
                }
            }
            __syncthreads();

            // 5. Rescale o_acc + P @ V TensorCore MMA
            if (tile > 0 && (reinterpret_cast<const uint32_t*>(s_chg)[0] |
                             reinterpret_cast<const uint32_t*>(s_chg)[1]) != 0u) {
                // Head h is owned by softmax warp h / 2; alphas of warps that did not move are stale.
                const float alpha_lo = s_chg[gid >> 1] ? s_alpha[gid] : 1.0f;
                const float alpha_hi = s_chg[(gid + 8) >> 1] ? s_alpha[gid + 8] : 1.0f;
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    o_acc[j][0] *= alpha_lo; o_acc[j][1] *= alpha_lo;
                    o_acc[j][2] *= alpha_hi; o_acc[j][3] *= alpha_hi;
                }
            }

            // Keys [0, 16) then keys [16, 32): each half keeps only its own P fragments (4 or 8
            // registers) and one 4-register V fragment live, so the block never spills.
            auto pv_half = [&](uint32_t p_off, uint32_t v_row_delta) {
                uint32_t ph0, ph1, ph2, ph3;
                uint32_t pl0 = 0u, pl1 = 0u, pl2 = 0u, pl3 = 0u;
                mladec_ldmatrix_x4(ph0, ph1, ph2, ph3, sP_base + p_off);
                if constexpr (EXACT_P) mladec_ldmatrix_x4(pl0, pl1, pl2, pl3, sPlo_base + p_off);
                #pragma unroll
                for (int dp = 0; dp < 4; ++dp) {
                    uint32_t v0, v1, v2, v3;
                    mladec_ldmatrix_x4_trans(v0, v1, v2, v3, v_addr[dp] + v_row_delta);
                    mladec_mma_m16n8k16_bf16(
                        o_acc[dp * 2 + 0][0], o_acc[dp * 2 + 0][1],
                        o_acc[dp * 2 + 0][2], o_acc[dp * 2 + 0][3],
                        ph0, ph1, ph2, ph3, v0, v1);
                    mladec_mma_m16n8k16_bf16(
                        o_acc[dp * 2 + 1][0], o_acc[dp * 2 + 1][1],
                        o_acc[dp * 2 + 1][2], o_acc[dp * 2 + 1][3],
                        ph0, ph1, ph2, ph3, v2, v3);
                    if constexpr (EXACT_P) {
                        mladec_mma_m16n8k16_bf16(
                            o_acc[dp * 2 + 0][0], o_acc[dp * 2 + 0][1],
                            o_acc[dp * 2 + 0][2], o_acc[dp * 2 + 0][3],
                            pl0, pl1, pl2, pl3, v0, v1);
                        mladec_mma_m16n8k16_bf16(
                            o_acc[dp * 2 + 1][0], o_acc[dp * 2 + 1][1],
                            o_acc[dp * 2 + 1][2], o_acc[dp * 2 + 1][3],
                            pl0, pl1, pl2, pl3, v2, v3);
                    }
                }
            };
            pv_half(static_cast<uint32_t>((a_row * MLADEC_PBF16_STRIDE + (a_ch << 3)) * 2), 0u);
            if (tile_len > 16) {
                pv_half(static_cast<uint32_t>((a_row * MLADEC_PBF16_STRIDE + ((a_ch + 2) << 3)) * 2), 16384u);
            }

            // 6. Dequantize the prefetched tile+1 into SMEM once every warp is done with tile's KV.
            if (has_next) {
                __syncthreads();
                dequant_store();
                __syncthreads();
            }
        }

        // Publish final (m_ref, l): warp w owns heads {2w, 2w + 1}; reduce the per-lane sums once.
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            l_ln0 += __shfl_xor_sync(0xffffffffu, l_ln0, off);
            l_ln1 += __shfl_xor_sync(0xffffffffu, l_ln1, off);
        }
        if (lane == 0) {
            s_m_out[wid * 2 + 0] = m_ref0;
            s_l_out[wid * 2 + 0] = l_ln0;
            s_m_out[wid * 2 + 1] = m_ref1;
            s_l_out[wid * 2 + 1] = l_ln1;
        }
        __syncthreads();

        // --- Epilogue ---
        if constexpr (SINGLE_SPLIT) {
            const float m_lo = s_m_out[gid];
            const float l_lo = s_l_out[gid];
            const float m_hi = s_m_out[gid + 8];
            const float l_hi = s_l_out[gid + 8];
            const bool h_lo = gid < num_heads;
            const bool h_hi = (gid + 8) < num_heads;
            float inv_lo = 0.0f, inv_hi = 0.0f;
            if (has_attn_sink) {
                const float sink_lo = h_lo ? attn_sink_ptr[gid] : MLADEC_NEG_LARGE;
                const float sink_hi = h_hi ? attn_sink_ptr[gid + 8] : MLADEC_NEG_LARGE;
                const float mf_lo = fmaxf(m_lo, sink_lo);
                const float mf_hi = fmaxf(m_hi, sink_hi);
                const float a_lo = (m_lo > MLADEC_NEG_LARGE * 0.5f) ? __expf(m_lo - mf_lo) : 0.0f;
                const float a_hi = (m_hi > MLADEC_NEG_LARGE * 0.5f) ? __expf(m_hi - mf_hi) : 0.0f;
                const float lf_lo = l_lo * a_lo + (h_lo ? __expf(sink_lo - mf_lo) : 0.0f);
                const float lf_hi = l_hi * a_hi + (h_hi ? __expf(sink_hi - mf_hi) : 0.0f);
                inv_lo = (lf_lo > 0.0f) ? (a_lo / fmaxf(lf_lo, 1.0e-30f)) : 0.0f;
                inv_hi = (lf_hi > 0.0f) ? (a_hi / fmaxf(lf_hi, 1.0e-30f)) : 0.0f;
            } else {
                inv_lo = (l_lo > 0.0f) ? (1.0f / fmaxf(l_lo, 1.0e-30f)) : 0.0f;
                inv_hi = (l_hi > 0.0f) ? (1.0f / fmaxf(l_hi, 1.0e-30f)) : 0.0f;
            }
            // Direct fragment-layout stores: thread (gid, tid_g) owns heads {gid, gid + 8} x dims
            // {64w + 8j + 2t, +1}.  The 4 lanes of a head group write 16 contiguous bytes, so each
            // warp store touches 8 fully-covered 16 B runs -- no SMEM staging, no extra barrier.
            uint16_t* out_lo = out_ptr + static_cast<int64_t>(q_idx) * out_stride0 +
                               static_cast<int64_t>(gid) * out_stride1 + wid * 64 + tid_g * 2;
            uint16_t* out_hi = out_lo + 8 * out_stride1;
            // Inverse RoPE: each (even, odd) dim pair sits in ONE thread (dims 64w + 8j + 2t, +1), for
            // head gid in o_acc[j][0..1] and head gid + 8 in o_acc[j][2..3].  rel = dim - nope is even;
            // rel >= 0 marks a RoPE pair with frequency index k = rel / 2.  Warps whose 64 dims are all
            // NoPE skip the position / cos|sin loads entirely (warp-uniform test).  The loads stay here: a
            // variant that prefetched positions + the cos|sin row into SMEM with cp.async during the attention
            // loop measured slower (+2.5% vs +0.6% over the plain kernel at M = 192, 40-layer graph).
            bool rope_on = false;
            const int rel0 = wid * 64 + tid_g * 2 - rope.nope;
            float rc[8], rs[8];
            if constexpr (INV_ROPE) {
                if (wid * 64 + 64 > rope.nope) {
                    const int64_t pos = mladec_rope_pos(rope, q_idx);
                    if (pos >= 0) {
                        rope_on = true;
                        const float* cs = rope.cos_sin + pos * rope.cs_stride;
                        #pragma unroll
                        for (int j = 0; j < 8; ++j) {
                            const int rel = rel0 + j * 8;
                            const int k = rel >> 1;
                            rc[j] = (rel >= 0) ? __ldg(cs + k) : 1.0f;
                            rs[j] = (rel >= 0) ? __ldg(cs + rope.half + k) : 0.0f;
                        }
                    }
                }
            }
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                float v0 = o_acc[j][0] * inv_lo, v1 = o_acc[j][1] * inv_lo;
                float v2 = o_acc[j][2] * inv_hi, v3 = o_acc[j][3] * inv_hi;
                if constexpr (INV_ROPE) {
                    if (rope_on && rel0 + j * 8 >= 0) {
                        mladec_inv_rope_pair(v0, v1, rc[j], rs[j], rope.unfused_rounding);
                        mladec_inv_rope_pair(v2, v3, rc[j], rs[j], rope.unfused_rounding);
                    }
                }
                if (h_lo) {
                    *reinterpret_cast<uint32_t*>(out_lo + j * 8) = mladec_pack_bf16x2(v0, v1);
                }
                if (h_hi) {
                    *reinterpret_cast<uint32_t*>(out_hi + j * 8) = mladec_pack_bf16x2(v2, v3);
                }
            }
        } else {
            const int64_t qs_idx = static_cast<int64_t>(q_idx) * num_splits + split_id;
            if (tid < 16) {
                const int64_t pm_base = qs_idx * 16;
                part_m_ptr[pm_base + tid] = s_m_out[tid];
                part_l_ptr[pm_base + tid] = s_l_out[tid];
            }
            float* dst_lo = part_acc_ptr + qs_idx * MLADEC_SPLIT_ACC_STRIDE + gid * 512 + wid * 64 + tid_g * 2;
            float* dst_hi = dst_lo + 8 * 512;
            const bool h_lo = gid < num_heads;
            const bool h_hi = (gid + 8) < num_heads;
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                if (h_lo) *reinterpret_cast<float2*>(dst_lo + j * 8) = make_float2(o_acc[j][0], o_acc[j][1]);
                if (h_hi) *reinterpret_cast<float2*>(dst_hi + j * 8) = make_float2(o_acc[j][2], o_acc[j][3]);
            }
        }
    }

}

// ---------------------------------------------------------------------------
// High-Occupancy 2-CTA-per-Head (64-Thread) Vectorized Split-K Reduce Kernel
// ---------------------------------------------------------------------------
// INV_ROPE: fuse the inverse GPT-J RoPE into the final BF16 store (see MladecInvRope).
template <bool INV_ROPE = false>
__global__ __launch_bounds__(64) void sm80_sparse_mla_decode_reduce_kernel(
    const float* __restrict__ part_m_ptr,
    const float* __restrict__ part_l_ptr,
    const float* __restrict__ part_acc_ptr,
    const float* __restrict__ attn_sink_ptr,
    uint16_t* __restrict__ out_ptr,
    int64_t out_stride0,
    int64_t out_stride1,
    int num_splits,
    int has_attn_sink,
    MladecInvRope rope) {
    const int q_idx = static_cast<int>(blockIdx.x);
    const int h_idx = static_cast<int>(blockIdx.y);
    const int d_half = static_cast<int>(blockIdx.z);
    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;

    const int64_t pm_q_base = static_cast<int64_t>(q_idx) * num_splits * 16 + h_idx;
    const int d_off = d_half * 256 + tid * 4;

    const float* acc_q_base =
        part_acc_ptr + static_cast<int64_t>(q_idx) * num_splits * MLADEC_SPLIT_ACC_STRIDE +
        static_cast<int64_t>(h_idx) * 512 + d_off;

    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    float l_final = 0.0f;

    {
        const float sink_val = has_attn_sink ? attn_sink_ptr[h_idx] : MLADEC_NEG_LARGE;
        const int s0 = lane;
        const int s1 = lane + 32;
        const float m0 = (s0 < num_splits) ? __ldg(part_m_ptr + pm_q_base + static_cast<int64_t>(s0) * 16) : MLADEC_NEG_LARGE;
        const float l0 = (s0 < num_splits) ? __ldg(part_l_ptr + pm_q_base + static_cast<int64_t>(s0) * 16) : 0.0f;
        const float m1 = (s1 < num_splits) ? __ldg(part_m_ptr + pm_q_base + static_cast<int64_t>(s1) * 16) : MLADEC_NEG_LARGE;
        const float l1 = (s1 < num_splits) ? __ldg(part_l_ptr + pm_q_base + static_cast<int64_t>(s1) * 16) : 0.0f;

        float m_final = fmaxf(sink_val, fmaxf(m0, m1));
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            m_final = fmaxf(m_final, __shfl_xor_sync(0xffffffffu, m_final, off));
        }

        const bool act0 = (s0 < num_splits) && (m0 > MLADEC_NEG_LARGE * 0.5f);
        const bool act1 = (s1 < num_splits) && (m1 > MLADEC_NEG_LARGE * 0.5f);
        const float w0 = act0 ? __expf(m0 - m_final) : 0.0f;
        const float w1 = act1 ? __expf(m1 - m_final) : 0.0f;

        float ls = w0 * l0 + w1 * l1;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            ls += __shfl_xor_sync(0xffffffffu, ls, off);
        }
        l_final = ls + (has_attn_sink ? __expf(sink_val - m_final) : 0.0f);

        const unsigned mask0 = __ballot_sync(0xffffffffu, act0);
        const unsigned mask1 = __ballot_sync(0xffffffffu, act1);
        // Batches of 16 splits: all 16 FP32x4 loads of a batch are issued back to back (they do
        // not depend on the weights), so the accumulation never serialises on load latency.
        #pragma unroll
        for (int base = 0; base < 64; base += 16) {
            if (base < num_splits) {
                const unsigned bm = ((base < 32) ? (mask0 >> base) : (mask1 >> (base - 32))) & 0xFFFFu;
                float4 v[16];
                #pragma unroll
                for (int j = 0; j < 16; ++j) {
                    if ((bm >> j) & 1u) {
                        v[j] = __ldg(reinterpret_cast<const float4*>(
                            acc_q_base + static_cast<int64_t>(base + j) * MLADEC_SPLIT_ACC_STRIDE));
                    }
                }
                #pragma unroll
                for (int j = 0; j < 16; ++j) {
                    if ((bm >> j) & 1u) {
                        const float ws = __shfl_sync(0xffffffffu, (base < 32) ? w0 : w1, (base + j) & 31);
                        a0 += ws * v[j].x; a1 += ws * v[j].y; a2 += ws * v[j].z; a3 += ws * v[j].w;
                    }
                }
            }
        }
    }

    const float inv_l = (l_final > 0.0f) ? (1.0f / fmaxf(l_final, 1.0e-30f)) : 0.0f;
    float v0 = a0 * inv_l, v1 = a1 * inv_l, v2 = a2 * inv_l, v3 = a3 * inv_l;
    if constexpr (INV_ROPE) {
        // This thread owns dims d_off .. d_off + 3 = pairs (d_off, d_off + 1) and (d_off + 2, d_off + 3);
        // rel = d_off - nope is even and a pair with rel >= 0 is a RoPE pair with k = rel / 2. The loads stay
        // here (not hoisted above the split loop): hoisting them cost registers and occupancy, and with
        // thousands of reducer CTAs in flight their latency is hidden anyway.
        const int rel = d_off - rope.nope;
        if (rel + 2 >= 0) {
            const int64_t pos = mladec_rope_pos(rope, q_idx);
            if (pos >= 0) {
                const float* cs = rope.cos_sin + pos * rope.cs_stride;
                if (rel >= 0) {
                    mladec_inv_rope_pair(v0, v1, __ldg(cs + (rel >> 1)), __ldg(cs + rope.half + (rel >> 1)),
                                         rope.unfused_rounding);
                }
                mladec_inv_rope_pair(v2, v3, __ldg(cs + ((rel + 2) >> 1)), __ldg(cs + rope.half + ((rel + 2) >> 1)),
                                     rope.unfused_rounding);
            }
        }
    }
    const uint32_t p0 = mladec_pack_bf16x2(v0, v1);
    const uint32_t p1 = mladec_pack_bf16x2(v2, v3);
    uint16_t* dst = out_ptr + static_cast<int64_t>(q_idx) * out_stride0 +
                    static_cast<int64_t>(h_idx) * out_stride1 + d_off;
    *reinterpret_cast<uint2*>(dst) = make_uint2(p0, p1);
}

// ---------------------------------------------------------------------------
// Dynamic SMEM Opt-In & Auto-Split Selection
// ---------------------------------------------------------------------------
static int mladec_sm_count() {
    static std::atomic<int> cache[64];
    int dev = -1;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) {
        (void)cudaGetLastError();
        return 108;
    }
    int n = cache[dev].load(std::memory_order_relaxed);
    if (n > 0) return n;
    if (cudaDeviceGetAttribute(&n, cudaDevAttrMultiProcessorCount, dev) != cudaSuccess || n <= 0) {
        (void)cudaGetLastError();
        n = 108;
    }
    cache[dev].store(n, std::memory_order_relaxed);
    return n;
}

// Split-K policy (tuned on a 110-SM SM80 part, 40-layer CUDA-Graph decode):
//   * the kernel runs 2 CTAs / SM, so num_queries * splits should fill but never exceed
//     2 * SM_count CTAs (a spill-over wave costs far more than the extra tiles per CTA);
//   * beyond ~10 splits (top-k + SWA) / 4 splits (SWA only) each CTA is already down to
//     1-2 tiles and the 32 KiB / split reduce traffic starts to dominate.
static int mladec_pick_splits(int num_queries, int has_extra, int requested_splits) {
    if (requested_splits > 0) return requested_splits;
    const int slots = 2 * mladec_sm_count();
    const int cap = has_extra ? 10 : 4;
    int s = slots / (num_queries > 0 ? num_queries : 1);
    if (s > cap) s = cap;
    if (s < 1) s = 1;
    return s;
}

template <typename KernelT>
static int mladec_ensure_smem(KernelT kernel, int smem_bytes, std::atomic<uint64_t>& mask) {
    int dev = -1;
    if (cudaGetDevice(&dev) != cudaSuccess) {
        (void)cudaGetLastError();
        return -2;
    }
    const uint64_t bit = (dev >= 0 && dev < 64) ? (1ULL << dev) : 0ULL;
    if ((mask.load(std::memory_order_acquire) & bit) != 0ULL) return 0;
    if (cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, smem_bytes) != cudaSuccess) {
        (void)cudaGetLastError();
        return -2;
    }
    if (cudaFuncSetAttribute(kernel, cudaFuncAttributePreferredSharedMemoryCarveout, 100) != cudaSuccess) {
        (void)cudaGetLastError();
    }
    if (bit != 0ULL) mask.fetch_or(bit, std::memory_order_release);
    return 0;
}

static inline int64_t align128(int64_t x) {
    return (x + 127LL) & ~127LL;
}

// Workspace layout for splits > 1 (each block 128 B aligned):
//   part_m   [num_queries * splits * 16]        FP32
//   part_l   [num_queries * splits * 16]        FP32
//   part_acc [num_queries * splits * 16 * 512]  FP32
static inline int64_t mladec_workspace_need(int num_queries, int splits) {
    if (splits <= 1) return 0;
    const int64_t qs = static_cast<int64_t>(num_queries) * splits;
    const int64_t pm_bytes = align128(qs * 16LL * static_cast<int64_t>(sizeof(float)));
    const int64_t pa_bytes = align128(qs * MLADEC_SPLIT_ACC_STRIDE * static_cast<int64_t>(sizeof(float)));
    return 2 * pm_bytes + pa_bytes;
}

// INV_ROPE selects where the inverse RoPE is fused: the attention kernel's epilogue when SINGLE_SPLIT,
// otherwise the reducer (the multi-split attention kernel is the very same instantiation as without RoPE).
template <bool SINGLE_SPLIT, bool HAS_EXTRA, bool VEC16, bool EXACT_P, bool INV_ROPE>
static int mladec_dispatch(
    const uint16_t* q_ptr, const uint8_t* main_cache_ptr, const int32_t* main_indices_ptr,
    const int32_t* main_indptr_ptr, const uint8_t* extra_cache_ptr, const int32_t* extra_indices_ptr,
    const int32_t* extra_indptr_ptr, const float* attn_sink_ptr, uint16_t* out_ptr,
    float* part_m_ptr, float* part_l_ptr, float* part_acc_ptr,
    int64_t q_stride0, int64_t q_stride1, int64_t out_stride0, int64_t out_stride1,
    int64_t main_cache_stride0, int64_t extra_cache_stride0,
    int main_num_rows, int extra_num_rows, int main_block_size, int extra_block_size,
    int main_bs_shift, int extra_bs_shift, int num_queries, int num_heads,
    float scale, int has_attn_sink, int num_splits, const MladecInvRope& rope, cudaStream_t stream) {
    constexpr bool KERNEL_ROPE = SINGLE_SPLIT && INV_ROPE;
    static std::atomic<uint64_t> mask{0};
    auto kernel = sm80_sparse_mla_decode_8w_kernel<SINGLE_SPLIT, HAS_EXTRA, VEC16, EXACT_P, KERNEL_ROPE>;
    if (mladec_ensure_smem(kernel, MLADEC_SMEM_BYTES, mask) != 0) return -2;

    dim3 grid(static_cast<unsigned int>(num_queries), static_cast<unsigned int>(num_splits), 1u);
    kernel<<<grid, 256, MLADEC_SMEM_BYTES, stream>>>(
        q_ptr, main_cache_ptr, main_indices_ptr, main_indptr_ptr,
        extra_cache_ptr, extra_indices_ptr, extra_indptr_ptr,
        attn_sink_ptr, out_ptr, part_m_ptr, part_l_ptr, part_acc_ptr,
        q_stride0, q_stride1, out_stride0, out_stride1,
        main_cache_stride0, extra_cache_stride0,
        main_num_rows, extra_num_rows, main_block_size, extra_block_size,
        main_bs_shift, extra_bs_shift, num_heads, scale, has_attn_sink, num_splits, rope);
    if constexpr (!SINGLE_SPLIT) {
        dim3 rgrid(static_cast<unsigned int>(num_queries), static_cast<unsigned int>(num_heads), 2u);
        sm80_sparse_mla_decode_reduce_kernel<INV_ROPE><<<rgrid, 64, 0, stream>>>(
            part_m_ptr, part_l_ptr, part_acc_ptr, attn_sink_ptr, out_ptr,
            out_stride0, out_stride1, num_splits, has_attn_sink, rope);
    }
    return (cudaGetLastError() == cudaSuccess) ? 0 : -2;
}

// Process-wide accuracy mode (see EXACT_P above).  Default: two-term P.
static std::atomic<int> g_mladec_exact_p{1};

// Shared body of sm80_sparse_mla_decode and sm80_sparse_mla_decode_inv_rope (rope == nullptr: plain).
static int mladec_run(
    const void* q_ptr,
    const void* main_cache_ptr,
    const void* main_indices_ptr,
    const void* main_indptr_ptr,
    const void* extra_cache_ptr,
    const void* extra_indices_ptr,
    const void* extra_indptr_ptr,
    const void* attn_sink_ptr,
    void* out_ptr,
    void* workspace_ptr,
    int64_t workspace_bytes,
    int64_t q_stride0,
    int64_t q_stride1,
    int64_t out_stride0,
    int64_t out_stride1,
    int64_t main_cache_stride0,
    int64_t extra_cache_stride0,
    int main_num_rows,
    int extra_num_rows,
    int main_block_size,
    int extra_block_size,
    int num_queries,
    int num_heads,
    float scale,
    int has_extra,
    int has_attn_sink,
    int num_splits,
    const MladecInvRope* rope,
    void* stream_ptr) {
    // The gather computes block_size * 576 (scale-byte offset) in 32-bit integers.
    constexpr int kMaxBlockSize = 1 << 20;
    if (num_queries <= 0 || num_heads <= 0 || num_heads > 16 ||
        main_block_size <= 0 || main_block_size > kMaxBlockSize) return -1;
    if (num_splits < 0 || num_splits > 64) return -1;
    // Every query reads its Q row and two main indptr entries and writes its output row. Index
    // arrays may be empty (all key lists empty), and empty tensors may report a null base pointer.
    if (q_ptr == nullptr || main_cache_ptr == nullptr || main_indptr_ptr == nullptr || out_ptr == nullptr) {
        return -1;
    }
    if (has_extra && (extra_cache_ptr == nullptr || extra_indices_ptr == nullptr ||
                      extra_indptr_ptr == nullptr || extra_block_size <= 0 ||
                      extra_block_size > kMaxBlockSize)) {
        return -1;
    }
    if (has_attn_sink && attn_sink_ptr == nullptr) return -1;
    if (q_stride0 < 0 || q_stride1 < 0 || out_stride0 < 0 || out_stride1 < 0 ||
        main_cache_stride0 < int64_t(main_block_size) * 584 ||
        (has_extra && extra_cache_stride0 < int64_t(extra_block_size) * 584)) return -1;
    uintptr_t scalar_ptrs = reinterpret_cast<uintptr_t>(main_indptr_ptr) |
                            reinterpret_cast<uintptr_t>(main_indices_ptr);
    if (has_extra) scalar_ptrs |= reinterpret_cast<uintptr_t>(extra_indptr_ptr) |
                                  reinterpret_cast<uintptr_t>(extra_indices_ptr);
    if (has_attn_sink) scalar_ptrs |= reinterpret_cast<uintptr_t>(attn_sink_ptr);
    if (scalar_ptrs & 3u) return -1;

    const uintptr_t q_u = reinterpret_cast<uintptr_t>(q_ptr);
    const uintptr_t mc_u = reinterpret_cast<uintptr_t>(main_cache_ptr);
    const uintptr_t ec_u = has_extra ? reinterpret_cast<uintptr_t>(extra_cache_ptr) : 0u;
    const uintptr_t out_u = reinterpret_cast<uintptr_t>(out_ptr);
    if ((q_u & 15u) != 0u || (q_stride0 & 7LL) != 0LL || (q_stride1 & 7LL) != 0LL ||
        (mc_u & 7u) != 0u || (main_cache_stride0 & 7LL) != 0LL ||
        (has_extra && ((ec_u & 7u) != 0u || (extra_cache_stride0 & 7LL) != 0LL)) ||
        (out_u & 15u) != 0u || (out_stride0 & 7LL) != 0LL || (out_stride1 & 7LL) != 0LL) {
        return -1;
    }

    const int s = mladec_pick_splits(num_queries, has_extra, num_splits);
    float* part_m = nullptr;
    float* part_l = nullptr;
    float* part_acc = nullptr;
    if (s > 1) {
        const int64_t qs = static_cast<int64_t>(num_queries) * s;
        const int64_t pm_bytes = align128(qs * 16LL * static_cast<int64_t>(sizeof(float)));
        if (workspace_ptr == nullptr || workspace_bytes < mladec_workspace_need(num_queries, s) ||
            (reinterpret_cast<uintptr_t>(workspace_ptr) & 15u) != 0u) {
            return -1;
        }
        uint8_t* ws = reinterpret_cast<uint8_t*>(workspace_ptr);
        part_m = reinterpret_cast<float*>(ws);
        part_l = reinterpret_cast<float*>(ws + pm_bytes);
        part_acc = reinterpret_cast<float*>(ws + 2 * pm_bytes);
    }

    const bool vec16 = ((mc_u & 15u) == 0u) && ((main_cache_stride0 & 15LL) == 0LL) &&
                       (!has_extra || (((ec_u & 15u) == 0u) && ((extra_cache_stride0 & 15LL) == 0LL)));

    const int main_bs_shift = mladec_pow2_shift(main_block_size);
    const int extra_bs_shift = has_extra ? mladec_pow2_shift(extra_block_size) : -1;
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);

    const MladecInvRope rope_args = rope ? *rope : MladecInvRope{nullptr, nullptr, 0, 512, 0, 0, 0};
    auto run5 = [&](auto single_tag, auto extra_tag, auto vec16_tag, auto exact_tag, auto rope_tag) -> int {
        return mladec_dispatch<
            decltype(single_tag)::value, decltype(extra_tag)::value,
            decltype(vec16_tag)::value, decltype(exact_tag)::value, decltype(rope_tag)::value>(
            reinterpret_cast<const uint16_t*>(q_ptr),
            reinterpret_cast<const uint8_t*>(main_cache_ptr),
            reinterpret_cast<const int32_t*>(main_indices_ptr),
            reinterpret_cast<const int32_t*>(main_indptr_ptr),
            reinterpret_cast<const uint8_t*>(extra_cache_ptr),
            reinterpret_cast<const int32_t*>(extra_indices_ptr),
            reinterpret_cast<const int32_t*>(extra_indptr_ptr),
            reinterpret_cast<const float*>(attn_sink_ptr),
            reinterpret_cast<uint16_t*>(out_ptr),
            part_m, part_l, part_acc,
            q_stride0, q_stride1, out_stride0, out_stride1,
            main_cache_stride0, extra_cache_stride0,
            main_num_rows, extra_num_rows, main_block_size, extra_block_size,
            main_bs_shift, extra_bs_shift, num_queries, num_heads, scale, has_attn_sink, s, rope_args, stream);
    };
    // Expand the five runtime flags into template arguments, one level per flag.
    auto pick = [](bool v, auto&& f) -> int {
        return v ? f(std::true_type{}) : f(std::false_type{});
    };
    const bool exact_p = g_mladec_exact_p.load(std::memory_order_relaxed) != 0;
    return pick(s == 1, [&](auto t1) {
        return pick(has_extra != 0, [&](auto t2) {
            return pick(vec16, [&](auto t3) {
                return pick(exact_p, [&](auto t4) {
                    return pick(rope != nullptr, [&](auto t5) { return run5(t1, t2, t3, t4, t5); });
                });
            });
        });
    });
}

}  // namespace

extern "C" {

// Accuracy / speed mode for all subsequent sm80_sparse_mla_decode calls (process-wide):
//   1 (default) two-term BF16 attention weights: rel-L2 vs FP32 ~1.7e-3 even on uncorrelated keys
//   0           single-BF16 weights: same accuracy class as a plain BF16-P pipeline, faster
// A CUDA graph keeps the mode that was active when it was captured.
void sm80_sparse_mla_decode_set_exact_p(int enable) {
    g_mladec_exact_p.store(enable ? 1 : 0, std::memory_order_relaxed);
}

int sm80_sparse_mla_decode_get_exact_p(void) {
    return g_mladec_exact_p.load(std::memory_order_relaxed);
}

// Bytes of scratch `sm80_sparse_mla_decode` needs for (num_queries, has_extra, num_splits).
// num_splits == 0 selects the automatic split count; because that depends on the SM count of
// the CURRENT CUDA device, call this with the same device current as the decode call.
// Returns 0 when the single-split path is used (no workspace needed).
int64_t sm80_sparse_mla_decode_workspace_bytes(
    int num_queries,
    int has_extra,
    int num_splits) {
    if (num_queries <= 0 || num_splits < 0 || num_splits > 64) return 0;
    return mladec_workspace_need(num_queries, mladec_pick_splits(num_queries, has_extra, num_splits));
}

// Sparse MLA decode: out[q, h, :] = softmax_k(scale * <Q[q, h], K[k]> (+ attn_sink[h])) @ K
// over the ragged key lists main_indices[main_indptr[q] : main_indptr[q+1]] (SWA cache) and,
// if has_extra, extra_indices[extra_indptr[q] : extra_indptr[q+1]] (compressed top-k cache).
//   q / out      : BF16 [num_queries, num_heads <= 16, 512], element strides q_stride0/1,
//                  out_stride0/1 (in BF16 elements, multiples of 8), base pointers 16 B aligned.
//   *_cache      : uint8 fp8_ds_mla pages [num_blocks, block_size * 584]; per block:
//                  block_size x (448 FP8-E4M3FN + 64 BF16) followed by block_size x 8 UE8M0
//                  scale bytes.  *_cache_stride0 = bytes per block, base pointer 8 B aligned,
//                  1 <= *_block_size <= 2^20.
//   *_indices    : int32 global slot ids (block * block_size + pos); ids < 0 or >= *_num_rows
//                  are masked out.  *_indptr: int32 [num_queries + 1].
//   attn_sink    : FP32 [num_heads] sink logits (used when has_attn_sink != 0).
//   workspace    : >= sm80_sparse_mla_decode_workspace_bytes(...) bytes, 16 B aligned
//                  (may be NULL when that returns 0).  Contents are scratch.
//   num_splits   : 0 = auto, otherwise forced split-K count (1 .. 64).
//   stream_ptr   : cudaStream_t (NULL = default stream).  CUDA-Graph capturable.
// Returns 0 on success, -1 on invalid arguments, -2 on a CUDA launch error.
int sm80_sparse_mla_decode(
    const void* q_ptr,
    const void* main_cache_ptr,
    const void* main_indices_ptr,
    const void* main_indptr_ptr,
    const void* extra_cache_ptr,
    const void* extra_indices_ptr,
    const void* extra_indptr_ptr,
    const void* attn_sink_ptr,
    void* out_ptr,
    void* workspace_ptr,
    int64_t workspace_bytes,
    int64_t q_stride0,
    int64_t q_stride1,
    int64_t out_stride0,
    int64_t out_stride1,
    int64_t main_cache_stride0,
    int64_t extra_cache_stride0,
    int main_num_rows,
    int extra_num_rows,
    int main_block_size,
    int extra_block_size,
    int num_queries,
    int num_heads,
    float scale,
    int has_extra,
    int has_attn_sink,
    int num_splits,
    void* stream_ptr) {
    return mladec_run(q_ptr, main_cache_ptr, main_indices_ptr, main_indptr_ptr,
                      extra_cache_ptr, extra_indices_ptr, extra_indptr_ptr, attn_sink_ptr,
                      out_ptr, workspace_ptr, workspace_bytes,
                      q_stride0, q_stride1, out_stride0, out_stride1,
                      main_cache_stride0, extra_cache_stride0,
                      main_num_rows, extra_num_rows, main_block_size, extra_block_size,
                      num_queries, num_heads, scale, has_extra, has_attn_sink, num_splits,
                      nullptr, stream_ptr);
}

// sm80_sparse_mla_decode + the inverse GPT-J RoPE of vLLM's _fused_inverse_rope_gptj, fused into the final
// BF16 store (single-split: attention epilogue, multi-split: reducer) -- no extra kernel, no extra pass:
//   out[q, h, d] for d < 512 - rope_head_dim : unchanged (bit-identical to sm80_sparse_mla_decode)
//   for k in [0, rope_head_dim / 2), (a, b) = attention output dims (NOPE + 2k, NOPE + 2k + 1):
//       out[.., NOPE + 2k]     = a * cos_sin[pos][k] + b * cos_sin[pos][HALF + k]
//       out[.., NOPE + 2k + 1] = b * cos_sin[pos][k] - a * cos_sin[pos][HALF + k]
//   with pos = positions[q]; pos < 0 leaves row q unrotated.  See MladecInvRope for the exact rounding:
//   unfused_rounding = 1 reproduces sm80_sparse_mla_decode -> _fused_inverse_rope_gptj bit for bit,
//   unfused_rounding = 0 rotates the FP32 values (one BF16 rounding, like the prefill inv-RoPE kernel).
// All other arguments, the workspace size (sm80_sparse_mla_decode_workspace_bytes) and the return codes are
// those of sm80_sparse_mla_decode.  positions / cos_sin_cache are only read on the device: CUDA-Graph safe.
// Returns -1 for rope_head_dim not even in [2, 512], cos_sin_stride < rope_head_dim, NULL or misaligned
// positions / cos_sin_cache.
int sm80_sparse_mla_decode_inv_rope(
    const void* q_ptr,
    const void* main_cache_ptr,
    const void* main_indices_ptr,
    const void* main_indptr_ptr,
    const void* extra_cache_ptr,
    const void* extra_indices_ptr,
    const void* extra_indptr_ptr,
    const void* attn_sink_ptr,
    void* out_ptr,
    void* workspace_ptr,
    int64_t workspace_bytes,
    int64_t q_stride0,
    int64_t q_stride1,
    int64_t out_stride0,
    int64_t out_stride1,
    int64_t main_cache_stride0,
    int64_t extra_cache_stride0,
    int main_num_rows,
    int extra_num_rows,
    int main_block_size,
    int extra_block_size,
    int num_queries,
    int num_heads,
    float scale,
    int has_extra,
    int has_attn_sink,
    int num_splits,
    const void* positions_ptr,      // [num_queries] int64 (pos_is_i32 = 0) or int32 (pos_is_i32 = 1)
    const void* cos_sin_cache_ptr,  // [max_pos, rope_head_dim] float32, row = [cos(HALF) | sin(HALF)]
    int64_t cos_sin_stride,         // cos_sin_cache.stride(0) in floats (>= rope_head_dim)
    int rope_head_dim,              // DeepSeek-V4.1: 64 (dims 448..511)
    int pos_is_i32,
    int unfused_rounding,           // 1: bit-identical to the unfused pipeline, 0: single rounding
    void* stream_ptr) {
    if (rope_head_dim < 2 || rope_head_dim > 512 || (rope_head_dim & 1) != 0 ||
        cos_sin_stride < rope_head_dim ||
        positions_ptr == nullptr || cos_sin_cache_ptr == nullptr ||
        ((reinterpret_cast<uintptr_t>(cos_sin_cache_ptr) & 3u) != 0u) ||
        ((reinterpret_cast<uintptr_t>(positions_ptr) & (pos_is_i32 ? 3u : 7u)) != 0u)) {
        return -1;
    }
    MladecInvRope rope;
    rope.positions = positions_ptr;
    rope.cos_sin = reinterpret_cast<const float*>(cos_sin_cache_ptr);
    rope.cs_stride = cos_sin_stride;
    rope.nope = 512 - rope_head_dim;
    rope.half = rope_head_dim >> 1;
    rope.pos_i32 = pos_is_i32 ? 1 : 0;
    rope.unfused_rounding = unfused_rounding ? 1 : 0;
    return mladec_run(q_ptr, main_cache_ptr, main_indices_ptr, main_indptr_ptr,
                      extra_cache_ptr, extra_indices_ptr, extra_indptr_ptr, attn_sink_ptr,
                      out_ptr, workspace_ptr, workspace_bytes,
                      q_stride0, q_stride1, out_stride0, out_stride1,
                      main_cache_stride0, extra_cache_stride0,
                      main_num_rows, extra_num_rows, main_block_size, extra_block_size,
                      num_queries, num_heads, scale, has_extra, has_attn_sink, num_splits,
                      &rope, stream_ptr);
}

}  // extern "C"

}  // namespace hdlab_mla_decode
