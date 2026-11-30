// SPDX-License-Identifier: Apache-2.0
// Clean-room SM80+ CUDA vectorized paged FP8-E4M3FN + UE8M0 KV-cache
// dequantize-and-gather kernel for DeepSeek-V4.1 sparse MLA & SWA prefill.
//
// Layout per paged block (block_stride bytes):
//   [0 .. cache_block_size * 576): token data, 576 B/token (448 B OCP FP8 E4M3FN + 128 B BF16)
//   [cache_block_size * 576 .. +cache_block_size * 8): UE8M0 scales, 8 B/token (7 active + 1 pad)
// Output per token: 512 BF16 (1024 B).
//
// Mapping: 1 warp (32 lanes) per token, 8 warps (256 threads) per CTA. Lane l owns output BF16
// [16*l, 16*l + 16) (32 B) of its token:
//   lanes  0..27: one 16 B FP8 chunk (quant block = l / 4, 1 scale byte) -> 16 BF16
//   lanes 28..31: 32 B of the 128 B BF16 tail, copied verbatim
// so a token is one 448 B + one 128 B coalesced warp load and one 1024 B coalesced warp store,
// as 16 B (uint4) accesses when every address is 16 B aligned, else 8 B loads + 4 B stores.
// Dequantization is integer-only (no FP32 multiply), so --use_fast_math / FTZ cannot flush the
// e == 0 (2^-127, FP32 subnormal) scale or subnormal products to zero.
// Zero host-device synchronization: seq_lens / gather_lens stay on device.

#include <cuda_runtime.h>
#include <cstdint>

namespace {

// Exact (OCP FP8 E4M3FN value of byte b) x 2^(e - 127) as BF16 bits, round-to-nearest-even.
//   FP8:   NaN = S.1111.111; subnormal (exp4 == 0) = m * 2^-9; normal = (8 + m) * 2^(exp4 - 10); no Inf.
//   UE8M0: e in 0..254 -> 2^(e - 127) (e == 0 is 2^-127), e == 255 -> NaN scale (OCP MX) -> NaN out.
//   Product = sig * 2^(ee - 137) with a <= 4-bit integer sig, so it is exact in FP32 for every
//   byte pair and the only rounding is the final one into BF16 (overflow -> +-Inf, tiny values
//   -> correctly rounded BF16 subnormals / signed zero). For e in 0..254 this is bit-identical
//   to a non-FTZ IEEE mul.rn.f32 followed by cvt.rn to BF16.
__device__ __forceinline__ uint32_t kvd_fp8_ue8m0_to_bf16_bits(uint32_t b, uint32_t e) {
    const uint32_t sign = (b & 0x80u) << 8;
    const uint32_t mag = b & 0x7Fu;
    // Fast path: normal FP8 code (exp4 >= 1, not NaN) and 7 <= e <= 246 always lands on a normal
    // BF16 with biased exponent exp4 + e - 7 (1..254) and mantissa m << 4, i.e. one shift + add.
    if (__builtin_expect((mag - 8u) < 0x77u && (e - 7u) <= 239u, 1)) {
        return sign | ((mag << 4) + ((e - 7u) << 7));
    }
    if (mag == 0x7Fu || e == 0xFFu) return sign | 0x7FC0u;      // FP8 NaN or NaN scale
    const uint32_t exp4 = mag >> 3;
    const uint32_t sig = (mag & 7u) | (exp4 != 0u ? 8u : 0u);   // value = sig * 2^(max(exp4, 1) - 10)
    if (sig == 0u) return sign;                                  // +-0
    const int ee = (int)(exp4 != 0u ? exp4 : 1u) + (int)e;       // value * scale = sig * 2^(ee - 137)
    const int hb = 31 - __clz((int)sig);                         // leading-one position, 0..3
    const int bexp = ee + hb - 10;                               // biased BF16 exponent of the product
    if (bexp >= 255) return sign | 0x7F80u;                      // >= 2^128 -> +-Inf
    if (bexp >= 1) return sign | ((uint32_t)bexp << 7) | ((sig << (7 - hb)) & 0x7Fu);
    // BF16 subnormal (quantum 2^-133): mantissa field = RNE(sig * 2^(ee - 4)), always < 128.
    const int sh = ee - 4;                                       // -3 .. 6
    if (sh >= 0) return sign | (sig << sh);
    const uint32_t r = (uint32_t)(-sh);                          // 1..3 dropped bits
    const uint32_t q = sig >> r;
    const uint32_t rem = sig & ((1u << r) - 1u);
    const uint32_t half = 1u << (r - 1u);
    return sign | (q + (uint32_t)(rem > half || (rem == half && (q & 1u) != 0u)));
}

// 4 FP8 bytes (little-endian word) -> 4 BF16 as two packed uint32 words.
__device__ __forceinline__ void kvd_dequant_word(uint32_t w, uint32_t e, uint32_t& lo, uint32_t& hi) {
    lo = kvd_fp8_ue8m0_to_bf16_bits(w & 0xFFu, e) | (kvd_fp8_ue8m0_to_bf16_bits((w >> 8) & 0xFFu, e) << 16);
    hi = kvd_fp8_ue8m0_to_bf16_bits((w >> 16) & 0xFFu, e) | (kvd_fp8_ue8m0_to_bf16_bits(w >> 24, e) << 16);
}

// 16 B load as 4 words: one uint4 when the address is 16 B aligned (VEC16), else two 8 B loads.
template <bool VEC16>
__device__ __forceinline__ void kvd_load16(const uint8_t* p, uint32_t* w) {
    if constexpr (VEC16) {
        const uint4 v = *reinterpret_cast<const uint4*>(p);
        w[0] = v.x; w[1] = v.y; w[2] = v.z; w[3] = v.w;
    } else {
        const uint2 a = reinterpret_cast<const uint2*>(p)[0];
        const uint2 c = reinterpret_cast<const uint2*>(p)[1];
        w[0] = a.x; w[1] = a.y; w[2] = c.x; w[3] = c.y;
    }
}

// 32 B store of 8 words: two uint4 when the address is 16 B aligned (VEC16), else eight 4 B stores.
template <bool VEC16>
__device__ __forceinline__ void kvd_store32(uint32_t* dst, const uint32_t* o) {
    if constexpr (VEC16) {
        reinterpret_cast<uint4*>(dst)[0] = make_uint4(o[0], o[1], o[2], o[3]);
        reinterpret_cast<uint4*>(dst)[1] = make_uint4(o[4], o[5], o[6], o[7]);
    } else {
        #pragma unroll
        for (int k = 0; k < 8; ++k) dst[k] = o[k];
    }
}

// VEC16 = true requires out, k_cache, block_stride and both out strides to be 16 B aligned
// (checked on the host); VEC16 = false only needs the 8 B input / 4 B output alignment.
template <bool VEC16>
__global__ void hdlab_dequantize_gather_k_sm80_kernel(
    uint16_t* __restrict__ out,               // BF16 bits
    int64_t out_stride0,
    int64_t out_stride1,
    const uint8_t* __restrict__ k_cache,
    int64_t block_stride,
    const int32_t* __restrict__ seq_lens,
    const int32_t* __restrict__ gather_lens,  // nullable -> gather_len = seq_len
    const int32_t* __restrict__ block_table,
    int64_t bt_stride0,
    int max_tokens,                           // remaining output capacity: out_seq_len - offset
    int cache_block_size,
    int offset
) {
    const int batch_idx = static_cast<int>(blockIdx.y);
    const int seq_len = seq_lens[batch_idx];
    int gather_len = (gather_lens != nullptr) ? gather_lens[batch_idx] : seq_len;
    // Device-side clamps (the lengths never visit the host):
    //   gather_len <= seq_len    -> start_pos >= 0, so block_in_seq is never negative
    //   gather_len <= max_tokens -> offset + i never passes the caller's output rows
    if (gather_len > seq_len) gather_len = seq_len;
    if (gather_len > max_tokens) gather_len = max_tokens;
    if (gather_len <= 0) return;  // also covers seq_len <= 0

    const int start_pos = seq_len - gather_len;
    const int warp_in_cta = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int warps_per_cta = blockDim.x >> 5;
    const int warp_id = static_cast<int>(blockIdx.x) * warps_per_cta + warp_in_cta;
    const int total_warps = static_cast<int>(gridDim.x) * warps_per_cta;

    const int32_t* bt_row = block_table + static_cast<int64_t>(batch_idx) * bt_stride0;
    uint16_t* out_batch = out + static_cast<int64_t>(batch_idx) * out_stride0;
    const int64_t scales_base_off = static_cast<int64_t>(cache_block_size) * 576LL;

    for (int64_t i = warp_id; i < gather_len; i += total_warps) {
        const int pos = start_pos + i;  // 0 <= pos < seq_len
        const int block_in_seq = pos / cache_block_size;
        const int pos_in_block = pos - block_in_seq * cache_block_size;

        // One block-table load per warp, broadcast to the 32 lanes.
        int32_t phys_blk = 0;
        if (lane == 0) {
            phys_blk = bt_row[block_in_seq];
        }
        phys_blk = __shfl_sync(0xffffffffu, phys_blk, 0);

        uint16_t* out_row = out_batch + (static_cast<int64_t>(offset) + i) * out_stride1;
        uint32_t* dst = reinterpret_cast<uint32_t*>(out_row + lane * 16);
        uint32_t o[8];

        if (phys_blk < 0) {
            // Unmapped / invalid page id: never form a k_cache address from it. The token is still
            // written (zeros) so the output row does not keep stale data.
            #pragma unroll
            for (int k = 0; k < 8; ++k) o[k] = 0u;
        } else {
            const uint8_t* blk_ptr = k_cache + static_cast<int64_t>(phys_blk) * block_stride;
            const uint8_t* tok_ptr = blk_ptr + static_cast<int64_t>(pos_in_block) * 576LL;
            if (lane < 28) {
                // FP8 bytes [16*lane, 16*lane + 16) -> BF16 [16*lane, 16*lane + 16); 4 lanes per
                // 64-value quant block share one UE8M0 scale byte.
                const uint32_t e = blk_ptr[scales_base_off + static_cast<int64_t>(pos_in_block) * 8LL + (lane >> 2)];
                uint32_t w[4];
                kvd_load16<VEC16>(tok_ptr + lane * 16, w);
                #pragma unroll
                for (int k = 0; k < 4; ++k) kvd_dequant_word(w[k], e, o[2 * k], o[2 * k + 1]);
            } else {
                // BF16 tail: bytes [448 + 32*j, 448 + 32*j + 32) -> BF16 [448 + 16*j, 448 + 16*j + 16)
                const uint8_t* tail = tok_ptr + 448 + (lane - 28) * 32;
                kvd_load16<VEC16>(tail, o);
                kvd_load16<VEC16>(tail + 16, o + 4);
            }
        }
        kvd_store32<VEC16>(dst, o);
    }
}

}  // namespace

extern "C" int hdlab_dequantize_gather_k_sm80(
    void* out,
    int64_t out_stride0,
    int64_t out_stride1,
    const void* k_cache,
    int64_t block_stride,
    const void* seq_lens,
    const void* gather_lens,
    const void* block_table,
    int64_t bt_stride0,
    int num_reqs,
    int max_tokens,
    int cache_block_size,
    int offset,
    cudaStream_t stream
) {
    if (num_reqs <= 0 || max_tokens <= 0 || cache_block_size <= 0) return 0;
    const uintptr_t out_u = reinterpret_cast<uintptr_t>(out);
    const uintptr_t kc_u = reinterpret_cast<uintptr_t>(k_cache);
    // Minimum contract (4 B stores into `out`, 8 B loads from `k_cache`); anything else returns -1
    // so the caller keeps its reference path. Strides of `out` are in BF16 elements (2 B).
    // gather_lens may be null; one CTA row per request (grid.y <= 65535); block-table rows are
    // addressed with a non-negative stride.
    if (out == nullptr || k_cache == nullptr || seq_lens == nullptr || block_table == nullptr ||
        num_reqs > 65535 || bt_stride0 < 0 || out_stride0 < 0 || out_stride1 < 512 ||
        block_stride < int64_t(cache_block_size) * 584 ||
        ((reinterpret_cast<uintptr_t>(seq_lens) | reinterpret_cast<uintptr_t>(gather_lens) |
          reinterpret_cast<uintptr_t>(block_table)) & 3u) != 0) {
        return -1;
    }
    if (offset < 0 ||
        (out_u & 3u) != 0u ||
        (kc_u & 7u) != 0u ||
        (block_stride & 7LL) != 0LL ||
        (out_stride0 & 1LL) != 0LL ||
        (out_stride1 & 1LL) != 0LL) {
        return -1;
    }
    // 16 B (uint4) loads + stores only when every token / row address is 16 B aligned.
    const bool vec16 = ((out_u | kc_u) & 15u) == 0u &&
                       (block_stride & 15LL) == 0LL &&
                       (out_stride0 & 7LL) == 0LL &&
                       (out_stride1 & 7LL) == 0LL;
    constexpr int kThreads = 256;
    constexpr int kWarpsPerCta = kThreads / 32;  // 8 tokens/CTA
    int grid_x = 1 + (max_tokens - 1) / kWarpsPerCta;
    if (grid_x > 2048) grid_x = 2048;
    if (grid_x < 1) grid_x = 1;
    dim3 grid(static_cast<unsigned int>(grid_x), static_cast<unsigned int>(num_reqs), 1u);
    if (vec16) {
        hdlab_dequantize_gather_k_sm80_kernel<true><<<grid, kThreads, 0, stream>>>(
            reinterpret_cast<uint16_t*>(out),
            out_stride0,
            out_stride1,
            reinterpret_cast<const uint8_t*>(k_cache),
            block_stride,
            reinterpret_cast<const int32_t*>(seq_lens),
            reinterpret_cast<const int32_t*>(gather_lens),
            reinterpret_cast<const int32_t*>(block_table),
            bt_stride0,
            max_tokens,
            cache_block_size,
            offset
        );
    } else {
        hdlab_dequantize_gather_k_sm80_kernel<false><<<grid, kThreads, 0, stream>>>(
            reinterpret_cast<uint16_t*>(out),
            out_stride0,
            out_stride1,
            reinterpret_cast<const uint8_t*>(k_cache),
            block_stride,
            reinterpret_cast<const int32_t*>(seq_lens),
            reinterpret_cast<const int32_t*>(gather_lens),
            reinterpret_cast<const int32_t*>(block_table),
            bt_stride0,
            max_tokens,
            cache_block_size,
            offset
        );
    }
    return (cudaGetLastError() == cudaSuccess) ? 0 : -2;
}
