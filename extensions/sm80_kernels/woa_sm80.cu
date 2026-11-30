// SPDX-License-Identifier: Apache-2.0
//
// SM80 (Ampere) grouped "wo_a" projection with MXFP8 (E4M3FN + 32x32 block-scale) weights.
//
//   x     : [M, G, D]        bf16, contiguous (row stride G*D)
//   w_u8  : [G*R, D]         finite E4M3FN bytes (exclude 0x7f/0xff), row-major
//   scale : [G, R/32, D/32]  positive normal FP32 powers of two (2^-126 .. 2^127)
//   out   : [M, G*R]         bf16
//
//   out[m, g*R + r] = sum_d x[m, g, d] * e4m3(w[g*R + r, d]) * scale[g, r/32, d/32]
//
// The v7 family uses a single launch with no workspace or atomics.
//
// What bounds this kernel at the production shape (G = 2, R = 1024, D = 4096: 8.4 MB of weights per call,
// never in L2 twice) is traffic, not arithmetic:
//   * the weights have to come out of DRAM once, and
//   * every SM has to pull the activation slab of its columns out of L2 (an SM takes L2 data much more
//     slowly than its tensor cores could use it), so the number of CTAs that re-read x matters as much as
//     the weight stream itself.
//
// Design:
//   * SM-aware grid. The output is cut into (row slab) x (column slab) tiles with one CTA each; the number
//     of column slabs follows the SM count of the device (floor/ceil-balanced widths, any width, not a
//     multiple of 8), so the CTAs fill the SMs in one wave: no second-wave tail on 108/110/126/128-SM
//     parts, the same weight bytes per SM, and x crosses L2 -> SM once per SM.
//   * In-CTA split-K. The WK warps of a CTA interleave over 64-wide K chunks; their partial tiles are summed
//     in shared memory in a fixed order.
//   * No shared operand staging: every thread fetches exactly the 16 bytes its mma fragments need. This is
//     possible because the dot product is order-invariant along K: inside a 64-wide chunk, the thread with
//     quad index t = lane%4 owns physical k in [16t, 16t+16), and mma step s (0..3) maps its fragment
//     k-slots {2t,2t+1 | 2t+8,2t+9} onto physical k {16t+4s+0,1 | 16t+4s+2,3}. A (activations) and B
//     (weights) use the same mapping.
//   * Weights and block scales stream through a private S-deep cp.async ring per warp (L1 bypassed), so the
//     DRAM requests of the next chunks are in flight while the current one is multiplied. Activations either
//     ride the same ring through L1 (M <= 8) or sit XP chunks ahead in registers.
//   * E4M3FN -> BF16 dequant is exact and branch-free: the 7 magnitude bits are moved into the bf16
//     exponent/mantissa field with shifts and masks and then rescaled with one fma.rn.bf16x2 by 2^(120 + e)
//     (bias difference 127 - 7 = 120, block scale 2^e folded in). bf16 subnormal inputs are honoured by
//     fma.rn.bf16x2 on SM80, so E4M3 subnormals and signed zeros decode exactly. Supported scales above
//     2^7 take the warp-uniform two-multiplier path.
//   * bf16 tensor-core mma (m16n8k16, fp32 accumulate).
//
// Requirements: D % 64 == 0, R % 32 == 0, 16-byte aligned x / w_u8, 4-byte aligned scale, 2-byte aligned out.
//
// At M >= 48 the sized _ws export can run woa_bigm_kernel using a suitable workspace: one dequantization
// per weight, activations shared through SMEM, SM-aware inter-CTA split-K with a deterministic reduction.
// Both exports require the value domain above. recover_fp8 checks it once during weight preparation.
// The legacy export ignores its workspace argument for every M.

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <atomic>
#include <cstdint>
#include <cstdlib>
#include <type_traits>

namespace woa_sm80 {

__device__ __forceinline__ uint4 ld_nc_v4(const void* p) {
    uint4 v;
    asm volatile("ld.global.nc.v4.u32 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                 : "l"(p));
    return v;
}

__device__ __forceinline__ uint32_t bf16x2_mul(uint32_t a, uint32_t b) {
    uint32_t d;
    // a * b + (-0): exact product for power-of-two b, keeps the sign of zero.
    asm("fma.rn.bf16x2 %0, %1, %2, %3;\n" : "=r"(d) : "r"(a), "r"(b), "r"(0x80008000u));
    return d;
}


// Four E4M3FN bytes (k0..k3 in byte order) -> two bf16x2 words holding the raw codes as tiny bf16 values
// (sign | 7 magnitude bits placed at bf16 bit 4): lo = (k0, k1), hi = (k2, k3). value = e4m3 * 2^-120.
__device__ __forceinline__ void e4m3x4_split(uint32_t u, uint32_t& l, uint32_t& h) {
    const uint32_t v = __byte_perm(u, 0u, 0x3120);  // bytes: k0 k2 k1 k3
    l = ((v << 4) & 0x07F007F0u) | ((v << 8) & 0x80008000u);
    h = ((v >> 4) & 0x07F007F0u) | (v & 0x80008000u);
}

// Fast-path test: scale is a positive normal power of two <= 2^7 (one exact bf16 multiplier is enough).
__device__ __forceinline__ bool scale_is_slow(float s) {
    const uint32_t b = __float_as_uint(s);
    return ((b - 0x00800000u) > 0x42800000u) | ((b & 0x007FFFFFu) != 0u);
}
// bf16x2 multiplier 2^120 * s for a fast-path scale.
__device__ __forceinline__ uint32_t scale_fast(float s) {
    return ((__float_as_uint(s) >> 16) + 0x3C00u) * 0x00010001u;
}

// fp32 block scale -> (c1, c2) packed bf16x2 multipliers with c1 * c2 = 2^120 * scale (general path).
__device__ __forceinline__ void scale_factors(float s, uint32_t& c1, uint32_t& c2) {
    const uint32_t b = __float_as_uint(s) & 0x7FFFFFFFu;
    const int E = (int)(b >> 23);           // biased fp32 exponent
    const int Ec = E < 134 ? E : 134;       // part folded into c1 (keeps c1 <= 2^127)
    const uint32_t e1 = E == 0 ? 0u : (uint32_t)(Ec + 120);
    const uint32_t c1h = e1 << 7;            // bf16 bits of 2^(Ec - 7)
    const float rem = __uint_as_float(b - ((uint32_t)(Ec - 127) << 23));  // scale / 2^(Ec-127)
    const uint32_t c2h = (uint32_t)__bfloat16_as_ushort(__float2bfloat16_rn(rem)) |
                         (__float_as_uint(s) & 0x80000000u ? 0x8000u : 0u);
    c1 = c1h | (c1h << 16);
    c2 = c2h | (c2h << 16);
}

__device__ __forceinline__ void mma_bf16_16816(float (&c)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                               uint32_t b0, uint32_t b1) {
    asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
        "{%0,%1,%2,%3};\n"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

__device__ __forceinline__ void cp_async16(uint32_t smem_addr, const void* g) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(smem_addr), "l"(g) : "memory");
}
__device__ __forceinline__ void cp_async16_ca(uint32_t smem_addr, const void* g) {
    asm volatile("cp.async.ca.shared.global [%0], [%1], 16;\n" ::"r"(smem_addr), "l"(g) : "memory");
}
__device__ __forceinline__ void cp_async4(uint32_t smem_addr, const void* g) {
    asm volatile("cp.async.ca.shared.global [%0], [%1], 4;\n" ::"r"(smem_addr), "l"(g) : "memory");
}
__device__ __forceinline__ void cp_async_commit() { asm volatile("cp.async.commit_group;\n" ::: "memory"); }
template <int N>
__device__ __forceinline__ void cp_async_wait() { asm volatile("cp.async.wait_group %0;\n" ::"n"(N) : "memory"); }
__device__ __forceinline__ uint4 lds_v4(uint32_t smem_addr) {
    uint4 v;
    asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                 : "r"(smem_addr));
    return v;
}
__device__ __forceinline__ float lds_f32(uint32_t smem_addr) {
    float v;
    asm volatile("ld.shared.f32 %0, [%1];\n" : "=f"(v) : "r"(smem_addr));
    return v;
}


inline int sm_count() {
    static std::atomic<int> cache[64];  // per device ordinal; 0 = not queried yet
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) {
        (void)cudaGetLastError();
        return 0;
    }
    int n = cache[dev].load(std::memory_order_relaxed);
    if (n == 0) {
        if (cudaDeviceGetAttribute(&n, cudaDevAttrMultiProcessorCount, dev) != cudaSuccess || n <= 0) {
            (void)cudaGetLastError();
            return 0;
        }
        cache[dev].store(n, std::memory_order_relaxed);
    }
    return n;
}

// One-time (per device ordinal, per kernel instantiation) opt-in to > 48 KiB dynamic SMEM.
// cudaFuncSetAttribute acts on the CURRENT device's context only, so the "done" bit is kept per device;
// a failed call is retried on the next launch and its error is cleared, so it cannot be reported by the
// cudaGetLastError() of a later, successful launch. Ordinals >= 64 re-apply the idempotent attribute.
template <typename KernelT>
int ensure_smem(KernelT kernel, int smem, std::atomic<uint64_t>& mask) {
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) {
        (void)cudaGetLastError();
        return -3;
    }
    const uint64_t bit = (dev >= 0 && dev < 64) ? (1ULL << dev) : 0ULL;
    if (bit != 0ULL && (mask.load(std::memory_order_acquire) & bit) != 0ULL) return 0;
    if (cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, smem) != cudaSuccess) {
        (void)cudaGetLastError();
        return -3;
    }
    if (bit != 0ULL) mask.fetch_or(bit, std::memory_order_release);
    return 0;
}

template <int MT, int NT, int WN, int WK, int S, int XP, int HM>
struct Cfg {
    static constexpr int NH = HM ? 1 : 2;
    static constexpr int PF = MT * NT * NH;                 // float2 fragments per lane
    static constexpr int XST = MT * NH * 1024;              // activations of one chunk: MT x NH x 2 x (32 x 16 B)
    static constexpr int RING = S * (NT * 640 + (XP == 0 ? XST : 0));  // S x (NT x (512 + 128 B) [+ XST])
    static constexpr int WARP_BYTES = RING > PF * 256 ? RING : PF * 256;
    static constexpr int SMEM = WN * WK * WARP_BYTES;
};

// MT: m16 tiles per CTA (BM = 16*MT), NT: n8 tiles per warp, WN x WK warps (WN along the columns, WK along K),
// S: depth of the per-warp cp.async ring (64-column chunks of weights, scales and activations in flight),
// HM: 1 = M <= 8 (rows 8..15 of the m16 tile are never touched).
template <int MT, int NT, int WN, int WK, int S, int XP, int HM>
__global__ void __launch_bounds__(32 * WN * WK)
woa_kernel(const __nv_bfloat16* __restrict__ x, const uint8_t* __restrict__ w, const float* __restrict__ scale,
           __nv_bfloat16* __restrict__ out, int M, int G, int R, int D, int NCG) {
    using C = Cfg<MT, NT, WN, WK, S, XP, HM>;
    constexpr int BM = 16 * MT;
    constexpr int NH = C::NH;
    constexpr int CS = 64 * WK;
    extern __shared__ __align__(16) unsigned char smem_raw[];
    const int lane = threadIdx.x & 31;
    const int wid = threadIdx.x >> 5;
    const int wk = wid % WK;
    const int wn = wid / WK;
    const int t = lane & 3;
    const int q = lane >> 2;

    // SM-balanced column slabs: group g is cut into NCG slabs of floor/ceil(R / NCG) columns.
    const int g = blockIdx.x / NCG;
    const int ci = blockIdx.x - g * NCG;
    const int r0 = (int)(((long long)ci * R) / NCG), r1 = (int)(((long long)(ci + 1) * R) / NCG);
    const int nq = r0 + wn * (8 * NT) + q;  // column (within the group) of this lane in the warp's tile 0
    const int mw = blockIdx.y * BM;
    const int nloc = (D >> 6) / WK;
    const size_t D8 = (size_t)D * 8;

    unsigned char* const myring = smem_raw + wid * C::WARP_BYTES;
    const uint32_t wbase = (uint32_t)__cvta_generic_to_shared(myring) + lane * 16;
    const uint32_t sbase = wbase + S * NT * 512 - lane * 12;
    const uint8_t* const wptr = w + (size_t)(g * R + nq) * D + 16 * t + (wk << 6);
    const float* const sptr = scale + (t >> 1) + (wk << 1);
    const int ksb = D >> 5;

#pragma unroll
    for (int j = 0; j < NT; ++j) {
        if (nq + j * 8 >= r1) {  // columns owned by the next slab: +0 weights, unit scale
#pragma unroll
            for (int sl = 0; sl < S; ++sl) {
                *reinterpret_cast<uint4*>(myring + (sl * NT + j) * 512 + lane * 16) = make_uint4(0u, 0u, 0u, 0u);
                *reinterpret_cast<float*>(myring + S * NT * 512 + (sl * NT + j) * 128 + lane * 4) = 1.f;
            }
        }
    }
    const uint32_t xbase = wbase + S * NT * 640;  // [slot][i][h][half] x (32 x 16 B)
    const __nv_bfloat16* const xptr = x + (size_t)(mw + q) * (G * D) + (size_t)g * D + 16 * t + (wk << 6);
    const size_t X8 = (size_t)G * D * 8;
#pragma unroll
    for (int ih = 0; ih < (XP == 0 ? MT * NH : 0); ++ih) {
        if (mw + q + ih * 8 >= M) {  // rows past M: zero activations
#pragma unroll
            for (int sl = 0; sl < S; ++sl) {
                *reinterpret_cast<uint4*>(myring + S * NT * 640 + (sl * MT * NH + ih) * 1024 + lane * 16) = make_uint4(0u, 0u, 0u, 0u);
                *reinterpret_cast<uint4*>(myring + S * NT * 640 + (sl * MT * NH + ih) * 1024 + 512 + lane * 16) = make_uint4(0u, 0u, 0u, 0u);
            }
        }
    }
    auto issue = [&](int c) {
        const int slot = c % S;
#pragma unroll
        for (int ih = 0; ih < (XP == 0 ? MT * NH : 0); ++ih) {
            if (mw + q + ih * 8 < M) {
                cp_async16_ca(xbase + (slot * MT * NH + ih) * 1024, xptr + ih * X8 + c * CS);
                cp_async16_ca(xbase + (slot * MT * NH + ih) * 1024 + 512, xptr + ih * X8 + c * CS + 8);
            }
        }
#pragma unroll
        for (int j = 0; j < NT; ++j) {
            if (nq + j * 8 < r1) {
                cp_async16(wbase + (slot * NT + j) * 512, wptr + j * D8 + c * CS);
                cp_async4(sbase + (slot * NT + j) * 128,
                          sptr + (size_t)((g * R + nq + j * 8) >> 5) * ksb + c * (CS >> 5));
            }
        }
    };
#pragma unroll
    for (int c = 0; c < S; ++c) {
        if (c < nloc) issue(c);
        cp_async_commit();
    }

    // XP > 0: activations ride XP chunks ahead in registers instead of the ring.
    constexpr int XR = XP > 0 ? XP : 1;
    uint4 xs[XR][2][MT][NH];
    auto load_x = [&](int p, int c) {
#pragma unroll
        for (int i = 0; i < MT; ++i)
#pragma unroll
            for (int h = 0; h < NH; ++h) {
                if (mw + q + (i * NH + h) * 8 < M) {
                    xs[p][0][i][h] = ld_nc_v4(xptr + (i * NH + h) * X8 + c * CS);
                    xs[p][1][i][h] = ld_nc_v4(xptr + (i * NH + h) * X8 + c * CS + 8);
                } else {
                    xs[p][0][i][h] = make_uint4(0u, 0u, 0u, 0u);
                    xs[p][1][i][h] = make_uint4(0u, 0u, 0u, 0u);
                }
            }
    };
    if constexpr (XP > 0) {
#pragma unroll
        for (int p = 0; p < XP; ++p)
            if (p < nloc) load_x(p, p);
    }

    float acc[MT][NT][4];
#pragma unroll
    for (int i = 0; i < MT; ++i)
#pragma unroll
        for (int j = 0; j < NT; ++j)
#pragma unroll
            for (int e = 0; e < 4; ++e) acc[i][j][e] = 0.f;

    for (int c0 = 0; c0 < nloc; c0 += XR) {
#pragma unroll
      for (int p = 0; p < XR; ++p) {
        const int c = c0 + p;
        if (c >= nloc) break;
        cp_async_wait<S - 1>();
        const int slot = c % S;
        uint4 wv[NT];
        float sv[NT];
        bool slow = false;
#pragma unroll
        for (int j = 0; j < NT; ++j) {
            wv[j] = lds_v4(wbase + (slot * NT + j) * 512);
            sv[j] = lds_f32(sbase + (slot * NT + j) * 128);
            slow |= scale_is_slow(sv[j]);
        }
        if constexpr (XP == 0) {
#pragma unroll
            for (int i = 0; i < MT; ++i)
#pragma unroll
                for (int h = 0; h < NH; ++h) {
                    xs[0][0][i][h] = lds_v4(xbase + (slot * MT * NH + i * NH + h) * 1024);
                    xs[0][1][i][h] = lds_v4(xbase + (slot * MT * NH + i * NH + h) * 1024 + 512);
                }
        }
        // refill this ring slot (the registers above already hold its previous content)
        if (c + S < nloc) issue(c + S);
        cp_async_commit();

        auto step = [&](int s, const uint32_t (&b)[NT][2]) {
#pragma unroll
            for (int i = 0; i < MT; ++i) {
                const uint4 lo = xs[p][s >> 1][i][0];
                const uint4 hi = HM ? make_uint4(0u, 0u, 0u, 0u) : xs[p][s >> 1][i][NH - 1];
                const uint32_t a0 = (s & 1) ? lo.z : lo.x, a2 = (s & 1) ? lo.w : lo.y;
                const uint32_t a1 = (s & 1) ? hi.z : hi.x, a3 = (s & 1) ? hi.w : hi.y;
#pragma unroll
                for (int j = 0; j < NT; ++j) mma_bf16_16816(acc[i][j], a0, a1, a2, a3, b[j][0], b[j][1]);
            }
        };
        if (__builtin_expect(__any_sync(0xFFFFFFFFu, slow), 0)) {
#pragma unroll
            for (int s = 0; s < 4; ++s) {
                uint32_t b[NT][2];
#pragma unroll
                for (int j = 0; j < NT; ++j) {
                    uint32_t c1, c2, l, h;
                    scale_factors(sv[j], c1, c2);
                    e4m3x4_split(s == 0 ? wv[j].x : s == 1 ? wv[j].y : s == 2 ? wv[j].z : wv[j].w, l, h);
                    b[j][0] = bf16x2_mul(bf16x2_mul(l, c1), c2);
                    b[j][1] = bf16x2_mul(bf16x2_mul(h, c1), c2);
                }
                step(s, b);
            }
        } else {
#pragma unroll
            for (int s = 0; s < 4; ++s) {
                uint32_t b[NT][2];
#pragma unroll
                for (int j = 0; j < NT; ++j) {
                    const uint32_t c1 = scale_fast(sv[j]);
                    uint32_t l, h;
                    e4m3x4_split(s == 0 ? wv[j].x : s == 1 ? wv[j].y : s == 2 ? wv[j].z : wv[j].w, l, h);
                    b[j][0] = bf16x2_mul(l, c1);
                    b[j][1] = bf16x2_mul(h, c1);
                }
                step(s, b);
            }
        }
        if constexpr (XP > 0) {
            if (c + XP < nloc) load_x(p, c + XP);
        }
      }
    }

    // Reduce the WK partial tiles (they live in the, now idle, weight rings) in a fixed order.
    constexpr int PF = C::PF;
    float2* const red = reinterpret_cast<float2*>(smem_raw);
    constexpr int RS = C::WARP_BYTES / 8;  // float2 stride between warps
#pragma unroll
    for (int i = 0; i < MT; ++i)
#pragma unroll
        for (int j = 0; j < NT; ++j)
#pragma unroll
            for (int h = 0; h < NH; ++h)
                red[wid * RS + ((i * NT + j) * NH + h) * 32 + lane] = make_float2(acc[i][j][2 * h], acc[i][j][2 * h + 1]);
    __syncthreads();
    __nv_bfloat16* const optr = out + (size_t)(mw + q) * (G * R) + g * R;
    const size_t O8 = (size_t)G * R * 8;
    for (int p = wk; p < PF; p += WK) {
        float2 sum = red[wn * WK * RS + p * 32 + lane];
#pragma unroll
        for (int k = 1; k < WK; ++k) {
            const float2 v = red[(wn * WK + k) * RS + p * 32 + lane];
            sum.x += v.x;
            sum.y += v.y;
        }
        const int h = p % NH;
        const int j = (p / NH) % NT;
        const int i = (p / NH) / NT;
        if (mw + q + (i * 2 + h) * 8 < M) {
            const __nv_bfloat162 o = __floats2bfloat162_rn(sum.x, sum.y);
            const int n = r0 + (wn * NT + j) * 8 + 2 * t;
            __nv_bfloat16* dst = optr + (i * 2 + h) * O8 + n;
            if (n < r1) dst[0] = o.x;
            if (n + 1 < r1) dst[1] = o.y;
        }
    }
}

// rp4: CTAs per SM the grid is sized for, in quarters.
template <int MT, int NT, int WN, int WK, int S, int XP, int HM>
int launch(const void* x, const void* w, const void* s, void* out, int M, int G, int R, int D, int rp4,
           cudaStream_t st) {
    using C = Cfg<MT, NT, WN, WK, S, XP, HM>;
    constexpr int BM = 16 * MT;
    if (D % (64 * WK) != 0 || (HM && M > 8) || WK * 32 > 1024) return -1;
    const int nsm = sm_count();
    if (nsm <= 0) return -1;
    const int gm = 1 + (M - 1) / BM;
    if (gm > 65535) return -1;
    int ncg = (nsm * rp4) / (4LL * G * gm);       // column slabs per group that fill the SMs exactly
    const int need = 1 + (R - 1) / (8 * NT * WN);  // ... but a slab must fit WN * NT tiles
    if (ncg < need) ncg = need;
    if (ncg < 1) ncg = 1;
    if (ncg > R) ncg = R;
    if (C::SMEM > 160 * 1024) return -4;
    if constexpr (C::SMEM > 48 * 1024) {
        static std::atomic<uint64_t> mask{0};
        if (ensure_smem(woa_kernel<MT, NT, WN, WK, S, XP, HM>, C::SMEM, mask) != 0) return -3;
    }
    dim3 grid((unsigned)(G * ncg), (unsigned)gm);
    woa_kernel<MT, NT, WN, WK, S, XP, HM><<<grid, 32 * WN * WK, C::SMEM, st>>>(
        static_cast<const __nv_bfloat16*>(x), static_cast<const uint8_t*>(w), static_cast<const float*>(s),
        static_cast<__nv_bfloat16*>(out), M, G, R, D, ncg);
    return (int)cudaGetLastError();
}

// Picks the tile count for the SM-balanced slab width (M <= 16 kernels: one row slab).
template <int WK, int S, int XP, int HM>
int launch_small(const void* x, const void* w, const void* s, void* out, int M, int G, int R, int D,
                 cudaStream_t st) {
    const int nsm = sm_count();
    if (nsm <= 0) return -1;
    int ncg = nsm / G;
    if (ncg < 1) ncg = 1;
    if (ncg > R) ncg = R;
    const int cols = 1 + (R - 1) / ncg;
    if (cols <= 8) return launch<1, 1, 1, WK, S, XP, HM>(x, w, s, out, M, G, R, D, 4, st);
    if (cols <= 16) return launch<1, 2, 1, WK, S, XP, HM>(x, w, s, out, M, G, R, D, 4, st);
    if (cols <= 24) return launch<1, 3, 1, WK, S, XP, HM>(x, w, s, out, M, G, R, D, 4, st);
    return launch<1, 4, 1, WK, S, XP, HM>(x, w, s, out, M, G, R, D, 4, st);
}


// =========================================================================================================
// Large-M path (M >= 48): one dequantization per weight + SM-aware inter-CTA split-K
// =========================================================================================================
// Why a second kernel. woa_kernel keeps the activations in per-thread registers, so a CTA covers at most
// 48 rows and every row slab dequantizes the whole weight slice again (M = 192: 4x). Measured on a 108-SM
// GA100-class part (Nsight Compute), that kernel is issue / latency bound at M >= 48 (8 warps per SM at 186
// registers, ~0.5 issued instructions per scheduler and cycle), not L2 bound: splitting ITS K range across
// CTAs cut its L2 traffic by ~30% and left the run time unchanged. What removes work is dequantizing each
// weight once, i.e. one CTA covering all M rows of its columns:
//   * Swapped operands: the mma computes out^T = W x^T. A (16 x 16) = dequantized weights of 16 output
//     columns, B (16 x 8) = 8 tokens of the activations. With the fragment-permuted K mapping of woa_kernel
//     (thread t owns physical k [16t, 16t + 16), step s takes k 16t + 4s + 0..3) both operands land in the
//     register order mma wants without a single move: B = one 16-byte SMEM read per 8 tokens and two steps,
//     A = the bf16 pairs the exact E4M3 decode produces for columns q and q + 8.
//   * The CTA stages its [BM x 64] activation chunk in SMEM (cp.async, 144-byte rows: the 16-byte fragment
//     reads of a warp are bank-conflict free) and all warps of the CTA read it from there.
//   * Each warp owns 16 * CW output columns and ALL BM tokens; its weights stream through a private cp.async
//     ring exactly as in woa_kernel and are dequantized once per chunk.
//   * Covering all tokens leaves only G * ceil(R / BN) column tiles (G = 2, R = 1024, BN = 64: 32), fewer than
//     the SMs. The K range is therefore split over KS CTAs (grid.z), KS chosen from the SM count so the grid
//     fills one wave: KS = clamp(floor(nsm * cps / (G * ncols * gm)), 1, 16). Chunks are dealt out
//     floor/ceil-balanced, so any KS works (not only powers of two).
//   * KS > 1: each CTA writes its FP32 tile to part[z][M][G * R]; woa_splitk_reduce adds the KS partials in
//     the fixed order z = 0, 1, ..., KS - 1 and rounds once to bf16 (deterministic, no atomics).
//     KS == 1: the CTA writes bf16 directly (no workspace, no second kernel).

// TT: n8 token tiles per CTA (BM = 8 * TT tokens), CW: m16 column tiles per warp, WN: warps (along the
// columns, BN = 16 * CW * WN), S: cp.async pipeline depth in 64-wide K chunks.
template <int TT, int CW, int WN, int S>
struct BigCfg {
    static constexpr int BM = 8 * TT;
    static constexpr int BN = 16 * CW * WN;
    static constexpr int NJ = 2 * CW;               // 16-byte weight pieces per lane and chunk (cols q, q + 8)
    static constexpr int XROW = 144;                // 64 bf16 + 16 B skew
    static constexpr int XST = BM * XROW;           // one staged activation chunk
    static constexpr int WRING = S * NJ * 640;      // per warp: S x NJ x (512 B codes + 128 B scales)
    static constexpr int SMEM = S * XST + WN * WRING;
};

// L1-allocating (.ca): the activations are L2-resident and re-read by many CTAs, where the L1 path delivers
// roughly twice the bytes per SM of the L1-bypassing one. src_bytes = 0 zero-fills the 16 bytes.
__device__ __forceinline__ void cp_async16_zfill(uint32_t smem_addr, const void* g, int src_bytes) {
    asm volatile("cp.async.ca.shared.global [%0], [%1], 16, %2;\n" ::"r"(smem_addr), "l"(g), "r"(src_bytes)
                 : "memory");
}

template <int TT, int CW, int WN, int S>
__global__ void __launch_bounds__(32 * WN)
woa_bigm_kernel(const __nv_bfloat16* __restrict__ x, const uint8_t* __restrict__ w, const float* __restrict__ scale,
                __nv_bfloat16* __restrict__ out, float* __restrict__ part, int M, int G, int R, int D, int ncg) {
    using C = BigCfg<TT, CW, WN, S>;
    static_assert(S >= 2, "the chunk pipeline needs at least two stages");
    constexpr int NTH = 32 * WN;
    constexpr int NJ = C::NJ;
    extern __shared__ __align__(16) unsigned char smem_raw[];
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int wn = tid >> 5;
    const int t = lane & 3;
    const int q = lane >> 2;

    const int g = blockIdx.x / ncg;
    const int n0 = (blockIdx.x - g * ncg) * C::BN;   // first column (within the group) of this CTA
    const int nq = n0 + wn * (16 * CW) + q;          // column of weight piece j = nq + 8 j (j = 2 w + e)
    const int mw = blockIdx.y * C::BM;
    const int nch = D >> 6;
    const int KS = (int)gridDim.z;
    const int c_lo = (int)(((long long)blockIdx.z * nch) / KS);
    const int nloc = (int)(((long long)(blockIdx.z + 1) * nch) / KS) - c_lo;

    const uint32_t xs_base = (uint32_t)__cvta_generic_to_shared(smem_raw);
    unsigned char* const myring = smem_raw + S * C::XST + wn * C::WRING;
    const uint32_t wbase = (uint32_t)__cvta_generic_to_shared(myring) + lane * 16;
    const uint32_t sbase = wbase + S * NJ * 512 - lane * 12;
    const size_t D8 = (size_t)D * 8;
    const uint8_t* const wptr = w + (size_t)(g * R + nq) * D + 16 * t + ((size_t)c_lo << 6);
    const float* const sptr = scale + (t >> 1) + (c_lo << 1);
    const int ksb = D >> 5;

#pragma unroll
    for (int j = 0; j < NJ; ++j) {
        if (nq + j * 8 >= R) {  // columns past R: +0 weights, unit scale, never loaded
#pragma unroll
            for (int sl = 0; sl < S; ++sl) {
                *reinterpret_cast<uint4*>(myring + (sl * NJ + j) * 512 + lane * 16) = make_uint4(0u, 0u, 0u, 0u);
                *reinterpret_cast<float*>(myring + S * NJ * 512 + (sl * NJ + j) * 128 + lane * 4) = 1.f;
            }
        }
    }
    // Activation chunk c: BM rows x 8 pieces of 16 B, rows >= M zero-filled (src-size 0, source = x itself).
    // Thread tid copies pieces p = tid + NTH * u, i.e. the 16-byte column tid % 8 of rows tid / 8 + RS * u
    // (RS = NTH / 8): one base pointer and constant strides, valid rows are exactly u < xvalid.
    static_assert(NTH % 8 == 0, "piece column must be thread-invariant");
    constexpr int RS = NTH / 8;
    constexpr int XPT = (C::BM + RS - 1) / RS;   // pieces per thread
    const int r0 = tid >> 3;
    const int xvalid = (M - mw - r0 + RS - 1) / RS;   // pieces of this thread with row < M (may be <= 0)
    const __nv_bfloat16* const xb0 =
        x + (size_t)(mw + r0) * ((size_t)G * D) + (size_t)g * D + ((size_t)c_lo << 6) + (tid & 7) * 8;
    const size_t xstride = (size_t)RS * G * D;
    const uint32_t xd0 = xs_base + (uint32_t)(r0 * C::XROW + (tid & 7) * 16);
    auto issue = [&](int c, int slot) {
        const __nv_bfloat16* const xb = xb0 + ((size_t)c << 6);
#pragma unroll
        for (int u = 0; u < XPT; ++u) {
            if (C::BM % RS == 0 || r0 + RS * u < C::BM) {
                const bool ok = u < xvalid;
                cp_async16_zfill(xd0 + slot * C::XST + u * RS * C::XROW, ok ? (const void*)(xb + u * xstride) : (const void*)x,
                                 ok ? 16 : 0);
            }
        }
#pragma unroll
        for (int j = 0; j < NJ; ++j) {
            if (nq + j * 8 < R) {
                cp_async16(wbase + (slot * NJ + j) * 512, wptr + j * D8 + ((size_t)c << 6));
                cp_async4(sbase + (slot * NJ + j) * 128, sptr + (size_t)((g * R + nq + j * 8) >> 5) * ksb + (c << 1));
            }
        }
    };
#pragma unroll
    for (int c = 0; c < S - 1; ++c) {
        if (c < nloc) issue(c, c);
        cp_async_commit();
    }

    // acc[w][n]: c0, c1 = column 16w + q, tokens 8n + 2t, 8n + 2t + 1; c2, c3 = column 16w + q + 8, same tokens.
    float acc[CW][TT][4];
#pragma unroll
    for (int i = 0; i < CW; ++i)
#pragma unroll
        for (int n = 0; n < TT; ++n)
#pragma unroll
            for (int e = 0; e < 4; ++e) acc[i][n][e] = 0.f;

    // B fragment of thread (q, t) for token tile n: token 8n + q, physical k [16t + 8 * half, +8) = 16 bytes.
    const uint32_t xa = xs_base + q * C::XROW + t * 32;
    for (int c = 0; c < nloc; ++c) {
        cp_async_wait<S - 2>();
        __syncthreads();  // chunk c is in SMEM for every warp, and every warp is done with chunk c - 1
        if (c + S - 1 < nloc) issue(c + S - 1, (c + S - 1) % S);
        cp_async_commit();
        const int slot = c % S;
        uint4 wv[NJ];
        float sv[NJ];
        bool slow = false;
#pragma unroll
        for (int j = 0; j < NJ; ++j) {
            wv[j] = lds_v4(wbase + (slot * NJ + j) * 512);
            sv[j] = lds_f32(sbase + (slot * NJ + j) * 128);
            slow |= scale_is_slow(sv[j]);
        }
        const uint32_t xc = xa + slot * C::XST;
        // Two k16 steps per 16-byte B read: dequantize A for both, then sweep the token tiles in pairs so two
        // mma on the same accumulator are 2 * CW mma apart.
        auto chunk = [&](auto slow_tag) {
            constexpr bool SLOW = decltype(slow_tag)::value;
#pragma unroll
            for (int half = 0; half < 2; ++half) {
                uint32_t a[2][CW][4];
#pragma unroll
                for (int s2 = 0; s2 < 2; ++s2) {
                    const int s = half * 2 + s2;
#pragma unroll
                    for (int i = 0; i < CW; ++i) {
#pragma unroll
                        for (int e = 0; e < 2; ++e) {  // e = 0: column q (a0, a2), e = 1: column q + 8 (a1, a3)
                            const uint4& v = wv[2 * i + e];
                            uint32_t l, h;
                            e4m3x4_split(s == 0 ? v.x : s == 1 ? v.y : s == 2 ? v.z : v.w, l, h);
                            if constexpr (SLOW) {
                                uint32_t c1, c2;
                                scale_factors(sv[2 * i + e], c1, c2);
                                a[s2][i][e] = bf16x2_mul(bf16x2_mul(l, c1), c2);
                                a[s2][i][2 + e] = bf16x2_mul(bf16x2_mul(h, c1), c2);
                            } else {
                                const uint32_t c1 = scale_fast(sv[2 * i + e]);
                                a[s2][i][e] = bf16x2_mul(l, c1);
                                a[s2][i][2 + e] = bf16x2_mul(h, c1);
                            }
                        }
                    }
                }
                constexpr int NG = (TT % 2 == 0) ? 2 : 1;
#pragma unroll
                for (int n0g = 0; n0g < TT; n0g += NG) {
                    uint4 bv[NG];
#pragma unroll
                    for (int nn = 0; nn < NG; ++nn) bv[nn] = lds_v4(xc + (8 * (n0g + nn)) * C::XROW + half * 16);
#pragma unroll
                    for (int nn = 0; nn < NG; ++nn)
#pragma unroll
                        for (int i = 0; i < CW; ++i)
                            mma_bf16_16816(acc[i][n0g + nn], a[0][i][0], a[0][i][1], a[0][i][2], a[0][i][3],
                                           bv[nn].x, bv[nn].y);
#pragma unroll
                    for (int nn = 0; nn < NG; ++nn)
#pragma unroll
                        for (int i = 0; i < CW; ++i)
                            mma_bf16_16816(acc[i][n0g + nn], a[1][i][0], a[1][i][1], a[1][i][2], a[1][i][3],
                                           bv[nn].z, bv[nn].w);
                }
            }
        };
        if (__builtin_expect(__any_sync(0xFFFFFFFFu, slow), 0)) chunk(std::true_type{});
        else chunk(std::false_type{});
    }

    // Epilogue: thread (q, t) holds columns cb + 16i + q (+8) for tokens 8n + 2t (+1).
    const int cb = n0 + wn * (16 * CW) + q;
    const size_t ldo = (size_t)G * R;
    float* const pz = KS > 1 ? part + (size_t)blockIdx.z * M * ldo + (size_t)g * R : nullptr;
    __nv_bfloat16* const og = out + (size_t)g * R;
#pragma unroll
    for (int n = 0; n < TT; ++n)
#pragma unroll
        for (int r2 = 0; r2 < 2; ++r2) {
            const int row = mw + 8 * n + 2 * t + r2;
            if (row < M) {
#pragma unroll
                for (int i = 0; i < CW; ++i)
#pragma unroll
                    for (int e = 0; e < 2; ++e) {
                        const int col = cb + 16 * i + 8 * e;
                        if (col < R) {
                            const float v = acc[i][n][2 * e + r2];
                            if (KS > 1) __stcg(pz + (size_t)row * ldo + col, v);
                            else og[(size_t)row * ldo + col] = __float2bfloat16_rn(v);
                        }
                    }
            }
        }
}

// Split-K finish: out[m, c] = bf16(part[0][m][c] + part[1][m][c] + ... + part[ks-1][m][c]), summed in this
// fixed order (deterministic). Four columns per thread, loads issued in batches of four.
__global__ void __launch_bounds__(256)
woa_splitk_reduce(const float* __restrict__ part, __nv_bfloat16* __restrict__ out, int n4, size_t mn, int ks) {
    const int i = blockIdx.x * 256 + threadIdx.x;
    if (i >= n4) return;
    const float4* p = reinterpret_cast<const float4*>(part) + i;
    const size_t st = mn / 4;
    float4 a = __ldcg(p);
    int k = 1;
    for (; k + 3 < ks; k += 4) {
        const float4 v0 = __ldcg(p + (size_t)k * st), v1 = __ldcg(p + (size_t)(k + 1) * st);
        const float4 v2 = __ldcg(p + (size_t)(k + 2) * st), v3 = __ldcg(p + (size_t)(k + 3) * st);
        a.x += v0.x; a.y += v0.y; a.z += v0.z; a.w += v0.w;
        a.x += v1.x; a.y += v1.y; a.z += v1.z; a.w += v1.w;
        a.x += v2.x; a.y += v2.y; a.z += v2.z; a.w += v2.w;
        a.x += v3.x; a.y += v3.y; a.z += v3.z; a.w += v3.w;
    }
    for (; k < ks; ++k) {
        const float4 v = __ldcg(p + (size_t)k * st);
        a.x += v.x; a.y += v.y; a.z += v.z; a.w += v.w;
    }
    const __nv_bfloat162 lo = __floats2bfloat162_rn(a.x, a.y);
    const __nv_bfloat162 hi = __floats2bfloat162_rn(a.z, a.w);
    uint2 o;
    o.x = *reinterpret_cast<const uint32_t*>(&lo);
    o.y = *reinterpret_cast<const uint32_t*>(&hi);
    reinterpret_cast<uint2*>(out)[i] = o;
}

constexpr int kMaxSplitK = 16;

// HDLAB_WOA_SPLITK (read once per process): unset / "0" = SM-aware automatic split, "1".."16" = force KS.
inline int env_splitk() {
    static const int v = [] {
        const char* e = std::getenv("HDLAB_WOA_SPLITK");
        const int n = e ? std::atoi(e) : 0;
        return (n >= 1 && n <= kMaxSplitK) ? n : 0;
    }();
    return v;
}

// Geometry of one large-M configuration and the split count it will run with.
struct BigPlan {
    int gm, ncg, ks;
};

// cps: CTAs per SM the grid is sized for (the configuration's SMEM / register footprint allows it).
// KS fills one wave: floor(nsm * cps / tiles), clamped to [1, min(16, D / 64)]; a requested KS (> 0) wins.
inline BigPlan big_plan(int BM, int BN, int cps, int M, int G, int R, int D, int nsm, int requested) {
    BigPlan p;
    p.gm = 1 + (M - 1) / BM;
    p.ncg = 1 + (R - 1) / BN;
    const int64_t tiles = int64_t(G) * p.ncg * p.gm;
    int ks = requested > 0 ? requested : env_splitk();
    if (ks <= 0) ks = (nsm * cps) / (tiles > 0 ? tiles : 1);
    const int kmax = (D >> 6) < kMaxSplitK ? (D >> 6) : kMaxSplitK;
    if (ks > kmax) ks = kmax;
    if (ks < 1) ks = 1;
    p.ks = ks;
    return p;
}

inline int64_t big_ws_bytes(const BigPlan& p, int M, int G, int R) {
    return p.ks > 1 ? (int64_t)p.ks * M * G * R * (int64_t)sizeof(float) : 0;
}

// A rejected plan has launched nothing. The sized production entry point then dispatches v7.
template <int TT, int CW, int WN, int S, int CPS>
int launch_bigm(const void* x, const void* w, const void* s, void* out, void* ws, int64_t ws_bytes, int M, int G,
                int R, int D, int requested, cudaStream_t st) {
    using C = BigCfg<TT, CW, WN, S>;
    static_assert(C::SMEM * CPS <= 160 * 1024, "configuration does not fit CPS CTAs per SM");
    if (D % 64 != 0 || R % 32 != 0) return -1;
    const int nsm = sm_count();
    if (nsm <= 0) return -1;
    const BigPlan p = big_plan(C::BM, C::BN, CPS, M, G, R, D, nsm, requested);
    if (p.gm > 65535 || ws == nullptr || (reinterpret_cast<uintptr_t>(ws) & 15u) != 0u ||
        (reinterpret_cast<uintptr_t>(out) & 7u) != 0u || ws_bytes < big_ws_bytes(p, M, G, R)) return -1;
    if constexpr (C::SMEM > 48 * 1024) {
        static std::atomic<uint64_t> mask{0};
        if (ensure_smem(woa_bigm_kernel<TT, CW, WN, S>, C::SMEM, mask) != 0) return -3;
    }
    dim3 grid((unsigned)(G * p.ncg), (unsigned)p.gm, (unsigned)p.ks);
    woa_bigm_kernel<TT, CW, WN, S><<<grid, 32 * WN, C::SMEM, st>>>(
        static_cast<const __nv_bfloat16*>(x), static_cast<const uint8_t*>(w), static_cast<const float*>(s),
        static_cast<__nv_bfloat16*>(out), static_cast<float*>(ws), M, G, R, D, p.ncg);
    if (p.ks > 1) {
        cudaError_t err = cudaGetLastError();
        if (err != cudaSuccess) return static_cast<int>(err);
        const size_t mn = (size_t)M * G * R;
        const int n4 = (int)(mn / 4);
        woa_splitk_reduce<<<(unsigned)(1 + (n4 - 1) / 256), 256, 0, st>>>(
            static_cast<const float*>(ws), static_cast<__nv_bfloat16*>(out), n4, mn, p.ks);
    }
    return (int)cudaGetLastError();
}

template <int TT, int CW, int WN, int S, int CPS>
int64_t bigm_ws(int M, int G, int R, int D, int requested) {
    using C = BigCfg<TT, CW, WN, S>;
    const int nsm = sm_count();
    if (nsm <= 0) return 0;
    return big_ws_bytes(big_plan(C::BM, C::BN, CPS, M, G, R, D, nsm, requested), M, G, R);
}

// ---------------------------------------------------------------------------------------------------------
// Dispatch
// ---------------------------------------------------------------------------------------------------------
// The single-pass family (v7 tuning, 40-layer CUDA Graph, G = 2, R = 1024, D = 4096, 110 SMs), unchanged.
inline int run_single(const void* x, const void* w_u8, const void* scale, void* out, int M, int G, int R, int D,
                      cudaStream_t stream) {
    int rc = -1;
    if (M <= 8) rc = launch_small<8, 2, 0, 1>(x, w_u8, scale, out, M, G, R, D, stream);
    else if (M <= 16) rc = launch_small<16, 1, 1, 0>(x, w_u8, scale, out, M, G, R, D, stream);
    else if (M <= 32) rc = launch<2, 3, 1, 16, 1, 1, 0>(x, w_u8, scale, out, M, G, R, D, 4, stream);
    else if (M <= 48) rc = launch<1, 4, 2, 8, 1, 1, 0>(x, w_u8, scale, out, M, G, R, D, 4, stream);
    else if (M <= 96) rc = launch<3, 5, 1, 8, 1, 1, 0>(x, w_u8, scale, out, M, G, R, D, 4, stream);
    else rc = launch<3, 5, 1, 4, 1, 1, 0>(x, w_u8, scale, out, M, G, R, D, 8, stream);
    if (rc >= 0) return rc;
    return launch<1, 4, 1, 1, 2, 1, 0>(x, w_u8, scale, out, M, G, R, D, 4, stream);  // any D % 64 == 0
}

// Large-M family. Measured on a 110-SM GA100-class part (40-layer CUDA Graph, 40 distinct weight sets,
// G = 2, R = 1024, D = 4096, A/B interleaved, best of 40 rounds), ms per 40 layers, single-pass -> this path:
//   M =  48: 0.680 -> 0.666     M =  64: 0.888 -> 0.755     M =  80: 0.934 -> 0.829     M =  96: 0.951 -> 0.928
//   M = 112: 1.566 -> 1.084     M = 128: 1.558 -> 1.097     M = 160: 1.524 -> 1.282     M = 192: 1.535 -> 1.496
// The winner is one shape family: 4 warps of 16 columns (BN = 64), two CTAs per SM, the token tile covering
// the batch up to M = 128 and two token slabs above (dequantizing twice beats the register cost of > 128
// tokens per warp). Below M = 48 the single-pass kernel is used.
constexpr int BIGM_MIN_M = 48;
#define WOA_BIGM_TABLE(X)                                                   \
    X(48, 6, 2, 4, 3, 2)      /*  M <= 48 : one slab of 48 tokens       */ \
    X(64, 8, 1, 8, 3, 2)      /*  M <= 64 : one slab of 64              */ \
    X(80, 10, 1, 4, 3, 2)     /*  M <= 80                               */ \
    X(96, 12, 1, 4, 2, 2)     /*  M <= 96                               */ \
    X(112, 14, 1, 4, 3, 2)    /*  M <= 112                              */ \
    X(128, 16, 1, 4, 3, 2)    /*  M <= 128                              */ \
    X(160, 10, 1, 4, 3, 2)    /*  M <= 160: two slabs of 80             */ \
    X(192, 12, 1, 4, 2, 2)    /*  M <= 192: two slabs of 96             */ \
    X(224, 14, 1, 4, 3, 2)    /*  M <= 224: two slabs of 112            */ \
    X(1 << 30, 16, 1, 4, 3, 2) /* larger M: slabs of 128               */

inline int64_t bigm_ws_bytes(int M, int G, int R, int D, int requested) {
#define WOA_BIGM_WS(mmax, tt, cw, wn, s, cps) \
    if (M <= mmax) return bigm_ws<tt, cw, wn, s, cps>(M, G, R, D, requested);
    WOA_BIGM_TABLE(WOA_BIGM_WS)
#undef WOA_BIGM_WS
    return 0;
}

inline int run_bigm(const void* x, const void* w_u8, const void* scale, void* out, void* ws, int64_t ws_bytes,
                    int M, int G, int R, int D, int requested, cudaStream_t stream) {
#define WOA_BIGM_RUN(mmax, tt, cw, wn, s, cps) \
    if (M <= mmax)                             \
        return launch_bigm<tt, cw, wn, s, cps>(x, w_u8, scale, out, ws, ws_bytes, M, G, R, D, requested, stream);
    WOA_BIGM_TABLE(WOA_BIGM_RUN)
#undef WOA_BIGM_RUN
    return -1;
}

inline bool shape_ok(int M, int G, int R, int D) {
    if (M <= 0 || G <= 0 || R <= 0 || D <= 0 || D % 64 != 0 || R % 32 != 0) return false;
    const int64_t cols = int64_t(G) * R;
    return cols <= INT32_MAX && M <= (4LL * INT32_MAX) / cols;
}

inline bool args_ok(const void* x, const void* w_u8, const void* scale, const void* out, int M, int G, int R, int D) {
    if (!shape_ok(M, G, R, D)) return false;
    if (x == nullptr || w_u8 == nullptr || scale == nullptr || out == nullptr) return false;
    if ((reinterpret_cast<uintptr_t>(x) | reinterpret_cast<uintptr_t>(w_u8)) & 15u) return false;
    if (reinterpret_cast<uintptr_t>(scale) & 3u) return false;
    if (reinterpret_cast<uintptr_t>(out) & 1u) return false;
    return true;
}

// Does this call take the large-M kernel? requested: 0 = automatic, 1 = single pass, >= 2 = forced KS.
inline bool use_bigm(int M, int requested) {
    const int req = requested ? requested : env_splitk();
    return M >= BIGM_MIN_M && req != 1;
}

}  // namespace woa_sm80

#ifdef WOA_TUNE
// Tuning hooks.
//   sm80_woa_tune     : single-pass family, cfg = MT | NT<<4 | WN<<8 | log2(WK)<<12 | S<<16 | XP<<20 | HM<<24 | RP4<<25
//   sm80_woa_tune_big : large-M family, cfg = TT | CW<<8 | WN<<12 | S<<16 | CPS<<20, ks = 0 (SM-aware) or forced
#define WOA_TUNE_CFGS(X) \
    X(1, 3, 1, 8, 2, 0, 1) X(1, 3, 1, 8, 3, 0, 1) X(1, 3, 1, 16, 1, 1, 0) X(1, 3, 1, 16, 1, 2, 0) X(2, 3, 1, 16, 1, 1, 0) \
    X(1, 4, 2, 8, 1, 1, 0) X(1, 8, 1, 8, 1, 1, 0) X(3, 3, 1, 8, 1, 1, 0) X(3, 5, 1, 8, 1, 1, 0) X(3, 5, 1, 4, 1, 1, 0)
extern "C" int sm80_woa_tune(const void* x, const void* w_u8, const void* scale, void* out, int M, int G, int R,
                             int D, int cfg, cudaStream_t stream) {
    using namespace woa_sm80;
    if (M <= 0) return 0;
    const int rp4 = cfg >> 25;
#define WOA_CASE(mt, nt, wn, wk, ss, xp, hm)                                                              \
    if ((cfg & 0x1FFFFFF) == (mt | nt << 4 | wn << 8 | (wk == 4 ? 2 : wk == 8 ? 3 : 4) << 12 | ss << 16 | \
                              xp << 20 | hm << 24))                                                       \
        return launch<mt, nt, wn, wk, ss, xp, hm>(x, w_u8, scale, out, M, G, R, D, rp4, stream);
    WOA_TUNE_CFGS(WOA_CASE)
#undef WOA_CASE
    return -1;
}
#define WOA_TUNE_BIG(X)                                                                                  \
    X(6, 2, 4, 3, 2) X(6, 3, 4, 3, 2) X(6, 2, 8, 3, 1) X(8, 2, 4, 3, 2) X(8, 1, 8, 3, 2) X(8, 3, 4, 3, 1)       \
    X(12, 2, 4, 3, 1) X(12, 1, 4, 3, 2) X(12, 1, 8, 3, 1) X(12, 2, 8, 3, 1) X(16, 1, 4, 3, 2) X(16, 2, 4, 3, 1) \
    X(16, 1, 8, 3, 1) X(24, 1, 4, 3, 1) X(24, 1, 4, 2, 2) X(24, 1, 8, 3, 1) X(24, 1, 8, 2, 1) X(10, 1, 4, 3, 2)  \
    X(10, 1, 8, 3, 1) X(12, 1, 4, 2, 2) X(14, 1, 4, 3, 2) X(20, 1, 4, 2, 2) X(20, 1, 8, 3, 1) X(12, 1, 2, 3, 3)
extern "C" int sm80_woa_tune_big(const void* x, const void* w_u8, const void* scale, void* out, void* ws,
                                 int64_t ws_bytes, int M, int G, int R, int D, int cfg, int ks, cudaStream_t stream) {
    using namespace woa_sm80;
    if (M <= 0) return 0;
#define WOA_CASE_BIG(tt, cw, wn, s, cps)                                                                  \
    if (cfg == (tt | cw << 8 | wn << 12 | s << 16 | cps << 20))                                           \
        return launch_bigm<tt, cw, wn, s, cps>(x, w_u8, scale, out, ws, ws_bytes, M, G, R, D, ks, stream);
    WOA_TUNE_BIG(WOA_CASE_BIG)
#undef WOA_CASE_BIG
    return -1;
}
extern "C" int64_t sm80_woa_tune_big_ws(int M, int G, int R, int D, int cfg, int ks) {
    using namespace woa_sm80;
#define WOA_CASE_BIG_WS(tt, cw, wn, s, cps) \
    if (cfg == (tt | cw << 8 | wn << 12 | s << 16 | cps << 20)) return bigm_ws<tt, cw, wn, s, cps>(M, G, R, D, ks);
    WOA_TUNE_BIG(WOA_CASE_BIG_WS)
#undef WOA_CASE_BIG_WS
    return 0;
}
#endif

// Bytes of workspace that unlock the large-M split-K path for this shape (0: the call does not need any).
// splitk: 0 = automatic (HDLAB_WOA_SPLITK, then the SM-aware choice), 1 = single pass, 2..16 = forced KS.
// The automatic KS depends on the SM count of the CURRENT device: query with the same device current as the
// GEMM call. The size is KS * M * G * R * 4 bytes; for a fixed device it never exceeds 16 * M * G * R * 4,
// so a shared buffer can use that upper bound or the maximum query result across all target shapes.
extern "C" int64_t sm80_woa_workspace_bytes(int M, int G, int R, int D, int splitk) {
    using namespace woa_sm80;
    if (!shape_ok(M, G, R, D)) return 0;
    if (splitk < 0 || splitk > kMaxSplitK) return 0;
    if (!use_bigm(M, splitk)) return 0;
    return bigm_ws_bytes(M, G, R, D, splitk);
}

// Legacy ABI: workspace has no size and is always ignored.
extern "C" int sm80_woa_mxfp8_splitk(const void* x, const void* w_u8, const void* scale, void* out,
                                     void* workspace, int M, int G, int R, int D, cudaStream_t stream) {
    using namespace woa_sm80;
    (void)workspace;
    if (M <= 0) return 0;
    if (!args_ok(x, w_u8, scale, out, M, G, R, D)) return -1;
    return run_single(x, w_u8, scale, out, M, G, R, D, stream);
}

// Same GEMM with an explicitly sized workspace and an optional forced split.
//   splitk         : 0 = automatic, 1 = single-pass kernel, 2..16 = large-M kernel with that many K splits
//   workspace_bytes: size of `workspace`. If it is smaller than sm80_woa_workspace_bytes(M, G, R, D, splitk)
//                    the call runs the single-pass kernel instead (never an out-of-bounds write).
// Deterministic: for a fixed (shape, device SM count, splitk) the partials are always added in the same order.
// Returns 0 on success, -1 for unsupported arguments, a positive cudaError_t if a launch failed.
extern "C" int sm80_woa_mxfp8_splitk_ws(const void* x, const void* w_u8, const void* scale, void* out,
                                        void* workspace, int64_t workspace_bytes, int M, int G, int R, int D,
                                        int splitk, cudaStream_t stream) {
    using namespace woa_sm80;
    if (splitk < 0 || splitk > kMaxSplitK) return -1;
    if (M <= 0) return 0;
    if (!args_ok(x, w_u8, scale, out, M, G, R, D)) return -1;
    if (workspace != nullptr && use_bigm(M, splitk)) {
        const int rc = run_bigm(x, w_u8, scale, out, workspace, workspace_bytes, M, G, R, D, splitk, stream);
        if (rc >= 0) return rc;
    }
    return run_single(x, w_u8, scale, out, M, G, R, D, stream);
}
