// SPDX-License-Identifier: Apache-2.0
//
// SM80 (Ampere) grouped "wo_a" projection with MXFP8 (E4M3FN + 32x32 block-scale) weights.
//
//   x     : [M, G, D]        bf16, contiguous (row stride G*D)
//   w_u8  : [G*R, D]         raw FP8-E4M3FN bytes, row-major
//   scale : [G, R/32, D/32]  fp32 block scales (powers of two)
//   out   : [M, G*R]         bf16
//
//   out[m, g*R + r] = sum_d x[m, g, d] * e4m3(w[g*R + r, d]) * scale[g, r/32, d/32]
//
// Single launch, no workspace, no atomics: deterministic and CUDA-Graph safe.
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
//     fma.rn.bf16x2 on SM80, so E4M3 subnormals and signed zeros decode exactly. Scales that do not fit one
//     bf16 multiplier (> 2^7, zero, negative, not a power of two) take a warp-uniform two-multiplier path.
//   * bf16 tensor-core mma (m16n8k16, fp32 accumulate).
//
// Requirements: D % 64 == 0, R % 32 == 0, 16-byte aligned x / w_u8, 4-byte aligned scale, 2-byte aligned out.
// The workspace argument is unused (may be NULL); it is kept for interface stability.

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cstdint>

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
    static int cache[64];  // per device ordinal; 0 = not queried yet
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) return 0;
    int n = cache[dev];
    if (n == 0) {
        if (cudaDeviceGetAttribute(&n, cudaDevAttrMultiProcessorCount, dev) != cudaSuccess || n <= 0) return 0;
        cache[dev] = n;
    }
    return n;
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
    const int gm = (M + BM - 1) / BM;
    int ncg = (nsm * rp4) / (4 * G * gm);       // column slabs per group that fill the SMs exactly
    const int need = (R + 8 * NT * WN - 1) / (8 * NT * WN);  // ... but a slab must fit WN * NT tiles
    if (ncg < need) ncg = need;
    if (ncg < 1) ncg = 1;
    if (ncg > R) ncg = R;
    if (C::SMEM > 160 * 1024) return -4;
    if constexpr (C::SMEM > 48 * 1024) {
        int dev = 0;
        cudaGetDevice(&dev);
        static int attr_init[64] = {};
        if (dev >= 0 && dev < 64) {
            if (!attr_init[dev]) {
                int rc = (int)cudaFuncSetAttribute(
                    woa_kernel<MT, NT, WN, WK, S, XP, HM>,
                    cudaFuncAttributeMaxDynamicSharedMemorySize, C::SMEM);
                if (rc != 0) return -3;
                attr_init[dev] = 1;
            }
        } else {
            int rc = (int)cudaFuncSetAttribute(
                woa_kernel<MT, NT, WN, WK, S, XP, HM>,
                cudaFuncAttributeMaxDynamicSharedMemorySize, C::SMEM);
            if (rc != 0) return -3;
        }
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
    const int cols = (R + ncg - 1) / ncg;
    if (cols <= 8) return launch<1, 1, 1, WK, S, XP, HM>(x, w, s, out, M, G, R, D, 4, st);
    if (cols <= 16) return launch<1, 2, 1, WK, S, XP, HM>(x, w, s, out, M, G, R, D, 4, st);
    if (cols <= 24) return launch<1, 3, 1, WK, S, XP, HM>(x, w, s, out, M, G, R, D, 4, st);
    return launch<1, 4, 1, WK, S, XP, HM>(x, w, s, out, M, G, R, D, 4, st);
}

}  // namespace woa_sm80

#ifdef WOA_TUNE
// Tuning hook: cfg = MT | NT<<4 | WN<<8 | log2(WK)<<12 | S<<16 | XP<<20 | HM<<24 | RP4<<25 for the listed shapes.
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
#endif

extern "C" int sm80_woa_mxfp8_splitk(const void* x, const void* w_u8, const void* scale, void* out,
                                     void* workspace, int M, int G, int R, int D, cudaStream_t stream) {
    using namespace woa_sm80;
    (void)workspace;
    if (M <= 0) return 0;
    if (G <= 0 || R <= 0 || D <= 0 || D % 64 != 0 || R % 32 != 0) return -1;
    if ((reinterpret_cast<uintptr_t>(x) | reinterpret_cast<uintptr_t>(w_u8)) & 15u) return -1;
    if (reinterpret_cast<uintptr_t>(scale) & 3u) return -1;
    if (reinterpret_cast<uintptr_t>(out) & 1u) return -1;
    // Tuned on a 40-layer CUDA Graph with 40 distinct weight sets (G = 2, R = 1024, D = 4096, 110 SMs).
    // Every branch sizes its grid from the SM count; a shape a branch cannot take (rc < 0, nothing was
    // launched) falls through to the next one.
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
