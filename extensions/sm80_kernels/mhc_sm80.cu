// SPDX-License-Identifier: Apache-2.0
// HDLAB Clean-Room SM80+ Fused mHC CUDA Kernels (Prefill & Decode)
//
// Replaces 3 separate TileLang/Triton kernels at every sublayer boundary
// (80 calls per forward pass on DeepSeek-V4.1-Flash) with:
//   1. hdlab_mhc_post_collapse_rmsnorm:
//      Single-pass vectorized (uint4 = 8x bf16) post-mix update + residual
//      writeback + pre-mix collapse in shared memory + RMSNorm + inv_rms.
//   2. hdlab_mhc_mix_gemm_fp32:
//      Low-latency split-K GEMM for small/medium decode batches (M <= 192)
//      reading the 1.97 MB FP32 fn matrix once in coalesced float4 loads.
//      (High-M prefill M > 192 uses cuBLAS TensorCore GEMM.)
//   3. hdlab_mhc_sinkhorn:
//      Register-resident 20-iteration Sinkhorn-Knopp + sigmoid pre/post mix.

#include <cublas_v2.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>
#include <cstdlib>
#include <cstring>
#include <map>
#include <mutex>
#include <new>
#include <type_traits>
#include <utility>

namespace {

__device__ __forceinline__ float warp_reduce_sum(float v) {
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        v += __shfl_xor_sync(0xffffffffu, v, offset);
    }
    return v;
}

__device__ __forceinline__ float block_reduce_sum_256(float v, float* smem_warp) {
    int lane = threadIdx.x & 31;
    int wid = threadIdx.x >> 5;
    v = warp_reduce_sum(v);
    if (lane == 0) smem_warp[wid] = v;
    __syncthreads();
    float sum = (threadIdx.x < 8) ? smem_warp[threadIdx.x] : 0.0f;
    if (wid == 0) {
        sum = warp_reduce_sum(sum);
        if (lane == 0) smem_warp[0] = sum;
    }
    __syncthreads();
    return smem_warp[0];
}

// One block (256 threads) per token. Each thread processes H/256 elements in
// uint4 (8x bf16) vectors. For H=5120: 5120/8 = 640 uint4s -> 2.5 uint4/thread.
// Dynamic shared memory holds collapsed[H] as bf16 (10 KiB for H=5120).
template <bool DO_POST, bool HAS_PRE_MIX, bool HAS_NORM>
__global__ void mhc_post_collapse_rmsnorm_kernel(
    const __nv_bfloat16* __restrict__ x_ptr,          // [M, H] (nullable if !DO_POST)
    const __nv_bfloat16* __restrict__ res_ptr,        // [M, 4, H]
    const float* __restrict__ post_ptr,               // [M, 4] (nullable if !DO_POST)
    const float* __restrict__ comb_ptr,               // [M, 4, 4] (nullable if !DO_POST)
    const float* __restrict__ pre_ptr,                // [M, 4] (nullable if !HAS_PRE_MIX)
    const __nv_bfloat16* __restrict__ norm_w_ptr,     // [H] (nullable if !HAS_NORM)
    __nv_bfloat16* __restrict__ res_out_ptr,          // [M, 4, H]
    __nv_bfloat16* __restrict__ layer_in_ptr,         // [M, H]
    float* __restrict__ inv_rms_ptr,                  // [M]
    int M,
    int H,
    float rms_eps,
    float norm_eps) {
    extern __shared__ __nv_bfloat16 s_col[];
    __shared__ float s_warp_a[8];
    __shared__ float s_warp_b[8];

    int t = blockIdx.x;
    if (t >= M) return;

    float p0 = 0.0f, p1 = 0.0f, p2 = 0.0f, p3 = 0.0f;
    float c00 = 0.0f, c01 = 0.0f, c02 = 0.0f, c03 = 0.0f;
    float c10 = 0.0f, c11 = 0.0f, c12 = 0.0f, c13 = 0.0f;
    float c20 = 0.0f, c21 = 0.0f, c22 = 0.0f, c23 = 0.0f;
    float c30 = 0.0f, c31 = 0.0f, c32 = 0.0f, c33 = 0.0f;
    if constexpr (DO_POST) {
        const float* pm = post_ptr + (size_t)t * 4;
        p0 = pm[0]; p1 = pm[1]; p2 = pm[2]; p3 = pm[3];
        const float* cm = comb_ptr + (size_t)t * 16;
        // comb[i, j] = cm[i*4 + j]; output j sums over i
        c00 = cm[0];  c01 = cm[1];  c02 = cm[2];  c03 = cm[3];
        c10 = cm[4];  c11 = cm[5];  c12 = cm[6];  c13 = cm[7];
        c20 = cm[8];  c21 = cm[9];  c22 = cm[10]; c23 = cm[11];
        c30 = cm[12]; c31 = cm[13]; c32 = cm[14]; c33 = cm[15];
    }

    float q0 = 1.0f, q1 = 0.0f, q2 = 0.0f, q3 = 0.0f;
    if constexpr (HAS_PRE_MIX) {
        const float* qm = pre_ptr + (size_t)t * 4;
        q0 = qm[0]; q1 = qm[1]; q2 = qm[2]; q3 = qm[3];
    }

    const int vec_n = H >> 3;  // 8 bf16 per uint4
    const size_t r_base = (size_t)t * 4 * vec_n;
    const uint4* r0_in = reinterpret_cast<const uint4*>(res_ptr) + r_base;
    const uint4* r1_in = r0_in + vec_n;
    const uint4* r2_in = r1_in + vec_n;
    const uint4* r3_in = r2_in + vec_n;

    uint4* r0_out = reinterpret_cast<uint4*>(res_out_ptr) + r_base;
    uint4* r1_out = r0_out + vec_n;
    uint4* r2_out = r1_out + vec_n;
    uint4* r3_out = r2_out + vec_n;

    const uint4* x_in = DO_POST ? (reinterpret_cast<const uint4*>(x_ptr) + (size_t)t * vec_n) : nullptr;
    uint4* s_col_v = reinterpret_cast<uint4*>(s_col);
    uint4* li_out = reinterpret_cast<uint4*>(layer_in_ptr) + (size_t)t * vec_n;

    float res_sq = 0.0f;
    float col_sq = 0.0f;

    for (int vi = threadIdx.x; vi < vec_n; vi += 256) {
        uint4 v0 = r0_in[vi];
        uint4 v1 = r1_in[vi];
        uint4 v2 = r2_in[vi];
        uint4 v3 = r3_in[vi];
        const __nv_bfloat162* b0 = reinterpret_cast<const __nv_bfloat162*>(&v0);
        const __nv_bfloat162* b1 = reinterpret_cast<const __nv_bfloat162*>(&v1);
        const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&v2);
        const __nv_bfloat162* b3 = reinterpret_cast<const __nv_bfloat162*>(&v3);

        uint4 vx;
        const __nv_bfloat162* bx = nullptr;
        if constexpr (DO_POST) {
            vx = x_in[vi];
            bx = reinterpret_cast<const __nv_bfloat162*>(&vx);
        }

        uint4 o0, o1, o2, o3, oc;
        __nv_bfloat162* bo0 = reinterpret_cast<__nv_bfloat162*>(&o0);
        __nv_bfloat162* bo1 = reinterpret_cast<__nv_bfloat162*>(&o1);
        __nv_bfloat162* bo2 = reinterpret_cast<__nv_bfloat162*>(&o2);
        __nv_bfloat162* bo3 = reinterpret_cast<__nv_bfloat162*>(&o3);
        __nv_bfloat162* boc = reinterpret_cast<__nv_bfloat162*>(&oc);

#pragma unroll
        for (int k = 0; k < 4; ++k) {
            float2 f0 = __bfloat1622float2(b0[k]);
            float2 f1 = __bfloat1622float2(b1[k]);
            float2 f2 = __bfloat1622float2(b2[k]);
            float2 f3 = __bfloat1622float2(b3[k]);

            float n0x, n0y, n1x, n1y, n2x, n2y, n3x, n3y;
            if constexpr (DO_POST) {
                float2 fx = __bfloat1622float2(bx[k]);
                // Match upstream BF16 rounding point of mhc_post_torch
                __nv_bfloat162 t0 = __float22bfloat162_rn(make_float2(
                    c00 * f0.x + c10 * f1.x + c20 * f2.x + c30 * f3.x + p0 * fx.x,
                    c00 * f0.y + c10 * f1.y + c20 * f2.y + c30 * f3.y + p0 * fx.y));
                __nv_bfloat162 t1 = __float22bfloat162_rn(make_float2(
                    c01 * f0.x + c11 * f1.x + c21 * f2.x + c31 * f3.x + p1 * fx.x,
                    c01 * f0.y + c11 * f1.y + c21 * f2.y + c31 * f3.y + p1 * fx.y));
                __nv_bfloat162 t2 = __float22bfloat162_rn(make_float2(
                    c02 * f0.x + c12 * f1.x + c22 * f2.x + c32 * f3.x + p2 * fx.x,
                    c02 * f0.y + c12 * f1.y + c22 * f2.y + c32 * f3.y + p2 * fx.y));
                __nv_bfloat162 t3 = __float22bfloat162_rn(make_float2(
                    c03 * f0.x + c13 * f1.x + c23 * f2.x + c33 * f3.x + p3 * fx.x,
                    c03 * f0.y + c13 * f1.y + c23 * f2.y + c33 * f3.y + p3 * fx.y));
                bo0[k] = t0;
                bo1[k] = t1;
                bo2[k] = t2;
                bo3[k] = t3;
                float2 g0 = __bfloat1622float2(t0);
                float2 g1 = __bfloat1622float2(t1);
                float2 g2 = __bfloat1622float2(t2);
                float2 g3 = __bfloat1622float2(t3);
                n0x = g0.x; n0y = g0.y;
                n1x = g1.x; n1y = g1.y;
                n2x = g2.x; n2y = g2.y;
                n3x = g3.x; n3y = g3.y;
            } else {
                n0x = f0.x; n0y = f0.y;
                n1x = f1.x; n1y = f1.y;
                n2x = f2.x; n2y = f2.y;
                n3x = f3.x; n3y = f3.y;
            }

            res_sq += n0x * n0x + n0y * n0y + n1x * n1x + n1y * n1y
                    + n2x * n2x + n2y * n2y + n3x * n3x + n3y * n3y;

            __nv_bfloat162 col_bf16;
            if constexpr (HAS_PRE_MIX) {
                col_bf16 = __float22bfloat162_rn(make_float2(
                    q0 * n0x + q1 * n1x + q2 * n2x + q3 * n3x,
                    q0 * n0y + q1 * n1y + q2 * n2y + q3 * n3y));
            } else {
                col_bf16 = DO_POST ? bo0[k] : b0[k];
            }
            boc[k] = col_bf16;
            if constexpr (HAS_NORM) {
                float2 fc = __bfloat1622float2(col_bf16);
                col_sq += fc.x * fc.x + fc.y * fc.y;
            }
        }

        if constexpr (DO_POST) {
            r0_out[vi] = o0;
            r1_out[vi] = o1;
            r2_out[vi] = o2;
            r3_out[vi] = o3;
        }
        if constexpr (HAS_NORM) {
            s_col_v[vi] = oc;
        } else {
            li_out[vi] = oc;
        }
    }

    float total_res_sq = block_reduce_sum_256(res_sq, s_warp_a);
    if (threadIdx.x == 0) {
        inv_rms_ptr[t] = rsqrtf(total_res_sq / (float)(4 * H) + rms_eps);
    }

    if constexpr (HAS_NORM) {
        float total_col_sq = block_reduce_sum_256(col_sq, s_warp_b);
        float inv_col = rsqrtf(total_col_sq / (float)H + norm_eps);
        const uint4* nw_v = reinterpret_cast<const uint4*>(norm_w_ptr);
        for (int vi = threadIdx.x; vi < vec_n; vi += 256) {
            uint4 vc = s_col_v[vi];
            uint4 vw = nw_v[vi];
            const __nv_bfloat162* bc = reinterpret_cast<const __nv_bfloat162*>(&vc);
            const __nv_bfloat162* bw = reinterpret_cast<const __nv_bfloat162*>(&vw);
            uint4 vo;
            __nv_bfloat162* bvo = reinterpret_cast<__nv_bfloat162*>(&vo);
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                float2 fc = __bfloat1622float2(bc[k]);
                float2 fw = __bfloat1622float2(bw[k]);
                bvo[k] = __float22bfloat162_rn(make_float2(
                    fc.x * inv_col * fw.x,
                    fc.y * inv_col * fw.y));
            }
            li_out[vi] = vo;
        }
    }
}

// Low-latency split-K GEMM for small/medium decode batches (M <= 192):
// computes mixes[M, 24] = res_flat[M, K_flat] (bf16) @ fn[24, K_flat]^T (fp32).
// Grid: (num_splits, num_m_tiles), block = 256 threads (8 warps).
// Each warp computes 3 output rows (8 * 3 = 24 outputs) for up to BM=8 tokens,
// reading fn once per m-tile and keeping it hot in L2 across splits.
template <int BM>
__global__ void mhc_mix_gemm_splitk_kernel(
    const __nv_bfloat16* __restrict__ res_flat,  // [M, K_flat]
    const float* __restrict__ fn_ptr,            // [24, K_flat]
    float* __restrict__ partial_ptr,             // [num_splits, M, 24]
    int M,
    int K_flat,
    int num_splits) {
    int split_id = blockIdx.x;
    int m_base = blockIdx.y * BM;
    int m_cnt = min(BM, M - m_base);
    if (m_cnt <= 0) return;

    int wid = threadIdx.x >> 5;   // 0..7
    int lane = threadIdx.x & 31;  // 0..31

    // Partition K_flat (multiple of 128) across num_splits in chunks of 4 floats (float4)
    int k_vec = K_flat >> 2;
    int chunk = (k_vec + num_splits - 1) / num_splits;
    int k0 = split_id * chunk;
    int k1 = min(k_vec, k0 + chunk);

    // 3 output channels per warp -> 8 warps * 3 = 24 channels
    int o0 = wid * 3;
    int o1 = o0 + 1;
    int o2 = o0 + 2;

    float acc0[BM], acc1[BM], acc2[BM];
#pragma unroll
    for (int m = 0; m < BM; ++m) {
        acc0[m] = 0.0f;
        acc1[m] = 0.0f;
        acc2[m] = 0.0f;
    }

    const float4* fn0 = reinterpret_cast<const float4*>(fn_ptr + (size_t)o0 * K_flat);
    const float4* fn1 = reinterpret_cast<const float4*>(fn_ptr + (size_t)o1 * K_flat);
    const float4* fn2 = reinterpret_cast<const float4*>(fn_ptr + (size_t)o2 * K_flat);
    const uint2* res_v = reinterpret_cast<const uint2*>(res_flat);  // 4 bf16 = 8 bytes

    for (int kv = k0 + lane; kv < k1; kv += 32) {
        float4 w0 = fn0[kv];
        float4 w1 = fn1[kv];
        float4 w2 = fn2[kv];

#pragma unroll
        for (int m = 0; m < BM; ++m) {
            if (m < m_cnt) {
                uint2 rv = res_v[(size_t)(m_base + m) * k_vec + kv];
                const __nv_bfloat162* bp = reinterpret_cast<const __nv_bfloat162*>(&rv);
                float2 a = __bfloat1622float2(bp[0]);
                float2 b = __bfloat1622float2(bp[1]);
                acc0[m] += a.x * w0.x + a.y * w0.y + b.x * w0.z + b.y * w0.w;
                acc1[m] += a.x * w1.x + a.y * w1.y + b.x * w1.z + b.y * w1.w;
                acc2[m] += a.x * w2.x + a.y * w2.y + b.x * w2.z + b.y * w2.w;
            }
        }
    }

    float* out_base = partial_ptr + ((size_t)split_id * M + m_base) * 24;
#pragma unroll
    for (int m = 0; m < BM; ++m) {
        if (m < m_cnt) {
            float s0 = warp_reduce_sum(acc0[m]);
            float s1 = warp_reduce_sum(acc1[m]);
            float s2 = warp_reduce_sum(acc2[m]);
            if (lane == 0) {
                out_base[m * 24 + o0] = s0;
                out_base[m * 24 + o1] = s1;
                out_base[m * 24 + o2] = s2;
            }
        }
    }
}

// Register-resident Sinkhorn-Knopp (20 iterations) + sigmoid pre/post mix.
// If num_splits > 1, sums partial[0..num_splits-1, t, 0..23] in registers first.
__global__ void mhc_sinkhorn_24_kernel(
    const float* __restrict__ mixes_or_partial,  // [num_splits, M, 24] or [M, 24]
    const float* __restrict__ inv_rms_ptr,       // [M]
    const float* __restrict__ hc_scale,          // [3]
    const float* __restrict__ hc_base,           // [24]
    float* __restrict__ pre_out,                 // [M, 4]
    float* __restrict__ post_out,                // [M, 4] (viewable as [M, 4, 1])
    float* __restrict__ comb_out,                // [M, 4, 4]
    int M,
    int num_splits,
    float hc_pre_eps,
    float hc_sinkhorn_eps,
    float hc_post_alpha,
    int sinkhorn_iters) {
    int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= M) return;

    float inv_rms = inv_rms_ptr[t];
    float sc0 = hc_scale[0];
    float sc1 = hc_scale[1];
    float sc2 = hc_scale[2];

    float mval[24];
#pragma unroll
    for (int c = 0; c < 24; ++c) mval[c] = 0.0f;

    for (int s = 0; s < num_splits; ++s) {
        const float* mp = mixes_or_partial + ((size_t)s * M + t) * 24;
#pragma unroll
        for (int c = 0; c < 24; ++c) mval[c] += mp[c];
    }

    float* po = pre_out + (size_t)t * 4;
    float* qout = post_out + (size_t)t * 4;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        float v_pre = mval[i] * inv_rms * sc0 + hc_base[i];
        po[i] = 1.0f / (1.0f + expf(-v_pre)) + hc_pre_eps;
        float v_post = mval[4 + i] * inv_rms * sc1 + hc_base[4 + i];
        qout[i] = (1.0f / (1.0f + expf(-v_post))) * hc_post_alpha;
    }

    float C[4][4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        float row_max = -1e38f;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            float v = mval[8 + i * 4 + j] * inv_rms * sc2 + hc_base[8 + i * 4 + j];
            C[i][j] = v;
            row_max = fmaxf(row_max, v);
        }
        float rsum = 0.0f;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            C[i][j] = expf(C[i][j] - row_max);
            rsum += C[i][j];
        }
        float inv_r = 1.0f / rsum;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            C[i][j] = C[i][j] * inv_r + hc_sinkhorn_eps;
        }
    }

    // First column normalization
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        float csum = C[0][j] + C[1][j] + C[2][j] + C[3][j] + hc_sinkhorn_eps;
        float inv_c = 1.0f / csum;
#pragma unroll
        for (int i = 0; i < 4; ++i) C[i][j] *= inv_c;
    }

    for (int it = 1; it < sinkhorn_iters; ++it) {
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            float rsum = C[i][0] + C[i][1] + C[i][2] + C[i][3] + hc_sinkhorn_eps;
            float inv_r = 1.0f / rsum;
#pragma unroll
            for (int j = 0; j < 4; ++j) C[i][j] *= inv_r;
        }
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            float csum = C[0][j] + C[1][j] + C[2][j] + C[3][j] + hc_sinkhorn_eps;
            float inv_c = 1.0f / csum;
#pragma unroll
            for (int i = 0; i < 4; ++i) C[i][j] *= inv_c;
        }
    }

    float* co = comb_out + (size_t)t * 16;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            co[i * 4 + j] = C[i][j];
        }
    }
}

__global__ void fp32_to_bf16_vec4_kernel(
    const float* __restrict__ src,
    __nv_bfloat16* __restrict__ dst,
    size_t n_elems) {
    size_t idx = ((size_t)blockIdx.x * blockDim.x + threadIdx.x) * 4;
    if (idx + 3 < n_elems) {
        float4 v = *reinterpret_cast<const float4*>(src + idx);
        uint2 out;
        __nv_bfloat162* bp = reinterpret_cast<__nv_bfloat162*>(&out);
        bp[0] = __float22bfloat162_rn(make_float2(v.x, v.y));
        bp[1] = __float22bfloat162_rn(make_float2(v.z, v.w));
        *reinterpret_cast<uint2*>(dst + idx) = out;
    } else {
        for (size_t i = idx; i < n_elems; ++i) {
            dst[i] = __float2bfloat16_rn(src[i]);
        }
    }
}

// fn is immutable and its address belongs to one weight for the worker lifetime.
// Disable the cache for workers that replace or update weights at the same address.
struct MhcDevice {
    std::mutex mutex;
    cublasHandle_t handle = nullptr;
    std::map<std::pair<uintptr_t, size_t>, __nv_bfloat16*> weights;
};

constexpr int kMaxDevices = 16;
MhcDevice mhc_devices[kMaxDevices];

// Called with the device lock held and the CUDA device selected.
bool init_mhc_handle(MhcDevice& device) {
    if (device.handle) return true;
    cublasHandle_t handle;
    if (cublasCreate(&handle) != CUBLAS_STATUS_SUCCESS) return false;
    device.handle = handle;  // New handles already use CUBLAS_DEFAULT_MATH.
    return true;
}

__nv_bfloat16* get_fn_bf16(MhcDevice& device, const void* fn, size_t numel,
                            __nv_bfloat16* scratch, cudaStream_t stream, bool capturing) {
    static const bool cache_enabled = [] {
        const char* value = std::getenv("HDLAB_MHC_FN_BF16_CACHE");
        return !value || std::strcmp(value, "0") != 0;
    }();
    const auto key = std::make_pair(reinterpret_cast<uintptr_t>(fn), numel);
    __nv_bfloat16* buffer = nullptr;
    if (cache_enabled) {
        auto it = device.weights.find(key);
        if (it != device.weights.end()) return it->second;
        if (!capturing) {
            cudaError_t err = cudaMalloc(&buffer, numel * sizeof(*buffer));
            if (err == cudaErrorMemoryAllocation) {
                cudaGetLastError();  // Scratch can still serve this GEMM.
            } else if (err != cudaSuccess) {
                return nullptr;
            }
        }
    }

    auto* dst = buffer ? buffer : scratch;
    if (!dst) return nullptr;
    int blocks = static_cast<int>((numel / 4 + 255) / 256);
    fp32_to_bf16_vec4_kernel<<<blocks, 256, 0, stream>>>(static_cast<const float*>(fn), dst, numel);
    cudaError_t err = cudaGetLastError();
    if (!buffer) return err == cudaSuccess ? dst : nullptr;

    // Publish only a completed conversion. Warm hits on any stream (including
    // graph capture streams) then need neither an event wait nor another launch.
    if (err == cudaSuccess && cudaStreamSynchronize(stream) == cudaSuccess) {
        try {
            device.weights.emplace(key, buffer);
            return buffer;
        } catch (const std::bad_alloc&) {
            // The C ABI reports failure through the return value.
        }
    }
    cudaFree(buffer);
    return nullptr;
}

}  // namespace

extern "C" {

int hdlab_mhc_init(int dev) {
    if (dev < 0 || dev >= kMaxDevices) return -1;
    int prev = 0;
    if (cudaGetDevice(&prev) != cudaSuccess || cudaSetDevice(dev) != cudaSuccess) return -1;
    auto& device = mhc_devices[dev];
    std::lock_guard<std::mutex> lock(device.mutex);
    bool ready = init_mhc_handle(device);
    return cudaSetDevice(prev) == cudaSuccess && ready ? 0 : -2;
}

// FP32 output tensor-core GEMM using the cached BF16 fn or caller-provided scratch.
int hdlab_mhc_mix_gemm_cublas(
    const void* res_flat,     // [M, K_flat] row-major bf16
    const void* fn_fp32,      // [24, K_flat] row-major fp32
    void* fn_bf16_scratch,    // [24, K_flat] row-major bf16 (shared 1 MiB scratch)
    void* mixes_fp32_out,     // [M, 24] row-major fp32
    int M,
    int K_flat,
    void* stream_ptr) {
    if (M <= 0 || K_flat <= 0 || (K_flat & 3) != 0) return -1;
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    int dev = 0;
    cudaStreamCaptureStatus status;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= kMaxDevices ||
        cudaStreamIsCapturing(stream, &status) != cudaSuccess || status == cudaStreamCaptureStatusInvalidated)
        return -2;
    bool capturing = status == cudaStreamCaptureStatusActive;
    auto& device = mhc_devices[dev];
    // cublasSetStream and the GEMM enqueue must use the same handle/stream pair.
    std::lock_guard<std::mutex> lock(device.mutex);
    if (!device.handle && (capturing || !init_mhc_handle(device))) return -3;
    if (cublasSetStream(device.handle, stream) != CUBLAS_STATUS_SUCCESS) return -3;
    auto* fn_bf16 = get_fn_bf16(device, fn_fp32, size_t{24} * K_flat,
                                static_cast<__nv_bfloat16*>(fn_bf16_scratch), stream, capturing);
    if (!fn_bf16) return -2;
    // Row-major C[M, 24] = A[M, K] * B[24, K]^T  <==>  Col-major C^T[24, M] = B_col[K, 24]^T * A_col[K, M]
    const float alpha = 1.0f;
    const float beta = 0.0f;
    cublasStatus_t st = cublasGemmEx(
        device.handle,
        CUBLAS_OP_T, CUBLAS_OP_N,
        24, M, K_flat,
        &alpha,
        fn_bf16, CUDA_R_16BF, K_flat,
        res_flat, CUDA_R_16BF, K_flat,
        &beta,
        mixes_fp32_out, CUDA_R_32F, 24,
        CUBLAS_COMPUTE_32F,
        CUBLAS_GEMM_DEFAULT_TENSOR_OP);
    return (st == CUBLAS_STATUS_SUCCESS) ? 0 : -4;
}

int hdlab_mhc_post_collapse_rmsnorm(
    const void* x_ptr,
    const void* res_ptr,
    const void* post_ptr,
    const void* comb_ptr,
    const void* pre_ptr,
    const void* norm_w_ptr,
    void* res_out_ptr,
    void* layer_in_ptr,
    void* inv_rms_ptr,
    int M,
    int H,
    int do_post,
    int has_pre_mix,
    int has_norm,
    float rms_eps,
    float norm_eps,
    void* stream_ptr) {
    if (M <= 0 || H <= 0 || (H & 7) != 0) return -1;
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    size_t smem = has_norm ? ((size_t)H * sizeof(__nv_bfloat16)) : 0;

    auto launch = [&](auto dp, auto hp, auto hn) {
        mhc_post_collapse_rmsnorm_kernel<dp.value, hp.value, hn.value>
            <<<M, 256, smem, stream>>>(
                reinterpret_cast<const __nv_bfloat16*>(x_ptr),
                reinterpret_cast<const __nv_bfloat16*>(res_ptr),
                reinterpret_cast<const float*>(post_ptr),
                reinterpret_cast<const float*>(comb_ptr),
                reinterpret_cast<const float*>(pre_ptr),
                reinterpret_cast<const __nv_bfloat16*>(norm_w_ptr),
                reinterpret_cast<__nv_bfloat16*>(res_out_ptr),
                reinterpret_cast<__nv_bfloat16*>(layer_in_ptr),
                reinterpret_cast<float*>(inv_rms_ptr),
                M, H, rms_eps, norm_eps);
    };

    if (do_post) {
        if (has_pre_mix && has_norm)
            launch(std::true_type{}, std::true_type{}, std::true_type{});
        else if (has_pre_mix && !has_norm)
            launch(std::true_type{}, std::true_type{}, std::false_type{});
        else if (!has_pre_mix && has_norm)
            launch(std::true_type{}, std::false_type{}, std::true_type{});
        else
            launch(std::true_type{}, std::false_type{}, std::false_type{});
    } else {
        if (has_pre_mix && has_norm)
            launch(std::false_type{}, std::true_type{}, std::true_type{});
        else if (has_pre_mix && !has_norm)
            launch(std::false_type{}, std::true_type{}, std::false_type{});
        else if (!has_pre_mix && has_norm)
            launch(std::false_type{}, std::false_type{}, std::true_type{});
        else
            launch(std::false_type{}, std::false_type{}, std::false_type{});
    }
    return (cudaGetLastError() == cudaSuccess) ? 0 : -2;
}

int hdlab_mhc_mix_gemm_splitk(
    const void* res_flat,
    const void* fn_ptr,
    void* partial_ptr,
    int M,
    int K_flat,
    int num_splits,
    void* stream_ptr) {
    if (M <= 0 || K_flat <= 0 || (K_flat & 3) != 0 || num_splits <= 0) return -1;
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    if (M <= 8) {
        dim3 grid(num_splits, (M + 7) / 8);
        mhc_mix_gemm_splitk_kernel<8><<<grid, 256, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(res_flat),
            reinterpret_cast<const float*>(fn_ptr),
            reinterpret_cast<float*>(partial_ptr),
            M, K_flat, num_splits);
    } else {
        dim3 grid(num_splits, (M + 7) / 8);
        mhc_mix_gemm_splitk_kernel<8><<<grid, 256, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(res_flat),
            reinterpret_cast<const float*>(fn_ptr),
            reinterpret_cast<float*>(partial_ptr),
            M, K_flat, num_splits);
    }
    return (cudaGetLastError() == cudaSuccess) ? 0 : -2;
}

int hdlab_mhc_sinkhorn_24(
    const void* mixes_or_partial,
    const void* inv_rms_ptr,
    const void* hc_scale,
    const void* hc_base,
    void* pre_out,
    void* post_out,
    void* comb_out,
    int M,
    int num_splits,
    float hc_pre_eps,
    float hc_sinkhorn_eps,
    float hc_post_alpha,
    int sinkhorn_iters,
    void* stream_ptr) {
    if (M <= 0 || num_splits <= 0) return -1;
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    int threads = 128;
    int blocks = (M + threads - 1) / threads;
    mhc_sinkhorn_24_kernel<<<blocks, threads, 0, stream>>>(
        reinterpret_cast<const float*>(mixes_or_partial),
        reinterpret_cast<const float*>(inv_rms_ptr),
        reinterpret_cast<const float*>(hc_scale),
        reinterpret_cast<const float*>(hc_base),
        reinterpret_cast<float*>(pre_out),
        reinterpret_cast<float*>(post_out),
        reinterpret_cast<float*>(comb_out),
        M, num_splits, hc_pre_eps, hc_sinkhorn_eps, hc_post_alpha, sinkhorn_iters);
    return (cudaGetLastError() == cudaSuccess) ? 0 : -2;
}

}  // extern "C"
