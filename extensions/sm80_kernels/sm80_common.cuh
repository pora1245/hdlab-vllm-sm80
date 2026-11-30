// SPDX-License-Identifier: Apache-2.0
// Clean-room SM80+ shared PTX and scale conversion helpers for libsm80_kernels.so.
// Header-only inline primitives (zero link overhead, zero register inflation).

#pragma once

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <stdint.h>

namespace sm80_common {

// Query SM count aligned down to a multiple of 4 (balances asymmetric SM80 cards
// such as 128/126/110/108 SMs for wave-uniform dispatch).
static inline int aligned_sm_count(int dev) {
    int sm = 0;
    if (cudaDeviceGetAttribute(&sm, cudaDevAttrMultiProcessorCount, dev) != cudaSuccess || sm <= 0) {
        (void)cudaGetLastError();  // do not let a later launch check report this query's error
        return 108;
    }
    return (sm >= 16) ? (sm & ~3) : sm;
}

// Convert UE8M0 (exponent-only FP8 block scale) to FP32.
__device__ __forceinline__ float e8m0_to_fp32(uint8_t s) {
    if (s == 0xffu) return __uint_as_float(0x7fc00000u);
    if (s == 0u) return __uint_as_float(0x00400000u);  // 2^-127
    return __uint_as_float(static_cast<uint32_t>(s) << 23);
}

// Convert E4M3FN byte to exact FP32 (handles signed zero, subnormals, NaN).
__device__ __forceinline__ float e4m3fn_to_fp32(uint8_t b) {
    const uint32_t sign = (static_cast<uint32_t>(b) & 0x80u) << 24;
    const uint32_t exp = (static_cast<uint32_t>(b) >> 3) & 0x0fu;
    const uint32_t man = static_cast<uint32_t>(b) & 0x07u;
    if (exp == 0u) {
        if (man == 0u) return __uint_as_float(sign);
        const float v = ldexpf(static_cast<float>(man), -9);
        return sign ? -v : v;
    }
    if (exp == 0x0fu && man == 0x07u) {
        return __uint_as_float(sign | 0x7fc00000u);
    }
    return __uint_as_float(sign | ((exp + 120u) << 23) | (man << 20));
}

// Convert FP4 E2M1 nibble (low 4 bits) to exact FP32.
__device__ __forceinline__ float fp4_e2m1_to_fp32(uint32_t nib) {
    static constexpr float lut[16] = {
         0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,
        -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f,
    };
    return lut[nib & 0x0fu];
}

// SM80 Tensor Core BF16 MMA: D[16x8] = A[16x16] * B[16x8] + C[16x8] (FP32 accum).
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

__device__ __forceinline__ void ldmatrix_x2(
    uint32_t& r0, uint32_t& r1, uint32_t smem_addr) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0, %1}, [%2];\n"
        : "=r"(r0), "=r"(r1)
        : "r"(smem_addr));
#endif
}

__device__ __forceinline__ void ldmatrix_x2_trans(
    uint32_t& r0, uint32_t& r1, uint32_t smem_addr) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0, %1}, [%2];\n"
        : "=r"(r0), "=r"(r1)
        : "r"(smem_addr));
#endif
}

__device__ __forceinline__ void cp_async_16_cg(uint32_t smem_addr, const void* gmem_ptr) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile(
        "cp.async.cg.shared.global [%0], [%1], 16;\n"
        :: "r"(smem_addr), "l"(gmem_ptr));
#endif
}

__device__ __forceinline__ void cp_async_16_ca(uint32_t smem_addr, const void* gmem_ptr) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile(
        "cp.async.ca.shared.global [%0], [%1], 16;\n"
        :: "r"(smem_addr), "l"(gmem_ptr));
#endif
}

__device__ __forceinline__ void cp_async_commit() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("cp.async.commit_group;\n" ::: "memory");
#endif
}

template <int N>
__device__ __forceinline__ void cp_async_wait_group() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("cp.async.wait_group %0;\n" :: "n"(N) : "memory");
#endif
}

__device__ __forceinline__ void cp_async_wait_all() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("cp.async.wait_all;\n" ::: "memory");
#endif
}

}  // namespace sm80_common
