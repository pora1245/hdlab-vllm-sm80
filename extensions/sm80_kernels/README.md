# SM80 Custom Compute Kernels (`extensions/sm80_kernels/`)

Apache-2.0 CUDA kernels for SM80+ (Ampere / Ada) GPUs, compiled from source into `libsm80_kernels.so` as a multi-arch fatbin (`sm_80`, `sm_86`, `sm_89`, `compute_89`, built with `--use_fast_math`) across **8 functional `.cu` modules + `sm80_common.cuh`** (0 bytes local-memory spill on `sm_80`).

## Included Kernel Modules & Exported C Entry Points

1. **`mxfp4_moe_sm80.cu`** (`sm80_mxfp4_moe_w13_swiglu`, `sm80_mxfp4_moe_gemm`, `sm80_mxfp4_moe_small_m`, `sm80_mxfp4_moe_decode_splitk`):
   - **Prefill (`M >= 256`)**: Adaptive-16 `BM=128` MXFP4 MoE consuming Marlin's repacked weights directly (0 extra VRAM), fusing `w13 + SwiGLU(clamp)` and `w2` (`mul_topk_weights=1`) with explicit `mul.rn.f32` dequant scaling, full `e8m0` support, and zero-sync local-expert empty-CTA grid cap (`1.21x–1.29x` faster than Marlin at `M=1536..3072`).
   - **Small-M Decode (`M <= 16`)**: Persistent `chunk=8`-row MXFP4 MoE decode kernel (`4.39 ms` vs `4.53 ms` stock Marlin on 108-SM GPU at `M=6` skewed; `down` CTAs reduced `2,880 -> 640`; `rel_l2 <= 2.73e-4`, 0B spill). Mid-M decode (`M=17..192`) uses Marlin (`VLLM_MARLIN_USE_ATOMIC_ADD=1`).
2. **`mxfp8_sm80.cu`** (`sm80_marlin_mxfp8_unrepack_dequant_bf16`, `sm80_mxfp8_decode_gemm`, `sm80_mxfp8_dequant_bf16`, `sm80_aligned_sm_count`):
   - **Prefill (`M >= 768`)**: Zero-LUT, branchless XOR-swizzled (`4,096 B` SMEM, 0 bank conflicts, BF16 subnormal & E4M3FN/E8M0 NaN-preserving) Marlin MXFP8 → BF16 unrepack+dequant with 2-slot zero-extra-VRAM scratch reuse into cuBLAS BF16 TensorCores (`1.37x–1.46x` faster than Marlin at `M=3072`).
   - **Decode (`M <= 192`)**: Single-launch SM80 MXFP8 decode GEMM covering all 6 DeepSeek-V4.1 linear shapes including Engram `6144->25600` (`0.174 ms` @M=6, `0.728 ms` @M=192, 0B workspace) with 108/110-SM wave-aligned schedules (`9.74 -> 5.92 ms` across 208 calls on 108-SM GPU at `M=192`, beating Marlin at every `M`, 0B spill across all 65 kernels).
3. **`woa_sm80.cu`** (`sm80_woa_mxfp8_splitk`):
   - SM80 FP8 `wo_a` TensorCore decode kernel tuned at `G=2, R=1024, D=4096` (`M <= 192`, `0.357 ms` / `944 GB/s` at `M=6`, `0.695 ms` at `M=48`, `1.608 ms` at `M=192`, per-device `cudaFuncSetAttribute`, `rel_l2 <= 3.4e-4`, 0B spill).
4. **`router_align_sm80.cu`** (`sm80_fused_gate_topk_align`, `sm80_fused_topk_align_from_logits`, `sm80_router_align_init`):
   - Fused 4-warp `BK=128` TensorCore Split-K gate GEMM + underflow-safe `sqrt(softplus)` score correction + deterministic Top-6 selection + local-expert alignment for `M <= 192` (0B spill).
5. **`mla_sm80.cu`** (`hdlab_sparse_mla_prefill_h16_d512`, `sm80_sparse_mla_decode`):
   - **Prefill**: 4-warp, 3-CTA/SM (`50.5 KiB` XOR-swizzled SMEM, 0B spill, 159 regs) TensorCore Sparse MLA (`H=16, D=512`) with 4-way QK^T accumulators and lane-0..7 coalesced `indices_ptr` shuffle (`432.7 µs` at `Q=1536, K=512`).
   - **Decode**: 8-warp split-K SM80 TensorCore Sparse MLA decode + FP32 reducer (`0.55 ms` at `c=1`, `1.41 ms` at `c=32`, 0B spill).
6. **`mqa_sm80.cu`** (`hdlab_topk_per_row_sm80`, `hdlab_mqa_logits_tc_h32_d128`, `sm80_fp8_mqa_logits_tc`, `hdlab_fp8_e4m3_to_bf16`):
   - 2-pass SMEM-buffered vectorized `float4` 11-bit coarse+fine radix histogram + deterministic 32-bit tie-breaking + in-SMEM 512-element bitonic ascending sort (`-1`-padded, up to `1,546 GB/s` HBM2e) + SM80 TensorCore MQA logits.
7. **`mhc_sm80.cu`** (`hdlab_mhc_post_collapse_rmsnorm`, `hdlab_mhc_mix_gemm_cublas`, `hdlab_mhc_mix_gemm_splitk`, `hdlab_mhc_sinkhorn_24`):
   - Single-pass vectorized (`uint4`) mHC post-residual collapse + RMSNorm, cuBLAS FP32-output mix projection (+ per-device BF16 `fn` cache, `HDLAB_MHC_FN_BF16_CACHE=1`), and register-resident 20-iteration Sinkhorn projection (`4.02x` faster than TileLang at `M=3072`).
8. **`kv_dequant_sm80.cu`** (`hdlab_dequantize_gather_k_sm80`):
   - Pure-integer bit-level OCP FP8-E4M3FN × UE8M0 → BF16 paged KV-cache dequantize-and-gather (`0`-bit diff across all `255 × 256` pairs including `e==0`, 0B spill, 32 regs).

## Companion Runtime Patches (in `patches/`)

- `patches/patch_sm80_kernels.py`: Single consolidated installer wiring all 8 CUDA modules, compressed-KV cache, wave alignment (`110 -> 108`), and asymmetric SM-weighted EPLB.
- `patches/patch_prefill_tbo.py`: 4-edge 2-microbatch Compute↔CE-DMA prefill overlap + Causal Edge-4 MLA overlap.
- `patches/patch_prefill_layer20.py`: Opt-in (`HDLAB_PREFILL_LAYER20_PRUNE=1`, default `0`) experimental approximate intermediate-chunk Layer-20 prefill pruning (incompatible with prefix-cache reuse of intermediate chunks).
- `patches/patch_v2_greedy_argmax.py`: TP-local greedy argmax (`HDLAB_V2_GREEDY_ARGMAX=1`) eliminating full-vocab `[M, 129280]` BF16 AllGather in both target verification and DSpark Markov drafting (4x less `markov_w2` GEMM).
- `patches/patch_moe_epilogue.py`: Fused MoE weighted sum + shared expert add + INT8 block-64 pack (`q8_moe_sum_pack`, `HDLAB_MOE_Q8_EPILOGUE_FUSE=1`).

## Standalone Build

```bash
make -j"$(nproc)" -C extensions/sm80_kernels
```
