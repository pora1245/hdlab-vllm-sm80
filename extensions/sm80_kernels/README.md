# SM80 Custom Compute Kernels (`extensions/sm80_kernels/`)

Apache-2.0 CUDA kernels for SM80+ (Ampere / Ada) GPUs, compiled from source into `libsm80_kernels.so` as a multi-arch fatbin (`sm_80`, `sm_86`, `sm_89`, `compute_89`, built with `--use_fast_math`) across **8 functional `.cu` modules + `sm80_common.cuh`** (0 bytes local-memory spill on `sm_80`).

With SM80 kernels enabled, `scripts/run-hdlab.sh` sets `HDLAB_MLA_DECODE_FUSE_INV_ROPE=1` and `HDLAB_MHC_SMALL_M=1` by default. The runtime patches use `0` for either variable when it is unset.

## Included Kernel Modules & Exported C Entry Points

1. **`mxfp4_moe_sm80.cu`** (`sm80_mxfp4_moe_w13_swiglu`, `sm80_mxfp4_moe_gemm`, `sm80_mxfp4_moe_small_m`, `sm80_mxfp4_moe_decode_splitk`):
   - **Prefill (`M >= 256`)**: High-occupancy 4-warp `BM=32` (4 CTAs/SM, 34 KiB SMEM, `M <= 512`), `BM=64` (2 CTAs/SM, 38.5 KiB SMEM, `512 < M <= 3072`), and Adaptive-16 `BM=128` (`M > 3072`, override via `HDLAB_MXFP4_PREFILL_BM`) MXFP4 MoE consuming Marlin's repacked weights directly (0 extra VRAM, 0B spill), fusing `w13 + SwiGLU(clamp)` and `w2` (`mul_topk_weights=1`) with explicit `mul.rn.f32` dequant scaling, full `e8m0` support, and zero-sync local-expert empty-CTA grid cap (`1.26x–1.40x` faster than Marlin on 108-SM GPU).
   - **Small-M Decode (`M <= 16`)**: Persistent `chunk=8`-row MXFP4 MoE decode kernel (`4.39 ms` vs `4.53 ms` stock Marlin on 108-SM GPU at `M=6` skewed; `down` CTAs reduced `2,880 -> 640`; `rel_l2 <= 2.73e-4`, 0B spill). Decode below the grouped mid-M range uses Marlin (`VLLM_MARLIN_USE_ATOMIC_ADD=1`).
   - **Grouped Mid-M (`M=48..192`)**: `sm80_mxfp4_moe_mid_m_aligned` (router BM8/BM16 handoff), `sm80_mxfp4_moe_mid_m_v2` and `sm80_mxfp4_moe_mid_m` run gate+SwiGLU and down using 8-row sparse and 16-row dense tiles. `HDLAB_SM80_MID_M_BM32=1` (default `0`) combines two same-expert dense tiles in an aligned 32-row window. Both 16-row MMAs share each dequantized weight fragment. Sparse and unpaired dense tiles retain their original arithmetic. It keeps 4 CTAs/SM on `sm_80` (`126` gate / `128` down registers, `34,304 B` SMEM) and falls back to 16-row tiles where that occupancy does not fit. `sm80_mxfp4_moe_mid_m_bm32` sets the test override or queries the occupancy-qualified mask. A negative result reports a CUDA query failure.
2. **`mxfp8_sm80.cu`** (`sm80_marlin_mxfp8_unrepack_dequant_bf16`, `sm80_bf16_gemm_lt_nt`, `sm80_mxfp8_decode_gemm`, `sm80_mxfp8_dequant_bf16`, `sm80_aligned_sm_count`):
   - **Prefill (`M >= 768`)**: Zero-LUT, branchless XOR-swizzled (`4,096 B` SMEM, 0 bank conflicts, BF16 subnormal & E4M3FN/E8M0 NaN-preserving) Marlin MXFP8 → BF16 unrepack+dequant with 3-slot LRU zero-extra-VRAM scratch reuse into a per-`(dev, M, N, K)` cached `cublasLtMatmul` auto-tuner (`+12.3%` to `+34.4%` at `M=1536`, `max_diff=0.00000`, `1.37x–1.46x` faster than Marlin at `M=3072`).
   - **Decode (`M <= 192`)**: Single-launch SM80 MXFP8 decode GEMM covering all 6 DeepSeek-V4.1 linear shapes including Engram `6144->25600` (`0.174 ms` @M=6, `0.728 ms` @M=192, 0B workspace) with 108/110-SM wave-aligned schedules (`9.74 -> 5.92 ms` across 208 calls on 108-SM GPU at `M=192`, beating Marlin at every `M`, 0B spill across all 65 kernels).
   - `sm80_mxfp8_decode_gemm_replicated` uses the same launch plan across tensor-parallel ranks for replicated projections when `HDLAB_MXFP8_ASYM_WAVE=1`.
   - On 108/110-SM ranks, `small_sm_ranges` selects measured `(cfg, split)` plans for explicit `M` ranges before the shape table. `HDLAB_MXFP8_SMALL_SM_M128=1` (default) enables the `M=97..128` bucket for six DeepSeek-V4.1 shapes and the DSpark `5120×15360` schedule. `HDLAB_MXFP8_SMALL_SM_TUNE=1` (default) adds six rows at `M ≤ 16` and `M=145..192`. Setting `HDLAB_MXFP8_SMALL_SM_M128=0` restores the previous plans. Each range keeps the measured launch grid, and 126/128-SM ranks are unaffected.
3. **`woa_sm80.cu`** (`sm80_woa_mxfp8_splitk`):
   - SM80 FP8 `wo_a` TensorCore decode kernel tuned at `G=2, R=1024, D=4096` (`M <= 192`, `0.357 ms` / `944 GB/s` at `M=6`, `0.695 ms` at `M=48`, `1.608 ms` at `M=192`, per-device `cudaFuncSetAttribute`, `rel_l2 <= 3.4e-4`, 0B spill).
   - `sm80_woa_workspace_bytes` sizes caller-owned scratch for `sm80_woa_mxfp8_splitk_ws`, the large-batch Split-K decode path.
4. **`router_align_sm80.cu`** (`sm80_fused_gate_topk_align`, `sm80_fused_topk_align_from_logits`, `sm80_router_align_init`):
   - Fused 4-warp `BK=128` TensorCore Split-K gate GEMM + underflow-safe `sqrt(softplus)` score correction + deterministic Top-6 selection + local-expert alignment for `M <= 192` (0B spill).
   - `sm80_router_topk_only` returns weights and global expert IDs for the small-M MoE path. On older libraries, `HDLAB_ROUTER_LEGACY_ORDERED=1` enables fused alignment when the caller serializes submissions on one stream and serializes CUDA graph replays.
5. **`mla_sm80.cu`** (`hdlab_sparse_mla_prefill_h16_d512`, `hdlab_sparse_mla_prefill_h16_d512_inv_rope`, `sm80_sparse_mla_decode`):
   - **Prefill**: Q-in-registers, `BK=32` 2-stage `cp.async` double-buffered (`70.5 KiB` XOR-swizzled SMEM, 2 CTAs/SM, 0B spill) TensorCore Sparse MLA (`H=16, D=512`) with fused inverse GPT-J RoPE epilogue (`367 µs` at `Q=1536, K=512`, `1.35x` faster than 3-CTA/SM single-stage, `rel_l2 <= 2.06e-3`).
   - **Decode**: 8-warp split-K SM80 TensorCore Sparse MLA decode + FP32 reducer (`0.55 ms` at `c=1`, `1.41 ms` at `c=32`, 0B spill).
   - `sm80_sparse_mla_decode_inv_rope` fuses inverse GPT-J RoPE into the final BF16 store for decode-only batches when `HDLAB_MLA_DECODE_FUSE_INV_ROPE=1`, `CompilationMode.NONE` is active, and the CUDA graph runtime mode is `FULL` or `NONE`. Piecewise CUDA graphs retain the separate rotation.
6. **`mqa_sm80.cu`** (`hdlab_topk_per_row_sm80`, `hdlab_mqa_logits_tc_h32_d128`, `sm80_fp8_mqa_logits_tc`, `hdlab_fp8_e4m3_to_bf16`):
   - 2-pass SMEM-buffered vectorized `float4` 11-bit coarse+fine radix histogram + deterministic 32-bit tie-breaking + in-SMEM 512-element bitonic ascending sort (`-1`-padded, up to `1,546 GB/s` HBM2e) + SM80 TensorCore MQA logits with causal CTA early-exit.
   - `sm80_fp8_paged_mqa_logits` computes causal logits directly from the paged FP8 KV cache.
7. **`mhc_sm80.cu`** (`hdlab_mhc_post_collapse_rmsnorm`, `hdlab_mhc_mix_gemm_cublas`, `hdlab_mhc_mix_gemm_splitk`, `hdlab_mhc_sinkhorn_24`):
   - Single-pass vectorized (`uint4`) mHC post-residual collapse + RMSNorm, cuBLAS FP32-output mix projection (+ per-device BF16 `fn` cache, `HDLAB_MHC_FN_BF16_CACHE=1`), and register-resident 20-iteration Sinkhorn projection (`4.02x` faster than TileLang at `M=3072`).
   - `hdlab_mhc_mix_gemm_sinkhorn_fused` combines the Split-K mix projection and Sinkhorn in one launch.
   - `hdlab_mhc_fused_small_m` runs the fused boundary. With `HDLAB_MHC_SMALL_M=1`, `hdlab_mhc_small_m_split_norm` handles post-mapped boundaries at `M ∈ {1, 4, 6, 8}`, `H=5120` and effective `DSV41_MHC_SIDE=ar` or `1`. It coalesces the mix weights into 128-byte warp reads and reduces RMSNorm independently for each token. `hdlab_mhc_fused_small_m_sinkhorn` then consumes columns 0–24 of the same workspace on an ordered stream. Column 25 is unused.
   - Split-norm callers must supply disjoint residual input and output buffers. Align `x`, `res`, `fn`, `norm_w`, `layer_in` and `workspace` to 16 bytes, and `post`, `comb`, `pre_mix` and `res_out` to 4 bytes. Retain at least `hdlab_mhc_fused_small_m_workspace_bytes(M, H)` bytes through the matching Sinkhorn. Invalid data arguments return `-1`. A null stream selects the CUDA default stream.
   - Initialize before capture with `hdlab_mhc_fused_init` or `hdlab_mhc_init`. Each device owns 16 zero-initialized 32-bit tickets outside the workspace. The last normalization CTA for each token resets its ticket. Callers must order split-norm boundaries across streams and graph replays on the same device. The deferred Sinkhorn can overlap later work because it reads only its own boundary’s workspace.
   - Split-norm uses 0 B of local-memory spill across `sm_80`, `sm_86`, and `sm_89`. It changes the floating-point reduction order. Prior kernel comparisons found bitwise-equal residuals, up to one BF16 ULP in layer input, and mix differences below 3e-7.
8. **`kv_dequant_sm80.cu`** (`hdlab_dequantize_gather_k_sm80`):
   - Pure-integer bit-level OCP FP8-E4M3FN × UE8M0 → BF16 paged KV-cache (`584` B/token) dequantize-and-gather (`0`-bit diff across all `255 × 256` pairs including `e==0`, `6.0x–13.1x` faster than Triton, 0B spill, 32 regs).

## Companion Runtime Patches (in `patches/`)

- `patches/patch_sm80_kernels.py`: Single consolidated installer wiring all 8 CUDA modules, 3-slot LRU MXFP8 dequant + `cublasLtMatmul` auto-tuner, dynamic indexer logits chunking (`VLLM_SPARSE_INDEXER_MAX_LOGITS_MB=128`), compressed-KV cache, wave alignment (`110 -> 108`), and asymmetric SM-weighted EPLB.
- `patches/patch_eplb_dsv41.py` installs bounded, synchronous EPLB for DeepSeek-V4.1 from the consolidated installer. The Docker build argument `HDLAB_ENABLE_EPLB_PATCH` defaults to `auto`.
- `patches/patch_paged_mqa_dsv41.py` installs the paged MQA dispatch after the consolidated installer.
- `patches/patch_prefill_tbo.py`: 4-edge 2-microbatch Compute↔CE-DMA prefill overlap + Causal Edge-4 MLA & `o_proj(A)` overlap + persistent per-device TBO KV workspace + 2-bank FIFO gather-only Edge 3/4 with fused `q8_moe_sum_pack`.
- `patches/patch_mla_decode_inv_rope.py` installs the decode inverse-RoPE hook after the optional TBO patch.
- `patches/patch_prefill_layer20.py`: Opt-in (`HDLAB_PREFILL_PRUNE_LAYER=0|20..39`, default `0` = 100% exact 40-layer prefill) experimental approximate intermediate-chunk prefill pruning (auto-disabled when prefix caching or KV offloading is enabled unless overridden).
- `patches/patch_v2_greedy_argmax.py`: TP-local greedy argmax (`HDLAB_V2_GREEDY_ARGMAX=1`) eliminating full-vocab `[M, 129280]` BF16 AllGather in both target verification and DSpark Markov drafting (4x less `markov_w2` GEMM).
- `patches/patch_moe_epilogue.py`: Fused MoE weighted sum + shared expert add + INT8 block-64 pack (`q8_moe_sum_pack`, `HDLAB_MOE_Q8_EPILOGUE_FUSE=1`).

## Standalone Build

```bash
make -j"$(nproc)" -C extensions/sm80_kernels
```

## Additional C entry points

On a Linux build, list the exports with `nm -D --defined-only libsm80_kernels.so`.

| Purpose | Entry points |
| :--- | :--- |
| MQA logits | `sm80_fp8_mqa_logits_tc_h32_d128` |
| Sparse MLA decode workspace and exact probability control | `sm80_sparse_mla_decode_workspace_bytes`, `sm80_sparse_mla_decode_get_exact_p`, `sm80_sparse_mla_decode_set_exact_p` |
| MXFP8 dequantization, launch-plan tuning and workspace | `sm80_marlin_fp8_bf16scale_unrepack_dequant_bf16`, `sm80_mxfp8_decode_gemm_cfg`, `sm80_mxfp8_decode_workspace_bytes` |
| Router workspace | `sm80_fused_gate_topk_align_workspace_bytes` |
| MXFP4 grouped dispatch and workspace | `sm80_mxfp4_moe_mid_m`, `sm80_mxfp4_moe_mid_m_v2`, `sm80_mxfp4_moe_mid_m_aligned`, `sm80_mxfp4_moe_mid_m_workspace_bytes`, `sm80_mxfp4_moe_small_m_workspace_bytes` |
| WoA tuning | `sm80_woa_tune`, `sm80_woa_tune_big`, `sm80_woa_tune_big_ws` |
