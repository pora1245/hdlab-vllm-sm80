# HDLAB Kernel Provenance & License Audit

All HDLAB-authored extensions and patches in this repository are licensed under **Apache-2.0**,
building on permissive open-source dependencies (Apache-2.0 / MIT / BSD) plus the host/base
NVIDIA CUDA Toolkit and cuBLAS runtime (NVIDIA CUDA EULA), with zero AGPL/GPL model or
quantization dependencies. The v8 decode additions are clean-room implementations. The v8 CUDA
kernels have 0 B of local-memory spill across `sm_80`, `sm_86`, and `sm_89`.

| Component | Source / Origin | License | Notes |
| :--- | :--- | :--- | :--- |
| `extensions/pcie_ar/*` (`ce-int8`, `ce-int8-hier`, `small_f32`, `small_ag`) | Original HDLAB CUDA/Python | **Apache-2.0** | Multi-arch fatbin (`sm_80`, `sm_86`, `sm_89`, `compute_89` PTX); 1-round `M<=64` + 2-round `3072`-row vectorized block-64 INT8 with zero-VRAM 2-bank FIFO `M<=1536` ping-pong, fused `q8_begin`/`q8_sync`/`q8_mHC` + split/sync fused MoE `q8_moe_sum_pack` |
| `extensions/engram_nvme/engram_nvme.cpp` | Original HDLAB C++20 | **Apache-2.0** | `O_DIRECT + io_uring` (`READ_FIXED`, `FIXED_FILE`, CQ batch), non-power-of-2 CLOCK `RowCache`, 2-level demand/prefetch queue, cross-chunk prefetch, `cuLaunchHostFunc` |
| `extensions/sm80_kernels/sm80_common.cuh` | Original HDLAB CUDA | **Apache-2.0** | Shared SM80 PTX/BF16 helpers for `libsm80_kernels.so` |
| `extensions/sm80_kernels/mxfp4_moe_sm80.cu` | Original HDLAB CUDA | **Apache-2.0** | Prefill and persistent small-M decode consume Marlin-repacked MXFP4 weights directly with full E8M0 support. v8 adds graph-safe mid-M grouped MoE (`sm80_mxfp4_moe_mid_m_aligned`, `M=48..192`, `HDLAB_SM80_MID_M_MOE=1` default) with 4-stage `cp.async`, `ldmatrix.x4`, fused BM8/BM16 router handoff, and 0 B of extra capture VRAM. A warp-uniform `__all_sync` fixes the small-M scale vote. The grouped path preserves `MarlinExperts.moe_sum` and the fused INT8 epilogue. |
| `extensions/sm80_kernels/mxfp8_sm80.cu` | Original HDLAB CUDA | **Apache-2.0** | Zero-LUT XOR-swizzled Marlin MXFP8 E4M3FN×E8M0 → BF16 unrepack+dequant, per-shape `cublasLtMatmul` tuning for prefill, and single-launch SM80 MXFP8 decode GEMM with wave-aligned schedules. v8 adds `sm80_mxfp8_decode_gemm_replicated` for common launch plans when `HDLAB_MXFP8_ASYM_WAVE=1` (kept `0` by default) plus an atomic per-device SM count cache. |
| `extensions/sm80_kernels/woa_sm80.cu` | Original HDLAB CUDA | **Apache-2.0** | SM80 FP8 `wo_a` TensorCore decode. v8 adds large-M inter-CTA Split-K (`sm80_woa_mxfp8_splitk_ws`, `M >= 48`) with swapped-MMA shared memory, fixed-order FP32 reduction, and one reusable 8 MiB workspace per device. |
| `extensions/sm80_kernels/router_align_sm80.cu` | Original HDLAB CUDA | **Apache-2.0** | Fused TensorCore Split-K gate GEMM, `sqrt(softplus)` score correction, deterministic Top-6, and local-expert alignment. v8 adds the default-on top-K-only small-M path (`sm80_router_topk_only`). |
| `extensions/sm80_kernels/mhc_sm80.cu` | Original HDLAB CUDA | **Apache-2.0** | Vectorized mHC post-collapse + RMSNorm, cuBLAS FP32 mix projection with per-device BF16 `fn` cache, `hdlab_mhc_mix_gemm_sinkhorn_fused` (fused Split-K mix with register-resident Sinkhorn-24), and `hdlab_mhc_small_m_split_norm` (split-token small-M mHC chain for `T ∈ {1, 4, 6, 8}`, `HDLAB_MHC_SMALL_M=1` launcher default / `0` code fallback, 0 B spill across `sm_80/86/89`). |
| `extensions/sm80_kernels/mqa_sm80.cu` | Original HDLAB CUDA | **Apache-2.0** | Two-pass Radix TopK-512 with deterministic tie-breaking, SM80 TensorCore MQA logits, and default-on v8 native paged decode logits (`sm80_fp8_paged_mqa_logits`) for flattened adaptive verification. |
| `extensions/sm80_kernels/mla_sm80.cu` | Original HDLAB CUDA | **Apache-2.0** | Double-buffered Sparse MLA prefill with fused inverse GPT-J RoPE, plus 8-warp Split-K Sparse MLA decode. v8 adds `sm80_sparse_mla_decode_inv_rope` (fused inverse GPT-J RoPE for decode-only batches). |
| `extensions/sm80_kernels/kv_dequant_sm80.cu` | Original HDLAB CUDA | **Apache-2.0** | 0-FP pure-integer 16B/32B OCP FP8-E4M3FN × UE8M0 paged KV-cache (`584` B/tok) dequantize-and-gather (`0`-bit diff across `255×256` incl. `e==0`) |
| `patches/patch_comm_v41.py` | Original HDLAB | **Apache-2.0** | Wires `pcie_ar.Collective` + async defer hook into vLLM `CudaCommunicator` |
| `patches/patch_engram_v41.py` | Original HDLAB | **Apache-2.0** | Exact `cudaHostAllocMapped`, `MADV_DONTNEED` streaming, 5-mode Engram, TP4 head interleaving, packed 264B prefill AllGather, dynamic 3072-token RAM/NVMe host gather |
| `patches/patch_adaptive_verify_sm80.py` | Original HDLAB | **Apache-2.0** | Enables DSpark adaptive verification (`enable_adaptive_verification=true`) on SM80 CUDA |
| `patches/patch_offload_dsv41.py` | Original HDLAB | **Apache-2.0** | Native CPU RAM KV offloading for DeepSeek-V4.1 (`CircularBufferSpec` skip-group + TP4 replicated MLA shared memory deduplication) |
| `patches/patch_sm80_kernels.py` | Original HDLAB | **Apache-2.0** | Single consolidated installer wiring all 8 SM80 CUDA modules (`libsm80_kernels.so`), 3-slot LRU MXFP8 dequant + `cublasLtMatmul`, `584`-byte KV dequant guard, dynamic indexer logits chunking (`128 MiB`), zero-sync compressed-KV cache, wave alignment, and SM-weighted EPLB |
| `patches/patch_paged_mqa_dsv41.py` | Original HDLAB | **Apache-2.0** | Dispatches native SM80 paged MQA decode logits `sm80_fp8_paged_mqa_logits` (`HDLAB_PAGED_MQA_CUDA=1` by default) |
| `patches/patch_mla_decode_inv_rope.py` | Original HDLAB | **Apache-2.0** | Installs `sm80_sparse_mla_decode_inv_rope` (`HDLAB_MLA_DECODE_FUSE_INV_ROPE=0` code fallback when unset, `1` default in `scripts/run-hdlab.sh`), gated to decode-only batches under `CompilationMode.NONE` and `CUDAGraphMode in (NONE, FULL)` (piecewise CUDA graphs retain the separate rotation) |
| `patches/patch_eplb_dsv41.py` | Original HDLAB | **Apache-2.0** | DeepSeek-V4.1 EPLB via `--enable-eplb`, with up to 8 MiB of pinned host memory for cycle swaps, zero GPU staging, and a per-step move budget |
| `patches/patch_prefill_tbo.py` | Original HDLAB | **Apache-2.0** | 4-edge 2-microbatch Compute↔CE-DMA prefill overlap (`HDLAB_PREFILL_TBO=1`, Causal Edge-4 + `o_proj(A)` overlap, persistent per-device KV workspace, 2-bank FIFO Edge 3/4 gather-only + fused `q8_moe_sum_pack`, zero decode overhead) |
| `patches/patch_prefill_layer20.py` | Original HDLAB | **Apache-2.0** | CED prefill tracks SWA coverage for GPU prefix caching and CPU KV offload. The default `HDLAB_PREFILL_CED_MODE=exact` runs all 40 layers on a 2,560-token tail. |
| `patches/patch_v2_greedy_argmax.py` | Original HDLAB | **Apache-2.0** | TP-local greedy argmax for V2 `GPUModelRunner` + DSpark speculator (16B/row `small_ag_lastdim` + TP-sliced `markov_w2`, eliminating full-vocab AllGather) |
| `patches/patch_moe_epilogue.py` | Original HDLAB | **Apache-2.0** | Fused MoE weighted sum + shared expert add + INT8 block-64 pack (`q8_moe_sum_pack`, `HDLAB_MOE_Q8_EPILOGUE_FUSE=1`) |
| `patches/patch_clean_base.py` | Original HDLAB | **Apache-2.0** | Strips unused third-party hooks & AGPL artifacts from base images |
| `patches/pm-exclusive.patch` | Original HDLAB | **Apache-2.0** | Interactive priority-exclusive preemption scheduler lane for `--scheduling-policy priority` (`VLLM_PM_EXCLUSIVE=1`) |
| `patches/anthropic-priority.patch` | Original HDLAB | **Apache-2.0** | Propagates request `priority` through vLLM's Anthropic `/v1/messages` entrypoint (`feat/priority-exclusive`) |
| `patches/patch_scheduler_pm_offload.py` | Original HDLAB | **Apache-2.0** | Legacy idempotent helper permitting `OffloadingConnector` under `VLLM_PM_EXCLUSIVE=1` |
| `tools/pm_proxy.py` | Original HDLAB Python | **Apache-2.0** | Single-endpoint OpenAI/Anthropic priority-injecting HTTP proxy (`model` / `port` modes, fresh-connection retry) |
| `patches/sm80/*` (`ampere_sparse.py`, `dsv41_mhc_fused.py`, `dsv41_router_mm.py`, `dsv41_wo_a.py`, `deepinfer_sm80_*.patch`, etc.) | Upstream vLLM + `HalfVulpes/Deepinfer-SM80` + `haosdent/vllm` + HDLAB | **Apache-2.0** | Plain-text SM80 Sparse MLA Split-K, fused mHC, router/WoA, and long-context memory patches |
| `tools/drop-model-pagecache.c` | Original HDLAB C | **Apache-2.0** | `posix_fadvise(POSIX_FADV_DONTNEED)` page-cache evictor |
| MXFP8 Linear (`MarlinMxfp8LinearKernel`) | Upstream vLLM | **Apache-2.0** | Native SM80+ W8A16 Marlin GEMM fallback |
| MXFP4 MoE (`MarlinExperts`) | Upstream vLLM | **Apache-2.0** | Native SM80+ W4A16 Marlin MoE (fallback for decode shapes outside the enabled HDLAB paths) |
| PCIe IPC Small AllReduce | FlashInfer | **Apache-2.0** | Handles 1..23 rows below `ce-int8` crossover |
| `liburing2` | System dynamic library (`-luring`) | **MIT** | Dynamically linked |
| `TileLang` / `Triton` | PyPI runtime dependencies | **MIT** | JIT kernel compilers |
