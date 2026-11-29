# HDLAB Kernel Provenance & License Audit

All HDLAB-authored extensions and patches in this repository are licensed under **Apache-2.0**,
building on permissive open-source dependencies (Apache-2.0 / MIT / BSD) plus the host/base
NVIDIA CUDA Toolkit and cuBLAS runtime (NVIDIA CUDA EULA), with zero AGPL/GPL model or
quantization dependencies.

| Component | Source / Origin | License | Notes |
| :--- | :--- | :--- | :--- |
| `extensions/pcie_ar/*` (`ce-int8`, `ce-int8-hier`, `small_f32`, `small_ag`) | Original HDLAB CUDA/Python | **Apache-2.0** | Multi-arch fatbin (`sm_80`, `sm_86`, `sm_89`, `compute_89` PTX); 1-round `M<=64` + 2-round `3072`-row vectorized block-64 INT8 with zero-VRAM 2-bank FIFO `M<=1536` ping-pong, fused `q8_begin`/`q8_sync`/`q8_mHC` + split/sync fused MoE `q8_moe_sum_pack` |
| `extensions/engram_nvme/engram_nvme.cpp` | Original HDLAB C++20 | **Apache-2.0** | `O_DIRECT + io_uring` (`READ_FIXED`, `FIXED_FILE`, CQ batch), non-power-of-2 CLOCK `RowCache`, 2-level demand/prefetch queue, cross-chunk prefetch, `cuLaunchHostFunc` |
| `extensions/sm80_kernels/sm80_common.cuh` | Original HDLAB CUDA | **Apache-2.0** | Shared SM80 PTX/BF16 helpers for `libsm80_kernels.so` |
| `extensions/sm80_kernels/mxfp4_moe_sm80.cu` | Original HDLAB CUDA | **Apache-2.0** | Prefill high-occupancy 4-warp `BM=32/64` + Adaptive-16 `BM=128` MXFP4 MoE (`w13+SwiGLU` + `w2`) + small-M `chunk=8` persistent decode MXFP4 MoE consuming Marlin repacked weights directly (0 extra VRAM, full `e8m0`, 0B spill on `sm_80`) |
| `extensions/sm80_kernels/mxfp8_sm80.cu` | Original HDLAB CUDA | **Apache-2.0** | Zero-LUT XOR-swizzled Marlin MXFP8 E4M3FN×E8M0 → BF16 unrepack+dequant + per-shape `cublasLtMatmul` auto-tuner for high-M prefill + single-launch SM80 MXFP8 decode GEMM (incl. Engram `6144→25600` & 108/110-SM wave-aligned schedules, 0B spill on `sm_80`) |
| `extensions/sm80_kernels/woa_sm80.cu` | Original HDLAB CUDA | **Apache-2.0** | SM80 FP8 `wo_a` TensorCore decode kernel (`G=2, R=1024, D=4096`, `M <= 192`, per-device `cudaFuncSetAttribute`, 0B spill on `sm_80`) |
| `extensions/sm80_kernels/router_align_sm80.cu` | Original HDLAB CUDA | **Apache-2.0** | Fused SM80 4-warp BK=128 TensorCore Split-K gate GEMM + `sqrt(softplus)` score correction + deterministic Top-6 + local-expert alignment (`M <= 192`, 0B spill on `sm_80`) |
| `extensions/sm80_kernels/mhc_sm80.cu` | Original HDLAB CUDA | **Apache-2.0** | Single-pass vectorized `uint4` mHC post-collapse + RMSNorm, cuBLAS FP32 mix projection (+ per-device BF16 `fn` cache), register-resident Sinkhorn-24 |
| `extensions/sm80_kernels/mqa_sm80.cu` | Original HDLAB CUDA | **Apache-2.0** | 2-pass SMEM-buffered vectorized `float4` 11-bit coarse+fine Radix TopK-512 (deterministic 32-bit tie-breaking, in-SMEM bitonic sort) + SM80 TensorCore MQA logits with causal CTA early-exit |
| `extensions/sm80_kernels/mla_sm80.cu` | Original HDLAB CUDA | **Apache-2.0** | Q-in-registers `BK=32` 2-stage double-buffered (`70.5 KiB`, 2 CTAs/SM) Sparse MLA prefill (`H=16, D=512`) + fused inverse GPT-J RoPE epilogue + 8-warp split-K TensorCore Sparse MLA decode (`0B` spill on `sm_80`) |
| `extensions/sm80_kernels/kv_dequant_sm80.cu` | Original HDLAB CUDA | **Apache-2.0** | 0-FP pure-integer 16B/32B OCP FP8-E4M3FN × UE8M0 paged KV-cache (`584` B/tok) dequantize-and-gather (`0`-bit diff across `255×256` incl. `e==0`) |
| `patches/patch_comm_v41.py` | Original HDLAB | **Apache-2.0** | Wires `pcie_ar.Collective` + async defer hook into vLLM `CudaCommunicator` |
| `patches/patch_engram_v41.py` | Original HDLAB | **Apache-2.0** | Exact `cudaHostAllocMapped`, `MADV_DONTNEED` streaming, 5-mode Engram, TP4 head interleaving, packed 264B prefill AllGather, dynamic 3072-token RAM/NVMe host gather |
| `patches/patch_adaptive_verify_sm80.py` | Original HDLAB | **Apache-2.0** | Enables DSpark adaptive verification (`enable_adaptive_verification=true`) on SM80 CUDA |
| `patches/patch_offload_dsv41.py` | Original HDLAB | **Apache-2.0** | Native CPU RAM KV offloading for DeepSeek-V4.1 (`CircularBufferSpec` skip-group + TP4 replicated MLA `/dev/shm` deduplication) |
| `patches/patch_sm80_kernels.py` | Original HDLAB | **Apache-2.0** | Single consolidated installer wiring all 8 SM80 CUDA modules (`libsm80_kernels.so`), 3-slot LRU MXFP8 dequant + `cublasLtMatmul`, `584`-byte KV dequant guard, dynamic indexer logits chunking (`128 MiB`), zero-sync compressed-KV cache, wave alignment, and SM-weighted EPLB |
| `patches/patch_prefill_tbo.py` | Original HDLAB | **Apache-2.0** | 4-edge 2-microbatch Compute↔CE-DMA prefill overlap (`HDLAB_PREFILL_TBO=1`, Causal Edge-4 + `o_proj(A)` overlap, persistent per-device KV workspace, 2-bank FIFO Edge 3/4 gather-only + fused `q8_moe_sum_pack`, zero decode overhead) |
| `patches/patch_prefill_layer20.py` | Original HDLAB | **Apache-2.0** | Opt-in (`HDLAB_PREFILL_PRUNE_LAYER=0|20..39`, default `0` = exact 40L) experimental approximate intermediate-chunk prefill pruning (auto-disabled when prefix caching or KV offloading is active unless overridden) |
| `patches/patch_v2_greedy_argmax.py` | Original HDLAB | **Apache-2.0** | TP-local greedy argmax for V2 `GPUModelRunner` + DSpark speculator (16B/row `small_ag_lastdim` + TP-sliced `markov_w2`, eliminating full-vocab AllGather) |
| `patches/patch_moe_epilogue.py` | Original HDLAB | **Apache-2.0** | Fused MoE weighted sum + shared expert add + INT8 block-64 pack (`q8_moe_sum_pack`, `HDLAB_MOE_Q8_EPILOGUE_FUSE=1`) |
| `patches/patch_clean_base.py` | Original HDLAB | **Apache-2.0** | Strips unused third-party hooks & AGPL artifacts from base images |
| `patches/sm80/*` (`ampere_sparse.py`, `dsv41_mhc_fused.py`, `dsv41_router_mm.py`, `dsv41_wo_a.py`, `deepinfer_sm80_*.patch`, etc.) | Upstream vLLM + `HalfVulpes/Deepinfer-SM80` + `haosdent/vllm` + HDLAB | **Apache-2.0** | Plain-text SM80 Sparse MLA Split-K, fused mHC, router/WoA, and long-context memory patches |
| `tools/drop-model-pagecache.c` | Original HDLAB C | **Apache-2.0** | `posix_fadvise(POSIX_FADV_DONTNEED)` page-cache evictor |
| MXFP8 Linear (`MarlinMxfp8LinearKernel`) | Upstream vLLM | **Apache-2.0** | Native SM80+ W8A16 Marlin GEMM fallback |
| MXFP4 MoE (`MarlinExperts`) | Upstream vLLM | **Apache-2.0** | Native SM80+ W4A16 Marlin MoE (`M=17..192` decode path) |
| PCIe IPC Small AllReduce | FlashInfer | **Apache-2.0** | Handles 1..23 rows below `ce-int8` crossover |
| `liburing2` | System dynamic library (`-luring`) | **MIT** | Dynamically linked |
| `TileLang` / `Triton` | PyPI runtime dependencies | **MIT** | JIT kernel compilers |
