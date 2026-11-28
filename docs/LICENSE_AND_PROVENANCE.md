# HDLAB Kernel Provenance & License Audit

All runtime components of HDLAB are permissive open-source (**Apache-2.0 / MIT / BSD**),
with zero AGPL/GPL quantization dependencies.

| Component | Source / Origin | License | Notes |
| :--- | :--- | :--- | :--- |
| `extensions/pcie_ar/*` (`ce-int8`, `ce-int8-hier`, `small_f32`, `small_ag`) | Original HDLAB CUDA/Python | **Apache-2.0** | Multi-arch fatbin (`sm_80`, `sm_86`, `sm_89`, `compute_89` PTX); SM >= 8.0; up to 4096 rows |
| `extensions/engram_nvme/engram_nvme.cpp` | Original HDLAB C++20 | **Apache-2.0** | `O_DIRECT + io_uring`, `scale_ram`, `RowCache`, `cuLaunchHostFunc`, RAM host-node gather |
| `extensions/sm80_kernels/mxfp8_sm80.cu` | Original HDLAB CUDA | **Apache-2.0** | Zero-LUT Marlin MXFP8 E4M3FN×E8M0 → BF16 unrepack+dequant for cuBLAS high-M prefill |
| `patches/patch_comm_v41.py` | Original HDLAB | **Apache-2.0** | Wires `pcie_ar.Collective` into vLLM `CudaCommunicator` |
| `patches/patch_engram_v41.py` | Original HDLAB | **Apache-2.0** | Exact `cudaHostAllocMapped`, `MADV_DONTNEED` streaming, 5-mode Engram, TP4 head interleaving |
| `patches/patch_adaptive_verify_sm80.py` | Original HDLAB | **Apache-2.0** | Enables DSpark adaptive verification (`enable_adaptive_verification=true`) on SM80 CUDA |
| `patches/patch_sm80_kernels.py` | Original HDLAB | **Apache-2.0** | Wires `mxfp8_sm80.cu` cuBLAS prefill, runtime wave-quantization SM alignment, and SM-weighted EPLB |
| `patches/patch_clean_base.py` | Original HDLAB | **Apache-2.0** | Strips unused third-party hooks & AGPL artifacts from base images |
| `patches/sm80/*` (`ampere_sparse.py`, `dsv41_mhc_fused.py`, `dsv41_router_mm.py`, `dsv41_wo_a.py`, `deepinfer_sm80_*.patch`, etc.) | Upstream vLLM + `HalfVulpes/Deepinfer-SM80` + HDLAB | **Apache-2.0** | Plain-text SM80 Sparse MLA Split-K, fused mHC, router/WoA, and long-context memory patches |
| `tools/drop-model-pagecache.c` | Original HDLAB C | **Apache-2.0** | `posix_fadvise(POSIX_FADV_DONTNEED)` page-cache evictor |
| MXFP8 Linear (`MarlinMxfp8LinearKernel`) | Upstream vLLM | **Apache-2.0** | Native SM80+ W8A16 Marlin GEMM (decode path) |
| MXFP4 MoE (`MarlinExperts`) | Upstream vLLM | **Apache-2.0** | Native SM80+ W4A16 Marlin MoE |
| PCIe IPC Small AllReduce | FlashInfer | **Apache-2.0** | Handles 1..47 rows below `ce-int8` crossover |
| `liburing2` | System dynamic library (`-luring`) | **MIT** | Dynamically linked |
| `TileLang` / `Triton` | PyPI runtime dependencies | **MIT** | JIT kernel compilers |
