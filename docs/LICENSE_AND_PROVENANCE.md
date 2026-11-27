# HDLAB Kernel Provenance & License Audit

All runtime components of HDLAB are permissive open-source (**Apache-2.0 / MIT / BSD**),
with zero AGPL/GPL quantization dependencies.

| Component | Source / Origin | License | Notes |
| :--- | :--- | :--- | :--- |
| `extensions/pcie_ar/*` (`ce-int8`, `ce-int8-hier`, `small_f32`, `small_ag`) | Original HDLAB CUDA/Python | **Apache-2.0** | Multi-arch fatbin (`sm_80`, `sm_86`, `sm_89`, `compute_89` PTX); SM >= 8.0 |
| `extensions/engram_nvme/engram_nvme.cpp` | Original HDLAB C++20 | **Apache-2.0** | `O_DIRECT + io_uring`, `scale_ram`, `RowCache`, `cuLaunchHostFunc`, RAM host-node gather |
| `patches/patch_comm_v41.py` | Original HDLAB | **Apache-2.0** | Wires `pcie_ar.Collective` into vLLM `CudaCommunicator` |
| `patches/patch_engram_v41.py` | Original HDLAB | **Apache-2.0** | Exact `cudaHostAllocMapped`, `MADV_DONTNEED` streaming, 5-mode Engram, TP4 head interleaving |
| `patches/patch_clean_base.py` | Original HDLAB | **Apache-2.0** | Strips unused third-party hooks & AGPL artifacts from base images |
| `tools/drop-model-pagecache.c` | Original HDLAB C | **Apache-2.0** | `posix_fadvise(POSIX_FADV_DONTNEED)` page-cache evictor |
| MXFP8 Linear (`MarlinMxfp8LinearKernel`) | Upstream vLLM | **Apache-2.0** | Native SM80+ W8A16 Marlin GEMM |
| MXFP4 MoE (`MarlinExperts`) | Upstream vLLM | **Apache-2.0** | Native SM80+ W4A16 Marlin MoE |
| Sparse MLA Attention (SM80) | Upstream vLLM + `HalfVulpes/Deepinfer-SM80` | **Apache-2.0** | Triton sparse MLA + Split-K flash-decoding |
| PCIe IPC Small AllReduce | FlashInfer | **Apache-2.0** | Handles 1..47 rows below `ce-int8` crossover |
| `liburing2` | System dynamic library (`-luring`) | **MIT** | Dynamically linked |
| `TileLang` / `Triton` | PyPI runtime dependencies | **MIT** | JIT kernel compilers |
