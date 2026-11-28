# HDLAB — Third-Party Notices and Attribution

HDLAB-authored extensions and patches in this repository are licensed under the
**Apache License, Version 2.0** (see `LICENSE`).

This project builds upon and integrates with the following software:

1. **vLLM** (`https://github.com/vllm-project/vllm`)
   - License: Apache License 2.0
   - Provides the base inference engine, upstream SM80+ Marlin MXFP8 Linear
     (`MarlinMxfp8LinearKernel`), Marlin MXFP4 MoE (`Mxfp4MoEMethod` /
     `MarlinExperts`), and DeepSeek-V4.1 model architecture.

2. **Deepinfer-SM80 & Ampere Sparse Attention Patches** (`HalfVulpes/Deepinfer-SM80`, `haosdent/vllm`)
   - License: Apache License 2.0
   - Adapted Ampere (SM80+) Triton sparse-MLA attention, fused mHC, router/WoA,
     and long-context memory patches under `patches/sm80/`.

3. **FlashInfer** (`https://github.com/flashinfer-ai/flashinfer`)
   - License: Apache License 2.0
   - PCIe IPC All-Reduce small-payload collective backend.

4. **liburing / Linux `io_uring`** (`https://git.kernel.dk/cgit/liburing/`)
   - Copyright (c) 2019-2023 Jens Axboe
   - License: MIT (`extensions/engram_nvme/engram_nvme.cpp` invokes Linux `io_uring`
     syscalls directly; `Makefile` links `-luring` when `liburing-dev` is installed).

5. **TileLang & Triton**
   - License: MIT

6. **PyTorch**
   - License: BSD-3-Clause / Apache-2.0 / MIT

7. **NVIDIA CUDA Toolkit & cuBLAS**
   - License: NVIDIA Software License Agreement / CUDA EULA (runtime/compiler dependency
     provided by the host driver and base CUDA container image).

No AGPL or GPL third-party model or quantization extensions are used or required by HDLAB.
