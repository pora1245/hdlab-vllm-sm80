# HDLAB — Third-Party Notices and Attribution

HDLAB-authored extensions and patches in this repository are licensed under the
**Apache License, Version 2.0** (see `LICENSE`).

This project builds upon and integrates with the following software:

1. **vLLM** (`https://github.com/vllm-project/vllm`)
   - License: Apache License 2.0
   - Provides the base inference engine, upstream SM80+ Marlin MXFP8 Linear
     (`MarlinMxfp8LinearKernel`), Marlin MXFP4 MoE (`Mxfp4MoEMethod` /
     `MarlinExperts`), and DeepSeek-V4.1 model architecture.

2. **Deepinfer-SM80 & Ampere Sparse Attention Patches**
   - License: Apache License 2.0
   - The two `deepinfer_sm80_*.patch` files adapt sparse MLA hunks from
     [HalfVulpes/Deepinfer-SM80 at `2a828fc`](https://github.com/HalfVulpes/Deepinfer-SM80/tree/2a828fc2122b6fc59805c0c98b6aaf78e7da9b48).
   - `ampere_sparse.py` retains vLLM contributor attribution and follows the
     Ampere approach from [haosdent/vllm at `f8ea5bb`](https://github.com/haosdent/vllm/tree/f8ea5bb163c161ef38b401d055cc5fd4a934091a).

3. **FlashInfer** (`https://github.com/flashinfer-ai/flashinfer`)
   - License: Apache License 2.0
   - PCIe IPC All-Reduce small-payload collective backend.

4. **Linux `io_uring` UAPI**
   - Engram includes the system header `<linux/io_uring.h>` and invokes the
     kernel directly. The extension builds and runs without liburing.

5. **TileLang & Triton**
   - License: MIT

6. **PyTorch**
   - License: BSD-3-Clause / Apache-2.0 / MIT

7. **NVIDIA CUDA Toolkit & cuBLAS**
   - License: NVIDIA Software License Agreement / CUDA EULA (runtime/compiler dependency
     provided by the host driver and base CUDA container image).

HDLAB's repository code requires no AGPL or GPL model or quantization extensions.
Base image layers carry their own notices and license obligations.
