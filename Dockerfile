# HDLAB — Modular Apache-2.0 PCIe Multi-GPU & Host RAM Tiering Extensions for vLLM
# Pick only the modules you need via build args:
#   --build-arg ENABLE_SM80_PATCHES=0|1         (Apply Apache-2.0 SM80 attention/mHC/router/DSpark patches)
#   --build-arg ENABLE_ENGRAM_NVME=1|0          (Module 1: 5-mode Engram RAM/NVMe offloading)
#   --build-arg ENABLE_PCIE_AR=1|0              (Module 2: PCIe ce-int8 / Dual-PEX ce-int8-hier; set 0 on NVLink SXM)
#   --build-arg ENABLE_ADAPTIVE_VERIFY_SM80=1|0 (Module 4: DSpark adaptive verification on SM80 CUDA)
#   --build-arg ENABLE_SM80_KERNELS=1|0         (Module 5: SM80 MXFP8 prefill cuBLAS, wave align, SM-weighted EPLB)
#   --build-arg ENABLE_PM_EXCLUSIVE=1|0         (Priority-exclusive interactive lane scheduler patch + pm_proxy.py)
#   --build-arg CLEAN_BASE=1|0                  (Strip unused third-party hooks & AGPL leftovers if present)
ARG BASE_IMAGE=vllm/vllm-openai:latest
FROM ${BASE_IMAGE}

ARG ENABLE_SM80_PATCHES=0
ARG ENABLE_ENGRAM_NVME=1
ARG ENABLE_PCIE_AR=1
ARG ENABLE_ADAPTIVE_VERIFY_SM80=1
ARG ENABLE_SM80_KERNELS=1
ARG ENABLE_PM_EXCLUSIVE=1
ARG CLEAN_BASE=1

# Optional: clean unused third-party hooks / AGPL artifacts from base image
COPY patches/patch_clean_base.py /tmp/patch_clean_base.py
RUN if [ "$CLEAN_BASE" = "1" ]; then python3 /tmp/patch_clean_base.py; fi && rm -f /tmp/patch_clean_base.py

# Optional: apply Apache-2.0 SM80 attention/mHC/router/DSpark patches onto stock vLLM
COPY patches/sm80/ /tmp/sm80-patches/
RUN if [ "$ENABLE_SM80_PATCHES" = "1" ]; then \
      chmod +x /tmp/sm80-patches/apply_sm80_patches.sh && \
      /tmp/sm80-patches/apply_sm80_patches.sh /usr/local/lib/python3.12/dist-packages; \
    fi && rm -rf /tmp/sm80-patches

# Module 2: PCIe Multi-GPU Collectives (SM >= 8.0 fatbin)
COPY extensions/pcie_ar/ /opt/pcie-ar/
COPY patches/patch_comm_v41.py /tmp/patch_comm_v41.py
RUN if [ "$ENABLE_PCIE_AR" = "1" ]; then \
      make -C /opt/pcie-ar && \
      python3 /tmp/patch_comm_v41.py && \
      python3 -m py_compile /opt/pcie-ar/pcie_ar.py \
        /usr/local/lib/python3.12/dist-packages/vllm/distributed/device_communicators/cuda_communicator.py; \
    else \
      rm -rf /opt/pcie-ar; \
    fi && rm -f /tmp/patch_comm_v41.py

# Module 1: 5-Mode Engram Offloading (O_DIRECT + io_uring + RAM Host-Node Gather)
COPY extensions/engram_nvme/ /opt/engram-nvme/
COPY patches/patch_engram_v41.py /tmp/patch_engram_v41.py
RUN if [ "$ENABLE_ENGRAM_NVME" = "1" ]; then \
      apt-get update && apt-get install -y --no-install-recommends liburing-dev && rm -rf /var/lib/apt/lists/* && \
      make -C /opt/engram-nvme && \
      python3 /tmp/patch_engram_v41.py && \
      python3 -m py_compile /usr/local/lib/python3.12/dist-packages/vllm/models/deepseek_v4_1/common/engram.py; \
    else \
      rm -rf /opt/engram-nvme; \
    fi && rm -f /tmp/patch_engram_v41.py

# Module 4: DSpark Adaptive Verification on SM80 CUDA
COPY patches/patch_adaptive_verify_sm80.py /tmp/patch_adaptive_verify_sm80.py
RUN if [ "$ENABLE_ADAPTIVE_VERIFY_SM80" = "1" ]; then \
      python3 /tmp/patch_adaptive_verify_sm80.py && \
      python3 -m py_compile \
        /usr/local/lib/python3.12/dist-packages/vllm/v1/attention/backends/mla/indexer.py \
        /usr/local/lib/python3.12/dist-packages/vllm/v1/attention/backends/mla/rocm_aiter_mla_sparse.py \
        /usr/local/lib/python3.12/dist-packages/vllm/models/deepseek_v4_1/ampere/ampere_sparse.py; \
    fi && rm -f /tmp/patch_adaptive_verify_sm80.py

# Module 5: SM80 Custom Compute Kernels (MXFP8 prefill cuBLAS, wave align, SM-weighted EPLB)
COPY extensions/sm80_kernels/ /opt/sm80-kernels/
COPY patches/patch_sm80_kernels.py /tmp/patch_sm80_kernels.py
RUN if [ "$ENABLE_SM80_KERNELS" = "1" ]; then \
      make -C /opt/sm80-kernels && \
      python3 /tmp/patch_sm80_kernels.py && \
      python3 -m py_compile \
        /usr/local/lib/python3.12/dist-packages/vllm/model_executor/kernels/linear/mxfp8/marlin.py \
        /usr/local/lib/python3.12/dist-packages/vllm/distributed/eplb/policy/default.py; \
    else \
      rm -rf /opt/sm80-kernels; \
    fi && rm -f /tmp/patch_sm80_kernels.py

# Priority-Exclusive scheduler lane & dual-model proxy (feat/priority-exclusive branch)
COPY patches/pm-exclusive.patch /tmp/pm-exclusive.patch
COPY patches/patch_scheduler_pm_offload.py /tmp/patch_scheduler_pm_offload.py
COPY tools/pm_proxy.py /opt/hdlab/tools/pm_proxy.py
RUN if [ "$ENABLE_PM_EXCLUSIVE" = "1" ]; then \
      command -v patch >/dev/null 2>&1 || (apt-get update && apt-get install -y --no-install-recommends patch && rm -rf /var/lib/apt/lists/*) && \
      (cd /usr/local/lib/python3.12/dist-packages && patch -p1 -N < /tmp/pm-exclusive.patch) && \
      python3 /tmp/patch_scheduler_pm_offload.py && \
      python3 -m py_compile \
        /usr/local/lib/python3.12/dist-packages/vllm/v1/core/sched/scheduler.py \
        /opt/hdlab/tools/pm_proxy.py; \
    else \
      rm -f /opt/hdlab/tools/pm_proxy.py; \
    fi && rm -f /tmp/pm-exclusive.patch /tmp/patch_scheduler_pm_offload.py

# Page-cache eviction helper
COPY tools/drop-model-pagecache.c /tmp/drop-model-pagecache.c
RUN gcc -O2 /tmp/drop-model-pagecache.c -o /usr/local/bin/drop-model-pagecache && \
    rm -f /tmp/drop-model-pagecache.c

WORKDIR /workspace
