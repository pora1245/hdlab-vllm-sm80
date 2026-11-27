# HDLAB — Modular Apache-2.0 PCIe Multi-GPU & Host RAM Tiering Extensions for vLLM
# Pick only the modules you need via build args:
#   --build-arg ENABLE_ENGRAM_NVME=1|0   (Module 1: 5-mode Engram RAM/NVMe offloading)
#   --build-arg ENABLE_PCIE_AR=1|0       (Module 2: PCIe ce-int8 / Dual-PEX ce-int8-hier; set 0 on NVLink SXM)
#   --build-arg CLEAN_BASE=1|0           (Strip unused third-party hooks & AGPL leftovers if present)
ARG BASE_IMAGE=vllm/vllm-openai:latest
FROM ${BASE_IMAGE}

ARG ENABLE_ENGRAM_NVME=1
ARG ENABLE_PCIE_AR=1
ARG CLEAN_BASE=1

# Optional: clean unused third-party hooks / AGPL artifacts from base image
COPY patches/patch_clean_base.py /tmp/patch_clean_base.py
RUN if [ "$CLEAN_BASE" = "1" ]; then python3 /tmp/patch_clean_base.py; fi && rm -f /tmp/patch_clean_base.py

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

# Module 3 helper: Page-cache eviction tool
COPY tools/drop-model-pagecache.c /tmp/drop-model-pagecache.c
RUN gcc -O2 /tmp/drop-model-pagecache.c -o /usr/local/bin/drop-model-pagecache && \
    rm -f /tmp/drop-model-pagecache.c

WORKDIR /workspace
