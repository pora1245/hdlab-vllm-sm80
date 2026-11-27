# HDLAB — Apache-2.0 SM80+ vLLM Engine Extensions for DeepSeek-V4.1-Flash
# Multi-arch PCIe AllReduce (ce-int8 & Dual-PEX ce-int8-hier) + 5-Mode Engram Offloading
ARG BASE_IMAGE=vllm/vllm-openai:latest
FROM ${BASE_IMAGE}

# Install liburing for O_DIRECT + io_uring Engram NVMe streaming (MIT-licensed dynamic library)
RUN apt-get update && \
    apt-get install -y --no-install-recommends liburing-dev && \
    rm -rf /var/lib/apt/lists/*

# 1. Build Apache-2.0 Multi-Arch PCIe AllReduce + AllGather (SM80/86/89 + forward-compat PTX)
WORKDIR /opt/pcie-ar
COPY extensions/pcie_ar/ /opt/pcie-ar/
RUN nvcc -O3 -std=c++17 \
      -gencode arch=compute_80,code=sm_80 \
      -gencode arch=compute_86,code=sm_86 \
      -gencode arch=compute_89,code=sm_89 \
      -gencode arch=compute_89,code=compute_89 \
      -Xcompiler -fPIC -shared \
      /opt/pcie-ar/pcie.cu -o /opt/pcie-ar/libpcie_ar.so

# 2. Build Apache-2.0 Engram 5-Mode NVMe + RAM Host-Node Gather library
WORKDIR /opt/engram-nvme
COPY extensions/engram_nvme/engram_nvme.cpp /opt/engram-nvme/
RUN g++ -O3 -std=c++20 -fPIC -shared -pthread \
      /opt/engram-nvme/engram_nvme.cpp -luring -ldl \
      -o /opt/engram-nvme/libengram_nvme.so

# 3. Build page-cache eviction helper
COPY tools/drop-model-pagecache.c /tmp/drop-model-pagecache.c
RUN gcc -O2 /tmp/drop-model-pagecache.c -o /usr/local/bin/drop-model-pagecache && \
    rm -f /tmp/drop-model-pagecache.c

# 4. Apply clean Apache-2.0 vLLM patches
COPY patches/patch_clean_base.py patches/patch_comm_v41.py patches/patch_engram_v41.py /tmp/
RUN python3 /tmp/patch_clean_base.py && \
    python3 /tmp/patch_comm_v41.py && \
    python3 /tmp/patch_engram_v41.py && \
    rm -f /tmp/patch_clean_base.py /tmp/patch_comm_v41.py /tmp/patch_engram_v41.py && \
    python3 -m py_compile \
      /opt/pcie-ar/pcie_ar.py \
      /usr/local/lib/python3.12/dist-packages/vllm/distributed/device_communicators/cuda_communicator.py \
      /usr/local/lib/python3.12/dist-packages/vllm/models/deepseek_v4_1/common/engram.py

WORKDIR /workspace
