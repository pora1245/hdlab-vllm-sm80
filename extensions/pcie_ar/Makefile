# SPDX-License-Identifier: Apache-2.0
NVCC ?= nvcc
ARCH_FLAGS ?= -gencode arch=compute_80,code=sm_80 \
              -gencode arch=compute_86,code=sm_86 \
              -gencode arch=compute_89,code=sm_89 \
              -gencode arch=compute_89,code=compute_89
NVCCFLAGS ?= -O3 -std=c++17 $(ARCH_FLAGS) -Xcompiler -fPIC -shared
TARGET ?= libpcie_ar.so

all: $(TARGET)

$(TARGET): pcie.cu layout.h ce_gap.cuh bfly_codec.h butterfly.cuh
	$(NVCC) $(NVCCFLAGS) pcie.cu -o $@

clean:
	rm -f $(TARGET)

.PHONY: all clean
