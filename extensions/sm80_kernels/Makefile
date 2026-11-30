# SPDX-License-Identifier: Apache-2.0
NVCC ?= nvcc
GENCODE ?= -gencode arch=compute_80,code=sm_80 -gencode arch=compute_86,code=sm_86 -gencode arch=compute_89,code=sm_89 -gencode arch=compute_89,code=compute_89
NVCCFLAGS ?= -O3 -std=c++17 --use_fast_math $(GENCODE) -Xcompiler -fPIC

all: libsm80_kernels.so

SRCS := mxfp8_sm80.cu woa_sm80.cu mhc_sm80.cu mqa_sm80.cu mla_sm80.cu kv_dequant_sm80.cu mxfp4_moe_sm80.cu router_align_sm80.cu
OBJS := $(SRCS:.cu=.o)

%.o: %.cu sm80_common.cuh
	$(NVCC) $(NVCCFLAGS) -c $< -o $@

libsm80_kernels.so: $(OBJS)
	$(NVCC) $(NVCCFLAGS) -shared $(OBJS) -lcublas -lcublasLt -o $@

clean:
	rm -f $(OBJS) libsm80_kernels.so
