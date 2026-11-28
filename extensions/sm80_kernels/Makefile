NVCC ?= nvcc
GENCODE ?= -gencode arch=compute_80,code=sm_80 -gencode arch=compute_86,code=sm_86 -gencode arch=compute_89,code=sm_89 -gencode arch=compute_89,code=compute_89
NVCCFLAGS ?= -O3 -std=c++17 --use_fast_math $(GENCODE) -Xcompiler -fPIC

all: libsm80_kernels.so

libsm80_kernels.so: mxfp8_sm80.cu
	$(NVCC) $(NVCCFLAGS) -shared mxfp8_sm80.cu -o $@

clean:
	rm -f libsm80_kernels.so
