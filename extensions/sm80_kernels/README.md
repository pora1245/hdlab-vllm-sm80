# SM80 Custom Compute Kernels (`extensions/sm80_kernels/`)

Apache-2.0 CUDA kernels for SM80+ (Ampere / Ada) GPUs, compiled from source as a multi-arch fatbin (`sm_80`, `sm_86`, `sm_89`, `compute_89`).

## Included Kernels & Runtime Optimizations

1. **`sm80_marlin_mxfp8_unrepack_dequant_bf16`**:
   - Zero-LUT, branchless bit-level FP8 E4M3FN × E8M0 → BF16 unrepack+dequant directly from Marlin's repacked MXFP8 weight tensor (`0.000000` max error vs FP32 reference, 100% coalesced 128-bit HBM reads and writes).
   - Used for large-M prefill (`M >= 512`, configurable via `HDLAB_MXFP8_CUBLAS_MIN_M`) with a single shared per-device BF16 scratch buffer (~52 MiB, zero extra weight VRAM), handing off to cuBLAS BF16 TensorCores (~253 TFLOPS on CMP 170HX / A100) for a 1.37x–1.46x speedup over Marlin MXFP8 at `M=3072` while leaving decode (`M < 512`) untouched.
2. **`sm80_aligned_sm_count`**:
   - Runtime SM count wave-alignment helper: aligns awkward non-divisible SM counts (`sm >= 16 and sm % 4 != 0`, e.g., `110 -> 108`) to avoid TP4 wave-quantization stragglers without hardcoding any GPU model.
3. **Runtime SM-weighted EPLB** (via `patches/patch_sm80_kernels.py`):
   - Automatically activates when GPUs in an EP group have asymmetric SM counts (e.g., `128 / 126 / 110 / 108`). Keeps strictly equal expert counts per GPU (zero extra VRAM) while weighting `DefaultEplbPolicy.balanced_packing` by each GPU's aligned SM count.

## Standalone Build

```bash
make -C extensions/sm80_kernels
```
