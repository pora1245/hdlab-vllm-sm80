# PCIe Multi-GPU Collectives (`pcie_ar`)

Single-node TP4 CUDA IPC collectives for non-NVLink PCIe GPUs (`SM >= 8.0`). Compiled as a fatbin targeting `sm_80`, `sm_86`, `sm_89`, and forward-compatible `compute_89` PTX.

Skip or disable this module (`HDLAB_PCIE_AR_IMPL=off`) on NVLink SXM nodes.

## Modes (`VLLM_PCIE_AR_CE`)

- `ce-int8`: Flat 4-rank vectorized sub-warp block-64 INT8 DMA Copy-Engine collectives with 1-round one-shot CE-DMA for `M <= 64` (`46.5–84.2 µs`/AR), 2-round single-shot `3072`-row prefill (`50.2 MiB` union workspace), fused `q8_begin` + `q8_sync_scatter`/`q8_sync_gather` + `q8_unpack_and_signal`, fused `q8_unpack + mHC post-collapse + RMSNorm` (`HDLAB_Q8_MHC_FUSE=1`), and optional `q8_moe_sum_pack` epilogue (`HDLAB_MOE_Q8_EPILOGUE_FUSE=1`), bit-identical (`bit_diff=0`) across all 4 ranks. Suitable for single-PEX and flat root-complex (`NODE`/`PHB`) hosts.
- `ce-int8-hier`: 2-stage hierarchical INT8 AllReduce for dual-PEX (PXB) hosts with pairs `(0,1)` and `(2,3)`:
  1. Intra-PEX BF16 Reduce-Scatter between `rank` and `rank ^ 1`.
  2. Cross-PEX INT8 half-tensor exchange between `rank` and `rank ^ 2` with explicit IEEE-754 `__fmul_rn`/`__fadd_rn` summation (0-bit cross-rank divergence, 4x less cross-RC traffic than BF16, 33% less than flat `ce-int8`).
  3. Intra-PEX BF16 All-Gather between `rank` and `rank ^ 1`.

Small FP32 AllReduce (`<= 512` elements) and small dim-1 AllGather (`<= 16 KiB`) are dispatched through dedicated low-latency IPC paths.

## Build & test

```bash
make
torchrun --nproc_per_node=4 --standalone ../../tests/test_pcie_hier.py
```

## Integration

```bash
mkdir -p /opt/pcie-ar
cp libpcie_ar.so pcie_ar.py /opt/pcie-ar/
python3 ../../patches/patch_comm_v41.py
```
