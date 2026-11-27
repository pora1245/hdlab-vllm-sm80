# Module 2: PCIe Multi-GPU Collectives (`pcie_ar`)

**For non-NVLink PCIe 4-GPU servers** (SM >= 8.0: CMP 170HX, A100 PCIe, RTX 3090/4090/5090, L40S; single PEX, dual PEX / PXB, or flat root-complex PHB).
NVLink SXM users (H100/B200 SXM) can skip or disable this module cleanly.

## Implementations (`VLLM_PCIE_AR_CE`)
- **`ce-int8`** (default): Flat 4-rank block-32 INT8 DMA Copy-Engine Reduce-Scatter + All-Gather (`2x` PCIe bandwidth compression, `0-bit` divergence across all 4 ranks). Best for **Single-PEX** and **Root-Complex (PHB)**.
- **`ce-int8-hier`**: Dual-PEX (**PXB**) 2-stage hierarchical INT8 AllReduce:
  - Stage 1: Intra-PEX `(0<->1, 2<->3)` BF16 Reduce-Scatter (zero root-complex traffic).
  - Stage 2: Cross-PEX `(0<->2, 1<->3)` INT8 half-tensor exchange (**4x less cross-RC traffic than BF16**, **33% less than flat `ce-int8`**) with explicit IEEE-754 `__fmul_rn`/`__fadd_rn` reduction (**0-bit divergence**, **22% lower relative error**).
  - Stage 3: Intra-PEX `(0<->1, 2<->3)` BF16 All-Gather (zero root-complex traffic).
- **Small fastpaths**: `pcie_small_f32_ar` + `pcie_small_ag_lastdim` automatically accelerate tiny collectives.

## Standalone Build & 4-GPU Verification
```bash
make
# Verify 0-bit divergence + CUDA Graph capture on 4 GPUs:
torchrun --nproc_per_node=4 --standalone ../../tests/test_pcie_hier.py
```

## Integration into Any vLLM Build
```bash
mkdir -p /opt/pcie-ar && cp libpcie_ar.so pcie_ar.py /opt/pcie-ar/
python3 ../../patches/patch_comm_v41.py
```
