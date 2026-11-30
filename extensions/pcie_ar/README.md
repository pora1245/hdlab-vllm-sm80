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

## Opt-in 2-hop butterfly for tiny BF16 AllReduces

`HDLAB_PCIE_AR_BUTTERFLY_MAX_ROWS=N` (default `0` = off, at most `8`; `6` is the measured break-even) routes BF16 `[M, 5120]` with `1 <= M <= N` to a 2-hop sentinel butterfly instead of the FlashInfer PCIe IPC ring:

- Hop 1 exchanges with `rank ^ 1`, hop 2 with `rank ^ 2`. Each rank writes one peer per hop, sends `2N` bytes and pays two link latencies instead of six.
- No fence and no flag store on the data path: each BF16 lane goes on the wire as `~v` (the single NaN pattern `0xFFFF` is sent as the NaN `0x7FFF`), so a written lane is never `0x0000`. The receiver polls until no lane of a 16 B packet is `0x0000`, then stores `0x0000` back. Slots alternate by call parity in a dedicated 320 KiB region outside the union.
- A rank-local grid barrier separates the hops. `HDLAB_PCIE_AR_BUTTERFLY_GRID=16x64|8x128|4x256` picks the geometry (default `16x64`; always 1,024 threads). Initialization checks co-residency and zero local memory, and every wait traps after 5 s instead of hanging.
- Result: `RN(RN(x0 + x1) + RN(x2 + x3))` with FP32 additions and BF16 round-to-nearest-even per hop. It is bit-identical on all four ranks, including `-0.0`, and can differ from the ring by one BF16 rounding.
- Contract: every rank issues the same sequence of calls, and calls on one workspace never overlap. The wrapper chains stream changes with events; graph replays must be ordered against eager calls by the caller, as vLLM does.

`tests/pcie_butterfly_codec_test.cpp` checks the wire format and the arithmetic contract exhaustively on the CPU (no GPU needed).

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
