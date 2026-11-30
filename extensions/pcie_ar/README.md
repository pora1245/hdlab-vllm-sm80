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

`HDLAB_PCIE_AR_BUTTERFLY_MAX_ROWS=N` defaults to `0` (off) and accepts values through `8`. For BF16 `[M, 5120]` inside this cap, the communicator can substitute the butterfly when FlashInfer has already selected `TRUE_RING`. A configuration disagreement, old library, failed shared-page registration or failed residency check disables the substitution on all ranks. The earlier CE and fused hooks retain precedence.

- Hop 1 writes to `rank ^ 1` and hop 2 writes the rounded pair sum to `rank ^ 2`. A system fence and a four-rank rendezvous finish each set of writes. All receivers read stable packets. The dedicated 320 KiB IPC payload banks carry eight encoded BF16 lanes per packet. Only the NaN bit pattern `0xFFFF` is remapped to `0x7FFF`.
- One shared tmpfs page in `/dev/shm` carries aligned 64-bit phase and call tickets. Initialization maps and registers the page in every process, then unlinks it. The wait kernel uses one CTA per GPU with a five-second watchdog. The packet kernels launch `16x64`, `8x128` or `4x256` via `HDLAB_PCIE_AR_BUTTERFLY_GRID`. Kernel boundaries join the CTAs.
- The result on all four ranks is `RN(RN(x0 + x1) + RN(x2 + x3))`. Each addition uses FP32 followed by BF16 round-to-nearest-even. NaN sums yield `0x7FFF`. A different reduction order can give a different BF16 result.
- All ranks must submit the same logical calls and replay order. Eager submissions are event-ordered, and a capture uses one collective stream. The native entry point rejects a second capture stream before launch. At replay, a device guard traps on overlapping use and the ranks check the captured call and row count. An in-flight protocol failure is terminal for the workspace.
- The revised protocol needs four-GPU accuracy, capture and latency measurements. The earlier single-kernel prototype timings do not measure this implementation.

`tests/pcie_butterfly_codec_test.cpp` checks the encoding, arithmetic and four-rank phase interleavings on CPU. `tests/bench_t3_butterfly.py` provides the four-rank harness and a CPU-only `--selfcheck`.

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

## C entry points

On a Linux build, list the exports with `nm -D --defined-only libpcie_ar.so`.

| Purpose | Entry points |
| :--- | :--- |
| IPC buffer lifetime | `pcie_alloc`, `pcie_free`, `pcie_export`, `pcie_open`, `pcie_close` |
| Collectives and workspace | `pcie_reduce`, `pcie_v2`, `pcie_workspace_bytes`, `pcie_small_f32_ar`, `pcie_small_ag_lastdim` |
| INT8 collectives | `pcie_reduce_q8`, `pcie_reduce_q8_split`, `pcie_reduce_q8_split_fanout`, `pcie_reduce_q8_gather_only`, `pcie_reduce_q8_gather_only_fanout` |
| Fused epilogues | `pcie_ar_q8_from_moe`, `pcie_ar_q8_from_moe_split`, `pcie_ar_q8_from_moe_start`, `pcie_q8_unpack_mhc_post_collapse_rmsnorm` |
| Butterfly layout and dispatch | `pcie_ar_butterfly_layout`, `pcie_ar_butterfly_bind`, `pcie_ar_butterfly_prepare`, `pcie_ar_butterfly` |
| Copy, error reporting and diagnostics | `pcie_copy`, `pcie_error`, `pcie_fill`, `pcie_check`, `pcie_gap`, `pcie_gap_reduce`, `pcie_granular`, `pcie_hbm` |
