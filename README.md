# HDLAB

Modular vLLM extensions for running DeepSeek-V4.1-Flash on PCIe multi-GPU servers and hosts with constrained system RAM.

Each component is independent and can be built or enabled separately depending on your hardware topology and compute backend.

## Components

| Component | Path | Target setup | Notes |
| :--- | :--- | :--- | :--- |
| Engram NVMe offloading | [`extensions/engram_nvme/`](extensions/engram_nvme/README.md) | Any GPU / quantization | 5 RAM/NVMe tiers (`ram`, `hybrid`, `balanced`, `nvme-cache`, `nvme`) via `O_DIRECT` + `io_uring` and `cuLaunchHostFunc` |
| PCIe collectives | [`extensions/pcie_ar/`](extensions/pcie_ar/README.md) | Non-NVLink 4-GPU PCIe (`SM >= 8.0`) | Block-32 INT8 DMA AllReduce (`ce-int8`, dual-PEX `ce-int8-hier`), small FP32 AllReduce, small AllGather; skip on NVLink SXM |
| Launcher & RAM tiering | [`scripts/run-hdlab.sh`](scripts/run-hdlab.sh) | Any model / GPU | Configurable Engram mode, PCIe collective mode, optional CPU KV offload (`0`, `auto`, or GiB), page-cache eviction helper |
| Compute kernels | *(upstream / external)* | Depends on GPU & VRAM | Tested here with upstream vLLM SM80 Marlin (`MarlinMxfp8LinearKernel`, `MarlinExperts`); replaceable with EXL3 or native FP4 |

An optional interactive priority-exclusive scheduling lane is maintained separately on the [`feat/priority-exclusive`](https://github.com/pora1245/hdlab-vllm-sm80/tree/feat/priority-exclusive) branch.

## Build

The `Dockerfile` supports per-component build arguments:

```bash
# Full build (Engram offloading + PCIe collectives)
docker build \
  --build-arg BASE_IMAGE=<upstream-vllm-sm80-image> \
  -t hdlab:main .

# NVLink SXM build (Engram offloading only, omit PCIe collectives)
docker build \
  --build-arg BASE_IMAGE=<upstream-vllm-image> \
  --build-arg ENABLE_PCIE_AR=0 \
  -t hdlab:sxm .
```

Each extension under `extensions/` also provides its own `Makefile` and patch script for standalone integration into an existing vLLM environment.

## Usage

```bash
# Single-PEX or root-complex PCIe (hybrid Engram + flat ce-int8)
MODEL_DIR=/path/to/DeepSeek-V4.1-Flash \
GPU_DEVICES=0,1,2,3 \
HDLAB_ENGRAM_MODE=hybrid \
HDLAB_PCIE_AR_IMPL=ce-int8 \
./scripts/run-hdlab.sh

# Dual-PEX (PXB pairs 0-1 and 2-3: hierarchical ce-int8-hier)
MODEL_DIR=/path/to/DeepSeek-V4.1-Flash \
GPU_DEVICES=0,1,2,3 \
HDLAB_ENGRAM_MODE=hybrid \
HDLAB_PCIE_AR_IMPL=ce-int8-hier \
./scripts/run-hdlab.sh

# 64 GB host RAM server (pure NVMe Engram, ~57 GiB container RAM)
MODEL_DIR=/path/to/DeepSeek-V4.1-Flash \
GPU_DEVICES=0,1,2,3 \
HDLAB_ENGRAM_MODE=nvme \
HDLAB_PCIE_AR_IMPL=ce-int8 \
./scripts/run-hdlab.sh

# NVLink SXM (disable PCIe AllReduce)
MODEL_DIR=/path/to/DeepSeek-V4.1-Flash \
GPU_DEVICES=0,1,2,3 \
HDLAB_ENGRAM_MODE=nvme-cache \
HDLAB_PCIE_AR_IMPL=off \
./scripts/run-hdlab.sh
```

Non-`ram` Engram modes use `io_uring_setup`, which requires `--security-opt seccomp=unconfined` (handled automatically by `scripts/run-hdlab.sh`).

## Measurements

### End-to-end serving

Hardware: 4x NVIDIA CMP 170HX (SM80, 80 GiB, PCIe Gen4 x16, single-NUMA `NODE` topology), NUMA-pinned, TP4+EP4, DeepSeek-V4.1-Flash (`MXFP8` linear + `MXFP4` MoE), DSpark 5-token speculative decoding (`enable_adaptive_verification=false`), `HDLAB_ENGRAM_MODE=hybrid`, `HDLAB_PCIE_AR_IMPL=ce-int8`, upstream vLLM Marlin SM80 kernels (`MarlinMxfp8LinearKernel` + `MarlinExperts` + SM80 Triton Sparse MLA Split-K + fused mHC).

| Metric | Value | Notes |
| :--- | :--- | :--- |
| GSM8K (`c=1`) | 12 / 12 | Greedy, `max_tokens=1024`, `Xid=0` |
| GSM8K (`c=24`, concurrent) | 24 / 24 | Greedy, `max_tokens=1024`, `Xid=0` |
| Decode `c=1` (Prose / Math / Code / Struct) | 211.2 / 235.8 / 310.3 / 402.4 tok/s | `bench.py decode` |
| Decode `c=8` steady | 557.7 tok/s | 20 s steady window |
| Decode `c=16` steady | 679.4 tok/s | 20 s steady window |
| Decode `c=32` steady | 864.9 tok/s | 20 s steady window (peak engine 990.3 tok/s) |
| Prefill 8K / 32K | 4,280 / 3,942 tok/s | `Xid=0` |
| Container RSS (`hybrid`) | 113.4 GiB | ~95 GiB lower than full RAM residency |

At `c=16`, `c=32`, and long prefill, throughput on this baseline is limited by upstream Marlin W8A16/W4A16 mid-M efficiency and the lack of adaptive verification on `DeepseekV4IndexerBackend`, not by the Engram or PCIe extensions. On custom SM80 MXFP4/MXFP8 kernels with adaptive verification enabled, the same Engram and PCIe modules sustain 1,115-1,135 tok/s at `c=32` and 8,870-9,239 tok/s on 32K prefill.

### 4-GPU PCIe AllReduce microbenchmark

Run with `tests/test_pcie_hier.py` on 4x CMP 170HX (80 GiB, PCIe Gen4 x16, single-NUMA `NODE`), hidden size 5120, BF16 input/output, CUDA Graph replay:

| Mode | 48 rows | 96 rows | 192 rows | 256 rows | Cross-rank `bit_diff` | `graph_diff` | Relative error |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `ce-int8` | 96.3 µs | 123.9 µs | 174.2 µs | 205.4 µs | 0 | 0 | 0.00745 |
| `ce-int8-hier` | 114.0 µs | 149.4 µs | 208.0 µs | 254.2 µs | 0 | 0 | 0.00584 |

`ce-int8` is faster on flat root-complex or single-PEX hosts. `ce-int8-hier` keeps stage 1 and stage 3 inside local PEX pairs `(0,1)` and `(2,3)` in BF16 and exchanges only half-tensors in INT8 across `(0,2)` and `(1,3)`, reducing cross-root-complex traffic by 4x relative to BF16 and 33% relative to flat `ce-int8`.

## License

Apache License 2.0. See [LICENSE](LICENSE), [NOTICE.md](NOTICE.md), and [docs/LICENSE_AND_PROVENANCE.md](docs/LICENSE_AND_PROVENANCE.md).
