# HDLAB (`feat/priority-exclusive` branch)

> This branch adds an optional **interactive priority-exclusive scheduling lane** on top of [`main`](https://github.com/pora1245/hdlab-vllm-sm80/tree/main).
> If you only need the base Engram NVMe offloading and PCIe collectives without custom priority preemption, use `main`.

## Priority-Exclusive Lane: What It Does

When a single server handles both background batch jobs (`c=16..32`) and interactive chat requests, normal continuous batching slows interactive tokens down to per-request batch speed (~30-50 tok/s).

This branch adds scheduler preemption (`patches/pm-exclusive.patch`, `patches/patch_scheduler_pm_offload.py`) and an optional priority-injecting HTTP proxy (`tools/pm_proxy.py`):

- Requests arriving with `priority <= HDLAB_PRIORITY_MAX` (default `-10`) temporarily pause lower-priority batch decoding and run at near `c=1` speed (~210-400+ tok/s).
- Once the interactive turn finishes (or reaches `HDLAB_PRIORITY_MAX_EXCLUSIVE_S`), paused batch requests resume automatically.
- `HDLAB_PRIORITY_KV_RESERVE_TOKENS` defaults to `0`: when CPU RAM KV offloading is enabled, evicted KV blocks reload from host RAM in ~14-15 ms (for a 67K context), so reserving dedicated GPU VRAM is usually unnecessary. Set `65536` or `131072` only if running without CPU KV offloading.

### Enabling on this branch

```bash
MODEL_DIR=/path/to/DeepSeek-V4.1-Flash \
GPU_DEVICES=0,1,2,3 \
PORT=18000 \
HDLAB_ENGRAM_MODE=hybrid \
HDLAB_PCIE_AR_IMPL=ce-int8 \
HDLAB_PRIORITY_EXCLUSIVE=1 \
HDLAB_PRIORITY_MAX_EXCLUSIVE_S=15 \
./scripts/run-hdlab.sh
```

To expose both lanes from a single OpenAI-compatible URL (`deepseek-v4.1-flash` for normal batch requests and `deepseek-v4.1-flash-priority` for the exclusive interactive lane), run `tools/pm_proxy.py` in front of vLLM:

```bash
PM_PROXY_PORT=8000 PM_UPSTREAM_PORT=18000 python3 tools/pm_proxy.py
```

`GET /v1/models` returns both `deepseek-v4.1-flash` and `deepseek-v4.1-flash-priority`. Requests targeting `-priority` have the suffix stripped and `"priority": -10` injected automatically; requests targeting the base name pass through untouched. Set `PM_PROXY_MODE=port` for legacy dedicated-port routing.

See [docs/PM_EXCLUSIVE.md](docs/PM_EXCLUSIVE.md) for patch details, proxy environment variables, and test scripts (`tests/test_pm_proxy.py`, `tests/test_pm_exclusive.py`, `tests/test_pm_kv_pin.py`).

---

## Base HDLAB Components (inherited from `main`)

Independent vLLM extensions for running DeepSeek-V4.1-Flash on PCIe multi-GPU servers and hosts with limited system RAM.

## What You Can Do With This Repo

- **Run DeepSeek-V4.1-Flash with 64-128 GB of host RAM instead of 256+ GB**: stream Engram embedding tables from NVMe with optional RAM caching (`hybrid` cuts container RAM from ~205 GiB to ~113 GiB; `nvme` runs in ~57 GiB).
- **Speed up 4-GPU TP4 inference on non-NVLink PCIe servers**: replace BF16 NCCL AllReduce with block-32 INT8 DMA collectives (`ce-int8` for flat/single-PEX hosts, `ce-int8-hier` for dual-PEX PXB hosts), cutting PCIe traffic 2x-4x with 0-bit cross-rank divergence.
- **Use only the pieces you need**: each extension is self-contained (with its own `Makefile` and patch script) and can be enabled or omitted independently at build or launch time.
- **Keep interactive chat fast during heavy batch loads** *(separate branch)*: see [`feat/priority-exclusive`](https://github.com/pora1245/hdlab-vllm-sm80/tree/feat/priority-exclusive).

## Modules

### 1. Engram NVMe Offloading — [`extensions/engram_nvme/`](extensions/engram_nvme/README.md)
- **What it solves**: DeepSeek-V4.1 Engram tables normally require ~190 GiB of host RAM (~256 GiB under PyTorch's power-of-2 pinned allocator), causing OOM on 64-256 GB servers.
- **Who it is for**: Any GPU architecture (Ampere, Ada, Hopper, Blackwell) and any weight format (MXFP4/MXFP8, FP8, EXL3).
- **What it does**:
  - Replaces PyTorch pinned allocation with exact-size `cudaHostAllocMapped` and `MADV_DONTNEED` streaming weight loads.
  - Adds 5 selectable modes (`ram`, `hybrid`, `balanced`, `nvme-cache`, `nvme`) backed by `O_DIRECT` + `io_uring`, an optional demand-paged row cache, and CUDA Graph host nodes (`cuLaunchHostFunc`).
  - Balances 2/3/4-gram cache miss rates across TP4 ranks via head interleaving (`HDLAB_ENGRAM_INTERLEAVE=auto`).

### 2. PCIe Multi-GPU Collectives — [`extensions/pcie_ar/`](extensions/pcie_ar/README.md)
- **What it solves**: On 4-GPU servers without NVLink, TP4 BF16 AllReduce saturates PCIe bandwidth and stalls decode at mid/high batch sizes (`c=8..32`).
- **Who it is for**: Non-NVLink 4-GPU PCIe servers (`SM >= 8.0`: CMP 170HX, A100 PCIe, RTX 3090/4090/5090, L40S) on root-complex (`NODE`/`PHB`), single-PEX, or dual-PEX (`PXB`) layouts. NVLink SXM users should disable or omit this module.
- **What it does**:
  - `ce-int8`: 4-rank block-32 INT8 DMA Copy-Engine Reduce-Scatter + All-Gather (2x less PCIe traffic than BF16).
  - `ce-int8-hier`: 2-stage hierarchical AllReduce for dual-PEX (`PXB`) pairs `(0,1)` and `(2,3)` — keeps stage 1/3 inside local switches in BF16 and sends only INT8 half-tensors across the root complex (4x less cross-RC traffic than BF16, 33% less than flat `ce-int8`).
  - Dedicated IPC fastpaths for small FP32 AllReduce (`<= 512` elems) and small dim-1 AllGather (`<= 16 KiB`).
  - Compiled as a fatbin (`sm_80`, `sm_86`, `sm_89`, `compute_89` PTX).

### 3. Host RAM & CPU KV Launcher — [`scripts/run-hdlab.sh`](scripts/run-hdlab.sh)
- **What it solves**: Coordinating Engram RAM footprint, OS page-cache bloat after weight loading, and CPU RAM KV cache sizing.
- **Who it is for**: Any model or GPU deployment using Docker.
- **What it does**:
  - Exposes single-env toggles for Engram mode (`HDLAB_ENGRAM_MODE`), PCIe collective mode (`HDLAB_PCIE_AR_IMPL=off|ce-int8|ce-int8-hier`), and CPU KV cache size (`HDLAB_KV_OFFLOADING_SIZE=0|auto|<GiB>`).
  - Includes `tools/drop-model-pagecache.c` (`posix_fadvise(..., POSIX_FADV_DONTNEED)`) to free checkpoint page cache right after startup.

### 4. Compute Kernels *(bring your own / upstream)*
- This repo does not lock you into a custom quantization format. The reference measurements below use upstream vLLM SM80 Marlin (`MarlinMxfp8LinearKernel` + `MarlinExperts` + SM80 Triton Sparse MLA), and modules 1-3 work alongside other compute backends (EXL3, Blackwell native FP4, or custom SM80 kernels).

### 5. Interactive Priority-Exclusive Lane *(optional branch)* — [`feat/priority-exclusive`](https://github.com/pora1245/hdlab-vllm-sm80/tree/feat/priority-exclusive)
- Kept off `main` intentionally. Temporarily pauses background batch workers (`c=16..32`) when a high-priority interactive request arrives so interactive chat decodes at near `c=1` speed (~210-400+ tok/s) instead of batch speed (~30-50 tok/s).

## Build

The `Dockerfile` supports per-module build arguments:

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

Each extension under `extensions/` also provides a standalone `Makefile` and patch script for integrating into an existing vLLM environment without rebuilding the full image.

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

Non-`ram` Engram modes use `io_uring_setup`, which requires `--security-opt seccomp=unconfined` (added automatically by `scripts/run-hdlab.sh`).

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
