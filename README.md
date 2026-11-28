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

Independent Apache-2.0 vLLM extensions and SM80+ CUDA kernels for running DeepSeek-V4.1-Flash on PCIe multi-GPU servers and hosts with limited system RAM.

For a ready-to-run, from-source Docker Compose serving recipe for DeepSeek-V4.1-Flash (including checkpoint setup, RAM/PCIe presets, and single-endpoint priority routing), see [pora1245/hdlab-dsv41f-recipe](https://github.com/pora1245/hdlab-dsv41f-recipe).

## What You Can Do With This Repo

- **Run DeepSeek-V4.1-Flash with 64-128 GB of host RAM instead of 256+ GB**: stream Engram embedding tables from NVMe with optional RAM caching (`hybrid` cuts container RAM from ~205 GiB to ~114 GiB; `nvme` runs in ~57 GiB).
- **Accelerate 4-GPU TP4 inference on non-NVLink PCIe servers**: replace BF16 NCCL AllReduce across both decode and prefill (`48..3072` rows) with block-32 INT8 DMA collectives (`ce-int8` for flat/single-PEX hosts, `ce-int8-hier` for dual-PEX PXB hosts, or `auto` topology detection via `nvidia-smi topo -m`) with 0-bit cross-rank divergence.
- **Unlock DSpark adaptive verification and high-M cuBLAS prefill on SM80**: enable `enable_adaptive_verification=true` on Ampere (`c=16` +39.7%, `c=32` +26.9% to ~1,100 tok/s) and accelerate MXFP8 prefill (`M >= 512`) via zero-LUT Marlin unrepack+dequant into cuBLAS BF16 TensorCores (`1.37x-1.46x` faster per linear projection, zero extra weight VRAM).
- **Use only the pieces you need**: each extension has its own `Makefile` and idempotent patch script and can be enabled or omitted independently at build or launch time.
- **Keep interactive chat fast during heavy batch loads** *(separate branch)*: see [`feat/priority-exclusive`](https://github.com/pora1245/hdlab-vllm-sm80/tree/feat/priority-exclusive).

## Modules

### 1. Engram NVMe Offloading — [`extensions/engram_nvme/`](extensions/engram_nvme/README.md)
- **What it solves**: DeepSeek-V4.1 Engram tables normally require ~190 GiB of host RAM (~256 GiB under PyTorch's power-of-2 pinned allocator), causing OOM on 64-256 GB servers.
- **Who it is for**: Any GPU architecture (Ampere, Ada, Hopper, Blackwell) and any weight format.
- **What it does**:
  - Replaces PyTorch pinned allocation with exact-size `cudaHostAllocMapped` and `MADV_DONTNEED` streaming weight loads.
  - Adds 5 selectable modes (`ram`, `hybrid`, `balanced`, `nvme-cache`, `nvme`) backed by `O_DIRECT` + `io_uring`, an optional demand-paged row cache, CUDA Graph host nodes (`cuLaunchHostFunc`), and dynamic staging sized to `max_num_batched_tokens` (single-gather 3072-token prefill chunks).
  - Balances 2/3/4-gram cache miss rates across TP4 ranks via head interleaving (`HDLAB_ENGRAM_INTERLEAVE=auto`).

### 2. PCIe Multi-GPU Collectives — [`extensions/pcie_ar/`](extensions/pcie_ar/README.md)
- **What it solves**: On 4-GPU servers without NVLink, TP4 BF16 AllReduce saturates PCIe bandwidth during mid/high-batch decode (`c=8..32`) and long prefill (`M=3072`).
- **Who it is for**: Non-NVLink 4-GPU PCIe servers (`SM >= 8.0`: CMP 170HX, A100 PCIe, RTX 3090/4090/5090, L40S) on root-complex (`NODE`/`PHB`), single-PEX, or dual-PEX (`PXB`) layouts. NVLink SXM users should set `HDLAB_PCIE_AR_IMPL=auto` (resolves to `off`) or build with `ENABLE_PCIE_AR=0`.
- **What it does**:
  - `ce-int8`: 4-rank block-32 INT8 DMA Copy-Engine Reduce-Scatter + All-Gather supporting up to `4096` rows (compact 26.5 MiB prefill INT8 staging buffer; `1.59x` faster than NCCL BF16 at `M=3072` with `bit_diff=0`).
  - `ce-int8-hier`: 2-stage hierarchical AllReduce for dual-PEX (`PXB`) pairs `(0,1)` and `(2,3)` — keeps stage 1/3 inside local switches in BF16 and sends only INT8 half-tensors across the root complex (4x less cross-RC traffic than BF16, 33% less than flat `ce-int8`).
  - Dedicated IPC fastpaths for small FP32 AllReduce (`<= 512` elems) and small dim-1 AllGather (`<= 16 KiB`).
  - Compiled as a fatbin (`sm_80`, `sm_86`, `sm_89`, `compute_89` PTX).

### 3. SM80 Adaptive Verification & Custom Compute Kernels — [`extensions/sm80_kernels/`](extensions/sm80_kernels/README.md)
- **What it solves**: Upstream vLLM disables DSpark adaptive verification on SM80 and routes large-M MXFP8 prefill through decode-tuned Marlin kernels; asymmetric multi-GPU SM counts (e.g., `128/126/110/108` on CMP 170HX) also introduce wave-quantization stragglers.
- **What it does**:
  - `patches/patch_adaptive_verify_sm80.py`: enables SM80 flattened device query lengths in `indexer.py`, computes `req_id_per_token` on GPU via sync-free `torch.searchsorted` in `rocm_aiter_mla_sparse.py`, and enables `AttentionCGSupport.ALWAYS` on Ampere sparse MLA/SWA metadata builders.
  - `extensions/sm80_kernels/mxfp8_sm80.cu` + `patches/patch_sm80_kernels.py`: zero-LUT, branchless FP8 E4M3FN × E8M0 → BF16 unrepack+dequant directly from Marlin-repacked weights (`max_diff=0.000000`, zero extra weight VRAM, ~52 MiB shared scratch) into cuBLAS BF16 TensorCores for `M >= 512` (`1.37x-1.46x` faster per linear layer at `M=3072`).
  - Runtime wave-quantization alignment (`sm >= 16 and sm % 4 != 0` → `sm - sm % 4`, e.g., `110 -> 108`) and asymmetric SM-weighted EPLB (`DefaultEplbPolicy.balanced_packing`, keeping equal expert counts per GPU with zero extra VRAM).
  - Plain-text Apache-2.0 SM80 base patches under `patches/sm80/` (`apply_sm80_patches.sh`) for transparent from-source builds on upstream vLLM.

### 4. Host RAM Launcher & Verification — [`scripts/run-hdlab.sh`](scripts/run-hdlab.sh), [`tests/verify_all.sh`](tests/verify_all.sh)
- Exposes single-env toggles for Engram mode (`HDLAB_ENGRAM_MODE`), PCIe collective mode (`HDLAB_PCIE_AR_IMPL=auto|off|ce-int8|ce-int8-hier`), adaptive verification (`HDLAB_ADAPTIVE_VERIFICATION=true|false`), and CPU KV cache size (`HDLAB_KV_OFFLOADING_SIZE=0|auto|<GiB>`).
- Includes `tools/drop-model-pagecache.c` (`posix_fadvise(..., POSIX_FADV_DONTNEED)`) and one-click `tests/verify_all.sh`.

### 5. Interactive Priority-Exclusive Lane *(optional branch)* — [`feat/priority-exclusive`](https://github.com/pora1245/hdlab-vllm-sm80/tree/feat/priority-exclusive)
- Kept off `main` intentionally. Temporarily pauses background batch workers (`c=16..32`) when a high-priority interactive request arrives (via `"priority": -10` or the single-endpoint `-priority` model suffix proxy `tools/pm_proxy.py`).

## Build

The `Dockerfile` supports per-module build arguments:

```bash
# Full build (Engram offloading + PCIe collectives + SM80 adaptive verify + SM80 kernels)
docker build \
  --build-arg BASE_IMAGE=<upstream-vllm-sm80-image> \
  -t hdlab:v2 .

# NVLink SXM build (omit PCIe collectives)
docker build \
  --build-arg BASE_IMAGE=<upstream-vllm-image> \
  --build-arg ENABLE_PCIE_AR=0 \
  -t hdlab:sxm .

# Stock upstream vLLM base (also apply plain-text SM80 patches under patches/sm80/)
docker build \
  --build-arg BASE_IMAGE=<upstream-vllm-179dd0fa9-image> \
  --build-arg ENABLE_SM80_PATCHES=1 \
  -t hdlab:v2 .
```

Each extension under `extensions/` also provides a standalone `Makefile` and patch script for integrating into an existing vLLM environment without rebuilding the full image.

## Usage

```bash
# Auto-detect PCIe/NVLink topology + hybrid Engram + SM80 adaptive verification
MODEL_DIR=/path/to/DeepSeek-V4.1-Flash-1017 \
GPU_DEVICES=0,1,2,3 \
HDLAB_ENGRAM_MODE=hybrid \
HDLAB_PCIE_AR_IMPL=auto \
./scripts/run-hdlab.sh

# Dual-PEX (PXB pairs 0-1 and 2-3: explicit hierarchical ce-int8-hier)
MODEL_DIR=/path/to/DeepSeek-V4.1-Flash-1017 \
GPU_DEVICES=0,1,2,3 \
HDLAB_ENGRAM_MODE=hybrid \
HDLAB_PCIE_AR_IMPL=ce-int8-hier \
./scripts/run-hdlab.sh

# 64 GB host RAM server (pure NVMe Engram, ~57 GiB container RAM)
MODEL_DIR=/path/to/DeepSeek-V4.1-Flash-1017 \
GPU_DEVICES=0,1,2,3 \
HDLAB_ENGRAM_MODE=nvme \
HDLAB_PCIE_AR_IMPL=auto \
./scripts/run-hdlab.sh

# Verify a running server (health, deterministic math, optional GSM8K, Xid count)
URL=http://127.0.0.1:8000 ./tests/verify_all.sh
```

Non-`ram` Engram modes use `io_uring_setup`, which requires `--security-opt seccomp=unconfined` (added automatically by `scripts/run-hdlab.sh`).

## Measurements

### End-to-end serving

Hardware: 4x NVIDIA CMP 170HX (SM80, 80 GiB, asymmetric `128/126/110/108` SMs, PCIe Gen4 x16, single-NUMA `NODE` topology), NUMA-pinned, TP4+EP4, DeepSeek-V4.1-Flash (`MXFP8` linear + `MXFP4` MoE), DSpark 5-token speculative decoding, `HDLAB_ENGRAM_MODE=hybrid`, `HDLAB_PCIE_AR_IMPL=auto` (`ce-int8`, `rows=48..3072`), 100% Apache-2.0 stack.

| Metric | HDLAB v1 (`adaptive=false`, `ce-int8 <=256`) | **HDLAB v2 (`adaptive=true`, SM80 MXFP8 cuBLAS, `ce-int8 <=3072`)** | Delta |
| :--- | :---: | :---: | :---: |
| GSM8K (`c=1`) | 12 / 12 | **12 / 12** | PASS (`Xid=0`) |
| GSM8K (`c=24`, concurrent) | 24 / 24 | **24 / 24** | PASS (`Xid=0`) |
| Decode `c=8` steady (20 s) | 557.7 tok/s | **684.9 tok/s** | **+22.8%** |
| Decode `c=16` steady (20 s) | 679.4 tok/s | **949.3 tok/s** | **+39.7%** |
| Decode `c=32` steady (20 s) | 864.9 tok/s | **1,097.4 tok/s** *(up to 1,100.6)* | **+26.9%** |
| Prefill 8K | 4,280 tok/s | **5,070 tok/s** (`1.76 s` TTFT) | **+18.5%** |
| Prefill 32K | 3,942 tok/s | **4,621 tok/s** (`7.88 s` TTFT) | **+17.2%** |
| Container RSS (`hybrid`) | 113.4 GiB | **114.0 GiB** | ~95 GiB lower than `ram` |

### 4-GPU PCIe AllReduce microbenchmark

Run on 4x CMP 170HX (80 GiB, PCIe Gen4 x16, single-NUMA `NODE`), hidden size 5120, BF16 input/output:

| Mode | 48 rows | 96 rows | 192 rows | 256 rows | 1536 rows | 3072 rows | Cross-rank `bit_diff` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `NCCL BF16` | 116 µs | — | 226 µs | — | 1,413 µs | 2,790 µs | 0 |
| `ce-int8` | 96.3 µs *(graph)* | 123.9 µs *(graph)* | 174.2 µs *(graph)* | 205.4 µs *(graph)* | **879 µs** (`1.61x`) | **1,756 µs** (`1.59x`) | **0** |
| `ce-int8-hier` | 114.0 µs *(graph)* | 149.4 µs *(graph)* | 208.0 µs *(graph)* | 254.2 µs *(graph)* | — | — | **0** |

`ce-int8` is faster on flat root-complex or single-PEX hosts and covers both decode and prefill (`48..3072` rows) using a compact 26.5 MiB INT8 IPC staging buffer. `ce-int8-hier` keeps stage 1 and stage 3 inside local PEX pairs `(0,1)` and `(2,3)` in BF16 and exchanges only half-tensors in INT8 across `(0,2)` and `(1,3)`, reducing cross-root-complex traffic by 4x relative to BF16 and 33% relative to flat `ce-int8`.

### SM80 MXFP8 prefill microbenchmark (`M=3072`, 1x CMP 170HX)

| Weight shape `[N, K]` | Upstream Marlin MXFP8 | **HDLAB Unrepack+Dequant + cuBLAS** | Speedup | Dequant `max_diff` |
| :--- | :---: | :---: | :---: | :---: |
| `[5120, 5120]` | 999.0 µs | **717.9 µs** (`82.8 µs` dequant) | **1.39x** | 0.000000 |
| `[1280, 5120]` | 258.4 µs | **187.0 µs** (`24.6 µs` dequant) | **1.38x** | 0.000000 |
| `[5120, 2304]` | 502.3 µs | **345.1 µs** (`39.5 µs` dequant) | **1.46x** | 0.000000 |
| `[4608, 5120]` | 883.8 µs | **646.4 µs** (`72.9 µs` dequant) | **1.37x** | 0.000000 |

## License

Apache License 2.0. See [LICENSE](LICENSE), [NOTICE.md](NOTICE.md), and [docs/LICENSE_AND_PROVENANCE.md](docs/LICENSE_AND_PROVENANCE.md).
