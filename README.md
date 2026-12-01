# HDLAB (`feat/priority-exclusive` branch)

> This branch adds an optional **interactive priority-exclusive scheduling lane** on top of [`main`](https://github.com/pora1245/hdlab-vllm-sm80/tree/main).
> If you only need the base Engram NVMe offloading and PCIe collectives without custom priority preemption, use `main`.

## Priority-Exclusive Lane: What It Does

When a single server handles both background batch jobs (`c=16..32`) and interactive chat requests, normal continuous batching slows interactive tokens down to per-request batch speed (~30-50 tok/s).

This branch adds a priority scheduler lane (`patches/pm-exclusive.patch`, `patches/patch_scheduler_pm_offload.py`), a `priority` field for the Anthropic `/v1/messages` route (`patches/anthropic-priority.patch`), and an optional priority-injecting HTTP proxy (`tools/pm_proxy.py`):

- Requests arriving with `priority <= HDLAB_PRIORITY_MAX` (default `-10`) temporarily pause lower-priority batch decoding and run at near `c=1` speed (~210-400+ tok/s).
- Once the interactive turn finishes (or reaches `HDLAB_PRIORITY_MAX_EXCLUSIVE_S`), paused batch requests resume automatically.
- `HDLAB_PRIORITY_KV_RESERVE_TOKENS` must stay `0`. This v8 port does not include the PM KV reserve and refuses any other value at startup. With CPU RAM KV offloading enabled, an evicted priority-request prefix reloads from host RAM in ~14-15 ms (67K context).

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

`GET /v1/models` returns both `deepseek-v4.1-flash` and `deepseek-v4.1-flash-priority`. Requests targeting `-priority` have the suffix stripped and priority `-10` set (JSON `priority` field and `X-Vllm-Priority` header); requests targeting the base name pass through untouched. Set `PM_PROXY_MODE=port` for legacy dedicated-port routing.

See [docs/PM_EXCLUSIVE.md](docs/PM_EXCLUSIVE.md) for patch details, proxy environment variables, and test scripts (`tests/test_pm_proxy.py`, `tests/test_pm_exclusive.py`, `tests/test_pm_kv_pin.py`).

---

## Base HDLAB Components (inherited from `main`)

Independent Apache-2.0 vLLM extensions and SM80+ CUDA kernels for running DeepSeek-V4.1-Flash on PCIe multi-GPU servers and hosts with limited system RAM.

For a Docker Compose serving recipe for DeepSeek-V4.1-Flash (including checkpoint setup, RAM/PCIe presets, and single-endpoint priority routing), see [pora1245/hdlab-dsv41f-recipe](https://github.com/pora1245/hdlab-dsv41f-recipe).

## What You Can Do With This Repo

- **Run DeepSeek-V4.1-Flash with 32–128 GiB of host RAM instead of 256+ GiB**: stream Engram embedding tables from NVMe with optional RAM caching (`hybrid` cuts container RAM from ~204 GiB to ~128–131 GiB including 16 GiB CPU KV cache; pure `nvme` runs in **~20.5 GiB** container RAM post page-cache eviction while still achieving **`1,325.3 tok/s`** at `c=32` and **`8,111.4 tok/s`** on 32K prefill). Cross-chunk L14 NVMe prefetch, non-power-of-2 CLOCK `RowCache` (`1.85x` capacity), lock-free async I/O error checks, and `io_uring` `IORING_OP_READ_FIXED` + `IOSQE_FIXED_FILE` + CQ batching keep cold 32K natural-text prefill at **`7,315.7 tok/s`** in `hybrid`.
- **Accelerate 4-GPU TP4 inference on non-NVLink PCIe servers**: replace BF16 NCCL AllReduce across decode and prefill (`24..3072` rows) with vectorized block-64 INT8 Copy-Engine DMA collectives — 1-round one-shot CE-DMA for small decode batches (`M <= 64`, `46.5–84.2 µs`/AR), 2-round single-shot for `M=65..3072`, fused `q8_begin` + `q8_sync` barriers, fused `q8_unpack + signal(q8_done) + mHC post-collapse + RMSNorm`, and fused MoE `q8_moe_sum_pack` (`HDLAB_MOE_Q8_EPILOGUE_FUSE=1`, `bit_diff=0` across all 4 ranks). Supports `ce-int8`, dual-PEX `ce-int8-hier`, or `auto` topology detection via `nvidia-smi topo -m`.
- **Offload evicted KV caches to host CPU RAM (shared memory)**: `patches/patch_offload_dsv41.py` unlocks vLLM's native `OffloadingConnector` on DeepSeek-V4.1 (`UniformTypeKVCacheSpecs(CircularBufferSpec)` + 4x deduplicated replicated MLA shared memory mmap at `21–25 GB/s`), reloading a 32K VRAM-evicted prompt in **`0.179 s`** (`25.6x` faster vs `4.583 s` cold prefill) and a 66K prompt in **`0.365 s`** (`42.3x` faster).
- **Accelerate SM80 decode and prefill** with 8 Apache-2.0 CUDA kernel modules, TP-local greedy argmax, Causal Edge-4 Compute↔CE-DMA prefill overlap, and DSpark adaptive verification. v8 reaches **`1,627.8 tok/s`** at `c=32` (non-Korean average) and **`16,264.5 tok/s`** on synthetic 32K prefill with exact CED.
- **Use only the pieces you need**: build arguments select modules, and `scripts/run-hdlab.sh` reads module flags from `/opt/hdlab-capabilities.env`.
- **Keep interactive chat fast during heavy batch loads** *(separate branch)*: see [`feat/priority-exclusive`](https://github.com/pora1245/hdlab-vllm-sm80/tree/feat/priority-exclusive).

## Modules

### 1. Engram NVMe Offloading — [`extensions/engram_nvme/`](extensions/engram_nvme/README.md)
- **What it solves**: DeepSeek-V4.1 Engram tables normally require ~190 GiB of host RAM (~256 GiB under PyTorch's power-of-2 pinned allocator), causing OOM on 64–256 GiB servers.
- **Who it is for**: Any GPU architecture (Ampere, Ada, Hopper, Blackwell) and any weight format.
- **What it does**:
  - Replaces PyTorch pinned allocation with exact-size `cudaHostAllocMapped` and `MADV_DONTNEED` streaming weight loads.
  - Adds 5 selectable modes (`ram`, `hybrid`, `balanced`, `nvme-cache`, `nvme`) backed by `O_DIRECT` + Linux `io_uring` (`IORING_OP_READ_FIXED` registered buffers, `IOSQE_FIXED_FILE` registered fds, batched CQ wait), a non-power-of-2 CLOCK `RowCache` (`1.85x` capacity vs power-of-2 truncation), demand-priority 2-level queuing with in-flight span coalescing, cross-chunk L14 NVMe prefetch (`HDLAB_ENGRAM_CROSS_CHUNK_PREFETCH=1`), lock-free async error checks (`es_last_rc_v2`), CUDA Graph host nodes (`cuLaunchHostFunc`), and dynamic staging sized to `max_num_batched_tokens`.
  - Balances 2/3/4-gram cache miss rates across TP4 ranks via head interleaving (`HDLAB_ENGRAM_INTERLEAVE=auto`).

### 2. PCIe Multi-GPU Collectives — [`extensions/pcie_ar/`](extensions/pcie_ar/README.md)
- **What it solves**: On 4-GPU servers without NVLink, TP4 BF16 AllReduce saturates PCIe bandwidth during mid/high-batch decode (`c=4..32`) and long prefill (`M=3072`).
- **Who it is for**: Non-NVLink 4-GPU PCIe servers (`SM >= 8.0`: CMP 170HX, A100 PCIe, RTX 3090/4090/5090, L40S) on root-complex (`NODE`/`PHB`), single-PEX, or dual-PEX (`PXB`) layouts. NVLink SXM users should set `HDLAB_PCIE_AR_IMPL=auto` (resolves to `off`) or build with `ENABLE_PCIE_AR=0`.
- **What it does**:
  - `ce-int8`: 4-rank vectorized sub-warp (`uint2`/`uint32`) block-64 INT8 DMA Copy-Engine collectives with 1-round one-shot CE-DMA for `M <= 64` (`46.5–84.2 µs`/AR in 81-AR CUDA Graph), 2-round single-shot `3072`-row prefill inside a union workspace (`50.2 MiB`/GPU), fused `q8_begin` + `q8_sync_scatter`/`q8_sync_gather` + `q8_unpack_and_signal`, fused `q8_unpack + signal(q8_done) + mHC post-collapse + RMSNorm` (`HDLAB_Q8_MHC_FUSE=1`), fused MoE weighted sum + shared expert add + INT8 pack (`HDLAB_MOE_Q8_EPILOGUE_FUSE=1`), and contention-free Latin-square peer scheduling (`1.90x` faster than tuned NCCL at `M=3072`; `136.2 µs`/AR at `M=192`, `105.5 µs`/AR at `M=96`, `72.3 µs`/AR at `M=48`; `bit_diff=0`).
  - `ce-int8-hier`: 2-stage hierarchical AllReduce for dual-PEX (`PXB`) pairs `(0,1)` and `(2,3)` — keeps stage 1/3 inside local switches in BF16 and sends only INT8 half-tensors across the root complex (4x less cross-RC traffic than BF16, 33% less than flat `ce-int8`).
  - Dedicated IPC fastpaths for small FP32 AllReduce (`<= 512` elems) and small dim-1 AllGather (`<= 16 KiB`, powering TP-local greedy argmax).
  - Compiled as a fatbin (`sm_80`, `sm_86`, `sm_89`, `compute_89` PTX).

### 3. Native CPU RAM KV Cache Offloading — `patches/patch_offload_dsv41.py`
- **What it solves**: Upstream vLLM's `OffloadingConnector` fails on DeepSeek-V4.1 because `CompressorStateCache` wraps `CircularBufferSpec(block_size=8)` inside `UniformTypeKVCacheSpecs`, and multi-group replicated MLA does not automatically enable shared memory deduplication.
- **What it does**:
  - Unwraps `UniformTypeKVCacheSpecs` in `offloading/config.py` and `offloading/scheduler.py`, marks `CircularBufferSpec` groups `skip_offload=True` while preserving `group_sizes`/`block_indices` alignment, enables `replicated_layout=True` for single-node TP4 replicated MLA models (4x CPU KV capacity in a single deduplicated shared memory mmap), retains the EAGLE sparse-retention exact-replay boundary in `SlidingWindowManager.reachable_block_mask`, and enforces aligned post-pop chunk matching in `OffloadingConnectorScheduler` (preventing `pt % 128 in 1..32` prefix-cache misses on hybrid SWA+DSpark).
  - Controlled via `HDLAB_KV_OFFLOADING_SIZE=0|auto|<GiB>` (launcher default `auto`). The measured `16 GiB` setting stored ~18.5M tokens in ~17.2 GiB shared memory and reloaded a 32K VRAM-evicted prompt in **`0.179 s`** vs `4.583 s` cold prefill.

### 4. SM80 Adaptive Verification & Custom Compute Kernels — [`extensions/sm80_kernels/`](extensions/sm80_kernels/README.md)
- **What it solves**: Upstream vLLM disables DSpark adaptive verification on SM80, routes MXFP8/MXFP4/MLA/WoA/Router ops through generic or Triton fallbacks, redundantly gathers `[M, 129280]` logits across PCIe during greedy sampling and DSpark drafting, and hits wave-quantization stragglers on asymmetric SM counts (`128/126/110/108` on CMP 170HX).
- **What it does**:
  - `patches/patch_adaptive_verify_sm80.py`: enables SM80 flattened device query lengths in `indexer.py`, computes `req_id_per_token` on GPU via sync-free `torch.searchsorted` in `rocm_aiter_mla_sparse.py`, and enables `AttentionCGSupport.ALWAYS` on Ampere sparse MLA/SWA metadata builders. With `HDLAB_ADAPTIVE_FASTPATH=1` (default), a draft budget that the CPU fully determines (every scheduled draft, none, or a single verifying request) reuses exact host offsets in one upload and skips the device ranker, and those steps keep the sparse indexer's uniform preparation kernel, including padded CUDA Graph buckets such as `(6, 6)` at `c=1` and `(192, 32)` at `c=32`.
  - `extensions/sm80_kernels/` (`libsm80_kernels.so`, 8 `.cu` modules + `sm80_common.cuh`) + `patches/patch_sm80_kernels.py`:
    - `mxfp4_moe_sm80.cu`: Prefill Adaptive-16 `BM=128` MXFP4 MoE (`1.21x–1.29x` faster than Marlin at `M=1536..3072`) + small-M `chunk=8` persistent decode MXFP4 MoE (`M <= 16`, `4.39 ms` vs `4.53 ms` Marlin on 108-SM GPU, `0 B` spill).
    - `mxfp8_sm80.cu`: Zero-LUT XOR-swizzled Marlin MXFP8 → BF16 unrepack+dequant into cuBLAS (`M >= 768`, BF16 subnormal & E4M3FN/E8M0 NaN-preserving) + single-launch SM80 MXFP8 decode GEMM covering all 6 DeepSeek-V4.1 linear shapes including Engram `6144->25600` with 108/110-SM wave-aligned schedules (`9.74 -> 5.92 ms` across 208 calls on 108-SM GPU at `M=192`, `0 B` spill).
    - `woa_sm80.cu`: SM80 FP8 `wo_a` TensorCore decode kernel (`G=2, R=1024, D=4096`, `0.357 ms` / `944 GB/s` at `M=6`, `1.608 ms` at `M=192`, `0 B` spill).
    - `router_align_sm80.cu`: Fused 4-warp `BK=128` TensorCore Split-K gate GEMM + underflow-safe `sqrt(softplus)` + deterministic Top-6 + local-expert alignment (`M <= 192`, `0 B` spill).
    - `mla_sm80.cu`: 4-warp 3-CTA/SM TensorCore Sparse MLA prefill (`432.7 µs` at `Q=1536, K=512`) + 8-warp split-K TensorCore Sparse MLA decode (`0 B` spill).
    - `mqa_sm80.cu`: 2-pass SMEM-buffered vectorized `float4` 11-bit coarse+fine Radix TopK-512 (`1,546 GB/s` HBM2e) + SM80 TensorCore MQA logits.
    - `mhc_sm80.cu`: Single-pass `uint4` mHC post-collapse + RMSNorm, cuBLAS mix projection (+ per-device BF16 `fn` cache), and register-resident 20-iter Sinkhorn (`4.02x` vs TileLang at `M=3072`).
    - `kv_dequant_sm80.cu`: Pure-integer bit-level OCP FP8-E4M3FN × UE8M0 → BF16 paged KV dequantize-and-gather (`0`-bit diff across `255×256` incl. `e==0`, `0 B` spill).
    - Asymmetric SM wave alignment (`110 -> 108`) and SM-weighted EPLB policy (`HDLAB_SM_EPLB=auto|on|off`).
  - `patches/patch_prefill_tbo.py`: 4-edge 2-microbatch Compute↔CE-DMA prefill overlap + Causal Edge-4 MLA overlap with 10-field `ragged_key` alignment.
  - `patches/patch_v2_greedy_argmax.py`: TP-local greedy argmax for V2 `GPUModelRunner` + DSpark speculator (16B/row `small_ag_lastdim` + TP-sliced `markov_w2`, eliminating `49.6 MB` full-vocab AllGather).
  - `patches/patch_moe_epilogue.py`: Fused MoE weighted sum + shared expert add + INT8 block-64 pack (`q8_moe_sum_pack`, `HDLAB_MOE_Q8_EPILOGUE_FUSE=1`).
  - `patches/patch_prefill_layer20.py`: **Causal Encoder-Decoder (CED) prefill acceleration (`HDLAB_PREFILL_CED_MODE=exact|fast|off`, default `exact`)** with zero cache pollution under GPU prefix caching and CPU RAM KV offloading. Because DeepSeek-V4.1-Flash's `kv_source_layer_ids = [2, 8, 14, 20]`, `engram_layer_ids = [1, 14]`, and upper layers `20..39` share layer 20's KV/indexer-K cache and only maintain local `128`-token sliding-window caches, `exact` runs layers `0..20` (`write_kv_only()` at L20) on prefix tokens `[0 .. split_pos)` and runs all 40 layers on the trailing exact receptive-field tail (`2,560` tokens = `20 × 128`, padded by `+128` to `2,688` when speculative decoding/EAGLE drop is active, aligned to `(n_prompt - 1) // 128 * 128`), lifting v7 32K prefill to **`16,155.7 tok/s`** (`+79%` vs full 40L). The scheduler tracks verified full-SWA block hashes via step-completion ledgers (compatible with async scheduling) and verified external offload hashes so multi-turn local/CPU hits require **0 replay tokens**, while mid-prefix branches roll back via capped lookup (both GPU prefix cache and `OffloadingConnector`) and clamp per-request upper-layer SWA to `>= swa_valid_from`. Opt-in `fast` (`128`-token tail + EAGLE pad, still zero cache pollution) reaches **`16,285.6 tok/s`** on 33.6K and **`16,242.7 tok/s`** on 47K; `off` runs full 40 layers on every token.
  - Plain-text Apache-2.0 SM80 base patches under `patches/sm80/` (`apply_sm80_patches.sh`) for transparent from-source builds on upstream vLLM.

### 5. Host RAM Launcher & Verification — [`scripts/run-hdlab.sh`](scripts/run-hdlab.sh), [`tests/verify_all.sh`](tests/verify_all.sh)
- Exposes single-env toggles for Engram mode (`HDLAB_ENGRAM_MODE`), PCIe collective mode (`HDLAB_PCIE_AR_IMPL=auto|off|ce-int8|ce-int8-hier`), CPU KV cache size (`HDLAB_KV_OFFLOADING_SIZE=0|auto|<GiB>`), adaptive verification (`HDLAB_ADAPTIVE_VERIFICATION=true|false`), CED prefill mode (`HDLAB_PREFILL_CED_MODE=exact|fast|off`, default `exact`), and SM-weighted EPLB (`HDLAB_SM_EPLB=auto|on|off`).
- Automatically reads `hdlab-capabilities.env` from the target image so disabled build modules are cleanly gated at launch time, and passes `--init` to prevent zombie process leaks on shutdown.
- Includes `tools/drop-model-pagecache.c` (`posix_fadvise(..., POSIX_FADV_DONTNEED)`) and one-click `tests/verify_all.sh`.

### 6. Interactive Priority-Exclusive Lane *(optional branch)* — [`feat/priority-exclusive`](https://github.com/pora1245/hdlab-vllm-sm80/tree/feat/priority-exclusive)
- Kept off `main` intentionally. Temporarily pauses background batch workers (`c=16..32`) when a high-priority interactive request arrives (via `"priority": -10` or the single-endpoint `-priority` model suffix proxy `tools/pm_proxy.py`).

## v8 Decode Optimizations

The v8 additions are Apache-2.0 clean-room implementations. The CUDA kernels have 0 B of local-memory spill across `sm_80`, `sm_86`, and `sm_89`.

With SM80 kernels enabled, `scripts/run-hdlab.sh` sets `HDLAB_MLA_DECODE_FUSE_INV_ROPE=1` and `HDLAB_MHC_SMALL_M=1` by default. The runtime patches use `0` for either variable when it is unset. The same launcher block sets `HDLAB_MOE_Q8_EPILOGUE_FUSE=1` by default. That epilogue requires the PCIe module, and its runtime fallback is `0`.

- **Graph-safe mid-M grouped MXFP4 MoE** (`M=48..192`, `HDLAB_SM80_MID_M_MOE=1` by default) uses 4-stage `cp.async`, `ldmatrix.x4`, and fused router BM8/BM16 handoff with 0 B of extra capture VRAM. A warp-uniform `__all_sync` scale vote fixes latent divergence in `small_m::dot`. The path preserves `MarlinExperts.moe_sum` and `HDLAB_MOE_Q8_EPILOGUE_FUSE=1`.
- **Native SM80 paged decode MQA logits** (`HDLAB_PAGED_MQA_CUDA=1` by default) run up to `2.87x` faster than Triton on `B=96` flattened adaptive verification shapes.
- **Large-M `wo_a` inter-CTA Split-K** (`M >= 48`) uses swapped-MMA shared memory and fixed-order FP32 reduction with one reusable `8 MiB` workspace per device.
- **Piecewise-graph-safe decode inverse RoPE fusion** folds inverse GPT-J RoPE into the sparse MLA BF16 store for decode-only batches under `CompilationMode.NONE` and CUDA graph runtime mode `FULL` or `NONE`. Piecewise CUDA graphs retain the separate rotation.
- **Split-token small-M mHC chain** uses `hdlab_mhc_small_m_split_norm` for eligible post-mapped boundaries at `T ∈ {1, 4, 6, 8}`, followed by deferred Sinkhorn. The split-norm kernel has 0 B of local-memory spill across `sm_80`, `sm_86`, and `sm_89`.
- **Fused mHC Split-K mix with register-resident Sinkhorn-24** (`HDLAB_MHC_MIX_SK_FUSED=1` by default) saves 84 launches per step. The **top-K-only small-M router** (`HDLAB_ROUTER_TOPK_ONLY=1` by default) saves 40 launches per step.
- **Adaptive verification at `M=6`** uses a dedicated CUDA Graph capture bucket. `scripts/run-hdlab.sh` includes `6` in `cudagraph_capture_sizes` under `--compilation-config`, reducing decode latency by `1.71 ms/step` at `c=1`, `K=5` compared with padding to `M=8`.
- **Bounded DeepSeek-V4.1 EPLB** is opt-in via `--enable-eplb` (`HDLAB_SM_EPLB=on` in the launcher). It uses at most `8 MiB` of pinned host memory for cycle swaps, zero GPU staging, and a per-step move budget. Router outputs stay logical, so the fused SM80 router remains active: each layer's persistent `expert_map` holds the placement and is updated in place after every swap, and a graph-safe Triton kernel records the loads (`HDLAB_EPLB_KEEP_FUSED_ROUTER=0` restores the physical-id router path). `mxfp8_sm80.cu` also caches SM counts atomically per device. [`patch_eplb_dsv41.py`](patches/patch_eplb_dsv41.py)

## Build

Use a compatible, prepatched vLLM base with Python 3.12, the
`vllm/models/deepseek_v4_1/` layout, the Ampere modules
`ampere/{ampere_sparse,dsv41_wo_a}.py`, and the source anchors used by the
installers. The stock `deepseek_v41` layout is incompatible.

```bash
docker build \
  --build-arg BASE_IMAGE='<compatible-sm80-vllm-base-image>' \
  --build-arg ENABLE_SM80_PATCHES=1 \
  --build-arg HDLAB_GIT_SHA="$(git rev-parse HEAD)" \
  -t hdlab:v8 .
```

`ENABLE_SM80_PATCHES=1` applies the SM80 attention, router/WoA, mHC and
DSpark updates used in the v8 build setup. The Dockerfile default is `0` and
relies on the base for those patches. For NVLink SXM, use the same compatible
base with `ENABLE_PCIE_AR=0`. Engram uses direct Linux `io_uring` syscalls
and builds with the Linux UAPI headers.

The image records the supplied `HDLAB_GIT_SHA` in
`/opt/hdlab-capabilities.env` and the OCI revision label (default `unknown`).
Use a clean checkout for a traceable revision. `HDLAB_ENABLE_EPLB_PATCH=auto`
warns on EPLB installer failure. Use `1` to require installation when SM80
kernels are enabled. Use `0` to skip it. Require successful installation
when building for `HDLAB_SM_EPLB=on`. `CLEAN_BASE=1` removes selected
artifacts from the final filesystem. The image still inherits its base layers
and their distribution obligations.

Keep the Dockerfile patch order when applying modules directly. The SM80
kernel hooks precede paged MQA and optional PCIe TBO, then decode inverse RoPE,
Layer-20 prefill, and V2 greedy argmax. The PCIe MoE epilogue runs after that
sequence and is built whenever PCIe collectives are enabled.

The build ends with `tools/import_smoke.py`, which imports the serving stack and checks module groups selected by the build options. It needs no GPU. A base image that lacks a name a patch relies on fails the build instead of the first request.

## Usage

Set and export `MODEL_DIR` to the checkpoint directory before running the launcher.

```bash
# Auto-detect PCIe/NVLink topology + hybrid Engram + 16 GiB CPU KV offload + SM80 adaptive verification
GPU_DEVICES=0,1,2,3 \
HDLAB_ENGRAM_MODE=hybrid \
HDLAB_PCIE_AR_IMPL=auto \
HDLAB_KV_OFFLOADING_SIZE=16 \
./scripts/run-hdlab.sh

# Auto-size CPU KV cache from available host RAM (or set 0 to disable)
GPU_DEVICES=0,1,2,3 \
HDLAB_ENGRAM_MODE=hybrid \
HDLAB_KV_OFFLOADING_SIZE=auto \
./scripts/run-hdlab.sh

# Dual-PEX (PXB pairs 0-1 and 2-3: explicit hierarchical ce-int8-hier)
GPU_DEVICES=0,1,2,3 \
HDLAB_ENGRAM_MODE=hybrid \
HDLAB_PCIE_AR_IMPL=ce-int8-hier \
./scripts/run-hdlab.sh

# 64 GiB host RAM server (pure NVMe Engram, disable CPU KV offload, ~20.5 GiB container RAM)
GPU_DEVICES=0,1,2,3 \
HDLAB_ENGRAM_MODE=nvme \
HDLAB_KV_OFFLOADING_SIZE=0 \
HDLAB_PCIE_AR_IMPL=auto \
./scripts/run-hdlab.sh

# Verify a running server (health, deterministic math, optional GSM8K, Xid count)
./tests/verify_all.sh
```

Non-`ram` Engram modes use Linux `io_uring_setup`, which requires `--security-opt seccomp=unconfined` (added automatically by `scripts/run-hdlab.sh`).

## Using from Another Project

### Build the image and prepare the checkpoint

Run the build from the HDLAB repository root. Use the compatible base described in [Build](#build).

```bash
docker build --build-arg BASE_IMAGE='<sm80-vllm-base-image>' \
  --build-arg ENABLE_SM80_PATCHES=1 --build-arg CLEAN_BASE=1 \
  --build-arg HDLAB_GIT_SHA="$(git rev-parse HEAD)" -t hdlab:v8 .
```

Use `hdlab:v8` for `main`, `hdlab:v8-pm` for `feat/priority-exclusive`, or `hdlab-dsv41f:v8` for the Compose recipe. For NVLink SXM, build with `--build-arg ENABLE_PCIE_AR=0` and tag the image `hdlab:sxm`.

Download `deepseek-ai/DeepSeek-V4.1-Flash-1017` (~476 GiB, 48 shards).

```bash
hf download deepseek-ai/DeepSeek-V4.1-Flash-1017 --local-dir /path/to/DeepSeek-V4.1-Flash-1017
```

Set `MODEL_DIR` to the resolved checkpoint directory containing the model index and all shards. For a direct Docker launch, bind-mount it read-only with `-v /path/to/DeepSeek-V4.1-Flash-1017:/models/model:ro`. Avoid mounting a wrapper directory containing relative symlinks to an external shard depot. Those links break inside the container's mount namespace because their targets fall outside the bind mount.

### Launch with `scripts/run-hdlab.sh`

This TP4 setup requires four SM80+ GPUs with 80 GiB VRAM each. Choose CPU and memory-node affinities using `nvidia-smi topo -m`. The example assumes CPUs `0-23` are local to the selected GPUs on NUMA node `0` and that the host can spare `160g` of RAM for the container.

```bash
MODEL_DIR=/path/to/DeepSeek-V4.1-Flash-1017 GPU_DEVICES=0,1,2,3 \
  CPUSET_CPUS=0-23 CPUSET_MEMS=0 MEM_LIMIT=160g IMAGE=hdlab:v8 \
  ./scripts/run-hdlab.sh
```

#### Core Environment Variables

| Variable | Launcher default | Purpose |
| :--- | :--- | :--- |
| `HDLAB_ENGRAM_MODE` | `hybrid` | Engram RAM/NVMe mode |
| `HDLAB_PCIE_AR_IMPL` | `auto` | Select collectives by GPU topology |
| `HDLAB_KV_OFFLOADING_SIZE` | `auto` | Size CPU KV offload from host RAM |
| `HDLAB_PREFILL_CED_MODE` | `exact` | Exact CED prefill |
| `HDLAB_ADAPTIVE_VERIFICATION` | `true` | Adaptive DSpark verification |
| `HDLAB_ADAPTIVE_FASTPATH` | `1` | Exact host offsets and uniform indexer preparation for CPU-determined adaptive budgets (`0` restores the previous runtime path) |
| `SPEC_TOKENS` | `5` | DSpark draft length |
| `HDLAB_SM80_MID_M_MOE` | `1` | Enable grouped mid-M MXFP4 MoE |
| `HDLAB_SM80_MID_M_MIN` / `HDLAB_SM80_MID_M_MAX` | `48` / `192` | Mid-M MoE row bounds |
| `HDLAB_SM80_MID_M_BM32` | `0` | 32-row dense tiles for hot experts in mid-M MoE |
| `HDLAB_PAGED_MQA_CUDA` | `1` | Native paged MQA logits |
| `HDLAB_MLA_DECODE_FUSE_INV_ROPE` | `1` | Fused decode inverse RoPE. Takes effect only on decode-only steps run eagerly or in FULL CUDA graphs under `CompilationMode.NONE`; PIECEWISE graphs keep the separate rotation, so the flag gives no speedup there |
| `HDLAB_MHC_MIX_SK_FUSED` | `1` | Fused split-K mHC mix and Sinkhorn |
| `HDLAB_MHC_SMALL_M` | `1` | Small-M mHC kernels |
| `HDLAB_ROUTER_TOPK_ONLY` | `1` | Top-K-only small-M router |
| `HDLAB_MXFP8_ASYM_WAVE` | `0` | Asymmetric SM wave tuning |
| `HDLAB_MXFP8_SMALL_SM_M128` | `1` | Enable the `M=97..128` bucket and DSpark `5120×15360` schedule on 108/110-SM ranks |
| `HDLAB_MXFP8_SMALL_SM_TUNE` | `1` | Six additional plans for 108/110 SMs at `M ≤ 16` and `M=145..192` (needs `HDLAB_MXFP8_SMALL_SM_M128=1`) |
| `HDLAB_SM_EPLB` | `auto` | Apply SM weights without forcing EPLB on |
| `HDLAB_EPLB_KEEP_FUSED_ROUTER` | `1` | Keep the fused router under bounded EPLB (placement folded into `expert_map`) |
| `MAX_NUM_BATCHED_TOKENS` | `3072` | Batched token limit |
| `VLLM_SPARSE_INDEXER_MAX_LOGITS_MB` | `128` | Sparse indexer logits cap |
| `KV_CACHE_MEMORY` | `1200000000` | GPU KV cache bytes per device |

**Required on 80 GiB cards.** Keep `MAX_NUM_BATCHED_TOKENS=3072`, `VLLM_SPARSE_INDEXER_MAX_LOGITS_MB=128`, and `KV_CACHE_MEMORY=1200000000`. The `4096`-token / `192 MB` configuration triggers CUDA OOM on these cards.

### Advanced runtime controls

Defaults below apply when the corresponding module is present. The launcher
uses the code fallback unless it supplies a value in the last column.
`HDLAB_EXTRA_ENV` forwards additional variables by name (comma- or
space-separated, empty by default). `VLLM_LOGGING_LEVEL` is forwarded when set.

| Variables | Code fallback | Purpose | Launcher override |
| :--- | :--- | :--- | :--- |
| `HDLAB_MOE_Q8_EPILOGUE_FUSE`, `HDLAB_PCIE_CE_FANOUT` | `0`, `0` | Fused MoE INT8 epilogue and parallel copy streams. Require PCIe collectives. | `1`, `0` with SM80 kernels |
| `HDLAB_MOE_Q8_EPILOGUE_SUM` | `f32` | Select FP32 or BF16 summation in the fused epilogue | |
| `HDLAB_PCIE_Q8_BEGIN_FUSE`, `HDLAB_PCIE_Q8_PINGPONG` | `1` each | Fuse generation signaling and use two-bank INT8 workspaces | |
| `VLLM_PCIE_AR_DIR`, `VLLM_PCIE_AR_LIBRARY` | `/opt/pcie-ar`, `libpcie_ar.so` beside `pcie_ar.py` | Python wrapper and native library locations | |
| `VLLM_PCIE_AR_CE_MIN_ROWS`, `VLLM_PCIE_AR_CE_MAX_ROWS` | `48`, `3072` for `ce-int8`/`ce-fp8` or `256` otherwise | CE dispatch row bounds | `24` via `HDLAB_PCIE_AR_MIN_ROWS`, mode-dependent maximum via `HDLAB_PCIE_AR_MAX_ROWS` |
| `HDLAB_PREFILL_TBO_MIN_M`, `HDLAB_TBO_COMM_PRIO` | `1024`, `-1` | Minimum TBO rows and CUDA communication stream priority | |
| `HDLAB_PREFILL_LAYER20_PRUNE` | `0` | Legacy fast-CED selection when `HDLAB_PREFILL_CED_MODE` is unset | Launcher sets `HDLAB_PREFILL_CED_MODE=exact` |
| `DSV41_ENGRAM_STORAGE`, `DSV41_ENGRAM_ASYNC`, `HDLAB_ENGRAM_PACKED_AG` | `host`, `1`, `1` | Legacy storage selector (`ssd` forces NVMe), async host gather and packed AllGather | |
| `DSV41_ENGRAM_DIR`, `DSV41_MODEL_DIR` | Unset | Engram table location overrides, tried in order before the model path | |
| `VLLM_DSV41_ENGRAM_NVME_LAYERS`, `VLLM_DSV41_ENGRAM_NVME_LIB` | Mode-selected layers, `/opt/engram-nvme/libengram_nvme.so` | Override NVMe layers and native library | |
| `VLLM_DSV41_ENGRAM_NVME_CACHE_MB`, `VLLM_DSV41_ENGRAM_NVME_QD`, `VLLM_DSV41_ENGRAM_NVME_SCALE_RAM` | Mode-selected cache, `256`, `1` | Row-cache budget, queue depth and in-RAM scales | `HDLAB_ENGRAM_CACHE_MB`, `HDLAB_ENGRAM_QD`, `HDLAB_ENGRAM_SCALE_RAM` (same defaults) |
| `VLLM_DSV41_ENGRAM_NVME_ALIGN`, `VLLM_DSV41_ENGRAM_RAM_HOST_MAX_TOKENS` | `4096`, max of `512` and the batched token limit | Direct I/O alignment and RAM host-gather token limit | |
| `HDLAB_ENGRAM_FIXED_BUF`, `HDLAB_ENGRAM_FIXED_FILE`, `HDLAB_ENGRAM_CQ_BATCH` | `1`, `1`, depth-based | Registered buffers, registered files and completion batch size | |
| `HDLAB_EPLB_MAX_LAYERS_PER_STEP`, `HDLAB_EPLB_MAX_SWAPS_PER_LAYER`, `HDLAB_EPLB_MIN_IMBALANCE_GAIN` | `4`, `2`, `0.05` | Bounded EPLB move budget and minimum gain | Same values with SM80 kernels |
| `HDLAB_SM80_KERNELS_LIB` | `/opt/sm80-kernels/libsm80_kernels.so` | Override the SM80 native library path | |
| `HDLAB_MLA_CUDA`, `HDLAB_MLA_FUSE_INV_ROPE`, `HDLAB_MLA_DECODE_CUDA` | `1` each | Native sparse MLA prefill, fused prefill rotation and native decode | |
| `HDLAB_MLA_DECODE_EXACT_P`, `HDLAB_MLA_DECODE_INV_ROPE_EXACT` | `1` each | Exact probability and decode rotation modes | Inverse RoPE exactness `1` with SM80 kernels |
| `HDLAB_MQA_LOGITS_CUDA`, `HDLAB_MQA_TC_CUDA`, `HDLAB_RADIX_TOPK` | `0`, `1`, `1` | Native MQA logits, TensorCore logits and Radix TopK | |
| `HDLAB_PAGED_MQA_MIN_WIDTH`, `HDLAB_INDEXER_LOGITS_CAP_MB` | `1024`, inherit `VLLM_SPARSE_INDEXER_MAX_LOGITS_MB` | Paged MQA width threshold and dynamic row-chunk budget | Width `1024` with SM80 kernels |
| `HDLAB_MHC_CUDA`, `HDLAB_MHC_CUDA_MIN_M`, `HDLAB_MHC_SMALL_M_MAX`, `DSV41_MHC_FUSED_MAX` | `1`, `80` (normally), `16`, `8192` with Module 5 (`128` for the SM80 patch alone) | mHC CUDA dispatch and batch limits | Fused maximum `8192` with SM80 kernels |
| `HDLAB_MXFP4_MOE`, `HDLAB_MXFP4_MOE_MIN_M`, `HDLAB_MARLIN_BM32_PREFILL` | `1`, `256`, `1` | Native MXFP4 large-M path, row threshold and Marlin prefill tiling | |
| `HDLAB_MXFP4_MOE_SMALL_M`, `HDLAB_MXFP4_MOE_SMALL_M_MAX` | `1`, `8` | Native MXFP4 small-M decode and maximum rows | |
| `HDLAB_MXFP8_CUBLASLT`, `HDLAB_MXFP8_CUBLAS_MIN_M`, `HDLAB_MXFP8_DECODE_CUDA`, `HDLAB_MXFP8_DECODE_MAX_M` | `1`, `768`, `1`, `192` | cuBLASLt prefill and CUDA decode gates and row bounds | |
| `HDLAB_ROUTER_ALIGN_CUDA`, `HDLAB_ROUTER_ALIGN_MAX_M`, `HDLAB_ROUTER_SMALL_M_MAX`, `DSV41_ROUTER_MM_MAX_M` | `1`, `192`, `8`, `192` (SM80 patch) | CUDA router alignment, small-M TopK and Triton router GEMM bounds | Small-M maximum `8` with SM80 kernels |
| `HDLAB_KV_DEQUANT_CUDA`, `HDLAB_WOA_CUDA`, `HDLAB_WOA_SPLITK` | `1`, `1`, auto | CUDA KV dequant and WoA dispatch and split count | Unset split count passed as empty with SM80 kernels |
| `DSV41_WO_A_FP8`, `DSV41_WO_A_FP8_MAX_M`, `DSV41_WO_A_FREE` | `1`, `192` (SM80 patch), `1` | FP8 WoA dispatch, row limit and release of the BF16 copy | |
| `DSV41_DSPARK_SHARD`, `DSV41_SHARE_T2R`, `DSV41_GREEDY_ARGMAX` | `1` each | Legacy hybrid draft sharding, request-map reuse and V1 greedy argmax | |
| `DSV41_DEBUG_DSPARK`, `DSV41_DEBUG_DUMP`, `DSV41_DEBUG_DUMP_LAYERS` | Off, empty path, `0,1,2` | Hybrid draft diagnostics and Ampere attention dump selection | |

The key-stationary MQA launch bound `HDLAB_MQA_KS_MIN_CTAS` is a compile-time
constant. It uses four CTAs per SM on SM80 and three on SM86/SM89.

### Launch with Docker Compose

In `hdlab-dsv41f-recipe` (linked at the top of this README), copy the environment template.

```bash
cp .env.example .env
```

Set these values in `.env`. The recipe entrypoint sets the sparse indexer cap to `128` by default.

```dotenv
MODEL_DIR=/path/to/DeepSeek-V4.1-Flash-1017
IMAGE=hdlab-dsv41f:v8
GPU_DEVICES=0,1,2,3
HDLAB_ENGRAM_MODE=hybrid
HDLAB_PCIE_AR_IMPL=auto
MAX_NUM_BATCHED_TOKENS=3072
KV_CACHE_MEMORY=1200000000
HDLAB_PRIORITY_EXCLUSIVE=1
HDLAB_PRIORITY_PROXY=1
```

```bash
docker compose build && docker compose up -d
```

### Call the OpenAI-compatible API

```bash
curl --fail-with-body http://127.0.0.1:8000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"deepseek-v4.1-flash","messages":[{"role":"user","content":"What is 6 times 7?"}],"max_tokens":128}'
```

```python
import json
from urllib.request import Request, urlopen

payload = {
    "model": "deepseek-v4.1-flash",
    "messages": [{"role": "user", "content": "What is 6 times 7?"}],
    "max_tokens": 128,
}
request = Request(
    "http://127.0.0.1:8000/v1/chat/completions",
    data=json.dumps(payload).encode("utf-8"),
    headers={"Content-Type": "application/json"},
)
with urlopen(request, timeout=60) as response:
    print(json.load(response)["choices"][0]["message"]["content"])
```

### Route interactive requests through the priority lane

With `HDLAB_PRIORITY_EXCLUSIVE=1` and `HDLAB_PRIORITY_PROXY=1` in the Compose recipe, send `"model": "deepseek-v4.1-flash-priority"` to the same endpoint. The alias works with both OpenAI `/v1/chat/completions` and Anthropic `/v1/messages`. It temporarily pauses lower-priority batch decode while the interactive request runs.

For a standalone `feat/priority-exclusive` build, set `HDLAB_PRIORITY_EXCLUSIVE=1` and `PORT=18000` when launching vLLM, then run `PM_PROXY_PORT=8000 PM_UPSTREAM_PORT=18000 python3 tools/pm_proxy.py` from that branch to expose the same alias.

### Stop the server and troubleshoot

Run `docker stop -t 20 <container> && docker rm -f <container>`, substituting the container name. Before relaunching, wait for `nvidia-smi` to show `0 MiB` used on the dedicated GPUs. Shutdown and pinned Engram host memory release can take about 25–35 seconds.

- **`io_uring` EPERM.** When running Docker directly with non-`ram` Engram, add `--security-opt seccomp=unconfined`. The launcher and Compose recipe already set this option.
- **Missing shards or broken relative symlinks.** Point `MODEL_DIR` at the resolved directory with the actual shard files and model index, then recreate the container.
- **NUMA mismatch.** Check `nvidia-smi topo -m` and align `CPUSET_CPUS` and `CPUSET_MEMS` with the selected GPUs when using the launcher.
- **CUDA OOM on 80 GiB cards.** Restore the three guardrail values above and check that the previous server has released its GPU allocations.

## Measurements

### v8 end-to-end serving

Measured on `hdlab:v8` with four NVIDIA CMP 170HX GPUs (SM80, PCIe Gen4 x16, `NODE` topology), DeepSeek-V4.1-Flash, TP4+EP4, DSpark 5-token adaptive verification, and `HDLAB_PREFILL_CED_MODE=exact`.

| Decode concurrency | Non-Korean avg | Coding | Math/JSON | EN Prose | KR Mixed |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `c=32` | **1,627.8** | 1,757.5 | 1,723.7 | 1,402.2 | 1,467.4 |
| `c=16` | **1,134.0** | 1,241.9 | 1,204.6 | 955.5 | 1,012.2 |
| `c=8` | **739.6** | 809.3 | 793.4 | 616.1 | 650.7 |
| `c=1` | **271.2** | 261.2 | 350.3 | 201.9 | 179.3 |

Decode rates are in tok/s. The non-Korean average covers Coding, Math/JSON, and EN Prose. At `c=32`, v8 gains **136–150 tok/s** over v7 (`1,478–1,492 tok/s`). At `c=1` with 5-token adaptive verification (`K=5`), the lossless `M=6` CUDA Graph capture bucket yields **13.16 ms/step** in steady decode, with **+10.3%** decode throughput and **−1.71 ms/step** relative to padding to `M=8`.

| Exact CED prefill | Throughput |
| :--- | ---: |
| `SYN_8K` | 13,215.4 tok/s |
| `SYN_32K` | 16,264.5 tok/s |
| `NAT_32K` | 14,660.8 tok/s |

GSM8K passed `12/12` at `c=1` and `24/24` at `c=24`. The 32K Needle check passed at `13,054.9 tok/s`, and all `8/8` 32K quality checks passed. Exact CED recorded `0%` cache pollution (`ALL_PASS=True`). CPU KV offload verification returned `exact=True` and `exact_match=True`. The run recorded `Xid=0` and `OOM=0`.

### v8.2 end-to-end & priority-lane validation

Measured on `hdlab-dsv41f:v8` (`4× CMP 170HX`, asymmetric `128/126/110/108` SMs, TP4+EP4) with v8.2 runtime defaults (`HDLAB_ADAPTIVE_FASTPATH=1`, `HDLAB_MXFP8_SMALL_SM_M128=1`, `HDLAB_MXFP8_SMALL_SM_TUNE=1`, `HDLAB_SM80_MID_M_BM32=0`, `HDLAB_PCIE_AR_BUTTERFLY_MAX_ROWS=0`, `HDLAB_SM_EPLB=off`, `HDLAB_PREFILL_CED_MODE=exact`, `HDLAB_PRIORITY_EXCLUSIVE=1`, `HDLAB_PRIORITY_PROXY=1`; `max_num_seqs=32`, leaving `worker_slots=31` for background requests when one slot is reserved for priority preemption):

- **Full hybrid serving suite (`v6_hybrid_bench.py`)**: `GSM8K c=1` **`12/12`**, `GSM8K c=24` **`24/24`**, `32K_NEEDLE` **`13,147.0 tok/s`** (`PASS=True`), `SYN_8K r2` **`13,138.6 tok/s`**, `SYN_32K r2` **`16,107.7 tok/s`**, `NAT_32K` **`12,275.0 tok/s`** cold / **`14,694.9 tok/s`** warm; Decode `NONKR_AVG`: `c=1` **`269.8 tok/s`**, `c=8` **`724.4 tok/s`**, `c=16` **`1,139.0 tok/s`** (`CODING 1,278.6`), `c=32` **`1,407.2 tok/s`** (`worker_slots=31` tail scheduling), `KR_MIXED c=32` **`1,350.5 tok/s`**.
- **Short decode gate (`short_gate_v81.py`, 3 repeats)**: `c=1` **`288.1 tok/s`** mean (**`292.9 tok/s`** median, `stdev=9.3`), `c=32` `NONKR_AVG` **`1,462.8 tok/s`** (`EN_PROSE 1,255.7`, `CODING 1,611.4`, `MATH_JSON 1,521.2`).
- **Prefix-cache & CPU RAM KV offload verification (`16 GiB`, `HDLAB_PREFILL_CED_MODE=exact`)**: After fixing async-scheduling CED completion stamping, external offload SWA hash verification, and EAGLE+SWA sparse-retention replay-boundary alignment (`tests/test_ced_prefix_cache.py`: `67 passed` in-image CPU suite + live GPU gates), short repeats (`608`/`1024` tok) and the `pt % 128` cliff sweep (`pt=256..290`) hit consistently across both OpenAI (`/v1/completions`, `/v1/chat/completions`) and Anthropic (`/v1/messages`, `cache_read_input_tokens=256`). On `38.8K` `DOC_A` (`pt=38,787`, `pt % 128 = 3`): cold **`3.269 s`** (`11,864.8 tok/s`) → GPU hit **`0.296 s`** (`cached=38,656`, **`11.05x`**, `exact=True`) → after `13×34K` (~442K token) eviction flood, CPU RAM offload reload in **`0.300 s`** (`129,117.6 tok/s`, `cached=38,656`, **`10.88x`**, `exact_match=True`, `293.1 MB` H2D in `15.3 ms`) → post-reload GPU hit **`0.243 s`** (`cached=38,656`, **`13.44x`**, `exact=True`). Mid-prefix `20K` branch (`pt=20,067`) passed with `0%` SWA pollution and `GSM8K c=1` passed **`12/12`**.
- **Live priority-exclusive lane (`test_priority_live.py` → `PRIORITY_LANE_LIVE_PASS`)**: Solo OpenAI `-priority` `0.096–0.097 s`, solo Anthropic `/v1/messages` (`priority=-10`) `0.136–0.174 s`; under `c=16` saturation: OpenAI `-priority` `HTTP 200` (`0.120–1.322 s`), Anthropic (`X-Vllm-Priority=-10`) `0.373–0.388 s` at **`249.7–254.8 tok/s`**, `16/16` background requests completed.
- **4-GPU PCIe collectives (`tests/test_pcie_hier.py`)**: **`ALL PASS: 21 cases`** (`ce-int8` `24..256` rows `63.0–185.5 µs` CUDA graph, `3072` rows `1,529.7 µs` eager, `bit_diff=0`, `graph_diff=0`; `butterfly` `1..8` rows `exact=True`, `graph_exact=True`; `ce-int8-hier` `24..256` rows `90.7–245.3 µs` graph). All runs recorded `0` new kernel Xids and `0` OOMs.

### Evaluated but Not Adopted / Default-Off / Deferred

| Experiment | Status | Result |
| :--- | :--- | :--- |
| 1-hop SM P2P push | Not adopted (cross-reviewed) | Concurrent SM stores to three peers fell to `0.68–0.77 GB/s` across all PTX store/fence variants. Fence-free 1-hop sentinel took `19.5 µs` vs `11.9 µs` for the ring. The guarded 2-hop sentinel butterfly (`HDLAB_PCIE_AR_BUTTERFLY_MAX_ROWS`, default `0`, `M=1..8`) is bit-exact across 4 ranks (`test_pcie_hier.py` and `bench_t3_butterfly.py --quick`: `RESULT: PASS`), but measured 4-GPU CUDA-graph latencies (`16×64` `44.31–53.13 µs` full / `39.60–49.53 µs` quick; `8×128` `41.79–54.24 µs`; `4×256` `41.91–53.95 µs`) are **`+263.6% to +341.1%` slower** than FlashInfer `TRUE_RING` (`10.25–12.50 µs`), and `M=6` skewed arrival tails (`41.47–53.90 µs`) also trail the ring (`6.44–11.92 µs`), so it remains default `0`. |
| Sibling memcpy (q8 AR) | Not adopted (cross-reviewed) | `18–23%`, `26%`, and `51%` slower at `M=48`, `192`, and `1024`, respectively. The senders share the PCIe receiver-port link (`3→1` scales `3.0×`). |
| Asymmetric SM wave formula (`HDLAB_MXFP8_ASYM_WAVE`) | Default `0` (`SMALL_SM_M128=1`, `SMALL_SM_TUNE=1` verified) | `+0.104–0.110 ms/step` at `c=32` for the coarse formula. Shape-selective per-`(M,N,K)` plans on 108/110-SM ranks only (`HDLAB_MXFP8_SMALL_SM_M128=1`, `HDLAB_MXFP8_SMALL_SM_TUNE=1`) passed `bench_t2_mxfp8_m128.py` on both 108-SM (`all full RESULT: PASS`: `dispatch[new]` `227/227`, `63` changed plans, `0` mismatches; `parity` `86/86 <= 2e-2`; 40-layer pass deltas `-288.2 µs` at `M=16`, `-785.4` to `-970.3 µs` across `M=104..128`, `-235.4 µs` at `M=160`) and 128-SM (`fallback full RESULT: PASS`, `227/227`, `0` changed plans). Default `1`. |
| Stream-K Mid-M MoE | Not adopted (cross-reviewed) | At `M ≥ 96`, measured SM tail idle was `1.3–6.5%` (`13.6–21.2 µs`), less than the `5.3–26 µs` fixup plus `13–111 µs` persistent-grid loss in the measured cases. Dense-tile `BM32` weight reuse for skewed routing is implemented behind `HDLAB_SM80_MID_M_BM32` (see below). |
| Mid-M `BM32` dense tile (`HDLAB_SM80_MID_M_BM32`) | Default `0` (verified opt-in) | Within each aligned 32-row window, two dense 16-row tiles of the same expert share their packed weights and dequantized fragments (`126` gate / `128` down registers, `0 B` spill, `4` CTAs/SM on `sm_80`). In 108-SM isolated tests (`40` cases), geomean speedup was `1.095×` (min `0.953×`, max `1.493×`), reaching `1.466×–1.493×` on `six_hot` (`M=96`: `0.5127 → 0.3497 ms`; `M=192`: `0.9905 → 0.6633 ms`) with `0/40` bad graph replays on `aligned`/`v2`/`layer` (`6/40` upstream Marlin baseline atomic-add variance). In live 4-GPU A/B serving (`short_gate_v81`, 3 repeats), `=1` passed `GSM8K 12/12` with `275.6 tok/s` `c=1` (`272.9` median) and `1,418.7 tok/s` `c=32`, trailing `=0` (`288.1`/`292.9` `c=1`, **`1,462.8 tok/s`** `c=32`, `-3.0%` on natural routing). Stays default `0`. |
| 2-Microbatch Decode TBO | Not adopted (cross-reviewed) | `+3.13 to +4.84 ms/step` at `M=192` and `+6.75 to +9.08 ms/step` at `M=96`. The weight-bandwidth penalty from splitting compute (`+11.8–14.2 ms`) exceeded the `9.36 ms` of hidden AR. |
| DSpark `K=4` / fixed verification | Not adopted (`K=5` adaptive kept) | `K=4` reduced throughput by `10.4%` at `c=1` and `1.8%` at `c=32`. `adaptive=false` cost `95.9 tok/s` (`6.3%`) at `c=32`. The checkpoint's `dspark_block_size=5` rejects `K=6..8`. |
| Bounded EPLB (`HDLAB_SM_EPLB=on`) | Default `auto` (`off` in recipe; verified in serving) | A 454-pair ceiling swap across 40 layers reduced `sm_peak` from `1.2049` to `1.0001`. With `HDLAB_EPLB_KEEP_FUSED_ROUTER=1` (`logical-id (fused router kept)` across 40 layers, `96` slots, `[128, 110, 108, 126]` SMs, rearranged in `0.26 s`), live 4-GPU A/B serving eliminated the previous `-27.2 tok/s` router penalty: `GSM8K 12/12`, `c=32` `NONKR_AVG` **`1,470.3 tok/s`** (`+7.5 tok/s` / `+0.5%` vs `1,462.8` `off`), `c=1` `276.9 tok/s` mean (`279.8` median vs `288.1` / `292.9`), `0` new Xids. Remains opt-in. |
| V2 adaptive offset / uniform indexer patch | Implemented, default on (`HDLAB_ADAPTIVE_FASTPATH=1`; GPU A/B verified) | Removes remaining offset uploads, device offset arithmetic, ranker, and lost uniform indexer preparation when the CPU knows every admitted draft count. In live 4-GPU A/B serving (`short_gate_v81`, 3 repeats), `=1` reaches **`288.1 tok/s`** `c=1` mean (**`292.9`** median) and **`1,462.8 tok/s`** `c=32` `NONKR_AVG` (`CODING 1,611.4`), beating `=0` (`283.4` / `282.8` `c=1`, `1,420.7 tok/s` `c=32`) by **`+10.1 tok/s` (`+3.6%`)** `c=1` median and **`+42.1 tok/s` (`+3.0%`)** `c=32`. |

### Known Limitations

- **Single-request throughput varies by prompt.** Speculative `accept_len` drives variation at `c=1`. With the `M=6` bucket, steady decode took `13.16 ms/step`. Non-PM v8 throughput was `271.2 tok/s` in the full-suite non-Korean average and `258.4 tok/s` in the 3-repeat diagnostic median; PM-enabled `v8.2` (`HDLAB_ADAPTIVE_FASTPATH=1`) reached `288.1 tok/s` mean (`292.9` median).
- **Several kernel studies were isolated single-GPU microbenchmarks.** These include the MXFP8 `M128`/`TUNE` sweep (`bench_t2_mxfp8_m128.py`) on 108-SM and 128-SM GPUs, `BM32` (`bench_t1_moe_bm32.py`) on a 108-SM GPU, the MXFP4 matched W+S RO floor on a 110-SM GPU, and mHC replay across 84 boundaries on a 110-SM GPU.
- **v8.2 validation complete.** T1–T9 isolated checks, live 4-GPU `test_pcie_hier.py`, priority-lane validation, CED/offload prefix-cache verification (`38.8K` GPU hit & CPU RAM reload), and live A/B serving comparisons completed on `4× CMP 170HX` (`0` new Xids, `0` OOMs).
- **End-to-end results cover one hardware configuration.** Serving measurements used four CMP 170HX GPUs (SM80, 80 GiB each, PCIe Gen4 x16, `NODE` topology). Other SM80+ GPUs, including SM86, SM89, and SM90, have kernel and launcher support (`sm_80`, `sm_86`, `sm_89`, and `compute_89` PTX) and still need end-to-end benchmarks.

### Historical end-to-end serving (v1–v7)

Hardware: 4x NVIDIA CMP 170HX (SM80, 80 GiB, asymmetric `128/126/110/108` SMs, PCIe Gen4 x16, single-NUMA `NODE` topology), NUMA-pinned, TP4+EP4, DeepSeek-V4.1-Flash (`MXFP8` linear + `MXFP4` MoE), DSpark 5-token speculative decoding (`enable_adaptive_verification=true`), `HDLAB_PCIE_AR_IMPL=auto` (`ce-int8`, `rows=24..3072`, 1R-CE + 2-bank FIFO ping-pong + fused `q8_begin`/`q8_sync`/`pcie_q8_unpack_mhc_post_collapse_rmsnorm` + `HDLAB_MOE_Q8_EPILOGUE_FUSE=1`, `HDLAB_PCIE_CE_FANOUT=0`), `HDLAB_PREFILL_TBO=1`, `HDLAB_PREFILL_CAUSAL_EDGE4=1`, `HDLAB_PREFILL_PRUNE_LAYER=0` (100% exact 40-layer prefill), `VLLM_SPARSE_INDEXER_MAX_LOGITS_MB=128`, `HDLAB_V2_GREEDY_ARGMAX=1`, `VLLM_MARLIN_USE_ATOMIC_ADD=1`.

Primary decode throughput is measured via exact `usage.completion_tokens` on **3 uniform non-Korean categories** (English technical prose, Coding/algorithms, and Math/structured JSON); Korean-included mixed multilingual throughput is listed separately below.

| Metric | HDLAB v1 (`hybrid`) | HDLAB v6 (`hybrid`, `16 GiB KV`) | **HDLAB v7 (`hybrid`, `16 GiB KV`)** | **HDLAB v7 (`ram`, `kv=0`)** | **HDLAB v7 (`nvme`, `kv=0`)** | Delta (`v7 hybrid` vs `v1` / `v6`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| GSM8K (`c=1` / `c=24`) & 37K Needle | 12/12 & 24/24 | 12/12 & 24/24 + PASS | **12/12 & 24/24** + 37K Needle PASS (`8,223 tok/s`) | 4/4 sanity PASS | 4/4 sanity PASS | PASS (`Xid=0`, `0` OOM retries) |
| Decode `c=1` *(non-Korean 3-cat avg)* | — | 213.3 tok/s | **229.2–244.6 tok/s** *(Math/JSON `306.6`, Code `282.5`)* | **194.3 tok/s** | **199.7 tok/s** | **+7.5%–14.7% vs v6** |
| Decode `c=8` *(non-Korean 3-cat avg)* | 557.7 tok/s | 656.3 tok/s | **701.3–733.2 tok/s** *(Code `748.6–769.3`, Math/JSON `750.0–788.6`)* | **656.8 tok/s** | — | **+25.7% / +6.9%** |
| Decode `c=16` *(non-Korean 3-cat avg)* | 679.4 tok/s | 935.5 tok/s | **1,068.6–1,088.7 tok/s** *(mean `66.8–68.0/w`; Math/JSON `1,152–1,168`, Code `1,145–1,182`)* | **971.2 tok/s** | — | **+57.3% / +14.2%** |
| Decode `c=32` *(non-Korean 3-cat avg)* | 864.9 tok/s | 1,317.5 tok/s | **1,492.1 tok/s** *(mean `46.6/w`; Code `1,597.4`, Math/JSON `1,561.9`, EN Prose `1,317.1`)* | **1,456.5 tok/s** *(Code `1,501.9`)* | **1,325.3 tok/s** *(Math/JSON `1,437.9`)* | **+72.5% / +13.3%** |
| Decode `c=32` *(Korean-included mixed)* | — | 1,162.1 tok/s | **1,363.4–1,390.4 tok/s** *(mean `42.6–43.5/w`)* | **1,316.4 tok/s** | **1,213.9 tok/s** | **+17.3% vs v6** (separate ref) |
| Prefill 8K *(synthetic, ~8.4K tok, exact 40L)* | 4,280 tok/s | 8,439.3 tok/s | **9,144.0 tok/s** (`0.922 s` TTFT) | **9,160.4 tok/s** (`0.920 s`) | **6,002.9 tok/s** (`1.383 s`) | **+113.6% vs v1 / +8.4% vs v6** |
| Prefill 32K *(synthetic, ~33.6K tok, exact 40L)* | 3,942 tok/s | 8,209.1 tok/s | **9,008.7 tok/s** (`3.733 s` TTFT) | **9,053.8 tok/s** (`3.714 s`) | **8,111.4 tok/s** (`4.074 s`) | **+128.5% vs v1 / +9.7% vs v6** |
| Prefill 32K *(natural prose, ~31–37K tok, exact 40L)* | — | 7,256.4 tok/s | **8,279.3 tok/s** (`3.788 s` warm; cold `8,191.0`) | **8,329.0 tok/s** (`36,873` tok) | — | **+14.1% vs v6** |
| CPU KV offload (`16 GiB`, shared memory) | N/A | `21.1 GB/s` D2H | **`0.179 s` reload** (`17.1x–25.6x`, `exact=True`, `21.5 GB/s` D2H) | Disabled (`0`) | Disabled (`0`) | 4x deduplicated replicated MLA |
| Container RAM / GPU Free VRAM | 113.4 GiB | 132.3 GiB | **128.5–131.2 GiB** *(GPU free `825–997 MiB`)* | **204.2 GiB** *(free `437–549 MiB`)* | **20.5 GiB** *(free `531–643 MiB`)* | `73 GiB` / `184 GiB` lower RAM than `ram` |

Per-category `c=32` non-Korean breakdown (`v7 hybrid`, `320` completion tokens × 32 workers = `10,240` tokens per category):
- `CODING`: **`1,597.4 tok/s`** (`49.92 tok/s/worker`) · `MATH_JSON`: **`1,561.9 tok/s`** (`48.81 tok/s/worker`) · `EN_PROSE`: **`1,317.1 tok/s`** (`41.16 tok/s/worker`) · 3-category mean: **`1,492.1 tok/s`** (`46.63 tok/s/worker`).

#### Causal Encoder-Decoder (CED) prefill acceleration (`HDLAB_PREFILL_CED_MODE=exact|fast|off`, default `exact`)

Measured on `v7 hybrid` with `--enable-prefix-caching` and `16 GiB` CPU RAM KV offloading both **ON** (4x CMP 170HX, TP4+EP4):

| Mode | `SYN_8K` Prefill | `SYN_32K` Prefill | `NAT_32K` Prefill | 32K QA / 43K Needle | Multi-Turn / Mid-Prefix / CPU KV Reload | Notes |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **`exact` *(default)*** | **13,342.4 tok/s** (`0.632 s`) | **16,155.7 tok/s** (`2.082 s`, **1.79x**) | **14,793.2 tok/s** (`2.120 s`, **1.79x**) | **8/8 QA** + **43K Needle PASS** | **ALL PASS** (`0` replay on multi-turn, `0.393 s` CPU reload, `0` pollution) | Exact `2,560`-tok 40L SWA tail (`\|Δlp0\| <= 1.7e-5` vs `off`, `Decode c=32 1,478.0 tok/s`) |
| `fast` *(opt-in max speed)* | **14,500.3 tok/s** *(11.6K)* | **16,285.6 tok/s** *(33.6K)* / **16,242.7** *(47K)* | — | **PASS** | **ALL PASS** (`0.383 s` CPU reload, `0` pollution) | `128`-tok 40L SWA tail, zero unpopulated SWA reads |
| `off` *(opt-in full 40L)* | **9,144.0 tok/s** (`0.922 s`) | **9,008.7 tok/s** (`3.733 s`) | **8,279.3 tok/s** (`3.788 s`) | **8/8 QA** + **37K Needle PASS** | **ALL PASS** (`0.179 s` CPU reload) | Runs all 40 layers on every prefill token |

### 4-GPU PCIe AllReduce microbenchmark

Run on 4x CMP 170HX (80 GiB, PCIe Gen4 x16, single-NUMA `NODE`), hidden size 5120, BF16 input/output (`ce-int8` uses 1-round one-shot CE-DMA for `M <= 64`, fused `q8_begin`/`q8_sync_scatter`/`q8_sync_gather`, fused `q8_unpack + mHC`, fused `q8_moe_sum_pack`, and single-shot `3072`-row prefill):

| Mode | 24 rows | 48 rows | 64 rows | 96 rows | 192 rows | 1536 rows | 3072 rows | Cross-rank `bit_diff` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `NCCL BF16` *(tuned PHB+Simple)* | — | 130 µs | — | — | 226 µs | 1,413 µs | 2,766 µs | 0 |
| `ce-int8` *(81-AR graph / prefill)* | **59.0 µs** *(1R)* | **72.3 µs** *(1R)* | **84.2 µs** *(1R)* | **105.5 µs** *(2R)* | **136.2 µs** *(2R)* | **801.5 µs** (`1.76x`) | **1,458.4 µs** (`1.90x`) | **0** |
| `ce-int8-hier` | — | 114.0 µs | — | 149.4 µs | 208.0 µs | — | — | **0** |

### SM80 custom compute kernel microbenchmarks (1x CMP 170HX, 108/110-SM GPU)

| Kernel | Upstream / Baseline | **HDLAB SM80 CUDA (v7)** | Speedup | Accuracy / Contract |
| :--- | :---: | :---: | :---: | :---: |
| `mxfp4_moe_sm80.cu` (`40L` prefill `M=3072` / `2x1536`) | 81.9 / 113.9 ms *(Marlin)* | **67.6 / 83–88 ms** *(4-warp `BM=32/64` + `BM=128`)* | **1.21x–1.40x** | Full `e8m0`, 0 extra VRAM, 0B spill |
| `mxfp4_moe_sm80.cu` (`40L` decode `M=6` skewed) | 4.53 ms *(Marlin)* | **4.39 ms** *(persistent `chunk=8`)* | **1.03x** | `rel_l2 <= 2.73e-4`, 0B spill |
| `mxfp8_sm80.cu` (`208` calls decode `M=192`, 108-SM) | 9.74 ms *(pre-wave)* | **5.92 ms** *(wave-aligned + Engram)* | **1.65x** | Beats Marlin at all `M`, 0B spill |
| `mxfp8_sm80.cu` (prefill unrepack+`cublasLtMatmul` `M=1536..3072`) | 999 / 502 µs *(Marlin)* | **718 / 345 µs** *(+3-slot LRU + Lt auto-tune)* | **1.39x–1.46x** | Subnormal + NaN preserving (`max_diff=0`) |
| `woa_sm80.cu` (`40L` `G=2, R=1024, D=4096` `M=6`/`48`/`192`) | Triton / old FP8 | **0.357 / 0.695 / 1.608 ms** *(944 GB/s @M=6)* | **1.60x @M=6** | `rel_l2 <= 3.4e-4`, 0B spill |
| `mhc_sm80.cu` (`80x` mHC post+pre+Sinkhorn) | 88.5 ms *(TileLang)* | **22.0 ms** *(+BF16 `fn` cache)* | **4.02x** | CUDA Graph safe |
| `mqa_sm80.cu` (`8x` 2-pass SMEM Radix11 TopK-512) | 26.8 ms *(PyTorch)* / 13.1 ms *(4-pass)* | **4.6–7.3 ms** *(1,546 GB/s + causal early-exit)* | **1.79x vs 4-pass** | Deterministic 32-bit tie-break |
| `kv_dequant_sm80.cu` (0-FP integer 16B/32B, `584` B/tok) | 92.4 / 498.3 µs *(Triton)* | **15.4 / 38.1 µs** *(0-FP integer)* | **6.00x / 13.06x** | `0`-bit diff across `255×256` (incl. `e==0`) |
| `mla_sm80.cu` (prefill `Q=1536, K=512` / decode 8-warp) | 48.2 ms *(38L Triton BK=16)* | **367 µs/layer** *(2-stage `BK=32` + fused inv-RoPE)* / **0.55–1.41 ms** decode | **1.35x** vs v7.0 | `rel_l2 <= 2.06e-3`, 0B spill |

## License

Apache License 2.0 for all HDLAB-authored extensions and patches. See [LICENSE](LICENSE), [NOTICE.md](NOTICE.md), and [docs/LICENSE_AND_PROVENANCE.md](docs/LICENSE_AND_PROVENANCE.md).
