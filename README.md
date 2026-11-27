# HDLAB — Apache-2.0 SM80+ PCIe Multi-GPU Engine for DeepSeek-V4.1-Flash

**HDLAB** is a 100% permissive open-source (**Apache-2.0 / MIT**) set of CUDA/C++/vLLM
extensions that makes **DeepSeek-V4.1-Flash** (`MXFP8` linear + `MXFP4` MoE + `Engram`)
fast and memory-efficient on **PCIe SM80+ multi-GPU** servers (CMP 170HX, A100 PCIe,
RTX 3090/4090/5090, L40S, single/dual PEX switches, or flat root-complex topologies).

## Key Features

1. **Multi-Topology PCIe AllReduce & AllGather (`extensions/pcie_ar/`)**
   - Supports **SM >= 8.0** (compiled as `sm_80 / sm_86 / sm_89 + compute_89` forward-compatible fatbin).
   - **`ce-int8`** (default): Flat 4-rank block-32 INT8 DMA Copy-Engine Reduce-Scatter + All-Gather (`2x` PCIe bandwidth compression, bit-identical across all 4 ranks). Ideal for **Single-PEX** and **Root-Complex (PHB)** topologies.
   - **`ce-int8-hier`** (Dual-PEX / PXB): 2-stage hierarchical INT8 AllReduce:
     - Stage 1: Intra-PEX `(0↔1, 2↔3)` BF16 Reduce-Scatter (zero root-complex traffic).
     - Stage 2: Cross-PEX `(0↔2, 1↔3)` INT8 half-tensor exchange (**4x less cross-RC traffic than BF16**, **33% less than flat `ce-int8`**) + explicit IEEE-754 `__fmul_rn`/`__fadd_rn` deterministic reduction (**0-bit divergence across all 4 GPUs**, **22% lower relative error** than flat `ce-int8`).
     - Stage 3: Intra-PEX `(0↔1, 2↔3)` BF16 All-Gather (zero root-complex traffic).
   - **Small-payload fastpaths**: `pcie_small_f32_ar` + `pcie_small_ag_lastdim` (zero NCCL overhead for small collectives) + FlashInfer PCIe IPC fallback for `< 48` BF16 rows.

2. **5-Mode Selectable Engram Offloading + RAM Host-Node Gather (`extensions/engram_nvme/`)**
   - **Exact-size pinned host allocation** (`cudaHostAllocMapped`) avoiding PyTorch's 2x power-of-2 pinned allocator rounding (`256 GiB -> 190 GiB`).
   - **Streaming shard loader with `MADV_DONTNEED`** (64 MiB chunks) preventing OS page-cache OOM during boot.
   - **5 modes** via `HDLAB_ENGRAM_MODE`:
     - `ram`: All Engram tables in exact pinned RAM + `cuLaunchHostFunc` 8-ahead software-prefetched RAM Host-Node Gather inside `FULL` CUDA Graphs.
     - `hybrid` (default): Layer 1 in RAM + Layer 14 streamed from NVMe (`O_DIRECT + io_uring`, `scale_ram=1`, demand-paged `RowCache`, **saves ~95 GiB host RAM**).
     - `balanced`: Layer 1 ranks 2–3 in RAM + Layer 1 ranks 0–1 & Layer 14 on NVMe+Cache (**saves ~131 GiB host RAM**).
     - `nvme-cache`: Layer 1 & 14 on NVMe + 2 GiB/rank RowCache + **TP4 Head Interleaving** (**saves ~175 GiB host RAM**).
     - `nvme`: Pure NVMe streaming (`cache=0`, **~57 GiB container RAM** — fits on 64 GB host servers!).
   - **TP4 Head Interleaving** (`HDLAB_ENGRAM_INTERLEAVE=auto`): Distributes 2/3/4-gram Zipf hotness evenly across all 4 TP ranks on NVMe layers (`0 ULP` bit-exact unpermute).

3. **Clean Upstream SM80 Compute Stack (Zero Closed / AGPL Kernels)**
   - Upstream vLLM `MarlinMxfp8LinearKernel` (SM80+ W8A16 MXFP8 Linear)
   - Upstream vLLM `MarlinExperts` (SM80+ W4A16 MXFP4 MoE)
   - SM80 Triton Sparse MLA with Split-K Flash-Decoding (`VLLM_DSV41_DECODE_SPLITK=1`), Fused mHC (`DSV41_MHC_FUSED_MAX=256`), and Long-Context workspace tuning (`DSV41_PREFILL_CHUNK_REQS=1`, `DSV41_INDEXER_BUF_MULT=6`).

## Verified Benchmarks (4x CMP 170HX SM80, PCIe Gen3 x4, TP4+EP4, `hybrid` mode)

| Benchmark | Result | Verification |
| :--- | :---: | :--- |
| **GSM8K `c=1`** | **12 / 12** | 100% pass, `Xid = 0` |
| **GSM8K `c=24` (concurrent)** | **24 / 24** | 100% pass, `Xid = 0` |
| **Decode `c=1`** (Prose / Math / Code / Struct) | **211.2 / 235.8 / 310.3 / 402.4 tok/s** | DSpark 5-token spec decode |
| **Decode `c=8` steady** | **557.7 tok/s** | `bench.py steady` (20s window) |
| **Decode `c=16` steady** | **679.4 tok/s** | `bench.py steady` (20s window) |
| **Decode `c=32` steady** | **864.9 tok/s** (peak engine `990.3 tok/s`) | `bench.py steady` (20s window) |
| **Prefill `8K` / `32K`** | **4,280 / 3,942 tok/s** | `http 200`, `Xid = 0` |
| **Container RAM (`hybrid`)** | **113.4 GiB** | **~95 GiB saved** vs full RAM |

### 4-GPU PCIe AllReduce Microbenchmark (Bit-Exactness & CUDA Graph Replay)

| Mode | 48 rows | 96 rows | 192 rows | 256 rows | 4-Rank `bit_diff` | `graph_diff` | Rel. Error |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`ce-int8`** (Single-PEX / PHB) | `96.3 us` | `123.9 us` | `174.2 us` | `205.4 us` | **0** | **0** | `0.00745` |
| **`ce-int8-hier`** (Dual-PEX / PXB) | `114.0 us` | `149.4 us` | `208.0 us` | `254.2 us` | **0** | **0** | **`0.00584`** |

## Quick Start

### 1. Build Image
```bash
docker build --build-arg BASE_IMAGE=<your-upstream-vllm-sm80-base> -t hdlab:public-main .
```

### 2. Run 4-GPU PCIe AllReduce Bit-Exactness Test
```bash
docker run --rm --gpus "device=0,1,2,3" --ipc host \
  -v "$PWD/tests/test_pcie_hier.py:/tmp/test_pcie_hier.py:ro" \
  --entrypoint torchrun hdlab:public-main \
  --nproc_per_node=4 --standalone /tmp/test_pcie_hier.py
```

### 3. Launch Server
```bash
# Single-PEX / Root-Complex (flat ce-int8, Engram hybrid mode)
MODEL_DIR=/path/to/DeepSeek-V4.1-Flash \
GPU_DEVICES=0,1,2,3 \
HDLAB_ENGRAM_MODE=hybrid \
HDLAB_PCIE_AR_IMPL=ce-int8 \
./scripts/run-hdlab.sh

# Dual-PEX (PXB pairs 0-1 & 2-3: 2-stage hierarchical ce-int8-hier)
MODEL_DIR=/path/to/DeepSeek-V4.1-Flash \
GPU_DEVICES=0,1,2,3 \
HDLAB_ENGRAM_MODE=hybrid \
HDLAB_PCIE_AR_IMPL=ce-int8-hier \
./scripts/run-hdlab.sh
```

## License

Licensed under the **Apache License, Version 2.0**. See [LICENSE](LICENSE),
[NOTICE.md](NOTICE.md), and [docs/LICENSE_AND_PROVENANCE.md](docs/LICENSE_AND_PROVENANCE.md).
