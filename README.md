# HDLAB — Modular PCIe Multi-GPU & Host RAM Tiering Extensions for vLLM

**HDLAB** is a 100% permissive open-source (**Apache-2.0 / MIT**) collection of **independent,
composable ("Lego-block") extensions** built on top of upstream vLLM for running large
sparse/MoE/Engram models (such as DeepSeek-V4.1-Flash) across diverse GPU & host-RAM setups.

Instead of forcing a single hardware-locked fork, every layer is cleanly decoupled so you can
pick **only the pieces your rig needs** — whether you run 4x SM80 PCIe GPUs (CMP 170HX / A100),
RTX 3090/4090/5090 on single/dual PEX switches, 256 GB EXL3 setups, or NVLink SXM (H100/B200)
nodes with limited host RAM.

---

## Modular ("Lego-Block") Architecture

| Module (Independent Layer) | Target Users | Plug-and-Play Choice |
| :--- | :--- | :--- |
| **1. 5-Mode Engram NVMe Offloading** ([`extensions/engram_nvme/`](extensions/engram_nvme/README.md)) | **All GPUs & All Quantizations** (SM80, Ada, Hopper, Blackwell, MXFP4/MXFP8, EXL3) | Pick `ram` / `hybrid` / `balanced` / `nvme-cache` / `nvme` based on host RAM (64 GB–512 GB+) |
| **2. PCIe `ce-int8` / Dual-PEX `ce-int8-hier`** ([`extensions/pcie_ar/`](extensions/pcie_ar/README.md)) | **Non-NVLink PCIe Multi-GPU** (SM >= 8.0, flat PHB, single PEX, dual PEX / PXB) | Enable `ce-int8` or `ce-int8-hier` on PCIe rigs; disable (`off`) on NVLink SXM |
| **3. Host RAM & CPU KV Tiering Profiles** ([`scripts/run-hdlab.sh`](scripts/run-hdlab.sh)) | **All Models & All GPUs** | `HDLAB_KV_OFFLOADING_SIZE=0\|auto\|<GiB>` + `drop-model-pagecache` |
| **4. Compute Kernels** *(Bring-Your-Own Layer)* | **By GPU / VRAM budget** | Upstream Marlin SM80 (`MarlinMxfp8LinearKernel` + `MarlinExperts`), EXL3, or native Blackwell FP4 |

> **Need an interactive low-latency lane alongside heavy batch workloads?**
> Check the optional `feat/priority-exclusive` branch, which adds an opt-in priority-exclusive
> scheduler lane and proxy cleanly separated from `main`.

---

## Example Combinations

```bash
# A. 4x PCIe SM80/Ada/Blackwell (Single-PEX or Root-Complex PHB) + 128-256 GB RAM
MODEL_DIR=/path/to/model HDLAB_ENGRAM_MODE=hybrid HDLAB_PCIE_AR_IMPL=ce-int8 ./scripts/run-hdlab.sh

# B. 4x PCIe Multi-GPU on Dual-PEX (PXB pairs 0-1 & 2-3)
MODEL_DIR=/path/to/model HDLAB_ENGRAM_MODE=hybrid HDLAB_PCIE_AR_IMPL=ce-int8-hier ./scripts/run-hdlab.sh

# C. 64 GB RAM Server (Pure NVMe Engram, ~57 GiB container RAM)
MODEL_DIR=/path/to/model HDLAB_ENGRAM_MODE=nvme HDLAB_PCIE_AR_IMPL=ce-int8 ./scripts/run-hdlab.sh

# D. NVLink SXM (H100 / B200) — Engram NVMe only (disable PCIe AR)
docker build --build-arg BASE_IMAGE=<vllm-base> --build-arg ENABLE_PCIE_AR=0 -t hdlab:sxm .
MODEL_DIR=/path/to/model HDLAB_ENGRAM_MODE=nvme-cache HDLAB_PCIE_AR_IMPL=off ./scripts/run-hdlab.sh
```

Each extension also includes a standalone `Makefile` and `README.md` (`extensions/engram_nvme/`,
`extensions/pcie_ar/`) so you can build and drop a single `.so` into an existing vLLM environment.

---

## Verified Benchmarks (4x CMP 170HX SM80, PCIe Gen3 x4, TP4+EP4, `hybrid` mode)

Measured on pure upstream SM80 vLLM compute kernels (`MarlinMxfp8LinearKernel` + `MarlinExperts`
+ SM80 Triton Sparse MLA Split-K + Fused mHC) with zero closed/AGPL extensions:

| Benchmark | HDLAB (Pure Upstream Marlin SM80) | Notes |
| :--- | :---: | :--- |
| **GSM8K `c=1` / `c=24`** | **12 / 12** & **24 / 24** | 100% pass, `Xid = 0` |
| **Decode `c=1`** (Prose / Math / Code / Struct) | **211.2 / 235.8 / 310.3 / 402.4 tok/s** | DSpark 5-token spec decode |
| **Decode `c=8` steady** | **557.7 tok/s** | `bench.py steady` (20s window) |
| **Decode `c=16` steady** | **679.4 tok/s** | Compute-bound on stock Marlin mid-M |
| **Decode `c=32` steady** | **864.9 tok/s** (peak engine `990.3 tok/s`) | Compute-bound on stock Marlin mid-M |
| **Prefill `8K` / `32K`** | **4,280 / 3,942 tok/s** | `http 200`, `Xid = 0` |
| **Container RAM (`hybrid`)** | **113.4 GiB** | **~95 GiB saved** vs full RAM |

> **Note on Module 4 (Compute Kernels):** Modules 1 (`engram_nvme`) and 2 (`pcie_ar`) are
> orthogonal to compute kernels. When paired with custom SM80 MXFP4/MXFP8 fused kernels and
> adaptive verification, the exact same Modules 1+2 achieve `c=32` up to `1,115–1,135 tok/s`
> and `32K` prefill `8,870–9,239 tok/s`.

### 4-GPU PCIe AllReduce Microbenchmark (`tests/test_pcie_hier.py`)

| Mode | 48 rows | 96 rows | 192 rows | 256 rows | 4-Rank `bit_diff` | `graph_diff` | Rel. Error |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`ce-int8`** (Single-PEX / PHB) | `96.3 us` | `123.9 us` | `174.2 us` | `205.4 us` | **0** | **0** | `0.00745` |
| **`ce-int8-hier`** (Dual-PEX / PXB) | `114.0 us` | `149.4 us` | `208.0 us` | `254.2 us` | **0** | **0** | **`0.00584`** |

---

## License

Licensed under the **Apache License, Version 2.0**. See [LICENSE](LICENSE),
[NOTICE.md](NOTICE.md), and [docs/LICENSE_AND_PROVENANCE.md](docs/LICENSE_AND_PROVENANCE.md).
