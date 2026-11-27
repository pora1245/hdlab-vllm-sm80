# Module 1: 5-Mode Engram Offloading (`engram_nvme`)

**GPU- & Quantization-Agnostic** (works on SM80 Ampere, Ada, Hopper, Blackwell, MXFP4/MXFP8, FP8, EXL3).

## What It Solves
DeepSeek-V4.1 Engram tables consume ~190 GiB of host RAM across 2 layers (L1, L14) — or ~256 GiB with PyTorch power-of-2 pinned allocation rounding. This module replaces blind host pinning with exact `cudaHostAllocMapped` allocation, `MADV_DONTNEED` streaming load, and 5 selectable RAM/NVMe tiers backed by `O_DIRECT + io_uring` + `cuLaunchHostFunc` CUDA Graph Host Nodes + TP4 Head Interleaving.

## Standalone Build
```bash
# Requires liburing-dev (MIT license)
make
# Produces ./libengram_nvme.so
```

## Integration into Any vLLM Build
```bash
cp libengram_nvme.so /opt/engram-nvme/
python3 ../../patches/patch_engram_v41.py
```

## Modes (`VLLM_DSV41_ENGRAM_MODE`)
| Mode | L1 Storage | L14 Storage | Engram RAM | Typical Container RAM | Notes |
| :--- | :--- | :--- | :---: | :---: | :--- |
| `ram` | Pinned RAM + Host Gather | Pinned RAM + Host Gather | ~190 GiB | ~205 GiB | Max speed (256+ GB host RAM) |
| `hybrid` | Pinned RAM + Host Gather | NVMe + 1 GiB/rank Cache | ~98 GiB | ~113 GiB | **Recommended** (~95 GiB saved) |
| `balanced` | R2-3 RAM / R0-1 NVMe+Cache | NVMe + 2 GiB/rank Cache | ~58 GiB | ~108 GiB | ~131 GiB saved |
| `nvme-cache` | NVMe + 2 GiB/rank Cache | NVMe + 2 GiB/rank Cache | ~13-22 GiB | ~63 GiB | TP4 Head Interleaving (~175 GiB saved) |
| `nvme` | Pure NVMe (`cache=0`) | Pure NVMe (`cache=0`) | ~5.7 GiB | ~57 GiB | Runs on 64 GB RAM servers |

> Note: Non-`ram` modes require `io_uring_setup` syscall permission (`--security-opt seccomp=unconfined` in Docker).
