# Engram NVMe Offloading (`engram_nvme`)

Host RAM / NVMe tiering for DeepSeek-V4.1 Engram tables. Independent of GPU architecture and linear/MoE quantization format.

## Overview

DeepSeek-V4.1 Engram tables occupy ~190 GiB across layers 1 and 14 (up to ~256 GiB under PyTorch's power-of-2 pinned caching allocator). This extension provides:

- Exact-size pinned host allocation via `cudaHostAlloc(..., cudaHostAllocMapped)`.
- Chunked weight loading with `madvise(..., MADV_DONTNEED)` to keep OS page cache bounded during startup.
- Five storage modes (`ram`, `hybrid`, `balanced`, `nvme-cache`, `nvme`) using `O_DIRECT` + `io_uring` (`IORING_OP_READ_FIXED` registered buffers, `IOSQE_FIXED_FILE` registered fds, batched CQ wait), optional in-RAM scale tables (`scale_ram=1`), non-power-of-2 CLOCK `RowCache` (`1.85x` capacity vs power-of-2 truncation), demand-priority 2-level queuing with in-flight span coalescing, cross-chunk L14 NVMe prefetch (`HDLAB_ENGRAM_CROSS_CHUNK_PREFETCH=1`), and `cuLaunchHostFunc` host nodes for `FULL` and `PIECEWISE` CUDA Graph capture.
- Software-prefetched host-node gather (`VLLM_DSV41_ENGRAM_RAM_HOST_GATHER=1`) for RAM-resident shards during decode.
- TP4 head interleaving (`VLLM_DSV41_ENGRAM_NVME_INTERLEAVE=auto`) to equalize 2/3/4-gram Zipf miss rates across TP ranks on uniform NVMe layers.

## Build

Requires `liburing-dev` (MIT):

```bash
make
```

## Integration

```bash
mkdir -p /opt/engram-nvme
cp libengram_nvme.so /opt/engram-nvme/
python3 ../../patches/patch_engram_v41.py
```

## Storage modes (`VLLM_DSV41_ENGRAM_MODE`)

| Mode | Layer 1 | Layer 14 | Engram RAM | Typical container RSS |
| :--- | :--- | :--- | :---: | :---: |
| `ram` | Pinned RAM | Pinned RAM | ~190 GiB | ~205 GiB |
| `hybrid` | Pinned RAM | NVMe + 1 GiB/rank cache | ~98 GiB | ~113 GiB |
| `balanced` | Ranks 2-3 RAM, 0-1 NVMe + cache | NVMe + 2 GiB/rank cache | ~58 GiB | ~108 GiB |
| `nvme-cache` | NVMe + 2 GiB/rank cache | NVMe + 2 GiB/rank cache | ~13-22 GiB | ~63 GiB |
| `nvme` | Pure NVMe (`cache=0`) | Pure NVMe (`cache=0`) | ~5.7 GiB | ~57 GiB |

Non-`ram` modes call `io_uring_setup` and require `--security-opt seccomp=unconfined` (or a custom seccomp profile permitting `io_uring_*` syscalls) when running inside Docker.
