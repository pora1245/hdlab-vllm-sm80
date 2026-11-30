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

Requires a C++20 compiler and Linux userspace headers that provide
`<linux/io_uring.h>`. The extension calls `io_uring_setup`,
`io_uring_enter`, and `io_uring_register` directly and links with `-ldl`.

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

## Lifetime, shutdown and errors

- Each NVMe table on each rank gets one reader. A reader holds an `O_DIRECT` file descriptor (`O_CLOEXEC`), an `io_uring` ring, an eventfd, one worker thread, and a small slab of read slots: `qd x 12 KiB`, which is 3 MiB at `qd=256`, `align=4096`. With `READ_FIXED` on, the slab is pinned. A reader may also hold a `RowCache`, an anonymous `mmap` of `cache_mb`.
- The vLLM patch keeps readers for the whole process lifetime and never calls `es_close_v2`. A host node captured in a CUDA graph counts as "in use" only while it runs, so closing a reader that a graph can still replay would leave the graph pointing at freed memory. At process exit the kernel reclaims the ring, file descriptors, slab and threads.
- CPU tests on healthy storage completed teardown in milliseconds. On close, the worker polls outstanding reads for up to ten seconds. If a read never completes, the slab stays allocated to protect kernel I/O. Whole-process shutdown also releases pinned Engram tables and GPU memory. Its duration requires a serving measurement.
- When a read fails, the rows of that call are zeroed and the error is logged. The negative errno stays in `es_last_rc_v2`, together with its text from `es_last_error_v2`. An `io_uring` failure disables the reader permanently.
- The patched `engram.py` checks `es_last_rc_v2` before every eager lookup and raises on a failure. Python does not run while a CUDA graph replays, so during decode-only stretches an error is only logged. The next eager lookup, such as a prefill, then raises.
- Records are fixed at 264 bytes: a 256-byte FP8 row plus 8 bytes of UE8M0 scales, which is Engram `dim=256` with `block_size=32`. For any other layout, the vLLM patch refuses NVMe streaming and turns the RAM host gather off.

## C entry points

On a Linux build, list the exports with `nm -D --defined-only libengram_nvme.so`.

| Purpose | Entry points |
| :--- | :--- |
| Reader lifetime | `es_open_v2`, `es_open_v3`, `es_close_v2` |
| Read and prefetch | `es_read_sync_i32`, `es_prefetch_i32` |
| Host-node contexts | `es_make_ctx`, `es_free_ctx`, `es_make_ram_ctx`, `es_free_ram_ctx` |
| CUDA host-node launch | `es_launch_host_cb`, `es_launch_ram_cb`, `es_launch_prefetch_cb` |
| Error status | `es_last_rc_v2`, `es_last_error_v2`, `es_clear_last_rc_v2`, `es_host_ctx_last_rc` |
| Diagnostics | `es_cache_info_v2`, `es_io_info_v2`, `es_stats_v2` |
