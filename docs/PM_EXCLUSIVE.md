# Priority-Exclusive Lane (`feat/priority-exclusive` branch)

This branch layers priority-exclusive scheduling (`VLLM_PM_EXCLUSIVE=1`) cleanly on top of `main`.

## Why Separate From `main`?

`main` is a clean, general-purpose vLLM SM80 extension set. `feat/priority-exclusive` adds an interactive priority lane where high-priority requests (`priority <= VLLM_PM_PRIORITY_MAX`, default `-10`) temporarily preempt background batch workers to decode at full `c=1` lossless speed (`250–442 tok/s`) without waiting behind 32 concurrent batch workers.

## Recommended Setting With CPU RAM KV Offloading

- **`VLLM_PM_EXCLUSIVE=1`**: Recommended — keeps interactive latency 4–5x faster during heavy batch loads.
- **`VLLM_PM_KV_RESERVE_TOKENS=0` (Default when `--kv-offloading-size >= 16`)**:
  - With local CPU RAM KV offloading enabled (`--kv-offloading-size=16`, holding ~18.5M tokens in host RAM), an evicted 67K context reloads back to GPU VRAM in **~14.5 ms (`0.305s` TTFT)**.
  - Setting `VLLM_PM_KV_RESERVE_TOKENS=0` returns **+131K GPU VRAM KV tokens (+17–20%)** to background workers with minimal interactive TTFT impact.
  - Only set `VLLM_PM_KV_RESERVE_TOKENS=65536` or `131072` if running *without* CPU RAM KV offloading (`VLLM_KV_OFFLOADING_SIZE=0`).
- **`VLLM_PM_MAX_EXCLUSIVE_S=15`**: Recommended safety cap to prevent background worker starvation on long interactive generations.
