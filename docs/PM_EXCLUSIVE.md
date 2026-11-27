# Priority-Exclusive Lane (`feat/priority-exclusive` branch)

This branch layers priority-exclusive scheduling (`VLLM_PM_EXCLUSIVE=1`) on top of `main`.

## Why Separate From `main`?

`main` is a general-purpose vLLM SM80 extension set. `feat/priority-exclusive` adds an interactive priority lane where high-priority requests (`priority <= VLLM_PM_PRIORITY_MAX`, default `-10`) temporarily pause background batch workers (`c=16..32`) so interactive turns decode at near `c=1` speed (~210-400+ tok/s) instead of per-request batch speed (~30-50 tok/s). Background workers resume automatically once the interactive turn completes or reaches `VLLM_PM_MAX_EXCLUSIVE_S`.

## Routing Priority Requests (`tools/pm_proxy.py`)

Any client can trigger the priority lane directly by sending `"priority": -10` in the OpenAI JSON body. Because most OpenAI-compatible UIs (Open WebUI, Cursor, Continue, Cline) do not expose a per-request `priority` field, `tools/pm_proxy.py` provides two modes:

### 1. Single-Endpoint Dual-Model Mode (`PM_PROXY_MODE=model`, default)

Run vLLM on an internal port (for example `127.0.0.1:18000`) and expose `pm_proxy.py` on the main API port (`8000`):

```bash
PM_PROXY_HOST=0.0.0.0 \
PM_PROXY_PORT=8000 \
PM_UPSTREAM_HOST=127.0.0.1 \
PM_UPSTREAM_PORT=18000 \
PM_PROXY_MODE=model \
PM_PRIORITY_MODEL_SUFFIX=-priority \
PM_PRIORITY=-10 \
python3 tools/pm_proxy.py
```

Clients connect to a single base URL (`http://<host>:8000/v1`) and see two models in `GET /v1/models`:

- `deepseek-v4.1-flash` — forwarded untouched to the normal batch lane.
- `deepseek-v4.1-flash-priority` — suffix stripped to `deepseek-v4.1-flash` and `"priority": -10` injected so it enters the exclusive interactive lane.

### 2. Dedicated-Port Mode (`PM_PROXY_MODE=port`, legacy)

If you prefer keeping vLLM directly on `:8000` and adding a second interactive-only port on `:8001`:

```bash
PM_PROXY_HOST=127.0.0.1 \
PM_PROXY_PORT=8001 \
PM_UPSTREAM_HOST=127.0.0.1 \
PM_UPSTREAM_PORT=8000 \
PM_PROXY_MODE=port \
PM_PRIORITY=-10 \
python3 tools/pm_proxy.py
```

Every `POST` JSON request sent to `:8001` receives `"priority": -10`.

## Proxy Environment Variables

| Env Var | Default | Description |
| :--- | :---: | :--- |
| `PM_PROXY_MODE` | `model` | `model` (single endpoint, `-priority` model alias) or `port` (inject priority on all POSTs) |
| `PM_PRIORITY_MODEL_SUFFIX` | `-priority` | Model name suffix routed to the priority lane in `model` mode |
| `PM_PRIORITY` | `-10` | Priority integer injected into priority-lane requests (must be `<= VLLM_PM_PRIORITY_MAX`) |
| `PM_PROXY_HOST` | `127.0.0.1` | Listen address |
| `PM_PROXY_PORT` | `8001` | Listen port |
| `PM_UPSTREAM_HOST` | `127.0.0.1` | Upstream vLLM host |
| `PM_UPSTREAM_PORT` | `8000` | Upstream vLLM port |

## Recommended Scheduler Settings

- **`VLLM_PM_EXCLUSIVE=1`** (via `HDLAB_PRIORITY_EXCLUSIVE=1`): Enables priority-exclusive scheduling (requires `--scheduling-policy priority`).
- **`VLLM_PM_PRIORITY_MAX=-10`**: Priority threshold for entering the exclusive lane.
- **`VLLM_PM_MAX_EXCLUSIVE_S=15`**: Safety cap (seconds) before yielding a turn to background workers so long generations do not starve batch jobs (`0` disables the cap).
- **`VLLM_PM_KV_RESERVE_TOKENS=0`** *(default when CPU RAM KV offloading is enabled)*: With local CPU RAM KV offloading (`--kv-offloading-size >= 16`), an evicted 67K context reloads back to GPU VRAM in ~14.5 ms (`0.305 s` TTFT), returning ~131K GPU KV tokens (+17-20%) to background workers. Set `65536` or `131072` only when running without CPU RAM KV offloading (`HDLAB_KV_OFFLOADING_SIZE=0`).

## Tests

```bash
# Proxy routing unit tests (CPU-only, no GPU required)
python3 tests/test_pm_proxy.py -v

# Scheduler unit tests (inside vLLM environment)
pytest tests/test_pm_exclusive.py tests/test_pm_kv_pin.py
```
