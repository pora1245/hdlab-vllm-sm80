# Priority-Exclusive Lane (`feat/priority-exclusive` branch)

This branch layers priority-exclusive scheduling (`VLLM_PM_EXCLUSIVE=1`) on top of `main`.

## Why Separate From `main`?

`main` is a general-purpose vLLM SM80 extension set. `feat/priority-exclusive` adds an interactive priority lane where high-priority requests (`priority <= VLLM_PM_PRIORITY_MAX`, default `-10`) temporarily pause background batch workers (`c=16..32`) so interactive turns decode at near `c=1` speed (~210-400+ tok/s) instead of per-request batch speed (~30-50 tok/s). Background workers resume automatically once the interactive turn completes or reaches `VLLM_PM_MAX_EXCLUSIVE_S`.

## How the Lane Schedules

- One slot of `--max-num-seqs` is reserved for priority requests. Batch requests use the rest.
- While a priority request is running or waiting, each step schedules only that one priority request. Further priority requests queue behind it in priority order.
- Paused batch requests are never preempted: they keep their KV blocks and resume exactly where they stopped.
- With `VLLM_PM_MAX_EXCLUSIVE_S > 0`, the batch lane gets one step after that many seconds of continuous priority work, then the window restarts.
- Aborting a priority request (client disconnect) at any point, including while its KV is loading from CPU, hands the next step back to the batch lane unless another priority request is waiting.

### KV capacity

The lane never frees batch KV for a priority request. When a priority request's full prompt does not fit in the free KV blocks:

1. The scheduler waits while already dispatched work can still return blocks: in-flight steps, blocks fenced until an in-flight step completes, and requests aborted during an async KV load.
2. If nothing is pending and it still does not fit, the request finishes with `finish_reason="error"`. vLLM's OpenAI and Anthropic routes return HTTP 500 for it, so clients should retry later.

A priority request whose prefix is in the CPU KV cache (`OffloadingConnector`, `--kv-offloading-size`) reloads it asynchronously. Batch requests stay paused during the load, and their unfinished prefills do not reserve blocks against it.

## Routing Priority Requests

vLLM accepts the priority as the `X-Vllm-Priority` request header on its OpenAI and Anthropic routes, and as the JSON `priority` field on the OpenAI routes. `patches/anthropic-priority.patch` adds the same JSON field (int64 range) to `/v1/messages`.

Most OpenAI-compatible UIs (Open WebUI, Cursor, Continue, Cline) set neither, so `tools/pm_proxy.py` provides two modes. A routed request gets both the JSON field and the header.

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
- `deepseek-v4.1-flash-priority` — suffix stripped to `deepseek-v4.1-flash` and priority `-10` set, so it enters the exclusive interactive lane.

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

Every `POST` sent to `:8001` gets priority `-10`.

### Relay behavior

- Upstream connections are pooled. A pooled connection that the server already closed, or that sat idle for `PM_PROXY_POOL_IDLE_S`, is dropped before use.
- A request is retried once, on a new connection, only if a reused pooled connection fails right after the request is sent and before any response byte. Timeouts, new connections and failures after the response started are never retried, so one client request never starts two generations.
- Responses, including SSE streams (`data:` and Anthropic `event:` frames), are relayed as they arrive. A response that the upstream cuts short reaches the client without its end marker, so the client sees the truncation.
- If the client disconnects, the proxy closes the upstream connection and vLLM aborts the request, which ends a priority request's hold on the batch lane. A streaming request is noticed at the next write; vLLM's SSE keep-alive (`--sse-keep-alive-interval`) bounds that delay.
- Proxy errors are JSON: OpenAI-style `{"error": ...}`, or Anthropic-style `{"type": "error", ...}` under `/v1/messages`. Unreachable upstream is `502` and an upstream timeout is `504`.
- Request bodies may use `Content-Length` or `Transfer-Encoding: chunked`. HTTP/1.0 clients get an unchunked body. WebSocket upgrades are not supported.

## Proxy Environment Variables

| Env Var | Default | Description |
| :--- | :---: | :--- |
| `PM_PROXY_MODE` | `model` | `model` (single endpoint, `-priority` model alias) or `port` (priority on every POST) |
| `PM_PRIORITY_MODEL_SUFFIX` | `-priority` | Model name suffix routed to the priority lane in `model` mode |
| `PM_PRIORITY` | `-10` | Priority set on priority-lane requests (must be `<= VLLM_PM_PRIORITY_MAX`) |
| `PM_PROXY_HOST` | `127.0.0.1` | Listen address |
| `PM_PROXY_PORT` | `8001` | Listen port |
| `PM_UPSTREAM_HOST` | `127.0.0.1` | Upstream vLLM host |
| `PM_UPSTREAM_PORT` | `8000` | Upstream vLLM port |
| `PM_PROXY_TIMEOUT` | `900` | Seconds to wait for the upstream to answer, and between streamed reads |
| `PM_PROXY_POOL_IDLE_S` | `3` | Maximum idle time of a pooled upstream connection; keep it below vLLM's keep-alive timeout (`VLLM_HTTP_TIMEOUT_KEEP_ALIVE`, default 5 s) |
| `PM_PROXY_CLIENT_TIMEOUT` | `300` | Socket timeout for reading a request from, or writing a response to, a client |

## Recommended Scheduler Settings

- **`VLLM_PM_EXCLUSIVE=1`** (via `HDLAB_PRIORITY_EXCLUSIVE=1`): Enables priority-exclusive scheduling (requires `--scheduling-policy priority`, PP=1, DP=1, and no KV connector other than the local `OffloadingConnector`).
- **`VLLM_PM_PRIORITY_MAX=-10`**: Priority threshold for entering the exclusive lane.
- **`VLLM_PM_MAX_EXCLUSIVE_S=15`**: Safety cap (seconds) before yielding a step to background workers so long generations do not starve batch jobs (`0` disables the cap). `scripts/run-hdlab.sh` defaults to `15`.
- **`VLLM_PM_KV_RESERVE_TOKENS=0`**: Must stay `0`. The PM KV reserve of the pre-v8 fork is not part of this port, and any other value stops vLLM at startup (`scripts/run-hdlab.sh` refuses it earlier). With local CPU RAM KV offloading (`--kv-offloading-size >= 16`), an evicted 67K context reloads back to GPU VRAM in ~14.5 ms (`0.305 s` TTFT).

## Tests

All tests are CPU-only.

```bash
# Proxy routing and relay tests (Python 3 standard library only)
python3 tests/test_pm_proxy.py -v

# Scheduler and Anthropic tests: run inside an image built with ENABLE_PM_EXCLUSIVE=1
# (they need vLLM with patches/pm-exclusive.patch and patches/anthropic-priority.patch)
cd tests && python3 -m pytest -q test_pm_exclusive.py test_pm_kv_pin.py
```

`test_pm_exclusive.py` rebuilds the stock scheduler by reversing `patches/pm-exclusive.patch` (needs `patch(1)`) and checks that `VLLM_PM_EXCLUSIVE` unset produces byte-identical scheduler output.
