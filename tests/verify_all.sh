#!/usr/bin/env bash
# One-click verification suite for HDLAB vLLM SM80:
#   1. Endpoint /health and /v1/models check
#   2. Deterministic completion sanity check
#   3. Optional PCIe AllReduce 4-GPU bit-exactness test (RUN_PCIE_TEST=1, requires free GPUs)
#   4. Optional GSM8K evaluation if GSM8K_FILE is provided
#   5. Kernel Xid error check (nvidia-smi / dmesg)
set -euo pipefail

URL=${URL:-http://127.0.0.1:8000}
RUN_PCIE_TEST=${RUN_PCIE_TEST:-0}
IMAGE=${IMAGE:-hdlab:v2}
GPU_DEVICES=${GPU_DEVICES:-0,1,2,3}
GSM8K_FILE=${GSM8K_FILE:-}

echo "=== [1/4] Health & Model Check ($URL) ==="
curl -sf "$URL/health" >/dev/null && echo "  /health: OK"
MODEL_ID=$(curl -sf "$URL/v1/models" | python3 -c 'import json,sys; print(json.load(sys.stdin)["data"][0]["id"])')
echo "  /v1/models: $MODEL_ID"

echo "=== [2/4] Deterministic Completion Check ==="
python3 - "$URL" "$MODEL_ID" <<'PY'
import json, sys, urllib.request
url, model = sys.argv[1], sys.argv[2]
req = urllib.request.Request(
    f"{url}/v1/chat/completions",
    data=json.dumps({
        "model": model,
        "messages": [{"role": "user", "content": "Compute 17 * 23. Reply with just the number."}],
        "temperature": 0.0,
        "max_tokens": 128,
    }).encode(),
    headers={"Content-Type": "application/json"},
)
with urllib.request.urlopen(req, timeout=60) as r:
    resp = json.loads(r.read().decode())
txt = resp["choices"][0]["message"].get("content") or ""
print(f"  Response: {txt.strip()!r}")
assert "391" in txt, f"Expected 391 in response, got {txt!r}"
print("  Deterministic math check: PASS")
PY

if [[ -n $GSM8K_FILE && -f $GSM8K_FILE ]]; then
  echo "=== [3/4] GSM8K Evaluation ($GSM8K_FILE) ==="
  python3 - "$URL" "$MODEL_ID" "$GSM8K_FILE" <<'PY'
import concurrent.futures, json, re, sys, urllib.request
url, model, path = sys.argv[1], sys.argv[2], sys.argv[3]
items = [json.loads(l) for l in open(path) if l.strip()]

def solve(item):
    q = item.get("question") or item.get("prompt")
    gold = str(item.get("answer") or item.get("gold")).split("####")[-1].strip().replace(",", "")
    req = urllib.request.Request(
        f"{url}/v1/chat/completions",
        data=json.dumps({
            "model": model,
            "messages": [{"role": "user", "content": f"Solve step by step and end with #### <number>.\n\n{q}"}],
            "temperature": 0.0,
            "max_tokens": 2048,
        }).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=180) as r:
        txt = json.loads(r.read().decode())["choices"][0]["message"].get("content") or ""
    nums = re.findall(r"-?\d+(?:,\d+)*(?:\.\d+)?", txt.split("####")[-1] if "####" in txt else txt)
    pred = nums[-1].replace(",", "") if nums else ""
    return pred == gold, pred, gold

with concurrent.futures.ThreadPoolExecutor(max_workers=min(8, len(items))) as ex:
    res = list(ex.map(solve, items))
passed = sum(1 for ok, _, _ in res if ok)
print(f"  GSM8K: {passed}/{len(items)}")
assert passed == len(items), f"GSM8K failed: {passed}/{len(items)}"
PY
else
  echo "=== [3/4] GSM8K Evaluation (skipped; set GSM8K_FILE=/path/to/gsm8k.jsonl to enable) ==="
fi

if [[ $RUN_PCIE_TEST == 1 ]]; then
  echo "=== [3b] 4-GPU PCIe AllReduce Bit-Exactness Test ==="
  docker run --rm --gpus "\"device=$GPU_DEVICES\"" --ipc host --network host \
    -v "$(cd "$(dirname "$0")" && pwd):/tests:ro" \
    --entrypoint python3 "$IMAGE" /tests/test_pcie_hier.py
fi

echo "=== [4/4] GPU Xid Health Check ==="
if command -v dmesg >/dev/null 2>&1; then
  xids=$(dmesg -T 2>/dev/null | grep -c "NVRM: Xid" || true)
  echo "  Kernel NVRM Xid count: $xids"
else
  echo "  dmesg unavailable; skipping kernel Xid check"
fi
echo "ALL CHECKS PASSED"
