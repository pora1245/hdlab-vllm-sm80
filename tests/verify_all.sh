#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# One-click verification suite for HDLAB vLLM SM80:
#   1. Endpoint /health and /v1/models check, plus the server container's launch settings when it
#      runs on this machine (the DSpark K+1 CUDA graph bucket and the 80 GiB memory guardrails)
#   2. Deterministic completion sanity check
#   3. Optional GSM8K evaluation if GSM8K_FILE is provided: one pass per GSM8K_CONCURRENCY entry.
#      The default "1,24" is the v8 gate: every question one at a time, then at least 24 requests
#      in flight (a 12-question file gives 12/12 and 24/24)
#   3b. Optional PCIe AllReduce 4-GPU test, tests/test_pcie_hier.py (RUN_PCIE_TEST=1, free GPUs)
#   4. libsm80_kernels.so: exports of kv_dequant / mla / mqa / mxfp8 / mhc, and an optional GPU
#      test of Top-K tie-breaking (RUN_SM80_KERNEL_TEST=1, requires a free GPU)
#   5. libengram_nvme.so: exports (es_last_rc_v2 and friends) and an io_uring read round trip
#   6. Kernel NVRM Xid check (dmesg / journalctl)
#
# Every check ends as PASS, FAIL or SKIPPED. A check that could not look at the thing it is
# meant to verify is SKIPPED, never PASS: an unreadable kernel log is not "Xid=0".
# Exit status: 0 = nothing failed (skipped checks are listed), 1 = at least one check failed.
# STRICT=1 also fails the run when anything was skipped. WARN lines (launch settings that differ
# from the v8 reference) are listed in the summary and never change the exit status.
#
# Checks 4 and 5 look for the library on this machine first (the *_LIB override, the /opt
# install path, then a build in extensions/), and otherwise inside the running server
# container ($CONTAINER). They are SKIPPED when the library is in neither place.
#
# GPU tests (3b and check 4's GPU test) are SKIPPED
# while the server container $CONTAINER holds any GPU they would use: they would compete with the
# server for memory. GPU_TEST_FORCE=1 runs them anyway. CHECK_SERVER=0 skips checks 1-3, so the
# GPU tests can run before a server is started. Their containers are named hdlab-verify-*-<pid>
# and are stopped (and waited for) and removed when this script exits, also after Ctrl-C.
#
# Settings: URL, CHECK_SERVER (1), WAIT_HEALTH_S (0 = do not wait for /health), HTTP_TIMEOUT
# (30 s per /health and /v1/models call), GSM8K_FILE, GSM8K_CONCURRENCY ("1,24"),
# GSM8K_MAX_TOKENS (2048), GSM8K_TIMEOUT (180 s per request), RUN_PCIE_TEST (0), PCIE_TEST_ARGS
# (extra test_pcie_hier.py arguments, e.g. "--rows 24,48"), IMAGE (hdlab:v8), GPU_DEVICES
# (0,1,2,3), SM80_TEST_GPU (first of GPU_DEVICES), GPU_TEST_FORCE (0), CONTAINER (hdlab-serve),
# STRICT (0), and the library and Xid settings below.
set -euo pipefail

URL=${URL:-http://127.0.0.1:8000}
CHECK_SERVER=${CHECK_SERVER:-1}
WAIT_HEALTH_S=${WAIT_HEALTH_S:-0}
HTTP_TIMEOUT=${HTTP_TIMEOUT:-30}
RUN_PCIE_TEST=${RUN_PCIE_TEST:-0}
PCIE_TEST_ARGS=${PCIE_TEST_ARGS:-}
IMAGE=${IMAGE:-hdlab:v8}
GPU_DEVICES=${GPU_DEVICES:-0,1,2,3}
DEFAULT_SM80_GPU=${GPU_DEVICES%%,*}
[[ $DEFAULT_SM80_GPU != all ]] || DEFAULT_SM80_GPU=0
SM80_TEST_GPU=${SM80_TEST_GPU:-$DEFAULT_SM80_GPU}
GPU_TEST_FORCE=${GPU_TEST_FORCE:-0}
GSM8K_FILE=${GSM8K_FILE:-}
GSM8K_CONCURRENCY=${GSM8K_CONCURRENCY:-1,24}
GSM8K_MAX_TOKENS=${GSM8K_MAX_TOKENS:-2048}
GSM8K_TIMEOUT=${GSM8K_TIMEOUT:-180}
STRICT=${STRICT:-0}
CONTAINER=${CONTAINER:-hdlab-serve}
SM80_KERNELS_LIB=${SM80_KERNELS_LIB:-}
ENGRAM_NVME_LIB=${ENGRAM_NVME_LIB:-}
RUN_SM80_KERNEL_TEST=${RUN_SM80_KERNEL_TEST:-0}
RUN_ENGRAM_IO_TEST=${RUN_ENGRAM_IO_TEST:-1}
ENGRAM_TEST_DIR=${ENGRAM_TEST_DIR:-}
XID_BASELINE=${XID_BASELINE:-0}
XID_LOG_CMD=${XID_LOG_CMD:-}

ROOT=$(cd "$(dirname "$0")/.." && pwd)
FAILED=()
SKIPPED=()
WARNED=()
KLOG=""
TEST_CONTAINERS=()

# docker stop returns once the container has exited (SIGKILL after 10 s); only then remove it.
stop_test_container() {
  local name=$1 i running containers
  if docker container inspect -f '{{.State.Running}}' "$name" >/dev/null 2>&1; then
    docker stop -t 10 "$name" >/dev/null 2>&1 || true
  fi
  for ((i = 0; i < 15; i++)); do
    if ! running=$(docker container inspect -f '{{.State.Running}}' "$name" 2>/dev/null); then
      # Docker may have removed a test launched with --rm.
      containers=$(docker container ls -a --format '{{.Names}}') || return 1
      if ! grep -Fxq -- "$name" <<< "$containers"; then return 0; fi
    elif [[ $running == false ]] && docker rm "$name" >/dev/null 2>&1; then
      return 0
    fi
    sleep 2
  done
  return 1
}
cleanup() {
  local rc=$? name
  [[ -z $KLOG ]] || rm -f "$KLOG" "$KLOG.err"
  for name in ${TEST_CONTAINERS[@]+"${TEST_CONTAINERS[@]}"}; do
    if ! stop_test_container "$name"; then
      echo "verification cleanup: could not confirm removal of $name" >&2
      if (( rc == 0 )); then rc=1; fi
    fi
  done
  exit "$rc"
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

pass() { echo "  $1: PASS${2:+ ($2)}"; }
fail() { echo "  $1: FAIL - $2" >&2; FAILED+=("$1"); }
skip() { echo "  $1: SKIPPED - $2"; SKIPPED+=("$1"); }
warn() { echo "  $1: WARN - $2"; WARNED+=("$1"); }
die() { echo "  $1: FAIL - $2" >&2; echo "VERIFICATION FAILED: $1" >&2; exit 1; }

[[ $WAIT_HEALTH_S =~ ^[0-9]+$ ]] || die "WAIT_HEALTH_S" "must be a whole number of seconds, got '$WAIT_HEALTH_S'"
for _v in HTTP_TIMEOUT GSM8K_MAX_TOKENS GSM8K_TIMEOUT; do
  [[ ${!_v} =~ ^[1-9][0-9]*$ ]] || die "$_v" "must be a positive integer, got '${!_v}'"
done

container_running() {
  command -v docker >/dev/null 2>&1 &&
    [[ $(docker container inspect -f '{{.State.Running}}' "$CONTAINER" 2>/dev/null) == true ]]
}

# Prints why the GPUs in $1 cannot be given to a test container, or nothing when they are free.
# They are busy while the running server container $CONTAINER holds any of them. When its GPUs
# cannot be told apart (--gpus all, a GPU count, no device request, IDs that cannot be compared),
# they count as busy.
gpu_busy_reason() {
  local requests running containers
  command -v docker >/dev/null 2>&1 || return 0
  if ! running=$(docker container inspect -f '{{.State.Running}}' "$CONTAINER" 2>/dev/null); then
    if ! containers=$(docker container ls -a --format '{{.Names}}' 2>/dev/null) ||
      grep -Fxq -- "$CONTAINER" <<< "$containers"; then
      echo "cannot determine whether the server container '$CONTAINER' is running"
    fi
    return 0
  fi
  [[ $running != false ]] || return 0
  if [[ $running != true ]]; then
    echo "cannot determine whether the server container '$CONTAINER' is running"
    return 0
  fi
  requests=$(docker container inspect -f '{{json .HostConfig.DeviceRequests}}' "$CONTAINER" 2>/dev/null) || {
    echo "cannot inspect the server container '$CONTAINER'"
    return 0
  }
  python3 - "$1" "$requests" "$CONTAINER" <<'PY' || echo "cannot tell which GPUs '$CONTAINER' uses"
import json, subprocess, sys
def gpu_id(value):
    value = value.strip()
    if value.isdigit():
        return str(int(value))
    if value.lower().startswith("gpu-"):
        return "GPU-" + value[4:].lower()
    return value.lower()


want = {gpu_id(x) for x in sys.argv[1].split(",") if x.strip()}
name = sys.argv[3]
try:
    requests = json.loads(sys.argv[2]) or []
except ValueError:
    requests = []
gpu = [r for r in requests
       if r.get("Driver") == "nvidia" or any("gpu" in c for c in (r.get("Capabilities") or []))]
have = set()
for r in gpu:
    ids = [gpu_id(i) for i in (r.get("DeviceIDs") or []) if i.strip()]
    if not ids:
        print(f"the server container '{name}' was started with all GPUs (or a GPU count)")
        sys.exit(0)
    have.update(ids)
if not have:
    print(f"cannot tell which GPUs the server container '{name}' uses (no --gpus device list)")
    sys.exit(0)
if "all" in want or "all" in have:
    print(f"the server container '{name}' and the test would share GPUs ('all')")
    sys.exit(0)
if any(i.startswith("mig-") for i in want | have):
    print(f"cannot compare physical GPU ownership for MIG devices with '{name}'")
    sys.exit(0)


def uuids(ids):
    query = subprocess.check_output(["nvidia-smi", "--query-gpu=index,uuid", "--format=csv,noheader"],
                                    text=True, stderr=subprocess.DEVNULL)
    table = {}
    for line in query.splitlines():
        index, _, uuid = line.partition(",")
        table[index.strip()] = gpu_id(uuid)
    return {table[i] if i.isdigit() else i for i in ids}


both = want | have
if all(i.isdigit() for i in both) or not any(i.isdigit() for i in both):
    common = want & have
else:
    try:
        common = uuids(want) & uuids(have)
    except Exception:
        print(f"cannot compare GPUs {','.join(sorted(want))} with '{name}' GPUs {','.join(sorted(have))}")
        sys.exit(0)
if common:
    print(f"GPU {','.join(sorted(common))} is in use by the running server container '{name}'")
PY
}

# Reports how the server container was launched, when it runs here and docker shows its vLLM
# arguments (scripts/run-hdlab.sh passes them on the docker command line; an entrypoint that
# builds them inside the container does not): the CUDA graph bucket for M = K+1 tokens per
# request (M=6 at K=5 saves 1.71 ms/step at c=1 against padding to M=8) and the three 80 GiB
# guardrails. A difference is a WARN, never a failure.
check_launch_config() {
  local cfg rc=0
  if ! container_running; then
    echo "  launch config: not checked (container '$CONTAINER' is not running on this machine)"
    return 0
  fi
  cfg=$(docker container inspect -f '{{json .Args}}{{"\n"}}{{json .Config.Env}}' "$CONTAINER" 2>/dev/null) || {
    echo "  launch config: not checked (cannot inspect '$CONTAINER')"
    return 0
  }
  python3 - "$cfg" <<'PY' || rc=$?
import json, sys

try:
    args_line, _, env_line = sys.argv[1].partition("\n")
    args = [str(a) for a in (json.loads(args_line or "null") or [])]
    env = dict(e.split("=", 1) for e in (json.loads(env_line or "null") or []) if "=" in e)
except Exception as e:
    print(f"    cannot read the container settings: {e}")
    sys.exit(77)


def flag(name):
    for i in range(len(args) - 1, -1, -1):
        arg = args[i]
        if arg == name and i + 1 < len(args):
            return args[i + 1]
        if arg.startswith(name + "="):
            return arg[len(name) + 1:]
    return None


def field(text, key):
    try:
        return json.loads(text).get(key)
    except (TypeError, ValueError, AttributeError):
        return None


if not any(a.startswith("--") for a in args):
    print("    vLLM arguments are built inside the container; launch settings not checked")
    sys.exit(77)
warnings = []
complete = True
k = field(flag("--speculative-config"), "num_speculative_tokens")
sizes = field(flag("--compilation-config"), "cudagraph_capture_sizes")
if isinstance(k, int) and k > 0 and isinstance(sizes, list):
    if k + 1 in sizes:
        print(f"    CUDA graph bucket M={k + 1} for K={k} verification: present")
    else:
        warnings.append(f"cudagraph_capture_sizes has no M={k + 1} bucket for K={k} "
                        f"(c=1 decode pads up to the next size)")
else:
    complete = False
    print("    CUDA graph bucket for verification: not checked")
for name, value, limit in (
    ("--max-num-batched-tokens", flag("--max-num-batched-tokens"), 3072),
    ("--kv-cache-memory-bytes", flag("--kv-cache-memory-bytes"), 1200000000),
    ("VLLM_SPARSE_INDEXER_MAX_LOGITS_MB", env.get("VLLM_SPARSE_INDEXER_MAX_LOGITS_MB"), 128),
):
    if value is None or not value.strip().isdigit():
        complete = False
        print(f"    {name}: {'not set' if value is None else repr(value)}; not checked")
    elif int(value) > limit:
        warnings.append(f"{name}={int(value)} is above the 80 GiB guardrail {limit}")
    else:
        print(f"    {name}={int(value)} (80 GiB guardrail {limit})")
for w in warnings:
    print(f"    WARN {w}")
sys.exit(1 if warnings else 0 if complete else 77)
PY
  case $rc in
    0) pass "launch config" ;;
    77) ;;
    *) warn "launch config" "differs from the v8 reference (see above)" ;;
  esac
}

# run_py <host|exec|image> <function that prints a Python program> [args...]
# "image" runs the program in a fresh $IMAGE container on SM80_TEST_GPU only.
run_py() {
  local where=$1 src=$2 name
  shift 2
  case $where in
    host) "$src" | python3 - "$@" ;;
    exec) "$src" | docker exec -i "$CONTAINER" python3 - "$@" ;;
    image)
      name="hdlab-verify-py-$$-${#TEST_CONTAINERS[@]}"
      TEST_CONTAINERS+=("$name")
      "$src" | docker run --rm -i --name "$name" --gpus "\"device=$SM80_TEST_GPU\"" --ipc host \
        --entrypoint python3 "$IMAGE" - "$@" ;;
  esac
}

# GSM8K pass at one concurrency. Exit 0 = every answer right, 1 = a wrong or failed answer,
# 2 = the question file cannot be used. With N questions and concurrency c the pass sends
# max(N, c) requests (questions repeat in order), so c=24 on 12 questions sends 24. Each prompt
# carries its own tag, so no request reuses another one's prefix cache.
py_gsm8k() {
  cat <<'PY'
import concurrent.futures, decimal, json, re, sys, time, urllib.request, uuid
url, model, path = sys.argv[1:4]
conc, max_tokens, timeout = int(sys.argv[4]), int(sys.argv[5]), float(sys.argv[6])

items = []
try:
    with open(path, encoding="utf-8") as f:
        for n, line in enumerate(f, 1):
            if not line.strip():
                continue
            try:
                obj = json.loads(line)
            except ValueError as e:
                raise ValueError(f"line {n} is not JSON: {e}")
            obj = obj if isinstance(obj, dict) else {}
            question = obj.get("question", obj.get("prompt"))
            answer = obj.get("answer", obj.get("gold"))
            if not isinstance(question, str) or not question.strip() or answer is None:
                raise ValueError(f"line {n} needs 'question' (or 'prompt') and 'answer' (or 'gold')")
            items.append((question, str(answer).split("####")[-1].strip().replace(",", "")))
except (OSError, ValueError) as e:
    print(f"    cannot use {path}: {e}")
    sys.exit(2)
if not items:
    print(f"    {path} has no questions")
    sys.exit(2)

FINAL = re.compile(r"^\s*\$?\s*(-?[\d,]*\d(?:\.\d+)?)(?=\s|$|[.!?](?:\s|$))")
NUMBER = re.compile(r"-?\d[\d,]*(?:\.\d+)?")
run_id = uuid.uuid4().hex


def predicted(text):
    if "####" in text:
        marked = FINAL.match(text.rsplit("####", 1)[1])
        return marked[1].replace(",", "") if marked else ""
    numbers = NUMBER.findall(text)
    return numbers[-1].replace(",", "") if numbers else ""


def same(pred, gold):
    try:
        return decimal.Decimal(pred) == decimal.Decimal(gold)
    except decimal.InvalidOperation:
        return pred == gold


def ask(job):
    i, question, gold = job
    prompt = (f"[{run_id}-{i}] [gsm8k c={conc} #{i}] "
              f"Solve step by step and end with #### <number>.\n\n{question}")
    body = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0.0,
        "max_tokens": max_tokens,
    }
    req = urllib.request.Request(f"{url}/v1/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            message = json.loads(r.read().decode())["choices"][0]["message"]
    except Exception as e:  # a request that fails counts as a wrong answer
        return False, f"request failed: {e}"
    if not isinstance(message, dict):
        return False, "invalid response message"
    text = message.get("content") or ""
    if not isinstance(text, str):
        return False, "invalid response content"
    if not text.strip():
        hint = " (the text stayed in reasoning_content)" if message.get("reasoning_content") else ""
        return False, "empty answer" + hint
    pred = predicted(text)
    return same(pred, gold), f"got {pred or 'no number'}, want {gold}"


jobs = [(i,) + items[i % len(items)] for i in range(max(len(items), conc))]
start = time.perf_counter()
with concurrent.futures.ThreadPoolExecutor(max_workers=conc) as pool:
    results = list(pool.map(ask, jobs))
wall = time.perf_counter() - start
correct = sum(1 for ok, _ in results if ok)
for (i, _, _), (ok, why) in zip(jobs, results):
    if not ok:
        print(f"    miss #{i}: {why}")
print(f"    GSM8K c={conc}: {correct}/{len(jobs)} correct in {wall:.1f} s")
sys.exit(0 if correct == len(jobs) else 1)
PY
}

http_ok() { curl -sf --connect-timeout 5 --max-time "$2" "$1" >/dev/null; }

if [[ $CHECK_SERVER == 1 ]]; then
  echo "=== [1/6] Health & Model Check ($URL) ==="
  if ((10#$WAIT_HEALTH_S > 0)); then
    echo "  waiting up to ${WAIT_HEALTH_S}s for $URL/health ..."
    deadline=$((SECONDS + 10#$WAIT_HEALTH_S))
    while :; do
      remaining=$((deadline - SECONDS))
      ((remaining > 0)) || die "/health" "no healthy answer from $URL/health"
      http_ok "$URL/health" "$((remaining < HTTP_TIMEOUT ? remaining : HTTP_TIMEOUT))" && break
      if ((SECONDS < deadline)); then sleep 1; fi
    done
  else
    http_ok "$URL/health" "$HTTP_TIMEOUT" || die "/health" "no healthy answer from $URL/health"
  fi
  pass "/health"
  MODEL_ID=$(curl -sf --connect-timeout 5 --max-time "$HTTP_TIMEOUT" "$URL/v1/models" |
    python3 -c 'import json,sys; print(json.load(sys.stdin)["data"][0]["id"])') \
    || die "/v1/models" "no model listed at $URL/v1/models"
  pass "/v1/models" "$MODEL_ID"
  check_launch_config

  echo "=== [2/6] Deterministic Completion Check ==="
  python3 - "$URL" "$MODEL_ID" "$HTTP_TIMEOUT" <<'PY' || die "deterministic completion" "see the error above"
import json, sys, urllib.request
url, model, timeout = sys.argv[1:4]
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
with urllib.request.urlopen(req, timeout=int(timeout)) as r:
    resp = json.loads(r.read().decode())
txt = resp["choices"][0]["message"].get("content") or ""
print(f"  Response: {txt.strip()!r}")
if txt.strip() != "391":
    sys.exit(f"Expected 391, got {txt.strip()!r}")
print("  Deterministic math check: PASS")
PY

  if [[ -z $GSM8K_FILE ]]; then
    echo "=== [3/6] GSM8K Evaluation (not requested; set GSM8K_FILE=/path/to/gsm8k.jsonl to enable) ==="
  else
    echo "=== [3/6] GSM8K Evaluation ($GSM8K_FILE, concurrency $GSM8K_CONCURRENCY) ==="
    [[ -f $GSM8K_FILE ]] || die "GSM8K" "GSM8K_FILE=$GSM8K_FILE is not a file"
    GSM8K_CONC=()
    IFS=', ' read -ra _gsm_list <<< "$GSM8K_CONCURRENCY"
    for _c in ${_gsm_list[@]+"${_gsm_list[@]}"}; do
      [[ -n $_c ]] || continue
      [[ $_c =~ ^[1-9][0-9]{0,3}$ ]] ||
        die "GSM8K" "GSM8K_CONCURRENCY must list positive integers, got '$GSM8K_CONCURRENCY'"
      GSM8K_CONC+=("$_c")
    done
    ((${#GSM8K_CONC[@]})) || die "GSM8K" "GSM8K_CONCURRENCY is empty"
    for _c in "${GSM8K_CONC[@]}"; do
      rc=0
      run_py host py_gsm8k "$URL" "$MODEL_ID" "$GSM8K_FILE" "$_c" "$GSM8K_MAX_TOKENS" "$GSM8K_TIMEOUT" || rc=$?
      case $rc in
        0) pass "GSM8K c=$_c" ;;
        2) die "GSM8K" "GSM8K_FILE=$GSM8K_FILE cannot be used (see above)" ;;
        *) fail "GSM8K c=$_c" "wrong or failed answers (see above)" ;;
      esac
    done
  fi
else
  echo "=== [1-3/6] Server Checks (CHECK_SERVER=$CHECK_SERVER: not run) ==="
  skip "server checks (health, completion, GSM8K)" "CHECK_SERVER=$CHECK_SERVER"
fi

if [[ $RUN_PCIE_TEST == 1 ]]; then
  echo "=== [3b] 4-GPU PCIe AllReduce Test (test_pcie_hier.py on $GPU_DEVICES) ==="
  IFS=',' read -ra _pcie_gpus <<< "$GPU_DEVICES"
  if ((${#_pcie_gpus[@]} != 4)); then
    fail "PCIe AllReduce test" "needs exactly 4 GPUs in GPU_DEVICES, got '$GPU_DEVICES'"
  elif ! command -v docker >/dev/null 2>&1 || ! docker image inspect "$IMAGE" >/dev/null 2>&1; then
    fail "PCIe AllReduce test" "docker image $IMAGE is not available here (set IMAGE)"
  elif _busy=$(gpu_busy_reason "$GPU_DEVICES") && [[ -n $_busy && $GPU_TEST_FORCE != 1 ]]; then
    skip "PCIe AllReduce test" "$_busy; stop the server first or set GPU_TEST_FORCE=1"
  else
    [[ -z ${_busy:-} ]] || echo "  GPU_TEST_FORCE=1: running although $_busy"
    # Same device order as the server (scripts/run-hdlab.sh), so the ce-int8-hier pairs match
    PCIE_ENV=(-e CUDA_DEVICE_ORDER=PCI_BUS_ID)
    for _v in HDLAB_PCIE_AR_BUTTERFLY_MAX_ROWS HDLAB_PCIE_AR_BUTTERFLY_GRID HDLAB_PCIE_CE_FANOUT \
      HDLAB_PCIE_Q8_PINGPONG VLLM_PCIE_AR_LIBRARY VLLM_PCIE_AR_DIR; do
      if [[ -n ${!_v+x} ]]; then PCIE_ENV+=(-e "$_v=${!_v}"); fi
    done
    read -ra _pcie_args <<< "$PCIE_TEST_ARGS"
    _name="hdlab-verify-pcie-$$"
    TEST_CONTAINERS+=("$_name")
    rc=0
    docker run --rm --name "$_name" --gpus "\"device=$GPU_DEVICES\"" --ipc host --network host \
      "${PCIE_ENV[@]}" -v "$ROOT/tests:/tests:ro" \
      --entrypoint torchrun "$IMAGE" --nproc_per_node=4 --standalone /tests/test_pcie_hier.py \
      ${_pcie_args[@]+"${_pcie_args[@]}"} || rc=$?
    if ((rc == 0)); then
      pass "PCIe AllReduce test"
    else
      fail "PCIe AllReduce test" "test_pcie_hier.py exited with status $rc (see above)"
    fi
  fi
fi

# ---- Library checks (4, 5) ---------------------------------------------------------------

# locate_lib <override> <install path> <repo build path>
# Sets LIB_WHERE (host | exec | missing | none) and LIB_PATH. "missing" is an override that
# points nowhere; "none" means the library is simply not on this machine or in $CONTAINER.
locate_lib() {
  local override=$1 installed=$2 built=$3
  LIB_WHERE=none
  LIB_PATH=""
  if [[ -n $override ]]; then
    LIB_PATH=$override
    if [[ -f $override ]]; then LIB_WHERE=host; else LIB_WHERE=missing; fi
  elif [[ -f $installed ]]; then
    LIB_WHERE=host
    LIB_PATH=$installed
  elif [[ -f $built ]]; then
    LIB_WHERE=host
    LIB_PATH=$built
  elif container_running && docker exec "$CONTAINER" test -f "$installed" 2>/dev/null; then
    LIB_WHERE="exec"
    LIB_PATH=$installed
  fi
}

# Exports are read straight from the ELF dynamic symbol table, so the check also works on a
# machine that cannot load the library (no CUDA runtime). With --load the library must also
# dlopen, which is what the server does.
# usage: <lib> <--load|--no-load> <group>=<sym>,<sym>... [...]   ("?" before a group = optional)
py_exports() {
  cat <<'PY'
import ctypes, struct, sys

def dynsyms(path):
    data = open(path, "rb").read()
    if data[:4] != b"\x7fELF" or data[4] != 2 or data[5] != 1:
        raise ValueError("not a little-endian ELF64 file")
    (e_shoff,) = struct.unpack_from("<Q", data, 0x28)
    e_shentsize, e_shnum = struct.unpack_from("<HH", data, 0x3A)
    found, seen = set(), False
    for i in range(e_shnum):
        sh = e_shoff + i * e_shentsize
        (sh_type,) = struct.unpack_from("<I", data, sh + 4)
        if sh_type != 11:  # SHT_DYNSYM
            continue
        seen = True
        sh_offset, sh_size, sh_link = struct.unpack_from("<QQI", data, sh + 0x18)
        (sh_entsize,) = struct.unpack_from("<Q", data, sh + 0x38)
        (str_off,) = struct.unpack_from("<Q", data, e_shoff + sh_link * e_shentsize + 0x18)
        for off in range(sh_offset, sh_offset + sh_size, sh_entsize or 24):
            st_name, st_info, _, st_shndx = struct.unpack_from("<IBBH", data, off)
            if st_shndx == 0 or (st_info & 0xF) not in (2, 10):  # undefined / not a function
                continue
            end = data.index(b"\0", str_off + st_name)
            found.add(data[str_off + st_name:end].decode())
    if not seen:
        raise ValueError("no dynamic symbol table")
    return found

path, load = sys.argv[1], sys.argv[2] == "--load"
try:
    exported = dynsyms(path)
except Exception as e:
    print(f"    cannot read exports of {path}: {e}")
    sys.exit(1)
bad = False
for spec in sys.argv[3:]:
    group, names = spec.split("=", 1)
    optional = group.startswith("?")
    group = group.lstrip("?")
    names = names.split(",")
    missing = [n for n in names if n not in exported]
    if not missing:
        print(f"    {group}: {len(names)} export(s) present")
    elif optional:
        print(f"    {group}: not in this build (optional): {', '.join(missing)}")
    else:
        bad = True
        print(f"    {group}: MISSING {', '.join(missing)}")
if load:
    try:
        ctypes.CDLL(path)
        print("    dlopen: ok")
    except OSError as e:
        bad = True
        print(f"    dlopen: FAILED {e}")
sys.exit(1 if bad else 0)
PY
}

# GPU test of libsm80_kernels.so. Exit 0 = pass, 1 = fail, 77 = cannot run here (no CUDA).
#  * mqa_sm80 Top-K: the K=512 selection must equal a stable descending sort, i.e. ties at the
#    threshold go to the lowest column index, the output is ascending and -1 padded.
#  * mqa_sm80 FP8: all 256 E4M3FN codes decode to the exact BF16 value.
#  * mxfp8_sm80 / mhc_sm80: sm80_aligned_sm_count and hdlab_mhc_init answer on device 0.
# HDLAB_VERIFY_DEVICE=cpu runs the same comparisons against a CPU build of the same C API
# (used to check this script itself; the kernels are CUDA only).
py_sm80_gpu() {
  cat <<'PY'
import ctypes, os, sys
try:
    import torch
except Exception as e:
    print(f"    torch is not importable here: {e}")
    sys.exit(77)
dev = torch.device(os.environ.get("HDLAB_VERIFY_DEVICE", "cuda:0"))
if dev.type == "cuda" and not torch.cuda.is_available():
    print("    no CUDA device is visible here")
    sys.exit(77)
lib = ctypes.CDLL(sys.argv[1])
P, I = ctypes.c_void_p, ctypes.c_int
bad = []

def stream():
    return torch.cuda.current_stream(dev).cuda_stream if dev.type == "cuda" else None

def sync():
    if dev.type == "cuda":
        torch.cuda.synchronize(dev)

# ---- Top-K tie-break -------------------------------------------------------------------
lib.hdlab_topk_per_row_sm80.argtypes = [P, P, P, P, I, I, I, I, P]
lib.hdlab_topk_per_row_sm80.restype = I
K, N = 512, 4096
g = torch.Generator().manual_seed(1234)

def topk(x, ke):
    m = x.shape[0]
    ks = torch.zeros(m, dtype=torch.int32, device=dev)
    ke_t = torch.full((m,), ke, dtype=torch.int32, device=dev)
    out = torch.full((m, K), -7, dtype=torch.int32, device=dev)
    rc = lib.hdlab_topk_per_row_sm80(x.data_ptr(), ks.data_ptr(), ke_t.data_ptr(),
                                     out.data_ptr(), m, x.shape[1], x.stride(0), K, stream())
    sync()
    return rc, out.cpu()

def reference(x, ke):
    xc = x[:, :ke].cpu()
    if ke <= K:  # every (finite) column is selected, then -1 padding
        row = torch.cat([torch.arange(ke), torch.full((K - ke,), -1)]).int()
        return row.expand(xc.shape[0], K)
    order = torch.sort(xc, dim=1, descending=True, stable=True).indices[:, :K]
    return torch.sort(order, dim=1).values.int()

cases = {
    "8 distinct values (heavy ties)": lambda m: torch.randint(0, 8, (m, N), generator=g).float(),
    "all columns equal": lambda m: torch.full((m, N), 0.25),
    "signed zeros": lambda m: torch.randint(-1, 2, (m, N), generator=g).float()
    * torch.where(torch.rand(m, N, generator=g) < 0.5, -1.0, 1.0),
    "no ties": lambda m: torch.randn(m, N, generator=g),
    "ties only at the threshold": lambda m: torch.cat(
        [torch.rand(m, 400, generator=g) + 2.0, torch.ones(m, N - 400)], dim=1),
}
for m in (48, 640):  # both launch configurations (M <= 512 and M > 512)
    for name, make in cases.items():
        x = make(m).to(dev).contiguous()
        for ke in (N, 300):
            rc, out = topk(x, ke)
            ref = reference(x, ke)
            rows = int((out != ref).any(dim=1).sum())
            if rc != 0 or rows:
                bad.append(f"topk[{name}, M={m}, len={ke}]: rc={rc}, {rows} row(s) differ")
print(f"    mqa_sm80 Top-K tie-break: {len(cases) * 4} comparisons vs a stable sort")

# ---- FP8 E4M3FN -> BF16 ----------------------------------------------------------------
lib.hdlab_fp8_e4m3_to_bf16.argtypes = [P, P, ctypes.c_int64, P]
lib.hdlab_fp8_e4m3_to_bf16.restype = I
codes = torch.arange(256, dtype=torch.uint8).repeat(16).to(dev)
dst = torch.zeros(codes.numel(), dtype=torch.bfloat16, device=dev)
rc = lib.hdlab_fp8_e4m3_to_bf16(codes.data_ptr(), dst.data_ptr(), codes.numel(), stream())
sync()

def e4m3(b):
    sign = -1.0 if b & 0x80 else 1.0
    body, exp, mant = b & 0x7F, (b >> 3) & 0xF, b & 0x7
    if body == 0x7F:
        return float("nan")
    if exp == 0:
        return sign * mant * 2.0 ** -9
    return sign * (1.0 + mant / 8.0) * 2.0 ** (exp - 7)

want = torch.tensor([e4m3(b) for b in range(256)] * 16, dtype=torch.float32)
got = dst.float().cpu()
same = (got == want) & (torch.signbit(got) == torch.signbit(want)) | (got.isnan() & want.isnan())
if rc != 0 or not bool(same.all()):
    bad.append(f"fp8_e4m3_to_bf16: rc={rc}, {int((~same).sum())} of {same.numel()} values differ")
print("    mqa_sm80 FP8 E4M3FN -> BF16: all 256 codes compared")

# ---- device queries ----------------------------------------------------------------------
if dev.type == "cuda":
    lib.sm80_aligned_sm_count.argtypes = [I]
    lib.sm80_aligned_sm_count.restype = I
    sms = lib.sm80_aligned_sm_count(dev.index or 0)
    if sms <= 0:
        bad.append(f"sm80_aligned_sm_count returned {sms}")
    print(f"    mxfp8_sm80 sm80_aligned_sm_count: {sms}")
    lib.hdlab_mhc_init.argtypes = [I]
    lib.hdlab_mhc_init.restype = I
    rc = lib.hdlab_mhc_init(dev.index or 0)
    if rc != 0:
        bad.append(f"hdlab_mhc_init returned {rc}")
    print(f"    mhc_sm80 hdlab_mhc_init: rc={rc}")
for b in bad:
    print(f"    FAILED {b}")
sys.exit(1 if bad else 0)
PY
}

# io_uring round trip through libengram_nvme.so on a scratch file; no GPU involved.
# Exit 0 = pass, 1 = fail, 77 = the reader cannot be opened here (io_uring or O_DIRECT missing).
py_engram_io() {
  cat <<'PY'
import ctypes, errno, os, random, sys, tempfile
C = ctypes
lib = C.CDLL(sys.argv[1])
workdir = sys.argv[2] or None
ULL = C.c_ulonglong
lib.es_open_v3.restype = C.c_void_p
lib.es_open_v3.argtypes = [C.c_char_p, ULL, ULL, ULL, C.c_int, C.POINTER(ULL), C.POINTER(ULL),
                           C.c_int, C.c_uint, C.c_uint, C.c_uint, C.c_int]
lib.es_read_sync_i32.restype = C.c_int
lib.es_read_sync_i32.argtypes = [C.c_void_p, C.c_int, C.c_void_p, C.c_size_t, C.c_size_t,
                                 C.c_size_t, C.c_void_p]
for name in ("es_last_rc_v2", "es_clear_last_rc_v2"):
    getattr(lib, name).restype = C.c_int
    getattr(lib, name).argtypes = [C.c_void_p]
lib.es_close_v2.restype = None
lib.es_close_v2.argtypes = [C.c_void_p]

bad = []
if lib.es_last_rc_v2(None) != 0:
    bad.append("es_last_rc_v2(NULL) != 0")

ROWS, WOFF, REC = 20000, 2 * 4096 + 123, 264
SOFF = WOFF + ROWS * 256 + 57
rnd = random.Random(7)
values, scales = os.urandom(ROWS * 256), os.urandom(ROWS * 8)
fd, path = tempfile.mkstemp(prefix="engram_verify_", suffix=".bin", dir=workdir)
readers = []

def open_reader(claim_rows, scale_in_ram):
    lo, hi = (ULL * 1)(0), (ULL * 1)(claim_rows)
    r = lib.es_open_v3(path.encode(), WOFF, SOFF, claim_rows, 1, lo, hi, scale_in_ram, 0, 32,
                       4096, -1)
    if r:
        readers.append(r)
    return r

def read(reader, ids, heads):
    toks = len(ids) // heads
    arr = (C.c_int32 * len(ids))(*ids)
    dst = (C.c_ubyte * (len(ids) * REC))()
    return lib.es_read_sync_i32(reader, 0, arr, toks, heads, heads, dst), bytes(dst)

try:
    with os.fdopen(fd, "wb") as f:
        f.write(b"\xEE" * WOFF + values + b"\xDD" * 57 + scales)
        f.flush()
        os.fsync(f.fileno())
    r = open_reader(ROWS, 1)
    if not r:
        print(f"    es_open_v3 returned NULL: io_uring is not allowed here (seccomp) or "
              f"{os.path.dirname(path)} has no O_DIRECT; set ENGRAM_TEST_DIR to a disk-backed dir")
        sys.exit(77)
    ids = [rnd.randrange(ROWS) for _ in range(64 * 4)]
    ids[5], ids[17] = -1, ROWS + 9  # out of range -> zero rows
    rc, got = read(r, ids, 4)
    wrong = 0
    for i, g in enumerate(ids):
        want = bytes(REC) if not 0 <= g < ROWS else (
            values[g * 256:(g + 1) * 256] + scales[g * 8:(g + 1) * 8])
        wrong += got[i * REC:(i + 1) * REC] != want
    if rc != 0 or wrong:
        bad.append(f"read: rc={rc}, {wrong} of {len(ids)} records differ")
    if lib.es_last_rc_v2(r) != 0:
        bad.append(f"es_last_rc_v2 = {lib.es_last_rc_v2(r)} after a good read")
    print(f"    read round trip: {len(ids)} records compared")
    if hasattr(lib, "es_io_info_v2"):
        info = (ULL * 4)()
        lib.es_io_info_v2.argtypes = [C.c_void_p, C.POINTER(ULL)]
        lib.es_io_info_v2.restype = None
        lib.es_io_info_v2(r, info)
        print(f"    io path: read_fixed={'on' if info[0] & 1 else 'off'} "
              f"fixed_file={'on' if info[0] & 2 else 'off'} cq_batch={info[1]}")

    # A read that cannot be satisfied must fail and stay visible in es_last_rc_v2.
    e = open_reader(ROWS * 4, 0)
    if not e:
        bad.append("second es_open_v3 returned NULL")
    else:
        rc, got = read(e, [ROWS * 3 + 1] * 4, 4)
        last = lib.es_last_rc_v2(e)
        if rc != -errno.EIO or last != -errno.EIO:
            bad.append(f"read past EOF: rc={rc}, es_last_rc_v2={last} (want {-errno.EIO})")
        cleared = lib.es_clear_last_rc_v2(e)
        if cleared != -errno.EIO or lib.es_last_rc_v2(e) != 0:
            bad.append(f"es_clear_last_rc_v2={cleared}, then es_last_rc_v2={lib.es_last_rc_v2(e)}")
        print(f"    failed read is reported: rc={rc}, es_last_rc_v2={last}")
finally:
    for h in readers:
        lib.es_close_v2(h)
    try:
        os.unlink(path)
    except OSError:
        pass
for b in bad:
    print(f"    FAILED {b}")
sys.exit(1 if bad else 0)
PY
}

# Turns a run_py exit status into PASS / SKIPPED / FAIL for check "$1".
judge() {
  case $2 in
    0) pass "$1" ;;
    77) skip "$1" "$3" ;;
    *) fail "$1" "see the lines above" ;;
  esac
}

# The server loads a library from its install path; a build in the tree may have been made
# on a machine that cannot load it, so only the exports are checked there.
load_flag() {
  if [[ $LIB_WHERE == exec || $LIB_PATH == /opt/* ]]; then echo --load; else echo --no-load; fi
}

echo "=== [4/6] SM80 Kernels Library ==="
locate_lib "$SM80_KERNELS_LIB" /opt/sm80-kernels/libsm80_kernels.so \
  "$ROOT/extensions/sm80_kernels/libsm80_kernels.so"
case $LIB_WHERE in
  none) skip "libsm80_kernels.so" "not found here or in container '$CONTAINER' (set SM80_KERNELS_LIB)" ;;
  missing) fail "libsm80_kernels.so" "SM80_KERNELS_LIB=$LIB_PATH is not a file" ;;
  *)
    echo "  library: $LIB_PATH ($([[ $LIB_WHERE == exec ]] && echo "in container $CONTAINER" || echo "local"))"
    rc=0
    run_py "$LIB_WHERE" py_exports "$LIB_PATH" "$(load_flag)" \
      kv_dequant_sm80=hdlab_dequantize_gather_k_sm80 \
      mla_sm80=hdlab_sparse_mla_prefill_h16_d512 \
      mqa_sm80=hdlab_topk_per_row_sm80,hdlab_mqa_logits_tc_h32_d128,hdlab_fp8_e4m3_to_bf16 \
      mxfp8_sm80=sm80_marlin_mxfp8_unrepack_dequant_bf16,sm80_aligned_sm_count \
      mhc_sm80=hdlab_mhc_init,hdlab_mhc_post_collapse_rmsnorm,hdlab_mhc_mix_gemm_cublas,hdlab_mhc_mix_gemm_splitk,hdlab_mhc_sinkhorn_24 \
      "?mxfp4_moe_sm80=sm80_mxfp4_moe_gemm,sm80_mxfp4_moe_w13_swiglu" || rc=$?
    judge "libsm80_kernels.so exports" "$rc" ""
    _busy=""
    _sm80_gpu_id='^([0-9]+|GPU-[A-Za-z0-9-]+|MIG-[A-Za-z0-9/-]+)$'
    if [[ $RUN_SM80_KERNEL_TEST == 1 && $SM80_TEST_GPU =~ $_sm80_gpu_id &&
      ( $LIB_WHERE != host || ${HDLAB_VERIFY_DEVICE:-} != cpu ) ]]; then
      _busy=$(gpu_busy_reason "$SM80_TEST_GPU")
    fi
    if [[ $RUN_SM80_KERNEL_TEST != 1 ]]; then
      skip "sm80_kernels GPU test (Top-K tie-break)" "set RUN_SM80_KERNEL_TEST=1 (needs a free GPU)"
    elif [[ ! $SM80_TEST_GPU =~ $_sm80_gpu_id ]]; then
      fail "sm80_kernels GPU test (Top-K tie-break)" "SM80_TEST_GPU must select one GPU by index or UUID"
    elif [[ -n $_busy && $GPU_TEST_FORCE != 1 ]]; then
      skip "sm80_kernels GPU test (Top-K tie-break)" \
        "$_busy; pick a free GPU with SM80_TEST_GPU, stop the server, or set GPU_TEST_FORCE=1"
    elif [[ $LIB_WHERE == host ]]; then
      # The serving container has no VRAM to spare: a local library runs here, an installed
      # one in a fresh container from $IMAGE on SM80_TEST_GPU.
      rc=0
      CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES="$SM80_TEST_GPU" \
        run_py host py_sm80_gpu "$LIB_PATH" || rc=$?
      judge "sm80_kernels GPU test (Top-K tie-break)" "$rc" "no CUDA device or torch where the test ran"
    elif ! docker image inspect "$IMAGE" >/dev/null 2>&1; then
      fail "sm80_kernels GPU test (Top-K tie-break)" "docker image $IMAGE is not available here (set IMAGE)"
    else
      rc=0
      run_py image py_sm80_gpu "$LIB_PATH" || rc=$?
      judge "sm80_kernels GPU test (Top-K tie-break)" "$rc" "no CUDA device or torch where the test ran"
    fi
    ;;
esac

echo "=== [5/6] Engram NVMe Library ==="
locate_lib "$ENGRAM_NVME_LIB" /opt/engram-nvme/libengram_nvme.so \
  "$ROOT/extensions/engram_nvme/libengram_nvme.so"
case $LIB_WHERE in
  none) skip "libengram_nvme.so" "not found here or in container '$CONTAINER' (set ENGRAM_NVME_LIB)" ;;
  missing) fail "libengram_nvme.so" "ENGRAM_NVME_LIB=$LIB_PATH is not a file" ;;
  *)
    echo "  library: $LIB_PATH ($([[ $LIB_WHERE == exec ]] && echo "in container $CONTAINER" || echo "local"))"
    rc=0
    run_py "$LIB_WHERE" py_exports "$LIB_PATH" "$(load_flag)" \
      error_reporting=es_last_rc_v2,es_clear_last_rc_v2,es_last_error_v2,es_host_ctx_last_rc \
      reader=es_open_v3,es_read_sync_i32,es_stats_v2,es_close_v2 \
      host_nodes=es_make_ctx,es_free_ctx,es_launch_host_cb,es_make_ram_ctx,es_free_ram_ctx,es_launch_ram_cb \
      "?prefetch=es_prefetch_i32,es_launch_prefetch_cb" \
      "?io_info=es_io_info_v2" || rc=$?
    judge "libengram_nvme.so exports" "$rc" ""
    if [[ $rc != 0 ]]; then
      skip "engram_nvme io_uring round trip" "the library does not have the expected exports"
    elif [[ $RUN_ENGRAM_IO_TEST != 1 ]]; then
      skip "engram_nvme io_uring round trip" "RUN_ENGRAM_IO_TEST=$RUN_ENGRAM_IO_TEST"
    else
      rc=0
      run_py "$LIB_WHERE" py_engram_io "$LIB_PATH" "$ENGRAM_TEST_DIR" || rc=$?
      judge "engram_nvme io_uring round trip" "$rc" "the reader could not be opened where the test ran"
    fi
    ;;
esac

# ---- Xid check (6) -----------------------------------------------------------------------
# The kernel log is the only place Xid events are recorded. Reading it needs root or
# kernel.dmesg_restrict=0, and it is usually denied inside a container. If it cannot be read,
# or this machine does not run the NVIDIA driver at all, the check is SKIPPED.
echo "=== [6/6] GPU Xid Health Check ==="
KLOG=$(mktemp)
xid_src=""
xid_why="no dmesg or journalctl on this machine"
if [[ -n $XID_LOG_CMD ]]; then
  if bash -o pipefail -c "$XID_LOG_CMD" >"$KLOG" 2>"$KLOG.err"; then
    xid_src=$XID_LOG_CMD
  else
    xid_why="XID_LOG_CMD failed: $(head -n 1 "$KLOG.err")"
  fi
else
  if command -v dmesg >/dev/null 2>&1; then
    if dmesg >"$KLOG" 2>"$KLOG.err"; then
      xid_src=dmesg
    else
      xid_why=$(head -n 1 "$KLOG.err")
      xid_why=${xid_why:-dmesg failed}
    fi
  fi
  # journalctl exits 0 and prints nothing when it may not read the kernel journal.
  if [[ -z $xid_src ]] && command -v journalctl >/dev/null 2>&1 &&
    journalctl -k -b --no-pager -q >"$KLOG" 2>/dev/null && [[ -s $KLOG ]]; then
    xid_src="journalctl -k -b"
  fi
fi

if [[ -z $xid_src ]]; then
  if [[ -n $XID_LOG_CMD ]]; then
    fail "Xid" "$xid_why"
  else
    skip "Xid" "kernel log is not readable ($xid_why); run as root or set XID_LOG_CMD='sudo dmesg'"
  fi
elif [[ ! -s $KLOG ]]; then
  skip "Xid" "'$xid_src' returned an empty kernel log, which proves nothing"
elif [[ ! -e /proc/driver/nvidia/version ]] && ! grep -q "NVRM" "$KLOG"; then
  skip "Xid" "no NVIDIA driver on this machine; run the check on the GPU host"
else
  xids=$(grep -c "NVRM: Xid" "$KLOG" || true)
  if ! [[ $xids =~ ^[0-9]+$ && $XID_BASELINE =~ ^[0-9]+$ ]]; then
    fail "Xid" "could not count Xid lines (count='$xids', XID_BASELINE='$XID_BASELINE')"
  elif ((10#$xids > 10#$XID_BASELINE)); then
    grep "NVRM: Xid" "$KLOG" | tail -n 20 | sed 's/^/    /' >&2
    fail "Xid" "$xids NVRM Xid line(s) in '$xid_src' (allowed: $XID_BASELINE)"
  else
    pass "Xid" "$xids NVRM Xid line(s) in '$xid_src', allowed: $XID_BASELINE"
  fi
fi

# ---- Summary -----------------------------------------------------------------------------
echo "=== Summary ==="
if ((${#WARNED[@]})); then
  echo "WARNINGS (do not change the exit status): ${#WARNED[@]}"
  printf '  - %s\n' "${WARNED[@]}"
fi
if ((${#SKIPPED[@]})); then
  echo "SKIPPED (not verified): ${#SKIPPED[@]}"
  printf '  - %s\n' "${SKIPPED[@]}"
fi
if ((${#FAILED[@]})); then
  echo "VERIFICATION FAILED: ${#FAILED[@]} check(s)" >&2
  printf '  - %s\n' "${FAILED[@]}" >&2
  exit 1
fi
if ((${#SKIPPED[@]})); then
  if [[ $STRICT == 1 ]]; then
    echo "VERIFICATION FAILED: STRICT=1 and ${#SKIPPED[@]} check(s) were skipped" >&2
    exit 1
  fi
  echo "NO CHECK FAILED; ${#SKIPPED[@]} SKIPPED AND NOT VERIFIED (see above)"
else
  echo "ALL CHECKS PASSED"
fi
