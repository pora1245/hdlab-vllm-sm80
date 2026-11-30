#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# HDLAB — Modular Generic Launcher for vLLM PCIe Multi-GPU & Host RAM Tiering
#
# Pick only the modules matching your hardware:
#   Module 1 (Engram):    HDLAB_ENGRAM_MODE=ram|hybrid|balanced|nvme-cache|nvme
#   Module 2 (PCIe AR):   HDLAB_PCIE_AR_IMPL=auto|off|ce-int8|ce-int8-hier
#                         HDLAB_PCIE_AR_BUTTERFLY_MAX_ROWS=0..8 (opt-in 2-hop butterfly for M <= N; 0 = off)
#   Module 3 (CPU KV):    HDLAB_KV_OFFLOADING_SIZE=0|auto|<GiB>
#   Module 4 (Adaptive):  HDLAB_ADAPTIVE_VERIFICATION=true|false, HDLAB_ADAPTIVE_FASTPATH=1|0
#   Module 5 (Prefill):   HDLAB_PREFILL_CED_MODE=exact|fast|off (default: exact)
#
# Examples:
#   # Auto-detect PCIe/NVLink topology + hybrid Engram + adaptive verification:
#   MODEL_DIR=/path/to/model HDLAB_ENGRAM_MODE=hybrid HDLAB_PCIE_AR_IMPL=auto ./scripts/run-hdlab.sh
#
#   # Dual-PEX (PXB) PCIe server (explicit 2-stage hierarchical ce-int8-hier):
#   MODEL_DIR=/path/to/model HDLAB_ENGRAM_MODE=hybrid HDLAB_PCIE_AR_IMPL=ce-int8-hier ./scripts/run-hdlab.sh
#
#   # NVLink SXM server with 64 GB RAM (disable PCIe AR, pure NVMe Engram):
#   MODEL_DIR=/path/to/model HDLAB_ENGRAM_MODE=nvme HDLAB_PCIE_AR_IMPL=off ./scripts/run-hdlab.sh
set -euo pipefail

IMAGE=${IMAGE:-hdlab:v8}
NAME=${NAME:-hdlab-serve}
MODEL_DIR=${MODEL_DIR:-}
MODEL_CONTAINER_DIR=/models/model
SERVED_NAME=${SERVED_NAME:-deepseek-v4.1-flash}
HOST=${HOST:-127.0.0.1}
PORT=${PORT:-8000}
CACHE_DIR=${CACHE_DIR:-$HOME/.cache/hdlab}
GPU_DEVICES=${GPU_DEVICES:-0,1,2,3}

# Workload / memory settings
MAX_MODEL_LEN=${MAX_MODEL_LEN:-131072}
MAX_NUM_SEQS=${MAX_NUM_SEQS:-32}
MAX_NUM_BATCHED_TOKENS=${MAX_NUM_BATCHED_TOKENS:-3072}
KV_CACHE_MEMORY=${KV_CACHE_MEMORY:-1200000000}
SPEC_TOKENS=${SPEC_TOKENS:-5}
ADAPTIVE_VERIFICATION=${HDLAB_ADAPTIVE_VERIFICATION:-true}

# Module 1: 5-Mode Engram Offloading
ENGRAM_MODE=${HDLAB_ENGRAM_MODE:-hybrid}
ENGRAM_CACHE_MB=${HDLAB_ENGRAM_CACHE_MB:-}
ENGRAM_INTERLEAVE=${HDLAB_ENGRAM_INTERLEAVE:-auto}
ENGRAM_RAM_HOST_GATHER=${HDLAB_ENGRAM_RAM_HOST_GATHER:-1}
ENGRAM_QD=${HDLAB_ENGRAM_QD:-256}

# Module 2: PCIe AllReduce ("auto" detects NVLink -> off, 2+2 PXB -> ce-int8-hier, else ce-int8)
PCIE_AR_IMPL=${HDLAB_PCIE_AR_IMPL:-auto}
PCIE_AR_MIN_ROWS=${HDLAB_PCIE_AR_MIN_ROWS:-24}
PCIE_AR_MAX_ROWS=${HDLAB_PCIE_AR_MAX_ROWS:-}

# Module 3: CPU RAM KV Cache Offloading (0 | auto | <GiB>; default auto prevents OOM on 128 GiB hosts)
KV_OFFLOADING_SIZE=${HDLAB_KV_OFFLOADING_SIZE:-auto}
KV_OFFLOADING_BACKEND=${HDLAB_KV_OFFLOADING_BACKEND:-native}

# Asymmetric-SM EPLB weighting (auto | on | off)
#   auto: set HDLAB_SM_WEIGHTED_EPLB=1 only; without --enable-eplb nothing is rebalanced
#   on:   also pass --enable-eplb with bounded synchronous swaps over torch_gloo (PCIe-safe).
#         window 1000 / interval 4000 keeps the ~0.3 s swap stall near 0.1% of c=32 time.
#         vLLM starts the step counter at 3/4 of the interval and startup dummy runs
#         advance it, so read the first rebalance time from the "Rearranging experts" log.
#         HDLAB_EPLB_KEEP_FUSED_ROUTER=1 (default) keeps the fused SM80 router by folding
#         the placement into expert_map; 0 restores the physical-id router path.
#         SM weighting assumes SM-bound MoE. If decode MoE measures HBM-bound, set
#         HDLAB_SM_WEIGHTED_EPLB=0 (equal rank capacity).
#   off:  disable SM-weighted EPLB
SM_EPLB=${HDLAB_SM_EPLB:-auto}

# Optional NUMA / CPU affinity
CPUSET_CPUS=${CPUSET_CPUS:-}
CPUSET_MEMS=${CPUSET_MEMS:-}
MEM_LIMIT=${MEM_LIMIT:-}

die() { echo "run-hdlab: $*" >&2; exit 1; }

detect_pcie_ar_impl() {
  local gpus="$1"
  if ! command -v nvidia-smi >/dev/null 2>&1; then
    echo "ce-int8"
    return
  fi
  python3 - "$gpus" <<'PY' 2>/dev/null || echo "ce-int8"
import re, subprocess, sys
gpus = [int(x) for x in sys.argv[1].split(",") if x.strip().isdigit()]
if len(gpus) < 2:
    print("off")
    sys.exit(0)
out = subprocess.check_output(["nvidia-smi", "topo", "-m"], text=True, stderr=subprocess.DEVNULL)
# Strip ANSI escape codes
out = re.sub(r"\x1b\[[0-9;]*m", "", out)
rows = {}
header_cols = []
for line in out.splitlines():
    parts = line.split()
    if not parts:
        continue
    if parts[0].startswith("GPU") and not header_cols and all(re.fullmatch(r"GPU\d+", p) for p in parts[:2]):
        header_cols = [p for p in parts if re.fullmatch(r"GPU\d+", p)]
        continue
    m = re.match(r"^GPU(\d+)$", parts[0])
    if m and header_cols:
        idx = int(m.group(1))
        vals = parts[1 : 1 + len(header_cols)]
        rows[idx] = {int(h[3:]): v for h, v in zip(header_cols, vals)}

pairs = []
for i in range(len(gpus)):
    for j in range(i + 1, len(gpus)):
        v = rows.get(gpus[i], {}).get(gpus[j], "")
        if v:
            pairs.append((gpus[i], gpus[j], v))

if not pairs:
    print("ce-int8")
    sys.exit(0)

# Any NVLink interconnect among selected GPUs -> disable PCIe custom AR (use NCCL)
if any(v.startswith("NV") for _, _, v in pairs):
    print("off")
    sys.exit(0)

# Dual-PEX 2+2 topology: fast PIX/PXB pairs must match pcie.cu fixed (0,1) and (2,3) grouping
if len(gpus) == 4:
    fast = [p for p in pairs if p[2] in ("PIX", "PXB")]
    slow = [p for p in pairs if p[2] in ("PHB", "NODE", "SYS")]
    if len(fast) == 2 and len(slow) == 4:
        fast_pairs = {(min(p[0], p[1]), max(p[0], p[1])) for p in fast}
        expected = {
            (min(gpus[0], gpus[1]), max(gpus[0], gpus[1])),
            (min(gpus[2], gpus[3]), max(gpus[2], gpus[3])),
        }
        if fast_pairs == expected:
            print("ce-int8-hier")
            sys.exit(0)

print("ce-int8")
PY
}

[[ -n $MODEL_DIR && -d $MODEL_DIR ]] || die "Set MODEL_DIR to a valid checkpoint directory"
case $ENGRAM_MODE in
  ram|hybrid|balanced|nvme-cache|nvme) ;;
  *) die "HDLAB_ENGRAM_MODE must be one of: ram, hybrid, balanced, nvme-cache, nvme" ;;
esac
case $ADAPTIVE_VERIFICATION in
  true|false) ;;
  *) die "HDLAB_ADAPTIVE_VERIFICATION must be true or false" ;;
esac
case $SM_EPLB in
  auto|on|off) ;;
  *) die "HDLAB_SM_EPLB must be one of: auto, on, off" ;;
esac

# Probe compiled image capabilities (/opt/hdlab-capabilities.env) for any unset HDLAB_CAP_* var
if [[ -z ${HDLAB_CAP_KV_OFFLOAD+x} || -z ${HDLAB_CAP_PCIE_AR+x} || -z ${HDLAB_CAP_ENGRAM+x} || -z ${HDLAB_CAP_ADAPTIVE_VERIFY+x} || -z ${HDLAB_CAP_SM80_KERNELS+x} ]]; then
  if command -v docker >/dev/null 2>&1 && docker image inspect "$IMAGE" >/dev/null 2>&1; then
    _caps=$(docker run --rm --entrypoint cat "$IMAGE" /opt/hdlab-capabilities.env 2>/dev/null || true)
    while IFS='=' read -r _k _v; do
      case $_k in
        HDLAB_CAP_*)
          if [[ -z ${!_k+x} ]]; then
            printf -v "$_k" '%s' "$_v"
          fi
          ;;
      esac
    done <<< "$_caps"
  fi
fi
HDLAB_CAP_ENGRAM=${HDLAB_CAP_ENGRAM:-1}
HDLAB_CAP_PCIE_AR=${HDLAB_CAP_PCIE_AR:-1}
HDLAB_CAP_ADAPTIVE_VERIFY=${HDLAB_CAP_ADAPTIVE_VERIFY:-1}
HDLAB_CAP_SM80_KERNELS=${HDLAB_CAP_SM80_KERNELS:-1}
HDLAB_CAP_KV_OFFLOAD=${HDLAB_CAP_KV_OFFLOAD:-1}

if [[ $HDLAB_CAP_KV_OFFLOAD == 0 ]]; then
  if [[ $KV_OFFLOADING_SIZE != 0 && $KV_OFFLOADING_SIZE != auto ]]; then
    echo "run-hdlab: WARN: $IMAGE built with ENABLE_KV_OFFLOAD_DSV41=0; forcing KV_OFFLOADING_SIZE=0" >&2
  fi
  KV_OFFLOADING_SIZE=0
fi
if [[ $HDLAB_CAP_ADAPTIVE_VERIFY == 0 ]]; then
  ADAPTIVE_VERIFICATION=false
fi
if [[ $HDLAB_CAP_PCIE_AR == 0 ]]; then
  PCIE_AR_IMPL=off
fi

if [[ -z ${TP_SIZE:-} ]]; then
  if [[ $GPU_DEVICES =~ ^[0-9]+(,[0-9]+)*$ ]]; then
    IFS=',' read -ra _GPU_ARR <<< "$GPU_DEVICES"
    TP_SIZE=${#_GPU_ARR[@]}
  else
    TP_SIZE=4
  fi
fi
(( TP_SIZE >= 1 )) || die "TP_SIZE must be >= 1"

if [[ $PCIE_AR_IMPL == auto ]]; then
  PCIE_AR_IMPL=$(detect_pcie_ar_impl "$GPU_DEVICES")
fi
case $PCIE_AR_IMPL in
  off|none|""|ce|ce-int8|ce-fp8|ce-int8-hier|v2-push|v2-push-warp|v2-push-pairs) ;;
  *) die "Unsupported HDLAB_PCIE_AR_IMPL=$PCIE_AR_IMPL" ;;
esac
if [[ -z $PCIE_AR_MAX_ROWS ]]; then
  if [[ $PCIE_AR_IMPL == ce-int8 || $PCIE_AR_IMPL == ce-fp8 ]]; then
    PCIE_AR_MAX_ROWS=3072
  else
    PCIE_AR_MAX_ROWS=256
  fi
fi

# Resolve auto CPU KV cache size safely from host available RAM and Engram mode
if [[ $KV_OFFLOADING_SIZE == auto ]]; then
  avail_gib=$(awk "/MemAvailable:/ {printf \"%d\", \$2/1048576}" /proc/meminfo 2>/dev/null || echo 0)
  case $ENGRAM_MODE in
    ram)        engram_est=195 ;;
    hybrid)     engram_est=115 ;;
    balanced)   engram_est=95 ;;
    nvme-cache) engram_est=65 ;;
    nvme)       engram_est=58 ;;
  esac
  headroom=$(( avail_gib - engram_est - 24 ))
  if (( headroom >= 64 )); then
    KV_OFFLOADING_SIZE=64
  elif (( headroom >= 16 )); then
    KV_OFFLOADING_SIZE=$(( (headroom / 8) * 8 ))
  else
    KV_OFFLOADING_SIZE=0
  fi
fi

ENVS=(
  -e CUDA_DEVICE_ORDER=PCI_BUS_ID
  -e NVIDIA_DRIVER_CAPABILITIES=compute,utility
  -e HF_HUB_OFFLINE=1
  -e VLLM_NO_USAGE_STATS=1
  -e DO_NOT_TRACK=1
  -e VLLM_WORKER_MULTIPROC_METHOD=spawn
  -e VLLM_SPARSE_INDEXER_MAX_LOGITS_MB="${VLLM_SPARSE_INDEXER_MAX_LOGITS_MB:-128}"
  -e PYTORCH_CUDA_ALLOC_CONF=expandable_segments:False
  -e NCCL_IB_DISABLE=1
  -e NCCL_P2P_LEVEL="${NCCL_P2P_LEVEL:-PHB}"
  -e NCCL_CUMEM_ENABLE="${NCCL_CUMEM_ENABLE:-0}"
  -e NCCL_PROTO="${NCCL_PROTO:-Simple}"
  -e NCCL_BUFFSIZE="${NCCL_BUFFSIZE:-4194304}"
  -e NCCL_MAX_NCHANNELS="${NCCL_MAX_NCHANNELS:-2}"
  -e CUDA_MODULE_LOADING="${CUDA_MODULE_LOADING:-LAZY}"
  -e PYTHONUNBUFFERED=1
  -e TMPDIR=/root/.cache/tmp
  -e TRITON_CACHE_DIR="${TRITON_CACHE_DIR:-/root/.cache/triton}"
  # SM80+ Sparse MLA Split-K, Fused mHC, v7 SM80 Kernels, and Long-Context VRAM headroom
  -e VLLM_DSV41_DECODE_SPLITK="${VLLM_DSV41_DECODE_SPLITK:-1}"
  -e DSV41_PREFILL_CHUNK_REQS="${DSV41_PREFILL_CHUNK_REQS:-1}"
  -e DSV41_INDEXER_BUF_MULT="${DSV41_INDEXER_BUF_MULT:-6}"
  -e HDLAB_PREFILL_CED_MODE="${HDLAB_PREFILL_CED_MODE:-exact}"
  -e HDLAB_ADAPTIVE_FASTPATH="${HDLAB_ADAPTIVE_FASTPATH:-1}"
)

if [[ $HDLAB_CAP_SM80_KERNELS != 0 ]]; then
  ENVS+=(
    -e DSV41_MHC_FUSED_MAX="${DSV41_MHC_FUSED_MAX:-8192}"
    -e VLLM_MARLIN_USE_ATOMIC_ADD="${VLLM_MARLIN_USE_ATOMIC_ADD:-1}"
    -e HDLAB_MHC_FN_BF16_CACHE="${HDLAB_MHC_FN_BF16_CACHE:-1}"
    -e HDLAB_MOE_Q8_EPILOGUE_FUSE="${HDLAB_MOE_Q8_EPILOGUE_FUSE:-1}"
    -e HDLAB_PCIE_CE_FANOUT="${HDLAB_PCIE_CE_FANOUT:-0}"
    -e HDLAB_SM80_MID_M_MOE="${HDLAB_SM80_MID_M_MOE:-1}"
    -e HDLAB_SM80_MID_M_MIN="${HDLAB_SM80_MID_M_MIN:-48}"
    -e HDLAB_SM80_MID_M_MAX="${HDLAB_SM80_MID_M_MAX:-192}"
    -e HDLAB_SM80_MID_M_BUCKETS="${HDLAB_SM80_MID_M_BUCKETS:-}"
    -e HDLAB_SM80_MID_M_BM32="${HDLAB_SM80_MID_M_BM32:-0}"
    -e HDLAB_PAGED_MQA_CUDA="${HDLAB_PAGED_MQA_CUDA:-1}"
    -e HDLAB_PAGED_MQA_MIN_WIDTH="${HDLAB_PAGED_MQA_MIN_WIDTH:-1024}"
    -e HDLAB_MLA_DECODE_FUSE_INV_ROPE="${HDLAB_MLA_DECODE_FUSE_INV_ROPE:-1}"
    -e HDLAB_MLA_DECODE_INV_ROPE_EXACT="${HDLAB_MLA_DECODE_INV_ROPE_EXACT:-1}"
    -e HDLAB_WOA_SPLITK="${HDLAB_WOA_SPLITK:-}"
    -e HDLAB_MHC_MIX_SK_FUSED="${HDLAB_MHC_MIX_SK_FUSED:-1}"
    -e HDLAB_MHC_SMALL_M="${HDLAB_MHC_SMALL_M:-1}"
    -e HDLAB_ROUTER_TOPK_ONLY="${HDLAB_ROUTER_TOPK_ONLY:-1}"
    -e HDLAB_ROUTER_SMALL_M_MAX="${HDLAB_ROUTER_SMALL_M_MAX:-8}"
    -e HDLAB_ROUTER_LEGACY_ORDERED="${HDLAB_ROUTER_LEGACY_ORDERED:-0}"
    -e HDLAB_MXFP8_ASYM_WAVE="${HDLAB_MXFP8_ASYM_WAVE:-0}"
    -e HDLAB_MXFP8_SMALL_SM_M128="${HDLAB_MXFP8_SMALL_SM_M128:-1}"
    -e HDLAB_MXFP8_SMALL_SM_TUNE="${HDLAB_MXFP8_SMALL_SM_TUNE:-1}"
    -e HDLAB_ENABLE_EPLB_PATCH="${HDLAB_ENABLE_EPLB_PATCH:-1}"
    -e HDLAB_EPLB_MAX_LAYERS_PER_STEP="${HDLAB_EPLB_MAX_LAYERS_PER_STEP:-4}"
    -e HDLAB_EPLB_MAX_SWAPS_PER_LAYER="${HDLAB_EPLB_MAX_SWAPS_PER_LAYER:-2}"
    -e HDLAB_EPLB_MIN_IMBALANCE_GAIN="${HDLAB_EPLB_MIN_IMBALANCE_GAIN:-0.05}"
    -e HDLAB_EPLB_KEEP_FUSED_ROUTER="${HDLAB_EPLB_KEEP_FUSED_ROUTER:-1}"
    -e HDLAB_SM_WEIGHTED_EPLB="${HDLAB_SM_WEIGHTED_EPLB:-$([[ $SM_EPLB == off ]] && echo 0 || echo 1)}"
  )
fi

# Module 1: 5-Mode Engram Offloading (skip cleanly when image built with ENABLE_ENGRAM_NVME=0)
if [[ $HDLAB_CAP_ENGRAM != 0 ]]; then
  ENVS+=(
    -e VLLM_DSV41_ENGRAM_MODE="$ENGRAM_MODE"
    -e VLLM_DSV41_ENGRAM_NVME_SCALE_RAM="${HDLAB_ENGRAM_SCALE_RAM:-1}"
    -e VLLM_DSV41_ENGRAM_NVME_CACHE_MB="$ENGRAM_CACHE_MB"
    -e VLLM_DSV41_ENGRAM_NVME_INTERLEAVE="$ENGRAM_INTERLEAVE"
    -e VLLM_DSV41_ENGRAM_RAM_HOST_GATHER="$ENGRAM_RAM_HOST_GATHER"
    -e VLLM_DSV41_ENGRAM_NVME_QD="$ENGRAM_QD"
  )
fi

# Module 2: PCIe Collectives (skip cleanly on NVLink SXM when HDLAB_PCIE_AR_IMPL=off)
if [[ $PCIE_AR_IMPL != off && $PCIE_AR_IMPL != none && -n $PCIE_AR_IMPL ]]; then
  ENVS+=(
    -e VLLM_ALLREDUCE_USE_FLASHINFER_PCIE_IPC="${VLLM_ALLREDUCE_USE_FLASHINFER_PCIE_IPC:-1}"
    -e VLLM_PCIE_AR_CE="$PCIE_AR_IMPL"
    -e VLLM_PCIE_AR_CE_MIN_ROWS="$PCIE_AR_MIN_ROWS"
    -e VLLM_PCIE_AR_CE_MAX_ROWS="$PCIE_AR_MAX_ROWS"
    -e HDLAB_PCIE_AR_BUTTERFLY_MAX_ROWS="${HDLAB_PCIE_AR_BUTTERFLY_MAX_ROWS:-0}"
    -e HDLAB_PCIE_AR_BUTTERFLY_GRID="${HDLAB_PCIE_AR_BUTTERFLY_GRID:-16x64}"
  )
fi

ARGS=(
  "$MODEL_CONTAINER_DIR"
  --host="$HOST"
  --port="$PORT"
  --sse-keep-alive-interval=15
  --served-model-name="$SERVED_NAME"
  --trust-remote-code
  --disable-custom-all-reduce
  --dtype=bfloat16
  --tensor-parallel-size="$TP_SIZE"
  --enable-expert-parallel
  --decode-context-parallel-size=1
  --pipeline-parallel-size=1
  --max-model-len="$MAX_MODEL_LEN"
  --max-num-seqs="$MAX_NUM_SEQS"
  --max-num-batched-tokens="$MAX_NUM_BATCHED_TOKENS"
  --kv-cache-dtype=auto
  --kv-cache-memory-bytes="$KV_CACHE_MEMORY"
  --compilation-config='{"max_cudagraph_capture_size":192,"cudagraph_capture_sizes":[1,2,4,6,8,16,24,32,40,48,56,64,72,80,88,96,104,112,120,128,136,144,152,160,168,176,184,192]}'
  --enable-prefix-caching
  --enable-prompt-tokens-details
  --engram-config='{"cpu_offload":true}'
  "--speculative-config={\"method\":\"dspark\",\"num_speculative_tokens\":$SPEC_TOKENS,\"enable_adaptive_verification\":$ADAPTIVE_VERIFICATION}"
  --per-request-spec-decode-metrics=detailed
  --tokenizer-mode=deepseek_v41
  --enable-auto-tool-choice
  --structured-outputs-config='{"disable_any_whitespace":false}'
  --tool-call-parser=deepseek_v41
  --reasoning-parser=deepseek_v41
)

# Module 3: CPU RAM KV Offloading
if [[ $KV_OFFLOADING_SIZE != 0 ]]; then
  ARGS+=(--kv-offloading-size="$KV_OFFLOADING_SIZE" --kv-offloading-backend="$KV_OFFLOADING_BACKEND")
fi

# Explicit SM-weighted EPLB flag (only pass --enable-eplb when user opts in on a SupportsEplb model)
if [[ $SM_EPLB == on ]]; then
  ARGS+=(--enable-eplb '--eplb-config={"num_redundant_experts":0,"window_size":1000,"step_interval":4000,"use_async":false,"communicator":"torch_gloo"}')
fi

EXTRA_DOCKER=()
if [[ $HDLAB_CAP_ENGRAM != 0 && $ENGRAM_MODE != ram ]]; then
  EXTRA_DOCKER+=(--security-opt seccomp=unconfined)
fi
[[ -n $CPUSET_CPUS ]] && EXTRA_DOCKER+=(--cpuset-cpus "$CPUSET_CPUS")
[[ -n $CPUSET_MEMS ]] && EXTRA_DOCKER+=(--cpuset-mems "$CPUSET_MEMS")
[[ -n $MEM_LIMIT ]] && EXTRA_DOCKER+=(--memory "$MEM_LIMIT" --memory-swap "$MEM_LIMIT")

RUN=(
  docker run -d --init --name "$NAME"
  ${EXTRA_DOCKER[@]+"${EXTRA_DOCKER[@]}"}
  --gpus "\"device=$GPU_DEVICES\""
  --network host --ipc host
  --ulimit memlock=-1:-1 --ulimit nofile=1048576:1048576
  --log-opt max-size=200m --log-opt max-file=3
  -v "$MODEL_DIR:$MODEL_CONTAINER_DIR:ro"
  -v "$CACHE_DIR:/root/.cache"
  "${ENVS[@]}"
  "$IMAGE"
  "${ARGS[@]}"
)

if [[ ${DRY_RUN:-0} == 1 ]]; then
  printf '%q ' "${RUN[@]}"; echo
  exit 0
fi

mkdir -p "$CACHE_DIR/tmp"
docker inspect "$NAME" >/dev/null 2>&1 && die "container $NAME already exists"
"${RUN[@]}" >/dev/null
echo "HDLAB started: container=$NAME image=$IMAGE url=http://$HOST:$PORT engram=$ENGRAM_MODE pcie_ar=$PCIE_AR_IMPL adaptive=$ADAPTIVE_VERIFICATION kv_offload=${KV_OFFLOADING_SIZE}GiB"
