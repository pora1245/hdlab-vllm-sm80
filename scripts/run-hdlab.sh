#!/usr/bin/env bash
# HDLAB — Modular Generic Launcher for vLLM PCIe Multi-GPU & Host RAM Tiering
#
# Pick only the modules matching your hardware:
#   Module 1 (Engram):    HDLAB_ENGRAM_MODE=ram|hybrid|balanced|nvme-cache|nvme
#   Module 2 (PCIe AR):   HDLAB_PCIE_AR_IMPL=off|ce-int8|ce-int8-hier
#   Module 3 (CPU KV):    HDLAB_KV_OFFLOADING_SIZE=0|auto|<GiB>
#
# Examples:
#   # Single-PEX / Root-Complex PCIe server (hybrid Engram + flat ce-int8):
#   MODEL_DIR=/path/to/model HDLAB_ENGRAM_MODE=hybrid HDLAB_PCIE_AR_IMPL=ce-int8 ./scripts/run-hdlab.sh
#
#   # Dual-PEX (PXB) PCIe server (2-stage hierarchical ce-int8-hier):
#   MODEL_DIR=/path/to/model HDLAB_ENGRAM_MODE=hybrid HDLAB_PCIE_AR_IMPL=ce-int8-hier ./scripts/run-hdlab.sh
#
#   # NVLink SXM server with 64 GB RAM (disable PCIe AR, pure NVMe Engram):
#   MODEL_DIR=/path/to/model HDLAB_ENGRAM_MODE=nvme HDLAB_PCIE_AR_IMPL=off ./scripts/run-hdlab.sh
set -euo pipefail

IMAGE=${IMAGE:-hdlab:public-main}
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
KV_CACHE_MEMORY=${KV_CACHE_MEMORY:-1800000000}
SPEC_TOKENS=${SPEC_TOKENS:-5}

# Module 1: 5-Mode Engram Offloading
ENGRAM_MODE=${HDLAB_ENGRAM_MODE:-hybrid}
ENGRAM_CACHE_MB=${HDLAB_ENGRAM_CACHE_MB:-}
ENGRAM_INTERLEAVE=${HDLAB_ENGRAM_INTERLEAVE:-auto}
ENGRAM_RAM_HOST_GATHER=${HDLAB_ENGRAM_RAM_HOST_GATHER:-1}
ENGRAM_QD=${HDLAB_ENGRAM_QD:-256}

# Module 2: PCIe AllReduce (set "off" on NVLink SXM systems)
PCIE_AR_IMPL=${HDLAB_PCIE_AR_IMPL:-ce-int8}
PCIE_AR_MIN_ROWS=${HDLAB_PCIE_AR_MIN_ROWS:-48}
PCIE_AR_MAX_ROWS=${HDLAB_PCIE_AR_MAX_ROWS:-256}

# Module 3: CPU RAM KV Cache Offloading (0 | auto | <GiB>)
KV_OFFLOADING_SIZE=${HDLAB_KV_OFFLOADING_SIZE:-0}
KV_OFFLOADING_BACKEND=${HDLAB_KV_OFFLOADING_BACKEND:-native}

# Optional NUMA / CPU affinity
CPUSET_CPUS=${CPUSET_CPUS:-}
CPUSET_MEMS=${CPUSET_MEMS:-}
MEM_LIMIT=${MEM_LIMIT:-}

die() { echo "run-hdlab: $*" >&2; exit 1; }

[[ -n $MODEL_DIR && -d $MODEL_DIR ]] || die "Set MODEL_DIR to a valid checkpoint directory"
case $ENGRAM_MODE in
  ram|hybrid|balanced|nvme-cache|nvme) ;;
  *) die "HDLAB_ENGRAM_MODE must be one of: ram, hybrid, balanced, nvme-cache, nvme" ;;
esac
case $PCIE_AR_IMPL in
  off|none|""|ce|ce-int8|ce-fp8|ce-int8-hier|v2-push|v2-push-warp|v2-push-pairs) ;;
  *) die "Unsupported HDLAB_PCIE_AR_IMPL=$PCIE_AR_IMPL" ;;
esac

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
  -e VLLM_SPARSE_INDEXER_MAX_LOGITS_MB=64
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
  # SM80+ Sparse MLA Split-K, Fused mHC, and Long-Context VRAM headroom
  -e VLLM_DSV41_DECODE_SPLITK="${VLLM_DSV41_DECODE_SPLITK:-1}"
  -e DSV41_MHC_FUSED_MAX="${DSV41_MHC_FUSED_MAX:-256}"
  -e DSV41_PREFILL_CHUNK_REQS="${DSV41_PREFILL_CHUNK_REQS:-1}"
  -e DSV41_INDEXER_BUF_MULT="${DSV41_INDEXER_BUF_MULT:-6}"
  -e VLLM_MARLIN_USE_ATOMIC_ADD="${VLLM_MARLIN_USE_ATOMIC_ADD:-1}"
  # Module 1: 5-Mode Engram Offloading
  -e VLLM_DSV41_ENGRAM_MODE="$ENGRAM_MODE"
  -e VLLM_DSV41_ENGRAM_NVME_SCALE_RAM="${HDLAB_ENGRAM_SCALE_RAM:-1}"
  -e VLLM_DSV41_ENGRAM_NVME_CACHE_MB="$ENGRAM_CACHE_MB"
  -e VLLM_DSV41_ENGRAM_NVME_INTERLEAVE="$ENGRAM_INTERLEAVE"
  -e VLLM_DSV41_ENGRAM_RAM_HOST_GATHER="$ENGRAM_RAM_HOST_GATHER"
  -e VLLM_DSV41_ENGRAM_NVME_QD="$ENGRAM_QD"
)

# Module 2: PCIe Collectives (skip cleanly on NVLink SXM when HDLAB_PCIE_AR_IMPL=off)
if [[ $PCIE_AR_IMPL != off && $PCIE_AR_IMPL != none && -n $PCIE_AR_IMPL ]]; then
  ENVS+=(
    -e VLLM_ALLREDUCE_USE_FLASHINFER_PCIE_IPC="${VLLM_ALLREDUCE_USE_FLASHINFER_PCIE_IPC:-1}"
    -e VLLM_PCIE_AR_CE="$PCIE_AR_IMPL"
    -e VLLM_PCIE_AR_CE_MIN_ROWS="$PCIE_AR_MIN_ROWS"
    -e VLLM_PCIE_AR_CE_MAX_ROWS="$PCIE_AR_MAX_ROWS"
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
  --tensor-parallel-size=4
  --enable-expert-parallel
  --decode-context-parallel-size=1
  --pipeline-parallel-size=1
  --max-model-len="$MAX_MODEL_LEN"
  --max-num-seqs="$MAX_NUM_SEQS"
  --max-num-batched-tokens="$MAX_NUM_BATCHED_TOKENS"
  --kv-cache-dtype=auto
  --kv-cache-memory-bytes="$KV_CACHE_MEMORY"
  --compilation-config=max_cudagraph_capture_size:192
  --enable-prefix-caching
  --enable-prompt-tokens-details
  --engram-config={cpu_offload:true}
  "--speculative-config={\"method\":\"dspark\",\"num_speculative_tokens\":$SPEC_TOKENS,\"enable_adaptive_verification\":false}"
  --per-request-spec-decode-metrics=detailed
  --tokenizer-mode=deepseek_v41
  --enable-auto-tool-choice
  --structured-outputs-config=disable_any_whitespace:false
  --tool-call-parser=deepseek_v41
  --reasoning-parser=deepseek_v41
)

# Module 3: CPU RAM KV Offloading
if [[ $KV_OFFLOADING_SIZE != 0 ]]; then
  ARGS+=(--kv-offloading-size="$KV_OFFLOADING_SIZE" --kv-offloading-backend="$KV_OFFLOADING_BACKEND")
fi

# Module 5 (optional): Interactive Priority-Exclusive Lane (feat/priority-exclusive branch)
PRIORITY_EXCLUSIVE=${HDLAB_PRIORITY_EXCLUSIVE:-0}
PRIORITY_MAX=${HDLAB_PRIORITY_MAX:--10}
PRIORITY_KV_RESERVE_TOKENS=${HDLAB_PRIORITY_KV_RESERVE_TOKENS:-0}
PRIORITY_MAX_EXCLUSIVE_S=${HDLAB_PRIORITY_MAX_EXCLUSIVE_S:-0}
if [[ $PRIORITY_EXCLUSIVE == 1 ]]; then
  ENVS+=(
    -e VLLM_PM_EXCLUSIVE=1
    -e VLLM_PM_PRIORITY_MAX="$PRIORITY_MAX"
    -e VLLM_PM_KV_RESERVE_TOKENS="$PRIORITY_KV_RESERVE_TOKENS"
    -e VLLM_PM_MAX_EXCLUSIVE_S="$PRIORITY_MAX_EXCLUSIVE_S"
  )
  ARGS+=(--scheduling-policy priority)
fi

EXTRA_DOCKER=()
if [[ $ENGRAM_MODE != ram ]]; then
  EXTRA_DOCKER+=(--security-opt seccomp=unconfined)
fi
[[ -n $CPUSET_CPUS ]] && EXTRA_DOCKER+=(--cpuset-cpus "$CPUSET_CPUS")
[[ -n $CPUSET_MEMS ]] && EXTRA_DOCKER+=(--cpuset-mems "$CPUSET_MEMS")
[[ -n $MEM_LIMIT ]] && EXTRA_DOCKER+=(--memory "$MEM_LIMIT" --memory-swap "$MEM_LIMIT")

RUN=(
  docker run -d --name "$NAME"
  "${EXTRA_DOCKER[@]}"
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
  printf %q  "${RUN[@]}"; echo
  exit 0
fi

mkdir -p "$CACHE_DIR/tmp"
docker inspect "$NAME" >/dev/null 2>&1 && die "container $NAME already exists"
"${RUN[@]}" >/dev/null
echo "HDLAB started: container=$NAME image=$IMAGE url=http://$HOST:$PORT engram=$ENGRAM_MODE pcie_ar=$PCIE_AR_IMPL kv_offload=${KV_OFFLOADING_SIZE}GiB"
