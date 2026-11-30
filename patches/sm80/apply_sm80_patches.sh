#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Apply Apache-2.0 SM80 optimization patches idempotently onto a vLLM site-packages tree.
# Usage: apply_sm80_patches.sh [SITE_PACKAGES]
set -euo pipefail

SP=${1:-/usr/local/lib/python3.12/dist-packages}
DIR=$(cd "$(dirname "$0")" && pwd)

echo "Applying SM80 patches from $DIR onto $SP"

# 1. Sparse MLA decode Split-K + SM80 attention/ROCm compatibility
if ! grep -q "_decode_e8m0_scales_bf16_triton" "$SP/vllm/v1/attention/ops/rocm_aiter_mla_sparse.py" 2>/dev/null; then
  (cd "$SP" && patch -p1 -N < "$DIR/deepinfer_sm80_attn.patch") || {
    grep -q "_decode_e8m0_scales_bf16_triton" "$SP/vllm/v1/attention/ops/rocm_aiter_mla_sparse.py" || {
      echo "ERROR: deepinfer_sm80_attn.patch failed to apply" >&2
      exit 1
    }
  }
  rm -f "$SP/vllm/v1/attention/ops/rocm_aiter_mla_sparse.py.rej" \
        "$SP/vllm/v1/attention/ops/rocm_aiter_mla_sparse.py.orig"
fi
if [ -f "$SP/vllm/models/deepseek_v4_1/amd/rocm.py" ]; then
  (
    cd "$SP" || exit
    if patch -p1 -N --dry-run < "$DIR/deepinfer_sm80_rocm.patch" >/dev/null 2>&1; then
      patch -p1 -N < "$DIR/deepinfer_sm80_rocm.patch" || true
    fi
  )
  rm -f "$SP/vllm/models/deepseek_v4_1/amd/rocm.py.orig"
fi
python3 "$DIR/patch_attn_splitk.py" "$SP/vllm/v1/attention/ops/rocm_aiter_mla_sparse.py"

# 2. Router GEMM, greedy argmax, DSpark sharding, token-to-req sharing, fused mHC
cp "$DIR/dsv41_router_mm.py" "$SP/vllm/model_executor/layers/fused_moe/router/"
python3 "$DIR/patch_router_mm.py" "$SP/vllm/model_executor/layers/fused_moe/router/gate_linear.py"
python3 "$DIR/patch_greedy_argmax.py" "$SP/vllm/v1/worker/gpu_model_runner.py"
if [ -f "$SP/hybrid/dspark_proposer.py" ]; then
  python3 "$DIR/patch_dspark_shard.py" "$SP/hybrid/dspark_proposer.py"
  python3 "$DIR/patch_share_t2r.py" "$SP/vllm/v1/worker/gpu_model_runner.py" "$SP/hybrid/dspark_proposer.py"
fi
python3 "$DIR/patch_mhc_fused.py" "$SP"

# 3. Ampere wo_a FP8 grouped GEMM + weight free + long-context VRAM headroom
python3 "$DIR/patch_v32_wo_a.py" "$SP" "$DIR/dsv41_wo_a.py"
python3 "$DIR/patch_wo_a_free.py" "$SP"
python3 "$DIR/patch_long_ctx_mem.py" "$SP"

echo "SM80 patches applied successfully."
