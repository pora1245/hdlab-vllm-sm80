# SPDX-License-Identifier: Apache-2.0
# HDLAB — Modular Apache-2.0 PCIe Multi-GPU & Host RAM Tiering Extensions for vLLM
# Pick only the modules you need via build args:
#   --build-arg ENABLE_SM80_PATCHES=0|1         (Apply Apache-2.0 SM80 attention/mHC/router/DSpark patches)
#   --build-arg ENABLE_ENGRAM_NVME=1|0          (Module 1: 5-mode Engram RAM/NVMe offloading)
#   --build-arg ENABLE_PCIE_AR=1|0              (Module 2: PCIe ce-int8 / Dual-PEX ce-int8-hier; set 0 on NVLink SXM)
#   --build-arg ENABLE_ADAPTIVE_VERIFY_SM80=1|0 (Module 4: DSpark adaptive verification on SM80 CUDA)
#   --build-arg ENABLE_SM80_KERNELS=1|0         (Module 5: SM80 compute kernels, prefill/decode patches, EPLB)
#   --build-arg ENABLE_KV_OFFLOAD_DSV41=1|0     (Module 3: Native CPU RAM KV offloading for DeepSeek-V4.1 CircularBufferSpec)
#   --build-arg ENABLE_PM_EXCLUSIVE=1|0         (Priority-exclusive interactive lane scheduler patch + pm_proxy.py)
#   --build-arg CLEAN_BASE=1|0                  (Strip unused third-party hooks & AGPL leftovers if present)
#   --build-arg HDLAB_ENABLE_EPLB_PATCH=auto|1|0 (Warn on install failure, require success, or skip)
#   --build-arg HDLAB_GIT_SHA=<commit>           (Record the source revision)
ARG BASE_IMAGE=vllm/vllm-openai:latest
FROM ${BASE_IMAGE}

ARG ENABLE_SM80_PATCHES=0
ARG ENABLE_ENGRAM_NVME=1
ARG ENABLE_PCIE_AR=1
ARG ENABLE_ADAPTIVE_VERIFY_SM80=1
ARG ENABLE_SM80_KERNELS=1
ARG ENABLE_KV_OFFLOAD_DSV41=1
ARG ENABLE_PM_EXCLUSIVE=1
ARG CLEAN_BASE=1
ARG HDLAB_ENABLE_EPLB_PATCH=auto

# Optional: clean unused third-party hooks / AGPL artifacts from base image
COPY patches/patch_clean_base.py /tmp/patch_clean_base.py
RUN if [ "$CLEAN_BASE" = "1" ]; then python3 /tmp/patch_clean_base.py; fi && rm -f /tmp/patch_clean_base.py

# Optional: apply Apache-2.0 SM80 attention/mHC/router/DSpark patches to a compatible base
COPY patches/sm80/ /tmp/sm80-patches/
RUN if [ "$ENABLE_SM80_PATCHES" = "1" ]; then \
      chmod +x /tmp/sm80-patches/apply_sm80_patches.sh && \
      /tmp/sm80-patches/apply_sm80_patches.sh /usr/local/lib/python3.12/dist-packages; \
    elif [ "$ENABLE_SM80_KERNELS" = "1" ]; then \
      python3 /tmp/sm80-patches/patch_wo_a_free.py /usr/local/lib/python3.12/dist-packages --install-module-only; \
    fi && \
    if [ "$ENABLE_SM80_KERNELS" = "1" ]; then \
      mhc_module=/usr/local/lib/python3.12/dist-packages/vllm/model_executor/kernels/mhc/dsv41_mhc_fused.py; \
      if [ -f "$mhc_module" ]; then cp /tmp/sm80-patches/dsv41_mhc_fused.py "$mhc_module"; fi; \
    fi && rm -rf /tmp/sm80-patches

# Module 2: PCIe Multi-GPU Collectives (SM >= 8.0 fatbin)
COPY extensions/pcie_ar/ /opt/pcie-ar/
COPY patches/patch_comm_v41.py /tmp/patch_comm_v41.py
RUN if [ "$ENABLE_PCIE_AR" = "1" ]; then \
      make -C /opt/pcie-ar && \
      python3 /tmp/patch_comm_v41.py && \
      python3 -m py_compile /opt/pcie-ar/pcie_ar.py \
        /usr/local/lib/python3.12/dist-packages/vllm/distributed/device_communicators/cuda_communicator.py; \
    else \
      rm -rf /opt/pcie-ar; \
    fi && rm -f /tmp/patch_comm_v41.py

# Module 1: 5-Mode Engram Offloading (O_DIRECT + io_uring + RAM Host-Node Gather)
COPY extensions/engram_nvme/ /opt/engram-nvme/
COPY patches/patch_engram_v41.py /tmp/patch_engram_v41.py
RUN if [ "$ENABLE_ENGRAM_NVME" = "1" ]; then \
      make -C /opt/engram-nvme && \
      python3 /tmp/patch_engram_v41.py && \
      python3 -m py_compile /usr/local/lib/python3.12/dist-packages/vllm/models/deepseek_v4_1/common/engram.py; \
    else \
      rm -rf /opt/engram-nvme; \
    fi && rm -f /tmp/patch_engram_v41.py

# Module 4: DSpark Adaptive Verification on SM80 CUDA
COPY patches/patch_adaptive_verify_sm80.py /tmp/patch_adaptive_verify_sm80.py
RUN if [ "$ENABLE_ADAPTIVE_VERIFY_SM80" = "1" ]; then \
      python3 /tmp/patch_adaptive_verify_sm80.py && \
      python3 -m py_compile \
        /usr/local/lib/python3.12/dist-packages/vllm/v1/attention/backends/mla/indexer.py \
        /usr/local/lib/python3.12/dist-packages/vllm/v1/attention/backends/mla/rocm_aiter_mla_sparse.py && \
      for source in \
        /usr/local/lib/python3.12/dist-packages/vllm/models/deepseek_v4_1/ampere/ampere_sparse.py \
        /usr/local/lib/python3.12/dist-packages/vllm/v1/worker/gpu/spec_decode/adaptive_verification.py \
        /usr/local/lib/python3.12/dist-packages/vllm/v1/worker/gpu/model_runner.py; do \
        if [ -f "$source" ]; then python3 -m py_compile "$source" || exit 1; fi; \
      done; \
    fi && rm -f /tmp/patch_adaptive_verify_sm80.py

# Module 3: Native CPU RAM KV Offloading for DeepSeek-V4.1 (CircularBufferSpec + replicated MLA)
COPY patches/patch_offload_dsv41.py /tmp/patch_offload_dsv41.py
RUN if [ "$ENABLE_KV_OFFLOAD_DSV41" = "1" ]; then \
      python3 /tmp/patch_offload_dsv41.py && \
      python3 -m py_compile \
        /usr/local/lib/python3.12/dist-packages/vllm/distributed/kv_transfer/kv_connector/v1/offloading/config.py \
        /usr/local/lib/python3.12/dist-packages/vllm/distributed/kv_transfer/kv_connector/v1/offloading/scheduler.py; \
    fi && rm -f /tmp/patch_offload_dsv41.py

# Module 5: SM80 Custom Compute Kernels (8 .cu + sm80_common.cuh: MXFP8 prefill/decode,
# wo_a, mHC, MQA paged+TC, MLA prefill+decode, KV dequant, MXFP4 MoE large+small-M,
# Router+TopK+Align, Layer-20 prefill pruning, TP-local greedy argmax, SM-weighted EPLB)
# Apply the kernel hooks before paged MQA and optional PCIe TBO. TBO must precede
# decode inverse RoPE and Layer-20 prefill; follow with V2 greedy and the PCIe MoE epilogue.
COPY extensions/sm80_kernels/ /opt/sm80-kernels/
COPY patches/patch_sm80_kernels.py /tmp/patch_sm80_kernels.py
COPY patches/patch_eplb_dsv41.py /tmp/patch_eplb_dsv41.py
COPY patches/patch_paged_mqa_dsv41.py /tmp/patch_paged_mqa_dsv41.py
COPY patches/patch_prefill_tbo.py /tmp/patch_prefill_tbo.py
COPY patches/patch_mla_decode_inv_rope.py /tmp/patch_mla_decode_inv_rope.py
COPY patches/patch_prefill_layer20.py /tmp/patch_prefill_layer20.py
COPY patches/patch_v2_greedy_argmax.py /tmp/patch_v2_greedy_argmax.py
COPY patches/patch_moe_epilogue.py /tmp/patch_moe_epilogue.py
RUN if [ "$ENABLE_SM80_KERNELS" = "1" ]; then \
      make -B -j"$(nproc)" -C /opt/sm80-kernels && \
      python3 -B /tmp/patch_sm80_kernels.py && \
      python3 /tmp/patch_paged_mqa_dsv41.py && \
      if [ "$ENABLE_PCIE_AR" = "1" ]; then python3 /tmp/patch_prefill_tbo.py; fi && \
      python3 /tmp/patch_mla_decode_inv_rope.py --require-cuda && \
      python3 /tmp/patch_prefill_layer20.py && \
      python3 /tmp/patch_v2_greedy_argmax.py && \
      python3 -m py_compile \
        /usr/local/lib/python3.12/dist-packages/vllm/model_executor/kernels/linear/mxfp8/marlin.py \
        /usr/local/lib/python3.12/dist-packages/vllm/v1/attention/ops/rocm_aiter_mla_sparse.py \
        /usr/local/lib/python3.12/dist-packages/vllm/v1/attention/ops/mqa_logits_triton.py \
        /usr/local/lib/python3.12/dist-packages/vllm/models/deepseek_v4_1/amd/rocm.py \
        /usr/local/lib/python3.12/dist-packages/vllm/models/deepseek_v4_1/attention.py \
        /usr/local/lib/python3.12/dist-packages/vllm/models/deepseek_v4_1/ampere/ampere_sparse.py \
        /usr/local/lib/python3.12/dist-packages/vllm/models/deepseek_v4_1/ampere/dsv41_wo_a.py \
        /usr/local/lib/python3.12/dist-packages/vllm/models/deepseek_v4_1/common/ops/cache_utils.py \
        /usr/local/lib/python3.12/dist-packages/vllm/model_executor/layers/sparse_attn_indexer.py \
        /usr/local/lib/python3.12/dist-packages/vllm/model_executor/kernels/mhc/dsv41_mhc_fused.py \
        /usr/local/lib/python3.12/dist-packages/vllm/models/deepseek_v4_1/nvidia/model.py \
        /usr/local/lib/python3.12/dist-packages/vllm/model_executor/layers/fused_moe/runner/moe_runner.py \
        /usr/local/lib/python3.12/dist-packages/vllm/model_executor/layers/fused_moe/experts/marlin_moe.py \
        /usr/local/lib/python3.12/dist-packages/vllm/v1/worker/gpu/model_runner.py \
        /usr/local/lib/python3.12/dist-packages/vllm/v1/worker/gpu/sample/hdlab_tp_greedy.py \
        /usr/local/lib/python3.12/dist-packages/vllm/v1/worker/gpu/spec_decode/dspark/speculator.py \
        /usr/local/lib/python3.12/dist-packages/vllm/distributed/eplb/policy/default.py; \
    else \
      rm -rf /opt/sm80-kernels; \
    fi && \
    if [ "$ENABLE_PCIE_AR" = "1" ]; then \
      python3 /tmp/patch_moe_epilogue.py && \
      python3 -m py_compile \
        /usr/local/lib/python3.12/dist-packages/vllm/model_executor/layers/fused_moe/runner/moe_runner.py \
        /usr/local/lib/python3.12/dist-packages/vllm/model_executor/layers/fused_moe/experts/marlin_moe.py; \
    fi && \
    rm -f /tmp/patch_sm80_kernels.py /tmp/patch_eplb_dsv41.py /tmp/patch_paged_mqa_dsv41.py \
      /tmp/patch_prefill_tbo.py /tmp/patch_mla_decode_inv_rope.py /tmp/patch_prefill_layer20.py \
      /tmp/patch_v2_greedy_argmax.py /tmp/patch_moe_epilogue.py

# Record compiled module capabilities and source revision
ARG HDLAB_GIT_SHA=unknown
LABEL org.opencontainers.image.revision="${HDLAB_GIT_SHA}"
RUN printf 'HDLAB_CAP_SM80_PATCHES=%s\nHDLAB_CAP_ENGRAM=%s\nHDLAB_CAP_PCIE_AR=%s\nHDLAB_CAP_ADAPTIVE_VERIFY=%s\nHDLAB_CAP_SM80_KERNELS=%s\nHDLAB_CAP_KV_OFFLOAD=%s\nHDLAB_GIT_SHA=%s\n' \
      "$ENABLE_SM80_PATCHES" "$ENABLE_ENGRAM_NVME" "$ENABLE_PCIE_AR" \
      "$ENABLE_ADAPTIVE_VERIFY_SM80" "$ENABLE_SM80_KERNELS" "$ENABLE_KV_OFFLOAD_DSV41" \
      "$HDLAB_GIT_SHA" \
      > /opt/hdlab-capabilities.env

# Priority-Exclusive scheduler lane & dual-model proxy (feat/priority-exclusive branch)
COPY patches/pm-exclusive.patch /tmp/pm-exclusive.patch
COPY patches/anthropic-priority.patch /tmp/anthropic-priority.patch
COPY patches/patch_scheduler_pm_offload.py /tmp/patch_scheduler_pm_offload.py
COPY tools/pm_proxy.py /opt/hdlab/tools/pm_proxy.py
RUN if [ "$ENABLE_PM_EXCLUSIVE" = "1" ]; then \
      command -v patch >/dev/null 2>&1 || (apt-get update && apt-get install -y --no-install-recommends patch && rm -rf /var/lib/apt/lists/*) && \
      (cd /usr/local/lib/python3.12/dist-packages && \
        if ! patch -R -p1 --dry-run --fuzz=0 < /tmp/pm-exclusive.patch >/dev/null 2>&1; then \
          patch -p1 -N --fuzz=0 --no-backup-if-mismatch < /tmp/pm-exclusive.patch; \
        fi) && \
      (cd /usr/local/lib/python3.12/dist-packages && \
        if ! patch -R -p1 --dry-run --fuzz=0 < /tmp/anthropic-priority.patch >/dev/null 2>&1; then \
          patch -p1 -N --fuzz=0 --no-backup-if-mismatch < /tmp/anthropic-priority.patch; \
        fi) && \
      python3 -B /tmp/patch_scheduler_pm_offload.py && \
      python3 -m py_compile \
        /usr/local/lib/python3.12/dist-packages/vllm/v1/core/sched/scheduler.py \
        /usr/local/lib/python3.12/dist-packages/vllm/entrypoints/anthropic/protocol.py \
        /usr/local/lib/python3.12/dist-packages/vllm/entrypoints/anthropic/serving.py \
        /opt/hdlab/tools/pm_proxy.py && \
      CUDA_VISIBLE_DEVICES="" python3 -B -c "from vllm.v1.core.sched.scheduler import Scheduler; from vllm.entrypoints.anthropic.protocol import AnthropicMessagesRequest as R; assert hasattr(Scheduler, '_init_pm_exclusive') and 'priority' in R.model_fields" && \
      printf 'HDLAB_CAP_PM_EXCLUSIVE=1\n' >> /opt/hdlab-capabilities.env; \
    else \
      rm -f /opt/hdlab/tools/pm_proxy.py && \
      printf 'HDLAB_CAP_PM_EXCLUSIVE=0\n' >> /opt/hdlab-capabilities.env; \
    fi && rm -rf /tmp/pm-exclusive.patch /tmp/anthropic-priority.patch /tmp/patch_scheduler_pm_offload.py /tmp/__pycache__

# Page-cache eviction helper
COPY tools/drop-model-pagecache.c /tmp/drop-model-pagecache.c
RUN gcc -O2 /tmp/drop-model-pagecache.c -o /usr/local/bin/drop-model-pagecache && \
    rm -f /tmp/drop-model-pagecache.c

# Post-patch import smoke check. py_compile only proves the patched files parse;
# this imports them (per /opt/hdlab-capabilities.env), so a base image missing a
# name a patch relies on fails here. docker build has no GPU: imports only.
COPY tools/import_smoke.py /tmp/import_smoke.py
RUN python3 /tmp/import_smoke.py && rm -f /tmp/import_smoke.py

WORKDIR /workspace
