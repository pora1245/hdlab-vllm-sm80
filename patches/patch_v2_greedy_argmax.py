# SPDX-License-Identifier: Apache-2.0
"""Clean-room TP-Local Greedy Argmax for V2 GPUModelRunner & DSpark Speculator
(HDLAB_V2_GREEDY_ARGMAX=1).

Eliminates full-vocab [M, 129280] BF16 AllGather (up to 49.6 MB/call at c=32)
in BOTH:
  1. Target model sampling / DSpark greedy verification (v1/worker/gpu/model_runner.py)
  2. DSpark sequential Markov drafting (v1/worker/gpu/spec_decode/dspark/speculator.py),
     which also slices replicated markov_w2 per TP rank (4x less Markov bias GEMM).

Each rank computes local (max_val, global_max_id) over its vocab shard, packs into
a 16-byte-aligned [M, 4] float32 buffer (<= 3 KiB at M=192) that automatically routes
through pcie_small_ag_lastdim (~20 us, CUDA-Graph safe), and resolves global argmax
with exact smallest-token-id tie-breaking (100% identical to full-logits argmax).
"""
import hashlib
from pathlib import Path

VLLM = Path("/usr/local/lib/python3.12/dist-packages/vllm")

# ---------------------------------------------------------------------------
# 1. Shared helper module: vllm/v1/worker/gpu/sample/hdlab_tp_greedy.py
# ---------------------------------------------------------------------------
helper_p = VLLM / "v1/worker/gpu/sample/hdlab_tp_greedy.py"
helper_src = '''# SPDX-License-Identifier: Apache-2.0
"""Clean-room TP-local greedy argmax & DSpark greedy verification helpers."""
from __future__ import annotations

import os
import numpy as np
import torch

from vllm.distributed import (
    get_tensor_model_parallel_rank,
    get_tensor_model_parallel_world_size,
    tensor_model_parallel_all_gather,
)
from vllm.triton_utils import tl, triton


def tp_local_greedy_enabled() -> bool:
    return (
        os.environ.get("HDLAB_V2_GREEDY_ARGMAX", "1") != "0"
        and get_tensor_model_parallel_world_size() > 1
    )


def tp_local_argmax(
    local_logits: torch.Tensor,
    vocab_start_index: int,
    org_vocab_size: int,
) -> torch.Tensor:
    """Compute exact global argmax [M] int64 from sharded [M, V_local] logits.

    Uses a 16-byte-aligned [M, 4] float32 packet so tensor_model_parallel_all_gather
    routes through pcie_small_ag_lastdim (~20 us, CUDA-Graph safe). Ties break by
    smallest global token id (smallest rank first, matching full-vocab argmax).
    """
    m, v_local = local_logits.shape
    valid = max(0, min(v_local, org_vocab_size - vocab_start_index))
    if valid == 0:
        local_vals = torch.full(
            (m,), float("-inf"), dtype=torch.float32, device=local_logits.device
        )
        local_ids = torch.zeros((m,), dtype=torch.int64, device=local_logits.device)
    elif valid < v_local:
        local_vals, local_ids = local_logits[:, :valid].max(dim=-1)
    else:
        local_vals, local_ids = local_logits.max(dim=-1)
    global_ids_i32 = (local_ids.to(torch.int32) + vocab_start_index)

    # Pack [M, 4] float32 (16 bytes/row -> pcie_small_ag_lastdim eligible)
    # col 0: max_val (fp32), col 1: global_id bitcast as fp32, cols 2..3: pad
    pkt = torch.zeros((m, 4), dtype=torch.float32, device=local_logits.device)
    pkt[:, 0] = local_vals.float()
    pkt[:, 1] = global_ids_i32.view(torch.float32)

    gathered = tensor_model_parallel_all_gather(pkt, dim=1)  # [M, 4 * TP]
    tp = get_tensor_model_parallel_world_size()
    gathered = gathered.view(m, tp, 4)
    vals = gathered[:, :, 0]  # [M, TP]
    ids_i32 = gathered[:, :, 1].contiguous().view(torch.int32)  # [M, TP]
    # argmax along TP dimension breaks ties by lowest rank = lowest global token id
    best_rank = vals.argmax(dim=1, keepdim=True)  # [M, 1]
    best_id = ids_i32.gather(1, best_rank).squeeze(1).to(torch.int64)
    return best_id


@triton.jit
def _hdlab_greedy_verify_kernel(
    target_argmax_ptr,      # [num_logits] int64
    draft_sampled_ptr,      # [num_logits] int32/int64
    cu_num_logits_ptr,      # [num_reqs + 1] int32
    sampled_out_ptr,        # [num_reqs, max_spec_plus_1] int64
    sampled_stride,
    num_sampled_out_ptr,    # [num_reqs] int32
):
    req_idx = tl.program_id(0)
    start_idx = tl.load(cu_num_logits_ptr + req_idx).to(tl.int64)
    end_idx = tl.load(cu_num_logits_ptr + req_idx + 1).to(tl.int64)
    num_draft = end_idx - start_idx - 1

    accepted = tl.zeros((), dtype=tl.int64)
    verifying = True
    for i in range(num_draft):
        logit_idx = start_idx + i
        if verifying:
            t_tok = tl.load(target_argmax_ptr + logit_idx).to(tl.int64)
            d_tok = tl.load(draft_sampled_ptr + logit_idx + 1).to(tl.int64)
            tl.store(sampled_out_ptr + req_idx * sampled_stride + i, t_tok)
            if d_tok >= 0 and t_tok == d_tok:
                accepted += 1
            else:
                verifying = False
    if verifying:
        bonus = tl.load(target_argmax_ptr + start_idx + num_draft).to(tl.int64)
        tl.store(sampled_out_ptr + req_idx * sampled_stride + num_draft, bonus)
    tl.store(num_sampled_out_ptr + req_idx, (accepted + 1).to(tl.int32))


def greedy_verify_from_argmax(
    target_argmax: torch.Tensor,
    draft_sampled: torch.Tensor,
    cu_num_logits: torch.Tensor,
    num_reqs: int,
    num_speculative_steps: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    width = num_speculative_steps + 1
    sampled = torch.full(
        (num_reqs, width), -1, dtype=torch.int64, device=target_argmax.device
    )
    num_sampled = torch.empty(
        (num_reqs,), dtype=torch.int32, device=target_argmax.device
    )
    _hdlab_greedy_verify_kernel[(num_reqs,)](
        target_argmax,
        draft_sampled,
        cu_num_logits,
        sampled,
        sampled.stride(0),
        num_sampled,
        num_warps=1,
    )
    return sampled, num_sampled


def _get_vocab_start(head) -> int | None:
    # The added slice can be empty on just some ranks. Use the global
    # vocabulary sizes so all ranks choose the same collective.
    org_size = getattr(head, "org_vocab_size", None)
    if org_size is None or getattr(head, "num_embeddings", None) != org_size:
        return None
    si = getattr(head, "shard_indices", None)
    if si is not None:
        return int(si.org_vocab_start_index)
    if hasattr(head, "vocab_start_index"):
        return int(head.vocab_start_index)
    return None


def can_use_tp_local_greedy(runner, input_batch, grammar_output) -> bool:
    if not tp_local_greedy_enabled():
        return False
    if grammar_output is not None or runner.batch_sharder is not None:
        return False
    if input_batch.num_reqs == 0 or runner.sampler is None:
        return False
    if runner.sampler.compute_nans or runner.sampler.return_sampling_mask:
        return False
    if runner.sampler.trace_replay_state is not None:
        return False
    if not hasattr(runner.model, "compute_logits_local"):
        return False
    lm = getattr(runner.model, "language_model", runner.model)
    head = getattr(lm, "lm_head", None)
    if head is None or _get_vocab_start(head) is None:
        return False
    idx_np = input_batch.idx_mapping_np
    s = runner.sampler
    if np.any(s.sampling_states.temperature.np[idx_np] != 0.0):
        return False
    # For greedy (temp == 0), top_p / top_k / min_p do not change argmax;
    # require known V2 Sampler processor state layout, failing closed on unknown/newer APIs.
    lb = getattr(s, "logit_bias_state", None)
    pen = getattr(s, "penalties_state", None)
    bw = getattr(s, "bad_words_state", None)
    tb = getattr(s, "thinking_budget_state", None)
    if lb is None or pen is None or bw is None or tb is None:
        return False
    if (
        np.any(lb.use_logit_bias[idx_np])
        or np.any(pen.use_penalty[idx_np])
        or np.any(bw.num_bad_words.np[idx_np] > 0)
        or (getattr(tb, "enabled", False) and np.any(tb.use_thinking_budget[idx_np]))
    ):
        return False
    if getattr(s, "custom_logitsprocs", None):
        return False
    if getattr(runner, "allowed_token_ids_mask", None) is not None:
        return False
    if s.get_logprobs_dims(idx_np) is not None:
        return False
    if (
        input_batch.num_draft_tokens > 0
        and runner.rejection_sampler is not None
        and (
            runner.rejection_sampler.synthetic_conditional_rates is not None
            or runner.rejection_sampler.use_block_verification
        )
    ):
        return False
    return True
'''
# SHA-256 of the helper shipped in v8. Refuse to overwrite local edits.
if helper_p.exists():
    installed = helper_p.read_bytes()
    if (installed != helper_src.encode() and hashlib.sha256(installed).hexdigest()
            != "5798504687ea3b0fa02e76524c4c7eafe29d511aa0c6c9f25c3a9a1d03415a9b"):
        raise SystemExit("unexpected hdlab_tp_greedy.py contents")

# ---------------------------------------------------------------------------
# 2. Patch V2 model_runner.py sample() to use TP-local greedy argmax
# ---------------------------------------------------------------------------
mr_p = VLLM / "v1/worker/gpu/model_runner.py"
s_mr = mr_p.read_text()
old_sample_start = """        shard_metadata = None
        global_input_batch = input_batch
        if self.batch_sharder is not None:"""
new_sample_start = """        # HDLAB_V2_GREEDY_ARGMAX: skip [M, 129280] full-vocab AllGather on greedy batches
        from vllm.v1.worker.gpu.sample.hdlab_tp_greedy import (
            _get_vocab_start as _hdlab_get_vstart,
            can_use_tp_local_greedy as _hdlab_can_tp_greedy,
            greedy_verify_from_argmax as _hdlab_greedy_verify,
            tp_local_argmax as _hdlab_tp_argmax,
        )
        if _hdlab_can_tp_greedy(self, input_batch, grammar_output):
            from vllm.v1.worker.gpu.input_batch import (
                get_num_sampled_and_rejected as _hdlab_get_nsr,
            )
            _lm = getattr(self.model, "language_model", self.model)
            _head = _lm.lm_head
            _sh = hidden_states[input_batch.logits_indices]
            _local_logits = self.model.compute_logits_local(_sh)
            _t_argmax = _hdlab_tp_argmax(
                _local_logits,
                int(_hdlab_get_vstart(_head)),
                int(self.vocab_size),
            )
            if input_batch.num_draft_tokens == 0 or self.rejection_sampler is None:
                _ns, _nr = _hdlab_get_nsr(
                    input_batch.seq_lens.new_ones(input_batch.num_reqs),
                    input_batch.seq_lens,
                    input_batch.cu_num_logits,
                    input_batch.idx_mapping,
                    self.req_states.prefill_len.gpu,
                )
                _so = SamplerOutput(
                    sampled_token_ids=_t_argmax.view(-1, 1),
                    logprobs_tensors=None,
                    num_nans=None,
                    num_sampled=_ns,
                    num_rejected=_nr,
                )
            else:
                _draft_sampled = input_batch.input_ids[input_batch.logits_indices]
                _sampled, _ns_raw = _hdlab_greedy_verify(
                    _t_argmax,
                    _draft_sampled,
                    input_batch.cu_num_logits,
                    input_batch.num_reqs,
                    self.rejection_sampler.num_speculative_steps,
                )
                _ns, _nr = _hdlab_get_nsr(
                    _ns_raw,
                    input_batch.seq_lens,
                    input_batch.cu_num_logits,
                    input_batch.idx_mapping,
                    self.req_states.prefill_len.gpu,
                )
                _so = SamplerOutput(
                    sampled_token_ids=_sampled,
                    logprobs_tensors=None,
                    num_nans=None,
                    num_sampled=_ns,
                    num_rejected=_nr,
                )
            return _so, _so.num_sampled, _so.num_rejected

        shard_metadata = None
        global_input_batch = input_batch
        if self.batch_sharder is not None:"""
if s_mr.count(new_sample_start) != 1:
    if "HDLAB_V2_GREEDY_ARGMAX" in s_mr or s_mr.count(old_sample_start) != 1:
        raise SystemExit("missing or ambiguous model_runner.py greedy sampling anchor")
    s_mr = s_mr.replace(old_sample_start, new_sample_start, 1)
    mr_p.write_text(s_mr)
    print("Patched v1/worker/gpu/model_runner.py for TP-local greedy argmax")
else:
    print("v1/worker/gpu/model_runner.py already patched for TP-local greedy argmax")

# ---------------------------------------------------------------------------
# 3. Patch DSpark speculator._sample_sequential() to use TP-local greedy argmax
#    and TP-sliced markov_w2 (4x less GEMM + zero 41.4 MB base_logits AllGather!)
# ---------------------------------------------------------------------------
ds_p = VLLM / "v1/worker/gpu/spec_decode/dspark/speculator.py"
s_ds = ds_p.read_text()
old_ds = """        # Draft-vocab logits; sampled ids are remapped to target vocab below.
        base_logits = self.model.compute_draft_logits(sample_hidden)
        vocab_size = base_logits.shape[-1]
        base_logits = base_logits.view(num_reqs, n_spec, vocab_size)

        idx_map = self.sample_idx_mapping[:num_sample].view(num_reqs, n_spec)
        sample_pos = self.sample_pos[:num_sample].view(num_reqs, n_spec)
        confidence_markov_embeds = []

        # Anchor (bonus) token per request = the input id at query offset 0,
        # read via the precomputed persistent index (fixed buffer for capture).
        prev = self.input_buffers.input_ids[self._anchor_idx[:num_reqs]]

        for i in range(n_spec):
            # Sequential stage: Markov bias from the previously sampled token.
            markov_embed = self.model.markov_embed(prev)
            if self.enable_adaptive_verification:
                confidence_markov_embeds.append(markov_embed)
            bias = self.model.markov_bias(markov_embed)
            logits_i = base_logits[:, i] + bias
            draft_sampled_i = self._sample_logits(
                logits_i, idx_map[:, i], sample_pos[:, i], i
            )
            self.draft_tokens[:num_reqs, i] = draft_sampled_i
            prev = draft_sampled_i"""
new_ds = """        # HDLAB_V2_GREEDY_ARGMAX: when greedy (draft_logits is None), keep base_logits
        # and markov_w2 sharded per TP rank, and gather only 16B/row (max_val, max_id)
        # via pcie_small_ag_lastdim (~20 us, CUDA-Graph safe).
        from vllm.v1.worker.gpu.sample.hdlab_tp_greedy import (
            _get_vocab_start as _hdlab_get_vstart,
            tp_local_argmax as _hdlab_tp_argmax,
            tp_local_greedy_enabled as _hdlab_tp_greedy_on,
        )
        _v_start_chk = (
            _hdlab_get_vstart(self.model.lm_head)
            if hasattr(self.model, "lm_head")
            else None
        )
        _mh = getattr(getattr(self.model, "model", None), "markov_head", None)
        _w2_mod = getattr(_mh, "markov_w2", None)
        _w2_weight = getattr(_w2_mod, "weight", None)
        _use_tp_local_draft = (
            _hdlab_tp_greedy_on()
            and self.draft_logits is None
            and self._d2t_scatter_index is None
            and _v_start_chk is not None
            and _w2_weight is not None
            and getattr(_w2_mod, "tp_size", 1) == 1
            and getattr(_w2_mod, "bias", None) is None
            and _w2_weight.ndim == 2
            and _w2_weight.dtype == torch.bfloat16
            and hasattr(self.model, "logits_processor")
            and getattr(self.model, "draft_id_to_target_id", None) is None
        )
        confidence_markov_embeds = []
        prev = self.input_buffers.input_ids[self._anchor_idx[:num_reqs]]

        if _use_tp_local_draft:
            _head = self.model.lm_head
            _v_start = int(_v_start_chk)
            _org_v = int(self.model.logits_processor.org_vocab_size)
            _norm_h = self.model.model.norm(sample_hidden)
            _base_local = self.model.logits_processor(
                _head, _norm_h, skip_gather=True
            )
            _v_local = _base_local.shape[-1]
            _base_local = _base_local.view(num_reqs, n_spec, _v_local)
            _w2_end = min(_v_start + _v_local, _w2_weight.shape[0])
            _w2_local = _w2_weight[_v_start:_w2_end]
            _w2_n = _w2_local.shape[0]

            for i in range(n_spec):
                markov_embed = self.model.markov_embed(prev)
                if self.enable_adaptive_verification:
                    confidence_markov_embeds.append(markov_embed)
                _bias_local = torch.nn.functional.linear(markov_embed, _w2_local)
                if _w2_n == _v_local:
                    _logits_i = _base_local[:, i] + _bias_local
                else:
                    _logits_i = _base_local[:, i, :_w2_n] + _bias_local
                draft_sampled_i = _hdlab_tp_argmax(_logits_i, _v_start, _org_v)
                self.draft_tokens[:num_reqs, i] = draft_sampled_i
                prev = draft_sampled_i
        else:
            # Draft-vocab logits; sampled ids are remapped to target vocab below.
            base_logits = self.model.compute_draft_logits(sample_hidden)
            vocab_size = base_logits.shape[-1]
            base_logits = base_logits.view(num_reqs, n_spec, vocab_size)

            idx_map = self.sample_idx_mapping[:num_sample].view(num_reqs, n_spec)
            sample_pos = self.sample_pos[:num_sample].view(num_reqs, n_spec)

            for i in range(n_spec):
                # Sequential stage: Markov bias from the previously sampled token.
                markov_embed = self.model.markov_embed(prev)
                if self.enable_adaptive_verification:
                    confidence_markov_embeds.append(markov_embed)
                bias = self.model.markov_bias(markov_embed)
                logits_i = base_logits[:, i] + bias
                draft_sampled_i = self._sample_logits(
                    logits_i, idx_map[:, i], sample_pos[:, i], i
                )
                self.draft_tokens[:num_reqs, i] = draft_sampled_i
                prev = draft_sampled_i"""
# v8.2: the TP-local draft replaces logits_processor(markov_w2, embed) with a plain
# F.linear on the weight slice; take that path only when the processor adds
# nothing (scale 1, no soft cap, head in the weight dtype). Applied to fresh and
# to already patched trees alike.
_DRAFT_GUARD_OLD = """            and hasattr(self.model, "logits_processor")
            and getattr(self.model, "draft_id_to_target_id", None) is None
        )
        confidence_markov_embeds = []"""
_DRAFT_GUARD_NEW = """            and hasattr(self.model, "logits_processor")
            and getattr(self.model, "draft_id_to_target_id", None) is None
            # HDLAB_TP_DRAFT_HEAD_GUARD: the local bias below is a plain F.linear
            # in the weight dtype, so the head path it replaces must add nothing.
            and getattr(self.model.logits_processor, "scale", 1.0) == 1.0
            and getattr(self.model.logits_processor, "soft_cap", None) is None
            and not getattr(self.model.logits_processor, "logits_as_input", False)
            and getattr(self.model.logits_processor, "head_dtype", None)
            in (None, _w2_weight.dtype)
        )
        confidence_markov_embeds = []"""
new_ds_guarded = new_ds.replace(_DRAFT_GUARD_OLD, _DRAFT_GUARD_NEW)
if s_ds.count(new_ds_guarded) != 1:
    old = new_ds if "HDLAB_V2_GREEDY_ARGMAX" in s_ds else old_ds
    if s_ds.count(old) != 1:
        raise SystemExit("missing or ambiguous speculator.py greedy draft anchor")
    ds_p.write_text(s_ds.replace(old, new_ds_guarded, 1))
if not helper_p.exists() or helper_p.read_text() != helper_src:
    helper_p.write_text(helper_src)
