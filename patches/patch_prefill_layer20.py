# SPDX-License-Identifier: Apache-2.0
"""Causal Encoder-Decoder (CED) Prefill Acceleration with Zero Cache Pollution
for DeepSeek-V4.1 shared-KV architectures.

Controlled via ``HDLAB_PREFILL_CED_MODE``:
  - ``exact`` (DEFAULT):
      Runs layers [0..cut] (``write_kv_only()`` at cut=max(kv_source_layer_ids)=20)
      on prefix tokens ``[0 .. split_pos)`` and runs ALL 40 layers on the trailing
      exact SWA receptive-field tail ``[split_pos .. N)`` of length
      ``>= (num_layers - cut) * (sliding_window - 1) + 1`` block-aligned (2,560 tokens
      for DeepSeek-V4.1-Flash, or 2,688 tokens when speculative decoding / EAGLE
      drops a trailing block on lookup). Mathematically 0% difference vs full 40-layer
      prefill on final prompt logits, DSpark lookahead, and all decoded tokens.
  - ``fast`` (opt-in maximum speed):
      Uses a 1x sliding-window full-40L tail (128 tokens, or 256 with speculative block
      drop, block-aligned) for maximum prefill throughput while still preventing any
      unpopulated SWA reads.
  - ``off`` (opt-in bypass):
      Runs all 40 layers on every prefill token (upstream behavior).

Backwards compatibility:
  When ``HDLAB_PREFILL_CED_MODE`` is unset, explicit ``HDLAB_PREFILL_PRUNE_LAYER=0``
  selects ``off``, explicit ``HDLAB_PREFILL_PRUNE_LAYER=20..39`` selects ``fast``
  at that cut layer, and ``HDLAB_PREFILL_LAYER20_PRUNE=1`` selects ``fast`` at layer 20.

Zero Cache Pollution (GPU Prefix Caching + CPU RAM KV Offloading):
  - The scheduler tracks local page generations and external OffloadingConnector content
    hashes whose trailing SWA window completed all 40 layers (after exact SWA warmup in
    ``exact`` mode, or full 40L in ``fast`` mode).
  - Verified full-SWA local GPU hits and verified external OffloadingConnector reloads
    resume without replay; loaded external blocks are stamped into the local ledger once
    the async transfer completes.
  - Mid-prefix branches landing in a CED-pruned region roll back via capped lookup (both
    GPU prefix cache and ``OffloadingConnector``) to ``split_pos`` and clamp per-request
    upper-layer SWA to ``>= swa_valid_from`` so unpopulated SWA slots are never read.
"""
from pathlib import Path
import tempfile

VLLM = Path("/usr/local/lib/python3.12/dist-packages/vllm")


_STAGED = {}


def _require(ok, message):
    # An assert would vanish under `python -O` and turn a missing anchor into a silent no-op.
    if not ok:
        raise RuntimeError(message)


def _stage(path, text):
    _STAGED[path] = text


def _commit():
    # Compile every edited module before the first write, then replace each file atomically.
    for path, text in _STAGED.items():
        compile(text, str(path), "exec")
    for path, text in _STAGED.items():
        with tempfile.NamedTemporaryFile("w", dir=path.parent, delete=False) as tmp:
            staged = Path(tmp.name)
            try:
                tmp.write(text)
                tmp.flush()
                staged.chmod(path.stat().st_mode)
                staged.replace(path)
            finally:
                staged.unlink(missing_ok=True)


# ---------------------------------------------------------------------------
# 1. attention.py: add DeepseekV4Attention.write_kv_only()
# ---------------------------------------------------------------------------
attn_p = VLLM / "models/deepseek_v4_1/attention.py"
s_attn = attn_p.read_text()
if "def write_kv_only(" not in s_attn:
    anchor = "    def forward(\n        self,\n        positions: torch.Tensor,\n        hidden_states: torch.Tensor,\n        llama_4_scaling: torch.Tensor | None = None,\n    ) -> torch.Tensor:\n"
    _require(s_attn.count(anchor) == 1, "attention.py forward anchor not found")
    write_kv_method = '''    def write_kv_only(
        self,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
    ) -> None:
        """HDLAB_PREFILL_CED: write shared KV & indexer K cache only."""
        assert self.is_kv_source and self.compressor is not None
        kv_score = torch.mm(
            hidden_states,
            self.compressor.fused_wkv_wgate.weight.T,
            out_dtype=torch.float32,
        )
        latent = self.compressor(kv_score, positions)
        self.compressor.insert_cache(latent, positions, self.rotary_emb)
        if self.indexer is not None and self.indexer.owns_k:
            self.indexer._produce_k(latent, positions, self.indexer_rotary_emb)

'''
    s_attn = s_attn.replace(anchor, write_kv_method + anchor, 1)
    _stage(attn_p, s_attn)
    print("Patched attention.py with write_kv_only()")
else:
    print("attention.py already has write_kv_only()")

# ---------------------------------------------------------------------------
# 2. amd/rocm.py: per-request SWA min-pos clamping in _combine_topk_swa_indices
# ---------------------------------------------------------------------------
rocm_p = VLLM / "models/deepseek_v4_1/amd/rocm.py"
s_rocm = rocm_p.read_text()
if "HAS_SWA_MIN_POS" not in s_rocm:
    old_k_sig = """    PADDED_TOP_K: tl.constexpr,
    COMBINED_TOPK: tl.constexpr,
):"""
    new_k_sig = """    PADDED_TOP_K: tl.constexpr,
    COMBINED_TOPK: tl.constexpr,
    swa_min_pos_ptr=None,
    HAS_SWA_MIN_POS: tl.constexpr = False,
):"""
    _require(s_rocm.count(old_k_sig) == 1, "rocm.py _combine_topk_swa_indices_kernel sig not found")
    s_rocm = s_rocm.replace(old_k_sig, new_k_sig, 1)

    old_swa_len = """        swa_len = tl.minimum(pos + 1, WINDOW_SIZE)
        swa_len = tl.maximum(swa_len, 0)"""
    new_swa_len = """        if HAS_SWA_MIN_POS:
            swa_min = tl.load(swa_min_pos_ptr + batch_idx)
            swa_len = tl.minimum(pos - swa_min + 1, WINDOW_SIZE)
        else:
            swa_len = tl.minimum(pos + 1, WINDOW_SIZE)
        swa_len = tl.maximum(swa_len, 0)"""
    _require(s_rocm.count(old_swa_len) == 1, "rocm.py swa_len line not found")
    s_rocm = s_rocm.replace(old_swa_len, new_swa_len, 1)

    old_fn_sig = """def combine_topk_swa_indices(
    topk_indices: torch.Tensor,
    query_start_loc: torch.Tensor,
    seq_lens: torch.Tensor,
    gather_lens: torch.Tensor,
    window_size: int,
    compress_ratio: int,
    topk: int,
    M: int,
    N: int,
) -> tuple[torch.Tensor, torch.Tensor]:"""
    new_fn_sig = """def combine_topk_swa_indices(
    topk_indices: torch.Tensor,
    query_start_loc: torch.Tensor,
    seq_lens: torch.Tensor,
    gather_lens: torch.Tensor,
    window_size: int,
    compress_ratio: int,
    topk: int,
    M: int,
    N: int,
    swa_min_pos: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:"""
    _require(s_rocm.count(old_fn_sig) == 1, "rocm.py combine_topk_swa_indices sig not found")
    s_rocm = s_rocm.replace(old_fn_sig, new_fn_sig, 1)

    old_launch = """        PADDED_TOP_K=padded_top_k,
        COMBINED_TOPK=combined_topk,
        num_warps=4,"""
    new_launch = """        PADDED_TOP_K=padded_top_k,
        COMBINED_TOPK=combined_topk,
        swa_min_pos_ptr=(swa_min_pos if swa_min_pos is not None else seq_lens),
        HAS_SWA_MIN_POS=(swa_min_pos is not None),
        num_warps=4,"""
    _require(s_rocm.count(old_launch) == 1, "rocm.py combine launch not found")
    s_rocm = s_rocm.replace(old_launch, new_launch, 1)

    old_rkey = """            ragged_key = (
                swa_only,
                self.compress_ratio,
                chunk_start,
                chunk_end,
                query_start,
                query_end,
                M,
                N,
                self.topk_indices_buffer.data_ptr(),
            )"""
    new_rkey = """            _swa_min_all = getattr(self, "_hdlab_swa_min_pos", None)
            _swa_min_chunk = (
                _swa_min_all[num_decodes + chunk_start : num_decodes + chunk_end]
                if _swa_min_all is not None
                else None
            )
            ragged_key = (
                swa_only,
                self.compress_ratio,
                chunk_start,
                chunk_end,
                query_start,
                query_end,
                M,
                N,
                self.topk_indices_buffer.data_ptr(),
                _swa_min_chunk.data_ptr() if _swa_min_chunk is not None else 0,
            )"""
    _require(s_rocm.count(old_rkey) == 1, "rocm.py ragged_key not found")
    s_rocm = s_rocm.replace(old_rkey, new_rkey, 1)

    old_call = """                    top_k,
                    M,
                    N,
                )"""
    new_call = """                    top_k,
                    M,
                    N,
                    swa_min_pos=_swa_min_chunk,
                )"""
    _require(s_rocm.count(old_call) == 1, "rocm.py combine_topk_swa_indices call not found")
    s_rocm = s_rocm.replace(old_call, new_call, 1)

    _stage(rocm_p, s_rocm)
    print("Patched amd/rocm.py with per-request HAS_SWA_MIN_POS clamping")
else:
    print("amd/rocm.py already has HAS_SWA_MIN_POS")

# Short prefill extensions can be classified as decode rows by the SWA backend.
# Apply the same causal cutoff to their dense and ragged slot lists, on a
# per-call metadata copy so the earlier full-window layers keep their buffers.
decode_anchor = "        if num_decodes > 0:\n"
decode_clamp = """        if num_decodes > 0:
            _min_pos = getattr(self, "_hdlab_swa_min_pos", None)
            if _min_pos is not None:
                from copy import copy
                swa_metadata = copy(swa_metadata)
                dense = swa_metadata.decode_swa_indices.reshape(num_decode_tokens, -1)
                old_lens = swa_metadata.decode_swa_lens.reshape(-1)
                req = swa_metadata.token_to_req_indices[:num_decode_tokens].long()
                floor = _min_pos[req]
                available = (positions[:num_decode_tokens] - floor + 1).clamp_min(0)
                lens = torch.where(floor > 0, torch.minimum(old_lens, available), old_lens).int()
                col = torch.arange(dense.shape[1], device=dense.device)
                src = (old_lens - lens)[:, None] + col
                slots = dense.gather(1, src.clamp_max(dense.shape[1] - 1).long())
                slots = slots.masked_fill(col >= lens[:, None], -1)
                swa_metadata.decode_swa_indices = slots.view_as(swa_metadata.decode_swa_indices)
                swa_metadata.decode_swa_lens = lens.view_as(swa_metadata.decode_swa_lens)
                (swa_metadata.decode_swa_ragged_indices,
                 swa_metadata.decode_swa_ragged_indptr) = build_ragged_indices_from_dense(slots, lens)
"""
if decode_clamp not in s_rocm:
    _require(s_rocm.count(decode_anchor) == 1, "rocm.py decode SWA anchor missing")
    s_rocm = s_rocm.replace(decode_anchor, decode_clamp)
    _stage(rocm_p, s_rocm)

# ---------------------------------------------------------------------------
# 3. nvidia/model.py: wire CED write_kv_only & per-request swa_min_pos in TBO + eager
# ---------------------------------------------------------------------------
mdl_p = VLLM / "models/deepseek_v4_1/nvidia/model.py"
s_mdl = mdl_p.read_text()
if "HDLAB_PREFILL_CED" not in s_mdl:
    _has_tbo = "HDLAB_PREFILL_TBO_MODEL" in s_mdl

    if _has_tbo:
        old_tbo_loop = """    for idx in range(model.start_layer, model.end_layer):
        layer = model.layers[idx]
        last_layer = layer"""
        new_tbo_loop = """    # HDLAB_PREFILL_CED: cut at max(kv_source_layer_ids) on encoder-only prefix chunks
    _l20_mode = getattr(model, "_hdlab_layer20_mode", None)
    _l20_cut = getattr(model, "_hdlab_layer20_cut", -1)
    _l20_swa_min = getattr(model, "_hdlab_swa_min_pos", None)
    for idx in range(model.start_layer, model.end_layer):
        layer = model.layers[idx]
        if _l20_mode == "write_kv_only" and idx == _l20_cut:
            if in_split:
                res_A, post_A, comb_A, x_A, attn_pre_A = _dsv41_mhc_post_pre(
                    None if moe_A_fused else f_out_A, res_A, post_A, comb_A, pre_A,
                    layer.hc_attn_fn, layer.hc_attn_scale, layer.hc_attn_base,
                    layer.rms_norm_eps, layer.hc_eps, layer.hc_eps,
                    layer.hc_post_alpha, layer.hc_sinkhorn_iters,
                    layer.attn_norm.weight, layer.attn_norm.variance_epsilon,
                    do_post=True,
                    q8_fused_pcie=(pcie_ce if moe_A_fused else None),
                )
                moe_A_fused = False
                if moe_B_fused:
                    pcie_ce.all_reduce_gather_only_async_wait(h_moe_B)
                    f_out_B = None
                    _q8_b = pcie_ce
                else:
                    f_out_B = pcie_ce.all_reduce_async_wait(h_moe_B)
                    _q8_b = None
                res_B, post_B, comb_B, x_B, attn_pre_B = _dsv41_mhc_post_pre(
                    f_out_B, res_B, post_B, comb_B, pre_B,
                    layer.hc_attn_fn, layer.hc_attn_scale, layer.hc_attn_base,
                    layer.rms_norm_eps, layer.hc_eps, layer.hc_eps,
                    layer.hc_post_alpha, layer.hc_sinkhorn_iters,
                    layer.attn_norm.weight, layer.attn_norm.variance_epsilon,
                    do_post=True,
                    q8_fused_pcie=_q8_b,
                )
                x_20 = torch.cat((x_A, x_B), dim=0)
            else:
                _, _, _, x_20, _ = _dsv41_mhc_post_pre(
                    hidden_states, residual, post_mix, res_mix, pre_mix,
                    layer.hc_attn_fn, layer.hc_attn_scale, layer.hc_attn_base,
                    layer.rms_norm_eps, layer.hc_eps, layer.hc_eps,
                    layer.hc_post_alpha, layer.hc_sinkhorn_iters,
                    layer.attn_norm.weight, layer.attn_norm.variance_epsilon,
                    do_post=True,
                )
            if getattr(layer.attn, "is_kv_source", False):
                layer.attn.write_kv_only(positions, x_20)
            z = torch.zeros_like(x_20)
            z_aux = [torch.zeros_like(x_20) for _ in model.aux_hidden_state_layers]
            return None, z, None, None, None, None, z_aux, None
        layer.attn._hdlab_swa_min_pos = (
            _l20_swa_min
            if (_l20_mode == "clamp_swa" and _l20_cut >= 0 and idx >= _l20_cut)
            else None
        )
        last_layer = layer"""
        _require(s_mdl.count(old_tbo_loop) == 1, "nvidia/model.py TBO loop anchor not found")
        s_mdl = s_mdl.replace(old_tbo_loop, new_tbo_loop, 1)

        old_tbo_ret = "    return last_layer, hidden_states, residual, post_mix, res_mix, pre_mix, aux_hidden_states, final_aux_recon"
        new_tbo_ret = """    if _l20_mode == "clamp_swa" and _l20_cut >= 0:
        for _ci in range(_l20_cut, model.end_layer):
            model.layers[_ci].attn._hdlab_swa_min_pos = None
    return last_layer, hidden_states, residual, post_mix, res_mix, pre_mix, aux_hidden_states, final_aux_recon"""
        _require(s_mdl.count(old_tbo_ret) == 1, "nvidia/model.py TBO return anchor not found")
        s_mdl = s_mdl.replace(old_tbo_ret, new_tbo_ret, 1)

    old_init_anchor = """        self.hc_dim = self.hc_mult * config.hidden_size
        self.rms_norm_eps = config.rms_norm_eps\n"""
    new_init_anchor = """        self.hc_dim = self.hc_mult * config.hidden_size
        self.rms_norm_eps = config.rms_norm_eps
        # HDLAB_PREFILL_CED: resolve mode (exact [default] | fast | off) and cut layer
        import os as _hdlab_cut_os
        _kv_srcs = tuple(getattr(config, "kv_source_layer_ids", None) or ())
        _kv_src_max = max(_kv_srcs) if _kv_srcs else -1
        _n_layers = int(getattr(config, "num_hidden_layers", 0))
        _ced_raw = _hdlab_cut_os.environ.get("HDLAB_PREFILL_CED_MODE", "").strip().lower()
        _pl_raw = _hdlab_cut_os.environ.get("HDLAB_PREFILL_PRUNE_LAYER", "").strip()
        if _ced_raw in ("off", "0", "false", "none"):
            _req_cut = 0
        elif _ced_raw in ("exact", "fast"):
            _req_cut = int(_pl_raw) if (_pl_raw and int(_pl_raw) > 0) else _kv_src_max
        elif _pl_raw:
            _req_cut = int(_pl_raw)
        elif _hdlab_cut_os.environ.get("HDLAB_PREFILL_LAYER20_PRUNE", "0") == "1":
            _req_cut = _kv_src_max
        else:
            # Default: exact CED mode on shared-KV DeepSeek-V4.1 architectures
            _req_cut = _kv_src_max
        if _req_cut > 0 and _kv_src_max >= 0:
            _eff_cut = max(_kv_src_max, _req_cut)
            self._hdlab_layer20_cut = _eff_cut if _eff_cut < _n_layers else -1
        else:
            self._hdlab_layer20_cut = -1
        self._hdlab_layer20_mode: str | None = None
        self._hdlab_swa_min_pos = None
"""
    _require(s_mdl.count(old_init_anchor) == 1, "nvidia/model.py __init__ anchor not found")
    s_mdl = s_mdl.replace(old_init_anchor, new_init_anchor, 1)

    _eager_body = """            if _l20_mode_fwd == "write_kv_only" and idx == _l20_cut_fwd:
                from vllm.distributed import get_tp_group as _hdlab_l20_tp
                _l20_comm = getattr(_hdlab_l20_tp(), "device_communicator", None)
                _q8_l20 = getattr(_l20_comm, "_hdlab_pending_moe_q8", None) if _l20_comm is not None else None
                if _q8_l20 is not None:
                    _l20_comm._hdlab_pending_moe_q8 = None
                _, _, _, _x20, _ = _dsv41_mhc_post_pre(
                    None if _q8_l20 is not None else hidden_states,
                    residual, post_mix, res_mix, pre_mix,
                    layer.hc_attn_fn, layer.hc_attn_scale, layer.hc_attn_base,
                    layer.rms_norm_eps, layer.hc_eps, layer.hc_eps,
                    layer.hc_post_alpha, layer.hc_sinkhorn_iters,
                    layer.attn_norm.weight, layer.attn_norm.variance_epsilon,
                    do_post=True,
                    q8_fused_pcie=_q8_l20,
                )
                if getattr(layer.attn, "is_kv_source", False):
                    layer.attn.write_kv_only(positions, _x20)
                _z = torch.zeros_like(_x20)
                if self.aux_hidden_state_layers:
                    return _z, [torch.zeros_like(_x20) for _ in self.aux_hidden_state_layers]
                return _z
            layer.attn._hdlab_swa_min_pos = (
                _l20_swa_min_fwd
                if (_l20_mode_fwd == "clamp_swa" and _l20_cut_fwd >= 0 and idx >= _l20_cut_fwd)
                else None
            )"""
    if _has_tbo:
        old_non_tbo = """        for idx, layer in (
            enumerate(
                islice(self.layers, self.start_layer, self.end_layer),
                start=self.start_layer,
            )
            if _tbo_env is None
            else ()
        ):"""
        new_non_tbo = (
            """        _l20_mode_fwd = getattr(self, "_hdlab_layer20_mode", None)
        _l20_cut_fwd = getattr(self, "_hdlab_layer20_cut", -1)
        _l20_swa_min_fwd = getattr(self, "_hdlab_swa_min_pos", None)
        if _tbo_env is not None and layer is None and _l20_mode_fwd == "write_kv_only":
            if self.aux_hidden_state_layers:
                return hidden_states, aux_hidden_states
            return hidden_states
        for idx, layer in (
            enumerate(
                islice(self.layers, self.start_layer, self.end_layer),
                start=self.start_layer,
            )
            if _tbo_env is None
            else ()
        ):
"""
            + _eager_body
        )
        _require(s_mdl.count(old_non_tbo) == 1, "nvidia/model.py non-TBO loop anchor not found")
        s_mdl = s_mdl.replace(old_non_tbo, new_non_tbo, 1)
    else:
        old_raw_loop = """        for idx, layer in enumerate(
            islice(self.layers, self.start_layer, self.end_layer),
            start=self.start_layer,
        ):"""
        new_raw_loop = (
            """        _l20_mode_fwd = getattr(self, "_hdlab_layer20_mode", None)
        _l20_cut_fwd = getattr(self, "_hdlab_layer20_cut", -1)
        _l20_swa_min_fwd = getattr(self, "_hdlab_swa_min_pos", None)
        for idx, layer in enumerate(
            islice(self.layers, self.start_layer, self.end_layer),
            start=self.start_layer,
        ):
"""
            + _eager_body
        )
        _require(s_mdl.count(old_raw_loop) == 1, "nvidia/model.py raw loop anchor not found")
        s_mdl = s_mdl.replace(old_raw_loop, new_raw_loop, 1)

    old_post_loop = """        if layer is not None:
            # Reuse if the last layer was captured as an aux hidden state"""
    new_post_loop = """        if _l20_mode_fwd == "clamp_swa" and _l20_cut_fwd >= 0:
            for _ci in range(_l20_cut_fwd, self.end_layer):
                self.layers[_ci].attn._hdlab_swa_min_pos = None
        if layer is not None:
            # Reuse if the last layer was captured as an aux hidden state"""
    _require(s_mdl.count(old_post_loop) == 1, "nvidia/model.py post-loop anchor not found")
    s_mdl = s_mdl.replace(old_post_loop, new_post_loop, 1)

    _stage(mdl_p, s_mdl)
    print("Patched nvidia/model.py for CED exact/fast prefill")
else:
    print("nvidia/model.py already patched for HDLAB_PREFILL_CED")

# ---------------------------------------------------------------------------
# 4. v1/core/sched/output.py: add CED fields to SchedulerOutput
# ---------------------------------------------------------------------------
out_p = VLLM / "v1/core/sched/output.py"
s_out = out_p.read_text()
if "hdlab_ced_write_kv_only" not in s_out:
    old_so = """    # Dynamic speculative decoding: optimal K chosen by scheduler.
    # Number of spec tokens to schedule for the next step.
    num_spec_tokens_to_schedule: int = 0"""
    new_so = """    # Dynamic speculative decoding: optimal K chosen by scheduler.
    # Number of spec tokens to schedule for the next step.
    num_spec_tokens_to_schedule: int = 0

    # HDLAB_PREFILL_CED: scheduler-driven encoder-only prefix & per-request SWA clamp.
    hdlab_ced_write_kv_only: bool = False
    hdlab_ced_swa_min_pos: dict[str, int] | None = None"""
    _require(s_out.count(old_so) == 1, "sched/output.py SchedulerOutput anchor not found")
    s_out = s_out.replace(old_so, new_so, 1)
    _stage(out_p, s_out)
    print("Patched v1/core/sched/output.py with HDLAB_PREFILL_CED fields")
else:
    print("v1/core/sched/output.py already has HDLAB_PREFILL_CED fields")

# ---------------------------------------------------------------------------
# 5. offloading/scheduler.py: support capped rollback lookup (_hdlab_max_hit_tokens)
# ---------------------------------------------------------------------------
off_p = VLLM / "distributed/kv_transfer/kv_connector/v1/offloading/scheduler.py"
s_off = off_p.read_text()
if "_hdlab_max_hit_tokens" not in s_off:
    old_cap_anchor = """            if self._mamba_align_size is not None:
                # Constrain hit-window to the mamba block size.
                max_hit_size_tokens = round_down(
                    max_hit_size_tokens, self._mamba_align_size
                )"""
    new_cap_anchor = """            if self._mamba_align_size is not None:
                # Constrain hit-window to the mamba block size.
                max_hit_size_tokens = round_down(
                    max_hit_size_tokens, self._mamba_align_size
                )
        # HDLAB_PREFILL_CED: honor scheduler-requested rollback ceiling on mid-prefix hits
        _hdlab_cap = getattr(req_status.req, "_hdlab_max_hit_tokens", None)
        if _hdlab_cap is not None:
            max_hit_size_tokens = min(max_hit_size_tokens, _hdlab_cap)"""
    _require(s_off.count(old_cap_anchor) == 1, "offloading/scheduler.py cap anchor not found")
    s_off = s_off.replace(old_cap_anchor, new_cap_anchor, 1)

    old_lkp_anchor = """        if complete_hit is None or not self.config.supports_partial_tail:
            return complete_hit"""
    new_lkp_anchor = """        if (
            complete_hit is None
            or not self.config.supports_partial_tail
            or getattr(req_status.req, "_hdlab_max_hit_tokens", None) is not None
        ):
            return complete_hit"""
    _require(s_off.count(old_lkp_anchor) == 1, "offloading/scheduler.py _lookup anchor not found")
    s_off = s_off.replace(old_lkp_anchor, new_lkp_anchor, 1)

    _stage(off_p, s_off)
    print("Patched offloading/scheduler.py with _hdlab_max_hit_tokens rollback cap")
else:
    print("offloading/scheduler.py already has _hdlab_max_hit_tokens")

# ---------------------------------------------------------------------------
# 6. v1/core/sched/scheduler.py: CED tail alignment, valid-SWA tracking, rollback
# ---------------------------------------------------------------------------
sch_p = VLLM / "v1/core/sched/scheduler.py"
s_sch = sch_p.read_text()
_CED_INIT_METHOD = """    def _hdlab_ced_init(self) -> None:
        # HDLAB_PREFILL_CED: exact (default, 0% math diff) | fast (max speed) | off
        import os as _os
        from collections import OrderedDict as _OD

        self._hdlab_ced_mode: str = "off"
        self._hdlab_ced_cut_layer: int = -1
        self._hdlab_ced_window: int = 128
        self._hdlab_ced_tail_tokens: int = 0
        self._hdlab_ced_swa_warmup: int = 0
        self._hdlab_ced_valid_swa_hashes: _OD = _OD()
        self._hdlab_ced_valid_ext_hashes: _OD = _OD()
        self._hdlab_ced_pending_steps: _OD = _OD()
        self._hdlab_ced_max_hashes: int = 131072

        if self.use_pp or self.vllm_config.parallel_config.data_parallel_size > 1:
            return
        hf_cfg = getattr(self.vllm_config.model_config, "hf_text_config", None)
        kv_srcs = tuple(getattr(hf_cfg, "kv_source_layer_ids", None) or ())
        if not kv_srcs:
            return
        kv_src_max = max(kv_srcs)
        n_layers = int(getattr(hf_cfg, "num_hidden_layers", 0) or 0)
        window = int(getattr(hf_cfg, "sliding_window", 128) or 128)

        ced_raw = _os.environ.get("HDLAB_PREFILL_CED_MODE", "").strip().lower()
        pl_raw = _os.environ.get("HDLAB_PREFILL_PRUNE_LAYER", "").strip()
        if ced_raw in ("off", "0", "false", "none"):
            mode = "off"
            req_cut = 0
        elif ced_raw in ("exact", "fast"):
            mode = ced_raw
            req_cut = int(pl_raw) if (pl_raw and int(pl_raw) > 0) else kv_src_max
        elif pl_raw:
            req_cut = int(pl_raw)
            mode = "fast" if req_cut > 0 else "off"
        elif _os.environ.get("HDLAB_PREFILL_LAYER20_PRUNE", "0") == "1":
            mode = "fast"
            req_cut = kv_src_max
        else:
            mode = "exact"
            req_cut = kv_src_max

        if mode == "off" or req_cut <= 0:
            logger.info("HDLAB Prefill CED disabled (mode=off)")
            return

        eff_cut = max(kv_src_max, req_cut)
        if eff_cut >= n_layers:
            return

        bs = max(1, int(self.block_size))
        n_skipped_layers = n_layers - eff_cut
        # Speculative draft groups (EAGLE/DSpark) drop up to one trailing block on lookup.
        eagle_pad = (
            bs
            if getattr(self.vllm_config, "speculative_config", None) is not None
            else 0
        )
        if mode == "exact":
            # Exact receptive field across [eff_cut .. n_layers-1]:
            # layer L's SWA is exact for pos >= split + (L - eff_cut) * (window - 1),
            # so final layer output h_{n_layers-1} is exact for
            # pos >= split + n_skipped_layers * (window - 1).
            swa_warmup = (n_skipped_layers - 1) * (window - 1)
            exact_need = max(
                n_skipped_layers * (window - 1) + 1,
                swa_warmup + window + eagle_pad,
            )
            tail_tokens = ((exact_need + bs - 1) // bs) * bs
        else:
            tail_tokens = ((window + eagle_pad + bs - 1) // bs) * bs
            swa_warmup = 0

        self._hdlab_ced_mode = mode
        self._hdlab_ced_cut_layer = eff_cut
        self._hdlab_ced_window = window
        self._hdlab_ced_tail_tokens = tail_tokens
        self._hdlab_ced_swa_warmup = swa_warmup
        logger.info(
            "HDLAB Prefill CED active: mode=%s cut_layer=%d tail_tokens=%d "
            "swa_warmup=%d window=%d block_size=%d",
            mode,
            eff_cut,
            tail_tokens,
            swa_warmup,
            window,
            bs,
        )

"""

_CED_SPLIT_METHOD = """    def _hdlab_ced_split_pos(self, request: Request) -> int:
        if self._hdlab_ced_cut_layer < 0:
            return 0
        sp = getattr(request, "sampling_params", None)
        if sp is not None and getattr(sp, "prompt_logprobs", None) is not None:
            return 0
        if getattr(request, "has_encoder_inputs", False):
            return 0
        bs = self.block_size
        n_prompt = int(getattr(request, "num_prompt_tokens", request.num_tokens))
        # Prefix lookups cap at num_tokens - 1 (plus optional EAGLE drop), so align the
        # full-40L tail relative to the last reachable cache boundary at n_prompt - 1.
        aligned_end = (max(0, n_prompt - 1) // bs) * bs
        split_pos = aligned_end - self._hdlab_ced_tail_tokens
        return split_pos if split_pos > 0 else 0

"""

_PAGE_METHODS = """    def _hdlab_ced_has_valid_swa_at(
        self, blocks: KVCacheBlocks, hit_len: int, start_pos: int | None = None
    ) -> bool:
        # Only trust the exact local page generations written by a full forward.
        if hit_len <= 0:
            return False
        start = max(0, hit_len - self._hdlab_ced_window) if start_pos is None else start_pos
        if start >= hit_len:
            return True
        managers = self.kv_cache_manager.coordinator.single_type_managers
        if not blocks.blocks or len(blocks.blocks) != len(managers):
            return False
        for manager, group in zip(managers, blocks.blocks):
            # Per-request scratch groups (compressor rings) never join prefix hits.
            if not manager.kv_cache_spec.prefix_cacheable:
                continue
            bs = manager.block_size
            stop = (hit_len + bs - 1) // bs
            if stop > len(group):
                return False
            for block in group[start // bs : stop]:
                stamp = block.block_hash
                if stamp is None or self._hdlab_ced_valid_swa_hashes.get(block.block_id) is not stamp:
                    return False
        return True

    def _hdlab_ced_has_valid_ext_swa_at(
        self, request: Request, blocks: KVCacheBlocks, num_local: int, total_hit: int
    ) -> bool:
        if total_hit <= 0:
            return False
        start = max(0, total_hit - self._hdlab_ced_window)
        local_end = min(num_local, total_hit)
        if start < local_end and not self._hdlab_ced_has_valid_swa_at(
            blocks, local_end, start_pos=start
        ):
            return False
        ext_start = max(start, num_local)
        if ext_start >= total_hit:
            return True
        ext_valid = getattr(self, "_hdlab_ced_valid_ext_hashes", None)
        req_hashes = getattr(request, "block_hashes", None)
        if ext_valid is None or not req_hashes:
            return False
        bp = getattr(self.kv_cache_manager, "block_pool", None)
        hbs = getattr(bp, "hash_block_size", None) or self.block_size
        first_h = ext_start // hbs
        stop_h = (total_hit + hbs - 1) // hbs
        if stop_h > len(req_hashes) or first_h >= stop_h:
            return False
        return all(req_hashes[i] in ext_valid for i in range(first_h, stop_h))

    def _hdlab_ced_record_valid_swa(
        self, request, start_pos, end_pos, svf, full, prune_ext=False
    ):
        if not self.cache_config.enable_prefix_caching or start_pos >= request.num_prompt_tokens:
            return
        blocks = self.kv_cache_manager.get_blocks(request.request_id)
        valid_from = svf + self._hdlab_ced_swa_warmup if svf else 0
        valid = self._hdlab_ced_valid_swa_hashes
        prompt_end = min(end_pos, request.num_prompt_tokens)
        for manager, group in zip(self.kv_cache_manager.coordinator.single_type_managers, blocks.blocks):
            if not manager.kv_cache_spec.prefix_cacheable:
                continue
            bs = manager.block_size
            stop = min((end_pos + bs - 1) // bs, len(group))
            for i in range(start_pos // bs, stop):
                block = group[i]
                valid.pop(block.block_id, None)
                if (full and i * bs >= valid_from
                        and (i + 1) * bs <= prompt_end
                        and not block.is_null and block.block_hash is not None):
                    valid[block.block_id] = block.block_hash
        while len(valid) > self._hdlab_ced_max_hashes:
            valid.popitem(last=False)

        ext_valid = getattr(self, "_hdlab_ced_valid_ext_hashes", None)
        req_hashes = getattr(request, "block_hashes", None)
        if ext_valid is not None and req_hashes:
            bp = getattr(self.kv_cache_manager, "block_pool", None)
            hbs = getattr(bp, "hash_block_size", None) or getattr(self, "block_size", 1)
            stop_h = min((end_pos + hbs - 1) // hbs, len(req_hashes))
            for i in range(start_pos // hbs, stop_h):
                h = req_hashes[i]
                if prune_ext:
                    ext_valid.pop(h, None)
                elif full and i * hbs >= valid_from and (i + 1) * hbs <= prompt_end:
                    ext_valid.pop(h, None)
                    ext_valid[h] = None
            while len(ext_valid) > self._hdlab_ced_max_hashes:
                ext_valid.popitem(last=False)

"""

_VALIDATE_HIT_METHOD = """    def _hdlab_ced_validate_prefix_hit(
        self,
        request: Request,
        new_computed_blocks: KVCacheBlocks,
        num_local: int,
        num_external: int,
        load_kv_async: bool,
    ) -> tuple[KVCacheBlocks, int, int, bool, int]:
        total_hit = num_local + num_external
        request._hdlab_ced_last_marked_blk = 0
        request._hdlab_ced_verified_ext_end = 0
        if total_hit <= 0:
            request._hdlab_swa_valid_from = 0
            return new_computed_blocks, num_local, num_external, load_kv_async, 0

        _valid_hit = (
            self._hdlab_ced_has_valid_ext_swa_at(
                request, new_computed_blocks, num_local, total_hit
            )
            if num_external
            else self._hdlab_ced_has_valid_swa_at(new_computed_blocks, total_hit)
        )
        if _valid_hit:
            request._hdlab_swa_valid_from = 0
            request._hdlab_ced_last_marked_blk = total_hit // self.block_size
            if num_external:
                request._hdlab_ced_verified_ext_end = total_hit
            return (
                new_computed_blocks,
                num_local,
                num_external,
                load_kv_async,
                total_hit,
            )

        split_pos = self._hdlab_ced_split_pos(request)
        if total_hit <= split_pos:
            request._hdlab_swa_valid_from = total_hit
            return (
                new_computed_blocks,
                num_local,
                num_external,
                load_kv_async,
                total_hit,
            )

        max_hit = split_pos
        orig_num_local = num_local
        if num_local > max_hit:
            if max_hit <= 0:
                new_computed_blocks = self.kv_cache_manager.empty_kv_cache_blocks
                num_local = 0
                request.shared_prefix_boundary = 0
            else:
                computed_blk_lists, num_local, num_uncached = (
                    self.kv_cache_manager.coordinator.find_longest_cache_hit(
                        request.block_hashes, max_hit
                    )
                )
                new_computed_blocks = self.kv_cache_manager.create_kv_cache_blocks(
                    computed_blk_lists
                )
                request.shared_prefix_boundary = (
                    num_local + num_uncached if num_uncached else 0
                )

        if self.connector is not None and (
            num_local != orig_num_local or (num_local + num_external) > max_hit
        ):
            if max_hit <= num_local:
                request._hdlab_max_hit_tokens = 0
                try:
                    self.connector.get_num_new_matched_tokens(request, num_local)
                finally:
                    request._hdlab_max_hit_tokens = None
                num_external = 0
                load_kv_async = False
            else:
                partial_tail = num_local % self.block_size
                block_aligned_local = num_local - partial_tail
                request._hdlab_max_hit_tokens = max_hit
                try:
                    ext_tokens, load_kv_async = (
                        self.connector.get_num_new_matched_tokens(
                            request, block_aligned_local
                        )
                    )
                finally:
                    request._hdlab_max_hit_tokens = None
                if ext_tokens is None or ext_tokens <= 0:
                    num_external = 0
                    load_kv_async = False
                elif partial_tail and ext_tokens > partial_tail:
                    new_computed_blocks = (
                        self.kv_cache_manager.truncate_computed_blocks(
                            new_computed_blocks, block_aligned_local
                        )
                    )
                    num_local = block_aligned_local
                    num_external = ext_tokens
                elif partial_tail:
                    num_external = 0
                    load_kv_async = False
                else:
                    num_external = ext_tokens

        new_total = num_local + num_external
        _valid_new = new_total > 0 and (
            self._hdlab_ced_has_valid_ext_swa_at(
                request, new_computed_blocks, num_local, new_total
            )
            if num_external
            else self._hdlab_ced_has_valid_swa_at(new_computed_blocks, new_total)
        )
        if new_total <= 0 or _valid_new:
            request._hdlab_swa_valid_from = 0
            if num_external and _valid_new:
                request._hdlab_ced_verified_ext_end = new_total
        else:
            request._hdlab_swa_valid_from = new_total
        return (
            new_computed_blocks,
            num_local,
            num_external,
            load_kv_async,
            new_total,
        )

"""

if "HDLAB_PREFILL_CED" not in s_sch:
    # 6a. Initialize CED state right after self._skip_zero_block_ids
    old_sch_init = "        self._skip_zero_block_ids: set[int] = set()\n"
    new_sch_init = """        self._skip_zero_block_ids: set[int] = set()
        self._hdlab_ced_init()
"""
    _require(s_sch.count(old_sch_init) == 1, "scheduler.py __init__ anchor not found")
    s_sch = s_sch.replace(old_sch_init, new_sch_init, 1)

    # 6b. Add CED helper methods + tail-boundary alignment in _reserve_prefill_lookahead
    old_rpl = """    def _reserve_prefill_lookahead(
        self,
        request: Request,
        num_computed_tokens: int,
        num_new_tokens: int,
    ) -> int:
        \"\"\"Never end a prefill chunk within num_prefill_lookahead of the
        prefill end.

        At a chunked-prefill boundary, the multi-module MTP drafter consumes
        the next num_prefill_lookahead known prefill tokens as draft inputs. A
        boundary closer to the end than that would make it fall back to
        sampled drafts, permanently polluting the trailing modules' KV caches.
        Either finish the prefill or leave at least num_prefill_lookahead for
        the next chunk. No-op for eagle-family drafters (lookahead 1).
        \"\"\"
        remaining = request.num_tokens - num_computed_tokens - num_new_tokens
        if 0 < remaining < self.num_prefill_lookahead:
            num_new_tokens -= self.num_prefill_lookahead - remaining
        return max(num_new_tokens, 0)"""
    new_rpl = _CED_INIT_METHOD + _CED_SPLIT_METHOD + _PAGE_METHODS + _VALIDATE_HIT_METHOD + """    def _reserve_prefill_lookahead(
        self,
        request: Request,
        num_computed_tokens: int,
        num_new_tokens: int,
    ) -> int:
        \"\"\"Never end a prefill chunk within num_prefill_lookahead of the
        prefill end.

        At a chunked-prefill boundary, the multi-module MTP drafter consumes
        the next num_prefill_lookahead known prefill tokens as draft inputs. A
        boundary closer to the end than that would make it fall back to
        sampled drafts, permanently polluting the trailing modules' KV caches.
        Either finish the prefill or leave at least num_prefill_lookahead for
        the next chunk. No-op for eagle-family drafters (lookahead 1).
        \"\"\"
        if self._hdlab_ced_cut_layer >= 0 and num_new_tokens > 0:
            _ced_split = self._hdlab_ced_split_pos(request)
            if (
                num_computed_tokens < _ced_split
                < num_computed_tokens + num_new_tokens
            ):
                num_new_tokens = _ced_split - num_computed_tokens
        remaining = request.num_tokens - num_computed_tokens - num_new_tokens
        if 0 < remaining < self.num_prefill_lookahead:
            num_new_tokens -= self.num_prefill_lookahead - remaining
        return max(num_new_tokens, 0)"""
    _require(s_sch.count(old_rpl) == 1, "scheduler.py _reserve_prefill_lookahead anchor not found")
    s_sch = s_sch.replace(old_rpl, new_rpl, 1)

    # 6c. Validate prefix cache hit (local GPU + external OffloadingConnector)
    old_hit_anchor = """                    # Total computed tokens (local + external).
                    num_computed_tokens = (
                        num_new_local_computed_tokens + num_external_computed_tokens
                    )
                    assert num_computed_tokens <= request.num_tokens"""
    new_hit_anchor = """                    # Total computed tokens (local + external).
                    num_computed_tokens = (
                        num_new_local_computed_tokens + num_external_computed_tokens
                    )
                    assert num_computed_tokens <= request.num_tokens
                    if self._hdlab_ced_cut_layer >= 0:
                        (
                            new_computed_blocks,
                            num_new_local_computed_tokens,
                            num_external_computed_tokens,
                            load_kv_async,
                            num_computed_tokens,
                        ) = self._hdlab_ced_validate_prefix_hit(
                            request,
                            new_computed_blocks,
                            num_new_local_computed_tokens,
                            num_external_computed_tokens,
                            load_kv_async,
                        )"""
    _require(s_sch.count(old_hit_anchor) == 1, "scheduler.py prefix hit anchor not found")
    s_sch = s_sch.replace(old_hit_anchor, new_hit_anchor, 1)

    # 6d. Compute step CED mode & invalidate local/ext stamps right before SchedulerOutput
    old_so_build = """        scheduler_output = SchedulerOutput(
            scheduled_new_reqs=new_reqs_data,"""
    new_so_build = """        _ced_write_kv_only = False
        _ced_swa_min_pos: dict[str, int] | None = None
        _ced_step_stamps: dict[str, tuple[int, int, int]] = {}
        if self._hdlab_ced_cut_layer >= 0 and total_num_scheduled_tokens > 0:
            if (
                len(num_scheduled_tokens) == 1
                and not scheduled_spec_decode_tokens
                and not scheduled_encoder_inputs
                and self.lora_config is None
            ):
                _only_rid, _only_ntok = next(iter(num_scheduled_tokens.items()))
                _only_req = self.requests[_only_rid]
                _only_end = _only_req.num_computed_tokens + _only_ntok
                if _only_end <= self._hdlab_ced_split_pos(_only_req):
                    _ced_write_kv_only = True
                    _only_req._hdlab_swa_valid_from = _only_end
                    self._hdlab_ced_record_valid_swa(
                        _only_req, _only_req.num_computed_tokens, _only_end, 0, False, True
                    )
            if not _ced_write_kv_only:
                _min_map: dict[str, int] = {}
                for _rid, _ntok in num_scheduled_tokens.items():
                    _req = self.requests[_rid]
                    _start = _req.num_computed_tokens
                    _end = _start + _ntok
                    _svf = min(getattr(_req, "_hdlab_swa_valid_from", 0), _start)
                    if _svf > 0 and _start < _svf + self._hdlab_ced_window:
                        _min_map[_rid] = _svf
                    if _start < _req.num_prompt_tokens:
                        self._hdlab_ced_record_valid_swa(_req, _start, _end, _svf, False)
                        if not scheduled_spec_decode_tokens.get(_rid):
                            _ext_end = getattr(_req, "_hdlab_ced_verified_ext_end", 0)
                            _stamp_start = _start
                            if _ext_end > 0 and _svf == 0:
                                _req._hdlab_ced_verified_ext_end = 0
                                _stamp_start = min(
                                    _start, max(0, _ext_end - self._hdlab_ced_window)
                                )
                            _ced_step_stamps[_rid] = (
                                _stamp_start, min(_end, _req.num_prompt_tokens), _svf
                            )
                if _min_map:
                    _ced_swa_min_pos = _min_map

        scheduler_output = SchedulerOutput(
            scheduled_new_reqs=new_reqs_data,
            hdlab_ced_write_kv_only=_ced_write_kv_only,
            hdlab_ced_swa_min_pos=_ced_swa_min_pos,"""
    _require(s_sch.count(old_so_build) == 1, "scheduler.py SchedulerOutput build anchor not found")
    s_sch = s_sch.replace(old_so_build, new_so_build, 1)

    # 6e. Reset CED tracking on preemption
    old_preempt = """        request.status = RequestStatus.PREEMPTED
        request.num_computed_tokens = 0"""
    new_preempt = """        request.status = RequestStatus.PREEMPTED
        request.num_computed_tokens = 0
        request._hdlab_swa_valid_from = 0
        request._hdlab_ced_last_marked_blk = 0
        request._hdlab_ced_verified_ext_end = 0"""
    _require(s_sch.count(old_preempt) == 1, "scheduler.py _preempt_request anchor not found")
    s_sch = s_sch.replace(old_preempt, new_preempt, 1)

    _stage(sch_p, s_sch)
    print("Patched v1/core/sched/scheduler.py for CED exact/fast + zero-pollution SWA replay")
else:
    print("v1/core/sched/scheduler.py already patched for HDLAB_PREFILL_CED")

# Upgrade previously installed schedulers as well as a fresh installation.
def _replace_method_block(src: str, start_sig: str, end_sig: str, replacement: str) -> str:
    first = src.index(start_sig)
    last = src.index(end_sig, first)
    if src[first:last] != replacement:
        return src[:first] + replacement + src[last:]
    return src

s_sch = _replace_method_block(
    s_sch, "    def _hdlab_ced_init(", "    def _hdlab_ced_split_pos(", _CED_INIT_METHOD
)
s_sch = _replace_method_block(
    s_sch, "    def _hdlab_ced_split_pos(", "    def _hdlab_ced_has_valid_swa_at(", _CED_SPLIT_METHOD
)
s_sch = _replace_method_block(
    s_sch, "    def _hdlab_ced_has_valid_swa_at(", "    def _hdlab_ced_validate_prefix_hit(", _PAGE_METHODS
)
s_sch = _replace_method_block(
    s_sch, "    def _hdlab_ced_validate_prefix_hit(", "    def _reserve_prefill_lookahead(", _VALIDATE_HIT_METHOD
)

_SCHED_BLOCK_NEW = """        _ced_write_kv_only = False
        _ced_swa_min_pos: dict[str, int] | None = None
        _ced_step_stamps: dict[str, tuple[int, int, int]] = {}
        if self._hdlab_ced_cut_layer >= 0 and total_num_scheduled_tokens > 0:
            if (
                len(num_scheduled_tokens) == 1
                and not scheduled_spec_decode_tokens
                and not scheduled_encoder_inputs
                and self.lora_config is None
            ):
                _only_rid, _only_ntok = next(iter(num_scheduled_tokens.items()))
                _only_req = self.requests[_only_rid]
                _only_end = _only_req.num_computed_tokens + _only_ntok
                if _only_end <= self._hdlab_ced_split_pos(_only_req):
                    _ced_write_kv_only = True
                    _only_req._hdlab_swa_valid_from = _only_end
                    self._hdlab_ced_record_valid_swa(
                        _only_req, _only_req.num_computed_tokens, _only_end, 0, False, True
                    )
            if not _ced_write_kv_only:
                _min_map: dict[str, int] = {}
                for _rid, _ntok in num_scheduled_tokens.items():
                    _req = self.requests[_rid]
                    _start = _req.num_computed_tokens
                    _end = _start + _ntok
                    _svf = min(getattr(_req, "_hdlab_swa_valid_from", 0), _start)
                    if _svf > 0 and _start < _svf + self._hdlab_ced_window:
                        _min_map[_rid] = _svf
                    if _start < _req.num_prompt_tokens:
                        self._hdlab_ced_record_valid_swa(_req, _start, _end, _svf, False)
                        if not scheduled_spec_decode_tokens.get(_rid):
                            _ext_end = getattr(_req, "_hdlab_ced_verified_ext_end", 0)
                            _stamp_start = _start
                            if _ext_end > 0 and _svf == 0:
                                _req._hdlab_ced_verified_ext_end = 0
                                _stamp_start = min(
                                    _start, max(0, _ext_end - self._hdlab_ced_window)
                                )
                            _ced_step_stamps[_rid] = (
                                _stamp_start, min(_end, _req.num_prompt_tokens), _svf
                            )
                if _min_map:
                    _ced_swa_min_pos = _min_map

        scheduler_output = SchedulerOutput("""
if _SCHED_BLOCK_NEW not in s_sch:
    _sched_start = s_sch.index("        _ced_write_kv_only = False\n")
    _sched_end = s_sch.index("        scheduler_output = SchedulerOutput(\n", _sched_start) + len("        scheduler_output = SchedulerOutput(\n")
    s_sch = s_sch[:_sched_start] + _SCHED_BLOCK_NEW + "\n" + s_sch[_sched_end:]

_PENDING_RECORD = """        if self._hdlab_ced_cut_layer >= 0:
            if _ced_step_stamps:
                self._hdlab_ced_pending_steps[id(scheduler_output)] = _ced_step_stamps
                while len(self._hdlab_ced_pending_steps) > 1024:
                    self._hdlab_ced_pending_steps.popitem(last=False)
            else:
                self._hdlab_ced_pending_steps.pop(id(scheduler_output), None)

"""
if _PENDING_RECORD not in s_sch:
    _pending_anchor = "        # NOTE(Kuntai): this function is designed for multiple purposes:\n"
    _require(s_sch.count(_pending_anchor) == 1, "scheduler.py pending steps anchor missing")
    s_sch = s_sch.replace(_pending_anchor, _PENDING_RECORD + _pending_anchor, 1)

_POP_STAMPS = """        cudagraph_stats = model_runner_output.cudagraph_stats
        _ced_step_stamps = (
            self._hdlab_ced_pending_steps.pop(id(scheduler_output), None)
            if self._hdlab_ced_cut_layer >= 0
            else None
        )
"""
if _POP_STAMPS not in s_sch:
    _pop_anchor = "        cudagraph_stats = model_runner_output.cudagraph_stats\n"
    _require(s_sch.count(_pop_anchor) == 1, "scheduler.py update_from_output pop anchor missing")
    s_sch = s_sch.replace(_pop_anchor, _POP_STAMPS, 1)

_COMPLETION_NEW = """            # Publish CED page stamps only after the worker completed this prompt range.
            if _ced_step_stamps is not None and not output_is_stale:
                _ced_rng = _ced_step_stamps.get(req_id)
                if _ced_rng is not None:
                    self._hdlab_ced_record_valid_swa(
                        request, _ced_rng[0], _ced_rng[1], _ced_rng[2], True,
                    )
"""
_COMPLETION_OLD = """            # Publish CED page stamps only after the worker completed this prompt range.
            if (self._hdlab_ced_cut_layer >= 0 and not output_is_stale
                    and not request.num_in_flight_tokens
                    and not scheduler_output.hdlab_ced_write_kv_only
                    and not scheduler_output.scheduled_spec_decode_tokens.get(req_id)
                    and request.num_computed_tokens <= request.num_prompt_tokens):
                end = request.num_computed_tokens
                self._hdlab_ced_record_valid_swa(
                    request, end - num_tokens_scheduled, end,
                    getattr(request, "_hdlab_swa_valid_from", 0), True,
                )
"""
_COMPLETION_ANCHOR = "            req_index = model_runner_output.req_id_to_index[req_id]"
if _COMPLETION_NEW not in s_sch:
    if _COMPLETION_OLD in s_sch:
        s_sch = s_sch.replace(_COMPLETION_OLD, _COMPLETION_NEW, 1)
    else:
        _require(s_sch.count(_COMPLETION_ANCHOR) == 1, "scheduler.py completed output anchor missing")
        s_sch = s_sch.replace(_COMPLETION_ANCHOR, _COMPLETION_NEW + _COMPLETION_ANCHOR, 1)

_PREEMPT_RESET_EXT = "        request._hdlab_ced_last_marked_blk = 0\n        request._hdlab_ced_verified_ext_end = 0\n"
if _PREEMPT_RESET_EXT not in s_sch:
    _preempt_blk_anchor = "        request._hdlab_ced_last_marked_blk = 0\n"
    _require(s_sch.count(_preempt_blk_anchor) == 1, "scheduler.py _preempt_request ext reset anchor missing")
    s_sch = s_sch.replace(_preempt_blk_anchor, _PREEMPT_RESET_EXT, 1)

_REMOTE_FAIL_OLD = """        if request.request_id in self.failed_recving_kv_req_ids:
            # Request had KV load failures; num_computed_tokens was already"""
_REMOTE_FAIL_NEW = """        if request.request_id in self.failed_recving_kv_req_ids:
            request._hdlab_ced_verified_ext_end = 0
            # Request had KV load failures; num_computed_tokens was already"""
if _REMOTE_FAIL_NEW not in s_sch:
    _require(s_sch.count(_REMOTE_FAIL_OLD) == 1, "scheduler.py remote kv fail anchor missing")
    s_sch = s_sch.replace(_REMOTE_FAIL_OLD, _REMOTE_FAIL_NEW, 1)

_REMOTE_OK_OLD = """            # Now that the blocks are ready, actually cache them.
            # This will cache the blocks iff caching is enabled.
            self.kv_cache_manager.cache_blocks(request, request.num_computed_tokens)
"""
_REMOTE_OK_NEW = """            # Now that the blocks are ready, actually cache them.
            # This will cache the blocks iff caching is enabled.
            self.kv_cache_manager.cache_blocks(request, request.num_computed_tokens)
            if self._hdlab_ced_cut_layer >= 0:
                _ext_end = getattr(request, "_hdlab_ced_verified_ext_end", 0)
                if _ext_end > 0:
                    request._hdlab_ced_verified_ext_end = 0
                    self._hdlab_ced_record_valid_swa(
                        request, max(0, _ext_end - self._hdlab_ced_window), _ext_end, 0, True,
                    )
"""
if _REMOTE_OK_NEW not in s_sch:
    _require(s_sch.count(_REMOTE_OK_OLD) == 1, "scheduler.py remote kv ok anchor missing")
    s_sch = s_sch.replace(_REMOTE_OK_OLD, _REMOTE_OK_NEW, 1)

if s_sch != sch_p.read_text():
    _stage(sch_p, s_sch)

# ---------------------------------------------------------------------------
# 7. v1/worker/gpu/model_runner.py: consume scheduler_output CED directives
# ---------------------------------------------------------------------------
mr_p = VLLM / "v1/worker/gpu/model_runner.py"
s_mr = mr_p.read_text()
if "HDLAB_PREFILL_CED" not in s_mr:
    old_mr_init = "        self.lora_state = LoraState(max_num_reqs=self.max_num_reqs)\n"
    new_mr_init = """        self.lora_state = LoraState(max_num_reqs=self.max_num_reqs)
        # HDLAB_PREFILL_CED: step flag driven by SchedulerOutput
        self._hdlab_l20_step_all_interm: bool = False
"""
    _require(s_mr.count(old_mr_init) == 1, "model_runner.py __init__ anchor not found")
    s_mr = s_mr.replace(old_mr_init, new_mr_init, 1)

    old_eager_call = """                else:
                    # Eager (NONE): call the raw model directly.
                    model_output = self.model(**model_inputs)"""
    new_eager_call = """                else:
                    # Eager (NONE): HDLAB_PREFILL_CED scheduler-driven dispatch
                    _hdlab_lm = getattr(self.model, "language_model", self.model)
                    _hdlab_lm = getattr(_hdlab_lm, "model", _hdlab_lm)
                    _hdlab_l20_mode = None
                    _hdlab_swa_min_t = None
                    self._hdlab_l20_step_all_interm = False
                    if (
                        not dummy_run
                        and getattr(_hdlab_lm, "_hdlab_layer20_cut", -1) >= 0
                        and self.parallel_config.pipeline_parallel_size == 1
                    ):
                        if getattr(scheduler_output, "hdlab_ced_write_kv_only", False):
                            _hdlab_l20_mode = "write_kv_only"
                            self._hdlab_l20_step_all_interm = True
                        else:
                            _swa_map = getattr(scheduler_output, "hdlab_ced_swa_min_pos", None)
                            if _swa_map:
                                _min_vals = [
                                    int(_swa_map.get(_rid, 0)) for _rid in input_batch.req_ids
                                ]
                                if any(_min_vals):
                                    _hdlab_l20_mode = "clamp_swa"
                                    _hdlab_swa_min_t = torch.tensor(
                                        _min_vals, dtype=torch.int32, device=self.device
                                    )
                    _hdlab_lm._hdlab_layer20_mode = _hdlab_l20_mode
                    _hdlab_lm._hdlab_swa_min_pos = _hdlab_swa_min_t
                    try:
                        model_output = self.model(**model_inputs)
                    finally:
                        _hdlab_lm._hdlab_layer20_mode = None
                        _hdlab_lm._hdlab_swa_min_pos = None"""
    _require(s_mr.count(old_eager_call) == 1, "model_runner.py eager call anchor not found")
    s_mr = s_mr.replace(old_eager_call, new_eager_call, 1)

    old_sample_blk = """        sampler_output, num_sampled, num_rejected = self.sample(
            hidden_states, input_batch, grammar_output
        )"""
    new_sample_blk = """        _hdlab_skip_interm_sample = self._hdlab_l20_step_all_interm
        self._hdlab_l20_step_all_interm = False
        if _hdlab_skip_interm_sample:
            from vllm.v1.worker.gpu.sample.output import SamplerOutput as _HdlabSO
            _nr = input_batch.num_reqs
            _z_tok = torch.zeros((_nr, 1), dtype=torch.int64, device=self.device)
            num_sampled = torch.zeros((_nr,), dtype=torch.int32, device=self.device)
            num_rejected = torch.zeros((_nr,), dtype=torch.int32, device=self.device)
            sampler_output = _HdlabSO(
                sampled_token_ids=_z_tok,
                logprobs_tensors=None,
                num_nans=None,
                num_sampled=num_sampled,
                num_rejected=num_rejected,
            )
        else:
            sampler_output, num_sampled, num_rejected = self.sample(
                hidden_states, input_batch, grammar_output
            )"""
    _require(s_mr.count(old_sample_blk) == 1, "model_runner.py sample block anchor not found")
    s_mr = s_mr.replace(old_sample_blk, new_sample_blk, 1)

    anchor_spec_ctx = """        self.postprocess_sampled(
            input_batch.idx_mapping,
            sampler_output.sampled_token_ids,
            num_sampled,
            num_rejected,
            input_batch.query_start_loc,
        )

        if self.speculator is not None:"""
    new_spec_ctx = """        self.postprocess_sampled(
            input_batch.idx_mapping,
            sampler_output.sampled_token_ids,
            num_sampled,
            num_rejected,
            input_batch.query_start_loc,
        )

        if self.speculator is not None and not _hdlab_skip_interm_sample:"""
    _require(s_mr.count(anchor_spec_ctx) == 1, "model_runner.py speculator anchor not found")
    s_mr = s_mr.replace(anchor_spec_ctx, new_spec_ctx, 1)

    _stage(mr_p, s_mr)
    print("Patched v1/worker/gpu/model_runner.py for HDLAB_PREFILL_CED")
else:
    print("v1/worker/gpu/model_runner.py already patched for HDLAB_PREFILL_CED")

# 7b. Only the eager forward applies the CED directives. A PIECEWISE cudagraph replay of a
#     small CED step (<= max_cudagraph_capture_size tokens) would drop write_kv_only and
#     clamp_swa without an error, so such steps must dispatch to CUDAGraphMode.NONE.
#     Separate marker: images patched before this change get the upgrade in place.
if "HDLAB_CED_FORCE_EAGER" not in s_mr:
    old_dispatch = """        batch_desc, dp_sync = dispatch_cg_and_sync_dp(
            self.cudagraph_manager,
            num_reqs,
            num_toks,
            uniform_tok_count,
            self.dp_size,
            self.dp_rank,
            max_query_len=max_query_len,
            need_eager=is_profile or skip_compiled,
            num_active_loras=num_active_loras,
        )"""
    new_dispatch = """        # HDLAB_CED_FORCE_EAGER: write_kv_only / clamp_swa are applied only by the eager
        # forward below; a cudagraph replay of this step would silently ignore them.
        _hdlab_ced_eager = not dummy_run and bool(
            getattr(scheduler_output, "hdlab_ced_write_kv_only", False)
            or getattr(scheduler_output, "hdlab_ced_swa_min_pos", None)
        )
        batch_desc, dp_sync = dispatch_cg_and_sync_dp(
            self.cudagraph_manager,
            num_reqs,
            num_toks,
            uniform_tok_count,
            self.dp_size,
            self.dp_rank,
            max_query_len=max_query_len,
            need_eager=is_profile or skip_compiled or _hdlab_ced_eager,
            num_active_loras=num_active_loras,
        )"""
    _require(s_mr.count(old_dispatch) == 1, "model_runner.py cudagraph dispatch anchor not found")
    s_mr = s_mr.replace(old_dispatch, new_dispatch, 1)
    _stage(mr_p, s_mr)
    print("Patched v1/worker/gpu/model_runner.py to run CED steps eagerly")
else:
    print("v1/worker/gpu/model_runner.py already runs CED steps eagerly")

_commit()
