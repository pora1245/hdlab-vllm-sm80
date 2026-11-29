# SPDX-License-Identifier: Apache-2.0
"""Opt-in Configurable Bounded Prefill Pruning (HDLAB_PREFILL_PRUNE_LAYER=0|20..39)
for DeepSeek-V4.1 shared-KV architectures (default 0 = disabled).

In DeepSeek-V4.1-Flash, kv_source_layer_ids = [2, 8, 14, 20], engram_layer_ids = [1, 14],
and layers [20..39] share layer 20's uncompressed main KV cache while each layer maintains
a local sliding-window (window_size=128) KV cache.

When HDLAB_PREFILL_PRUNE_LAYER=N (with N in 20..39, e.g. 30, 32, or 20; legacy alias
HDLAB_PREFILL_LAYER20_PRUNE=1 -> N=20):
  - Intermediate prefill chunks (remaining prompt tokens >= sliding_window) run layers
    [0..N-1] normally; if layer N is a KV source (N == 20), layer N runs write_kv_only().
    Layers [N..39], target sampling, and DSpark drafting are skipped.
  - Subsequent chunks clamp SWA to query-local tokens only on layers [N..39].
  - Because unpopulated SWA blocks on layers [N..39] must NOT be reused across requests,
    pruning is automatically disabled when prefix caching or KV offloading is active
    (unless HDLAB_PREFILL_PRUNE_ALLOW_PREFIX_CACHE=1 is explicitly set for isolated runs).
"""
from pathlib import Path

VLLM = Path("/usr/local/lib/python3.12/dist-packages/vllm")

# ---------------------------------------------------------------------------
# 1. attention.py: add DeepseekV4Attention.write_kv_only()
# ---------------------------------------------------------------------------
attn_p = VLLM / "models/deepseek_v4_1/attention.py"
s_attn = attn_p.read_text()
if "def write_kv_only(" not in s_attn:
    anchor = "    def forward(\n        self,\n        positions: torch.Tensor,\n        hidden_states: torch.Tensor,\n        llama_4_scaling: torch.Tensor | None = None,\n    ) -> torch.Tensor:\n"
    assert s_attn.count(anchor) == 1, "attention.py forward anchor not found"
    write_kv_method = '''    def write_kv_only(
        self,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
    ) -> None:
        """HDLAB_PREFILL_LAYER20_PRUNE: write shared KV & indexer K cache only."""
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
    attn_p.write_text(s_attn)
    print("Patched attention.py with write_kv_only()")
else:
    print("attention.py already has write_kv_only()")

# ---------------------------------------------------------------------------
# 2. amd/rocm.py: add CLAMP_TO_QUERY support to _combine_topk_swa_indices
# ---------------------------------------------------------------------------
rocm_p = VLLM / "models/deepseek_v4_1/amd/rocm.py"
s_rocm = rocm_p.read_text()
if "CLAMP_TO_QUERY" not in s_rocm:
    old_k_sig = """    PADDED_TOP_K: tl.constexpr,
    COMBINED_TOPK: tl.constexpr,
):"""
    new_k_sig = """    PADDED_TOP_K: tl.constexpr,
    COMBINED_TOPK: tl.constexpr,
    CLAMP_TO_QUERY: tl.constexpr = False,
):"""
    assert s_rocm.count(old_k_sig) == 1, "rocm.py _combine_topk_swa_indices_kernel sig not found"
    s_rocm = s_rocm.replace(old_k_sig, new_k_sig, 1)

    old_swa_len = """        swa_len = tl.minimum(pos + 1, WINDOW_SIZE)
        swa_len = tl.maximum(swa_len, 0)"""
    new_swa_len = """        if CLAMP_TO_QUERY:
            swa_len = tl.minimum(token_idx_in_query + 1, WINDOW_SIZE)
        else:
            swa_len = tl.minimum(pos + 1, WINDOW_SIZE)
        swa_len = tl.maximum(swa_len, 0)"""
    assert s_rocm.count(old_swa_len) == 1, "rocm.py swa_len line not found"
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
    clamp_to_query: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:"""
    assert s_rocm.count(old_fn_sig) == 1, "rocm.py combine_topk_swa_indices sig not found"
    s_rocm = s_rocm.replace(old_fn_sig, new_fn_sig, 1)

    old_launch = """        PADDED_TOP_K=padded_top_k,
        COMBINED_TOPK=combined_topk,
        num_warps=4,"""
    new_launch = """        PADDED_TOP_K=padded_top_k,
        COMBINED_TOPK=combined_topk,
        CLAMP_TO_QUERY=clamp_to_query,
        num_warps=4,"""
    assert s_rocm.count(old_launch) == 1, "rocm.py combine launch not found"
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
    new_rkey = """            _clamp_swa_q = bool(getattr(self, "_hdlab_clamp_swa_to_query", False))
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
                _clamp_swa_q,
            )"""
    assert s_rocm.count(old_rkey) == 1, "rocm.py ragged_key not found"
    s_rocm = s_rocm.replace(old_rkey, new_rkey, 1)

    old_call = """                    top_k,
                    M,
                    N,
                )"""
    new_call = """                    top_k,
                    M,
                    N,
                    clamp_to_query=_clamp_swa_q,
                )"""
    assert s_rocm.count(old_call) == 1, "rocm.py combine_topk_swa_indices call not found"
    s_rocm = s_rocm.replace(old_call, new_call, 1)

    rocm_p.write_text(s_rocm)
    print("Patched amd/rocm.py with CLAMP_TO_QUERY support")
else:
    print("amd/rocm.py already has CLAMP_TO_QUERY")

# ---------------------------------------------------------------------------
# 3. nvidia/model.py: wire Layer-20 write_kv_only & clamp_swa in TBO + eager loops
# ---------------------------------------------------------------------------
mdl_p = VLLM / "models/deepseek_v4_1/nvidia/model.py"
s_mdl = mdl_p.read_text()
if "HDLAB_PREFILL_LAYER20_PRUNE" not in s_mdl:
    _has_tbo = "HDLAB_PREFILL_TBO_MODEL" in s_mdl

    # 3a. Include clamp_to_query in _hdlab_run_layers_tbo() when TBO is installed
    if _has_tbo:
        old_tbo_loop = """    for idx in range(model.start_layer, model.end_layer):
        layer = model.layers[idx]
        last_layer = layer"""
        new_tbo_loop = """    # HDLAB_PREFILL_LAYER20_PRUNE: cut at max(kv_source_layer_ids) on intermediate chunks
    _l20_mode = getattr(model, "_hdlab_layer20_mode", None)
    _l20_cut = getattr(model, "_hdlab_layer20_cut", -1)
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
        layer.attn._hdlab_clamp_swa_to_query = (
            _l20_mode == "clamp_swa" and _l20_cut >= 0 and idx >= _l20_cut
        )
        last_layer = layer"""
        assert s_mdl.count(old_tbo_loop) == 1, "nvidia/model.py TBO loop anchor not found"
        s_mdl = s_mdl.replace(old_tbo_loop, new_tbo_loop, 1)

        old_tbo_ret = "    return last_layer, hidden_states, residual, post_mix, res_mix, pre_mix, aux_hidden_states, final_aux_recon"
        new_tbo_ret = """    if _l20_mode == "clamp_swa" and _l20_cut >= 0:
        for _ci in range(_l20_cut, model.end_layer):
            model.layers[_ci].attn._hdlab_clamp_swa_to_query = False
    return last_layer, hidden_states, residual, post_mix, res_mix, pre_mix, aux_hidden_states, final_aux_recon"""
        assert s_mdl.count(old_tbo_ret) == 1, "nvidia/model.py TBO return anchor not found"
        s_mdl = s_mdl.replace(old_tbo_ret, new_tbo_ret, 1)

    # 3b. Set self._hdlab_layer20_cut in DeepseekV4Model.__init__
    old_init_anchor = """        self.hc_dim = self.hc_mult * config.hidden_size
        self.rms_norm_eps = config.rms_norm_eps\n"""
    new_init_anchor = """        self.hc_dim = self.hc_mult * config.hidden_size
        self.rms_norm_eps = config.rms_norm_eps
        # HDLAB_PREFILL_LAYER20_PRUNE: configurable cut layer via HDLAB_PREFILL_PRUNE_LAYER=0|20..39
        import os as _hdlab_cut_os
        _kv_srcs = tuple(getattr(config, "kv_source_layer_ids", None) or ())
        _kv_src_max = max(_kv_srcs) if _kv_srcs else -1
        _pl_raw = _hdlab_cut_os.environ.get("HDLAB_PREFILL_PRUNE_LAYER", "").strip()
        if _pl_raw:
            _req_cut = int(_pl_raw)
        elif _hdlab_cut_os.environ.get("HDLAB_PREFILL_LAYER20_PRUNE", "0") == "1":
            _req_cut = _kv_src_max
        else:
            _req_cut = 0
        if _req_cut > 0 and _kv_src_max >= 0:
            _eff_cut = max(_kv_src_max, _req_cut)
            _n_layers = int(getattr(config, "num_hidden_layers", 0))
            self._hdlab_layer20_cut = _eff_cut if _eff_cut < _n_layers else -1
        else:
            self._hdlab_layer20_cut = -1
        self._hdlab_layer20_mode: str | None = None
"""
    assert s_mdl.count(old_init_anchor) == 1, "nvidia/model.py __init__ anchor not found"
    s_mdl = s_mdl.replace(old_init_anchor, new_init_anchor, 1)

    # 3c. Support non-TBO eager loop (both with TBO installed and ENABLE_PCIE_AR=0 builds)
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
            layer.attn._hdlab_clamp_swa_to_query = (
                _l20_mode_fwd == "clamp_swa" and _l20_cut_fwd >= 0 and idx >= _l20_cut_fwd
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
        assert s_mdl.count(old_non_tbo) == 1, "nvidia/model.py non-TBO loop anchor not found"
        s_mdl = s_mdl.replace(old_non_tbo, new_non_tbo, 1)
    else:
        old_raw_loop = """        for idx, layer in enumerate(
            islice(self.layers, self.start_layer, self.end_layer),
            start=self.start_layer,
        ):"""
        new_raw_loop = (
            """        _l20_mode_fwd = getattr(self, "_hdlab_layer20_mode", None)
        _l20_cut_fwd = getattr(self, "_hdlab_layer20_cut", -1)
        for idx, layer in enumerate(
            islice(self.layers, self.start_layer, self.end_layer),
            start=self.start_layer,
        ):
"""
            + _eager_body
        )
        assert s_mdl.count(old_raw_loop) == 1, "nvidia/model.py raw loop anchor not found"
        s_mdl = s_mdl.replace(old_raw_loop, new_raw_loop, 1)

    old_post_loop = """        if layer is not None:
            # Reuse if the last layer was captured as an aux hidden state"""
    new_post_loop = """        if _l20_mode_fwd == "clamp_swa" and _l20_cut_fwd >= 0:
            for _ci in range(_l20_cut_fwd, self.end_layer):
                self.layers[_ci].attn._hdlab_clamp_swa_to_query = False
        if layer is not None:
            # Reuse if the last layer was captured as an aux hidden state"""
    assert s_mdl.count(old_post_loop) == 1, "nvidia/model.py post-loop anchor not found"
    s_mdl = s_mdl.replace(old_post_loop, new_post_loop, 1)

    mdl_p.write_text(s_mdl)
    print("Patched nvidia/model.py for Layer-20 Bounded Prefill Pruning")
else:
    print("nvidia/model.py already patched for Layer-20 Bounded Prefill Pruning")

# ---------------------------------------------------------------------------
# 4. v1/worker/gpu/model_runner.py: classify intermediate chunks & skip sample/DSpark
# ---------------------------------------------------------------------------
mr_p = VLLM / "v1/worker/gpu/model_runner.py"
s_mr = mr_p.read_text()
if "HDLAB_PREFILL_LAYER20_PRUNE" not in s_mr:
    old_mr_init = "        self.lora_state = LoraState(max_num_reqs=self.max_num_reqs)\n"
    new_mr_init = """        self.lora_state = LoraState(max_num_reqs=self.max_num_reqs)
        # HDLAB_PREFILL_LAYER20_PRUNE / HDLAB_PREFILL_PRUNE_LAYER=0|20..39 (default 0 = OFF).
        # Auto-disabled when prefix caching or KV offloading is active unless explicitly overridden.
        import os as _hdlab_l20_os
        _pl_raw = _hdlab_l20_os.environ.get("HDLAB_PREFILL_PRUNE_LAYER", "").strip()
        _pl_req = (
            int(_pl_raw)
            if _pl_raw
            else (20 if _hdlab_l20_os.environ.get("HDLAB_PREFILL_LAYER20_PRUNE", "0") == "1" else 0)
        )
        _has_pc = bool(getattr(self.cache_config, "enable_prefix_caching", False))
        _has_kv_off = getattr(self.vllm_config, "kv_transfer_config", None) is not None
        _allow_pc = _hdlab_l20_os.environ.get("HDLAB_PREFILL_PRUNE_ALLOW_PREFIX_CACHE", "0") == "1"
        if _pl_req > 0 and (_has_pc or _has_kv_off) and not _allow_pc:
            logger.warning(
                "HDLAB_PREFILL_PRUNE_LAYER=%d disabled automatically because prefix caching "
                "(%s) or KV offloading (%s) is active; disable both or set "
                "HDLAB_PREFILL_PRUNE_ALLOW_PREFIX_CACHE=1 for isolated unique-prompt benchmarks.",
                _pl_req, _has_pc, _has_kv_off,
            )
            self._hdlab_l20_prune_enabled = False
        else:
            self._hdlab_l20_prune_enabled = (
                _pl_req > 0 and self.parallel_config.pipeline_parallel_size == 1
            )
        self._hdlab_l20_skipped_end: dict[int, int] = {}
        self._hdlab_l20_step_all_interm: bool = False
"""
    assert s_mr.count(old_mr_init) == 1, "model_runner.py __init__ anchor not found"
    s_mr = s_mr.replace(old_mr_init, new_mr_init, 1)

    old_mr_rem = """        if self.prompt_logprobs_worker is not None:
            self.prompt_logprobs_worker.remove_request(req_id)
        self.lora_state.remove_request(req_id)\n"""
    new_mr_rem = """        if self.prompt_logprobs_worker is not None:
            self.prompt_logprobs_worker.remove_request(req_id)
        self.lora_state.remove_request(req_id)
        self._hdlab_l20_skipped_end.pop(req_idx, None)
"""
    assert s_mr.count(old_mr_rem) == 1, "model_runner.py remove_request anchor not found"
    s_mr = s_mr.replace(old_mr_rem, new_mr_rem, 1)

    old_eager_call = """                else:
                    # Eager (NONE): call the raw model directly.
                    model_output = self.model(**model_inputs)"""
    new_eager_call = """                else:
                    # Eager (NONE): HDLAB_PREFILL_LAYER20_PRUNE classification (opt-in only)
                    _hdlab_lm = getattr(self.model, "language_model", self.model)
                    _hdlab_lm = getattr(_hdlab_lm, "model", _hdlab_lm)
                    _hdlab_l20_mode = None
                    self._hdlab_l20_step_all_interm = False
                    if (
                        self._hdlab_l20_prune_enabled
                        and not dummy_run
                        and getattr(_hdlab_lm, "_hdlab_layer20_cut", -1) >= 0
                        and self.lora_config is None
                        and not scheduler_output.scheduled_encoder_inputs
                        and input_batch.num_reqs > 0
                        and input_batch.num_draft_tokens == 0
                    ):
                        _idx_np = input_batch.idx_mapping_np
                        _qsl_np = input_batch.query_start_loc_np
                        _comp_np = input_batch.num_computed_tokens_np
                        _plen_np = self.req_states.prefill_len.np
                        _has_plp = bool(
                            self.prompt_logprobs_worker is not None
                            and np.any(
                                self.prompt_logprobs_worker.uses_prompt_logprobs[_idx_np]
                            )
                        )
                        _win = int(getattr(self.model_config.hf_text_config, "sliding_window", 128) or 128)
                        _all_interm = (not _has_plp) and (len(_idx_np) == 1)
                        _any_clamp = False
                        for _bi in range(len(_idx_np)):
                            _ri = int(_idx_np[_bi])
                            _st = int(_comp_np[_bi])
                            _ql = int(_qsl_np[_bi + 1] - _qsl_np[_bi])
                            _pl = int(_plen_np[_ri])
                            if _st + _ql + _win > _pl:
                                _all_interm = False
                            _sk_end = self._hdlab_l20_skipped_end.get(_ri)
                            if _sk_end is not None and _st < _sk_end + _win:
                                _any_clamp = True
                        if _all_interm:
                            _hdlab_l20_mode = "write_kv_only"
                            self._hdlab_l20_step_all_interm = True
                            _ri0 = int(_idx_np[0])
                            _end0 = int(_comp_np[0]) + int(_qsl_np[1] - _qsl_np[0])
                            self._hdlab_l20_skipped_end[_ri0] = max(
                                self._hdlab_l20_skipped_end.get(_ri0, 0), _end0
                            )
                        elif _any_clamp:
                            _hdlab_l20_mode = "clamp_swa"
                            for _bi in range(len(_idx_np)):
                                _ri = int(_idx_np[_bi])
                                _sk_end = self._hdlab_l20_skipped_end.get(_ri)
                                if _sk_end is not None:
                                    _end_i = int(_comp_np[_bi]) + int(_qsl_np[_bi + 1] - _qsl_np[_bi])
                                    if _end_i >= _sk_end + _win:
                                        self._hdlab_l20_skipped_end.pop(_ri, None)
                    _hdlab_lm._hdlab_layer20_mode = _hdlab_l20_mode
                    try:
                        model_output = self.model(**model_inputs)
                    finally:
                        _hdlab_lm._hdlab_layer20_mode = None"""
    assert s_mr.count(old_eager_call) == 1, "model_runner.py eager call anchor not found"
    s_mr = s_mr.replace(old_eager_call, new_eager_call, 1)

    # Also skip sample() + speculator.propose() on all_intermediate chunks (zero output tokens)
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
    assert s_mr.count(old_sample_blk) == 1, "model_runner.py sample block anchor not found"
    s_mr = s_mr.replace(old_sample_blk, new_sample_blk, 1)

    old_spec_blk = "        if self.speculator is not None:\n"
    # Replace only the one inside sample_tokens (the second occurrence after mm_inputs)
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
    assert s_mr.count(anchor_spec_ctx) == 1, "model_runner.py speculator anchor not found"
    s_mr = s_mr.replace(anchor_spec_ctx, new_spec_ctx, 1)

    mr_p.write_text(s_mr)
    print("Patched v1/worker/gpu/model_runner.py for Layer-20 Bounded Prefill Pruning")
else:
    print("v1/worker/gpu/model_runner.py already patched for Layer-20 Bounded Prefill Pruning")

