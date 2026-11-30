# SPDX-License-Identifier: Apache-2.0
"""Idempotently wire HDLAB Clean-Room 2-Microbatch Compute<->CE-DMA Prefill Overlap
(HDLAB_PREFILL_TBO=1) for DeepSeek-V4.1-Flash on TP4 PCIe multi-GPU hosts.

Architecture (zero attn_metadata slicing, zero decode overhead, zero extra weight VRAM):
  For eager pure-prefill chunks with M >= HDLAB_PREFILL_TBO_MIN_M (default 1024),
  split M into two balanced slices A = [0:m0] and B = [m0:M] (m0 = (M//2) & ~3) and
  pipeline all 4 AllReduce edges per decoder layer onto the PCIe Copy Engine comm stream:
    Edge 1: AR_attn(A)  [CE DMA, 0 SMs] || qkv/wq_b/MLA/o_proj(B)        (100% hidden on causal layers)
    Edge 2: AR_attn(B)  [CE DMA, 0 SMs] || MoE_local(A)                  (100% hidden)
    Edge 3: AR_moe(A)   [CE DMA, 0 SMs] || MoE_local(B)                  (100% hidden)
    Edge 4: AR_moe(B,L) [CE DMA, 0 SMs] || mHC_attn/qkv/wq_b/MLA(A,L+1)  (100% hidden on causal layers)

  Fused q8_unpack + signal(q8_done) + mHC post-collapse + RMSNorm (HDLAB_Q8_MHC_FUSE=1)
  eliminates standalone q8_unpack launches and [M/2, 5120] BF16 HBM round-trips on
  Edges 1, 2, and 4 without delaying Edge 4 launch (Edge 3 keeps async unpack hidden
  inside MoE(B)).

  On single-sequence non-KV-source, non-index-source layers (~30/37 Edge-4 layers),
  Causal Edge-4 (HDLAB_PREFILL_CAUSAL_EDGE4=1) runs QNormRopeKVInsert(A) + MLA(A)
  directly inside Edge 4 during AR_moe(B) (strictly causal: slice A never attends to
  slice B), eliminating exposed AR wait on BOTH Edge 4 and Edge 1 as well as all 4
  per-layer torch.cat copies.

  Engram layers (L1, L14) execute on the full contiguous M-token residual stream
  (preserving exact depthwise Conv1D across the m0 boundary). Decode / CUDA-Graph
  batches (M < 1024 or capturing or num_decodes > 0) never enter this path.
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
# 1. ampere_sparse.py: allow skipping duplicate wo_a FP8->BF16 dequant on slice B
# ---------------------------------------------------------------------------
amp_p = VLLM / "models/deepseek_v4_1/ampere/ampere_sparse.py"
s1 = amp_p.read_text()
if "HDLAB_PREFILL_TBO_WOA" not in s1:
    old1 = '        if getattr(self, "_dsv41_wo_a_freed", False):'
    new1 = '        # HDLAB_PREFILL_TBO_WOA: reuse already-dequantized wo_a BF16 on slice B\n        if getattr(self, "_dsv41_wo_a_freed", False) and not getattr(self, "_hdlab_skip_wo_a_dequant", False):'
    _require(s1.count(old1) == 1, "ampere_sparse.py wo_a anchor not found")
    _stage(amp_p, s1.replace(old1, new1, 1))
    print("Patched ampere_sparse.py for wo_a slice-B reuse")
else:
    print("ampere_sparse.py already patched for TBO")

# ---------------------------------------------------------------------------
# 2. rocm.py: Edge 1 inside _forward_prefill (MLA(A)+o_proj(A) || AR(A) || MLA(B)+o_proj(B))
# ---------------------------------------------------------------------------
rocm_p = VLLM / "models/deepseek_v4_1/amd/rocm.py"
s2 = rocm_p.read_text()
if "HDLAB_PREFILL_TBO_EDGE1" not in s2:
    old2 = """            rocm_sparse_attn_prefill(
                q=q[query_start:query_end],
                kv=kv.view(-1, 1, q.shape[-1]),
                indices=None,
                topk_length=None,
                scale=self.scale,
                head_dim=self.head_dim,
                nope_head_dim=self.nope_head_dim,
                rope_head_dim=self.rope_head_dim,
                attn_sink=self.attn_sink,
                output=output[query_start:query_end],
                ragged_indices=ragged_indices,
                ragged_indptr=ragged_indptr,
            )"""
    new2 = """            # HDLAB_PREFILL_TBO_EDGE1: overlap AR_attn(A) on Copy Engine with MLA(B)+o_proj(B)
            _tbo_ctx = getattr(self, "_hdlab_tbo_ctx", None)
            if (
                _tbo_ctx is not None
                and num_chunks == 1
                and query_start == 0
                and query_end == q.shape[0]
                and 0 < _tbo_ctx["m0"] < query_end
            ):
                _m0 = _tbo_ctx["m0"]
                _pcie_ce = _tbo_ctx["pcie_ce"]
                _comm = _tbo_ctx["comm"]
                _q8_fuse = _tbo_ctx.get("q8_fuse", False)
                _kv_3d = kv.view(-1, 1, q.shape[-1])
                _ir_A = [False]
                rocm_sparse_attn_prefill(
                    q=q[:_m0],
                    kv=_kv_3d,
                    indices=None,
                    topk_length=None,
                    scale=self.scale,
                    head_dim=self.head_dim,
                    nope_head_dim=self.nope_head_dim,
                    rope_head_dim=self.rope_head_dim,
                    attn_sink=self.attn_sink,
                    output=output[:_m0],
                    ragged_indices=ragged_indices,
                    ragged_indptr=ragged_indptr[: _m0 + 1],
                    inv_rope_positions=positions[:_m0],
                    inv_rope_cos_sin=self.rotary_emb.cos_sin_cache,
                    inv_rope_done=_ir_A,
                )
                self._hdlab_skip_inv_rope = _ir_A[0]
                _comm._hdlab_defer_ar_active = True
                _comm._hdlab_defer_ar_count = 0
                try:
                    _a_part_A = self._o_proj(
                        output[:_m0, : self.n_local_heads, :], positions[:_m0]
                    )
                finally:
                    _comm._hdlab_defer_ar_active = False
                    self._hdlab_skip_inv_rope = False
                assert _comm._hdlab_defer_ar_count == 1, (
                    f"HDLAB TBO Edge1A expected 1 deferred AR, got {_comm._hdlab_defer_ar_count}"
                )
                if _q8_fuse:
                    _h_attn_A = _pcie_ce.all_reduce_gather_only_async_start(_a_part_A)
                else:
                    _h_attn_A = _pcie_ce.all_reduce_async_start(_a_part_A)

                _ir_B = [False]
                rocm_sparse_attn_prefill(
                    q=q[_m0:query_end],
                    kv=_kv_3d,
                    indices=None,
                    topk_length=None,
                    scale=self.scale,
                    head_dim=self.head_dim,
                    nope_head_dim=self.nope_head_dim,
                    rope_head_dim=self.rope_head_dim,
                    attn_sink=self.attn_sink,
                    output=output[_m0:query_end],
                    ragged_indices=ragged_indices,
                    ragged_indptr=ragged_indptr[_m0:],
                    inv_rope_positions=positions[_m0:query_end],
                    inv_rope_cos_sin=self.rotary_emb.cos_sin_cache,
                    inv_rope_done=_ir_B,
                )
                self._hdlab_skip_wo_a_dequant = True
                self._hdlab_skip_inv_rope = _ir_B[0]
                _comm._hdlab_defer_ar_active = True
                _comm._hdlab_defer_ar_count = 0
                try:
                    _a_part_B = self._o_proj(
                        output[_m0:query_end, : self.n_local_heads, :],
                        positions[_m0:query_end],
                    )
                finally:
                    _comm._hdlab_defer_ar_active = False
                    self._hdlab_skip_wo_a_dequant = False
                    self._hdlab_skip_inv_rope = False
                assert _comm._hdlab_defer_ar_count == 1, (
                    f"HDLAB TBO Edge1B expected 1 deferred AR, got {_comm._hdlab_defer_ar_count}"
                )
                if _q8_fuse:
                    _pcie_ce.all_reduce_gather_only_async_wait(_h_attn_A)
                    _tbo_ctx["attn_res"] = (None, _a_part_B, True)
                else:
                    _a_out_A = _pcie_ce.all_reduce_async_wait(_h_attn_A)
                    _h_attn_B = _pcie_ce.all_reduce_async_start(_a_part_B)
                    _tbo_ctx["attn_res"] = (_a_out_A, _h_attn_B, False)
            else:
                rocm_sparse_attn_prefill(
                    q=q[query_start:query_end],
                    kv=kv.view(-1, 1, q.shape[-1]),
                    indices=None,
                    topk_length=None,
                    scale=self.scale,
                    head_dim=self.head_dim,
                    nope_head_dim=self.nope_head_dim,
                    rope_head_dim=self.rope_head_dim,
                    attn_sink=self.attn_sink,
                    output=output[query_start:query_end],
                    ragged_indices=ragged_indices,
                    ragged_indptr=ragged_indptr,
                )"""
    _require(s2.count(old2) == 1, "rocm.py rocm_sparse_attn_prefill anchor not found")
    _stage(rocm_p, s2.replace(old2, new2, 1))
    print("Patched rocm.py for HDLAB TBO Edge 1 (with fused q8 support)")
else:
    print("rocm.py already patched for TBO")

# ---------------------------------------------------------------------------
# 3. attention.py: Edge 4 pre-projected QKV entry + Edge 1 early return
# ---------------------------------------------------------------------------
attn_p = VLLM / "models/deepseek_v4_1/attention.py"
s3 = attn_p.read_text()
if "HDLAB_PREFILL_TBO_ATTN" not in s3:
    old3a = """        # Keep the attention input preparation in the captured graph. Only the
        # sparse indexer and MLA attention run in the eager break below.
        qr_kv, kv_score, indexer_weights = self._run_parallel_input_projections(
            hidden_states
        )
        qr, qr_scale, kv = self._split_qkv_and_norm(qr_kv)

        self._prepare_and_attn_fn(
            hidden_states,
            qr,
            kv,
            qr_scale,
            kv_score,
            indexer_weights,
            positions,
            o_padded,
        )
        o = o_padded[:, : self.n_local_heads, :]

        # Inverse-RoPE + wo_a + wo_b output projection (platform-specific).
        return self._o_proj(o, positions)"""
    new3a = """        # HDLAB_PREFILL_TBO_ATTN: support pre-projected QKV (Edge 4) and
        # fused split MLA+o_proj+async-AR result (Edge 1).
        _tbo_ctx = getattr(self, "_hdlab_tbo_ctx", None)
        if _tbo_ctx is not None and _tbo_ctx.get("pre_qkv") is not None:
            qr, qr_scale, kv, _pre_q, kv_score, indexer_weights = _tbo_ctx.pop("pre_qkv")
            _tbo_ctx["pre_q"] = _pre_q
        else:
            qr_kv, kv_score, indexer_weights = self._run_parallel_input_projections(
                hidden_states
            )
            qr, qr_scale, kv = self._split_qkv_and_norm(qr_kv)

        self._prepare_and_attn_fn(
            hidden_states,
            qr,
            kv,
            qr_scale,
            kv_score,
            indexer_weights,
            positions,
            o_padded,
        )
        if _tbo_ctx is not None and _tbo_ctx.get("attn_res") is not None:
            return _tbo_ctx["attn_res"]

        o = o_padded[:, : self.n_local_heads, :]
        if _tbo_ctx is not None:
            # Fallback for multi-chunk prefill: still split _o_proj(A) || _o_proj(B)
            _m0 = _tbo_ctx["m0"]
            _pcie_ce = _tbo_ctx["pcie_ce"]
            _comm = _tbo_ctx["comm"]
            _q8_fuse = _tbo_ctx.get("q8_fuse", False)
            _comm._hdlab_defer_ar_active = True
            _comm._hdlab_defer_ar_count = 0
            try:
                _a_part_A = self._o_proj(o[:_m0], positions[:_m0])
            finally:
                _comm._hdlab_defer_ar_active = False
            assert _comm._hdlab_defer_ar_count == 1
            if _q8_fuse:
                _h_attn_A = _pcie_ce.all_reduce_gather_only_async_start(_a_part_A)
            else:
                _h_attn_A = _pcie_ce.all_reduce_async_start(_a_part_A)
            self._hdlab_skip_wo_a_dequant = True
            _comm._hdlab_defer_ar_active = True
            _comm._hdlab_defer_ar_count = 0
            try:
                _a_part_B = self._o_proj(o[_m0:], positions[_m0:])
            finally:
                _comm._hdlab_defer_ar_active = False
                self._hdlab_skip_wo_a_dequant = False
            assert _comm._hdlab_defer_ar_count == 1
            if _q8_fuse:
                _pcie_ce.all_reduce_gather_only_async_wait(_h_attn_A)
                return (None, _a_part_B, True)
            _a_out_A = _pcie_ce.all_reduce_async_wait(_h_attn_A)
            _h_attn_B = _pcie_ce.all_reduce_async_start(_a_part_B)
            return (_a_out_A, _h_attn_B, False)

        # Inverse-RoPE + wo_a + wo_b output projection (platform-specific).
        return self._o_proj(o, positions)"""
    _require(s3.count(old3a) == 1, "attention.py forward anchor not found")
    s3 = s3.replace(old3a, new3a, 1)

    old3b = """        def project_query_and_cache_kv() -> torch.Tensor:
            q = self._wq_b_proj(qr, qr_scale).view(
                -1, self.n_local_heads, self.head_dim
            )
            return self._fused_qnorm_rope_kv_insert(q, kv, positions, attn_metadata)"""
    new3b = """        def project_query_and_cache_kv() -> torch.Tensor:
            _tbo_ctx = getattr(self, "_hdlab_tbo_ctx", None)
            _pre_q = _tbo_ctx.pop("pre_q", None) if _tbo_ctx is not None else None
            if _pre_q is not None:
                q = _pre_q.view(-1, self.n_local_heads, self.head_dim)
            else:
                q = self._wq_b_proj(qr, qr_scale).view(
                    -1, self.n_local_heads, self.head_dim
                )
            return self._fused_qnorm_rope_kv_insert(q, kv, positions, attn_metadata)"""
    _require(s3.count(old3b) == 1, "attention.py project_query_and_cache_kv anchor not found")
    s3 = s3.replace(old3b, new3b, 1)
    _stage(attn_p, s3)
    print("Patched attention.py for HDLAB TBO")
else:
    print("attention.py already patched for TBO")

# ---------------------------------------------------------------------------
# 4. nvidia/model.py: 4-edge layer pipeline + Causal Edge-4 MLA(A) + Fused q8+mHC
# ---------------------------------------------------------------------------
mdl_p = VLLM / "models/deepseek_v4_1/nvidia/model.py"
s4 = mdl_p.read_text()
helper_code = '''
# HDLAB_PREFILL_TBO_MODEL: clean-room 4-edge 2-microbatch Compute<->CE-DMA overlap
def _hdlab_maybe_get_tbo_env(model, hidden_states):
    if _dsv41_os.environ.get("HDLAB_PREFILL_TBO", "1") == "0":
        return None
    if (
        hidden_states.dim() != 2
        or torch.cuda.is_current_stream_capturing()
        or model.use_sequence_parallel
        or model.use_mega_moe
        or get_pp_group().world_size != 1
        or get_tensor_model_parallel_world_size() != 4
        or _dsv41_dbg_dump_dir()
        or _dsv41_gdump_dir()
        or _dsv41_dbg_timing()
        or _dsv41_dbg_stats()
    ):
        return None
    min_m = int(_dsv41_os.environ.get("HDLAB_PREFILL_TBO_MIN_M", "1024"))
    M = hidden_states.shape[0]
    if M < min_m:
        return None
    if not is_forward_context_available():
        return None
    attn_meta = get_forward_context().attn_metadata
    if not isinstance(attn_meta, dict):
        return None
    first_layer = model.layers[model.start_layer]
    swa_layer = getattr(first_layer.attn, "swa_cache_layer", None)
    if swa_layer is None:
        return None
    swa_meta = attn_meta.get(swa_layer.prefix)
    if swa_meta is None or swa_meta.num_decodes != 0 or swa_meta.num_prefills < 1:
        return None
    from vllm.distributed import get_tp_group
    comm = getattr(get_tp_group(), "device_communicator", None)
    pcie_ce = getattr(comm, "pcie_ce_ar_comm", None)
    if pcie_ce is None or pcie_ce.impl not in ("ce-int8", "ce-fp8"):
        return None
    m0 = (M // 2) & ~3
    m1 = M - m0
    if m0 < 256 or m1 < 256:
        return None
    if not (pcie_ce.supports(hidden_states[:m0]) and pcie_ce.supports(hidden_states[m0:])):
        return None
    return (m0, pcie_ce, comm)


def _hdlab_call_ffn_deferred(layer, x_slice, ids_slice, comm, pcie_ce, split_async=True):
    comm._hdlab_defer_ar_active = True
    comm._hdlab_defer_ar_allow_moe_epilogue = True
    comm._hdlab_defer_ar_count = 0
    try:
        out = layer.ffn(x_slice, ids_slice)
    finally:
        comm._hdlab_defer_ar_active = False
        comm._hdlab_defer_ar_allow_moe_epilogue = False
    assert comm._hdlab_defer_ar_count == 1, (
        f"HDLAB TBO MoE expected 1 deferred AR, got {comm._hdlab_defer_ar_count}"
    )
    moe_ep = pcie_ce.moe_epilogue_take(comm, out, split_async=split_async)
    return out, moe_ep


def _hdlab_can_causal_edge4(attn, M):
    """Check if non-KV-source, non-index-source single-sequence layer can run
    causal MLA(A) directly inside Edge 4 during AR_moe(B) with zero exposed wait."""
    if _dsv41_os.environ.get("HDLAB_PREFILL_CAUSAL_EDGE4", "1") == "0":
        return None
    if (
        attn.is_kv_source
        or attn.is_index_source
        or attn.compressor is not None
        or attn.indexer is not None
        or attn.swa_cache_layer.kv_cache.dtype != torch.uint8
    ):
        return None
    attn_meta = get_forward_context().attn_metadata
    if not isinstance(attn_meta, dict):
        return None
    swa_meta = attn_meta.get(attn.swa_cache_layer.prefix)
    if (
        swa_meta is None
        or swa_meta.num_decodes != 0
        or swa_meta.num_prefills != 1
        or swa_meta.prefill_seq_lens is None
        or swa_meta.prefill_gather_lens is None
    ):
        return None
    swa_only = attn.compress_ratio == 0
    rocm_meta = None if swa_only else attn_meta.get(attn.compressed_cache_prefix)
    if not swa_only and rocm_meta is None:
        return None
    N_kv = 0 if swa_only else (attn.max_model_len + attn.compress_ratio - 1) // attn.compress_ratio
    M_kv = N_kv + attn.window_size + attn.max_num_batched_tokens
    _clamp_swa_q = bool(getattr(attn, "_hdlab_clamp_swa_to_query", False))
    ragged_key_10 = (
        swa_only,
        attn.compress_ratio,
        0,
        1,
        0,
        M,
        M_kv,
        N_kv,
        attn.topk_indices_buffer.data_ptr(),
        _clamp_swa_q,
    )
    cached_ragged = getattr(swa_meta, "_cached_prefill_ragged", None)
    if cached_ragged is None:
        return None
    _ck = cached_ragged[0]
    if _ck != ragged_key_10 and not (not _clamp_swa_q and _ck == ragged_key_10[:9]):
        return None
    return (swa_meta, rocm_meta, swa_only, M_kv, N_kv, cached_ragged[1], cached_ragged[2])


def _hdlab_swa_prefix_rows(seq_b, gather_b, m0, m1, window):
    """Return the preserved SWA row count, or None if the gather origin moves.

    >>> _hdlab_swa_prefix_rows(7, 7, 3, 2, 8)
    5
    >>> _hdlab_swa_prefix_rows(18, 15, 4, 4, 8)
    11
    >>> _hdlab_swa_prefix_rows(18, 8, 4, 4, 8) is None
    True
    """
    if not (window > 0 and seq_b >= m0 + m1 and m0 > 0 and m1 > 0):
        return None
    seq_a = seq_b - m1
    # Prefill gathers the union of causal windows for all queries in the chunk.
    # A needs its m0 rows and at most window-1 preceding rows. Ragged indices
    # for BOTH slices are relative to the actual full-chunk origin below.
    gather_a = min(seq_a, m0 + window - 1)
    if seq_a - gather_a != seq_b - gather_b:
        return None
    return gather_a


def _hdlab_run_causal_edge4_attn(
    layer,
    positions,
    m0,
    M,
    pcie_ce,
    comm,
    q8_fuse,
    f_out_A,
    moe_A_fused,
    h_moe_B,
    moe_B_fused,
    res_A,
    res_B,
    post_A,
    post_B,
    comb_A,
    comb_B,
    pre_A,
    pre_B,
    causal_info,
    swa_splits,
):
    """Run causal MLA(A) during AR_moe(B) (Edge 4 -> 0 us exposed) and
    qkv(B)+wq_b(B)+MLA(B)+o_proj(B) during AR_attn(A) (Edge 1 -> 0 us exposed),
    with zero torch.cat copies."""
    from vllm.models.deepseek_v4_1.amd.rocm import (
        DeepseekV41ROCMAiterMLAAttention,
        current_workspace_manager,
        dequantize_and_gather_k_cache,
        rocm_sparse_attn_prefill,
    )

    swa_meta, rocm_meta, swa_only, M_kv, N_kv, ragged_indices, ragged_indptr = causal_info
    attn = layer.attn
    swa_k_cache = attn.swa_cache_layer.kv_cache
    swa_kv_2d = swa_k_cache.view(swa_k_cache.shape[0], -1)
    cos_sin = attn.rotary_emb.cos_sin_cache
    seq_lens = swa_meta.prefill_seq_lens[:1]
    gather_lens = swa_meta.prefill_gather_lens[:1]
    swa_bt = swa_meta.block_table[:1]

    # Resolve device lengths once per shared metadata/window in this forward,
    # before A's gather. No scalar read or length kernel on subsequent layers.
    split_key = (id(swa_meta), attn.window_size)
    if split_key not in swa_splits:
        seq_b, gather_b = torch.stack((seq_lens[0], gather_lens[0])).tolist()
        m1 = M - m0
        prefix = _hdlab_swa_prefix_rows(seq_b, gather_b, m0, m1, attn.window_size)
        if prefix is not None:
            # B writes different in-page offsets on the split page. A repeated
            # physical page elsewhere in the span can wrap onto a saved row.
            block = swa_meta.block_size
            first_page = (seq_b - gather_b) // block
            last_page = (seq_b - 1) // block
            if first_page != last_page:
                pages = swa_bt[0, first_page:last_page + 1].tolist()
                if len(set(pages)) != last_page - first_page + 1:
                    prefix = None
        swa_splits[split_key] = None if prefix is None else (
            prefix, seq_lens - m1, gather_lens - m1, torch.full_like(gather_lens, m1)
        )
    split = swa_splits[split_key]

    # --- EDGE 4 (overlapped with AR_moe(B) on comm_stream): fused q8_unpack+mHC(A) + qkv/wq_b(A) + QNormRope(A) + MLA(A) ---
    res_A, post_A, comb_A, x_A, attn_pre_A = _dsv41_mhc_post_pre(
        None if moe_A_fused else f_out_A, res_A, post_A, comb_A, pre_A,
        layer.hc_attn_fn, layer.hc_attn_scale, layer.hc_attn_base,
        layer.rms_norm_eps, layer.hc_eps, layer.hc_eps,
        layer.hc_post_alpha, layer.hc_sinkhorn_iters,
        layer.attn_norm.weight, layer.attn_norm.variance_epsilon,
        do_post=True,
        q8_fused_pcie=(pcie_ce if moe_A_fused else None),
    )
    f_out_A = None
    qr_kv_A, _, _ = attn._run_parallel_input_projections(x_A)
    x_A = None
    qr_A, qr_scale_A, kv_A = attn._split_qkv_and_norm(qr_kv_A)
    qr_kv_A = None
    q_A = attn._wq_b_proj(qr_A, qr_scale_A).view(m0, attn.n_local_heads, attn.head_dim)
    qr_A = None
    q_A = torch.ops._C.fused_deepseek_v4_qnorm_rope_kv_rope_quant_insert(
        q_A, kv_A, swa_kv_2d, swa_meta.slot_mapping[:m0], positions[:m0],
        cos_sin, attn.padded_heads, attn.eps, swa_meta.block_size, False,
    )
    kv_A = None

    manager = current_workspace_manager()
    rows = M_kv if split is None else N_kv + split[0] + (M - m0)
    shape = (1, rows, attn.head_dim)
    shape_dtype = (shape, torch.bfloat16)
    retain = getattr(manager, "get_retained", None)
    key = object()  # only this A/B pair may claim a hit
    private_ws = False
    if retain is not None:
        kv_ws, _ = retain(key, *shape_dtype)
    elif split is not None:
        # Persistent per-device TBO KV workspace: allocated/grown lazily ONCE
        # (zero per-layer mem_get_info() or torch.empty() allocator churn!).
        _ws_map = getattr(DeepseekV41ROCMAiterMLAAttention, "_hdlab_tbo_kv_ws", None)
        if _ws_map is None:
            _ws_map = {}
            DeepseekV41ROCMAiterMLAAttention._hdlab_tbo_kv_ws = _ws_map
        _dev_idx = q_A.device.index
        _tbo_ws = _ws_map.get(_dev_idx)
        if _tbo_ws is not None and _tbo_ws.shape[1] >= rows and _tbo_ws.shape[2] == attn.head_dim:
            kv_ws = _tbo_ws[:, :rows, :]
            private_ws = True
        else:
            if _tbo_ws is not None:
                _ws_map.pop(_dev_idx, None)
                _tbo_ws = None
            _need_b = rows * attn.head_dim * 2
            _free_b, _ = torch.cuda.mem_get_info(q_A.device)
            _cached_free = max(
                0,
                torch.cuda.memory_reserved(q_A.device)
                - torch.cuda.memory_allocated(q_A.device),
            )
            if (_free_b + _cached_free) > (_need_b + (32 << 20)):
                try:
                    _tbo_ws = torch.empty(shape, dtype=torch.bfloat16, device=q_A.device)
                    _ws_map[_dev_idx] = _tbo_ws
                    kv_ws = _tbo_ws
                    private_ws = True
                except torch.OutOfMemoryError:
                    kv_ws = manager.get_simultaneous(shape_dtype)[0]
            else:
                kv_ws = manager.get_simultaneous(shape_dtype)[0]
    else:
        kv_ws = manager.get_simultaneous(shape_dtype)[0]

    def gather_compressed(kv_ws):
        comp_k = attn._compressed_kv_cache()
        _dev_idx = kv_ws.device.index
        _comp_len = min(int(rocm_meta.max_seq_len) // attn.compress_ratio, N_kv)
        _kv_key = (id(rocm_meta), comp_k.data_ptr(), 0, attn.compress_ratio, _comp_len)
        _buf_map = getattr(DeepseekV41ROCMAiterMLAAttention, "_hdlab_kv_deq_bufs", None)
        _key_map = getattr(DeepseekV41ROCMAiterMLAAttention, "_hdlab_kv_deq_keys", None)
        _cbuf = _buf_map.get(_dev_idx) if _buf_map is not None else None
        _prev_key = _key_map.get(_dev_idx) if _key_map is not None else None
        if (
            _prev_key == _kv_key
            and _cbuf is not None
            and 0 < _comp_len <= _cbuf.shape[0]
        ):
            kv_ws[0, :_comp_len].copy_(_cbuf[:_comp_len])
        else:
            dequantize_and_gather_k_cache(
                kv_ws[:1],
                comp_k,
                seq_lens=seq_lens // attn.compress_ratio,
                gather_lens=None,
                block_table=rocm_meta.block_table[:1],
                block_size=rocm_meta.block_size // attn.compress_ratio,
                offset=0,
                use_fnuz=False,
            )

    if not swa_only:
        gather_compressed(kv_ws)
    dequantize_and_gather_k_cache(
        kv_ws[:1],
        swa_k_cache,
        seq_lens=seq_lens if split is None else split[1],
        gather_lens=gather_lens if split is None else split[2],
        block_table=swa_bt,
        block_size=swa_meta.block_size,
        offset=N_kv,
        use_fnuz=False,
    )
    o_A = torch.empty((m0, attn.padded_heads, attn.head_dim), dtype=q_A.dtype, device=q_A.device)
    _ir_A = [False]
    rocm_sparse_attn_prefill(
        q=q_A,
        kv=kv_ws.view(-1, 1, attn.head_dim),
        indices=None,
        topk_length=None,
        scale=attn.scale,
        head_dim=attn.head_dim,
        nope_head_dim=attn.nope_head_dim,
        rope_head_dim=attn.rope_head_dim,
        attn_sink=attn.attn_sink,
        output=o_A,
        ragged_indices=ragged_indices,
        ragged_indptr=ragged_indptr[: m0 + 1],
        inv_rope_positions=positions[:m0],
        inv_rope_cos_sin=cos_sin,
        inv_rope_done=_ir_A,
    )
    q_A = None

    # --- Run _o_proj_local(A) BEFORE waiting AR_moe(B) to hide o_proj(A) behind MoE straggler tail ---
    attn._hdlab_skip_inv_rope = _ir_A[0]
    comm._hdlab_defer_ar_active = True
    comm._hdlab_defer_ar_count = 0
    try:
        a_part_A = attn._o_proj(o_A[:, : attn.n_local_heads, :], positions[:m0])
    finally:
        comm._hdlab_defer_ar_active = False
        attn._hdlab_skip_inv_rope = False
    assert comm._hdlab_defer_ar_count == 1
    o_A = None

    # --- Wait AR_moe(B) -> fused q8_unpack + mHC_attn(B) (signals q8_done) ---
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
    f_out_B = None

    # --- Launch AR_attn(A) (Edge 1) ---
    if q8_fuse:
        h_attn_A = pcie_ce.all_reduce_gather_only_async_start(a_part_A)
    else:
        h_attn_A = pcie_ce.all_reduce_async_start(a_part_A)
    a_part_A = None

    # --- EDGE 1 (overlapped with AR_attn(A) on comm_stream): qkv/wq_b(B) + QNormRope(B) + MLA(B) + o_proj(B) ---
    qr_kv_B, _, _ = attn._run_parallel_input_projections(x_B)
    x_B = None
    qr_B, qr_scale_B, kv_B = attn._split_qkv_and_norm(qr_kv_B)
    qr_kv_B = None
    q_B = attn._wq_b_proj(qr_B, qr_scale_B).view(M - m0, attn.n_local_heads, attn.head_dim)
    qr_B = None
    q_B = torch.ops._C.fused_deepseek_v4_qnorm_rope_kv_rope_quant_insert(
        q_B, kv_B, swa_kv_2d, swa_meta.slot_mapping[m0:], positions[m0:],
        cos_sin, attn.padded_heads, attn.eps, swa_meta.block_size, False,
    )
    kv_B = None
    intact = private_ws
    if retain is not None:
        kv_ws, intact = retain(key, *shape_dtype)
    elif not private_ws:
        kv_ws = manager.get_simultaneous(shape_dtype)[0]
    if not intact and not swa_only:
        gather_compressed(kv_ws)
    # A moved window or a lost lease requires B's original full gather.
    # Otherwise append [seq_b-m1, seq_b) immediately after the preserved A
    # rows; compressed indices and the full-chunk SWA row numbers stay valid.
    append = intact and split is not None
    dequantize_and_gather_k_cache(
        kv_ws[:1],
        swa_k_cache,
        seq_lens=seq_lens,
        gather_lens=split[3] if append else gather_lens,
        block_table=swa_bt,
        block_size=swa_meta.block_size,
        offset=N_kv + split[0] if append else N_kv,
        use_fnuz=False,
    )
    o_B = torch.empty((M - m0, attn.padded_heads, attn.head_dim), dtype=q_B.dtype, device=q_B.device)
    _ir_B = [False]
    rocm_sparse_attn_prefill(
        q=q_B,
        kv=kv_ws.view(-1, 1, attn.head_dim),
        indices=None,
        topk_length=None,
        scale=attn.scale,
        head_dim=attn.head_dim,
        nope_head_dim=attn.nope_head_dim,
        rope_head_dim=attn.rope_head_dim,
        attn_sink=attn.attn_sink,
        output=o_B,
        ragged_indices=ragged_indices,
        ragged_indptr=ragged_indptr[m0:],
        inv_rope_positions=positions[m0:],
        inv_rope_cos_sin=cos_sin,
        inv_rope_done=_ir_B,
    )
    q_B = None
    attn._hdlab_skip_wo_a_dequant = True
    attn._hdlab_skip_inv_rope = _ir_B[0]
    comm._hdlab_defer_ar_active = True
    comm._hdlab_defer_ar_count = 0
    try:
        a_part_B = attn._o_proj(o_B[:, : attn.n_local_heads, :], positions[m0:])
    finally:
        comm._hdlab_defer_ar_active = False
        attn._hdlab_skip_wo_a_dequant = False
        attn._hdlab_skip_inv_rope = False
    assert comm._hdlab_defer_ar_count == 1
    o_B = None

    if q8_fuse:
        pcie_ce.all_reduce_gather_only_async_wait(h_attn_A)
        attn_res = (None, a_part_B, True)
    else:
        a_out_A = pcie_ce.all_reduce_async_wait(h_attn_A)
        h_attn_B = pcie_ce.all_reduce_async_start(a_part_B)
        attn_res = (a_out_A, h_attn_B, False)
    return (
        res_A, res_B, post_A, post_B, comb_A, comb_B, attn_pre_A, attn_pre_B, attn_res
    )


def _hdlab_run_layers_tbo(
    model,
    hidden_states,
    positions,
    input_ids,
    pre_mix,
    post_mix,
    res_mix,
    residual,
    engram_hashes,
    engram_mask,
    m0,
    pcie_ce,
    comm,
):
    aux_hidden_states: list[torch.Tensor] = []
    final_aux_recon: torch.Tensor | None = None
    M = hidden_states.shape[0]
    m1 = M - m0
    ids_A = input_ids[:m0] if input_ids is not None else None
    ids_B = input_ids[m0:] if input_ids is not None else None
    q8_fuse = (
        _dsv41_os.environ.get("HDLAB_Q8_MHC_FUSE", "1") != "0"
        and _dsv41_os.environ.get("HDLAB_MHC_CUDA", "1") != "0"
        and m0 <= 3072
        and m1 <= 3072
        and (m0 & 3) == 0
        and (m1 & 3) == 0
        and hidden_states.shape[1] == 5120
    )

    # Pipelined split state across consecutive non-Engram layers:
    # when in_split is True, f_out_A (or bank-b gather) is ready and h_moe_B is in-flight on comm_stream.
    in_split = False
    moe_A_fused = False
    moe_B_fused = False
    f_out_A = h_moe_B = None
    res_A = res_B = post_A = post_B = comb_A = comb_B = pre_A = pre_B = None
    last_layer = None
    swa_splits = {}

    for idx in range(model.start_layer, model.end_layer):
        layer = model.layers[idx]
        last_layer = layer
        has_engram = layer.engram is not None and engram_hashes is not None
        next_has_engram = (
            (idx + 1 < model.end_layer)
            and (model.layers[idx + 1].engram is not None)
            and (engram_hashes is not None)
        )
        need_full_exit = (
            (idx + 1 == model.end_layer)
            or ((idx + 1) in model.aux_hidden_state_layers)
            or next_has_engram
        )

        causal_info = _hdlab_can_causal_edge4(layer.attn, M) if in_split else None
        if causal_info is not None:
            (
                res_A, res_B, post_A, post_B, comb_A, comb_B,
                attn_pre_A, attn_pre_B, attn_res,
            ) = _hdlab_run_causal_edge4_attn(
                layer, positions, m0, M, pcie_ce, comm, q8_fuse,
                f_out_A, moe_A_fused, h_moe_B, moe_B_fused,
                res_A, res_B, post_A, post_B, comb_A, comb_B, pre_A, pre_B,
                causal_info, swa_splits,
            )
            f_out_A = h_moe_B = None
            moe_A_fused = False
            moe_B_fused = False
        else:
            tbo_ctx = {
                "m0": m0,
                "pcie_ce": pcie_ce,
                "comm": comm,
                "q8_fuse": q8_fuse,
                "attn_res": None,
                "pre_qkv": None,
            }
            if in_split:
                # --- EDGE 4 (indexer/kv-source layers): overlap AR_moe(B) with fused q8+mHC_attn(A) + qkv/wq_b(A) ---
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
                qr_kv_A, kv_score_A, idx_w_A = layer.attn._run_parallel_input_projections(x_A)
                qr_A, qr_scale_A, kv_A = layer.attn._split_qkv_and_norm(qr_kv_A)
                q_A = layer.attn._wq_b_proj(qr_A, qr_scale_A)

                # Wait for AR_moe(B, idx-1) -> fused q8_unpack + mHC_attn(B)
                if moe_B_fused:
                    pcie_ce.all_reduce_gather_only_async_wait(h_moe_B)
                    f_out_B = None
                    _q8_b = pcie_ce
                else:
                    f_out_B = pcie_ce.all_reduce_async_wait(h_moe_B)
                    _q8_b = None
                h_moe_B = None
                moe_B_fused = False

                res_B, post_B, comb_B, x_B, attn_pre_B = _dsv41_mhc_post_pre(
                    f_out_B, res_B, post_B, comb_B, pre_B,
                    layer.hc_attn_fn, layer.hc_attn_scale, layer.hc_attn_base,
                    layer.rms_norm_eps, layer.hc_eps, layer.hc_eps,
                    layer.hc_post_alpha, layer.hc_sinkhorn_iters,
                    layer.attn_norm.weight, layer.attn_norm.variance_epsilon,
                    do_post=True,
                    q8_fused_pcie=_q8_b,
                )
                qr_kv_B, kv_score_B, idx_w_B = layer.attn._run_parallel_input_projections(x_B)
                qr_B, qr_scale_B, kv_B = layer.attn._split_qkv_and_norm(qr_kv_B)
                q_B = layer.attn._wq_b_proj(qr_B, qr_scale_B)

                x_full = torch.cat((x_A, x_B), dim=0)
                x_A = x_B = None
                qr_kv_A = qr_kv_B = None
                f_out_A = f_out_B = None
                if qr_scale_A is None and qr_scale_B is None:
                    qr_full = torch.cat((qr_A, qr_B), dim=0)
                    kv_full = torch.cat((kv_A, kv_B), dim=0)
                    q_full = torch.cat((q_A, q_B), dim=0)
                    kv_sc_full = (
                        torch.cat((kv_score_A, kv_score_B), dim=0)
                        if kv_score_A is not None
                        else None
                    )
                    idx_w_full = (
                        torch.cat((idx_w_A, idx_w_B), dim=0)
                        if idx_w_A is not None
                        else None
                    )
                    tbo_ctx["pre_qkv"] = (qr_full, None, kv_full, q_full, kv_sc_full, idx_w_full)
                qr_A = qr_B = kv_A = kv_B = q_A = q_B = kv_score_A = kv_score_B = idx_w_A = idx_w_B = None
            else:
                # Entry layer (L0) or Engram boundary layer (L1, L14): run pre-attn on full M
                if residual is None:
                    if hidden_states.dim() == 2:
                        residual = hidden_states.unsqueeze(1).expand(-1, layer.hc_mult, -1).contiguous()
                        post_mix, res_mix, x_full, attn_pre = mhc_pre_delayed_tilelang(
                            residual,
                            layer.hc_attn_fn_broadcast,
                            layer.hc_attn_scale,
                            layer.hc_attn_base,
                            layer.rms_norm_eps,
                            layer.hc_eps,
                            layer.hc_eps,
                            layer.hc_post_alpha,
                            layer.hc_sinkhorn_iters,
                            x=hidden_states,
                            norm_weight=layer.attn_norm.weight,
                            norm_eps=layer.attn_norm.variance_epsilon,
                        )
                    else:
                        residual = hidden_states
                        post_mix, res_mix, x_full, attn_pre = mhc_pre_delayed_tilelang(
                            residual,
                            layer.hc_attn_fn,
                            layer.hc_attn_scale,
                            layer.hc_attn_base,
                            layer.rms_norm_eps,
                            layer.hc_eps,
                            layer.hc_eps,
                            layer.hc_post_alpha,
                            layer.hc_sinkhorn_iters,
                            pre_mix=pre_mix,
                            norm_weight=layer.attn_norm.weight,
                            norm_eps=layer.attn_norm.variance_epsilon,
                        )
                else:
                    _mode = _dsv41_mhc_mode(residual, pre_mix, has_engram)
                    if _mode != 1:
                        residual = mhc_post_tilelang(hidden_states, residual, post_mix, res_mix)
                        hidden_states = None
                    if has_engram:
                        residual = layer.engram(
                            residual,
                            engram_hashes[:, layer.engram.layer_hash_index],
                            engram_mask,
                        )
                    if _mode:
                        residual, post_mix, res_mix, x_full, attn_pre = _dsv41_mhc_post_pre(
                            hidden_states if _mode == 1 else None,
                            residual, post_mix, res_mix, pre_mix,
                            layer.hc_attn_fn, layer.hc_attn_scale, layer.hc_attn_base,
                            layer.rms_norm_eps, layer.hc_eps, layer.hc_eps,
                            layer.hc_post_alpha, layer.hc_sinkhorn_iters,
                            layer.attn_norm.weight, layer.attn_norm.variance_epsilon,
                            do_post=(_mode == 1),
                        )
                    else:
                        post_mix, res_mix, x_full, attn_pre = mhc_pre_delayed_tilelang(
                            residual,
                            layer.hc_attn_fn,
                            layer.hc_attn_scale,
                            layer.hc_attn_base,
                            layer.rms_norm_eps,
                            layer.hc_eps,
                            layer.hc_eps,
                            layer.hc_post_alpha,
                            layer.hc_sinkhorn_iters,
                            pre_mix=pre_mix,
                            norm_weight=layer.attn_norm.weight,
                            norm_eps=layer.attn_norm.variance_epsilon,
                        )
                res_A, res_B = residual[:m0].contiguous(), residual[m0:].contiguous()
                post_A, post_B = post_mix[:m0].contiguous(), post_mix[m0:].contiguous()
                comb_A, comb_B = res_mix[:m0].contiguous(), res_mix[m0:].contiguous()
                attn_pre_A, attn_pre_B = attn_pre[:m0].contiguous(), attn_pre[m0:].contiguous()
                residual = post_mix = res_mix = pre_mix = attn_pre = hidden_states = None

            # --- EDGE 1: Attention (KV insert + Indexer + MLA(A)+o_proj(A) || AR_attn(A) || MLA(B)+o_proj(B)) ---
            layer.attn._hdlab_tbo_ctx = tbo_ctx
            try:
                attn_res = layer.attn(positions, x_full, None)
            finally:
                layer.attn._hdlab_tbo_ctx = None
            x_full = None
            tbo_ctx = None

        a_out_A, attn_B_payload, attn_fused = attn_res
        attn_res = None

        # --- EDGE 2: fused q8_unpack+mHC_ffn(A) -> launch AR_attn(B) || MoE_local(A) ---
        if attn_fused:
            res_A, post_A, comb_A, ffn_in_A, pre_A = _dsv41_mhc_post_pre(
                None, res_A, post_A, comb_A, attn_pre_A,
                layer.hc_ffn_fn, layer.hc_ffn_scale, layer.hc_ffn_base,
                layer.rms_norm_eps, layer.hc_eps, layer.hc_eps,
                layer.hc_post_alpha, layer.hc_sinkhorn_iters,
                layer.ffn_norm.weight, layer.ffn_norm.variance_epsilon,
                do_post=True,
                q8_fused_pcie=pcie_ce,
            )
            attn_pre_A = None
            h_attn_B = pcie_ce.all_reduce_gather_only_async_start(attn_B_payload)
            attn_B_payload = None
            f_part_A, moe_ep_A = _hdlab_call_ffn_deferred(layer, ffn_in_A, ids_A, comm, pcie_ce, split_async=True)
            ffn_in_A = None
            pcie_ce.all_reduce_gather_only_async_wait(h_attn_B)
            h_attn_B = None

            # --- EDGE 3: fused q8_unpack+mHC_ffn(B) -> launch AR_moe(A) [fused moe_sum_pack async] || MoE_local(B) ---
            res_B, post_B, comb_B, ffn_in_B, pre_B = _dsv41_mhc_post_pre(
                None, res_B, post_B, comb_B, attn_pre_B,
                layer.hc_ffn_fn, layer.hc_ffn_scale, layer.hc_ffn_base,
                layer.rms_norm_eps, layer.hc_eps, layer.hc_eps,
                layer.hc_post_alpha, layer.hc_sinkhorn_iters,
                layer.ffn_norm.weight, layer.ffn_norm.variance_epsilon,
                do_post=True,
                q8_fused_pcie=pcie_ce,
            )
            attn_pre_B = None
            # 2-bank FIFO gather-only Edge 3: AR_moe(A) stays in bank b while AR_moe(B) uses bank 1-b,
            # so Layer idx+1 Edge 4 fuses q8_unpack+mHC_attn for BOTH A and B (zero unpack_and_signal!).
            q8_2bank_moe = (
                q8_fuse
                and not need_full_exit
                and m0 <= 1536
                and m1 <= 1536
                and _dsv41_os.environ.get("HDLAB_PCIE_Q8_PINGPONG", "1") != "0"
            )
            if q8_2bank_moe:
                if moe_ep_A is not None:
                    h_moe_A = pcie_ce.all_reduce_q8_gather_only_from_moe_async_start(*moe_ep_A)
                else:
                    h_moe_A = pcie_ce.all_reduce_gather_only_async_start(f_part_A)
            else:
                if moe_ep_A is not None:
                    h_moe_A = pcie_ce.all_reduce_from_moe_async_start(*moe_ep_A)
                else:
                    h_moe_A = pcie_ce.all_reduce_async_start(f_part_A)
            f_part_A = moe_ep_A = None
            f_part_B, moe_ep_B = _hdlab_call_ffn_deferred(
                layer, ffn_in_B, ids_B, comm, pcie_ce, split_async=(not need_full_exit)
            )
            ffn_in_B = None
            if q8_2bank_moe:
                pcie_ce.all_reduce_gather_only_async_wait(h_moe_A)
                f_out_A = None
                moe_A_fused = True
            else:
                f_out_A = pcie_ce.all_reduce_async_wait(h_moe_A)
                moe_A_fused = False
            h_moe_A = None
        else:
            h_attn_B = attn_B_payload
            attn_B_payload = None
            res_A, post_A, comb_A, ffn_in_A, pre_A = _dsv41_mhc_post_pre(
                a_out_A, res_A, post_A, comb_A, attn_pre_A,
                layer.hc_ffn_fn, layer.hc_ffn_scale, layer.hc_ffn_base,
                layer.rms_norm_eps, layer.hc_eps, layer.hc_eps,
                layer.hc_post_alpha, layer.hc_sinkhorn_iters,
                layer.ffn_norm.weight, layer.ffn_norm.variance_epsilon,
                do_post=True,
            )
            a_out_A = attn_pre_A = None
            f_part_A, moe_ep_A = _hdlab_call_ffn_deferred(layer, ffn_in_A, ids_A, comm, pcie_ce, split_async=True)
            ffn_in_A = None
            a_out_B = pcie_ce.all_reduce_async_wait(h_attn_B)
            h_attn_B = None

            if moe_ep_A is not None:
                h_moe_A = pcie_ce.all_reduce_from_moe_async_start(*moe_ep_A)
            else:
                h_moe_A = pcie_ce.all_reduce_async_start(f_part_A)
            f_part_A = moe_ep_A = None
            res_B, post_B, comb_B, ffn_in_B, pre_B = _dsv41_mhc_post_pre(
                a_out_B, res_B, post_B, comb_B, attn_pre_B,
                layer.hc_ffn_fn, layer.hc_ffn_scale, layer.hc_ffn_base,
                layer.rms_norm_eps, layer.hc_eps, layer.hc_eps,
                layer.hc_post_alpha, layer.hc_sinkhorn_iters,
                layer.ffn_norm.weight, layer.ffn_norm.variance_epsilon,
                do_post=True,
            )
            a_out_B = attn_pre_B = None
            f_part_B, moe_ep_B = _hdlab_call_ffn_deferred(
                layer, ffn_in_B, ids_B, comm, pcie_ce, split_async=(not need_full_exit)
            )
            ffn_in_B = None
            f_out_A = pcie_ce.all_reduce_async_wait(h_moe_A)
            h_moe_A = None

        if not need_full_exit:
            # Launch AR_moe(B) asynchronously into Layer idx+1 Edge 4!
            if q8_fuse:
                if moe_ep_B is not None:
                    h_moe_B = pcie_ce.all_reduce_q8_gather_only_from_moe_async_start(*moe_ep_B)
                else:
                    h_moe_B = pcie_ce.all_reduce_gather_only_async_start(f_part_B)
                moe_B_fused = True
            else:
                if moe_ep_B is not None:
                    h_moe_B = pcie_ce.all_reduce_from_moe_async_start(*moe_ep_B)
                else:
                    h_moe_B = pcie_ce.all_reduce_async_start(f_part_B)
                moe_B_fused = False
            f_part_B = moe_ep_B = None
            in_split = True
        else:
            if moe_ep_B is not None:
                f_out_B = pcie_ce.all_reduce_from_moe(*moe_ep_B)
            else:
                f_out_B = pcie_ce.all_reduce(f_part_B)
            f_part_B = moe_ep_B = None
            hidden_states = torch.cat((f_out_A, f_out_B), dim=0)
            f_out_A = f_out_B = None
            residual = torch.cat((res_A, res_B), dim=0)
            res_A = res_B = None
            post_mix = torch.cat((post_A, post_B), dim=0)
            post_A = post_B = None
            res_mix = torch.cat((comb_A, comb_B), dim=0)
            comb_A = comb_B = None
            pre_mix = torch.cat((pre_A, pre_B), dim=0)
            pre_A = pre_B = None
            in_split = False
            moe_B_fused = False
            if (idx + 1) in model.aux_hidden_state_layers:
                aux_recon = mhc_post_tilelang(hidden_states, residual, post_mix, res_mix)
                aux_hidden_states.append(aux_recon.mean(dim=1))
                final_aux_recon = aux_recon

    return last_layer, hidden_states, residual, post_mix, res_mix, pre_mix, aux_hidden_states, final_aux_recon
'''
if "HDLAB_PREFILL_TBO_MODEL" not in s4:
    anchor_cls = "class DeepseekV4Model(nn.Module, EagleModelMixin):"
    _require(s4.count(anchor_cls) == 1, "nvidia/model.py DeepseekV4Model anchor not found")
    s4 = s4.replace(anchor_cls, helper_code + "\n\n" + anchor_cls, 1)

    old_loop = """        aux_hidden_states: list[torch.Tensor] = []
        final_aux_recon: torch.Tensor | None = None  # avoid duplicate mhc_post call
        for idx, layer in enumerate(
            islice(self.layers, self.start_layer, self.end_layer),
            start=self.start_layer,
        ):"""
    new_loop = """        _tbo_env = _hdlab_maybe_get_tbo_env(self, hidden_states)
        if _tbo_env is not None:
            (
                layer,
                hidden_states,
                residual,
                post_mix,
                res_mix,
                pre_mix,
                aux_hidden_states,
                final_aux_recon,
            ) = _hdlab_run_layers_tbo(
                self,
                hidden_states,
                positions,
                input_ids,
                pre_mix,
                post_mix,
                res_mix,
                residual,
                engram_hashes,
                engram_mask,
                _tbo_env[0],
                _tbo_env[1],
                _tbo_env[2],
            )
        else:
            aux_hidden_states: list[torch.Tensor] = []
            final_aux_recon: torch.Tensor | None = None  # avoid duplicate mhc_post call
        for idx, layer in (
            enumerate(
                islice(self.layers, self.start_layer, self.end_layer),
                start=self.start_layer,
            )
            if _tbo_env is None
            else ()
        ):"""
    _require(s4.count(old_loop) == 1, "nvidia/model.py layer loop anchor not found")
    s4 = s4.replace(old_loop, new_loop, 1)
    _stage(mdl_p, s4)
    print("Patched nvidia/model.py for HDLAB 4-edge prefill TBO + Causal Edge-4 + Fused q8+mHC")
elif "def _hdlab_swa_prefix_rows(" not in s4:
    # The previous release already inserted the model entry point. Replace
    # just its generated causal helper and the two caller lines that changed.
    start = "def _hdlab_run_causal_edge4_attn("
    end = "def _hdlab_run_layers_tbo("
    _require(s4.count(start) == s4.count(end) == 1, "TBO causal helper anchors not found")
    i, j = s4.index(start), s4.index(end)
    s4 = s4[:i] + helper_code[helper_code.index("def _hdlab_swa_prefix_rows("):helper_code.index(end)] + s4[j:]
    for old, new in (
        ("    last_layer = None\n\n    for idx", "    last_layer = None\n    swa_splits = {}\n\n    for idx"),
        ("                causal_info,\n            )", "                causal_info, swa_splits,\n            )"),
    ):
        _require(s4.count(old) == 1, "TBO split-plan caller anchor not found")
        s4 = s4.replace(old, new, 1)
    _stage(mdl_p, s4)
    print("Upgraded nvidia/model.py causal TBO SWA gathers")
else:
    print("nvidia/model.py already patched for TBO")

# A prior layer can leave an unclamped ragged index set in the metadata.
# Let the normal attention path construct the per-request CED indices.
edge_gate = '    if _dsv41_os.environ.get("HDLAB_PREFILL_CAUSAL_EDGE4", "1") == "0":'
clamp_gate = '    if getattr(attn, "_hdlab_swa_min_pos", None) is not None:\n        return None\n'
if clamp_gate not in s4:
    _require(s4.count(edge_gate) == 1, "TBO causal gate anchor not found")
    s4 = s4.replace(edge_gate, clamp_gate + edge_gate)
    _stage(mdl_p, s4)

_commit()
