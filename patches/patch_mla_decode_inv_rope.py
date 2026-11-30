# SPDX-License-Identifier: Apache-2.0
"""Install optional SM80 decode inverse RoPE after the prefill TBO patch."""
import argparse
import ast
from pathlib import Path
import tempfile


def _sub(text, old, new, what):
    # Validate installed forms too. A marker alone cannot establish a signature.
    installed = text.count(new)
    remaining = text.replace(new, "") if installed else text
    if installed == 1 and old not in remaining:
        return text
    if installed or text.count(old) != 1:
        raise RuntimeError(f"Decode inverse RoPE: missing, duplicate or partial anchor ({what})")
    return text.replace(old, new, 1)


def patch_ops(s):
    _ir_kw = """    inv_rope_positions: torch.Tensor | None = None,
    inv_rope_cos_sin: torch.Tensor | None = None,
    inv_rope_done: list | None = None,
"""
    # (a) _rocm_sparse_attn_decode_ragged_triton signature
    s = _sub(s, """    out: torch.Tensor | None = None,
    extra_cache_nan_free: bool = False,
    adaptive_splits: bool = False,
) -> torch.Tensor:
    fp8_lut = get_e4m3fn_bf16_lut(q.device)""", """    out: torch.Tensor | None = None,
    extra_cache_nan_free: bool = False,
    adaptive_splits: bool = False,
""" + _ir_kw + """) -> torch.Tensor:
    fp8_lut = get_e4m3fn_bf16_lut(q.device)""", "ragged signature")
    # (b) bind the fused entry point when the library is loaded
    s = _sub(s, """                    _mdlib.sm80_sparse_mla_decode.restype = _ct.c_int
""", """                    _mdlib.sm80_sparse_mla_decode.restype = _ct.c_int
                    # HDLAB_MLA_DECODE_INV_ROPE: same arguments + positions, cos_sin, cs_stride, rope_dim,
                    # pos_is_i32, unfused_rounding, stream
                    if hasattr(_mdlib, "sm80_sparse_mla_decode_inv_rope"):
                        _mdlib.sm80_sparse_mla_decode_inv_rope.argtypes = (
                            _mdlib.sm80_sparse_mla_decode.argtypes[:-1]
                            + [_ct.c_void_p, _ct.c_void_p, _ct.c_int64, _ct.c_int, _ct.c_int, _ct.c_int, _ct.c_void_p]
                        )
                        _mdlib.sm80_sparse_mla_decode_inv_rope.restype = _ct.c_int
""", "argtypes")
    # (c) the call: try the fused entry point first
    s = _sub(s, """            _rc = _mdlib.sm80_sparse_mla_decode(
                q.data_ptr(),
                main_cache.data_ptr(),""", """            _dec_args = (
                q.data_ptr(),
                main_cache.data_ptr(),""", "call head")
    s = _sub(s, """                _he,
                1 if has_attn_sink else 0,
                0,
                torch.cuda.current_stream(q.device).cuda_stream,
            )
            if _rc == 0:
                return out""", """                _he,
                1 if has_attn_sink else 0,
                0,
            )
            _dec_stream = torch.cuda.current_stream(q.device).cuda_stream
            if (
                inv_rope_positions is not None
                and inv_rope_cos_sin is not None
                and _hdlab_mlad_os.environ.get("HDLAB_MLA_DECODE_FUSE_INV_ROPE", "0") == "1"
                and hasattr(_mdlib, "sm80_sparse_mla_decode_inv_rope")
                and inv_rope_cos_sin.dtype == torch.float32
                and inv_rope_cos_sin.dim() == 2
                and inv_rope_cos_sin.shape[-1] == rope_head_dim
                and inv_rope_cos_sin.stride(-1) == 1
                and inv_rope_cos_sin.device == q.device
                and inv_rope_positions.dtype in (torch.int64, torch.int32)
                and inv_rope_positions.is_contiguous()
                and inv_rope_positions.device == q.device
                and inv_rope_positions.numel() >= num_queries
            ):
                # HDLAB_MLA_DECODE_INV_ROPE: inverse GPT-J RoPE fused into the decode's final BF16 store
                _rc = _mdlib.sm80_sparse_mla_decode_inv_rope(
                    *_dec_args,
                    inv_rope_positions.data_ptr(),
                    inv_rope_cos_sin.data_ptr(),
                    int(inv_rope_cos_sin.stride(0)),
                    int(rope_head_dim),
                    1 if inv_rope_positions.dtype == torch.int32 else 0,
                    0 if _hdlab_mlad_os.environ.get("HDLAB_MLA_DECODE_INV_ROPE_EXACT", "1") == "0" else 1,
                    _dec_stream,
                )
                if _rc == 0:
                    if inv_rope_done is not None:
                        inv_rope_done[0] = True
                    return out
            _rc = _mdlib.sm80_sparse_mla_decode(*_dec_args, _dec_stream)
            if _rc == 0:
                return out""", "call tail")
    # (d) _rocm_sparse_attn_decode_triton: signature + pass-through
    s = _sub(s, """    out: torch.Tensor | None = None,
    extra_cache_nan_free: bool = False,
    adaptive_splits: bool = False,
) -> torch.Tensor:
    if main_ragged_indices is None or main_ragged_indptr is None:""", """    out: torch.Tensor | None = None,
    extra_cache_nan_free: bool = False,
    adaptive_splits: bool = False,
""" + _ir_kw + """) -> torch.Tensor:
    if main_ragged_indices is None or main_ragged_indptr is None:""", "triton signature")
    s = _sub(s, """        out=out,
        extra_cache_nan_free=extra_cache_nan_free,
        adaptive_splits=adaptive_splits,
    )""", """        out=out,
        extra_cache_nan_free=extra_cache_nan_free,
        adaptive_splits=adaptive_splits,
        inv_rope_positions=inv_rope_positions,
        inv_rope_cos_sin=inv_rope_cos_sin,
        inv_rope_done=inv_rope_done,
    )""", "triton -> ragged call")
    # (e) rocm_sparse_attn_decode: signature + pass-through (only when writing straight into `output`)
    s = _sub(s, """    output: torch.Tensor,
    extra_cache_nan_free: bool = False,
    adaptive_splits: bool = False,
) -> None:""", """    output: torch.Tensor,
    extra_cache_nan_free: bool = False,
    adaptive_splits: bool = False,
""" + _ir_kw + """) -> None:""", "public signature")
    s = _sub(s, """        out=direct_out,
        extra_cache_nan_free=extra_cache_nan_free,
        adaptive_splits=adaptive_splits,
    )""", """        out=direct_out,
        extra_cache_nan_free=extra_cache_nan_free,
        adaptive_splits=adaptive_splits,
        inv_rope_positions=inv_rope_positions if direct_out is not None else None,
        inv_rope_cos_sin=inv_rope_cos_sin if direct_out is not None else None,
        inv_rope_done=inv_rope_done if direct_out is not None else None,
    )""", "public -> triton call")
    return s


def patch_rocm(s):
    s = _sub(s, "from vllm.forward_context import get_forward_context",
             "from vllm.config import CompilationMode, CUDAGraphMode\n"
             "from vllm.forward_context import get_forward_context", "graph modes")
    s = _sub(s, "        self._has_kv_transfer = vllm_config.kv_transfer_config is not None",
             "        self._has_kv_transfer = vllm_config.kv_transfer_config is not None\n"
             "        self._hdlab_uncompiled = vllm_config.compilation_config.mode == CompilationMode.NONE",
             "projection compilation mode")
    s = _sub(s, """        forward_context = get_forward_context()
        attn_metadata = forward_context.attn_metadata

        if attn_metadata is None:""", """        forward_context = get_forward_context()
        attn_metadata = forward_context.attn_metadata
        # HDLAB_MLA_DECODE_INV_ROPE: set below only when the whole step was rotated by the decode kernel
        self._hdlab_skip_inv_rope = False

        if attn_metadata is None:""", "forward_mqa head")
    # Upgrade an already-installed v8 caller as well as a fresh image.
    v8_gate = 'if num_prefills == 0 and os.environ.get("HDLAB_MLA_DECODE_FUSE_INV_ROPE", "0") == "1"'
    mode_terms = """                    and getattr(self, "_hdlab_uncompiled", False)
                    and getattr(forward_context, "cudagraph_runtime_mode", None) in (CUDAGraphMode.NONE, CUDAGraphMode.FULL)"""
    gate = """if (
                    num_prefills == 0
                    and num_decode_tokens == output.shape[0]
                    and os.environ.get("HDLAB_MLA_DECODE_FUSE_INV_ROPE", "0") == "1"
                    # The Python skip flag can only couple kernels executed eagerly
                    # together or recorded together in one FULL graph.
""" + mode_terms + """
                )"""
    if v8_gate in s:
        s = _sub(s, v8_gate, gate, "v8 decode fusion gate")
    previous_terms = """                    and self._hdlab_uncompiled
                    and forward_context.cudagraph_runtime_mode in (CUDAGraphMode.NONE, CUDAGraphMode.FULL)"""
    if previous_terms in s:
        s = _sub(s, previous_terms, mode_terms, "decode fusion gate attributes")
    # Match only the call so a later installer can insert setup before it.
    s = _sub(s, """            self._forward_decode(
                q=q[:num_decode_tokens],
                kv_cache=self_kv_cache,
                swa_metadata=swa_metadata,
                attn_metadata=rocm_metadata,
                swa_only=swa_only,
                output=output[:num_decode_tokens],
            )""", """            # Decode-only steps hand positions + cos|sin to the decode kernel (fused inverse RoPE); a mixed
            # step keeps the separate _o_proj rotation because its prefill rows are not rotated.
            import os
            _ir_dec = [False]
            self._hdlab_decode_inv_rope = (
                (positions[:num_decode_tokens], self.rotary_emb.cos_sin_cache, _ir_dec)
                """ + gate + """
                else None
            )
            try:
                self._forward_decode(
                    q=q[:num_decode_tokens],
                    kv_cache=self_kv_cache,
                    swa_metadata=swa_metadata,
                    attn_metadata=rocm_metadata,
                    swa_only=swa_only,
                    output=output[:num_decode_tokens],
                )
            finally:
                self._hdlab_decode_inv_rope = None
            self._hdlab_skip_inv_rope = num_prefills == 0 and bool(_ir_dec[0])""", "forward_mqa decode call")
    s = _sub(s, """        rocm_sparse_attn_decode(
            q=q,
            kv_cache=kv_cache,
            swa_k_cache=self.swa_cache_layer.kv_cache,""", """        _hdlab_ir = getattr(self, "_hdlab_decode_inv_rope", None)
        rocm_sparse_attn_decode(
            inv_rope_positions=_hdlab_ir[0] if _hdlab_ir else None,
            inv_rope_cos_sin=_hdlab_ir[1] if _hdlab_ir else None,
            inv_rope_done=_hdlab_ir[2] if _hdlab_ir else None,
            q=q,
            kv_cache=kv_cache,
            swa_k_cache=self.swa_cache_layer.kv_cache,""", "_forward_decode call")
    return s


def patch_attention(s):
    s = _sub(s, """        # Inverse-RoPE + wo_a + wo_b output projection (platform-specific).
        return self._o_proj(o, positions)""", """        # Inverse-RoPE + wo_a + wo_b output projection (platform-specific).
        # HDLAB_MLA_DECODE_INV_ROPE: the flag set by forward_mqa applies to this one _o_proj call only.
        try:
            return self._o_proj(o, positions)
        finally:
            self._hdlab_skip_inv_rope = False""", "attention forward tail")
    return s


_GATE_HEAD = "self._hdlab_decode_inv_rope = ("
_GATE_REQUIRED = (
    "num_prefills == 0",
    "num_decode_tokens == output.shape[0]",
    'os.environ.get("HDLAB_MLA_DECODE_FUSE_INV_ROPE", "0") == "1"',
    'getattr(self, "_hdlab_uncompiled", False)',
    'getattr(forward_context, "cudagraph_runtime_mode", None) in (CUDAGraphMode.NONE, CUDAGraphMode.FULL)',
)


def _check_gate(source):
    if source.count(_GATE_HEAD) != 1:
        raise RuntimeError("Decode inverse RoPE: expected one decode fusion gate")
    # Check the actual Boolean expression. A comment, an OR, or a negated
    # condition can contain every required string and still enable unsafe fusion.
    expected = ast.parse(" and ".join(_GATE_REQUIRED), mode="eval").body
    for node in ast.walk(ast.parse(source)):
        if (isinstance(node, ast.Assign)
                and any(ast.unparse(target) == "self._hdlab_decode_inv_rope" for target in node.targets)
                and isinstance(node.value, ast.IfExp)
                and ast.dump(node.value.test) == ast.dump(expected)
                and isinstance(node.value.orelse, ast.Constant)
                and node.value.orelse.value is None):
            return
    raise RuntimeError("Decode inverse RoPE: unsafe decode fusion gate")


def _check_signatures(source):
    tree = ast.parse(source)
    for name in ("rocm_sparse_attn_decode", "_rocm_sparse_attn_decode_triton",
                 "_rocm_sparse_attn_decode_ragged_triton"):
        functions = [f for f in tree.body if isinstance(f, ast.FunctionDef) and f.name == name]
        if len(functions) != 1:
            raise RuntimeError(f"Expected one definition of {name}")
        args = functions[0].args
        defaults = dict(zip((a.arg for a in reversed(args.args)), reversed(args.defaults)))
        for kw in ("inv_rope_positions", "inv_rope_cos_sin", "inv_rope_done"):
            default = defaults.get(kw)
            if not isinstance(default, ast.Constant) or default.value is not None:
                raise RuntimeError(f"{name} requires optional keyword {kw}")


def _read(path):
    return path.read_text(encoding="utf-8")


def install(root, *, require_cuda=False):
    ops = root / "v1/attention/ops/rocm_aiter_mla_sparse.py"
    model = root / "models/deepseek_v4_1"
    attention = model / "attention.py"
    rocm = model / "amd/rocm.py"
    source = _read(ops) if ops.exists() else ""
    if "HDLAB_MLA_DECODE_CUDA" not in source:
        if require_cuda or any(
            p.exists() and "HDLAB_MLA_DECODE_INV_ROPE" in _read(p)
            for p in (ops, attention, rocm)
        ):
            raise RuntimeError("Decode inverse RoPE is missing its HDLAB_MLA_DECODE_CUDA prerequisite")
        print("Decode inverse RoPE: HDLAB_MLA_DECODE_CUDA is not installed; nothing to do")
        return

    patched_ops = patch_ops(source)
    _check_signatures(patched_ops)
    # These consumers must already honor the prefill projection skip flag.
    for path, anchor in (
        (rocm, 'skip_inv_rope=bool(getattr(self, "_hdlab_skip_inv_rope", False))'),
        (model / "ampere/ampere_sparse.py", 'o_ref = o if getattr(self, "_hdlab_skip_inv_rope", False) else'),
    ):
        if not path.is_file() or _read(path).count(anchor) != 1:
            raise RuntimeError(f"Missing projection skip hook in {path.name}")
    if not attention.is_file():
        raise RuntimeError("Missing attention.py")

    # Preflight all three files before the first write. Publish complete files,
    # callee and projection cleanup first, caller last (safe across interruption).
    patched_rocm = patch_rocm(_read(rocm))
    _check_gate(patched_rocm)
    edits = {ops: patched_ops, attention: patch_attention(_read(attention)), rocm: patched_rocm}
    for path, updated in edits.items():
        compile(updated, str(path), "exec")
    changed = []
    for path, updated in edits.items():
        if updated == _read(path):
            continue
        changed.append(path.name)
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as tmp:
            staged = Path(tmp.name)
            try:
                tmp.write(updated)
                tmp.flush()
                staged.chmod(path.stat().st_mode)
                staged.replace(path)
            finally:
                staged.unlink(missing_ok=True)
    print(f"Decode inverse RoPE: {'updated ' + ', '.join(changed) if changed else 'already installed'}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", nargs="?", type=Path,
                        default=Path("/usr/local/lib/python3.12/dist-packages/vllm"))
    parser.add_argument("--require-cuda", action="store_true",
                        help="fail if the SM80 CUDA decode prerequisite is missing")
    args = parser.parse_args()
    install(args.root, require_cuda=args.require_cuda)
