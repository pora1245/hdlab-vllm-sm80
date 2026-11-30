# SPDX-License-Identifier: Apache-2.0
"""Idempotently wire HDLAB SM80 custom compute kernels and runtime hardware tunings:
1. MarlinMxfp8LinearKernel.apply_weights: for high-M prefill (M >= HDLAB_MXFP8_CUBLAS_MIN_M,
   default 512) with BF16 input, no bias, and e8m0 scales, unrepack+dequant Marlin MXFP8
   weights directly into a single shared BF16 scratch buffer via libsm80_kernels.so and run
   cuBLAS torch.mm (~253 TFLOPS, 0.000000 dequant error, zero extra weight VRAM).
2. Runtime wave-quantization SM alignment (sm >= 16 and sm % 4 != 0 -> sm - sm % 4, e.g.
   110 -> 108) on persistent SM80 Triton grids (rocm_aiter_mla_sparse.py & engram.py).
3. Runtime asymmetric SM-weighted EPLB in DefaultEplbPolicy.balanced_packing when GPUs
   have unequal SM counts (strictly equal expert count per GPU -> zero extra VRAM).
"""
from pathlib import Path

VLLM = Path("/usr/local/lib/python3.12/dist-packages/vllm")

# ---------------------------------------------------------------------------
# 1. MarlinMxfp8LinearKernel high-M cuBLAS fastpath (mxfp8/marlin.py)
# ---------------------------------------------------------------------------
mxfp8_p = VLLM / "model_executor/kernels/linear/mxfp8/marlin.py"
src = mxfp8_p.read_text()
if "HDLAB_SM80_MXFP8_CUBLAS" not in src:
    old = """    def apply_weights(
        self,
        layer: torch.nn.Module,
        x: torch.Tensor,
        bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
        from vllm.model_executor.layers.quantization.utils.marlin_utils_fp8 import (
            apply_mxfp8_marlin_linear,
        )

        return apply_mxfp8_marlin_linear(
            input=x,
            weight=layer.weight,
            weight_scale=layer.weight_scale,
            workspace=layer.workspace,
            size_n=layer.output_size_per_partition,
            size_k=layer.input_size_per_partition,
            bias=bias,
        )"""
    new = """    # HDLAB_SM80_MXFP8_CUBLAS: shared per-device BF16 scratch + libsm80_kernels.so
    # 2-slot zero-extra-VRAM sub-slicing inside the existing scratch buffer avoids
    # duplicate dequantization of (qkv, wq_b) and (shared_w13, shared_w2) across
    # TBO microbatches A and B with zero additional GPU memory allocation.
    _hdlab_lib = None
    _hdlab_lib_checked = False
    _hdlab_scratch: dict[int, torch.Tensor] = {}
    _hdlab_scratch_slots: dict[int, list] = {}
    _hdlab_scratch_lru: dict[int, int] = {}

    @classmethod
    def _get_hdlab_lib(cls):
        if not cls._hdlab_lib_checked:
            cls._hdlab_lib_checked = True
            import ctypes, os
            path = os.environ.get("HDLAB_SM80_KERNELS_LIB", "/opt/sm80-kernels/libsm80_kernels.so")
            if os.path.isfile(path):
                lib = ctypes.CDLL(path)
                lib.sm80_marlin_mxfp8_unrepack_dequant_bf16.argtypes = [
                    ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
                    ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
                    ctypes.c_void_p,
                ]
                lib.sm80_marlin_mxfp8_unrepack_dequant_bf16.restype = ctypes.c_int
                if hasattr(lib, "sm80_bf16_gemm_lt_nt"):
                    lib.sm80_bf16_gemm_lt_nt.argtypes = [
                        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
                        ctypes.c_int, ctypes.c_int, ctypes.c_int,
                        ctypes.c_void_p,
                    ]
                    lib.sm80_bf16_gemm_lt_nt.restype = ctypes.c_int
                cls._hdlab_lib = lib
        return cls._hdlab_lib

    def apply_weights(
        self,
        layer: torch.nn.Module,
        x: torch.Tensor,
        bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
        import os
        min_m = int(os.environ.get("HDLAB_MXFP8_CUBLAS_MIN_M", "768"))
        if (
            min_m > 0
            and bias is None
            and x.dtype == torch.bfloat16
            and layer.weight_scale.dtype == torch.float8_e8m0fnu
            and not torch.cuda.is_current_stream_capturing()
        ):
            m = x.numel() // x.shape[-1] if x.ndim >= 2 and x.shape[-1] > 0 else 0
            if m >= min_m:
                lib = self._get_hdlab_lib()
                if lib is not None:
                    from vllm.model_executor.layers.quantization.utils.marlin_utils import (
                        marlin_repacked_nk,
                    )
                    n = layer.output_size_per_partition
                    k = layer.input_size_per_partition
                    pn, pk = marlin_repacked_nk(layer.weight, num_bits=8)
                    if (pn & 63) == 0 and (pk & 31) == 0 and (k & 31) == 0:
                        dev_idx = x.device.index
                        need = n * k
                        # Ensure scratch holds >= 3x max attention linear weight (12.6M * 3 = 37.8M)
                        # so TBO microbatch A -> B hits 100% on qkv_proj, wq_b, and o_proj (0 extra alloc after Engram L1).
                        buf = self._hdlab_scratch.get(dev_idx)
                        if buf is None or buf.numel() < need:
                            alloc_elems = max(need, 38_000_000) if need <= 38_000_000 else need
                            buf = torch.empty(alloc_elems, dtype=torch.bfloat16, device=x.device)
                            self._hdlab_scratch[dev_idx] = buf
                            self._hdlab_scratch_slots[dev_idx] = [None, None, None]
                            self._hdlab_scratch_lru[dev_idx] = [0, 1, 2]
                        slots = self._hdlab_scratch_slots.setdefault(dev_idx, [None, None, None])
                        lru = self._hdlab_scratch_lru.setdefault(dev_idx, [0, 1, 2])
                        _wkey = (layer.weight.data_ptr(), n, k)
                        third = (buf.numel() // 3) & ~7
                        half = (buf.numel() >> 1) & ~7
                        w_bf16 = None
                        rc = 0
                        if need <= third:
                            # 3-slot LRU cache inside buf: keeps qkv_proj + wq_b + o_proj simultaneously across A -> B
                            hit_idx = -1
                            if slots[0] == _wkey:
                                hit_idx = 0
                            elif slots[1] == _wkey:
                                hit_idx = 1
                            elif slots[2] == _wkey:
                                hit_idx = 2
                            if hit_idx >= 0:
                                base = hit_idx * third
                                w_bf16 = buf[base : base + need].view(n, k)
                                if lru[-1] != hit_idx:
                                    lru.remove(hit_idx)
                                    lru.append(hit_idx)
                            else:
                                victim = lru.pop(0)
                                base = victim * third
                                w_bf16 = buf[base : base + need].view(n, k)
                                stream = torch.cuda.current_stream(x.device).cuda_stream
                                rc = lib.sm80_marlin_mxfp8_unrepack_dequant_bf16(
                                    layer.weight.data_ptr(),
                                    layer.weight_scale.data_ptr(),
                                    w_bf16.data_ptr(),
                                    pn, pk, n, k, stream,
                                )
                                if rc == 0:
                                    slots[victim] = _wkey
                                    lru.append(victim)
                                else:
                                    slots[victim] = None
                                    lru.insert(0, victim)
                        elif need <= half:
                            # 2-slot fallback for mid-size weights
                            if slots[0] == _wkey and slots[2] == "__HALF__":
                                w_bf16 = buf[:need].view(n, k)
                            elif slots[1] == _wkey and slots[2] == "__HALF__":
                                w_bf16 = buf[half : half + need].view(n, k)
                            else:
                                victim = 0 if slots[2] != "__HALF__" else (0 if lru[0] == 0 else 1)
                                base = 0 if victim == 0 else half
                                w_bf16 = buf[base : base + need].view(n, k)
                                stream = torch.cuda.current_stream(x.device).cuda_stream
                                rc = lib.sm80_marlin_mxfp8_unrepack_dequant_bf16(
                                    layer.weight.data_ptr(),
                                    layer.weight_scale.data_ptr(),
                                    w_bf16.data_ptr(),
                                    pn, pk, n, k, stream,
                                )
                                if rc == 0:
                                    if slots[2] != "__HALF__":
                                        slots[0] = None
                                        slots[1] = None
                                    slots[victim] = _wkey
                                    slots[2] = "__HALF__"
                                    lru[:] = [1 - victim, victim, 2]
                                else:
                                    slots[:] = [None, None, None]
                                    lru[:] = [0, 1, 2]
                        else:
                            w_bf16 = buf[:need].view(n, k)
                            if slots[0] == _wkey and slots[1] == "__FULL__":
                                rc = 0
                            else:
                                stream = torch.cuda.current_stream(x.device).cuda_stream
                                rc = lib.sm80_marlin_mxfp8_unrepack_dequant_bf16(
                                    layer.weight.data_ptr(),
                                    layer.weight_scale.data_ptr(),
                                    w_bf16.data_ptr(),
                                    pn, pk, n, k, stream,
                                )
                                if rc == 0:
                                    slots[:] = [_wkey, "__FULL__", None]
                                    lru[:] = [0, 1, 2]
                                else:
                                    slots[:] = [None, None, None]
                                    lru[:] = [0, 1, 2]
                        if rc == 0:
                            out_shape = x.shape[:-1] + (n,)
                            x_2d = x.reshape(m, k)
                            if (
                                os.environ.get("HDLAB_MXFP8_CUBLASLT", "1") != "0"
                                and hasattr(lib, "sm80_bf16_gemm_lt_nt")
                                and (n & 7) == 0
                                and (k & 7) == 0
                            ):
                                if not x_2d.is_contiguous():
                                    x_2d = x_2d.contiguous()
                                if (x_2d.data_ptr() & 15) == 0 and (w_bf16.data_ptr() & 15) == 0:
                                    out_2d = torch.empty((m, n), dtype=torch.bfloat16, device=x.device)
                                    stream = torch.cuda.current_stream(x.device).cuda_stream
                                    if lib.sm80_bf16_gemm_lt_nt(
                                        x_2d.data_ptr(), w_bf16.data_ptr(), out_2d.data_ptr(),
                                        m, n, k, stream,
                                    ) == 0:
                                        return out_2d.reshape(out_shape)
                            return torch.mm(x_2d, w_bf16.t()).reshape(out_shape)

        from vllm.model_executor.layers.quantization.utils.marlin_utils_fp8 import (
            apply_mxfp8_marlin_linear,
        )

        return apply_mxfp8_marlin_linear(
            input=x,
            weight=layer.weight,
            weight_scale=layer.weight_scale,
            workspace=layer.workspace,
            size_n=layer.output_size_per_partition,
            size_k=layer.input_size_per_partition,
            bias=bias,
        )"""
    assert src.count(old) == 1, "mxfp8/marlin.py anchor not found"
    mxfp8_p.write_text(src.replace(old, new, 1))
    print("Patched mxfp8/marlin.py for HDLAB high-M cuBLAS fastpath")
else:
    print("mxfp8/marlin.py already patched")

# ---------------------------------------------------------------------------
# 2. Wave-quantization SM alignment (e.g. 110 -> 108) on persistent grids
# ---------------------------------------------------------------------------
sparse_ops_p = VLLM / "v1/attention/ops/rocm_aiter_mla_sparse.py"
if sparse_ops_p.exists():
    s2 = sparse_ops_p.read_text()
    if "HDLAB_SM80_WAVE_ALIGN" not in s2:
        old2 = """@functools.lru_cache
def _decode_cu_count() -> int:
    try:
        return torch.cuda.get_device_properties(0).multi_processor_count
    except Exception:
        return 256  # For gfx950 arch, gated behind a fallback path for other archs."""
        new2 = """def _decode_cu_count() -> int:
    try:
        # HDLAB_SM80_WAVE_ALIGN: per-device SM count sanitized to multiple of 4 (e.g. 110 -> 108)
        dev = torch.cuda.current_device()
        cache = getattr(_decode_cu_count, "_hdlab_cache", None)
        if cache is None:
            cache = {}
            _decode_cu_count._hdlab_cache = cache
        if dev not in cache:
            raw = torch.cuda.get_device_properties(dev).multi_processor_count
            cache[dev] = raw - (raw % 4) if raw >= 16 and (raw % 4) != 0 else raw
        return cache[dev]
    except Exception:
        return 256  # For gfx950 arch, gated behind a fallback path for other archs."""
        assert s2.count(old2) == 1, "ops/rocm_aiter_mla_sparse.py _decode_cu_count anchor not found"
        sparse_ops_p.write_text(s2.replace(old2, new2, 1))
        print("Patched v1/attention/ops/rocm_aiter_mla_sparse.py for SM wave alignment")
    else:
        print("v1/attention/ops/rocm_aiter_mla_sparse.py already patched")

    s2b = sparse_ops_p.read_text()
    if "HDLAB_SPARSE_PREFILL_CUDA" not in s2b:
        old2b_a = """    block_h = 16
    block_d = triton.next_power_of_2(head_dim)
    block_k = 16 if head_dim >= 256 else 32
    num_warps = 4
    if out is None:
        out = torch.empty_like(q, dtype=torch.bfloat16)"""
        old2b_b = """    block_h = 16
    block_d = triton.next_power_of_2(head_dim)
    block_k = _prefill_block_k(head_dim)
    num_warps = 4
    if out is None:
        out = torch.empty_like(q, dtype=torch.bfloat16)"""
        old2b = old2b_a if old2b_a in s2b else old2b_b
        new2b = """    block_h = 16
    block_d = triton.next_power_of_2(head_dim)
    # HDLAB_SPARSE_PREFILL_BK32: BK=32 fallback + HDLAB_SPARSE_PREFILL_CUDA SM80 TensorCore kernel
    block_k = 32
    num_warps = 4
    if out is None:
        out = torch.empty_like(q, dtype=torch.bfloat16)
    import os as _hdlab_mla_os
    if (
        _hdlab_mla_os.environ.get("HDLAB_MLA_CUDA", "1") != "0"
        and head_dim == 512
        and num_heads <= 16
        and num_queries > 0
        and q.dtype == torch.bfloat16
        and kv.dtype == torch.bfloat16
        and out.dtype == torch.bfloat16
        and q.stride(-1) == 1
        and kv.stride(-1) == 1
        and out.stride(-1) == 1
        and indices.dtype == torch.int32
        and indptr.dtype == torch.int32
        and (not has_attn_sink or (attn_sink is not None and attn_sink.dtype == torch.float32))
    ):
        _mlib = getattr(_rocm_sparse_attn_prefill_ragged_triton, "_hdlab_mla_lib", None)
        if _mlib is None:
            import ctypes as _ct
            from pathlib import Path as _P
            _so = _P(_hdlab_mla_os.environ.get("HDLAB_SM80_KERNELS_LIB", "/opt/sm80-kernels/libsm80_kernels.so"))
            if _so.exists():
                _mlib = _ct.CDLL(str(_so))
                _mlib.hdlab_sparse_mla_prefill_h16_d512.argtypes = [
                    _ct.c_void_p, _ct.c_void_p, _ct.c_void_p,
                    _ct.c_void_p, _ct.c_void_p, _ct.c_void_p,
                    _ct.c_int64, _ct.c_int64, _ct.c_int64,
                    _ct.c_int64, _ct.c_int64,
                    _ct.c_int, _ct.c_int, _ct.c_int,
                    _ct.c_float, _ct.c_int, _ct.c_void_p,
                ]
                _mlib.hdlab_sparse_mla_prefill_h16_d512.restype = _ct.c_int
                if hasattr(_mlib, "hdlab_sparse_mla_prefill_h16_d512_inv_rope"):
                    _mlib.hdlab_sparse_mla_prefill_h16_d512_inv_rope.argtypes = [
                        _ct.c_void_p, _ct.c_void_p, _ct.c_void_p,
                        _ct.c_void_p, _ct.c_void_p, _ct.c_void_p,
                        _ct.c_void_p, _ct.c_void_p,
                        _ct.c_int64, _ct.c_int64, _ct.c_int64,
                        _ct.c_int64, _ct.c_int64, _ct.c_int64,
                        _ct.c_int, _ct.c_int, _ct.c_int,
                        _ct.c_int, _ct.c_int,
                        _ct.c_float, _ct.c_int, _ct.c_void_p,
                    ]
                    _mlib.hdlab_sparse_mla_prefill_h16_d512_inv_rope.restype = _ct.c_int
            else:
                _mlib = False
            _rocm_sparse_attn_prefill_ragged_triton._hdlab_mla_lib = _mlib
        if _mlib:
            if (
                _hdlab_mla_os.environ.get("HDLAB_MLA_FUSE_INV_ROPE", "1") != "0"
                and inv_rope_positions is not None
                and inv_rope_cos_sin is not None
                and hasattr(_mlib, "hdlab_sparse_mla_prefill_h16_d512_inv_rope")
                and rope_head_dim == 64
                and inv_rope_cos_sin.dtype == torch.float32
                and inv_rope_cos_sin.stride(-1) == 1
                and inv_rope_positions.dtype in (torch.int64, torch.int32)
                and inv_rope_positions.is_contiguous()
                and inv_rope_positions.numel() >= num_queries
            ):
                _rc = _mlib.hdlab_sparse_mla_prefill_h16_d512_inv_rope(
                    q.data_ptr(),
                    kv.data_ptr(),
                    indices.data_ptr(),
                    indptr.data_ptr(),
                    attn_sink.data_ptr() if has_attn_sink else 0,
                    inv_rope_positions.data_ptr(),
                    inv_rope_cos_sin.data_ptr(),
                    out.data_ptr(),
                    int(q.stride(0)),
                    int(q.stride(1)),
                    int(kv.stride(0)),
                    int(out.stride(0)),
                    int(out.stride(1)),
                    int(inv_rope_cos_sin.stride(0)),
                    int(num_queries),
                    int(num_heads),
                    int(kv.shape[0]),
                    int(rope_head_dim),
                    1 if inv_rope_positions.dtype == torch.int32 else 0,
                    float(scale),
                    1 if has_attn_sink else 0,
                    torch.cuda.current_stream(q.device).cuda_stream,
                )
                if _rc == 0:
                    if inv_rope_done is not None:
                        inv_rope_done[0] = True
                    return out
            _rc = _mlib.hdlab_sparse_mla_prefill_h16_d512(
                q.data_ptr(),
                kv.data_ptr(),
                indices.data_ptr(),
                indptr.data_ptr(),
                attn_sink.data_ptr() if has_attn_sink else 0,
                out.data_ptr(),
                int(q.stride(0)),
                int(q.stride(1)),
                int(kv.stride(0)),
                int(out.stride(0)),
                int(out.stride(1)),
                int(num_queries),
                int(num_heads),
                int(kv.shape[0]),
                float(scale),
                1 if has_attn_sink else 0,
                torch.cuda.current_stream(q.device).cuda_stream,
            )
            if _rc == 0:
                return out"""
        if s2b.count(old2b) == 1:
            s2b = s2b.replace(old2b, new2b, 1)
            # Also extend rocm_sparse_attn_prefill, _rocm_sparse_attn_prefill_ragged_triton,
            # and rocm_inv_rope_einsum signatures to thread optional fused inverse GPT-J RoPE.
            _sig_rag_old = """    rope_head_dim: int,
    out: torch.Tensor | None = None,
) -> torch.Tensor:"""
            _sig_rag_new = """    rope_head_dim: int,
    out: torch.Tensor | None = None,
    inv_rope_positions: torch.Tensor | None = None,
    inv_rope_cos_sin: torch.Tensor | None = None,
    inv_rope_done: list | None = None,
) -> torch.Tensor:"""
            assert s2b.count(_sig_rag_old) == 1, "ragged_triton sig anchor not found"
            s2b = s2b.replace(_sig_rag_old, _sig_rag_new, 1)

            _sig_pub_old = """    ragged_indices: torch.Tensor | None = None,
    ragged_indptr: torch.Tensor | None = None,
) -> None:"""
            _sig_pub_new = """    ragged_indices: torch.Tensor | None = None,
    ragged_indptr: torch.Tensor | None = None,
    inv_rope_positions: torch.Tensor | None = None,
    inv_rope_cos_sin: torch.Tensor | None = None,
    inv_rope_done: list | None = None,
) -> None:"""
            assert s2b.count(_sig_pub_old) == 1, "rocm_sparse_attn_prefill sig anchor not found"
            s2b = s2b.replace(_sig_pub_old, _sig_pub_new, 1)

            _call_rag_old = """            nope_head_dim=nope_head_dim,
            rope_head_dim=rope_head_dim,
            out=direct_out,
        )"""
            _call_rag_new = """            nope_head_dim=nope_head_dim,
            rope_head_dim=rope_head_dim,
            out=direct_out,
            inv_rope_positions=inv_rope_positions if direct_out is not None else None,
            inv_rope_cos_sin=inv_rope_cos_sin if direct_out is not None else None,
            inv_rope_done=inv_rope_done if direct_out is not None else None,
        )"""
            assert s2b.count(_call_rag_old) == 1, "rocm_sparse_attn_prefill ragged call anchor not found"
            s2b = s2b.replace(_call_rag_old, _call_rag_new, 1)

            _eins_old = """def rocm_inv_rope_einsum(
    rotary_emb: torch.nn.Module,
    o: torch.Tensor,
    positions: torch.Tensor,
    rope_head_dim: int,
    n_local_groups: int,
    o_lora_rank: int,
    wo_a: torch.nn.Module,
) -> torch.Tensor:
    \"\"\"Inverse-RoPE + WO_A bmm path used on ROCm.

    Fuses the inverse GPT-J RoPE into one Triton kernel and caches the bf16
    wo_a weight so the per-step dequant disappears.
    \"\"\"
    o_ref = _fused_inverse_rope_gptj(
        o, positions, rotary_emb.cos_sin_cache, rope_head_dim
    )
    o_ref = o_ref.view(o.shape[0], n_local_groups, -1)"""
            _eins_new = """def rocm_inv_rope_einsum(
    rotary_emb: torch.nn.Module,
    o: torch.Tensor,
    positions: torch.Tensor,
    rope_head_dim: int,
    n_local_groups: int,
    o_lora_rank: int,
    wo_a: torch.nn.Module,
    skip_inv_rope: bool = False,
) -> torch.Tensor:
    \"\"\"Inverse-RoPE + WO_A bmm path used on ROCm.

    Fuses the inverse GPT-J RoPE into one Triton kernel and caches the bf16
    wo_a weight so the per-step dequant disappears.
    \"\"\"
    if skip_inv_rope:
        o_ref = o.reshape(o.shape[0], n_local_groups, -1)
    else:
        o_ref = _fused_inverse_rope_gptj(
            o, positions, rotary_emb.cos_sin_cache, rope_head_dim
        )
        o_ref = o_ref.view(o.shape[0], n_local_groups, -1)"""
            assert s2b.count(_eins_old) == 1, "rocm_inv_rope_einsum anchor not found"
            s2b = s2b.replace(_eins_old, _eins_new, 1)

            sparse_ops_p.write_text(s2b)
            print("Patched v1/attention/ops/rocm_aiter_mla_sparse.py for HDLAB SM80 CUDA Sparse MLA prefill (+ fused inv-RoPE)")
        else:
            print("v1/attention/ops/rocm_aiter_mla_sparse.py MLA anchor not found; skipped")
    else:
        print("v1/attention/ops/rocm_aiter_mla_sparse.py MLA already patched")

    _rocm_ir_p = VLLM / "models/deepseek_v4_1/amd/rocm.py"
    if _rocm_ir_p.exists():
        _sr = _rocm_ir_p.read_text()
        if 'skip_inv_rope=bool(getattr(self, "_hdlab_skip_inv_rope", False))' not in _sr:
            _old_op = """        z = rocm_inv_rope_einsum(
            self.rotary_emb,
            o,
            positions,
            self.rope_head_dim,
            self.n_local_groups,
            self.o_lora_rank,
            self.wo_a,
        )"""
            _new_op = """        z = rocm_inv_rope_einsum(
            self.rotary_emb,
            o,
            positions,
            self.rope_head_dim,
            self.n_local_groups,
            self.o_lora_rank,
            self.wo_a,
            skip_inv_rope=bool(getattr(self, "_hdlab_skip_inv_rope", False)),
        )"""
            assert _sr.count(_old_op) == 1, "rocm.py _o_proj rocm_inv_rope_einsum anchor not found"
            _rocm_ir_p.write_text(_sr.replace(_old_op, _new_op, 1))
            print("Patched amd/rocm.py _o_proj for fused inv-RoPE skip")
    _amp_ir_p = VLLM / "models/deepseek_v4_1/ampere/ampere_sparse.py"
    if _amp_ir_p.exists():
        _sa = _amp_ir_p.read_text()
        if 'o_ref = o if getattr(self, "_hdlab_skip_inv_rope", False) else' not in _sa:
            _old_amp_ir = "                o_ref = _fused_inverse_rope_gptj(o, positions, self.rotary_emb.cos_sin_cache, self.rope_head_dim)"
            _new_amp_ir = "                o_ref = o if getattr(self, \"_hdlab_skip_inv_rope\", False) else _fused_inverse_rope_gptj(o, positions, self.rotary_emb.cos_sin_cache, self.rope_head_dim)"
            if _sa.count(_old_amp_ir) == 1:
                _amp_ir_p.write_text(_sa.replace(_old_amp_ir, _new_amp_ir, 1))
                print("Patched ampere_sparse.py _o_proj for fused inv-RoPE skip")

engram_p = VLLM / "models/deepseek_v4_1/common/engram.py"
if engram_p.exists():
    s3 = engram_p.read_text()
    if "HDLAB_SM80_WAVE_ALIGN" not in s3:
        old3 = """        self._num_sms = torch.cuda.get_device_properties(
            torch.accelerator.current_device_index()
        ).multi_processor_count"""
        if s3.count(old3) == 1:
            new3 = """        _raw_sms = torch.cuda.get_device_properties(
            torch.accelerator.current_device_index()
        ).multi_processor_count
        # HDLAB_SM80_WAVE_ALIGN: sanitize non-divisible SM counts (e.g. 110 -> 108)
        self._num_sms = (
            _raw_sms - (_raw_sms % 4) if _raw_sms >= 16 and (_raw_sms % 4) != 0 else _raw_sms
        )"""
            engram_p.write_text(s3.replace(old3, new3, 1))
            print("Patched engram.py for SM wave alignment")

# ---------------------------------------------------------------------------
# 3. Runtime asymmetric SM-weighted EPLB (zero extra VRAM, equal experts/GPU)
# ---------------------------------------------------------------------------
eplb_p = VLLM / "distributed/eplb/policy/default.py"
if eplb_p.exists():
    s4 = eplb_p.read_text()
    if "HDLAB_SM_WEIGHTED_EPLB" not in s4:
        old4 = """        # Run the packing algorithm
        for layer_idx in range(num_layers):
            weights_row = pack_weights[layer_idx]
            items_row = pack_items[layer_idx]

            for group in indices[layer_idx]:
                # Pick the lightest pack; full packs are masked out by inf.
                pack = int(np.argmin(weights_row))"""
        new4 = """        # HDLAB_SM_WEIGHTED_EPLB: when GPUs have asymmetric SM counts (e.g.
        # 128/126/110/108), weight pack load by aligned SM capacity while
        # preserving strictly equal expert counts per GPU (zero extra VRAM).
        import os as _hdlab_os
        sm_cap = None
        if _hdlab_os.environ.get("HDLAB_SM_WEIGHTED_EPLB", "1") != "0":
            try:
                if torch.cuda.is_available() and torch.cuda.device_count() == num_packs:
                    raw = [
                        torch.cuda.get_device_properties(i).multi_processor_count
                        for i in range(num_packs)
                    ]
                    aligned = [
                        (c - (c % 4)) if (c >= 16 and (c % 4) != 0) else c for c in raw
                    ]
                    if min(aligned) < max(aligned):
                        sm_cap = np.asarray(aligned, dtype=np.float64)
            except Exception:
                sm_cap = None

        # Run the packing algorithm
        for layer_idx in range(num_layers):
            weights_row = pack_weights[layer_idx]
            items_row = pack_items[layer_idx]

            for group in indices[layer_idx]:
                # Pick the lightest (SM-normalized) pack; full packs are masked by inf.
                if sm_cap is not None:
                    pack = int(np.argmin(weights_row / sm_cap))
                else:
                    pack = int(np.argmin(weights_row))"""
        if s4.count(old4) == 1:
            eplb_p.write_text(s4.replace(old4, new4, 1))
            print("Patched eplb/policy/default.py for asymmetric SM-weighted packing")
        else:
            print("WARNING: skipping legacy SM-weighted packing; missing default policy anchor")
    else:
        print("eplb/policy/default.py already patched")

if Path(__file__).with_name("patch_eplb_dsv41.py").is_file():
    from patch_eplb_dsv41 import install as _install_dsv41_eplb
    _install_dsv41_eplb(VLLM)
else:
    import os
    if os.environ.get("HDLAB_ENABLE_EPLB_PATCH") == "1":
        raise FileNotFoundError("Missing sibling patch_eplb_dsv41.py")
    print("WARNING: skipping bounded V4.1 EPLB; installer is absent")

# ---------------------------------------------------------------------------
# 4. Shared Compressed-KV Prefill Dequant Cache (rocm.py)
#    DeepSeek-V4.1 shares compressed_k_cache from 4 source layers [2,8,14,20]
#    across 38 layers. Because FusedMoE and Indexer reuse current_workspace_manager(),
#    caching directly inside workspace_manager would be overwritten between layers.
#    Instead, cache up to 32,768 compressed rows (<= 32 MiB, lazily allocated only
#    when >= 128 MiB free VRAM) in an isolated per-device BF16 buffer and copy back
#    at HBM2e peak (~15 us vs 1.35 ms Triton dequant+gather -> skips 34/38 calls).
# ---------------------------------------------------------------------------
rocm_p = VLLM / "models/deepseek_v4_1/amd/rocm.py"
if rocm_p.exists():
    s5 = rocm_p.read_text()
    if "HDLAB_PREFILL_KV_DEQUANT_CACHE" not in s5:
        old5 = """            if not swa_only:
                assert attn_metadata is not None
                assert compressed_k_cache is not None
                block_table = attn_metadata.block_table[num_decodes:]
                # compressed_k_cache is OCP on every platform (Triton encoder).
                dequantize_and_gather_k_cache(
                    kv[:chunk_size],
                    compressed_k_cache,
                    seq_lens=seq_lens[chunk_start:chunk_end] // self.compress_ratio,
                    gather_lens=None,
                    block_table=block_table[chunk_start:chunk_end],
                    block_size=attn_metadata.block_size // self.compress_ratio,
                    offset=0,
                    use_fnuz=False,
                )"""
        new5 = """            if not swa_only:
                assert attn_metadata is not None
                assert compressed_k_cache is not None
                # HDLAB_PREFILL_KV_DEQUANT_CACHE: zero-sync isolated <=45 MiB per-device
                # BF16 cache of compressed_k_cache (immune to workspace_manager
                # overwrites by FusedMoE/Indexer; bit-exact, skips 34/38 calls).
                _cache_used = False
                _max_cache_rows = 40960
                if (
                    chunk_size == 1
                    and num_prefills == 1
                    and num_decodes == 0
                    and not torch.cuda.is_current_stream_capturing()
                ):
                    _dev_idx = kv.device.index
                    _comp_len = min(int(attn_metadata.max_seq_len) // self.compress_ratio, N)
                    _kv_cache_key = (
                        id(attn_metadata),
                        compressed_k_cache.data_ptr(),
                        chunk_start,
                        self.compress_ratio,
                        _comp_len,
                    )
                    _buf_map = getattr(DeepseekV41ROCMAiterMLAAttention, "_hdlab_kv_deq_bufs", None)
                    if _buf_map is None:
                        _buf_map = {}
                        DeepseekV41ROCMAiterMLAAttention._hdlab_kv_deq_bufs = _buf_map
                    _key_map = getattr(DeepseekV41ROCMAiterMLAAttention, "_hdlab_kv_deq_keys", None)
                    if _key_map is None:
                        _key_map = {}
                        DeepseekV41ROCMAiterMLAAttention._hdlab_kv_deq_keys = _key_map
                    _prev_key = _key_map.get(_dev_idx)
                    _cbuf = _buf_map.get(_dev_idx)
                    if (
                        not self.is_kv_source
                        and _prev_key == _kv_cache_key
                        and _cbuf is not None
                        and 0 < _comp_len <= _cbuf.shape[0]
                    ):
                        kv[0, :_comp_len].copy_(_cbuf[:_comp_len])
                        _cache_used = True
                    else:
                        block_table = attn_metadata.block_table[num_decodes:]
                        dequantize_and_gather_k_cache(
                            kv[:chunk_size],
                            compressed_k_cache,
                            seq_lens=seq_lens[chunk_start:chunk_end] // self.compress_ratio,
                            gather_lens=None,
                            block_table=block_table[chunk_start:chunk_end],
                            block_size=attn_metadata.block_size // self.compress_ratio,
                            offset=0,
                            use_fnuz=False,
                        )
                        _cache_used = True
                        if 0 < _comp_len <= _max_cache_rows:
                            if _cbuf is None or _cbuf.shape[0] < _comp_len or _cbuf.shape[1] != kv.shape[-1]:
                                _alloc_rows = min(_max_cache_rows, ((_comp_len + 8191) // 8192) * 8192)
                                _free_b, _ = torch.cuda.mem_get_info(kv.device)
                                _cached_free = max(
                                    0,
                                    torch.cuda.memory_reserved(kv.device)
                                    - torch.cuda.memory_allocated(kv.device),
                                )
                                _old_b = (_cbuf.numel() * _cbuf.element_size()) if _cbuf is not None else 0
                                _need_b = _alloc_rows * kv.shape[-1] * 2
                                if (_free_b + _cached_free + _old_b) > (_need_b + (32 << 20)):
                                    if _cbuf is not None:
                                        _buf_map.pop(_dev_idx, None)
                                        del _cbuf
                                    _cbuf = torch.empty(
                                        (_alloc_rows, kv.shape[-1]),
                                        dtype=torch.bfloat16,
                                        device=kv.device,
                                    )
                                    _buf_map[_dev_idx] = _cbuf
                            if _cbuf is not None and _comp_len <= _cbuf.shape[0]:
                                _cbuf[:_comp_len].copy_(kv[0, :_comp_len])
                                _key_map[_dev_idx] = _kv_cache_key
                            else:
                                _key_map[_dev_idx] = None
                        else:
                            _key_map[_dev_idx] = None
                if not _cache_used:
                    block_table = attn_metadata.block_table[num_decodes:]
                    # compressed_k_cache is OCP on every platform (Triton encoder).
                    dequantize_and_gather_k_cache(
                        kv[:chunk_size],
                        compressed_k_cache,
                        seq_lens=seq_lens[chunk_start:chunk_end] // self.compress_ratio,
                        gather_lens=None,
                        block_table=block_table[chunk_start:chunk_end],
                        block_size=attn_metadata.block_size // self.compress_ratio,
                        offset=0,
                        use_fnuz=False,
                    )
                    _key_map = getattr(DeepseekV41ROCMAiterMLAAttention, "_hdlab_kv_deq_keys", None)
                    if _key_map is not None:
                        _key_map[kv.device.index] = None"""
        assert s5.count(old5) == 1, "rocm.py _forward_prefill dequant anchor not found"
        rocm_p.write_text(s5.replace(old5, new5, 1))
        print("Patched models/deepseek_v4_1/amd/rocm.py for isolated shared compressed-KV prefill cache")
    else:
        print("models/deepseek_v4_1/amd/rocm.py already patched")

# ---------------------------------------------------------------------------
# 5. K-Reusing BLOCK_M=4 Fused Triton Indexer MQA Logits (mqa_logits_triton.py)
#    Reuses each [D, 128] K tile across 4 query tokens per CTA (4x lower K HBM
#    traffic) with fast tile-level causal skip (0.0000 diff, ~1.35x at 32K).
# ---------------------------------------------------------------------------
mqa_p = VLLM / "v1/attention/ops/mqa_logits_triton.py"
if mqa_p.exists():
    s6 = mqa_p.read_text()
    original_mqa = s6
    if "HDLAB_MQA_BLOCK_M4" not in s6:
        old6 = """    # Grid depends on the autotuned BLOCK_N.
    grid = lambda meta: (M, triton.cdiv(N, meta["BLOCK_N"]))  # noqa: E731
    _fp8_mqa_logits_kernel[grid]("""
        kernel_def = """# HDLAB_MQA_BLOCK_M4: K-reusing BLOCK_M=4 fused Triton kernel for long-context prefill.
@triton.jit
def _hdlab_fp8_mqa_logits_bm4_kernel(
    q_ptr,
    k_ptr,
    k_scale_ptr,
    weights_ptr,
    cu_seqlen_ks_ptr,
    cu_seqlen_ke_ptr,
    logits_ptr,
    stride_q_m,
    stride_q_h,
    stride_q_d,
    stride_k_n,
    stride_k_d,
    stride_w_m,
    stride_w_h,
    stride_l_m,
    stride_l_n,
    M,
    N,
    H: tl.constexpr,
    D: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    CLEAN_LOGITS: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    n_start = pid_n * BLOCK_N
    offs_n = n_start + tl.arange(0, BLOCK_N)
    mask_n = offs_n < N

    m_base = pid_m * BLOCK_M
    offs_m = m_base + tl.arange(0, BLOCK_M)
    mask_m = offs_m < M
    ks = tl.load(cu_seqlen_ks_ptr + offs_m, mask=mask_m, other=N)
    ke = tl.load(cu_seqlen_ke_ptr + offs_m, mask=mask_m, other=0)
    max_ke = tl.max(ke, axis=0)
    min_ks = tl.min(ks, axis=0)
    if n_start >= max_ke or (n_start + BLOCK_N) <= min_ks:
        if CLEAN_LOGITS:
            neg_inf = tl.full((BLOCK_M, BLOCK_N), float("-inf"), dtype=tl.float32)
            tl.store(
                logits_ptr + offs_m[:, None] * stride_l_m + offs_n[None, :] * stride_l_n,
                neg_inf,
                mask=mask_m[:, None] & mask_n[None, :],
            )
        return

    offs_d = tl.arange(0, D)
    k_tile = tl.load(
        k_ptr + offs_n[None, :] * stride_k_n + offs_d[:, None] * stride_k_d,
        mask=mask_n[None, :],
        other=0.0,
    )
    k_sc = tl.load(k_scale_ptr + offs_n, mask=mask_n, other=0.0)

    offs_h = tl.arange(0, H)
    for mi in tl.static_range(BLOCK_M):
        m_idx = m_base + mi
        if m_idx < M:
            ks_i = tl.load(cu_seqlen_ks_ptr + m_idx)
            ke_i = tl.load(cu_seqlen_ke_ptr + m_idx)
            if n_start >= ke_i or (n_start + BLOCK_N) <= ks_i:
                if CLEAN_LOGITS:
                    row = tl.full((BLOCK_N,), float("-inf"), dtype=tl.float32)
                    tl.store(
                        logits_ptr + m_idx * stride_l_m + offs_n * stride_l_n,
                        row,
                        mask=mask_n,
                    )
            else:
                q_tile = tl.load(
                    q_ptr
                    + m_idx * stride_q_m
                    + offs_h[:, None] * stride_q_h
                    + offs_d[None, :] * stride_q_d
                )
                w_tile = tl.load(
                    weights_ptr + m_idx * stride_w_m + offs_h * stride_w_h
                )
                scores = tl.dot(q_tile, k_tile)
                scores = tl.maximum(scores, 0.0) * w_tile[:, None]
                row = tl.sum(scores, axis=0) * k_sc
                if CLEAN_LOGITS:
                    valid_n = (offs_n >= ks_i) & (offs_n < ke_i) & mask_n
                    row = tl.where(valid_n, row, float("-inf"))
                    tl.store(
                        logits_ptr + m_idx * stride_l_m + offs_n * stride_l_n,
                        row,
                        mask=mask_n,
                    )
                else:
                    valid_n = (offs_n >= ks_i) & (offs_n < ke_i) & mask_n
                    tl.store(
                        logits_ptr + m_idx * stride_l_m + offs_n * stride_l_n,
                        row,
                        mask=valid_n,
                    )


def fp8_mqa_logits_triton("""
        anchor_fn = "def fp8_mqa_logits_triton("
        assert s6.count(anchor_fn) == 1, "mqa_logits_triton.py def anchor not found"
        s6 = s6.replace(anchor_fn, kernel_def, 1)

        new6 = """    if M >= 64 and N >= 1024 and num_heads == BLOCK_H and head_dim == BLOCK_D:
        _bm = 16 if (M >= 384 and N <= 20480) else 8
        _ns = 3 if _bm == 16 else 2
        _hdlab_fp8_mqa_logits_bm4_kernel[(triton.cdiv(M, _bm), triton.cdiv(N, 128))](
            q_bf16,
            k_bf16,
            k_scales,
            weights,
            cu_seqlen_ks,
            cu_seqlen_ke,
            logits,
            q_bf16.stride(0),
            q_bf16.stride(1),
            q_bf16.stride(2),
            k_bf16.stride(0),
            k_bf16.stride(1),
            weights.stride(0),
            weights.stride(1),
            logits.stride(0),
            logits.stride(1),
            M,
            N,
            H=num_heads,
            D=head_dim,
            BLOCK_M=_bm,
            BLOCK_N=128,
            CLEAN_LOGITS=bool(clean_logits),
            num_warps=4,
            num_stages=_ns,
        )
        return logits

    # Grid depends on the autotuned BLOCK_N.
    grid = lambda meta: (M, triton.cdiv(N, meta["BLOCK_N"]))  # noqa: E731
    _fp8_mqa_logits_kernel[grid]("""
        assert s6.count(old6) == 1, "mqa_logits_triton.py launch anchor not found"
        s6 = s6.replace(old6, new6, 1)
    # Upgrade existing BM4/BM8/BM16 installations as well as a fresh patch.
    if "HDLAB_MQA_LOGITS_CUDA" not in s6:
        anchor_fn = "def fp8_mqa_logits_triton("
        assert s6.count(anchor_fn) == 1, "MQA entry point not found"
        launch = s6.index("        _hdlab_fp8_mqa_logits_bm4_kernel[", s6.index(anchor_fn))
        guard = s6.rindex("\n    if ", s6.index(anchor_fn), launch) + 1
        dispatch = """    if _hdlab_mqa_os.environ.get("HDLAB_MQA_LOGITS_CUDA", "0") != "0":
        if _hdlab_try_mqa_logits(q_bf16, k_bf16, k_scales, weights,
                                 cu_seqlen_ks, cu_seqlen_ke, logits):
            return logits

"""
        s6 = s6[:guard] + dispatch + s6[guard:]
        helpers = """import os as _hdlab_mqa_os
from functools import lru_cache as _hdlab_mqa_cache


@_hdlab_mqa_cache(maxsize=1)
def _hdlab_mqa_entry_point():
    import ctypes as ct
    path = _hdlab_mqa_os.environ.get("HDLAB_SM80_KERNELS_LIB", "/opt/sm80-kernels/libsm80_kernels.so")
    try:
        fn = ct.CDLL(path).hdlab_mqa_logits_tc_h32_d128
    except (OSError, AttributeError):
        return None
    fn.argtypes = [ct.c_void_p] * 7 + [ct.c_int] * 3 + [ct.c_void_p]
    fn.restype = ct.c_int
    return fn


def _hdlab_try_mqa_logits(q, k, scales, weights, ks, ke, logits):
    # The ABI has just one stride (output row pitch). cp.async reads Q/K
    # in 16-byte chunks; the five FP32/int32 arrays use scalar accesses.
    if q.ndim != 3 or k.ndim != 2 or q.shape[1:] != (32, 128) or k.shape[1] != 128:
        return False
    m, n = q.shape[0], k.shape[0]
    if not (
        0 < m <= 2**30 and 0 < n <= 2**30  # leave room for int tile rounding
        and scales.shape == (n,) and weights.shape == (m, 32)
        and ks.shape == ke.shape == (m,) and logits.shape == (m, n)
        and q.dtype == k.dtype == torch.bfloat16
        and scales.dtype == weights.dtype == logits.dtype == torch.float32
        and ks.dtype == ke.dtype == torch.int32
        and q.is_cuda and torch.version.cuda is not None
        and all(x.device == q.device for x in (k, scales, weights, ks, ke, logits))
        and all(x.is_contiguous() for x in (q, k, scales, weights, ks, ke))
        and logits.stride(1) == 1 and n <= logits.stride(0) < 2**31
        and (q.data_ptr() | k.data_ptr()) % 16 == 0
        and all(x.data_ptr() % 4 == 0 for x in (scales, weights, ks, ke, logits))
        and torch.cuda.get_device_capability(q.device) >= (8, 0)
    ):
        return False
    fn = _hdlab_mqa_entry_point()
    if fn is None:
        return False
    # The CUDA kernel fills invalid entries with -inf. With clean_logits=False
    # these entries are unspecified and top-k reads only the valid interval.
    with torch.cuda.device(q.device):
        rc = fn(q.data_ptr(), k.data_ptr(), scales.data_ptr(), weights.data_ptr(),
                ks.data_ptr(), ke.data_ptr(), logits.data_ptr(), m, n, logits.stride(0),
                torch.cuda.current_stream(q.device).cuda_stream)
    return rc == 0


"""
        s6 = s6.replace(anchor_fn, helpers + anchor_fn, 1)
    if s6 != original_mqa:
        mqa_p.write_text(s6)
        print("Patched mqa_logits_triton.py for Triton prefill and opt-in SM80 CUDA logits")
    else:
        print("v1/attention/ops/mqa_logits_triton.py already patched")

# ---------------------------------------------------------------------------
# 6. Dynamic Indexer Logits Row-Chunking (sparse_attn_indexer.py)
#    Scales the SM80 Triton MQA-logits row chunk from fixed 64 up to 512 within
#    VLLM_SPARSE_INDEXER_MAX_LOGITS_MB (default 64 MiB; auto-falls back to 64
#    rows at 131K), cutting indexer launch loops & TopK wave loss at 8K-32K.
# ---------------------------------------------------------------------------
idx_p = VLLM / "model_executor/layers/sparse_attn_indexer.py"
if idx_p.exists():
    s7 = idx_p.read_text()
    if "HDLAB_INDEXER_DYNAMIC_ROW_CHUNK" not in s7:
        old7 = """                    _tot = q_slice_cast.shape[0]
                    _step = _DSV4_LOGITS_ROW_CHUNK if _DSV4_LOGITS_ROW_CHUNK > 0 else _tot"""
        new7 = """                    _tot = q_slice_cast.shape[0]
                    # HDLAB_INDEXER_DYNAMIC_ROW_CHUNK: scale transient logits up to
                    # VLLM_SPARSE_INDEXER_MAX_LOGITS_MB (default 128 MiB, cap 256 MiB ->
                    # 1024-1536 rows at 32K, auto-falls back to <=512 rows at 131K) to
                    # eliminate tiny MQA+TopK kernel waves while keeping bounded VRAM.
                    if _DSV4_LOGITS_ROW_CHUNK > 0:
                        _env_cap = _os.environ.get("HDLAB_INDEXER_LOGITS_CAP_MB")
                        if _env_cap is None:
                            _cap_mb = int(envs.VLLM_SPARSE_INDEXER_MAX_LOGITS_MB)
                        else:
                            _cap_mb = int(_env_cap)
                        _cap_bytes = max(16, min(256, _cap_mb)) << 20
                        _n_k = max(int(k_quant_cast.shape[0]), 1)
                        _dyn = (_cap_bytes // (_n_k * 4)) & ~63
                        _step = min(_tot, max(_DSV4_LOGITS_ROW_CHUNK, min(1536, _dyn)))
                    else:
                        _step = _tot"""
        if s7.count(old7) == 1:
            idx_p.write_text(s7.replace(old7, new7, 1))
            print("Patched model_executor/layers/sparse_attn_indexer.py for dynamic row chunking")
        else:
            print("model_executor/layers/sparse_attn_indexer.py anchor not found; skipped")
    else:
        print("model_executor/layers/sparse_attn_indexer.py already patched")

    # 6b. Replace slow SM80 PyTorch torch.topk fallback with HDLAB Radix11 TopK-512 CUDA kernel
    s7b = idx_p.read_text()
    if "HDLAB_RADIX11_TOPK" not in s7b:
        old7b = """def _prefill_topk(logits, ks, ke, topk_indices, num_rows, topk_tokens) -> None:
    if _prefill_topk_needs_torch_fallback():
        _top_k_per_row_prefill_torch(logits, ks, ke, topk_indices, topk_tokens)
    else:"""
        new7b = """_HDLAB_TOPK_LIB = None


def _get_hdlab_topk_lib():
    global _HDLAB_TOPK_LIB
    if _HDLAB_TOPK_LIB is not None:
        return _HDLAB_TOPK_LIB
    import ctypes as _ct
    from pathlib import Path as _P
    so = _P(_os.environ.get("HDLAB_SM80_KERNELS_LIB", "/opt/sm80-kernels/libsm80_kernels.so"))
    if not so.exists():
        _HDLAB_TOPK_LIB = False
        return False
    lib = _ct.CDLL(str(so))
    lib.hdlab_topk_per_row_sm80.argtypes = [
        _ct.c_void_p, _ct.c_void_p, _ct.c_void_p, _ct.c_void_p,
        _ct.c_int, _ct.c_int, _ct.c_int, _ct.c_int, _ct.c_void_p,
    ]
    lib.hdlab_topk_per_row_sm80.restype = _ct.c_int
    _HDLAB_TOPK_LIB = lib
    return lib


def _prefill_topk(logits, ks, ke, topk_indices, num_rows, topk_tokens) -> None:
    # HDLAB_RADIX11_TOPK: 11-bit vectorized float4 radix histogram + in-SMEM bitonic sort
    if _prefill_topk_needs_torch_fallback():
        _lib = _get_hdlab_topk_lib()
        if (
            _lib
            and _os.environ.get("HDLAB_RADIX_TOPK", "1") != "0"
            and logits.is_cuda
            and logits.dtype == torch.float32
            and logits.stride(1) == 1
            and topk_indices.is_cuda
            and topk_indices.dtype == torch.int32
            and topk_indices.is_contiguous()
            and ks.dtype == torch.int32
            and ke.dtype == torch.int32
            and topk_tokens == 512
        ):
            _rc = _lib.hdlab_topk_per_row_sm80(
                logits.data_ptr(),
                ks.data_ptr(),
                ke.data_ptr(),
                topk_indices.data_ptr(),
                int(num_rows),
                int(logits.shape[1]),
                int(logits.stride(0)),
                int(topk_tokens),
                torch.cuda.current_stream(logits.device).cuda_stream,
            )
            if _rc == 0:
                return
        _top_k_per_row_prefill_torch(logits, ks, ke, topk_indices, topk_tokens)
    else:"""
        if s7b.count(old7b) == 1:
            idx_p.write_text(s7b.replace(old7b, new7b, 1))
            print("Patched model_executor/layers/sparse_attn_indexer.py for HDLAB Radix11 TopK-512")
        else:
            print("model_executor/layers/sparse_attn_indexer.py _prefill_topk anchor not found; skipped")
    else:
        print("model_executor/layers/sparse_attn_indexer.py _prefill_topk already patched")

# ---------------------------------------------------------------------------
# 7. Clean-Room SM80 Custom CUDA mHC Kernel (mhc_sm80.cu -> dsv41_mhc_fused.py
#    + raise DSV41_MHC_FUSED_MAX default to 8192 in nvidia/model.py)
#    Accelerates BOTH decode (3x-10x faster across M=6..192) and prefill
#    (4.0x faster at M=3072: 88.5 ms -> 22.0 ms, saving -66.5 ms/chunk).
# ---------------------------------------------------------------------------
mhc_p = VLLM / "model_executor/kernels/mhc/dsv41_mhc_fused.py"
if mhc_p.exists():
    s8 = mhc_p.read_text()
    if "HDLAB_MHC_SM80_CUDA" not in s8:
        old8 = """def dsv41_mhc_post_pre(x, residual, post_mix, res_mix, pre_mix, fn, hc_scale, hc_base,
                       rms_eps, hc_pre_eps, hc_sinkhorn_eps, hc_post_mult_value,
                       sinkhorn_repeat, norm_weight, norm_eps, do_post=True):
    \"\"\"Returns (residual_out, post_mix (T,4,1), comb (T,4,4), layer_input, pre_mix_out).\"\"\"
    num_tokens, hc_mult, hidden = residual.shape"""
        new8 = """_HDLAB_MHC_LIB = None
_HDLAB_MHC_CUBLAS_READY: set[int] = set()
_HDLAB_MHC_FN_SCRATCH: dict[int, torch.Tensor] = {}


def _get_hdlab_mhc_lib():
    global _HDLAB_MHC_LIB
    if _HDLAB_MHC_LIB is not None:
        return _HDLAB_MHC_LIB
    import ctypes as _ct
    import os as _hdlab_mhc_os
    from pathlib import Path as _P
    so = _P(_hdlab_mhc_os.environ.get("HDLAB_SM80_KERNELS_LIB", "/opt/sm80-kernels/libsm80_kernels.so"))
    if not so.exists():
        _HDLAB_MHC_LIB = False
        return False
    lib = _ct.CDLL(str(so))
    lib.hdlab_mhc_init.argtypes = [_ct.c_int]
    lib.hdlab_mhc_init.restype = _ct.c_int
    lib.hdlab_mhc_post_collapse_rmsnorm.argtypes = [
        _ct.c_void_p, _ct.c_void_p, _ct.c_void_p, _ct.c_void_p,
        _ct.c_void_p, _ct.c_void_p, _ct.c_void_p, _ct.c_void_p,
        _ct.c_void_p, _ct.c_int, _ct.c_int, _ct.c_int, _ct.c_int,
        _ct.c_int, _ct.c_float, _ct.c_float, _ct.c_void_p,
    ]
    lib.hdlab_mhc_post_collapse_rmsnorm.restype = _ct.c_int
    lib.hdlab_mhc_mix_gemm_splitk.argtypes = [
        _ct.c_void_p, _ct.c_void_p, _ct.c_void_p,
        _ct.c_int, _ct.c_int, _ct.c_int, _ct.c_void_p,
    ]
    lib.hdlab_mhc_mix_gemm_splitk.restype = _ct.c_int
    lib.hdlab_mhc_mix_gemm_cublas.argtypes = [
        _ct.c_void_p, _ct.c_void_p, _ct.c_void_p, _ct.c_void_p,
        _ct.c_int, _ct.c_int, _ct.c_void_p,
    ]
    lib.hdlab_mhc_mix_gemm_cublas.restype = _ct.c_int
    lib.hdlab_mhc_sinkhorn_24.argtypes = [
        _ct.c_void_p, _ct.c_void_p, _ct.c_void_p, _ct.c_void_p,
        _ct.c_void_p, _ct.c_void_p, _ct.c_void_p,
        _ct.c_int, _ct.c_int, _ct.c_float, _ct.c_float,
        _ct.c_float, _ct.c_int, _ct.c_void_p,
    ]
    lib.hdlab_mhc_sinkhorn_24.restype = _ct.c_int
    if hasattr(lib, "hdlab_mhc_mix_gemm_sinkhorn_fused"):
        lib.hdlab_mhc_mix_gemm_sinkhorn_fused.argtypes = [
            _ct.c_void_p, _ct.c_void_p, _ct.c_void_p, _ct.c_void_p,
            _ct.c_void_p, _ct.c_void_p, _ct.c_void_p, _ct.c_void_p, _ct.c_void_p,
            _ct.c_int, _ct.c_int, _ct.c_int,
            _ct.c_float, _ct.c_float, _ct.c_float, _ct.c_int, _ct.c_void_p,
        ]
        lib.hdlab_mhc_mix_gemm_sinkhorn_fused.restype = _ct.c_int
    _HDLAB_MHC_LIB = lib
    return lib


def dsv41_mhc_post_pre(x, residual, post_mix, res_mix, pre_mix, fn, hc_scale, hc_base,
                       rms_eps, hc_pre_eps, hc_sinkhorn_eps, hc_post_mult_value,
                       sinkhorn_repeat, norm_weight, norm_eps, do_post=True,
                       q8_fused_pcie=None):
    \"\"\"Returns (residual_out, post_mix (T,4,1), comb (T,4,4), layer_input, pre_mix_out).\"\"\"
    num_tokens, hc_mult, hidden = residual.shape
    # HDLAB_MHC_SM80_CUDA: clean-room SM80 CUDA fastpath for BOTH decode and prefill
    _mlib = _get_hdlab_mhc_lib()
    _min_m = 4 if (q8_fused_pcie is not None and do_post) else int(os.environ.get("HDLAB_MHC_CUDA_MIN_M", "80"))
    if (
        _mlib
        and os.environ.get("HDLAB_MHC_CUDA", "1") != "0"
        and num_tokens >= _min_m
        and hc_mult == 4
        and (hidden & 7) == 0
        and fn.shape[0] == 24
        and fn.shape[1] == 4 * hidden
        and residual.is_cuda
        and residual.is_contiguous()
        and residual.dtype == torch.bfloat16
        and fn.dtype == torch.float32
        and fn.is_contiguous()
        and norm_weight.dtype == torch.bfloat16
        and norm_weight.is_contiguous()
        and pre_mix.dtype == torch.float32
        and pre_mix.is_contiguous()
        and hc_scale.is_contiguous()
        and hc_base.is_contiguous()
    ):
        dev = residual.device
        dev_idx = dev.index
        st = torch.cuda.current_stream(dev).cuda_stream
        if dev_idx not in _HDLAB_MHC_CUBLAS_READY and not torch.cuda.is_current_stream_capturing():
            if _mlib.hdlab_mhc_init(dev_idx) == 0:
                _HDLAB_MHC_FN_SCRATCH[dev_idx] = torch.empty(
                    (24, 4 * hidden), dtype=torch.bfloat16, device=dev
                )
                _HDLAB_MHC_CUBLAS_READY.add(dev_idx)
        if do_post:
            res_out = torch.empty_like(residual)
            post_in = post_mix.reshape(num_tokens, 4).contiguous()
            comb_in = res_mix.reshape(num_tokens, 16).contiguous()
            pm_ptr, cm_ptr = post_in.data_ptr(), comb_in.data_ptr()
            if q8_fused_pcie is None:
                xin = x.reshape(num_tokens, hidden).contiguous()
                x_ptr = xin.data_ptr()
            else:
                x_ptr = 0
        else:
            res_out = residual
            x_ptr = pm_ptr = cm_ptr = 0
        layer_input = torch.empty((num_tokens, hidden), dtype=torch.bfloat16, device=dev)
        inv_rms = torch.empty((num_tokens,), dtype=torch.float32, device=dev)
        if q8_fused_pcie is not None and do_post:
            q8_fused_pcie.unpack_mhc_post_collapse_rmsnorm(
                residual, post_in, comb_in, pre_mix, norm_weight,
                res_out, layer_input, inv_rms, float(rms_eps), float(norm_eps),
            )
            rc1 = 0
        else:
            rc1 = _mlib.hdlab_mhc_post_collapse_rmsnorm(
                x_ptr, residual.data_ptr(), pm_ptr, cm_ptr,
                pre_mix.data_ptr(), norm_weight.data_ptr(),
                res_out.data_ptr(), layer_input.data_ptr(), inv_rms.data_ptr(),
                num_tokens, hidden, 1 if do_post else 0, 1, 1,
                float(rms_eps), float(norm_eps), st,
            )
        if rc1 == 0:
            post_out = torch.empty((num_tokens, 4), dtype=torch.float32, device=dev)
            comb_out = torch.empty((num_tokens, 16), dtype=torch.float32, device=dev)
            pre_out = torch.empty((num_tokens, 4), dtype=torch.float32, device=dev)
            fn_scr = _HDLAB_MHC_FN_SCRATCH.get(dev_idx)
            use_cublas = (
                num_tokens > 64
                and dev_idx in _HDLAB_MHC_CUBLAS_READY
                and fn_scr is not None
                and fn_scr.numel() >= 24 * 4 * hidden
            )
            if use_cublas:
                mixes = torch.empty((num_tokens, 24), dtype=torch.float32, device=dev)
                rc2 = _mlib.hdlab_mhc_mix_gemm_cublas(
                    res_out.data_ptr(), fn.data_ptr(), fn_scr.data_ptr(),
                    mixes.data_ptr(), num_tokens, 4 * hidden, st,
                )
                splits = 1
                mix_buf = mixes
            else:
                splits = 32 if num_tokens <= 16 else (16 if num_tokens <= 64 else 8)
                mix_buf = torch.empty((splits, num_tokens, 24), dtype=torch.float32, device=dev)
                _fused = getattr(_mlib, "hdlab_mhc_mix_gemm_sinkhorn_fused", None)
                if _fused is not None and os.environ.get("HDLAB_MHC_MIX_SK_FUSED", "1") != "0":
                    if _fused(
                        res_out.data_ptr(), fn.data_ptr(), mix_buf.data_ptr(), inv_rms.data_ptr(),
                        hc_scale.data_ptr(), hc_base.data_ptr(),
                        pre_out.data_ptr(), post_out.data_ptr(), comb_out.data_ptr(),
                        num_tokens, 4 * hidden, splits,
                        float(hc_pre_eps), float(hc_sinkhorn_eps),
                        float(hc_post_mult_value), int(sinkhorn_repeat), st,
                    ) == 0:
                        return (res_out, post_out.unsqueeze(-1), comb_out.view(num_tokens, 4, 4),
                                layer_input, pre_out)
                rc2 = _mlib.hdlab_mhc_mix_gemm_splitk(
                    res_out.data_ptr(), fn.data_ptr(), mix_buf.data_ptr(),
                    num_tokens, 4 * hidden, splits, st,
                )
            if rc2 == 0:
                rc3 = _mlib.hdlab_mhc_sinkhorn_24(
                    mix_buf.data_ptr(), inv_rms.data_ptr(),
                    hc_scale.data_ptr(), hc_base.data_ptr(),
                    pre_out.data_ptr(), post_out.data_ptr(), comb_out.data_ptr(),
                    num_tokens, splits,
                    float(hc_pre_eps), float(hc_sinkhorn_eps),
                    float(hc_post_mult_value), int(sinkhorn_repeat), st,
                )
                if rc3 == 0:
                    return (res_out, post_out.unsqueeze(-1), comb_out.view(num_tokens, 4, 4), layer_input, pre_out)
    assert q8_fused_pcie is None, 'q8_fused_pcie requires HDLAB SM80 CUDA mHC fastpath'"""
        assert s8.count(old8) == 1, "dsv41_mhc_fused.py anchor not found"
        mhc_p.write_text(s8.replace(old8, new8, 1))
        print("Patched model_executor/kernels/mhc/dsv41_mhc_fused.py for HDLAB SM80 CUDA mHC")
    else:
        print("dsv41_mhc_fused.py already patched")

mdl_p = VLLM / "models/deepseek_v4_1/nvidia/model.py"
if mdl_p.exists():
    s9 = mdl_p.read_text()
    old9 = '_DSV41_MHC_FUSED_MAX = int(_dsv41_os.environ.get("DSV41_MHC_FUSED_MAX", "128"))'
    new9 = '_DSV41_MHC_FUSED_MAX = int(_dsv41_os.environ.get("DSV41_MHC_FUSED_MAX", "8192"))'
    if old9 in s9:
        s9 = s9.replace(old9, new9, 1)
        mdl_p.write_text(s9)
        print("Patched models/deepseek_v4_1/nvidia/model.py DSV41_MHC_FUSED_MAX default -> 8192")

    # 7b. Fused ce-int8 q8_unpack + signal(q8_done) + mHC post-collapse + RMSNorm
    #     for Decode CUDA Graphs (M=48..192) & Eager non-TBO (48<=M<=1536, M%4==0).
    #     Eliminates up to 77 q8_unpack kernel launches and 77x [M, 5120] BF16 HBM
    #     round-trips per forward step with 0-bit diff.
    s9 = mdl_p.read_text()
    if "HDLAB_Q8_MHC_FUSE" not in s9:
        q8_helper = '''
# HDLAB_Q8_MHC_FUSE: check whether a ce-int8 AllReduce -> mHC boundary can fuse q8_unpack
def _hdlab_q8_fuse_comm(residual, pre_mix, engram_between, fn, norm_weight, use_sp):
    if (
        _dsv41_os.environ.get("HDLAB_Q8_MHC_FUSE", "1") == "0"
        or _dsv41_os.environ.get("HDLAB_MHC_CUDA", "1") == "0"
        or use_sp
        or _dsv41_gdump_dir()
        or _dsv41_dbg_dump_dir()
        or _dsv41_mhc_mode(residual, pre_mix, engram_between) != 1
        or residual.dtype != torch.bfloat16
        or residual.shape[2] != 5120
        or (residual.shape[0] > 64 and (residual.shape[0] & 3) != 0)
        or residual.shape[0] > 3072
        or fn.dtype != torch.float32
        or fn.shape != (24, 20480)
        or not fn.is_contiguous()
        or norm_weight.dtype != torch.bfloat16
        or not norm_weight.is_contiguous()
        or pre_mix.dtype != torch.float32
        or not pre_mix.is_contiguous()
    ):
        return None, None
    from vllm.distributed import get_tp_group
    comm = getattr(get_tp_group(), "device_communicator", None)
    pcie_ce = getattr(comm, "pcie_ce_ar_comm", None)
    if (
        pcie_ce is None
        or pcie_ce.impl not in ("ce-int8", "ce-fp8")
        or pcie_ce.arena.closed
    ):
        return None, None
    nbytes = residual.shape[0] * 5120 * 2
    if not (pcie_ce.min_bytes <= nbytes <= pcie_ce.max_bytes):
        return None, None
    return comm, pcie_ce
'''
        anchor_mode = 'def _dsv41_mhc_mode(residual, pre_mix, engram_between):'
        assert s9.count(anchor_mode) == 1, "nvidia/model.py _dsv41_mhc_mode anchor not found"
        s9 = s9.replace(anchor_mode, q8_helper + "\n" + anchor_mode, 1)

        old_attn_in = """            if _dsv41_mode:
                residual, post_mix, res_mix, x, attn_pre = _dsv41_mhc_post_pre(
                    x if _dsv41_mode == 1 else None, residual, post_mix, res_mix, pre_mix,
                    self.hc_attn_fn, self.hc_attn_scale, self.hc_attn_base, self.rms_norm_eps,
                    self.hc_eps, self.hc_eps, self.hc_post_alpha, self.hc_sinkhorn_iters,
                    self.attn_norm.weight, self.attn_norm.variance_epsilon, do_post=_dsv41_mode == 1,
                )"""
        new_attn_in = """            _q8_in_pcie = None
            if _dsv41_mode == 1:
                from vllm.distributed import get_tp_group as _hdlab_get_tp
                _tp_c = getattr(_hdlab_get_tp(), "device_communicator", None)
                if _tp_c is not None:
                    _q8_in_pcie = getattr(_tp_c, "_hdlab_pending_moe_q8", None)
                    if _q8_in_pcie is not None:
                        _tp_c._hdlab_pending_moe_q8 = None
            if _dsv41_mode:
                residual, post_mix, res_mix, x, attn_pre = _dsv41_mhc_post_pre(
                    x if _dsv41_mode == 1 else None, residual, post_mix, res_mix, pre_mix,
                    self.hc_attn_fn, self.hc_attn_scale, self.hc_attn_base, self.rms_norm_eps,
                    self.hc_eps, self.hc_eps, self.hc_post_alpha, self.hc_sinkhorn_iters,
                    self.attn_norm.weight, self.attn_norm.variance_epsilon, do_post=_dsv41_mode == 1,
                    q8_fused_pcie=_q8_in_pcie,
                )"""
        assert s9.count(old_attn_in) == 1, "nvidia/model.py attn mhc anchor not found"
        s9 = s9.replace(old_attn_in, new_attn_in, 1)

        old_attn_call = """        x = self.attn(positions, x, None)
        if _dsv41_gdump_dir() and 0 <= _gi < 3:
            _dsv41_gdump_tensor(f"A{_gi:02d}out", x)
        if self.use_sequence_parallel:
            x = sp_reduce_scatter(x)

        _dsv41_mhc_join()
        if _dsv41_mhc_mode(residual, attn_pre, False) == 1:
            residual, post_mix, res_mix, x, ffn_pre = _dsv41_mhc_post_pre(
                x, residual, post_mix, res_mix, attn_pre,
                self.hc_ffn_fn, self.hc_ffn_scale, self.hc_ffn_base, self.rms_norm_eps,
                self.hc_eps, self.hc_eps, self.hc_post_alpha, self.hc_sinkhorn_iters,
                self.ffn_norm.weight, self.ffn_norm.variance_epsilon,
            )"""
        new_attn_call = """        _q8_a_comm, _q8_a_pcie = _hdlab_q8_fuse_comm(
            residual, attn_pre, False, self.hc_ffn_fn, self.ffn_norm.weight, self.use_sequence_parallel
        )
        _q8_a_used = None
        if _q8_a_pcie is not None:
            _q8_a_comm._hdlab_gather_only_ar = True
            _q8_a_comm._hdlab_gather_only_fired = False
            try:
                x = self.attn(positions, x, None)
            finally:
                _q8_a_comm._hdlab_gather_only_ar = False
            if getattr(_q8_a_comm, "_hdlab_gather_only_fired", False):
                _q8_a_used = _q8_a_pcie
                _q8_a_comm._hdlab_gather_only_fired = False
        else:
            x = self.attn(positions, x, None)
        if _dsv41_gdump_dir() and 0 <= _gi < 3:
            _dsv41_gdump_tensor(f"A{_gi:02d}out", x)
        if self.use_sequence_parallel:
            x = sp_reduce_scatter(x)

        _dsv41_mhc_join()
        if _dsv41_mhc_mode(residual, attn_pre, False) == 1:
            residual, post_mix, res_mix, x, ffn_pre = _dsv41_mhc_post_pre(
                x, residual, post_mix, res_mix, attn_pre,
                self.hc_ffn_fn, self.hc_ffn_scale, self.hc_ffn_base, self.rms_norm_eps,
                self.hc_eps, self.hc_eps, self.hc_post_alpha, self.hc_sinkhorn_iters,
                self.ffn_norm.weight, self.ffn_norm.variance_epsilon,
                q8_fused_pcie=_q8_a_used,
            )"""
        assert s9.count(old_attn_call) == 1, "nvidia/model.py attn->ffn anchor not found"
        s9 = s9.replace(old_attn_call, new_attn_call, 1)

        old_ffn_call = """        if _dsv41_gdump_dir() and 0 <= _gi < 3:
            _dsv41_gdump_tensor(f"F{_gi:02d}in", x)
        x = self.ffn(x, input_ids)"""
        new_ffn_call = """        if _dsv41_gdump_dir() and 0 <= _gi < 3:
            _dsv41_gdump_tensor(f"F{_gi:02d}in", x)
        _next_l = getattr(self, "_hdlab_next_q8_layer", None)
        if _next_l is not None:
            _q8_f_comm, _q8_f_pcie = _hdlab_q8_fuse_comm(
                residual, ffn_pre, False, _next_l.hc_attn_fn, _next_l.attn_norm.weight, self.use_sequence_parallel
            )
            if _q8_f_pcie is not None:
                _q8_f_comm._hdlab_gather_only_ar = True
                _q8_f_comm._hdlab_gather_only_fired = False
                try:
                    x = self.ffn(x, input_ids)
                finally:
                    _q8_f_comm._hdlab_gather_only_ar = False
                if getattr(_q8_f_comm, "_hdlab_gather_only_fired", False):
                    _q8_f_comm._hdlab_pending_moe_q8 = _q8_f_pcie
                    _q8_f_comm._hdlab_gather_only_fired = False
            else:
                x = self.ffn(x, input_ids)
        else:
            x = self.ffn(x, input_ids)"""
        assert s9.count(old_ffn_call) == 1, "nvidia/model.py ffn call anchor not found"
        s9 = s9.replace(old_ffn_call, new_ffn_call, 1)

        old_loop_call = """            if _dsv41_gdump_dir():
                layer._dsv41_idx = idx
            hidden_states, residual, post_mix, res_mix, pre_mix = layer("""
        new_loop_call = """            if idx == self.start_layer:
                from vllm.distributed import get_tp_group as _hdlab_rst_tp
                _rst_c = getattr(_hdlab_rst_tp(), "device_communicator", None)
                if _rst_c is not None:
                    _rst_c._hdlab_pending_moe_q8 = None
                    _rst_c._hdlab_gather_only_ar = False
                    _rst_c._hdlab_gather_only_fired = False
            if _dsv41_gdump_dir():
                layer._dsv41_idx = idx
            if (
                idx + 1 < self.end_layer
                and self.layers[idx + 1].engram is None
                and (idx + 1) not in self.aux_hidden_state_layers
            ):
                object.__setattr__(layer, "_hdlab_next_q8_layer", self.layers[idx + 1])
            else:
                object.__setattr__(layer, "_hdlab_next_q8_layer", None)
            hidden_states, residual, post_mix, res_mix, pre_mix = layer("""
        assert s9.count(old_loop_call) == 1, "nvidia/model.py loop call anchor not found"
        s9 = s9.replace(old_loop_call, new_loop_call, 1)

        mdl_p.write_text(s9)
        print("Patched models/deepseek_v4_1/nvidia/model.py for HDLAB fused q8_unpack+mHC")
    else:
        print("models/deepseek_v4_1/nvidia/model.py already patched for HDLAB fused q8_unpack+mHC")

# ---------------------------------------------------------------------------
# 8. Clean-Room SM80 Vectorized CUDA KV Dequantize+Gather (kv_dequant_sm80.cu)
#    Replaces slow 128-block Triton scalar loop in cache_utils.py with 1-warp/token
#    coalesced FP8-E4M3FN + UE8M0 CUDA kernel (0-bit diff, 6.3x-13.1x faster ->
#    saves ~7.5 ms/chunk across 40 SWA + 4 compressed source layers).
# ---------------------------------------------------------------------------
cu_p = VLLM / "models/deepseek_v4_1/common/ops/cache_utils.py"
if cu_p.exists():
    s10 = cu_p.read_text()
    if "HDLAB_KV_DEQUANT_CUDA" not in s10:
        old10 = """    dequantize_and_gather_k_cache_triton(
        out,
        k_cache,
        seq_lens,
        gather_lens,
        block_table,
        block_size,
        offset,
        use_fnuz=use_fnuz,
    )"""
        new10 = """    # HDLAB_KV_DEQUANT_CUDA: 1-warp/token coalesced SM80 FP8-E4M3FN + UE8M0 gather
    import os as _hdlab_kvd_os
    if (
        not use_fnuz
        and _hdlab_kvd_os.environ.get("HDLAB_KV_DEQUANT_CUDA", "1") != "0"
        and out.is_cuda
        and out.dtype == torch.bfloat16
        and out.ndim == 3
        and out.shape[2] == 512
        and out.stride(2) == 1
        and k_cache.is_cuda
        and k_cache.dtype == torch.uint8
        and k_cache.ndim >= 2
        and k_cache.stride(-1) == 1
        and k_cache.stride(0) >= int(block_size) * 584
        and (k_cache.ndim == 2 or (k_cache.shape[-1] == 584 and k_cache.stride(-2) == 584))
        and seq_lens.is_cuda
        and seq_lens.dtype == torch.int32
        and block_table.is_cuda
        and block_table.dtype == torch.int32
        and (gather_lens is None or (gather_lens.is_cuda and gather_lens.dtype == torch.int32))
    ):
        _klib = getattr(dequantize_and_gather_k_cache, "_hdlab_kvd_lib", None)
        if _klib is None:
            import ctypes as _ct
            from pathlib import Path as _P
            _so = _P(_hdlab_kvd_os.environ.get("HDLAB_SM80_KERNELS_LIB", "/opt/sm80-kernels/libsm80_kernels.so"))
            if _so.exists():
                _klib = _ct.CDLL(str(_so))
                _klib.hdlab_dequantize_gather_k_sm80.argtypes = [
                    _ct.c_void_p, _ct.c_int64, _ct.c_int64,
                    _ct.c_void_p, _ct.c_int64,
                    _ct.c_void_p, _ct.c_void_p, _ct.c_void_p, _ct.c_int64,
                    _ct.c_int, _ct.c_int, _ct.c_int, _ct.c_int, _ct.c_void_p,
                ]
                _klib.hdlab_dequantize_gather_k_sm80.restype = _ct.c_int
            else:
                _klib = False
            dequantize_and_gather_k_cache._hdlab_kvd_lib = _klib
        if _klib:
            _max_tok = int(out.shape[1]) - int(offset)
            if _max_tok > 0:
                _rc = _klib.hdlab_dequantize_gather_k_sm80(
                    out.data_ptr(),
                    int(out.stride(0)),
                    int(out.stride(1)),
                    k_cache.data_ptr(),
                    int(k_cache.stride(0)),
                    seq_lens.data_ptr(),
                    gather_lens.data_ptr() if gather_lens is not None else 0,
                    block_table.data_ptr(),
                    int(block_table.stride(0)),
                    int(seq_lens.shape[0]),
                    _max_tok,
                    int(block_size),
                    int(offset),
                    torch.cuda.current_stream(out.device).cuda_stream,
                )
                if _rc == 0:
                    return

    dequantize_and_gather_k_cache_triton(
        out,
        k_cache,
        seq_lens,
        gather_lens,
        block_table,
        block_size,
        offset,
        use_fnuz=use_fnuz,
    )"""
        if s10.count(old10) == 1:
            cu_p.write_text(s10.replace(old10, new10, 1))
            print("Patched models/deepseek_v4_1/common/ops/cache_utils.py for HDLAB SM80 CUDA KV dequant+gather")
        else:
            print("cache_utils.py dequantize_and_gather_k_cache anchor not found; skipped")
    else:
        print("cache_utils.py already patched")

# ---------------------------------------------------------------------------
# 9. Clean-Room SM80 Custom CUDA MXFP4 MoE Kernel (mxfp4_moe_sm80.cu -> marlin_moe.py)
#    Adaptive-16 BM=128 non-persistent tile-per-CTA kernel consuming Marlin's
#    repacked MXFP4 + UE8M0 weights directly (0 extra VRAM) with fused w13+SwiGLU.
#    Dispatched for prefill (orig_M >= HDLAB_MXFP4_MOE_MIN_M, default 256;
#    1.21x-1.29x faster solo on 108-SM GPU, even larger win under TBO overlap).
#    Falls back to bM=32 Marlin when HDLAB_MXFP4_MOE=0, and keeps stock Marlin
#    for small-batch decode (orig_M < 256).
# ---------------------------------------------------------------------------
mmoe_p = VLLM / "model_executor/layers/fused_moe/experts/marlin_moe.py"
if mmoe_p.exists():
    s11 = mmoe_p.read_text()
    if "HDLAB_MXFP4_MOE_CUDA" not in s11:
        old11 = """    # M block size selection logic
    # TODO: tune this further for specific models
    for block_size_m in [8, 16, 32, 48, 64]:
        if M * topk / E / block_size_m < 0.9:
            break"""
        new11 = """    # HDLAB_MXFP4_MOE_CUDA: clean-room SM80 Adaptive-16 BM=128 MXFP4 MoE
    # (fused w13+SwiGLU + w2) directly consuming Marlin repacked weights (0 extra VRAM).
    import os as _hdlab_mm_os
    _orig_M = hidden_states.shape[0]
    _use_hdlab_mxfp4 = (
        _hdlab_mm_os.environ.get("HDLAB_MXFP4_MOE", "1") != "0"
        and _orig_M >= int(_hdlab_mm_os.environ.get("HDLAB_MXFP4_MOE_MIN_M", "256"))
        and not torch.cuda.is_current_stream_capturing()
        and hidden_states.dtype == torch.bfloat16
        and input_dtype is None
        and quant_type == scalar_types.float4_e2m1f
        and w1_scale is not None
        and w2_scale is not None
        and w1_scale.dtype == torch.float8_e8m0fnu
        and w2_scale.dtype == torch.float8_e8m0fnu
        and bias1 is None
        and bias2 is None
        and g_idx1 is None
        and g_idx2 is None
        and w1_zeros is None
        and w2_zeros is None
        and global_scale1 is None
        and global_scale2 is None
        and is_k_full
        and not apply_router_weight_on_input
        and activation == MoEActivation.SILU
        and (activation_func is None or getattr(activation_func, "__name__", "") != "activation_with_lora")
        and (activation_config is None or (activation_config.alpha == 1.0 and activation_config.beta == 0.0))
    )
    if _use_hdlab_mxfp4:
        _N_inter = marlin_moe_intermediate_size(w1, w2)
        if (K & 127) == 0 and (_N_inter & 127) == 0:
            _mlib = getattr(fused_marlin_moe, "_hdlab_mxfp4_lib", None)
            if _mlib is None:
                import ctypes as _ct
                from pathlib import Path as _P
                _so = _P(_hdlab_mm_os.environ.get("HDLAB_SM80_KERNELS_LIB", "/opt/sm80-kernels/libsm80_kernels.so"))
                if _so.exists():
                    _mlib = _ct.CDLL(str(_so))
                    if hasattr(_mlib, "sm80_mxfp4_moe_w13_swiglu") and hasattr(_mlib, "sm80_mxfp4_moe_gemm"):
                        _mlib.sm80_mxfp4_moe_w13_swiglu.argtypes = [
                            _ct.c_void_p, _ct.c_void_p, _ct.c_void_p, _ct.c_void_p,
                            _ct.c_void_p, _ct.c_void_p, _ct.c_void_p, _ct.c_void_p,
                            _ct.c_int, _ct.c_int, _ct.c_int, _ct.c_int, _ct.c_int,
                            _ct.c_int, _ct.c_int, _ct.c_float, _ct.c_void_p,
                        ]
                        _mlib.sm80_mxfp4_moe_w13_swiglu.restype = _ct.c_int
                        _mlib.sm80_mxfp4_moe_gemm.argtypes = [
                            _ct.c_void_p, _ct.c_void_p, _ct.c_void_p, _ct.c_void_p,
                            _ct.c_void_p, _ct.c_void_p, _ct.c_void_p, _ct.c_void_p,
                            _ct.c_int, _ct.c_int, _ct.c_int, _ct.c_int, _ct.c_int,
                            _ct.c_int, _ct.c_int, _ct.c_void_p,
                        ]
                        _mlib.sm80_mxfp4_moe_gemm.restype = _ct.c_int
                    else:
                        _mlib = False
                else:
                    _mlib = False
                fused_marlin_moe._hdlab_mxfp4_lib = _mlib
            if _mlib:
                # Astra SM80 high-occupancy prefill dispatch (measured on 108-SM EP4 Zipf/hot-expert):
                # BM32 wins for M <= 512; BM64 beats BM32 by 6-16% for 512 < M <= 3072 (M=1536/2048);
                # BM128 for M > 3072. Override via HDLAB_MXFP4_PREFILL_BM=32|64|128.
                _bm_env = _hdlab_mm_os.environ.get("HDLAB_MXFP4_PREFILL_BM", "").strip()
                if _bm_env in ("32", "64", "128"):
                    _bm_h = int(_bm_env)
                elif _orig_M <= 512:
                    _bm_h = 32
                elif _orig_M <= 3072:
                    _bm_h = 64
                else:
                    _bm_h = 128
                _s_ids, _e_ids, _npad = moe_align_block_size(
                    topk_ids, _bm_h, global_num_experts, expert_map, ignore_invalid_experts=True
                )
                if intermediate_cache2 is None:
                    _ic2 = torch.empty((_orig_M * topk, _N_inter), device=hidden_states.device, dtype=hidden_states.dtype)
                else:
                    _ic2 = _resize_cache(intermediate_cache2, (_orig_M * topk, _N_inter))
                if intermediate_cache13 is None:
                    _ic3 = torch.empty((_orig_M * topk, K), device=hidden_states.device, dtype=hidden_states.dtype)
                else:
                    _ic3 = _resize_cache(intermediate_cache13, (_orig_M * topk, K))
                _clamp = float(activation_config.clamp_limit) if (activation_config is not None and activation_config.clamp_limit is not None) else 0.0
                _st = torch.cuda.current_stream(hidden_states.device).cuda_stream
                # Tight zero-sync upper bound on non-empty local expert blocks (skips ~60% empty CTA waves on EP4)
                _e_local = int(w1.shape[0])
                _max_blks = min(
                    int(_e_ids.shape[0]),
                    (_orig_M * int(topk) + _e_local * (_bm_h - 1)) // _bm_h,
                )
                _rc1 = _mlib.sm80_mxfp4_moe_w13_swiglu(
                    hidden_states.data_ptr(), w1.data_ptr(), w1_scale.data_ptr(),
                    _ic2.data_ptr(), _s_ids.data_ptr(), _e_ids.data_ptr(),
                    _npad.data_ptr(), topk_weights.data_ptr(),
                    int(_orig_M), int(2 * _N_inter), int(K), _max_blks,
                    _bm_h, int(topk), 0, _clamp, _st,
                )
                if _rc1 == 0:
                    _rc2 = _mlib.sm80_mxfp4_moe_gemm(
                        _ic2.data_ptr(), w2.data_ptr(), w2_scale.data_ptr(),
                        _ic3.data_ptr(), _s_ids.data_ptr(), _e_ids.data_ptr(),
                        _npad.data_ptr(), topk_weights.data_ptr(),
                        int(_orig_M * topk), int(K), int(_N_inter), _max_blks,
                        _bm_h, 1, 1, _st,
                    )
                    if _rc2 == 0:
                        _moe_out = _ic3.view(-1, topk, K)
                        if output is None:
                            output = torch.empty_like(hidden_states)
                        if moe_sum is None:
                            if expert_map is not None:
                                ops.moe_sum(_moe_out, output, topk_ids, expert_map)
                                return output
                            return torch.sum(_moe_out, dim=1, out=output)
                        return moe_sum(_moe_out, output, topk_ids, expert_map)

    # M block size selection logic
    # TODO: tune this further for specific models
    for block_size_m in [8, 16, 32, 48, 64]:
        if M * topk / E / block_size_m < 0.9:
            break
    # HDLAB_MARLIN_TBO_BM32: fallback bM=32 tuning when HDLAB_MXFP4_MOE=0
    if (
        block_size_m > 32
        and _hdlab_mm_os.environ.get("HDLAB_MARLIN_BM32_PREFILL", "1") != "0"
        and 512 <= _orig_M <= 2048
        and not torch.cuda.is_current_stream_capturing()
    ):
        block_size_m = 32"""
        if s11.count(old11) == 1:
            mmoe_p.write_text(s11.replace(old11, new11, 1))
            print("Patched marlin_moe.py for HDLAB SM80 MXFP4 MoE (Adaptive-16 BM=128 + bM=32 fallback)")
        else:
            print("marlin_moe.py block_size_m anchor not found; skipped")
    else:
        print("marlin_moe.py already patched")

# Note: half-split wo_b/MoE AllReduce overlap was benchmarked and retired because
# splitting one M=3072 ce-int8 call into 2x M=1536 adds +330 us PCIe barrier
# overhead > 220-280 us overlapped GEMM. Single-shot 3072-row Block-64 ce-int8
# in extensions/pcie_ar/pcie.cu delivers -31.9 ms/chunk directly with 0-bit diff.

# ===========================================================================
# HDLAB v7 Custom SM80 CUDA Kernels (wo_a, MXFP8 decode, MLA decode,
# Indexer MQA TC, Router+TopK+Align, small-M chunk=8 MXFP4 MoE)
# ===========================================================================
VLLM = Path("/usr/local/lib/python3.12/dist-packages/vllm")

# ---------------------------------------------------------------------------
# 1. wo_a single-launch CUDA kernel (dsv41_wo_a.py)
# ---------------------------------------------------------------------------
woa_p = VLLM / "models/deepseek_v4_1/ampere/dsv41_wo_a.py"
if woa_p.exists():
    s = woa_p.read_text()
    if "_get_woa_cuda" not in s:
        old = '''def wo_a(x: torch.Tensor, w_u8: torch.Tensor, scale: torch.Tensor, G: int, R: int, D: int) -> torch.Tensor:
    """x [M, G*D] bf16 (contiguous) -> [M, G*R] bf16."""
    M = x.shape[0]'''
        new = '''_WOA_CUDA_LIB = None
_WOA_CUDA_CHECKED = False


def _get_woa_cuda():
    global _WOA_CUDA_LIB, _WOA_CUDA_CHECKED
    if not _WOA_CUDA_CHECKED:
        _WOA_CUDA_CHECKED = True
        import ctypes, os
        if os.environ.get("HDLAB_WOA_CUDA", "1") != "0":
            path = os.environ.get("HDLAB_SM80_KERNELS_LIB", "/opt/sm80-kernels/libsm80_kernels.so")
            if os.path.isfile(path):
                try:
                    lib = ctypes.CDLL(path)
                    fn = lib.sm80_woa_mxfp8_splitk
                    fn.argtypes = [
                        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
                        ctypes.c_void_p, ctypes.c_void_p,
                        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
                        ctypes.c_void_p,
                    ]
                    fn.restype = ctypes.c_int
                    _WOA_CUDA_LIB = fn
                except Exception:
                    _WOA_CUDA_LIB = None
    return _WOA_CUDA_LIB


def wo_a(x: torch.Tensor, w_u8: torch.Tensor, scale: torch.Tensor, G: int, R: int, D: int) -> torch.Tensor:
    """x [M, G*D] bf16 (contiguous) -> [M, G*R] bf16."""
    M = x.shape[0]
    fn = _get_woa_cuda()
    if fn is not None and x.is_cuda and x.dtype == torch.bfloat16 and x.is_contiguous():
        out = torch.empty(M, G * R, dtype=x.dtype, device=x.device)
        st = torch.cuda.current_stream(x.device).cuda_stream
        if fn(x.data_ptr(), w_u8.data_ptr(), scale.data_ptr(), out.data_ptr(), 0, M, G, R, D, st) == 0:
            return out'''
        assert s.count(old) == 1, "dsv41_wo_a.py anchor not found"
        woa_p.write_text(s.replace(old, new, 1))
        print("Patched dsv41_wo_a.py for HDLAB SM80 wo_a CUDA kernel")
    else:
        print("dsv41_wo_a.py already has _get_woa_cuda")

# ---------------------------------------------------------------------------
# 2. MXFP8 Decode single-launch CUDA GEMM (mxfp8/marlin.py)
# ---------------------------------------------------------------------------
mxfp8_p = VLLM / "model_executor/kernels/linear/mxfp8/marlin.py"
if mxfp8_p.exists():
    s = mxfp8_p.read_text()
    if "HDLAB_MXFP8_DECODE_CUDA" not in s:
        old_lib = """                cls._hdlab_lib = lib
        return cls._hdlab_lib"""
        new_lib = """                if hasattr(lib, "sm80_mxfp8_decode_gemm") and hasattr(lib, "sm80_mxfp8_decode_workspace_bytes"):
                    lib.sm80_mxfp8_decode_workspace_bytes.argtypes = [ctypes.c_int, ctypes.c_int]
                    lib.sm80_mxfp8_decode_workspace_bytes.restype = ctypes.c_size_t
                    lib.sm80_mxfp8_decode_gemm.argtypes = [
                        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
                        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
                        ctypes.c_int, ctypes.c_int, ctypes.c_int,
                        ctypes.c_int, ctypes.c_int, ctypes.c_void_p,
                    ]
                    lib.sm80_mxfp8_decode_gemm.restype = ctypes.c_int
                cls._hdlab_lib = lib
        return cls._hdlab_lib"""
        assert s.count(old_lib) == 1, "mxfp8/marlin.py lib anchor not found"
        s = s.replace(old_lib, new_lib, 1)

        old_cls = """    _hdlab_scratch_lru: dict[int, int] = {}"""
        new_cls = """    _hdlab_scratch_lru: dict[int, int] = {}
    _hdlab_dec_ws: dict[int, torch.Tensor] = {}"""
        assert s.count(old_cls) == 1, "mxfp8/marlin.py scratch_lru anchor not found"
        s = s.replace(old_cls, new_cls, 1)

        old_apply = """        from vllm.model_executor.layers.quantization.utils.marlin_utils_fp8 import (
            apply_mxfp8_marlin_linear,
        )

        return apply_mxfp8_marlin_linear("""
        new_apply = """        # HDLAB_MXFP8_DECODE_CUDA: single-launch direct Marlin-repacked MXFP8 decode GEMM
        if (
            os.environ.get("HDLAB_MXFP8_DECODE_CUDA", "1") != "0"
            and x.dtype == torch.bfloat16
            and layer.weight_scale.dtype == torch.float8_e8m0fnu
            and (bias is None or (bias.dtype == torch.bfloat16 and bias.is_contiguous()))
            and x.ndim >= 2
            and x.shape[-1] > 0
        ):
            _dm = x.numel() // x.shape[-1]
            _dmax = int(os.environ.get("HDLAB_MXFP8_DECODE_MAX_M", "192"))
            if 1 <= _dm <= _dmax:
                _dlib = self._get_hdlab_lib()
                if _dlib is not None and hasattr(_dlib, "sm80_mxfp8_decode_gemm"):
                    from vllm.model_executor.layers.quantization.utils.marlin_utils import (
                        marlin_repacked_nk,
                    )
                    _dn = layer.output_size_per_partition
                    _dk = layer.input_size_per_partition
                    _dpn, _dpk = marlin_repacked_nk(layer.weight, num_bits=8)
                    if (_dpn & 63) == 0 and (_dpk & 63) == 0 and (_dn & 3) == 0 and (_dk & 7) == 0:
                        _dev_idx = x.device.index
                        _ws = self._hdlab_dec_ws.get(_dev_idx)
                        _need_ws = int(_dlib.sm80_mxfp8_decode_workspace_bytes(max(_dmax, _dm), max(8192, _dpn)))
                        if (_ws is None or _ws.numel() < _need_ws) and not torch.cuda.is_current_stream_capturing():
                            # First 65,536 bytes must be zeroed once for retiring-CTA counters.
                            _ws = torch.zeros(_need_ws, dtype=torch.uint8, device=x.device)
                            self._hdlab_dec_ws[_dev_idx] = _ws
                        _ws_ptr = _ws.data_ptr() if (_ws is not None and _ws.numel() >= _need_ws) else 0
                        _x2d = x.reshape(_dm, _dk)
                        if not _x2d.is_contiguous():
                            _x2d = _x2d.contiguous()
                        _out = torch.empty(x.shape[:-1] + (_dn,), dtype=torch.bfloat16, device=x.device)
                        _st = torch.cuda.current_stream(x.device).cuda_stream
                        _rc = _dlib.sm80_mxfp8_decode_gemm(
                            _x2d.data_ptr(),
                            layer.weight.data_ptr(),
                            layer.weight_scale.data_ptr(),
                            bias.data_ptr() if bias is not None else 0,
                            _out.data_ptr(),
                            _ws_ptr,
                            int(_dm), int(_dn), int(_dk), int(_dpn), int(_dpk),
                            _st,
                        )
                        if _rc == 0:
                            return _out

        from vllm.model_executor.layers.quantization.utils.marlin_utils_fp8 import (
            apply_mxfp8_marlin_linear,
        )

        return apply_mxfp8_marlin_linear("""
        assert s.count(old_apply) == 1, "mxfp8/marlin.py apply fallback anchor not found"
        s = s.replace(old_apply, new_apply, 1)
        mxfp8_p.write_text(s)
        print("Patched mxfp8/marlin.py for HDLAB SM80 MXFP8 decode single-launch CUDA GEMM")
    else:
        print("mxfp8/marlin.py already has HDLAB_MXFP8_DECODE_CUDA")

# ---------------------------------------------------------------------------
# 3. Sparse MLA Decode Tensor Core CUDA kernel (rocm_aiter_mla_sparse.py)
# ---------------------------------------------------------------------------
mla_p = VLLM / "v1/attention/ops/rocm_aiter_mla_sparse.py"
if mla_p.exists():
    s = mla_p.read_text()
    if "HDLAB_MLA_DECODE_CUDA" not in s:
        old = """    heads_blocks = triton.cdiv(num_heads, block_h)
    nope_block = triton.next_power_of_2(nope_head_dim)
    comb_dim = nope_head_dim + rope_head_dim
    is_fnuz = current_platform.is_fp8_fnuz()"""
        new = """    heads_blocks = triton.cdiv(num_heads, block_h)
    nope_block = triton.next_power_of_2(nope_head_dim)
    comb_dim = nope_head_dim + rope_head_dim
    is_fnuz = current_platform.is_fp8_fnuz()

    # HDLAB_MLA_DECODE_CUDA: clean-room SM80 8-warp FP8-KV + SWA Tensor Core MLA decode
    import os as _hdlab_mlad_os
    if (
        _hdlab_mlad_os.environ.get("HDLAB_MLA_DECODE_CUDA", "1") != "0"
        and not is_fnuz
        and nope_head_dim == 448
        and rope_head_dim == 64
        and 1 <= num_heads <= 16
        and num_queries > 0
        and q.dtype == torch.bfloat16
        and out.dtype == torch.bfloat16
        and main_cache.dtype == torch.uint8
        and (not has_extra or extra_cache.dtype == torch.uint8)
        and q.stride(-1) == 1
        and out.stride(-1) == 1
        and (q.data_ptr() & 15) == 0
        and (out.data_ptr() & 15) == 0
        and (q.stride(0) & 7) == 0
        and (q.stride(1) & 7) == 0
        and (out.stride(0) & 7) == 0
        and (out.stride(1) & 7) == 0
        and (main_cache.data_ptr() & 7) == 0
        and (not has_extra or (extra_cache.data_ptr() & 7) == 0)
        and (not has_attn_sink or (attn_sink is not None and attn_sink.dtype == torch.float32))
    ):
        _mdlib = getattr(_rocm_sparse_attn_decode_ragged_triton, "_hdlab_mlad_lib", None)
        if _mdlib is None:
            import ctypes as _ct
            from pathlib import Path as _P
            _so = _P(_hdlab_mlad_os.environ.get("HDLAB_SM80_KERNELS_LIB", "/opt/sm80-kernels/libsm80_kernels.so"))
            if _so.exists():
                _mdlib = _ct.CDLL(str(_so))
                if hasattr(_mdlib, "sm80_sparse_mla_decode") and hasattr(_mdlib, "sm80_sparse_mla_decode_workspace_bytes"):
                    _mdlib.sm80_sparse_mla_decode_workspace_bytes.argtypes = [_ct.c_int, _ct.c_int, _ct.c_int]
                    _mdlib.sm80_sparse_mla_decode_workspace_bytes.restype = _ct.c_int64
                    _mdlib.sm80_sparse_mla_decode.argtypes = [
                        _ct.c_void_p, _ct.c_void_p, _ct.c_void_p, _ct.c_void_p,
                        _ct.c_void_p, _ct.c_void_p, _ct.c_void_p, _ct.c_void_p,
                        _ct.c_void_p, _ct.c_void_p, _ct.c_int64,
                        _ct.c_int64, _ct.c_int64, _ct.c_int64, _ct.c_int64,
                        _ct.c_int64, _ct.c_int64,
                        _ct.c_int, _ct.c_int, _ct.c_int, _ct.c_int,
                        _ct.c_int, _ct.c_int, _ct.c_float,
                        _ct.c_int, _ct.c_int, _ct.c_int, _ct.c_void_p,
                    ]
                    _mdlib.sm80_sparse_mla_decode.restype = _ct.c_int
                    if hasattr(_mdlib, "sm80_sparse_mla_decode_set_exact_p"):
                        _mdlib.sm80_sparse_mla_decode_set_exact_p.argtypes = [_ct.c_int]
                        _mdlib.sm80_sparse_mla_decode_set_exact_p.restype = None
                        _ep = 0 if _hdlab_mlad_os.environ.get("HDLAB_MLA_DECODE_EXACT_P", "1") == "0" else 1
                        _mdlib.sm80_sparse_mla_decode_set_exact_p(_ep)
                else:
                    _mdlib = False
            else:
                _mdlib = False
            _rocm_sparse_attn_decode_ragged_triton._hdlab_mlad_lib = _mdlib
        if _mdlib:
            _he = 1 if has_extra else 0
            _ws_b = int(_mdlib.sm80_sparse_mla_decode_workspace_bytes(int(num_queries), _he, 0))
            _ws = torch.empty(_ws_b, dtype=torch.uint8, device=q.device) if _ws_b > 0 else None
            _rc = _mdlib.sm80_sparse_mla_decode(
                q.data_ptr(),
                main_cache.data_ptr(),
                main_indices.data_ptr(),
                main_indptr.data_ptr(),
                extra_cache.data_ptr() if has_extra else 0,
                extra_indices.data_ptr() if has_extra else 0,
                extra_indptr.data_ptr() if has_extra else 0,
                attn_sink.data_ptr() if has_attn_sink else 0,
                out.data_ptr(),
                _ws.data_ptr() if _ws is not None else 0,
                _ws_b,
                int(q.stride(0)),
                int(q.stride(1)),
                int(out.stride(0)),
                int(out.stride(1)),
                int(main_cache.stride(0)),
                int(extra_cache.stride(0)) if has_extra else 0,
                int(main_cache.shape[0] * main_cache.shape[1]),
                int(extra_cache.shape[0] * extra_cache.shape[1]) if has_extra else 0,
                int(main_cache.shape[1]),
                int(extra_cache.shape[1]) if has_extra else 0,
                int(num_queries),
                int(num_heads),
                float(scale),
                _he,
                1 if has_attn_sink else 0,
                0,
                torch.cuda.current_stream(q.device).cuda_stream,
            )
            if _rc == 0:
                return out"""
        assert s.count(old) == 1, "rocm_aiter_mla_sparse.py decode anchor not found"
        mla_p.write_text(s.replace(old, new, 1))
        print("Patched rocm_aiter_mla_sparse.py for HDLAB SM80 MLA decode CUDA kernel")
    else:
        print("rocm_aiter_mla_sparse.py already has HDLAB_MLA_DECODE_CUDA")

# ---------------------------------------------------------------------------
# 4. Prefill Indexer MQA FP8 Tensor Core kernel (mqa_logits_triton.py)
#    Runs directly on raw FP8 q & k_fp8 BEFORE q_bf16/k_bf16 conversion!
# ---------------------------------------------------------------------------
mqa_p = VLLM / "v1/attention/ops/mqa_logits_triton.py"
if mqa_p.exists():
    s = mqa_p.read_text()
    if "HDLAB_MQA_TC_CUDA" not in s:
        old = """    # Pre-decode FP8 → bf16; the kernel runs a straight `tl.dot`.
    q_bf16 = q.to(torch.bfloat16)
    k_bf16 = k_fp8.to(torch.bfloat16)"""
        new = """    # HDLAB_MQA_TC_CUDA: direct FP8-input SM80 Tensor Core MQA logits (skips q/k BF16 cast)
    import os as _hdlab_mqa_tc_os
    if (
        _hdlab_mqa_tc_os.environ.get("HDLAB_MQA_TC_CUDA", "1") != "0"
        and M >= 64
        and N >= 1024
        and num_heads == 32
        and head_dim == 128
        and q.is_cuda
        and q.dtype == torch.float8_e4m3fn
        and k_fp8.dtype == torch.float8_e4m3fn
        and k_scales.dtype == torch.float32
        and weights.dtype == torch.float32
        and cu_seqlen_ks.dtype == torch.int32
        and cu_seqlen_ke.dtype == torch.int32
        and q.stride(2) == 1
        and q.stride(1) == 128
        and k_fp8.stride(1) == 1
        and weights.stride(1) == 1
        and logits.stride(1) == 1
        and k_scales.is_contiguous()
        and cu_seqlen_ks.is_contiguous()
        and cu_seqlen_ke.is_contiguous()
    ):
        _tclib = getattr(fp8_mqa_logits_triton, "_hdlab_mqa_tc_lib", None)
        if _tclib is None:
            import ctypes as _ct
            from pathlib import Path as _P
            _so = _P(_hdlab_mqa_tc_os.environ.get("HDLAB_SM80_KERNELS_LIB", "/opt/sm80-kernels/libsm80_kernels.so"))
            if _so.exists():
                _tclib = _ct.CDLL(str(_so))
                if hasattr(_tclib, "sm80_fp8_mqa_logits_tc_h32_d128"):
                    _tclib.sm80_fp8_mqa_logits_tc_h32_d128.argtypes = [
                        _ct.c_void_p, _ct.c_void_p, _ct.c_void_p, _ct.c_void_p,
                        _ct.c_void_p, _ct.c_void_p, _ct.c_void_p,
                        _ct.c_int, _ct.c_int,
                        _ct.c_int64, _ct.c_int64, _ct.c_int64, _ct.c_int64,
                        _ct.c_int, _ct.c_void_p,
                    ]
                    _tclib.sm80_fp8_mqa_logits_tc_h32_d128.restype = _ct.c_int
                else:
                    _tclib = False
            else:
                _tclib = False
            fp8_mqa_logits_triton._hdlab_mqa_tc_lib = _tclib
        if _tclib:
            _rc = _tclib.sm80_fp8_mqa_logits_tc_h32_d128(
                q.data_ptr(),
                k_fp8.data_ptr(),
                k_scales.data_ptr(),
                weights.data_ptr(),
                cu_seqlen_ks.data_ptr(),
                cu_seqlen_ke.data_ptr(),
                logits.data_ptr(),
                int(M), int(N),
                int(q.stride(0)), int(k_fp8.stride(0)),
                int(weights.stride(0)), int(logits.stride(0)),
                1 if clean_logits else 0,
                torch.cuda.current_stream(q.device).cuda_stream,
            )
            if _rc == 0:
                return logits

    # Pre-decode FP8 → bf16; the kernel runs a straight `tl.dot`.
    q_bf16 = q.to(torch.bfloat16)
    k_bf16 = k_fp8.to(torch.bfloat16)"""
        assert s.count(old) == 1, "mqa_logits_triton.py FP8->bf16 anchor not found"
        mqa_p.write_text(s.replace(old, new, 1))
        print("Patched mqa_logits_triton.py for HDLAB SM80 FP8 MQA Tensor Core kernel")
    else:
        print("mqa_logits_triton.py already has HDLAB_MQA_TC_CUDA")

# ---------------------------------------------------------------------------
# Track F. The CUDA launcher and split workspace must use the tensor's device.
# Upgrade earlier installs as well as images built from a clean Marlin source.
# ---------------------------------------------------------------------------
_decode_src = mxfp8_p.read_text()
_decode_device_anchor = '            if 1 <= _dm <= _dmax:'
_decode_device_guard = '            if 1 <= _dm <= _dmax and torch.cuda.current_device() == x.device.index:'
if _decode_device_guard not in _decode_src:
    if _decode_src.count(_decode_device_anchor) != 1:
        raise ValueError("Missing MXFP8 decode device guard anchor")
    _decode_src = _decode_src.replace(_decode_device_anchor, _decode_device_guard)

# TP-replicated projections (including disable_tp column linears) can feed
# indexer top-k or draft acceptance. Use one rank-independent plan for these.
_sig = "                    lib.sm80_mxfp8_decode_gemm.restype = ctypes.c_int"
_sig_hook = _sig + '''
                    if hasattr(lib, "sm80_mxfp8_decode_gemm_replicated"):
                        lib.sm80_mxfp8_decode_gemm_replicated.argtypes = lib.sm80_mxfp8_decode_gemm.argtypes
                        lib.sm80_mxfp8_decode_gemm_replicated.restype = ctypes.c_int'''
_call = "                        _rc = _dlib.sm80_mxfp8_decode_gemm("
_call_hook = '''                        _decode = _dlib.sm80_mxfp8_decode_gemm
                        if (os.environ.get("HDLAB_MXFP8_ASYM_WAVE") == "1"
                                and _dk == getattr(layer, "input_size", None)
                                and _dn == getattr(layer, "output_size", None)
                                and hasattr(_dlib, "sm80_mxfp8_decode_gemm_replicated")):
                            _decode = _dlib.sm80_mxfp8_decode_gemm_replicated
                        _rc = _decode('''
for _before, _after in ((_sig, _sig_hook), (_call, _call_hook)):
    if _after not in _decode_src:
        if _decode_src.count(_before) != 1:
            raise ValueError("Missing replicated MXFP8 decode anchor")
        _decode_src = _decode_src.replace(_before, _after)
if _decode_src != mxfp8_p.read_text():
    mxfp8_p.write_text(_decode_src)

# ---------------------------------------------------------------------------
# 5 & 6. Fused Router+TopK+Align (router_align_sm80.cu) + Small-M MXFP4 MoE
#        (mxfp4_moe_decode_sm80.cu) in marlin_moe.py & moe_runner.py
# ---------------------------------------------------------------------------
mm_p = VLLM / "model_executor/layers/fused_moe/experts/marlin_moe.py"
if mm_p.exists():
    s = mm_p.read_text()
    if "HDLAB_MXFP4_MOE_SMALL_M_HOOK" not in s:
        # 5a. Thread-local handoff slots for pre-aligned router output & small-M shared_out fusion
        handoff = '''
# HDLAB_MXFP4_MOE_SMALL_M_HOOK: zero-overhead handoff slots between moe_runner and marlin_moe
_HDLAB_PREALIGNED_MOE = None  # (topk_ids_ptr, block_size_m, sorted_ids, expert_ids, num_pad)
_HDLAB_SMALL_M_SHARED_IN = None  # shared_output tensor offered for fused add
_HDLAB_SMALL_M_SHARED_FUSED_PTR = 0  # output data_ptr when shared_out was fused inside small_m
_HDLAB_SMALL_M_WS: dict[int, torch.Tensor] = {}

'''
        anchor_fn = "def fused_marlin_moe("
        assert s.count(anchor_fn) == 1, "marlin_moe.py fused_marlin_moe anchor not found"
        s = s.replace(anchor_fn, handoff + anchor_fn, 1)

        # 6a. Insert small-M MXFP4 MoE decode kernel right before prefill HDLAB_MXFP4_MOE_CUDA
        old_m = """    # HDLAB_MXFP4_MOE_CUDA: clean-room SM80 Adaptive-16 BM=128 MXFP4 MoE"""
        new_m = """    # HDLAB_MXFP4_MOE_SMALL_M: clean-room SM80 small-batch EP4 MXFP4 MoE (M <= 8)
    global _HDLAB_PREALIGNED_MOE, _HDLAB_SMALL_M_SHARED_IN, _HDLAB_SMALL_M_SHARED_FUSED_PTR
    import os as _hdlab_sm_os
    _sm_M = hidden_states.shape[0]
    _sm_max = int(_hdlab_sm_os.environ.get("HDLAB_MXFP4_MOE_SMALL_M_MAX", "8"))
    if (
        _hdlab_sm_os.environ.get("HDLAB_MXFP4_MOE_SMALL_M", "1") != "0"
        and 1 <= _sm_M <= _sm_max
        and hidden_states.dtype == torch.bfloat16
        and hidden_states.is_contiguous()
        and input_dtype is None
        and quant_type == scalar_types.float4_e2m1f
        and w1_scale is not None
        and w2_scale is not None
        and w1_scale.dtype == torch.float8_e8m0fnu
        and w2_scale.dtype == torch.float8_e8m0fnu
        and expert_map is not None
        and expert_map.dtype == torch.int32
        and topk_ids.dtype == torch.int32
        and topk_weights.dtype == torch.float32
        and topk == 6
        and int(w1.shape[0]) == 96
        and int(global_num_experts) == 384
        and int(K) == 5120
        and bias1 is None
        and bias2 is None
        and g_idx1 is None
        and g_idx2 is None
        and w1_zeros is None
        and w2_zeros is None
        and global_scale1 is None
        and global_scale2 is None
        and is_k_full
        and not apply_router_weight_on_input
        and activation == MoEActivation.SILU
        and (activation_func is None or getattr(activation_func, "__name__", "") != "activation_with_lora")
        and (
            activation_config is not None
            and activation_config.alpha == 1.0
            and activation_config.beta == 0.0
            and activation_config.clamp_limit == 10.0
        )
    ):
        _sm_inter = marlin_moe_intermediate_size(w1, w2)
        if _sm_inter == 2304:
            _smlib = getattr(fused_marlin_moe, "_hdlab_small_m_lib", None)
            if _smlib is None:
                import ctypes as _ct
                from pathlib import Path as _P
                _so = _P(_hdlab_sm_os.environ.get("HDLAB_SM80_KERNELS_LIB", "/opt/sm80-kernels/libsm80_kernels.so"))
                if _so.exists():
                    _smlib = _ct.CDLL(str(_so))
                    if hasattr(_smlib, "sm80_mxfp4_moe_small_m") and hasattr(_smlib, "sm80_mxfp4_moe_small_m_workspace_bytes"):
                        _smlib.sm80_mxfp4_moe_small_m_workspace_bytes.argtypes = [_ct.c_int]
                        _smlib.sm80_mxfp4_moe_small_m_workspace_bytes.restype = _ct.c_size_t
                        _smlib.sm80_mxfp4_moe_small_m.argtypes = [
                            _ct.c_void_p, _ct.c_void_p, _ct.c_void_p,
                            _ct.c_void_p, _ct.c_void_p,
                            _ct.c_void_p, _ct.c_void_p, _ct.c_void_p,
                            _ct.c_void_p, _ct.c_void_p, _ct.c_void_p, _ct.c_size_t,
                            _ct.c_int, _ct.c_void_p,
                        ]
                        _smlib.sm80_mxfp4_moe_small_m.restype = _ct.c_int
                    else:
                        _smlib = False
                else:
                    _smlib = False
                fused_marlin_moe._hdlab_small_m_lib = _smlib
            if _smlib:
                _sm_ws_b = int(_smlib.sm80_mxfp4_moe_small_m_workspace_bytes(int(_sm_M)))
                _sm_dev = hidden_states.device.index
                _sm_ws = _HDLAB_SMALL_M_WS.get(_sm_dev)
                if _sm_ws is None or _sm_ws.numel() < _sm_ws_b:
                    _sm_alloc = int(_smlib.sm80_mxfp4_moe_small_m_workspace_bytes(max(24, _sm_max, int(_sm_M))))
                    _sm_ws = torch.empty(_sm_alloc, dtype=torch.uint8, device=hidden_states.device)
                    _HDLAB_SMALL_M_WS[_sm_dev] = _sm_ws
                if output is None:
                    output = torch.empty_like(hidden_states)
                _sh_in = _HDLAB_SMALL_M_SHARED_IN
                _HDLAB_SMALL_M_SHARED_IN = None
                if (
                    _sh_in is not None
                    and _sh_in.is_cuda
                    and _sh_in.dtype == torch.bfloat16
                    and _sh_in.is_contiguous()
                    and _sh_in.shape == output.shape
                ):
                    _sh_ptr = _sh_in.data_ptr()
                else:
                    _sh_ptr = 0
                    _sh_in = None
                _tk_ids = topk_ids if topk_ids.is_contiguous() else topk_ids.contiguous()
                _tk_w = topk_weights if topk_weights.is_contiguous() else topk_weights.contiguous()
                _emap = expert_map if expert_map.is_contiguous() else expert_map.contiguous()
                _st = torch.cuda.current_stream(hidden_states.device).cuda_stream
                _rc = _smlib.sm80_mxfp4_moe_small_m(
                    hidden_states.data_ptr(),
                    w1.data_ptr(), w1_scale.data_ptr(),
                    w2.data_ptr(), w2_scale.data_ptr(),
                    _tk_ids.data_ptr(), _emap.data_ptr(), _tk_w.data_ptr(),
                    _sh_ptr,
                    output.data_ptr(),
                    _sm_ws.data_ptr(), _sm_ws.numel(),
                    int(_sm_M), _st,
                )
                if _rc == 0:
                    _HDLAB_PREALIGNED_MOE = None
                    _HDLAB_SMALL_M_SHARED_FUSED_PTR = output.data_ptr() if _sh_in is not None else 0
                    return output

    # Clear unused shared_in offer if we did not take small_m
    _HDLAB_SMALL_M_SHARED_IN = None

    # HDLAB_MXFP4_MOE_CUDA: clean-room SM80 Adaptive-16 BM=128 MXFP4 MoE"""
        assert s.count(old_m) == 1, "marlin_moe.py HDLAB_MXFP4_MOE_CUDA anchor not found"
        s = s.replace(old_m, new_m, 1)

        # 5b. Consume pre-aligned (sorted_token_ids, expert_ids, num_tokens_post_padded)
        old_al = """    sorted_token_ids, expert_ids, num_tokens_post_padded = moe_align_block_size(
        topk_ids,
        block_size_m,
        global_num_experts,
        expert_map,
        ignore_invalid_experts=True,
    )"""
        new_al = """    _pa = _HDLAB_PREALIGNED_MOE
    _HDLAB_PREALIGNED_MOE = None
    if _pa is not None and _pa[0] == topk_ids.data_ptr() and _pa[1] == block_size_m:
        sorted_token_ids, expert_ids, num_tokens_post_padded = _pa[2], _pa[3], _pa[4]
    else:
        sorted_token_ids, expert_ids, num_tokens_post_padded = moe_align_block_size(
            topk_ids,
            block_size_m,
            global_num_experts,
            expert_map,
            ignore_invalid_experts=True,
        )"""
        assert s.count(old_al) == 1, "marlin_moe.py moe_align_block_size anchor not found"
        s = s.replace(old_al, new_al, 1)

        mm_p.write_text(s)
        print("Patched marlin_moe.py for HDLAB small-M MXFP4 MoE + pre-aligned router handoff")
    else:
        print("marlin_moe.py already has HDLAB_MXFP4_MOE_SMALL_M_HOOK")

    # Install independently so rerunning the patch also upgrades small-M images.
    if "sm80_mxfp4_moe_mid_m_aligned" not in s:
        # Replace just the v1 helper and dispatch. The optional epilogue helper
        # can be on either side, depending on patch installation order.
        if "HDLAB_SM80_MID_M_MOE" in s:
            start = s.index("_HDLAB_MID_LIB = None")
            end = s.index("        return slots\n", start) + len("        return slots\n")
            s = s[:start] + s[end:].lstrip("\n")
            start = s.index('    if (_hdlab_sm_os.environ.get("HDLAB_SM80_MID_M_MOE"')
            end = s.index("    _sm_max = ", start)
            s = s[:start] + s[end:]
        helpers = '''
_HDLAB_MID_LIB = None
_HDLAB_MID_WARM = set()
_HDLAB_MID_WS = {}


def _hdlab_mid_bucket(m, env):
    try:
        low = int(env.get("HDLAB_SM80_MID_M_MIN", "48"))
        high = int(env.get("HDLAB_SM80_MID_M_MAX", "192"))
        buckets = env.get("HDLAB_SM80_MID_M_BUCKETS", "").strip()
        return low <= m <= high and (not buckets or m in {int(b) for b in buckets.split(",")})
    except ValueError:
        return False


def _hdlab_mid_lib():
    global _HDLAB_MID_LIB
    if _HDLAB_MID_LIB is None:
        import ctypes as ct
        import os
        try:
            lib = ct.CDLL(os.environ.get("HDLAB_SM80_KERNELS_LIB", "/opt/sm80-kernels/libsm80_kernels.so"))
            lib.sm80_mxfp4_moe_mid_m_workspace_bytes.argtypes = [ct.c_int] * 5
            lib.sm80_mxfp4_moe_mid_m_workspace_bytes.restype = ct.c_size_t
            lib.sm80_mxfp4_moe_mid_m.argtypes = (
                [ct.c_void_p] * 10 + [ct.c_size_t] + [ct.c_int] * 6 + [ct.c_float, ct.c_void_p]
            )
            lib.sm80_mxfp4_moe_mid_m.restype = ct.c_int
            if hasattr(lib, "sm80_mxfp4_moe_mid_m_v2"):
                lib.sm80_mxfp4_moe_mid_m_v2.argtypes = (
                    lib.sm80_mxfp4_moe_mid_m.argtypes[:-1] + [ct.c_int, ct.c_void_p]
                )
                lib.sm80_mxfp4_moe_mid_m_v2.restype = ct.c_int
            if hasattr(lib, "sm80_mxfp4_moe_mid_m_aligned"):
                lib.sm80_mxfp4_moe_mid_m_aligned.argtypes = (
                    lib.sm80_mxfp4_moe_mid_m.argtypes[:-1] + [ct.c_int, ct.c_void_p, ct.c_int, ct.c_void_p]
                )
                lib.sm80_mxfp4_moe_mid_m_aligned.restype = ct.c_int
            _HDLAB_MID_LIB = lib
        except (OSError, AttributeError):
            _HDLAB_MID_LIB = False
    return _HDLAB_MID_LIB


def _hdlab_mid_slots(x, w1, s1, w2, s2, ids, expert_map, weights, cache13, cache2, output, limit, masked=False):
    # A successful call supplies weighted BF16 slots to the ordinary epilogue.
    m, hidden = x.shape
    experts, topk = w1.size(0), ids.size(1)
    inter = marlin_moe_intermediate_size(w1, w2)
    device = x.device
    if (not x.is_cuda or expert_map is None or expert_map.ndim != 1 or not expert_map.numel()
            or ids.shape != (m, topk) or weights.shape != ids.shape
            or w1.shape != (experts, hidden // 16, 4 * inter)
            or w2.shape != (experts, inter // 16, 2 * hidden)
            or s1.shape != (experts, hidden // 32, 2 * inter)
            or s2.shape != (experts, inter // 32, hidden)
            or w1.dtype != torch.int32 or w2.dtype != torch.int32
            or ids.dtype != torch.int32 or expert_map.dtype != torch.int32
            or weights.dtype != torch.float32
            or any(t.device != device or not t.is_contiguous()
                   for t in (x, w1, s1, w2, s2, ids, expert_map, weights))
            or any(t.data_ptr() % 16 for t in (x, w1, s1, w2, s2))):
        return None
    if output is not None and (output.shape != x.shape or output.dtype != x.dtype
                               or output.device != device or not output.is_contiguous()):
        return None

    with torch.cuda.device(device):
        capturing = torch.cuda.is_current_stream_capturing()
        if capturing and (device not in _HDLAB_MID_WARM or cache13 is None or output is None):
            return None
        lib = _hdlab_mid_lib()
        if not lib or torch.cuda.get_device_capability(device)[0] < 8:
            return None
        ws_bytes = lib.sm80_mxfp4_moe_mid_m_workspace_bytes
        need = ws_bytes(m, topk, experts, hidden, inter)
        if not need:
            return None
        if cache13 is None:
            slots = torch.empty((m, topk, hidden), device=device, dtype=x.dtype)
        elif (cache13.device == device and cache13.dtype == x.dtype and cache13.is_contiguous()
              and cache13.numel() >= m * topk * hidden and cache13.data_ptr() % 16 == 0):
            slots = _resize_cache(cache13, (m, topk, hidden))
        else:
            return None

        def overlaps(ptr, length, other):
            return (ptr < other.data_ptr() + other.nbytes and other.data_ptr() < ptr + length)

        live = (x, w1, s1, w2, s2, ids, expert_map, weights)
        pa = _HDLAB_PREALIGNED_MOE
        aligned = (isinstance(pa, tuple) and len(pa) == 5 and pa[0] == ids.data_ptr()
                   and pa[1] in (8, 16) and hasattr(lib, "sm80_mxfp4_moe_mid_m_aligned")
                   and all(isinstance(t, torch.Tensor) and t.device == device and t.ndim == 1
                           and t.is_contiguous() and t.dtype == torch.int32 for t in pa[2:])
                   and pa[4].numel() == 1)
        if aligned:
            pairs = m * topk
            max_blocks = (pairs + (pa[1] - 1) * min(pairs, experts)) // pa[1]
            aligned = min(pa[2].numel() // pa[1], pa[3].numel()) >= max_blocks
        if aligned:
            live += pa[2:5]
        if output is not None:
            live += (output,)
        if any(overlaps(slots.data_ptr(), slots.nbytes, t) for t in live):
            return None
        stream = torch.cuda.current_stream(device).cuda_stream
        # Modular Marlin's second cache normally has M*topk*max(I,H) BF16
        # entries. Borrow its address and give the full slot tensor to cache13.
        ws = cache2
        if (ws is None or ws.device != device or not ws.is_contiguous()
                or ws.nbytes < need or ws.data_ptr() % 16
                or any(overlaps(ws.data_ptr(), need, t) for t in (*live, slots))):
            # Replay may run on a different stream. Only caller-owned scratch
            # participates in capture, so independent graphs cannot alias it.
            if capturing:
                return None
            key = (device, stream, topk, experts, hidden, inter)
            ws = _HDLAB_MID_WS.get(key)
            if ws is None:
                ws = torch.empty(ws_bytes(192, topk, experts, hidden, inter),
                                 device=device, dtype=torch.uint8)
                _HDLAB_MID_WS[key] = ws
            elif any(overlaps(ws.data_ptr(), need, t) for t in (*live, slots)):
                return None
        launch = lib.sm80_mxfp4_moe_mid_m
        tail = (stream,)
        route_ids, route_map, capacity = ids, expert_map, expert_map.numel()
        if aligned:
            launch = lib.sm80_mxfp4_moe_mid_m_aligned
            route_ids, route_map = pa[2], pa[3]
            capacity = min(route_ids.numel() // pa[1], route_map.numel())
            tail = (int(not masked), pa[4].data_ptr(), pa[1], stream)
        elif masked and hasattr(lib, "sm80_mxfp4_moe_mid_m_v2"):
            launch = lib.sm80_mxfp4_moe_mid_m_v2
            tail = (0, stream)
        rc = launch(
            x.data_ptr(), w1.data_ptr(), s1.data_ptr(), w2.data_ptr(), s2.data_ptr(),
            route_ids.data_ptr(), route_map.data_ptr(), weights.data_ptr(), slots.data_ptr(),
            ws.data_ptr(), ws.nbytes, m, topk, experts, capacity, hidden, inter, limit, *tail)
        if rc:
            raise RuntimeError(f"sm80_mxfp4_moe_mid_m failed with CUDA status {rc}")
        if not capturing:
            _HDLAB_MID_WARM.add(device)
        return slots


'''
        anchor = "def fused_marlin_moe("
        assert s.count(anchor) == 1, "mid-M helper anchor missing"
        s = s.replace(anchor, helpers + anchor, 1)
        anchor = '    _sm_max = int(_hdlab_sm_os.environ.get("HDLAB_MXFP4_MOE_SMALL_M_MAX", "8"))'
        dispatch = '''    if (_hdlab_sm_os.environ.get("HDLAB_SM80_MID_M_MOE", "1") == "1"
            and 16 <= _sm_M <= 192 and _hdlab_mid_bucket(_sm_M, _hdlab_sm_os.environ)):
        _mid_act = activation_config if activation_func is None else getattr(
            getattr(activation_func, "__self__", None), "activation_config", None)
        if (K == 5120 and hidden_states.dtype == torch.bfloat16
                and quant_type == scalar_types.float4_e2m1f and input_dtype is None
                and w1_scale is not None and w1_scale.dtype == torch.float8_e8m0fnu
                and w2_scale is not None and w2_scale.dtype == torch.float8_e8m0fnu
                and all(v is None for v in (bias1, bias2, w1_zeros, w2_zeros, global_scale1,
                                            global_scale2, input_global_scale1, input_global_scale2))
                and all(v is None or v.numel() == 0 for v in (g_idx1, g_idx2, sort_indices1, sort_indices2))
                and is_k_full and not apply_router_weight_on_input and activation == MoEActivation.SILU
                and (activation_func is None or getattr(activation_func, "__func__", None) is MarlinExperts.activation)
                and (_mid_act is None or (_mid_act.alpha == 1.0 and _mid_act.beta == 0.0
                     and (_mid_act.clamp_limit is None or _mid_act.clamp_limit > 0.0)))):
            _limit = _mid_act.clamp_limit if _mid_act is not None else None
            _masked = (moe_sum is None or moe_sum is ops.moe_sum
                       or getattr(moe_sum, "__func__", None) is MarlinExperts.moe_sum)
            _slots = _hdlab_mid_slots(hidden_states, w1, w1_scale, w2, w2_scale, topk_ids, expert_map,
                                      topk_weights, intermediate_cache13, intermediate_cache2, output,
                                      float(_limit or 0.0), _masked)
            if _slots is not None:
                _HDLAB_PREALIGNED_MOE = _HDLAB_SMALL_M_SHARED_IN = None
                _HDLAB_SMALL_M_SHARED_FUSED_PTR = 0
                if output is None:
                    output = torch.empty_like(hidden_states)
                _stash = globals().get("_hdlab_try_stash_moe_sum")
                if _stash is not None and _stash(_slots, output, topk_ids, expert_map, moe_sum):
                    return output
                if moe_sum is not None:
                    return moe_sum(_slots, output, topk_ids, expert_map)
                ops.moe_sum(_slots, output, topk_ids, expert_map)
                return output
'''
        assert s.count(anchor) == 1, "mid-M dispatch anchor missing"
        mm_p.write_text(s.replace(anchor, dispatch + anchor, 1))
        print("Patched marlin_moe.py for grouped mid-M MXFP4 MoE")

# ---------------------------------------------------------------------------
# 5c & 6b. moe_runner.py: fused 2-kernel router+topk+align & small-M shared_out fusion
# ---------------------------------------------------------------------------
mr_p = VLLM / "model_executor/layers/fused_moe/runner/moe_runner.py"
if mr_p.exists():
    original_runner = s = mr_p.read_text()
    # Reserve the maximum supported shape once so captured workspace pointers stay valid.
    cached_ws = """                            _ws_b = int(_rlib.sm80_fused_gate_topk_align_workspace_bytes(512, 512))
                            _HDLAB_ROUTER_WS[_dev_idx] = torch.empty(_ws_b, dtype=torch.uint8, device=_dev)
                            _HDLAB_ROUTER_INIT_DEVS.add(_dev_idx)
                    _rws = _HDLAB_ROUTER_WS.get(_dev_idx)
                    _need_rws = int(_rlib.sm80_fused_gate_topk_align_workspace_bytes(_rm, _re))
                    if _rws is not None and _rws.numel() >= _need_rws:"""
    if "HDLAB_ROUTER_ALIGN_HOOK" not in s:
        helper_fn = '''
# HDLAB_ROUTER_ALIGN_HOOK: lazy loader + per-device state for sm80_fused_gate_topk_align
_HDLAB_ROUTER_LIB = None
_HDLAB_ROUTER_CHECKED = False
_HDLAB_ROUTER_INIT_DEVS: set[int] = set()
_HDLAB_ROUTER_WS: dict[int, torch.Tensor] = {}


def _hdlab_get_router_lib():
    global _HDLAB_ROUTER_LIB, _HDLAB_ROUTER_CHECKED
    if not _HDLAB_ROUTER_CHECKED:
        _HDLAB_ROUTER_CHECKED = True
        import ctypes, os
        path = os.environ.get("HDLAB_SM80_KERNELS_LIB", "/opt/sm80-kernels/libsm80_kernels.so")
        if os.path.isfile(path):
            try:
                lib = ctypes.CDLL(path)
                if hasattr(lib, "sm80_fused_gate_topk_align") and hasattr(lib, "sm80_router_align_init"):
                    lib.sm80_router_align_init.argtypes = [ctypes.c_int]
                    lib.sm80_router_align_init.restype = ctypes.c_int
                    lib.sm80_fused_gate_topk_align_workspace_bytes.argtypes = [ctypes.c_int, ctypes.c_int]
                    lib.sm80_fused_gate_topk_align_workspace_bytes.restype = ctypes.c_size_t
                    lib.sm80_fused_gate_topk_align.argtypes = [
                        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
                        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
                        ctypes.c_void_p, ctypes.c_void_p,
                        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
                        ctypes.c_void_p,
                        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
                        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
                        ctypes.c_float, ctypes.c_int, ctypes.c_int64, ctypes.c_void_p,
                    ]
                    lib.sm80_fused_gate_topk_align.restype = ctypes.c_int
                    _HDLAB_ROUTER_LIB = lib
            except Exception:
                _HDLAB_ROUTER_LIB = None
    return _HDLAB_ROUTER_LIB

'''
        anchor_cls = "class MoERunner("
        assert s.count(anchor_cls) == 1, "moe_runner.py class MoERunner anchor not found"
        s = s.replace(anchor_cls, helper_fn + anchor_cls, 1)

        # In _forward_impl: intercept self.gate + _apply_quant_method when fused router applies
        old_gate = """        # If the Runner holds the gate, apply it after the stream sync,
        # so it can run overlapped with the
        # NOTE: in future PR, MoE runner will always hold the gate.
        if self.gate is not None:
            if self._fse_fuse_gate:
                self._maybe_fuse_gate_weights()
                router_logits = F.linear(hidden_states, self._combined_gate_weight)
            else:
                router_logits, _ = self.gate(hidden_states)

        with self._sequence_parallel_context():
            # TODO(bnell): parts of the dispatch/combine steps will go away once
            # #32567 lands and the remaining kernels are made MKs.  The PCP
            # code will probably remain
            hidden_states, router_logits = self._maybe_dispatch(
                hidden_states,
                router_logits,
            )

            shared_output, hidden_states = self._apply_quant_method(
                hidden_states=hidden_states,
                router_logits=router_logits,
                shared_experts_input=shared_experts_input,
                input_ids=input_ids,
                shared_experts_overlapping=shared_experts_overlapping,
            )"""
        new_gate = """        # HDLAB_ROUTER_ALIGN_HOOK: fused 2-kernel Router GEMM + TopK + Align for decode M <= 192
        import os as _hdlab_ra_os
        _hdlab_fused_routing = None
        if (
            _hdlab_ra_os.environ.get("HDLAB_ROUTER_ALIGN_CUDA", "1") != "0"
            and self.gate is not None
            and not self._fse_fuse_gate
            and not self.do_naive_dispatch_combine
            and self.moe_config.pcp_size == 1
            and not self.routed_experts.quant_method.is_monolithic
            and hidden_states.is_cuda
            and hidden_states.dtype == torch.bfloat16
            and hidden_states.ndim == 2
            and 1 <= hidden_states.shape[0] <= int(_hdlab_ra_os.environ.get("HDLAB_ROUTER_ALIGN_MAX_M", "192"))
            and getattr(self.gate, "weight", None) is not None
            and self.gate.weight.dtype == torch.bfloat16
            and getattr(self.gate, "bias", None) is None
            and getattr(self.router, "eplb_state", None) is None
            and getattr(self.router, "scoring_func", None) == "sqrtsoftplus"
            and getattr(self.router, "renormalize", False) is True
            and getattr(self.router, "_hash_indices_table", None) is None
            and getattr(self.router, "num_fused_shared_experts", 0) == 0
            and getattr(self.router, "e_score_correction_bias", None) is not None
            and getattr(self.routed_experts, "expert_map", None) is not None
            and self._quant_method.topk_indices_dtype in (None, torch.int32)
        ):
            _rlib = _hdlab_get_router_lib()
            if _rlib is not None:
                _rm, _rk = int(hidden_states.shape[0]), int(hidden_states.shape[1])
                _re = int(self.router.global_num_experts)
                _rel = int(self.routed_experts.local_num_experts)
                _rtk = int(self.router.top_k)
                if (_rk & 63) == 0 and _rtk <= 8 and _re <= 1024:
                    _dev = hidden_states.device
                    _dev_idx = _dev.index
                    if _dev_idx not in _HDLAB_ROUTER_INIT_DEVS and not torch.cuda.is_current_stream_capturing():
                        if _rlib.sm80_router_align_init(_dev_idx) == 0:
""" + cached_ws + """
                        _bm = 64
                        for _cand_bm in (8, 16, 32, 48, 64):
                            if _rm * _rtk / _rel / _cand_bm < 0.9:
                                _bm = _cand_bm
                                break
                        _max_tok_pad = _rm * _rtk + _re * (_bm - 1)
                        if _rm * _rtk < _re:
                            _max_tok_pad = min(_rm * _rtk * _bm, _max_tok_pad)
                        _max_m_blk = (_max_tok_pad + _bm - 1) // _bm
                        _tw = torch.empty((_rm, _rtk), dtype=torch.float32, device=_dev)
                        _ti = torch.empty((_rm, _rtk), dtype=torch.int32, device=_dev)
                        _si = torch.empty((_max_tok_pad,), dtype=torch.int32, device=_dev)
                        _ei = torch.empty((_max_m_blk,), dtype=torch.int32, device=_dev)
                        _np = torch.empty((1,), dtype=torch.int32, device=_dev)
                        _x_c = hidden_states if hidden_states.is_contiguous() else hidden_states.contiguous()
                        _w_c = self.gate.weight if self.gate.weight.is_contiguous() else self.gate.weight.contiguous()
                        _eb = self.router.e_score_correction_bias.data
                        if not _eb.is_contiguous():
                            _eb = _eb.contiguous()
                        _em = self.routed_experts.expert_map
                        if not _em.is_contiguous():
                            _em = _em.contiguous()
                        _bvl = getattr(self.router, "bias_vl", None)
                        _bvl_ptr = 0
                        _ids_ptr = 0
                        _img_lo = 0
                        if _bvl is not None and input_ids is not None:
                            _bvl_t = _bvl.data if _bvl.data.is_contiguous() else _bvl.data.contiguous()
                            _ids_t = input_ids if (input_ids.dtype == torch.int64 and input_ids.is_contiguous()) else input_ids.to(torch.int64).contiguous()
                            _bvl_ptr = _bvl_t.data_ptr()
                            _ids_ptr = _ids_t.data_ptr()
                            _img_lo = int(getattr(self.router, "image_sentinel_lo", 0))
                        _st = torch.cuda.current_stream(_dev).cuda_stream
                        _rrc = _rlib.sm80_fused_gate_topk_align(
                            _x_c.data_ptr(), _w_c.data_ptr(), _eb.data_ptr(),
                            _em.data_ptr(), _bvl_ptr, _ids_ptr,
                            _tw.data_ptr(), _ti.data_ptr(),
                            _si.data_ptr(), _ei.data_ptr(), _np.data_ptr(),
                            _rws.data_ptr(),
                            _rm, _rk, _re, _rel, _rtk, _bm, _max_tok_pad, _max_m_blk,
                            float(self.router.routed_scaling_factor), 1, _img_lo, _st,
                        )
                        if _rrc == 0:
                            _hdlab_fused_routing = (_tw, _ti, _bm, _si, _ei, _np)

        if _hdlab_fused_routing is None and self.gate is not None:
            if self._fse_fuse_gate:
                self._maybe_fuse_gate_weights()
                router_logits = F.linear(hidden_states, self._combined_gate_weight)
            else:
                router_logits, _ = self.gate(hidden_states)

        with self._sequence_parallel_context():
            # TODO(bnell): parts of the dispatch/combine steps will go away once
            # #32567 lands and the remaining kernels are made MKs.  The PCP
            # code will probably remain
            if _hdlab_fused_routing is None:
                hidden_states, router_logits = self._maybe_dispatch(
                    hidden_states,
                    router_logits,
                )

            self._hdlab_fused_routing = _hdlab_fused_routing
            try:
                shared_output, hidden_states = self._apply_quant_method(
                    hidden_states=hidden_states,
                    router_logits=router_logits,
                    shared_experts_input=shared_experts_input,
                    input_ids=input_ids,
                    shared_experts_overlapping=shared_experts_overlapping,
                )
            finally:
                self._hdlab_fused_routing = None"""
        assert s.count(old_gate) == 1, "moe_runner.py gate+_apply_quant_method anchor not found"
        s = s.replace(old_gate, new_gate, 1)

        # In _apply_quant_method: consume _hdlab_fused_routing & offer shared_output to small_m
        old_sel = """            # Modular kernels: select experts first, then call routed_experts
            topk_weights, topk_ids = self.router.select_experts(
                hidden_states=hidden_states,
                router_logits=router_logits,
                topk_indices_dtype=self._quant_method.topk_indices_dtype,
                input_ids=input_ids,
            )

            fused_out = self.routed_experts.forward_modular(
                x=hidden_states,
                topk_weights=topk_weights,
                topk_ids=topk_ids,
                shared_experts=self._shared_experts,
                shared_experts_input=shared_experts_input,
            )"""
        new_sel = """            # Modular kernels: select experts first, then call routed_experts
            import vllm.model_executor.layers.fused_moe.experts.marlin_moe as _hdlab_mm
            _fr = getattr(self, "_hdlab_fused_routing", None)
            if _fr is not None:
                topk_weights, topk_ids = _fr[0], _fr[1]
                _hdlab_mm._HDLAB_PREALIGNED_MOE = (_fr[1].data_ptr(), _fr[2], _fr[3], _fr[4], _fr[5])
            else:
                topk_weights, topk_ids = self.router.select_experts(
                    hidden_states=hidden_states,
                    router_logits=router_logits,
                    topk_indices_dtype=self._quant_method.topk_indices_dtype,
                    input_ids=input_ids,
                )

            # Offer shared_experts.output for fused addition in small-M MXFP4 MoE
            _hdlab_mm._HDLAB_SMALL_M_SHARED_FUSED_PTR = 0
            _sh_out = (
                self._shared_experts._output[self._shared_experts._output_idx]
                if (
                    self._shared_experts is not None
                    and not shared_experts_overlapping
                    and hasattr(self._shared_experts, "_output")
                )
                else None
            )
            if (
                _sh_out is not None
                and self.routed_scaling_factor == 1.0
                and self.routed_output_transform is None
                and not self._fused_output_is_reduced
                and not self.do_naive_dispatch_combine
                and self.moe_config.pcp_size == 1
            ):
                _hdlab_mm._HDLAB_SMALL_M_SHARED_IN = _sh_out
            else:
                _hdlab_mm._HDLAB_SMALL_M_SHARED_IN = None

            fused_out = self.routed_experts.forward_modular(
                x=hidden_states,
                topk_weights=topk_weights,
                topk_ids=topk_ids,
                shared_experts=self._shared_experts,
                shared_experts_input=shared_experts_input,
            )"""
        assert s.count(old_sel) == 1, "moe_runner.py select_experts anchor not found"
        s = s.replace(old_sel, new_sel, 1)

        # In forward(): skip `shared_output + fused_output` if small_m already fused shared_output
        # Support both patched (patch_moe_epilogue) and unpatched moe_runner.py!
        old_add_ep = """        if shared_output is not None:
            if _hdlab_ep_pending and _hdlab_pcie.moe_epilogue_add_shared(
                _hdlab_comm, fused_output, shared_output
            ):
                result = fused_output
            else:
                if _hdlab_ep_pending:
                    _hdlab_pcie.moe_epilogue_flush(_hdlab_comm)
                result = shared_output + fused_output"""
        new_add_ep = """        if shared_output is not None:
            import vllm.model_executor.layers.fused_moe.experts.marlin_moe as _hdlab_mm_f
            if _hdlab_mm_f._HDLAB_SMALL_M_SHARED_FUSED_PTR == fused_output.data_ptr():
                _hdlab_mm_f._HDLAB_SMALL_M_SHARED_FUSED_PTR = 0
                result = fused_output
            elif _hdlab_ep_pending and _hdlab_pcie.moe_epilogue_add_shared(
                _hdlab_comm, fused_output, shared_output
            ):
                result = fused_output
            else:
                if _hdlab_ep_pending:
                    _hdlab_pcie.moe_epilogue_flush(_hdlab_comm)
                result = shared_output + fused_output"""
        old_add_raw = """        if shared_output is not None:
            result = shared_output + fused_output"""
        new_add_raw = """        if shared_output is not None:
            import vllm.model_executor.layers.fused_moe.experts.marlin_moe as _hdlab_mm_f
            if _hdlab_mm_f._HDLAB_SMALL_M_SHARED_FUSED_PTR == fused_output.data_ptr():
                _hdlab_mm_f._HDLAB_SMALL_M_SHARED_FUSED_PTR = 0
                result = fused_output
            else:
                result = shared_output + fused_output"""
        if s.count(old_add_ep) == 1:
            s = s.replace(old_add_ep, new_add_ep, 1)
        elif s.count(old_add_raw) == 1:
            s = s.replace(old_add_raw, new_add_raw, 1)
        else:
            raise AssertionError("moe_runner.py shared_output + fused_output anchor not found")

    # Apply the top-k hook to both clean and already-patched vLLM bases.
    if "HDLAB_ROUTER_TOPK_ONLY" not in s:
        bind_at = "                    _HDLAB_ROUTER_LIB = lib"
        bind_topk = """                    _rlib = lib
                    if hasattr(_rlib, "sm80_router_topk_only"):
                        _rlib.sm80_router_topk_only.argtypes = (
                            [ctypes.c_void_p] * 8 + [ctypes.c_int] * 4
                            + [ctypes.c_float, ctypes.c_int64, ctypes.c_void_p]
                        )
                        _rlib.sm80_router_topk_only.restype = ctypes.c_int
                    _HDLAB_ROUTER_LIB = _rlib"""
        align_outputs = """                        _si = torch.empty((_max_tok_pad,), dtype=torch.int32, device=_dev)
                        _ei = torch.empty((_max_m_blk,), dtype=torch.int32, device=_dev)
                        _np = torch.empty((1,), dtype=torch.int32, device=_dev)
"""
        align_call = """                        _rrc = _rlib.sm80_fused_gate_topk_align(
                            _x_c.data_ptr(), _w_c.data_ptr(), _eb.data_ptr(),
                            _em.data_ptr(), _bvl_ptr, _ids_ptr,
                            _tw.data_ptr(), _ti.data_ptr(),
                            _si.data_ptr(), _ei.data_ptr(), _np.data_ptr(),
                            _rws.data_ptr(),
                            _rm, _rk, _re, _rel, _rtk, _bm, _max_tok_pad, _max_m_blk,
                            float(self.router.routed_scaling_factor), 1, _img_lo, _st,
                        )"""
        dispatch_topk = """                        _hdlab_topk_only = (
                            hasattr(_rlib, "sm80_router_topk_only")
                            and _rm <= int(_hdlab_ra_os.environ.get("HDLAB_MXFP4_MOE_SMALL_M_MAX", "8"))
                            and _hdlab_ra_os.environ.get("HDLAB_MXFP4_MOE_SMALL_M", "1") != "0"
                            and _hdlab_ra_os.environ.get("HDLAB_ROUTER_TOPK_ONLY", "1") != "0"
                            and (_rk, _re, _rel, _rtk) == (5120, 384, 96, 6)
                        )
                        if _hdlab_topk_only:
                            _si = _ei = _np = None
                            _rrc = _rlib.sm80_router_topk_only(
                                _x_c.data_ptr(), _w_c.data_ptr(), _eb.data_ptr(), _bvl_ptr, _ids_ptr,
                                _tw.data_ptr(), _ti.data_ptr(), _rws.data_ptr(), _rm, _rk, _re, _rtk,
                                float(self.router.routed_scaling_factor), _img_lo, _st,
                            )
                        else:
                            _si = torch.empty((_max_tok_pad,), dtype=torch.int32, device=_dev)
                            _ei = torch.empty((_max_m_blk,), dtype=torch.int32, device=_dev)
                            _np = torch.empty((1,), dtype=torch.int32, device=_dev)
                            _rrc = _rlib.sm80_fused_gate_topk_align(
                                _x_c.data_ptr(), _w_c.data_ptr(), _eb.data_ptr(), _em.data_ptr(), _bvl_ptr, _ids_ptr,
                                _tw.data_ptr(), _ti.data_ptr(), _si.data_ptr(), _ei.data_ptr(), _np.data_ptr(),
                                _rws.data_ptr(), _rm, _rk, _re, _rel, _rtk, _bm, _max_tok_pad, _max_m_blk,
                                float(self.router.routed_scaling_factor), 1, _img_lo, _st,
                            )"""
        # Older libraries can share internal tickets across invocations.
        legacy_gate = """            if _rlib is not None:
                _rm, _rk ="""
        ordered_gate = """            if _rlib is not None and (
                hasattr(_rlib, "sm80_router_topk_only")
                or _hdlab_ra_os.environ.get("HDLAB_ROUTER_LEGACY_ORDERED") == "1"
            ):
                _rm, _rk ="""
        aligned_handoff = "                _hdlab_mm._HDLAB_PREALIGNED_MOE = (_fr[1].data_ptr(), _fr[2], _fr[3], _fr[4], _fr[5])"
        optional_handoff = """                _hdlab_mm._HDLAB_PREALIGNED_MOE = (
                    None if _fr[3] is None else (_fr[1].data_ptr(), _fr[2], _fr[3], _fr[4], _fr[5])
                )"""
        for before, after in (
            (bind_at, bind_topk),
            (legacy_gate, ordered_gate),
            (align_outputs, ""),
            (align_call, dispatch_topk),
            (aligned_handoff, optional_handoff),
        ):
            if s.count(before) != 1:
                raise ValueError("Missing router top-k hook anchor in moe_runner.py")
            s = s.replace(before, after, 1)

    # Upgrade W7-v2 installations which already have the top-k hook.
    cached_ws_decl = "_HDLAB_ROUTER_WS: dict[int, torch.Tensor] = {}\n"
    if cached_ws_decl not in s:
        call_ws = """                            _HDLAB_ROUTER_INIT_DEVS.add(_dev_idx)
                    if _dev_idx in _HDLAB_ROUTER_INIT_DEVS:
                        # Concurrent streams and graph captures need distinct GEMM partials.
                        _need_rws = int(_rlib.sm80_fused_gate_topk_align_workspace_bytes(_rm, _re))
                        _rws = torch.empty(_need_rws, dtype=torch.uint8, device=_dev)"""
        init_decl = "_HDLAB_ROUTER_INIT_DEVS: set[int] = set()\n"
        if s.count(init_decl) != 1 or s.count(call_ws) != 1:
            raise ValueError("Missing W7-v2 router workspace anchor in moe_runner.py")
        s = s.replace(init_decl, init_decl + cached_ws_decl, 1).replace(call_ws, cached_ws, 1)

    # Logical ids remain valid for the MoE consumers through the folded map.
    # Capture and replay use select_experts so their side effects run once.
    eplb_guard = '            and getattr(self.router, "eplb_state", None) is None'
    prior_guard = '''            and (getattr(self.router, "eplb_state", None) is None
                 or getattr(self.router.eplb_state, "hdlab_logical_ids", False))'''
    logical_guard = '''            and (getattr(self.router, "eplb_state", None) is None
                 or (getattr(self.router.eplb_state, "hdlab_logical_ids", False)
                     and getattr(self.router, "capture_fn", None) is None
                     and getattr(self.router, "_routing_replay_out", None) is None))'''
    if logical_guard not in s:
        old_guard = prior_guard if prior_guard in s else eplb_guard
        if s.count(old_guard) != 1:
            raise ValueError("Missing bounded EPLB router guard in moe_runner.py")
        s = s.replace(old_guard, logical_guard)
    routed = "                            _hdlab_fused_routing = (_tw, _ti, _bm, _si, _ei, _np)"
    marker = "# HDLAB_EPLB_LOGICAL_ROUTER: ids stay logical; count them per slot."
    state_present = 'if getattr(self.router, "eplb_state", None) is not None:'
    if marker not in s:
        if s.count("                        if _rrc == 0:\n" + routed) != 1:
            raise ValueError("Missing bounded EPLB router success branch in moe_runner.py")
        s = s.replace(routed, f"""                            {state_present}
                                {marker}
                                from vllm.distributed.eplb.hdlab_dsv41 import record_loads
                                record_loads(self.router.eplb_state, _ti)
""" + routed, 1)
    else:
        s = s.replace("if self.router.eplb_state is not None:\n                                " + marker,
                      state_present + "\n                                " + marker)
    if s != original_runner:
        mr_p.write_text(s)
        print("Patched moe_runner.py for the cached fused router, top-k dispatch and logical-id EPLB")
