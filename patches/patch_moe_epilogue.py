# SPDX-License-Identifier: Apache-2.0
"""Clean-room MoE -> q8_moe_sum_pack epilogue hook (HDLAB_MOE_Q8_EPILOGUE_FUSE=1).

Wires the existing pcie_ar.py `moe_epilogue_stash` / `moe_epilogue_add_shared` /
`moe_epilogue_flush` APIs into:
  1. vllm/model_executor/layers/fused_moe/experts/marlin_moe.py (both stock Marlin
     and HDLAB SM80 MXFP4 MoE paths): defers `ops.moe_sum(moe_output, output, ...)`
     when HDLAB_MOE_Q8_EPILOGUE_FUSE=1 and the PCIe CE communicator accepts the shape.
  2. vllm/model_executor/layers/fused_moe/runner/moe_runner.py: passes `shared_output`
     to `moe_epilogue_add_shared()` (eliminating the standalone `shared_output +
     fused_output` elementwise kernel) and flushes cleanly if any intermediate transform
     (pre-truncation, routed_scaling_factor != 1.0, routed_output_transform, or early
     reduce) needs the materialized dense sum.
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
# 1. marlin_moe.py: stash moe_sum when HDLAB_MOE_Q8_EPILOGUE_FUSE=1
# ---------------------------------------------------------------------------
mm_p = VLLM / "model_executor/layers/fused_moe/experts/marlin_moe.py"
s_mm = mm_p.read_text()
if "HDLAB_MOE_Q8_EPILOGUE_HOOK" not in s_mm:
    helper = '''
def _hdlab_try_stash_moe_sum(moe_output, output, topk_ids, expert_map, moe_sum):
    """HDLAB_MOE_Q8_EPILOGUE_HOOK: defer moe_sum into q8_moe_sum_pack when enabled."""
    import os as _os
    if moe_sum is not None and getattr(moe_sum, "__qualname__", "") != "MarlinExperts.moe_sum":
        return False
    if _os.environ.get("HDLAB_MOE_Q8_EPILOGUE_FUSE", "0") != "1":
        return False
    from vllm.distributed import get_tp_group
    comm = getattr(get_tp_group(), "device_communicator", None)
    pcie = getattr(comm, "pcie_ce_ar_comm", None)
    if pcie is None or (
        getattr(comm, "_hdlab_defer_ar_active", False)
        and not getattr(comm, "_hdlab_defer_ar_allow_moe_epilogue", False)
    ):
        return False
    def _materialize():
        if moe_sum is None:
            if expert_map is not None:
                ops.moe_sum(moe_output, output, topk_ids, expert_map)
            else:
                torch.sum(moe_output, dim=1, out=output)
        else:
            moe_sum(moe_output, output, topk_ids, expert_map)
    return bool(
        pcie.moe_epilogue_stash(
            comm,
            moe_output,
            output,
            topk_ids if expert_map is not None else None,
            expert_map,
            materialize=_materialize,
        )
    )
'''
    anchor_top = "def fused_marlin_moe("
    _require(s_mm.count(anchor_top) == 1, "marlin_moe.py fused_marlin_moe anchor not found")
    s_mm = s_mm.replace(anchor_top, helper + "\n\n" + anchor_top, 1)

    # 1a. Stock Marlin return path
    old_stock = """    if moe_sum is None:
        if expert_map is not None:
            ops.moe_sum(moe_output, output, topk_ids, expert_map)
            return output
        return torch.sum(moe_output.view(-1, topk, K), dim=1, out=output)
    else:
        return moe_sum(moe_output, output, topk_ids, expert_map)"""
    new_stock = """    if _hdlab_try_stash_moe_sum(moe_output, output, topk_ids, expert_map, moe_sum):
        return output
    if moe_sum is None:
        if expert_map is not None:
            ops.moe_sum(moe_output, output, topk_ids, expert_map)
            return output
        return torch.sum(moe_output.view(-1, topk, K), dim=1, out=output)
    else:
        return moe_sum(moe_output, output, topk_ids, expert_map)"""
    _require(s_mm.count(old_stock) == 1, "marlin_moe.py stock moe_sum anchor not found")
    s_mm = s_mm.replace(old_stock, new_stock, 1)

    # 1b. HDLAB SM80 MXFP4 MoE path (if present)
    old_hdlab = """                        if moe_sum is None:
                            if expert_map is not None:
                                ops.moe_sum(_moe_out, output, topk_ids, expert_map)
                                return output
                            return torch.sum(_moe_out, dim=1, out=output)
                        return moe_sum(_moe_out, output, topk_ids, expert_map)"""
    new_hdlab = """                        if _hdlab_try_stash_moe_sum(_moe_out, output, topk_ids, expert_map, moe_sum):
                            return output
                        if moe_sum is None:
                            if expert_map is not None:
                                ops.moe_sum(_moe_out, output, topk_ids, expert_map)
                                return output
                            return torch.sum(_moe_out, dim=1, out=output)
                        return moe_sum(_moe_out, output, topk_ids, expert_map)"""
    if s_mm.count(old_hdlab) == 1:
        s_mm = s_mm.replace(old_hdlab, new_hdlab, 1)

    _stage(mm_p, s_mm)
    print("Patched marlin_moe.py with HDLAB_MOE_Q8_EPILOGUE_HOOK")
else:
    print("marlin_moe.py already has HDLAB_MOE_Q8_EPILOGUE_HOOK")

# ---------------------------------------------------------------------------
# 2. moe_runner.py: attach shared_output or flush before any in-place mutation
# ---------------------------------------------------------------------------
mr_p = VLLM / "model_executor/layers/fused_moe/runner/moe_runner.py"
s_mr = mr_p.read_text()
if "HDLAB_MOE_Q8_EPILOGUE_HOOK" not in s_mr:
    old_comb = """        if og_hidden_dim_pre_xform is not None:
            fused_output = fused_output[..., :og_hidden_dim_pre_xform]

        fused_output_is_reduced = self._fused_output_is_reduced

        # Latent routed output has to be reduced before output transform,
        # because the transform may include non-linear normalization.
        fused_output, fused_output_is_reduced = (
            self._maybe_reduce_routed_output_before_transform(
                fused_output,
                fused_output_is_reduced,
            )
        )

        # If routed output is already reduced, reduce shared to match.
        # See note above re: the two all-reduce points.
        shared_output = self._maybe_reduce_shared_expert_output(
            shared_output, fused_output_is_reduced
        )

        shared_output, fused_output = self._maybe_apply_routed_scale_to_output(
            shared_output, fused_output
        )

        # Apply output transform (e.g. latent -> full dim)
        fused_output = self.apply_routed_output_transform(fused_output)

        if shared_output is not None:
            result = shared_output + fused_output
        else:
            result = fused_output"""
    old_comb_sm80 = old_comb.replace(
        """        if shared_output is not None:
            result = shared_output + fused_output""",
        """        if shared_output is not None:
            import vllm.model_executor.layers.fused_moe.experts.marlin_moe as _hdlab_mm_f
            if _hdlab_mm_f._HDLAB_SMALL_M_SHARED_FUSED_PTR == fused_output.data_ptr():
                _hdlab_mm_f._HDLAB_SMALL_M_SHARED_FUSED_PTR = 0
                result = fused_output
            else:
                result = shared_output + fused_output""",
    )
    new_comb = """        # HDLAB_MOE_Q8_EPILOGUE_HOOK: flush deferred moe_sum if any op modifies fused_output
        from vllm.distributed import get_tp_group as _hdlab_get_tp
        _hdlab_comm = getattr(_hdlab_get_tp(), "device_communicator", None)
        _hdlab_pcie = getattr(_hdlab_comm, "pcie_ce_ar_comm", None)
        _hdlab_ep_pending = (
            _hdlab_pcie is not None
            and getattr(_hdlab_comm, "_hdlab_moe_epilogue", None) is not None
        )
        fused_output_is_reduced = self._fused_output_is_reduced
        if _hdlab_ep_pending and (
            og_hidden_dim_pre_xform is not None
            or fused_output_is_reduced
            or self.routed_scaling_factor != 1.0
            or self.routed_output_transform is not None
            or self.moe_config.skip_final_all_reduce
            or self.moe_config.is_sequence_parallel
            or self.moe_config.dp_size > 1
        ):
            _hdlab_pcie.moe_epilogue_flush(_hdlab_comm)
            _hdlab_ep_pending = False

        if og_hidden_dim_pre_xform is not None:
            fused_output = fused_output[..., :og_hidden_dim_pre_xform]

        # Latent routed output has to be reduced before output transform,
        # because the transform may include non-linear normalization.
        fused_output, fused_output_is_reduced = (
            self._maybe_reduce_routed_output_before_transform(
                fused_output,
                fused_output_is_reduced,
            )
        )

        # If routed output is already reduced, reduce shared to match.
        # See note above re: the two all-reduce points.
        shared_output = self._maybe_reduce_shared_expert_output(
            shared_output, fused_output_is_reduced
        )

        shared_output, fused_output = self._maybe_apply_routed_scale_to_output(
            shared_output, fused_output
        )

        # Apply output transform (e.g. latent -> full dim)
        fused_output = self.apply_routed_output_transform(fused_output)

        if shared_output is not None:
            if _hdlab_ep_pending and _hdlab_pcie.moe_epilogue_add_shared(
                _hdlab_comm, fused_output, shared_output
            ):
                result = fused_output
            else:
                if _hdlab_ep_pending:
                    _hdlab_pcie.moe_epilogue_flush(_hdlab_comm)
                result = shared_output + fused_output
        else:
            result = fused_output"""
    new_comb_sm80 = new_comb.replace(
        """        if shared_output is not None:
            if _hdlab_ep_pending and _hdlab_pcie.moe_epilogue_add_shared(""",
        """        if shared_output is not None:
            import vllm.model_executor.layers.fused_moe.experts.marlin_moe as _hdlab_mm_f
            if _hdlab_mm_f._HDLAB_SMALL_M_SHARED_FUSED_PTR == fused_output.data_ptr():
                _hdlab_mm_f._HDLAB_SMALL_M_SHARED_FUSED_PTR = 0
                result = fused_output
            elif _hdlab_ep_pending and _hdlab_pcie.moe_epilogue_add_shared(""",
    )
    if s_mr.count(old_comb_sm80) == 1:
        s_mr = s_mr.replace(old_comb_sm80, new_comb_sm80, 1)
    elif s_mr.count(old_comb) == 1:
        s_mr = s_mr.replace(old_comb, new_comb, 1)
    else:
        raise RuntimeError("moe_runner.py combine anchor not found")
    _stage(mr_p, s_mr)
    print("Patched moe_runner.py with HDLAB_MOE_Q8_EPILOGUE_HOOK")
else:
    print("moe_runner.py already has HDLAB_MOE_Q8_EPILOGUE_HOOK")

_commit()
