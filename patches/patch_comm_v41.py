# SPDX-License-Identifier: Apache-2.0
"""Idempotently wire Apache-2.0 /opt/pcie-ar (pcie_ar.py + libpcie_ar.so) into
vllm/distributed/device_communicators/cuda_communicator.py.

Fused MoE epilogue (HDLAB_MOE_Q8_EPILOGUE_FUSE=1, default off): the hook installed here only
resolves a deferred moe_sum; it stays inert until the MoE code defers one. At the point where
that code would run moe_sum on `moe_out` [M, topk, 5120] into `output` [M, 5120]:

    comm = getattr(get_tp_group(), "device_communicator", None)
    pcie = getattr(comm, "pcie_ce_ar_comm", None)
    if pcie is not None and pcie.moe_epilogue_stash(
            comm, moe_out, output, topk_ids, expert_map, materialize=run_moe_sum):
        return output  # still uninitialized: the next comm.all_reduce(output) sums + packs it

`run_moe_sum()` must perform the regular moe_sum into `output` (pass topk_ids/expert_map as
None when every top-k slot is summed). `output` must reach `comm.all_reduce` untouched: no
copy and no in-place update in between. A `+ shared_out` on the way goes through
`pcie.moe_epilogue_add_shared(comm, output, shared_out)` (True = skip the add); anything else
that needs the dense sum first calls `pcie.moe_epilogue_flush(comm)`.

Opt-in 2-hop butterfly (HDLAB_PCIE_AR_BUTTERFLY_MAX_ROWS > 0, default 0): BF16 [M, 5120] with
M <= that gate is reduced by `pcie_ce.all_reduce_butterfly` after the defer and gather-only
hooks and CE window, only when FlashInfer selected TRUE_RING for this shape."""
from pathlib import Path

p = Path(
    "/usr/local/lib/python3.12/dist-packages/"
    "vllm/distributed/device_communicators/cuda_communicator.py"
)
src = p.read_text()

# A deferred moe_sum is resolved before ANY AllReduce backend can read its placeholder:
# either the fused q8 epilogue runs, or the sum is materialized and dispatch continues.
moe_anchor = "    def all_reduce(self, input_):\n"
moe_hook = moe_anchor + """        if getattr(self, "_hdlab_moe_epilogue", None) is not None:
            _hdlab_moe_out = self.pcie_ce_ar_comm.moe_epilogue_dispatch(self, input_)
            if _hdlab_moe_out is not None:
                return _hdlab_moe_out
"""

# Upgrade either the incumbent CE hook or the Wave 1 pre-CE butterfly hook.
ce_anchor = """            if pcie_ce.supports(input_):
                return pcie_ce.all_reduce(input_)
"""
old_bfly_dispatch = """            if pcie_ce.supports_butterfly(input_):
                return pcie_ce.all_reduce_butterfly(input_)
"""

ring_anchor = """        fi_pcie_ipc_ar_comm = self.fi_pcie_ipc_ar_comm
        if fi_pcie_ipc_ar_comm is not None and fi_pcie_ipc_ar_comm.should_use(input_):
            return fi_pcie_ipc_ar_comm.all_reduce(input_)
"""
ring_dispatch = ring_anchor.replace("            return fi_pcie_ipc_ar_comm.all_reduce(input_)", """            supports_butterfly = getattr(pcie_ce, "supports_butterfly", None)
            if supports_butterfly is not None and supports_butterfly(input_):
                select = getattr(fi_pcie_ipc_ar_comm.workspace, "tuned_launch_config", None)
                config = select(input_) if select is not None else None
                if getattr(getattr(config, "variant", None), "name", None) == "TRUE_RING":
                    return pcie_ce.all_reduce_butterfly(input_)
            return fi_pcie_ipc_ar_comm.all_reduce(input_)""")

if "pcie_ce_ar_comm" in src:
    changed = False
    if "_hdlab_defer_ar_active" not in src:
        old_disp = """        pcie_ce = self.pcie_ce_ar_comm
        if pcie_ce is not None:
            if pcie_ce.supports(input_):"""
        new_disp = """        pcie_ce = self.pcie_ce_ar_comm
        if pcie_ce is not None:
            if getattr(self, "_hdlab_defer_ar_active", False) and pcie_ce.supports(input_):
                self._hdlab_defer_ar_count = getattr(self, "_hdlab_defer_ar_count", 0) + 1
                return input_
            if getattr(self, "_hdlab_gather_only_ar", False) and pcie_ce.supports_q8_fused(input_):
                self._hdlab_gather_only_ar = False
                self._hdlab_gather_only_fired = True
                return pcie_ce.all_reduce_gather_only(input_)
            if getattr(self, "_hdlab_gather_only_fired", False):
                raise RuntimeError("Unexpected second AllReduce before fused q8_unpack consumed pending gather buffer")
            if pcie_ce.supports(input_):"""
        assert src.count(old_disp) == 1, "existing pcie_ce dispatch anchor not found"
        src = src.replace(old_disp, new_disp, 1)
        changed = True
    elif "_hdlab_gather_only_ar" not in src:
        old_disp = """            if getattr(self, "_hdlab_defer_ar_active", False) and pcie_ce.supports(input_):
                self._hdlab_defer_ar_count = getattr(self, "_hdlab_defer_ar_count", 0) + 1
                return input_"""
        new_disp = old_disp + """
            if getattr(self, "_hdlab_gather_only_ar", False) and pcie_ce.supports_q8_fused(input_):
                self._hdlab_gather_only_ar = False
                self._hdlab_gather_only_fired = True
                return pcie_ce.all_reduce_gather_only(input_)
            if getattr(self, "_hdlab_gather_only_fired", False):
                raise RuntimeError("Unexpected second AllReduce before fused q8_unpack consumed pending gather buffer")"""
        assert src.count(old_disp) == 1, "existing _hdlab_defer_ar_active anchor not found"
        src = src.replace(old_disp, new_disp, 1)
        changed = True
    if "_hdlab_moe_epilogue" not in src:
        assert src.count(moe_anchor) == 1, "all_reduce anchor not found"
        src = src.replace(moe_anchor, moe_hook, 1)
        changed = True
    if old_bfly_dispatch in src:
        src = src.replace(old_bfly_dispatch, "", 1)
        changed = True
    if ring_dispatch not in src:
        assert src.count(ring_anchor) == 1, "FlashInfer dispatch anchor not found"
        src = src.replace(ring_anchor, ring_dispatch, 1)
        changed = True
    if changed:
        p.write_text(src)
        print("Patched existing cuda_communicator.py with HDLAB defer/gather-only/MoE-epilogue/"
              "butterfly AR hooks!")
    else:
        print("cuda_communicator.py already patched")
    raise SystemExit(0)

a1 = "        self.fi_pcie_ipc_ar_comm: FlashInferPcieIpcAllReduce | None = None\n"
assert src.count(a1) == 1, "anchor 1 not found"
src = src.replace(
    a1,
    a1 + "        self.pcie_ce_ar_comm = None\n",
    1,
)

a2 = """        if (
            self.use_flashinfer_pcie_ipc_allreduce
            and self.world_size > 1
            and self.device_group is not None
        ):
            self.fi_pcie_ipc_ar_comm = FlashInferPcieIpcAllReduce(
                group=self.device_group,
                tune_group=self.cpu_group,
                device=self.device,
            )
"""
assert src.count(a2) == 1, "anchor 2 not found"
init_block = '''
        import os as _pcie_os
        import sys as _pcie_sys

        _pcie_impl = _pcie_os.environ.get("VLLM_PCIE_AR_CE", "").strip()
        if (
            _pcie_impl in ("ce", "ce-int8", "ce-fp8", "ce-int8-hier", "v2-push", "v2-push-warp", "v2-push-pairs")
            and self.world_size == 4
            and self.cpu_group is not None
            and current_platform.is_cuda()
        ):
            _pcie_dir = _pcie_os.environ.get("VLLM_PCIE_AR_DIR", "/opt/pcie-ar")
            if _pcie_dir not in _pcie_sys.path:
                _pcie_sys.path.insert(0, _pcie_dir)
            try:
                import pcie_ar as _pcie_ar

                _min_rows, _max_rows = _pcie_ar.ce_row_bounds()
                _min_bytes = _min_rows * _pcie_ar.HIDDEN * 2
                _max_bytes = _max_rows * _pcie_ar.HIDDEN * 2
                _parallel = _pcie_impl.startswith("v2-")
                self.pcie_ce_ar_comm = _pcie_ar.Collective(
                    group=self.cpu_group,
                    device=self.device,
                    impl=_pcie_impl,
                    min_bytes=_min_bytes,
                    max_bytes=_max_bytes,
                    parallel=_parallel,
                )
                logger.info_once(
                    "PCIe CE AllReduce enabled: impl=%s rows=%d..%d",
                    _pcie_impl,
                    _min_rows,
                    _max_rows,
                    scope="local",
                )
            except Exception as _pcie_exc:
                logger.warning_once(
                    "PCIe CE AllReduce disabled (init failed: %s)",
                    _pcie_exc,
                    scope="local",
                )
                self.pcie_ce_ar_comm = None
'''
src = src.replace(a2, a2 + init_block, 1)

assert src.count(ring_anchor) == 1, "FlashInfer dispatch anchor not found"
ar_dispatch = """        pcie_ce = self.pcie_ce_ar_comm
        if pcie_ce is not None:
            if getattr(self, "_hdlab_defer_ar_active", False) and pcie_ce.supports(input_):
                self._hdlab_defer_ar_count = getattr(self, "_hdlab_defer_ar_count", 0) + 1
                return input_
            if getattr(self, "_hdlab_gather_only_ar", False) and pcie_ce.supports_q8_fused(input_):
                self._hdlab_gather_only_ar = False
                self._hdlab_gather_only_fired = True
                return pcie_ce.all_reduce_gather_only(input_)
            if getattr(self, "_hdlab_gather_only_fired", False):
                raise RuntimeError("Unexpected second AllReduce before fused q8_unpack consumed pending gather buffer")
""" + ce_anchor + """            if pcie_ce.supports_small_f32(input_):
                return pcie_ce.all_reduce_small_f32(input_)
"""
src = src.replace(ring_anchor, ar_dispatch + ring_dispatch, 1)

assert src.count(moe_anchor) == 1, "all_reduce anchor not found"
src = src.replace(moe_anchor, moe_hook, 1)

a4 = """        if dim < 0:
            dim += input_.dim()
        if dim == 0 and should_nccl_symm_mem_ag_rs():
"""
assert src.count(a4) == 1, "anchor 4 not found"
ag_dispatch = """        if dim < 0:
            dim += input_.dim()
        pcie_ce = self.pcie_ce_ar_comm
        if pcie_ce is not None and pcie_ce.supports_small_ag(input_, dim):
            return pcie_ce.all_gather_small(input_, dim)
        if dim == 0 and should_nccl_symm_mem_ag_rs():
"""
src = src.replace(a4, ag_dispatch, 1)

a5 = """        if self.fi_pcie_ipc_ar_comm is not None:
            self.fi_pcie_ipc_ar_comm.destroy()
            self.fi_pcie_ipc_ar_comm = None
"""
assert src.count(a5) == 1, "anchor 5 not found"
destroy_block = """        if self.pcie_ce_ar_comm is not None:
            self.pcie_ce_ar_comm.close()
            self.pcie_ce_ar_comm = None
"""
src = src.replace(a5, a5 + destroy_block, 1)

p.write_text(src)
print("Patched cuda_communicator.py cleanly!")
