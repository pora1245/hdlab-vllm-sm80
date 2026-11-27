"""Idempotently wire Apache-2.0 /opt/pcie-ar (pcie_ar.py + libpcie_ar.so) into
vllm/distributed/device_communicators/cuda_communicator.py."""
from pathlib import Path

p = Path(
    "/usr/local/lib/python3.12/dist-packages/"
    "vllm/distributed/device_communicators/cuda_communicator.py"
)
src = p.read_text()

if "pcie_ce_ar_comm" in src:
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

a3 = """        fi_pcie_ipc_ar_comm = self.fi_pcie_ipc_ar_comm
        if fi_pcie_ipc_ar_comm is not None and fi_pcie_ipc_ar_comm.should_use(input_):
            return fi_pcie_ipc_ar_comm.all_reduce(input_)
"""
assert src.count(a3) == 1, "anchor 3 not found"
ar_dispatch = """        pcie_ce = self.pcie_ce_ar_comm
        if pcie_ce is not None:
            if pcie_ce.supports(input_):
                return pcie_ce.all_reduce(input_)
            if pcie_ce.supports_small_f32(input_):
                return pcie_ce.all_reduce_small_f32(input_)
"""
src = src.replace(a3, ar_dispatch + a3, 1)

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
