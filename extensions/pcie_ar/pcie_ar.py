"""Single-node TP4 CUDA IPC collectives. A workspace has one collective order."""
import ctypes as C
from functools import lru_cache
import os
from pathlib import Path
import socket

import torch
import torch.distributed as dist

WORLD = 4
HIDDEN = 5120
MAX_ROWS = 256
IMPL = {"pair2": 0, "chunk": 1, "ce": 2, "pull": 3, "fp8": 4, "ce-int8": 6, "ce-fp8": 7, "ce-int8-hier": 8}
V2 = {"v2-push": 0, "v2-pull": 1, "v2-hybrid": 2,
      "v2-push-warp": 3, "v2-push-pairs": 4}
Pointer = C.c_void_p
Int = C.c_int


@lru_cache
def library():
    path = os.environ.get("VLLM_PCIE_AR_LIBRARY", Path(__file__).with_name("libpcie_ar.so"))
    lib = C.CDLL(os.fspath(path))
    signatures = {
        "pcie_error": (C.c_char_p, Int),
        "pcie_workspace_bytes": (C.c_size_t,),
        "pcie_alloc": (Int, C.POINTER(Pointer), C.c_size_t),
        "pcie_free": (Int, Pointer),
        "pcie_export": (Int, Pointer, Pointer),
        "pcie_open": (Int, C.POINTER(Pointer), Pointer),
        "pcie_close": (Int, Pointer),
        "pcie_copy": (Int, Pointer, Int, Pointer, Int, Int, Int, Pointer),
        "pcie_granular": (Int, Pointer, Pointer, Int, Int, Pointer),
        "pcie_reduce": (
            Int, C.POINTER(Pointer), C.POINTER(Int), Int, Int, Int,
            Pointer, Pointer, Pointer, Pointer, Pointer, Pointer,
        ),
        "pcie_v2": (
            Int, C.POINTER(Pointer), Int, Int, Int, Pointer, Pointer, Pointer,
            C.POINTER(Pointer), C.POINTER(Pointer),
        ),
        "pcie_fill": (Int, Pointer, Int, Int, Pointer),
        "pcie_check": (Int, Pointer, Int, Int, Int, Pointer, Pointer),
        "pcie_hbm": (Int, Pointer, Int, Int, Int, Pointer),
        "pcie_gap": (Int, Pointer, Int, Pointer),
        "pcie_small_f32_ar": (Int, C.POINTER(Pointer), Int, Int, Pointer, Pointer, Pointer),
        "pcie_small_ag_lastdim": (Int, C.POINTER(Pointer), Int, Int, Int, Pointer, Pointer, Pointer),
    }
    for name, (result, *arguments) in signatures.items():
        function = getattr(lib, name)
        function.restype = result
        function.argtypes = arguments
    return lib


def call(name, *args):
    lib = library()
    result = getattr(lib, name)(*args)
    if result:
        raise RuntimeError(f"{name}: {lib.pcie_error(result).decode()}")


def gather(group, value):
    values = [None] * dist.get_world_size(group)
    dist.all_gather_object(values, value, group=group)
    return values


class IpcArena:
    """Collectively allocate one dedicated CUDA allocation per rank."""
    def __init__(self, group, device, size):
        self.group = group
        self.device = device
        self.rank = dist.get_rank(group)
        self.local = Pointer()
        self.mapped = []
        self.pointers = (Pointer * WORLD)()
        self.closed = False
        topology = gather(group, (socket.gethostname(), device.index, torch.cuda.device_count()))
        indices = [entry[1] for entry in topology]
        if (len(topology) != WORLD or len({entry[0] for entry in topology}) != 1
                or len(set(indices)) != WORLD or any(
                    entry[2] <= max(indices) for entry in topology)):
            raise RuntimeError("CUDA IPC requires TP4 on one host with shared CUDA visibility")
        self.devices = (Int * WORLD)(*indices)

        with torch.cuda.device(device):
            self._open(size)

    def _open(self, size):
        handle = C.create_string_buffer(64)
        try:
            if torch.cuda.get_device_capability(self.device) < (8, 0):
                raise RuntimeError("requires SM >= 8.0")
            for peer in self.devices:
                if peer != self.device.index and not torch.cuda.can_device_access_peer(
                    self.device.index, peer
                ):
                    raise RuntimeError("CUDA peer access missing")
            call("pcie_alloc", C.byref(self.local), size)
            call("pcie_export", self.local, handle)
            allocation = (None, handle.raw)
        except Exception as error:
            allocation = (str(error), None)

        allocations = gather(self.group, allocation)
        failures = [message for message, _ in allocations if message]
        if failures:
            if self.local.value:
                call("pcie_free", self.local)
            raise RuntimeError(f"IPC allocation failed: {failures}")

        failure = None
        try:
            for peer, (_, payload) in enumerate(allocations):
                pointer = self.local
                if peer != self.rank:
                    pointer = Pointer()
                    call("pcie_open", C.byref(pointer), C.create_string_buffer(payload))
                    self.mapped.append(pointer)
                self.pointers[peer] = pointer
        except Exception as error:
            failure = str(error)
        failures = [message for message in gather(self.group, failure) if message]
        if failures:
            self.close()
            raise RuntimeError(f"IPC mapping failed: {failures}")

    def close(self):
        if self.closed:
            return
        with torch.cuda.device(self.device):
            torch.cuda.synchronize(self.device)
            dist.barrier(group=self.group)
            for pointer in self.mapped:
                call("pcie_close", pointer)
            dist.barrier(group=self.group)
            call("pcie_free", self.local)
        self.closed = True


class Collective:
    def __init__(self, group, device, impl, min_bytes=0, max_bytes=MAX_ROWS * HIDDEN * 2,
                 parallel=False):
        settings = gather(group, (impl, min_bytes, max_bytes, parallel))
        if len(set(settings)) != 1:
            raise ValueError("PCIe collective settings must agree on all four ranks")
        max_limit = (4096 if impl in ("ce-int8", "ce-fp8") else MAX_ROWS) * HIDDEN * 2
        if impl not in IMPL and impl not in V2 or not (0 <= min_bytes <= max_bytes <= max_limit):
            raise ValueError("invalid implementation or payload bounds")
        self.impl = impl
        self.device = device
        self.parallel_streams = self.parallel_events = None
        self.min_bytes = min_bytes
        self.max_bytes = max_bytes

        failure = None
        try:
            with torch.cuda.device(device):
                self.aux = torch.cuda.Stream(device)
                self.fork = torch.cuda.Event()
                self.join = torch.cuda.Event()
                # Materialize the events before the first capture.
                self.fork.record()
                self.join.record()
                if parallel:
                    self.streams = [torch.cuda.Stream(device) for _ in range(WORLD - 1)]
                    self.events = [torch.cuda.Event() for _ in range(WORLD)]
                    for event in self.events:
                        event.record()
                    self.parallel_streams = (Pointer * (WORLD - 1))(
                        *(stream.cuda_stream for stream in self.streams))
                    self.parallel_events = (Pointer * WORLD)(
                        *(event.cuda_event for event in self.events))
            size = library().pcie_workspace_bytes()
        except Exception as error:
            failure = str(error)
        failures = [message for message in gather(group, failure) if message]
        if failures:
            raise RuntimeError(f"PCIe extension initialization failed: {failures}")
        self.arena = IpcArena(group, device, size)

    def supports(self, value):
        max_rows = 4096 if self.impl in ("ce-int8", "ce-fp8") else MAX_ROWS
        return (value.ndim == 2 and value.shape[1] == HIDDEN and
                1 <= value.shape[0] <= max_rows and value.dtype == torch.bfloat16 and
                self.min_bytes <= value.nbytes <= self.max_bytes)

    def all_reduce(self, value, out=None):
        if not self.supports(value) or value.device != self.device or self.arena.closed:
            raise ValueError("unsupported BF16 shape, device or closed workspace")
        source = value.contiguous()
        if source.data_ptr() % 16:
            source = source.clone()
        if out is None:
            out = torch.empty(source.shape, device=source.device, dtype=source.dtype)
        elif (out.device != self.device or out.shape != source.shape or out.dtype != source.dtype
              or not out.is_contiguous() or out.data_ptr() % 16
              or out.untyped_storage().data_ptr() == value.untyped_storage().data_ptr()):
            raise ValueError("output must be contiguous, aligned and independent of the input")
        with torch.cuda.device(self.device):
            stream = torch.cuda.current_stream(self.device)
            if self.impl in V2:
                call("pcie_v2", self.arena.pointers, self.arena.rank, V2[self.impl],
                     source.numel(), source.data_ptr(), out.data_ptr(), stream.cuda_stream,
                     self.parallel_streams, self.parallel_events)
                return out
            call("pcie_reduce", self.arena.pointers, self.arena.devices, self.arena.rank,
                 IMPL[self.impl], source.numel(), source.data_ptr(), out.data_ptr(),
                 stream.cuda_stream, self.aux.cuda_stream,
                 self.fork.cuda_event, self.join.cuda_event)
        return out

    def supports_small_f32(self, value):
        return (
            not self.arena.closed
            and value.is_cuda
            and value.dtype == torch.float32
            and 1 <= value.numel() <= 512
            and value.device == self.device
        )

    def all_reduce_small_f32(self, value):
        source = value.contiguous()
        out = torch.empty(source.shape, device=source.device, dtype=source.dtype)
        with torch.cuda.device(self.device):
            stream = torch.cuda.current_stream(self.device)
            call(
                "pcie_small_f32_ar",
                self.arena.pointers,
                self.arena.rank,
                source.numel(),
                source.data_ptr(),
                out.data_ptr(),
                stream.cuda_stream,
            )
        return out

    def supports_small_ag(self, value, dim):
        if (
            self.arena.closed
            or not value.is_cuda
            or value.device != self.device
            or value.ndim not in (2, 3)
            or dim != 1
        ):
            return False
        rows = value.shape[0]
        if rows <= 0:
            return False
        row_bytes = (value.numel() // rows) * value.element_size()
        return (row_bytes & 15) == 0 and rows * row_bytes <= 16384

    def all_gather_small(self, value, dim=1):
        source = value.contiguous()
        if source.data_ptr() % 16:
            source = source.clone()
        rows = source.shape[0]
        row_bytes = (source.numel() // rows) * source.element_size()
        out_shape = (
            (rows, source.shape[1] * WORLD)
            if source.ndim == 2
            else (rows, source.shape[1] * WORLD, source.shape[2])
        )
        out = torch.empty(out_shape, device=source.device, dtype=source.dtype)
        with torch.cuda.device(self.device):
            stream = torch.cuda.current_stream(self.device)
            call(
                "pcie_small_ag_lastdim",
                self.arena.pointers,
                self.arena.rank,
                rows,
                row_bytes,
                source.data_ptr(),
                out.data_ptr(),
                stream.cuda_stream,
            )
        return out

    def close(self):
        self.arena.close()


def ce_row_bounds():
    impl = os.environ.get("VLLM_PCIE_AR_CE", "").strip()
    limit = 4096 if impl in ("ce-int8", "ce-fp8") else MAX_ROWS
    default_upper = "3072" if impl in ("ce-int8", "ce-fp8") else str(MAX_ROWS)
    lower = int(os.environ.get("VLLM_PCIE_AR_CE_MIN_ROWS", "48"))
    upper = int(os.environ.get("VLLM_PCIE_AR_CE_MAX_ROWS", default_upper))
    if not 1 <= lower <= upper <= limit:
        raise ValueError(f"CE rows must be within 1..{limit}")
    return lower, upper
