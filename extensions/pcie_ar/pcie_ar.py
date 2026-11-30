"""Single-node TP4 CUDA IPC collectives. A workspace has one collective order."""
import ctypes as C
from functools import lru_cache
import logging
import os
from pathlib import Path
import socket
import threading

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
Q8_FUSED_MAX_ROWS = 3072
# pcie_ar_q8_from_moe* `flags` (MoeFlag in pcie.cu)
MOE_IDS_I64 = 1
MOE_MAP_I64 = 2
MOE_ACC_BF16 = 4
MOE_MAX_TOPK = 32
# 2-hop sentinel butterfly (butterfly.cuh): rows compiled into libpcie_ar.so (bfly::max_rows)
# and HDLAB_PCIE_AR_BUTTERFLY_GRID -> threads per CTA. Every geometry launches 1024 threads.
BUTTERFLY_MAX_ROWS = 8
BUTTERFLY_GRIDS = {"16x64": 64, "8x128": 128, "4x256": 256}
BUTTERFLY_SYMBOLS = ("pcie_ar_butterfly", "pcie_ar_butterfly_prepare", "pcie_stream_capture_id")
logger = logging.getLogger("vllm.hdlab.pcie_ar")
# Symbols added after the first libpcie_ar.so ABI. A library built before them still loads;
# the features that need them simply report themselves as unavailable.
OPTIONAL_SYMBOLS = frozenset({
    "pcie_reduce_q8_gather_only_fanout",
    "pcie_reduce_q8_split_fanout",
    "pcie_ar_q8_from_moe_start",
    "pcie_ar_q8_from_moe",
    "pcie_ar_q8_from_moe_split",
    "pcie_ar_butterfly",
    "pcie_ar_butterfly_prepare",
    "pcie_ar_butterfly_layout",
    "pcie_stream_capture_id",
})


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
        "pcie_reduce_q8": (
            Int, C.POINTER(Pointer), C.POINTER(Int), Int, Int, Int,
            Pointer, Pointer, Pointer, C.POINTER(Pointer), C.POINTER(Pointer),
        ),
        "pcie_reduce_q8_split": (
            Int, C.POINTER(Pointer), C.POINTER(Int), Int, Int, Int,
            Pointer, Pointer, Pointer, Pointer, Pointer,
        ),
        "pcie_reduce_q8_gather_only": (
            Int, C.POINTER(Pointer), C.POINTER(Int), Int, Int, Int,
            Pointer, Pointer, Pointer, Pointer,
        ),
        "pcie_reduce_q8_gather_only_fanout": (
            Int, C.POINTER(Pointer), C.POINTER(Int), Int, Int, Int,
            Pointer, Pointer, Pointer, Pointer, C.POINTER(Pointer), C.POINTER(Pointer),
        ),
        "pcie_reduce_q8_split_fanout": (
            Int, C.POINTER(Pointer), C.POINTER(Int), Int, Int, Int,
            Pointer, Pointer, Pointer, Pointer, Pointer,
            C.POINTER(Pointer), C.POINTER(Pointer),
        ),
        "pcie_ar_q8_from_moe_start": (
            Int, C.POINTER(Pointer), C.POINTER(Int), Int, Int, Int, Int,
            Pointer, Pointer, Pointer, Pointer, Int, Int,
            Pointer, Pointer, Pointer, C.POINTER(Pointer), C.POINTER(Pointer),
        ),
        "pcie_ar_q8_from_moe": (
            Int, C.POINTER(Pointer), C.POINTER(Int), Int, Int, Int, Int,
            Pointer, Pointer, Pointer, Pointer, Int, Int,
            Pointer, Pointer, C.POINTER(Pointer), C.POINTER(Pointer),
        ),
        "pcie_ar_q8_from_moe_split": (
            Int, C.POINTER(Pointer), C.POINTER(Int), Int, Int, Int, Int,
            Pointer, Pointer, Pointer, Pointer, Int, Int,
            Pointer, Pointer, Pointer, Pointer, C.POINTER(Pointer), C.POINTER(Pointer),
        ),
        "pcie_q8_unpack_mhc_post_collapse_rmsnorm": (
            Int, C.POINTER(Pointer), Int, Int, Int,
            Pointer, Pointer, Pointer, Pointer, Pointer,
            Pointer, Pointer, Pointer, C.c_float, C.c_float, Pointer,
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
        "pcie_ar_butterfly": (Int, C.POINTER(Pointer), Int, Int, Pointer, Pointer, Int, Pointer),
        "pcie_ar_butterfly_prepare": (Int, Int, C.POINTER(Int), Int),
        "pcie_ar_butterfly_layout": (Int, C.POINTER(C.c_longlong), Int),
        "pcie_stream_capture_id": (Int, Pointer, C.POINTER(Int), C.POINTER(C.c_ulonglong)),
    }
    for name, (result, *arguments) in signatures.items():
        function = getattr(lib, name, None)
        if function is None:
            if name in OPTIONAL_SYMBOLS:
                continue
            raise AttributeError(f"{path}: missing symbol {name}")
        function.restype = result
        function.argtypes = arguments
    return lib


def has(*names):
    lib = library()
    return all(hasattr(lib, name) for name in names)


def call(name, *args):
    lib = library()
    result = getattr(lib, name)(*args)
    if result:
        raise RuntimeError(f"{name}: {lib.pcie_error(result).decode()}")


def ce_fanout_enabled():
    """HDLAB_PCIE_CE_FANOUT=1: run the 3 CE copies of each q8 phase on 3 parallel streams."""
    return os.environ.get("HDLAB_PCIE_CE_FANOUT", "0").strip() == "1"


def butterfly_settings():
    """Parse the opt-in 2-hop butterfly AllReduce settings.

    HDLAB_PCIE_AR_BUTTERFLY_MAX_ROWS: largest M sent through the butterfly (0 = off, default;
    at most BUTTERFLY_MAX_ROWS). HDLAB_PCIE_AR_BUTTERFLY_GRID: 16x64 (default), 8x128 or 4x256.
    Returns (max_rows, threads_per_cta, problem). Never raises: a bad value only turns the
    butterfly off and is reported, so it cannot disable the CE AllReduce with it.
    """
    raw_rows = os.environ.get("HDLAB_PCIE_AR_BUTTERFLY_MAX_ROWS", "").strip()
    raw_grid = os.environ.get("HDLAB_PCIE_AR_BUTTERFLY_GRID", "").strip().lower() or "16x64"
    try:
        rows = int(raw_rows) if raw_rows else 0
    except ValueError:
        rows = -1
    if not 0 <= rows <= BUTTERFLY_MAX_ROWS:
        return 0, 64, (f"HDLAB_PCIE_AR_BUTTERFLY_MAX_ROWS={raw_rows!r} must be an integer "
                       f"in 0..{BUTTERFLY_MAX_ROWS}")
    threads = BUTTERFLY_GRIDS.get(raw_grid)
    if threads is None:
        return 0, 64, (f"HDLAB_PCIE_AR_BUTTERFLY_GRID={raw_grid!r} must be one of "
                       f"{', '.join(BUTTERFLY_GRIDS)}")
    return rows, threads, None


def moe_epilogue_enabled():
    """HDLAB_MOE_Q8_EPILOGUE_FUSE=1: fuse moe_sum (+ shared_out) into the q8 pack kernel."""
    return os.environ.get("HDLAB_MOE_Q8_EPILOGUE_FUSE", "0").strip() == "1"


def moe_epilogue_sum_flags():
    """HDLAB_MOE_Q8_EPILOGUE_SUM selects the summation the fused kernel reproduces bit-exactly:
    `f32` (default): FP32 accumulation over ascending k, one BF16 rounding (torch.sum);
    `bf16`: BF16 rounding after every add (kernels accumulating in a BF16 `x += v`)."""
    mode = os.environ.get("HDLAB_MOE_Q8_EPILOGUE_SUM", "f32").strip().lower()
    if mode in ("", "f32"):
        return 0
    if mode == "bf16":
        return MOE_ACC_BF16
    raise ValueError("HDLAB_MOE_Q8_EPILOGUE_SUM must be 'f32' or 'bf16'")


class MoeEpilogue:
    """A moe_sum that was skipped so the q8 AllReduce can run it inside its pack kernel.

    `output` is the still-uninitialized tensor the MoE code handed on in place of the sum;
    `materialize` writes the real moe_sum into it and is the fallback whenever fusing is off.
    """
    __slots__ = ("ic3", "shared", "topk_ids", "expert_map", "output", "materialize",
                 "pointer", "shape", "version")

    def __init__(self, ic3, output, topk_ids, expert_map, materialize):
        self.ic3 = ic3
        self.shared = None
        self.topk_ids = topk_ids
        self.expert_map = expert_map
        self.output = output
        self.materialize = materialize
        self.pointer = output.data_ptr()
        self.shape = tuple(output.shape)
        self.version = self._version_of(output)

    @staticmethod
    def _version_of(tensor):
        try:
            return tensor._version
        except RuntimeError:  # inference tensors do not track versions
            return None

    def pristine(self, value):
        """True while `value` is the untouched placeholder (no copy, no in-place update)."""
        return (isinstance(value, torch.Tensor) and value.dtype == torch.bfloat16
                and value.is_contiguous() and value.data_ptr() == self.pointer
                and tuple(value.shape) == self.shape
                and self._version_of(value) == self.version)

    def run_materialize(self):
        self.materialize()
        if self.shared is not None:
            self.output.add_(self.shared)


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
        self._ce_fanout = False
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
                if parallel or impl in ("ce-int8", "ce-fp8"):
                    self.streams = [torch.cuda.Stream(device) for _ in range(WORLD - 1)]
                    self.events = [torch.cuda.Event() for _ in range(WORLD)]
                    for event in self.events:
                        event.record()
                    self.parallel_streams = (Pointer * (WORLD - 1))(
                        *(stream.cuda_stream for stream in self.streams))
                    self.parallel_events = (Pointer * WORLD)(
                        *(event.cuda_event for event in self.events))
            size = library().pcie_workspace_bytes()
            self._ce_fanout = (
                ce_fanout_enabled() and self.parallel_streams is not None
                and has("pcie_reduce_q8_gather_only_fanout", "pcie_reduce_q8_split_fanout"))
        except Exception as error:
            failure = str(error)
        failures = [message for message in gather(group, failure) if message]
        if failures:
            raise RuntimeError(f"PCIe extension initialization failed: {failures}")
        self.arena = IpcArena(group, device, size)

        # Opt-in 2-hop sentinel butterfly for tiny BF16 AllReduces (all_reduce_butterfly).
        self._bfly_rows = 0
        self._bfly_threads = 64
        self._bfly_events = None
        self._bfly_lock = threading.Lock()
        self._bfly_eager_stream = None  # stream handle of the last eager butterfly call
        self._bfly_capture = None       # (capture id, stream handle) of the last captured call
        self.butterfly_status = self._init_butterfly(group)

    def _init_butterfly(self, group):
        """Agree on the butterfly configuration on all ranks. Disables it instead of raising."""
        rows, threads, problem = butterfly_settings()
        events = None
        if rows and problem is None:
            try:
                if not has(*BUTTERFLY_SYMBOLS):
                    raise RuntimeError("libpcie_ar.so predates pcie_ar_butterfly")
                info = (Int * 5)()
                with torch.cuda.device(self.device):
                    # Also loads the kernel, so the first call may come inside a graph capture.
                    call("pcie_ar_butterfly_prepare", threads, info, 5)
                    ctas, per_sm, sms, local_bytes, _ = list(info)
                    if per_sm * sms < ctas:
                        raise RuntimeError(f"{ctas} CTAs exceed residency ({per_sm}/SM x {sms} SMs)")
                    if local_bytes:
                        raise RuntimeError(f"kernel uses {local_bytes} B of local memory")
                    events = (torch.cuda.Event(), torch.cuda.Event())
                    for event in events:
                        event.record()  # materialize the CUDA events before any capture
            except Exception as error:
                problem = f"rank {self.arena.rank}: {error}"
        votes = gather(group, (rows, threads, problem))
        problems = list(dict.fromkeys(message for _, _, message in votes if message))
        if not problems and len({vote[:2] for vote in votes}) != 1:
            problems = ["ranks disagree on HDLAB_PCIE_AR_BUTTERFLY_MAX_ROWS/_GRID"]
        if problems:
            status = "off (" + "; ".join(problems) + ")"
            logger.warning("PCIe butterfly AllReduce disabled: %s", status)
            return status
        if not rows:
            return "off"
        self._bfly_rows, self._bfly_threads, self._bfly_events = rows, threads, events
        status = f"on: 1 <= M <= {rows}, grid {1024 // threads}x{threads}"
        logger.info("PCIe butterfly AllReduce %s", status)
        return status

    def supports_butterfly(self, value):
        """Whether `all_reduce_butterfly` takes `value`: [M, 5120] BF16, 1 <= M <= the gate.

        Depends only on shape and dtype, so every rank makes the same choice. Alignment and
        contiguity are fixed up locally by the call and never change the answer.
        """
        rows = self._bfly_rows
        return (rows > 0 and not self.arena.closed and isinstance(value, torch.Tensor)
                and value.dtype == torch.bfloat16 and value.ndim == 2
                and value.shape[1] == HIDDEN and 1 <= value.shape[0] <= rows)

    def all_reduce_butterfly(self, value, out=None):
        """2-hop sentinel butterfly AllReduce of a small [M, 5120] BF16 tensor (opt-in).

        Exchanges with rank ^ 1, then rank ^ 2; every 16 B packet carries its own arrival marker,
        so there is no fence or flag on the data path. The result is bit-identical on all four
        ranks: RN(RN(x0 + x1) + RN(x2 + x3)) with FP32 additions and BF16 round-to-nearest-even
        per hop. Like every collective here, all ranks must issue the same sequence of calls.

        Calls on this workspace must never overlap on the device. Eager calls that switch stream
        wait on an event recorded after the previous eager call; calls that switch stream inside
        one CUDA graph capture wait on an event captured after the previous call. Across a capture
        boundary the caller orders graph replays against eager calls (same stream, or a sync),
        as vLLM does for all of its graphs.
        """
        if not self.supports_butterfly(value):
            raise ValueError("unsupported tensor for the butterfly AllReduce")
        if value.device != self.device:
            raise ValueError(f"input is on {value.device} but the workspace on {self.device}")
        source = value.contiguous()
        if source.data_ptr() % 16:
            source = source.clone()
        if out is None:
            out = torch.empty(source.shape, device=self.device, dtype=source.dtype)
        elif (out.device != self.device or out.shape != source.shape or out.dtype != source.dtype
              or not out.is_contiguous() or out.data_ptr() % 16
              or out.untyped_storage().data_ptr() == value.untyped_storage().data_ptr()):
            raise ValueError("output must be contiguous, aligned and independent of the input")
        with torch.cuda.device(self.device):
            stream = torch.cuda.current_stream(self.device)
            with self._bfly_lock:
                capture = self._bfly_capture_id(stream)
                self._bfly_order(stream, capture)
                call("pcie_ar_butterfly", self.arena.pointers, self.arena.rank, source.shape[0],
                     source.data_ptr(), out.data_ptr(), self._bfly_threads, stream.cuda_stream)
                self._bfly_mark(stream, capture)
        return out

    def _bfly_capture_id(self, stream):
        """None outside stream capture, else the id of the capture sequence `stream` is in."""
        if not torch.cuda.is_current_stream_capturing():
            return None
        status, sequence = Int(), C.c_ulonglong()
        call("pcie_stream_capture_id", stream.cuda_stream, C.byref(status), C.byref(sequence))
        if status.value != 1:
            raise RuntimeError("butterfly AllReduce issued into an invalidated stream capture")
        return sequence.value

    def _bfly_order(self, stream, capture):
        """Make this call start after the previous one when the stream changed."""
        handle = stream.cuda_stream
        if capture is None:
            if self._bfly_eager_stream not in (None, handle):
                stream.wait_event(self._bfly_events[0])
        elif self._bfly_capture is not None and self._bfly_capture[0] == capture \
                and self._bfly_capture[1] != handle:
            stream.wait_event(self._bfly_events[1])

    def _bfly_mark(self, stream, capture):
        if capture is None:
            self._bfly_events[0].record(stream)
            self._bfly_eager_stream = stream.cuda_stream
        else:
            self._bfly_events[1].record(stream)
            self._bfly_capture = (capture, stream.cuda_stream)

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
            if self.impl in ("ce-int8", "ce-fp8"):
                call("pcie_reduce_q8", self.arena.pointers, self.arena.devices, self.arena.rank,
                     1 if self.impl == "ce-fp8" else 0, source.numel(),
                     source.data_ptr(), out.data_ptr(), stream.cuda_stream,
                     self.parallel_streams, self.parallel_events)
                return out
            call("pcie_reduce", self.arena.pointers, self.arena.devices, self.arena.rank,
                 IMPL[self.impl], source.numel(), source.data_ptr(), out.data_ptr(),
                 stream.cuda_stream, self.aux.cuda_stream,
                 self.fork.cuda_event, self.join.cuda_event)
        return out

    def all_reduce_async_start(self, value, out=None):
        """Launch ce-int8 AllReduce on a dedicated comm stream (eager prefill overlap).

        Allocates `out` on the caller's compute stream BEFORE signaling `_ovl_ready`
        and keeps `source` alive in the returned handle until `all_reduce_async_wait`
        synchronizes `comp_stream` with `_ovl_done`. This guarantees 0 bytes allocated
        from PyTorch's caching allocator on `_ovl_stream` (no cross-stream pool split
        or `record_stream` OOM-retry stalls) while remaining 100% stream-ordered.
        """
        if not self.supports(value) or value.device != self.device or self.arena.closed:
            raise ValueError("unsupported BF16 shape, device or closed workspace")
        if not hasattr(self, "_ovl_stream"):
            with torch.cuda.device(self.device):
                prio = int(os.environ.get("HDLAB_TBO_COMM_PRIO", "-1"))
                self._ovl_stream = torch.cuda.Stream(device=self.device, priority=prio)
                self._ovl_ready = torch.cuda.Event()
                self._ovl_done = torch.cuda.Event()
                # Materialize underlying cudaEvent_t handles before passing .cuda_event to C
                self._ovl_ready.record()
                self._ovl_done.record()
        comp_stream = torch.cuda.current_stream(self.device)
        source = value.contiguous()
        if source.data_ptr() % 16:
            source = source.clone()
        if out is None:
            out = torch.empty(source.shape, device=source.device, dtype=source.dtype)
        else:
            if (
                out.shape != source.shape
                or out.dtype != source.dtype
                or out.device != source.device
                or not out.is_contiguous()
                or out.data_ptr() % 16
                or out.data_ptr() == source.data_ptr()
            ):
                raise ValueError("out must be a distinct 16B-aligned contiguous BF16 tensor matching input")
        with torch.cuda.device(self.device):
            if self.impl in ("ce-int8", "ce-fp8") and source.shape[0] <= Q8_FUSED_MAX_ROWS:
                call(
                    "pcie_reduce_q8_split" + self._fanout_suffix(),
                    self.arena.pointers,
                    self.arena.devices,
                    self.arena.rank,
                    1 if self.impl == "ce-fp8" else 0,
                    source.numel(),
                    source.data_ptr(),
                    out.data_ptr(),
                    comp_stream.cuda_stream,
                    self._ovl_stream.cuda_stream,
                    self._ovl_ready.cuda_event,
                    *self._fanout_args(),
                )
                self._ovl_done.record(self._ovl_stream)
                res = out
            else:
                self._ovl_ready.record(comp_stream)
                with torch.cuda.stream(self._ovl_stream):
                    self._ovl_stream.wait_event(self._ovl_ready)
                    res = self.all_reduce(source, out=out)
                    self._ovl_done.record(self._ovl_stream)
        return (res, self._ovl_done, source)

    def all_reduce_async_wait(self, handle):
        res, ev_done, _keep = handle
        torch.cuda.current_stream(self.device).wait_event(ev_done)
        return res

    def _fanout_suffix(self):
        return "_fanout" if self._ce_fanout else ""

    def _fanout_args(self):
        """Extra (par_streams, par_events) arguments of the `*_fanout` entry points."""
        return (self.parallel_streams, self.parallel_events) if self._ce_fanout else ()

    def _fanout_pair(self):
        """(par_streams, par_events) for entry points that always take them (NULL = serial)."""
        return (self.parallel_streams, self.parallel_events) if self._ce_fanout else (None, None)

    def _overlap_stream(self):
        if not hasattr(self, "_ovl_stream"):
            with torch.cuda.device(self.device):
                prio = int(os.environ.get("HDLAB_TBO_COMM_PRIO", "-1"))
                self._ovl_stream = torch.cuda.Stream(device=self.device, priority=prio)
                self._ovl_ready = torch.cuda.Event()
                self._ovl_done = torch.cuda.Event()
                # Materialize underlying cudaEvent_t handles before passing .cuda_event to C
                self._ovl_ready.record()
                self._ovl_done.record()
        return self._ovl_stream

    def supports_q8_fused(self, value):
        rows = value.shape[0]
        return (
            self.impl in ("ce-int8", "ce-fp8")
            and self.supports(value)
            and rows <= Q8_FUSED_MAX_ROWS
            and (rows <= 64 or (rows & 3) == 0)
        )

    def all_reduce_gather_only(self, value):
        """Synchronous / CUDA-Graph-safe ce-int8 AllReduce stopping after gather wait.

        Leaves the 4 quantized reduced shards in workspace slots 8..11 without writing
        an intermediate [M, 5120] BF16 tensor or signaling q8_done. Must be followed
        immediately on the same stream by `unpack_mhc_post_collapse_rmsnorm` before
        any subsequent AllReduce on this collective.
        """
        if not self.supports_q8_fused(value) or value.device != self.device or self.arena.closed:
            raise ValueError("unsupported BF16 shape/device for fused q8 gather-only AR")
        source = value.contiguous()
        if source.data_ptr() % 16:
            source = source.clone()
        with torch.cuda.device(self.device):
            stream = torch.cuda.current_stream(self.device)
            call(
                "pcie_reduce_q8_gather_only" + self._fanout_suffix(),
                self.arena.pointers,
                self.arena.devices,
                self.arena.rank,
                1 if self.impl == "ce-fp8" else 0,
                source.numel(),
                source.data_ptr(),
                stream.cuda_stream,
                0,
                0,
                *self._fanout_args(),
            )
        return source

    def all_reduce_gather_only_async_start(self, value):
        """Async split-stream ce-int8 gather-only AllReduce for prefill TBO overlap."""
        if not self.supports_q8_fused(value) or value.device != self.device or self.arena.closed:
            raise ValueError("unsupported BF16 shape/device for async fused q8 gather-only AR")
        if not hasattr(self, "_ovl_stream"):
            with torch.cuda.device(self.device):
                prio = int(os.environ.get("HDLAB_TBO_COMM_PRIO", "-1"))
                self._ovl_stream = torch.cuda.Stream(device=self.device, priority=prio)
                self._ovl_ready = torch.cuda.Event()
                self._ovl_done = torch.cuda.Event()
                self._ovl_ready.record()
                self._ovl_done.record()
        comp_stream = torch.cuda.current_stream(self.device)
        source = value.contiguous()
        if source.data_ptr() % 16:
            source = source.clone()
        with torch.cuda.device(self.device):
            call(
                "pcie_reduce_q8_gather_only" + self._fanout_suffix(),
                self.arena.pointers,
                self.arena.devices,
                self.arena.rank,
                1 if self.impl == "ce-fp8" else 0,
                source.numel(),
                source.data_ptr(),
                comp_stream.cuda_stream,
                self._ovl_stream.cuda_stream,
                self._ovl_ready.cuda_event,
                *self._fanout_args(),
            )
            self._ovl_done.record(self._ovl_stream)
        return (source.shape[0], self._ovl_done, source)

    def all_reduce_gather_only_async_wait(self, handle):
        rows, ev_done, _keep = handle
        torch.cuda.current_stream(self.device).wait_event(ev_done)
        return rows

    # --- Fused MoE epilogue: moe_sum (+ shared_out) + q8 pack in one kernel -----------------

    def _moe_args(self, moe_ic3, shared_out=None, topk_ids=None, expert_map=None):
        """C arguments (rows, topk, ic3, shared, ids, map, num_experts, flags) for a fused
        epilogue over `moe_ic3` [M, topk, 5120] BF16, or None when this collective cannot run it."""
        if (self.impl not in ("ce-int8", "ce-fp8") or self.arena.closed
                or not has("pcie_ar_q8_from_moe_start", "pcie_ar_q8_from_moe")):
            return None

        def dense(tensor, dtypes, align):
            return (isinstance(tensor, torch.Tensor) and tensor.device == self.device
                    and tensor.dtype in dtypes and tensor.is_contiguous()
                    and tensor.data_ptr() % align == 0)

        if not dense(moe_ic3, (torch.bfloat16,), 16) or moe_ic3.ndim != 3:
            return None
        rows, topk, width = moe_ic3.shape
        if (width != HIDDEN or not 1 <= topk <= MOE_MAX_TOPK
                or not 1 <= rows <= Q8_FUSED_MAX_ROWS
                or not self.min_bytes <= rows * HIDDEN * 2 <= self.max_bytes):
            return None
        shared = 0
        if shared_out is not None:
            if not dense(shared_out, (torch.bfloat16,), 16) or tuple(shared_out.shape) != (rows, HIDDEN):
                return None
            shared = shared_out.data_ptr()
        flags = moe_epilogue_sum_flags()
        ids = mapping = experts = 0
        if (topk_ids is None) != (expert_map is None):
            return None
        if expert_map is not None:
            integers = (torch.int32, torch.int64)
            if (not dense(topk_ids, integers, 8) or tuple(topk_ids.shape) != (rows, topk)
                    or not dense(expert_map, integers, 8)
                    or expert_map.ndim != 1 or expert_map.numel() < 1):
                return None
            if topk_ids.dtype == torch.int64:
                flags |= MOE_IDS_I64
            if expert_map.dtype == torch.int64:
                flags |= MOE_MAP_I64
            ids, mapping, experts = topk_ids.data_ptr(), expert_map.data_ptr(), expert_map.numel()
        return rows, topk, moe_ic3.data_ptr(), shared, ids, mapping, experts, flags

    def supports_moe_epilogue(self, moe_ic3, shared_out=None, topk_ids=None, expert_map=None,
                              gather_only=False):
        args = self._moe_args(moe_ic3, shared_out, topk_ids, expert_map)
        return args is not None and (not gather_only or args[0] <= 64 or (args[0] & 3) == 0)

    def all_reduce_from_moe(self, moe_ic3, shared_out=None, topk_ids=None, expert_map=None,
                            out=None):
        """AllReduce of `moe_sum(moe_ic3) (+ shared_out)` without materializing that sum.

        moe_ic3 [M, topk, 5120] BF16 holds the per-(token, top-k slot) expert outputs.
        With `topk_ids` [M, topk] and `expert_map` [num_experts] (expert parallel) only slots
        whose expert lives on this rank (expert_map[id] >= 0) are summed; without them every
        slot is. Returns the reduced [M, 5120] BF16 tensor, bit-identical on all four ranks
        and to `all_reduce(moe_sum(moe_ic3) (+ shared_out))`.
        """
        args = self._moe_args(moe_ic3, shared_out, topk_ids, expert_map)
        if args is None:
            raise ValueError("unsupported inputs for fused MoE epilogue AllReduce")
        rows = args[0]
        if out is None:
            out = torch.empty((rows, HIDDEN), device=self.device, dtype=torch.bfloat16)
        elif (out.device != self.device or tuple(out.shape) != (rows, HIDDEN)
              or out.dtype != torch.bfloat16 or not out.is_contiguous() or out.data_ptr() % 16
              or any(out.untyped_storage().data_ptr() == other.untyped_storage().data_ptr()
                     for other in (moe_ic3, shared_out) if other is not None)):
            raise ValueError("output must be contiguous, aligned and independent of the inputs")
        with torch.cuda.device(self.device):
            stream = torch.cuda.current_stream(self.device)
            call("pcie_ar_q8_from_moe", self.arena.pointers, self.arena.devices, self.arena.rank,
                 1 if self.impl == "ce-fp8" else 0, *args, out.data_ptr(), stream.cuda_stream,
                 *self._fanout_pair())
        return out

    def all_reduce_q8_gather_only_from_moe(self, moe_ic3, shared_out=None, topk_ids=None,
                                           expert_map=None):
        """Gather-only form of `all_reduce_from_moe`: same contract as `all_reduce_gather_only`.

        Leaves the quantized reduced shards in the workspace without writing any [M, 5120]
        BF16 tensor or signaling q8_done, and must be followed on the same stream by
        `unpack_mhc_post_collapse_rmsnorm` before any other AllReduce on this collective.
        Requires M <= 64 or M % 4 == 0. Returns M.
        """
        args = self._moe_args(moe_ic3, shared_out, topk_ids, expert_map)
        if args is None or (args[0] > 64 and (args[0] & 3) != 0):
            raise ValueError("unsupported inputs for fused MoE epilogue gather-only AR")
        with torch.cuda.device(self.device):
            stream = torch.cuda.current_stream(self.device)
            call("pcie_ar_q8_from_moe_start", self.arena.pointers, self.arena.devices,
                 self.arena.rank, 1 if self.impl == "ce-fp8" else 0, *args,
                 stream.cuda_stream, 0, 0, *self._fanout_pair())
        return args[0]

    def all_reduce_q8_gather_only_from_moe_async_start(self, moe_ic3, shared_out=None,
                                                       topk_ids=None, expert_map=None):
        """Split-stream form (prefill TBO overlap); pair with `all_reduce_gather_only_async_wait`.

        The pack kernel consumes the inputs on the caller's compute stream, so they may be
        reused as soon as later work is queued behind this call on that stream. Requires
        M > 64 and M % 4 == 0 (the split form is always 2-round, while the unpack kernel
        expects the 1-round layout for M <= 64).
        """
        args = self._moe_args(moe_ic3, shared_out, topk_ids, expert_map)
        if args is None or args[0] <= 64 or (args[0] & 3) != 0:
            raise ValueError("unsupported inputs for async fused MoE epilogue gather-only AR")
        overlap = self._overlap_stream()
        comp_stream = torch.cuda.current_stream(self.device)
        with torch.cuda.device(self.device):
            call("pcie_ar_q8_from_moe_start", self.arena.pointers, self.arena.devices,
                 self.arena.rank, 1 if self.impl == "ce-fp8" else 0, *args,
                 comp_stream.cuda_stream, overlap.cuda_stream, self._ovl_ready.cuda_event,
                 *self._fanout_pair())
            self._ovl_done.record(overlap)
        return (args[0], self._ovl_done, (moe_ic3, shared_out, topk_ids, expert_map))

    def all_reduce_from_moe_async_start(self, moe_ic3, shared_out=None, topk_ids=None,
                                        expert_map=None, out=None):
        """Split-stream full fused MoE epilogue AllReduce (for prefill TBO Edge 3/4).

        Consumes moe_ic3/shared_out/topk_ids synchronously on comp_stream inside
        q8_moe_sum_pack before signaling pack_done to overlap comm_stream.
        Pair with `all_reduce_async_wait(handle)`. Requires M > 64 and M % 4 == 0.
        """
        args = self._moe_args(moe_ic3, shared_out, topk_ids, expert_map)
        if args is None or args[0] <= 64 or (args[0] & 3) != 0 or not has("pcie_ar_q8_from_moe_split"):
            raise ValueError("unsupported inputs for async fused MoE epilogue AR")
        if out is None:
            out = torch.empty((args[0], HIDDEN), device=self.device, dtype=torch.bfloat16)
        elif (out.device != self.device or out.dtype != torch.bfloat16
              or tuple(out.shape) != (args[0], HIDDEN) or not out.is_contiguous()
              or out.data_ptr() % 16
              or any(out.untyped_storage().data_ptr() == other.untyped_storage().data_ptr()
                     for other in (moe_ic3, shared_out) if other is not None)):
            raise ValueError("output must be contiguous, aligned and independent of the inputs")
        overlap = self._overlap_stream()
        comp_stream = torch.cuda.current_stream(self.device)
        with torch.cuda.device(self.device):
            call("pcie_ar_q8_from_moe_split", self.arena.pointers, self.arena.devices,
                 self.arena.rank, 1 if self.impl == "ce-fp8" else 0, *args, out.data_ptr(),
                 comp_stream.cuda_stream, overlap.cuda_stream, self._ovl_ready.cuda_event,
                 *self._fanout_pair())
            self._ovl_done.record(overlap)
        return (out, self._ovl_done, (moe_ic3, shared_out, topk_ids, expert_map))

    # MoE-side hook (HDLAB_MOE_Q8_EPILOGUE_FUSE=1). `comm` is the CudaCommunicator that owns
    # this collective; it carries at most one pending MoeEpilogue in `_hdlab_moe_epilogue`.

    def moe_epilogue_stash(self, comm, moe_ic3, output, topk_ids=None, expert_map=None,
                           materialize=None):
        """Called by the MoE kernel wrapper instead of moe_sum.

        Returns True when the sum was deferred: the caller must then skip its moe_sum and hand
        `output` on unmodified (uninitialized) until it reaches `comm.all_reduce`. Returns
        False when the caller has to run its normal moe_sum. `materialize()` must write that
        normal moe_sum into `output`; it is the fallback if the AllReduce cannot fuse after all.
        During deferred AllReduce (prefill TBO), only defers when the caller explicitly sets
        `_hdlab_defer_ar_allow_moe_epilogue` and immediately consumes the ticket via
        `moe_epilogue_take` before any workspace reuse.
        """
        if materialize is None or not moe_epilogue_enabled():
            return False
        if (getattr(comm, "_hdlab_defer_ar_active", False)
                and not getattr(comm, "_hdlab_defer_ar_allow_moe_epilogue", False)):
            return False
        if getattr(comm, "_hdlab_moe_epilogue", None) is not None:
            comm._hdlab_moe_epilogue = None
            raise RuntimeError("fused MoE epilogue: the previous deferred moe_sum never reached "
                               "an AllReduce (its placeholder output was consumed elsewhere)")
        args = self._moe_args(moe_ic3, None, topk_ids, expert_map)
        if (args is None or not isinstance(output, torch.Tensor)
                or output.device != self.device or output.dtype != torch.bfloat16
                or tuple(output.shape) != (args[0], HIDDEN) or not output.is_contiguous()
                or output.data_ptr() % 16
                or output.untyped_storage().data_ptr() == moe_ic3.untyped_storage().data_ptr()):
            return False
        comm._hdlab_moe_epilogue = MoeEpilogue(moe_ic3, output, topk_ids, expert_map, materialize)
        return True

    def moe_epilogue_add_shared(self, comm, fused_out, shared_out):
        """Called where the MoE layer would compute `fused_out + shared_out`.

        Returns True when the add was moved into the fused pack kernel: the caller must skip
        the add and keep passing `fused_out`. Returns False when the caller must add as usual
        (a pending deferred moe_sum is materialized into `fused_out` first).
        """
        ticket = getattr(comm, "_hdlab_moe_epilogue", None)
        if ticket is None or not ticket.pristine(fused_out):
            return False
        if ticket.shared is None and self._moe_args(
                ticket.ic3, shared_out, ticket.topk_ids, ticket.expert_map) is not None:
            ticket.shared = shared_out
            return True
        self.moe_epilogue_flush(comm)
        return False

    def moe_epilogue_flush(self, comm):
        """Materialize a pending deferred moe_sum (use before any other read of its output)."""
        ticket = getattr(comm, "_hdlab_moe_epilogue", None)
        if ticket is not None:
            comm._hdlab_moe_epilogue = None
            ticket.run_materialize()

    def moe_epilogue_take(self, comm, value, split_async=True):
        """Pop a pending deferred moe_sum after a TBO deferred FFN call.

        Returns `(moe_ic3, shared_out, topk_ids, expert_map)` when it can run via
        `all_reduce_*_from_moe*`, or None after materializing the fallback dense sum.
        """
        ticket = getattr(comm, "_hdlab_moe_epilogue", None)
        if ticket is None:
            return None
        comm._hdlab_moe_epilogue = None
        if not ticket.pristine(value):
            raise RuntimeError("fused MoE epilogue: TBO FFN output mutated deferred placeholder")
        moe = (ticket.ic3, ticket.shared, ticket.topk_ids, ticket.expert_map)
        rows = value.shape[0]
        can_split = (not split_async) or (
            rows > 64 and (rows & 3) == 0 and has("pcie_ar_q8_from_moe_split")
        )
        if can_split and self.supports_moe_epilogue(*moe):
            return moe
        ticket.run_materialize()
        return None

    def moe_epilogue_dispatch(self, comm, value):
        """Called first thing in `comm.all_reduce(value)` while a deferred moe_sum is pending.

        Returns the AllReduce result when the fused epilogue ran (the placeholder itself for a
        gather-only AllReduce), or None after materializing the sum so the regular dispatch
        continues with a valid `value`.
        """
        ticket = getattr(comm, "_hdlab_moe_epilogue", None)
        if ticket is None:
            return None
        if (
            getattr(comm, "_hdlab_defer_ar_active", False)
            and getattr(comm, "_hdlab_defer_ar_allow_moe_epilogue", False)
            and self.supports(value)
            and ticket.pristine(value)
        ):
            # Keep ticket alive for the TBO caller to pop immediately via moe_epilogue_take().
            return None
        comm._hdlab_moe_epilogue = None
        if not ticket.pristine(value):
            raise RuntimeError("fused MoE epilogue: the tensor reaching AllReduce is not the "
                               "untouched deferred moe_sum output; unset "
                               "HDLAB_MOE_Q8_EPILOGUE_FUSE or flush before using that output")
        moe = (ticket.ic3, ticket.shared, ticket.topk_ids, ticket.expert_map)
        if getattr(comm, "_hdlab_defer_ar_active", False) or not self.supports_moe_epilogue(*moe):
            ticket.run_materialize()
            return None
        if getattr(comm, "_hdlab_gather_only_ar", False) and self.supports_q8_fused(value):
            comm._hdlab_gather_only_ar = False
            comm._hdlab_gather_only_fired = True
            self.all_reduce_q8_gather_only_from_moe(*moe)
            return value
        if getattr(comm, "_hdlab_gather_only_fired", False):
            raise RuntimeError("Unexpected second AllReduce before fused q8_unpack consumed "
                               "pending gather buffer")
        return self.all_reduce_from_moe(*moe)

    def unpack_mhc_post_collapse_rmsnorm(
        self,
        residual,
        post_in,
        comb_in,
        pre_mix,
        norm_weight,
        res_out,
        layer_input,
        inv_rms,
        rms_eps,
        norm_eps,
    ):
        """Fused q8_unpack + signal(q8_done) + mHC post-residual + collapse + RMSNorm."""
        M = residual.shape[0]
        with torch.cuda.device(self.device):
            stream = torch.cuda.current_stream(self.device)
            call(
                "pcie_q8_unpack_mhc_post_collapse_rmsnorm",
                self.arena.pointers,
                self.arena.rank,
                1 if self.impl == "ce-fp8" else 0,
                int(M),
                residual.data_ptr(),
                post_in.data_ptr(),
                comb_in.data_ptr(),
                pre_mix.data_ptr(),
                norm_weight.data_ptr(),
                res_out.data_ptr(),
                layer_input.data_ptr(),
                inv_rms.data_ptr(),
                float(rms_eps),
                float(norm_eps),
                stream.cuda_stream,
            )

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
