# SPDX-License-Identifier: Apache-2.0
"""Idempotently patch vllm/models/deepseek_v4_1/common/engram.py to add:
  1. Exact-size pinned host allocation (cudaHostAllocMapped, avoiding PyTorch
     power-of-2 allocator rounding on 23.6 GiB shards).
  2. Streaming shard copy with MADV_DONTNEED (64 MiB chunks) to avoid page-cache
     bloat during boot.
  3. 5-mode Engram offloading (VLLM_DSV41_ENGRAM_MODE=ram|hybrid|balanced|nvme-cache|nvme)
     backed by Apache-2.0 /opt/engram-nvme/libengram_nvme.so (O_DIRECT + io_uring,
     scale_ram=1, RowCache, cuLaunchHostFunc host node inside FULL CUDA Graph).
  4. RAM Host-Node Gather (VLLM_DSV41_ENGRAM_RAM_HOST_GATHER=1, default ON) for
     RAM-resident Engram shards during FULL CUDA Graph decode.
  5. TP4 Head Interleaving (VLLM_DSV41_ENGRAM_NVME_INTERLEAVE=auto) for uniform
     NVMe layers, balancing 2/3/4-gram Zipf miss rates across TP ranks.
  6. v8.2 hardening (also applied when re-run on an already patched tree):
     264-byte record layout checks for the NVMe reader and the RAM host gather,
     and a rank-consistent packed-AllGather decision.
"""
from pathlib import Path

p = Path(
    "/usr/local/lib/python3.12/dist-packages/"
    "vllm/models/deepseek_v4_1/common/engram.py"
)
src = p.read_text()

def _apply_cross_chunk_prefetch():
    """Idempotently wire Cross-Chunk L14 Engram NVMe Prefetch into engram.py,
    gpu_model_runner.py, and nvidia/model.py (hides ~50-100 ms/chunk NVMe stall
    on multi-chunk prefills in hybrid/balanced/nvme-cache modes)."""
    ep = Path(
        "/usr/local/lib/python3.12/dist-packages/"
        "vllm/models/deepseek_v4_1/common/engram.py"
    )
    esrc = ep.read_text()
    if "HDLAB_ENGRAM_CROSS_CHUNK_PREFETCH" not in esrc:
        old_lib = "        lib.es_launch_host_cb.restype = _ctypes.c_int"
        new_lib = """        lib.es_launch_host_cb.restype = _ctypes.c_int
        if hasattr(lib, "es_launch_prefetch_cb"):
            lib.es_launch_prefetch_cb.argtypes = [
                _ctypes.c_void_p,
                _ctypes.c_void_p,
                _ctypes.c_int,
                _ctypes.c_void_p,
                _ctypes.c_size_t,
                _ctypes.c_size_t,
            ]
            lib.es_launch_prefetch_cb.restype = _ctypes.c_int"""
        if esrc.count(old_lib) != 1:
            raise SystemExit("engram.py es_launch_host_cb anchor not found")
        esrc = esrc.replace(old_lib, new_lib, 1)

        old_prep = """            self._pending = True
            return
        self._last_packed_ag = False
        self.embed_tokens.lookup(hash_ids, rows, async_graph_ok=False)"""
        new_prep = """            self._pending = True
            return
        self._last_packed_ag = False
        self.embed_tokens.lookup(hash_ids, rows, async_graph_ok=False)

    # HDLAB_ENGRAM_CROSS_CHUNK_PREFETCH: pre-warm RowCache for chunk N+1 via
    # non-blocking io_uring jobs queued on side stream right after chunk N's L14 read.
    def schedule_next_chunk_prefetch(self, engram_hash, next_chunk) -> None:
        if (
            _os.environ.get("HDLAB_ENGRAM_CROSS_CHUNK_PREFETCH", "1") == "0"
            or not self.embed_tokens._use_nvme
            or not self._async_lookup_ok()
            or torch.cuda.is_current_stream_capturing()
            or self.embed_tokens._nvme_reader is None
        ):
            return
        lib = _load_engram_nvme_lib()
        if not hasattr(lib, "es_launch_prefetch_cb"):
            return
        win_np, next_start, next_end, pad_left = next_chunk
        T = int(next_end - next_start)
        if T <= 0:
            return
        dev_idx = self.staged_rows.device.index
        side = Engram._side_streams.get(dev_idx)
        if side is None:
            return
        params = getattr(engram_hash, "_hdlab_np_params", None)
        if params is None:
            mult = engram_hash.multipliers.detach().cpu().numpy().astype(np.int64)
            num_layers, max_ngram = mult.shape
            num_heads = int(engram_hash.primes.shape[-1])
            params = (
                engram_hash.token_map.detach().cpu().numpy().astype(np.int32),
                mult,
                engram_hash.primes.detach().cpu().numpy().reshape(num_layers, max_ngram - 1, num_heads).astype(np.int64),
                engram_hash.offsets.detach().cpu().numpy().reshape(num_layers, max_ngram - 1, num_heads).astype(np.int64),
                int(engram_hash.pad_id),
                max_ngram,
                num_heads,
            )
            engram_hash._hdlab_np_params = params
        tmap, mult, primes, offsets, pad_id, max_ngram, num_heads = params
        lidx = int(self.layer_hash_index)
        comp = np.where(
            (win_np >= 0) & (win_np < len(tmap)),
            tmap[np.clip(win_np, 0, len(tmap) - 1)],
            DEAD_ID,
        )
        positions = np.arange(next_start, next_end, dtype=np.int64)
        blocked = np.zeros(T, dtype=np.bool_)
        rolling = np.zeros(T, dtype=np.int64)
        hashes = np.empty((T, (max_ngram - 1) * num_heads), dtype=np.int32)
        ar = np.arange(T, dtype=np.int64)
        n_comp = len(comp)
        for shift in range(max_ngram):
            ia = pad_left - shift + ar
            valid_w = (ia >= 0) & (ia < n_comp)
            src_c = np.where(valid_w, comp[np.clip(ia, 0, n_comp - 1)], DEAD_ID).astype(np.int64)
            blocked |= (positions - shift < 0) | (src_c == DEAD_ID)
            val = np.where(blocked, pad_id, src_c)
            rolling ^= val * int(mult[lidx, shift])
            if shift > 0:
                c0 = (shift - 1) * num_heads
                pr = primes[lidx, shift - 1]
                of = offsets[lidx, shift - 1]
                hashes[:, c0 : c0 + num_heads] = (
                    (rolling[:, None] % pr[None, :]) + of[None, :]
                ).astype(np.int32)
        if self.embed_tokens._interleave:
            hidx = getattr(self.embed_tokens, "_hdlab_head_idx_np", None)
            if hidx is None:
                hidx = self.embed_tokens._head_idx_gpu.detach().cpu().numpy()
                self.embed_tokens._hdlab_head_idx_np = hidx
            local_ids = np.ascontiguousarray(hashes[:, hidx], dtype=np.int32)
        else:
            hs = int(self.embed_tokens.head_start)
            vh = int(self.embed_tokens._valid_heads)
            local_ids = np.ascontiguousarray(hashes[:, hs : hs + vh], dtype=np.int32)
        lib.es_launch_prefetch_cb(
            _ctypes.c_void_p(side.cuda_stream),
            _ctypes.c_void_p(self.embed_tokens._nvme_reader),
            0,
            _ctypes.c_void_p(local_ids.ctypes.data),
            T,
            int(self.embed_tokens._valid_heads),
        )"""
        if esrc.count(old_prep) != 1:
            raise SystemExit("engram.py prepare_embeddings anchor not found")
        esrc = esrc.replace(old_prep, new_prep, 1)
        ep.write_text(esrc)
        print("Patched engram.py for HDLAB Cross-Chunk NVMe Prefetch")

    gp = Path(
        "/usr/local/lib/python3.12/dist-packages/"
        "vllm/v1/worker/gpu_model_runner.py"
    )
    if gp.exists():
        gsrc = gp.read_text()
        if "HDLAB_ENGRAM_NEXT_CHUNK" not in gsrc:
            old_g = """            ids = self.input_batch.token_ids_cpu[rows, np.clip(pos, 0, None)]
            buf.np[:num_reqs] = np.where(valid, ids, -1)
        return buf.copy_to_gpu()"""
            new_g = """            ids = self.input_batch.token_ids_cpu[rows, np.clip(pos, 0, None)]
            buf.np[:num_reqs] = np.where(valid, ids, -1)
        # HDLAB_ENGRAM_NEXT_CHUNK: pass next chunk's prompt window for L14 NVMe prefetch (skip in ram mode)
        _inner = getattr(getattr(self, "model", None), "model", None)
        if (
            _inner is not None
            and getattr(_inner, "engram_hash", None) is not None
            and os.environ.get("VLLM_DSV41_ENGRAM_MODE", "ram").strip().lower() != "ram"
        ):
            _nxt = None
            if num_reqs > 0:
                _qsl = self.query_start_loc.np[: num_reqs + 1]
                _starts = self.input_batch.num_computed_tokens_cpu[:num_reqs]
                _prompts = self.input_batch.num_prompt_tokens[:num_reqs]
                _depth = buf.np.shape[1]
                for _r in range(num_reqs):
                    _clen = int(_qsl[_r + 1] - _qsl[_r])
                    _ns = int(_starts[_r]) + _clen
                    _np = int(_prompts[_r])
                    if _clen >= 512 and _ns < _np:
                        _ne = min(_np, _ns + int(self.max_num_tokens))
                        _lo = max(0, _ns - _depth)
                        _win = self.input_batch.token_ids_cpu[_r, _lo:_ne].copy()
                        _nxt = (_win, _ns, _ne, _ns - _lo)
                        break
            _inner._hdlab_next_engram_chunk = _nxt
        return buf.copy_to_gpu()"""
            if gsrc.count(old_g) != 1:
                raise SystemExit("gpu_model_runner.py lookback anchor not found")
            gp.write_text(gsrc.replace(old_g, new_g, 1))
            print("Patched gpu_model_runner.py for HDLAB Cross-Chunk Engram Prefetch")

    mp = Path(
        "/usr/local/lib/python3.12/dist-packages/"
        "vllm/models/deepseek_v4_1/nvidia/model.py"
    )
    if mp.exists():
        msrc = mp.read_text()
        if "HDLAB_ENGRAM_PREFETCH_CALL" not in msrc:
            old_m = """                for layer in islice(self.layers, self.start_layer, self.end_layer):
                    engram = getattr(layer, "engram", None)
                    if engram is not None:
                        engram.prepare_embeddings(
                            gathered_hashes[:, engram.layer_hash_index]
                        )"""
            new_m = """                for layer in islice(self.layers, self.start_layer, self.end_layer):
                    engram = getattr(layer, "engram", None)
                    if engram is not None:
                        engram.prepare_embeddings(
                            gathered_hashes[:, engram.layer_hash_index]
                        )
                # HDLAB_ENGRAM_PREFETCH_CALL: enqueue next chunk's L14 NVMe prefetch after chunk N
                _nxt_eg = getattr(self, "_hdlab_next_engram_chunk", None)
                if _nxt_eg is not None:
                    self._hdlab_next_engram_chunk = None
                    if not torch.cuda.is_current_stream_capturing() and self.engram_hash is not None:
                        for _elayer in islice(self.layers, self.start_layer, self.end_layer):
                            _eg = getattr(_elayer, "engram", None)
                            if _eg is not None and hasattr(_eg, "schedule_next_chunk_prefetch"):
                                _eg.schedule_next_chunk_prefetch(self.engram_hash, _nxt_eg)"""
            if msrc.count(old_m) != 1:
                raise SystemExit("nvidia/model.py prepare_embeddings anchor not found")
            mp.write_text(msrc.replace(old_m, new_m, 1))
            print("Patched nvidia/model.py for HDLAB Cross-Chunk Engram Prefetch")


    state = mp.with_name("model_state.py")
    state_src = state.read_text()
    anchor = "    def prepare_inputs("
    methods = """    def add_request(self, req_index, new_req_data):
        super().add_request(req_index, new_req_data)
        import os
        if (self.lookback_token_ids is not None
                and os.environ.get("VLLM_DSV41_ENGRAM_MODE", "ram").strip().lower()
                in ("hybrid", "balanced", "nvme-cache")
                and os.environ.get("HDLAB_ENGRAM_CROSS_CHUNK_PREFETCH", "1") != "0"):
            if not hasattr(self, "_engram_prompts"):
                self._engram_prompts = {}
            self._engram_prompts[new_req_data.req_id] = new_req_data.prompt_token_ids

    def remove_request(self, req_id):
        if hasattr(self, "_engram_prompts"):
            self._engram_prompts.pop(req_id, None)
        super().remove_request(req_id)

    def _stage_next_engram_chunk(self, batch, depth):
        import numpy as np
        lm = getattr(self.model, "language_model", self.model)
        inner = getattr(lm, "model", None)
        if inner is None or not hasattr(self, "_engram_prompts"):
            return
        inner._hdlab_next_engram_chunk = None
        if not batch.has_prefill:
            return
        for i, req_id in enumerate(batch.req_ids):
            ids = self._engram_prompts.get(req_id)
            size = int(batch.num_scheduled_tokens[i])
            start = int(batch.num_computed_prefill_tokens_np[i]) + size
            if ids is None or size < 512 or start >= len(ids):
                continue
            end = min(start + self.max_num_tokens, len(ids))
            lo = max(0, start - depth)
            inner._hdlab_next_engram_chunk = (
                np.asarray(ids[lo:end], dtype=np.int32), start, end, start - lo
            )
            break

"""
    gather = "        depth = window.shape[1]"
    if "def _stage_next_engram_chunk(" in state_src and methods not in state_src:
        raise SystemExit("unexpected V2 Engram prefetch implementation")
    for old, new in ((anchor, methods + anchor),
                     (gather, gather + "\n        self._stage_next_engram_chunk(input_batch, depth)")):
        if state_src.count(old) != 1:
            raise SystemExit(f"model_state.py missing or duplicate anchor: {old}")
        if new not in state_src:
            state_src = state_src.replace(old, new)
    if state_src != state.read_text():
        state.write_text(state_src)


_V82_HARDENING = [
    (
        # The reader streams fixed 264-byte records (256 B fp8 row + 8 B ue8m0
        # scales); any other table layout would come back as silent garbage.
        "safetensors layout check",
        '''    woff = 8 + hlen + int(w_info["data_offsets"][0])
    soff = 8 + hlen + int(s_info["data_offsets"][0])
    total_rows = int(w_info["shape"][0])''',
        '''    woff = 8 + hlen + int(w_info["data_offsets"][0])
    soff = 8 + hlen + int(s_info["data_offsets"][0])
    total_rows = int(w_info["shape"][0])
    # HDLAB_ENGRAM_LAYOUT_CHECK: libengram_nvme reads fixed 264-byte records
    # (256 B fp8 row + 8 B ue8m0 scales); refuse any other table layout.
    w_shape = [int(x) for x in w_info["shape"]]
    s_shape = [int(x) for x in s_info["shape"]]
    w_len = int(w_info["data_offsets"][1]) - int(w_info["data_offsets"][0])
    s_len = int(s_info["data_offsets"][1]) - int(s_info["data_offsets"][0])
    if (
        w_shape != [total_rows, 256]
        or s_shape != [total_rows, 8]
        or w_len != total_rows * 256
        or s_len != total_rows * 8
    ):
        raise RuntimeError(
            "Engram NVMe streaming needs [rows, 256] fp8 + [rows, 8] ue8m0 tables; "
            f"{shard_path} has weight {w_shape} ({w_len} B), "
            f"scale {s_shape} ({s_len} B)"
        )''',
    ),
    (
        "NVMe reader record guard",
        '''    def _init_nvme_reader(self, model_dir: str, layer_id: int) -> None:
        lib = _load_engram_nvme_lib()''',
        '''    def _init_nvme_reader(self, model_dir: str, layer_id: int) -> None:
        # HDLAB_ENGRAM_RECORD_GUARD: the reader and the packed264 kernels assume
        # dim=256 / block_size=32 (264-byte records).
        if self.dim != 256 or self.block_size != 32:
            raise RuntimeError(
                "NVMe Engram needs dim=256 and block_size=32 (264-byte records), "
                f"got dim={self.dim} block_size={self.block_size}"
            )
        lib = _load_engram_nvme_lib()''',
    ),
    (
        "RAM host-gather record guard",
        '''        self._use_ram_host_gather = (
            (not self._use_nvme)
            and cpu_offload
            and dp_size == 1
            and _engram_ram_host_gather_enabled()
        )''',
        '''        self._use_ram_host_gather = (
            (not self._use_nvme)
            and cpu_offload
            and dp_size == 1
            and _engram_ram_host_gather_enabled()
            # ram_gather_callback writes 264-byte records (dim=256, block=32)
            and dim == 256
            and block_size == 32
        )''',
    ),
    (
        # `_layer_id` never existed (the attribute is `layer_id`), so the NVMe
        # half of this test always saw layer None. The test must also agree on
        # every rank: a RAM rank stages packed rows only when its table is in
        # pinned host memory (the configured cpu_offload, which NVMe ranks
        # override locally and therefore cannot be read back from them).
        "packed all-gather rank agreement",
        '''        _lid = getattr(self.embed_tokens, "_layer_id", None)
        _tps = self.embed_tokens.tp_size
        _all_ranks_packed = _engram_ram_host_gather_enabled() or all(
            _engram_layer_uses_nvme(_lid, _r, _tps) for _r in range(_tps)
        )''',
        '''        # Every rank must agree: a rank stages packed rows iff its layer is on
        # NVMe, or its table is in pinned host memory with host gather on.
        _lid = getattr(self.embed_tokens, "layer_id", None)
        _tps = self.embed_tokens.tp_size
        _cfg_cpu_offload = engram_config.cpu_offload if engram_config else True
        _all_ranks_packed = (
            _engram_ram_host_gather_enabled() and bool(_cfg_cpu_offload)
        ) or all(_engram_layer_uses_nvme(_lid, _r, _tps) for _r in range(_tps))''',
    ),
]


def _apply_v82_hardening() -> None:
    ep = Path(
        "/usr/local/lib/python3.12/dist-packages/"
        "vllm/models/deepseek_v4_1/common/engram.py"
    )
    esrc = ep.read_text()
    applied = []
    for label, old, new in _V82_HARDENING:
        if esrc.count(new) == 1 and old not in esrc.replace(new, "", 1):
            continue
        n = esrc.count(old)
        if n != 1 or new in esrc:
            raise SystemExit(f"ambiguous or missing engram.py anchor: {label} (count={n})")
        esrc = esrc.replace(old, new, 1)
        applied.append(label)
    old_bounds = "    return shard_path, woff, soff, total_rows"
    new_bounds = """    if (total_rows <= 0 or min(woff, soff) < 8 + hlen
            or max(woff + w_len, soff + s_len) > _Path(shard_path).stat().st_size
            or not (woff + w_len <= soff or soff + s_len <= woff)):
        raise RuntimeError("Invalid Engram safetensors byte ranges")
"""
    if new_bounds not in esrc:
        if esrc.count(old_bounds) != 1:
            raise SystemExit("missing or ambiguous safetensors byte range anchor")
        esrc = esrc.replace(old_bounds, new_bounds + old_bounds)
        applied.append("safetensors byte ranges")
    if applied:
        ep.write_text(esrc)
        print("Hardened engram.py: " + ", ".join(applied))


if "def _engram_mode()" in src:
    changed = False
    old_cap = "self._max_staging_tokens = max(512, min(int(max_tokens), 2048))"
    new_cap = "self._max_staging_tokens = max(512, int(max_tokens))"
    if old_cap in src:
        src = src.replace(old_cap, new_cap, 1)
        changed = True
    old_cond = "if async_graph_ok and num_tokens <= self._max_staging_tokens:"
    new_cond = "if num_tokens <= self._max_staging_tokens:"
    if old_cond in src:
        src = src.replace(old_cond, new_cond, 1)
        changed = True
    if changed:
        p.write_text(src)
        print("engram.py upgraded to dynamic staging & capture-safe NVMe host_cb")
    else:
        print("engram.py base already patched")
    _apply_v82_hardening()
    _apply_cross_chunk_prefetch()
    raise SystemExit(0)

# ---------------------------------------------------------------------------
# 1. Add helpers + _engram_dequant_packed264_kernel right after _engram_storage
# ---------------------------------------------------------------------------
a1 = '''def _engram_storage() -> str:
    return _os.environ.get("DSV41_ENGRAM_STORAGE", "host").strip().lower()
'''
if src.count(a1) != 1:
    raise SystemExit("anchor1 not found")

helpers = a1 + '''
import ctypes as _ctypes
import threading as _threading
from pathlib import Path as _Path

_EXACT_PINNED_OWNERS: list = []
_CUDART_LIB: _ctypes.CDLL | None = None
_LIBC_LIB: _ctypes.CDLL | None = None
_ENGRAM_NVME_LIB: _ctypes.CDLL | None = None
_ENGRAM_NVME_LOCK = _threading.Lock()


def _get_cudart() -> _ctypes.CDLL:
    global _CUDART_LIB
    if _CUDART_LIB is None:
        for name in ("libcudart.so", "libcudart.so.13", "libcudart.so.12"):
            try:
                lib = _ctypes.CDLL(name)
                lib.cudaHostAlloc.argtypes = [
                    _ctypes.POINTER(_ctypes.c_void_p),
                    _ctypes.c_size_t,
                    _ctypes.c_uint,
                ]
                lib.cudaHostAlloc.restype = _ctypes.c_int
                lib.cudaHostGetDevicePointer.argtypes = [
                    _ctypes.POINTER(_ctypes.c_void_p),
                    _ctypes.c_void_p,
                    _ctypes.c_uint,
                ]
                lib.cudaHostGetDevicePointer.restype = _ctypes.c_int
                _CUDART_LIB = lib
                break
            except OSError:
                continue
        if _CUDART_LIB is None:
            raise RuntimeError("Could not load libcudart.so")
    return _CUDART_LIB


def _get_libc() -> _ctypes.CDLL | None:
    global _LIBC_LIB
    if _LIBC_LIB is None:
        try:
            lib = _ctypes.CDLL("libc.so.6")
            lib.madvise.argtypes = [_ctypes.c_void_p, _ctypes.c_size_t, _ctypes.c_int]
            lib.madvise.restype = _ctypes.c_int
            _LIBC_LIB = lib
        except OSError:
            _LIBC_LIB = None
    return _LIBC_LIB


def _exact_pinned_tensor(shape: tuple[int, ...], dtype: torch.dtype) -> torch.Tensor:
    """Allocate exact-size CUDA mapped pinned host memory without PyTorch's
    power-of-2 caching allocator rounding (critical for 23.6 GiB Engram shards)."""
    numel = 1
    for d in shape:
        numel *= int(d)
    elem_size = torch.empty(0, dtype=dtype).element_size()
    nbytes = max(1, numel * elem_size)
    # Ensure CUDA runtime context is initialized on current device
    _ = torch.cuda.current_device()
    cudart = _get_cudart()
    ptr = _ctypes.c_void_p()
    # cudaHostAllocMapped = 2
    rc = cudart.cudaHostAlloc(_ctypes.byref(ptr), nbytes, 2)
    if rc != 0 or not ptr.value:
        raise RuntimeError(f"cudaHostAlloc({nbytes} bytes) failed: rc={rc}")
    buf = (_ctypes.c_uint8 * nbytes).from_address(ptr.value)
    arr = np.frombuffer(buf, dtype=np.uint8)
    _EXACT_PINNED_OWNERS.append((ptr.value, arr))
    t = torch.from_numpy(arr)
    if numel == 0:
        return t[:0].view(dtype).view(shape)
    return t.view(dtype).view(shape)


class _CudaArrayView:
    def __init__(self, dev_ptr: int, shape: tuple[int, ...], typestr: str):
        self.__cuda_array_interface__ = {
            "shape": tuple(int(s) for s in shape),
            "typestr": typestr,
            "data": (int(dev_ptr), False),
            "version": 3,
        }


def _uva_device_view(cpu_tensor: torch.Tensor) -> torch.Tensor:
    """Return a CUDA UVA device-pointer view of a pinned CPU tensor."""
    try:
        return get_accelerator_view_from_cpu_tensor(cpu_tensor)
    except Exception:
        cudart = _get_cudart()
        dev_ptr = _ctypes.c_void_p()
        rc = cudart.cudaHostGetDevicePointer(
            _ctypes.byref(dev_ptr), _ctypes.c_void_p(cpu_tensor.data_ptr()), 0
        )
        if rc != 0 or not dev_ptr.value:
            raise RuntimeError(f"cudaHostGetDevicePointer failed: rc={rc}")
        nbytes = cpu_tensor.numel() * cpu_tensor.element_size()
        view_u8 = torch.as_tensor(
            _CudaArrayView(dev_ptr.value, (nbytes,), "|u1"),
            device=torch.device("cuda", torch.cuda.current_device()),
        )
        return view_u8.view(cpu_tensor.dtype).view(cpu_tensor.shape)


def _stream_copy_engram(dst: torch.Tensor, src: torch.Tensor) -> None:
    """Copy a large mmap-backed Engram shard in 64 MiB chunks, dropping OS page
    cache via MADV_DONTNEED immediately after each chunk."""
    total_rows = int(dst.shape[0])
    if total_rows == 0:
        return
    row_bytes = (dst.numel() // total_rows) * dst.element_size()
    chunk_rows = max(1, (64 * 1024 * 1024) // max(1, row_bytes))
    libc = _get_libc()
    page = 4096
    src_base = src.data_ptr()
    src_row_stride = src.stride(0) * src.element_size()
    for start in range(0, total_rows, chunk_rows):
        end = min(total_rows, start + chunk_rows)
        dst.narrow(0, start, end - start).copy_(src.narrow(0, start, end - start))
        if libc is not None and src.device.type == "cpu":
            addr = src_base + start * src_row_stride
            length = (end - start) * src_row_stride
            aligned = (addr + page - 1) & ~(page - 1)
            end_aligned = (addr + length) & ~(page - 1)
            if end_aligned > aligned:
                libc.madvise(_ctypes.c_void_p(aligned), end_aligned - aligned, 4)


def _engram_mode() -> str:
    if _engram_storage() == "ssd":
        return "nvme"
    mode = _os.environ.get("VLLM_DSV41_ENGRAM_MODE", "ram").strip().lower()
    valid = ("ram", "hybrid", "balanced", "nvme-cache", "nvme")
    if mode not in valid:
        raise ValueError(
            f"Unsupported VLLM_DSV41_ENGRAM_MODE={mode!r}; expected one of {valid}"
        )
    return mode


def _engram_layer_uses_nvme(
    layer_id: int | None, tp_rank: int = 0, tp_size: int = 1
) -> bool:
    explicit = _os.environ.get("VLLM_DSV41_ENGRAM_NVME_LAYERS", "").strip()
    if explicit:
        if layer_id is None:
            return False
        wanted = {int(tok.strip()) for tok in explicit.split(",") if tok.strip()}
        return layer_id in wanted
    mode = _engram_mode()
    if mode == "ram":
        return False
    if mode in ("nvme", "nvme-cache"):
        return True
    if mode == "hybrid":
        return layer_id is not None and layer_id > 1
    if mode == "balanced":
        if layer_id is not None and layer_id > 1:
            return True
        if tp_size > 1:
            return tp_rank < (tp_size // 2)
        return False
    return False


def _engram_layer_uses_interleave(
    layer_id: int | None, tp_size: int, n_hash_cols: int
) -> bool:
    if tp_size <= 1 or (n_hash_cols % tp_size) != 0:
        return False
    if not all(_engram_layer_uses_nvme(layer_id, r, tp_size) for r in range(tp_size)):
        return False
    setting = (
        _os.environ.get("VLLM_DSV41_ENGRAM_NVME_INTERLEAVE", "auto").strip().lower()
    )
    return setting not in ("0", "false", "off", "no")


def _engram_ram_host_gather_enabled() -> bool:
    return _os.environ.get("VLLM_DSV41_ENGRAM_RAM_HOST_GATHER", "1") == "1"


def _engram_default_cache_mb(mode: str) -> int:
    raw = _os.environ.get("VLLM_DSV41_ENGRAM_NVME_CACHE_MB", "").strip()
    if raw:
        return max(0, int(raw))
    return {
        "ram": 0,
        "nvme": 0,
        "hybrid": 1024,
        "balanced": 2048,
        "nvme-cache": 2048,
    }.get(mode, 0)


def _load_engram_nvme_lib() -> _ctypes.CDLL:
    global _ENGRAM_NVME_LIB
    if _ENGRAM_NVME_LIB is not None:
        return _ENGRAM_NVME_LIB
    with _ENGRAM_NVME_LOCK:
        if _ENGRAM_NVME_LIB is not None:
            return _ENGRAM_NVME_LIB
        lib_path = _os.environ.get(
            "VLLM_DSV41_ENGRAM_NVME_LIB", "/opt/engram-nvme/libengram_nvme.so"
        )
        lib = _ctypes.CDLL(lib_path)
        lib.es_open_v3.restype = _ctypes.c_void_p
        lib.es_open_v3.argtypes = [
            _ctypes.c_char_p,
            _ctypes.c_ulonglong,
            _ctypes.c_ulonglong,
            _ctypes.c_ulonglong,
            _ctypes.c_int,
            _ctypes.POINTER(_ctypes.c_ulonglong),
            _ctypes.POINTER(_ctypes.c_ulonglong),
            _ctypes.c_int,
            _ctypes.c_uint,
            _ctypes.c_uint,
            _ctypes.c_uint,
            _ctypes.c_int,
        ]
        lib.es_make_ctx.restype = _ctypes.c_void_p
        lib.es_make_ctx.argtypes = [
            _ctypes.c_void_p,
            _ctypes.c_int,
            _ctypes.c_void_p,
            _ctypes.c_size_t,
            _ctypes.c_size_t,
            _ctypes.c_size_t,
            _ctypes.c_void_p,
        ]
        lib.es_free_ctx.argtypes = [_ctypes.c_void_p]
        lib.es_launch_host_cb.argtypes = [_ctypes.c_void_p, _ctypes.c_void_p]
        lib.es_launch_host_cb.restype = _ctypes.c_int
        lib.es_read_sync_i32.argtypes = [
            _ctypes.c_void_p,
            _ctypes.c_int,
            _ctypes.c_void_p,
            _ctypes.c_size_t,
            _ctypes.c_size_t,
            _ctypes.c_size_t,
            _ctypes.c_void_p,
        ]
        lib.es_read_sync_i32.restype = _ctypes.c_int
        lib.es_make_ram_ctx.restype = _ctypes.c_void_p
        lib.es_make_ram_ctx.argtypes = [
            _ctypes.c_void_p,
            _ctypes.c_longlong,
            _ctypes.c_void_p,
            _ctypes.c_longlong,
            _ctypes.c_longlong,
            _ctypes.c_longlong,
            _ctypes.c_void_p,
            _ctypes.c_size_t,
            _ctypes.c_size_t,
            _ctypes.c_size_t,
            _ctypes.c_void_p,
        ]
        lib.es_free_ram_ctx.argtypes = [_ctypes.c_void_p]
        lib.es_launch_ram_cb.argtypes = [_ctypes.c_void_p, _ctypes.c_void_p]
        lib.es_launch_ram_cb.restype = _ctypes.c_int
        lib.es_stats_v2.argtypes = [
            _ctypes.c_void_p,
            _ctypes.POINTER(_ctypes.c_double),
            _ctypes.c_int,
        ]
        lib.es_last_rc_v2.argtypes = [_ctypes.c_void_p]
        lib.es_last_rc_v2.restype = _ctypes.c_int
        lib.es_last_error_v2.argtypes = [_ctypes.c_void_p, _ctypes.c_char_p, _ctypes.c_size_t]
        lib.es_last_error_v2.restype = _ctypes.c_int
        lib.es_close_v2.argtypes = [_ctypes.c_void_p]
        _ENGRAM_NVME_LIB = lib
        return lib


def _resolve_engram_safetensors_offsets(
    model_dir: str, layer_id: int
) -> tuple[str, int, int, int]:
    import json
    import struct

    root = _Path(model_dir)
    index_path = root / "model.safetensors.index.json"
    candidates = [
        (f"layers.{layer_id}.engram.embed.weight", f"layers.{layer_id}.engram.embed.scale"),
        (
            f"model.layers.{layer_id}.engram.embed.weight",
            f"model.layers.{layer_id}.engram.embed.scale",
        ),
    ]
    if index_path.is_file():
        wm = json.loads(index_path.read_text())["weight_map"]
        wk = sk = None
        for cand_w, cand_s in candidates:
            if cand_w in wm and cand_s in wm:
                wk, sk = cand_w, cand_s
                break
        if wk is None:
            raise FileNotFoundError(
                f"Engram keys for layer {layer_id} missing from {index_path}"
            )
        if wm[wk] != wm[sk]:
            raise RuntimeError(
                f"Engram weight and scale in different shards: {wm[wk]} vs {wm[sk]}"
            )
        shard_path = str(root / wm[wk])
    else:
        shard_path = str(root / "model.safetensors")
        wk, sk = candidates[0]
    with open(shard_path, "rb") as f:
        (hlen,) = struct.unpack("<Q", f.read(8))
        hdr = json.loads(f.read(hlen))
    if wk not in hdr:
        wk, sk = candidates[1]
    w_info = hdr[wk]
    s_info = hdr[sk]
    if w_info["dtype"] != "F8_E4M3" or s_info["dtype"] != "F8_E8M0":
        raise RuntimeError(
            f"Unexpected Engram safetensors dtypes: {w_info['dtype']}, {s_info['dtype']}"
        )
    woff = 8 + hlen + int(w_info["data_offsets"][0])
    soff = 8 + hlen + int(s_info["data_offsets"][0])
    total_rows = int(w_info["shape"][0])
    return shard_path, woff, soff, total_rows


@triton.jit(do_not_specialize=["num_rows", "GRID"])
def _engram_dequant_packed264_kernel(
    packed,
    out,
    num_rows,
    GRID,
    DIM: tl.constexpr,
    QUANT_BLOCK: tl.constexpr,
    BLOCK_R: tl.constexpr,
    INTERLEAVE: tl.constexpr = False,
    TP_SIZE: tl.constexpr = 1,
    LOCAL_HEADS: tl.constexpr = 1,
):
    """Dequantize contiguous HBM-staged [num_rows, DIM + DIM//QUANT_BLOCK] -> bf16."""
    cols = tl.arange(0, DIM)
    scale_cols = cols // QUANT_BLOCK
    stride = DIM + DIM // QUANT_BLOCK
    total_h: tl.constexpr = TP_SIZE * LOCAL_HEADS
    for base in tl.range(tl.program_id(0) * BLOCK_R, num_rows, GRID * BLOCK_R):
        rows = base + tl.arange(0, BLOCK_R)
        valid = rows < num_rows
        row_i64 = rows.to(tl.int64)
        code = tl.load(
            packed + row_i64[:, None] * stride + cols[None, :],
            mask=valid[:, None],
            other=0,
        ).to(tl.int32)
        magnitude = code & 0x7F
        normal = ((magnitude << 20) + (120 << 23)).to(tl.float32, bitcast=True)
        subnormal = (magnitude & 7).to(tl.float32) * 0.001953125
        decoded = tl.where(magnitude < 8, subnormal, normal)
        decoded = tl.where((code & 0x80) != 0, -decoded, decoded)
        scale = tl.load(
            packed + row_i64[:, None] * stride + DIM + scale_cols[None, :],
            mask=valid[:, None],
            other=0,
        )
        scale = (scale.to(tl.int32) << 23).to(tl.float32, bitcast=True)
        if INTERLEAVE:
            t_idx = row_i64 // total_h
            h_src = row_i64 - t_idx * total_h
            r_idx = h_src // LOCAL_HEADS
            lh_idx = h_src - r_idx * LOCAL_HEADS
            dst_row = t_idx * total_h + lh_idx * TP_SIZE + r_idx
        else:
            dst_row = row_i64
        tl.store(
            out + dst_row[:, None] * DIM + cols[None, :],
            (decoded * scale).to(tl.bfloat16),
            mask=valid[:, None],
        )
'''
src = src.replace(a1, helpers, 1)

# ---------------------------------------------------------------------------
# 2. Update _engram_head_shard_weight_loader to use streaming copy + skip NVMe
# ---------------------------------------------------------------------------
a2 = '''def _engram_head_shard_weight_loader(
    param: torch.nn.Parameter, loaded_weight: torch.Tensor
) -> None:
    """Load this rank's complete head buckets. ue8m0 scales arrive as
    float8_e8m0fnu; keep the raw bytes (the param stores uint8)."""
    part_rows = param.shape[0]
    if loaded_weight.dtype == torch.float8_e8m0fnu:
        loaded_weight = loaded_weight.view(torch.uint8)
    shard = loaded_weight.narrow(0, param.engram_vocab_start, part_rows)
    assert shard.shape == param.shape, (
        f"engram shard {tuple(shard.shape)} does not fit param {tuple(param.shape)}"
    )
    param.data.copy_(shard)'''
if src.count(a2) != 1:
    raise SystemExit("anchor2 not found")

new2 = '''def _engram_head_shard_weight_loader(
    param: torch.nn.Parameter, loaded_weight: torch.Tensor
) -> None:
    """Load this rank's complete head buckets with streaming MADV_DONTNEED.
    ue8m0 scales arrive as float8_e8m0fnu; keep the raw bytes (uint8)."""
    if getattr(param, "engram_skip_load", False):
        return
    part_rows = param.shape[0]
    if loaded_weight.dtype == torch.float8_e8m0fnu:
        loaded_weight = loaded_weight.view(torch.uint8)
    shard = loaded_weight.narrow(0, param.engram_vocab_start, part_rows)
    assert shard.shape == param.shape, (
        f"engram shard {tuple(shard.shape)} does not fit param {tuple(param.shape)}"
    )
    _stream_copy_engram(param.data, shard)'''
src = src.replace(a2, new2, 1)

# ---------------------------------------------------------------------------
# 3. Make _engram_lookup_kernel GRID non-constexpr (prevent graph-capture JIT)
# ---------------------------------------------------------------------------
a3 = '''@triton.jit
def _engram_lookup_kernel(
    weight,
    scales,
    ids,
    out,
    vocab_start,
    vocab_end,
    num_rows,
    ids_stride_t,
    ids_stride_h,
    HEAD_START: tl.constexpr,
    LOCAL_HEADS: tl.constexpr,
    TOTAL_HEADS: tl.constexpr,
    DIM: tl.constexpr,
    QUANT_BLOCK: tl.constexpr,
    BLOCK_R: tl.constexpr,
    GRID: tl.constexpr,
):'''
if src.count(a3) != 1:
    raise SystemExit("anchor3 not found")

new3 = '''@triton.jit(do_not_specialize=["num_rows", "GRID"])
def _engram_lookup_kernel(
    weight,
    scales,
    ids,
    out,
    vocab_start,
    vocab_end,
    num_rows,
    ids_stride_t,
    ids_stride_h,
    HEAD_START: tl.constexpr,
    LOCAL_HEADS: tl.constexpr,
    TOTAL_HEADS: tl.constexpr,
    DIM: tl.constexpr,
    QUANT_BLOCK: tl.constexpr,
    BLOCK_R: tl.constexpr,
    GRID,
):'''
src = src.replace(a3, new3, 1)

# ---------------------------------------------------------------------------
# 4. Enhance ParallelEngramEmbedding (__init__, _storage, lookup, helpers)
# ---------------------------------------------------------------------------
a4 = '''    def __init__(
        self,
        num_embeddings: int,
        dim: int,
        head_sizes: tuple[int, ...],
        block_size: int = 32,
        cpu_offload: bool = False,
    ):
        super().__init__()
        tp_size = get_tensor_model_parallel_world_size()
        dp_size = get_engram_dp_size()
        assert head_sizes and all(size > 0 for size in head_sizes)
        assert sum(head_sizes) <= num_embeddings
        self.ssd_table = None
        self._ssd = _engram_storage() == "ssd"
        if self._ssd:
            cpu_offload = False
        if cpu_offload and not is_uva_available():
            raise RuntimeError("Engram CPU offload requires UVA support")
        self.num_embeddings = num_embeddings
        self.dim = dim
        self.block_size = block_size
        self.n_hash_cols = len(head_sizes)
        num_shards = tp_size * dp_size
        self.part_n_hash_cols = triton.cdiv(self.n_hash_cols, num_shards)
        assert (num_shards - 1) * self.part_n_hash_cols < self.n_hash_cols, (
            f"Engram sharding leaves ranks without hash heads: "
            f"{self.n_hash_cols} heads over TP={tp_size} x DP={dp_size}"
        )
        self.head_start = engram_head_shard_rank() * self.part_n_hash_cols
        head_end = self.head_start + self.part_n_hash_cols
        self.vocab_start_idx = sum(head_sizes[: self.head_start])
        self.vocab_end_idx = sum(head_sizes[:head_end])
        self.part_num_embeddings = self.vocab_end_idx - self.vocab_start_idx
        self.tp_size = tp_size
        self.dp_size = dp_size
        self.cpu_offload = cpu_offload
        self._views: tuple[torch.Tensor, torch.Tensor] | None = None
        self._view_src: tuple[int, int] | None = None
        self._num_sms = torch.cuda.get_device_properties(
            torch.accelerator.current_device_index()
        ).multi_processor_count

        # Explicit device: model init runs under a `torch.device("cuda")`
        # context, which would otherwise put the shard in HBM.
        kwargs = {"device": "cpu", "pin_memory": True} if cpu_offload else {}
        table_rows = 0 if self._ssd else self.part_num_embeddings
        self.weight = nn.Parameter(
            torch.empty(
                table_rows, dim, dtype=torch.float8_e4m3fn, **kwargs
            ),
            requires_grad=False,
        )
        self.weight_scale_inv = nn.Parameter(
            torch.empty(
                table_rows,
                dim // block_size,
                dtype=torch.uint8,
                **kwargs,
            ),
            requires_grad=False,
        )
        if self._ssd:
            # The loader must never copy the 95 GiB table: validate and drop.
            for param in (self.weight, self.weight_scale_inv):
                set_weight_attrs(
                    param,
                    {
                        "weight_loader": _engram_ssd_weight_loader,
                        "engram_expected_rows": num_embeddings,
                    },
                )
        if not self._ssd:
            for param in (self.weight, self.weight_scale_inv):
                set_weight_attrs(
                    param,
                    {
                        "weight_loader": _engram_head_shard_weight_loader,
                        "engram_vocab_start": self.vocab_start_idx,
                    },
                )
        if cpu_offload:
            logger.info(
                "Engram table offloaded to pinned host memory: %d rows x %d, "
                "%.2f GiB per rank",
                self.part_num_embeddings,
                dim,
                self.part_num_embeddings * (dim + dim // block_size) / 1024**3,
            )'''
if src.count(a4) != 1:
    raise SystemExit("anchor4 not found")

new4 = '''    def __init__(
        self,
        num_embeddings: int,
        dim: int,
        head_sizes: tuple[int, ...],
        block_size: int = 32,
        cpu_offload: bool = False,
        layer_id: int | None = None,
        model_dir: str | None = None,
        max_tokens: int = 8192,
    ):
        super().__init__()
        tp_size = get_tensor_model_parallel_world_size()
        dp_size = get_engram_dp_size()
        assert head_sizes and all(size > 0 for size in head_sizes)
        assert sum(head_sizes) <= num_embeddings
        self.ssd_table = None
        self.layer_id = layer_id
        self._head_sizes = tuple(head_sizes)
        self._shard_rank = engram_head_shard_rank()
        self._tp_rank = get_tensor_model_parallel_rank()
        self._mode = _engram_mode()
        self._use_nvme = _engram_layer_uses_nvme(layer_id, self._tp_rank, tp_size)
        self._ssd = False  # handled by our Apache-2.0 libengram_nvme.so
        if self._use_nvme:
            cpu_offload = False
        if cpu_offload and not is_uva_available():
            raise RuntimeError("Engram CPU offload requires UVA support")
        self.num_embeddings = num_embeddings
        self.dim = dim
        self.block_size = block_size
        self.n_hash_cols = len(head_sizes)
        num_shards = tp_size * dp_size
        self.part_n_hash_cols = triton.cdiv(self.n_hash_cols, num_shards)
        assert (num_shards - 1) * self.part_n_hash_cols < self.n_hash_cols, (
            f"Engram sharding leaves ranks without hash heads: "
            f"{self.n_hash_cols} heads over TP={tp_size} x DP={dp_size}"
        )
        self._interleave = (
            self._use_nvme
            and dp_size == 1
            and _engram_layer_uses_interleave(layer_id, tp_size, self.n_hash_cols)
        )
        if self._interleave:
            self._head_indices = [
                self._tp_rank + j * tp_size for j in range(self.part_n_hash_cols)
            ]
        else:
            self._head_indices = [
                h
                for h in range(
                    self._shard_rank * self.part_n_hash_cols,
                    min(
                        self.n_hash_cols,
                        (self._shard_rank + 1) * self.part_n_hash_cols,
                    ),
                )
            ]
        self._valid_heads = len(self._head_indices)
        self.head_start = self._shard_rank * self.part_n_hash_cols
        head_end = self.head_start + self.part_n_hash_cols
        # Cumulative bucket offsets per head
        _cum = [0]
        for sz in head_sizes:
            _cum.append(_cum[-1] + sz)
        self._head_ranges = [(_cum[h], _cum[h + 1]) for h in self._head_indices]
        self.vocab_start_idx = _cum[self.head_start]
        self.vocab_end_idx = _cum[min(len(head_sizes), head_end)]
        self.part_num_embeddings = self.vocab_end_idx - self.vocab_start_idx
        self.tp_size = tp_size
        self.dp_size = dp_size
        self.cpu_offload = cpu_offload
        self._views: tuple[torch.Tensor, torch.Tensor] | None = None
        self._view_src: tuple[int, int] | None = None
        self._num_sms = torch.cuda.get_device_properties(
            torch.accelerator.current_device_index()
        ).multi_processor_count

        # NVMe / RAM host-gather state
        self._nvme_reader = None
        self._nvme_ctxs: dict[int, int] = {}
        self._ram_ctxs: dict[int, int] = {}
        self._use_ram_host_gather = (
            (not self._use_nvme)
            and cpu_offload
            and dp_size == 1
            and _engram_ram_host_gather_enabled()
        )
        self._ram_host_max_tokens = int(
            _os.environ.get(
                "VLLM_DSV41_ENGRAM_RAM_HOST_MAX_TOKENS",
                str(max(512, int(max_tokens))),
            )
        )
        self._max_staging_tokens = max(512, int(max_tokens))
        self._ids_i32_host: torch.Tensor | None = None
        self._packed_host: torch.Tensor | None = None
        self._packed_gpu: torch.Tensor | None = None
        self._head_idx_gpu: torch.Tensor | None = None

        table_rows = 0 if self._use_nvme else self.part_num_embeddings
        if self._use_nvme:
            w_t = torch.empty(0, dim, dtype=torch.float8_e4m3fn, device="cpu")
            s_t = torch.empty(0, dim // block_size, dtype=torch.uint8, device="cpu")
        elif cpu_offload:
            w_t = _exact_pinned_tensor((table_rows, dim), torch.float8_e4m3fn)
            s_t = _exact_pinned_tensor((table_rows, dim // block_size), torch.uint8)
        else:
            w_t = torch.empty(table_rows, dim, dtype=torch.float8_e4m3fn)
            s_t = torch.empty(table_rows, dim // block_size, dtype=torch.uint8)

        self.weight = nn.Parameter(w_t, requires_grad=False)
        self.weight_scale_inv = nn.Parameter(s_t, requires_grad=False)

        if self._use_nvme:
            for param in (self.weight, self.weight_scale_inv):
                set_weight_attrs(
                    param,
                    {
                        "weight_loader": _engram_ssd_weight_loader,
                        "engram_expected_rows": num_embeddings,
                        "engram_skip_load": True,
                    },
                )
            assert model_dir is not None and layer_id is not None, (
                "NVMe Engram requires model_dir and layer_id"
            )
            self._init_nvme_reader(model_dir, layer_id)
        else:
            for param in (self.weight, self.weight_scale_inv):
                set_weight_attrs(
                    param,
                    {
                        "weight_loader": _engram_head_shard_weight_loader,
                        "engram_vocab_start": self.vocab_start_idx,
                    },
                )
            if self._use_ram_host_gather:
                self._init_staging_buffers(self._ram_host_max_tokens)

        if cpu_offload:
            logger.info(
                "Engram L%s [mode=%s, rank=%d]: exact pinned RAM %.2f GiB (ram_host_gather=%s)",
                layer_id,
                self._mode,
                self._tp_rank,
                self.part_num_embeddings * (dim + dim // block_size) / 1024**3,
                self._use_ram_host_gather,
            )

    def _init_staging_buffers(self, max_tok: int) -> None:
        dev = torch.device("cuda", torch.cuda.current_device())
        rec_bytes = self.dim + self.dim // self.block_size
        self._max_staging_tokens = max_tok
        self._ids_i32_host = _exact_pinned_tensor(
            (max_tok, self._valid_heads), torch.int32
        )
        self._packed_host = _exact_pinned_tensor(
            (max_tok, self.part_n_hash_cols, rec_bytes), torch.uint8
        )
        self._packed_gpu = torch.empty(
            (max_tok, self.part_n_hash_cols, rec_bytes),
            dtype=torch.uint8,
            device=dev,
        )
        if self._interleave:
            self._head_idx_gpu = torch.tensor(
                self._head_indices, dtype=torch.long, device=dev
            )
        # Pre-warm Triton dequant kernel outside CUDA Graph capture (both non-interleaved and interleaved packed-AG)
        _dummy_out = torch.empty(
            (1, self.part_n_hash_cols, self.dim), dtype=torch.bfloat16, device=dev
        )
        _engram_dequant_packed264_kernel[(1,)](
            self._packed_gpu,
            _dummy_out,
            self.part_n_hash_cols,
            1,
            DIM=self.dim,
            QUANT_BLOCK=self.block_size,
            BLOCK_R=16,
        )
        if self._interleave and self.tp_size > 1:
            _dummy_packed_ag = torch.empty(
                (1, self.tp_size * self.part_n_hash_cols, rec_bytes),
                dtype=torch.uint8,
                device=dev,
            )
            _dummy_out_ag = torch.empty(
                (1, self.tp_size * self.part_n_hash_cols, self.dim),
                dtype=torch.bfloat16,
                device=dev,
            )
            _engram_dequant_packed264_kernel[(1,)](
                _dummy_packed_ag,
                _dummy_out_ag,
                self.tp_size * self.part_n_hash_cols,
                1,
                DIM=self.dim,
                QUANT_BLOCK=self.block_size,
                BLOCK_R=16,
                INTERLEAVE=True,
                TP_SIZE=self.tp_size,
                LOCAL_HEADS=self.part_n_hash_cols,
            )

    def _init_nvme_reader(self, model_dir: str, layer_id: int) -> None:
        lib = _load_engram_nvme_lib()
        shard_path, woff, soff, total_rows = _resolve_engram_safetensors_offsets(
            model_dir, layer_id
        )
        scale_in_ram = int(_os.environ.get("VLLM_DSV41_ENGRAM_NVME_SCALE_RAM", "1"))
        cache_mb = _engram_default_cache_mb(self._mode)
        qd = int(_os.environ.get("VLLM_DSV41_ENGRAM_NVME_QD", "256"))
        align = int(_os.environ.get("VLLM_DSV41_ENGRAM_NVME_ALIGN", "4096"))
        cpu_pin = -1
        n_ranges = len(self._head_ranges)
        starts_arr = (_ctypes.c_ulonglong * n_ranges)(
            *(r[0] for r in self._head_ranges)
        )
        ends_arr = (_ctypes.c_ulonglong * n_ranges)(
            *(r[1] for r in self._head_ranges)
        )
        reader = lib.es_open_v3(
            shard_path.encode("utf-8"),
            woff,
            soff,
            total_rows,
            n_ranges,
            starts_arr,
            ends_arr,
            scale_in_ram,
            cache_mb,
            qd,
            align,
            cpu_pin,
        )
        if not reader:
            raise RuntimeError(
                f"es_open_v3 failed for L{layer_id} shard={shard_path}"
            )
        self._nvme_reader = reader
        self._init_staging_buffers(self._max_staging_tokens)
        logger.info(
            "Engram L%s [mode=%s, rank=%d]: NVMe O_DIRECT+io_uring ready "
            "(shard=%s, interleave=%s, ranges=%d, scale_ram=%d, cache_mb=%d)",
            layer_id,
            self._mode,
            self._tp_rank,
            _Path(shard_path).name,
            self._interleave,
            n_ranges,
            scale_in_ram,
            cache_mb,
        )

    def _get_nvme_ctx(self, num_tokens: int) -> int:
        ctx = self._nvme_ctxs.get(num_tokens)
        if ctx is None:
            lib = _load_engram_nvme_lib()
            ctx = lib.es_make_ctx(
                self._nvme_reader,
                0,
                self._ids_i32_host.data_ptr(),
                num_tokens,
                self.part_n_hash_cols,
                self._valid_heads,
                self._packed_host.data_ptr(),
            )
            self._nvme_ctxs[num_tokens] = ctx
        return ctx

    def _get_ram_ctx(self, num_tokens: int) -> int:
        ctx = self._ram_ctxs.get(num_tokens)
        if ctx is None:
            lib = _load_engram_nvme_lib()
            ctx = lib.es_make_ram_ctx(
                self.weight.data_ptr(),
                self.dim,
                self.weight_scale_inv.data_ptr(),
                self.dim // self.block_size,
                self.vocab_start_idx,
                self.vocab_end_idx,
                self._ids_i32_host.data_ptr(),
                num_tokens,
                self.part_n_hash_cols,
                self._valid_heads,
                self._packed_host.data_ptr(),
            )
            self._ram_ctxs[num_tokens] = ctx
        return ctx'''
src = src.replace(a4, new4, 1)

# ---------------------------------------------------------------------------
# 5. Update _storage() to use _uva_device_view and lookup() for 5-mode + RAM host gather
# ---------------------------------------------------------------------------
a5 = '''        if self._view_src != src:
            self._views = (
                get_accelerator_view_from_cpu_tensor(self.weight.data),
                get_accelerator_view_from_cpu_tensor(self.weight_scale_inv.data),
            )'''
if src.count(a5) != 1:
    raise SystemExit("anchor5 not found")
new5 = '''        if self._view_src != src:
            self._views = (
                _uva_device_view(self.weight.data),
                _uva_device_view(self.weight_scale_inv.data),
            )'''
src = src.replace(a5, new5, 1)

a6 = '''    def lookup(
        self, indices: torch.Tensor, out: torch.Tensor, background: bool = False
    ) -> None:
        """Look up local heads of [T, heads] into [T, local_heads, dim] bf16.

        `background` limits the grid to leave SMs for concurrent work.
        """
        rows = indices.shape[0] * self.part_n_hash_cols
        if not rows:
            return
        if self._ssd:
            assert self.ssd_table is not None, "attach_ssd() not called"
            self.ssd_table.lookup(indices, out)
            return
        weight, scales = self._storage()
        # The table dwarfs TLB reach, so a persistent grid near the SM count
        # beats one program per row; halve it to leave SMs for the main stream.
        tiles = triton.cdiv(rows, 16)
        grid = min(tiles, self._num_sms // 2 if background else self._num_sms)
        _engram_lookup_kernel[(grid,)](
            weight.view(torch.uint8),
            scales,
            indices,
            out,
            self.vocab_start_idx,
            self.vocab_end_idx,
            rows,
            indices.stride(0),
            indices.stride(1),
            HEAD_START=self.head_start,
            LOCAL_HEADS=self.part_n_hash_cols,
            TOTAL_HEADS=self.n_hash_cols,
            DIM=self.dim,
            QUANT_BLOCK=self.block_size,
            BLOCK_R=16,
            GRID=grid,
        )'''
if src.count(a6) != 1:
    raise SystemExit("anchor6 not found")

new6 = '''    def _extract_local_ids_i32(self, indices: torch.Tensor) -> torch.Tensor:
        if self._interleave:
            return indices.index_select(1, self._head_idx_gpu).to(torch.int32).contiguous()
        return (
            indices[:, self.head_start : self.head_start + self._valid_heads]
            .to(torch.int32)
            .contiguous()
        )

    def _dequant_staged(
        self,
        packed_gpu: torch.Tensor,
        out: torch.Tensor,
        num_tokens: int,
        background: bool,
        num_heads: int | None = None,
        uninterleave: bool = False,
    ) -> None:
        h_cnt = self.part_n_hash_cols if num_heads is None else num_heads
        rows = num_tokens * h_cnt
        tiles = triton.cdiv(rows, 16)
        grid = min(tiles, max(1, self._num_sms // 2) if background else self._num_sms)
        _engram_dequant_packed264_kernel[(grid,)](
            packed_gpu,
            out,
            rows,
            grid,
            DIM=self.dim,
            QUANT_BLOCK=self.block_size,
            BLOCK_R=16,
            INTERLEAVE=uninterleave,
            TP_SIZE=self.tp_size if uninterleave else 1,
            LOCAL_HEADS=self.part_n_hash_cols if uninterleave else 1,
        )

    def lookup(
        self,
        indices: torch.Tensor,
        out: torch.Tensor,
        background: bool = False,
        async_graph_ok: bool = False,
        skip_dequant: bool = False,
    ) -> None:
        """Look up local heads of [T, heads] into [T, local_heads, dim] bf16 (or _packed_gpu if skip_dequant)."""
        num_tokens = int(indices.shape[0])
        rows = num_tokens * self.part_n_hash_cols
        if not rows:
            return

        # Path A: NVMe O_DIRECT + io_uring (with optional RowCache & head interleaving)
        if self._use_nvme:
            lib = _load_engram_nvme_lib()
            stream = torch.cuda.current_stream(indices.device)
            if not torch.cuda.is_current_stream_capturing():
                sticky_rc = lib.es_last_rc_v2(self._nvme_reader)
                if sticky_rc != 0:
                    ebuf = _ctypes.create_string_buffer(256)
                    lib.es_last_error_v2(self._nvme_reader, ebuf, 256)
                    raise RuntimeError(
                        f"Engram NVMe async read error: rc={sticky_rc} ({ebuf.value.decode(errors='replace')})"
                    )
            if num_tokens <= self._max_staging_tokens:
                local_ids = self._extract_local_ids_i32(indices)
                self._ids_i32_host[:num_tokens].copy_(local_ids, non_blocking=True)
                ctx = self._get_nvme_ctx(num_tokens)
                rc = lib.es_launch_host_cb(
                    _ctypes.c_void_p(stream.cuda_stream), _ctypes.c_void_p(ctx)
                )
                if rc != 0:
                    raise RuntimeError(f"es_launch_host_cb failed: rc={rc}")
                self._packed_gpu[:num_tokens].copy_(
                    self._packed_host[:num_tokens], non_blocking=True
                )
                if not skip_dequant:
                    self._dequant_staged(self._packed_gpu, out, num_tokens, background)
                return
            # Synchronous chunked path (PIECEWISE prefill or T > max_staging_tokens)
            max_chunk = self._max_staging_tokens
            for start in range(0, num_tokens, max_chunk):
                end = min(num_tokens, start + max_chunk)
                cnt = end - start
                local_ids = self._extract_local_ids_i32(indices[start:end])
                self._ids_i32_host[:cnt].copy_(local_ids, non_blocking=True)
                stream.synchronize()
                rc = lib.es_read_sync_i32(
                    self._nvme_reader,
                    0,
                    self._ids_i32_host.data_ptr(),
                    cnt,
                    self.part_n_hash_cols,
                    self._valid_heads,
                    self._packed_host.data_ptr(),
                )
                if rc != 0:
                    raise RuntimeError(f"es_read_sync_i32 failed: rc={rc}")
                self._packed_gpu[:cnt].copy_(
                    self._packed_host[:cnt], non_blocking=True
                )
                self._dequant_staged(
                    self._packed_gpu, out[start:end], cnt, background
                )
            return

        # Path B: RAM-resident shard with Host-Node Gather inside FULL CUDA Graph
        if (
            self._use_ram_host_gather
            and async_graph_ok
            and num_tokens <= self._ram_host_max_tokens
        ):
            lib = _load_engram_nvme_lib()
            stream = torch.cuda.current_stream(indices.device)
            local_ids = self._extract_local_ids_i32(indices)
            self._ids_i32_host[:num_tokens].copy_(local_ids, non_blocking=True)
            ctx = self._get_ram_ctx(num_tokens)
            rc = lib.es_launch_ram_cb(
                _ctypes.c_void_p(stream.cuda_stream), _ctypes.c_void_p(ctx)
            )
            if rc != 0:
                raise RuntimeError(f"es_launch_ram_cb failed: rc={rc}")
            self._packed_gpu[:num_tokens].copy_(
                self._packed_host[:num_tokens], non_blocking=True
            )
            if not skip_dequant:
                self._dequant_staged(self._packed_gpu, out, num_tokens, background)
            return

        # Path C: RAM-resident shard direct GPU UVA gather (prefill / large T / fallback)
        weight, scales = self._storage()
        tiles = triton.cdiv(rows, 16)
        grid = min(tiles, max(1, self._num_sms // 2) if background else self._num_sms)
        _engram_lookup_kernel[(grid,)](
            weight.view(torch.uint8),
            scales,
            indices,
            out,
            self.vocab_start_idx,
            self.vocab_end_idx,
            rows,
            indices.stride(0),
            indices.stride(1),
            HEAD_START=self.head_start,
            LOCAL_HEADS=self.part_n_hash_cols,
            TOTAL_HEADS=self.n_hash_cols,
            DIM=self.dim,
            QUANT_BLOCK=self.block_size,
            BLOCK_R=16,
            GRID=grid,
        )'''
src = src.replace(a6, new6, 1)

# ---------------------------------------------------------------------------
# 6. Wire Engram.__init__, prepare_embeddings, and embed (head unpermute)
# ---------------------------------------------------------------------------
a7 = '''        engram_config = get_current_vllm_config().engram_config
        self.embed_tokens = ParallelEngramEmbedding(
            layout.num_embeddings[layer_hash_index],
            layout.head_dim,
            tuple(size for order in layout.primes[layer_hash_index] for size in order),
            cpu_offload=engram_config.cpu_offload if engram_config else True,
        )'''
if src.count(a7) != 1:
    raise SystemExit("anchor7 not found")

new7 = '''        vllm_config = get_current_vllm_config()
        engram_config = vllm_config.engram_config
        _model_dir = (
            _os.environ.get("DSV41_ENGRAM_DIR")
            or _os.environ.get("DSV41_MODEL_DIR")
            or vllm_config.model_config.model
        )
        self.embed_tokens = ParallelEngramEmbedding(
            layout.num_embeddings[layer_hash_index],
            layout.head_dim,
            tuple(size for order in layout.primes[layer_hash_index] for size in order),
            cpu_offload=engram_config.cpu_offload if engram_config else True,
            layer_id=layout.layer_ids[layer_hash_index],
            model_dir=_model_dir,
            max_tokens=vllm_config.scheduler_config.max_num_batched_tokens,
        )'''
src = src.replace(a7, new7, 1)

a8 = '''        # dsv41: SSD lookups on a side stream, joined in `embed` (patch_engram_async.py).
        self._async_ssd = (
            self.embed_tokens._ssd
            and self.embed_tokens.dp_size == 1
            and vllm_config.parallel_config.num_ubatches <= 1  # 0 when DBO is off
            and _os.environ.get("DSV41_ENGRAM_ASYNC", "1") != "0"
        )'''
if src.count(a8) != 1:
    raise SystemExit("anchor8 not found")

new8 = '''        # Async side-stream host-node lookup for both NVMe and RAM_HOST_GATHER
        self._async_ssd = (
            (self.embed_tokens._use_nvme or self.embed_tokens._use_ram_host_gather)
            and self.embed_tokens.dp_size == 1
            and vllm_config.parallel_config.num_ubatches <= 1
            and _os.environ.get("DSV41_ENGRAM_ASYNC", "1") != "0"
        )
        # HDLAB_ENGRAM_PACKED_AG: AllGather 264B packed uint8 (48.4% less PCIe traffic)
        # and dequantize+uninterleave in one post-gather Triton launch (bit-exact).
        _lid = getattr(self.embed_tokens, "_layer_id", None)
        _tps = self.embed_tokens.tp_size
        _all_ranks_packed = _engram_ram_host_gather_enabled() or all(
            _engram_layer_uses_nvme(_lid, _r, _tps) for _r in range(_tps)
        )
        self._packed_ag_ok = (
            _os.environ.get("HDLAB_ENGRAM_PACKED_AG", "1") != "0"
            and self._async_ssd
            and _all_ranks_packed
            and _tps > 1
            and not self.use_sequence_parallel
            and self.embed_tokens.dim == 256
            and self.embed_tokens.block_size == 32
        )
        self._last_packed_ag = False'''
src = src.replace(a8, new8, 1)

a9 = '''            with torch.cuda.stream(side):
                self.embed_tokens.lookup(hash_ids, rows)
                self._ready.record(side)
            self._pending = True
            return
        self.embed_tokens.lookup(hash_ids, rows)'''
if src.count(a9) != 1:
    raise SystemExit("anchor9 not found")

new9 = '''            _max_pt = min(
                self.embed_tokens._max_staging_tokens,
                self.embed_tokens._ram_host_max_tokens,
            )
            _skip_dq = bool(self._packed_ag_ok and hash_ids.shape[0] <= _max_pt)
            self._last_packed_ag = _skip_dq
            with torch.cuda.stream(side):
                self.embed_tokens.lookup(
                    hash_ids, rows, background=True, async_graph_ok=True,
                    skip_dequant=_skip_dq,
                )
                self._ready.record(side)
            self._pending = True
            return
        self._last_packed_ag = False
        self.embed_tokens.lookup(hash_ids, rows, async_graph_ok=False)'''
src = src.replace(a9, new9, 1)

a10 = '''        rows = tensor_model_parallel_all_gather(rows, dim=1)
        return rows[:, : self.embed_tokens.n_hash_cols]'''
if src.count(a10) != 1:
    raise SystemExit("anchor10 not found")

new10 = '''        if getattr(self, "_last_packed_ag", False):
            self._last_packed_ag = False
            _T = hash_ids.shape[0]
            _packed_local = self.embed_tokens._packed_gpu[:_T]
            _gathered_p = tensor_model_parallel_all_gather(_packed_local, dim=1)
            _total_h = _gathered_p.shape[1]
            _out = torch.empty(
                (_T, _total_h, self.embed_tokens.dim),
                dtype=torch.bfloat16,
                device=_gathered_p.device,
            )
            if _T > 0:
                self.embed_tokens._dequant_staged(
                    _gathered_p,
                    _out,
                    _T,
                    background=False,
                    num_heads=_total_h,
                    uninterleave=bool(self.embed_tokens._interleave),
                )
            return _out[:, : self.embed_tokens.n_hash_cols]
        rows = tensor_model_parallel_all_gather(rows, dim=1)
        if self.embed_tokens._interleave:
            _T = rows.shape[0]
            rows = (
                rows.view(
                    _T,
                    self.embed_tokens.tp_size,
                    self.embed_tokens.part_n_hash_cols,
                    self.embed_tokens.dim,
                )
                .transpose(1, 2)
                .reshape(_T, -1, self.embed_tokens.dim)
            )
        return rows[:, : self.embed_tokens.n_hash_cols]'''
src = src.replace(a10, new10, 1)

p.write_text(src)
print("Patched vllm/models/deepseek_v4_1/common/engram.py cleanly!")
_apply_v82_hardening()
_apply_cross_chunk_prefetch()
