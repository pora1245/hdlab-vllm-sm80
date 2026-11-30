# SPDX-License-Identifier: Apache-2.0
"""Install the SM8x paged MQA hook in the dsv41 vLLM Triton wrapper.

Run with Python 3, optionally passing the vLLM package directory. Native
dispatch defaults on. Set HDLAB_PAGED_MQA_CUDA=0 to disable it or set
HDLAB_PAGED_MQA_MIN_WIDTH to change the minimum output width (default 1024).
Set these environment variables before starting vLLM.
"""

import argparse
import ast
import re
from pathlib import Path


VLLM = Path("/usr/local/lib/python3.12/dist-packages/vllm")
MODULE = Path("v1/attention/ops/mqa_logits_triton.py")
MARKER = "# HDLAB_PAGED_MQA_CUDA installer v1"
PAGED = "fp8_paged_mqa_logits_triton"
WARMUP = "warmup_fp8_paged_mqa_logits_triton"

RUNTIME = '''
import ctypes as _paged_ct
import os as _paged_os
from functools import lru_cache as _paged_cache


_HDLAB_PAGED_ENABLED = _paged_os.environ.get("HDLAB_PAGED_MQA_CUDA", "1") == "1"
_HDLAB_PAGED_MIN_WIDTH = (
    int(_paged_os.environ.get("HDLAB_PAGED_MQA_MIN_WIDTH", "1024"))
    if _HDLAB_PAGED_ENABLED else 0
)
_hdlab_paged_triton_ready = set()


@_paged_cache(maxsize=1)
def _hdlab_paged_native_fn():
    if not _HDLAB_PAGED_ENABLED:
        return None
    try:
        lib = _paged_ct.CDLL(_paged_os.environ.get(
            "HDLAB_SM80_KERNELS_LIB", "/opt/sm80-kernels/libsm80_kernels.so"
        ))
        fn = lib.sm80_fp8_paged_mqa_logits
    except (OSError, AttributeError):
        return None
    fn.argtypes = ([_paged_ct.c_void_p] * 6 + [_paged_ct.c_int] * 5
                   + [_paged_ct.c_int64] * 8 + [_paged_ct.c_void_p])
    fn.restype = _paged_ct.c_int
    return fn


def _hdlab_paged_launch(fn, q, cache, weights, lengths, tables, logits, page_size):
    with torch.cuda.device(q.device):
        return fn(
            q.data_ptr(), cache.data_ptr(), weights.data_ptr(), lengths.data_ptr(),
            tables.data_ptr(), logits.data_ptr(), q.size(0), q.size(1),
            logits.size(1), page_size, tables.size(1), q.stride(0), q.stride(1),
            cache.stride(0), weights.stride(0), lengths.stride(0),
            *tables.stride(), logits.stride(0),
            torch.cuda.current_stream(q.device).cuda_stream,
        )


@_paged_cache(maxsize=None)
def _hdlab_warm_paged_native(device):
    if torch.cuda.get_device_capability(device)[0] != 8:
        return
    fn = _hdlab_paged_native_fn()
    if fn is None:
        return

    page_size = 64
    cache = torch.zeros((1, 132 * page_size), dtype=torch.uint8, device=device)
    # Single, Packed (>128 regular tiles), Flattened, and Short (<=128).
    # Use the C launcher directly so the serving width gate cannot skip a variant.
    for batch, next_n, width in ((1, 1, 64), (3, 2, 4096), (64, 1, 32768), (1, 2, 64)):
        q = torch.zeros((batch, next_n, 32, 128), dtype=torch.uint8, device=device)
        weights = torch.zeros((batch * next_n, 32), dtype=torch.float32, device=device)
        lengths = torch.full((batch,), next_n, dtype=torch.int32, device=device)
        tables = torch.zeros((batch, 1), dtype=torch.int32, device=device)
        logits = torch.empty((batch * next_n, width), dtype=torch.float32, device=device)
        rc = _hdlab_paged_launch(fn, q, cache, weights, lengths, tables, logits, page_size)
        if rc != 0:
            raise RuntimeError(f"SM80 paged MQA warmup failed for {(batch, next_n, width)} ({rc})")
'''

SELECT_NATIVE = '''    _fn = None
    if (
        not _hdlab_paged_triton_only and _HDLAB_PAGED_ENABLED
        and num_heads == 32 and head_dim == 128 and 1 <= next_n <= 6
        and 0 < max_model_len <= 0x7fffffff and max_model_len >= _HDLAB_PAGED_MIN_WIDTH
        and 0 < block_size <= 0x7fffffff and 0 < B <= 0x7fffffff
        and torch.version.cuda is not None and q.is_cuda
        and q.dtype == torch.float8_e4m3fn and kv_cache.dtype == torch.uint8
        and weights.dtype == torch.float32
        and context_lens.dtype == block_tables.dtype == torch.int32
        and weights.shape == (B * next_n, 32) and context_lens.shape == (B,)
        and block_tables.ndim == 2 and block_tables.size(0) == B
        and block_tables.size(1) <= 0x7fffffff
        and q.stride(2) == 128 and q.stride(3) == weights.stride(1) == 1
        and kv_flat.stride(1) == kv_scale.stride(1) == 1
        and all(x.device == q.device for x in (kv_cache, weights, context_lens, block_tables))
        and torch.cuda.get_device_capability(q.device)[0] == 8
    ):
        _key = (q.device, block_size)
        if _key not in _hdlab_paged_triton_ready:
            with torch.cuda.device(q.device):
                if not torch.cuda.is_current_stream_capturing() and _hdlab_paged_native_fn() is not None:
                    warmup_fp8_paged_mqa_logits_triton(num_heads, head_dim, block_size, q.device)
        if _key in _hdlab_paged_triton_ready:
            _fn = _hdlab_paged_native_fn()

    if clean_logits and _fn is None:'''

DISPATCH = '''    if _fn is not None:
        _rc = _hdlab_paged_launch(
            _fn, q, kv_flat, weights, context_lens, block_tables, logits, block_size
        )
        if _rc == 0:
            return logits
        if _rc != -1:
            raise RuntimeError(f"SM80 paged MQA launch failed ({_rc})")
        if clean_logits:
            logits.fill_(float("-inf"))

'''

WARMUP_GUARD = '''    if torch.version.cuda is not None and torch.device(device).type == "cuda":
        with torch.cuda.device(device):
            if torch.cuda.is_current_stream_capturing():
                return
'''

WARMUP_NATIVE = '''    # The forced Triton call above initializes _get_e4m3fn_bf16_lut(q.device)
    # and primes the paged autotune key, even when native dispatch is enabled.
    if _HDLAB_PAGED_ENABLED and q.is_cuda and torch.version.cuda is not None:
        if (num_heads, head_dim) == (32, 128):
            _hdlab_warm_paged_native(q.device)
            _hdlab_paged_triton_ready.add((q.device, block_size))
'''


def _anchor(source, pattern, description):
    matches = list(re.finditer(pattern, source, re.MULTILINE))
    if len(matches) != 1:
        raise RuntimeError(f"Expected one {description} anchor, found {len(matches)}")
    return matches[0]


def _function(tree, name):
    matches = [node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == name]
    if len(matches) != 1:
        raise RuntimeError(f"Expected one top-level {name} function, found {len(matches)}")
    return matches[0]


def patch_source(source):
    """Return patched source after validating the wrapper and warmup anchors."""
    if re.search(rf"^{re.escape(MARKER)}$", source, re.MULTILINE):
        return source
    if "HDLAB_PAGED_MQA_CUDA" in source:
        raise RuntimeError("Found a different paged MQA hook. Start from the unpatched module.")

    tree = ast.parse(source)
    paged = _function(tree, PAGED)
    warmup = _function(tree, WARMUP)
    lines = source.splitlines(keepends=True)

    wrapper = "".join(lines[paged.lineno - 1:paged.end_lineno])
    return_anchor = _anchor(wrapper, r"^    return logits[ \t]*$", "paged return")
    if return_anchor.end() != len(wrapper.rstrip("\n")):
        raise RuntimeError("Expected the paged return at the end of the wrapper")
    _anchor(wrapper, r"^    fp8_lut = _get_e4m3fn_bf16_lut\(q\.device\)$", "paged LUT")
    signature = _anchor(wrapper, r"^    clean_logits: bool = True,$", "clean_logits parameter")
    alloc = _anchor(wrapper, r"^    if clean_logits:$", "logits allocation")
    dispatch = _anchor(wrapper, r"^    BLOCK_H = ", "Triton dispatch")
    if not signature.end() < alloc.start() < dispatch.start() < return_anchor.start():
        raise RuntimeError("Unexpected order of paged wrapper anchors")

    wrapper = (
        wrapper[:signature.end()] + "\n    *,\n    _hdlab_paged_triton_only: bool = False,"
        + wrapper[signature.end():alloc.start()] + SELECT_NATIVE
        + wrapper[alloc.end():dispatch.start()] + DISPATCH + wrapper[dispatch.start():]
    )
    # Insert after the wrapper so any decorators above either function stay attached.
    wrapper = wrapper.rstrip("\n") + "\n\n\n" + MARKER + "\n" + RUNTIME + "\n\n"

    last = warmup.body[-1]
    if not (
        ast.get_docstring(warmup) is not None and isinstance(last, ast.Expr)
        and isinstance(last.value, ast.Call) and isinstance(last.value.func, ast.Name)
        and last.value.func.id == PAGED
    ):
        raise RuntimeError("Expected the paged warmup to end by calling the paged wrapper")
    call = "".join(lines[last.lineno - 1:last.end_lineno])
    close = _anchor(call, r"^    \)[ \t]*$", "paged warmup call closing line")
    call_args = call[:close.start()].rstrip()
    if not call_args.endswith(","):
        call_args += ","
    call = call_args + "\n        _hdlab_paged_triton_only=True,\n" + call[close.start():]
    guard_line = warmup.body[0].end_lineno

    edits = [
        (paged.lineno - 1, paged.end_lineno, wrapper),
        (guard_line, guard_line, WARMUP_GUARD),
        (last.lineno - 1, last.end_lineno, call.rstrip("\n") + "\n" + WARMUP_NATIVE),
    ]
    for start, end, replacement in sorted(edits, reverse=True):
        lines[start:end] = [replacement]
    return "".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("vllm_dir", type=Path, nargs="?", default=VLLM)
    args = parser.parse_args()
    path = args.vllm_dir / MODULE
    source = path.read_text(encoding="utf-8")
    patched = patch_source(source)
    # The companion FP8 prefill hook shares this module. Its C ABI uses zero
    # strides as contiguous-layout sentinels, so expanded inputs need Triton.
    if "HDLAB_MQA_TC_CUDA" in patched and "and q.stride(0) > 0" not in patched:
        anchor = "        and q.stride(2) == 1\n        and q.stride(1) == 128"
        if patched.count(anchor) != 1:
            raise RuntimeError("Expected one FP8 prefill stride guard")
        patched = patched.replace(anchor, "        and q.stride(0) > 0 and k_fp8.stride(0) > 0 and weights.stride(0) > 0\n" + anchor)
    if patched == source:
        print(f"Already patched {path}")
        return
    compile(patched, str(path), "exec")
    path.write_text(patched, encoding="utf-8")
    print(f"Patched {path}")


if __name__ == "__main__":
    main()
