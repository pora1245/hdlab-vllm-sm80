# SPDX-License-Identifier: Apache-2.0
# dsv41: wo_a (grouped attention output projection) as an FP8 W8A16 Triton GEMM for small token counts on sm80.
#
# The Ampere path dequantizes the MXFP8 wo_a to bf16 at load and runs einsum("tgd,grd->tgr"): a batched cuBLAS
# GEMM over 16.8 MB of bf16 per rank, written in [g, t, r] order and then copied to [t, g*r] for wo_b. Here the
# FP8 codes are recovered exactly from the bf16 weight (power-of-two 32x32 block scales: w = q * 2^e, verified per
# layer), decoded to bf16 in registers with Marlin's packed bit trick, multiplied on bf16 tensor cores with fp32
# accumulation, scaled per 32x32 block, and written straight into the contiguous [t, g*r] layout wo_b reads.
import threading

import torch
import triton
import triton.language as tl


@triton.jit
def _e4m3_to_bf16(w_u8):
    return tl.inline_asm_elementwise(
        asm="""{
        .reg .b32 hi, lo, t, bias, nz;
        mov.b32 bias, 0x7B807B80;
        mov.b32 nz, 0x80008000;
        and.b32 t, $2, 0x80008000;
        and.b32 hi, $2, 0x7F007F00;
        shr.b32 hi, hi, 4;
        or.b32 hi, hi, t;
        shl.b32 lo, $2, 8;
        and.b32 t, lo, 0x80008000;
        and.b32 lo, lo, 0x7F007F00;
        shr.b32 lo, lo, 4;
        or.b32 lo, lo, t;
        prmt.b32 $0, lo, hi, 0x5410;
        prmt.b32 $1, lo, hi, 0x7632;
        fma.rn.bf16x2 $0, $0, bias, nz;
        fma.rn.bf16x2 $1, $1, bias, nz;
        }""",
        constraints="=r,=r,r",
        args=[w_u8],
        dtype=tl.bfloat16,
        is_pure=True,
        pack=4,
    )


@triton.jit(do_not_specialize=["M"])
def _wo_a_kernel(x_ptr, w_ptr, s_ptr, o_ptr, p_ptr, M, G: tl.constexpr, R: tl.constexpr, D: tl.constexpr,
                 KSPLIT_LEN: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr, SPLIT: tl.constexpr,
                 BK: tl.constexpr):
    # x: [M, G, D] bf16; w: [G * R, D] e4m3 bytes; s: [G, R / 32, D / 32] fp32; out: [M, G * R]
    pid_n = tl.program_id(0)          # over G * R / BN
    pid_k = tl.program_id(1)
    pid_m = tl.program_id(2)          # over ceil(M / BM)
    nb = R // BN
    g = pid_n // nb
    offs_n = (pid_n % nb) * BN + tl.arange(0, BN)      # within the group
    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_k = tl.arange(0, BK)
    mmask = offs_m < M
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    k_lo = pid_k * KSPLIT_LEN
    nb32 = (pid_n % nb) * (BN // 32) + tl.arange(0, BN // 32)
    for k0 in range(k_lo, k_lo + KSPLIT_LEN, BK):
        k = k0 + offs_k
        xv = tl.load(x_ptr + offs_m[:, None] * (G * D) + g * D + k[None, :], mask=mmask[:, None], other=0.0)
        wu = tl.load(w_ptr + (g * R + offs_n[None, :]) * D + k[:, None])
        # power-of-two block scales: w * 2^e is exact in bf16, so scale the tile before one BK-deep dot
        kb = k0 // 32 + tl.arange(0, BK // 32)
        sc = tl.load(s_ptr + (g * (R // 32) + nb32[None, :]) * (D // 32) + kb[:, None])        # [BK/32, BN/32]
        sc = tl.reshape(tl.broadcast_to(sc[:, None, :, None], (BK // 32, 32, BN // 32, 32)), (BK, BN))
        acc = tl.dot(xv, _e4m3_to_bf16(wu) * sc.to(tl.bfloat16), acc)
    if SPLIT == 1:
        tl.store(o_ptr + offs_m[:, None] * (G * R) + g * R + offs_n[None, :], acc.to(o_ptr.dtype.element_ty),
                 mask=mmask[:, None])
    else:
        tl.store(p_ptr + pid_k * M * (G * R) + offs_m[:, None] * (G * R) + g * R + offs_n[None, :], acc,
                 mask=mmask[:, None])


@triton.jit(do_not_specialize=["MN"])
def _reduce(p_ptr, o_ptr, MN, SPLIT: tl.constexpr, BLOCK: tl.constexpr):
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = offs < MN
    acc = tl.zeros((BLOCK,), dtype=tl.float32)
    for s in tl.static_range(SPLIT):
        acc += tl.load(p_ptr + s * MN + offs, mask=mask, other=0.0)
    tl.store(o_ptr + offs, acc.to(o_ptr.dtype.element_ty), mask=mask)


MAX_M = 192
_CFG = {"BN": 64, "SPLIT": 2, "warps": 4, "stages": 3, "BK": 256}


def recover_fp8(w_bf16: torch.Tensor):
    """[G, R, D] bf16 -> (e4m3 bytes [G*R, D], fp32 scales [G, R/32, D/32]) if w is exactly q * 2^e per 32x32
    block, else None."""
    G, R, D = w_bf16.shape
    if R % 32 or D % 32:
        return None
    wb = w_bf16.float().view(G, R // 32, 32, D // 32, 32)
    amax = wb.abs().amax(dim=(2, 4)).clamp_min(2.0 ** -126)
    # Use the smallest *normal* block scale for tiny/zero blocks. The
    # round-trip below still rejects any weights this cannot encode exactly.
    s = torch.exp2(torch.ceil(torch.log2(amax / 448.0)).clamp_min(-126))
    q = (wb / s[:, :, None, :, None]).to(torch.float8_e4m3fn)
    # Both native exports require finite E4M3FN and normal, positive
    # power-of-two scales. Validate once before publishing recovered weights.
    bits = s.view(torch.int32)
    valid_scales = (bits >= 0x00800000) & (bits <= 0x7F000000) & ((bits & 0x007FFFFF) == 0)
    if not valid_scales.all().item() or ((q.view(torch.uint8) & 0x7F) == 0x7F).any().item():
        return None
    back = (q.float() * s[:, :, None, :, None]).to(torch.bfloat16).view(G, R, D)
    if not torch.equal(back, w_bf16):
        return None
    return q.view(G * R, D).contiguous().view(torch.uint8), s.contiguous()


_WOA_CUDA_LIB = None
_WOA_CUDA_CHECKED = False
# Split-K entry points (libsm80_kernels.so >= Track C): (sm80_woa_mxfp8_splitk_ws, sm80_woa_workspace_bytes) or None.
_WOA_CUDA_WS = None
# Workspace bytes per (device, M, G, R, D): the size depends on the device's SM count only, so it is asked once.
_WOA_WS_BYTES = {}
_WOA_WS_CAP = 8 * 1024 * 1024
# Each device keeps a stable address for all resident graphs. Only the owner
# stream may submit split-K. Graphs sharing scratch must replay serially.
_WOA_WORKSPACES = {}
_WOA_WS_LOCK = threading.Lock()


def _get_woa_cuda():
    global _WOA_CUDA_LIB, _WOA_CUDA_CHECKED, _WOA_CUDA_WS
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
                except AttributeError:
                    _WOA_CUDA_LIB = None
                if _WOA_CUDA_LIB is not None and os.environ.get("HDLAB_WOA_SPLITK", "") != "1":
                    try:
                        fws = lib.sm80_woa_mxfp8_splitk_ws
                        fws.argtypes = [
                            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
                            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int64,
                            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
                            ctypes.c_void_p,
                        ]
                        fws.restype = ctypes.c_int
                        fnb = lib.sm80_woa_workspace_bytes
                        fnb.argtypes = [ctypes.c_int] * 5
                        fnb.restype = ctypes.c_int64
                        _WOA_CUDA_WS = (fws, fnb)
                    except AttributeError:
                        _WOA_CUDA_WS = None
    return _WOA_CUDA_LIB


def _woa_workspace(fnb, dev, stream, M, G, R, D):
    # Called under the device guard and launch lock. Never grow or replace a
    # buffer: previously captured kernel nodes retain its raw address.
    key = (dev.index, M, G, R, D)
    nbytes = _WOA_WS_BYTES.get(key)
    if nbytes is None:
        nbytes = int(fnb(M, G, R, D, 0))
        _WOA_WS_BYTES[key] = nbytes
    if not 0 < nbytes <= _WOA_WS_CAP:
        return None
    entry = _WOA_WORKSPACES.get(dev)
    if entry is None:
        if torch.cuda.is_current_stream_capturing():
            return None
        try:
            ws = torch.empty(_WOA_WS_CAP, dtype=torch.uint8, device=dev)
        except torch.cuda.OutOfMemoryError:
            # Scratch is optional. Avoid repeated allocator retries on this rank.
            ws = None
        entry = (stream, ws)
        _WOA_WORKSPACES[dev] = entry
    owner, ws = entry
    return ws if stream == owner else None


def wo_a(x: torch.Tensor, w_u8: torch.Tensor, scale: torch.Tensor, G: int, R: int, D: int) -> torch.Tensor:
    """x [M, G*D] bf16 (contiguous) -> [M, G*R] bf16."""
    M = x.shape[0]
    fn = _get_woa_cuda()
    if (
        fn is not None
        and x.dtype == torch.bfloat16
        and x.is_contiguous()
        and (D & 63) == 0
        and (R & 31) == 0
        and (x.data_ptr() & 15) == 0
        and (w_u8.data_ptr() & 15) == 0
    ):
        with torch.cuda.device(x.device):
            out = torch.empty(M, G * R, dtype=x.dtype, device=x.device)
            stream = torch.cuda.current_stream(x.device).cuda_stream
            args = (x.data_ptr(), w_u8.data_ptr(), scale.data_ptr(), out.data_ptr())
            if _WOA_CUDA_WS is not None and M >= 48:
                fws, fnb = _WOA_CUDA_WS
                # Keep partial generation and reduction adjacent even when two
                # Python threads submit work to the same CUDA stream via ctypes.
                with _WOA_WS_LOCK:
                    ws = _woa_workspace(fnb, x.device, stream, M, G, R, D)
                    if ws is not None and fws(*args, ws.data_ptr(), ws.numel(), M, G, R, D, 0, stream) == 0:
                        return out
            if fn(*args, 0, M, G, R, D, stream) == 0:
                return out
    BN = _CFG["BN"]
    if M <= 16:
        BM, SPLIT, BK, warps, stages = 16, _CFG["SPLIT"], _CFG["BK"], _CFG["warps"], _CFG["stages"]
    elif M <= 48:
        BM, SPLIT, BK, warps, stages = 32, 1, 128, 4, 3
    else:
        BM, SPLIT, BK, warps, stages = 64, 1, 128, 4, 3
    while D % (SPLIT * BK):
        if SPLIT > 1:
            SPLIT //= 2
        else:
            BK //= 2
    grid_m = triton.cdiv(M, BM)
    out = torch.empty(M, G * R, dtype=x.dtype, device=x.device)
    part = torch.empty(SPLIT, M, G * R, dtype=torch.float32, device=x.device) if SPLIT > 1 else out
    _wo_a_kernel[(G * R // BN, SPLIT, grid_m)](
        x, w_u8, scale, out, part, M, G, R, D, D // SPLIT, BM=BM, BN=BN, SPLIT=SPLIT, BK=BK,
        num_warps=warps, num_stages=stages,
    )
    if SPLIT > 1:
        _reduce[(triton.cdiv(M * G * R, 1024),)](part, out, M * G * R, SPLIT=SPLIT, BLOCK=1024)
    return out
