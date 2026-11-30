#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Track 2 small-SM MXFP8 decode validation.

CPU-only modes (no torch import):
  selftest PLANS.csv [--m128 1] [--tune 1]
        Compare this script's plan replica with the C++ dispatch test's plan dump
        (T2_PLAN_DUMP). Last line: SELFTEST: PASS / FAIL.
  plans [--sm 108] [--m128 1] [--tune 1]
        Print base -> Track 2 (cfg/split) for every V4.1 shape and M.

GPU modes (run inside hdlab:v8 with exactly one GPU visible, e.g. --gpus device=3):
  dispatch   prod dispatch == expected plan: kernel name + grid (profiler) and bitwise output
  fallback   re-runs `dispatch --expect base` in a child with HDLAB_MXFP8_SMALL_SM_M128=0
  parity     max |out - ref| / max |ref| < 2e-2, ref = FP32 matmul of the dequantized weights
  time       CUDA Graph paired timing, base plan (cfg replay) vs prod dispatch, per (shape, M)
  pass       40-layer verify pass replay (40 x 5 projections + 8 indexer + 2 Engram)
  all        dispatch + fallback + parity + time + pass
Common GPU options: --lib PATH (Track 2 libsm80_kernels.so), --out DIR, --trials T, --quick.
The library reads HDLAB_MXFP8_* once per process; this script mirrors the same flags.
"""
import argparse
import csv
import hashlib
import json
import math
import os
import random
import statistics
import subprocess
import sys
import tempfile
import time

# ----------------------------------------------------------------------------------------
# Plan replica: mxfp8_sm80.cu decode_gemm() with HDLAB_MXFP8_ASYM_WAVE=0.
# ----------------------------------------------------------------------------------------
CAPTURE_SIZES = [1, 2, 4, 6, 8, 16, 24, 32, 40, 48, 56, 64, 72, 80, 88, 96, 104, 112, 120, 128,
                 136, 144, 152, 160, 168, 176, 184, 192]
SHAPES = {  # name -> (N, K)
    "1792x5120": (1792, 5120), "8192x1280": (8192, 1280), "5120x2048": (5120, 2048),
    "1152x5120": (1152, 5120), "5120x576": (5120, 576), "4096x1280": (4096, 1280),
    "25600x6144": (25600, 6144), "5120x15360": (5120, 15360),
}
GRAPH_SHAPES = [s for s in SHAPES if s != "5120x15360"]
DSPARK = "5120x15360"
# DSpark runs eagerly, so M is not limited to capture sizes.
DSPARK_MS = [1, 4, 6, 8, 9, 12, 16, 17, 24, 32, 33, 40, 48, 49, 56, 64, 65, 72, 80, 96, 97, 104, 112,
             120, 128, 129, 144, 160, 161, 176, 192]

STAGED = {0: (16, 64), 1: (16, 64), 2: (16, 128), 3: (32, 64), 4: (32, 128), 5: (48, 64), 6: (48, 128),
          7: (48, 128), 8: (64, 128), 9: (64, 128), 10: (64, 128), 11: (96, 128), 12: (64, 64),
          13: (64, 256), 14: (16, 32), 15: (32, 32), 16: (48, 32), 23: (96, 128), 24: (48, 64),
          25: (32, 64), 26: (48, 64)}
FIXED = {28: (16, 256), 30: (48, 128), 31: (80, 64), 32: (96, 128), 33: (64, 64), 34: (48, 64),
         35: (80, 64), 36: (48, 64), 37: (32, 128), 38: (64, 128), 39: (48, 64), 40: (32, 128),
         41: (48, 64), 42: (32, 128), 43: (64, 128)}
DIRECT = {17: (8, 32), 18: (8, 32), 19: (8, 64), 20: (8, 64), 21: (16, 64), 22: (32, 32)}  # (BM, BN)
ENGRAM_M8 = {27, 29}

# Pre-change tuned_shapes: (K, N) -> (by_m[8] of (cfg, split, workspace_free_cfg), small_sm[3] or None)
TUNED = {
    (5120, 1792): ([(18, 8, 18), (1, 8, 18), (25, 8, 15), (24, 4, 22), (7, 8, 3), (7, 8, 3), (7, 4, 26),
                    (7, 4, 26)], [(24, 3, 22), (4, 4, 3), (7, 3, 26)]),
    (1280, 8192): ([(18, 1, 18), (0, 1, 0), (3, 1, 3), (34, 1, 34), (35, 1, 35), (34, 1, 34), (35, 1, 35),
                    (34, 1, 34)], None),
    (2048, 5120): ([(17, 4, 18), (2, 3, 0), (4, 3, 3), (36, 1, 36), (37, 1, 37), (37, 1, 37), (38, 1, 38),
                    (38, 1, 38)], [(36, 1, 36)] * 3),
    (5120, 1152): ([(17, 16, 18), (1, 12, 18), (3, 8, 15), (24, 6, 22), (24, 3, 3), (24, 3, 3), (9, 4, 3),
                    (9, 4, 3)], None),
    (576, 5120): ([(0, 1, 0), (0, 1, 0), (3, 1, 3), (39, 1, 39), (40, 1, 40), (40, 1, 40), (39, 1, 39),
                   (39, 1, 39)], [(39, 1, 39)] * 3),
    (1280, 4096): ([(17, 4, 18), (18, 1, 18), (4, 4, 21), (41, 1, 41), (42, 1, 42), (42, 1, 42), (43, 1, 43),
                    (43, 1, 43)], None),
    (6144, 25600): ([(27, 1, 27), (28, 1, 28), (29, 1, 29), (30, 1, 30), (31, 1, 31), (32, 1, 32),
                     (31, 1, 31), (33, 1, 33)], None),
}

# Track 2 rows: (N, K, m_lo, m_hi, cfg, split, workspace_free_cfg, tune, measured_m, replaced, us_at_measured_m)
# Deltas are paired per-call microseconds measured at measured_m on 108 SMs.
ROWS = [
    (1792, 5120, 97, 128, 7, 5, 26, False, 128, "7/3", -9.64),
    (8192, 1280, 97, 128, 34, 1, 34, False, 128, "35/1", -2.39),
    (5120, 2048, 97, 128, 38, 1, 38, False, 128, "36/1", -2.82),
    (1152, 5120, 97, 128, 7, 4, 3, False, 128, "9/4", -3.80),
    (4096, 1280, 97, 128, 41, 1, 41, False, 128, "43/1", -3.29),
    (25600, 6144, 97, 128, 33, 1, 33, False, 128, "31/1", -61.18),
    (5120, 15360, 1, 8, 17, 6, 2, False, 6, "2/6", -23.17),
    (5120, 15360, 9, 16, 21, 4, 2, False, 16, "2/6", -26.11),
    (5120, 15360, 33, 48, 7, 5, 7, False, 48, "7/6", -33.28),
    (5120, 15360, 65, 96, 11, 5, 9, False, 96, "9/3", -96.77),
    (5120, 15360, 97, 128, 8, 4, 9, False, 128, "9/3", -78.72),
    (5120, 15360, 129, 160, 8, 8, 9, False, 160, "9/2", -113.79),
    (5120, 15360, 161, 192, 11, 4, 9, False, 192, "9/2", -121.09),
    (1792, 5120, 1, 8, 17, 8, 18, True, 6, "18/8", -2.05),
    (1792, 5120, 9, 16, 1, 6, 18, True, 16, "1/8", -2.90),
    (1792, 5120, 145, 160, 4, 3, 26, True, 160, "7/3", -2.56),
    (8192, 1280, 9, 16, 2, 1, 2, True, 16, "0/1", -1.75),
    (4096, 1280, 9, 16, 0, 1, 0, True, 16, "18/1", -1.92),
    (25600, 6144, 161, 192, 32, 1, 32, True, 192, "33/1", -30.85),
]


def cdiv(a, b):
    return -(-a // b)


def env_default_on(name):
    value = os.environ.get(name)
    return value is None or value != "0"


def ws_bound(m, pn):
    """compute_workspace_bytes(m, pn) - MAX_COUNTER_BYTES."""
    padded_m = cdiv(m, 256) * 256
    per_col = 16 * padded_m * 4
    cap = 64 << 20
    return cap if pn > cap // per_col else pn * per_col


def bounded_splits(ws, requested, k_units, tiles, tile_floats, m, pn):
    if not ws or requested <= 1 or tiles > 16384:
        return 1
    return max(1, min(requested, k_units, ws_bound(m, pn) // (tiles * tile_floats * 4)))


def choose_split_k(tiles, k_tiles, sm, min_kt):
    if k_tiles <= min_kt:
        return 1
    target = 2 * sm
    if tiles >= target:
        return 1
    sk = cdiv(target, tiles)
    max_sk = k_tiles // min_kt
    sk = max(1, min(sk, max_sk))
    if sk > 1 and k_tiles % sk:
        for d in (1, 2):
            if sk + d <= max_sk and k_tiles % (sk + d) == 0:
                sk += d
                break
            if sk - d >= 2 and k_tiles % (sk - d) == 0:
                sk -= d
                break
    return sk


def eff_split(cfg, split, m, pn, pk, ws):
    """Split that dispatch_decode_cfg() launches for (cfg, split)."""
    if cfg in FIXED or cfg in ENGRAM_M8:
        return 1
    if cfg in DIRECT:
        bm, bn = DIRECT[cfg]
        return bounded_splits(ws, split, pk // 32, cdiv(m, bm) * (pn // bn), bm * bn, m, pn)
    bm, bn = STAGED[cfg]
    return bounded_splits(ws, split, pk // 64, cdiv(m, bm) * cdiv(pn, bn), bm * bn, m, pn)


def generic_plan(m, pn, pk, sm, ws):
    n128 = pn % 128 == 0
    if not ws and pn <= 2048 and pk >= 4096 and m <= 48:
        return (14 if m <= 16 else 15 if m <= 32 else 16), 1
    if m <= 16:
        cfg, min_kt = (2 if n128 else 0), 3
    elif m <= 32:
        cfg, min_kt = 3, 4
    elif m <= 48:
        cfg, min_kt = (7 if n128 and (pn >> 7) >= 32 else 5), 4
    else:
        cfg, min_kt = (9 if n128 else 12), 4
    bm, bn = STAGED[cfg]
    tiles = cdiv(m, bm) * cdiv(pn, bn)
    split = choose_split_k(tiles, pk // 64, sm, min_kt)
    return cfg, bounded_splits(ws, split, pk // 64, tiles, bm * bn, m, pn)


def find_row(n, k, m):
    for row in ROWS:
        if row[0] == n and row[1] == k and row[2] <= m <= row[3]:
            return row
    return None


def tuned_plan(m, n, k, sm, track2, rows_on, tune_on):
    if m <= 0 or m > 192:
        return None
    if track2 and rows_on and sm in (108, 110):
        row = find_row(n, k, m)
        if row is not None and (tune_on or not row[7]):
            return row[4], row[5], row[6]
    entry = TUNED.get((k, n))
    if entry is None:
        return None
    by_m, small = entry
    if sm < 120 and m > 32 and small:
        return small[0 if m <= 48 else 1 if m <= 96 else 2]
    bucket = (0 if m <= 8 else 1 if m <= 16 else 2 if m <= 32 else 3 if m <= 48 else
              4 if m <= 80 else 5 if m <= 96 else 6 if m <= 160 else 7)
    return by_m[bucket]


def plan(m, n, k, sm, ws=True, track2=True, rows_on=True, tune_on=True, replicated=False):
    """(cfg, split) that sm80_mxfp8_decode_gemm launches for an unpadded N x K weight."""
    s = 128 if replicated else sm
    if s >= 100:
        p = tuned_plan(m, n, k, s, track2, rows_on, tune_on)
        if p is not None:
            cfg = p[0] if ws else p[2]
            return cfg, eff_split(cfg, p[1] if ws else 1, m, n, k, ws)
    return generic_plan(m, n, k, s, ws)


def plan_str(p):
    return f"{p[0]}/{p[1]}"


# ----------------------------------------------------------------------------------------
# CPU-only modes
# ----------------------------------------------------------------------------------------
def mode_selftest(args):
    rows = list(csv.DictReader(open(args.plans_csv)))
    bad = 0
    for r in rows:
        sm, n, k, m, ws = (int(r[x]) for x in ("sm", "n", "k", "m", "ws"))
        base = plan_str(plan(m, n, k, sm, ws=bool(ws), track2=False))
        new = plan_str(plan(m, n, k, sm, ws=bool(ws), track2=True, rows_on=bool(args.m128),
                            tune_on=bool(args.m128) and bool(args.tune)))
        if base != r["base"] or new != r["new"]:
            bad += 1
            if bad <= 20:
                print(f"MISMATCH sm={sm} {n}x{k} M={m} ws={ws}: dispatcher {r['base']} -> {r['new']}, "
                      f"replica {base} -> {new}")
    print(f"compared {len(rows)} (sm, shape, M, workspace) plans, mismatches {bad}")
    print("SELFTEST: PASS" if bad == 0 and rows else "SELFTEST: FAIL")
    return 0 if bad == 0 and rows else 1


def mode_plans(args):
    rows_on = bool(args.m128)
    tune_on = rows_on and bool(args.tune)
    ms = sorted(set(CAPTURE_SIZES) | set(DSPARK_MS))
    for name, (n, k) in SHAPES.items():
        cells = []
        for m in ms:
            b = plan(m, n, k, args.sm, track2=False)
            t = plan(m, n, k, args.sm, rows_on=rows_on, tune_on=tune_on)
            cells.append(f"{m}:{plan_str(b)}" + (f"->{plan_str(t)}*" if t != b else ""))
        print(f"sm={args.sm} {name:11} " + " ".join(cells))
    return 0


# ----------------------------------------------------------------------------------------
# GPU harness
# ----------------------------------------------------------------------------------------
class Gpu:
    def __init__(self, args):
        import ctypes
        import torch
        torch.set_float32_matmul_precision("highest")
        self.torch = torch
        self.args = args
        if os.environ.get("HDLAB_MXFP8_ASYM_WAVE") == "1":
            raise SystemExit("HDLAB_MXFP8_ASYM_WAVE=1 changes plans; run with the default 0")
        if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
            raise SystemExit("expose exactly one GPU to this process (docker --gpus device=N)")
        self.lib = ctypes.CDLL(args.lib)
        P, I = ctypes.c_void_p, ctypes.c_int
        for f in ("sm80_mxfp8_decode_gemm", "sm80_mxfp8_decode_gemm_replicated"):
            getattr(self.lib, f).argtypes = [P, P, P, P, P, P, I, I, I, I, I, P]
            getattr(self.lib, f).restype = I
        self.lib.sm80_mxfp8_decode_gemm_cfg.argtypes = [P, P, P, P, P, P, I, I, I, I, I, I, I, P]
        self.lib.sm80_mxfp8_decode_gemm_cfg.restype = I
        self.lib.sm80_mxfp8_decode_workspace_bytes.argtypes = [I, I]
        self.lib.sm80_mxfp8_decode_workspace_bytes.restype = ctypes.c_size_t
        self.lib.sm80_marlin_mxfp8_unrepack_dequant_bf16.argtypes = [P, P, P, I, I, I, I, P]
        self.lib.sm80_marlin_mxfp8_unrepack_dequant_bf16.restype = I
        props = torch.cuda.get_device_properties(0)
        self.sm = props.multi_processor_count
        self.gpu_name = props.name
        self.rows_on = env_default_on("HDLAB_MXFP8_SMALL_SM_M128")
        self.tune_on = self.rows_on and env_default_on("HDLAB_MXFP8_SMALL_SM_TUNE")
        ws_bytes = int(self.lib.sm80_mxfp8_decode_workspace_bytes(192, 25600))
        self.ws = torch.zeros(ws_bytes, dtype=torch.uint8, device="cuda")  # counters must start at zero
        gen = torch.Generator(device="cuda").manual_seed(1234)
        self.a = (torch.randn(256 * 15360, device="cuda", dtype=torch.bfloat16, generator=gen) * 0.5)
        self.out = torch.empty(256 * 25600, device="cuda", dtype=torch.bfloat16)
        self.weights = {}

    def info(self):
        h = hashlib.sha256(open(self.args.lib, "rb").read()).hexdigest()
        return {"gpu": self.gpu_name, "sm": self.sm, "lib": self.args.lib, "lib_sha256": h,
                "HDLAB_MXFP8_SMALL_SM_M128": os.environ.get("HDLAB_MXFP8_SMALL_SM_M128", "(unset)"),
                "HDLAB_MXFP8_SMALL_SM_TUNE": os.environ.get("HDLAB_MXFP8_SMALL_SM_TUNE", "(unset)"),
                "HDLAB_MXFP8_ASYM_WAVE": os.environ.get("HDLAB_MXFP8_ASYM_WAVE", "(unset)"),
                "rows_on": self.rows_on, "tune_on": self.tune_on, "torch": self.torch.__version__}

    def shape(self, name, copies):
        key = (name, copies)
        if key not in self.weights:
            torch = self.torch
            n, k = SHAPES[name]
            gen = torch.Generator(device="cuda").manual_seed(n * 7 + k)
            w = [torch.randint(8, 72, (k * n,), device="cuda", dtype=torch.uint8, generator=gen) for _ in range(copies)]
            s = [torch.randint(122, 127, (k // 32 * n,), device="cuda", dtype=torch.uint8, generator=gen)
                 for _ in range(copies)]
            self.weights[key] = (w, s)  # all sets together stay below 5 GB
        return self.weights[key]

    def expected(self, name, m, expect):
        n, k = SHAPES[name]
        base = plan(m, n, k, self.sm, track2=False)
        if expect == "base":
            return base, base
        return base, plan(m, n, k, self.sm, rows_on=self.rows_on, tune_on=self.tune_on)

    def call(self, kind, name, i, m, p=None, out=None, copies=1):
        n, k = SHAPES[name]
        w, s = self.shape(name, copies)
        stream = self.torch.cuda.current_stream().cuda_stream
        o = (out if out is not None else self.out).data_ptr()
        argv = (self.a.data_ptr(), w[i].data_ptr(), s[i].data_ptr(), None, o, self.ws.data_ptr(), m, n, k, n, k)
        if kind == "prod":
            rc = self.lib.sm80_mxfp8_decode_gemm(*argv, stream)
        elif kind == "replicated":
            rc = self.lib.sm80_mxfp8_decode_gemm_replicated(*argv, stream)
        else:
            rc = self.lib.sm80_mxfp8_decode_gemm_cfg(*argv, p[0], p[1], stream)
        if rc:
            raise RuntimeError(f"{kind} {name} M={m} plan={p} rc={rc}")
        return rc

    def run_out(self, kind, name, m, p=None):
        n, _ = SHAPES[name]
        o = self.torch.full((m * n,), float("nan"), device="cuda", dtype=self.torch.bfloat16)
        self.call(kind, name, 0, m, p, out=o)
        self.torch.cuda.synchronize()
        return o

    def kernel_signatures(self, fns):
        """Kernel (name, grid, block) launched by each fn, from the CUDA profiler trace."""
        torch = self.torch
        try:
            from torch.profiler import ProfilerActivity, profile
            torch.cuda.synchronize()
            with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
                for fn in fns:
                    fn()
                torch.cuda.synchronize()
            fd, path = tempfile.mkstemp(suffix=".json")
            os.close(fd)
            prof.export_chrome_trace(path)
            events = json.load(open(path)).get("traceEvents", [])
            os.unlink(path)
        except Exception as exc:
            print("profiler unavailable:", exc)
            return None
        kernels = sorted((e for e in events if e.get("cat") == "kernel"), key=lambda e: e.get("ts", 0))
        sigs = [(e.get("name"), tuple(e.get("args", {}).get("grid", [])), tuple(e.get("args", {}).get("block", [])))
                for e in kernels]
        return sigs if len(sigs) == len(fns) and all(name and grid and block for name, grid, block in sigs) else None

    def capture(self, fn):
        torch = self.torch
        side = torch.cuda.Stream()
        side.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(side):
            fn()
            fn()
        torch.cuda.current_stream().wait_stream(side)
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            fn()
        torch.cuda.synchronize()
        return graph

    def time_graphs(self, graphs, trials, reps, seed, warm_s):
        """graphs: label -> (graph, calls). Returns label -> list of per-call microseconds."""
        torch = self.torch
        labels = list(graphs)
        end = time.time() + warm_s  # ramp the clock before timing
        while time.time() < end:
            for label in labels:
                graphs[label][0].replay()
            torch.cuda.synchronize()
        rnd = random.Random(seed)
        res = {label: [] for label in labels}
        for _ in range(trials):
            rnd.shuffle(labels)
            evs = []
            for label in labels:
                a = torch.cuda.Event(enable_timing=True)
                b = torch.cuda.Event(enable_timing=True)
                a.record()
                for _ in range(reps):
                    graphs[label][0].replay()
                b.record()
                evs.append((label, a, b))
            torch.cuda.synchronize()
            for label, a, b in evs:
                res[label].append(a.elapsed_time(b) * 1000.0 / (reps * graphs[label][1]))
        return res


def probes(quick):
    graph_ms = [6, 8, 16, 96, 104, 112, 120, 128, 136, 152, 160, 168, 192] if quick else CAPTURE_SIZES
    out = [(name, m) for name in GRAPH_SHAPES for m in graph_ms]
    out += [(DSPARK, m) for m in ([6, 16, 48, 96, 104, 128, 144, 160, 176, 192] if quick else DSPARK_MS)]
    return out


def paired(res, label, ref):
    d = sorted(a - b for a, b in zip(res[label], res[ref]))
    return statistics.median(d), d[len(d) // 4], d[(3 * len(d)) // 4]


def write_csv(path, header, rows):
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)


def mode_dispatch(g, args, expect, tag):
    torch = g.torch
    rows, bad, profiled = [], 0, 0
    for name, m in probes(args.quick):
        base, want = g.expected(name, m, expect)
        n, k = SHAPES[name]
        common = plan(m, n, k, g.sm, replicated=True)
        outs = {x: torch.full((m * n,), float("nan"), device="cuda", dtype=torch.bfloat16) for x in ("prod", "want", "replicated", "common")}
        fns = [lambda: g.call("prod", name, 0, m, out=outs["prod"]),
               lambda: g.call("cfg", name, 0, m, want, out=outs["want"]),
               lambda: g.call("replicated", name, 0, m, out=outs["replicated"]),
               lambda: g.call("cfg", name, 0, m, common, out=outs["common"])]
        # Allocate and initialize the packed weights before counting decode launches.
        g.shape(name, 1)
        sigs = g.kernel_signatures(fns)
        if sigs is None:
            sig_ok = False
        else:
            profiled += 1
            sig_ok = sigs[0] == sigs[1] and sigs[2] == sigs[3]
        bit_ok = torch.equal(outs["prod"], outs["want"]) and torch.equal(outs["replicated"], outs["common"])
        ok = bit_ok and sig_ok
        bad += not ok
        rows.append([tag, name, m, plan_str(base), plan_str(want), want != base, sig_ok, bit_ok,
                     sigs[0][0] if sigs else "", sigs[0][1] if sigs else "", ok])
    write_csv(os.path.join(args.out, f"dispatch_{tag}.csv"),
              ["tag", "shape", "M", "base", "expected", "changed", "kernel_grid_match", "bitwise_match",
               "prod_kernel", "prod_grid", "ok"], rows)
    print(f"dispatch[{tag}]: {len(rows)} probes, {sum(r[5] for r in rows)} changed plans, "
          f"{profiled} profiled, {bad} mismatches")
    return bad


def mode_fallback(args, tune_only=False):
    env = dict(os.environ, HDLAB_MXFP8_SMALL_SM_M128="1" if tune_only else "0",
               HDLAB_MXFP8_SMALL_SM_TUNE="0" if tune_only else "1")
    cmd = [sys.executable, os.path.abspath(__file__), "dispatch", "--expect", "new" if tune_only else "base", "--lib", args.lib,
           "--out", args.out] + (["--quick"] if args.quick else [])
    print("Checking partial rollback" if tune_only else "Checking full rollback", flush=True)
    return subprocess.call(cmd, env=env)


def mode_parity(g, args):
    torch = g.torch
    rows, bad = [], 0
    for name, m in probes(args.quick):
        base, want = g.expected(name, m, "new")
        if want == base and m not in (6, 16, 128, 160, 192):
            continue
        n, k = SHAPES[name]
        w, s = g.shape(name, 1)
        wbf = torch.full((n * k,), float("nan"), device="cuda", dtype=torch.bfloat16)
        rc = g.lib.sm80_marlin_mxfp8_unrepack_dequant_bf16(w[0].data_ptr(), s[0].data_ptr(), wbf.data_ptr(), n, k, n,
                                                          k, torch.cuda.current_stream().cuda_stream)
        if rc:
            raise RuntimeError(f"dequant rc={rc}")
        ref = g.a[: m * k].view(m, k).float() @ wbf.view(n, k).float().t()
        scale = ref.abs().max().item() or math.nan
        o_new = g.run_out("prod", name, m).view(m, n).float()
        o_base = g.run_out("cfg", name, m, base).view(m, n).float()
        e_new = (o_new - ref).abs().max().item() / scale
        e_base = (o_base - ref).abs().max().item() / scale
        e_nb = (o_new - o_base).abs().max().item() / (o_base.abs().max().item() or math.nan)
        ok = all(math.isfinite(e) and e < 2e-2 for e in (e_base, e_new, e_nb))
        bad += not ok
        rows.append([name, m, plan_str(base), plan_str(want), f"{e_new:.3e}", f"{e_base:.3e}", f"{e_nb:.3e}", ok])
    write_csv(os.path.join(args.out, "parity.csv"),
              ["shape", "M", "base", "new", "relerr_new_vs_ref", "relerr_base_vs_ref", "relerr_new_vs_base", "ok"],
              rows)
    print(f"parity: {len(rows)} probes, {bad} over 2e-2")
    return bad


def nreps(name):
    n, k = SHAPES[name]
    return 4 if n * k > 40e6 else 12


def mode_time(g, args):
    rows = []
    bad = 0
    for name, m in probes(args.quick):
        base, want = g.expected(name, m, "new")
        copies = nreps(name)
        g.shape(name, copies)

        def make(kind, p, name=name, m=m, copies=copies):
            def fn():
                for i in range(copies):
                    g.call(kind, name, i, m, p, copies=copies)
            return fn
        graphs = {"base": (g.capture(make("cfg", base)), copies), "new": (g.capture(make("prod", None)), copies)}
        res = g.time_graphs(graphs, args.trials, 2, seed=m * 1000 + SHAPES[name][0], warm_s=args.warm)
        med, lo, hi = paired(res, "new", "base")
        if want != base and (not math.isfinite(med) or med >= 0):
            bad += 1
        rows.append([name, m, plan_str(base), plan_str(want), want != base, round(statistics.median(res["base"]), 3),
                     round(statistics.median(res["new"]), 3), round(med, 3), round(lo, 3), round(hi, 3)])
        print(f"time {name:11} M={m:<3} base {plan_str(base):6} {rows[-1][5]:9.2f} us  new {plan_str(want):6} "
              f"{rows[-1][6]:9.2f} us  delta {med:+8.2f} [{lo:+.2f}, {hi:+.2f}]", flush=True)
        del graphs
    write_csv(os.path.join(args.out, "time.csv"),
              ["shape", "M", "base", "new", "changed", "base_us", "new_us", "paired_delta_us", "delta_q1", "delta_q3"],
              rows)
    return bad


def mode_pass(g, args):
    """One verify pass: 40 layers x 5 projections + 8 indexer wq_b + 2 Engram, distinct weights."""
    layer = ["1792x5120", "8192x1280", "5120x2048", "1152x5120", "5120x576"]
    seq = []
    for L in range(40):
        seq += [(s, L) for s in layer]
        if L in (2, 8, 14, 20, 24, 28, 32, 36):
            seq.append(("4096x1280", L))
        if L in (1, 14):
            seq.append(("25600x6144", L))
    counts = {}
    idx = []
    for s, _ in seq:
        idx.append((s, counts.get(s, 0)))
        counts[s] = counts.get(s, 0) + 1
    for s, c in counts.items():
        g.shape(s, c)
    rows = []
    for m in [6, 16, 96, 104, 112, 120, 128, 136, 160, 192]:
        def make(policy, m=m):
            def fn():
                for s, i in idx:
                    n, k = SHAPES[s]
                    if policy == "base":
                        g.call("cfg", s, i, m, plan(m, n, k, g.sm, track2=False), copies=counts[s])
                    else:
                        g.call("prod", s, i, m, copies=counts[s])
            return fn
        graphs = {"base": (g.capture(make("base")), 1), "new": (g.capture(make("new")), 1)}
        res = g.time_graphs(graphs, args.pass_trials, 1, seed=m, warm_s=args.warm)
        med, lo, hi = paired(res, "new", "base")
        rows.append([m, round(statistics.median(res["base"]), 1), round(statistics.median(res["new"]), 1),
                     round(med, 1), round(lo, 1), round(hi, 1)])
        print(f"pass M={m:<3} base {rows[-1][1]:9.1f} us  new {rows[-1][2]:9.1f} us  delta {med:+8.1f} "
              f"[{lo:+.1f}, {hi:+.1f}]", flush=True)
        del graphs
    write_csv(os.path.join(args.out, "pass.csv"),
              ["M", "base_pass_us", "new_pass_us", "paired_delta_us", "delta_q1", "delta_q3"], rows)
    return 0


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mode", choices=["selftest", "plans", "dispatch", "fallback", "parity", "time", "pass", "all"])
    ap.add_argument("plans_csv", nargs="?")
    ap.add_argument("--m128", type=int, default=1)
    ap.add_argument("--tune", type=int, default=1)
    ap.add_argument("--sm", type=int, default=108)
    ap.add_argument("--lib", default="/opt/sm80-kernels/libsm80_kernels.so")
    ap.add_argument("--out", default="t2_bench_out")
    ap.add_argument("--expect", choices=["new", "base"], default="new")
    ap.add_argument("--trials", type=int, default=31)
    ap.add_argument("--pass-trials", type=int, default=21)
    ap.add_argument("--warm", type=float, default=1.5, help="seconds of graph replay before each timing group")
    ap.add_argument("--quick", action="store_true")
    args = ap.parse_args()
    if args.mode == "selftest":
        if not args.plans_csv:
            ap.error("selftest needs the plan dump CSV")
        return mode_selftest(args)
    if args.mode == "plans":
        return mode_plans(args)
    if args.mode == "fallback":
        os.makedirs(args.out, exist_ok=True)
        return mode_fallback(args)

    os.makedirs(args.out, exist_ok=True)
    g = Gpu(args)
    info = g.info()
    print(json.dumps(info, indent=1))
    if g.sm >= 120:
        print("note: SM count >= 120, so every expected plan equals the pre-change plan on this GPU")
    if args.mode == "all" and (g.sm not in (108, 110) or not g.tune_on):
        raise SystemExit("full validation requires 108 or 110 SMs and both Track 2 flags enabled")
    rc = 0
    if args.mode in ("dispatch", "all"):
        tag = "fallback" if args.expect == "base" else "new" if g.tune_on else "core_only"
        rc |= mode_dispatch(g, args, args.expect, tag) != 0
    if args.mode == "all":
        rc |= mode_fallback(args) != 0
        rc |= mode_fallback(args, tune_only=True) != 0
    if args.mode in ("parity", "all"):
        rc |= mode_parity(g, args) != 0
    if not rc and args.mode in ("time", "all"):
        rc |= mode_time(g, args) != 0
    if not rc and args.mode in ("pass", "all"):
        rc |= mode_pass(g, args) != 0
    scope = tag if args.mode == "dispatch" else args.mode
    with open(os.path.join(args.out, f"summary_{scope}.json"), "w") as summary:
        json.dump(dict(info, rc=rc, mode=args.mode, quick=args.quick), summary, indent=1)
    print(scope, "quick" if args.quick else "full", "RESULT:", "PASS" if rc == 0 else "FAIL")
    return rc


if __name__ == "__main__":
    sys.exit(main())
