#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Track 3 (v82/t3-butterfly) verification + latency bench for the opt-in 2-hop sentinel
butterfly AllReduce (`pcie_ar_butterfly` in libpcie_ar.so, `Collective.all_reduce_butterfly`).

GPU MODE -- run only when physical GPUs 1-4 are idle (the live server stopped). Example, on the
GPU host, from a checkout of branch v82/t3-butterfly at $WT and this file in $LOGS:

    docker run --rm --gpus '"device=1,2,3,4"' --ipc=host --network=host \
      -e CUDA_DEVICE_ORDER=PCI_BUS_ID -v $WT/extensions/pcie_ar:/src:ro -v $LOGS:/bench \
      --entrypoint bash hdlab:v8 -c 'cp -r /src /tmp/pcie_t3 && make -C /tmp/pcie_t3 >/dev/null && \
      torchrun --nproc_per_node=4 --standalone /bench/bench_t3_butterfly.py --lib /tmp/pcie_t3 \
        --out /bench/bench_t3_result.json'

    Options: --quick (fewer trials), --grids 16x64,8x128,4x256 (latency per geometry),
             --skip-ring (no FlashInfer comparison).

CPU MODE (no GPU, no CUDA call): python3 -I bench_t3_butterfly.py --selfcheck --lib <dir>
    Exhaustive reference-codec check over all 65,536 BF16 patterns, env-gate parsing of the
    pcie_ar.py under test, and the host-only layout export of libpcie_ar.so if present.

What GPU mode checks (every rank runs the identical call sequence; failures are collected and
reported jointly so a failing check never desynchronizes the ranks):
  T1 bit edge cases: all 65,536 BF16 patterns in every rank position, +-0, +-Inf, NaNs
     (0x7FFF, 0xFFFF, 0x7FC0, 0xFFC0), subnormals, max finite -- exact against the closed form
     RN(RN(x0 + x1) + RN(x2 + x3)) and bit-identical on all ranks (NaN lanes compared as NaN)
  T2 consecutive generations: identical input 64x in a row (liveness when nothing changes),
     A/B/A/B alternation, and per-call unique values (a stale packet would be visible)
  T3 M changes every call (1..8) for 240 calls
  T4 interleaving on the same workspace with ce-int8 q8 (M=48), small FP32 AR and, if present,
     the FlashInfer PCIe IPC ring
  T5 eager stream changes on every call (event hand-off), no manual sync
  T6 CUDA graphs: 81-call capture replayed with fresh inputs, eager calls between replays,
     and rejection of a second collective stream in the same capture
  T7 arrival skew (torch.cuda._sleep before the AR on chosen ranks): correctness + tail time
  T8 latency: 81-call graphs x 16 replays, fixed pre-heat, 15 trials, butterfly vs ring,
     interleaved A/B per M, reported as the max over ranks of each rank's per-call time
"""
import argparse
import json
import os
import statistics
import sys
import time

HIDDEN = 5120
SPECIALS = [0x0000, 0x8000, 0xFFFF, 0x7FFF, 0x7F80, 0xFF80, 0x0001, 0x8001, 0x007F, 0x807F,
            0x0080, 0x8080, 0x7F7F, 0xFF7F, 0x3F80, 0xBF80, 0x7FC0, 0xFFC0, 0x7F81, 0xFF81]
GPU0_BUS_ID = 0x25  # physical GPU 0 of the shared server: never benchmark on it


# --------------------------------------------------------------------------- CPU self-check
def selfcheck(lib_dir):
    """CPU only. Mirrors bfly_codec.h on 16-bit lanes and checks the env gate parser."""
    failures = []

    def wire(v):
        return 0x8000 if v == 0xFFFF else (~v) & 0xFFFF

    def r(v):
        return 0x7FFF if v == 0xFFFF else v

    for v in range(0x10000):
        w = wire(v)
        if w == 0:
            failures.append(f"wire lane 0 for {v:#06x}")
        if ((~w) & 0xFFFF) != r(v):
            failures.append(f"decode mismatch for {v:#06x}")
        if v != 0xFFFF and r(v) != v:
            failures.append(f"R changed {v:#06x}")
    print(f"selfcheck: 65,536 lanes encoded, {len(failures)} failures")

    if lib_dir:
        sys.path.insert(0, lib_dir)
        os.environ.setdefault("VLLM_PCIE_AR_LIBRARY", os.path.join(lib_dir, "libpcie_ar.so"))
    try:
        import pcie_ar
    except Exception as error:  # noqa: BLE001
        failures.append(f"pcie_ar import failed: {error}")
        return failures
    cases = [
        ({}, (0, 64, False)),
        ({"HDLAB_PCIE_AR_BUTTERFLY_MAX_ROWS": "0"}, (0, 64, False)),
        ({"HDLAB_PCIE_AR_BUTTERFLY_MAX_ROWS": "6"}, (6, 64, False)),
        ({"HDLAB_PCIE_AR_BUTTERFLY_MAX_ROWS": " 8 "}, (8, 64, False)),
        ({"HDLAB_PCIE_AR_BUTTERFLY_MAX_ROWS": "9"}, (0, 64, True)),
        ({"HDLAB_PCIE_AR_BUTTERFLY_MAX_ROWS": "-1"}, (0, 64, True)),
        ({"HDLAB_PCIE_AR_BUTTERFLY_MAX_ROWS": "six"}, (0, 64, True)),
        ({"HDLAB_PCIE_AR_BUTTERFLY_MAX_ROWS": "6", "HDLAB_PCIE_AR_BUTTERFLY_GRID": "8x128"}, (6, 128, False)),
        ({"HDLAB_PCIE_AR_BUTTERFLY_MAX_ROWS": "6", "HDLAB_PCIE_AR_BUTTERFLY_GRID": "4X256"}, (6, 256, False)),
        ({"HDLAB_PCIE_AR_BUTTERFLY_MAX_ROWS": "6", "HDLAB_PCIE_AR_BUTTERFLY_GRID": "8x256"}, (0, 64, True)),
    ]
    saved = {k: os.environ.get(k) for k in ("HDLAB_PCIE_AR_BUTTERFLY_MAX_ROWS", "HDLAB_PCIE_AR_BUTTERFLY_GRID")}
    for env, (rows, threads, has_problem) in cases:
        for key in saved:
            os.environ.pop(key, None)
        os.environ.update(env)
        got = pcie_ar.butterfly_settings()
        if got[:2] != (rows, threads) or (got[2] is not None) != has_problem:
            failures.append(f"butterfly_settings({env}) = {got}")
    for key, value in saved.items():
        os.environ.pop(key, None)
        if value is not None:
            os.environ[key] = value
    print(f"selfcheck: {len(cases)} env-gate cases checked")
    lib_path = os.environ.get("VLLM_PCIE_AR_LIBRARY", "")
    if lib_path and os.path.exists(lib_path):
        import ctypes
        lib = pcie_ar.library()
        if hasattr(lib, "pcie_ar_butterfly_layout"):
            out = (ctypes.c_longlong * 7)()
            if lib.pcie_ar_butterfly_layout(out, 7) != 0:
                failures.append("pcie_ar_butterfly_layout failed")
            layout = list(out)
            print("selfcheck: layout [max_rows, max_ctas, threads, slot_off, slot_bytes, "
                  f"epoch_off, workspace] = {layout}; "
                  f"pcie_workspace_bytes = {lib.pcie_workspace_bytes()}")
            if layout[6] != lib.pcie_workspace_bytes() or layout[4] != 2 * 2 * 8 * 640 * 16 \
                    or layout[3] % 128 or layout[5] % 128:
                failures.append(f"unexpected layout {layout}")
        else:
            failures.append("libpcie_ar.so lacks pcie_ar_butterfly_layout")
    else:
        failures.append(f"missing library {lib_path!r}")
    return failures


# --------------------------------------------------------------------------- GPU helpers
def visible_pci_buses(torch):
    """Use CUDA ordinals, including CUDA_VISIBLE_DEVICES remapping inside the container."""
    import ctypes
    runtime = ctypes.CDLL("libcudart.so.13")
    buses = []
    for device in range(torch.cuda.device_count()):
        name = ctypes.create_string_buffer(32)
        if runtime.cudaDeviceGetPCIBusId(name, len(name), device):
            raise RuntimeError(f"cannot identify visible GPU {device}")
        buses.append(int(name.value.decode().split(":")[-2], 16))
    return buses


def main_gpu(args):
    import torch
    import torch.distributed as dist

    rank = int(os.environ["RANK"])
    world = int(os.environ["WORLD_SIZE"])
    local = int(os.environ.get("LOCAL_RANK", rank))
    if world != 4 or torch.cuda.device_count() != 4:
        raise SystemExit(f"needs exactly 4 ranks and 4 visible GPUs (world={world}, "
                         f"visible={torch.cuda.device_count()})")
    buses = visible_pci_buses(torch)
    if GPU0_BUS_ID in buses and os.environ.get("BENCH_T3_ALLOW_ANY_GPU") != "1":
        raise SystemExit(f"visible GPUs {[hex(b) for b in buses]} include physical GPU 0; refusing")
    torch.cuda.set_device(local)
    dev = torch.device("cuda", local)
    free, total = torch.cuda.mem_get_info(dev)
    if free < 0.9 * total and os.environ.get("BENCH_T3_FORCE") != "1":
        raise SystemExit(f"rank {rank}: GPU busy ({(total - free) / 2**30:.1f} GiB in use); "
                         "stop the server first or set BENCH_T3_FORCE=1")

    sys.path.insert(0, args.lib)
    os.environ["VLLM_PCIE_AR_LIBRARY"] = os.path.join(args.lib, "libpcie_ar.so")
    dist.init_process_group(backend="gloo")
    cpu_group = dist.group.WORLD
    nccl_group = dist.new_group(backend="nccl")
    import pcie_ar

    failures = []   # (test, detail) -- appended identically on every rank by construction
    results = {"rank": rank, "device": torch.cuda.get_device_name(dev),
               "sms": torch.cuda.get_device_properties(dev).multi_processor_count}

    def note(test, ok, detail=""):
        if not ok:
            failures.append((test, detail))

    def gen_input(case, r, rows, mode="rand"):
        # Use CPU generator so heterogeneous SM-count GPUs produce identical streams.
        g = torch.Generator(device="cpu")
        g.manual_seed(1_000_003 * case + 7919 * r + rows)
        n = rows * HIDDEN
        if mode == "rand":
            x = (torch.randn(n, generator=g, dtype=torch.float32) * 4).to(torch.bfloat16)
            return x.to(dev).view(rows, HIDDEN)
        bits = torch.randint(0, 0x10000, (n,), generator=g, dtype=torch.int32).to(dev)
        pick = torch.randint(0, len(SPECIALS), (n,), generator=g).to(dev)
        special = torch.tensor(SPECIALS, device=dev, dtype=torch.int32)[pick]
        use = (torch.rand(n, generator=g) < 0.5).to(dev)
        bits = torch.where(use, special, bits)
        return to_bf16(bits).view(rows, HIDDEN)

    def to_bf16(bits_i32):  # 16-bit patterns held in int32 -> BF16 with exactly those bits
        signed = ((bits_i32 & 0xFFFF) ^ 0x8000) - 0x8000
        return signed.to(torch.int16).view(torch.bfloat16)

    nan_bits = torch.tensor(0x7FFF, dtype=torch.int16, device=dev)

    def canonical(x):  # R(): 0xFFFF -> 0x7FFF
        b = x.view(torch.int16)
        return torch.where(b == -1, nan_bits, b).view(torch.bfloat16)

    def add_rn(a, b):  # FP32 sum, one RNE rounding, NaN -> 0x7FFF
        s = a.float() + b.float()
        out = s.to(torch.bfloat16).view(torch.int16)
        return torch.where(torch.isnan(s), nan_bits, out).view(torch.bfloat16)

    def closed_form(xs):
        p01 = add_rn(canonical(xs[0]), canonical(xs[1]))
        p23 = add_rn(canonical(xs[2]), canonical(xs[3]))
        return add_rn(canonical(p01), canonical(p23))

    def same_bits(a, b):
        return bool(torch.equal(a.view(torch.int16), b.view(torch.int16)))

    def cross_rank_equal(tag, tensor):
        bits = tensor.view(torch.int16).cpu().numpy().tobytes()
        values = [None] * world
        dist.all_gather_object(values, bits, group=cpu_group)
        note(tag, all(value == values[0] for value in values), "rank outputs differ")

    os.environ["HDLAB_PCIE_AR_BUTTERFLY_MAX_ROWS"] = "8"
    grids = [g.strip() for g in args.grids.split(",") if g.strip()]
    os.environ["HDLAB_PCIE_AR_BUTTERFLY_GRID"] = grids[0]
    coll = pcie_ar.Collective(cpu_group, dev, "ce-int8", min_bytes=24 * HIDDEN * 2,
                              max_bytes=3072 * HIDDEN * 2)
    results["butterfly_status"] = coll.butterfly_status
    note("init", coll.butterfly_status.startswith("on"), coll.butterfly_status)
    if not coll.butterfly_status.startswith("on"):
        coll.close()
        return finish(rank, results, failures, args, dist, cpu_group)

    ring = None
    if not args.skip_ring:
        try:
            from flashinfer.comm import PcieIpcAllReduceWorkspace
            from flashinfer.comm.pcie_ipc_policy import IpcLaunchConfig, IpcVariant
            ring = PcieIpcAllReduceWorkspace(group=nccl_group, max_numel=8 * HIDDEN,
                                             dtype=torch.bfloat16,
                                             tune_cache=f"/tmp/bench_t3_fi_tune_{os.getppid()}.json")
            ring_cfg = IpcLaunchConfig(blocks=16, threads=64, variant=IpcVariant.TRUE_RING)
        except Exception as error:  # noqa: BLE001 -- FlashInfer raises jointly on all ranks
            results["ring_unavailable"] = str(error)
            ring = None

    availability = [None] * world
    dist.all_gather_object(availability, ring is not None, group=cpu_group)
    if not args.skip_ring and not all(availability):
        note("ring initialization", False, f"available on ranks: {availability}")
        coll.close()
        return finish(rank, results, failures, args, dist, cpu_group)

    def ring_ar(x, out):
        return ring.all_reduce(x, out=out, config=ring_cfg)


    # ---- T1: bit edge cases, every pattern in every rank position --------------------------
    t0 = time.time()
    patterns = torch.arange(0, 0x10000, device=dev, dtype=torch.int32)
    case = 0
    for role in range(4):
        for chunk in range(2):
            rows = 8
            n = rows * HIDDEN
            xs = []
            for r in range(4):
                if r == role:
                    span = patterns[chunk * n:(chunk + 1) * n]
                    bits = torch.cat([span, patterns[:n - span.numel()]]) if span.numel() < n else span
                    xs.append(to_bf16(bits).view(rows, HIDDEN))
                else:
                    xs.append(gen_input(case, r, rows, mode="special"))
            out = coll.all_reduce_butterfly(xs[rank])
            torch.cuda.synchronize()
            note("T1 exact", same_bits(out, closed_form(xs)), f"role={role} chunk={chunk}")
            cross_rank_equal(f"T1 cross-rank role={role} chunk={chunk}", out)
            case += 1
    for rows in range(1, 9):
        for rep in range(3):
            xs = [gen_input(100 + rows * 10 + rep, r, rows, mode="special") for r in range(4)]
            out = coll.all_reduce_butterfly(xs[rank])
            torch.cuda.synchronize()
            note("T1 specials", same_bits(out, closed_form(xs)), f"rows={rows} rep={rep}")
    results["T1_seconds"] = round(time.time() - t0, 2)

    # ---- T2: consecutive generations --------------------------------------------------------
    xs = [gen_input(500, r, 6) for r in range(4)]
    outs = [coll.all_reduce_butterfly(xs[rank]) for _ in range(64)]   # identical every call
    torch.cuda.synchronize()
    ref = closed_form(xs)
    note("T2 identical x64", all(same_bits(o, ref) for o in outs))
    xa = [gen_input(501, r, 4) for r in range(4)]
    xb = [gen_input(502, r, 4) for r in range(4)]
    outs = [coll.all_reduce_butterfly((xa if i % 2 == 0 else xb)[rank]) for i in range(64)]
    torch.cuda.synchronize()
    ra, rb = closed_form(xa), closed_form(xb)
    note("T2 A/B", all(same_bits(o, ra if i % 2 == 0 else rb) for i, o in enumerate(outs)))
    uniq_in = [[gen_input(600 + i, r, 2) for r in range(4)] for i in range(96)]
    outs = [coll.all_reduce_butterfly(uniq_in[i][rank]) for i in range(96)]
    torch.cuda.synchronize()
    note("T2 unique per call", all(same_bits(o, closed_form(uniq_in[i])) for i, o in enumerate(outs)))

    # ---- T3: M changes every call -----------------------------------------------------------
    seq = [1 + (i * 5 + i // 7) % 8 for i in range(240)]
    ins = [[gen_input(1000 + i, r, m) for r in range(4)] for i, m in enumerate(seq)]
    outs = [coll.all_reduce_butterfly(ins[i][rank]) for i in range(len(seq))]
    torch.cuda.synchronize()
    note("T3 varying M", all(same_bits(o, closed_form(ins[i])) for i, o in enumerate(outs)))

    # ---- T4: interleave with q8, small f32 and the ring on the same workspace ----------------
    ok = True
    for i in range(24):
        xb_ = [gen_input(2000 + i, r, 1 + i % 8) for r in range(4)]
        ob = coll.all_reduce_butterfly(xb_[rank])
        xq = gen_input(3000 + i, rank, 48)
        oq = coll.all_reduce(xq)
        f = torch.arange(256, device=dev, dtype=torch.float32) * (rank + 1) / 8 + i
        of = coll.all_reduce_small_f32(f)
        if ring is not None:
            xr = [gen_input(4000 + i, r, 1 + (i + 3) % 8) for r in range(4)]
            orr = ring_ar(xr[rank], torch.empty_like(xr[rank]))
        torch.cuda.synchronize()
        ok &= same_bits(ob, closed_form(xb_))
        q_ref = sum(gen_input(3000 + i, r, 48).float() for r in range(4))
        ok &= bool(((oq.float() - q_ref).norm() / q_ref.norm()).item() < 0.02)
        f_ref = torch.arange(256, device=dev, dtype=torch.float32) * 10 / 8 + 4 * i
        ok &= bool(torch.equal(of, f_ref))
        if ring is not None:
            r_ref = sum(x.float() for x in xr)
            ok &= bool(torch.isfinite(orr).all().item())
            ok &= bool(((orr.float() - r_ref).norm() / r_ref.norm().clamp_min(1e-30)).item() < 0.02)
    note("T4 interleaved", ok)

    # ---- T5: eager stream change on every call ------------------------------------------------
    s1, s2 = torch.cuda.Stream(dev), torch.cuda.Stream(dev)
    ins = [[gen_input(5000 + i, r, 1 + i % 8) for r in range(4)] for i in range(64)]
    torch.cuda.synchronize()
    outs = []
    for i in range(64):
        with torch.cuda.stream(s1 if i % 2 == 0 else s2):
            outs.append(coll.all_reduce_butterfly(ins[i][rank]))
    torch.cuda.synchronize()
    note("T5 stream hand-off", all(same_bits(o, closed_form(ins[i])) for i, o in enumerate(outs)))

    # ---- T6: CUDA graphs ----------------------------------------------------------------------
    calls = 81
    ms = [(1, 2, 4, 6, 8)[i % 5] for i in range(calls)]
    static_in = [torch.empty(m, HIDDEN, device=dev, dtype=torch.bfloat16) for m in ms]
    static_out = [torch.empty(m, HIDDEN, device=dev, dtype=torch.bfloat16) for m in ms]
    for i in range(calls):  # warm-up outside capture
        static_in[i].copy_(gen_input(6000 + i, rank, ms[i]))
        coll.all_reduce_butterfly(static_in[i], out=static_out[i])
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        for i in range(calls):
            coll.all_reduce_butterfly(static_in[i], out=static_out[i])
    torch.cuda.synchronize()
    ok = True
    for replay in range(12):
        cur = [[gen_input(7000 + replay * 100 + i, r, ms[i]) for r in range(4)] for i in range(calls)]
        for i in range(calls):
            static_in[i].copy_(cur[i][rank])
        graph.replay()
        extra = [gen_input(9000 + replay, r, 3) for r in range(4)]
        oe = coll.all_reduce_butterfly(extra[rank])   # eager call between replays, same stream
        torch.cuda.synchronize()
        ok &= all(same_bits(static_out[i], closed_form(cur[i])) for i in range(calls))
        ok &= same_bits(oe, closed_form(extra))
    note("T6 graph replays", ok)
    # The native entry rejects a second stream in one capture before it submits any kernels.
    side = torch.cuda.Stream(dev)
    g2 = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g2):
        cap = torch.cuda.current_stream(dev)
        coll.all_reduce_butterfly(static_in[0], out=static_out[0])
        side.wait_stream(cap)
        with torch.cuda.stream(side):
            try:
                coll.all_reduce_butterfly(static_in[1], out=static_out[1])
            except RuntimeError as error:
                if "pcie_ar_butterfly: invalid argument" not in str(error):
                    raise
            else:
                raise AssertionError("accepted a second stream in one capture")
        cap.wait_stream(side)
        coll.all_reduce_butterfly(static_in[2], out=static_out[2])
    ok = True
    for replay in range(8):
        cur = [[gen_input(11000 + replay * 10 + i, r, ms[i]) for r in range(4)] for i in range(3)]
        for i in range(3):
            static_in[i].copy_(cur[i][rank])
        g2.replay()
        torch.cuda.synchronize()
        ok &= all(same_bits(static_out[i], closed_form(cur[i])) for i in (0, 2))
    note("T6 capture rejecting stream switch", ok)

    # ---- clock calibration for torch.cuda._sleep ---------------------------------------------
    e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    for _ in range(3):
        torch.cuda._sleep(2_000_000)
    e0.record()
    torch.cuda._sleep(20_000_000)
    e1.record()
    torch.cuda.synchronize()
    cycles_per_us = 20_000_000 / (e0.elapsed_time(e1) * 1000.0)
    results["sleep_cycles_per_us"] = round(cycles_per_us, 1)

    def graph_of(fn, n):
        for _ in range(2):
            fn(n)
        torch.cuda.synchronize()
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            fn(n)
        torch.cuda.synchronize()
        return g

    def time_graph(g, replays, trials, preheat):
        if g is not None:
            for _ in range(preheat):
                g.replay()
        torch.cuda.synchronize()
        dist.barrier(group=cpu_group)
        if g is None:
            return [0.0]
        samples = []
        a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        for _ in range(trials):
            a.record()
            for _ in range(replays):
                g.replay()
            b.record()
            b.synchronize()
            samples.append(a.elapsed_time(b) * 1000.0)
        return samples

    def rank_max(tag, per_call_us):
        values = [None] * 4
        dist.all_gather_object(values, per_call_us, group=cpu_group)
        return max(values), values

    quick = args.quick
    trials = 5 if quick else 15
    preheat = 120 if quick else 400

    # ---- T7: arrival skew ---------------------------------------------------------------------
    skews = {"none": [0, 0, 0, 0], "r2 +20us": [0, 0, 20, 0], "r0 +20us": [20, 0, 0, 0],
             "r1-3 +20us": [0, 20, 20, 20], "graded 0/6/18/2us": [0, 6, 18, 2]}
    m_skew = 6
    xin = [gen_input(12000, r, m_skew) for r in range(4)]
    sk_in = xin[rank].clone()
    sk_out = torch.empty_like(sk_in)
    ref_skew = closed_form(xin)
    skew_rows = {}
    for name, delays in skews.items():
        cycles = int(delays[rank] * cycles_per_us)

        def body_sleep(n, cycles=cycles):
            for _ in range(n):
                if cycles:
                    torch.cuda._sleep(cycles)

        def body_bfly(n, cycles=cycles):
            for _ in range(n):
                if cycles:
                    torch.cuda._sleep(cycles)
                coll.all_reduce_butterfly(sk_in, out=sk_out)

        row = {}
        g = graph_of(body_bfly, calls)
        g.replay()
        torch.cuda.synchronize()
        note(f"T7 skew {name}", same_bits(sk_out, ref_skew))
        base = graph_of(body_sleep, calls) if cycles else None
        tb = statistics.median(time_graph(g, 4, trials, preheat // 4)) / (4 * calls)
        ts = statistics.median(time_graph(base, 4, trials, preheat // 4)) / (4 * calls)
        row["butterfly_iter_us"], _ = rank_max("skew", tb)
        row["sleep_only_us"], _ = rank_max("skew", ts)
        if ring is not None:
            ring_out = torch.empty_like(sk_in)

            def body_ring(n, cycles=cycles):
                for _ in range(n):
                    if cycles:
                        torch.cuda._sleep(cycles)
                    ring_ar(sk_in, ring_out)

            gr = graph_of(body_ring, calls)
            tr = statistics.median(time_graph(gr, 4, trials, preheat // 4)) / (4 * calls)
            row["ring_iter_us"], _ = rank_max("skew", tr)
        row["butterfly_tail_us"] = round(row["butterfly_iter_us"] - max(delays), 3)
        if "ring_iter_us" in row:
            row["ring_tail_us"] = round(row["ring_iter_us"] - max(delays), 3)
        skew_rows[name] = row
    results["T7_skew_M6"] = skew_rows

    # ---- T8: latency, interleaved A/B per M -------------------------------------------------------
    latency = {}
    for grid in grids:
        if grid != grids[0]:
            coll.close()
            os.environ["HDLAB_PCIE_AR_BUTTERFLY_GRID"] = grid
            coll = pcie_ar.Collective(cpu_group, dev, "ce-int8", min_bytes=24 * HIDDEN * 2,
                                      max_bytes=3072 * HIDDEN * 2)
            if not coll.butterfly_status.startswith("on"):
                note(f"init {grid}", False, coll.butterfly_status)
                continue
        for m in (1, 2, 4, 6, 8):
            ins = [torch.randn(m, HIDDEN, device=dev).to(torch.bfloat16) for _ in range(calls)]
            outs = [torch.empty_like(x) for x in ins]

            def body_b(n):
                for i in range(n):
                    coll.all_reduce_butterfly(ins[i], out=outs[i])

            gb = graph_of(body_b, calls)
            gr = None
            if ring is not None and grid == grids[0]:
                outs_r = [torch.empty_like(x) for x in ins]

                def body_r(n):
                    for i in range(n):
                        ring_ar(ins[i], outs_r[i])

                gr = graph_of(body_r, calls)
            b_samples, r_samples = [], []
            for _ in range(2):  # interleave A/B twice; keep the best median
                b_samples.append(statistics.median(time_graph(gb, 16, trials, preheat)) / (16 * calls))
                if gr is not None:
                    r_samples.append(statistics.median(time_graph(gr, 16, trials, preheat)) / (16 * calls))
            row = {}
            row["butterfly_us"], row["butterfly_per_rank"] = rank_max("lat", min(b_samples))
            if r_samples:
                row["ring_us"], row["ring_per_rank"] = rank_max("lat", min(r_samples))
                row["delta_pct"] = round(100.0 * (row["butterfly_us"] / row["ring_us"] - 1.0), 1)
            torch.cuda.synchronize()
            cross_rank_equal(f"T8 cross-rank M={m} {grid}", outs[-1])
            latency[f"{grid} M={m}"] = row
    results["T8_latency"] = latency
    coll.close()
    if ring is not None:
        ring.destroy()
    return finish(rank, results, failures, args, dist, cpu_group)


def finish(rank, results, failures, args, dist, group):
    everything = [None] * 4
    dist.all_gather_object(everything, (results, failures), group=group)
    if rank == 0:
        merged = {"ranks": [r for r, _ in everything],
                  "failures": sorted({f"{t}: {d}" for _, fs in everything for t, d in fs})}
        print(json.dumps(merged["ranks"][0], indent=1, default=str))
        print(f"FAILURES: {len(merged['failures'])}")
        for line in merged["failures"][:50]:
            print("  ", line)
        if args.out:
            with open(args.out, "w") as handle:
                json.dump(merged, handle, indent=1, default=str)
        print("RESULT:", "PASS" if not merged["failures"] else "FAIL")
    dist.barrier(group=group)
    dist.destroy_process_group()
    return 0 if all(not fs for _, fs in everything) else 1


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--lib", default="/opt/pcie-ar", help="directory with pcie_ar.py + libpcie_ar.so")
    parser.add_argument("--out", default="", help="JSON result path (rank 0)")
    parser.add_argument("--grids", default="16x64", help="comma list of 16x64, 8x128, 4x256")
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--skip-ring", action="store_true")
    parser.add_argument("--selfcheck", action="store_true", help="CPU-only checks; no CUDA")
    args = parser.parse_args()
    if args.selfcheck:
        failures = selfcheck(args.lib)
        for line in failures[:20]:
            print("FAIL", line)
        print("SELFCHECK", "PASS" if not failures else f"FAIL ({len(failures)})")
        return 0 if not failures else 1
    return main_gpu(args)


if __name__ == "__main__":
    sys.exit(main())
