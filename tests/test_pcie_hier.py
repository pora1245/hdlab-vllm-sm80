# SPDX-License-Identifier: Apache-2.0
"""4-GPU check of the PCIe AllReduce extension (extensions/pcie_ar), one process per GPU:

    torchrun --nproc_per_node=4 --standalone tests/test_pcie_hier.py [options]

For each implementation and row count (rows x 5120 BF16 values) every rank checks:
  * cross-rank equality: all four ranks hold the same output bits (bit_diff=0);
  * graph replay (rows <= --graph-max-rows): replaying a captured CUDA graph into a NaN-filled
    buffer reproduces the eager result bit for bit on every rank (graph_diff=0). Larger cases
    run eagerly and check that a repeated call gives the same bits (repeat_diff=0);
  * accuracy: the output is finite and close to the FP32 sum of the four inputs rounded to BF16.
    ce-int8 moves 64-value blocks as int8, so this is a tolerance (--max-rel-err, --max-abs-err),
    not a bit match. It catches an output that is equally wrong on every rank, which the two
    equality checks cannot see. fp8 transports need a larger --max-rel-err.
When the pcie_ar build has the opt-in 2-hop butterfly (Collective.all_reduce_butterfly, the path
the server takes for M <= HDLAB_PCIE_AR_BUTTERFLY_MAX_ROWS), the first collective also checks it on
random 16-bit patterns (NaN, Inf, +-0 and subnormals included) for every M it accepts: eager and
graph-replayed results must equal RN(RN(x0 + x1) + RN(x2 + x3)) bit for bit (NaN sums as 0x7FFF).
Rank 0 prints one line per case and a summary; the exit status is 1 when a case fails.

The default rows follow the shipped launcher: 24 (HDLAB_PCIE_AR_MIN_ROWS), the decode graph sizes
48-192, 256 (the largest ce-int8-hier size) and 3072 (the ce-int8 prefill chunk, eager only).
Rows above an implementation's limit (ce-int8 and ce-fp8: 4096, others: 256) are left out for it.

Environment:
  VLLM_PCIE_AR_DIR    directory holding pcie_ar.py (default /opt/pcie-ar), as in the server;
                      VLLM_PCIE_AR_LIBRARY overrides the path of libpcie_ar.so
  HDLAB_PCIE_AR_BUTTERFLY_MAX_ROWS  default for --butterfly-max-rows (the test enables the
                      butterfly with 8 when unset; 0 skips that check). HDLAB_PCIE_AR_BUTTERFLY_GRID
                      is read by pcie_ar itself
"""
import argparse
import math
import os
import sys
import time

HIDDEN = 5120
WORLD = 4
DEFAULT_IMPLS = ("ce-int8", "ce-int8-hier")
DEFAULT_ROWS = (24, 48, 64, 96, 192, 256, 3072)
BUTTERFLY_MAX_ROWS = 8  # pcie_ar.BUTTERFLY_MAX_ROWS in builds that have the butterfly
WIDE_IMPLS = ("ce-int8", "ce-fp8")


def row_limit(impl, max_rows=256):
    """Largest row count pcie_ar.Collective accepts for impl (pcie_ar.MAX_ROWS for most)."""
    return 4096 if impl in WIDE_IMPLS else max_rows


def _int_list(text):
    try:
        values = [int(x) for x in text.split(",") if x.strip()]
    except ValueError:
        raise argparse.ArgumentTypeError(f"expected comma-separated integers, got {text!r}")
    if not values or min(values) < 1:
        raise argparse.ArgumentTypeError(f"expected positive integers, got {text!r}")
    return sorted(set(values))


def _name_list(text):
    values = [x.strip() for x in text.split(",") if x.strip()]
    if not values:
        raise argparse.ArgumentTypeError("expected at least one implementation name")
    return values


def parse_args(argv=None):
    p = argparse.ArgumentParser(
        description="4-GPU PCIe AllReduce check (run under torchrun --nproc_per_node=4).")
    p.add_argument("--impls", type=_name_list, default=list(DEFAULT_IMPLS),
                   help="comma-separated implementations (default: ce-int8,ce-int8-hier)")
    p.add_argument("--rows", type=_int_list, default=list(DEFAULT_ROWS),
                   help="comma-separated row counts (default: %s)"
                        % ",".join(map(str, DEFAULT_ROWS)))
    p.add_argument("--graph-max-rows", type=int, default=256,
                   help="capture and replay a CUDA graph up to this many rows; larger cases run "
                        "eagerly (default 256; the server captures up to 192)")
    p.add_argument("--iters", type=int, default=100,
                   help="timed calls per case: graph replays, or eager calls (at most 10)")
    p.add_argument("--warmup", type=int, default=5, help="eager calls before a capture (default 5)")
    p.add_argument("--max-rel-err", type=float, default=0.02,
                   help="largest ||out - ref|| / ||ref|| (default 0.02; ce-int8 measured "
                        "0.006-0.008)")
    p.add_argument("--max-abs-err", type=float, default=0.125,
                   help="largest |out - ref| (default 0.125; measured 0.0312, one BF16 step "
                        "for values of 4-8)")
    p.add_argument("--seed", type=int, default=1000, help="base random seed (default 1000)")
    p.add_argument("--timeout", type=float, default=600,
                   help="seconds a rank waits for the others before failing (default 600)")
    p.add_argument("--butterfly-max-rows", type=int, default=None,
                   help="largest M for the butterfly check, 0 to skip it (default: "
                        "$HDLAB_PCIE_AR_BUTTERFLY_MAX_ROWS, else %d)" % BUTTERFLY_MAX_ROWS)
    p.add_argument("--pcie-ar-dir", default=os.environ.get("VLLM_PCIE_AR_DIR", "/opt/pcie-ar"),
                   help="directory holding pcie_ar.py (default: $VLLM_PCIE_AR_DIR or "
                        "/opt/pcie-ar)")
    p.add_argument("--list-cases", action="store_true",
                   help="print the cases and exit (needs neither a GPU nor torch)")
    args = p.parse_args(argv)
    if args.iters < 1 or args.warmup < 0 or args.graph_max_rows < 0:
        p.error("--iters must be >= 1, --warmup and --graph-max-rows >= 0")
    if not all(math.isfinite(v) and v > 0
               for v in (args.timeout, args.max_rel_err, args.max_abs_err)):
        p.error("--timeout, --max-rel-err and --max-abs-err must be finite and > 0")
    if args.butterfly_max_rows is None:
        raw = os.environ.get("HDLAB_PCIE_AR_BUTTERFLY_MAX_ROWS", "").strip()
        try:
            args.butterfly_max_rows = int(raw) if raw else BUTTERFLY_MAX_ROWS
        except ValueError:
            p.error(f"HDLAB_PCIE_AR_BUTTERFLY_MAX_ROWS={raw!r} is not an integer")
    if not 0 <= args.butterfly_max_rows <= BUTTERFLY_MAX_ROWS:
        p.error(f"--butterfly-max-rows must be within 0..{BUTTERFLY_MAX_ROWS}")
    return args


def plan(args, max_rows=256):
    """[(impl, rows)] to run: the requested rows within each implementation's limit."""
    return [(impl, [r for r in args.rows if r <= row_limit(impl, max_rows)]) for impl in args.impls]


def evaluate(torch, outs, xs, out):
    """Compare one case. outs: every rank's output bits (integer tensors); xs: every rank's
    input as float32; out: this rank's output. Returns (bit_diff, finite, max_err, rel_err)."""
    bit_diff = sum(int((outs[0] != other).sum()) for other in outs[1:])
    ref = xs[0].clone()
    for x in xs[1:]:
        ref += x
    ref = ref.to(torch.bfloat16).float()
    got = out.float().cpu()
    diff = got - ref
    finite = bool(torch.isfinite(got).all())
    max_err = float(diff.abs().max()) if diff.numel() else 0.0
    rel_err = float(diff.norm() / ref.norm().clamp_min(1e-30))
    return bit_diff, finite, max_err, rel_err


def problems(bit_diff, replay_diff, finite, max_err, rel_err, args):
    """Reasons a case fails (empty when it passes). NaN errors fail the comparisons."""
    bad = []
    if bit_diff:
        bad.append(f"ranks differ on {bit_diff} values")
    if replay_diff:
        bad.append(f"replay differs from the eager result on {replay_diff} values")
    if not finite:
        bad.append("output is not finite")
    if not rel_err <= args.max_rel_err:
        bad.append(f"rel_err {rel_err:.5f} > {args.max_rel_err}")
    if not max_err <= args.max_abs_err:
        bad.append(f"max_err {max_err:.4f} > {args.max_abs_err}")
    return bad


def _device(local_rank):
    import torch
    return torch.device("cuda", local_rank)


def butterfly_check(torch, dist, coll, dev, rank, max_rows):
    """Bit-exact check of Collective.all_reduce_butterfly. Every rank builds all four inputs from
    the same seeds, so each can compute the reference RN(RN(x0 + x1) + RN(x2 + x3)) on its own.
    Returns (lines for rank 0, failures agreed by all ranks)."""
    nan = torch.tensor(0x7FFF, dtype=torch.int16, device=dev)

    def canon(x):
        bits = x.view(torch.int16)
        return torch.where(bits == -1, nan, bits).view(torch.bfloat16)

    def add_rn(a, b):
        total = a.float() + b.float()
        return torch.where(torch.isnan(total), nan,
                           total.bfloat16().view(torch.int16)).view(torch.bfloat16)

    lines, failures = [], []
    for rows in range(1, max_rows + 1):
        xs = []
        for r in range(WORLD):
            gen = torch.Generator(device=dev)
            gen.manual_seed(rows * 31 + r)
            bits = torch.randint(-32768, 32768, (rows, HIDDEN), generator=gen, device=dev,
                                 dtype=torch.int32)
            xs.append(bits.to(torch.int16).view(torch.bfloat16))
        if not coll.supports_butterfly(xs[rank]):
            lines.append(f"butterfly     rows={rows}: not accepted by this collective; skipped")
            continue
        ref = add_rn(canon(add_rn(canon(xs[0]), canon(xs[1]))),
                     canon(add_rn(canon(xs[2]), canon(xs[3]))))
        out = coll.all_reduce_butterfly(xs[rank])
        static_out = torch.empty_like(out)
        coll.all_reduce_butterfly(xs[rank], out=static_out)
        torch.cuda.synchronize(dev)
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            coll.all_reduce_butterfly(xs[rank], out=static_out)
        ref_bits = ref.view(torch.int16)
        static_bits = static_out.view(torch.int16)
        replay_wrong = torch.zeros_like(static_out, dtype=torch.bool)
        for _ in range(3):
            # Every poisoned bit differs from the reference, even for NaNs and zeros.
            static_bits.copy_(~ref_bits)
            g.replay()
            torch.cuda.synchronize(dev)
            replay_wrong |= static_bits != ref_bits
        del g
        wrong = torch.tensor([int((out.view(torch.int16) != ref_bits).sum()),
                              int(replay_wrong.sum())], dtype=torch.int64)
        dist.all_reduce(wrong)  # summed over ranks, so every rank reaches the same verdict
        eager_bad, graph_bad = (int(v) for v in wrong.tolist())
        ok = eager_bad == 0 and graph_bad == 0
        lines.append(f"butterfly     rows={rows}: exact={eager_bad == 0} graph_exact={graph_bad == 0} "
                     + ("OK" if ok else f"FAIL ({eager_bad} eager, {graph_bad} replayed values differ)"))
        if not ok:
            failures.append(f"butterfly rows={rows}: {eager_bad} eager and {graph_bad} replayed "
                            "values differ from RN(RN(x0 + x1) + RN(x2 + x3))")
    return lines, failures


def run_case(torch, dist, coll, impl, rows, args, rank, world, dev):
    torch.manual_seed(args.seed + rank * 17 + rows)
    x = (torch.randn(rows, HIDDEN, device=dev, dtype=torch.bfloat16) * 0.5).contiguous()
    out = coll.all_reduce(x)
    torch.cuda.synchronize(dev)

    # Gloo has no int16 or bf16 gathers on every torch version: send the bits as int32.
    bits = out.view(torch.int16).to(torch.int32).cpu()
    outs = [torch.empty_like(bits) for _ in range(world)]
    dist.all_gather(outs, bits)
    x32 = x.float().cpu()
    xs = [torch.empty_like(x32) for _ in range(world)]
    dist.all_gather(xs, x32)
    bit_diff, finite, max_err, rel_err = evaluate(torch, outs, xs, out)

    y = torch.empty_like(x)
    graph = rows <= args.graph_max_rows
    if graph:
        for _ in range(args.warmup):
            coll.all_reduce(x, out=y)
        torch.cuda.synchronize(dev)
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            coll.all_reduce(x, out=y)
        torch.cuda.synchronize(dev)
        # Check individual writes outside the timed batch, where poisoning and synchronizing
        # each replay would distort the throughput measurement.
        replay_wrong = torch.zeros_like(y, dtype=torch.bool)
        eager_bits = out.view(torch.int16)
        replay_bits = y.view(torch.int16)
        for _ in range(3):
            y.fill_(float("nan"))
            g.replay()
            torch.cuda.synchronize(dev)
            replay_wrong |= replay_bits != eager_bits
        dist.barrier()
        start = time.perf_counter()
        for _ in range(args.iters):
            g.replay()
        torch.cuda.synchronize(dev)
        us = (time.perf_counter() - start) * 1e6 / args.iters
        del g
    else:
        calls = min(args.iters, 10)
        coll.all_reduce(x, out=y)
        torch.cuda.synchronize(dev)
        dist.barrier()
        start = time.perf_counter()
        for _ in range(calls):
            coll.all_reduce(x, out=y)
        torch.cuda.synchronize(dev)
        us = (time.perf_counter() - start) * 1e6 / calls
    changed = y.view(torch.int16) != out.view(torch.int16)
    if graph:
        changed |= replay_wrong
    mine = int(changed.sum())
    total = torch.tensor([mine], dtype=torch.int64)
    dist.all_reduce(total)  # every rank's replay counts, not only rank 0's
    replay_diff = int(total.item())

    bad = problems(bit_diff, replay_diff, finite, max_err, rel_err, args)
    kind, clock = ("graph_diff", "graph_us") if graph else ("repeat_diff", "eager_us")
    line = (f"{impl:13s} rows={rows:3d}: bit_diff={bit_diff} {kind}={replay_diff} "
            f"max_err={max_err:.4f} rel_err={rel_err:.5f} {clock}={us:.1f}us "
            + ("OK" if not bad else "FAIL (" + "; ".join(bad) + ")"))
    return line, bad


def main(argv=None):
    args = parse_args(argv)
    if args.list_cases:
        for impl, rows in plan(args):
            if not rows:
                print(f"{impl:13s} no requested rows within its {row_limit(impl)}-row limit")
            for r in rows:
                print(f"{impl:13s} rows={r:3d}: {'graph' if r <= args.graph_max_rows else 'eager'}")
        if args.butterfly_max_rows:
            print(f"butterfly     rows=1..{args.butterfly_max_rows}: bit-exact, eager and graph "
                  "(only when the pcie_ar build has it)")
        return 0

    import datetime

    import torch
    import torch.distributed as dist

    # pcie_ar reads the butterfly gate when a Collective is created
    os.environ["HDLAB_PCIE_AR_BUTTERFLY_MAX_ROWS"] = str(args.butterfly_max_rows)
    if args.pcie_ar_dir not in sys.path:
        sys.path.insert(0, args.pcie_ar_dir)
    import pcie_ar

    if getattr(pcie_ar, "HIDDEN", HIDDEN) != HIDDEN:
        raise SystemExit(f"pcie_ar.HIDDEN is {pcie_ar.HIDDEN}; this test is written for {HIDDEN}")
    dist.init_process_group(backend="gloo", timeout=datetime.timedelta(seconds=args.timeout))
    rank, world = dist.get_rank(), dist.get_world_size()
    if world != WORLD:
        if rank == 0:
            print(f"test_pcie_hier.py needs {WORLD} ranks (torchrun --nproc_per_node={WORLD}), "
                  f"got {world}", file=sys.stderr)
        dist.destroy_process_group()
        return 2
    dev = _device(int(os.environ.get("LOCAL_RANK", rank)))
    torch.cuda.set_device(dev)
    cases = plan(args, max_rows=getattr(pcie_ar, "MAX_ROWS", 256))
    if not any(rows for _, rows in cases):
        if rank == 0:
            print("No requested rows fit the selected implementations", file=sys.stderr)
        dist.destroy_process_group()
        return 2
    if rank == 0:
        print(f"test_pcie_hier: {world} ranks, torch {torch.__version__}, "
              f"pcie_ar {os.path.dirname(os.path.abspath(pcie_ar.__file__))}, "
              f"butterfly check up to M={args.butterfly_max_rows}", flush=True)

    failures, count = [], 0
    butterfly_done = False
    for impl, rows in cases:
        if not rows:
            if rank == 0:
                print(f"{impl:13s} no requested rows within its row limit; skipped", flush=True)
            continue
        coll = pcie_ar.Collective(dist.group.WORLD, dev, impl, min_bytes=0,
                                  max_bytes=max(rows) * HIDDEN * 2)
        for r in rows:
            line, bad = run_case(torch, dist, coll, impl, r, args, rank, world, dev)
            count += 1
            if rank == 0:
                print(line, flush=True)
            if bad:
                failures.append(f"{impl} rows={r}: " + "; ".join(bad))
        if not butterfly_done and args.butterfly_max_rows:
            butterfly_done = True
            status = getattr(coll, "butterfly_status", None)
            if rank == 0:
                print(f"butterfly status: {status or 'not in this pcie_ar build'}", flush=True)
            if status and status.startswith("on"):
                lines, bad = butterfly_check(torch, dist, coll, dev, rank, args.butterfly_max_rows)
                count += sum(1 for line in lines if not line.endswith("skipped"))
                failures += bad
                if rank == 0:
                    for line in lines:
                        print(line, flush=True)
        torch.cuda.synchronize(dev)
        coll.close()

    if rank == 0:
        if failures:
            print(f"FAILED: {len(failures)} of {count} cases", flush=True)
            for f in failures:
                print(f"  - {f}", flush=True)
        else:
            print(f"ALL PASS: {count} cases", flush=True)
    dist.destroy_process_group()
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
