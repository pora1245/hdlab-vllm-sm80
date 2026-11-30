import os, sys, time
sys.path.insert(0, "/opt/pcie-ar")
# Opt-in 2-hop butterfly: enabled here only so the ce-int8 collective below also checks it.
os.environ.setdefault("HDLAB_PCIE_AR_BUTTERFLY_MAX_ROWS", "8")
import torch
import torch.distributed as dist
import pcie_ar

dist.init_process_group(backend="gloo")
rank = dist.get_rank()
dev = torch.device("cuda", rank)
torch.cuda.set_device(dev)


def butterfly_check(coll):
    """Random 16-bit patterns (NaN, Inf, +-0 and subnormals included), M = 1..8: exactly the
    closed form RN(RN(x0 + x1) + RN(x2 + x3)) with NaN sums as 0x7FFF, eager and graph-replayed,
    so all ranks agree bit for bit."""
    nan = torch.tensor(0x7FFF, dtype=torch.int16, device=dev)

    def canon(x):
        bits = x.view(torch.int16)
        return torch.where(bits == -1, nan, bits).view(torch.bfloat16)

    def add_rn(a, b):
        total = a.float() + b.float()
        return torch.where(torch.isnan(total), nan, total.bfloat16().view(torch.int16)).view(torch.bfloat16)

    for rows in range(1, coll._bfly_rows + 1):
        xs = []
        for r in range(4):
            gen = torch.Generator(device=dev)
            gen.manual_seed(rows * 31 + r)
            bits = torch.randint(-32768, 32768, (rows, 5120), generator=gen, device=dev, dtype=torch.int32)
            xs.append(bits.to(torch.int16).view(torch.bfloat16))
        ref = add_rn(canon(add_rn(canon(xs[0]), canon(xs[1]))), canon(add_rn(canon(xs[2]), canon(xs[3]))))
        out = coll.all_reduce_butterfly(xs[rank])
        static_out = torch.empty_like(out)
        coll.all_reduce_butterfly(xs[rank], out=static_out)
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            coll.all_reduce_butterfly(xs[rank], out=static_out)
        static_out.zero_()
        for _ in range(3):
            static_out.view(torch.int16).copy_(~ref.view(torch.int16))
            graph.replay()
            torch.cuda.synchronize()
            assert torch.equal(static_out.view(torch.int16), ref.view(torch.int16))
        exact = torch.equal(out.view(torch.int16), ref.view(torch.int16))
        replayed = torch.equal(static_out.view(torch.int16), ref.view(torch.int16))
        if rank == 0:
            print(f"butterfly     rows={rows}: exact={exact} graph_exact={replayed}", flush=True)
        assert exact and replayed, f"FAILED butterfly rows={rows}"

for impl in ("ce-int8", "ce-int8-hier"):
    coll = pcie_ar.Collective(dist.group.WORLD, dev, impl, min_bytes=0, max_bytes=256 * 5120 * 2)
    for rows in (48, 96, 192, 256):
        torch.manual_seed(1000 + rank * 17 + rows)
        x = (torch.randn(rows, 5120, device=dev, dtype=torch.bfloat16) * 0.5).contiguous()
        out = coll.all_reduce(x)
        torch.cuda.synchronize()

        all_outs = [None] * 4
        dist.all_gather_object(all_outs, out.view(torch.int16).cpu().numpy())
        all_xs = [None] * 4
        dist.all_gather_object(all_xs, x.float().cpu())
        bit_diffs = sum(int((all_outs[0] != all_outs[r]).sum()) for r in range(1, 4))
        ref = sum(all_xs).to(torch.bfloat16).float()
        max_err = (out.float().cpu() - ref).abs().max().item()
        rel_err = ((out.float().cpu() - ref).norm() / ref.norm()).item()

        g = torch.cuda.CUDAGraph()
        y_static = torch.empty_like(x)
        for _ in range(5):
            coll.all_reduce(x, out=y_static)
        torch.cuda.synchronize()
        with torch.cuda.graph(g):
            coll.all_reduce(x, out=y_static)
        torch.cuda.synchronize()
        dist.barrier()
        t0 = time.perf_counter()
        for _ in range(100):
            g.replay()
        torch.cuda.synchronize()
        us = (time.perf_counter() - t0) * 1e6 / 100.0
        g_diff = int((y_static.view(torch.int16) != out.view(torch.int16)).sum().item())
        if rank == 0:
            print(f"{impl:13s} rows={rows:3d}: bit_diff={bit_diffs} graph_diff={g_diff} max_err={max_err:.4f} rel_err={rel_err:.5f} graph_us={us:.1f}us", flush=True)
        assert bit_diffs == 0 and g_diff == 0, f"FAILED {impl} rows={rows}"
    if impl == "ce-int8":
        if rank == 0:
            print(f"butterfly status: {coll.butterfly_status}", flush=True)
        if coll.butterfly_status.startswith("on"):
            butterfly_check(coll)
    coll.close()

dist.destroy_process_group()
