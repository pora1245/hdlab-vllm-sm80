import os, sys, time
sys.path.insert(0, "/opt/pcie-ar")
import torch
import torch.distributed as dist
import pcie_ar

dist.init_process_group(backend="gloo")
rank = dist.get_rank()
dev = torch.device("cuda", rank)
torch.cuda.set_device(dev)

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
    coll.close()

dist.destroy_process_group()
