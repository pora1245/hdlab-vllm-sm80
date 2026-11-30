# SPDX-License-Identifier: Apache-2.0
"""Install bounded, synchronous DeepSeek-V4.1 Marlin EPLB into a vLLM package."""

# BEGIN installed runtime
import logging
import os
import types

_RECORD_BLOCK = 1024

if __name__.startswith("vllm."):
    # The installer runs this file too. Only the installed module loads Triton.
    from vllm.triton_utils import tl, triton
    from vllm.v1.worker.ubatching import dbo_current_ubatch_id

    @triton.jit(do_not_specialize=["numel"])
    def _record_slot_loads_kernel(ids_ptr, slots_ptr, load_ptr, record_ptr, unpadded_ptr,
                                  numel, topk, num_logical, num_slots, BLOCK: tl.constexpr):
        # Same counts as the upstream map-and-record kernel, but the ids stay
        # logical. When recording is off, only the two control scalars are read.
        offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        live = (offs < numel) & (offs < tl.load(unpadded_ptr) * topk)
        live = live & (tl.load(record_ptr) != 0)
        expert = tl.load(ids_ptr + offs, mask=live, other=-1).to(tl.int64)
        live = live & (expert >= 0) & (expert < num_logical)
        slot = tl.load(slots_ptr + tl.where(live, expert, 0), mask=live, other=-1)
        live = live & (slot >= 0) & (slot < num_slots)
        tl.atomic_add(load_ptr + tl.where(live, slot, 0), 1, mask=live)


def record_loads(layer_state, topk_ids):
    """Count routed logical ids at the physical slots that currently hold them.

    Fills the same physical-slot load view as upstream EPLB, so load windows,
    balancedness logs and logical_loads are unchanged. Graph safe: one launch on
    the current stream, persistent operands, and no allocation for contiguous ids.
    """
    numel = topk_ids.numel()
    if not numel:
        return
    load, slots = layer_state.expert_load_view, layer_state.logical_to_physical_map
    record, unpadded = layer_state.should_record_tensor, layer_state.num_unpadded_tokens_tensors
    if load is None or slots is None or record is None or unpadded is None:
        raise ValueError("Bounded EPLB load recording needs a bound EPLB layer state")
    ids = topk_ids if topk_ids.is_contiguous() else topk_ids.contiguous()
    _record_slot_loads_kernel[((numel + _RECORD_BLOCK - 1) // _RECORD_BLOCK,)](
        ids, slots, load, record, unpadded[dbo_current_ubatch_id()],
        numel, ids.shape[-1], slots.shape[0], load.shape[0], BLOCK=_RECORD_BLOCK)


def _record_logical_ids(router, topk_ids):
    # Replaces BaseRouter._apply_eplb_mapping on bound routers. The ids stay
    # logical because expert_map already holds the placement.
    record_loads(router.eplb_state, topk_ids)
    return topk_ids


def _routes_through_eplb_hook(router):
    from vllm.model_executor.layers.fused_moe.router.base_router import BaseRouter
    from vllm.model_executor.layers.fused_moe.router.fused_moe_router import FusedMoERouter

    # Only the audited template calls the EPLB hook on every native route.
    return (getattr(type(router), "select_experts", None) is FusedMoERouter.select_experts
            and getattr(type(router), "_select_experts", None) is BaseRouter._select_experts)


def replay_ids(router, ids):
    """Replay buffers historically hold post-EPLB physical ids."""
    slots = router.eplb_state.logical_to_physical_map[:, 0]
    valid = (ids >= 0) & (ids < slots.numel())
    return slots[ids.clamp(0, slots.numel() - 1).long()].masked_fill(~valid, -1)


def composed_expert_maps(placement, begin, local):
    """Return int32 [layers, slots] maps: logical expert -> local slot, or -1.

    `placement` is the [layers, slots] physical-to-logical map. The local rank
    owns physical slots [begin, begin + local).
    """
    import torch

    placement = torch.as_tensor(placement).to("cpu", torch.int64)
    if placement.ndim != 2 or not 0 <= begin <= begin + local <= placement.shape[1]:
        raise ValueError("Invalid bounded EPLB placement shape or local slot range")
    layers, slots = placement.shape
    if not torch.equal(placement.sort(dim=1).values, torch.arange(slots).expand(layers, slots)):
        raise ValueError("Bounded EPLB placement must permute the physical slots")
    maps = torch.full((layers, slots), -1, dtype=torch.int32)
    maps[torch.arange(layers).unsqueeze(1), placement[:, begin:begin + local]] = torch.arange(
        local, dtype=torch.int32)
    return maps


def _map_still_bound(model, layer):
    runner = model.moe_layers[layer]
    emap = model._hdlab_expert_maps[layer]
    return (runner.expert_map is emap and runner.routed_experts.expert_map is emap
            and emap.data_ptr() == model._hdlab_expert_map_ptrs[layer])


def fold_expert_maps(model, placement, layers=None):
    """Write the placement into the bound expert maps in place (stable data_ptr)."""
    maps = model._hdlab_expert_maps
    composed = composed_expert_maps(placement, model._hdlab_slot_begin,
                                    model.num_local_physical_experts)
    if composed.shape[0] != len(maps):
        raise ValueError("Bounded EPLB placement and expert maps disagree on the layer count")
    for layer in range(len(maps)) if layers is None else layers:
        if not _map_still_bound(model, layer):
            raise RuntimeError("A V4.1 expert_map was replaced after bounded EPLB binding")
        maps[layer].copy_(composed[layer])


def expert_maps_match(model, placement):
    import torch

    try:
        composed = composed_expert_maps(placement, model._hdlab_slot_begin,
                                        model.num_local_physical_experts)
    except ValueError:
        return False
    maps = model._hdlab_expert_maps
    return len(maps) == composed.shape[0] and all(
        _map_still_bound(model, layer) and torch.equal(emap.cpu(), composed[layer])
        for layer, emap in enumerate(maps))


def check_expert_maps(maps, total, device):
    import torch

    spans = []
    for emap in maps:
        if (emap.dtype != torch.int32 or emap.shape != (total,) or emap.device != device
                or not emap.is_contiguous()):
            raise ValueError("Logical-id EPLB needs contiguous int32 expert maps on the rank device")
        spans.append((emap.data_ptr(), emap.data_ptr() + emap.nbytes))
    spans.sort()
    if any(end > start for (_, end), (start, _) in zip(spans, spans[1:])):
        raise ValueError("V4.1 MoE layers must not share expert_map storage")


def check_config(parallel):
    if os.environ.get("HDLAB_ENABLE_EPLB_PATCH", "1") == "0":
        raise ValueError("--enable-eplb conflicts with HDLAB_ENABLE_EPLB_PATCH=0")
    if (parallel.eplb_config.num_redundant_experts or getattr(parallel, "enable_elastic_ep", False)
            or parallel.expert_placement_strategy != "linear"
            or not parallel.enable_expert_parallel):
        raise ValueError("V4.1 bounded EPLB requires fixed, linear EP with zero redundant experts")
    if parallel.eplb_config.communicator != "torch_gloo":
        raise ValueError('V4.1 bounded EPLB requires --eplb-config \'{"communicator":"torch_gloo"}\'')


def prepare_model(model):
    # Older base images omit the MoE mixin. Use the local decoder layer order
    # (PP placeholders and dense layers have no ffn.experts).
    if not hasattr(model, "moe_layers"):
        blocks = [layer.ffn for layer in model.model.layers
                  if hasattr(getattr(layer, "ffn", None), "experts")]
        model.moe_layers = [block.experts for block in blocks]
        model.num_moe_layers = len(blocks)
        model.num_routed_experts = model.config.n_routed_experts
        model.num_logical_experts = model.num_physical_experts = model.num_routed_experts
        model.num_local_physical_experts = model.moe_layers[0].routed_experts.local_num_experts if blocks else 0
        model.num_redundant_experts = 0
        model.num_expert_groups = getattr(model.config, "n_group", 1)
        model.num_shared_experts = model.config.n_shared_experts or 0
    if not model.moe_layers or model.num_moe_layers != len(model.moe_layers):
        raise ValueError("Missing local V4.1 MoE runners")
    # The structural protocol is inspected before set_eplb_state is called.
    model.expert_weights = []
    model._hdlab_bounded_eplb = True


def with_rank_capacity(policy, device, group):
    import torch
    import torch.distributed as dist

    if os.environ.get("HDLAB_SM_WEIGHTED_EPLB", "1") == "0":
        return policy
    sm = torch.cuda.get_device_properties(device).multi_processor_count
    counts = [None] * dist.get_world_size(group)
    dist.all_gather_object(counts, sm, group=group)

    if dist.get_rank(group) == 0:
        logging.getLogger(__name__).info("Bounded EPLB SM counts in EP rank order: %s", counts)

    class RankCapacityPolicy(policy):
        _hdlab_ep_sm_counts = tuple(counts)

    return RankCapacityPolicy


def marlin_expert_rows(runner, local, device):
    import torch

    routed = runner.routed_experts
    names = ("w13_weight", "w13_weight_scale", "w2_weight", "w2_weight_scale")
    if runner.router.eplb_state is None or routed.local_num_experts != local:
        raise ValueError("V4.1 FusedMoE must initialize its router with enable_eplb=True")
    method = routed.quant_method
    if method.is_monolithic or method.mxfp4_backend.name not in ("MARLIN", "BATCHED_MARLIN"):
        raise ValueError("V4.1 bounded EPLB requires modular MXFP4 Marlin experts")
    tensors = [getattr(routed, name).detach() for name in names]
    if any(t.ndim != 3 or t.shape[0] != local or not t.is_cuda or
           t.device != device or not t.is_contiguous() for t in tensors):
        raise ValueError("Expected contiguous expert-major Marlin tensors on the rank device")
    w13, s13, w2, s2 = tensors
    experts = method.moe_kernel.fused_experts
    if experts.w1_scale.data_ptr() != s13.data_ptr() or experts.w2_scale.data_ptr() != s2.data_ptr():
        raise ValueError("Active Marlin kernels must reference the registered group scales")
    hidden, intermediate = w13.shape[1] * 16, w2.shape[1] * 16
    if (w13.dtype != torch.int32 or w2.dtype != torch.int32
            or s13.dtype != torch.float8_e8m0fnu or s2.dtype != torch.float8_e8m0fnu
            or w13.shape[2] != 4 * intermediate or w2.shape[2] != 2 * hidden
            or s13.shape[1:] != (hidden // 32, 2 * intermediate)
            or s2.shape[1:] != (intermediate // 32, hidden)):
        raise ValueError("Unsupported repacked MXFP4 weight or E8M0 group-scale layout")
    # Reject additional expert parameters (biases, alternate quantization).
    # The native enumerator also excludes router parameters and shared scales.
    registered = {(t.data_ptr(), t.numel() * t.element_size())
                  for t in runner.get_expert_weights() if t.numel()}
    if registered != {(t.data_ptr(), t.numel() * t.element_size()) for t in tensors}:
        raise ValueError("Unexpected migratable V4.1 expert parameters")
    return [t.view(torch.uint8).view(local, -1) for t in tensors]


def bind_state(model, expert_load_view, logical_to_physical_map, logical_replica_count):
    import torch
    import torch.distributed as dist
    from vllm.distributed import get_ep_group
    from vllm.utils.gpu_sync_debug import gpu_sync_allowed

    group = get_ep_group().cpu_group
    ranks = dist.get_world_size(group)
    # Logical-id routing keeps the fused SM80 router: each layer's persistent
    # expert_map maps logical ids to local slots and follows every swap.
    logical_ids = os.environ.get("HDLAB_EPLB_KEEP_FUSED_ROUTER", "1") != "0"
    maps = []
    try:
        local = model.num_local_physical_experts
        begin = dist.get_rank(group) * local
        total = ranks * local
        expected = [-1] * total
        expected[begin:begin + local] = range(local)
        rows = []
        if (total != model.num_logical_experts or total != model.num_routed_experts
                or expert_load_view.shape != (model.num_moe_layers, total)
                or logical_replica_count.shape != expert_load_view.shape
                or logical_to_physical_map.shape != (*expert_load_view.shape, 1)
                or not expert_load_view.is_contiguous()
                or not logical_to_physical_map.is_contiguous()):
            raise ValueError("V4.1 EPLB metadata must have one physical slot per logical expert")
        # Checkpoint weights load in linear slot order, so the first placement must be linear too.
        with gpu_sync_allowed():
            start = logical_to_physical_map[..., 0].cpu().long()
        if not torch.equal(start, torch.arange(total).expand_as(start)):
            raise ValueError("V4.1 bounded EPLB must start from the linear expert placement")
        for runner in model.moe_layers:
            with gpu_sync_allowed():
                if runner.expert_map is not runner.routed_experts.expert_map:
                    raise ValueError("Runner and routed experts must share the same expert_map")
                if runner.expert_map is None or runner.expert_map.tolist() != expected:
                    raise ValueError("V4.1 expert_map disagrees with EP rank and linear slot order")
            rows.append(marlin_expert_rows(runner, local, expert_load_view.device))
            maps.append(runner.routed_experts.expert_map)
        if logical_ids and not all(_routes_through_eplb_hook(r.router) for r in model.moe_layers):
            logging.getLogger(__name__).warning(
                "Bounded EPLB keeps physical-id routing: the router does not use _apply_eplb_mapping")
            logical_ids = False
        if logical_ids:
            check_expert_maps(maps, total, expert_load_view.device)
            if len({id(r.router.eplb_state) for r in model.moe_layers}) != len(model.moe_layers):
                raise ValueError("Each V4.1 MoE layer needs its own router EPLB state")
        for index, layer in enumerate(model.moe_layers):
            layer.set_eplb_state(moe_layer_idx=index, expert_load_view=expert_load_view,
                                 logical_to_physical_map=logical_to_physical_map,
                                 logical_replica_count=logical_replica_count)
        model._hdlab_staging = make_staging(rows)
        signature = (local, logical_ids, [[w.shape[1] for w in layer] for layer in rows])
    except Exception as exc:
        signature = f"Invalid expert layout: {exc}"
    signatures = [None] * ranks
    dist.all_gather_object(signatures, signature, group=group)
    if isinstance(signature, str) or any(sig != signature for sig in signatures):
        raise ValueError(f"Incompatible V4.1 Marlin layouts across EP ranks: {signatures}")

    model.expert_weights = rows
    model._hdlab_expert_maps = maps if logical_ids else None
    model._hdlab_slot_begin = begin
    if logical_ids:
        model._hdlab_expert_map_ptrs = [emap.data_ptr() for emap in maps]
        # Install only after every rank agreed, so all ranks route the same way.
        for runner in model.moe_layers:
            runner.router._apply_eplb_mapping = types.MethodType(_record_logical_ids, runner.router)
            runner.router.eplb_state.hdlab_logical_ids = True
    if dist.get_rank(group) == 0:
        logging.getLogger(__name__).info(
            "Bounded EPLB registered %d layers, %d local slots, %d staging bytes, %s routing",
            len(rows), local, model._hdlab_staging.numel(),
            "logical-id (fused router kept)" if logical_ids else "physical-id")


def logical_loads(state):
    # The pinned ring is written on the inference stream. Only maintenance
    # waits for it. Sum physical counts before moving the small result to CUDA.
    import torch

    mapping = state.physical_to_logical_map
    torch.cuda.synchronize(mapping.device)
    physical = state.expert_load_window.sum(dim=0, dtype=torch.int64).to(mapping.device)
    return torch.zeros_like(physical).scatter_(1, mapping.long(), physical)


def make_staging(weights):
    import torch

    chunk = max(1, min(2 << 20, max(w.shape[1] for layer in weights for w in layer)))
    return torch.empty((2, 2, chunk), dtype=torch.uint8, device="cpu",
                       pin_memory=torch.cuda.is_available())


def bounded_swaps(old, proposed, loads, capacities, local, layers_moved):
    """Pick disjoint exchanges toward the proposal and score the actual partial map."""
    import math
    import numpy as np

    max_layers = int(os.environ.get("HDLAB_EPLB_MAX_LAYERS_PER_STEP", "4"))
    max_swaps = int(os.environ.get("HDLAB_EPLB_MAX_SWAPS_PER_LAYER", "2"))
    min_gain = float(os.environ.get("HDLAB_EPLB_MIN_IMBALANCE_GAIN", "0.05"))
    if min(max_layers, max_swaps) < 0 or not math.isfinite(min_gain) or not 0 <= min_gain <= 1:
        raise ValueError("Invalid bounded EPLB move budget or gain threshold")
    limit = max_layers - layers_moved
    slots = np.arange(old.shape[1])
    ranks = slots // local
    cap = np.asarray(capacities, dtype=np.float64)
    if (not np.array_equal(np.sort(old, axis=1), np.broadcast_to(slots, old.shape))
            or not np.array_equal(np.sort(proposed, axis=1), np.broadcast_to(slots, old.shape))
            or loads.shape != old.shape or np.any(loads < 0)
            or cap.shape != (old.shape[1] // local,) or not np.all(cap > 0)):
        raise ValueError("Invalid EPLB maps, logical loads or rank capacities")
    slot_load = np.take_along_axis(loads, old, axis=1)
    work = slot_load.reshape(len(old), len(cap), local).sum(axis=2, dtype=np.float64)
    peaks = (work / cap).max(axis=1)
    # Highest imbalance first. Stable ordering breaks ties by layer index.
    order = np.argsort(-peaks / np.maximum(work.sum(axis=1), 1), kind="stable")
    plan = []
    for layer in order:
        if len(plan) >= limit or not max_swaps:
            break
        if not peaks[layer]:
            continue
        dst = np.argsort(proposed[layer])[old[layer]]
        peer = ranks[dst]
        eligible = (peer != ranks) & (peer != peer[dst])
        delta = slot_load[layer] - slot_load[layer, dst]
        balance = work[layer]
        swaps = []
        for _ in range(min(max_swaps, len(slots) // 2)):
            # Reduction in sum(work**2/capacity) after exchanging the two slots.
            score = delta * (2 * (balance[ranks] / cap[ranks] - balance[peer] / cap[peer])
                             - delta * (1 / cap[ranks] + 1 / cap[peer]))
            score[~eligible] = 0
            i = int(np.argmax(score))
            if score[i] <= 0:
                break
            j = int(dst[i])
            swaps.append((i, j))
            balance[ranks[i]] -= delta[i]
            balance[peer[i]] += delta[i]
            eligible &= (slots != i) & (slots != j) & (dst != i) & (dst != j)
        gain = (peaks[layer] - (balance / cap).max()) / peaks[layer]
        if swaps and gain > 0 and gain >= min_gain:
            plan.append((int(layer), swaps))
    return plan


def exchange_rows(weights, swaps, group, staging):
    """Post both directions before waiting. Rank-disjoint pairs progress independently."""
    import torch.distributed as dist

    rank = dist.get_rank(group)
    peers = dist.get_process_group_ranks(group)
    local = weights[0].shape[0]
    chunk = staging.shape[-1]
    # Every participant follows the root's order for shared ranks. Idle ranks
    # skip a pair immediately. No rank needs a third participant to complete it.
    for a, b in swaps:
        ra, sa = divmod(a, local)
        rb, sb = divmod(b, local)
        if rank not in (ra, rb):
            continue
        slot, peer = (sa, peers[rb]) if rank == ra else (sb, peers[ra])
        pending = [None, None]

        def finish(bank):
            if pending[bank] is not None:
                requests, row = pending[bank]
                for request in requests:
                    request.wait()
                row.copy_(staging[bank, 1, :row.numel()])
                pending[bank] = None

        bank = 0
        for weight in weights:
            for row in weight[slot].split(chunk):
                finish(bank)
                send, recv = staging[bank, :, :row.numel()].unbind()
                send.copy_(row)
                requests = dist.batch_isend_irecv([
                    dist.P2POp(dist.isend, send, peer, group),
                    dist.P2POp(dist.irecv, recv, peer, group),
                ])
                pending[bank] = requests, row
                bank ^= 1
        finish(0)
        finish(1)


def rearrange(state, new, group, is_profile, rank_mapping, logical_load, policy, layers_moved):
    import torch
    import torch.distributed as dist

    device = state.physical_to_logical_map.device
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    if rank_mapping is not None:
        raise ValueError("Bounded EPLB requires a fixed EP group")
    if is_profile:
        return 0
    old = state.physical_to_logical_map.cpu()
    weights = state.model.expert_weights
    local = state.model.num_local_physical_experts
    ranks = dist.get_world_size(group)
    expected = (len(weights), local * ranks)
    folded = getattr(state.model, "_hdlab_expert_maps", None) is not None
    ready = (old.shape == expected and new.shape == expected and new.device.type == "cpu"
             and old.dtype == new.dtype == torch.int64 and new.is_contiguous()
             and not getattr(state, "_hdlab_swap_in_progress", False)
             and (not folded or expert_maps_match(state.model, old)))
    failed = torch.tensor(int(not ready), device="cpu")
    dist.all_reduce(failed, group=group)
    if failed.item():
        raise RuntimeError("Invalid V4.1 placement, stale expert_map or interrupted swap; "
                           "reload all workers")
    root = dist.get_global_rank(group, 0)
    agreed = old.clone()
    dist.broadcast(agreed, root, group)
    mismatch = torch.tensor(int(not torch.equal(old, agreed)), device="cpu")
    dist.all_reduce(mismatch, group=group)
    if mismatch.item():
        raise RuntimeError("EP ranks disagree on the current physical placement")

    message = [None]
    if dist.get_rank(group) == 0:
        try:
            if os.environ.get("HDLAB_SM_WEIGHTED_EPLB", "1") == "0":
                capacity = [1] * ranks
            else:
                capacity = policy._hdlab_ep_sm_counts
            message[0] = bounded_swaps(old.numpy(), new.numpy(), logical_load.cpu().numpy(),
                                       capacity, local, layers_moved)
        except Exception as exc:
            message[0] = f"Invalid bounded EPLB plan: {exc}"
    dist.broadcast_object_list(message, src=root, group=group)
    plan = message[0]
    if isinstance(plan, str):
        raise ValueError(plan)
    # The upstream commit consumes this tensor even when every layer is skipped.
    new.copy_(agreed)
    if not plan:
        return 0
    state._hdlab_swap_in_progress = True
    for layer, swaps in plan:
        exchange_rows(weights[layer], swaps, group, state.model._hdlab_staging)
        for a, b in swaps:
            new[layer, a] = agreed[layer, b]
            new[layer, b] = agreed[layer, a]
            # Dummy steps advance the schedule without overwriting a ring row.
            # Surviving samples must follow their logical expert into its new slot.
            history = state.expert_load_window[:, layer]
            saved = history[:, a].clone()
            history[:, a].copy_(history[:, b])
            history[:, b].copy_(saved)
    if folded:
        state._hdlab_moved_layers = [layer for layer, _ in plan]
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    dist.barrier(group)
    if dist.get_rank(group) == 0:
        logging.getLogger(__name__).info("Bounded EPLB exchanged %d slot pairs across %d layers",
                                         sum(len(swaps) for _, swaps in plan), len(plan))
    return len(plan)

# END installed runtime


def replace_once(source, old, new):
    if source.count(new) == 1:
        return source
    if source.count(old) != 1:
        raise ValueError(f"Unsupported vLLM source layout at {old.strip()[:100]!r}")
    return source.replace(old, new, 1)


def patch_model(source, *, has_dspark=False):
    import ast

    # Some images inline the expert factory instead of inheriting the V4
    # constructor. Thread the flag into that factory before it builds the router.
    lines = source.splitlines(keepends=True)
    for cls in ast.parse(source).body:
        if not isinstance(cls, ast.ClassDef) or cls.name != "DeepseekV4MoE":
            continue
        for method in reversed(cls.body):
            if not isinstance(method, ast.FunctionDef):
                continue
            factories = [call for call in ast.walk(method) if isinstance(call, ast.Call)
                         and isinstance(call.func, ast.Name)
                         and call.func.id in ("FusedMoE", "FusedMoEFactory")]
            for call in sorted(factories, key=lambda n: n.lineno, reverse=True):
                args = {arg.arg for arg in method.args.args + method.args.kwonlyargs}
                flag = next((kw.value for kw in call.keywords if kw.arg == "enable_eplb"), None)
                if flag is not None:
                    if isinstance(flag, ast.Constant) and flag.value is False:
                        line = lines[flag.lineno - 1]
                        if "vllm_config" not in args or line[flag.col_offset:flag.end_col_offset] != "False":
                            raise ValueError("Cannot safely replace the disabled V4.1 expert factory flag")
                        lines[flag.lineno - 1] = (line[:flag.col_offset] +
                                                  "vllm_config.parallel_config.enable_eplb" +
                                                  line[flag.end_col_offset:])
                    continue
                if ("vllm_config" not in args or not call.keywords or
                        any(kw.arg is None for kw in call.keywords)):
                    raise ValueError("Cannot safely pass enable_eplb to the V4.1 expert factory")
                first = call.keywords[0]
                indent = lines[first.lineno - 1][:first.col_offset]
                if indent.strip():
                    raise ValueError("Expected a separate line for V4.1 factory keywords")
                lines.insert(first.lineno - 1, indent + "enable_eplb=vllm_config.parallel_config.enable_eplb,\n")
    source = "".join(lines)

    # DSpark appends decoder layers beyond the target depth. Its stand-alone
    # drafter does not register a MoE model with EPLB. Pass a private config
    # to its factory so the draft router keeps using its static placement.
    draft = "        if extract_layer_index(prefix) >= config.num_hidden_layers:"
    moe_ctor = next((method for cls in ast.parse(source).body
                     if isinstance(cls, ast.ClassDef) and cls.name == "DeepseekV4MoE"
                     for method in cls.body if getattr(method, "name", None) == "__init__"), None)
    draft_in_moe = moe_ctor is not None and draft in ast.get_source_segment(source, moe_ctor)
    if not draft_in_moe and (has_dspark or "dspark" in source.lower()):
        raise ValueError("Missing DSpark draft-layer EPLB exclusion anchor")
    if draft_in_moe:
        source = replace_once(source, draft, draft + """
            if vllm_config.parallel_config.enable_eplb:
                from copy import copy
                vllm_config = copy(vllm_config)
                vllm_config.parallel_config = copy(vllm_config.parallel_config)
                vllm_config.parallel_config.enable_eplb = False""")
    classes = [node for node in ast.parse(source).body if isinstance(node, ast.ClassDef)
               and node.name in ("DeepseekV41LLMForCausalLM", "DeepseekV4ForCausalLM",
                                 "DeepseekV41ForCausalLM")]
    if len(classes) != 1:
        raise ValueError("Expected one V4.1 causal language model")
    cls = classes[0]
    marker = "# HDLAB bounded V4.1 EPLB"
    ctor = next((n for n in cls.body if getattr(n, "name", None) == "__init__"), None)
    if ctor is None or not ctor.body:
        raise ValueError("Missing V4.1 constructor")
    if marker in ast.get_source_segment(source, ctor):
        return source
    if any(getattr(n, "name", "") == "set_eplb_state" for n in cls.body):
        raise ValueError("Review the new native V4.1 set_eplb_state before patching")
    lines = source.splitlines(keepends=True)
    if ast.unparse(ctor.body[0]) != "super().__init__()" or any(
            isinstance(n, ast.Return) for n in ast.walk(ctor)):
        raise ValueError("Unsupported V4.1 constructor")
    module = "vllm.distributed.eplb.hdlab_dsv41"
    extra = f"""
        if vllm_config.parallel_config.enable_eplb:
            from {module} import prepare_model
            prepare_model(self)

    def set_eplb_state(self, expert_load_view, logical_to_physical_map, logical_replica_count):
        from {module} import bind_state
        bind_state(self, expert_load_view, logical_to_physical_map, logical_replica_count)
"""
    if not any("MixtureOfExperts" in ast.unparse(base) for base in cls.bases) and not any(
            getattr(n, "name", "") == "update_physical_experts_metadata" for n in cls.body):
        extra += """
    def update_physical_experts_metadata(self, num_physical_experts, num_local_physical_experts):
        if (num_physical_experts != self.num_physical_experts or
                num_local_physical_experts != self.num_local_physical_experts):
            raise ValueError("V4.1 bounded EPLB uses fixed physical slots")
"""
    lines.insert(ctor.end_lineno, extra)
    lines.insert(ctor.body[0].end_lineno, f"""        {marker}
        if vllm_config.parallel_config.enable_eplb:
            from {module} import check_config
            check_config(vllm_config.parallel_config)
""")
    return "".join(lines)


def patch_state(s):
    if s.count("new_physical_to_logical_map = self.policy.rebalance_experts(") != 1:
        raise ValueError("Missing synchronous in-process EPLB policy call")
    anchor = "        self.is_async = self.parallel_config.eplb_config.use_async"
    s = replace_once(s, anchor, anchor + '''
        bounded = getattr(model, "_hdlab_bounded_eplb", False)
        if any(getattr(ms.model, "_hdlab_bounded_eplb", False) != bounded
               for ms in self.model_states.values()):
            raise ValueError("Separate bounded EPLB and ordinary EPLB model states")
        if bounded:
            if self.is_async:
                logger.info("V4.1 Marlin in-place EPLB uses synchronous weight swaps")
            self.is_async = False''')
    anchor = "        self.policy = EPLB_POLICIES[policy_type]"
    s = replace_once(s, anchor, anchor + '''
        if bounded:
            from vllm.distributed.eplb.hdlab_dsv41 import with_rank_capacity
            self.policy = with_rank_capacity(self.policy, self.device, get_ep_group().cpu_group)''')
    s = replace_once(s, "max_slots_per_logical_expert = MAX_EXPERT_REDUNDANCY + 1",
                     "max_slots_per_logical_expert = 1 if bounded else MAX_EXPERT_REDUNDANCY + 1")
    anchor = '''                self.expert_load_window_size,
                model.num_moe_layers,
                model.num_physical_experts,
            ),
            dtype=torch.int32,
            device=self.device,'''
    s = replace_once(s, anchor, anchor.replace("device=self.device,",
                     'device="cpu" if bounded else self.device,\n            pin_memory=bounded,'))
    anchor = '].copy_(eplb_model_state.expert_load_pass)'
    s = replace_once(s, anchor, '].copy_(eplb_model_state.expert_load_pass, non_blocking=eplb_model_state.expert_load_window.is_cpu)')
    anchor = "            invalid_idx = eplb_model_state.model.num_logical_experts"
    s = replace_once(s, anchor, '''            if getattr(eplb_model_state.model, "_hdlab_bounded_eplb", False):
                from vllm.distributed.eplb.hdlab_dsv41 import logical_loads
                with gpu_sync_allowed():
                    global_expert_load_windows.append(logical_loads(eplb_model_state))
                continue
''' + anchor)
    anchor = "expert_buffer = [torch.empty_like(w) for w in model.expert_weights[0]]"
    s = replace_once(s, anchor, anchor.replace("= [", "= [] if bounded else ["))
    loop = "        for eplb_model_state, global_expert_load_window in zip("
    s = replace_once(s, loop, "        hdlab_layers_moved = 0\n" + loop)
    original = """                    rearrange_expert_weights_inplace(
                        eplb_model_state.physical_to_logical_map,
                        new_physical_to_logical_map,
                        eplb_model_state.model.expert_weights,
                        eplb_model_state.expert_buffer,
                        ep_group,
                        eplb_model_state.communicator,
                        is_profile,
                        rank_mapping,
                    )"""
    v1_call = """                            rearrange(eplb_model_state, new_physical_to_logical_map,
                                      get_ep_group().cpu_group, is_profile, rank_mapping)"""
    bounded = '''                    bounded_model = getattr(eplb_model_state.model, "_hdlab_bounded_eplb", False)
                    if bounded_model:
                        from vllm.distributed.eplb.hdlab_dsv41 import rearrange
                        with gpu_sync_allowed():
                            moved = rearrange(
                                eplb_model_state, new_physical_to_logical_map,
                                get_ep_group().cpu_group, is_profile, rank_mapping,
                                global_expert_load_window, self.policy, hdlab_layers_moved)
                            hdlab_layers_moved += moved
                    else:
'''
    ordinary = '\n'.join("    " + line for line in original.splitlines())
    if v1_call in s:
        v1 = '''                    if getattr(eplb_model_state.model, "_hdlab_bounded_eplb", False):
                        from vllm.distributed.eplb.hdlab_dsv41 import rearrange
                        with gpu_sync_allowed():
''' + v1_call + "\n                    else:\n" + ordinary
        s = replace_once(s, v1, bounded + ordinary)
    else:
        s = replace_once(s, original, bounded + ordinary)
    commit = """                        _commit_eplb_maps(
                            eplb_model_state,
                            new_physical_to_logical_map=new_physical_to_logical_map,
                        )"""
    guarded_commit = "                    if not is_profile and (not bounded_model or moved):\n" + commit
    s = replace_once(s, "                    if not is_profile:\n" + commit, guarded_commit)
    end_commit = """    src = new_replica_count
    dst = model_state.logical_replica_count
    dst.copy_(src, non_blocking=True)"""
    s = replace_once(s, end_commit, end_commit + """
    if getattr(model_state.model, "_hdlab_expert_maps", None) is not None:
        from vllm.distributed.eplb.hdlab_dsv41 import fold_expert_maps
        with gpu_sync_allowed():
            fold_expert_maps(model_state.model, new_physical_to_logical_map,
                             getattr(model_state, "_hdlab_moved_layers", None))
        model_state._hdlab_moved_layers = None""")
    anchor = guarded_commit
    return replace_once(s, anchor, anchor + """
                        if getattr(eplb_model_state.model, "_hdlab_bounded_eplb", False):
                            eplb_model_state._hdlab_swap_in_progress = False""")


def patch_capacity(source):
    # Module 5 may already provide the legacy local-device capacity probe.
    legacy = '        sm_cap = None\n        if _hdlab_os.environ.get("HDLAB_SM_WEIGHTED_EPLB", "1") != "0":'
    hook = '''        sm_cap = getattr(cls, "_hdlab_ep_sm_counts", None)
        if sm_cap is not None and len(sm_cap) != num_packs:
            sm_cap = None
        if sm_cap is None and _hdlab_os.environ.get("HDLAB_SM_WEIGHTED_EPLB", "1") != "0":'''
    if "HDLAB_SM_WEIGHTED_EPLB" in source:
        return replace_once(source, legacy, hook)
    # Also support the standalone installer on the pristine default policy.
    anchor = "        # Run the packing algorithm"
    source = replace_once(source, anchor, '''        sm_cap = getattr(cls, "_hdlab_ep_sm_counts", None)
        if sm_cap is not None and len(sm_cap) != num_packs:
            sm_cap = None
''' + anchor)
    return replace_once(source, "pack = int(np.argmin(weights_row))",
                        "pack = int(np.argmin(weights_row if sm_cap is None else weights_row / sm_cap))")


def prepare_outputs(root):
    from pathlib import Path

    models = [root / "models" / name / "nvidia/model.py" for name in ("deepseek_v4_1", "deepseek_v41")]
    models = {path.resolve() for path in models if path.is_file()}
    if not models:
        raise ValueError("Missing V4.1 NVIDIA model source")
    state = root / "distributed/eplb/eplb_state.py"
    runtime = state.with_name("hdlab_dsv41.py")
    # Validate every anchor and compile all outputs before changing the install.
    script = Path(__file__).read_text()
    body = script.split("# BEGIN installed runtime\n", 1)[1].split("# END installed runtime", 1)[0]
    outputs = {runtime: "# SPDX-License-Identifier: Apache-2.0\n" + body,
               state: patch_state(state.read_text())}
    router = root / "model_executor/layers/fused_moe/router/fused_moe_router.py"
    replay = "        if self._routing_replay_out is not None:"
    outputs[router] = replace_once(router.read_text(), replay, replay + """
            replay_topk_ids = topk_ids
            if getattr(getattr(self, "eplb_state", None), "hdlab_logical_ids", False):
                from vllm.distributed.eplb.hdlab_dsv41 import replay_ids
                replay_topk_ids = replay_ids(self, topk_ids)""")
    outputs[router] = replace_once(outputs[router], "                topk_ids.to(torch.int16)",
                                   "                replay_topk_ids.to(torch.int16)")
    policy = state.parent / "policy/default.py"
    outputs[policy] = patch_capacity(policy.read_text())
    for model in models:
        dspark = (model.with_name("dspark.py").is_file()
                  or (root / "v1/worker/gpu/spec_decode/dspark").is_dir())
        outputs[model] = patch_model(model.read_text(), has_dspark=dspark)
    for path, source in outputs.items():
        compile(source, str(path), "exec")
    return outputs


def install(root):
    from pathlib import Path
    import tempfile

    mode = os.environ.get("HDLAB_ENABLE_EPLB_PATCH", "auto")
    if mode == "0":
        return
    try:
        outputs = prepare_outputs(root)
    except (FileNotFoundError, ValueError, SyntaxError) as exc:
        if mode == "1":
            raise
        print(f"WARNING: skipping bounded V4.1 EPLB installation: {exc}")
        return
    for path, source in outputs.items():
        if path.exists() and path.read_text() == source:
            continue
        with tempfile.NamedTemporaryFile("w", dir=path.parent, delete=False) as tmp:
            tmp.write(source)
        temp = Path(tmp.name)
        try:
            temp.chmod((path.stat().st_mode & 0o777) if path.exists() else 0o644)
            temp.replace(path)
        finally:
            temp.unlink(missing_ok=True)


if __name__ == "__main__":
    import argparse
    from pathlib import Path

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--vllm-root", type=Path, default=Path("/usr/local/lib/python3.12/dist-packages/vllm"))
    install(parser.parse_args().vllm_root)
