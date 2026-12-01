# SPDX-License-Identifier: Apache-2.0
"""Idempotently patch vLLM's native OffloadingConnector for DeepSeek-V4.1 hybrid KV caches.

DeepSeek-V4.1 registers multiple KV cache groups wrapped in UniformTypeKVCacheSpecs:
  - Full-attention MLA + DSA Indexer group(s) (FullAttentionSpec / MLAAttentionSpec)
  - Sliding-window attention group(s) (SlidingWindowSpec / SlidingWindowMLASpec)
  - Per-request CompressorStateCache scratch group (CircularBufferSpec, block_size=8,
    max_num_blocks_per_req=1, prefix_cacheable=False)

This clean-room Apache-2.0 patch makes two minimal changes:
1. offloading/config.py:
   - Exclude CircularBufferSpec (including UniformTypeKVCacheSpecs wrapping it) from
     the tokens_per_block % tokens_per_hash divisibility assertion.
   - Enable replicated_layout (single deduplicated /dev/shm copy across TP ranks,
     4x capacity on TP4) when all non-CircularBufferSpec attention layers have
     num_kv_heads == 1 on single-node mp TP-only MLA models.
2. offloading/scheduler.py:
   - Unwrap UniformTypeKVCacheSpecs via .first_spec in get_sliding_window_size_in_chunks()
     and return 0 for CircularBufferSpec.
   - Mark CircularBufferSpec groups as skip_offload=True in GroupOffloadConfig and
     skip them in lookup, touch, key generation, and store/load block collection while
     keeping group_sizes / block_indices aligned with len(kv_cache_groups).
"""
import os
from pathlib import Path

VLLM = Path(
    os.environ.get("HDLAB_VLLM_ROOT", "/usr/local/lib/python3.12/dist-packages/vllm")
)

# ---------------------------------------------------------------------------
# 1. offloading/config.py
# ---------------------------------------------------------------------------
cfg_p = VLLM / "distributed/kv_transfer/kv_connector/v1/offloading/config.py"
src = cfg_p.read_text()
new_rep = """    _hf_model_type = str(
        getattr(vllm_config.model_config.hf_text_config, "model_type", "") or ""
    )
    _mla_spec_names = (
        "MLAAttentionSpec",
        "SlidingWindowMLASpec",
        "HiddenStateCacheSpec",
        "KpoolTailSpec",
        "RSWASpec",
    )
    _all_non_cb_replicated_mla = (
        vllm_config.model_config.use_mla
        and len(kv_cache_config.kv_cache_groups) >= 1
        and all(
            isinstance(spec, AttentionSpec)
            and spec.num_kv_heads == 1
            and spec.page_size_bytes > 0
            and (
                type(spec).__name__ in _mla_spec_names
                or _hf_model_type.startswith("deepseek_v")
            )
            for group in kv_cache_config.kv_cache_groups
            if not _is_circular_buffer_spec(group.kv_cache_spec)
            for spec in iter_layer_specs(group.kv_cache_spec)
        )
    )
    replicated_layout = (
        vllm_config.model_config.use_mla
        and worker_kv_bytes_per_block > 0
        and (
            (
                type(single_group_spec) is MLAAttentionSpec
                and worker_kv_bytes_per_block
                == single_group_spec.page_size_bytes
                * len(kv_cache_config.kv_cache_groups[0].layer_names)
            )
            or _all_non_cb_replicated_mla
        )
        # Safe boundary: TP-only, single-node mp, no PP/CP/DCP sharding.
        and parallel_config.tensor_parallel_size > 1
        and parallel_config.pipeline_parallel_size == 1
        and parallel_config.prefill_context_parallel_size == 1
        and parallel_config.decode_context_parallel_size == 1
        and parallel_config.world_size == parallel_config.tensor_parallel_size
        and parallel_config.distributed_executor_backend == "mp"
        and parallel_config.nnodes_within_dp == 1
    )"""
if "HDLAB_DSV41_OFFLOAD" not in src:
    old_imp = """from vllm.v1.kv_cache_interface import (
    AttentionSpec,
    FullAttentionSpec,"""
    new_imp = """from vllm.v1.kv_cache_interface import (
    AttentionSpec,
    CircularBufferSpec,
    FullAttentionSpec,"""
    if src.count(old_imp) != 1:
        raise SystemExit("config.py import anchor not found")
    src = src.replace(old_imp, new_imp, 1)

    old_imp2 = """    SlidingWindowSpec,
    iter_layer_specs,
)"""
    new_imp2 = """    SlidingWindowSpec,
    UniformTypeKVCacheSpecs,
    iter_layer_specs,
)


def _is_circular_buffer_spec(spec: KVCacheSpec) -> bool:
    if isinstance(spec, UniformTypeKVCacheSpecs):
        return isinstance(spec.first_spec, CircularBufferSpec)
    return isinstance(spec, CircularBufferSpec)"""
    if src.count(old_imp2) != 1:
        raise SystemExit("config.py import2 anchor not found")
    src = src.replace(old_imp2, new_imp2, 1)

    old_div = """    _, tokens_per_hash = resolve_kv_cache_block_sizes(kv_cache_config, vllm_config)
    for group in groups:
        assert group.tokens_per_block % tokens_per_hash == 0, (
            f"tokens_per_block={group.tokens_per_block} not divisible by "
            f"tokens_per_hash={tokens_per_hash}. "
            f"Hybrid models (e.g. Mamba+Attention) need "
            f"--enable-prefix-caching to align block sizes."
        )"""
    new_div = """    # HDLAB_DSV41_OFFLOAD: skip non-prefix-cacheable CircularBufferSpec scratch groups
    _, tokens_per_hash = resolve_kv_cache_block_sizes(kv_cache_config, vllm_config)
    for group, raw_group in zip(groups, kv_cache_config.kv_cache_groups):
        if _is_circular_buffer_spec(raw_group.kv_cache_spec):
            continue
        assert group.tokens_per_block % tokens_per_hash == 0, (
            f"tokens_per_block={group.tokens_per_block} not divisible by "
            f"tokens_per_hash={tokens_per_hash}. "
            f"Hybrid models (e.g. Mamba+Attention) need "
            f"--enable-prefix-caching to align block sizes."
        )"""
    if src.count(old_div) != 1:
        raise SystemExit("config.py divisibility anchor not found")
    src = src.replace(old_div, new_div, 1)

    old_rep = """    replicated_layout = (
        vllm_config.model_config.use_mla
        # Exact type: fail closed on wrappers and sliding-window variants.
        and type(single_group_spec) is MLAAttentionSpec
        # Page accounting: one MLA page per layer, no packed/mixed rows.
        and worker_kv_bytes_per_block > 0
        and worker_kv_bytes_per_block
        == single_group_spec.page_size_bytes
        * len(kv_cache_config.kv_cache_groups[0].layer_names)
        # Safe MVP boundary: TP-only, no other parallel axes.
        and parallel_config.tensor_parallel_size > 1
        and parallel_config.pipeline_parallel_size == 1
        and parallel_config.prefill_context_parallel_size == 1
        and parallel_config.decode_context_parallel_size == 1
        and parallel_config.world_size == parallel_config.tensor_parallel_size
        # Shared /dev/shm mmap layout is single-node mp only.
        and parallel_config.distributed_executor_backend == "mp"
        and parallel_config.nnodes_within_dp == 1
    )"""

    if src.count(old_rep) != 1:
        raise SystemExit("config.py replicated_layout anchor not found")
    src = src.replace(old_rep, new_rep, 1)

    print("Patched offloading/config.py for DeepSeek-V4.1 CircularBufferSpec + replicated_layout")
else:
    print("offloading/config.py already patched")

# Apply on both fresh and previously patched installations.
old_sizes = "{group.tokens_per_block for group in groups}"
new_sizes = """{
            group.tokens_per_block
            for group, raw in zip(groups, kv_cache_config.kv_cache_groups)
            if not _is_circular_buffer_spec(raw.kv_cache_spec)
        }"""
layout_start = '    _mla_spec_names = ('
layout_end = '    replicated_layout = ('
# Hybrid dedup depends on the model's actual replicated latent representation.
# A per-rank head count of one alone says nothing about replication.
new_layout = """    _non_cb_specs = [
        spec for group in kv_cache_config.kv_cache_groups
        if not _is_circular_buffer_spec(group.kv_cache_spec)
        for spec in iter_layer_specs(group.kv_cache_spec)
    ]
    _all_non_cb_replicated_mla = (
        _hf_model_type == "deepseek_v41"
        and bool(_non_cb_specs)
        and all(
            type(spec) in (MLAAttentionSpec, SlidingWindowMLASpec, SlidingWindowSpec)
            and spec.num_kv_heads == 1 and spec.page_size_bytes > 0
            for spec in _non_cb_specs
        )
    )
"""
if new_layout not in src:
    if src.count(layout_start) != 1 or src.count(layout_end) != 1:
        raise SystemExit("missing or ambiguous replicated layout anchor")
    start = src.index(layout_start)
    end = src.index(layout_end, start)
    if src[start:end] != new_rep[new_rep.index(layout_start):new_rep.index(layout_end)]:
        raise SystemExit("unexpected replicated layout expression")
    src = src[:start] + new_layout + src[end:]
if new_sizes not in src:
    if src.count(old_sizes) != 1:
        raise SystemExit("missing or ambiguous offload block size anchor")
    src = src.replace(old_sizes, new_sizes)

# ---------------------------------------------------------------------------
# 2. offloading/scheduler.py
# ---------------------------------------------------------------------------
sch_p = VLLM / "distributed/kv_transfer/kv_connector/v1/offloading/scheduler.py"
s = sch_p.read_text()
replacements = [
        (
            """from vllm.v1.kv_cache_interface import (
    ChunkedLocalAttentionSpec,
    FullAttentionSpec,
    KVCacheConfig,
    KVCacheSpec,
    MambaSpec,
    SlidingWindowSpec,
)""",
            """from vllm.v1.kv_cache_interface import (
    ChunkedLocalAttentionSpec,
    CircularBufferSpec,
    FullAttentionSpec,
    KVCacheConfig,
    KVCacheSpec,
    MambaSpec,
    SlidingWindowSpec,
    UniformTypeKVCacheSpecs,
)


def _is_circular_buffer_spec(spec: KVCacheSpec) -> bool:
    if isinstance(spec, UniformTypeKVCacheSpecs):
        return isinstance(spec.first_spec, CircularBufferSpec)
    return isinstance(spec, CircularBufferSpec)""",
            "import CircularBufferSpec + UniformTypeKVCacheSpecs",
        ),
        (
            """    is_eagle_group: bool = False


def get_sliding_window_size_in_chunks(
    kv_cache_spec: KVCacheSpec, tokens_per_chunk: int
) -> int | None:
    if isinstance(kv_cache_spec, SlidingWindowSpec):""",
            """    is_eagle_group: bool = False
    # HDLAB_DSV41_OFFLOAD: True for non-prefix-cacheable CircularBufferSpec scratch groups.
    skip_offload: bool = False


def get_sliding_window_size_in_chunks(
    kv_cache_spec: KVCacheSpec, tokens_per_chunk: int
) -> int | None:
    if isinstance(kv_cache_spec, UniformTypeKVCacheSpecs):
        kv_cache_spec = kv_cache_spec.first_spec

    if isinstance(kv_cache_spec, CircularBufferSpec):
        return 0

    if isinstance(kv_cache_spec, SlidingWindowSpec):""",
            "GroupOffloadConfig + get_sliding_window_size_in_chunks",
        ),
        (
            """        full_attn_tokens_per_chunk: set[int] = set()
        for idx, tokens_per_block in enumerate(spec.tokens_per_block):
            kv_spec = kv_cache_config.kv_cache_groups[idx].kv_cache_spec
            sw = get_sliding_window_size_in_chunks(
                kv_spec, tokens_per_block * spec.blocks_per_chunk
            )
            if sw is None:
                full_attn_tokens_per_chunk.add(tokens_per_block * spec.blocks_per_chunk)""",
            """        full_attn_tokens_per_chunk: set[int] = set()
        for idx, tokens_per_block in enumerate(spec.tokens_per_block):
            kv_spec = kv_cache_config.kv_cache_groups[idx].kv_cache_spec
            if _is_circular_buffer_spec(kv_spec):
                continue
            sw = get_sliding_window_size_in_chunks(
                kv_spec, tokens_per_block * spec.blocks_per_chunk
            )
            if sw is None:
                full_attn_tokens_per_chunk.add(tokens_per_block * spec.blocks_per_chunk)""",
            "from_spec alignment scan",
        ),
        (
            """            kv_group_configs_list.append(
                GroupOffloadConfig(
                    group_idx=idx,
                    tokens_per_block=tokens_per_block,
                    tokens_per_chunk=tokens_per_block * spec.blocks_per_chunk,
                    hashes_per_chunk=(
                        (tokens_per_block * spec.blocks_per_chunk)
                        // spec.tokens_per_hash
                    ),
                    sliding_window_size_in_chunks=sw,
                    kv_cache_spec=kv_spec,
                    manager_cls=manager_cls,
                    kv_event_group_spec=get_offloading_event_group_spec(kv_cache_group),
                    is_eagle_group=idx in eagle_groups,
                    requires_cow_source=(
                        isinstance(kv_spec, MambaSpec)
                        and kv_spec.mamba_cache_mode == "align"
                    ),
                )
            )
        kv_group_configs = tuple(kv_group_configs_list)
        group_block_sizes = {config.tokens_per_block for config in kv_group_configs}""",
            """            is_cb = _is_circular_buffer_spec(kv_spec)
            kv_group_configs_list.append(
                GroupOffloadConfig(
                    group_idx=idx,
                    tokens_per_block=tokens_per_block,
                    tokens_per_chunk=tokens_per_block * spec.blocks_per_chunk,
                    hashes_per_chunk=(
                        0
                        if is_cb
                        else (tokens_per_block * spec.blocks_per_chunk)
                        // spec.tokens_per_hash
                    ),
                    sliding_window_size_in_chunks=sw,
                    kv_cache_spec=kv_spec,
                    manager_cls=manager_cls,
                    kv_event_group_spec=get_offloading_event_group_spec(kv_cache_group),
                    is_eagle_group=idx in eagle_groups,
                    requires_cow_source=(
                        isinstance(kv_spec, MambaSpec)
                        and kv_spec.mamba_cache_mode == "align"
                    ),
                    skip_offload=is_cb,
                )
            )
        kv_group_configs = tuple(kv_group_configs_list)
        group_block_sizes = {
            config.tokens_per_block
            for config in kv_group_configs
            if not config.skip_offload
        }""",
            "from_spec GroupOffloadConfig",
        ),
        (
            """            for config in kv_group_configs:
                if (
                    config.sliding_window_size_in_chunks is not None
                    and retention_interval % config.tokens_per_chunk != 0
                ):""",
            """            for config in kv_group_configs:
                if config.skip_offload:
                    continue
                if (
                    config.sliding_window_size_in_chunks is not None
                    and retention_interval % config.tokens_per_chunk != 0
                ):""",
            "retention_interval skip",
        ),
        (
            """    def update_offload_keys(self) -> None:
        for group_config, group_state in zip(
            self.config.kv_group_configs, self.group_states
        ):
            for req_block_hash in islice(""",
            """    def update_offload_keys(self) -> None:
        for group_config, group_state in zip(
            self.config.kv_group_configs, self.group_states
        ):
            if group_config.skip_offload:
                continue
            for req_block_hash in islice(""",
            "update_offload_keys skip",
        ),
        (
            """        num_chunks = num_offloadable_tokens // group_config.tokens_per_chunk""",
            """        if group_config.skip_offload:
            return 0
        num_chunks = num_offloadable_tokens // group_config.tokens_per_chunk""",
            "storable_chunks skip",
        ),
        (
            """    def update_num_hit_chunks(self, num_cached_tokens: int) -> None:
        for group_config, group_state in zip(
            self.config.kv_group_configs, self.group_states
        ):
            group_state.num_hit_chunks = (""",
            """    def update_num_hit_chunks(self, num_cached_tokens: int) -> None:
        for group_config, group_state in zip(
            self.config.kv_group_configs, self.group_states
        ):
            if group_config.skip_offload:
                continue
            group_state.num_hit_chunks = (""",
            "update_num_hit_chunks skip",
        ),
        (
            """        for group_config in self.config.kv_group_configs:
            if group_config.sliding_window_size_in_chunks is None:
                full_attention_groups.append(group_config.group_idx)
            else:
                sliding_window_groups.append(group_config.group_idx)""",
            """        for group_config in self.config.kv_group_configs:
            if group_config.skip_offload:
                continue
            if group_config.sliding_window_size_in_chunks is None:
                full_attention_groups.append(group_config.group_idx)
            else:
                sliding_window_groups.append(group_config.group_idx)""",
            "init lookup groups skip",
        ),
        (
            """    def _touch(self, req_status: RequestOffloadState):
        for group_config, group_state in zip(
            self.config.kv_group_configs, req_status.group_states
        ):
            if group_config.sliding_window_size_in_chunks is None:""",
            """    def _touch(self, req_status: RequestOffloadState):
        for group_config, group_state in zip(
            self.config.kv_group_configs, req_status.group_states
        ):
            if group_config.skip_offload:
                continue
            if group_config.sliding_window_size_in_chunks is None:""",
            "_touch skip",
        ),
        (
            """        if self._chunks_being_loaded:
            for group_config, group_state in zip(
                self.config.kv_group_configs, req_status.group_states
            ):
                tokens_per_chunk = group_config.tokens_per_chunk""",
            """        if self._chunks_being_loaded:
            for group_config, group_state in zip(
                self.config.kv_group_configs, req_status.group_states
            ):
                if group_config.skip_offload:
                    continue
                tokens_per_chunk = group_config.tokens_per_chunk""",
            "_lookup_complete_chunks being_loaded skip",
        ),
        (
            """            self._current_batch_allocated_block_ids.update(
                block.block_id for block in group_blocks if block.block_id != 0
            )

            tokens_per_block = group_config.tokens_per_block""",
            """            self._current_batch_allocated_block_ids.update(
                block.block_id for block in group_blocks if block.block_id != 0
            )
            if group_config.skip_offload:
                group_sizes.append(0)
                block_indices.append(0)
                continue

            tokens_per_block = group_config.tokens_per_block""",
            "update_state_after_alloc skip",
        ),
        (
            """            for group_config, group_state in zip(
                self.config.kv_group_configs, req_status.group_states
            ):
                num_chunks = req_status.storable_chunks(
                    group_config, group_state, num_offloadable_tokens
                )

                if group_config.requires_cow_source:
                    continue""",
            """            for group_config, group_state in zip(
                self.config.kv_group_configs, req_status.group_states
            ):
                if group_config.skip_offload:
                    continue
                num_chunks = req_status.storable_chunks(
                    group_config, group_state, num_offloadable_tokens
                )

                if group_config.requires_cow_source:
                    continue""",
            "_build_store_jobs collect skip",
        ),
        (
            """            for group_config, group_state in zip(
                self.config.kv_group_configs, req_status.group_states
            ):
                is_sliding_window = (
                    group_config.sliding_window_size_in_chunks is not None
                )""",
            """            for group_config, group_state in zip(
                self.config.kv_group_configs, req_status.group_states
            ):
                if group_config.skip_offload:
                    group_sizes.append(0)
                    block_indices.append(0)
                    continue
                is_sliding_window = (
                    group_config.sliding_window_size_in_chunks is not None
                )""",
            "_build_store_jobs emit skip",
        ),
        (
            """    def _sliding_window_lookup(
        self,
        keys: Sequence[OffloadKey],
        sliding_window_size: int,
        req_context: ReqContext,
    ) -> int | None:
        \"\"\"Return the end index (in `keys`) of the last run of
        `sliding_window_size` consecutive hits, scanning from the end.
        Returns 0 on miss, None if the backend deferred a lookup.\"\"\"
        defer_lookup = False
        consecutive_hits = 0
        for idx in range(len(keys) - 1, -1, -1):
            match self.manager.lookup(keys[idx], req_context):
                case LookupResult.HIT:
                    consecutive_hits += 1
                case LookupResult.HIT_PENDING:
                    # Block is in cache, just not readable yet — counts
                    # as hit for the consecutive streak. Don't break:
                    # keep scanning to let manager kick off async lookups.
                    defer_lookup = True
                    consecutive_hits += 1
                case LookupResult.RETRY:
                    # Block location uncertain — does not count as hit.
                    # Don't break: keep scanning to let manager kick off
                    # async lookups.
                    defer_lookup = True
                    consecutive_hits = 0
                case LookupResult.MISS:
                    consecutive_hits = 0
            if consecutive_hits == sliding_window_size:
                return idx + sliding_window_size if not defer_lookup else None
        return consecutive_hits if not defer_lookup else None""",
            """    def _sliding_window_lookup(
        self,
        keys: Sequence[OffloadKey],
        sliding_window_size: int,
        req_context: ReqContext,
        start_chunk_idx: int = 0,
        tokens_per_chunk: int = 0,
        alignment_tokens: int | None = None,
        drop_eagle_chunk: bool = False,
    ) -> int | None:
        \"\"\"Return the end index (in `keys`) of the last run of
        `sliding_window_size` consecutive hits, scanning from the end.
        Returns 0 on miss, None if the backend deferred a lookup.\"\"\"
        align = (
            alignment_tokens
            if alignment_tokens and tokens_per_chunk and tokens_per_chunk != alignment_tokens
            else 0
        )
        defer_lookup = False
        consecutive_hits = 0
        for idx in range(len(keys) - 1, -1, -1):
            if consecutive_hits == 0 and align:
                post_pop_chunks = start_chunk_idx + (
                    idx if drop_eagle_chunk else idx + 1
                )
                if (post_pop_chunks * tokens_per_chunk) % align != 0:
                    continue
            match self.manager.lookup(keys[idx], req_context):
                case LookupResult.HIT:
                    consecutive_hits += 1
                case LookupResult.HIT_PENDING:
                    # Block is in cache, just not readable yet — counts
                    # as hit for the consecutive streak. Don't break:
                    # keep scanning to let manager kick off async lookups.
                    defer_lookup = True
                    consecutive_hits += 1
                case LookupResult.RETRY:
                    # Block location uncertain — does not count as hit.
                    # Don't break: keep scanning to let manager kick off
                    # async lookups.
                    defer_lookup = True
                    consecutive_hits = 0
                case LookupResult.MISS:
                    consecutive_hits = 0
            if consecutive_hits == sliding_window_size:
                return idx + sliding_window_size if not defer_lookup else None
        if defer_lookup:
            return None
        if align and consecutive_hits > 0:
            post_pop = start_chunk_idx + (
                consecutive_hits - 1 if drop_eagle_chunk else consecutive_hits
            )
            rem = (post_pop * tokens_per_chunk) % align
            if rem:
                consecutive_hits = max(0, consecutive_hits - rem // tokens_per_chunk)
            if drop_eagle_chunk and consecutive_hits <= 1:
                consecutive_hits = 0
        return consecutive_hits""",
            "_sliding_window_lookup alignment",
        ),
        (
            """                    num_hit_chunks = self._sliding_window_lookup(
                        offload_keys,
                        required_window,
                        req_status.req_context,
                    )""",
            """                    num_hit_chunks = self._sliding_window_lookup(
                        offload_keys,
                        required_window,
                        req_status.req_context,
                        start_chunk_idx=start_chunk_idx,
                        tokens_per_chunk=tokens_per_chunk,
                        alignment_tokens=self.config.alignment_tokens,
                        drop_eagle_chunk=is_eagle_unverified,
                    )""",
            "_lookup_complete_chunks swa align args",
        ),
        (
            """            reachable_boundaries: tuple[int, ...] = ()
            if self.config.retention_interval is not None:
                reachable_boundaries = (req.num_prompt_tokens - 1,)
                if req.shared_prefix_boundary:
                    reachable_boundaries += (req.shared_prefix_boundary,)""",
            """            reachable_boundaries: tuple[int, ...] = ()
            eagle_replay_margin = 0
            if self.config.retention_interval is not None:
                reachable_boundaries = (req.num_prompt_tokens - 1,)
                if req.shared_prefix_boundary:
                    reachable_boundaries += (req.shared_prefix_boundary,)
                eagle_replay_margin = max(
                    (
                        g.tokens_per_chunk
                        for g in self.config.kv_group_configs
                        if g.is_eagle_group and not g.skip_offload
                    ),
                    default=0,
                )""",
            "_build_store_jobs eagle_replay_margin",
        ),
        (
            """                block_mask = group_config.manager_cls.reachable_block_mask(
                    start_block=start_chunk_idx * blocks_per_chunk,
                    end_block=num_chunks * blocks_per_chunk,
                    alignment_tokens=self.config.alignment_tokens,
                    kv_cache_spec=group_config.kv_cache_spec,
                    use_eagle=group_config.is_eagle_group,
                    retention_interval=self.config.retention_interval,
                    reachable_boundaries=reachable_boundaries,
                    dcp_world_size=self.config.dcp_world_size,
                )""",
            """                group_boundaries = reachable_boundaries
                if (
                    eagle_replay_margin > 0
                    and not group_config.is_eagle_group
                    and self.config.retention_interval is not None
                ):
                    group_boundaries = tuple(
                        b2
                        for b in reachable_boundaries
                        for b2 in (
                            (b, b - eagle_replay_margin)
                            if b >= eagle_replay_margin
                            else (b,)
                        )
                    )

                block_mask = group_config.manager_cls.reachable_block_mask(
                    start_block=start_chunk_idx * blocks_per_chunk,
                    end_block=num_chunks * blocks_per_chunk,
                    alignment_tokens=self.config.alignment_tokens,
                    kv_cache_spec=group_config.kv_cache_spec,
                    use_eagle=group_config.is_eagle_group,
                    retention_interval=self.config.retention_interval,
                    reachable_boundaries=group_boundaries,
                    dcp_world_size=self.config.dcp_world_size,
                )""",
            "_build_store_jobs reachable_boundaries non-eagle",
        ),
    ]
for old, new, label in replacements:
    if s.count(new) == 1 and old not in s.replace(new, "", 1):
        continue
    if s.count(old) != 1 or new in s:
        raise SystemExit(f"scheduler.py missing or ambiguous anchor: {label}")
    s = s.replace(old, new, 1)
if cfg_p.read_text() != src:
    cfg_p.write_text(src)
if s != sch_p.read_text():
    sch_p.write_text(s)

# ---------------------------------------------------------------------------
# 3. v1/core/single_type_kv_cache_manager.py (EAGLE sparse-retention boundary)
# ---------------------------------------------------------------------------
st_p = VLLM / "v1/core/single_type_kv_cache_manager.py"
st_src = st_p.read_text()
old_mask = """        if retention_interval is not None:
            for boundary_tokens in reachable_boundaries:
                aligned = boundary_tokens // alignment_tokens * alignment_tokens
                end = aligned // block_size + shift
                for j in range(max(start_block, end - need), min(end_block, end)):
                    mask[j - start_block] = True"""
new_mask = """        # HDLAB_DSV41_OFFLOAD: retain EAGLE exact-replay boundary when shift > 0
        if retention_interval is not None:
            for boundary_tokens in reachable_boundaries:
                aligned = boundary_tokens // alignment_tokens * alignment_tokens
                end = aligned // block_size + shift
                for j in range(max(start_block, end - need), min(end_block, end)):
                    mask[j - start_block] = True
                if shift and boundary_tokens >= shift * block_size:
                    aligned_replay = (
                        (boundary_tokens - shift * block_size)
                        // alignment_tokens
                        * alignment_tokens
                    )
                    if aligned_replay > 0 and aligned_replay != aligned:
                        end_replay = aligned_replay // block_size + shift
                        for j in range(
                            max(start_block, end_replay - need),
                            min(end_block, end_replay),
                        ):
                            mask[j - start_block] = True"""
if new_mask not in st_src:
    if st_src.count(old_mask) != 1:
        raise SystemExit("single_type_kv_cache_manager.py reachable_block_mask anchor not found")
    st_src = st_src.replace(old_mask, new_mask, 1)
    st_p.write_text(st_src)
    print("Patched single_type_kv_cache_manager.py for EAGLE sparse-retention replay boundary")
