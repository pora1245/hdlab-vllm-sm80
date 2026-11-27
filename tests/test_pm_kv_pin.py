# SPDX-License-Identifier: Apache-2.0
"""CPU tests of the fork's real hybrid cache and PM scheduler."""

import importlib.util
import json
import os
import pickle
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import torch
import test_pm_exclusive as exclusive
from vllm.sampling_params import SamplingParams
from vllm.utils.hashing import sha256
from vllm.v1.core.kv_cache_manager import KVCacheManager
from vllm.v1.core.kv_cache_utils import (
    get_group_id,
    get_request_block_hasher,
    init_none_hash,
)
from vllm.v1.core.single_type_kv_cache_manager import (
    CircularBufferManager,
    FullAttentionManager,
    SlidingWindowManager,
)
from vllm.v1.kv_cache_interface import (
    AttentionSpec,
    KVCacheConfig,
    KVCacheGroup,
    MLAAttentionSpec,
)
from vllm.v1.request import Request, RequestStatus


def hybrid(blocks, bounded_replay=False):
    compressed = MLAAttentionSpec(
        block_size=32, num_kv_heads=1, head_size=512, dtype=torch.uint8,
        tokens_per_state=2, cache_dtype_str="nvfp4_ds_mla", alignment=512,
        model_version="deepseek_v4",
    )
    indexer = MLAAttentionSpec(
        block_size=32, num_kv_heads=1, head_size=128, dtype=torch.uint8,
        tokens_per_state=2, alignment=512,
    )
    window = AttentionSpec(block_size=16, num_kv_heads=1, head_size=1, dtype=torch.float32)
    ring = AttentionSpec(block_size=32, num_kv_heads=1, head_size=1, dtype=torch.float32)
    return KVCacheConfig(
        num_blocks=blocks,
        kv_cache_tensors=[],
        kv_cache_groups=[
            KVCacheGroup({"mla": compressed, "indexer": indexer},
                         FullAttentionManager.config(), 32),
            KVCacheGroup({"swa": window},
                         SlidingWindowManager.config(sliding_window=32,
                                                     bounded_replay=bounded_replay), 16),
            KVCacheGroup({"ring": ring}, CircularBufferManager.config(), 32),
        ],
    )


def request(rid, prompt, priority=-10, max_tokens=1):
    return Request(
        request_id=rid, prompt_token_ids=prompt, priority=priority,
        sampling_params=SamplingParams(max_tokens=max_tokens), pooling_params=None,
        block_hasher=get_request_block_hasher(16, sha256),
    )


def finish(cache, req):
    req.status = RequestStatus.FINISHED_LENGTH_CAPPED
    cache.free(req)


class PmKvPinTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        init_none_hash(sha256)
        temp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(temp.cleanup)
        cls.model_dir = temp.name
        Path(temp.name, "config.json").write_text(json.dumps({
            "model_type": "opt", "architectures": ["OPTForCausalLM"],
            "hidden_size": 64, "ffn_dim": 128, "num_attention_heads": 4,
            "num_hidden_layers": 2, "max_position_embeddings": 131072,
            "vocab_size": 1024,
        }))

    def setUp(self):
        self.enterContext(patch.dict(os.environ, {
            "VLLM_PM_EXCLUSIVE": "1", "VLLM_PM_PRIORITY_MAX": "-10",
            "VLLM_PM_MAX_EXCLUSIVE_S": "0",
        }))
        os.environ.pop("VLLM_PM_KV_RESERVE_TOKENS", None)

    def cache(self, blocks=41, reserve=128, *, bounded_replay=False):
        cache = KVCacheManager(
            hybrid(blocks, bounded_replay), 256, 32, 16, max_in_flight_tokens=32,
        )
        if reserve:
            cache.configure_pm_kv(reserve, priority_max=-10, max_in_flight_tokens=32)
        return cache

    def prefill(self, cache, req):
        hits, cached, _ = cache.get_computed_blocks(req)
        start = cached
        while start < req.num_tokens:
            size = min(req.num_tokens - start, 32)
            allocation = cache.allocate_slots(
                req, size, cached if start == cached else 0,
                hits if start == cached else None,
                full_sequence_must_fit=start == cached,
            )
            self.assertIsNotNone(allocation, (req.request_id, start))
            start += size
            req.num_computed_tokens = start
            req.status = RequestStatus.RUNNING
        return cached

    def fill_workers(self, cache):
        blocked = None
        for i in range(cache.block_pool.num_gpu_blocks):
            worker = request(f"worker-{i}", [1000+i], priority=-9)
            if cache.allocate_slots(worker, 1) is None:
                blocked = worker
                break
        self.assertIsNotNone(blocked)
        return blocked

    def pinned_ids(self, cache, group):
        return {
            block.block_id for block in cache.block_pool.blocks
            if block.block_id in cache.block_pool._pm_pins
            and block.block_hash is not None
            and get_group_id(block.block_hash) == group
        }

    def test_worker_saturation_preserves_pm_hybrid_prefix(self):
        for reserve in (0, 128):
            with self.subTest(reserve=reserve):
                cache = self.cache(reserve=reserve)
                first = request("first", [11] * 96)
                self.assertEqual(self.prefill(cache, first), 0)
                finish(cache, first)
                self.fill_workers(cache)
                next_turn = request("next", [11] * 96 + [19])
                hit = cache.get_computed_blocks(next_turn)[1]
                self.assertEqual(hit, 96 if reserve else 0)
                if reserve:
                    self.assertEqual(self.prefill(cache, next_turn), 96)

    def test_reserved_capacity_admits_different_pm_at_worker_limit(self):
        cache = self.cache()
        pool = cache.block_pool
        self.assertEqual(pool.pm_reserve_blocks, 10)  # 4 full + 5 SWA + 1 ring
        worker = self.fill_workers(cache)
        self.assertEqual(pool.get_num_free_blocks(), 10)
        self.assertIsNone(cache.allocate_slots(worker, 1, full_sequence_must_fit=True))
        self.assertIsNone(cache.allocate_slots(worker, 1))
        pm = request("pm", [40] * 128)
        self.assertEqual(self.prefill(cache, pm), 0)
        self.assertEqual(len(cache.get_block_ids(pm.request_id)[2]), 1)
        self.assertGreaterEqual(pool.get_num_free_blocks(), 0)

    def test_partial_reserve_covers_speculative_slots_at_worker_limit(self):
        cache = self.cache(blocks=42, reserve=0)
        cache.configure_pm_kv(128, -10, 32, speculative_tokens=5)
        self.assertEqual(cache.block_pool.pm_reserve_blocks, 11)
        self.fill_workers(cache)
        self.assertEqual(cache.block_pool.get_num_free_blocks(), 11)
        pm = request("pm-spec", [41] * 127)
        self.prefill(cache, pm)
        self.assertIsNotNone(cache.allocate_slots(pm, 1, num_lookahead_tokens=5))
        self.assertEqual(len(cache.get_block_ids(pm.request_id)[0]), 5)

    def test_reserve_blocks_worker_full_prompt_admission(self):
        cache = self.cache()
        worker = request("long-worker", [21] * 256, priority=0)
        self.fill_workers(cache)
        self.assertIsNone(cache.allocate_slots(worker, 16, full_sequence_must_fit=True))
        self.assertEqual(cache.get_block_ids(worker.request_id), ([], [], []))

    def test_oldest_prefix_loses_pin_as_a_cohort(self):
        cache = self.cache()
        a = request("old", [1] * 64)
        b = request("new", [2] * 96)
        self.prefill(cache, a)
        finish(cache, a)
        old = set(cache.block_pool._pm_pins)
        self.assertTrue(old)
        self.prefill(cache, b)
        finish(cache, b)
        self.assertTrue(old.isdisjoint(cache.block_pool._pm_pins))
        self.assertEqual(cache.block_pool.pm_pinned_blocks, 7)
        self.fill_workers(cache)
        self.assertEqual(cache.get_num_cached_tokens(request("probe-old", [1]*64+[9])), 0)
        self.assertEqual(cache.get_num_cached_tokens(request("probe-new", [2]*96+[9])), 96)

    def test_pm_can_reclaim_idle_pins_at_physical_pressure(self):
        cache = self.cache()
        old = request("old", [3] * 128)
        self.prefill(cache, old)
        finish(cache, old)
        self.fill_workers(cache)
        new = request("new", [6] * 128)
        self.assertEqual(self.prefill(cache, new), 0)
        self.assertEqual(cache.block_pool.pm_pinned_blocks, 0)
        finish(cache, new)
        self.assertGreater(cache.block_pool.pm_pinned_blocks, 0)

    def test_shared_pm_worker_refs_pin_once_and_survive_worker_free(self):
        cache = self.cache(blocks=62, bounded_replay=True)
        old = request("old", [3] * 96)
        self.prefill(cache, old)
        finish(cache, old)
        pool = cache.block_pool
        ids = set(pool._pm_pins)
        self.assertEqual(len(ids), 3)
        worker = request("worker", [3] * 96 + [12], priority=0)
        self.assertEqual(self.prefill(cache, worker), 96)
        self.assertEqual(pool.pm_idle_pins, 0)
        self.assertTrue(all(pool.blocks[i].ref_cnt == 1 for i in ids))
        pm = request("pm", [3] * 96 + [13])
        self.assertEqual(self.prefill(cache, pm), 96)
        self.assertTrue(all(pool.blocks[i].ref_cnt == 2 for i in ids))
        finish(cache, pm)
        self.assertEqual(set(pool._pm_pins), ids)
        self.assertTrue(all(pool.blocks[i].ref_cnt == 1 for i in ids))
        finish(cache, worker)
        self.assertEqual(pool.pm_idle_pins, 3)
        self.assertTrue(all(pool.blocks[i].ref_cnt == 0 for i in ids))

    def test_worker_prefix_touch_is_charged_at_worker_limit(self):
        cache = self.cache(bounded_replay=True)
        pm = request("pm", [3] * 96)
        self.prefill(cache, pm)
        finish(cache, pm)
        self.fill_workers(cache)
        worker = request("matching-worker", [3] * 96 + [17], priority=0)
        hits, cached, _ = cache.get_computed_blocks(worker)
        self.assertEqual(cached, 96)
        self.assertIsNone(cache.allocate_slots(worker, 1, cached, hits))
        self.assertEqual(cache.block_pool.pm_idle_pins, 3)

    def test_swa_tail_and_compressed_indexer_groups(self):
        for replay in (False, True):
            with self.subTest(bounded_replay=replay):
                cache = self.cache(bounded_replay=replay)
                pm = request("pm", [5] * 96)
                self.prefill(cache, pm)
                finish(cache, pm)
                groups = cache.coordinator.single_type_managers
                self.assertEqual(len(groups), 3)
                self.assertEqual(len(cache.kv_cache_config.kv_cache_groups[0].kv_cache_specs), 2)
                self.assertEqual(len(self.pinned_ids(cache, 0)), 3)
                self.assertEqual(len(self.pinned_ids(cache, 1)), 0 if replay else 4)
                self.assertFalse(self.pinned_ids(cache, 2))
                self.fill_workers(cache)
                hits, cached, _ = cache.get_computed_blocks(request("next", [5]*96+[12]))
                self.assertEqual(cached, 96)
                self.assertEqual(sum(not b.is_null for b in hits.blocks[1]), 0 if replay else 2)
                self.assertFalse(hits.blocks[2])

    def test_reset_and_explicit_invalidation_clear_pins(self):
        cache = self.cache(bounded_replay=True)
        pm = request("pm", [4] * 96)
        self.prefill(cache, pm)
        finish(cache, pm)
        pool = cache.block_pool
        self.assertEqual(pool.pm_idle_pins, 3)
        block_id = next(iter(pool._pm_pins))
        cache.evict_blocks({block_id})
        self.assertEqual(pool.pm_idle_pins, 2)
        self.assertEqual(pool.pm_pinned_blocks, 2)
        self.assertTrue(cache.reset_prefix_cache())
        self.assertEqual(pool.pm_pinned_blocks, 0)
        self.assertEqual(pool.free_block_queue.num_free_blocks, pool.num_gpu_blocks-1)
        self.assertEqual(cache.get_num_cached_tokens(request("next", [4]*96+[9])), 0)

    def test_abort_does_not_pin(self):
        cache = self.cache()
        pm = request("abort", [7] * 96)
        self.prefill(cache, pm)
        pm.status = RequestStatus.FINISHED_ABORTED
        cache.free(pm)
        self.assertEqual(cache.block_pool.pm_pinned_blocks, 0)

    def test_async_scheduler_admits_pm_and_reports_prefix_hit(self):
        with patch.dict(os.environ, {"VLLM_PM_KV_RESERVE_TOKENS": "128"}):
            scheduler = exclusive.create_scheduler(
                self.model_dir, blocks=68, async_spec=True,
                scheduler_class=exclusive.AsyncScheduler,
            )
        cache = scheduler.kv_cache_manager
        self.fill_workers(cache)
        first = request("pm-first", [61] * 80)
        scheduler.add_request(first)
        out = scheduler.schedule()
        self.assertEqual(out.num_scheduled_tokens, {"pm-first": 80})
        exclusive.feedback(scheduler, out)
        self.assertNotIn(first.request_id, scheduler.requests)
        self.assertGreater(cache.block_pool.pm_idle_pins, 0)
        second = request("pm-second", [61] * 80 + [62])
        scheduler.add_request(second)
        out = scheduler.schedule()
        self.assertEqual(out.num_scheduled_tokens, {"pm-second": 1})
        exclusive.feedback(scheduler, out)
        self.assertEqual(cache._pm_prefix_hits, 80)
        self.assertEqual(cache._pm_prefix_queries, 161)
        self.assertFalse(scheduler._pm_kv_errors)

    def test_worker_decode_shortage_uses_existing_priority_preemption(self):
        with patch.dict(os.environ, {"VLLM_PM_KV_RESERVE_TOKENS": "32"}):
            scheduler = exclusive.create_scheduler(self.model_dir, blocks=8, tokens=64)
        worker = request("worker", [65] * 16, priority=0, max_tokens=16)
        scheduler.add_request(worker)
        first = scheduler.schedule()
        self.assertEqual(first.num_scheduled_tokens, {"worker": 16})
        exclusive.feedback(scheduler, first)
        second = scheduler.schedule()
        self.assertEqual(second.preempted_req_ids, {"worker"})
        self.assertEqual(worker.num_preemptions, 1)
        self.assertFalse(scheduler._pm_kv_errors)

    def test_production_group_geometry_and_scheduler_swa_replay(self):
        pool_blocks = 18768
        layout = hybrid(pool_blocks, bounded_replay=True)
        full, swa, ring = layout.kv_cache_groups
        full = replace(full, block_size=128,
                       kv_cache_specs={name: replace(spec, block_size=128)
                                       for name, spec in full.kv_cache_specs.items()})
        swa = replace(
            swa, block_size=32,
            kv_cache_specs={"swa": replace(swa.kv_cache_specs["swa"], block_size=32)},
            manager_config=SlidingWindowManager.config(sliding_window=128, bounded_replay=True),
        )
        ring = replace(ring, block_size=8,
                       kv_cache_specs={"ring": replace(ring.kv_cache_specs["ring"], block_size=8)})
        layout.kv_cache_groups = [swa] * 8 + [full, ring]

        with patch.dict(os.environ, {"VLLM_PM_KV_RESERVE_TOKENS": "131072"}):
            scheduler = exclusive.create_scheduler(
                self.model_dir, blocks=pool_blocks, max_model_len=131072,
                async_spec=True, scheduler_class=exclusive.AsyncScheduler,
                kv_layout=layout, scheduler_block_size=128,
            )
        cache = scheduler.kv_cache_manager
        self.assertEqual(cache.block_pool.pm_reserve_blocks, 2609)
        self.assertEqual(scheduler.prefix_replay_tokens, 128)
        first = request("production-first", [72] * 640)
        scheduler.add_request(first)
        out = scheduler.schedule()
        self.assertEqual(out.num_scheduled_tokens, {first.request_id: 640})
        exclusive.feedback(scheduler, out)
        self.assertEqual(cache.block_pool.pm_pinned_blocks, 5)
        second = request("production-second", [72] * 640 + [73])
        scheduler.add_request(second)
        out = scheduler.schedule()
        self.assertEqual(out.num_scheduled_tokens, {second.request_id: 129})
        self.assertEqual(cache._pm_prefix_hits, 640)
        self.assertEqual(len(cache.get_block_ids(second.request_id)[-1]), 1)
        exclusive.feedback(scheduler, out)
        self.assertFalse(scheduler._pm_kv_errors)

    def test_off_matches_exclusive_scheduler_before_kv_patch(self):
        source = Path(__file__).with_name("scheduler.exclusive.py")
        spec = importlib.util.spec_from_file_location("exclusive_baseline", source)
        original = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(original)
        for off in (None, "0"):
            with self.subTest(reserve=off):
                if off is not None:
                    os.environ["VLLM_PM_KV_RESERVE_TOKENS"] = off
                baseline = exclusive.create_scheduler(self.model_dir, scheduler_class=original.Scheduler)
                actual = exclusive.create_scheduler(self.model_dir)
                for s in (baseline, actual):
                    s.add_request(request("worker", [12]*40, priority=0))
                    s.add_request(request("pm", [21]*40))
                for _ in range(3):
                    left, right = baseline.schedule(), actual.schedule()
                    self.assertEqual(pickle.dumps(left), pickle.dumps(right))
                    exclusive.feedback(baseline, left)
                    exclusive.feedback(actual, right)
                self.assertEqual(actual.kv_cache_manager.block_pool.pm_pinned_blocks, 0)

    def test_invalid_reserve_rejected(self):
        cache = self.cache(blocks=8, reserve=0)
        with self.assertRaisesRegex(ValueError, "leave blocks for worker"):
            cache.configure_pm_kv(128, -10, 32)
        with self.assertRaisesRegex(ValueError, "within max_model_len"):
            cache.configure_pm_kv(257, -10, 32)
        with patch.dict(os.environ, {
            "VLLM_PM_EXCLUSIVE": "0", "VLLM_PM_KV_RESERVE_TOKENS": "128",
        }), self.assertRaisesRegex(ValueError, "requires VLLM_PM_EXCLUSIVE=1"):
            exclusive.create_scheduler(self.model_dir)


if __name__ == "__main__":
    unittest.main(verbosity=2)
