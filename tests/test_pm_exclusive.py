# SPDX-License-Identifier: Apache-2.0
"""Fork scheduler unit tests. Uses synthetic runner output, without CUDA or HF."""

import importlib.util
import json
import os
import pickle
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch
from vllm.config import (
    CacheConfig,
    DeviceConfig,
    ModelConfig,
    SchedulerConfig,
    SpeculativeConfig,
    VllmConfig,
)
from vllm.sampling_params import SamplingParams
from vllm.utils.hashing import sha256
from vllm.v1.core.kv_cache_utils import get_request_block_hasher, init_none_hash
from vllm.v1.core.sched.async_scheduler import AsyncScheduler
from vllm.v1.core.sched.scheduler import Scheduler
from vllm.v1.core.single_type_kv_cache_manager import (
    FullAttentionManager,
    SlidingWindowManager,
)
from vllm.v1.kv_cache_interface import AttentionSpec, KVCacheConfig, KVCacheGroup
from vllm.v1.outputs import ModelRunnerOutput
from vllm.v1.request import Request, RequestStatus
from vllm.v1.structured_output import StructuredOutputManager

BLOCK_SIZE = 16
WORKERS = 32


def create_scheduler(model_dir, *, scheduler_class=Scheduler, blocks=8192,
                     num_seqs=33, tokens=3072, async_spec=False, policy="priority",
                     kv_layout=None, scheduler_block_size=BLOCK_SIZE,
                     max_model_len=8192):
    # Same pattern as tests/v1/core/utils.py:create_scheduler, with a local
    # metadata-only model and two cache groups. No checkpoint is loaded.
    model = ModelConfig(model=model_dir, dtype="float32", skip_tokenizer_init=True,
                        max_model_len=max_model_len, enforce_eager=True)
    cfg = VllmConfig(
        model_config=model,
        device_config=DeviceConfig(device="cpu"),
        scheduler_config=SchedulerConfig(
            max_num_seqs=num_seqs, max_num_batched_tokens=tokens,
            max_model_len=max_model_len, enable_chunked_prefill=True,
            is_encoder_decoder=model.is_encoder_decoder,
            async_scheduling=async_spec, policy=policy, watermark=0,
        ),
        cache_config=CacheConfig(
            block_size=BLOCK_SIZE, enable_prefix_caching=True,
        ),
    )
    cfg.cache_config.num_gpu_blocks = blocks
    if async_spec:
        # Substitute the unneeded model metadata/validation only. Use the fork's
        # real DSpark speculator config and fixed-history scheduler policy.
        spec = SpeculativeConfig(model="ngram", num_speculative_tokens=5)
        spec.method = "dspark"
        spec.enable_adaptive_verification = True
        spec.target_model_config = SimpleNamespace(architectures=["DeepseekV41ForCausalLM"])
        spec.draft_model_config = SimpleNamespace(hf_config=SimpleNamespace())
        cfg.speculative_config = spec
    layout = AttentionSpec(block_size=BLOCK_SIZE, num_kv_heads=1,
                           head_size=1, dtype=torch.float32)
    kv = kv_layout or KVCacheConfig(
        num_blocks=blocks, kv_cache_tensors=[],
        kv_cache_groups=[
            KVCacheGroup({"full": layout}, FullAttentionManager.config(),
                         BLOCK_SIZE, False),
            KVCacheGroup({"swa": layout}, SlidingWindowManager.config(sliding_window=32),
                         BLOCK_SIZE, False),
        ],
    )
    return scheduler_class(
        cfg, kv, StructuredOutputManager(cfg), scheduler_block_size,
        log_stats=False, hash_block_size=BLOCK_SIZE,
    )


def add(scheduler, ids, *, prompt=40, priority=0, max_tokens=128):
    for i, rid in enumerate(ids):
        scheduler.add_request(Request(
            request_id=rid, prompt_token_ids=[i + (600 if priority <= -10 else 5)] + [19] * (prompt - 1),
            sampling_params=SamplingParams(max_tokens=max_tokens, ignore_eos=True),
            pooling_params=None, arrival_time=float(i), priority=priority,
            block_hasher=get_request_block_hasher(BLOCK_SIZE, sha256),
        ))


def feedback(scheduler, output, *, prefill=False):
    ids = list(output.num_scheduled_tokens)
    return scheduler.update_from_output(
        output, ModelRunnerOutput(req_ids=ids, sampled_token_ids=[
            [] if prefill else [123] for _ in ids
        ]),
    )


def snapshot(scheduler, ids):
    result = {}
    for rid in ids:
        req = scheduler.requests[rid]
        result[rid] = (
            req.num_computed_tokens, req.status, req.num_preemptions,
            tuple(map(tuple, scheduler.kv_cache_manager.get_block_ids(rid))),
            tuple(req.spec_token_ids), req.num_output_placeholders,
            req.num_in_flight_tokens, tuple(req.block_hashes),
        )
    return result


class PmExclusiveTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        temp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(temp.cleanup)
        cls.model_dir = temp.name
        Path(temp.name, "config.json").write_text(json.dumps({
            "model_type": "opt", "architectures": ["OPTForCausalLM"],
            "hidden_size": 64, "ffn_dim": 128, "num_attention_heads": 4,
            "num_hidden_layers": 2, "max_position_embeddings": 8192,
            "vocab_size": 1024,
        }))
        init_none_hash(sha256)

    def setUp(self):
        self.enterContext(patch.dict(os.environ, {
            "VLLM_PM_EXCLUSIVE": "1", "VLLM_PM_PRIORITY_MAX": "-10",
            "VLLM_PM_MAX_EXCLUSIVE_S": "0",
        }))
        self.workers = [f"worker-{i}" for i in range(WORKERS)]

    def make(self, **kwargs):
        return create_scheduler(self.model_dir, **kwargs)

    def start_workers(self, scheduler):
        add(scheduler, self.workers)
        out = scheduler.schedule()
        self.assertEqual(set(out.num_scheduled_tokens), set(self.workers))
        feedback(scheduler, out)

    def test_reserved_slot_and_worker_resume(self):
        scheduler = self.make()
        self.start_workers(scheduler)
        add(scheduler, ["extra-worker"], priority=-9)
        worker_only = scheduler.schedule()
        self.assertEqual(set(worker_only.num_scheduled_tokens), set(self.workers))
        feedback(scheduler, worker_only)
        before = snapshot(scheduler, self.workers)
        add(scheduler, ["pm"], priority=-10, max_tokens=1)
        only_pm = scheduler.schedule()
        self.assertEqual(only_pm.num_scheduled_tokens.keys(), {"pm"})
        self.assertEqual(only_pm.finished_req_ids, set())
        self.assertFalse(only_pm.preempted_req_ids)
        self.assertEqual(snapshot(scheduler, self.workers), before)
        self.assertEqual(len(scheduler.running), 33)
        feedback(scheduler, only_pm)
        out = scheduler.schedule()
        self.assertEqual(set(out.scheduled_cached_reqs.req_ids), set(self.workers))
        self.assertEqual(out.finished_req_ids, {"pm"})
        self.assertFalse(out.scheduled_new_reqs)

    def test_long_pm_prefill_and_queued_pms(self):
        scheduler = self.make()
        self.start_workers(scheduler)
        before = snapshot(scheduler, self.workers)
        add(scheduler, ["first"], prompt=7010, priority=-30, max_tokens=1)
        add(scheduler, ["second"], priority=-20, max_tokens=1)
        for computed in (3072, 6144, 7010):
            out = scheduler.schedule()
            self.assertEqual(out.num_scheduled_tokens.keys(), {"first"})
            self.assertEqual(scheduler.requests["first"].num_computed_tokens, computed)
            self.assertEqual(snapshot(scheduler, self.workers), before)
            feedback(scheduler, out, prefill=computed < 7010)
        out = scheduler.schedule()
        self.assertEqual(out.num_scheduled_tokens.keys(), {"second"})
        feedback(scheduler, out)
        self.assertEqual(set(scheduler.schedule().num_scheduled_tokens), set(self.workers))

    def test_relief_boundary_and_reset(self):
        os.environ["VLLM_PM_MAX_EXCLUSIVE_S"] = "2"
        scheduler = self.make()
        self.start_workers(scheduler)
        add(scheduler, ["pm"], priority=-10)
        def step(at):
            with patch("vllm.v1.core.sched.scheduler.time.monotonic", return_value=at):
                out = scheduler.schedule()
            feedback(scheduler, out)
            return set(out.num_scheduled_tokens)
        self.assertEqual(step(100), {"pm"})
        self.assertEqual(step(101.9), {"pm"})
        before = snapshot(scheduler, ["pm"])
        self.assertEqual(step(102), set(self.workers))
        self.assertEqual(snapshot(scheduler, ["pm"]), before)
        self.assertEqual(step(102.01), {"pm"})
        self.assertEqual(step(103.99), {"pm"})
        self.assertEqual(step(104.02), set(self.workers))

    def test_relief_with_waiting_workers(self):
        os.environ["VLLM_PM_MAX_EXCLUSIVE_S"] = "1"
        scheduler = self.make()
        add(scheduler, ["pm", "pm-next"], priority=-10)
        add(scheduler, ["waiting-worker"])
        with patch("vllm.v1.core.sched.scheduler.time.monotonic", return_value=100):
            out = scheduler.schedule()
        self.assertEqual(out.num_scheduled_tokens.keys(), {"pm"})
        feedback(scheduler, out)
        with patch("vllm.v1.core.sched.scheduler.time.monotonic", return_value=101):
            out = scheduler.schedule()
        self.assertEqual(out.num_scheduled_tokens.keys(), {"waiting-worker"})
        self.assertEqual(scheduler.requests["pm-next"].status, RequestStatus.WAITING)
        self.assertNotIn(scheduler.requests["pm-next"], scheduler.deferred_waiting)

    def test_empty_relief_retries_after_one_pm_step(self):
        os.environ["VLLM_PM_MAX_EXCLUSIVE_S"] = "2"
        scheduler = self.make()
        self.start_workers(scheduler)
        add(scheduler, ["pm"], priority=-10)

        def step(at):
            with patch("vllm.v1.core.sched.scheduler.time.monotonic", return_value=at):
                out = scheduler.schedule()
            feedback(scheduler, out)
            self.assertFalse(out.preempted_req_ids)
            return set(out.num_scheduled_tokens)

        self.assertEqual(step(100), {"pm"})
        before = snapshot(scheduler, self.workers)
        with patch.object(scheduler.kv_cache_manager, "allocate_slots", return_value=None):
            self.assertEqual(step(102), set())
        self.assertEqual(snapshot(scheduler, self.workers), before)
        self.assertEqual(step(102.01), {"pm"})
        self.assertEqual(step(102.02), set(self.workers))
        self.assertEqual(step(102.03), {"pm"})

    def test_async_dspark_inflight_feedback_and_resume(self):
        scheduler = self.make(scheduler_class=AsyncScheduler, async_spec=True)
        self.assertEqual(scheduler.num_spec_tokens, 5)
        self.assertIsNotNone(scheduler.dsv41_history_policy)
        self.start_workers(scheduler)
        in_flight = scheduler.schedule()
        self.assertEqual(len(in_flight.scheduled_spec_decode_tokens), WORKERS)
        self.assertEqual(in_flight.total_num_scheduled_tokens, 192)
        worker = scheduler.requests[self.workers[0]]
        before = snapshot(scheduler, self.workers)
        add(scheduler, ["pm"], prompt=3300, priority=-10, max_tokens=2)
        pm_prefill = scheduler.schedule()
        self.assertEqual(pm_prefill.num_scheduled_tokens.keys(), {"pm"})
        self.assertTrue(scheduler.requests["pm"].is_prefill_chunk)
        self.assertEqual(snapshot(scheduler, self.workers), before)
        # Prior worker output still arrives and rejects all five drafts.
        feedback(scheduler, in_flight)
        self.assertEqual(worker.num_computed_tokens, before[worker.request_id][0] - 5)
        self.assertEqual(worker.num_output_placeholders, 0)
        self.assertEqual(worker.num_in_flight_tokens, 0)
        feedback(scheduler, pm_prefill, prefill=True)
        pm_tail = scheduler.schedule()
        self.assertEqual(pm_tail.num_scheduled_tokens.keys(), {"pm"})
        feedback(scheduler, pm_tail)
        pm_decode = scheduler.schedule()
        self.assertEqual(pm_decode.scheduled_spec_decode_tokens.keys(), {"pm"})
        feedback(scheduler, pm_decode)
        resumed = scheduler.schedule()
        self.assertEqual(resumed.scheduled_spec_decode_tokens.keys(), set(self.workers))
        self.assertEqual(resumed.finished_req_ids, {"pm"})
        old_stamp = in_flight._dsv41_policy_stamps[worker.request_id]
        new_stamp = resumed._dsv41_policy_stamps[worker.request_id]
        self.assertEqual(old_stamp[0], new_stamp[0])
        self.assertNotEqual(old_stamp[2], new_stamp[2])

    def test_kv_shortage_fails_pm_only_after_older_output_drains(self):
        scheduler = self.make(blocks=WORKERS * 6 + 1)
        add(scheduler, self.workers)
        older = scheduler.schedule()
        self.assertEqual(older.num_scheduled_tokens.keys(), set(self.workers))
        add(scheduler, ["pm"], priority=-10, prompt=256)
        blocked = scheduler.schedule()
        self.assertFalse(blocked.num_scheduled_tokens)
        self.assertFalse(scheduler._pm_kv_errors)
        feedback(scheduler, older)
        before = snapshot(scheduler, self.workers)
        blocked = scheduler.schedule()
        self.assertFalse(blocked.num_scheduled_tokens)
        emitted = feedback(scheduler, blocked)
        self.assertEqual(snapshot(scheduler, self.workers), before)
        (error,) = emitted[0].outputs
        self.assertEqual(error.request_id, "pm")
        self.assertTrue(error.error.retryable)
        self.assertEqual(error.error.code, "pm_kv_capacity")
        self.assertNotIn("pm", scheduler.requests)

    def test_kv_shortage_stops_running_pm_and_releases_its_blocks(self):
        scheduler = self.make()
        self.start_workers(scheduler)
        add(scheduler, ["pm"], priority=-10)
        feedback(scheduler, scheduler.schedule())
        before = snapshot(scheduler, self.workers)
        with patch.object(scheduler.kv_cache_manager, "allocate_slots", return_value=None):
            blocked = scheduler.schedule()
        self.assertFalse(blocked.preempted_req_ids)
        self.assertEqual(snapshot(scheduler, self.workers), before)
        (error,) = feedback(scheduler, blocked)[0].outputs
        self.assertEqual(error.error.code, "pm_kv_capacity")
        out = scheduler.schedule()
        self.assertEqual(out.finished_req_ids, {"pm"})
        self.assertEqual(out.num_scheduled_tokens.keys(), set(self.workers))

    def test_disabled_output_bytes_match_original(self):
        del os.environ["VLLM_PM_EXCLUSIVE"]
        os.environ["VLLM_PM_PRIORITY_MAX"] = "ignored"
        original_path = Path(__file__).with_name("scheduler.original.py")
        spec = importlib.util.spec_from_file_location(
            "vllm.v1.core.sched._pm_baseline", original_path,
        )
        self.assertIsNotNone(spec)
        original = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(original)
        # Compare baseline FCFS launcher configuration and explicit priority.
        for policy in ("fcfs", "priority"):
            with self.subTest(policy=policy):
                baseline = self.make(scheduler_class=original.Scheduler, num_seqs=32,
                                     policy=policy)
                actual = self.make(num_seqs=32, policy=policy)
                for scheduler in (baseline, actual):
                    self.start_workers(scheduler)
                    add(scheduler, ["pm"], priority=-10)
                for _ in range(3):
                    left, right = baseline.schedule(), actual.schedule()
                    self.assertEqual(pickle.dumps(left), pickle.dumps(right))
                    feedback(baseline, left)
                    feedback(actual, right)
                self.assertEqual(snapshot(baseline, self.workers),
                                 snapshot(actual, self.workers))

    def test_requires_priority_and_reserved_capacity(self):
        with self.assertRaisesRegex(ValueError, "scheduling-policy priority"):
            self.make(policy="fcfs")
        with self.assertRaisesRegex(ValueError, "reserved PM slot"):
            self.make(num_seqs=1)


if __name__ == "__main__":
    unittest.main(verbosity=2)
