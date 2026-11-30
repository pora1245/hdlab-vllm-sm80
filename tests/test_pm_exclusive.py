# SPDX-License-Identifier: Apache-2.0
"""CPU tests of the PM-exclusive lane on the v8 vLLM scheduler.

Run in an image whose scheduler carries patches/pm-exclusive.patch (and the
Anthropic tests need patches/anthropic-priority.patch); no GPU or checkpoint:

    cd tests && python3 -m pytest -q test_pm_exclusive.py test_pm_kv_pin.py

Synthetic runner output stands in for the model.
"""

import asyncio
import importlib.util
import json
import os
import pickle
import shutil
import subprocess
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
from vllm.v1.core.sched import scheduler as scheduler_module
from vllm.v1.core.sched.async_scheduler import AsyncScheduler
from vllm.v1.core.sched.interface import PauseState
from vllm.v1.core.sched.scheduler import Scheduler
from vllm.v1.engine import FinishReason
from vllm.v1.kv_cache_interface import (
    FullAttentionSpec,
    KVCacheConfig,
    KVCacheGroupSpec,
    SlidingWindowSpec,
)
from vllm.v1.outputs import ModelRunnerOutput
from vllm.v1.request import Request, RequestStatus
from vllm.v1.structured_output import StructuredOutputManager

if not hasattr(Scheduler, "_init_pm_exclusive"):
    raise unittest.SkipTest("scheduler.py does not carry patches/pm-exclusive.patch")

REPO = Path(__file__).resolve().parents[1]
BLOCK_SIZE = 16
WORKERS = 32


def kv_layout(blocks, *, hybrid=True):
    full = FullAttentionSpec(block_size=BLOCK_SIZE, num_kv_heads=1, head_size=1, dtype=torch.float32)
    groups = [KVCacheGroupSpec(["full"], full)]
    if hybrid:
        swa = SlidingWindowSpec(block_size=BLOCK_SIZE, num_kv_heads=1, head_size=1,
                                dtype=torch.float32, sliding_window=32)
        groups.append(KVCacheGroupSpec(["swa"], swa))
    return KVCacheConfig(num_blocks=blocks, kv_cache_tensors=[], kv_cache_groups=groups)


def create_scheduler(model_dir, *, scheduler_class=Scheduler, blocks=8192, num_seqs=33,
                     tokens=3072, async_spec=False, policy="priority", max_model_len=8192,
                     hybrid=True, reserve_full_isl=True):
    # Same pattern as vLLM's tests/v1/core/utils.py:create_scheduler with a
    # metadata-only model directory; no weights are loaded.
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
            scheduler_reserve_full_isl=reserve_full_isl,
        ),
        cache_config=CacheConfig(block_size=BLOCK_SIZE, enable_prefix_caching=True),
    )
    cfg.cache_config.num_gpu_blocks = blocks
    if async_spec:
        # DSpark-shaped speculation (5 drafts, parallel drafting) without a
        # draft checkpoint: only the scheduler-facing fields matter here.
        spec = SpeculativeConfig(model="ngram", num_speculative_tokens=5)
        spec.method = "dspark"
        spec.enable_adaptive_verification = True
        spec.parallel_drafting = True
        spec.target_model_config = SimpleNamespace(architectures=["DeepseekV41ForCausalLM"])
        spec.draft_model_config = SimpleNamespace(hf_config=SimpleNamespace())
        cfg.speculative_config = spec
    return scheduler_class(
        cfg, kv_layout(blocks, hybrid=hybrid), StructuredOutputManager(cfg), BLOCK_SIZE,
        log_stats=False, hash_block_size=BLOCK_SIZE,
    )


def make_request(rid, *, prompt=40, priority=0, max_tokens=128, first=None, arrival=0.0):
    first = first if first is not None else (600 if priority <= -10 else 5)
    return Request(
        request_id=rid, prompt_token_ids=[first] + [19] * (prompt - 1),
        sampling_params=SamplingParams(max_tokens=max_tokens, ignore_eos=True),
        pooling_params=None, arrival_time=arrival, priority=priority,
        block_hasher=get_request_block_hasher(BLOCK_SIZE, sha256),
    )


def add(scheduler, ids, *, prompt=40, priority=0, max_tokens=128):
    for i, rid in enumerate(ids):
        scheduler.add_request(make_request(
            rid, prompt=prompt, priority=priority, max_tokens=max_tokens,
            first=i + (600 if priority <= -10 else 5), arrival=float(i),
        ))


def feedback(scheduler, output, *, prefill=False, kv_connector_output=None):
    ids = list(output.num_scheduled_tokens)
    return scheduler.update_from_output(output, ModelRunnerOutput(
        req_ids=ids, req_id_to_index={rid: i for i, rid in enumerate(ids)},
        sampled_token_ids=[[] if prefill else [123] for _ in ids],
        kv_connector_output=kv_connector_output,
    ))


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


def write_model_dir(path, max_positions=8192):
    Path(path, "config.json").write_text(json.dumps({
        "model_type": "opt", "architectures": ["OPTForCausalLM"],
        "hidden_size": 64, "ffn_dim": 128, "num_attention_heads": 4,
        "num_hidden_layers": 2, "max_position_embeddings": max_positions,
        "vocab_size": 1024,
    }))


def load_unpatched_scheduler_module():
    """Rebuild the stock v8 scheduler by reversing patches/pm-exclusive.patch."""
    if shutil.which("patch") is None:
        raise unittest.SkipTest("patch(1) is not installed")
    tmp = Path(tempfile.mkdtemp())
    target = tmp / "scheduler.py"
    shutil.copy(scheduler_module.__file__, target)
    with open(REPO / "patches/pm-exclusive.patch", "rb") as diff:
        subprocess.run(["patch", "-R", "-s", "--fuzz=0", str(target)], stdin=diff, check=True)
    spec = importlib.util.spec_from_file_location("vllm.v1.core.sched._pm_baseline", target)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class PmTestCase(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        temp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(temp.cleanup)
        cls.model_dir = temp.name
        write_model_dir(cls.model_dir)
        init_none_hash(sha256)

    def setUp(self):
        self.enterContext(patch.dict(os.environ, {
            "VLLM_PM_EXCLUSIVE": "1", "VLLM_PM_PRIORITY_MAX": "-10",
            "VLLM_PM_MAX_EXCLUSIVE_S": "0",
        }))
        os.environ.pop("VLLM_PM_KV_RESERVE_TOKENS", None)
        self.workers = [f"worker-{i}" for i in range(WORKERS)]

    def make(self, **kwargs):
        return create_scheduler(self.model_dir, **kwargs)

    def start_workers(self, scheduler):
        add(scheduler, self.workers)
        out = scheduler.schedule()
        self.assertEqual(set(out.num_scheduled_tokens), set(self.workers))
        feedback(scheduler, out)


class PmExclusiveTest(PmTestCase):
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

    def _step_at(self, scheduler, at):
        with patch("vllm.v1.core.sched.scheduler.time.monotonic", return_value=at):
            out = scheduler.schedule()
        feedback(scheduler, out)
        self.assertFalse(out.preempted_req_ids)
        return set(out.num_scheduled_tokens)

    def test_relief_boundary_and_reset(self):
        os.environ["VLLM_PM_MAX_EXCLUSIVE_S"] = "2"
        scheduler = self.make()
        self.start_workers(scheduler)
        add(scheduler, ["pm"], priority=-10)
        self.assertEqual(self._step_at(scheduler, 100), {"pm"})
        self.assertEqual(self._step_at(scheduler, 101.9), {"pm"})
        before = snapshot(scheduler, ["pm"])
        self.assertEqual(self._step_at(scheduler, 102), set(self.workers))
        self.assertEqual(snapshot(scheduler, ["pm"]), before)
        self.assertEqual(self._step_at(scheduler, 102.01), {"pm"})
        self.assertEqual(self._step_at(scheduler, 103.99), {"pm"})
        self.assertEqual(self._step_at(scheduler, 104.02), set(self.workers))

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
        pm_next = scheduler.requests["pm-next"]
        self.assertEqual(pm_next.status, RequestStatus.WAITING)
        self.assertIn(pm_next, list(scheduler.skipped_waiting))  # stepped over, state kept

    def test_empty_relief_retries_after_one_pm_step(self):
        os.environ["VLLM_PM_MAX_EXCLUSIVE_S"] = "2"
        scheduler = self.make()
        self.start_workers(scheduler)
        add(scheduler, ["pm"], priority=-10)
        self.assertEqual(self._step_at(scheduler, 100), {"pm"})
        before = snapshot(scheduler, self.workers)
        with patch.object(scheduler.kv_cache_manager, "allocate_slots", return_value=None):
            self.assertEqual(self._step_at(scheduler, 102), set())
        self.assertEqual(snapshot(scheduler, self.workers), before)
        self.assertEqual(self._step_at(scheduler, 102.01), {"pm"})
        self.assertEqual(self._step_at(scheduler, 102.02), set(self.workers))
        self.assertEqual(self._step_at(scheduler, 102.03), {"pm"})

    def test_async_dspark_inflight_feedback_and_resume(self):
        scheduler = self.make(scheduler_class=AsyncScheduler, async_spec=True)
        self.assertEqual(scheduler.num_spec_tokens, 5)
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
        # The worker step dispatched before the PM still lands and rejects all drafts.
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
        self.assertFalse(resumed.preempted_req_ids)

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
        self.assertEqual(error.finish_reason, FinishReason.ERROR)
        self.assertNotIn("pm", scheduler.requests)
        resumed = scheduler.schedule()
        self.assertEqual(resumed.num_scheduled_tokens.keys(), set(self.workers))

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
        self.assertEqual(error.finish_reason, FinishReason.ERROR)
        out = scheduler.schedule()
        self.assertEqual(out.finished_req_ids, {"pm"})
        self.assertEqual(out.num_scheduled_tokens.keys(), set(self.workers))

    def test_pm_abort_mid_prefill_resumes_workers(self):
        scheduler = self.make()
        self.start_workers(scheduler)
        before = snapshot(scheduler, self.workers)
        add(scheduler, ["pm"], prompt=7010, priority=-10)
        first = scheduler.schedule()
        self.assertEqual(first.num_scheduled_tokens, {"pm": 3072})
        scheduler.finish_requests("pm", RequestStatus.FINISHED_ABORTED)
        feedback(scheduler, first, prefill=True)  # output of the aborted chunk is dropped
        out = scheduler.schedule()
        self.assertEqual(set(out.num_scheduled_tokens), set(self.workers))
        self.assertEqual(out.finished_req_ids, {"pm"})
        self.assertIsNone(scheduler._pm_since)
        self.assertNotIn("pm", scheduler.requests)
        self.assertEqual(scheduler.kv_cache_manager.get_block_ids("pm"), ([], []))
        self.assertEqual({k: v[3] for k, v in snapshot(scheduler, self.workers).items()},
                         {k: v[3] for k, v in before.items()})

    def test_queued_pm_abort_keeps_the_lane_consistent(self):
        scheduler = self.make()
        self.start_workers(scheduler)
        add(scheduler, ["first"], prompt=7010, priority=-30, max_tokens=1)
        add(scheduler, ["second"], priority=-20, max_tokens=1)
        out = scheduler.schedule()
        self.assertEqual(out.num_scheduled_tokens.keys(), {"first"})
        scheduler.finish_requests("second", RequestStatus.FINISHED_ABORTED)  # queued PM leaves
        feedback(scheduler, out, prefill=True)
        scheduler.finish_requests("first", RequestStatus.FINISHED_ABORTED)  # running PM leaves
        out = scheduler.schedule()
        self.assertEqual(set(out.num_scheduled_tokens), set(self.workers))
        self.assertEqual(out.finished_req_ids, {"first", "second"})

    def test_paused_new_keeps_running_workers_and_holds_pm(self):
        scheduler = self.make()
        self.start_workers(scheduler)
        add(scheduler, ["pm"], priority=-10)
        scheduler.set_pause_state(PauseState.PAUSED_NEW)
        out = scheduler.schedule()
        self.assertEqual(set(out.num_scheduled_tokens), set(self.workers))
        self.assertIsNone(scheduler._pm_since)
        feedback(scheduler, out)
        scheduler.set_pause_state(PauseState.PAUSED_ALL)
        self.assertFalse(scheduler.schedule().num_scheduled_tokens)
        scheduler.set_pause_state(PauseState.UNPAUSED)
        self.assertEqual(scheduler.schedule().num_scheduled_tokens.keys(), {"pm"})

    def test_idle_streaming_pm_leaves_workers_runnable(self):
        scheduler = self.make()
        self.start_workers(scheduler)
        pm = make_request("idle", priority=-10, max_tokens=1)
        pm.resumable = True
        scheduler.add_request(pm)
        feedback(scheduler, scheduler.schedule())
        self.assertEqual(pm.status, RequestStatus.WAITING_FOR_STREAMING_REQ)
        add(scheduler, ["next"], priority=-20)
        step = scheduler.schedule()
        self.assertEqual(set(step.num_scheduled_tokens), set(self.workers))
        feedback(scheduler, step)
        scheduler.finish_requests("idle", RequestStatus.FINISHED_ABORTED)
        self.assertEqual(set(scheduler.schedule().num_scheduled_tokens), {"next"})

    def test_grammar_blocked_pm_never_latches_the_lane(self):
        scheduler = self.make()
        self.start_workers(scheduler)
        pm = make_request("pm", priority=-10)
        pm.status = RequestStatus.WAITING_FOR_STRUCTURED_OUTPUT_GRAMMAR
        pm.structured_output_request = SimpleNamespace(grammar=None)
        scheduler.add_request(pm)
        compiling = scheduler.schedule()
        self.assertFalse(compiling.num_scheduled_tokens)  # workers wait for the PM
        feedback(scheduler, compiling)
        pm.structured_output_request.grammar = ValueError("grammar compile failed")
        failing = scheduler.schedule()
        (error,) = feedback(scheduler, failing)[0].outputs
        self.assertEqual((error.request_id, error.finish_reason), ("pm", FinishReason.ERROR))
        out = scheduler.schedule()
        self.assertEqual(set(out.num_scheduled_tokens), set(self.workers))
        self.assertIsNone(scheduler._pm_since)

    def test_disabled_output_bytes_match_original(self):
        del os.environ["VLLM_PM_EXCLUSIVE"]
        os.environ["VLLM_PM_PRIORITY_MAX"] = "ignored"
        original = load_unpatched_scheduler_module()
        self.assertFalse(hasattr(original.Scheduler, "_init_pm_exclusive"))
        for policy in ("fcfs", "priority"):
            with self.subTest(policy=policy):
                baseline = self.make(scheduler_class=original.Scheduler, num_seqs=32, policy=policy)
                actual = self.make(num_seqs=32, policy=policy)
                for scheduler in (baseline, actual):
                    self.start_workers(scheduler)
                    add(scheduler, ["pm"], priority=-10)
                for _ in range(3):
                    left, right = baseline.schedule(), actual.schedule()
                    self.assertEqual(pickle.dumps(left), pickle.dumps(right))
                    feedback(baseline, left)
                    feedback(actual, right)
                self.assertEqual(snapshot(baseline, self.workers), snapshot(actual, self.workers))

    def test_requires_priority_policy_and_reserved_slot(self):
        with self.assertRaisesRegex(ValueError, "scheduling-policy priority"):
            self.make(policy="fcfs")
        with self.assertRaisesRegex(ValueError, "reserved PM slot"):
            self.make(num_seqs=1)

    def test_only_the_local_offloading_connector_is_allowed(self):
        scheduler = self.make()

        def config(name):
            return SimpleNamespace(
                kv_transfer_config=None if name is False else SimpleNamespace(kv_connector=name),
                ec_transfer_config=None,
            )

        for allowed in (False, "OffloadingConnector"):
            with patch.object(scheduler, "vllm_config", config(allowed)):
                scheduler._init_pm_exclusive()
        for rejected in ("NixlConnector", "LMCacheMPConnector", "SimpleCPUOffloadConnector",
                         "MultiConnector", None):
            with self.subTest(connector=rejected), \
                    patch.object(scheduler, "vllm_config", config(rejected)), \
                    self.assertRaisesRegex(ValueError, "local KV"):
                scheduler._init_pm_exclusive()


class AnthropicPriorityTest(unittest.TestCase):
    BASE = {"model": "m", "max_tokens": 8, "messages": [{"role": "user", "content": "hi"}]}

    @classmethod
    def setUpClass(cls):
        from vllm.entrypoints.anthropic import protocol, serving
        if "priority" not in protocol.AnthropicMessagesRequest.model_fields:
            raise unittest.SkipTest("protocol.py does not carry patches/anthropic-priority.patch")
        cls.protocol, cls.serving = protocol, serving

    def to_chat(self, body):
        request = self.protocol.AnthropicMessagesRequest.model_validate(body)
        return self.serving.AnthropicServingMessages.to_chat_completion_request(
            request, merge_inline_system=False)

    def test_body_priority_reaches_the_chat_request_streaming_or_not(self):
        for stream in (False, True):
            with self.subTest(stream=stream):
                chat = self.to_chat({**self.BASE, "stream": stream, "priority": -10})
                self.assertEqual((chat.priority, bool(chat.stream)), (-10, stream))
        chat = self.to_chat(self.BASE)
        self.assertEqual(chat.priority, 0)
        self.assertNotIn("priority", chat.model_fields_set)

    def test_header_priority_wins_like_the_openai_routes(self):
        chat = self.to_chat({**self.BASE, "priority": -10})
        get_priority = self.serving.AnthropicServingMessages._get_priority
        self.assertEqual(get_priority(chat, None), -10)
        self.assertEqual(get_priority(chat, SimpleNamespace(headers={"X-Vllm-Priority": "-20"})), -20)

    def test_priority_is_bounded_to_int64(self):
        from pydantic import ValidationError
        model = self.protocol.AnthropicMessagesRequest
        for boundary in (-(2**63), 2**63 - 1):
            self.assertEqual(self.to_chat({**self.BASE, "priority": boundary}).priority, boundary)
        for bad in (2**63, -(2**63) - 1, "high"):
            with self.subTest(priority=bad), self.assertRaises(ValidationError):
                model.model_validate({**self.BASE, "priority": bad})

    def test_header_overflow_returns_400_before_generation(self):
        cls = self.serving.AnthropicServingMessages
        handler = object.__new__(cls)
        handler._merge_inline_system = False
        raw = SimpleNamespace(headers={"X-Vllm-Priority": str(2**63)})
        for stream in (False, True):
            request = self.protocol.AnthropicMessagesRequest.model_validate({**self.BASE, "stream": stream})
            response = asyncio.run(handler.create_messages(request, raw))
            self.assertEqual(response.error.code, 400)

    def test_count_tokens_ignores_an_injected_priority(self):
        request = self.protocol.AnthropicCountTokensRequest.model_validate(
            {"model": "m", "messages": self.BASE["messages"], "priority": -10})
        self.assertFalse(hasattr(request, "priority"))


if __name__ == "__main__":
    unittest.main(verbosity=2)
