# SPDX-License-Identifier: Apache-2.0
"""CPU tests of how the v8 PM-exclusive lane treats KV capacity.

The pre-v8 fork pinned a PM prefix in a reserved KV pool
(VLLM_PM_KV_RESERVE_TOKENS). That reserve/pin feature is not part of the v8
port: the patch refuses a non-zero reserve, keeps paused workers' KV intact,
and relies on CPU KV offloading (OffloadingConnector) to reload an evicted PM
prefix. These tests cover that contract with a scheduler-side stand-in for the
offloading connector whose CPU hits load asynchronously.

    cd tests && python3 -m pytest -q test_pm_exclusive.py test_pm_kv_pin.py
"""

import os
import unittest
from unittest.mock import patch

import test_pm_exclusive as exclusive
from vllm.distributed.kv_transfer.kv_connector.v1.base import (
    KVConnectorMetadata,
    SupportsHMA,
)
from vllm.v1.outputs import KVConnectorOutput
from vllm.v1.request import RequestStatus

add, feedback, snapshot = exclusive.add, exclusive.feedback, exclusive.snapshot


class FakeOffloadConnector(SupportsHMA):
    """Scheduler-side OffloadingConnector stand-in: CPU prefix hits load async."""

    requires_kv_delivery = False
    supports_divergent_local_hybrid_hits = False

    def __init__(self, hits=None):
        self.hits = dict(hits or {})  # request_id -> tokens available on CPU
        self.loads = []
        self.finished = []

    def on_new_request(self, request):
        pass

    def get_num_new_matched_tokens(self, request, num_computed_tokens):
        tokens = max(0, self.hits.get(request.request_id, 0) - num_computed_tokens)
        return tokens, bool(tokens)

    def update_state_after_alloc(self, request, blocks, num_external_tokens):
        if num_external_tokens:
            self.loads.append(request.request_id)

    def build_connector_meta(self, scheduler_output):
        return KVConnectorMetadata()

    def update_connector_output(self, connector_output):
        pass

    def request_finished_all_groups(self, request, block_ids):
        self.finished.append(request.request_id)
        return False, None

    def get_kv_connector_stats(self):
        return None

    def take_events(self):
        return ()

    def has_pending_push_work(self):
        return False

    def reset_cache(self):
        return True

    def shutdown(self):
        pass


def loaded(*req_ids):
    return KVConnectorOutput(finished_recving=set(req_ids))


class PmKvTest(exclusive.PmTestCase):
    def free_blocks(self, scheduler):
        return scheduler.kv_cache_manager.block_pool.get_num_free_blocks()

    def test_kv_reserve_setting_is_rejected(self):
        for value in ("128", "131072"):
            with self.subTest(value=value), \
                    patch.dict(os.environ, {"VLLM_PM_KV_RESERVE_TOKENS": value}), \
                    self.assertRaisesRegex(ValueError, "VLLM_PM_KV_RESERVE_TOKENS"):
                self.make()
        for value in ("0", ""):
            with self.subTest(value=value), patch.dict(os.environ, {"VLLM_PM_KV_RESERVE_TOKENS": value}):
                self.assertTrue(self.make()._pm_exclusive)

    def test_shortage_waits_for_deferred_frees(self):
        # Async scheduling with a KV connector fences freed blocks until the step
        # that may still write them is processed (Scheduler.defer_block_free).
        scheduler = self.make(blocks=40, hybrid=False, num_seqs=4)
        scheduler.defer_block_free = True
        add(scheduler, ["worker"], prompt=480)  # 30 of 39 blocks
        dispatched = scheduler.schedule()
        self.assertEqual(dispatched.num_scheduled_tokens, {"worker": 480})
        scheduler.finish_requests("worker", RequestStatus.FINISHED_ABORTED)
        self.assertTrue(scheduler.deferred_frees)
        add(scheduler, ["pm"], priority=-10, prompt=320)  # 20 blocks, 9 free until the fence
        blocked = scheduler.schedule()
        self.assertFalse(blocked.num_scheduled_tokens)
        self.assertFalse(scheduler._pm_kv_errors, "PM failed while KV was still being returned")
        feedback(scheduler, dispatched)
        feedback(scheduler, blocked)
        self.assertEqual(self.free_blocks(scheduler), 39)
        self.assertEqual(scheduler.schedule().num_scheduled_tokens, {"pm": 320})

    def test_shortage_waits_for_blocks_of_an_aborted_async_load(self):
        scheduler = self.make(blocks=40, hybrid=False, num_seqs=4)
        scheduler.connector = FakeOffloadConnector({"loader": 448})
        add(scheduler, ["loader"], prompt=480)
        self.assertFalse(scheduler.schedule().num_scheduled_tokens)
        self.assertEqual(scheduler.requests["loader"].status, RequestStatus.WAITING_FOR_REMOTE_KVS)
        scheduler.finish_requests("loader", RequestStatus.FINISHED_ABORTED)
        self.assertIn("loader", scheduler.requests)  # its blocks wait for the load to land
        add(scheduler, ["pm"], priority=-10, prompt=320)
        blocked = scheduler.schedule()
        self.assertFalse(blocked.num_scheduled_tokens)
        self.assertFalse(scheduler._pm_kv_errors)
        feedback(scheduler, blocked, kv_connector_output=loaded("loader"))
        self.assertNotIn("loader", scheduler.requests)
        self.assertEqual(scheduler.schedule().num_scheduled_tokens, {"pm": 320})

    def test_pm_cpu_hit_loads_async_while_workers_stay_paused(self):
        scheduler = self.make()
        connector = scheduler.connector = FakeOffloadConnector({"pm": 32})
        self.start_workers(scheduler)
        before = snapshot(scheduler, self.workers)
        add(scheduler, ["pm"], priority=-10, max_tokens=1)
        loading = scheduler.schedule()
        self.assertFalse(loading.num_scheduled_tokens)
        self.assertEqual(scheduler.requests["pm"].status, RequestStatus.WAITING_FOR_REMOTE_KVS)
        self.assertEqual(connector.loads, ["pm"])
        feedback(scheduler, loading)
        still_loading = scheduler.schedule()
        self.assertFalse(still_loading.num_scheduled_tokens)
        feedback(scheduler, still_loading, kv_connector_output=loaded("pm"))
        run = scheduler.schedule()
        self.assertEqual(run.num_scheduled_tokens, {"pm": 8})  # 40 - 32 reloaded tokens
        self.assertEqual(snapshot(scheduler, self.workers), before)
        feedback(scheduler, run)
        resumed = scheduler.schedule()
        self.assertEqual(set(resumed.num_scheduled_tokens), set(self.workers))
        self.assertEqual(resumed.finished_req_ids, {"pm"})
        self.assertEqual(connector.finished, ["pm"])

    def test_loading_pm_keeps_slot_even_when_higher_priority_pm_arrives(self):
        scheduler = self.make(blocks=40, hybrid=False, num_seqs=4)
        connector = scheduler.connector = FakeOffloadConnector({"first": 320, "second": 320})
        add(scheduler, ["first"], priority=-10, prompt=400, max_tokens=1)
        loading = scheduler.schedule()
        scheduler.add_request(exclusive.make_request("second", priority=-20, prompt=400, first=601))
        pending = scheduler.schedule()
        self.assertEqual(connector.loads, ["first"])
        self.assertFalse(pending.num_scheduled_tokens)
        self.assertFalse(scheduler._pm_kv_errors)
        feedback(scheduler, loading, kv_connector_output=loaded("first"))
        feedback(scheduler, pending)
        run = scheduler.schedule()
        self.assertEqual(run.num_scheduled_tokens, {"first": 80})
        feedback(scheduler, run)
        scheduler.schedule()
        self.assertEqual(connector.loads, ["first", "second"])

    def test_pm_aborted_mid_load_releases_lane_then_blocks(self):
        scheduler = self.make()
        scheduler.connector = FakeOffloadConnector({"pm": 32})
        self.start_workers(scheduler)
        add(scheduler, ["pm"], priority=-10)
        loading = scheduler.schedule()
        self.assertFalse(loading.num_scheduled_tokens)
        scheduler.finish_requests("pm", RequestStatus.FINISHED_ABORTED)
        self.assertTrue(scheduler._pm_kv_release_pending())
        feedback(scheduler, loading)
        out = scheduler.schedule()
        self.assertEqual(set(out.num_scheduled_tokens), set(self.workers))
        self.assertIsNone(scheduler._pm_since)
        free_before_landing = self.free_blocks(scheduler)
        feedback(scheduler, out, kv_connector_output=loaded("pm"))
        self.assertNotIn("pm", scheduler.requests)
        self.assertGreater(self.free_blocks(scheduler), free_before_landing)

    def test_pm_load_ignores_paused_worker_prefill_reservation(self):
        scheduler = self.make(blocks=300, hybrid=False, num_seqs=4, reserve_full_isl=False)
        scheduler.connector = FakeOffloadConnector({"pm": 32})
        add(scheduler, ["long-worker"], prompt=6000)
        chunk = scheduler.schedule()
        self.assertEqual(chunk.num_scheduled_tokens, {"long-worker": 3072})
        feedback(scheduler, chunk, prefill=True)
        # The worker's unfinished prefill reserves more blocks than are free, so
        # the worker-lane rule would refuse any async load.
        self.assertGreater(scheduler._inflight_prefill_reserved_blocks(), self.free_blocks(scheduler))
        add(scheduler, ["pm"], priority=-10, prompt=64)
        loading = scheduler.schedule()
        self.assertFalse(loading.num_scheduled_tokens)
        self.assertFalse(scheduler._pm_kv_errors)
        self.assertEqual(scheduler.requests["pm"].status, RequestStatus.WAITING_FOR_REMOTE_KVS)
        feedback(scheduler, loading, kv_connector_output=loaded("pm"))
        self.assertEqual(scheduler.schedule().num_scheduled_tokens, {"pm": 32})

    def test_cancelled_shortage_does_not_fail_reused_request_id(self):
        scheduler = self.make(blocks=40, hybrid=False, num_seqs=4)
        add(scheduler, ["worker"], prompt=480)
        feedback(scheduler, scheduler.schedule())
        add(scheduler, ["pm"], priority=-10, prompt=320)
        blocked = scheduler.schedule()
        self.assertTrue(scheduler._pm_kv_errors)
        scheduler.finish_requests("pm", RequestStatus.FINISHED_ABORTED)
        add(scheduler, ["pm"], priority=-10, prompt=16)
        feedback(scheduler, blocked)
        self.assertEqual(scheduler.schedule().num_scheduled_tokens, {"pm": 16})

    def test_pm_that_cannot_fit_fails_once_nothing_is_pending(self):
        scheduler = self.make(blocks=40, hybrid=False, num_seqs=4)
        scheduler.connector = FakeOffloadConnector({"pm": 32})
        add(scheduler, ["worker"], prompt=480, max_tokens=64)
        feedback(scheduler, scheduler.schedule())
        add(scheduler, ["pm"], priority=-10, prompt=320)  # needs 20 blocks, 9 free, no release coming
        blocked = scheduler.schedule()
        self.assertFalse(scheduler._pm_kv_release_pending())
        (error,) = feedback(scheduler, blocked)[0].outputs
        self.assertEqual(error.request_id, "pm")
        self.assertEqual(scheduler.requests["worker"].num_preemptions, 0)
        self.assertEqual(scheduler.schedule().num_scheduled_tokens, {"worker": 1})


if __name__ == "__main__":
    unittest.main(verbosity=2)
