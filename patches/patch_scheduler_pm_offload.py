p = "/usr/local/lib/python3.12/dist-packages/vllm/v1/core/sched/scheduler.py"
txt = open(p).read()

if 'non_local_kv = kv_tc is not None and kv_tc.kv_connector != "OffloadingConnector"' in txt:
    print("scheduler.py already allows local OffloadingConnector with PM_EXCLUSIVE!")
    raise SystemExit(0)

old = """        if (
            self.parallel_config.pipeline_parallel_size != 1
            or self.parallel_config.data_parallel_size != 1
            or self.vllm_config.kv_transfer_config is not None
            or self.vllm_config.ec_transfer_config is not None
        ):"""
new = """        kv_tc = self.vllm_config.kv_transfer_config
        non_local_kv = kv_tc is not None and kv_tc.kv_connector != "OffloadingConnector"
        if (
            self.parallel_config.pipeline_parallel_size != 1
            or self.parallel_config.data_parallel_size != 1
            or non_local_kv
            or self.vllm_config.ec_transfer_config is not None
        ):"""
assert old in txt, "old guard not found in scheduler.py"
txt = txt.replace(old, new, 1)

old2 = """        pm_waiting = any(
            self._is_pm(r) and r.status != RequestStatus.WAITING_FOR_STREAMING_REQ
            for r in self.kv_holding_waiting
        ) or (
            self._pause_state == PauseState.UNPAUSED
            and bool(self.waiting)
            and self._is_pm(self.waiting.peek_request())
        )"""
new2 = """        pm_waiting = any(
            self._is_pm(r) and r.status != RequestStatus.WAITING_FOR_STREAMING_REQ
            for r in self.kv_holding_waiting
        ) or any(
            self._is_pm(r) for r in getattr(self, "async_kv_waiting", ())
        ) or (
            self._pause_state == PauseState.UNPAUSED
            and bool(self.waiting)
            and self._is_pm(self.waiting.peek_request())
        )"""
assert old2 in txt, "old2 pm_waiting not found"
txt = txt.replace(old2, new2, 1)

open(p, "w").write(txt)
print("Patched scheduler.py cleanly to allow local OffloadingConnector with PM_EXCLUSIVE!")
