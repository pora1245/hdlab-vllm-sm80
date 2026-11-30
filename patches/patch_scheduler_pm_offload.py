# SPDX-License-Identifier: Apache-2.0
"""Let the PM-exclusive scheduler run with vLLM's local OffloadingConnector.

`pm-exclusive.patch` already ships the relaxed guard for the v8 scheduler, so
on a current build this helper only verifies it and changes nothing. It
upgrades an older PM-exclusive scheduler whose guard rejected every KV
connector, and fails closed (no write) on any other layout.

Usage: python3 patch_scheduler_pm_offload.py [VLLM_ROOT]
"""

import sys
import tempfile
from pathlib import Path

DEFAULT_ROOT = Path("/usr/local/lib/python3.12/dist-packages/vllm")

LEGACY_GUARD = """        if (
            self.parallel_config.pipeline_parallel_size != 1
            or self.parallel_config.data_parallel_size != 1
            or self.vllm_config.kv_transfer_config is not None
            or self.vllm_config.ec_transfer_config is not None
        ):"""
RELAXED_GUARD = """        kv_tc = self.vllm_config.kv_transfer_config
        non_local_kv = kv_tc is not None and kv_tc.kv_connector != "OffloadingConnector"
        if (
            self.parallel_config.pipeline_parallel_size != 1
            or self.parallel_config.data_parallel_size != 1
            or non_local_kv
            or self.vllm_config.ec_transfer_config is not None
        ):"""

# The pre-v8 fork tracked async KV loads in its own queues; its PM-waiting
# check must also see PMs whose KV is still loading.
LEGACY_PM_WAITING = """        pm_waiting = any(
            self._is_pm(r) and r.status != RequestStatus.WAITING_FOR_STREAMING_REQ
            for r in self.kv_holding_waiting
        ) or (
            self._pause_state == PauseState.UNPAUSED
            and bool(self.waiting)
            and self._is_pm(self.waiting.peek_request())
        )"""
LEGACY_PM_WAITING_ASYNC = """        pm_waiting = any(
            self._is_pm(r) and r.status != RequestStatus.WAITING_FOR_STREAMING_REQ
            for r in self.kv_holding_waiting
        ) or any(
            self._is_pm(r) for r in getattr(self, "async_kv_waiting", ())
        ) or (
            self._pause_state == PauseState.UNPAUSED
            and bool(self.waiting)
            and self._is_pm(self.waiting.peek_request())
        )"""


LEGACY_PM_WAITING_UNPAUSED = """        pm_waiting = self._pause_state == PauseState.UNPAUSED and (
            any(
                self._is_pm(r) and r.status != RequestStatus.WAITING_FOR_STREAMING_REQ
                for r in self.kv_holding_waiting
            )
            or any(self._is_pm(r) for r in getattr(self, "async_kv_waiting", ()))
            or (bool(self.waiting) and self._is_pm(self.waiting.peek_request()))
        )"""


def upgrade(text: str) -> tuple[str, str]:
    """Return (new text, what happened); raise on an unrecognized layout."""
    if "def _init_pm_exclusive" not in text:
        return text, "PM-exclusive scheduler not installed; nothing to do"
    relaxed, legacy = text.count(RELAXED_GUARD), text.count(LEGACY_GUARD)
    if relaxed == 1 and legacy == 0:
        new, what = text, "local OffloadingConnector already allowed"
    elif relaxed == 0 and legacy == 1:
        new, what = text.replace(LEGACY_GUARD, RELAXED_GUARD, 1), "allowed local OffloadingConnector"
    else:
        raise RuntimeError(
            f"PM offload guard: unrecognized layout (relaxed={relaxed}, legacy={legacy})"
        )
    if "self.kv_holding_waiting" in new:
        layouts = (LEGACY_PM_WAITING, LEGACY_PM_WAITING_ASYNC, LEGACY_PM_WAITING_UNPAUSED)
        if sum(new.count(layout) for layout in layouts) != 1:
            raise RuntimeError("PM offload guard: unrecognized legacy PM-waiting check")
        for old in layouts[:2]:
            if old in new:
                new = new.replace(old, LEGACY_PM_WAITING_UNPAUSED, 1)
                what += "; legacy KV wait queues respect pause state"
                break
    return new, what


def install(root: Path) -> str:
    path = root / "v1/core/sched/scheduler.py"
    text = path.read_text(encoding="utf-8")
    new, what = upgrade(text)
    if new != text:
        compile(new, str(path), "exec")
        with tempfile.NamedTemporaryFile(
            mode="w", encoding="utf-8", dir=path.parent, delete=False
        ) as tmp:
            staged = Path(tmp.name)
            try:
                tmp.write(new)
                tmp.flush()
                staged.chmod(path.stat().st_mode)
                staged.replace(path)
            finally:
                staged.unlink(missing_ok=True)
    return what


if __name__ == "__main__":
    root = Path(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT_ROOT
    print(f"scheduler.py: {install(root)}")
