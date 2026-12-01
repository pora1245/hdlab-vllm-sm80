# SPDX-License-Identifier: Apache-2.0
"""CPU unit and installer idempotency tests for CED prefix caching and CPU offload."""

import ast
import importlib.util
import os
import shutil
import subprocess
import tempfile
import textwrap
import unittest
from collections import OrderedDict
from collections.abc import Sequence
from pathlib import Path
from types import SimpleNamespace as NS
from typing import Any

REPO = Path(__file__).resolve().parents[1]
PATCH_SCRIPT = REPO / "patches/patch_prefill_layer20.py"
OFFLOAD_PATCH_SCRIPT = REPO / "patches/patch_offload_dsv41.py"
PM_PATCH = REPO / "patches/pm-exclusive.patch"

CED_METHODS = (
    "_hdlab_ced_init",
    "_hdlab_ced_split_pos",
    "_hdlab_ced_has_valid_swa_at",
    "_hdlab_ced_has_valid_ext_swa_at",
    "_hdlab_ced_record_valid_swa",
    "_hdlab_ced_validate_prefix_hit",
)

_METHOD_CONSTANTS = (
    "_CED_INIT_METHOD",
    "_CED_SPLIT_METHOD",
    "_PAGE_METHODS",
    "_VALIDATE_HIT_METHOD",
)


class _Blk:
    def __init__(self, bid, h=None, null=False):
        self.block_id = bid
        self.block_hash = h
        self.is_null = null


class _KVCacheBlocks:
    def __init__(self, blocks):
        self.blocks = blocks


class _DummyLogger:
    def info(self, *args, **kwargs):
        pass


def _compile_ced_methods(method_sources: list[str], filename: str):
    ns = {
        "Request": object,
        "KVCacheBlocks": _KVCacheBlocks,
        "logger": _DummyLogger(),
    }

    class _Harness:
        pass

    joined = "\n\n".join(textwrap.dedent(s) for s in method_sources)
    mod_ast = ast.parse(joined, filename=filename)
    found = set()
    for fn in mod_ast.body:
        if isinstance(fn, ast.FunctionDef) and fn.name in CED_METHODS:
            found.add(fn.name)
            exec(compile(ast.Module([fn], []), filename, "exec"), ns)
            setattr(_Harness, fn.name, ns[fn.name])
    missing = set(CED_METHODS) - found
    if missing:
        raise AssertionError(f"Missing CED methods in {filename}: {sorted(missing)}")
    return _Harness


def _extract_ced_cls_from_scheduler(scheduler_path: Path):
    src = scheduler_path.read_text(encoding="utf-8")
    tree = ast.parse(src)
    cls = next(
        n for n in ast.walk(tree) if isinstance(n, ast.ClassDef) and n.name == "Scheduler"
    )
    method_sources = [
        ast.get_source_segment(src, fn)
        for fn in cls.body
        if isinstance(fn, ast.FunctionDef) and fn.name in CED_METHODS
    ]
    return _compile_ced_methods(method_sources, str(scheduler_path))


def _extract_ced_cls_from_patch_script():
    src = PATCH_SCRIPT.read_text(encoding="utf-8")
    tree = ast.parse(src)
    consts = {}
    for stmt in tree.body:
        if (
            isinstance(stmt, ast.Assign)
            and len(stmt.targets) == 1
            and isinstance(stmt.targets[0], ast.Name)
            and stmt.targets[0].id in _METHOD_CONSTANTS
            and isinstance(stmt.value, ast.Constant)
            and isinstance(stmt.value.value, str)
        ):
            consts[stmt.targets[0].id] = stmt.value.value
    missing = set(_METHOD_CONSTANTS) - set(consts)
    if missing:
        raise AssertionError(f"Missing CED constants in {PATCH_SCRIPT}: {sorted(missing)}")
    return _compile_ced_methods([consts[k] for k in _METHOD_CONSTANTS], str(PATCH_SCRIPT))


def _make_scheduler(cls, *, block_size=128, speculative=True, connector=None, max_num_seqs=8):
    sch = cls()
    sch.use_pp = False
    sch.block_size = block_size
    sch.lora_config = None
    sch.connector = connector
    sch.cache_config = NS(enable_prefix_caching=True)
    hf_cfg = NS(kv_source_layer_ids=(20,), num_hidden_layers=40, sliding_window=128)
    sch.vllm_config = NS(
        model_config=NS(hf_text_config=hf_cfg),
        parallel_config=NS(data_parallel_size=1),
        speculative_config=NS(method="dspark") if speculative else None,
        scheduler_config=NS(max_num_seqs=max_num_seqs),
    )

    full_mgr = NS(block_size=block_size, kv_cache_spec=NS(prefix_cacheable=True))
    ring_mgr = NS(block_size=8, kv_cache_spec=NS(prefix_cacheable=False))

    cached_by_hash = {}
    req_blocks = {}

    class _Coord:
        single_type_managers = (full_mgr, ring_mgr)

        @staticmethod
        def find_longest_cache_hit(block_hashes, max_hit):
            n_blks = min(max_hit // block_size, len(block_hashes))
            matched = []
            for i in range(n_blks):
                blk = cached_by_hash.get(block_hashes[i])
                if blk is None:
                    break
                matched.append(blk)
            hit_len = len(matched) * block_size
            return (matched, []), hit_len, 0

    class _KVMgr:
        coordinator = _Coord()
        block_pool = NS(hash_block_size=block_size)
        empty_kv_cache_blocks = _KVCacheBlocks([[], []])

        @staticmethod
        def create_kv_cache_blocks(blk_lists):
            return _KVCacheBlocks(list(blk_lists))

        @staticmethod
        def get_blocks(rid):
            return _KVCacheBlocks(req_blocks[rid])

        @staticmethod
        def truncate_computed_blocks(blocks, length):
            n_blks = length // block_size
            return _KVCacheBlocks([blocks.blocks[0][:n_blks], []])

        @staticmethod
        def cache_blocks(request, num_computed_tokens):
            n_blks = min(num_computed_tokens // block_size, len(req_blocks[request.request_id][0]))
            for i in range(n_blks):
                blk = req_blocks[request.request_id][0][i]
                if blk.block_hash is None:
                    blk.block_hash = request.block_hashes[i]
                cached_by_hash[request.block_hashes[i]] = blk

    sch.kv_cache_manager = _KVMgr()
    sch._req_blocks = req_blocks
    sch._cached_by_hash = cached_by_hash
    sch._hdlab_ced_init()
    return sch


def _resolve_vllm_root() -> Path | None:
    for env_var in ("HDLAB_VLLM_ROOT", "HDLAB_CED_TEST_VLLM_ROOT"):
        env_tree = os.environ.get(env_var)
        if env_tree and (Path(env_tree) / "v1/core/sched/scheduler.py").is_file():
            return Path(env_tree)
    spec = importlib.util.find_spec("vllm")
    if spec is not None and spec.submodule_search_locations:
        candidate = Path(next(iter(spec.submodule_search_locations)))
        if (candidate / "v1/core/sched/scheduler.py").is_file():
            return candidate
    return None


def _run_installer_on_tree(vllm_root: Path):
    src = PATCH_SCRIPT.read_text(encoding="utf-8")
    if not (vllm_root / "v1/core/sched/output.py").is_file():
        # Run scheduler-only section when given a partial snapshot (e.g. scheduler.py only).
        head_end = src.index("# ---------------------------------------------------------------------------\n# 1. attention.py:")
        s6_start = src.index("# ---------------------------------------------------------------------------\n# 6. v1/core/sched/scheduler.py:")
        s7_start = src.index("# ---------------------------------------------------------------------------\n# 7. v1/worker/gpu/model_runner.py:")
        src = src[:head_end] + src[s6_start:s7_start] + "\n_commit()\n"
    src = src.replace(
        'VLLM = Path("/usr/local/lib/python3.12/dist-packages/vllm")',
        f"VLLM = Path({repr(str(vllm_root))})",
        1,
    )
    ns = {"__file__": str(PATCH_SCRIPT), "__name__": "patch_prefill_layer20_test"}
    exec(compile(src, str(PATCH_SCRIPT), "exec"), ns)


def _has_offload_targets(vllm_root: Path) -> bool:
    return all(
        (vllm_root / rel).is_file()
        for rel in (
            "distributed/kv_transfer/kv_connector/v1/offloading/config.py",
            "distributed/kv_transfer/kv_connector/v1/offloading/scheduler.py",
            "v1/core/single_type_kv_cache_manager.py",
        )
    )


def _run_offload_installer_on_tree(vllm_root: Path):
    src = OFFLOAD_PATCH_SCRIPT.read_text(encoding="utf-8")
    old_env = os.environ.get("HDLAB_VLLM_ROOT")
    os.environ["HDLAB_VLLM_ROOT"] = str(vllm_root)
    try:
        ns = {"__file__": str(OFFLOAD_PATCH_SCRIPT), "__name__": "patch_offload_dsv41_test"}
        exec(compile(src, str(OFFLOAD_PATCH_SCRIPT), "exec"), ns)
    finally:
        if old_env is None:
            os.environ.pop("HDLAB_VLLM_ROOT", None)
        else:
            os.environ["HDLAB_VLLM_ROOT"] = old_env


def _extract_patched_sliding_window_lookup():
    src = OFFLOAD_PATCH_SCRIPT.read_text(encoding="utf-8")
    tree = ast.parse(src, filename=str(OFFLOAD_PATCH_SCRIPT))
    for node in ast.walk(tree):
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            val = node.value
            if "def _sliding_window_lookup(" in val and "drop_eagle_chunk" in val:
                dedented = textwrap.dedent(val)
                class _LookupResult:
                    HIT = "HIT"
                    HIT_PENDING = "HIT_PENDING"
                    RETRY = "RETRY"
                    MISS = "MISS"
                ns = {"LookupResult": _LookupResult, "Sequence": Sequence, "OffloadKey": Any, "ReqContext": Any}
                exec(compile(ast.parse(dedented), str(OFFLOAD_PATCH_SCRIPT), "exec"), ns)
                return ns["_sliding_window_lookup"], _LookupResult
    raise AssertionError("Patched _sliding_window_lookup snippet not found in patch_offload_dsv41.py")


class CedPrefixCacheTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.fixture_root = _resolve_vllm_root()
        if cls.fixture_root is not None:
            cls.patched_parent = Path(tempfile.mkdtemp(prefix="ced_test_tree_"))
            cls.patched_tmp = cls.patched_parent / "vllm"
            shutil.copytree(cls.fixture_root, cls.patched_tmp, dirs_exist_ok=True, symlinks=True)
            _run_installer_on_tree(cls.patched_tmp)
            if _has_offload_targets(cls.patched_tmp):
                _run_offload_installer_on_tree(cls.patched_tmp)
            cls.patched_sch_path = cls.patched_tmp / "v1/core/sched/scheduler.py"
            cls.sch_cls = _extract_ced_cls_from_scheduler(cls.patched_sch_path)
        else:
            cls.patched_parent = None
            cls.patched_tmp = None
            cls.patched_sch_path = None
            cls.sch_cls = _extract_ced_cls_from_patch_script()

    @classmethod
    def tearDownClass(cls):
        if getattr(cls, "patched_parent", None) is not None:
            shutil.rmtree(cls.patched_parent, ignore_errors=True)

    def test_ced_ledger_compat_assertions(self):
        full = NS(block_size=64, kv_cache_spec=NS(prefix_cacheable=True))
        ring = NS(block_size=8, kv_cache_spec=NS(prefix_cacheable=False))
        req_blocks = {}
        sch = _make_scheduler(self.sch_cls, block_size=64)
        sch._hdlab_ced_swa_warmup = 128
        sch._hdlab_ced_valid_swa_hashes = OrderedDict()
        sch.kv_cache_manager = NS(
            coordinator=NS(single_type_managers=(full, ring)),
            block_pool=NS(hash_block_size=64),
            get_blocks=lambda rid: _KVCacheBlocks(req_blocks[rid]),
        )
        pages = [_Blk(10 + i, object()) for i in range(8)]
        req_blocks["A"] = [pages, [_Blk(99)]]
        req_a = NS(request_id="A", num_prompt_tokens=512, block_hashes=[p.block_hash for p in pages])
        sch._hdlab_ced_record_valid_swa(req_a, 0, 512, 0, True)
        hit = _KVCacheBlocks([pages[:8], []])
        self.assertTrue(sch._hdlab_ced_has_valid_swa_at(hit, 512))

        sch._hdlab_ced_record_valid_swa(req_a, 384, 512, 0, False)
        self.assertFalse(sch._hdlab_ced_has_valid_swa_at(hit, 512))
        sch._hdlab_ced_record_valid_swa(req_a, 384, 512, 0, True)
        self.assertTrue(sch._hdlab_ced_has_valid_swa_at(hit, 512))

        pages[7].block_hash = object()
        self.assertFalse(sch._hdlab_ced_has_valid_swa_at(hit, 512))

        sch._hdlab_ced_valid_swa_hashes.clear()
        sch._hdlab_ced_record_valid_swa(req_a, 0, 512, 256, True)
        self.assertTrue(sch._hdlab_ced_has_valid_swa_at(_KVCacheBlocks([pages[:8], []]), 512))
        self.assertFalse(sch._hdlab_ced_has_valid_swa_at(_KVCacheBlocks([pages[:5], []]), 320))

    def test_async_overlap_stamps_prompt_on_completion_and_midblock_chunk(self):
        if self.patched_sch_path is not None:
            src = self.patched_sch_path.read_text(encoding="utf-8")
            self.assertNotIn("and not request.num_in_flight_tokens", src)
            self.assertIn("_hdlab_ced_pending_steps.pop(id(scheduler_output), None)", src)
            self.assertIn("if _ced_step_stamps is not None and not output_is_stale:", src)

        # Simulate chunked prefill [0, 1000) + [1000, 2500) where chunk 1 ends mid-block 7.
        sch = _make_scheduler(self.sch_cls, block_size=128, speculative=True)
        n_prompt = 2500
        n_blks = (n_prompt + 127) // 128
        hashes = [f"h-{i}".encode() for i in range(n_blks)]
        pages = [_Blk(100 + i, hashes[i]) for i in range(n_blks)]
        sch._req_blocks["R1"] = [pages, [_Blk(999)]]
        req = NS(
            request_id="R1",
            num_prompt_tokens=n_prompt,
            num_tokens=n_prompt,
            block_hashes=hashes,
            sampling_params=NS(prompt_logprobs=None),
            has_encoder_inputs=False,
        )

        # Step 0 scheduled [0, 1000) and invalidated blocks 0..7; completed step 0.
        sch._hdlab_ced_record_valid_swa(req, 0, 1000, 0, False)
        sch._hdlab_ced_record_valid_swa(req, 0, 1000, 0, True)
        self.assertIn(106, sch._hdlab_ced_valid_swa_hashes)
        self.assertNotIn(107, sch._hdlab_ced_valid_swa_hashes)

        # Step 1 scheduled [1000, 2500); Step 2 decode starts async before Step 1 completes.
        sch._hdlab_ced_record_valid_swa(req, 1000, 2500, 0, False)
        sch._hdlab_ced_pending_steps[42] = {"R1": (1000, 2500, 0)}
        step_stamps = sch._hdlab_ced_pending_steps.pop(42)
        rng = step_stamps["R1"]
        sch._hdlab_ced_record_valid_swa(req, rng[0], rng[1], rng[2], True)
        self.assertIn(107, sch._hdlab_ced_valid_swa_hashes)
        self.assertTrue(sch._hdlab_ced_has_valid_swa_at(_KVCacheBlocks([pages[:18], []]), 2304))

        # Subsequent request with identical prefix hits local GPU cache immediately (max_tokens=1 case).
        for i in range(18):
            sch._cached_by_hash[hashes[i]] = pages[i]
        req_repeat = NS(
            request_id="R1_REP",
            num_prompt_tokens=n_prompt,
            num_tokens=n_prompt,
            block_hashes=hashes,
            sampling_params=NS(prompt_logprobs=None),
            has_encoder_inputs=False,
            shared_prefix_boundary=0,
        )
        _, loc, ext, _, tot = sch._hdlab_ced_validate_prefix_hit(
            req_repeat, _KVCacheBlocks([pages[:18], []]), 2304, 0, False
        )
        self.assertEqual((loc, ext, tot), (2304, 0, 2304))
        self.assertEqual(req_repeat._hdlab_swa_valid_from, 0)

        # Preempted / stale output must not stamp blocks.
        pages2 = [_Blk(300 + i, hashes[i]) for i in range(n_blks)]
        sch._req_blocks["R2"] = [pages2, [_Blk(998)]]
        req2 = NS(
            request_id="R2",
            num_prompt_tokens=n_prompt,
            num_tokens=n_prompt,
            block_hashes=hashes,
        )
        sch._hdlab_ced_record_valid_swa(req2, 0, 1000, 0, False)
        output_is_stale = True
        if not output_is_stale:
            sch._hdlab_ced_record_valid_swa(req2, 0, 1000, 0, True)
        self.assertNotIn(300, sch._hdlab_ced_valid_swa_hashes)

    def test_doc_a_38k_eagle_drop_gpuhit_and_offload_reload_and_midprefix_rollback(self):
        ext_store = {}
        max_hit_caps = []

        class _Connector:
            @staticmethod
            def get_num_new_matched_tokens(request, num_local_aligned):
                max_hit_caps.append(getattr(request, "_hdlab_max_hit_tokens", None))
                cap = getattr(request, "_hdlab_max_hit_tokens", None)
                avail = 0
                for idx, h in enumerate(request.block_hashes):
                    if h in ext_store:
                        avail = (idx + 1) * 128
                    else:
                        break
                avail = min(avail, (max(0, request.num_tokens - 1) // 128) * 128)
                # Simulate EAGLE drop of 1 trailing block from full match.
                if avail >= 38784:
                    avail -= 128
                if cap is not None:
                    avail = min(avail, cap)
                ext_tokens = max(0, avail - num_local_aligned)
                return ext_tokens, bool(ext_tokens)

        sch = _make_scheduler(self.sch_cls, block_size=128, speculative=True, connector=_Connector())
        self.assertEqual(sch._hdlab_ced_tail_tokens, 2688)
        self.assertEqual(sch._hdlab_ced_swa_warmup, 2413)

        for n_prompt, expected_split, expected_hit in (
            (38787, 36096, 38656),
            (38784, 35968, 38528),
        ):
            sch._hdlab_ced_valid_swa_hashes.clear()
            sch._hdlab_ced_valid_ext_hashes.clear()
            ext_store.clear()

            n_blks = (n_prompt + 127) // 128
            hashes = [f"doc-{n_prompt}-{i}".encode() for i in range(n_blks)]
            pages = [_Blk(1000 + i, hashes[i]) for i in range(n_blks)]
            sch._req_blocks["COLD"] = [pages, [_Blk(9000)]]
            req_cold = NS(
                request_id="COLD",
                num_prompt_tokens=n_prompt,
                num_tokens=n_prompt,
                block_hashes=hashes,
                sampling_params=NS(prompt_logprobs=None),
                has_encoder_inputs=False,
                shared_prefix_boundary=0,
            )
            split_pos = sch._hdlab_ced_split_pos(req_cold)
            self.assertEqual(split_pos, expected_split)

            # Prefill chunks [0 .. split_pos) write_kv_only=True (prune_ext=True).
            sch._hdlab_ced_record_valid_swa(req_cold, 0, split_pos, 0, False, True)
            req_cold._hdlab_swa_valid_from = split_pos
            for i in range(split_pos // 128):
                ext_store[hashes[i]] = True

            # Tail chunk [split_pos .. n_prompt) full 40L completes.
            sch._hdlab_ced_record_valid_swa(req_cold, split_pos, n_prompt, split_pos, False)
            sch._hdlab_ced_record_valid_swa(req_cold, split_pos, n_prompt, split_pos, True)
            for i in range(split_pos // 128, n_prompt // 128):
                sch._cached_by_hash[hashes[i]] = pages[i]
                ext_store[hashes[i]] = True

            last_blk_idx = expected_hit // 128 - 1
            self.assertIn(pages[last_blk_idx].block_id, sch._hdlab_ced_valid_swa_hashes)
            self.assertIn(hashes[last_blk_idx], sch._hdlab_ced_valid_ext_hashes)
            self.assertNotIn(hashes[20096 // 128 - 1], sch._hdlab_ced_valid_ext_hashes)

            # GPUHIT after EAGLE drop of 1 block -> full hit with svf=0!
            req_gpu = NS(
                request_id="GPUHIT",
                num_prompt_tokens=n_prompt,
                num_tokens=n_prompt,
                block_hashes=hashes,
                sampling_params=NS(prompt_logprobs=None),
                has_encoder_inputs=False,
                shared_prefix_boundary=0,
            )
            hit_blocks = _KVCacheBlocks([pages[: expected_hit // 128], []])
            _, out_local, out_ext, _, out_total = sch._hdlab_ced_validate_prefix_hit(
                req_gpu, hit_blocks, expected_hit, 0, False
            )
            self.assertEqual((out_local, out_ext, out_total), (expected_hit, 0, expected_hit))
            self.assertEqual(req_gpu._hdlab_swa_valid_from, 0)

            # Mid-prefix branch at 20,096 tokens -> must FAIL SWA validation and roll back.
            branch_len = 22000
            branch_hashes = hashes[: 20096 // 128] + [
                f"branch-{i}".encode() for i in range((branch_len - 20096 + 127) // 128)
            ]
            req_branch = NS(
                request_id="BRANCH",
                num_prompt_tokens=branch_len,
                num_tokens=branch_len,
                block_hashes=branch_hashes,
                sampling_params=NS(prompt_logprobs=None),
                has_encoder_inputs=False,
                shared_prefix_boundary=0,
            )
            for i in range(20096 // 128):
                sch._cached_by_hash[hashes[i]] = pages[i]
            _, br_local, br_ext, _, br_total = sch._hdlab_ced_validate_prefix_hit(
                req_branch, _KVCacheBlocks([pages[: 20096 // 128], []]), 20096, 0, False
            )
            expected_branch_split = ((branch_len - 1) // 128) * 128 - 2688
            self.assertEqual(br_local, expected_branch_split)
            self.assertEqual(br_ext, 0)
            self.assertEqual(br_total, expected_branch_split)
            self.assertEqual(req_branch._hdlab_swa_valid_from, expected_branch_split)

            # Evict GPU cache and test DOC_A RELOAD from OffloadingConnector (num_local=0).
            if n_prompt == 38787:
                sch._cached_by_hash.clear()
                sch._hdlab_ced_valid_swa_hashes.clear()
                req_reload = NS(
                    request_id="RELOAD",
                    num_prompt_tokens=n_prompt,
                    num_tokens=n_prompt,
                    block_hashes=hashes,
                    sampling_params=NS(prompt_logprobs=None),
                    has_encoder_inputs=False,
                    shared_prefix_boundary=0,
                )
                _, rl_local, rl_ext, rl_async, rl_total = sch._hdlab_ced_validate_prefix_hit(
                    req_reload, sch.kv_cache_manager.empty_kv_cache_blocks, 0, expected_hit, True
                )
                self.assertEqual((rl_local, rl_ext, rl_total), (0, expected_hit, expected_hit))
                self.assertTrue(rl_async)
                self.assertEqual(req_reload._hdlab_swa_valid_from, 0)
                self.assertEqual(req_reload._hdlab_ced_verified_ext_end, expected_hit)

                # Simulate async transfer finish (_update_waiting_for_remote_kv): cache_blocks + stamp.
                reloaded_pages = [_Blk(5000 + i, None) for i in range(n_blks)]
                sch._req_blocks["RELOAD"] = [reloaded_pages, [_Blk(9001)]]
                sch.kv_cache_manager.cache_blocks(req_reload, rl_total)
                ext_end = req_reload._hdlab_ced_verified_ext_end
                req_reload._hdlab_ced_verified_ext_end = 0
                sch._hdlab_ced_record_valid_swa(
                    req_reload, max(0, ext_end - sch._hdlab_ced_window), ext_end, 0, True
                )
                sch._hdlab_ced_record_valid_swa(req_reload, rl_total, n_prompt, 0, False)
                sch._hdlab_ced_record_valid_swa(req_reload, rl_total, n_prompt, 0, True)

                # 3rd identical request hits GPU cache directly!
                req_third = NS(
                    request_id="THIRD",
                    num_prompt_tokens=n_prompt,
                    num_tokens=n_prompt,
                    block_hashes=hashes,
                    sampling_params=NS(prompt_logprobs=None),
                    has_encoder_inputs=False,
                    shared_prefix_boundary=0,
                )
                _, t_local, t_ext, _, t_total = sch._hdlab_ced_validate_prefix_hit(
                    req_third,
                    _KVCacheBlocks([reloaded_pages[: expected_hit // 128], []]),
                    expected_hit,
                    0,
                    False,
                )
                self.assertEqual((t_local, t_ext, t_total), (expected_hit, 0, expected_hit))
                self.assertEqual(req_third._hdlab_swa_valid_from, 0)

                # Mid-prefix external branch (num_local=0, num_external=20096) must roll back!
                sch._cached_by_hash.clear()
                req_ext_br = NS(
                    request_id="EXT_BRANCH",
                    num_prompt_tokens=branch_len,
                    num_tokens=branch_len,
                    block_hashes=branch_hashes,
                    sampling_params=NS(prompt_logprobs=None),
                    has_encoder_inputs=False,
                    shared_prefix_boundary=0,
                )
                _, eb_local, eb_ext, _, eb_total = sch._hdlab_ced_validate_prefix_hit(
                    req_ext_br, sch.kv_cache_manager.empty_kv_cache_blocks, 0, 20096, True
                )
                self.assertLessEqual(eb_total, expected_branch_split)
                self.assertEqual(req_ext_br._hdlab_swa_valid_from, eb_total)

                # Pruned write_kv_only drops external stamp when prune_ext=True.
                self.assertIn(hashes[301], sch._hdlab_ced_valid_ext_hashes)
                sch._hdlab_ced_record_valid_swa(req_cold, 38528, 38784, 0, False, True)
                self.assertNotIn(hashes[301], sch._hdlab_ced_valid_ext_hashes)

    def test_idempotent_install_and_pm_patch_when_vllm_tree_available(self):
        if self.fixture_root is None:
            self.skipTest("Set HDLAB_VLLM_ROOT to run installer idempotency against a vLLM tree")

        with tempfile.TemporaryDirectory(prefix="ced_idem_") as td:
            tmp = Path(td)
            shutil.copytree(self.fixture_root, tmp, dirs_exist_ok=True, symlinks=True)
            _run_installer_on_tree(tmp)
            if _has_offload_targets(tmp):
                _run_offload_installer_on_tree(tmp)
            snap1 = (tmp / "v1/core/sched/scheduler.py").read_text(encoding="utf-8")
            compile(snap1, "scheduler.py", "exec")
            off1 = (
                (tmp / "v1/core/single_type_kv_cache_manager.py").read_text(encoding="utf-8"),
                (tmp / "distributed/kv_transfer/kv_connector/v1/offloading/config.py").read_text(encoding="utf-8"),
                (tmp / "distributed/kv_transfer/kv_connector/v1/offloading/scheduler.py").read_text(encoding="utf-8"),
            ) if _has_offload_targets(tmp) else None
            _run_installer_on_tree(tmp)
            if _has_offload_targets(tmp):
                _run_offload_installer_on_tree(tmp)
            snap2 = (tmp / "v1/core/sched/scheduler.py").read_text(encoding="utf-8")
            self.assertEqual(snap1, snap2, "2nd installer pass modified scheduler.py")
            if off1 is not None:
                off2 = (
                    (tmp / "v1/core/single_type_kv_cache_manager.py").read_text(encoding="utf-8"),
                    (tmp / "distributed/kv_transfer/kv_connector/v1/offloading/config.py").read_text(encoding="utf-8"),
                    (tmp / "distributed/kv_transfer/kv_connector/v1/offloading/scheduler.py").read_text(encoding="utf-8"),
                )
                self.assertEqual(off1, off2, "2nd offload installer pass modified files")
                for label, code in zip(("st", "cfg", "off_sch"), off1):
                    compile(code, label, "exec")

            if PM_PATCH.is_file() and "PM exclusive" not in snap1:
                help_out = subprocess.run(
                    ["patch", "--help"],
                    stdin=subprocess.DEVNULL,
                    capture_output=True,
                    text=True,
                    check=False,
                ).stdout
                dry_flag = "--dry-run" if "--dry-run" in help_out else "-C"
                res = subprocess.run(
                    ["patch", "-p2", "-t", dry_flag, "-N", "-d", str(tmp), "-i", str(PM_PATCH)],
                    stdin=subprocess.DEVNULL,
                    capture_output=True,
                    text=True,
                    check=False,
                )
                self.assertEqual(
                    res.returncode,
                    0,
                    f"pm-exclusive.patch dry-run failed on patched scheduler:\n{res.stdout}\n{res.stderr}",
                )

    def test_offload_sliding_window_lookup_enforces_alignment(self):
        fn, LR = _extract_patched_sliding_window_lookup()

        class _Mgr:
            def __init__(self, cached_keys, states=None):
                self.cached = set(cached_keys)
                self.states = states or {}

            def lookup(self, key, _ctx):
                if key in self.states:
                    return self.states[key]
                return LR.HIT if key in self.cached else LR.MISS

        # Chunks 1204..1211 cached (e.g. DOC_A stored [1204..1211] for EAGLE draft group):
        # With drop_eagle_chunk=True and align=128, must NOT return 1212 (38752 unaligned),
        # must land on 1209 -> caller pops 1 -> 1208 (38656).
        keys = [f"k{i}" for i in range(1212)]
        sched = NS(manager=_Mgr(keys[1204:1212]))
        self.assertEqual(
            fn(sched, keys, 5, None, start_chunk_idx=0, tokens_per_chunk=32, alignment_tokens=128, drop_eagle_chunk=True),
            1209,
        )
        # Non-eagle group at chunks 0..1211 retains 1208..1211 -> returns 1212 (38784),
        # and at 0..1207 returns 1208 (38656).
        self.assertEqual(
            fn(sched, keys[:1208], 4, None, start_chunk_idx=0, tokens_per_chunk=32, alignment_tokens=128, drop_eagle_chunk=False),
            1208,
        )
        # Fallthrough alignment at start of prompt (keys=[0..4] for non-eagle, keys=[0..3] for eagle).
        sched2 = NS(manager=_Mgr(keys[:5]))
        self.assertEqual(
            fn(sched2, keys[:5], 6, None, start_chunk_idx=0, tokens_per_chunk=32, alignment_tokens=128, drop_eagle_chunk=False),
            4,
        )
        sched3 = NS(manager=_Mgr(keys[:4]))
        self.assertEqual(
            fn(sched3, keys[:4], 5, None, start_chunk_idx=0, tokens_per_chunk=32, alignment_tokens=128, drop_eagle_chunk=True),
            0,
        )
        # Deferred lookup propagates None.
        sched_def = NS(manager=_Mgr([], {"k4": LR.HIT_PENDING, "k3": LR.HIT, "k2": LR.HIT, "k1": LR.HIT, "k0": LR.HIT}))
        self.assertIsNone(
            fn(sched_def, keys[:5], 5, None, start_chunk_idx=0, tokens_per_chunk=32, alignment_tokens=128, drop_eagle_chunk=True)
        )

    def test_hybrid_swa_eagle_cliff_and_offload_parity_when_vllm_available(self):
        if self.patched_tmp is None or not _has_offload_targets(self.patched_tmp):
            self.skipTest("Full vLLM tree required for HybridKVCacheCoordinator + Offloading simulation")
        # Import only the needed pure-python modules from patched_tmp or run isolated python check.
        script = textwrap.dedent("""
            import dataclasses
            from types import SimpleNamespace as NS
            import vllm.v1.kv_cache_interface as kvi
            from vllm.v1.core.kv_cache_coordinator import get_kv_cache_coordinator
            from vllm.v1.core.kv_cache_utils import get_request_block_hasher, init_none_hash
            from vllm.utils.hashing import get_hash_fn_by_name
            from vllm.v1.request import Request
            from vllm.sampling_params import SamplingParams
            from vllm.distributed.kv_transfer.kv_connector.v1.offloading.scheduler import (
                OffloadingConnectorScheduler, SchedulerOffloadConfig, GroupOffloadConfig,
                RequestOffloadState, RequestGroupState, LookupResult,
            )
            from vllm.v1.core.single_type_kv_cache_manager import SlidingWindowManager
            from vllm.v1.core.kv_cache_metrics import KVCacheMetricsCollector
            import torch

            g0 = kvi.KVCacheGroupSpec(["l0"], kvi.MLAAttentionSpec(block_size=128, num_kv_heads=1, head_size=512, dtype=torch.uint8, tokens_per_state=2))
            g1 = kvi.KVCacheGroupSpec(["l1"], kvi.SlidingWindowMLASpec(block_size=32, num_kv_heads=1, head_size=512, dtype=torch.uint8, sliding_window=128))
            g2 = kvi.KVCacheGroupSpec(["l2"], kvi.SlidingWindowMLASpec(block_size=32, num_kv_heads=1, head_size=512, dtype=torch.uint8, sliding_window=128), is_eagle_group=True)
            g3 = kvi.KVCacheGroupSpec(["l3"], kvi.CircularBufferSpec(block_size=8, num_kv_heads=1, head_size=512, head_size_v=0, dtype=torch.bfloat16))

            cfg = kvi.KVCacheConfig(num_blocks=6000, kv_cache_tensors=[], kv_cache_groups=[g0, g1, g2, g3], prefix_cache_retention_interval=0)
            coord = get_kv_cache_coordinator(
                kv_cache_config=cfg, max_model_len=131072, max_in_flight_tokens=3072,
                use_eagle=True, enable_caching=True, enable_kv_cache_events=False,
                dcp_world_size=1, pcp_world_size=1, scheduler_block_size=128, hash_block_size=32,
                num_prefill_lookahead=1,
            )
            hfn = get_hash_fn_by_name("sha256")
            init_none_hash(hfn)
            hasher = get_request_block_hasher(32, hfn)

            expected = {
                255: 128, 256: 128, 257: 128, 286: 128, 287: 128, 288: 128,
                289: 256, 290: 256, 387: 256, 512: 384, 513: 384,
                543: 384, 544: 384, 545: 512, 38787: 38656,
            }
            for pt, exp in expected.items():
                toks = list(range(100000 + pt * 100000, 100000 + pt * 100000 + pt))
                r1 = Request(request_id=f"r1_{pt}", prompt_token_ids=toks, sampling_params=SamplingParams(max_tokens=1), pooling_params=None, block_hasher=hasher)
                coord.allocate_new_blocks(r1.request_id, pt + 1, pt)
                coord.cache_blocks(r1, pt)
                r2 = Request(request_id=f"r2_{pt}", prompt_token_ids=toks, sampling_params=SamplingParams(max_tokens=1), pooling_params=None, block_hasher=hasher)
                _, hit_len, _ = coord.find_longest_cache_hit(r2.block_hashes, pt - 1)
                assert hit_len == exp, f"pt={pt}: got {hit_len}, expected {exp}"

            # Multi-turn continuation pt=288 -> pt=320 must still hit 256
            toks_288 = list(range(99000000, 99000000 + 288))
            toks_320 = toks_288 + list(range(99900000, 99900000 + 32))
            r_cont = Request(request_id="r_cont", prompt_token_ids=toks_320, sampling_params=SamplingParams(max_tokens=1), pooling_params=None, block_hasher=hasher)
            # seed r1_288 prefix
            r_288 = Request(request_id="r_288", prompt_token_ids=toks_288, sampling_params=SamplingParams(max_tokens=1), pooling_params=None, block_hasher=hasher)
            coord.allocate_new_blocks(r_288.request_id, 289, 288)
            coord.cache_blocks(r_288, 288)
            _, cont_hit, _ = coord.find_longest_cache_hit(r_cont.block_hashes, 319)
            assert cont_hit == 256, f"continuation hit={cont_hit}"

            # OffloadingConnectorScheduler store/lookup parity on DOC_A (pt=38787) and cliff pts
            for pt, exp in ((287, 128), (288, 256), (289, 256), (37027, 36992), (38752, 38656), (38787, 38656)):
                req = Request(request_id=f"off_{pt}", prompt_token_ids=list(range(pt)), sampling_params=SamplingParams(max_tokens=1), pooling_params=None, block_hasher=hasher)
                req.num_computed_tokens = 0
                gcfg = (
                    GroupOffloadConfig(
                        group_idx=0, tokens_per_block=128, tokens_per_chunk=128, hashes_per_chunk=4,
                        kv_event_group_spec=NS(), sliding_window_size_in_chunks=None,
                        kv_cache_spec=g0.kv_cache_spec, manager_cls=coord.single_type_managers[0].__class__,
                        is_eagle_group=False, skip_offload=False,
                    ),
                    GroupOffloadConfig(
                        group_idx=1, tokens_per_block=32, tokens_per_chunk=32, hashes_per_chunk=1,
                        kv_event_group_spec=NS(), sliding_window_size_in_chunks=4,
                        kv_cache_spec=g1.kv_cache_spec, manager_cls=SlidingWindowManager,
                        is_eagle_group=False, skip_offload=False,
                    ),
                    GroupOffloadConfig(
                        group_idx=2, tokens_per_block=32, tokens_per_chunk=32, hashes_per_chunk=1,
                        kv_event_group_spec=NS(), sliding_window_size_in_chunks=4,
                        kv_cache_spec=g2.kv_cache_spec, manager_cls=SlidingWindowManager,
                        is_eagle_group=True, skip_offload=False,
                    ),
                    GroupOffloadConfig(
                        group_idx=3, tokens_per_block=8, tokens_per_chunk=8, hashes_per_chunk=0,
                        kv_event_group_spec=NS(), sliding_window_size_in_chunks=0,
                        kv_cache_spec=g3.kv_cache_spec, manager_cls=coord.single_type_managers[3].__class__,
                        is_eagle_group=False, skip_offload=True,
                    ),
                )
                scfg = SchedulerOffloadConfig(
                    num_workers=4, kv_group_configs=gcfg, blocks_per_chunk=1, tokens_per_hash=32,
                    offload_prompt_only=False, supports_partial_tail=False, alignment_tokens=128,
                    retention_interval=0, dcp_world_size=1,
                )
                # Compute stored keys using exact _build_store_jobs mask logic for g1 and g2
                boundaries = (pt - 1,)
                eagle_replay_margin = 32
                stored = set()
                hashes_128 = [req.block_hashes[i * 4 + 3] for i in range(pt // 128)]
                for i, h in enumerate(hashes_128):
                    stored.add((0, i, h))
                for gid, is_eagle in ((1, False), (2, True)):
                    n_chunks = pt // 32
                    gb = boundaries if is_eagle else tuple(b2 for b in boundaries for b2 in ((b, b - eagle_replay_margin) if b >= eagle_replay_margin else (b,)))
                    mask = SlidingWindowManager.reachable_block_mask(0, n_chunks, 128, g1.kv_cache_spec, use_eagle=is_eagle, retention_interval=0, reachable_boundaries=gb)
                    for i in range(n_chunks):
                        if mask is None or mask[i]:
                            stored.add((gid, i, req.block_hashes[i]))

                class _BeMgr:
                    def lookup(self, key, _ctx):
                        return LookupResult.HIT if key in stored else LookupResult.MISS
                fake_sched = OffloadingConnectorScheduler.__new__(OffloadingConnectorScheduler)
                fake_sched.config = scfg
                fake_sched.manager = _BeMgr()
                fake_sched._lookup_groups = (0, 1, 2)
                fake_sched._sliding_window_groups = (1, 2)
                fake_sched._mamba_align_size = None
                fake_sched._chunks_being_loaded = set()
                fake_sched._events_tracker = NS(record_lookup=lambda *a: None)

                st_g0 = RequestGroupState(offload_keys=[(0, i, hashes_128[i]) for i in range(len(hashes_128))], block_ids=[], next_stored_chunk_idx=0)
                st_g1 = RequestGroupState(offload_keys=[(1, i, req.block_hashes[i]) for i in range(pt // 32)], block_ids=[], next_stored_chunk_idx=0)
                st_g2 = RequestGroupState(offload_keys=[(2, i, req.block_hashes[i]) for i in range(pt // 32)], block_ids=[], next_stored_chunk_idx=0)
                st_g3 = RequestGroupState(offload_keys=[], block_ids=[], next_stored_chunk_idx=0)
                rstat = NS(req=req, num_locally_computed_tokens=0, req_context=None, group_states=[st_g0, st_g1, st_g2, st_g3])
                hits = fake_sched._lookup_complete_chunks(rstat)
                assert hits == exp, f"offload pt={pt}: got {hits}, expected {exp}"
        """)
        env = dict(os.environ)
        prev_pp = env.get("PYTHONPATH", "")
        env["PYTHONPATH"] = str(self.patched_parent) + (":" + prev_pp if prev_pp else "")
        env["CUDA_VISIBLE_DEVICES"] = ""
        res = subprocess.run(
            ["python3", "-B", "-c", script],
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(res.returncode, 0, f"Hybrid/Offload simulation failed:\n{res.stdout}\n{res.stderr}")


if __name__ == "__main__":
    unittest.main()
