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
from pathlib import Path
from types import SimpleNamespace as NS

REPO = Path(__file__).resolve().parents[1]
PATCH_SCRIPT = REPO / "patches/patch_prefill_layer20.py"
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


class CedPrefixCacheTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.fixture_root = _resolve_vllm_root()
        if cls.fixture_root is not None:
            cls.patched_tmp = Path(tempfile.mkdtemp(prefix="ced_test_tree_"))
            shutil.copytree(cls.fixture_root, cls.patched_tmp, dirs_exist_ok=True)
            _run_installer_on_tree(cls.patched_tmp)
            cls.patched_sch_path = cls.patched_tmp / "v1/core/sched/scheduler.py"
            cls.sch_cls = _extract_ced_cls_from_scheduler(cls.patched_sch_path)
        else:
            cls.patched_tmp = None
            cls.patched_sch_path = None
            cls.sch_cls = _extract_ced_cls_from_patch_script()

    @classmethod
    def tearDownClass(cls):
        if getattr(cls, "patched_tmp", None) is not None:
            shutil.rmtree(cls.patched_tmp, ignore_errors=True)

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
            shutil.copytree(self.fixture_root, tmp, dirs_exist_ok=True)
            _run_installer_on_tree(tmp)
            snap1 = (tmp / "v1/core/sched/scheduler.py").read_text(encoding="utf-8")
            compile(snap1, "scheduler.py", "exec")
            _run_installer_on_tree(tmp)
            snap2 = (tmp / "v1/core/sched/scheduler.py").read_text(encoding="utf-8")
            self.assertEqual(snap1, snap2, "2nd installer pass modified scheduler.py")

            if PM_PATCH.is_file() and "PM exclusive" not in snap1:
                res = subprocess.run(
                    ["patch", "-p2", "-t", "-C", "-N", "-d", str(tmp), "-i", str(PM_PATCH)],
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


if __name__ == "__main__":
    unittest.main()
