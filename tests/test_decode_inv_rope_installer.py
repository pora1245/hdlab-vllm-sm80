# SPDX-License-Identifier: Apache-2.0
"""Upgrade and idempotency tests for patches/patch_mla_decode_inv_rope.py.

The installer only edits text, so these tests run on CPU without importing vLLM.
They copy the four files it reads from an installed vLLM tree that already has
the decode inverse RoPE wiring (an `hdlab:v8` image, or `HDLAB_VLLM_ROOT`
pointing at an extracted copy) and rebuild the older layouts from them.

    HDLAB_VLLM_ROOT=/path/to/vllm python3 -m unittest tests/test_decode_inv_rope_installer.py
"""

import importlib.util
import os
import shutil
import tempfile
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
FILES = (
    "v1/attention/ops/rocm_aiter_mla_sparse.py",
    "models/deepseek_v4_1/attention.py",
    "models/deepseek_v4_1/amd/rocm.py",
    "models/deepseek_v4_1/ampere/ampere_sparse.py",
)
ROCM = "models/deepseek_v4_1/amd/rocm.py"
ATTENTION = "models/deepseek_v4_1/attention.py"
OPS = "v1/attention/ops/rocm_aiter_mla_sparse.py"

# Gate layouts shipped by earlier images; the installer upgrades both in place.
DIRECT_TERMS = """                    and self._hdlab_uncompiled
                    and forward_context.cudagraph_runtime_mode in (CUDAGraphMode.NONE, CUDAGraphMode.FULL)"""
GETATTR_TERMS = """                    and getattr(self, "_hdlab_uncompiled", False)
                    and getattr(forward_context, "cudagraph_runtime_mode", None) in (CUDAGraphMode.NONE, CUDAGraphMode.FULL)"""
ONE_LINE_GATE = 'if num_prefills == 0 and os.environ.get("HDLAB_MLA_DECODE_FUSE_INV_ROPE", "0") == "1"'


def _load_installer():
    spec = importlib.util.spec_from_file_location(
        "patch_mla_decode_inv_rope", REPO / "patches/patch_mla_decode_inv_rope.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _installed_vllm_root():
    env = os.environ.get("HDLAB_VLLM_ROOT")
    if env:
        return Path(env)
    spec = importlib.util.find_spec("vllm")
    if spec is None or not spec.submodule_search_locations:
        return None
    return Path(next(iter(spec.submodule_search_locations)))


class DecodeInvRopeInstallerTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.installer = _load_installer()
        root = _installed_vllm_root()
        if root is None or not all((root / name).is_file() for name in FILES):
            raise unittest.SkipTest("no vLLM tree with DeepSeek-V4.1 attention files")
        rocm = (root / ROCM).read_text(encoding="utf-8")
        if cls.installer._GATE_HEAD not in rocm or GETATTR_TERMS not in rocm:
            raise unittest.SkipTest("vLLM tree does not carry the installed decode gate")
        cls.installed = {name: (root / name).read_bytes() for name in FILES}

    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.tmp)
        for name, data in self.installed.items():
            path = self.tmp / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(data)

    def edit(self, name, old, new):
        path = self.tmp / name
        text = path.read_text(encoding="utf-8")
        self.assertEqual(text.count(old), 1, f"fixture anchor in {name}")
        path.write_text(text.replace(old, new), encoding="utf-8")

    def snapshot(self):
        return {name: (self.tmp / name).read_bytes() for name in FILES}

    def install(self):
        self.installer.install(self.tmp)

    def test_rerun_on_installed_tree_is_byte_identical(self):
        self.install()
        self.install()
        self.assertEqual(self.snapshot(), self.installed)

    def test_upgrades_direct_attribute_gate(self):
        self.edit(ROCM, GETATTR_TERMS, DIRECT_TERMS)
        self.install()
        self.assertEqual(self.snapshot(), self.installed)
        self.install()
        self.assertEqual(self.snapshot(), self.installed)

    def test_upgrades_one_line_gate(self):
        rocm = (self.tmp / ROCM).read_text(encoding="utf-8")
        start = rocm.index("if (\n                    num_prefills == 0\n")
        end = rocm.index("                )\n                else None", start) + len("                )")
        self.edit(ROCM, rocm[start:end], ONE_LINE_GATE)
        self.install()
        self.assertEqual(self.snapshot(), self.installed)

    def test_partial_install_fails_before_any_write(self):
        # Projection cleanup missing while the caller is installed: refuse.
        self.edit(
            ATTENTION,
            "        try:\n            return self._o_proj(o, positions)\n"
            "        finally:\n            self._hdlab_skip_inv_rope = False",
            "        return self._o_proj(o, positions)",
        )
        self.edit(ROCM, GETATTR_TERMS, DIRECT_TERMS)
        before = self.snapshot()
        with self.assertRaisesRegex(RuntimeError, "anchor"):
            self.install()
        self.assertEqual(self.snapshot(), before)

    def test_wiring_without_cuda_decode_prerequisite_fails(self):
        text = (self.tmp / OPS).read_text(encoding="utf-8")
        (self.tmp / OPS).write_text(text.replace("HDLAB_MLA_DECODE_CUDA", "HDLAB_DECODE"), encoding="utf-8")
        before = self.snapshot()
        with self.assertRaisesRegex(RuntimeError, "prerequisite"):
            self.install()
        self.assertEqual(self.snapshot(), before)

    def test_tree_without_decode_kernel_is_left_alone(self):
        for name in FILES:
            path = self.tmp / name
            text = path.read_text(encoding="utf-8")
            text = text.replace("HDLAB_MLA_DECODE_CUDA", "X").replace("HDLAB_MLA_DECODE_INV_ROPE", "Y")
            path.write_text(text, encoding="utf-8")
        before = self.snapshot()
        self.install()
        self.assertEqual(self.snapshot(), before)
        with self.assertRaisesRegex(RuntimeError, "HDLAB_MLA_DECODE_CUDA prerequisite"):
            self.installer.install(self.tmp, require_cuda=True)
        self.assertEqual(self.snapshot(), before)

    def test_gate_check_rejects_direct_reads(self):
        rocm = (self.tmp / ROCM).read_text(encoding="utf-8")
        self.installer._check_gate(rocm)
        with self.assertRaisesRegex(RuntimeError, "unsafe decode fusion gate"):
            self.installer._check_gate(rocm.replace(GETATTR_TERMS, DIRECT_TERMS))
        with self.assertRaisesRegex(RuntimeError, "unsafe decode fusion gate"):
            self.installer._check_gate(
                rocm.replace('and os.environ.get("HDLAB_MLA_DECODE_FUSE_INV_ROPE", "0") == "1"\n', "")
            )
        for term in ("num_prefills == 0", "num_decode_tokens == output.shape[0]"):
            with self.subTest(term=term), self.assertRaisesRegex(RuntimeError, "unsafe decode fusion gate"):
                self.installer._check_gate(rocm.replace(term, f"({term} or True)"))
        with self.assertRaisesRegex(RuntimeError, "expected one"):
            self.installer._check_gate(rocm + "\n" + self.installer._GATE_HEAD)


if __name__ == "__main__":
    unittest.main(verbosity=2)
