# SPDX-License-Identifier: Apache-2.0
"""Strip all gnmac-port hooks and helper files from the base vLLM installation,
leaving a 100% clean upstream Apache-2.0 vLLM SM80 installation.

Idempotent. A hook file that is absent is skipped (it cannot hold a hook). The
gnmac modules are deleted only after no import of them is left in the vllm or
hybrid package (or in a top-level module or .pth file): deleting a module that
is still imported would turn a clean-looking build into an ImportError at serve
time, so an unknown hook stops the build instead."""
from pathlib import Path
import ast
import tokenize
import shutil

P = Path("/usr/local/lib/python3.12/dist-packages")


def revert_exact(rel: str, patched: str, orig: str) -> None:
    path = P / rel
    if not path.is_file():
        print(f"Not present, nothing to revert: {rel}")
        return
    txt = path.read_text()
    if patched in txt:
        if txt.count(patched) != 1:
            raise SystemExit(f"Expected 1 occurrence in {rel}")
        path.write_text(txt.replace(patched, orig, 1))
        print(f"Reverted gnmac hook in {rel}")
    else:
        print(f"Already clean: {rel}")


# 1. gpu_model_runner.py
revert_exact(
    "vllm/v1/worker/gpu_model_runner.py",
    "        from gnmac_observe import snapshot as _gnmac_snapshot\n"
    "        _gnmac_snapshot(self, cuda_graph_size)\n"
    "        return cuda_graph_size\n",
    "        return cuda_graph_size\n",
)

# 2. default_loader.py
revert_exact(
    "vllm/model_executor/model_loader/default_loader.py",
    "    def load_weights(self, model: nn.Module, model_config: ModelConfig) -> None:\n"
    "        from gnmac_baked import load_weights as _gnmac_load\n"
    "        return _gnmac_load(self, model, model_config, self._gnmac_uncached_load_weights)\n"
    "\n"
    "    def _gnmac_uncached_load_weights(self, model: nn.Module, model_config: ModelConfig) -> None:\n",
    "    def load_weights(self, model: nn.Module, model_config: ModelConfig) -> None:\n",
)

# 3. model_loader/utils.py
revert_exact(
    "vllm/model_executor/model_loader/utils.py",
    "                from gnmac_postprocess_s7 import process_or_skip\n"
    "                process_or_skip(quant_method, module)",
    "                quant_method.process_weights_after_loading(module)",
)

# 4. Refuse to remove gnmac modules that are still imported somewhere.
def _imports_gnmac(source: str, filename: str) -> bool:
    for node in ast.walk(ast.parse(source, filename)):
        if isinstance(node, ast.Import):
            if any(alias.name.startswith("gnmac") for alias in node.names):
                return True
        elif isinstance(node, ast.ImportFrom) and (node.module or "").startswith("gnmac"):
            return True
        elif isinstance(node, ast.Call) and node.args:
            func = node.func
            name = getattr(func, "id", None) or getattr(func, "attr", None)
            arg = node.args[0]
            if (name in ("import_module", "__import__") and isinstance(arg, ast.Constant)
                    and isinstance(arg.value, str) and arg.value.startswith("gnmac")):
                return True
    return False


def _remaining_gnmac_imports() -> list[str]:
    candidates = []
    for pkg in ("vllm", "hybrid"):  # vLLM and the DSV4.1 overlay package
        if (P / pkg).is_dir():
            candidates.extend((P / pkg).rglob("*.py"))
    candidates.extend(f for f in P.glob("*.py") if not f.name.startswith("gnmac"))
    candidates.extend(P.glob("*.pth"))
    hits = []
    for f in candidates:
        with tokenize.open(f) as stream:
            txt = stream.read()
        if f.suffix == ".pth":
            txt = "\n".join(line for line in txt.splitlines()
                            if line.startswith(("import ", "import\t")))
        if "gnmac" in txt and _imports_gnmac(txt, str(f)):
            hits.append(str(f))
    return sorted(hits)


_left = _remaining_gnmac_imports()
if _left:
    raise SystemExit(
        "patch_clean_base: gnmac imports remain after the known reverts; refusing to "
        "delete the gnmac modules (the image would fail at runtime). Unreverted:\n  "
        + "\n  ".join(_left)
    )

# 5. Remove gnmac modules (and their stale bytecode) and /opt/gnmac-port
for f in P.glob("gnmac*.py"):
    f.unlink()
    print(f"Removed {f}")
for f in (P / "__pycache__").glob("gnmac*.pyc"):
    f.unlink()
    print(f"Removed {f}")

opt_gnmac = Path("/opt/gnmac-port")
if opt_gnmac.exists():
    shutil.rmtree(opt_gnmac)
    print(f"Removed {opt_gnmac}")

print("Base vLLM cleanup complete!")

# 6. Remove AGPL-3.0 vllm-exl3 and unused EXL3 packages/artifacts
for pattern in ("vllm_exl3*", "exllamav3*", "glm53_exl3_plugin*"):
    for item in P.glob(pattern):
        if item.is_dir():
            shutil.rmtree(item)
        else:
            item.unlink()
        print(f"Removed unused EXL3 artifact: {item}")

for opt_dir in ("/opt/dsv41-tc-moe", "/opt/dsv41-tc-moe-src", "/opt/ds41-patches/vllm-exl3"):
    dp = Path(opt_dir)
    if dp.exists():
        shutil.rmtree(dp)
        print(f"Removed unused directory: {dp}")
