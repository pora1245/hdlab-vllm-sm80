"""Strip all gnmac-port hooks and helper files from the base vLLM installation,
leaving a 100% clean upstream Apache-2.0 vLLM SM80 installation."""
from pathlib import Path
import shutil

P = Path("/usr/local/lib/python3.12/dist-packages")


def revert_exact(rel: str, patched: str, orig: str) -> None:
    path = P / rel
    txt = path.read_text()
    if patched in txt:
        assert txt.count(patched) == 1, f"Expected 1 occurrence in {rel}"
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

# 4. Remove gnmac modules and /opt/gnmac-port
for f in P.glob("gnmac*.py"):
    f.unlink()
    print(f"Removed {f}")

opt_gnmac = Path("/opt/gnmac-port")
if opt_gnmac.exists():
    shutil.rmtree(opt_gnmac)
    print(f"Removed {opt_gnmac}")

print("Base vLLM cleanup complete!")

# 5. Remove AGPL-3.0 vllm-exl3 and unused EXL3 packages/artifacts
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
