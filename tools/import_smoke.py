#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Post-patch import smoke check for an HDLAB vLLM image.

`py_compile` only proves that a patched file parses. This check imports the
patched modules, so a base image that lacks a name a patch relies on (for
example `vllm.config.CompilationMode` / `CUDAGraphMode`) fails the build
instead of the first decode step.

It runs at the end of `docker build`, where no GPU is visible, so it only
imports modules and never initializes CUDA. `vllm.platforms.rocm` (imported by
the DeepSeek-V4.1 ROCm/Ampere attention classes) reads the GPU architecture at
import time and falls back to `torch.cuda.get_device_properties()`, which needs
a driver; without a GPU that one probe is answered with an empty architecture
(no AMD feature flags), which is what those modules see on NVIDIA hardware too.

Module groups follow the build capabilities in /opt/hdlab-capabilities.env;
without that file (or with `--all`) every group is checked.

Usage: python3 tools/import_smoke.py [--all] [--capabilities PATH]
"""

import argparse
import importlib
import os
import sys
import time
import traceback
import types
from pathlib import Path

CAPABILITIES = Path("/opt/hdlab-capabilities.env")

# Baseline serving imports shared by the image variants.
CORE = (
    "vllm",
    "vllm.config",
    "vllm.v1.core.sched.scheduler",
    "vllm.v1.core.sched.async_scheduler",
    "vllm.entrypoints.openai.chat_completion.serving",
    "vllm.entrypoints.anthropic.protocol",
    "vllm.entrypoints.anthropic.serving",
    "vllm.entrypoints.anthropic.api_router",
)

# Capability -> modules patched by that build module (see the Dockerfile).
ATTENTION = (
    "vllm.models.deepseek_v4_1.attention",
    "vllm.models.deepseek_v4_1.amd.rocm",
    "vllm.models.deepseek_v4_1.ampere.ampere_sparse",
    "vllm.v1.attention.ops.rocm_aiter_mla_sparse",
)

GROUPS = {
    "HDLAB_CAP_SM80_PATCHES": ATTENTION,
    "HDLAB_CAP_PCIE_AR": (
        "vllm.distributed.device_communicators.cuda_communicator",
        "vllm.model_executor.layers.fused_moe.runner.moe_runner",
    ),
    "HDLAB_CAP_ENGRAM": ("vllm.models.deepseek_v4_1.common.engram",),
    "HDLAB_CAP_ADAPTIVE_VERIFY": (
        *ATTENTION,
        "vllm.v1.attention.backends.mla.indexer",
        "vllm.v1.attention.backends.mla.rocm_aiter_mla_sparse",
    ),
    "HDLAB_CAP_KV_OFFLOAD": (
        "vllm.distributed.kv_transfer.kv_connector.v1.offloading.config",
        "vllm.distributed.kv_transfer.kv_connector.v1.offloading.scheduler",
        "vllm.distributed.kv_transfer.kv_connector.v1.offloading_connector",
    ),
    "HDLAB_CAP_SM80_KERNELS": (
        *ATTENTION,
        "vllm.model_executor.kernels.linear.mxfp8.marlin",
        "vllm.v1.attention.ops.mqa_logits_triton",
        "vllm.models.deepseek_v4_1.ampere.dsv41_wo_a",
        "vllm.models.deepseek_v4_1.common.ops.cache_utils",
        "vllm.model_executor.layers.sparse_attn_indexer",
        "vllm.model_executor.kernels.mhc.dsv41_mhc_fused",
        "vllm.models.deepseek_v4_1.nvidia.model",
        "vllm.model_executor.layers.fused_moe.experts.marlin_moe",
        "vllm.v1.worker.gpu.model_runner",
        "vllm.v1.worker.gpu.sample.hdlab_tp_greedy",
        "vllm.v1.worker.gpu.spec_decode.dspark.speculator",
        "vllm.distributed.eplb.policy.default",
    ),
}

# (module, attribute) pairs the installed patches depend on at runtime.
ATTRIBUTES = (
    ("vllm.config", "CompilationMode"),
    ("vllm.config", "CUDAGraphMode"),
    ("vllm.models.deepseek_v4_1.amd.rocm", "DeepseekV41ROCMAiterMLAAttention"),
    ("vllm.models.deepseek_v4_1.ampere.ampere_sparse", "DeepseekV41AmpereMLAAttention"),
)


def read_capabilities(path: Path) -> dict[str, str] | None:
    if not path.is_file():
        return None
    caps = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        key, sep, value = line.strip().partition("=")
        if sep and key:
            caps[key] = value.strip()
    return caps


def modules_to_check(caps: dict[str, str] | None) -> list[str]:
    modules = list(CORE)
    for cap, group in GROUPS.items():
        if caps is None or caps.get(cap, "0") != "0":
            modules.extend(m for m in group if m not in modules)
    return modules


def prime_rocm_platform_probe() -> None:
    """Import vllm.platforms.rocm with its GPU-arch fallback answered, if no GPU."""
    try:
        import torch
    except ImportError:
        return
    if torch.cuda.is_available():
        return
    real = torch.cuda.get_device_properties
    torch.cuda.get_device_properties = lambda *_a, **_k: types.SimpleNamespace(gcnArchName="")
    try:
        importlib.import_module("vllm.platforms.rocm")
    except Exception:  # noqa: BLE001 - the dependent module import reports it
        pass
    finally:
        torch.cuda.get_device_properties = real


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--all", action="store_true", help="check every module group")
    parser.add_argument("--capabilities", type=Path, default=CAPABILITIES)
    args = parser.parse_args()

    # Never let a smoke check grab a device, even when one happens to be visible.
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    caps = None if args.all else read_capabilities(args.capabilities)
    failures = []
    started = time.monotonic()
    modules = modules_to_check(caps)
    if "vllm.models.deepseek_v4_1.amd.rocm" in modules:
        prime_rocm_platform_probe()
    for name in modules:
        try:
            importlib.import_module(name)
        except Exception:  # noqa: BLE001 - report every broken module, then fail
            failures.append(name)
            print(f"[import-smoke] FAIL import {name}", file=sys.stderr)
            traceback.print_exc()
        else:
            print(f"[import-smoke] ok   {name}")
    for module, attr in ATTRIBUTES:
        if module not in modules or module in failures:
            continue
        if module == "vllm.config" and caps is not None and caps.get("HDLAB_CAP_SM80_KERNELS", "0") == "0":
            continue  # the decode fusion gate is installed by the SM80 kernels option
        if not hasattr(sys.modules.get(module), attr):
            failures.append(f"{module}.{attr}")
            print(f"[import-smoke] FAIL missing {module}.{attr}", file=sys.stderr)
    elapsed = time.monotonic() - started
    if failures:
        print(f"[import-smoke] {len(failures)} failure(s) in {elapsed:.1f}s", file=sys.stderr)
        return 1
    print(f"[import-smoke] all imports ok in {elapsed:.1f}s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
