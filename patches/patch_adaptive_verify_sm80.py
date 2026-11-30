#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Idempotently enable DSpark adaptive verification on SM80 CUDA:
1. indexer.py: allow _supports_flattened_device_query_lens() on SM80 CUDA
   (the Triton flattened indexer path already builds per-token seq_lens and
   block_table from device decode_lens).
2. rocm_aiter_mla_sparse.py: compute req_id_per_token on GPU from device
   query_start_loc via torch.searchsorted (zero D2H sync, safe for both
   CUDA Graph padding and device-trimmed adaptive verification batches).
3. ampere_sparse.py: declare AttentionCGSupport.ALWAYS on the SM80 MLA and
   SWA metadata builders (matching Hopper/Blackwell builders in flashmla.py
   and flashinfer_sparse.py), since both kernels and ragged graph buffers are
   fully varlen-safe.
4. HDLAB_ADAPTIVE_FASTPATH (runtime default on; HDLAB_ADAPTIVE_FASTPATH=0
   restores the previous runtime path without rebuilding the image):
   a. adaptive_verification.py + model_runner.py: when the chosen draft budget
      admits every scheduled draft, none of them, or the drafts of a single
      verification request, the CPU already knows each admitted count. The
      runner uploads exact cumulative logits once and reallocate_drafts reuses
      them, skipping its two extra uploads, the device offset arithmetic and
      the survival ranker. Partial budgets over several verification requests
      keep the device ranker.
   b. indexer.py: such steps (and steps without drafts) certify exact CPU
      query lengths for the target attention metadata build. A live prefix of
      equal-length decode requests then uses the uniform preparation kernel,
      with the variable branch's tail writes for any CUDA Graph token padding.

Edits are planned in memory and every anchor is checked before any file is
written. A second run is a byte-identical no-op.

Usage: python3 patch_adaptive_verify_sm80.py [--root VLLM_PACKAGE_DIR]
"""
import argparse
from pathlib import Path

DEFAULT_VLLM = Path("/usr/local/lib/python3.12/dist-packages/vllm")
SM80_MARKER = "HDLAB_SM80_ADAPTIVE_VERIFY"

INDEXER = "v1/attention/backends/mla/indexer.py"
MLA_SPARSE = "v1/attention/backends/mla/rocm_aiter_mla_sparse.py"
AMPERE = "models/deepseek_v4_1/ampere/ampere_sparse.py"
MANAGER = "v1/worker/gpu/spec_decode/adaptive_verification.py"
RUNNER = "v1/worker/gpu/model_runner.py"


def _replace_once(src: str, old: str, new: str, what: str) -> str:
    # Explicit errors (not asserts) so `python -O` cannot skip the checks.
    count = src.count(old)
    if count != 1:
        raise SystemExit(
            f"{what} anchor found {count} times (expected 1); no files were changed"
        )
    return src.replace(old, new, 1)


# ---------------------------------------------------------------------------
# 1. indexer.py: SM80 flattened device query lengths
# ---------------------------------------------------------------------------
INDEXER_SM80_OLD = """def _supports_flattened_device_query_lens() -> bool:
    return (
        current_platform.is_cuda()
        and current_platform.is_device_capability_family(90)
        and is_deep_gemm_supported()
    )"""
INDEXER_SM80_NEW = """def _supports_flattened_device_query_lens() -> bool:
    # HDLAB_SM80_ADAPTIVE_VERIFY: SM80 uses Triton flattened indexer decode
    # (use_flattening=True) which builds device seq_lens/block_table directly
    # from device decode_lens.
    if current_platform.is_cuda() and current_platform.is_device_capability_family(80):
        return True
    return (
        current_platform.is_cuda()
        and current_platform.is_device_capability_family(90)
        and is_deep_gemm_supported()
    )"""

# ---------------------------------------------------------------------------
# 2. rocm_aiter_mla_sparse.py: device req_id_per_token
# ---------------------------------------------------------------------------
MLA_SPARSE_OLD = """        starts = np.asarray(common_attn_metadata.query_start_loc_cpu, dtype=np.int32)
        seg_lengths = np.diff(starts)
        req_id_per_token = np.repeat(
            np.arange(seg_lengths.shape[0], dtype=np.int32), seg_lengths
        )
        # Only re-zero the shrink-tail. paged_kv_indptr is fully rewritten
        # by the cumsum below. paged_kv_indices entries past new_indices_extent
        # are never read (the attention kernel only touches the ranges
        # defined by paged_kv_indptr).
        new_req_extent = int(req_id_per_token.shape[0])
        new_indices_extent = num_tokens * self.topk_tokens
        if self._prev_req_extent > new_req_extent:
            self.req_id_per_token_buffer[new_req_extent : self._prev_req_extent].fill_(
                0
            )
        if self._prev_indices_extent > new_indices_extent:
            self.paged_kv_indices[new_indices_extent : self._prev_indices_extent].fill_(
                0
            )
        self._prev_req_extent = new_req_extent
        self._prev_indices_extent = new_indices_extent
        self.req_id_per_token_buffer[:new_req_extent].copy_(
            np_to_pinned_tensor(req_id_per_token), non_blocking=True
        )
        query_lens = (
            common_attn_metadata.query_start_loc[1:]
            - common_attn_metadata.query_start_loc[:-1]
        )"""
MLA_SPARSE_NEW = """        # HDLAB_SM80_ADAPTIVE_VERIFY: compute req_id_per_token on GPU from
        # device query_start_loc via torch.searchsorted (zero D2H sync, safe
        # when device-trimmed query_start_loc[-1] <= num_tokens).
        q_start = common_attn_metadata.query_start_loc
        query_lens = q_start[1:] - q_start[:-1]
        new_req_extent = int(num_tokens)
        new_indices_extent = num_tokens * self.topk_tokens
        if self._prev_req_extent > new_req_extent:
            self.req_id_per_token_buffer[new_req_extent : self._prev_req_extent].fill_(
                0
            )
        if self._prev_indices_extent > new_indices_extent:
            self.paged_kv_indices[new_indices_extent : self._prev_indices_extent].fill_(
                0
            )
        self._prev_req_extent = new_req_extent
        self._prev_indices_extent = new_indices_extent
        if new_req_extent > 0 and query_lens.numel() > 0:
            ends = q_start[1:] - q_start[0]
            tok_idx = torch.arange(
                new_req_extent, dtype=ends.dtype, device=ends.device
            )
            req_ids = torch.searchsorted(ends, tok_idx, right=True).to(
                self.req_id_per_token_buffer.dtype
            )
            req_ids = torch.where(tok_idx < ends[-1], req_ids, 0)
            self.req_id_per_token_buffer[:new_req_extent].copy_(req_ids)"""

# ---------------------------------------------------------------------------
# 3. ampere_sparse.py: varlen FULL CUDA Graph support (AttentionCGSupport.ALWAYS)
# ---------------------------------------------------------------------------
AMPERE_OLD = """class DeepseekV41AmpereMLASparseBackend(DeepseekV4ROCMAiterMLASparseBackend):
    @staticmethod
    def get_name() -> str:
        return "TRITON_MLA_SPARSE_DSV41"

    @classmethod
    def supports_compute_capability(cls, capability: DeviceCapability) -> bool:
        return capability.major == 8


class DeepseekV41AmpereSparseSWABackend(DeepseekV41ROCMAiterSparseSWABackend):
    @staticmethod
    def get_name() -> str:
        return "TRITON_SPARSE_SWA_DSV41"

    @classmethod
    def supports_compute_capability(cls, capability: DeviceCapability) -> bool:
        return capability.major == 8"""
AMPERE_NEW = """from typing import ClassVar as _HDLABClassVar
from vllm.models.deepseek_v4_1.amd.rocm import (
    DeepseekV4ROCMAiterSparseSWAMetadataBuilder as _HDLABROCmSWABuilder,
)
from vllm.models.deepseek_v4_1.sparse_mla import (
    DeepseekV4SparseMLAMetadataBuilder as _HDLABSparseMLABuilder,
)
from vllm.v1.attention.backend import AttentionCGSupport as _HDLABCGSupport


# HDLAB_SM80_ADAPTIVE_VERIFY: Ampere sparse MLA + SWA builders operate on
# persistent device-side ragged buffers and varlen query_start_loc, matching
# Hopper/Blackwell AttentionCGSupport.ALWAYS builders.
class DeepseekV41AmpereMLASparseMetadataBuilder(_HDLABSparseMLABuilder):
    _cudagraph_support: _HDLABClassVar[_HDLABCGSupport] = _HDLABCGSupport.ALWAYS


class DeepseekV41AmpereSparseSWAMetadataBuilder(_HDLABROCmSWABuilder):
    _cudagraph_support: _HDLABClassVar[_HDLABCGSupport] = _HDLABCGSupport.ALWAYS


class DeepseekV41AmpereMLASparseBackend(DeepseekV4ROCMAiterMLASparseBackend):
    @staticmethod
    def get_name() -> str:
        return "TRITON_MLA_SPARSE_DSV41"

    @staticmethod
    def get_builder_cls():
        return DeepseekV41AmpereMLASparseMetadataBuilder

    @classmethod
    def supports_compute_capability(cls, capability: DeviceCapability) -> bool:
        return capability.major == 8


class DeepseekV41AmpereSparseSWABackend(DeepseekV41ROCMAiterSparseSWABackend):
    @staticmethod
    def get_name() -> str:
        return "TRITON_SPARSE_SWA_DSV41"

    @staticmethod
    def get_builder_cls():
        return DeepseekV41AmpereSparseSWAMetadataBuilder

    @classmethod
    def supports_compute_capability(cls, capability: DeviceCapability) -> bool:
        return capability.major == 8"""

# ---------------------------------------------------------------------------
# 4a. adaptive_verification.py: CPU-known exact offsets and the certificate
# ---------------------------------------------------------------------------
MANAGER_EDITS = [
    (
        "import",
        "from collections import defaultdict\n",
        "import os\nfrom collections import defaultdict\n",
    ),
    (
        "module helpers",
        """_assign_draft_token_budget_compiled = torch.compile(
    _assign_draft_token_budget, dynamic=True
)
""",
        """_assign_draft_token_budget_compiled = torch.compile(
    _assign_draft_token_budget, dynamic=True
)

# HDLAB_ADAPTIVE_FASTPATH: when the chosen budget admits every scheduled draft,
# none of them, or the drafts of a single verification request, the CPU already
# knows each admitted count. The runner then uploads exact cumulative logits
# once, reallocate_drafts reuses them (the runner's query_start_loc upload is
# already exact), and the step certifies exact CPU query lengths to the sparse
# indexer. Partial budgets over several verification requests keep the device
# ranker. Set HDLAB_ADAPTIVE_FASTPATH=0 to restore the stock path.
_HDLAB_ADAPTIVE_FASTPATH = os.environ.get(
    "HDLAB_ADAPTIVE_FASTPATH", "1"
).strip().lower() not in ("0", "false", "off", "no")
# (CPU query_start_loc array, its data pointer, device query_start_loc data
# pointer) of the target attention build certified exact, or None.
_hdlab_exact_query_lens: tuple[np.ndarray, int, int] | None = None


def hdlab_exact_admitted_drafts(
    scheduled_drafts: np.ndarray, draft_budget: int
) -> np.ndarray | None:
    \"\"\"Admitted draft counts when the CPU can determine them, else None.

    Mirrors _assign_draft_token_budget: a full budget admits every scheduled
    draft (returned as the same array), a zero budget admits none, and when a
    single request has eligible slots every top-k winner lies in that request.
    \"\"\"
    num_drafts = int(scheduled_drafts.sum())
    if draft_budget == num_drafts:
        return scheduled_drafts
    if draft_budget == 0:
        return np.zeros_like(scheduled_drafts)
    if not 0 < draft_budget < num_drafts:
        return None
    (verification_reqs,) = np.nonzero(scheduled_drafts)
    if verification_reqs.shape[0] != 1:
        return None
    admitted = np.zeros_like(scheduled_drafts)
    admitted[verification_reqs[0]] = draft_budget
    return admitted


def hdlab_cpu_query_lens_exact(
    query_start_loc_cpu: torch.Tensor, query_start_loc: torch.Tensor
) -> bool:
    \"\"\"Whether these offsets are the certified exact target-build offsets.\"\"\"
    certificate = _hdlab_exact_query_lens
    return (
        certificate is not None
        and query_start_loc_cpu.data_ptr() == certificate[1]
        and query_start_loc.data_ptr() == certificate[2]
    )
""",
    ),
    (
        "manager state",
        """class AdaptiveVerificationManager:
    def __init__(
""",
        """class AdaptiveVerificationManager:
    # HDLAB_ADAPTIVE_FASTPATH: per-step fast-path state.
    _hdlab_fastpath: bool = _HDLAB_ADAPTIVE_FASTPATH
    # (batch budget, exact device cu_num_logits) staged for the current step.
    _hdlab_staged: tuple | None = None
    # Whether the latest reallocate_drafts reused CPU-exact offsets.
    _hdlab_last_exact: bool = False

    def __init__(
""",
    ),
    (
        "reallocate_drafts",
        """    def reallocate_drafts(
        self, req_ids: list[str], idx_mapping: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, int]:
        batch_budget, self._batch_budget = self._batch_budget, None
        assert batch_budget is not None
        num_drafts_per_req, num_non_draft_tokens_per_req, draft_budget = batch_budget
""",
        """    def hdlab_stage_cu_num_logits(
        self,
        num_draft_tokens_per_req: np.ndarray,
        cu_num_logits_np: np.ndarray,
        device: torch.device,
    ) -> torch.Tensor:
        \"\"\"Upload cu_num_logits once; exact when the budget is CPU-determinate.

        cu_num_logits_np keeps the scheduled (upper-bound) layout for its CPU
        consumers. When the admitted counts are known, a separate exact array
        is uploaded instead and reallocate_drafts returns this tensor.
        \"\"\"
        self._hdlab_staged = None
        batch_budget = self._batch_budget
        admitted = None
        if self._hdlab_fastpath and batch_budget is not None:
            admitted = hdlab_exact_admitted_drafts(
                num_draft_tokens_per_req, batch_budget[2]
            )
        if admitted is None:
            return async_copy_to_gpu(cu_num_logits_np, device=device)
        exact_cu_num_logits_np = cu_num_logits_np
        if admitted is not num_draft_tokens_per_req:
            exact_cu_num_logits_np = np.empty_like(cu_num_logits_np)
            exact_cu_num_logits_np[0] = 0
            np.cumsum(
                admitted + self.num_bonus_tokens, out=exact_cu_num_logits_np[1:]
            )
        cu_num_logits = async_copy_to_gpu(exact_cu_num_logits_np, device=device)
        self._hdlab_staged = (batch_budget, cu_num_logits)
        return cu_num_logits

    def hdlab_publish_query_lens(
        self, input_batch: "InputBatch", exact_ok: bool = True
    ) -> None:
        \"\"\"Certify exact CPU query lengths for the next target metadata build.

        A step without drafts uploads its CPU offsets verbatim. A step with
        drafts is exact only when reallocate_drafts reused the staged offsets.
        \"\"\"
        global _hdlab_exact_query_lens
        exact, self._hdlab_last_exact = self._hdlab_last_exact, False
        exact = exact or input_batch.num_draft_tokens_per_req is None
        _hdlab_exact_query_lens = None
        if self._hdlab_fastpath and exact_ok and exact:
            query_start_loc_np = input_batch.query_start_loc_np
            _hdlab_exact_query_lens = (
                query_start_loc_np,
                query_start_loc_np.ctypes.data,
                input_batch.query_start_loc.data_ptr(),
            )

    @staticmethod
    def hdlab_clear_query_lens() -> None:
        global _hdlab_exact_query_lens
        _hdlab_exact_query_lens = None

    def reallocate_drafts(
        self, req_ids: list[str], idx_mapping: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, int]:
        batch_budget, self._batch_budget = self._batch_budget, None
        assert batch_budget is not None
        # HDLAB_ADAPTIVE_FASTPATH: reuse the exact offsets staged for this
        # budget. The runner's query_start_loc upload already holds the exact
        # compacted layout and its padded tail, so no device work remains.
        staged, self._hdlab_staged = self._hdlab_staged, None
        self._hdlab_last_exact = staged is not None and staged[0] is batch_budget
        if self._hdlab_last_exact:
            return staged[1], self.query_start_loc, batch_budget[2]
        num_drafts_per_req, num_non_draft_tokens_per_req, draft_budget = batch_budget
""",
    ),
]

# ---------------------------------------------------------------------------
# 4a. model_runner.py: stage once, certify the target metadata build
# ---------------------------------------------------------------------------
RUNNER_EDITS = [
    (
        "cu_num_logits upload",
        """            np.cumsum(num_logits, out=cu_num_logits_np[1:])
            cu_num_logits = async_copy_to_gpu(cu_num_logits_np, device=self.device)
""",
        """            np.cumsum(num_logits, out=cu_num_logits_np[1:])
            if self.adaptive_verification is not None:
                # HDLAB_ADAPTIVE_FASTPATH: a single upload, exact whenever the
                # CPU already knows every admitted draft count.
                cu_num_logits = self.adaptive_verification.hdlab_stage_cu_num_logits(
                    num_draft_tokens_per_req, cu_num_logits_np, self.device
                )
            else:
                cu_num_logits = async_copy_to_gpu(cu_num_logits_np, device=self.device)
""",
    ),
    (
        "target prepare_attn",
        """            attn_metadata = self.model_state.prepare_attn(
                input_batch,
                batch_desc.cg_mode,
                block_tables,
                slot_mappings,
                attn_groups,
                self.kv_cache_config,
                # FULL replay reads capture-time metadata buffers. Re-stage them
                # from the zeroed dummy block tables instead of retaining state
                # indices from the previous real batch.
                for_capture=dummy_run and batch_desc.cg_mode == CUDAGraphMode.FULL,
            )
""",
        """            if self.adaptive_verification is not None:
                # HDLAB_ADAPTIVE_FASTPATH: certify exact CPU query lengths to the
                # target's sparse indexer for this metadata build only.
                self.adaptive_verification.hdlab_publish_query_lens(
                    input_batch, exact_ok=not dummy_run and self.pcp_manager is None
                )
            attn_metadata = self.model_state.prepare_attn(
                input_batch,
                batch_desc.cg_mode,
                block_tables,
                slot_mappings,
                attn_groups,
                self.kv_cache_config,
                # FULL replay reads capture-time metadata buffers. Re-stage them
                # from the zeroed dummy block tables instead of retaining state
                # indices from the previous real batch.
                for_capture=dummy_run and batch_desc.cg_mode == CUDAGraphMode.FULL,
            )
            if self.adaptive_verification is not None:
                self.adaptive_verification.hdlab_clear_query_lens()
""",
    ),
]

# ---------------------------------------------------------------------------
# 4b. indexer.py: uniform preparation for certified live-uniform decodes
# ---------------------------------------------------------------------------
INDEXER_FASTPATH_EDITS = [
    (
        "certificate helper",
        """

class DeepseekV32IndexerMetadataBuilder(AttentionMetadataBuilder):
""",
        """

# HDLAB_ADAPTIVE_FASTPATH: exact-length certificate from the V2 GPU runner.
def _hdlab_never_exact(
    query_start_loc_cpu: torch.Tensor, query_start_loc: torch.Tensor
) -> bool:
    return False


_hdlab_query_lens_exact_fn = None


def _hdlab_cpu_query_lens_exact(
    vllm_config: VllmConfig, common_attn_metadata: CommonAttentionMetadata
) -> bool:
    \"\"\"Whether the runner certified this build's CPU query lengths as exact.

    Adaptive verification may leave CPU query lengths as placeholders for a
    device-trimmed layout. The runner certifies the steps whose admitted draft
    counts the CPU fully determines (see adaptive_verification.py).
    \"\"\"
    global _hdlab_query_lens_exact_fn
    spec_config = vllm_config.speculative_config
    if not (spec_config and spec_config.enable_adaptive_verification):
        return False
    is_exact = _hdlab_query_lens_exact_fn
    if is_exact is None:
        try:
            from vllm.v1.worker.gpu.spec_decode.adaptive_verification import (
                hdlab_cpu_query_lens_exact as is_exact,
            )
        except ImportError:
            is_exact = _hdlab_never_exact
        _hdlab_query_lens_exact_fn = is_exact
    return is_exact(
        common_attn_metadata.query_start_loc_cpu,
        common_attn_metadata.query_start_loc,
    )


class DeepseekV32IndexerMetadataBuilder(AttentionMetadataBuilder):
""",
    ),
    (
        "_prepare_decode_tensors",
        """        next_n: int,
        max_decode_len: int,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, int, bool]:
        \"\"\"Prepare native or per-token flattened decode tensors.\"\"\"
        spec_config = self.vllm_config.speculative_config
        adaptive = bool(spec_config and spec_config.enable_adaptive_verification)
        min_decode_len = int(decode_lens_cpu.min().item())
        if not use_native:
            assert self.decode_seq_lens_buffer.dim() == 1
""",
        """        next_n: int,
        max_decode_len: int,
        hdlab_exact_query_lens: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, int, bool]:
        \"\"\"Prepare native or per-token flattened decode tensors.\"\"\"
        spec_config = self.vllm_config.speculative_config
        adaptive = bool(spec_config and spec_config.enable_adaptive_verification)
        min_decode_len = int(decode_lens_cpu.min().item())
        if not use_native:
            assert self.decode_seq_lens_buffer.dim() == 1
            # HDLAB_ADAPTIVE_FASTPATH: with certified exact CPU lengths, a live
            # prefix of equal-length requests followed by zero-length graph
            # padding slots runs the uniform kernel on the live requests only.
            # The tail writes match the variable branch below element for
            # element: seq_lens are zero past the live tokens, and padded token
            # rows get a zero first block-table column and unit decode_lens.
            if hdlab_exact_query_lens and adaptive and not self.supports_varlen:
                num_live = int(torch.count_nonzero(decode_lens_cpu).item())
                live_tokens = num_live * max_decode_len
                if (
                    num_live > 0
                    and int(decode_lens_cpu[:num_live].min().item()) == max_decode_len
                    and live_tokens <= num_decode_tokens
                ):
                    _PREPARE_UNIFORM_DECODE_KERNEL(
                        seq_lens,
                        self.decode_seq_lens_buffer,
                        block_table,
                        self.expanded_block_table_buffer,
                        self.decode_lens_buffer,
                        live_tokens,
                        max_decode_len,
                    )
                    self.decode_seq_lens_buffer[live_tokens:] = 0
                    if live_tokens < num_decode_tokens:
                        self.expanded_block_table_buffer[
                            live_tokens:num_decode_tokens, 0
                        ] = 0
                        self.decode_lens_buffer[live_tokens:num_decode_tokens] = 1
                    seq_lens = self.decode_seq_lens_buffer[:num_decode_tokens]
                    block_table = self.expanded_block_table_buffer[:num_decode_tokens]
                    decode_lens = self.decode_lens_buffer[:num_decode_tokens]
                    return seq_lens, block_table, decode_lens, num_decode_tokens, False
""",
    ),
    (
        "_prepare_decode_tensors call",
        """                    use_native=use_native,
                    next_n=next_n,
                    max_decode_len=max_decode_len,
                )
            )
""",
        """                    use_native=use_native,
                    next_n=next_n,
                    max_decode_len=max_decode_len,
                    hdlab_exact_query_lens=_hdlab_cpu_query_lens_exact(
                        self.vllm_config, common_attn_metadata
                    ),
                )
            )
""",
    ),
]


# The AITER metadata cache can use host lengths only for fixed layouts.
# Adaptive compaction may assign a different partition to the same host batch.
AITER_CACHE_EDITS = [(
    "persistent metadata key",
    """            num_reqs = common_attn_metadata.num_reqs
            clamped_seq_lens = np.minimum(
                common_attn_metadata.seq_lens_cpu[:num_reqs].numpy(),
                self.topk_tokens,
            )
            clamped_context_lens = np.minimum(
                common_attn_metadata.seq_lens_cpu[:num_reqs].numpy() - seg_lengths,
                self.topk_tokens,
            )
            metadata_key = (
                num_tokens,
                int(common_attn_metadata.max_query_len),
                self._num_attention_heads,
                clamped_seq_lens.tobytes(),
                clamped_context_lens.tobytes(),
                seg_lengths.tobytes(),
            )
            if metadata_key != self._prev_metadata_key:
""",
    """            spec = self.vllm_config.speculative_config
            metadata_key = None
            if not (spec and spec.enable_adaptive_verification):
                num_reqs = common_attn_metadata.num_reqs
                seg_lengths = np.diff(
                    common_attn_metadata.query_start_loc_cpu[: num_reqs + 1].numpy()
                )
                clamped_seq_lens = np.minimum(
                    common_attn_metadata.seq_lens_cpu[:num_reqs].numpy(),
                    self.topk_tokens,
                )
                clamped_context_lens = np.minimum(
                    common_attn_metadata.seq_lens_cpu[:num_reqs].numpy() - seg_lengths,
                    self.topk_tokens,
                )
                metadata_key = (
                    num_tokens,
                    int(common_attn_metadata.max_query_len),
                    self._num_attention_heads,
                    clamped_seq_lens.tobytes(),
                    clamped_context_lens.tobytes(),
                    seg_lengths.tobytes(),
                )
            if metadata_key is None or metadata_key != self._prev_metadata_key:
""",
)]


RUNNER_GUARD_EDITS = [
    (
        "step cleanup",
        "class GPUModelRunner(LoRAModelRunnerMixin):",
        """def _hdlab_adaptive_step(fn):
    @functools.wraps(fn)
    def run(self, *args, **kwargs):
        manager = self.adaptive_verification
        if manager is None:
            return fn(self, *args, **kwargs)
        try:
            return fn(self, *args, **kwargs)
        finally:
            # Dispatch can exit before reallocation. Preparation can also raise
            # after staging an upload or publishing an exact-length certificate.
            if manager._batch_budget is not None:
                manager._batch_budget = None
            manager._hdlab_staged = None
            manager._hdlab_last_exact = False
            manager.hdlab_clear_query_lens()

    return run


class GPUModelRunner(LoRAModelRunnerMixin):""",
    ),
    (
        "execute_model cleanup",
        "    @torch.inference_mode()\n    def execute_model(",
        "    @torch.inference_mode()\n    @_hdlab_adaptive_step\n    def execute_model(",
    ),
]


def _apply_group(src: str, edits, rel: str) -> str:
    for what, old, new in edits:
        if src.count(new) == 1:
            continue
        src = _replace_once(src, old, new, f"{rel} {what}")
    return src


def _read(path: Path) -> str:
    # Bytes in, bytes out: no newline translation on any host OS.
    return path.read_bytes().decode("utf-8")


def plan(vllm: Path) -> tuple[dict[Path, str], list[str]]:
    """Return {path: new_text} for files that change, plus log lines."""
    writes: dict[Path, str] = {}
    log: list[str] = []

    def read(rel: str) -> tuple[Path, str]:
        path = vllm / rel
        if not path.is_file():
            raise SystemExit(f"{path} not found; no files were changed")
        return path, _read(path)

    # The fast path needs the V2 runner's adaptive verification manager.
    fastpath = (vllm / MANAGER).is_file() and (vllm / RUNNER).is_file()

    # indexer.py: SM80 flattening (1) and the uniform fast path (4b).
    idx_p, idx_src = read(INDEXER)
    new_idx = idx_src
    if SM80_MARKER not in new_idx:
        new_idx = _replace_once(new_idx, INDEXER_SM80_OLD, INDEXER_SM80_NEW, INDEXER)
        log.append("Patched indexer.py for SM80 adaptive verification")
    else:
        log.append("indexer.py already patched")
    if not fastpath:
        log.append("indexer.py: no V2 adaptive verification runtime; fast path skipped")
    else:
        new_idx = _apply_group(new_idx, INDEXER_FASTPATH_EDITS, INDEXER)
        if new_idx != idx_src:
            log.append("Patched indexer.py for HDLAB_ADAPTIVE_FASTPATH uniform prep")
    if new_idx != idx_src:
        writes[idx_p] = new_idx

    # rocm_aiter_mla_sparse.py (2).
    sparse_p, sparse_src = read(MLA_SPARSE)
    if SM80_MARKER not in sparse_src:
        writes[sparse_p] = _replace_once(
            sparse_src, MLA_SPARSE_OLD, MLA_SPARSE_NEW, MLA_SPARSE
        )
        log.append(
            "Patched rocm_aiter_mla_sparse.py for device req_id_per_token "
            "(searchsorted)"
        )
    else:
        log.append("rocm_aiter_mla_sparse.py already patched")

    repaired_sparse = _apply_group(writes.get(sparse_p, sparse_src), AITER_CACHE_EDITS, MLA_SPARSE)
    if repaired_sparse != sparse_src:
        writes[sparse_p] = repaired_sparse

    # ampere_sparse.py (3), only where the DeepSeek-V4.1 Ampere backend exists.
    amp_p = vllm / AMPERE
    if amp_p.exists():
        amp_src = _read(amp_p)
        if SM80_MARKER not in amp_src:
            writes[amp_p] = _replace_once(amp_src, AMPERE_OLD, AMPERE_NEW, AMPERE)
            log.append(
                "Patched ampere_sparse.py for AttentionCGSupport.ALWAYS (MLA + SWA)"
            )
        else:
            log.append("ampere_sparse.py already patched")

    # adaptive_verification.py + model_runner.py (4a). Anchors of both files are
    # checked before either is written, so the runner never calls a manager
    # method this run failed to install.
    if fastpath:
        mgr_p, mgr_src = read(MANAGER)
        run_p, run_src = read(RUNNER)
        for path, source, edits, rel in (
            (mgr_p, mgr_src, MANAGER_EDITS, MANAGER),
            (run_p, run_src, RUNNER_EDITS + RUNNER_GUARD_EDITS, RUNNER),
        ):
            result = _apply_group(source, edits, rel)
            if source != result:
                writes[path] = result
                log.append(f"Patched {rel} for HDLAB_ADAPTIVE_FASTPATH")
    return writes, log


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    parser.add_argument(
        "--root",
        type=Path,
        default=DEFAULT_VLLM,
        help=f"installed vllm package directory (default: {DEFAULT_VLLM})",
    )
    args = parser.parse_args()
    writes, log = plan(args.root)
    for path, text in writes.items():
        path.write_bytes(text.encode("utf-8"))
    for line in log:
        print(line)
    if not writes:
        print("HDLAB adaptive verification patches already installed; no changes")


if __name__ == "__main__":
    main()
