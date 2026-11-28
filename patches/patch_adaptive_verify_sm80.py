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
"""
from pathlib import Path

VLLM = Path("/usr/local/lib/python3.12/dist-packages/vllm")

# 1. indexer.py
idx_p = VLLM / "v1/attention/backends/mla/indexer.py"
src = idx_p.read_text()
if "HDLAB_SM80_ADAPTIVE_VERIFY" not in src:
    old = """def _supports_flattened_device_query_lens() -> bool:
    return (
        current_platform.is_cuda()
        and current_platform.is_device_capability_family(90)
        and is_deep_gemm_supported()
    )"""
    new = """def _supports_flattened_device_query_lens() -> bool:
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
    assert src.count(old) == 1, "indexer.py anchor not found"
    idx_p.write_text(src.replace(old, new, 1))
    print("Patched indexer.py for SM80 adaptive verification")
else:
    print("indexer.py already patched")

# 2. rocm_aiter_mla_sparse.py
sparse_p = VLLM / "v1/attention/backends/mla/rocm_aiter_mla_sparse.py"
s2 = sparse_p.read_text()
if "HDLAB_SM80_ADAPTIVE_VERIFY" not in s2:
    old2 = """        starts = np.asarray(common_attn_metadata.query_start_loc_cpu, dtype=np.int32)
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
    new2 = """        # HDLAB_SM80_ADAPTIVE_VERIFY: compute req_id_per_token on GPU from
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
    assert s2.count(old2) == 1, "rocm_aiter_mla_sparse.py anchor not found"
    sparse_p.write_text(s2.replace(old2, new2, 1))
    print("Patched rocm_aiter_mla_sparse.py for device req_id_per_token (searchsorted)")
else:
    print("rocm_aiter_mla_sparse.py already patched")

# 3. ampere_sparse.py: varlen FULL CUDA Graph support (AttentionCGSupport.ALWAYS)
amp_p = VLLM / "models/deepseek_v4_1/ampere/ampere_sparse.py"
if amp_p.exists():
    s3 = amp_p.read_text()
    if "HDLAB_SM80_ADAPTIVE_VERIFY" not in s3:
        old3 = """class DeepseekV41AmpereMLASparseBackend(DeepseekV4ROCMAiterMLASparseBackend):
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
        new3 = """from typing import ClassVar as _HDLABClassVar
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
        assert s3.count(old3) == 1, "ampere_sparse.py anchor not found"
        amp_p.write_text(s3.replace(old3, new3, 1))
        print("Patched ampere_sparse.py for AttentionCGSupport.ALWAYS (MLA + SWA)")
    else:
        print("ampere_sparse.py already patched")
