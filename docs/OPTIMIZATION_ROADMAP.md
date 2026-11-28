# HDLAB v8+ Optimization Roadmap

This document records the prioritized engineering backlog identified from end-to-end Nsight Systems traces of HDLAB v7 on 4x NVIDIA CMP 170HX (SM80, 80 GiB, asymmetric `128/126/110/108` SMs, PCIe Gen4 x16, single-NUMA `NODE` topology) serving DeepSeek-V4.1-Flash (`MXFP8` linear + `MXFP4` MoE + `Engram`, TP4+EP4, DSpark 5-token adaptive speculative decoding).

> **Note on attribution**: On asymmetric-SM clusters, the slowest rank (108 SMs) sets the collective arrival barrier, while faster ranks (126/128 SMs) record waiting time inside collective sync kernels. Savings on the straggler rank and savings on collective wait overlap and must not be double-counted.

---

## Measured v7 Bottleneck Breakdown (Nsight Systems)

- **`c=1` Decode (`15.84 ms/step` structured)**:
  - `mxfp4_moe_decode_sm80` (`gate + down`, 40L): `4.71 ms` on 108-SM rank
  - `ipc_true_ring_param_kernel` (88 calls): `2.72–3.19 ms` (`30.9–36.3 µs`/call vs `9.2 µs` wire floor at 20 GB/s)
  - `mxfp8_sm80` direct decode (183 calls): `1.97 ms`
  - Fused mHC (`_dsv41_mhc_a` + `_dsv41_mhc_b`, 252 launches): `1.31 ms`
  - Sparse MLA decode (`sm80_sparse_mla_decode_8w` + reducer): `0.69 ms`
  - Router + align (`router_gemm_bk128` + `router_warp384`, 40L): `0.65 ms`
  - `wo_a` FP8 decode (43L): `0.41 ms`
- **`c=32` Decode (`49.17 ms/step` coding)**:
  - `Marlin` MXFP4 MoE (86 calls, `M <= 192`): `14.95 ms` on 108-SM rank (`+1.22 ms` vs 128-SM rank)
  - `mxfp8_sm80` staged GEMM (229 calls): `5.75 ms` on 108-SM rank (`+0.58 ms` vs 128-SM rank)
  - PCIe CE-DMA exposed copy-only window (`q8` 2-round): `4.95–5.67 ms`
  - `q8_sync_scatter` / `q8_sync_gather`: `4.96 ms` on 108-SM rank (`6.69 ms` on 128-SM rank waiting for straggler)
  - Sparse MLA decode (`sm80_sparse_mla_decode_8w` + reducer): `1.71 ms`
  - Fused `q8_unpack_mhc_post_collapse_rmsnorm` (77 calls): `1.28 ms`
  - `wo_a` FP8 decode (43L): `1.20 ms`
  - Paged MQA logits (`_fp8_paged_mqa_logits_kernel`, 8 calls): `0.89 ms`
  - `mhc` mix GEMM + `mhc_sinkhorn_24`: `1.66 ms`
- **Long Prefill (`32K` window)**:
  - `mxfp4_moe_adaptive16_bm128_kernel` (800 calls): `440.8 ms`
  - cuBLAS BF16 dense GEMMs + `mxfp8` unrepack/dequant: `349.6 ms` (`30.2 ms` dequant + `230.1 ms` `128x256` family)
  - Exposed peer CE-DMA outside kernel overlap: `171.0 ms` (of `603.5 ms` total; `432.5 ms` already overlapped)
  - `sparse_mla_prefill_h16_d512_kernel` (400 calls): `134.5 ms`
  - Indexer (`mqa_tc_key_stationary` `38.8 ms` + `topk_per_row_radix11` `13.5 ms`): `53.4 ms`
  - Engram gather/dequant (`ncclDevKernel_AllGather` on expanded BF16): `40.2 ms`
  - Prefill TBO `CatArrayBatchedCopy` fallback concatenations: `19.4 ms`

---

## Tier 1 — High-Impact Decode Targets

| Priority | Target | Area | Est. Impact (`c=1` / `c=8` / `c=32`) | Engineering Approach & Risk |
| :---: | :--- | :--- | :---: | :--- |
| **P0** | **1-hop BF16 SM P2P Push AllReduce** (`extensions/pcie_ar/pcie.cu`) | Collectives (`M <= 16`) | **`0.45–1.20` / `0.20–1.00` / `0` ms** | Replace 3-hop `ipc_true_ring` (`30.9–36.3 µs`) with direct 1-hop SM P2P push to 3 peer slots + deterministic local reduction (`9.2 µs` wire floor at `M=6`). Requires release/acquire generation protocol safe under CUDA Graph replay. |
| **P0** | **Graph-Safe Mid-M Grouped MXFP4 MoE** (`extensions/sm80_kernels/mxfp4_moe_sm80.cu`) | MoE Decode (`c=8..32`) | **`0` / `0.25–0.85` / `0.70–2.20` ms** | Extend native `BM=16/32/64` + split-K MXFP4 MoE to CUDA-Graph capture for `M=16..192` with preallocated scratch, benchmarked head-to-head against Marlin at `M=16, 48, 80, 96, 160, 192`. |
| **P0** | **DeepSeek-V4.1 `SupportsEplb` Integration** (`patches/patch_sm80_kernels.py` + model) | Asymmetric SM Balance | **`0.15–0.50` / `0.20–0.60` / `0.50–1.30` ms** (+`30–72 ms` 32K prefill) | Implement per-layer `expert_load_view`, logical-to-physical mapping, and Marlin weight+scale migration so vLLM's `--enable-eplb` (`communicator="torch_gloo"` on PCIe) activates HDLAB's existing `HDLAB_SM_WEIGHTED_EPLB=1` policy. |
| **P1** | **End-to-End 2-Bank Decode Ping-Pong** (`extensions/pcie_ar/pcie.cu`) | Collectives (`c=32`) | **`0` / `0–0.12` / `0.15–0.65` ms** | Wire banked staging, flags, retirement counters, and fused `q8_mHC` consumer end-to-end across graph replay parity to eliminate inter-layer reuse stalls (`2–7 µs × 88`). |
| **P1** | **CUDA Graph Sibling Memcpy Nodes / Batch Copy** (`extensions/pcie_ar/pcie.cu`) | CE-DMA Gaps (`c=32`) | **`0` / `0–0.12` / `0.15–0.80` ms** (+`4–25 ms` 32K prefill) | Replace serial event-chained `cudaMemcpyAsync` transitions with a common predecessor + single consumer frontier (or batch-copy API) to cut dispatch gaps across hundreds of copy edges. |
| **P1** | **Paged Decode MQA Logits Kernel** (`extensions/sm80_kernels/mqa_sm80.cu`) | Indexer Decode (`c=32`) | **`0.01–0.03` / `0.03–0.07` / `0.13–0.35` ms** | Add native SM80 paged-KV decode MQA kernel loading page tables once per request tile and reusing K across adjacent speculative verification queries (`0.89 ms` budget at `c=32`). |
| **P1** | **Fused `inverse_rope_gptj` into MLA / `wo_a`** (`mla_sm80.cu`, `woa_sm80.cu`) | Attention Out | **`0.05–0.10` / `0.05–0.13` / `0.08–0.20` ms** (+`6–14 ms` 32K prefill) | Fold GPT-J inverse RoPE into the MLA final reducer (preferred, avoids repeating across `wo_a` column CTAs) or `wo_a` load, eliminating 43/400 standalone kernel launches. |
| **P1** | **Per-GPU Asymmetric Tile/Wave Tuning** (`mxfp8_sm80.cu`, `mla_sm80.cu`, `router_align_sm80.cu`) | Straggler Reduction | **`0.05–0.15` / `0.10–0.30` / `0.20–0.70` ms** | Tune split-K and tile waves independently for `108`, `110`, `126`, and `128` SM counts optimizing latest collective arrival time (overlaps with EPLB). |

---

## Tier 2 — Mid-Impact Decode & Speculative Decoding Targets

| Priority | Target | Area | Est. Impact (`c=1` / `c=8` / `c=32`) | Engineering Approach |
| :---: | :--- | :--- | :---: | :--- |
| **P2** | **Top-K-Only Small-M Router & Fused Meta Builder** (`router_align_sm80.cu`, `mxfp4_moe_sm80.cu`) | MoE Routing (`c=1`) | **`0.10–0.25` / `0–0.02` / `0` ms** | Skip full sorted-ID/sentinel init and standalone `build` CTA when small-M MoE is active; emit compact `Meta` directly from the retiring router CTA. |
| **P2** | **Inter-CTA Workspace Split-K for `wo_a` (`M >= 48`)** (`extensions/sm80_kernels/woa_sm80.cu`) | Attention Out (`c=8..32`) | **`0–0.03` / `0.05–0.18` / `0.10–0.38` ms** | Activate the existing `workspace` ABI parameter with `S=2/4` inter-CTA split-K where SM utilization beats the FP32 partial-reduction traffic. |
| **P2** | **DSpark Greedy Markov Epilogue + Target LM-Head Fusion** (`patches/patch_v2_greedy_argmax.py`, `pcie.cu`) | Speculative Draft/Verify | **`0.12–0.35` / `0.15–0.45` / `0.20–0.65` ms** | Fuse `markov_w2` GEMM epilogue + `base_logits` add + local max + 16B packet emission, and have `small_ag_lastdim_kernel` return the winning `int64` token ID directly. |
| **P2** | **Fused `mhc` Mix GEMM Reduction + Sinkhorn-24** (`mhc_sm80.cu`, `dsv41_mhc_fused.py`) | mHC (`c=1..32`) | **`0.12–0.38` / `0.12–0.40` / `0.16–0.45` ms** | Specialize small-M mHC chain (`c=1`) and fuse the 24-output mix split-K reduction directly into register-resident 20-iteration Sinkhorn (`c=32`). |
| **P2** | **MLA Adaptive Split-K & Sibling Spec-Query KV Reuse** (`extensions/sm80_kernels/mla_sm80.cu`) | Sparse MLA Decode | **`0.06–0.16` / `0.08–0.25` / `0.15–0.42` ms** | Select split count from actual live key count (1 CTA on short lists to skip separate reducer) and share compressed/SWA KV tiles across sibling draft queries of the same request. |
| **P2** | **Custom CUDA Graph Capture Buckets** (`scripts/run-hdlab.sh`, `model_runner.py`) | Graph Padding (`c=8..32`) | **`0–0.10` / `0.08–0.45` / `0.15–0.90` ms** | Capture buckets matched to observed live target row counts (`16, 48, 80, 96, 160, 192`) balancing padding reduction against private-pool VRAM. |
| **P2** | **Capture Sampler / Verification Post-Processing in CUDA Graph** (`model_runner.py`) | Eager Launch Gaps | **`0.07–0.25` / `0.10–0.35` / `0.12–0.45` ms** | Reduce the ~224 eager post-graph kernel launches per step (`DeviceScan`, masks, slot updates) using fixed-address device buffers. |
| **P2** | **Shared-Expert SwiGLU Epilogue Fusion** (`mxfp8_sm80.cu`, `patch_moe_epilogue.py`) | Shared MLP | **`0.05–0.12` / `0.05–0.14` / `0.06–0.22` ms** | Fuse `act_and_mul_kernel` into the shared gate/up epilogue or down-projection load (`0.15 ms` × 43 calls). |
| **P2** | **Non-Greedy Sharded Top-K / Top-P Sampling** (`patch_v2_greedy_argmax.py`) | Non-Greedy Workloads | **Up to `2.8–4.0 ms`** on `temp > 0` `c=32` | Extend TP-local sharded candidate exchange beyond greedy (`temp == 0`) to avoid the `49.6 MB` full-vocab NCCL AllGather on stochastic batches. |

---

## Tier 3 — Prefill & Engram / Memory Targets

| Priority | Target | Area | Est. Impact (`8K` / `32K` Prefill) | Engineering Approach |
| :---: | :--- | :--- | :---: | :--- |
| **P1** | **Persistent Live-Tile Queue in `mxfp4_moe_sm80.cu`** | Prefill MoE (`440.8 ms`) | **`6–19` / `25–78 ms`** | Replace upper-bound expert grid with a persistent queue of live local expert tiles, dynamic `BM/BN` by occupancy, and weight-reuse scheduling. |
| **P1** | **cuBLASLt Algorithm Selection & In-Mainloop MXFP8 Prefill** | Prefill Dense (`349.6 ms`) | **`3–12` / `12–48 ms`** | Cache tuned cuBLASLt algos/split-K per shape and compare in-mainloop FP8 unpack vs 2-slot BF16 scratch reuse. |
| **P1** | **Pipelined `cp.async` Prefill Sparse MLA (`mla_sm80.cu`)** | Prefill MLA (`134.5 ms`) | **`2–7` / `8–30 ms`** | Overlap next-tile `cp.async` with current QK/PV MMA while preserving 3-CTA/SM occupancy (`<= 50.5 KiB` SMEM, 0B spill). |
| **P1** | **Packed 264B Engram AllGather Before Dequant** (`patch_engram_v41.py`) | Engram Prefill (`40.2 ms`) | **`1–5` / `5–22 ms`** (+`0.06–0.16 ms` `c=32`) | AllGather the 264-byte packed INT8+scale record across TP4 and dequantize post-gather, cutting Engram interconnect payload by ~48%. |
| **P2** | **Fused Causal MQA Score + Tile-Local Top-512** (`mqa_sm80.cu`) | Prefill Indexer (`53.4 ms`) | **`0.6–3` / `6–22 ms`** | Restrict MQA grid to causally valid key tiles and fuse tile-local candidate selection to avoid materializing `192 MiB` FP32 score slabs. |
| **P2** | **Direct Slab Views for Prefill TBO A/B** (`patch_prefill_tbo.py`) | TBO Copies (`19.4 ms`) | **`1–4` / `5–16 ms`** | Preallocate full-size output slabs and pass disjoint A/B views to eliminate `CatArrayBatchedCopy` concatenations at aux/Engram boundaries. |
| **P2** | **Separate Compressed + SWA Views in Sparse MLA** (`kv_dequant_sm80.cu`, `mla_sm80.cu`) | KV Gather | **`2–8` / `8–32 ms`** | Read retained compressed-KV cache and SWA pages directly in MLA without copying BF16 rows into a merged workspace. |
| **P2** | **2-Microbatch Decode TBO** (`pcie_ar.py`, `model.py`) | Decode Overlap (`c=32`) | **`0` / `0–0.30` / `0–2.50` ms** | Split independent decode requests into A/B microbatches to hide the ~5 ms exposed CE-DMA copy window behind local compute (requires per-stream scratch isolation). |
| **P3** | **Mid-Range Dense Dispatch (`M=193..767`)** (`patch_sm80_kernels.py`) | Tail Prefill Chunks | **`0–2` / `0–7 ms`** | Benchmark custom decode vs Marlin vs dequant+cuBLAS across `M=193..767` to close the dispatch gap on final prefill chunks. |
| **P3** | **Selective L2 Persistence (`cudaAccessPolicyWindow`)** | Scale & Router Tables | **`0–0.10` / `0–0.16` / `0–0.25` ms** | Pin reused compact scale slabs / router weights / mHC tables in L2 cache where measured HBM reduction exceeds overhead. |
| **P3** | **Host-Metadata Split-Page Plan for Edge-4 TBO** (`patch_prefill_tbo.py`) | TBO Sync Overhead | **`0.5–3` / `2–12 ms`** | Compute SWA split uniqueness from host metadata once per step instead of device `.tolist()` sync on first layer. |

---

## Items Already Resolved in HDLAB v7 (Tracked for Regression Prevention)

- **Patch ordering & `ENABLE_PCIE_AR=0` compatibility**: `patch_prefill_tbo.py` runs before `patch_prefill_layer20.py`, and Layer-20 pruning supports both TBO and raw eager loops (with pending `q8_fused_pcie` drained cleanly).
- **Layer-20 pruning disabled by default (`HDLAB_PREFILL_LAYER20_PRUNE=0`)**: prevents unpopulated Layer 20..39 SWA KV blocks from polluting Prefix Cache / CPU KV Offload and avoids approximate 20-layer SWA truncation on default runs; opt-in mode tracks exact `skipped_end` position per request.
- **Layer-20 / Edge-4 10-field `ragged_key` alignment**: `patch_prefill_tbo.py` matches `(..., _clamp_swa_q)` cleanly while preserving 9-field backwards compatibility.
- **Engram NVMe async error propagation**: `patch_engram_v41.py` polls lock-free `es_last_rc_v2()` before each non-captured lookup and raises `RuntimeError` immediately on I/O failure.
- **Sparse MLA prefill installer anchor & ABI guards**: `patch_sm80_kernels.py` matches `_prefill_block_k(head_dim)`, guards `attn_sink`/`int32` indices, checks `576`-byte KV cache layout, and asserts mHC patch anchor integrity.
- **TP-local greedy argmax defensive guards**: handles empty padded vocab shards (`valid == 0`), `-1`-initializes verification outputs, and fails closed on unknown `Sampler` processor layouts.
- **CUDA numerical & multi-GPU safety**: `router_align_sm80.cu` (`log1pf`/`expf` underflow guard), `mxfp8_sm80.cu` (BF16 subnormal & E4M3FN/E8M0 NaN preservation), `woa_sm80.cu` (per-device `cudaFuncSetAttribute` init).
- **Compiled capabilities manifest**: `/opt/hdlab-capabilities.env` is read by both `scripts/run-hdlab.sh` and `hdlab-dsv41f-recipe/scripts/entrypoint.sh` to gate KV offload, PCIe AR, Engram, and adaptive verification defaults cleanly.
