# Fix Mooncake Store EAGLE Attention Proof and Block Pinning for Hybrid Mamba Partial Tails

## Problem

In `/workspace/vllm`, `MooncakeStoreConnector` supports fine-grained prefix caching for hybrid Full-Attention + Mamba (`mamba_cache_mode="align"`) models whose `hash_block_size` is smaller than `scheduler_block_size`. Under EAGLE speculative decoding and sub-block partial tails, external prefix-cache reuse and asynchronous block pinning break across several interacting paths:

- **Zero external cache reuse under EAGLE + hybrid Mamba**: After a local KV-cache reset, a hybrid attention + Mamba prompt with EAGLE enabled gets `0` matched tokens from the Mooncake store. Both the partial-tail save path and the EAGLE proof lookup path fail to persist and verify the required attention proof KV blocks past the Mamba checkpoint—including on short prompts under one LCM scheduler block and chunked prefills where the attention proof completes in a later chunk than the Mamba checkpoint handoff.
- **Unpinned partial-tail blocks during async uploads**: When a request finishes on a partial tail or runs an asynchronous save, non-Mamba partial-tail blocks read by worker ranks are not pinned in `BlockPool` until all ranks finish uploading, allowing blocks to be freed or reused mid-transfer.
- **Lifecycle, boundary, and multi-rank inconsistencies**:
  - Subsequent decode saves (`save_decode_cache=True`) must not duplicate prompt partial-tail publication, and interior shared-prefix Mamba handoffs must not trigger prompt partial-tail uploads for non-Mamba groups.
  - Resumed-from-preemption requests must keep prompt partial-tail boundaries anchored to the original prompt while using full resumed prefill progress for normal save reachability and Mamba boundary-offload acceptance.
  - Multi-rank TP distribution of boundary puts breaks on non-aligned/sub-block token lengths, and heterogeneous Mamba block sizes (e.g., DCP2) must still emit only the handed-off Mamba boundary block.
  - Engine core KV-cache initialization resolves `hash_block_size` and `cache_hit_alignment_tokens` on worker configs without propagating them consistently to the scheduler config and Mooncake scheduler/worker coordination.

## Goal

Fix the Mooncake store connector and engine core KV-cache initialization so that:

1. Hybrid Full-Attention + Mamba (`mamba_cache_mode="align"`) prompts—with and without EAGLE block drop, across short sub-block prompts, chunked prefills, decode saves, shared-prefix junctions, and preemption resumes—round-trip and verify external prefix-cache hits cleanly while preserving non-EAGLE, pure Full-Attention, SWA + Full-Attention HMA, and non-prefix-cacheable scratch-group behavior.
2. Every block read by an asynchronous save or finished partial-tail upload is pinned in `BlockPool` until all worker ranks complete and then cleanly released (without pinning `NULL_BLOCK_ID` or unrelated interior blocks), with consistent TP boundary-put ownership and core-to-scheduler/worker hit-alignment parity. Partial hash hits should only be enabled when `cache_hit_alignment_tokens` is set and strictly smaller than the scheduler block size, and disabled when it is `None`.

## Running Tests Locally

Existing CPU unit tests inside `/workspace/vllm`:

```bash
python3 -m pytest -q \
  tests/v1/kv_connector/unit/test_mooncake_store_coordinator.py \
  tests/v1/kv_connector/unit/test_mooncake_store_scheduler.py \
  tests/v1/kv_connector/unit/test_mooncake_store_worker.py \
  tests/v1/kv_connector/unit/test_mooncake_store_hma_e2e.py
```
