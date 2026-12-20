# Fix Mooncake Store EAGLE Attention Proof and Block Pinning for Hybrid Mamba Partial Tails

## Problem Description

In `/workspace/vllm`, `MooncakeStoreConnector` supports fine-grained prefix caching for hybrid Full-Attention + Mamba (`mamba_cache_mode="align"`) models whose `hash_block_size` is smaller than `scheduler_block_size`. However, when EAGLE speculative decoding (`use_eagle_block_drop()`) is enabled—or when prompts end on sub-block partial tails—external prefix-cache reuse and asynchronous block pinning fail in several coupled ways:

1. **Zero external prefix-cache hit under EAGLE + hybrid Mamba**: After a local KV-cache reset, a hybrid attention + Mamba prompt with EAGLE enabled cannot reuse its saved Mamba checkpoint from the Mooncake store (`0` matched tokens). The partial-tail save stops at the Mamba checkpoint boundary without persisting the non-Mamba attention KV proof blocks required past the checkpoint, and EAGLE proof lookup clips its peek bound to `max_length` instead of the available hash table (`len(block_hashes) * hash_block_size`).
2. **Delayed proof under chunked prefill and short sub-block prompts**: When a Mamba checkpoint is handed off in an earlier prefill chunk before the attention proof blocks are computed, the attention proof is never published once prefill completes. Likewise, prompts shorter than one LCM scheduler block fail to emit their prompt-completing partial-tail save.
3. **Unpinned non-Mamba tail blocks during asynchronous saves**: When a request finishes on a partial tail (`register_finished_partial_tail`) or runs an asynchronous save, non-Mamba partial-tail blocks read by worker ranks are not pinned alongside the Mamba handoff block(s) in `BlockPool`, allowing blocks to be freed and reused while ranks are still uploading them.
4. **Duplicate tail saves, shared-prefix junction confusion, preemption boundary conflation, and TP rank indexing errors**:
   - Subsequent decode saves (`save_decode_cache=True`) or lagging worker offsets must not re-publish the prompt's partial tail or re-write stale blocks below the LCM floor.
   - A sub-block Mamba handoff at an interior shared-prefix junction (not the prompt's Mamba checkpoint) must store only its Mamba state and must not trigger prompt partial-tail puts for non-Mamba groups.
   - Resumed-from-preemption requests (`prefill_end_tokens > num_prompt_tokens`) must anchor prompt partial-tail boundaries to `num_prompt_tokens` while using the full resumed prefill length for normal save reachability (`store_mask`) and Mamba boundary-offload acceptance.
   - Multi-rank TP distribution (`put_step > 1`) for boundary puts must assign blocks using `cdiv(num_tokens, block_size) - 1` rather than floor division (which breaks when `num_tokens < block_size` or `num_tokens` is not a multiple of `block_size`), and smaller Mamba blocks (e.g., DCP2) must still emit only the handed-off Mamba boundary block.
5. **Core hit-alignment desync between engine core, scheduler, and workers**: `EngineCore._initialize_kv_caches` resolves `hash_block_size` and `cache_hit_alignment_tokens` on worker `kv_cache_configs` but leaves `scheduler_kv_cache_config` unset, and `MooncakeStoreScheduler` recomputes partial-hit enablement locally instead of following core's resolved `cache_hit_alignment_tokens`.

## Requirements

Fix the Mooncake store connector (`vllm/distributed/kv_transfer/kv_connector/v1/mooncake/store/`) and engine core initialization (`vllm/v1/engine/core.py`) so that:

1. **Core Hit-Alignment Propagation and Parity**:
   - `EngineCore._initialize_kv_caches` sets resolved `hash_block_size` and `cache_hit_alignment_tokens` on `scheduler_kv_cache_config` as well as every entry in `kv_cache_configs`.
   - `MooncakeStoreScheduler.enable_partial_hash_hits` and worker coordination follow core's `kv_cache_config.cache_hit_alignment_tokens` (`True` iff `cache_hit_alignment_tokens is not None and cache_hit_alignment_tokens < scheduler_block_size`).

2. **Hybrid Mamba + EAGLE Partial-Tail Persistence and Lookup**:
   - For a hybrid prompt whose Mamba checkpoint `boundary = get_mamba_prefill_checkpoint_position(num_prompt_tokens, hash_block_size, use_eagle)` is non-zero, persist both the handed-off Mamba checkpoint block (keyed at `boundary`) and each non-Mamba prefix-cacheable group's blocks covering `[floor_to_lcm(boundary), proof_end_g)`, where `proof_end_g = boundary + eagle_proof_margin(...)` for EAGLE-enabled non-Mamba groups and `boundary` otherwise, keying each block by the hash ending at `min((block_idx + 1) * block_size, proof_end_g)`.
   - Handle sub-block prompts shorter than `scheduler_block_size` and chunked prefills where `proof_end_g` finishes in a later step than the Mamba checkpoint handoff.
   - During lookup with EAGLE block drop enabled on non-Mamba groups, allow proof verification to peek up to `min(curr_hit_length + eagle_margin, len(block_hashes) * hash_block_size)` so cached attention proof blocks at exact hash boundaries validate the Mamba checkpoint hit.

3. **Exact-Once Publication, Preemption Separation, and Shared-Prefix Isolation**:
   - Publish a request's prompt partial tail once rather than re-sending it on later decode saves.
   - Do not emit non-Mamba partial-tail puts for sub-block Mamba handoffs at non-checkpoint shared-prefix junctions.
   - On resumed-from-preemption requests, keep prompt partial-tail boundaries anchored to `num_prompt_tokens` while using total prefill length (`prefill_end_tokens`) for `store_mask` and Mamba boundary-offload acceptance.

4. **Multi-Rank Block Pinning and TP Ownership**:
   - Pin every block read by an asynchronous store job—including resolved non-Mamba partial-tail blocks and Mamba handoff blocks, for both normal saves and `register_finished_partial_tail`—in `BlockPool` until every worker rank reports completion via `update_connector_output`, then release all references cleanly (never pinning `NULL_BLOCK_ID` or unrelated interior blocks on finished partial-tail jobs).
   - Distribute boundary puts across TP ranks via `(cdiv(num_tokens, block_size) - 1) % put_step == (tp_rank + group_id) % put_step` while writing only the handed-off Mamba boundary block.

5. **Non-Regression**:
   - Preserve existing behavior for non-EAGLE hybrid Mamba (`mamba_cache_mode="align"`), pure Full-Attention, SWA + Full-Attention HMA, and configs with non-shareable (`prefix_cacheable=False`) scratch groups.

## Running Tests Locally

You can run the existing CPU Mooncake store unit tests inside `/workspace/vllm`:

```bash
python3 -m pytest -q \
  tests/v1/kv_connector/unit/test_mooncake_store_coordinator.py \
  tests/v1/kv_connector/unit/test_mooncake_store_scheduler.py \
  tests/v1/kv_connector/unit/test_mooncake_store_worker.py \
  tests/v1/kv_connector/unit/test_mooncake_store_hma_e2e.py
```

This is a non-interactive automated evaluation: implement and verify your changes directly without pausing to ask for confirmation.
