# Piecewise Prefix Loading in MultiConnector

MultiConnector currently queries every configured sub-connector for cache availability, yet loads each request from only the first connector that reports a hit. In disaggregated prefill/decode deployments paired with an external KV store, a request whose prefix is cached in the store over [0, S) and available from the P/D connector over [0, N) cannot stream [0, S) from the store and [S, N) from P/D in parallel.

Add an opt-in `range_aware` load policy to MultiConnector while leaving the default first-hit policy unchanged.

## Public Interface

In `vllm.distributed.kv_transfer.kv_connector.v1.base`, add immutable dataclass `KVLoadRange(start_token, end_token, window_group_ids=(), window_end_token=None)` with property `num_tokens`. Add default `KVConnectorBase_V1` hooks: `supports_load_range`, `load_range_alignment`, `update_state_after_alloc_for_range(request, blocks, load_range)`, `get_loaded_kv_cache_group_ids_for_prefix(request, end_token)`, and `get_loadable_window_group_ids(request, end_token)`.

In `MultiConnector`, accept `load_policy` in `kv_connector_extra_config`: None preserves first-hit behavior, `"range_aware"` enables piecewise loading, and any other value raises ValueError. MultiConnector itself reports `supports_load_range` as False and returns an empty tuple from `get_loadable_window_group_ids`.

In `Request`, `Scheduler`, and `MooncakeStoreScheduler`, record `has_failed_kv_load` on sync/async KV load or invalid-block failures so `skip_reading_external_kv` prevents re-reading persistent external hits during recompute retries. Pass the adopted endpoint when checking replay-window coverage and `skip_zeroing_group_ids`.

## Required Invariants

- **Lookup and planning**: In range-aware mode, poll every child on every lookup (returning (None, False) while any child is pending, without caching completed rounds across steps). Assign contiguous, non-overlapping ranges in configured connector order while skipping non-range-capable intermediates.
- **Alignment**: Reject non-positive `load_range_alignment` with ValueError. Align inter-source boundaries to the least common multiple of the scheduler block size and both neighboring alignments, and avoid starting a range on an unaligned local prefix.
- **Safe fallback**: Fall back to the single connector with the longest complete prefix when mixing sync and async loaders, when recurrent state (such as Mamba) is present, when one connector covers strictly more tokens than the combined plan, or when full-attention/window coverage cannot be met.
- **Hybrid SWA windows**: In full-attention plus sliding-window layouts, assign each complete window at the adopted endpoint to a range-capable connector with matching sync/async mode (allowing a zero-token window-only range at end..end). On prefix shortening before allocation, re-plan ranges and re-select window ownership, validating window availability on single-source fallback.
- **Lifecycle and barriers**: Union `get_block_ids_with_load_errors()` across children, keep repeated zero-token `update_state_after_alloc` calls as no-loads, aggregate `get_external_cache_hit_sources` across contributing token ranges, and gate async completion in `get_transfer_results` behind all contributing sources while preserving sticky prior failures and withholding completion across early cancellation until every in-flight writer settles.
