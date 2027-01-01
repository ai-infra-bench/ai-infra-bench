# Multi-Tier KV Cache Eviction, Store Routing, and Prefetch Retention in LMCache

## Problem

In `/workspace/LMCache`, distributed multi-tier KV storage relies on three default policies: L1 eviction (`lru.py`, `LRUEvictionPolicy`, created by `CreateEvictionPolicy` for `"LRU"`), L1-to-L2 store admission and routing (`store_policy.py`, `DefaultStorePolicy`, registered as `"default"`), and L2-to-L1 prefetch planning and retention (`prefetch_policy.py`, `DefaultPrefetchPolicy`, registered as `"default"`).

The unmodified defaults perform poorly under tight multi-tier capacity and write-bandwidth constraints. Pure-LRU L1 eviction lets one-shot scans displace repeatedly reused prefixes. Blind broadcast storage writes every chunk to every L2 adapter, exhausting the smaller fast NVMe tier's write budget and capacity while paying unnecessary write cost. Always retaining every chunk loaded from L2 evicts hotter L1 entries under heavy promotion pressure.

## Objective

Edit regular .py or .md files only under `lmcache/v1/distributed/eviction_policy/` and `lmcache/v1/distributed/storage_controllers/` (no new symlinks and no edits outside those directories) to jointly improve the three default online policies across a three-tier hierarchy consisting of DRAM L1, a smaller high-bandwidth local NVMe L2 adapter, and a larger lower-bandwidth remote L2 adapter. The verifier runs five hidden deterministic traces online, feeding one request at a time with only current physical residency and adapter descriptors (max_size_gb, mock_bandwidth_gb), and enforces strict L1 capacity, per-step L2 write budgets, prefix-hit legality, and read/write costs.

## Scoring and Hard Gates

For each hidden trace, the verifier measures total cost against the unmodified upstream baseline and a provable offline clairvoyant lower bound derived from stacked Belady's MIN across the tier capacities. Each trace scores `clip((cost_base - cost_cand) / max(cost_base - cost_opt, 1e-9), 0.0, 1.0)` with a deadzone mapping values at or below 0.01 to 0.0, and the final reward in [0, 1] is the unweighted mean across the five traces.

Any hard-gate failure scores 0.0 with no rubric emitted: unauthorized edits or symlinks outside the unmodified upstream set, causal violations (phantom hits, non-prefix plans, illegal store targets or L1 deletions, evicting non-resident or locked keys, or exceeding L1 capacity after eviction), API contract violations across all three default policies (including `key_eligible_filter`, `capture()`/`restore()`, independent list copies, valid adapter indices, and exact `plan_l1_retention` length and bool types), or median per-step decision latency exceeding max(10.0 ms, 8x baseline).
