# Prefix-Cache Eviction and Bounded-Fairness Scheduling in vLLM V1

## Problem

In `/workspace/vllm`, vLLM V1 manages prefix caching and admission via `BlockPool`, `FreeKVCacheBlockQueue`, `KVCacheManager`, and `Scheduler` (`vllm/v1/core/` and `vllm/v1/core/sched/`). Default pure-LRU eviction and pure-FCFS admission cause heavy avoidable prefill recomputation under tight multi-tenant KV budgets: one-shot scans flush hot system prompts, shallow ancestors in branching agent trees are evicted before one-shot leaves, non-stationary phase shifts stall un-aged counters, interleaved bursts thrash instead of coalescing shared prefixes, and tight decode growth triggers avoidable preemptions.

## Objective

Improve online prefix-cache eviction and bounded-fairness waiting-queue scheduling to minimize recomputed prefill tokens across five hidden deterministic multi-tenant traces run on the real vLLM V1 scheduler and KV pool.

For each trace t, let R_cand(t) be total recomputed prefill tokens (including preemption recomputation), R_base(t) the unmodified LRU+FCFS baseline, and R_ceil(t) an offline clairvoyant prefix-tree-consistent Belady's MIN ceiling (with bounded burst coalescing on queued bursts). Trace t scores 0.0 if R_cand(t) > 0.99 * R_base(t), else clamp((R_base(t) - R_cand(t)) / (R_base(t) - R_ceil(t)), 0.0, 1.0). Final reward in [0, 1] is the unweighted mean across the five traces.

## Hard Gate Invariants

Any violation scores 0.0:

- **Correctness & determinism**: All requests complete with exact prompt/decode token counts and identical recomputed tokens on repeat runs.
- **Pool & KV events**: Zero `ref_cnt` leaks or negatives, exact free-block conservation, consistent cache-map entries, ascending block IDs from `get_new_blocks`, and exact `BlockStored`, `BlockRemoved`, and `AllBlocksCleared` event parity.
- **Pool contracts**: `deprioritize_blocks` evicts deprioritized free blocks before normal cached blocks; `unpin_blocks` stays last-resort and fires `on_reuse` on reuse or reset; `reset_prefix_cache` refuses when busy, clears cached hashes and emits `AllBlocksCleared` when idle, and is idempotent.
- **Work-conservation & fairness**: When a waiting request fits in remaining sequence slots, token budget, and free blocks without preemption, `schedule()` must admit work. Wait steps per trace must satisfy `p99 <= max(base_p99 + 1, 1.25 * base_p99)` and `max <= max(base_max + 2, 1.25 * base_max)`.
- **Step latency**: Median step time per trace must stay within `max(15.0 ms, 6x baseline)`.

## Public Sanity Harness

Run `/bench/run_public.sh` to verify invariants and measure recomputed prefill tokens on two public development traces (distinct from the five hidden evaluation traces).
