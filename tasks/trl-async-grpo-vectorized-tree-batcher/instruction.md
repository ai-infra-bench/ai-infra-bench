# Accelerate AsyncGRPO Prefix-Tree Micro-Batch Planning and Packing

## Problem Statement

In `trl/trainer/async_grpo_trainer.py`, the AsyncGRPO data pipeline folds rollout trajectories sharing common prefixes into per-rank prefix trees via `TreeRow`, schedules samples across data-parallel ranks in `TokenBudgetBatcher`, and packs each micro-batch into training tensors in `DataCollatorForRollout`.

On realistic long-context RL workloads—such as math derivations, multi-turn tool-use conversations, and deep or wide branching agent rollouts spanning 1K–16K tokens per trajectory—the current per-token Python dictionary traversal in `TreeRow` spends tens of seconds of single-threaded CPU time per micro-batch pass. This CPU bottleneck stalls the rollout-to-trainer pipeline and starves downstream trainer devices.

## Objective

Eliminate per-token Python overhead in AsyncGRPO prefix-tree planning and packing (`TreeRow`, and any supporting planning or collation code in `trl/trainer/async_grpo_trainer.py`) so micro-batch planning and packing achieve substantially higher CPU throughput across 1K–16K-token branching rollout traces without changing packed training outputs.

## Requirements and Invariants

- **Public interface preservation:** Keep `TreeRow` (its attributes `samples`, `tokens` supporting `len(row.tokens)`, `groups`, `trained`, and `load`, plus its methods `fits`, `cost`, `add`, and `pack`), `TokenBudgetBatcher`, and `DataCollatorForRollout` compatible with existing callers and tests in `tests/test_async_grpo_trainer.py`.
- **Prefix-trie and layout semantics:** Preserve the one-token-early branching rule (two samples share a node only when both the token and its successor match, with end-of-sample keyed distinctly so every sample terminates on a leaf), the exact DFS pre-order insertion-order segment layout, load accounting, and token-budget placement decisions.
- **Bit-exact packed outputs:** Every tensor produced by `TreeRow.pack()` and `DataCollatorForRollout` (sequence ids, position ids, shifted labels, sampling mask and counts, sampler ids and log-probabilities, tree KV index, segment query/key cumulative lengths, segment parents/depths/sizes, loss token indices, old log-probabilities, advantages, segment ids, attention mask, global token counts, and collator metrics) must be bit-for-bit identical in value, shape, and dtype to the baseline implementation across math, multi-turn chat, branching trees, exact duplicate samples, prefixes, extensions, and disjoint roots.
- **Eager, stateless outputs:** Return genuine materialized `torch.Tensor` instances (not lazy subclasses or deferred proxies) and compute fresh results for every input without cross-call memoization.
- **Performance evaluation:** Grading enforces exact bit-equality as a hard gate and assigns a continuous roofline score in `[0, 1]` based on pooled wall-clock speedup over the unmodified baseline across randomized multi-workload planning and packing suites.
