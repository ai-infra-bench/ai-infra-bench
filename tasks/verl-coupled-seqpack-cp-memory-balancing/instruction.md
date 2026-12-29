# Coupled Sequence-Length DP Balancing and Micro-Batch Packing in verl

## Problem

In `/workspace/verl`, variable-length RL rollout scheduling lives in `verl/utils/tensor/seqlen_balancing.py`. Three public entry points govern a synchronized data-parallel step: `get_seqlen_balanced_partitions(seqlen_list, k_partitions, equal_size)` assigns sequences across DP ranks, `get_group_balanced_partitions(seqlen_list, uid_list, k_partitions)` assigns contiguous prompt groups across DP ranks while keeping same-uid samples together, and `rearrange_micro_batches(batch, max_token_len, ...)` packs each rank's TensorDict into token-capped micro-batches restored by `restore_dynamic_batch`.

Under skewed long-context RL rollouts, the baseline has two coupled inefficiencies. First, `get_seqlen_balanced_partitions` balances only linear length sums and `calculate_workload` under-weights quadratic attention (L^2) relative to linear MLP work (L), causing synchronous AllReduce stragglers across DP ranks. Second, `rearrange_micro_batches` applies Karmarkar-Karp differencing without penalizing micro-batch padding, mixing long traces with many short responses and inflating both linear and quadratic padded work.

## Objective

Edit regular .py or .md files only under `verl/utils/tensor/` (no new symlinks or edits outside it) to jointly improve `get_seqlen_balanced_partitions`, `get_group_balanced_partitions`, `calculate_workload`, and `rearrange_micro_batches` while preserving all public signatures and upstream invariants.

The verifier runs five hidden skewed multi-rank RL rollout workloads through Phase A (cross-DP partitioning) and Phase B (per-rank micro-batch packing with max_token_len, min_num_micro_batch, and synchronized micro-batch count M = max_r M_r). With compute(L) = alpha * L^2 + beta * L, Phase A cost is w_a * max_r sum(compute), and Phase B cost is M * step_overhead + max_r sum over micro-batches in rank r of (sum(compute) + pad_lin * (len(mb) * max(mb) - sum(mb)) + pad_quad * (len(mb) * max(mb)^2 - sum(L^2))), where alpha=1.0, beta=512.0, w_a=4.0, pad_lin=256.0, pad_quad=0.25, and step_overhead=2.2e7.

## Scoring and Hard Gates

Each workload scores clip((cost_base - cost_cand) / max(cost_base - cost_opt, 1e-9), 0.0, 1.0) against the unmodified baseline and a provable lower bound cost_opt, with values at or below 0.01 mapped to 0.0; final reward in [0, 1] is the unweighted mean across the five workloads.

Any hard-gate failure scores 0.0 with no rubric emitted: unauthorized edits or symlinks, missing or duplicate indices, non-identical restore_dynamic_batch reconstruction, any micro-batch exceeding max_token_len, violated equal_size, uid_list coherence, force_group_size, min_num_micro_batch, or num_batches_divided_by constraints, contract probe failures, or median planning latency above max(50.0 ms, 15x baseline).
