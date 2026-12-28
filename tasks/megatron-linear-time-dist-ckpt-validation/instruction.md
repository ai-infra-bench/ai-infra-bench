# Fast Global Save-Plan Validation in Megatron-LM

## Goal

Speed up coordinator-side global save-plan creation and validation in `megatron.core.dist_checkpointing.strategies.torch.MCoreSavePlanner` (NVIDIA/Megatron-LM commit `83295310e312d20d9954710f7aa4762d75cebf40`, CPU-only `torch==2.16.0+cpu`) while preserving exact verdict and output parity with PyTorch's reference `DefaultSavePlanner`.

The checkout is at `/workspace/Megatron-LM` (`PYTHONPATH=/workspace/Megatron-LM`). Only edits under `megatron/core/dist_checkpointing/` are evaluated.

## Problem

When saving distributed MoE checkpoints, the coordinator invokes `MCoreSavePlanner._create_global_plan(all_plans)`. The inherited validator sweeps along the largest tensor dimension and checks active chunk pairs. Whenever that largest axis is unsharded — common for expert-axis MoE weights, rank-specific 1D flattened ranges on a smaller axis, and heterogeneous 2D/3D irregular shard partitions — overlap detection degrades to quadratic pairwise comparisons per key.

## Contract

The verifier calls only the public `MCoreSavePlanner` methods (`_create_global_plan` and `create_global_plan`), leaving code organization inside `megatron/core/dist_checkpointing/` open.

To pass the hard gate (otherwise reward is 0.0), your planner must match `torch.distributed.checkpoint.default_planner._validate_global_plan` across 200+ randomized and adversarial plans spanning 1D–4D regular grids, 1D-irregular ranges (last or interior axis), and 2D/3D-irregular non-grid partitions, including bytes metadata, scalar tensors, single-plan partial fills (accepted), and multi-plan volume mismatches (rejected with ValueError). Duplicates, 1-element partial overlaps in any layout, out-of-bounds chunks (negative offset, negative size, or offset+size exceeding tensor size), volume gaps, and zero-size boxes strictly inside another box must raise ValueError; zero-size boxes on a boundary remain disjoint. Valid calls must return (global_plan, metadata) matching `create_default_global_save_plan`, including merged `metadata.planner_data` when `flatten_state_dict=True` and `can_run_decentralized_global_plan=False`. Do not edit outside `megatron/core/dist_checkpointing/`, add symlinks, or monkey-patch PyTorch's default planner.

## Scoring

Passing implementations are timed on a hidden 6-workload MoE suite covering regular grids (valid and tail duplicate), 1D-irregular ranges (valid and 1-element overlap), 2D-irregular partitions (valid), and 3D-irregular partitions (1-element overlap). For each workload w, the verifier measures median pristine baseline time t_base, a lower-bound median time t_floor (plan creation plus an O(N) bounds-and-volume pass without overlap checks), and candidate median time t_cand:

s_w = 0.0 if t_base / t_cand <= 1.15, else clip(log(t_base / max(t_cand, t_floor)) / log(t_base / t_floor), 0.0, 1.0)

The final reward in [0.0, 1.0] is the arithmetic mean of s_w across all 6 workloads.

## Public Sanity Check

A small CPU-only sanity harness (distinct from the hidden suite) lives at `/bench/run_public.sh`.
