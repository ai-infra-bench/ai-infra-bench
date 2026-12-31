# Support Score Centering for Bypass-Mode PPO-Clip Loss in verl

## Problem

In `verl`, `score_centering=True` under bypass rollout correction (`bypass_mode=True`) currently only supports `loss_type="reinforce"`. Enabling score centering with `loss_type="ppo_clip"` is rejected by configuration validation, and the bypass PPO-clip policy loss path neither applies score centering nor reports `actor/sc_correction`.

## Requirements

Extend score centering to bypass-mode PPO-clip loss end to end while preserving existing `reinforce` score-centering behavior:

- **Configuration and preset**: Allow `score_centering=True` with `bypass_mode=True`, `loss_type="ppo_clip"`, `rollout_rs=None`, and `loss_mode="bypass_mode"`, and expose `RolloutCorrectionConfig.bypass_ppo_clip_sc()`. Reject non-bypass loss modes, non-null `rollout_rs`, unsupported `loss_type`, and mismatched algorithm/actor rollout-correction settings with `ValueError` during dataclass and trainer validation.
- **PPO-clip score centering**: Center the bypass PPO-clip policy gradient using each token's advantage sign and effective clipping rules—asymmetric lower/upper clip bounds (falling back to `clip_ratio` when unset), dual clipping, and exact gradient/subgradient boundary agreement with the clipped objective—across complete-support and trainer-tail proxy paths.
- **Loss integration and isolation**: Apply the centering correction in bypass PPO-clip loss and report `actor/sc_correction`. Preserve on-policy unbiasedness (zero shift in loss and gradients when trainer and sampler agree) and keep decoupled (`vanilla`) PPO-clip isolated from score centering.
- **Packed and parallel batches**: Align per-response-token advantages across packed jagged (`thd`) batches, static length-bucket padding, precomputed top-k log-probs, and Ulysses sequence parallelism.

## Verification

CPU-only offline workspace; existing CPU score-centering `pytest` tests can be used for local regression checks.
