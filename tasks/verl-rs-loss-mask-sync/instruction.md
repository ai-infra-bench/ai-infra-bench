# Fix V1 Trainer Token-Mean Loss Scaling and Zero-Token NaNs Under Decoupled Rejection Sampling

## Observable Problem

In the V1 PPO trainer (`/workspace/verl`), enabling decoupled rollout rejection sampling produces two observable training failures:

1. **Systematic under-scaling of `"token-mean"` policy loss and gradients**:
   - When decoupled rejection sampling filters out off-policy tokens during training, those rejected tokens are excluded from the policy loss numerator, yet downstream training engines still count them in the global token denominator used for `"token-mean"` loss normalization.
   - As a result, both the reported `"token-mean"` loss and the backpropagated per-token gradients are scaled down whenever any tokens in a batch are rejected.

2. **Non-finite (`NaN`) loss and gradients on fully rejected batches**:
   - Once rejected tokens are properly excluded from the global token denominator, an optimizer mini-batch whose tokens are all rejected by rejection sampling has zero kept tokens.
   - Under `"token-mean"` loss aggregation, zero kept tokens currently yields `NaN` loss and non-finite gradients instead of a finite `0.0` loss with finite zero gradients.

## Expected Behavior

Fix the V1 trainer and `"token-mean"` loss aggregation so that all of the following observable behaviors hold:

1. **Accurate downstream token denominator under active decoupled rejection sampling**:
   - When decoupled rejection sampling is active, the per-token training mask persisted for downstream engines must reflect the rejection-sampled post-filter mask (even when sequences initially carried different pre-filter masking), so downstream engines derive the exact kept-token count.
   - Persisted masks must preserve variable-length / jagged nested sequence layouts and exact sequence offsets.

2. **No unintended changes outside active decoupled rejection sampling**:
   - When decoupled rejection sampling is not active, existing per-token training masks persisted for downstream engines must remain untouched.

3. **Safe, traceable zero-token handling in `"token-mean"` loss aggregation**:
   - When zero tokens are kept in `"token-mean"` mode — whether the global token count is passed explicitly as a Python numeric zero, passed as a zero-valued PyTorch tensor, or inferred from an all-zero mask — loss aggregation must return a finite scalar `0.0` and backpropagate finite zero gradients.
   - Tensor-valued token counts must remain compatible with PyTorch tensor/FX tracing (avoiding graph breaks on tensor values).
   - Positive token counts, data-parallel argument validation and scaling, and all other loss aggregation modes must retain their existing semantics.

## Environment Notes

- The repository checkout is located at `/workspace/verl` in an offline CPU environment with `pytest` and all required Python dependencies preinstalled.
