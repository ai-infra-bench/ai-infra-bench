# Support Multi-Label Top-K Queries in verl's Triton Fused Linear Cross-Entropy Kernel

## Context

In `verl/utils/kernel/linear_cross_entropy.py` and `verl/utils/kernel/kernels.py`, verl implements a Triton fused linear cross-entropy (FLCE) operator that computes full-vocabulary-normalized token log probabilities and per-token Shannon entropy directly from hidden states and the language-model output weight matrix without materializing the full [N, V] logits tensor.

Currently, calling `linear_cross_entropy(..., impl_backend="triton")` only supports one target token ID per hidden row and raises a `ValueError` when given multi-label queries. As a result, distillation and score-centering workflows that query a policy token alongside auxiliary top-k candidate token IDs per row cannot use the Triton backend on CUDA.

## Requirements

Extend verl's CUDA Triton fused linear cross-entropy operator to support multi-label top-k queries end to end across forward and backward passes:

- Accept multi-label `labels` tensors in `linear_cross_entropy(..., impl_backend="triton")`, `LinearCrossEntropy`, `efficient_entropy_forward`, and `efficient_entropy_backward` when `labels` has the same rank and leading shape as `hidden` (shape (*hidden.shape[:-1], K) with positive query count K, int64 dtype, and reduction="none"). Return float32 log probabilities of shape (*hidden.shape[:-1], K) and float32 per-row entropy of shape hidden.shape[:-1].
- Normalize every queried token log probability against the full vocabulary with temperature scaling (logits / temperature), and compute full-vocabulary Shannon entropy per hidden row independent of the queried subset. Handle both single-device and tensor-parallel vocabulary-sharded paths (`dist_process_group`), boundary token IDs (0 and V - 1), and arbitrary K values including K = 1 and larger K spanning multiple vocabulary tiles.
- Implement exact backward gradient propagation for `d_hidden` and `d_weight` under selected-log-probability gradients, entropy gradients, and combined gradients across the implemented `BackwardEnum` modes (`_Split_Dlogits_N`, `_Total_Fuse_MN`, `_Total_Separate`). Repeated token IDs within the same row must each retain their individual upstream gradient contribution to both the matched vocabulary entry and the shared softmax normalization term.
- Preserve existing single-label behavior for reductions none, sum, and mean (including non-contiguous label views), preserve rejection of invalid inputs (zero query count, non-int64 multi-label IDs, non-none reductions on multi-label queries, mismatched shapes, and single-label-only backends), and ensure the fused model adapters in `verl/models/transformers/` work with `topk_labels` under the Triton backend.
- Avoid materializing the full [N, V] logits or d_logits matrix on large vocabularies (128k-152k tokens) in the default chunked backward path. Once all numerical parity, duplicate-target gradient, single-label non-regression, and memory bounds pass, forward-plus-backward latency across multi-label workloads is scored continuously against the physical hardware roofline.
