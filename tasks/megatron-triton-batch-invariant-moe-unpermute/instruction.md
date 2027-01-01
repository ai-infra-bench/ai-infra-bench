# Fuse Batch-Invariant MoE Unpermute on GPU

When batch-invariant mode is enabled in Megatron-LM, `moe_utils.unpermute` delegates to `megatron.core.transformer.moe.batch_invariant.unpermute`, which currently evaluates the expert-parallel (EP) combine tree via a Python loop over EP ranks and top-k routing slots. Every iteration allocates intermediate fp64 tensors and records separate autograd steps, making MoE unpermutation a severe forward and backward bottleneck during training and log-probability evaluation.

Replace the slow Python loop on CUDA tensors for the dominant `probs=None` path with a fused GPU forward and backward implementation in `megatron/core/transformer/moe/batch_invariant.py` while keeping outputs and gradients strictly bitwise identical to the reference combine tree.

## Contract Requirements

- **Exact combine-tree arithmetic**: Preserve token-owned accumulation ordered by EP rank (0 .. ep_size - 1) and top-k slot (0 .. topk - 1) using `inverse_map`. Within each EP rank, accumulate `probs=None` contributions in float64 starting from +0.0 and round each rank partial to float32. Across ranks, support both collectives returned by `get_batch_invariant_collective()`: ascending float32 chaining for ordered mode and float64 accumulation followed by a single float32 rounding for multimem mode, casting the final result to the input dtype (bfloat16 or float32).
- **Bitwise backward and CUDA-graph capture**: Produce `permuted_tokens` gradients bitwise equal to the reference loop—including exact IEEE-754 zero signs (-0.0 in upstream gradients arrives as +0.0), zero gradients for unreferenced rows, non-contiguous upstream gradients, and masked-out invalid slots (row < 0 or out-of-range expert ids) without out-of-bounds reads or NaN leakage. Forward and backward must capture and replay inside a single `torch.cuda.CUDAGraph` without data-dependent control flow.
- **Batch-size and permutation invariance**: Forward outputs and per-(token, slot) gradients must remain strictly bitwise invariant under batch slicing, batch permutation, and repeated launches across arbitrary non-power-of-two token counts, hidden dimensions, top-k values, and EP sizes.
- **Preserved interfaces and fallbacks**: Keep public signatures and behavior of `batch_invariant.unpermute` and `moe_utils.unpermute` intact, including exact bitwise forward and backward (both input and routing-probability gradients) when `probs` is supplied, empty batches, 2D `(num_tokens, hidden)` `restore_shape`, and CPU tensor fallback.

On CUDA GPUs, the fused `probs=None` path should achieve substantial end-to-end forward and backward speedup over the Python loop across both collectives and dtypes while preserving strict raw-bit equality and staying within a 4608 MiB peak GPU memory budget.
