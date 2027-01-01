# Sparse Indexed Attention Kernel for AsyncGRPO Tree Packing

## Context

In `trl/trainer/async_grpo_trainer.py`, tree packing routes packed prefix-tree batches through `tree_attention` (`TREE_ATTENTION = "tree_fa3"`). For models with indexed attention layers (layer type `"indexed_attention"`), the trainer currently falls back to PyTorch SDPA with an explicit all-ones attention mask and globally disables cuDNN SDPA.

Under masked SDPA, attention compute and mask memory scale quadratically with the packed sequence length, even though each query attends to only a bounded set of selected key positions supplied via `indices`.

## Requirements

Implement a Triton sparse gathered-key attention operator with full forward and backward autograd support and wire it into the AsyncGRPO tree-attention path:

- Create `trl/kernels/sparse_attention.py` exposing `sparse_attention(query, key, value, indices, scaling)`. Accept query of shape (1, query_heads, tokens, head_dim), key and value of shape (1, key_value_heads, tokens, head_dim) supporting both MHA and GQA where query_heads is a multiple of key_value_heads, integer key positions indices of shape (1, tokens, keys) containing valid positions in [0, tokens) or -1 for absent slots in arbitrary order, and float softmax scale scaling.
- Return a standard `torch.Tensor` of shape (1, tokens, query_heads, head_dim) matching query dtype and device, with full autograd backward gradients (dQ, dK, dV) across bfloat16 and float32, head dimensions including 64, 128, and 256, strided input views, and arbitrary token counts and key widths (including non-multiples of kernel tile sizes).
- Handle edge cases cleanly: queries whose index row contains only -1 must output exact zeros and receive zero dQ gradient with finite dK and dV gradients; batches with query.shape[0] != 1 must raise `ValueError`.
- Gather only each query's indexed keys without materializing a dense [tokens, tokens] score or mask tensor, keeping total process peak GPU memory sub-quadratic on long packed rows (well under 3.1 GiB on a 24,576-token packed row with 1,024 keys per query).
- Update `trl/trainer/async_grpo_trainer.py`: extend `tree_attention` to accept `indices=None` and, when indices are provided, cast query, key, and value to the target dtype (`get_target_dtype(query, module) or query.dtype`) and return `(sparse_attention(query, key, value, indices, scaling), None)` without calling `_flash_attn()`, preserving the dense FlashAttention path when indices are omitted.
- Always configure models with `TREE_ATTENTION` in `AsyncGRPOTrainer`, removing the indexed-attention SDPA fallback, explicit all-ones attention mask workaround, and global cuDNN SDPA disable. For models with `"indexed_attention"` layers, wrap the modeling module's `build_attention_mask_from_topk` so it returns `None` when `config._attn_implementation == TREE_ATTENTION` and delegates to the original builder otherwise.

## Verification

Forward outputs and gradients (dQ, dK, dV) must match an FP64 masked SDPA reference across GQA and MHA shapes, bfloat16 and float32, zero-key rows, non-tile-aligned widths, and `tree_attention` dispatch. Once correctness, trainer integration, and sub-quadratic peak VRAM checks pass, combined forward and backward latency across distinct randomized tree-packed workloads is scored continuously from the masked SDPA baseline toward the hardware attention roofline.
