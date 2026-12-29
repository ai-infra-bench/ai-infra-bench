# Fused CUDA MoE Top-K Gating for Arbitrary Expert Counts up to 512

In `/workspace/vllm`, the CUDA MoE routing kernels backing `vllm._custom_ops.topk_softmax` and `vllm._custom_ops.topk_sigmoid` (in `vllm._moe_C_stable_libtorch`) run the single-launch fused warp kernel only for contiguous rows whose expert count is a power of two up to 128 or selected multiples of 64 (192, 256, 320, 384, 448, 512, 576; plus 352 for sigmoid only).

Expert-pruned MoE checkpoints commonly use non-power-of-two expert counts (e.g. 12, 37, 96, 109, 144, 205, 230, 300, 500), and compiled router projections often emit 2D gating views with a padded row stride (stride(0) > num_experts, stride(1) == 1). Currently, both fall back to two kernels (moeSoftmax or moeSigmoid plus moeTopK) and allocate an intermediate float32 workspace of num_tokens * num_experts elements. Besides being 3–7x slower, that fallback also returns incorrect duplicate expert IDs when strongly negative correction biases push all biased choice scores below -1.0.

## Requirements

Implement the fix strictly in the native CUDA/C++ extension under `/workspace/vllm/csrc` (`/workspace/vllm/csrc/moe/topk_softmax_kernels.cu`; edits to `vllm/` Python files are rejected) so `topk_softmax` and `topk_sigmoid` run on a fused single-kernel path for every expert count from 1 through 512, including row-padded 2D gating tensors (stride(0) >= num_experts, stride(1) == 1):

- **Semantic parity:** Match reference softmax and sigmoid top-k routing across float32, bfloat16, and float16 logits, int32/uint32/int64 indices, renormalize True/False, routed_scaling_factor, optional `is_padding` masks (-1 on padded rows), and optional `e_score_correction_bias` (including strongly negative biases, where out-of-range columns must never win and real experts must be selected uniquely).
- **Edge cases:** Preserve lowest-expert-index tie-breaking, clamp NaN/Inf scores to finite zero with unique IDs, ignore sentinel values beyond num_experts in padded strides, and preserve the unfused fallback above 512 without a dedicated kernel.
- **Zero workspace and graph safety:** Allocate no intermediate workspace on fused paths (including on first-ever calls for new shapes), stay CUDA-graph capture/replay safe across distinct input/output buffers, and do not regress accuracy or latency on existing power-of-two and multiple-of-64 paths.

## Build and Evaluation

Rebuild offline using:

```bash
cmake --build /workspace/vllm/build -j 8 --target _moe_C_stable_libtorch
cmake --install /workspace/vllm/build --prefix /workspace/vllm --component _moe_C_stable_libtorch
```

Verify functional behavior with `pytest --noconftest tests/kernels/moe/test_fused_topk.py`.

Evaluation cleanly recompiles `csrc/` against pristine base Python and scores on a continuous [0.0, 1.0] roofline scale. Correctness (atol=1e-2, rtol=1e-2 on weights, exact indices), zero first-call workspace allocation, and non-regression on power-of-two counts are hard gates yielding 0.0 on failure. Passing submissions are scored monotonically on pooled multi-buffer CUDA-graph median efficiency relative to the live exact-size fused-kernel roofline across non-power-of-two counts (12, 37, 96, 109, 144, 205, 300, 500, contiguous and padded) and batch sizes (1, 128, 8192).
