We train with variable-length and packed batches, and we use tokamax's attention (`tokamax.dot_product_attention`) with a boolean `mask` and/or an additive `bias` that uses `-inf` to hide keys. Some query rows end up with no key they are allowed to see: padding queries, segments that are masked out in some heads, or rows that the mask and the bias hide between them. Since we started doing this, training has been unstable. We get NaN losses and gradients, and the outputs and gradients at padded positions are not what masked attention should produce. The chunked implementation also produces NaNs for some rows that do have visible keys.

We see this on CPU with `implementation="xla"` and `implementation="xla_chunked"`. We also call the ops behind them directly, `DotProductAttention` and `XlaChunkedDotProductAttention`, with our own `chunk_size`.

Please fix it so that masked attention behaves as follows, in the forward pass and in the gradients:

- A key is visible to a query row when the boolean mask allows it and its bias is not `-inf`. A row with at least one visible key must get ordinary softmax attention over its visible keys only, whatever positions its hidden keys are at.
- A row with no visible key must produce an output of zero and must contribute nothing to any gradient.
- The output and the gradients with respect to the query, key, value and bias must be finite, and must match exact mathematics element by element: `|computed - exact| <= 1e-4 + 1e-4 * |exact|`, in float32.

This must hold for both implementations and both ops, through the public function and the op classes, for any `chunk_size` (including sequence lengths that are not multiples of it), for query and key sequences of different lengths, for masks and biases that are shared across heads or given per head (and broadcast over the batch), and for grouped-query attention (fewer key/value heads than query heads, where query head `n` uses key/value head `n // (num_query_heads // num_kv_heads)`, as tokamax does now). Attention without fully hidden rows must stay as accurate as it is now. Keep the public interfaces unchanged.

The repository is at `/workspace/tokamax`, with JAX (CPU) and tokamax's dependencies installed. There is no network access and no GPU.
