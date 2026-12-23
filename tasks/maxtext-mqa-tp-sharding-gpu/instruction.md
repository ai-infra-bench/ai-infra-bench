We train and serve models with MaxText (`/workspace/maxtext`) using tensor parallelism, and we cannot use it for multi-query attention (MQA) models, where all query heads share a single K/V head. Tensor parallelism splits attention heads over the `tensor` mesh axis (`ici_tensor_parallelism`), alone or together with FSDP (`ici_fsdp_parallelism`).

What we see:

- Building an attention layer (`maxtext.layers.attentions.Attention`) with `base_num_kv_heads=1` on a mesh with `ici_tensor_parallelism=4` fails immediately with `ValueError: num_kv_heads (1) for AttentionType.GLOBAL attention layers must be divisible by 4 ...`. Pre-training (`python -m maxtext.trainers.pre_train.train ...`) of such a model fails the same way.
- Inference with `attention=dot_product` over a tensor-parallel mesh (prefill, then autoregressive decode from the KV cache) fails with JAX sharding errors such as `implies that array axis 1 is partitioned 4 times, but the dimension size is 1`. This happens even for multi-head and grouped-query attention whose K/V heads divide evenly over the tensor shards.
- The flash attention path (`AttentionOp.tpu_flash_attention`) fails for MQA too. With `attention=flash` and `use_jax_splash=True` it runs MaxText's pure-JAX splash kernel inside a `shard_map`, so it also runs on GPUs, and that is how we test it.

A single K/V head cannot be split across tensor shards. It should be replicated on every shard while the query heads keep being split. Please make MaxText support this, as follows:

1. MQA (`num_kv_heads=1`) on tensor-parallel meshes, alone or combined with FSDP, must work in every model mode: training (forward and backward), prefill, and autoregressive decode from the KV cache. That includes the int8 KV cache (`quantize_kvcache=True`, `kv_quant_dtype="int8"`, default `kv_quant_axis`). The results must match the unsharded computation of the same layer.
2. Prefill and autoregressive decode over tensor-parallel meshes must also work for multi-head and grouped-query attention whose K/V heads divide evenly over the tensor shards.
3. Flash attention (`AttentionOp.tpu_flash_attention` with `use_jax_splash=True`) must work for MQA on tensor-parallel meshes, alone or combined with FSDP, both forward and backward. It must keep working for GQA whose K/V heads divide evenly over the shards.
4. Tensor parallelism must stay real. When parameters are laid out the way MaxText's trainers do it (each parameter's logical axis annotations resolved through the config's `logical_axis_rules`), the query heads of the `query` and `out` projections stay split over `tensor`, and the embedding axis of all four projections keeps its FSDP split. Only the MQA K/V projections (`key`, `value`) may be replicated across their head axis. K/V heads that divide evenly over the tensor shards stay split as they are today.
5. Pre-training with `maxtext.trainers.pre_train.train` must give the same results on these meshes as on one device. This covers a few steps of a small MQA or GQA decoder (synthetic data, `attention=dot_product`, float32) on meshes that combine `fsdp` and `tensor`. The per-step loss, raw gradient norm and parameter norm must match the single-device run with the same global batch.
6. Grouped-query attention whose K/V heads do not divide evenly over the shards (for example 8 query heads and 2 K/V heads with `ici_tensor_parallelism=4`) must still be refused, because each shard would pair its query heads with the wrong K/V heads. Refuse it in both of these places:
   - when the `Attention` layer is constructed, in every model mode (`train`, `prefill`, `autoregressive`);
   - in flash attention.

   In both places, raise a plain `ValueError` whose message states the K/V head count and the number of shards. A JAX/XLA sharding error or a silently computed output does not count.
7. Keep public interfaces unchanged: config keys, the constructors and call signatures of `Attention` and `AttentionOp`, and the attention parameters (`query`, `key`, `value` and `out` kernels, with their current shapes).

Precision we check with float32 and `matmul_precision="highest"`:

- **`dot_product` outputs and gradients:** must match an exact computation to a relative error of 1e-4. The absolute tolerance is 1e-5 of the largest output magnitude for outputs, and 2e-5 of the largest gradient magnitude for gradients.
- **bfloat16 activations with the int8 KV cache:** within 5% of the largest output magnitude.
- **Flash attention:** the kernel uses bfloat16 logits, so it is checked by relative L2 error: 2e-2 for outputs and 5e-2 for gradients.
- **Pre-training metrics:** within a relative error of 1e-4.

The machine has four NVIDIA A100 GPUs, and JAX with CUDA support is installed. Meshes span the GPUs (one device per GPU, so a single-device run uses one GPU). Matmuls run at full float32 precision, with no TF32. There is no network access. MaxText's dependencies are installed and `DECOUPLE_GCLOUD=TRUE` is set, so use `src/maxtext/configs/decoupled_base_test.yml` as the base config.
