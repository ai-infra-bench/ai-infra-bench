We train long-context models with PyTorch's SDPA context parallelism:
`context_parallel` from `torch.distributed.tensor.experimental` around causal
`F.scaled_dot_product_attention` calls, followed by `context_parallel_unshard` once the
block has exited. We use the default settings. Sequence packing gives us many different
batch lengths, and some of them break.

Every length we use is a multiple of the context-parallel world size. Even so, with 4
ranks a length of 36 fails inside `context_parallel(...)` with a bare `AssertionError`,
while 32 and 40 work. With 2 ranks, 18 fails and 16 works. Very short batches, with one
token per rank, fail as well.

A second problem cost us a day of debugging. Our training loop catches exceptions and
retries the step. When an exception was raised inside a `context_parallel` block, our
buffers stayed in their sharded form afterwards, and later attention calls made outside
any context-parallel block returned wrong results.

Please fix this in the PyTorch checkout so that:

- Causal SDPA inside `context_parallel` works for every sequence length that is a
  multiple of the CP world size, in both the forward and the backward pass. After
  `context_parallel_unshard`, called once the block has exited, the attention output and
  the query, key and value gradients must match single-device attention. Check this with
  2 and 4 ranks and with different batch, head and head-dimension sizes.
- Lengths that already work keep their current behavior, including the load-balanced
  shard layout that is used by default. Some of our jobs turn load balancing off with
  `_cp_options.enable_load_balance = False`, where `_cp_options` comes from
  `torch.distributed.tensor.experimental._attention`. That choice must be respected, and
  the setting must have the same value after a `context_parallel` block as it had before
  it.
- Leaving a `context_parallel` block, whether it ends normally or by an exception, must
  restore the buffers and leave no context-parallel state behind. An exception raised in
  the block must still reach the caller.

Environment notes:

- The PyTorch checkout is at `/workspace/pytorch`. The installed PyTorch 2.12.0 binary
  loads the `torch.distributed.tensor.experimental` package from
  `/workspace/pytorch/torch/distributed/tensor/experimental`. Python changes elsewhere
  in the checkout are not picked up, and nothing needs to be rebuilt. Run Python from
  outside the checkout: inside `/workspace/pytorch`, the source `torch/` directory
  shadows the installed package and `import torch` fails.
- This machine has no GPU. Upstream SDPA context parallelism only intercepts the CUDA
  attention kernels, so we route the CPU kernel through the same ring-attention code with
  a small helper. To use it, run `sys.path.insert(0, "/opt/cp-cpu")`, then
  `import cp_cpu_ring` and `cp_cpu_ring.enable()`, after initializing the process group
  and before entering `context_parallel`. The helper calls `_templated_ring_attention`
  and `_templated_ring_attention_backward` and registers itself in the `custom_ops`
  table of `_context_parallel/_attention.py`, so those entry points must keep working.
  Our checks use float32 tensors, a `gloo` process group launched with `torchrun`, and
  this helper.
