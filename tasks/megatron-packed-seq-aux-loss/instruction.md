I am training a Megatron Core MoE model with sequence-level load balancing
(`seq_aux_loss`). When I compact several different-length examples into a
single THD training batch, the router's auxiliary loss and gradients can
change even though the logical examples and valid tokens are identical.
Alignment padding can also be present between examples.

Fix this so each logical sequence contributes its own load-balancing loss and
the result is averaged over logical sequences. Exclude physical padding from
expert counts, score sums, and valid-token denominators. For the same logical
batch, the auxiliary loss, valid-token gradients, and router parameter update
must agree with computing the loss separately for each sequence.

Cover eager execution with static context parallelism, including CP=2, and
tensor parallelism with sequence parallelism, including TP=2 and CP=2 running
together on four GPUs. Support both zigzag and contiguous CP token layouts
when the MoE layer receives tokens in those layouts. Logical token ownership
must follow the rank-local layout even when a rank has no valid tokens for a
particular sequence.

When `tokens_per_sample` is set, each fixed-width training sample is one
logical sequence for the auxiliary loss, even if the attention boundaries
split that sample into multiple documents. The width refers to the original
sample before CP alignment and sharding. The same minibatch can also arrive
unpacked, with one sample per batch column. Both forms must agree even when
the layer's padding mask leaves different numbers of valid tokens in each
sample. Omit globally empty samples from the average (at least one sample
is nonempty). Masked positions must receive zero auxiliary gradient. Preserve
the input layout at the layer output.

The checkout is `/workspace/Megatron-LM`. Small generated batches are enough to
reproduce the behavior. CUDA graph capture, dynamic context parallelism,
and enabling training MLP chunking for this combination are outside this task.
