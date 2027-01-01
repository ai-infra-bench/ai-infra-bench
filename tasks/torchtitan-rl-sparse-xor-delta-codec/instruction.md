# Sparse XOR Delta Record Codec for TorchTitan RL Transport

## Goal

Add sparse 2-byte-word XOR delta encoding and decoding to TorchTitan's RL model state dict transport layer (base commit `b48186b0622cd222a4f1f96322f3867f5dcabf28` in `/workspace/torchtitan`) so trainers transmit only changed words and generators reconstruct updated weights losslessly without buffering full dense updates.

## Public Contract

Export `StagingCopy` from `torchtitan.rl.transport.model_state_dict` as a NamedTuple with fields `key`, `local_index`, `byte_offset`, and `view` describing each trainer-local slice copied into the staging buffer.

Export `DeltaRecordCodec` and `SparseXorRecordCodec` from `torchtitan.rl.transport.model_state_dict_delta_encoding`. DeltaRecordCodec is an abstract Configurable base defining a nested Batch protocol (keys property and on_device(device) returning an in-place updater `(key, tensor) -> None`). SparseXorRecordCodec accepts Config(capacity_divisor=16) with capacity_divisor >= 1.

- `register_trainer(staging, pieces, *, allocate) -> int` sets up trainer diff state over the flat uint8 staging buffer using allocate(numel, dtype=...) for owning buffers and returns the send byte budget.
- `async encode(local_tensors, *, executor, compress=None, stream=None)` diffs staged pieces against local_tensors (synchronizing stream when provided), updates staging to the new values even on overflow, and returns None on overflow or an iterator of (byte_offset, payload) (after compress if given) for changed pieces and None for unchanged pieces.
- `receive_capacity_nbytes(pieces) -> int` returns the receive byte budget for (key, byte_offset, nbytes) tuples.
- `decode(records, *, executor, allocate, decompress=None) -> dict[int, Batch]` decodes (group, key, byte_offset, payload) entries across arbitrary piece orders, multi-piece keys, and load groups into owning per-group batches safe after receive buffers are reused or zeroed.

## Correctness and Memory Invariants

- Round-trips must be bit-exact on raw bytes (including -0.0, subnormals, NaN payloads, bf16, fp16, fp32, and int16) across multi-window piece spans, unchanged-piece omission, compression hooks, and receive-buffer reuse.
- Raise ValueError for partial 2-byte words (odd offset or byte length) in both register_trainer and receive_capacity_nbytes, mixed-device local_tensors in encode, and capacity_divisor < 1.
- Return None from encode when any window exceeds 1 / capacity_divisor changed 16-bit words while still updating staging to the new values.
- Use bounded windowed scratch respecting capacity_divisor rather than allocating full-staging scratch buffers.

## Scoring

Evaluation runs on CPU over randomized seeded RL weight-update workloads covering sparse updates, clustered low-ULP updates, mostly-unchanged multi-group shards, and heterogeneous fp32/bf16 tensors. Any hard-gate failure scores `0.0`. Passing solutions score the mean across workloads of `sqrt(wire_eff * speed_eff)` in `[0.0, 1.0]`, where wire_eff is the ratio of the zero-order Shannon entropy floor of the true changed-word (gap, xor) stream to total emitted wire bytes, and speed_eff is the ratio of a single-thread reference sparse-diff scan latency on the same CPU to end-to-end encode/decode/apply latency.
