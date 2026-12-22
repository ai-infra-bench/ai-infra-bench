# Support Grouped-Export 3D MoE, Standalone ETP>1, and Oversized Expert Indices in Megatron Checkpoint Sync

Running Megatron (`use_mbridge=True`) + vLLM/SGLang weight sync (`delta_export`, `delta_sharded`, `sharded_nixl`, and `vllm_sparse_nccl`) fails, corrupts weights, or deadlocks across grouped-export 3D MoE models, standalone `ETP > 1` topologies, transposed fused-expert checkpoints, and oversized (`>= 2**31` elements) tensors.

Fix all of the following contracts while keeping existing non-grouped and `< 2**31` behavior intact:

## 1. Standalone `ETP > 1` routing and grouped-export 3D MoE in `delta_export`

In `verl/workers/engine/megatron/utils/delta_export.py`:

- **Standalone `ETP > 1` (`TP=1, EP=1, ETP>1`)**: `build_export_index()` must treat `mapping.is_expert` parameters as sharded experts when `ep_size > 1`, `tp_world > 1`, or `etp_size > 1` (reading `mpu.get_expert_tensor_parallel_world_size()` with fallback `1`, plus the corresponding group/rank helpers when `etp_size > 1`). Do not let standalone `ETP > 1` experts fall through to the replicated export path where `etp_rank > 0` shards are dropped.
- **Grouped-export 3D MoE (`mapping.is_grouped_export = True`)**:
  - Extract the global expert index from `task.global_param_name` (preferring `megatron.bridge.utils.common_utils.extract_expert_number_from_param` when importable, with fallback matching for `local_experts.<id>`, `(weight|bias)<id>`, and `experts.<id>`), resolve positive `num_moe_experts` from the task module or unwrapped model config, and assert `0 <= expert_id < num_moe_experts`.
  - Promote each per-expert slice (1D bias, 2D weight, or multi-key outputs such as `gate`/`up`) into stacked `(num_experts, *slice_shape)` slot coordinates by shifting flat indices by `expert_id * slice_numel` in both `mcore_hf_delta_entry()` and cached full-shard replay (`lidx=None`). Non-grouped parameters must remain unchanged.
  - Resolve expected HF checkpoint tensor shapes from `bridge.hf_pretrained.state` without loading full tensor data when possible: when `state.source` exposes `path` and `key_to_filename_map`, read shapes via `safetensors.safe_open(...).get_slice(key).get_shape()` (walking `*.safetensors` once and caching all header shapes if `key_to_filename_map` is missing or does not contain the key), falling back to `hf_state[key].shape`.
  - Guard against invalid grouped shapes: raise `AssertionError` if the slot shape disagrees with `(num_experts, *slice_shape)` (include `"does not match slot shape"`) or if the stacked slot shape disagrees with the expected checkpoint tensor shape (include `"does not match the checkpoint tensor shape"`).
  - Derive the flat-index dtype from the global shared slot table on every rank (including zero-count and `param=None` PP placeholder rows): `torch.int32` if every slot has `< 2**31` elements, `torch.int64` if any slot has `>= 2**31` elements.

## 2. Adaptive `transpose_on_export` and axis separation for fused experts

In `verl/workers/engine/megatron/utils/delta_export.py` and `verl/workers/engine/megatron/transformer_impl.py`:

- When `mapping.is_grouped_export` and `mapping.transpose_on_export` are enabled, for any output with `ndim >= 2`, transpose the last two dimensions (`transpose(-1, -2).contiguous()`) if either no expected checkpoint shape is known or `(stacked_shape != expected and transposed_shape == expected)`.
- Exchange the adaptive transpose decision alongside the global slot table across all ranks so `param=None` PP placeholder rows agree with owner ranks.
- For transposed 2D fused-expert slices targeting `*.mlp.experts.gate_up_proj` or `*.mlp.experts.down_proj`:
  - **Sparse delta export** (`mcore_hf_delta_entry()` / `get_per_tensor_param_delta_shard()`) must keep the **native HF checkpoint axes**.
  - **Sharded HF export** (`MegatronEngine.get_per_tensor_param_hf_shard(with_indices=...)`, including cached `with_indices=False` replay) must expose **canonical `[out, in]` Linear projection axes** so `expand_fused_moe_entry()` unfuses cleanly into `gate_proj`/`up_proj` or `down_proj`.

## 3. Coalesce `ETP > 1` `RowParallel` expert shards on sharded HF export

In `verl/workers/engine/megatron/transformer_impl.py` and `verl/workers/engine/megatron/utils/delta_export.py`:

- Under `etp_size > 1`, for 2D+ column-sharded (`RowParallelMapping` or `param.partition_dim == 1`) expert parameters (`mapping.is_expert`), `MegatronEngine.get_per_tensor_param_hf_shard(with_indices=...)` must gather the local shards across `etp_group` via `torch.distributed.all_gather_into_tensor`, feed the real gathered chunks through the converter, assign ownership round-robin across ETP ranks, emit a single contiguous full-expert run on the owner rank (preserving grouped-export offsets and both `with_indices=True` and `with_indices=False`), and emit empty counts/values (`idx` empty for `with_indices=True`, `None` for `with_indices=False`) on non-owner ETP ranks.
- Sparse delta export (`mcore_hf_delta_entry()` / `get_per_tensor_param_delta_shard()`) must remain collective-free (no extra `all_gather_into_tensor`).

## 4. Grouped-export 3D MoE expansion and ETP bucket progress in `sharded_nixl`

In `verl/checkpoint_engine/sharded_nixl_layout.py` and `verl/checkpoint_engine/sharded_nixl_checkpoint_engine.py`:

- In `ShardedNixlCheckpointEngine._build_hf_layout()`, expand any 3D fused-MoE HF slots via `expand_fused_moe_entry()` into unique per-expert 2D entries so multiple expert rows sharing a stacked 3D slot name do not fail with duplicate-name errors and `owned_name_filter()` preserves per-expert EP filtering.
- Perform a single `torch.distributed.all_gather_object` only when expanded slots exist to build a deterministic, rank-identical `BucketLayout` (matching `layout.digest` across ranks). Do not add an extra `all_gather_object` for non-grouped 2D HF exports.
- In `send_weights()`, validate the raw exported HF slot keys against the cached raw slot keys (raising `RuntimeError` if they change between syncs).
- In `send_weights()` under HF shard export (both named and rank-local layouts), before advancing the iterator to the next global row (which may enter an ETP collective), flush and send `SNX` notifications for all completed buckets strictly before the last bucket of the current global row—even on ranks with no writes for that row—leaving the last bucket open for subsequent rows.

## 5. Large (`>= 2**31` elements) index handling end-to-end

- **`verl/workers/engine/utils.py`**: `_hf_entry_identity()` must choose `torch.int64` when `prod(spec.full_shape) >= 1 << 31` (and `torch.int32` otherwise) on both non-empty and empty ranks so ranks agree on the gather dtype and large offsets do not wrap.
- **`verl/checkpoint_engine/delta_checkpoint_engine.py` & `verl/checkpoint_engine/delta_sync/encode.py`**: support `pos_width` of `4` (`int32`) or `8` (`int64`) per `DeltaParam` manifest entry, selecting `8` when parameter numel `>= 1 << 31`. Account for the actual byte width in `_bucket_sliced()` and `wire_bytes`, and concatenate raw `uint8` views so one flush may mix 4-byte and 8-byte entries.
- **`verl/workers/rollout/sglang/utils/delta_loader.py`**: `_decode_one()` must honor `p.get("pos_width", 4)` (`4` -> `int32`, `8` -> `int64`, raising `ValueError` for any other width) and handle unaligned byte slices (e.g., an 8-byte entry following an odd count of 4-byte positions where `storage_offset() % width != 0`) before viewing as the integer dtype.
- **`verl/checkpoint_engine/vllm_weight_transfer.py`**: in `vllm_sparse_nccl` (`_send_sparse_weights()`), because vLLM requires `int32` positions, split any oversized (`numel >= 1 << 31`) 3D fused `*.mlp.experts.gate_up_proj` or `*.mlp.experts.down_proj` tensor into per-expert 2D Linear projections (using `hidden_size` from `engine.model_config.hf_config.text_config` or `engine.model_config.hf_config` to detect transposed checkpoint layout) for **both** seed and steady delta paths. Rebase `int64` delta indices into each projection's local coordinate space before narrowing to `int32` (handling interleaved columns on transposed `gate_up_proj`). Raise `ValueError` explicitly for unsupported oversized layouts (non-3D or non-MoE tensors, `model_type == "gpt_oss"`, missing/unmatched `hidden_size`, or any single expert projection with `>= 1 << 31` elements).
