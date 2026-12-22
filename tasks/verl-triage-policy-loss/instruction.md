# Task: Add TRIAGE Policy Loss for Training–Inference Mismatch

Implement an opt-in policy loss mode named `"triage"` in `verl` to stabilize PPO training when the learner policy and rollout (sampler) policy assign mismatched log-probabilities to sampled tokens. The default `"vanilla"` policy loss and existing single-argument worker hooks must remain backward-compatible.

## Requirements

### 1. Policy Loss Registry & Mini-Batch Pre-Reduction Hook

Extend `verl.trainer.ppo.core_algos` so policy losses can declare optional extra response tensors and a mini-batch preparation callback invoked once per optimizer update before micro-batch splitting:

- Add a frozen dataclass `PolicyLossSpec` with:
  - `extra_tensor_fields: tuple[str, ...] = ()`
  - `prepare_mini_batch: Callable[[TensorDict, ActorConfig, torch.distributed.ProcessGroup | None, int], dict[str, Any]] | None = None`
- Extend `register_policy_loss(name, *, extra_tensor_fields=(), prepare_mini_batch=None)` to record a `PolicyLossSpec` alongside `POLICY_LOSS_REGISTRY`.
- Add `get_policy_loss_spec(name: str) -> PolicyLossSpec`, returning a default `PolicyLossSpec()` for losses registered without a spec.
- Register `"triage"` (`compute_policy_loss_triage`) with `extra_tensor_fields=("rollout_log_probs",)` and a `prepare_mini_batch` callback (`prepare_triage_mini_batch` in `verl.trainer.ppo.triage`).

Wire the hook through the worker and loss wrapper:

- In `verl.workers.utils.losses`:
  - Add `get_ppo_batch_prepare_fn(config: ActorConfig)` returning `partial(spec.prepare_mini_batch, config=config)` when the selected `loss_mode` defines `prepare_mini_batch`, or `None` otherwise.
  - In `ppo_loss(...)`: select and pad any present tensors listed in `spec.extra_tensor_fields`, pass them (or `None` if absent) by keyword to the policy loss function, and pass any non-tensor `loss_batch_info` dict from `data` as keyword arguments when `spec.prepare_mini_batch is not None`. Do not write `num_repair_segments` into `config.global_batch_info`.
- In `verl.workers.engine_workers.TrainingWorker`:
  - Initialize `self.prepare_batch_fn = None`.
  - Update `set_loss_fn(self, loss_fn, prepare_batch_fn=None)` so existing single-argument callers keep working and passing no `prepare_batch_fn` resets it to `None`.
  - In `train_batch(self, data)`, when `self.prepare_batch_fn is not None`, invoke it with `(data, dp_group=self.engine.get_data_parallel_group(), dp_size=self.engine.get_data_parallel_size())` and attach the returned dict as non-tensor `loss_batch_info` on `data` before calling `self.engine.train_batch(...)`.
  - In `ActorRolloutRefWorker.init_model()`, pass `get_ppo_batch_prepare_fn(actor_config)` to `self.actor.set_loss_fn(...)` when non-`None`.

### 2. Metric Aggregation Preservation

Update `Metric.from_dict` in `verl.utils.logger.metric` so entries that are already `Metric` instances preserve their original object and `AggregationType`, while plain numeric values continue to be wrapped with the caller-supplied `aggregation`.

### 3. Configuration Dataclass, Defaults, and Validation

Add `TriageConfig` in `verl.workers.config.actor` (and export it from `verl.workers.config`) with the following fields and defaults:

| Field | Default |
|---|---|
| `gate_segment_size` | `64` |
| `gate_mean_gap_threshold` | `-0.15` |
| `gate_mean_gap_weight` | `0.3` |
| `gate_severe_gap_threshold` | `-0.45` |
| `gate_severe_weight` | `0.1` |
| `gate_tail_gap_threshold` | `-1.5` |
| `gate_tail_count` | `2` |
| `repair_segment_size` | `128` |
| `repair_gap_threshold` | `-0.03` |
| `repair_huber_beta` | `0.022360679775` |
| `repair_coef` | `0.015` |

Validate in `TriageConfig.__post_init__` (raising `ValueError` on violation):

- `gate_segment_size > 0`, `repair_segment_size > 0`, and `gate_tail_count > 0`.
- `gate_severe_gap_threshold < gate_mean_gap_threshold < 0`.
- `gate_tail_gap_threshold < 0`.
- `1e-8 <= gate_severe_weight <= gate_mean_gap_weight <= 1`.
- `repair_huber_beta > 0` and `repair_coef >= 0`.

Nest `triage: TriageConfig = field(default_factory=TriageConfig)` inside `PolicyLossConfig` and add the matching `triage` section (with `_target_: verl.workers.config.TriageConfig`) to `verl/trainer/config/actor/actor.yaml` and the generated PPO trainer YAMLs. When a custom `policy_loss` config sets `loss_mode="triage"` without a `triage` block, fall back to `TriageConfig()` defaults.

In `verl.trainer.utils.config.validate_config` (via `_validate_triage_config`), when `actor_rollout_ref.actor.policy_loss.loss_mode == "triage"`:

- Raise `ValueError` unless `actor_rollout_ref.rollout.calculate_log_probs` is truthy.
- If `algorithm.rollout_correction.bypass_mode` is enabled, raise `ValueError` unless both `algorithm.rollout_correction` and `actor_rollout_ref.actor.policy_loss.rollout_correction` (when set) satisfy `loss_type == "ppo_clip"` and `rollout_rs is None`.

### 4. TRIAGE Mathematical & Distributed Contract

Define the learner–sampler log-probability gap as:

$$\delta = \log \pi_\theta - \operatorname{sg}(\log \pi_{\text{rollout}})$$

No gradient may flow through `rollout_log_probs`. Raise `ValueError` in `compute_policy_loss_triage` if `rollout_log_probs is None`.

#### Segmentation

- A token position is valid when `response_mask > 0`.
- For each response row, non-overlapping segments of length `segment_size` begin at the row's **first valid response token**. Masked interior positions keep their positional index (so they do not shift later tokens into earlier segments) but do not contribute to segment sums, counts, or means.
- Ignore non-finite values (`-inf`, `inf`, `nan`) at masked positions.
- Accumulate segment statistics in at least `float32` (preserving `float64` when `delta.dtype == torch.float64`).
- Segment advantage sign is determined by the sum of detached valid token advantages inside the segment.

#### Gate Term (detached)

Provide `compute_gate_weights(delta, advantages, response_mask, config) -> (weights, gated)` in `verl.trainer.ppo.triage` under `torch.no_grad()`:

- Only segments with strictly negative advantage sum (`advantage_sum < 0`) are eligible for gating.
- Compute two segment-level candidate weights:
  - `mean_weight`: `gate_severe_weight` if `mean_gap < gate_severe_gap_threshold`, else `gate_mean_gap_weight` if `mean_gap < gate_mean_gap_threshold`, else `1.0`.
  - Let `tail_count` be the number of valid tokens in the segment with `delta < gate_tail_gap_threshold`, and `tail_fraction = min(tail_count / gate_tail_count, 1.0)`. Compute `tail_weight = (1.0 - tail_fraction) + gate_severe_weight * tail_fraction` so small values down to `1e-8` remain accurately represented in `float32`.
  - `segment_weight = min(mean_weight, tail_weight)` for negative-advantage segments, else `1.0`.
- Assign raw token weights: `segment_weight` for valid tokens with `delta < 0`, else `1.0`.
- **Per-response weight mass conservation**: rescale each response's active token weights so their sum equals the response's valid token count (i.e., mean active weight is `1.0`). Clamp the mass denominator below at `gate_severe_weight` to avoid division by zero on empty responses. Masked positions receive weight `1.0`.
- Return `(normalized_weights, raw < 1)`. Returned weights must have `requires_grad == False`.
- In `compute_policy_loss_triage`, multiply `weights` by `rollout_is_weights` (when provided) **after** Gate renormalization, then pass the combined weights to `compute_policy_loss_vanilla` with the requested `loss_agg_mode`.
- Report `actor/triage_gated_token_frac` as a `Metric` whose value is `agg_loss(gated.float(), response_mask, "token-mean", **config.global_batch_info)` with `AggregationType.SUM` when `batch_num_tokens` is set and `AggregationType.MEAN` otherwise.

#### Repair Term & Cross-DP Pre-Reduction

- Provide `count_segments(response_mask, segment_size) -> torch.Tensor` counting the total number of segments containing at least one valid token across the batch.
- In `prepare_triage_mini_batch(data, config, dp_group, dp_size)`:
  - If `repair_coef == 0`, return `{}` without performing any distributed collective.
  - Otherwise count nonempty Repair segments over `data["response_mask"]` using `repair_segment_size`, reduce across `dp_group` via `torch.distributed.all_reduce` when `dp_size > 1`, and return `{"num_repair_segments": total_count}`.
- When `repair_coef > 0`:
  - Raise `ValueError` in `compute_policy_loss_triage` if `num_repair_segments is None`.
  - Over Repair segments (`repair_segment_size`), for each segment with strictly positive advantage sum (`advantage_sum > 0`), compute the one-sided pseudo-Huber penalty:
    $$\rho(\mu) = \beta^2 \left(\sqrt{1 + \left(\frac{\max(0,\, \tau - \mu)}{\beta}\right)^2} - 1\right)$$
    where $\mu$ is the segment mean gap, $\tau$ is `repair_gap_threshold`, and $\beta$ is `repair_huber_beta`.
  - Sum penalties across all positive-advantage segments in the micro-batch and scale by `dp_size / max(num_repair_segments, 1)` so that micro-batch gradient accumulation and data-parallel gradient averaging exactly match the full-batch loss (and zero-segment batches remain finite with zero loss).
  - Add `repair_coef * repair_loss` to `pg_loss` and record `actor/triage_repair_loss` as `Metric(value=repair_loss, aggregation=AggregationType.SUM)`.
- When `repair_coef == 0`, skip the Repair computation and omit `actor/triage_repair_loss`.
