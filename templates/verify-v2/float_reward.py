#!/usr/bin/env python3
"""Gate CR-compliant continuous [0, 1] rubric & atomic reward engine (v2).

Provides:
- Atomic mode-0644 dual reward publishing (`reward.txt`, `rubric.json`, and
  Harbor-compatible flat `reward.json` written last).
- Built-in hard-gate zeroing (`publish_gated_reward`, `write_rubric_reward_atomic`):
  any failed hard gate atomically writes `0.0` and unlinks `rubric.json`.
- Multi-axis multiplicative coupling helpers (`coupled_min_floor_score`,
  `coupled_geometric_score`) forbidding uncoupled linear trade-off sums.
- Physically grounded bounded roofline curves (`roofline_linear`,
  `roofline_log_bounded`) with an anti-double-concave guard (`gamma >= 1.0`
  and `assert_no_double_concavity`).
- Cross-hardware anchor normalization (`HardwareAnchor`,
  `compute_hardware_anchored_efficiency`).
- Deterministic `rubric.json` reconciliation asserting `|sum - reward| <= 1e-6`.
"""

from __future__ import annotations

from contextlib import ExitStack
import json
import math
import os
from pathlib import Path
import re
import tempfile
from typing import Any, Mapping, Sequence

# Disallow '.' inside individual key segments so `rubric.<path>` flattening is
# strictly bijective with the structured nested tree in `rubric.json`.
_RUBRIC_KEY_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]*$")

RUBRIC_SUM_TOLERANCE = 1e-6
_CONCAVE_TRANSFORM_NAMES: frozenset[str] = frozenset({
    "log",
    "log2",
    "log10",
    "log1p",
    "sqrt",
    "cbrt",
    "pow_lt_1",
    "concave",
    "atan",
    "tanh",
})


class HardwareAnchor:
    """Immutable cross-hardware performance anchor normalizing baseline and roofline."""

    __slots__ = (
        "hardware_id",
        "baseline_metric",
        "roofline_metric",
        "higher_is_better",
        "metric_unit",
    )

    def __init__(
        self,
        hardware_id: str,
        baseline_metric: float,
        roofline_metric: float,
        *,
        higher_is_better: bool = True,
        metric_unit: str = "",
    ) -> None:
        if not isinstance(hardware_id, str) or not hardware_id.strip():
            raise ValueError("hardware_id must be a non-empty string")
        b = _validate_finite_number(baseline_metric, "baseline_metric")
        r = _validate_finite_number(roofline_metric, "roofline_metric")
        if higher_is_better and r <= b:
            raise ValueError(
                f"roofline_metric ({r}) must be > baseline_metric ({b}) when higher_is_better=True"
            )
        if not higher_is_better and r >= b:
            raise ValueError(
                f"roofline_metric ({r}) must be < baseline_metric ({b}) when higher_is_better=False"
            )
        object.__setattr__(self, "hardware_id", hardware_id)
        object.__setattr__(self, "baseline_metric", b)
        object.__setattr__(self, "roofline_metric", r)
        object.__setattr__(self, "higher_is_better", bool(higher_is_better))
        object.__setattr__(self, "metric_unit", str(metric_unit))

    def __setattr__(self, name: str, value: Any) -> None:
        raise AttributeError("HardwareAnchor is immutable")

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, HardwareAnchor):
            return NotImplemented
        return (
            self.hardware_id == other.hardware_id
            and self.baseline_metric == other.baseline_metric
            and self.roofline_metric == other.roofline_metric
            and self.higher_is_better == other.higher_is_better
            and self.metric_unit == other.metric_unit
        )

    def __repr__(self) -> str:
        return (
            f"HardwareAnchor(hardware_id={self.hardware_id!r}, "
            f"baseline_metric={self.baseline_metric!r}, "
            f"roofline_metric={self.roofline_metric!r}, "
            f"higher_is_better={self.higher_is_better!r}, "
            f"metric_unit={self.metric_unit!r})"
        )


def _validate_finite_number(value: Any, label: str) -> float:
    if type(value) not in (int, float):
        raise ValueError(f"{label} must be an int or float (not bool/str), got {value!r}")
    try:
        num = float(value)
    except OverflowError as exc:
        raise ValueError(f"{label} overflows IEEE-754 float: {value!r}") from exc
    if not math.isfinite(num):
        raise ValueError(f"{label} must be finite (no NaN/Inf), got {value!r}")
    return 0.0 if num == 0.0 else num


def validate_float_reward(value: Any) -> float:
    """Validate and normalize a continuous float reward to a finite float in [0.0, 1.0]."""
    score = _validate_finite_number(value, "float reward")
    if not (0.0 <= score <= 1.0):
        raise ValueError(f"float reward must be in [0.0, 1.0], got {value!r}")
    return 0.0 if score == 0.0 else score


def _validate_rubric_mapping(
    mapping: Mapping[str, Any],
    *,
    prefix: str,
    flat: dict[str, float],
) -> dict[str, Any]:
    if not isinstance(mapping, Mapping) or not mapping:
        raise ValueError("rubric must be a non-empty mapping of finite numeric sub-scores")
    normalized: dict[str, Any] = {}
    for raw_key, raw_val in mapping.items():
        if not isinstance(raw_key, str) or not _RUBRIC_KEY_RE.fullmatch(raw_key):
            raise ValueError(
                f"rubric key segment must match {_RUBRIC_KEY_RE.pattern} (no '.'), got {raw_key!r}"
            )
        if not prefix and raw_key == "reward":
            raise ValueError("rubric key 'reward' is reserved")
        flat_key = f"{prefix}.{raw_key}" if prefix else f"rubric.{raw_key}"
        if isinstance(raw_val, Mapping):
            normalized[raw_key] = _validate_rubric_mapping(
                raw_val, prefix=flat_key, flat=flat
            )
        else:
            score = validate_float_reward(raw_val)
            if flat_key in flat:
                raise ValueError(f"duplicate flattened rubric key: {flat_key!r}")
            normalized[raw_key] = score
            flat[flat_key] = score
    return normalized


def validate_rubric(rubric: Mapping[str, Any]) -> tuple[dict[str, Any], dict[str, float]]:
    """Validate structured rubric sub-scores and return `(normalized_tree, flat_harbor_map)`.

    Every leaf must be a finite, non-boolean number in `[0.0, 1.0]`. Key segments
    cannot contain '.', ensuring the flattened `rubric.<path>` keys in
    `reward.json` correspond bijectively to the nested tree in `rubric.json`.
    """
    flat: dict[str, float] = {}
    normalized = _validate_rubric_mapping(rubric, prefix="", flat=flat)
    if not flat:
        raise ValueError("rubric must contain at least one numeric sub-score")
    json.dumps(normalized, allow_nan=False)
    return normalized, flat


def _validate_axes_and_weights(
    axes: Mapping[str, float],
    weights: Mapping[str, float] | None,
) -> tuple[dict[str, float], dict[str, float]]:
    if not isinstance(axes, Mapping) or len(axes) < 2:
        raise ValueError("multi-axis coupling requires at least 2 axes")
    norm_axes = {k: validate_float_reward(v) for k, v in axes.items()}
    if weights is None:
        w = 1.0 / len(norm_axes)
        return norm_axes, {k: w for k in norm_axes}
    if set(weights.keys()) != set(norm_axes.keys()):
        raise ValueError(
            f"weights keys {sorted(weights)} must exactly match axes keys {sorted(norm_axes)}"
        )
    norm_weights: dict[str, float] = {}
    for k, raw_w in weights.items():
        wv = _validate_finite_number(raw_w, f"weight[{k!r}]")
        if wv <= 0.0:
            raise ValueError(f"weight[{k!r}] must be strictly positive, got {wv}")
        norm_weights[k] = wv
    w_sum = math.fsum(norm_weights.values())
    if abs(w_sum - 1.0) > RUBRIC_SUM_TOLERANCE:
        raise ValueError(f"weights must sum to 1.0 (within {RUBRIC_SUM_TOLERANCE}), got {w_sum}")
    return norm_axes, norm_weights


def coupled_min_floor_score(
    axes: Mapping[str, float],
    *,
    weights: Mapping[str, float] | None = None,
    floor_power: float = 1.0,
) -> float:
    """Multiplicative min-floor coupling across >= 2 orthogonal axes in [0, 1].

    Prevents linear trade-off gaming where excelling on one axis compensates for
    collapsing another axis to zero:
    - When `weights is None`: returns `min(axes) ** floor_power`.
    - When `weights` is provided: returns `(min(axes) ** floor_power) * sum(w_i * v_i)`.
    - Always returns `0.0` if any axis is `0.0`, and `1.0` iff all axes are `1.0`.
    - Enforces `floor_power >= 1.0` (preventing concave distortion).
    """
    fp = _validate_finite_number(floor_power, "floor_power")
    if fp < 1.0:
        raise ValueError(f"floor_power must be >= 1.0 to avoid concave inflation, got {fp}")
    norm_axes, norm_weights = _validate_axes_and_weights(axes, weights)
    min_val = min(norm_axes.values())
    if min_val == 0.0:
        return 0.0
    floor_factor = min_val ** fp
    if weights is None:
        return validate_float_reward(min(1.0, max(0.0, floor_factor)))
    weighted_avg = math.fsum(norm_weights[k] * norm_axes[k] for k in norm_axes)
    return validate_float_reward(min(1.0, max(0.0, floor_factor * weighted_avg)))


def coupled_geometric_score(
    axes: Mapping[str, float],
    *,
    weights: Mapping[str, float] | None = None,
) -> float:
    """Weighted geometric mean across >= 2 orthogonal axes in [0, 1].

    Computes `prod(v_i ** w_i)` where `sum(w_i) == 1.0`. Strictly yields `0.0`
    whenever any axis is `0.0`, preventing uncoupled linear trade-off gaming.
    """
    norm_axes, norm_weights = _validate_axes_and_weights(axes, weights)
    if any(v == 0.0 for v in norm_axes.values()):
        return 0.0
    log_sum = math.fsum(norm_weights[k] * math.log(norm_axes[k]) for k in norm_axes)
    score = math.exp(log_sum)
    return validate_float_reward(min(1.0, max(0.0, score)))


def assert_no_double_concavity(transforms: Sequence[str]) -> None:
    """Reject pipelines stacking more than one concave curve transform."""
    concave_hits = [
        t for t in transforms if str(t).strip().lower() in _CONCAVE_TRANSFORM_NAMES
    ]
    if len(concave_hits) > 1:
        raise ValueError(
            f"anti-double-concave guard: stacking multiple concave transforms "
            f"{concave_hits!r} inflates near-baseline scores and compresses headroom"
        )


def roofline_linear(
    measured: float,
    baseline: float,
    ceiling: float,
    *,
    higher_is_better: bool = True,
) -> float:
    """Physically grounded linear roofline mapping `[baseline, ceiling] -> [0.0, 1.0]`."""
    m = _validate_finite_number(measured, "measured")
    b = _validate_finite_number(baseline, "baseline")
    c = _validate_finite_number(ceiling, "ceiling")
    if higher_is_better:
        if c <= b:
            raise ValueError(f"ceiling ({c}) must be > baseline ({b}) when higher_is_better=True")
        raw = (m - b) / (c - b)
    else:
        if c >= b:
            raise ValueError(f"ceiling ({c}) must be < baseline ({b}) when higher_is_better=False")
        raw = (b - m) / (b - c)
    return validate_float_reward(min(1.0, max(0.0, raw)))


def roofline_log_bounded(
    measured: float,
    baseline: float,
    ceiling: float,
    *,
    higher_is_better: bool = True,
    gamma: float = 1.0,
) -> float:
    """Bounded logarithmic roofline curve with mandatory anti-double-concave guard.

    Maps positive physical metrics between `baseline` (`0.0`) and `ceiling` (`1.0`):
    - `higher_is_better=True` (`0 < baseline < ceiling`):
      `raw = log(measured / baseline) / log(ceiling / baseline)`
    - `higher_is_better=False` (`0 < ceiling < baseline`):
      `raw = log(baseline / measured) / log(baseline / ceiling)`
    - Anti-double-concave guard: `gamma` MUST be `>= 1.0` (applying `gamma < 1.0`
      such as `sqrt(log(...))` stacks a second concave transform and is rejected).
    """
    m = _validate_finite_number(measured, "measured")
    b = _validate_finite_number(baseline, "baseline")
    c = _validate_finite_number(ceiling, "ceiling")
    g = _validate_finite_number(gamma, "gamma")
    if g < 1.0:
        raise ValueError(
            f"anti-double-concave guard: roofline_log_bounded forbids gamma < 1.0 (got {g})"
        )
    if m <= 0.0 or b <= 0.0 or c <= 0.0:
        raise ValueError(
            f"roofline_log_bounded requires strictly positive metrics "
            f"(measured={m}, baseline={b}, ceiling={c})"
        )
    if higher_is_better:
        if c <= b:
            raise ValueError(f"ceiling ({c}) must be > baseline ({b}) when higher_is_better=True")
        if m <= b:
            return 0.0
        if m >= c:
            return 1.0
        raw = math.log(m / b) / math.log(c / b)
    else:
        if c >= b:
            raise ValueError(f"ceiling ({c}) must be < baseline ({b}) when higher_is_better=False")
        if m >= b:
            return 0.0
        if m <= c:
            return 1.0
        raw = math.log(b / m) / math.log(b / c)
    clamped = min(1.0, max(0.0, raw))
    shaped = clamped ** g if g > 1.0 else clamped
    return validate_float_reward(min(1.0, max(0.0, shaped)))


def compute_hardware_anchored_efficiency(
    measured: float,
    anchor: HardwareAnchor,
    *,
    curve: str = "linear",
    gamma: float = 1.0,
) -> dict[str, Any]:
    """Normalize a raw physical metric against a `HardwareAnchor` into `[0.0, 1.0]`."""
    m = _validate_finite_number(measured, "measured")
    if curve == "linear":
        score = roofline_linear(
            m,
            anchor.baseline_metric,
            anchor.roofline_metric,
            higher_is_better=anchor.higher_is_better,
        )
    elif curve == "log":
        score = roofline_log_bounded(
            m,
            anchor.baseline_metric,
            anchor.roofline_metric,
            higher_is_better=anchor.higher_is_better,
            gamma=gamma,
        )
    else:
        raise ValueError(f"unsupported roofline curve {curve!r}; expected 'linear' or 'log'")

    speedup_vs_baseline = (
        (m / anchor.baseline_metric)
        if anchor.higher_is_better
        else (anchor.baseline_metric / m if m > 0 else 0.0)
    )
    roofline_fraction = (
        (m / anchor.roofline_metric)
        if anchor.higher_is_better
        else (anchor.roofline_metric / m if m > 0 else 0.0)
    )
    return {
        "hardware_id": anchor.hardware_id,
        "metric_unit": anchor.metric_unit,
        "measured": m,
        "baseline_metric": anchor.baseline_metric,
        "roofline_metric": anchor.roofline_metric,
        "curve": curve,
        "speedup_vs_baseline": speedup_vs_baseline,
        "roofline_fraction": roofline_fraction,
        "score": score,
    }


def evaluate_hard_gates(hard_gates: Mapping[str, Any]) -> tuple[bool, list[str]]:
    """Evaluate mandatory boolean hard gates; returns `(all_passed, failed_gate_names)`."""
    if not isinstance(hard_gates, Mapping) or not hard_gates:
        raise ValueError("hard_gates must be a non-empty mapping of gate_name -> bool")
    failed: list[str] = []
    for name, val in hard_gates.items():
        if not isinstance(name, str) or not name.strip():
            raise ValueError(f"invalid hard gate name: {name!r}")
        if type(val) is not bool:
            raise ValueError(f"hard gate {name!r} must be a strict bool, got {val!r}")
        if not val:
            failed.append(name)
    return (not failed), failed


def write_float_reward_atomic(
    reward_path: Path,
    value: int | float,
    *,
    also_write_json: bool = True,
    rubric: Mapping[str, Any] | None = None,
) -> float:
    """Atomically publish a finite `[0.0, 1.0]` float reward as mode 0644.

    Writes `reward.txt` (`repr(score) + "\\n"`) first, optional structured
    `rubric.json` (`{"reward": score, "rubric": {...}}\\n`) second (or removes
    any stale `rubric.json` when `rubric is None`), and `reward.json` last,
    because Harbor 0.22+ gives `reward.json` precedence over `reward.txt`.
    """
    score = validate_float_reward(value)
    normalized_rubric: dict[str, Any] | None = None
    flat_rubric: dict[str, float] = {}
    if rubric is not None:
        normalized_rubric, flat_rubric = validate_rubric(rubric)

    target = Path(reward_path)
    json_target = target.with_name("reward.json")
    rubric_target = target.with_name("rubric.json")
    if also_write_json and target == json_target:
        raise ValueError("text reward path must differ from reward.json")
    if target == rubric_target:
        raise ValueError("text reward path must differ from rubric.json")
    target.parent.mkdir(parents=True, exist_ok=True)

    payloads: list[tuple[Path, str]] = [(target, f"{repr(score)}\n")]
    if normalized_rubric is not None:
        rubric_payload = {"reward": score, "rubric": normalized_rubric}
        payloads.append(
            (rubric_target, json.dumps(rubric_payload, sort_keys=True, allow_nan=False) + "\n")
        )
    if also_write_json:
        reward_payload: dict[str, float] = {"reward": score, **flat_rubric}
        payloads.append(
            (json_target, json.dumps(reward_payload, sort_keys=True, allow_nan=False) + "\n")
        )

    with ExitStack() as cleanup:
        prepared: list[tuple[str, Path]] = []
        for path, payload in payloads:
            fd, tmp_name = tempfile.mkstemp(prefix=".reward.", dir=target.parent)
            cleanup.callback(Path(tmp_name).unlink, missing_ok=True)
            with os.fdopen(fd, "w", encoding="utf-8") as handle:
                handle.write(payload)
                handle.flush()
                os.fchmod(handle.fileno(), 0o644)
                os.fsync(handle.fileno())
            prepared.append((tmp_name, path))
        if normalized_rubric is None:
            rubric_target.unlink(missing_ok=True)
        for tmp_name, path in prepared:
            os.replace(tmp_name, path)
    return score


def publish_gated_reward(
    reward_path: Path,
    *,
    hard_gates: Mapping[str, bool],
    score: int | float,
    rubric: Mapping[str, Any] | None = None,
    reconcile_rubric_sum: bool = False,
    also_write_json: bool = True,
) -> float:
    """Atomically publish a hard-gated continuous reward (zeroing + unlinking rubric on failure).

    If any gate in `hard_gates` is False:
    - Atomically publishes `0.0` to `reward.txt` and `reward.json` (mode `0644`).
    - Unlinks any stale `rubric.json`.
    - Returns `0.0`.

    If all hard gates pass and `reconcile_rubric_sum=True` (with `rubric` set),
    asserts `|sum(flat_rubric.values()) - score| <= 1e-6` before writing.
    """
    passed, _failed = evaluate_hard_gates(hard_gates)
    if not passed:
        return write_float_reward_atomic(
            reward_path,
            0.0,
            also_write_json=also_write_json,
            rubric=None,
        )
    validated_score = validate_float_reward(score)
    if rubric is not None and reconcile_rubric_sum:
        _, flat = validate_rubric(rubric)
        leaf_sum = math.fsum(flat.values())
        if abs(leaf_sum - validated_score) > RUBRIC_SUM_TOLERANCE:
            raise ValueError(
                f"rubric breakdown sum ({leaf_sum:.9f}) does not match reward "
                f"({validated_score:.9f}) within tolerance {RUBRIC_SUM_TOLERANCE}"
            )
    return write_float_reward_atomic(
        reward_path,
        validated_score,
        also_write_json=also_write_json,
        rubric=rubric,
    )


def write_rubric_reward_atomic(
    reward_path: Path,
    rubric: Mapping[str, Any],
    *,
    reward: int | float | None = None,
    hard_gates: Mapping[str, bool] | None = None,
    also_write_json: bool = True,
) -> float:
    """Deterministic `rubric.json` writer enforcing hard gates and `|sum - reward| <= 1e-6`.

    When `hard_gates` is provided and any gate fails, writes `0.0` and unlinks
    `rubric.json`. Otherwise validates `rubric`, computes or verifies `reward`
    against the sum of rubric leaves within `1e-6`, and publishes atomically at
    mode `0644`.
    """
    if hard_gates is not None:
        passed, _ = evaluate_hard_gates(hard_gates)
        if not passed:
            return write_float_reward_atomic(
                reward_path,
                0.0,
                also_write_json=also_write_json,
                rubric=None,
            )

    _, flat = validate_rubric(rubric)
    leaf_sum = math.fsum(flat.values())
    if reward is None:
        score = validate_float_reward(round(leaf_sum, 12))
    else:
        score = validate_float_reward(reward)
    if abs(leaf_sum - score) > RUBRIC_SUM_TOLERANCE:
        raise ValueError(
            f"rubric sum ({leaf_sum:.9f}) differs from reward ({score:.9f}) "
            f"by more than {RUBRIC_SUM_TOLERANCE}"
        )
    return write_float_reward_atomic(
        reward_path,
        score,
        also_write_json=also_write_json,
        rubric=rubric,
    )
