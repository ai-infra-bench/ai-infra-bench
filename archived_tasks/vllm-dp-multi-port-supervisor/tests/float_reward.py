#!/usr/bin/env python3
"""Atomic mode-0644 dual reward publishing for continuous [0, 1] float-reward tasks (#142).

Existing binary tasks continue to use strict integer 0/1 publishing
(e.g., templates/python-harbor-nonroot/verifier_lib.py:write_reward_atomic).
Tasks that explicitly opt into continuous float rewards via
`"reward_type": "float"` in `validation/ci-cases.json` can vendor this helper
to publish finite `[0.0, 1.0]` float scores atomically to both `reward.txt`
and `reward.json` at mode 0644 (with optional deterministic `rubric` milestone
sub-scores).
"""

from __future__ import annotations

from contextlib import ExitStack
import json
import math
import os
from pathlib import Path
import re
import tempfile
from typing import Any

# Disallow '.' inside individual key segments so `rubric.<path>` flattening is
# strictly bijective with the structured nested tree in `rubric.json`.
_RUBRIC_KEY_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]*$")


def validate_float_reward(value: Any) -> float:
    """Validate and normalize a continuous float reward to a finite float in [0.0, 1.0]."""
    if type(value) not in (int, float):
        raise ValueError(
            f"float reward must be an int or float (not bool/str), got {value!r}"
        )
    try:
        score = float(value)
    except OverflowError as exc:
        raise ValueError(f"float reward overflows IEEE-754 float: {value!r}") from exc
    if not math.isfinite(score):
        raise ValueError(f"float reward must be finite (no NaN/Inf), got {value!r}")
    if not (0.0 <= score <= 1.0):
        raise ValueError(f"float reward must be in [0.0, 1.0], got {value!r}")
    # Normalize -0.0 to 0.0 so serialized text and JSON stay canonical.
    return 0.0 if score == 0.0 else score


def _validate_rubric_mapping(
    mapping: dict[str, Any],
    *,
    prefix: str,
    flat: dict[str, float],
) -> dict[str, Any]:
    if not isinstance(mapping, dict) or not mapping:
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
        if isinstance(raw_val, dict):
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


def validate_rubric(rubric: dict[str, Any]) -> tuple[dict[str, Any], dict[str, float]]:
    """Validate structured rubric sub-scores and return (normalized_tree, flat_harbor_map).

    Every leaf must be a finite, non-boolean number in [0.0, 1.0]. Key segments
    cannot contain '.', ensuring the flattened `rubric.<path>` keys in
    `reward.json` correspond bijectively to the nested tree in `rubric.json`.
    """
    flat: dict[str, float] = {}
    normalized = _validate_rubric_mapping(rubric, prefix="", flat=flat)
    if not flat:
        raise ValueError("rubric must contain at least one numeric sub-score")
    # Verify strict JSON serializability with allow_nan=False.
    json.dumps(normalized, allow_nan=False)
    return normalized, flat


def write_float_reward_atomic(
    reward_path: Path,
    value: int | float,
    *,
    also_write_json: bool = True,
    rubric: dict[str, Any] | None = None,
) -> float:
    """Atomically publish a finite [0.0, 1.0] float reward as mode 0644.

    Writes `reward.txt` (`repr(score) + "\\n"`) first, optional structured
    `rubric.json` (`{"reward": score, "rubric": {...}}\\n`) second (or removes
    any stale `rubric.json` when `rubric is None`), and `reward.json` last,
    because Harbor 0.22+ gives `reward.json` precedence over `reward.txt`.

    Harbor 0.22 and 0.28 parse `reward.json` as a flat `dict[str, float | int]`
    and reject nested objects. When `rubric` is omitted, `reward.json` is
    `{"reward": score}\\n` and any pre-existing `rubric.json` is unlinked.
    When `rubric` is provided, `reward.json` includes flat `"rubric.<milestone>"`
    numeric sub-scores alongside `"reward"`, while `rubric.json` records the
    structured nested `{"reward": score, "rubric": {...}}` object. Uses
    `os.replace` so pre-existing symlinks at destination paths are replaced
    without being followed. Callers running inside a shared container should
    sanitize `/logs/verifier` before grading (see `sanitize_verifier_log_dir`).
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
            (rubric_target, json.dumps(rubric_payload, allow_nan=False) + "\n")
        )
    if also_write_json:
        reward_payload: dict[str, float] = {"reward": score, **flat_rubric}
        payloads.append(
            (json_target, json.dumps(reward_payload, allow_nan=False) + "\n")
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
        # When writing a rubric-less reward, remove any stale rubric.json before
        # publishing the new reward.json so readers never pair an old rubric
        # breakdown with the new score.
        if normalized_rubric is None:
            rubric_target.unlink(missing_ok=True)
        # Publish reward.json last so Harbor never observes a new JSON reward
        # alongside a missing or stale text or rubric file.
        for tmp_name, path in prepared:
            os.replace(tmp_name, path)
    return score
