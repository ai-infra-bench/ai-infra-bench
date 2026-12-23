#!/usr/bin/env python3
"""Atomic mode-0644 dual reward publishing for continuous float-reward tasks (#142).

Existing binary tasks continue to use strict integer 0/1 publishing
(e.g., templates/python-harbor-nonroot/verifier_lib.py:write_reward_atomic).
Tasks that explicitly opt into continuous float rewards via
`"reward_type": "float"` in `validation/ci-cases.json` can vendor this helper
to publish finite, non-negative float scores atomically to both `reward.txt`
and `reward.json` at mode 0644.
"""

from __future__ import annotations

from contextlib import ExitStack
import json
import math
import os
from pathlib import Path
import tempfile
from typing import Any


def validate_float_reward(value: Any) -> float:
    """Validate and normalize a continuous float reward to a finite non-negative float."""
    if type(value) not in (int, float):
        raise ValueError(
            f"float reward must be an int or float (not bool/str), got {value!r}"
        )
    score = float(value)
    if not math.isfinite(score):
        raise ValueError(f"float reward must be finite (no NaN/Inf), got {value!r}")
    if score < 0.0:
        raise ValueError(f"float reward must be non-negative, got {value!r}")
    # Normalize -0.0 to 0.0 so serialized text and JSON stay canonical.
    return 0.0 if score == 0.0 else score


def write_float_reward_atomic(
    reward_path: Path,
    value: int | float,
    *,
    also_write_json: bool = True,
) -> float:
    """Atomically publish a finite non-negative float reward as mode 0644.

    Writes `reward.txt` (`repr(score) + "\\n"`) first and `reward.json`
    (`{"reward": score}\\n`, with `allow_nan=False`) last, because Harbor 0.22+
    gives `reward.json` precedence over `reward.txt`. Uses `os.replace` so
    pre-existing symlinks at destination paths are replaced without being
    followed. Callers running inside a shared container should sanitize
    `/logs/verifier` before grading (see `sanitize_verifier_log_dir`).
    """
    score = validate_float_reward(value)
    target = Path(reward_path)
    json_target = target.with_name("reward.json")
    if also_write_json and target == json_target:
        raise ValueError("text reward path must differ from reward.json")
    target.parent.mkdir(parents=True, exist_ok=True)

    payloads = [(target, f"{repr(score)}\n")]
    if also_write_json:
        payloads.append((json_target, json.dumps({"reward": score}, allow_nan=False) + "\n"))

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
        # Publish reward.json last so Harbor never observes a new JSON reward
        # alongside a missing or stale text reward.
        for tmp_name, path in prepared:
            os.replace(tmp_name, path)
    return score
