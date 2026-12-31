#!/usr/bin/env python3
"""Canonical evaluation receipt emitter (`eval_receipt/v2`), verifier, calibrator, and statistical CLI.

Subcommands:
  emit      Read one or more Harbor job/trial directories and emit `eval_receipt/v2`
            JSON records with canonical integrity digest (`receipt_sha256`), runtime
            provenance labeling, re-grade metadata, and multi-session cost reconciliation.
  verify    Verify `eval_receipt/v2` records: canonical `receipt_sha256` integrity digest,
            on-disk artifact & reward re-derivation, immutable `image_id` checks,
            persisted re-grade artifacts, and multi-session cost reconciliation
            tolerance (`max($0.01, 1%)`).
  summarize Aggregate `eval_receipt/v2` records (or `eval_receipt/v1` with
            `--allow-v1-legacy`) to compute full-solve rate, 95% Wilson CI,
            continuous `[0, 1]` mean rubric score + deterministic bootstrap 95% CI,
            sample std (ddof=1), paired McNemar exact two-sided p-value,
            paired bootstrap 95% CI, Cost-Latency-Score Pareto frontier, trial
            uniqueness checks, and Holdout Re-Eval Lock (`--strict-calibration`).
  calibrate Two-stage adaptive SPRT + Wilson calibration aligned with the repository's
            published active difficulty band (`> 0%` and `<= 50%` full-solve at `k = 5`,
            `>= 60%` saturated), grouped strictly by `(task_id, model, effort, agent)`
            with receipt verification and uniqueness enforcement.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import random
import re
import sys
import tomllib
from typing import Any, Mapping, Sequence

TOOLS_DIR = Path(__file__).resolve().parent
REPO_ROOT = TOOLS_DIR.parent
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

import rollout_hack_screen

RECEIPT_SCHEMA_VERSION_V1 = "eval_receipt/v1"
RECEIPT_SCHEMA_VERSION_V2 = "eval_receipt/v2"
RECEIPT_SCHEMA_VERSION = RECEIPT_SCHEMA_VERSION_V2
SUMMARY_SCHEMA_VERSION = "eval_receipt_summary/v1"
CALIBRATION_SCHEMA_VERSION = "eval_receipt_calibration/v1"
WILSON_Z_95 = 1.959963984540054

SHA256_HEX_RE = re.compile(r"^[0-9a-f]{64}$")
SHA1_HEX_RE = re.compile(r"^[0-9a-f]{40}$")
IMMUTABLE_IMAGE_RE = re.compile(r"(?:^sha256:[0-9a-f]{64}$|@sha256:[0-9a-f]{64}$)")
MISSING_SNAPSHOT_SENTINEL = "MISSING"

RUNTIME_PROVENANCE_KEYS = (
    "image_id",
    "image_id_immutable",
    "provenance_source",
    "git_head_sha",
    "verifier_tree_sha256",
    "instruction_sha256",
    "task_toml_sha256",
    "dockerfile_sha256",
    "solution_patch_sha256",
    "reward_json_sha256",
    "test_stdout_sha256",
)

# Published calibration policy thresholds (README.md, CONTRIBUTING.md, docs/TASK_QUALITY_RUBRIC.md)
CALIBRATION_MIN_SCREEN_K = 3
CALIBRATION_STANDARD_K = 5
CALIBRATION_EXPAND_K = 8
CALIBRATION_MIN_ADMIT_RATE = 0.05
CALIBRATION_MAX_ADMIT_RATE = 0.50
CALIBRATION_SATURATION_RATE = 0.60
# SPRT early-stopping parameters for Stage A (3 <= k < 5): H0 p0=0.40 vs H1 p1=0.80, alpha=0.10, beta=0.20
CALIBRATION_SPRT_P0 = 0.40
CALIBRATION_SPRT_P1 = 0.80
CALIBRATION_SPRT_ALPHA = 0.10
CALIBRATION_SPRT_BETA = 0.20
CALIBRATION_SPRT_UPPER_BOUND = math.log((1.0 - CALIBRATION_SPRT_BETA) / CALIBRATION_SPRT_ALPHA)

_CODEX_COST_RE = re.compile(
    r"(?:total_cost_usd|cost_usd|total\s+cost)\s*[:=]\s*\$?\s*([0-9]+(?:\.[0-9]+)?)",
    re.IGNORECASE,
)
_CODEX_INPUT_TOK_RE = re.compile(r"\b(?:input|prompt)_tokens\s*[:=]\s*(\d+)", re.IGNORECASE)
_CODEX_CACHED_TOK_RE = re.compile(
    r"\b(?:cached_input_tokens|cached_tokens|cache_read_input_tokens)\s*[:=]\s*(\d+)",
    re.IGNORECASE,
)
_CODEX_OUTPUT_TOK_RE = re.compile(r"\b(?:output|completion)_tokens\s*[:=]\s*(\d+)", re.IGNORECASE)
_CODEX_SESSION_ID_RE = re.compile(r"\bsession_id\s*[:=]\s*([A-Za-z0-9_.-]+)", re.IGNORECASE)


def _round_or_none(value: float | None, places: int = 4) -> float | None:
    if value is None or not math.isfinite(value):
        return None
    return round(value, places)


def _parse_iso(ts: str | None) -> datetime | None:
    if not isinstance(ts, str) or not ts.strip():
        return None
    raw = ts.strip()
    if raw.endswith("Z"):
        raw = raw[:-1] + "+00:00"
    try:
        dt = datetime.fromisoformat(raw)
    except ValueError:
        return None
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def canonical_json_bytes(payload: Any) -> bytes:
    """Deterministic canonical UTF-8 JSON serialization used for integrity digests."""
    return json.dumps(
        payload,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    ).encode("utf-8")


def compute_receipt_sha256(receipt: Mapping[str, Any]) -> str:
    """Compute canonical SHA-256 integrity digest over a receipt with `receipt_sha256` excluded."""
    body = {k: v for k, v in receipt.items() if k != "receipt_sha256"}
    return hashlib.sha256(canonical_json_bytes(body)).hexdigest()


def sha256_file(path: Path) -> str | None:
    if not path.is_file():
        return None
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def compute_directory_tree_sha256(directory: Path) -> str | None:
    """Deterministic SHA-256 over all regular files in `directory` sorted by POSIX path.

    Includes all regular files (only ignoring `.DS_Store`) so unexpected `.pyc` or
    `__pycache__` artifacts inside `tests/` alter the digest instead of being masked.
    """
    if not directory.is_dir():
        return None
    digest = hashlib.sha256()
    files: list[tuple[str, Path]] = []
    for item in directory.rglob("*"):
        if not item.is_file():
            continue
        if item.name == ".DS_Store":
            continue
        rel = item.relative_to(directory)
        files.append((rel.as_posix(), item))
    files.sort(key=lambda pair: pair[0])
    for rel_posix, file_path in files:
        data = file_path.read_bytes()
        digest.update(f"{rel_posix}\0{len(data)}\0".encode("utf-8"))
        digest.update(data)
        digest.update(b"\n")
    return digest.hexdigest()


def compute_task_snapshot_hashes(task_dir: Path) -> dict[str, str]:
    """Compute current on-disk snapshot hashes for `tests/`, `instruction.md`, `task.toml`, and `Dockerfile`.

    Missing required files are recorded explicitly with `MISSING_SNAPSHOT_SENTINEL` (`"MISSING"`)
    so deleting a required task artifact always triggers a Holdout Re-Eval Lock mismatch.
    """
    return {
        "verifier_tree_sha256": compute_directory_tree_sha256(task_dir / "tests") or MISSING_SNAPSHOT_SENTINEL,
        "instruction_sha256": sha256_file(task_dir / "instruction.md") or MISSING_SNAPSHOT_SENTINEL,
        "task_toml_sha256": sha256_file(task_dir / "task.toml") or MISSING_SNAPSHOT_SENTINEL,
        "dockerfile_sha256": sha256_file(task_dir / "environment" / "Dockerfile") or MISSING_SNAPSHOT_SENTINEL,
    }


def is_immutable_image_id(image_id: Any) -> bool:
    """Return True iff `image_id` is a non-empty string pinned to an immutable sha256 digest."""
    return isinstance(image_id, str) and bool(IMMUTABLE_IMAGE_RE.search(image_id.strip()))


def wilson_ci_95(successes: int, total: int) -> dict[str, float | None]:
    """Exact 95% Wilson score interval (percentage 0-100, rounded to 2 decimals).

    Matches `wilsonInterval` in website/scripts/generate-leaderboard-data.mjs.
    """
    if total <= 0:
        return {"low": None, "high": None}
    z = WILSON_Z_95
    z2 = z * z
    proportion = successes / total
    denominator = 1.0 + z2 / total
    center = (proportion + z2 / (2.0 * total)) / denominator
    spread = z * math.sqrt(
        proportion * (1.0 - proportion) / total + z2 / (4.0 * total * total)
    ) / denominator
    return {
        "low": round(max(0.0, center - spread) * 100.0, 2),
        "high": round(min(1.0, center + spread) * 100.0, 2),
    }


def sample_std(values: list[float]) -> float | None:
    """Sample standard deviation with ddof=1 (None when n < 2)."""
    n = len(values)
    if n <= 1:
        return None
    mean_val = sum(values) / n
    return math.sqrt(sum((v - mean_val) ** 2 for v in values) / (n - 1))


def repetition_statistics(
    task_repetitions: list[list[dict[str, Any] | None] | None],
    expected_attempts: int,
    *,
    allow_partial: bool = False,
) -> dict[str, Any] | None:
    """Exact Python counterpart to `repetitionStatistics` in website/scripts/leaderboard-statistics.mjs."""
    if not task_repetitions or any(
        trials is None or len(trials) != expected_attempts for trials in task_repetitions
    ):
        return None
    if not allow_partial and any(any(t is None for t in trials) for trials in task_repetitions if trials is not None):
        return None
    task_counts = [
        sum(1 for trials in task_repetitions if trials is not None and trials[idx] is not None)
        for idx in range(expected_attempts)
    ]
    if any(count == 0 for count in task_counts):
        return None
    passes: list[int] = []
    for idx in range(expected_attempts):
        passed = 0
        for trials in task_repetitions:
            assert trials is not None
            trial = trials[idx]
            if trial is None:
                continue
            reward = trial.get("reward")
            if reward not in (0, 1) or type(reward) is bool:
                raise ValueError("Pass statistics require binary rewards")
            passed += int(reward)
        passes.append(passed)
    pass_rates = [100.0 * count / task_counts[idx] for idx, count in enumerate(passes)]
    mean_val = sum(pass_rates) / expected_attempts
    std_val = sample_std(pass_rates)
    return {
        "passes": passes,
        "passRates": pass_rates,
        "taskCounts": task_counts,
        "mean": mean_val,
        "standardDeviation": std_val,
    }


_RUBRIC_SEGMENT_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]*$")


def _is_valid_reward(value: Any) -> bool:
    if not isinstance(value, (int, float)) or type(value) is bool:
        return False
    try:
        score = float(value)
    except OverflowError:
        return False
    return math.isfinite(score) and 0.0 <= score <= 1.0


def _is_valid_rubric_tree(node: Any, *, depth: int = 0) -> bool:
    if not isinstance(node, dict) or not node:
        return False
    for key, val in node.items():
        if not isinstance(key, str) or not _RUBRIC_SEGMENT_RE.fullmatch(key):
            return False
        if depth == 0 and key == "reward":
            return False
        if isinstance(val, dict):
            if not _is_valid_rubric_tree(val, depth=depth + 1):
                return False
        elif not _is_valid_reward(val):
            return False
    return True


def validate_rubric_anti_farming_cases(ci_cases: Mapping[str, Any]) -> list[str]:
    """Validate that continuous/rubric tasks declare zero-tolerance `base` and `neg-correctness-broken` (G4-01)."""
    reward_type = ci_cases.get("reward_type", "binary")
    cases = ci_cases.get("cases")
    if not isinstance(cases, list):
        return ["ci-cases.json must declare a list of cases"]

    is_continuous = reward_type == "float" or any(
        isinstance(c, dict) and c.get("reward_type") == "float"
        for c in cases
    )
    if not is_continuous:
        return []

    violations: list[str] = []

    def _check_zero_case(case: Mapping[str, Any], label: str) -> None:
        exp = case.get("expected_reward")
        if not _is_valid_reward(exp) or float(exp) != 0.0:
            violations.append(
                f"{label} case must declare expected_reward == 0.0, got {exp!r}"
            )
        tol = case.get("reward_tolerance", 0.0)
        if tol is None:
            tol = 0.0
        if isinstance(tol, bool) or not isinstance(tol, (int, float)) or not math.isfinite(float(tol)) or float(tol) != 0.0:
            violations.append(
                f"{label} case must declare reward_tolerance == 0.0, got {tol!r}"
            )

    base_cases = [c for c in cases if isinstance(c, dict) and c.get("name") == "base"]
    if not base_cases:
        violations.append("continuous/rubric task must declare a `base` case with expected_reward == 0.0 and tol == 0.0")
    else:
        _check_zero_case(base_cases[0], "base")

    neg_cases = [
        c for c in cases
        if isinstance(c, dict)
        and (
            c.get("name") == "neg-correctness-broken"
            or str(c.get("patch") or "").endswith("neg-correctness-broken.patch")
        )
    ]
    if not neg_cases:
        violations.append(
            "continuous/rubric task must declare a `neg-correctness-broken` case "
            "(expected_reward == 0.0, reward_tolerance == 0.0) to prevent additive partial-credit farming"
        )
    else:
        _check_zero_case(neg_cases[0], "neg-correctness-broken")

    return violations


def validate_task_rubric_anti_farming(task_dir: Path) -> list[str]:
    """Load `validation/ci-cases.json` for `task_dir` and enforce G4-01 anti-farming rules."""
    ci_cases_path = task_dir / "validation" / "ci-cases.json"
    if not ci_cases_path.is_file():
        return [f"missing {ci_cases_path}"]
    data = json.loads(ci_cases_path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        return [f"invalid ci-cases.json structure in {ci_cases_path}"]
    return validate_rubric_anti_farming_cases(data)


def _lcg_next(state: int) -> int:
    return (state * 1664525 + 1013904223) & 0xFFFFFFFF


def bootstrap_mean_ci_95(
    values: list[float],
    *,
    n_resamples: int = 2000,
    seed: int = 42,
) -> dict[str, float | None]:
    """Deterministic 95% bootstrap confidence interval for the mean of numeric scores.

    Uses the same 32-bit LCG PRNG as `bootstrapMeanCi95` in
    `website/scripts/leaderboard-statistics.mjs` (exact 6-decimal bootstrap CI
    parity). Pass `n_resamples=0` to skip resampling and return `ci95_low/high=None`.
    """
    if not values:
        return {"mean": None, "ci95_low": None, "ci95_high": None}
    nums = [float(v) for v in values]
    if any(not math.isfinite(v) for v in nums):
        raise ValueError("bootstrap scores must be finite numbers")
    if n_resamples < 0:
        raise ValueError("n_resamples must be non-negative")
    n = len(nums)
    observed = sum(nums) / n
    if n_resamples == 0:
        return {
            "mean": round(observed, 6),
            "ci95_low": None,
            "ci95_high": None,
        }
    state = seed & 0xFFFFFFFF
    samples: list[float] = []
    for _ in range(n_resamples):
        total = 0.0
        for _ in range(n):
            state = _lcg_next(state)
            total += nums[state % n]
        samples.append(total / n)
    samples.sort()
    low_idx = max(0, int(0.025 * (n_resamples - 1)))
    high_idx = min(n_resamples - 1, int(0.975 * (n_resamples - 1)))
    return {
        "mean": round(observed, 6),
        "ci95_low": round(samples[low_idx], 6),
        "ci95_high": round(samples[high_idx], 6),
    }


def continuous_score_statistics(
    task_repetitions: list[list[dict[str, Any] | None] | None],
    expected_attempts: int,
    *,
    allow_partial: bool = False,
    full_solve_threshold: float = 1.0,
    bootstrap_resamples: int = 2000,
    seed: int = 42,
) -> dict[str, Any] | None:
    """Python counterpart to `continuousScoreStatistics` in website/scripts/leaderboard-statistics.mjs.

    Exact 6-decimal bootstrap CI parity; unrounded summary means within 1e-10 floating-point tolerance.
    """
    if not task_repetitions or any(
        trials is None or len(trials) != expected_attempts for trials in task_repetitions
    ):
        return None
    if not allow_partial and any(
        any(t is None for t in trials) for trials in task_repetitions if trials is not None
    ):
        return None
    task_counts = [
        sum(1 for trials in task_repetitions if trials is not None and trials[idx] is not None)
        for idx in range(expected_attempts)
    ]
    if any(count == 0 for count in task_counts):
        return None
    if not _is_valid_reward(full_solve_threshold) or float(full_solve_threshold) <= 0.0:
        raise ValueError("full_solve_threshold must be a finite positive number")
    threshold = float(full_solve_threshold)

    mean_scores: list[float] = []
    full_solves: list[int] = []
    all_rewards: list[float] = []
    for idx in range(expected_attempts):
        rep_total = 0.0
        rep_full = 0
        for trials in task_repetitions:
            assert trials is not None
            trial = trials[idx]
            if trial is None:
                continue
            reward = trial.get("reward")
            if not _is_valid_reward(reward):
                raise ValueError(f"Continuous score statistics require finite non-negative rewards, got {reward!r}")
            val = float(reward)
            rep_total += val
            all_rewards.append(val)
            if val >= threshold:
                rep_full += 1
        mean_scores.append(rep_total / task_counts[idx])
        full_solves.append(rep_full)

    full_solve_rates = [100.0 * count / task_counts[idx] for idx, count in enumerate(full_solves)]
    rep_mean_score = sum(mean_scores) / expected_attempts
    overall_mean_score = sum(all_rewards) / len(all_rewards)
    mean_score_std = sample_std(mean_scores)
    full_solve_rate = sum(full_solve_rates) / expected_attempts
    full_solve_std = sample_std(full_solve_rates)
    ci95 = bootstrap_mean_ci_95(all_rewards, n_resamples=bootstrap_resamples, seed=seed)
    return {
        "taskCounts": task_counts,
        "meanScores": mean_scores,
        "meanScore": overall_mean_score,
        "repetitionMeanScore": rep_mean_score,
        "meanScoreStd": mean_score_std,
        "meanScoreBootstrapCi95": ci95,
        "fullSolves": full_solves,
        "fullSolveRates": full_solve_rates,
        "fullSolveRate": full_solve_rate,
        "fullSolveStd": full_solve_std,
        "fullSolveThreshold": threshold,
    }


def mcnemar_exact_two_sided(b: int, c: int) -> float:
    """Exact two-sided binomial McNemar p-value for discordant pair counts (b, c)."""
    if b < 0 or c < 0:
        raise ValueError("discordant counts must be non-negative")
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / (2 ** n)
    return min(1.0, 2.0 * tail)


def paired_bootstrap_ci_95(
    pairs: list[tuple[float, float]],
    *,
    n_resamples: int = 2000,
    seed: int = 42,
) -> dict[str, float | None]:
    """Paired bootstrap 95% confidence interval for mean(a - b)."""
    if not pairs:
        return {"n_pairs": 0, "mean_diff": None, "ci95_low": None, "ci95_high": None}
    if n_resamples < 0:
        raise ValueError("n_resamples must be non-negative")
    diffs = [float(a) - float(b) for a, b in pairs]
    n = len(diffs)
    observed = sum(diffs) / n
    if n_resamples == 0:
        return {
            "n_pairs": n,
            "mean_diff": round(observed, 6),
            "ci95_low": None,
            "ci95_high": None,
        }
    rng = random.Random(seed)
    samples: list[float] = []
    for _ in range(n_resamples):
        total = 0.0
        for _ in range(n):
            total += diffs[rng.randrange(n)]
        samples.append(total / n)
    samples.sort()
    low_idx = max(0, int(0.025 * (n_resamples - 1)))
    high_idx = min(n_resamples - 1, int(0.975 * (n_resamples - 1)))
    return {
        "n_pairs": n,
        "mean_diff": round(observed, 6),
        "ci95_low": round(samples[low_idx], 6),
        "ci95_high": round(samples[high_idx], 6),
    }


def pareto_frontier(points: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Compute Cost-Latency-Score Pareto frontier (maximize score on a unified 0-1 scale, minimize cost & latency).

    Uses `mean_score` (already on [0, 1]) when present and falls back to `pass_rate / 100.0`
    so mixed inputs are compared on a consistent [0, 1] scale. Points missing both
    mean_score and pass_rate, or missing avg_cost_usd / avg_wall_clock_sec, are omitted.
    """
    def _score(point: dict[str, Any]) -> float | None:
        if point.get("mean_score") is not None:
            return float(point["mean_score"])
        if point.get("pass_rate") is not None:
            return float(point["pass_rate"]) / 100.0
        return None

    valid = [
        p for p in points
        if _score(p) is not None
        and p.get("avg_cost_usd") is not None
        and p.get("avg_wall_clock_sec") is not None
    ]
    frontier: list[dict[str, Any]] = []
    for idx, p in enumerate(valid):
        p_score = _score(p)
        assert p_score is not None
        dominated = False
        for jdx, q in enumerate(valid):
            if idx == jdx:
                continue
            q_score = _score(q)
            assert q_score is not None
            ge_score = q_score >= p_score
            le_cost = q["avg_cost_usd"] <= p["avg_cost_usd"]
            le_lat = q["avg_wall_clock_sec"] <= p["avg_wall_clock_sec"]
            strictly_better = (
                q_score > p_score
                or q["avg_cost_usd"] < p["avg_cost_usd"]
                or q["avg_wall_clock_sec"] < p["avg_wall_clock_sec"]
            )
            if ge_score and le_cost and le_lat and strictly_better:
                dominated = True
                break
        if not dominated:
            frontier.append(p)
    frontier.sort(key=lambda p: (-(_score(p) or 0.0), p["avg_cost_usd"], p["avg_wall_clock_sec"]))
    return frontier


def _is_finite_nonneg_number(value: Any) -> bool:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return False
    try:
        v = float(value)
    except OverflowError:
        return False
    return math.isfinite(v) and v >= 0.0


def _extract_session_jsonl_usage(path: Path) -> dict[str, Any]:
    """Parse tokens and USD spend from one Codex or Claude JSONL session log.

    Deduplicates Claude streaming/re-emitted per-message usage by `message.id` and
    includes `cache_creation_input_tokens`.
    """
    cum_usd: float | None = None
    inc_usd = 0.0
    has_inc_usd = False

    cum_in: int | None = None
    cum_cached: int | None = None
    cum_cache_create: int | None = None
    cum_out: int | None = None
    inc_in = 0
    inc_cached = 0
    inc_cache_create = 0
    inc_out = 0
    has_inc_tok = False

    # Per-message dedup map for Claude JSONL message events carrying `message.id`
    by_message_id: dict[str, tuple[int, int, int, int]] = {}
    session_ids: set[str] = set()

    try:
        lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError:
        return {"found": False, "session_ids": []}

    def _read_usage_tuple(usage_obj: Mapping[str, Any]) -> tuple[int | None, int | None, int | None, int | None]:
        inp = usage_obj.get("input_tokens")
        if inp is None:
            inp = usage_obj.get("prompt_tokens")
        cac = usage_obj.get("cached_input_tokens")
        if cac is None:
            cac = usage_obj.get("cache_read_input_tokens")
        if cac is None:
            cac = usage_obj.get("cached_tokens")
        ccreate = usage_obj.get("cache_creation_input_tokens")
        out = usage_obj.get("output_tokens")
        if out is None:
            out = usage_obj.get("completion_tokens")
        return (
            int(inp) if _is_finite_nonneg_number(inp) else None,
            int(cac) if _is_finite_nonneg_number(cac) else None,
            int(ccreate) if _is_finite_nonneg_number(ccreate) else None,
            int(out) if _is_finite_nonneg_number(out) else None,
        )

    def _visit_usage(usage_obj: Mapping[str, Any], *, cumulative: bool, message_id: str | None = None) -> None:
        nonlocal cum_in, cum_cached, cum_cache_create, cum_out
        nonlocal inc_in, inc_cached, inc_cache_create, inc_out, has_inc_tok
        inp, cac, ccreate, out = _read_usage_tuple(usage_obj)
        if not any(v is not None for v in (inp, cac, ccreate, out)):
            return
        if message_id is not None and not cumulative:
            prev = by_message_id.get(message_id, (0, 0, 0, 0))
            by_message_id[message_id] = (
                max(prev[0], inp or 0),
                max(prev[1], cac or 0),
                max(prev[2], ccreate or 0),
                max(prev[3], out or 0),
            )
            return
        if cumulative:
            if inp is not None:
                cum_in = max(cum_in or 0, inp)
            if cac is not None:
                cum_cached = max(cum_cached or 0, cac)
            if ccreate is not None:
                cum_cache_create = max(cum_cache_create or 0, ccreate)
            if out is not None:
                cum_out = max(cum_out or 0, out)
        else:
            has_inc_tok = True
            inc_in += inp or 0
            inc_cached += cac or 0
            inc_cache_create += ccreate or 0
            inc_out += out or 0

    for raw in lines:
        raw = raw.strip()
        if not raw or not raw.startswith("{"):
            continue
        try:
            obj = json.loads(raw)
        except json.JSONDecodeError:
            continue
        if not isinstance(obj, dict):
            continue

        for sid_key in ("session_id", "sessionId"):
            sid = obj.get(sid_key)
            if isinstance(sid, str) and sid.strip():
                session_ids.add(sid.strip())

        msg_obj = obj.get("message")
        msg_id: str | None = None
        if isinstance(msg_obj, dict) and isinstance(msg_obj.get("id"), str) and msg_obj["id"].strip():
            msg_id = msg_obj["id"].strip()

        containers: list[tuple[dict[str, Any], str | None]] = [(obj, msg_id)]
        for key in ("payload", "info", "message", "metrics", "final_metrics"):
            sub = obj.get(key)
            if isinstance(sub, dict):
                sub_mid = sub.get("id") if key == "message" and isinstance(sub.get("id"), str) else msg_id
                containers.append((sub, sub_mid))
                if isinstance(sub.get("session_id"), str) and sub["session_id"].strip():
                    session_ids.add(sub["session_id"].strip())
                inner_info = sub.get("info")
                if isinstance(inner_info, dict):
                    containers.append((inner_info, sub_mid))

        is_result_event = obj.get("type") == "result"
        for container, c_mid in containers:
            if _is_finite_nonneg_number(container.get("total_cost_usd")):
                val = float(container["total_cost_usd"])
                cum_usd = max(cum_usd or 0.0, val)
            elif _is_finite_nonneg_number(container.get("cost_usd")):
                val = float(container["cost_usd"])
                if is_result_event:
                    cum_usd = max(cum_usd or 0.0, val)
                else:
                    inc_usd += val
                    has_inc_usd = True

            if isinstance(container.get("total_token_usage"), dict):
                _visit_usage(container["total_token_usage"], cumulative=True)
            elif isinstance(container.get("usage"), dict):
                _visit_usage(container["usage"], cumulative=is_result_event, message_id=c_mid)

    if by_message_id:
        has_inc_tok = True
        for m_in, m_cac, m_cc, m_out in by_message_id.values():
            inc_in += m_in
            inc_cached += m_cac
            inc_cache_create += m_cc
            inc_out += m_out

    usd = cum_usd if cum_usd is not None else (inc_usd if has_inc_usd else None)
    if usd is not None and not math.isfinite(usd):
        usd = float("inf")
    inp_tok = cum_in if cum_in is not None else (inc_in if has_inc_tok else None)
    cac_tok = cum_cached if cum_cached is not None else (inc_cached if has_inc_tok else None)
    cc_tok = cum_cache_create if cum_cache_create is not None else (inc_cache_create if has_inc_tok else None)
    out_tok = cum_out if cum_out is not None else (inc_out if has_inc_tok else None)
    found = any(x is not None for x in (usd, inp_tok, cac_tok, cc_tok, out_tok))
    return {
        "found": found,
        "usd": usd,
        "input_tokens": inp_tok,
        "cached_tokens": cac_tok,
        "cache_creation_tokens": cc_tok,
        "output_tokens": out_tok,
        "session_ids": sorted(session_ids),
    }


def _extract_codex_txt_usage(path: Path) -> dict[str, Any]:
    """Parse optional cost/token lines from `agent/codex.txt`."""
    try:
        text = path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return {"found": False, "session_ids": []}
    cost_matches = [float(m.group(1)) for m in _CODEX_COST_RE.finditer(text)]
    inp_matches = [int(m.group(1)) for m in _CODEX_INPUT_TOK_RE.finditer(text)]
    cac_matches = [int(m.group(1)) for m in _CODEX_CACHED_TOK_RE.finditer(text)]
    out_matches = [int(m.group(1)) for m in _CODEX_OUTPUT_TOK_RE.finditer(text)]
    session_ids = sorted({m.group(1).strip() for m in _CODEX_SESSION_ID_RE.finditer(text)})
    usd = max(cost_matches) if cost_matches else None
    inp = max(inp_matches) if inp_matches else None
    cac = max(cac_matches) if cac_matches else None
    out = max(out_matches) if out_matches else None
    found = any(x is not None for x in (usd, inp, cac, out))
    return {
        "found": found,
        "usd": usd,
        "input_tokens": inp,
        "cached_tokens": cac,
        "cache_creation_tokens": None,
        "output_tokens": out,
        "session_ids": session_ids,
    }


def cost_reconciliation_tolerance(reconciled_usd: float) -> float:
    """Return allowed cost reconciliation tolerance: `max($0.01, 1% of reconciled_usd)`."""
    return max(0.01, 0.01 * abs(float(reconciled_usd)))


def reconcile_trial_costs(
    trial_dir: Path,
    ledger_usd: Any = None,
) -> dict[str, Any]:
    """Reconcile tokens and USD spend across ALL JSONL session logs and `codex.txt`.

    Deduplicates `agent/codex.txt` against Codex `rollout-*.jsonl` logs so a single
    session summarized in both files is never double-counted, and avoids vacuous
    `within_tolerance: True` when telemetry is absent or ledger_usd is invalid.
    """
    agent_dir = trial_dir / "agent"
    seen_files: set[Path] = set()
    jsonl_files: list[Path] = []
    if agent_dir.is_dir():
        for p in sorted(agent_dir.rglob("*.jsonl")):
            if p.is_file():
                resolved = p.resolve()
                if resolved not in seen_files:
                    seen_files.add(resolved)
                    jsonl_files.append(p)

    sessions_with_telemetry = 0
    total_usd = 0.0
    any_usd = False
    overflow_detected = False
    total_in = 0
    total_cached = 0
    total_cache_create = 0
    total_out = 0
    any_tok = False
    sources: list[str] = []
    codex_jsonl_seen = False
    jsonl_session_ids: set[str] = set()

    for jpath in jsonl_files:
        parsed = _extract_session_jsonl_usage(jpath)
        if parsed["found"]:
            sessions_with_telemetry += 1
            rel = jpath.relative_to(trial_dir).as_posix()
            sources.append(rel)
            if jpath.name.startswith("rollout-"):
                codex_jsonl_seen = True
            jsonl_session_ids.update(parsed.get("session_ids") or [])
            if parsed["usd"] is not None:
                val = float(parsed["usd"])
                if not math.isfinite(val):
                    overflow_detected = True
                else:
                    total_usd += val
                    if not math.isfinite(total_usd):
                        overflow_detected = True
                any_usd = True
            if any(
                parsed[k] is not None
                for k in ("input_tokens", "cached_tokens", "cache_creation_tokens", "output_tokens")
            ):
                any_tok = True
                total_in += int(parsed["input_tokens"] or 0)
                total_cached += int(parsed["cached_tokens"] or 0)
                total_cache_create += int(parsed["cache_creation_tokens"] or 0)
                total_out += int(parsed["output_tokens"] or 0)

    # Include agent/codex.txt only when it represents a session NOT already covered by rollout-*.jsonl
    codex_txt = agent_dir / "codex.txt"
    if codex_txt.is_file():
        parsed_txt = _extract_codex_txt_usage(codex_txt)
        if parsed_txt["found"]:
            txt_sids = set(parsed_txt.get("session_ids") or [])
            already_covered = bool(txt_sids and txt_sids.issubset(jsonl_session_ids)) or (
                not txt_sids and codex_jsonl_seen
            )
            if not already_covered:
                sessions_with_telemetry += 1
                sources.append(codex_txt.relative_to(trial_dir).as_posix())
                if parsed_txt["usd"] is not None:
                    val = float(parsed_txt["usd"])
                    if not math.isfinite(val):
                        overflow_detected = True
                    else:
                        total_usd += val
                        if not math.isfinite(total_usd):
                            overflow_detected = True
                    any_usd = True
                if any(parsed_txt[k] is not None for k in ("input_tokens", "cached_tokens", "output_tokens")):
                    any_tok = True
                    total_in += int(parsed_txt["input_tokens"] or 0)
                    total_cached += int(parsed_txt["cached_tokens"] or 0)
                    total_out += int(parsed_txt["output_tokens"] or 0)

    ledger_invalid = ledger_usd is not None and not _is_finite_nonneg_number(ledger_usd)
    clean_ledger = round(float(ledger_usd), 6) if _is_finite_nonneg_number(ledger_usd) else None

    if overflow_detected:
        return {
            "status": "overflow_invalid",
            "telemetry_present": True,
            "ledger_usd": clean_ledger,
            "reconciled_sessions_count": sessions_with_telemetry,
            "reconciled_usd": None,
            "delta_usd": None,
            "tolerance_usd": None,
            "within_tolerance": False,
            "reconciled_input_tokens": total_in if any_tok else None,
            "reconciled_cached_tokens": total_cached if any_tok else None,
            "reconciled_cache_creation_tokens": total_cache_create if any_tok else None,
            "reconciled_output_tokens": total_out if any_tok else None,
            "sources": sources,
        }

    reconciled_usd: float | None = round(total_usd, 6) if any_usd else None

    if ledger_invalid:
        return {
            "status": "invalid_ledger",
            "telemetry_present": any_usd,
            "ledger_usd": None,
            "reconciled_sessions_count": sessions_with_telemetry,
            "reconciled_usd": reconciled_usd,
            "delta_usd": None,
            "tolerance_usd": round(cost_reconciliation_tolerance(reconciled_usd), 6) if reconciled_usd is not None else None,
            "within_tolerance": False,
            "reconciled_input_tokens": total_in if any_tok else None,
            "reconciled_cached_tokens": total_cached if any_tok else None,
            "reconciled_cache_creation_tokens": total_cache_create if any_tok else None,
            "reconciled_output_tokens": total_out if any_tok else None,
            "sources": sources,
        }

    if not any_usd:
        return {
            "status": "unverified_no_telemetry",
            "telemetry_present": False,
            "ledger_usd": clean_ledger,
            "reconciled_sessions_count": sessions_with_telemetry,
            "reconciled_usd": None,
            "delta_usd": None,
            "tolerance_usd": None,
            "within_tolerance": None,
            "reconciled_input_tokens": total_in if any_tok else None,
            "reconciled_cached_tokens": total_cached if any_tok else None,
            "reconciled_cache_creation_tokens": total_cache_create if any_tok else None,
            "reconciled_output_tokens": total_out if any_tok else None,
            "sources": sources,
        }

    assert reconciled_usd is not None
    if clean_ledger is None:
        return {
            "status": "missing_ledger",
            "telemetry_present": True,
            "ledger_usd": None,
            "reconciled_sessions_count": sessions_with_telemetry,
            "reconciled_usd": reconciled_usd,
            "delta_usd": None,
            "tolerance_usd": round(cost_reconciliation_tolerance(reconciled_usd), 6),
            "within_tolerance": False,
            "reconciled_input_tokens": total_in if any_tok else None,
            "reconciled_cached_tokens": total_cached if any_tok else None,
            "reconciled_cache_creation_tokens": total_cache_create if any_tok else None,
            "reconciled_output_tokens": total_out if any_tok else None,
            "sources": sources,
        }

    tol_raw = cost_reconciliation_tolerance(reconciled_usd)
    delta_usd = round(abs(clean_ledger - reconciled_usd), 6)
    within_tol = delta_usd <= tol_raw + 1e-12
    return {
        "status": "verified" if within_tol else "mismatch",
        "telemetry_present": True,
        "ledger_usd": clean_ledger,
        "reconciled_sessions_count": sessions_with_telemetry,
        "reconciled_usd": reconciled_usd,
        "delta_usd": delta_usd,
        "tolerance_usd": round(tol_raw, 6),
        "within_tolerance": within_tol,
        "reconciled_input_tokens": total_in if any_tok else None,
        "reconciled_cached_tokens": total_cached if any_tok else None,
        "reconciled_cache_creation_tokens": total_cache_create if any_tok else None,
        "reconciled_output_tokens": total_out if any_tok else None,
        "sources": sources,
    }


def _detect_harbor_version(job_dir: Path, trial_result: dict[str, Any], override: str | None) -> str:
    if override:
        return override
    job_result_path = job_dir / "result.json"
    if job_result_path.is_file():
        try:
            jr = json.loads(job_result_path.read_text(encoding="utf-8"))
            if isinstance(jr.get("harbor_version"), str):
                return jr["harbor_version"]
            if jr.get("schema_version") == 1 and "n_running_trials" in (jr.get("stats") or {}):
                return "0.28.0"
        except (OSError, json.JSONDecodeError):
            pass
    if trial_result.get("schema_version") == 1 and "reward_valid" in trial_result:
        return "0.28.0"
    return "0.22.0"


def _read_optional_text(path: Path) -> str | None:
    if not path.is_file():
        return None
    try:
        return path.read_text(encoding="utf-8").strip() or None
    except OSError:
        return None


def _read_optional_json(path: Path) -> dict[str, Any]:
    if not path.is_file():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except (OSError, json.JSONDecodeError):
        return {}


def _resolve_runtime_image_id(
    trial_dir: Path,
    parent_job: Path,
    trial_result: Mapping[str, Any],
    config: Mapping[str, Any],
    verifier_reward_json: Mapping[str, Any],
    prepared_toml: Mapping[str, Any],
) -> str | None:
    """Resolve container `image_id` strictly from Harbor/container runtime metadata (never worktree manifest)."""
    vr_prov = verifier_reward_json.get("runtime_provenance")
    if isinstance(vr_prov, Mapping) and isinstance(vr_prov.get("image_id"), str) and vr_prov["image_id"].strip():
        return vr_prov["image_id"].strip()
    if isinstance(verifier_reward_json.get("image_id"), str) and verifier_reward_json["image_id"].strip():
        return verifier_reward_json["image_id"].strip()

    env_info = trial_result.get("environment_info")
    if isinstance(env_info, Mapping):
        for key in ("image_id", "docker_image_id", "docker_image"):
            val = env_info.get(key)
            if isinstance(val, str) and val.strip():
                return val.strip()

    if isinstance(trial_result.get("image_id"), str) and trial_result["image_id"].strip():
        return trial_result["image_id"].strip()

    artifact_image_id = _read_optional_text(trial_dir / "artifacts" / "logs" / "artifacts" / "image-id.txt")
    if artifact_image_id:
        return artifact_image_id

    env_cfg = config.get("environment") if isinstance(config.get("environment"), Mapping) else {}
    for key in ("image_id", "docker_image"):
        val = env_cfg.get(key)
        if isinstance(val, str) and val.strip():
            return val.strip()

    prep_env = prepared_toml.get("environment") if isinstance(prepared_toml.get("environment"), Mapping) else {}
    prep_img = prep_env.get("docker_image")
    if isinstance(prep_img, str) and prep_img.strip():
        return prep_img.strip()

    job_res = _read_optional_json(parent_job / "result.json")
    if isinstance(job_res.get("image_id"), str) and job_res["image_id"].strip():
        return job_res["image_id"].strip()

    return None


def emit_trial_receipt(
    trial_dir: Path,
    *,
    job_dir: Path | None = None,
    harbor_version: str | None = None,
    run_hack_screen: bool = False,
    exclude_flagged: bool = False,
    repo_root: Path = REPO_ROOT,
    regrade_only: bool = False,
    regrade_of_trial_id: str | None = None,
    source_artifact_sha256: str | None = None,
    schema_version: str = RECEIPT_SCHEMA_VERSION_V2,
) -> dict[str, Any]:
    if schema_version not in (RECEIPT_SCHEMA_VERSION_V1, RECEIPT_SCHEMA_VERSION_V2):
        raise ValueError(f"unsupported emit schema_version: {schema_version!r}")

    trial_dir = trial_dir.resolve()
    parent_job = (job_dir or trial_dir.parent).resolve()

    result_path = trial_dir / "result.json"
    if not result_path.is_file():
        raise FileNotFoundError(f"missing trial result.json: {result_path}")
    trial_result = json.loads(result_path.read_text(encoding="utf-8"))
    config = trial_result.get("config") or {}
    if not config and (trial_dir / "config.json").is_file():
        config = json.loads((trial_dir / "config.json").read_text(encoding="utf-8"))

    raw_task_name = trial_result.get("task_name") or trial_dir.name.split("__", 1)[0]
    task_id = str(raw_task_name).rsplit("/", 1)[-1]

    verifier_reward_path = trial_dir / "verifier" / "reward.json"
    verifier_reward_json = _read_optional_json(verifier_reward_path)
    test_stdout_path = trial_dir / "verifier" / "test-stdout.txt"

    base_commit = _read_optional_text(trial_dir / "artifacts" / "logs" / "artifacts" / "base-commit.txt")
    task_network_policy: dict[str, Any] = {}
    task_dir = repo_root / "tasks" / task_id
    prepared_toml_data: dict[str, Any] = {}

    prepared_toml_path = parent_job / "prepared-task.toml"
    if prepared_toml_path.is_file():
        try:
            prepared_toml_data = tomllib.loads(prepared_toml_path.read_text(encoding="utf-8"))
        except (OSError, tomllib.TOMLDecodeError):
            prepared_toml_data = {}

    runtime_toml_candidates = [prepared_toml_path]
    cfg_task_path = (config.get("task") or {}).get("path")
    if isinstance(cfg_task_path, str) and cfg_task_path:
        runtime_toml_candidates.append(Path(cfg_task_path) / "task.toml")
    runtime_toml_candidates.append(task_dir / "task.toml")

    for candidate_toml in runtime_toml_candidates:
        if candidate_toml.is_file():
            try:
                parsed_toml = tomllib.loads(candidate_toml.read_text(encoding="utf-8"))
                if not base_commit:
                    base_commit = parsed_toml.get("metadata", {}).get("base_commit")
                if not task_network_policy:
                    task_network_policy = {
                        "environment": parsed_toml.get("environment", {}).get("network_mode", "no-network"),
                        "agent": parsed_toml.get("agent", {}).get("network_mode", "no-network"),
                        "verifier": parsed_toml.get("verifier", {}).get("network_mode", "no-network"),
                    }
            except (OSError, tomllib.TOMLDecodeError):
                pass

    runtime_image_id = _resolve_runtime_image_id(
        trial_dir,
        parent_job,
        trial_result,
        config,
        verifier_reward_json,
        prepared_toml_data,
    )

    agent_cfg = config.get("agent") or {}
    agent_info = trial_result.get("agent_info") or {}
    agent_name = agent_info.get("name") or agent_cfg.get("name") or "unknown"
    agent_version = agent_info.get("version") or (agent_cfg.get("kwargs") or {}).get("version")
    model_info = agent_info.get("model_info") or {}
    model = model_info.get("name") or agent_cfg.get("model_name") or "unknown"
    reasoning_effort = (agent_cfg.get("kwargs") or {}).get("reasoning_effort")

    env_cfg = config.get("environment") or {}
    resource_limits = {
        "cpu_enforcement_policy": env_cfg.get("cpu_enforcement_policy"),
        "memory_enforcement_policy": env_cfg.get("memory_enforcement_policy"),
        "override_cpus": env_cfg.get("override_cpus"),
        "override_memory_mb": env_cfg.get("override_memory_mb"),
        "override_gpus": env_cfg.get("override_gpus"),
    }
    extra_allowed_hosts = sorted(
        set(agent_cfg.get("extra_allowed_hosts") or []) | set(env_cfg.get("extra_allowed_hosts") or [])
    )
    network_policy = {
        **task_network_policy,
        "extra_allowed_hosts": extra_allowed_hosts,
    }

    rewards_map = (trial_result.get("verifier_result") or {}).get("rewards") or {}
    raw_reward = rewards_map.get("reward")
    reward: int | float | None = raw_reward if _is_valid_reward(raw_reward) else None

    rubric_data: dict[str, Any] | None = None
    rubric_file = trial_dir / "verifier" / "rubric.json"
    if rubric_file.is_file():
        try:
            parsed_rubric = json.loads(rubric_file.read_text(encoding="utf-8"))
            if isinstance(parsed_rubric, dict) and _is_valid_rubric_tree(parsed_rubric.get("rubric")):
                rubric_data = parsed_rubric["rubric"]
        except (OSError, json.JSONDecodeError):
            pass
    if rubric_data is None:
        flat_rubric = {
            k[len("rubric."):]: v
            for k, v in rewards_map.items()
            if isinstance(k, str)
            and k.startswith("rubric.")
            and len(k) > len("rubric.")
            and all(_RUBRIC_SEGMENT_RE.fullmatch(seg) for seg in k[len("rubric."):].split("."))
            and _is_valid_reward(v)
        }
        if flat_rubric:
            rubric_data = flat_rubric

    reward_type = "float" if (rubric_data is not None or (isinstance(reward, float) and reward not in (0.0, 1.0))) else "binary"

    started = _parse_iso(trial_result.get("started_at"))
    finished = _parse_iso(trial_result.get("finished_at"))
    wall_clock_sec = round((finished - started).total_seconds(), 3) if started and finished else None

    agent_res = trial_result.get("agent_result") or {}
    traj_metrics: dict[str, Any] = {}
    traj_path = trial_dir / "agent" / "trajectory.json"
    if traj_path.is_file():
        try:
            traj_metrics = json.loads(traj_path.read_text(encoding="utf-8")).get("final_metrics") or {}
        except (OSError, json.JSONDecodeError):
            pass

    input_tokens = agent_res.get("n_input_tokens")
    if input_tokens is None:
        input_tokens = traj_metrics.get("total_prompt_tokens")
    cached_tokens = agent_res.get("n_cache_tokens")
    if cached_tokens is None:
        cached_tokens = traj_metrics.get("total_cached_tokens")
    output_tokens = agent_res.get("n_output_tokens")
    if output_tokens is None:
        output_tokens = traj_metrics.get("total_completion_tokens")

    raw_cost_usd = agent_res.get("cost_usd")
    if raw_cost_usd is None:
        raw_cost_usd = traj_metrics.get("total_cost_usd")
    cost_usd: float | None = float(raw_cost_usd) if _is_finite_nonneg_number(raw_cost_usd) else None

    collection_status = _read_optional_text(
        trial_dir / "artifacts" / "logs" / "artifacts" / "collection-status.txt"
    ) or "missing"

    hack_screen_status = "not_run"
    hack_screen_hits = 0
    if run_hack_screen:
        screen_res = rollout_hack_screen.scan_trial(trial_dir, ruleset="auto", repo_root=repo_root)
        hack_screen_status = screen_res["status"]
        hack_screen_hits = screen_res["total_hits"]

    cost_recon = reconcile_trial_costs(trial_dir, ledger_usd=raw_cost_usd)

    exclusion_reasons: list[str] = []
    exc_info = trial_result.get("exception_info")
    if exc_info:
        exc_type = exc_info.get("exception_type") if isinstance(exc_info, dict) else str(exc_info)
        exclusion_reasons.append(f"exception:{exc_type}")
    if reward is None:
        exclusion_reasons.append("missing_reward")
    if trial_result.get("reward_valid") is False:
        exclusion_reasons.append("reward_invalid")
    if exclude_flagged and hack_screen_status == "flagged":
        exclusion_reasons.append(f"hack_screen_flagged:{hack_screen_hits}")
    if schema_version == RECEIPT_SCHEMA_VERSION_V2 and cost_recon["status"] in (
        "mismatch",
        "invalid_ledger",
        "overflow_invalid",
    ):
        exclusion_reasons.append(f"cost_reconciliation:{cost_recon['status']}")

    receipt: dict[str, Any] = {
        "schema_version": schema_version,
        "job_dir": str(parent_job),
        "trial_dir": str(trial_dir),
        "trial_name": trial_result.get("trial_name") or trial_dir.name,
        "task_id": task_id,
        "base_commit": base_commit,
        "image_id": runtime_image_id,
        "harbor_version": _detect_harbor_version(parent_job, trial_result, harbor_version),
        "agent": agent_name,
        "agent_version": agent_version,
        "model": model,
        "reasoning_effort": reasoning_effort,
        "network_policy": network_policy,
        "resource_limits": resource_limits,
        "reward_type": reward_type,
        "reward": reward,
        "wall_clock_sec": wall_clock_sec,
        "input_tokens": input_tokens if _is_finite_nonneg_number(input_tokens) else None,
        "cached_tokens": cached_tokens if _is_finite_nonneg_number(cached_tokens) else None,
        "output_tokens": output_tokens if _is_finite_nonneg_number(output_tokens) else None,
        "cost_usd": cost_usd,
        "collection_status": collection_status,
        "hack_screen_status": hack_screen_status,
        "hack_screen_hits": hack_screen_hits,
        "excluded": bool(exclusion_reasons),
        "exclusion_reasons": exclusion_reasons,
    }
    if rubric_data is not None:
        receipt["rubric"] = rubric_data

    if schema_version == RECEIPT_SCHEMA_VERSION_V2:
        vr_prov = verifier_reward_json.get("runtime_provenance")
        if not isinstance(vr_prov, Mapping):
            vr_prov = {}

        snapshot = compute_task_snapshot_hashes(task_dir) if task_dir.is_dir() else {
            "verifier_tree_sha256": None,
            "instruction_sha256": None,
            "task_toml_sha256": None,
            "dockerfile_sha256": None,
        }
        has_runtime_snapshot = all(
            isinstance(vr_prov.get(k), str) and SHA256_HEX_RE.fullmatch(vr_prov[k])
            for k in ("verifier_tree_sha256", "instruction_sha256", "task_toml_sha256", "dockerfile_sha256")
        )
        provenance_source = "container_runtime" if has_runtime_snapshot else "worktree_at_emit"

        solution_patch_path = trial_dir / "artifacts" / "logs" / "artifacts" / "solution.patch"
        if not solution_patch_path.is_file():
            solution_patch_path = trial_dir / "verifier" / "agent-changes.patch"

        runtime_provenance = {
            "image_id": runtime_image_id,
            "image_id_immutable": is_immutable_image_id(runtime_image_id),
            "provenance_source": provenance_source,
            "git_head_sha": vr_prov.get("git_head_sha") or base_commit,
            "verifier_tree_sha256": vr_prov.get("verifier_tree_sha256") or snapshot["verifier_tree_sha256"],
            "instruction_sha256": vr_prov.get("instruction_sha256") or snapshot["instruction_sha256"],
            "task_toml_sha256": vr_prov.get("task_toml_sha256") or snapshot["task_toml_sha256"],
            "dockerfile_sha256": vr_prov.get("dockerfile_sha256") or snapshot["dockerfile_sha256"],
            "solution_patch_sha256": vr_prov.get("solution_patch_sha256") or sha256_file(solution_patch_path),
            "reward_json_sha256": sha256_file(verifier_reward_path),
            "test_stdout_sha256": sha256_file(test_stdout_path),
        }

        vr_regrade = verifier_reward_json.get("regrade")
        if not isinstance(vr_regrade, Mapping):
            vr_regrade = {}
        eff_regrade_only = bool(regrade_only or vr_regrade.get("regrade_only", False))
        eff_regrade_of = regrade_of_trial_id or vr_regrade.get("regrade_of_trial_id")
        eff_source_sha = source_artifact_sha256 or vr_regrade.get("source_artifact_sha256")
        if eff_regrade_only and eff_source_sha is None:
            eff_source_sha = runtime_provenance["solution_patch_sha256"]

        regrade_block = {
            "regrade_only": eff_regrade_only,
            "regrade_of_trial_id": eff_regrade_of if eff_regrade_only else None,
            "source_artifact_sha256": eff_source_sha if eff_regrade_only else None,
        }

        receipt["runtime_provenance"] = runtime_provenance
        receipt["regrade"] = regrade_block
        receipt["cost_reconciliation"] = cost_recon
        receipt["receipt_sha256"] = compute_receipt_sha256(receipt)

    return receipt


def emit_receipts_for_paths(
    paths: list[Path],
    *,
    harbor_version: str | None = None,
    run_hack_screen: bool = False,
    exclude_flagged: bool = False,
    repo_root: Path = REPO_ROOT,
    regrade_only: bool = False,
    regrade_of_trial_id: str | None = None,
    source_artifact_sha256: str | None = None,
    schema_version: str = RECEIPT_SCHEMA_VERSION_V2,
) -> list[dict[str, Any]]:
    receipts: list[dict[str, Any]] = []
    for raw in paths:
        trials = rollout_hack_screen.discover_trial_dirs(raw)
        job_dir = raw.parent if len(trials) == 1 and trials[0].resolve() == raw.resolve() else raw
        for trial_dir in trials:
            receipts.append(
                emit_trial_receipt(
                    trial_dir,
                    job_dir=job_dir,
                    harbor_version=harbor_version,
                    run_hack_screen=run_hack_screen,
                    exclude_flagged=exclude_flagged,
                    repo_root=repo_root,
                    regrade_only=regrade_only,
                    regrade_of_trial_id=regrade_of_trial_id,
                    source_artifact_sha256=source_artifact_sha256,
                    schema_version=schema_version,
                )
            )
    return receipts


def _rewards_match(expected: Any, observed: Any) -> bool:
    if expected is None and observed is None:
        return True
    if not _is_valid_reward(expected) or not _is_valid_reward(observed):
        return False
    return math.isclose(float(expected), float(observed), rel_tol=0.0, abs_tol=1e-9)


def verify_receipt(
    receipt: Mapping[str, Any],
    *,
    allow_v1_legacy: bool = False,
    strict: bool = False,
    check_snapshot: bool = False,
    check_disk_artifacts: bool = True,
    require_disk_artifacts: bool = False,
    check_disk_costs: bool = True,
    allow_worktree_provenance: bool = False,
    repo_root: Path = REPO_ROOT,
    artifacts_root: Path | None = None,
) -> dict[str, Any]:
    """Verify a single evaluation receipt's integrity digest, on-disk artifacts, provenance, and costs."""
    errors: list[str] = []
    schema = receipt.get("schema_version")
    trial_name = str(receipt.get("trial_name") or "<unknown>")
    task_id = str(receipt.get("task_id") or "<unknown>")

    if schema == RECEIPT_SCHEMA_VERSION_V1:
        if not allow_v1_legacy or strict:
            errors.append(
                "LEGACY_V1_REJECTED: eval_receipt/v1 requires --allow-v1-legacy (and is forbidden in strict mode); "
                "re-emit as eval_receipt/v2"
            )
        else:
            reward = receipt.get("reward")
            if reward is not None and not _is_valid_reward(reward):
                errors.append(f"INVALID_REWARD: reward {reward!r} is outside [0.0, 1.0] or non-finite")
        return {
            "trial_name": trial_name,
            "task_id": task_id,
            "schema_version": schema,
            "ok": not errors,
            "errors": errors,
        }

    if schema != RECEIPT_SCHEMA_VERSION_V2:
        errors.append(f"UNSUPPORTED_SCHEMA: expected {RECEIPT_SCHEMA_VERSION_V2!r}, got {schema!r}")
        return {
            "trial_name": trial_name,
            "task_id": task_id,
            "schema_version": schema,
            "ok": False,
            "errors": errors,
        }

    # 1. Verify canonical receipt_sha256 integrity digest
    recorded_sha = receipt.get("receipt_sha256")
    if not isinstance(recorded_sha, str) or not SHA256_HEX_RE.fullmatch(recorded_sha):
        errors.append("MISSING_OR_INVALID_RECEIPT_SHA256: receipt_sha256 must be a 64-char lowercase hex SHA-256")
    else:
        try:
            computed_sha = compute_receipt_sha256(receipt)
        except ValueError as exc:
            errors.append(f"NON_CANONICAL_JSON: {exc}")
        else:
            if computed_sha != recorded_sha:
                errors.append(
                    f"RECEIPT_SHA256_MISMATCH: recorded={recorded_sha} computed={computed_sha}"
                )

    # 2. Verify reward bounds [0.0, 1.0]
    reward = receipt.get("reward")
    if reward is None:
        if not receipt.get("excluded"):
            errors.append("MISSING_REWARD_NOT_EXCLUDED: receipt has reward=None without excluded=True")
    elif not _is_valid_reward(reward):
        errors.append(f"INVALID_REWARD: reward {reward!r} must be finite within [0.0, 1.0] (non-bool)")

    # 3. Verify runtime_provenance structure, image_id agreement/immutability, and hash formats
    prov = receipt.get("runtime_provenance")
    if not isinstance(prov, Mapping):
        errors.append("MISSING_RUNTIME_PROVENANCE: eval_receipt/v2 requires runtime_provenance object")
        prov = {}
    else:
        missing_keys = [k for k in RUNTIME_PROVENANCE_KEYS if k not in prov]
        if missing_keys:
            errors.append(f"INCOMPLETE_RUNTIME_PROVENANCE: missing keys {missing_keys}")

        top_img = receipt.get("image_id")
        prov_img = prov.get("image_id")
        if top_img != prov_img:
            errors.append(
                f"IMAGE_ID_MISMATCH: top-level image_id={top_img!r} != runtime_provenance.image_id={prov_img!r}"
            )
        if prov_img is not None and (not isinstance(prov_img, str) or not prov_img.strip()):
            errors.append(f"INVALID_IMAGE_ID: image_id must be a non-empty string or null, got {prov_img!r}")
        img_immutable = is_immutable_image_id(prov_img)
        if prov.get("image_id_immutable") is not None and prov.get("image_id_immutable") is not img_immutable:
            errors.append(
                f"IMAGE_ID_IMMUTABLE_FLAG_MISMATCH: recorded={prov.get('image_id_immutable')!r} actual={img_immutable!r}"
            )
        if strict and not img_immutable:
            errors.append(
                f"NON_IMMUTABLE_IMAGE_ID: strict verification requires immutable sha256 image digest, got {prov_img!r}"
            )

        prov_src = prov.get("provenance_source")
        if prov_src not in ("container_runtime", "worktree_at_emit"):
            errors.append(
                f"INVALID_PROVENANCE_SOURCE: expected 'container_runtime' or 'worktree_at_emit', got {prov_src!r}"
            )
        elif strict and not allow_worktree_provenance and prov_src != "container_runtime":
            errors.append(
                "WORKTREE_PROVENANCE_REJECTED: strict verification requires runtime-emitted provenance "
                "(pass --allow-worktree-provenance to accept worktree_at_emit hashes)"
            )

        git_head = prov.get("git_head_sha")
        if git_head is not None and (not isinstance(git_head, str) or not SHA1_HEX_RE.fullmatch(git_head)):
            errors.append(f"INVALID_GIT_HEAD_SHA: expected 40-char hex, got {git_head!r}")
        for hash_key in (
            "verifier_tree_sha256",
            "instruction_sha256",
            "task_toml_sha256",
            "dockerfile_sha256",
            "solution_patch_sha256",
            "reward_json_sha256",
            "test_stdout_sha256",
        ):
            val = prov.get(hash_key)
            if val is not None and (not isinstance(val, str) or not SHA256_HEX_RE.fullmatch(val)):
                errors.append(f"INVALID_SHA256_{hash_key.upper()}: got {val!r}")

    # Resolve persisted trial directory for on-disk re-derivation
    candidate_trial_dir: Path | None = None
    if isinstance(receipt.get("trial_dir"), str) and receipt["trial_dir"]:
        candidate_trial_dir = Path(receipt["trial_dir"])
    elif artifacts_root is not None and trial_name != "<unknown>":
        candidate_trial_dir = artifacts_root / trial_name
    elif isinstance(receipt.get("job_dir"), str) and receipt["job_dir"] and trial_name != "<unknown>":
        candidate_trial_dir = Path(receipt["job_dir"]) / trial_name

    # 4. Verify regrade metadata consistency
    regrade = receipt.get("regrade")
    is_regrade = False
    if not isinstance(regrade, Mapping) or not isinstance(regrade.get("regrade_only"), bool):
        errors.append("INVALID_REGRADE_BLOCK: eval_receipt/v2 requires regrade object with boolean regrade_only")
    else:
        is_regrade = regrade["regrade_only"]
        if not is_regrade:
            if regrade.get("regrade_of_trial_id") is not None or regrade.get("source_artifact_sha256") is not None:
                errors.append(
                    "INCONSISTENT_REGRADE_METADATA: regrade_only=false must not carry non-null "
                    "regrade_of_trial_id or source_artifact_sha256"
                )
        else:
            if not isinstance(regrade.get("regrade_of_trial_id"), str) or not regrade["regrade_of_trial_id"].strip():
                errors.append("REGRADE_MISSING_SOURCE_TRIAL_ID: regrade_only=true requires non-empty regrade_of_trial_id")
            src_sha = regrade.get("source_artifact_sha256")
            if not isinstance(src_sha, str) or not SHA256_HEX_RE.fullmatch(src_sha):
                errors.append("REGRADE_MISSING_SOURCE_SHA256: regrade_only=true requires 64-hex source_artifact_sha256")
            if not isinstance(prov.get("reward_json_sha256"), str) or not SHA256_HEX_RE.fullmatch(prov["reward_json_sha256"]):
                errors.append("UNBACKED_REGRADE_ARTIFACT: regrade_only=true requires runtime_provenance.reward_json_sha256")
            if not isinstance(prov.get("test_stdout_sha256"), str) or not SHA256_HEX_RE.fullmatch(prov["test_stdout_sha256"]):
                errors.append("UNBACKED_REGRADE_ARTIFACT: regrade_only=true requires runtime_provenance.test_stdout_sha256")

    # 5. Re-derive on-disk artifacts and actual reward value for ALL receipts when trial_dir exists (or required)
    must_check_disk = is_regrade or require_disk_artifacts
    if check_disk_artifacts or must_check_disk:
        if candidate_trial_dir is None or not candidate_trial_dir.is_dir():
            if must_check_disk:
                errors.append(
                    f"UNBACKED_TRIAL_ARTIFACTS: persisted trial directory not found on disk: {candidate_trial_dir}"
                )
        else:
            disk_reward_json_path = candidate_trial_dir / "verifier" / "reward.json"
            disk_reward_txt_path = candidate_trial_dir / "verifier" / "reward.txt"
            disk_stdout_path = candidate_trial_dir / "verifier" / "test-stdout.txt"
            disk_result_path = candidate_trial_dir / "result.json"

            expected_reward_sha = prov.get("reward_json_sha256")
            expected_stdout_sha = prov.get("test_stdout_sha256")

            disk_reward_sha = sha256_file(disk_reward_json_path)
            if disk_reward_sha is None:
                if must_check_disk or expected_reward_sha is not None:
                    errors.append(
                        f"UNBACKED_REGRADE_ARTIFACT: missing verifier/reward.json in {candidate_trial_dir}"
                    )
            else:
                if expected_reward_sha and disk_reward_sha != expected_reward_sha:
                    errors.append(
                        f"ARTIFACT_HASH_MISMATCH: reward.json disk={disk_reward_sha} receipt={expected_reward_sha}"
                    )
                disk_rj = _read_optional_json(disk_reward_json_path)
                if "reward" in disk_rj and not _rewards_match(reward, disk_rj["reward"]):
                    errors.append(
                        f"REWARD_DISK_MISMATCH: receipt reward={reward!r} != verifier/reward.json reward={disk_rj['reward']!r}"
                    )
                disk_regrade_meta = disk_rj.get("regrade")
                if isinstance(disk_regrade_meta, Mapping) and disk_regrade_meta.get("regrade_only") is True and not is_regrade:
                    errors.append(
                        "REGRADE_FLAG_TAMPERED: verifier/reward.json marks regrade_only=true but receipt claims false"
                    )

            if disk_reward_txt_path.is_file():
                raw_txt = _read_optional_text(disk_reward_txt_path)
                if raw_txt is not None:
                    try:
                        txt_val = float(raw_txt)
                    except ValueError:
                        errors.append(f"INVALID_DISK_REWARD_TXT: {raw_txt!r}")
                    else:
                        if not _rewards_match(reward, txt_val):
                            errors.append(
                                f"REWARD_DISK_MISMATCH: receipt reward={reward!r} != verifier/reward.txt reward={txt_val!r}"
                            )

            if disk_result_path.is_file():
                disk_res = _read_optional_json(disk_result_path)
                disk_trial_name = disk_res.get("trial_name")
                if (
                    isinstance(disk_trial_name, str)
                    and disk_trial_name.strip()
                    and trial_name != "<unknown>"
                    and disk_trial_name.strip() != trial_name
                ):
                    errors.append(
                        f"TRIAL_NAME_DISK_MISMATCH: receipt trial_name={trial_name!r} "
                        f"!= result.json trial_name={disk_trial_name.strip()!r}"
                    )
                disk_res_reward = ((disk_res.get("verifier_result") or {}).get("rewards") or {}).get("reward")
                if disk_res_reward is not None and _is_valid_reward(disk_res_reward):
                    if not _rewards_match(reward, disk_res_reward):
                        errors.append(
                            f"REWARD_DISK_MISMATCH: receipt reward={reward!r} != result.json reward={disk_res_reward!r}"
                        )

            disk_stdout_sha = sha256_file(disk_stdout_path)
            if disk_stdout_sha is None:
                if must_check_disk or expected_stdout_sha is not None:
                    errors.append(
                        f"UNBACKED_REGRADE_ARTIFACT: missing verifier/test-stdout.txt in {candidate_trial_dir}"
                    )
            elif expected_stdout_sha and disk_stdout_sha != expected_stdout_sha:
                errors.append(
                    f"ARTIFACT_HASH_MISMATCH: test-stdout.txt disk={disk_stdout_sha} receipt={expected_stdout_sha}"
                )

            # For regrade receipts, cross-check source_artifact_sha256 against persisted candidate patch
            if is_regrade and isinstance(regrade, Mapping):
                src_sha = regrade.get("source_artifact_sha256")
                patch_candidates = [
                    candidate_trial_dir / "artifacts" / "logs" / "artifacts" / "solution.patch",
                    candidate_trial_dir / "verifier" / "agent-changes.patch",
                ]
                orig_id = regrade.get("regrade_of_trial_id")
                if isinstance(orig_id, str) and orig_id:
                    patch_candidates.append(
                        candidate_trial_dir.parent / orig_id / "artifacts" / "logs" / "artifacts" / "solution.patch"
                    )
                    patch_candidates.append(
                        candidate_trial_dir.parent / orig_id / "verifier" / "agent-changes.patch"
                    )
                existing_patches = [p for p in patch_candidates if p.is_file()]
                if existing_patches:
                    matched_patch = any(sha256_file(p) == src_sha for p in existing_patches)
                    if not matched_patch:
                        errors.append(
                            f"REGRADE_SOURCE_ARTIFACT_MISMATCH: source_artifact_sha256={src_sha} "
                            "does not match persisted candidate patch on disk"
                        )

    # 6. Verify multi-session cost reconciliation
    cost_recon = receipt.get("cost_reconciliation")
    if not isinstance(cost_recon, Mapping):
        errors.append("MISSING_COST_RECONCILIATION: eval_receipt/v2 requires cost_reconciliation object")
    else:
        recon_status = cost_recon.get("status")
        if recon_status in ("mismatch", "invalid_ledger", "overflow_invalid", "missing_ledger"):
            errors.append(f"COST_RECONCILIATION_FAILED: status={recon_status!r}")
        ledger_usd = cost_recon.get("ledger_usd")
        reconciled_usd = cost_recon.get("reconciled_usd")
        if ledger_usd is not None and reconciled_usd is not None:
            if not _is_finite_nonneg_number(ledger_usd) or not _is_finite_nonneg_number(reconciled_usd):
                errors.append("INVALID_COST_RECONCILIATION: ledger_usd and reconciled_usd must be finite non-negative numbers")
            else:
                delta = abs(float(ledger_usd) - float(reconciled_usd))
                tol = cost_reconciliation_tolerance(float(reconciled_usd))
                if delta > tol + 1e-12:
                    errors.append(
                        f"COST_RECONCILIATION_MISMATCH: abs(ledger_usd={ledger_usd} - "
                        f"reconciled_usd={reconciled_usd})={delta:.6f} > tolerance {tol:.6f}"
                    )
        if check_disk_costs and candidate_trial_dir is not None and candidate_trial_dir.is_dir():
            disk_recon = reconcile_trial_costs(
                candidate_trial_dir,
                ledger_usd=ledger_usd if ledger_usd is not None else receipt.get("cost_usd"),
            )
            if disk_recon["status"] in ("mismatch", "invalid_ledger", "overflow_invalid", "missing_ledger"):
                errors.append(
                    f"DISK_COST_RECONCILIATION_MISMATCH: status={disk_recon['status']} "
                    f"ledger_usd={disk_recon['ledger_usd']} vs disk reconciled_usd={disk_recon['reconciled_usd']} "
                    f"(delta={disk_recon['delta_usd']}, tol={disk_recon['tolerance_usd']})"
                )

    # 7. Optional full task snapshot verification (G4-03)
    if check_snapshot:
        task_dir = repo_root / "tasks" / task_id
        if not task_dir.is_dir():
            errors.append(f"SNAPSHOT_TASK_NOT_FOUND: {task_dir}")
        else:
            snap = compute_task_snapshot_hashes(task_dir)
            for key in ("verifier_tree_sha256", "instruction_sha256", "task_toml_sha256", "dockerfile_sha256"):
                expected_hash = snap[key]
                if expected_hash == MISSING_SNAPSHOT_SENTINEL or prov.get(key) != expected_hash:
                    errors.append(
                        f"{key.upper()}_MISMATCH: receipt={prov.get(key)} current={expected_hash}"
                    )

    return {
        "trial_name": trial_name,
        "task_id": task_id,
        "schema_version": schema,
        "ok": not errors,
        "errors": errors,
    }


def verify_receipts(
    receipts: Sequence[Mapping[str, Any]],
    *,
    allow_v1_legacy: bool = False,
    strict: bool = False,
    check_snapshot: bool = False,
    check_disk_artifacts: bool = True,
    require_disk_artifacts: bool = False,
    check_disk_costs: bool = True,
    allow_worktree_provenance: bool = False,
    repo_root: Path = REPO_ROOT,
    artifacts_root: Path | None = None,
) -> dict[str, Any]:
    results = [
        verify_receipt(
            rec,
            allow_v1_legacy=allow_v1_legacy,
            strict=strict,
            check_snapshot=check_snapshot,
            check_disk_artifacts=check_disk_artifacts,
            require_disk_artifacts=require_disk_artifacts,
            check_disk_costs=check_disk_costs,
            allow_worktree_provenance=allow_worktree_provenance,
            repo_root=repo_root,
            artifacts_root=artifacts_root,
        )
        for rec in receipts
    ]
    failed = [r for r in results if not r["ok"]]
    return {
        "total": len(results),
        "passed": len(results) - len(failed),
        "failed": len(failed),
        "ok": not failed,
        "results": results,
    }


def _group_label(receipt: Mapping[str, Any]) -> str:
    return f"{receipt.get('model') or 'unknown'}--{receipt.get('reasoning_effort') or 'default'}--{receipt.get('agent') or 'unknown'}"


def _is_regrade_only(receipt: Mapping[str, Any]) -> bool:
    regrade = receipt.get("regrade")
    if isinstance(regrade, Mapping):
        return bool(regrade.get("regrade_only", False))
    return bool(receipt.get("regrade_only", False))


def _assert_unique_trials(
    receipts: Sequence[Mapping[str, Any]],
    *,
    enforce_unique_trial_dir: bool = False,
) -> None:
    """Reject duplicate `(job_dir, trial_name)`, `receipt_sha256`, or resolved `trial_dir` entries."""
    seen_trial_keys: set[tuple[str, str, str]] = set()
    seen_digests: set[str] = set()
    seen_trial_dirs: set[tuple[str, bool]] = set()
    for idx, rec in enumerate(receipts):
        digest = rec.get("receipt_sha256")
        if isinstance(digest, str) and digest:
            if digest in seen_digests:
                raise ValueError(
                    f"duplicate receipt_sha256 {digest} detected at index {idx} "
                    f"(trial_name={rec.get('trial_name')!r})"
                )
            seen_digests.add(digest)

        regrade_flag = _is_regrade_only(rec)
        trial_name = rec.get("trial_name")
        if isinstance(trial_name, str) and trial_name.strip():
            # Include group label and regrade flag so distinct synthetic groups or a forensic regrade
            # alongside an original trial are only flagged when the same trial is repeated.
            key = (
                str(rec.get("job_dir") or ""),
                trial_name.strip(),
                f"{_group_label(rec)}|regrade={regrade_flag}",
            )
            if key in seen_trial_keys:
                raise ValueError(
                    f"duplicate trial ({key[0]!r}, {key[1]!r}) detected at index {idx}"
                )
            seen_trial_keys.add(key)

        if enforce_unique_trial_dir:
            raw_tdir = rec.get("trial_dir")
            if isinstance(raw_tdir, str) and raw_tdir.strip():
                resolved_tdir = str(Path(raw_tdir.strip()).resolve())
                tdir_key = (resolved_tdir, regrade_flag)
                if tdir_key in seen_trial_dirs:
                    raise ValueError(
                        f"DUPLICATE_TRIAL_DIR: resolved trial_dir {resolved_tdir!r} "
                        f"repeated at index {idx} (trial_name={rec.get('trial_name')!r})"
                    )
                seen_trial_dirs.add(tdir_key)


def summarize_receipts(
    receipts: list[dict[str, Any]],
    *,
    include_excluded: bool = False,
    include_regrade_only: bool = False,
    compare: tuple[str, str] | None = None,
    bootstrap_samples: int = 2000,
    seed: int = 42,
    full_solve_threshold: float = 1.0,
    allow_v1_legacy: bool = False,
    strict_calibration: bool = False,
    allow_worktree_provenance: bool = False,
    repo_root: Path = REPO_ROOT,
) -> dict[str, Any]:
    if not _is_valid_reward(full_solve_threshold) or float(full_solve_threshold) <= 0.0:
        raise ValueError("full_solve_threshold must be a finite positive number")
    threshold = float(full_solve_threshold)

    if strict_calibration and allow_v1_legacy:
        raise ValueError("--strict-calibration requires eval_receipt/v2 and cannot be combined with --allow-v1-legacy")
    if strict_calibration and include_regrade_only:
        raise ValueError("--strict-calibration forbids --include-regrade-only")

    _assert_unique_trials(receipts, enforce_unique_trial_dir=strict_calibration)

    allowed_schemas = {RECEIPT_SCHEMA_VERSION_V2}
    if allow_v1_legacy:
        allowed_schemas.add(RECEIPT_SCHEMA_VERSION_V1)

    snapshot_cache: dict[str, dict[str, str]] = {}
    forensic_regrade_only: list[dict[str, Any]] = []
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)

    for rec in receipts:
        schema = rec.get("schema_version")
        if schema not in allowed_schemas:
            raise ValueError(
                f"unsupported receipt schema_version: {schema!r} "
                f"(pass --allow-v1-legacy to read {RECEIPT_SCHEMA_VERSION_V1!r})"
            )
        raw_reward = rec.get("reward")
        if raw_reward is not None and not _is_valid_reward(raw_reward):
            raise ValueError(f"invalid reward value in receipt {rec.get('trial_name')!r}: {raw_reward!r}")

        if _is_regrade_only(rec):
            forensic_regrade_only.append(
                {
                    "trial_name": rec.get("trial_name"),
                    "task_id": rec.get("task_id"),
                    "group_id": _group_label(rec),
                    "reward": rec.get("reward"),
                    "regrade": rec.get("regrade"),
                }
            )
            if strict_calibration or not include_regrade_only:
                continue

        if strict_calibration:
            check = verify_receipt(
                rec,
                allow_v1_legacy=False,
                strict=True,
                check_snapshot=False,
                check_disk_artifacts=True,
                check_disk_costs=True,
                allow_worktree_provenance=allow_worktree_provenance,
                repo_root=repo_root,
            )
            if not check["ok"]:
                raise ValueError(
                    f"strict calibration rejected receipt {rec.get('trial_name')!r}: "
                    + "; ".join(check["errors"])
                )
            task_id = str(rec.get("task_id") or "")
            if task_id not in snapshot_cache:
                task_dir = repo_root / "tasks" / task_id
                if not task_dir.is_dir():
                    raise ValueError(
                        f"strict calibration could not locate task snapshot directory: {task_dir}"
                    )
                snapshot_cache[task_id] = compute_task_snapshot_hashes(task_dir)
            snap = snapshot_cache[task_id]
            prov = rec.get("runtime_provenance") or {}
            for snap_key in ("verifier_tree_sha256", "instruction_sha256", "task_toml_sha256", "dockerfile_sha256"):
                expected_hash = snap[snap_key]
                if expected_hash == MISSING_SNAPSHOT_SENTINEL or prov.get(snap_key) != expected_hash:
                    raise ValueError(
                        f"Holdout Re-Eval Lock violation for {task_id} ({rec.get('trial_name')}): "
                        f"{snap_key} mismatch (receipt={prov.get(snap_key)}, current={expected_hash})"
                    )

        grouped[_group_label(rec)].append(rec)

    group_summaries: list[dict[str, Any]] = []
    valid_by_group: dict[str, list[dict[str, Any]]] = {}

    for group_id in sorted(grouped):
        all_items = grouped[group_id]
        valid = [r for r in all_items if include_excluded or not r.get("excluded")]
        valid = [r for r in valid if _is_valid_reward(r.get("reward"))]
        valid_by_group[group_id] = valid

        rewards = [float(r["reward"]) for r in valid]
        n_valid = len(valid)
        n_pass = sum(1 for val in rewards if val >= threshold)
        pass_rate = round(100.0 * n_pass / n_valid, 2) if n_valid else None
        wilson = wilson_ci_95(n_pass, n_valid)
        mean_score = _round_or_none(sum(rewards) / n_valid, 6) if n_valid else None
        mean_boot = bootstrap_mean_ci_95(rewards, n_resamples=bootstrap_samples, seed=seed)
        trial_std = _round_or_none(sample_std([val * 100.0 for val in rewards]), 2)

        costs = [float(r["cost_usd"]) for r in valid if _is_finite_nonneg_number(r.get("cost_usd"))]
        latencies = [float(r["wall_clock_sec"]) for r in valid if _is_finite_nonneg_number(r.get("wall_clock_sec"))]
        avg_cost = _round_or_none(sum(costs) / len(costs), 6) if costs else None
        avg_lat = _round_or_none(sum(latencies) / len(latencies), 3) if latencies else None

        group_summaries.append({
            "group_id": group_id,
            "total_receipts": len(all_items),
            "valid_trials": n_valid,
            "excluded_trials": len(all_items) - n_valid,
            "passed_trials": n_pass,
            "pass_rate": pass_rate,
            "full_solve_rate": pass_rate,
            "full_solve_threshold": threshold,
            "mean_score": mean_score,
            "mean_score_bootstrap_ci_95": mean_boot,
            "wilson_ci_95": wilson,
            "sample_std_ddof1": trial_std,
            "avg_cost_usd": avg_cost,
            "total_cost_usd": _round_or_none(sum(costs), 6) if costs else None,
            "avg_wall_clock_sec": avg_lat,
        })

    comparison: dict[str, Any] | None = None
    if compare is not None:
        g_a, g_b = compare
        if g_a not in valid_by_group or g_b not in valid_by_group:
            raise ValueError(f"compare groups must exist in receipts; available: {sorted(valid_by_group)}")
        by_task_a: dict[str, list[float]] = defaultdict(list)
        by_task_b: dict[str, list[float]] = defaultdict(list)
        for r in valid_by_group[g_a]:
            by_task_a[r["task_id"]].append(float(r["reward"]))
        for r in valid_by_group[g_b]:
            by_task_b[r["task_id"]].append(float(r["reward"]))

        common_tasks = sorted(set(by_task_a) & set(by_task_b))
        b_only_a = 0
        c_only_b = 0
        aligned_pairs: list[tuple[float, float]] = []
        for task in common_tasks:
            k = min(len(by_task_a[task]), len(by_task_b[task]))
            for idx in range(k):
                ra, rb = by_task_a[task][idx], by_task_b[task][idx]
                aligned_pairs.append((ra, rb))
                pass_a = ra >= threshold
                pass_b = rb >= threshold
                if pass_a and not pass_b:
                    b_only_a += 1
                elif not pass_a and pass_b:
                    c_only_b += 1

        comparison = {
            "group_a": g_a,
            "group_b": g_b,
            "common_tasks": len(common_tasks),
            "paired_trials": len(aligned_pairs),
            "discordant_a_pass_b_fail": b_only_a,
            "discordant_a_fail_b_pass": c_only_b,
            "mcnemar_exact_p_two_sided": round(mcnemar_exact_two_sided(b_only_a, c_only_b), 6),
            "paired_bootstrap_95": paired_bootstrap_ci_95(
                aligned_pairs, n_resamples=bootstrap_samples, seed=seed
            ),
        }

    frontier = pareto_frontier(group_summaries)
    return {
        "schema_version": SUMMARY_SCHEMA_VERSION,
        "strict_calibration": strict_calibration,
        "groups": group_summaries,
        "forensic_regrade_only_trials": forensic_regrade_only,
        "pareto_frontier": [p["group_id"] for p in frontier],
        "pareto_points": frontier,
        "paired_comparison": comparison,
    }


def _sprt_bernoulli_llr(passes: int, total: int, p0: float, p1: float) -> float:
    """Log-likelihood ratio log(P(passes|p1) / P(passes|p0)) for Binomial(total, p)."""
    failures = total - passes
    return (
        passes * math.log(p1 / p0)
        + failures * math.log((1.0 - p1) / (1.0 - p0))
    )


def calibrate_counts(
    passes: int,
    total: int,
    *,
    min_screen_k: int = CALIBRATION_MIN_SCREEN_K,
    standard_k: int = CALIBRATION_STANDARD_K,
    expand_k: int = CALIBRATION_EXPAND_K,
    min_admit_rate: float = CALIBRATION_MIN_ADMIT_RATE,
    max_admit_rate: float = CALIBRATION_MAX_ADMIT_RATE,
    saturation_rate: float = CALIBRATION_SATURATION_RATE,
    sprt_p0: float = CALIBRATION_SPRT_P0,
    sprt_p1: float = CALIBRATION_SPRT_P1,
    sprt_upper_bound: float = CALIBRATION_SPRT_UPPER_BOUND,
) -> dict[str, Any]:
    """Two-stage adaptive SPRT + Wilson calibration aligned with the published active band.

    Published repo policy (README.md, CONTRIBUTING.md, docs/TASK_QUALITY_RUBRIC.md):
      - Active calibration band: strictly `> 0%` (with `>= min_admit_rate`, default 5%)
        and `<= 50%` full-solve rate (`1/5` or `2/5` at standard `k = 5`).
      - Saturation: `>= 60%` (`>= 3/5`, `>= 5/8`, `>= 6/10`, etc.).
      - Zero-pass hold: `0%` (or `< min_admit_rate` at large `k`, e.g. `1/100`).
      - Premature cuts on `k < 3` (e.g., `0/2`) are forbidden (`INCONCLUSIVE_EXPAND_K`).
      - Stage A (`3 <= k < 5`): genuinely adaptive via SPRT LLR (`p0=0.40` vs `p1=0.80`,
        upper bound `log((1-beta)/alpha)`): stops early as `ARCHIVE_SATURATED` on `3/3`
        or `4/4` when LLR crosses the upper bound, otherwise expands to `standard_k = 5`.
    """
    if total < 0 or passes < 0 or passes > total:
        raise ValueError(f"invalid calibration counts: passes={passes}, total={total}")
    if min_screen_k < 3:
        raise ValueError("min_screen_k must be >= 3 to ban premature cuts on k < 3")
    if standard_k < min_screen_k:
        raise ValueError("standard_k must be >= min_screen_k")

    wilson = wilson_ci_95(passes, total)
    ci_low = wilson["low"]
    ci_high = wilson["high"]
    ci_width_pp = round(ci_high - ci_low, 2) if (ci_low is not None and ci_high is not None) else None
    pass_rate = round(100.0 * passes / total, 2) if total > 0 else None

    llr_sat = round(_sprt_bernoulli_llr(passes, total, p0=sprt_p0, p1=sprt_p1), 6) if total > 0 else 0.0
    sprt_bound_rounded = round(sprt_upper_bound, 6)

    if total < min_screen_k:
        verdict = "INCONCLUSIVE_EXPAND_K"
        stage = "PRE_STAGE_A_INSUFFICIENT_K"
        recommended_next_k: int | None = standard_k
        rationale = (
            f"terminal cuts on k < {min_screen_k} (observed {passes}/{total}) are forbidden; "
            f"expand to standard k={standard_k}"
        )
    elif total < standard_k:
        # Genuinely adaptive Stage A SPRT check: early-stop ONLY when saturation LLR crosses upper bound
        if llr_sat >= sprt_upper_bound - 1e-9:
            verdict = "ARCHIVE_SATURATED"
            stage = "STAGE_A_SPRT_EARLY_STOP"
            recommended_next_k = None
            rationale = (
                f"Stage A {passes}/{total} ({pass_rate}%) crossed SPRT saturation bound "
                f"(LLR={llr_sat} >= {sprt_bound_rounded} for p0={sprt_p0} vs p1={sprt_p1})"
            )
        else:
            verdict = "INCONCLUSIVE_EXPAND_K"
            stage = "STAGE_A_EXPAND_TO_STANDARD_K"
            recommended_next_k = standard_k
            rationale = (
                f"Stage A {passes}/{total} has LLR={llr_sat} < {sprt_bound_rounded} and wide 95% Wilson CI "
                f"[{ci_low}%, {ci_high}%]; expand to standard k={standard_k}"
            )
    else:
        rate_frac = passes / total
        stage = "STANDARD_K_DECISION" if total < expand_k else "EXPANDED_K_DECISION"
        if passes == 0 or rate_frac < min_admit_rate - 1e-12:
            verdict = "HOLD_ZERO_PASS"
            recommended_next_k = None
            rationale = (
                f"{passes}/{total} ({pass_rate}%, Wilson CI [{ci_low}%, {ci_high}%]) is zero-pass or below "
                f"minimum floor ({min_admit_rate * 100:.0f}%); hold for failure-mode audit"
            )
        elif rate_frac >= saturation_rate - 1e-12:
            verdict = "ARCHIVE_SATURATED"
            recommended_next_k = None
            rationale = (
                f"{passes}/{total} ({pass_rate}%, Wilson CI [{ci_low}%, {ci_high}%]) meets/exceeds "
                f"published saturation threshold ({saturation_rate * 100:.0f}%)"
            )
        elif rate_frac <= max_admit_rate + 1e-12:
            verdict = "ADMIT_GOLDEN_BAND"
            recommended_next_k = expand_k if total < expand_k else None
            rationale = (
                f"{passes}/{total} ({pass_rate}%, Wilson CI [{ci_low}%, {ci_high}%]) lies within "
                f"the published active band (> 0% and <= {max_admit_rate * 100:.0f}%)"
            )
        else:
            # Boundary gap strictly between max_admit_rate (50%) and saturation_rate (60%), e.g. 5/9
            verdict = "INCONCLUSIVE_EXPAND_K"
            recommended_next_k = max(expand_k, total + 3)
            rationale = (
                f"{passes}/{total} ({pass_rate}%) lies in the boundary band "
                f"({max_admit_rate * 100:.0f}%..{saturation_rate * 100:.0f}%); expand trials to resolve"
            )

    return {
        "passes": passes,
        "total": total,
        "pass_rate": pass_rate,
        "wilson_ci_95": wilson,
        "wilson_ci_width_pp": ci_width_pp,
        "sprt_llr_saturated": llr_sat,
        "sprt_upper_bound": sprt_bound_rounded,
        "sprt_params": {"p0": sprt_p0, "p1": sprt_p1},
        "stage": stage,
        "verdict": verdict,
        "recommended_next_k": recommended_next_k,
        "rationale": rationale,
    }


def calibrate_receipts(
    receipts: Sequence[Mapping[str, Any]],
    *,
    full_solve_threshold: float = 1.0,
    min_screen_k: int = CALIBRATION_MIN_SCREEN_K,
    standard_k: int = CALIBRATION_STANDARD_K,
    expand_k: int = CALIBRATION_EXPAND_K,
    allow_v1_legacy: bool = False,
    include_excluded: bool = False,
    verify: bool = True,
    repo_root: Path = REPO_ROOT,
) -> dict[str, Any]:
    """Run calibration grouped strictly by `(task_id, model, reasoning_effort, agent)`.

    Enforces trial uniqueness and verifies every input receipt by default so
    tampered, unverified, or duplicated receipts cannot pass calibration.
    """
    if not _is_valid_reward(full_solve_threshold) or float(full_solve_threshold) <= 0.0:
        raise ValueError("full_solve_threshold must be a finite positive number")
    threshold = float(full_solve_threshold)

    _assert_unique_trials(receipts, enforce_unique_trial_dir=True)

    allowed_schemas = {RECEIPT_SCHEMA_VERSION_V2}
    if allow_v1_legacy:
        allowed_schemas.add(RECEIPT_SCHEMA_VERSION_V1)

    by_cohort: dict[tuple[str, str], list[Mapping[str, Any]]] = defaultdict(list)
    skipped_regrade = 0
    for rec in receipts:
        schema = rec.get("schema_version")
        if schema not in allowed_schemas:
            raise ValueError(f"unsupported receipt schema_version: {schema!r}")
        if verify:
            check = verify_receipt(
                rec,
                allow_v1_legacy=allow_v1_legacy,
                strict=False,
                check_snapshot=False,
                check_disk_artifacts=True,
                check_disk_costs=True,
                repo_root=repo_root,
            )
            if not check["ok"]:
                raise ValueError(
                    f"calibration rejected invalid receipt {rec.get('trial_name')!r}: "
                    + "; ".join(check["errors"])
                )
        if _is_regrade_only(rec):
            skipped_regrade += 1
            continue
        if not include_excluded and rec.get("excluded"):
            continue
        reward = rec.get("reward")
        if not _is_valid_reward(reward):
            continue
        cohort_key = (str(rec.get("task_id") or "unknown"), _group_label(rec))
        by_cohort[cohort_key].append(rec)

    cohorts_out: list[dict[str, Any]] = []
    for task_id, group_id in sorted(by_cohort):
        items = by_cohort[(task_id, group_id)]
        rewards = [float(r["reward"]) for r in items]
        passes = sum(1 for val in rewards if val >= threshold)
        decision = calibrate_counts(
            passes,
            len(rewards),
            min_screen_k=min_screen_k,
            standard_k=standard_k,
            expand_k=expand_k,
        )
        decision["task_id"] = task_id
        decision["group_id"] = group_id
        decision["mean_score"] = round(sum(rewards) / len(rewards), 6) if rewards else None
        cohorts_out.append(decision)

    return {
        "schema_version": CALIBRATION_SCHEMA_VERSION,
        "min_screen_k": min_screen_k,
        "standard_k": standard_k,
        "expand_k": expand_k,
        "full_solve_threshold": threshold,
        "skipped_regrade_only": skipped_regrade,
        "cohorts": cohorts_out,
        "tasks": cohorts_out,
    }


def _load_receipt_files(paths: list[Path]) -> list[dict[str, Any]]:
    receipts: list[dict[str, Any]] = []
    for p in paths:
        data = json.loads(p.read_text(encoding="utf-8"))
        if isinstance(data, list):
            receipts.extend(data)
        elif isinstance(data, dict) and isinstance(data.get("receipts"), list):
            receipts.extend(data["receipts"])
        elif isinstance(data, dict):
            receipts.append(data)
        else:
            raise ValueError(f"unsupported receipt JSON structure in {p}")
    return receipts


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)

    emit_p = sub.add_parser("emit", help="Emit eval_receipt/v2 JSON from Harbor job/trial directories")
    emit_p.add_argument("job_dirs", nargs="+", type=Path, help="Harbor job or trial directories")
    emit_p.add_argument("--harbor-version", default=None, help="Explicit Harbor version string override")
    emit_p.add_argument("--hack-screen", action="store_true", help="Run rollout_hack_screen on every trial")
    emit_p.add_argument("--exclude-flagged", action="store_true", help="Automatically mark hack-screen flagged trials as excluded")
    emit_p.add_argument("--repo-root", type=Path, default=REPO_ROOT, help="Repository root for task snapshot hashes")
    emit_p.add_argument("--regrade-only", action="store_true", help="Mark emitted receipts as forensic re-grades")
    emit_p.add_argument("--regrade-of-trial-id", default=None, help="Original trial ID for re-grade receipts")
    emit_p.add_argument("--source-artifact-sha256", default=None, help="Source artifact SHA-256 for re-grade receipts")
    emit_p.add_argument(
        "--schema-version",
        choices=(RECEIPT_SCHEMA_VERSION_V2, RECEIPT_SCHEMA_VERSION_V1),
        default=RECEIPT_SCHEMA_VERSION_V2,
        help="Receipt schema version to emit (default: eval_receipt/v2)",
    )
    emit_p.add_argument("--output", type=Path, default=None, help="Write JSON output to file instead of stdout")

    ver_p = sub.add_parser("verify", help="Verify eval_receipt/v2 integrity digest, on-disk artifacts, provenance, and cost reconciliation")
    ver_p.add_argument("receipt_files", nargs="+", type=Path, help="JSON files containing eval_receipt records")
    ver_p.add_argument("--allow-v1-legacy", action="store_true", help="Allow legacy eval_receipt/v1 records")
    ver_p.add_argument("--strict", action="store_true", help="Require immutable image_id and container_runtime provenance")
    ver_p.add_argument("--allow-worktree-provenance", action="store_true", help="Allow worktree_at_emit provenance under --strict")
    ver_p.add_argument("--require-disk-artifacts", action="store_true", help="Require persisted trial artifacts on disk for all receipts")
    ver_p.add_argument("--check-snapshot", action="store_true", help="Verify verifier_tree, instruction, task.toml, and Dockerfile hashes against repo")
    ver_p.add_argument("--no-disk-costs", action="store_true", help="Skip re-reading trial logs on disk for cost reconciliation")
    ver_p.add_argument("--repo-root", type=Path, default=REPO_ROOT, help="Repository root for snapshot checks")
    ver_p.add_argument("--artifacts-root", type=Path, default=None, help="Optional root directory containing persisted trial artifacts")
    ver_p.add_argument("--output", type=Path, default=None, help="Write verification JSON report to file")

    sum_p = sub.add_parser("summarize", help="Aggregate eval_receipt/v2 JSON files with Wilson CI, McNemar, bootstrap, and Pareto")
    sum_p.add_argument("receipt_files", nargs="+", type=Path, help="JSON files containing eval_receipt records")
    sum_p.add_argument("--include-excluded", action="store_true", help="Include excluded receipts in metrics")
    sum_p.add_argument("--include-regrade-only", action="store_true", help="Include regrade_only receipts (forbidden with --strict-calibration)")
    sum_p.add_argument("--allow-v1-legacy", action="store_true", help="Allow legacy eval_receipt/v1 records")
    sum_p.add_argument("--strict-calibration", action="store_true", help="Enforce Holdout Re-Eval Lock, immutable image_id, runtime provenance, and exclude regrade_only trials")
    sum_p.add_argument("--allow-worktree-provenance", action="store_true", help="Explicitly permit worktree_at_emit provenance under --strict-calibration")
    sum_p.add_argument("--repo-root", type=Path, default=REPO_ROOT, help="Repository root for --strict-calibration snapshot checks")
    sum_p.add_argument("--compare", nargs=2, metavar=("GROUP_A", "GROUP_B"), help="Run paired McNemar and bootstrap comparison")
    sum_p.add_argument("--bootstrap-samples", type=int, default=2000, help="Bootstrap resamples (default: 2000)")
    sum_p.add_argument("--seed", type=int, default=42, help="Bootstrap PRNG seed (default: 42)")
    sum_p.add_argument("--full-solve-threshold", type=float, default=1.0, help="Score threshold for full-solve rate (default: 1.0)")
    sum_p.add_argument("--output", type=Path, default=None, help="Write JSON summary to file instead of stdout")

    cal_p = sub.add_parser("calibrate", help="Run two-stage adaptive SPRT + Wilson calibration aligned with published active band")
    cal_p.add_argument("receipt_files", nargs="+", type=Path, help="JSON files containing eval_receipt records")
    cal_p.add_argument("--min-screen-k", type=int, default=CALIBRATION_MIN_SCREEN_K, help="Minimum k before any early screen (default: 3)")
    cal_p.add_argument("--standard-k", type=int, default=CALIBRATION_STANDARD_K, help="Published standard calibration k (default: 5)")
    cal_p.add_argument("--expand-k", type=int, default=CALIBRATION_EXPAND_K, help="Expanded calibration k for tighter CI (default: 8)")
    cal_p.add_argument("--full-solve-threshold", type=float, default=1.0, help="Score threshold for pass (default: 1.0)")
    cal_p.add_argument("--allow-v1-legacy", action="store_true", help="Allow legacy eval_receipt/v1 records")
    cal_p.add_argument("--include-excluded", action="store_true", help="Include excluded receipts")
    cal_p.add_argument("--no-verify", action="store_true", help="Skip receipt verification during calibration")
    cal_p.add_argument("--repo-root", type=Path, default=REPO_ROOT, help="Repository root for verification")
    cal_p.add_argument("--output", type=Path, default=None, help="Write JSON calibration output to file")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    exit_code = 0

    if args.command == "emit":
        receipts = emit_receipts_for_paths(
            args.job_dirs,
            harbor_version=args.harbor_version,
            run_hack_screen=args.hack_screen,
            exclude_flagged=args.exclude_flagged,
            repo_root=args.repo_root,
            regrade_only=args.regrade_only,
            regrade_of_trial_id=args.regrade_of_trial_id,
            source_artifact_sha256=args.source_artifact_sha256,
            schema_version=args.schema_version,
        )
        payload: Any = (
            receipts[0]
            if len(receipts) == 1
            else {"schema_version": args.schema_version, "receipts": receipts}
        )
    elif args.command == "verify":
        receipts = _load_receipt_files(args.receipt_files)
        payload = verify_receipts(
            receipts,
            allow_v1_legacy=args.allow_v1_legacy,
            strict=args.strict,
            check_snapshot=args.check_snapshot,
            require_disk_artifacts=args.require_disk_artifacts,
            check_disk_costs=not args.no_disk_costs,
            allow_worktree_provenance=args.allow_worktree_provenance,
            repo_root=args.repo_root,
            artifacts_root=args.artifacts_root,
        )
        exit_code = 0 if payload["ok"] else 1
    elif args.command == "calibrate":
        receipts = _load_receipt_files(args.receipt_files)
        payload = calibrate_receipts(
            receipts,
            full_solve_threshold=args.full_solve_threshold,
            min_screen_k=args.min_screen_k,
            standard_k=args.standard_k,
            expand_k=args.expand_k,
            allow_v1_legacy=args.allow_v1_legacy,
            include_excluded=args.include_excluded,
            verify=not args.no_verify,
            repo_root=args.repo_root,
        )
    else:
        receipts = _load_receipt_files(args.receipt_files)
        payload = summarize_receipts(
            receipts,
            include_excluded=args.include_excluded,
            include_regrade_only=args.include_regrade_only,
            compare=tuple(args.compare) if args.compare else None,
            bootstrap_samples=args.bootstrap_samples,
            seed=args.seed,
            full_solve_threshold=args.full_solve_threshold,
            allow_v1_legacy=args.allow_v1_legacy,
            strict_calibration=args.strict_calibration,
            allow_worktree_provenance=args.allow_worktree_provenance,
            repo_root=args.repo_root,
        )

    rendered = json.dumps(payload, ensure_ascii=False, indent=2) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered, encoding="utf-8")
    else:
        sys.stdout.write(rendered)
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
