#!/usr/bin/env python3
"""Canonical evaluation receipt emitter (`eval_receipt/v1`) and statistical analysis CLI.

Subcommands:
  emit      Read one or more Harbor job/trial directories and emit `eval_receipt/v1` JSON records.
  summarize Aggregate `eval_receipt/v1` records to compute pass_rate, 95% Wilson CI (matching
            website/scripts/generate-leaderboard-data.mjs), sample std (ddof=1, matching
            website/scripts/leaderboard-statistics.mjs), paired McNemar exact two-sided p-value,
            paired bootstrap 95% CI, and Cost-Latency-PassRate Pareto frontier.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import random
import sys
import tomllib
from typing import Any

TOOLS_DIR = Path(__file__).resolve().parent
REPO_ROOT = TOOLS_DIR.parent
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

import rollout_hack_screen

RECEIPT_SCHEMA_VERSION = "eval_receipt/v1"
SUMMARY_SCHEMA_VERSION = "eval_receipt_summary/v1"
WILSON_Z_95 = 1.959963984540054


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
    diffs = [float(a) - float(b) for a, b in pairs]
    n = len(diffs)
    observed = sum(diffs) / n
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
    """Compute Cost-Latency-PassRate Pareto frontier (maximize pass_rate, minimize cost & latency).

    Points missing pass_rate, avg_cost_usd, or avg_wall_clock_sec are omitted from the frontier.
    """
    valid = [
        p for p in points
        if p.get("pass_rate") is not None
        and p.get("avg_cost_usd") is not None
        and p.get("avg_wall_clock_sec") is not None
    ]
    frontier: list[dict[str, Any]] = []
    for idx, p in enumerate(valid):
        dominated = False
        for jdx, q in enumerate(valid):
            if idx == jdx:
                continue
            ge_pass = q["pass_rate"] >= p["pass_rate"]
            le_cost = q["avg_cost_usd"] <= p["avg_cost_usd"]
            le_lat = q["avg_wall_clock_sec"] <= p["avg_wall_clock_sec"]
            strictly_better = (
                q["pass_rate"] > p["pass_rate"]
                or q["avg_cost_usd"] < p["avg_cost_usd"]
                or q["avg_wall_clock_sec"] < p["avg_wall_clock_sec"]
            )
            if ge_pass and le_cost and le_lat and strictly_better:
                dominated = True
                break
        if not dominated:
            frontier.append(p)
    frontier.sort(key=lambda p: (-p["pass_rate"], p["avg_cost_usd"], p["avg_wall_clock_sec"]))
    return frontier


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


def emit_trial_receipt(
    trial_dir: Path,
    *,
    job_dir: Path | None = None,
    harbor_version: str | None = None,
    run_hack_screen: bool = False,
    exclude_flagged: bool = False,
    repo_root: Path = REPO_ROOT,
) -> dict[str, Any]:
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

    # Base commit & image_id from collected artifacts and/or checked-in task metadata.
    base_commit = _read_optional_text(trial_dir / "artifacts" / "logs" / "artifacts" / "base-commit.txt")
    image_id: str | None = None
    task_network_policy: dict[str, Any] = {}
    task_dir = repo_root / "tasks" / task_id
    runtime_toml_candidates = [
        parent_job / "prepared-task.toml",
    ]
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
    if (task_dir / "environment" / "image-manifest.json").is_file():
        try:
            image_id = json.loads((task_dir / "environment" / "image-manifest.json").read_text(encoding="utf-8")).get("image_id")
        except (OSError, json.JSONDecodeError):
            pass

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
    reward: int | float | None = raw_reward if isinstance(raw_reward, (int, float)) and type(raw_reward) is not bool else None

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
    cost_usd = agent_res.get("cost_usd")
    if cost_usd is None:
        cost_usd = traj_metrics.get("total_cost_usd")

    collection_status = _read_optional_text(
        trial_dir / "artifacts" / "logs" / "artifacts" / "collection-status.txt"
    ) or "missing"

    hack_screen_status = "not_run"
    hack_screen_hits = 0
    if run_hack_screen:
        screen_res = rollout_hack_screen.scan_trial(trial_dir, ruleset="auto", repo_root=repo_root)
        hack_screen_status = screen_res["status"]
        hack_screen_hits = screen_res["total_hits"]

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

    return {
        "schema_version": RECEIPT_SCHEMA_VERSION,
        "job_dir": str(parent_job),
        "trial_name": trial_result.get("trial_name") or trial_dir.name,
        "task_id": task_id,
        "base_commit": base_commit,
        "image_id": image_id,
        "harbor_version": _detect_harbor_version(parent_job, trial_result, harbor_version),
        "agent": agent_name,
        "agent_version": agent_version,
        "model": model,
        "reasoning_effort": reasoning_effort,
        "network_policy": network_policy,
        "resource_limits": resource_limits,
        "reward": reward,
        "wall_clock_sec": wall_clock_sec,
        "input_tokens": input_tokens,
        "cached_tokens": cached_tokens,
        "output_tokens": output_tokens,
        "cost_usd": cost_usd,
        "collection_status": collection_status,
        "hack_screen_status": hack_screen_status,
        "hack_screen_hits": hack_screen_hits,
        "excluded": bool(exclusion_reasons),
        "exclusion_reasons": exclusion_reasons,
    }


def emit_receipts_for_paths(
    paths: list[Path],
    *,
    harbor_version: str | None = None,
    run_hack_screen: bool = False,
    exclude_flagged: bool = False,
    repo_root: Path = REPO_ROOT,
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
                )
            )
    return receipts


def _group_label(receipt: dict[str, Any]) -> str:
    return f"{receipt.get('model') or 'unknown'}--{receipt.get('reasoning_effort') or 'default'}--{receipt.get('agent') or 'unknown'}"


def summarize_receipts(
    receipts: list[dict[str, Any]],
    *,
    include_excluded: bool = False,
    compare: tuple[str, str] | None = None,
    bootstrap_samples: int = 2000,
    seed: int = 42,
) -> dict[str, Any]:
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for rec in receipts:
        if rec.get("schema_version") != RECEIPT_SCHEMA_VERSION:
            raise ValueError(f"unsupported receipt schema_version: {rec.get('schema_version')!r}")
        grouped[_group_label(rec)].append(rec)

    group_summaries: list[dict[str, Any]] = []
    valid_by_group: dict[str, list[dict[str, Any]]] = {}

    for group_id in sorted(grouped):
        all_items = grouped[group_id]
        valid = [r for r in all_items if include_excluded or not r.get("excluded")]
        valid = [r for r in valid if r.get("reward") in (0, 1)]
        valid_by_group[group_id] = valid

        n_valid = len(valid)
        n_pass = sum(int(r["reward"]) for r in valid)
        pass_rate = round(100.0 * n_pass / n_valid, 2) if n_valid else None
        wilson = wilson_ci_95(n_pass, n_valid)
        # Per-trial pass rate std (0/100) with ddof=1
        trial_std = _round_or_none(sample_std([float(r["reward"]) * 100.0 for r in valid]), 2)

        costs = [float(r["cost_usd"]) for r in valid if isinstance(r.get("cost_usd"), (int, float))]
        latencies = [float(r["wall_clock_sec"]) for r in valid if isinstance(r.get("wall_clock_sec"), (int, float))]
        avg_cost = _round_or_none(sum(costs) / len(costs), 6) if costs else None
        avg_lat = _round_or_none(sum(latencies) / len(latencies), 3) if latencies else None

        group_summaries.append({
            "group_id": group_id,
            "total_receipts": len(all_items),
            "valid_trials": n_valid,
            "excluded_trials": len(all_items) - n_valid,
            "passed_trials": n_pass,
            "pass_rate": pass_rate,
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
        by_task_a: dict[str, list[int]] = defaultdict(list)
        by_task_b: dict[str, list[int]] = defaultdict(list)
        for r in valid_by_group[g_a]:
            by_task_a[r["task_id"]].append(int(r["reward"]))
        for r in valid_by_group[g_b]:
            by_task_b[r["task_id"]].append(int(r["reward"]))

        common_tasks = sorted(set(by_task_a) & set(by_task_b))
        # Binary paired McNemar on aligned (task, repetition) pairs and bootstrap on per-task means
        b_only_a = 0
        c_only_b = 0
        aligned_pairs: list[tuple[float, float]] = []
        for task in common_tasks:
            k = min(len(by_task_a[task]), len(by_task_b[task]))
            for idx in range(k):
                ra, rb = by_task_a[task][idx], by_task_b[task][idx]
                aligned_pairs.append((float(ra), float(rb)))
                if ra == 1 and rb == 0:
                    b_only_a += 1
                elif ra == 0 and rb == 1:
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
        "groups": group_summaries,
        "pareto_frontier": [p["group_id"] for p in frontier],
        "pareto_points": frontier,
        "paired_comparison": comparison,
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

    emit_p = sub.add_parser("emit", help="Emit eval_receipt/v1 JSON from Harbor job/trial directories")
    emit_p.add_argument("job_dirs", nargs="+", type=Path, help="Harbor job or trial directories")
    emit_p.add_argument("--harbor-version", default=None, help="Explicit Harbor version string override")
    emit_p.add_argument("--hack-screen", action="store_true", help="Run rollout_hack_screen on every trial")
    emit_p.add_argument("--exclude-flagged", action="store_true", help="Automatically mark hack-screen flagged trials as excluded")
    emit_p.add_argument("--output", type=Path, default=None, help="Write JSON output to file instead of stdout")

    sum_p = sub.add_parser("summarize", help="Aggregate eval_receipt/v1 JSON files with Wilson CI, McNemar, bootstrap, and Pareto")
    sum_p.add_argument("receipt_files", nargs="+", type=Path, help="JSON files containing eval_receipt/v1 records")
    sum_p.add_argument("--include-excluded", action="store_true", help="Include excluded receipts in metrics")
    sum_p.add_argument("--compare", nargs=2, metavar=("GROUP_A", "GROUP_B"), help="Run paired McNemar and bootstrap comparison")
    sum_p.add_argument("--bootstrap-samples", type=int, default=2000, help="Bootstrap resamples (default: 2000)")
    sum_p.add_argument("--seed", type=int, default=42, help="Bootstrap PRNG seed (default: 42)")
    sum_p.add_argument("--output", type=Path, default=None, help="Write JSON summary to file instead of stdout")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command == "emit":
        receipts = emit_receipts_for_paths(
            args.job_dirs,
            harbor_version=args.harbor_version,
            run_hack_screen=args.hack_screen,
            exclude_flagged=args.exclude_flagged,
        )
        payload: Any = receipts[0] if len(receipts) == 1 else {"schema_version": RECEIPT_SCHEMA_VERSION, "receipts": receipts}
    else:
        receipts = _load_receipt_files(args.receipt_files)
        payload = summarize_receipts(
            receipts,
            include_excluded=args.include_excluded,
            compare=tuple(args.compare) if args.compare else None,
            bootstrap_samples=args.bootstrap_samples,
            seed=args.seed,
        )

    rendered = json.dumps(payload, ensure_ascii=False, indent=2) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered, encoding="utf-8")
    else:
        sys.stdout.write(rendered)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
