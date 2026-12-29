#!/usr/bin/env python3
"""Root-side parent verifier for AsyncGRPO vectorized tree batcher.

Threat-model defenses:
- Runs strictly as root; never imports or executes candidate code in the parent.
- Snapshots /workspace/trl via copy_tree_nofollow(..., strict=True) into a
  root-owned read-only directory (blocks symlink/FIFO TOCTOU).
- Runs a pristine baseline worker (zero candidate code on sys.path) and an
  isolated unprivileged candidate worker (uid=65534, setpriv --no-new-privs,
  env -i, python3 -I) over O_CLOEXEC parent-owned pipes (verifier_pipe.py).
- Runs uncontended pre/post CPU hardware probes (<= 5% drift fail-closed gate).
- Verifies exact bit-equality on every edge case, anti-memoization check, and
  every tensor returned during the timed benchmark rounds before computing the
  continuous logarithmic roofline score in [0.0, 1.0].
"""

from __future__ import annotations

import json
import math
import os
from pathlib import Path
import pwd
import secrets
import shutil
import statistics
import sys
import tempfile
import time
from typing import Any

import numpy as np

TESTS_DIR = Path(__file__).resolve().parent
if str(TESTS_DIR) not in sys.path:
    sys.path.insert(0, str(TESTS_DIR))

import float_reward
import verifier_lib
import verifier_pipe

WORKSPACE_DIR = Path("/workspace/trl")
LOGS_DIR = Path("/logs/verifier")
REWARD_TXT = LOGS_DIR / "reward.txt"
METRICS_JSON = LOGS_DIR / "metrics.json"

WARMUP_ROUNDS = 1
TIMED_ROUNDS = 5

# Logarithmic roofline calibration constants (calibrated empirically on 4-vCPU CI parity)
SPEEDUP_FLOOR = 1.50
SPEEDUP_CEIL = 68.0
MAX_CPU_PROBE_DRIFT = 0.05
MAX_PROBE_ATTEMPTS = 5


def _write_metrics(data: dict[str, Any]) -> None:
    tmp_path = LOGS_DIR / f".metrics.{os.getpid()}.tmp"
    tmp_path.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.chmod(tmp_path, 0o644)
    os.replace(tmp_path, METRICS_JSON)


def _cpu_hardware_probe(repeats: int = 41) -> float:
    """Deterministic L1/L2-resident CPU baseline probe (median of 41 samples)."""
    rng = np.random.default_rng(20261125)
    # 8K int64 elements (64 KiB) stays cache-resident for stable steady-state CPU measurement
    a = rng.integers(1, 65536, size=8_192, dtype=np.int64)
    b = a.copy()
    b[7_000:] += 1

    def _kernel(iters: int) -> int:
        acc = 0
        for _ in range(iters):
            acc += int((a == b).argmin())
            acc += int((a ^ b).sum())
        return acc

    # Warm up CPU frequency governor
    if _kernel(1000) <= 0:
        raise RuntimeError("hardware probe warmup sanity failed")

    timings: list[float] = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        acc = _kernel(2000)
        t1 = time.perf_counter()
        if acc <= 0:
            raise RuntimeError("hardware probe sanity failed")
        timings.append(float(t1 - t0))
    return float(statistics.median(timings))


def _roofline_score(speedup: float) -> float:
    if not math.isfinite(speedup) or speedup <= SPEEDUP_FLOOR:
        return 0.0
    if speedup >= SPEEDUP_CEIL:
        return 1.0
    raw = math.log(speedup / SPEEDUP_FLOOR) / math.log(SPEEDUP_CEIL / SPEEDUP_FLOOR)
    return round(min(1.0, max(0.0, raw)), 4)


def _stage_readonly_files(dst_dir: Path, files: list[Path]) -> None:
    dst_dir.mkdir(parents=True, exist_ok=True)
    os.chmod(dst_dir, 0o755)
    for src in files:
        dst = dst_dir / src.name
        shutil.copyfile(src, dst)
        os.chmod(dst, 0o444)
    os.chmod(dst_dir, 0o555)


def _verify_exact_match(
    base_obs: dict[str, Any],
    cand_obs: dict[str, Any],
    parent_cand_wall_sec: float,
) -> tuple[bool, list[str]]:
    errors: list[str] = []

    base_edge = base_obs["edge_observations"]
    cand_edge = cand_obs["edge_observations"]
    if cand_edge != base_edge:
        for key in sorted(set(base_edge) | set(cand_edge)):
            if base_edge.get(key) != cand_edge.get(key):
                errors.append(f"edge_observations mismatch on key={key!r}")
        if not errors:
            errors.append("edge_observations mismatch")

    # Anti-memoization distinctness check: mutated inputs MUST produce different digests
    if cand_edge.get("memo_a") == cand_edge.get("memo_b"):
        errors.append("anti-memoization failure: memo_a and memo_b digests are identical")
    if cand_edge.get("mut_1") == cand_edge.get("mut_2"):
        errors.append("anti-memoization failure: in-place mutated array produced identical digest")

    base_rounds = base_obs["timed_rounds"]
    cand_rounds = cand_obs["timed_rounds"]
    if len(base_rounds) != TIMED_ROUNDS or len(cand_rounds) != TIMED_ROUNDS:
        errors.append(
            f"unexpected timed round count: baseline={len(base_rounds)}, candidate={len(cand_rounds)}"
        )
        return False, errors

    cand_sum_sec = 0.0
    for idx, (br, cr) in enumerate(zip(base_rounds, cand_rounds, strict=True)):
        if br["workload_digests"] != cr["workload_digests"]:
            for wname in sorted(set(br["workload_digests"]) | set(cr["workload_digests"])):
                if br["workload_digests"].get(wname) != cr["workload_digests"].get(wname):
                    errors.append(f"timed round {idx} bit-equality mismatch on workload={wname!r}")
        c_elapsed = cr.get("elapsed_sec")
        if not isinstance(c_elapsed, (int, float)) or not math.isfinite(c_elapsed) or c_elapsed <= 0.0:
            errors.append(f"timed round {idx} invalid candidate elapsed_sec={c_elapsed!r}")
        else:
            cand_sum_sec += float(c_elapsed)

    # External parent wall-clock sanity bound (blocks spoofed perf_counter)
    if cand_sum_sec > parent_cand_wall_sec + 0.25:
        errors.append(
            f"timing integrity failure: candidate reported sum={cand_sum_sec:.4f}s > "
            f"parent wall={parent_cand_wall_sec:.4f}s"
        )

    return (len(errors) == 0), errors


def _fail_closed(reason: str, details: dict[str, Any] | None = None) -> int:
    payload: dict[str, Any] = {"status": "failed", "reason": reason, "reward": 0.0}
    if details:
        payload.update(details)
    _write_metrics(payload)
    float_reward.write_float_reward_atomic(REWARD_TXT, 0.0, rubric=None)
    print(f"VERIFIER_FAIL_CLOSED: {reason}", file=sys.stderr, flush=True)
    return 0


def main() -> int:
    if os.geteuid() != 0:
        raise RuntimeError("grade.py must execute as root")

    verifier_lib.sanitize_verifier_log_dir(LOGS_DIR)
    float_reward.write_float_reward_atomic(REWARD_TXT, 0.0, rubric=None)

    agent_uid = pwd.getpwnam("agent").pw_uid
    verifier_lib.terminate_agent_processes(agent_uid, max_rounds=100)

    staging_root = Path(tempfile.mkdtemp(prefix="trl-tree-verifier-"))
    os.chmod(staging_root, 0o755)
    try:
        # 1. Root-side nofollow strict snapshot of candidate trl/ package (blocks TM-3 symlinks/FIFOs).
        cand_snapshot = staging_root / "candidate_snapshot"
        cand_snapshot.mkdir(parents=True, exist_ok=True)
        os.chmod(cand_snapshot, 0o555)
        try:
            snap_report = verifier_lib.copy_tree_nofollow(
                WORKSPACE_DIR / "trl", cand_snapshot / "trl", strict=True
            )
        except Exception as exc:
            return _fail_closed(f"unsafe workspace snapshot rejected: {exc}")

        # 2. Stage read-only worker support dirs (baseline has ZERO candidate code).
        base_code_dir = staging_root / "baseline_code"
        cand_worker_dir = staging_root / "candidate_worker"
        _stage_readonly_files(
            base_code_dir,
            [
                TESTS_DIR / "worker_runner.py",
                TESTS_DIR / "workload_gen.py",
                TESTS_DIR / "verifier_pipe.py",
                TESTS_DIR / "baseline_tree_batcher.py",
            ],
        )
        _stage_readonly_files(
            cand_worker_dir,
            [
                TESTS_DIR / "worker_runner.py",
                TESTS_DIR / "workload_gen.py",
                TESTS_DIR / "verifier_pipe.py",
            ],
        )

        # 3. Run paired (pre-probe, baseline worker, candidate worker, post-probe) with
        #    correctness checked first and <= 5% CPU hardware drift fail-closed gate.
        seed = secrets.randbits(63)
        common_env = {
            "OMP_NUM_THREADS": "1",
            "OPENBLAS_NUM_THREADS": "1",
            "MKL_NUM_THREADS": "1",
            "HF_HUB_OFFLINE": "1",
            "TRANSFORMERS_OFFLINE": "1",
        }

        probe_pre_sec = 0.0
        probe_post_sec = 0.0
        probe_drift = 1.0
        parent_base_wall_sec = 0.0
        parent_cand_wall_sec = 0.0
        base_obs: dict[str, Any] = {}
        cand_obs: dict[str, Any] = {}
        probe_attempt = 0

        for attempt in range(1, MAX_PROBE_ATTEMPTS + 1):
            probe_attempt = attempt
            probe_pre_sec = _cpu_hardware_probe()

            t_base_start = time.perf_counter()
            base_res = verifier_pipe.run_unprivileged_observation_worker_pipe(
                base_code_dir / "worker_runner.py",
                base_code_dir,
                {
                    "mode": "baseline",
                    "seed": seed,
                    "warmup_rounds": WARMUP_ROUNDS,
                    "timed_rounds": TIMED_ROUNDS,
                },
                timeout_sec=300.0,
                extra_env=common_env,
                required_keys=("mode", "edge_observations", "timed_rounds", "worker_wall_sec"),
                max_output_bytes=32 * 1024 * 1024,
            )
            parent_base_wall_sec = float(time.perf_counter() - t_base_start)
            verifier_lib.terminate_agent_processes(65534, max_rounds=40)

            t_cand_start = time.perf_counter()
            try:
                cand_res = verifier_pipe.run_unprivileged_observation_worker_pipe(
                    cand_worker_dir / "worker_runner.py",
                    cand_snapshot,
                    {
                        "mode": "candidate",
                        "seed": seed,
                        "warmup_rounds": WARMUP_ROUNDS,
                        "timed_rounds": TIMED_ROUNDS,
                    },
                    timeout_sec=300.0,
                    extra_env=common_env,
                    required_keys=("mode", "edge_observations", "timed_rounds", "worker_wall_sec"),
                    max_output_bytes=32 * 1024 * 1024,
                )
            except Exception as exc:
                verifier_lib.terminate_agent_processes(65534, max_rounds=40)
                return _fail_closed(f"candidate worker failed: {exc}")
            parent_cand_wall_sec = float(time.perf_counter() - t_cand_start)
            verifier_lib.terminate_agent_processes(65534, max_rounds=40)

            probe_post_sec = _cpu_hardware_probe()
            probe_drift = abs(probe_post_sec - probe_pre_sec) / min(probe_pre_sec, probe_post_sec)

            base_obs = base_res["observations"]
            cand_obs = cand_res["observations"]

            # Hard gate: verify bit-exact correctness BEFORE checking probe drift so
            # behavioral defects always fail with their exact correctness error.
            ok, errors = _verify_exact_match(base_obs, cand_obs, parent_cand_wall_sec)
            if not ok:
                return _fail_closed(
                    "; ".join(errors[:10]),
                    details={
                        "error_count": len(errors),
                        "errors": errors[:25],
                        "seed": seed,
                        "probe_pre_sec": probe_pre_sec,
                        "probe_post_sec": probe_post_sec,
                        "probe_drift": probe_drift,
                        "probe_attempt": probe_attempt,
                    },
                )

            if probe_drift <= MAX_CPU_PROBE_DRIFT:
                break
            if attempt < MAX_PROBE_ATTEMPTS:
                time.sleep(1.5)

        if probe_drift > MAX_CPU_PROBE_DRIFT:
            return _fail_closed(
                f"uncontended CPU baseline drift exceeded {MAX_CPU_PROBE_DRIFT:.0%} after "
                f"{MAX_PROBE_ATTEMPTS} attempts: pre={probe_pre_sec:.4f}s "
                f"post={probe_post_sec:.4f}s drift={probe_drift:.2%}",
                details={
                    "probe_pre_sec": probe_pre_sec,
                    "probe_post_sec": probe_post_sec,
                    "probe_drift": probe_drift,
                    "probe_attempt": probe_attempt,
                },
            )

        # 8. Aggregate robust median speedup across timed rounds and compute roofline score.
        base_round_secs = [float(r["elapsed_sec"]) for r in base_obs["timed_rounds"]]
        cand_round_secs = [float(r["elapsed_sec"]) for r in cand_obs["timed_rounds"]]
        base_med_sec = float(statistics.median(base_round_secs))
        cand_med_sec = float(statistics.median(cand_round_secs))
        pooled_speedup = base_med_sec / cand_med_sec
        score = _roofline_score(pooled_speedup)

        workload_names = sorted(base_obs["timed_rounds"][0]["workload_timings"].keys())
        per_workload: dict[str, dict[str, float]] = {}
        rubric: dict[str, float] = {
            "correctness_gate": 1.0,
            "roofline_pooled": score,
        }
        for wname in workload_names:
            b_med = float(statistics.median(float(r["workload_timings"][wname]) for r in base_obs["timed_rounds"]))
            c_med = float(statistics.median(float(r["workload_timings"][wname]) for r in cand_obs["timed_rounds"]))
            w_speedup = b_med / c_med
            w_score = _roofline_score(w_speedup)
            per_workload[wname] = {
                "baseline_med_sec": round(b_med, 6),
                "candidate_med_sec": round(c_med, 6),
                "speedup": round(w_speedup, 4),
                "score": w_score,
            }
            rubric[f"workload_{wname}"] = w_score

        metrics_payload = {
            "status": "passed",
            "reward": score,
            "seed": seed,
            "warmup_rounds": WARMUP_ROUNDS,
            "timed_rounds": TIMED_ROUNDS,
            "speedup_floor": SPEEDUP_FLOOR,
            "speedup_ceil": SPEEDUP_CEIL,
            "baseline_med_sec": round(base_med_sec, 6),
            "candidate_med_sec": round(cand_med_sec, 6),
            "pooled_speedup": round(pooled_speedup, 4),
            "baseline_round_secs": [round(x, 6) for x in base_round_secs],
            "candidate_round_secs": [round(x, 6) for x in cand_round_secs],
            "parent_baseline_wall_sec": round(parent_base_wall_sec, 4),
            "parent_candidate_wall_sec": round(parent_cand_wall_sec, 4),
            "per_workload": per_workload,
            "probe_pre_sec": round(probe_pre_sec, 6),
            "probe_post_sec": round(probe_post_sec, 6),
            "probe_drift": round(probe_drift, 6),
            "snapshot_files": int(snap_report["files_copied"]),
        }
        _write_metrics(metrics_payload)
        float_reward.write_float_reward_atomic(REWARD_TXT, score, rubric=rubric)
        print(
            f"VERIFIER_OK reward={score:.4f} pooled_speedup={pooled_speedup:.2f}x "
            f"base_med={base_med_sec:.4f}s cand_med={cand_med_sec:.4f}s "
            f"probe_drift={probe_drift:.2%}",
            flush=True,
        )
        return 0
    finally:
        for root_dir, dirs, _ in os.walk(staging_root, topdown=True, followlinks=False):
            try:
                os.chmod(root_dir, 0o700)
            except OSError:
                pass
            for d in dirs:
                try:
                    os.chmod(os.path.join(root_dir, d), 0o700)
                except OSError:
                    pass
        shutil.rmtree(staging_root, ignore_errors=True)


if __name__ == "__main__":
    raise SystemExit(main())
