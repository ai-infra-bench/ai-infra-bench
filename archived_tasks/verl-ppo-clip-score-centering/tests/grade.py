#!/usr/bin/env python3
"""Trusted root-side grader for verl-ppo-clip-score-centering.

Never imports candidate code or third-party packages. Snapshots the candidate's
verl package into a root-owned read-only tree, runs worker.py as uid=65534
with randomized per-run parameters, independently verifies all 6 behavioral
pillars, and atomically writes binary 0/1 rewards.
"""

from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import pwd
import random
import shutil
import sys
import tempfile
import traceback
from typing import Any

# Ensure /tests (same directory as this script) is importable under python3 -I.
THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

import verifier_lib


def _is_finite_num(val: Any) -> bool:
    return isinstance(val, int | float) and not isinstance(val, bool) and math.isfinite(val)


def _check_drift_trial(name: str, trial: Any, errs: list[str], *, min_uncentered: float = 1e-2) -> None:
    if not isinstance(trial, dict):
        errs.append(f"{name}: missing trial dict")
        return
    unc = trial.get("uncentered_max_abs")
    cen = trial.get("centered_max_abs")
    ref = trial.get("grad_sc_vs_ref_max_abs")
    if not trial.get("grad_centered_finite", False):
        errs.append(f"{name}: non-finite centered gradient")
    if not _is_finite_num(unc) or unc <= min_uncentered:
        errs.append(f"{name}: expected uncentered drift > {min_uncentered}, got {unc}")
    if not _is_finite_num(cen) or cen >= 1e-5:
        errs.append(f"{name}: expected centered drift < 1e-5, got {cen}")
    if not _is_finite_num(ref) or ref >= 1e-5:
        errs.append(f"{name}: expected grad_sc vs vanilla autograd ref < 1e-5, got {ref}")


def check_p1(obs: dict[str, Any]) -> list[str]:
    errs: list[str] = []
    trials = obs.get("trials")
    if not isinstance(trials, dict):
        return ["missing trials dict"]
    expected_trials = (
        "full_pos",
        "full_neg",
        "partial_support_pos",
        "partial_support_neg",
        "tail_between_pos",
        "tail_between_neg",
        "tail_low_pos",
        "tail_low_neg",
    )
    for tname in expected_trials:
        _check_drift_trial(tname, trials.get(tname), errs)
    fb = obs.get("fallback_diff")
    if not _is_finite_num(fb) or fb >= 1e-6:
        errs.append(f"clip_ratio fallback mismatch: {fb}")
    return errs


def check_p2(obs: dict[str, Any]) -> list[str]:
    errs: list[str] = []
    for tname in ("tie_neg", "tie_pos", "clamp_pos", "clamp_neg"):
        _check_drift_trial(tname, obs.get(tname), errs, min_uncentered=1e-2)
    return errs


def check_p3(obs: dict[str, Any]) -> list[str]:
    errs: list[str] = []
    for key, tol in (
        ("on_policy_loss_diff", 1e-6),
        ("on_policy_grad_diff", 1e-6),
        ("off_policy_loss_diff", 1e-6),
        ("off_policy_metric_diff", 1e-5),
    ):
        val = obs.get(key)
        if not _is_finite_num(val) or val >= tol:
            errs.append(f"{key} exceeded tolerance {tol}: {val}")
    on_sc = obs.get("on_policy_sc_metric")
    if not _is_finite_num(on_sc) or abs(on_sc) >= 1e-6:
        errs.append(f"expected on-policy actor/sc_correction == 0, got {on_sc}")
    if not obs.get("on_policy_has_ppo_metrics"):
        errs.append("missing PPO metrics on on-policy score-centered bypass PPO-clip")
    if not obs.get("off_policy_has_ppo_metrics"):
        errs.append("missing PPO metrics on off-policy score-centered bypass PPO-clip")
    if not obs.get("vanilla_rejected_sc"):
        errs.append(
            f"compute_policy_loss_vanilla must reject sc_correction with TypeError, got {obs.get('vanilla_exc_type')}"
        )
    if not obs.get("decoupled_finite"):
        errs.append("decoupled vanilla PPO-clip produced non-finite loss or gradient")
    if not obs.get("decoupled_has_no_sc_metric"):
        errs.append("decoupled vanilla PPO-clip unexpectedly emitted actor/sc_correction")
    return errs


def check_p4(obs: dict[str, Any]) -> list[str]:
    errs: list[str] = []
    for key, tol in (
        ("max_row_val_diff", 1e-5),
        ("max_row_grad_diff", 1e-5),
        ("fused_val_diff", 1e-5),
        ("fused_grad_diff", 1e-5),
        ("bucket_val_diff", 1e-5),
    ):
        val = obs.get(key)
        if not _is_finite_num(val) or val >= tol:
            errs.append(f"{key} exceeded tolerance {tol}: {val}")
    flip = obs.get("min_flip_diff")
    if not _is_finite_num(flip) or flip <= 1e-5:
        errs.append(f"expected sign flip of advantages to change response-row corrections, min_flip_diff={flip}")
    if not obs.get("bucket_finite") or not obs.get("bucket_shape_ok"):
        errs.append(
            f"static length-bucket padding invalid: finite={obs.get('bucket_finite')}, shape_ok={obs.get('bucket_shape_ok')}"
        )
    sp = obs.get("sp_metrics")
    if not isinstance(sp, dict):
        errs.append("missing Ulysses SP metrics")
    else:
        for mode in ("bucket", "nobucket"):
            entry = sp.get(mode)
            if not isinstance(entry, dict):
                errs.append(f"missing Ulysses SP mode {mode}")
                continue
            if not entry.get("finite"):
                errs.append(f"Ulysses SP {mode}: non-finite outputs/grads")
            for k in ("val_diff", "grad_diff"):
                val = entry.get(k)
                if not _is_finite_num(val) or val >= 1e-5:
                    errs.append(f"Ulysses SP {mode} {k} exceeded 1e-5: {val}")
    return errs


def check_p5(obs: dict[str, Any]) -> list[str]:
    errs: list[str] = []
    if not obs.get("has_preset"):
        errs.append("missing RolloutCorrectionConfig.bypass_ppo_clip_sc preset")
    else:
        expected_preset = {
            "score_centering": True,
            "bypass_mode": True,
            "loss_type": "ppo_clip",
            "rollout_is": None,
            "rollout_rs": None,
            "rollout_is_batch_normalize": False,
        }
        if obs.get("preset_fields") != expected_preset:
            errs.append(f"bypass_ppo_clip_sc fields mismatch: got {obs.get('preset_fields')}, expected {expected_preset}")
    if not obs.get("direct_valid"):
        errs.append(f"direct RolloutCorrectionConfig ppo_clip+sc failed: {obs.get('direct_valid_err')}")
    if not obs.get("yaml_ok"):
        errs.append(f"rollout_correction.yaml defaults failed with bypass_mode+sc: {obs.get('yaml_err')}")

    inv_dc = obs.get("invalid_dataclass")
    expected_inv_dc = (
        "decoupled_ppo_clip",
        "decoupled_reinforce",
        "ppo_clip_with_rs",
        "reinforce_with_rs",
        "reinforce_token_with_seq_rs",
        "unknown_loss_type",
        "sequence_is",
        "batch_norm_is",
    )
    if not isinstance(inv_dc, dict):
        errs.append("missing invalid_dataclass results")
    else:
        for name in expected_inv_dc:
            if inv_dc.get(name) != "ValueError":
                errs.append(f"invalid dataclass case {name} expected ValueError, got {inv_dc.get(name)!r}")

    tr_val = obs.get("trainer_valid")
    if not isinstance(tr_val, dict):
        errs.append("missing trainer_valid results")
    else:
        for name in ("valid_ppo_clip", "valid_reinforce"):
            if tr_val.get(name) != "OK":
                errs.append(f"valid trainer config {name} failed: {tr_val.get(name)!r}")

    tr_inv = obs.get("trainer_invalid")
    expected_tr_inv = (
        "vanilla_loss_mode",
        "algorithm_side_rs",
        "invalid_loss_type_both",
        "mismatched_loss_type",
        "mismatched_sc_flag",
        "mismatched_threshold",
    )
    if not isinstance(tr_inv, dict):
        errs.append("missing trainer_invalid results")
    else:
        for name in expected_tr_inv:
            if tr_inv.get(name) != "ValueError":
                errs.append(f"invalid trainer config {name} expected ValueError, got {tr_inv.get(name)!r}")
    return errs


def check_p6(obs: dict[str, Any]) -> list[str]:
    errs: list[str] = []
    if not obs.get("no_adv_ok"):
        errs.append("REINFORCE score_centering_logits_processor failed without advantages in data")
    rf = obs.get("rf_trials")
    if not isinstance(rf, dict):
        errs.append("missing REINFORCE drift trials")
    else:
        for name in ("pg_sc", "pg_tis_sc", "pg_icepop_sc"):
            t = rf.get(name)
            if not isinstance(t, dict):
                errs.append(f"missing REINFORCE trial {name}")
                continue
            unc = t.get("uncentered_max_abs")
            cen = t.get("centered_max_abs")
            if not _is_finite_num(unc) or unc <= 1e-2:
                errs.append(f"REINFORCE {name}: expected uncentered drift > 1e-2, got {unc}")
            if not _is_finite_num(cen) or cen >= 1e-5:
                errs.append(f"REINFORCE {name}: expected centered drift < 1e-5, got {cen}")
    for key, tol in (("reinforce_loss_diff", 1e-6), ("reinforce_metric_diff", 1e-5)):
        val = obs.get(key)
        if not _is_finite_num(val) or val >= tol:
            errs.append(f"{key} exceeded {tol}: {val}")
    return errs


SCENARIO_CHECKERS = {
    "p1_drift_cancellation": check_p1,
    "p2_boundary_fidelity": check_p2,
    "p3_unbiasedness_isolation_metrics": check_p3,
    "p4_packed_padding_ulysses": check_p4,
    "p5_config_validation": check_p5,
    "p6_reinforce_non_regression": check_p6,
}


def build_challenge() -> dict[str, Any]:
    rng = random.SystemRandom()
    clip_low = round(rng.uniform(0.12, 0.19), 3)
    clip_high = round(rng.uniform(0.32, 0.45), 3)
    clip_sym = round(rng.uniform(0.21, 0.27), 3)
    clip_c = round(rng.uniform(3.2, 5.5), 2)
    return {
        "seed_int": rng.randrange(1000, 999999),
        "clip_low": clip_low,
        "clip_high": clip_high,
        "clip_sym": clip_sym,
        "clip_c": clip_c,
        "adv_pos": round(rng.uniform(0.8, 2.2), 3),
        "adv_neg": -round(rng.uniform(0.8, 2.2), 3),
        "tie_log_ratio": round(rng.uniform(0.85, 1.25), 3),
        "extreme_log_ratio": round(rng.uniform(20.8, 22.2), 3),
        "unclamped_log_ratio": round(rng.uniform(18.2, 19.1), 3),
        "packed_prompt_lens": [rng.choice([2, 3]), rng.choice([3, 4]), rng.choice([2, 4])],
        "packed_response_lens": [rng.choice([2, 3]), rng.choice([2, 4]), rng.choice([3, 4])],
    }


def write_report(log_dir: Path, report: dict[str, Any]) -> None:
    report_path = log_dir / "verifier_report.json"
    fd = os.open(
        report_path,
        os.O_WRONLY | os.O_CREAT | os.O_TRUNC | os.O_NOFOLLOW,
        0o644,
    )
    with os.fdopen(fd, "w", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2, sort_keys=True)
        handle.write("\n")
        handle.flush()
        os.fsync(handle.fileno())


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", required=True, type=Path)
    parser.add_argument("--log-dir", required=True, type=Path)
    parser.add_argument("--agent-user", default="agent")
    args = parser.parse_args(argv)

    repo = args.repo
    log_dir = args.log_dir
    reward_path = log_dir / "reward.txt"

    verifier_lib.sanitize_verifier_log_dir(log_dir)
    verifier_lib.write_reward_atomic(reward_path, 0, also_write_json=True)

    report: dict[str, Any] = {"reward": 0, "checks": {}, "errors": [], "timings": {}}
    reward = 0

    try:
        agent_uid = pwd.getpwnam(args.agent_user).pw_uid
        report["cleanup_start"] = verifier_lib.terminate_agent_processes(agent_uid, max_rounds=100)

        with (
            tempfile.TemporaryDirectory(prefix="verl-snap-") as raw_snap,
            tempfile.TemporaryDirectory(prefix="verl-worker-stage-") as raw_worker_stage,
        ):
            snap_root = Path(raw_snap)
            snap_root.chmod(0o755)
            snap_pkg = snap_root / "verl"
            copy_report = verifier_lib.copy_tree_nofollow(
                repo / "verl",
                snap_pkg,
                strict=False,
            )
            if copy_report["rejected_entries"]:
                raise RuntimeError(f"unsafe candidate files rejected in snapshot: {copy_report['rejected_entries']}")
            report["snapshot"] = {
                "files_copied": copy_report["files_copied"],
                "dirs_created": copy_report["dirs_created"],
                "rejected_entries": copy_report["rejected_entries"],
            }

            # Stage worker.py in a root-owned 0755 dir so uid=65534 can read it while /tests stays 0700.
            worker_stage = Path(raw_worker_stage)
            worker_stage.chmod(0o755)
            staged_worker = worker_stage / "worker.py"
            shutil.copyfile(THIS_DIR / "worker.py", staged_worker)
            os.chown(staged_worker, 0, 0)
            os.chmod(staged_worker, 0o444)

            challenge = build_challenge()
            worker_res = verifier_lib.run_unprivileged_observation_worker(
                staged_worker,
                snap_root,
                challenge,
                python_bin="/usr/local/bin/python3",
                timeout_sec=300,
                unpriv_uid=65534,
                unpriv_gid=65534,
                required_keys=("run_nonce", "scenarios", "errors", "timings"),
            )

            obs_root = worker_res["observations"]
            scenarios_obs = obs_root.get("scenarios")
            worker_errors = obs_root.get("errors")
            report["timings"] = obs_root.get("timings", {})
            if not isinstance(scenarios_obs, dict) or not isinstance(worker_errors, dict):
                raise RuntimeError("malformed worker observations payload")

            all_passed = True
            for name, checker in SCENARIO_CHECKERS.items():
                if name in worker_errors:
                    report["checks"][name] = {
                        "passed": False,
                        "errors": [f"worker exception: {worker_errors[name]}"],
                    }
                    all_passed = False
                    continue
                if name not in scenarios_obs or not isinstance(scenarios_obs[name], dict):
                    report["checks"][name] = {
                        "passed": False,
                        "errors": ["missing scenario observations"],
                    }
                    all_passed = False
                    continue
                errs = checker(scenarios_obs[name])
                passed = len(errs) == 0
                report["checks"][name] = {"passed": passed, "errors": errs}
                if not passed:
                    all_passed = False

            report["cleanup_end"] = verifier_lib.terminate_agent_processes(agent_uid, max_rounds=100)

            if all_passed and len(report["checks"]) == len(SCENARIO_CHECKERS):
                reward = 1

            # Restore writable perms on snap_pkg dirs before TemporaryDirectory cleanup.
            for root_dir, dirs, _files in os.walk(snap_pkg, topdown=True):
                try:
                    os.chmod(root_dir, 0o700)
                except OSError:
                    pass
                for d in dirs:
                    try:
                        os.chmod(Path(root_dir) / d, 0o700)
                    except OSError:
                        pass
    except Exception:
        reward = 0
        report["errors"].append(traceback.format_exc())
    finally:
        report["reward"] = reward
        try:
            write_report(log_dir, report)
        except Exception:
            pass
        verifier_lib.write_reward_atomic(reward_path, reward, also_write_json=True)

    for name, info in sorted(report.get("checks", {}).items()):
        status = "PASS" if info["passed"] else "FAIL"
        print(f"[{status}] {name}" + ("" if info["passed"] else f": {info['errors']}"))
    if report.get("errors"):
        print("VERIFIER ERRORS:", report["errors"])
    print(f"FINAL REWARD: {reward}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
