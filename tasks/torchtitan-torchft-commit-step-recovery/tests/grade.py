"""Trusted root-owned grader for torchtitan-torchft-commit-step-recovery."""

from __future__ import annotations

import argparse
import json
import math
import os
import secrets
import shutil
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import verifier_lib  # noqa: E402


def _warmup_cosine_lr_curve(base_lr: float, warmup_steps: int, training_steps: int, count: int) -> list[float]:
    """Independently compute TorchTitan LRSchedulersContainer default linear warmup/stable curve."""
    lrs: list[float] = []
    decay_steps = 0
    stable_steps = training_steps + 1 - warmup_steps - decay_steps
    warmup_stable_steps = warmup_steps + stable_steps
    for step in range(count):
        s = min(step, warmup_stable_steps + decay_steps - 1)
        if s < warmup_steps:
            factor = float(s + 1) / float(warmup_steps)
        else:
            factor = 1.0
        lrs.append(base_lr * factor)
    return lrs


def _approx(actual: float, expected: float, rel: float = 1e-6, abs_tol: float = 1e-9) -> bool:
    if not (isinstance(actual, (int, float)) and math.isfinite(actual)):
        return False
    return math.isclose(float(actual), float(expected), rel_tol=rel, abs_tol=abs_tol)


def _evaluate_observations(obs: dict, *, nonce: str, params: dict) -> dict[str, tuple[bool, str]]:
    checks: dict[str, tuple[bool, str]] = {}

    if not isinstance(obs, dict) or obs.get("schema_version") != "torchtitan_torchft_obs.v1":
        checks["schema"] = (False, f"bad schema: {obs.get('schema_version') if isinstance(obs, dict) else type(obs)}")
        return checks
    if obs.get("run_nonce") != nonce:
        checks["nonce"] = (False, "nonce mismatch")
        return checks

    data = obs.get("checks") or {}
    errors = obs.get("errors") or {}
    required_keys = [
        "checkpoint",
        "manager_max_retries",
        "trainer_config",
        "optim_step",
        "engine_optim_step",
        "train_step",
        "train_loop",
    ]
    for key in required_keys:
        if key in errors:
            checks[f"{key}.no_error"] = (False, errors[key].splitlines()[0])
            continue
        if key not in data or not isinstance(data[key], dict):
            checks[f"{key}.present"] = (False, "missing observation section")

    base_lr = float(params["base_lr"])
    ckpt_lr = float(params["checkpoint_lr"])
    ckpt_step = int(params["ckpt_step"])
    ckpt_batches = int(params["ckpt_batches"])
    sentinel_step = int(params["sentinel_step"])
    max_retries_val = int(params["max_retries_val"])
    step_flops = int(params["step_flops"])
    resume_step = int(params["resume_step"])
    timeout_sec = int(params["timeout_sec"])
    lr_curve = _warmup_cosine_lr_curve(base_lr, 30, 30, 35)

    # 1. Checkpoint checks
    if "checkpoint" in data and "checkpoint" not in errors:
        ck = data["checkpoint"]
        ps = ck.get("per_step", {})
        ss = ck.get("semi_sync", {})
        ms = ck.get("missing_manager_state_load", {})
        checks["ckpt.per_step_restores_manager"] = (
            ps.get("saved_ok") is True
            and ps.get("loaded_ok") is True
            and ps.get("resumed_manager_step") == ckpt_step
            and ps.get("resumed_manager_batches") == ckpt_batches
            and ps.get("resumed_train_state_step") == ckpt_step,
            json.dumps(ps),
        )
        allowed_rec_keys = {"model", "optimizer", "lr_scheduler", "train_state", "ema"}
        checks["ckpt.recovery_omits_manager_per_step"] = (
            ps.get("recovery_has_manager_payload") is False
            and set(ps.get("recovery_keys") or []) <= allowed_rec_keys,
            json.dumps(ps),
        )
        checks["ckpt.semi_sync_omits_manager"] = (
            ss.get("saved_ok") is True
            and ss.get("loaded_ok") is True
            and ss.get("resumed_manager_step") == 0
            and ss.get("resumed_manager_batches") == 0
            and ss.get("resumed_train_state_step") == ckpt_step
            and ss.get("recovery_has_manager_payload") is False
            and set(ss.get("recovery_keys") or []) <= allowed_rec_keys,
            json.dumps(ss),
        )
        checks["ckpt.missing_manager_fails_per_step"] = (
            ms.get("raised") is True,
            json.dumps(ms),
        )

    # 2. Manager max_retries checks
    if "manager_max_retries" in data and "manager_max_retries" not in errors:
        mm = data["manager_max_retries"]
        checks["manager.default_max_retries_10"] = (
            mm.get("default_manager_config") == 10
            and mm.get("default_fault_tolerance_config") == 10,
            f"mgr={mm.get('default_manager_config')} ft={mm.get('default_fault_tolerance_config')}",
        )
        checks["manager.negative_max_retries_raises"] = (
            mm.get("negative_errors") == ["ValueError", "ValueError"]
            and mm.get("ft_negative_error") == "ValueError"
            and mm.get("zero_ok") is True,
            json.dumps({k: mm.get(k) for k in ("negative_errors", "ft_negative_error", "zero_ok", "zero_err")}),
        )
        fwd = mm.get("forwarded", {})
        checks["manager.forwarding_per_step_and_semi_sync"] = (
            fwd.get("default_per_step") == {"has_max_retries_kwarg": True, "max_retries": 10}
            and fwd.get("explicit_per_step") == {"has_max_retries_kwarg": True, "max_retries": max_retries_val}
            and fwd.get("zero_per_step") == {"has_max_retries_kwarg": True, "max_retries": 0}
            and fwd.get("none_per_step") == {"has_max_retries_kwarg": True, "max_retries": None}
            and fwd.get("local_sgd") == {"has_max_retries_kwarg": True, "max_retries": None}
            and fwd.get("diloco") == {"has_max_retries_kwarg": True, "max_retries": None},
            json.dumps(fwd),
        )

    # 3. Trainer config validation checks
    if "trainer_config" in data and "trainer_config" not in errors:
        tc = data["trainer_config"]
        checks["trainer_config.rejects_non_ft_optim_per_step"] = (
            tc.get("plain_optim_per_step") == "ValueError"
            and tc.get("ft_optim_plain_container_per_step") == "ValueError"
            and tc.get("plain_optim_ft_container_per_step") == "ValueError"
            and tc.get("valid_ft_per_step") is None
            and tc.get("plain_optim_semi_sync") is None
            and tc.get("plain_optim_disabled") is None,
            json.dumps(tc),
        )

    # 4. TorchFTOptim / TorchFTOptimizersContainer commit gating + EMA
    if "optim_step" in data and "optim_step" not in errors:
        op = data["optim_step"]
        ano = op.get("after_vote_no", {})
        ayes = op.get("after_vote_yes", {})
        eno = op.get("excluded_sched_no", {})
        eyes = op.get("excluded_sched_yes", {})
        ss = op.get("semi_sync", {})
        checks["optim.vote_no_freezes_weight_lr_epoch_ema"] = (
            ano.get("weight_changed") is False
            and ano.get("last_epoch") == 0
            and _approx(ano.get("lr"), op.get("initial_lr"))
            and ano.get("ema_calls") == 0
            and ano.get("should_commit_calls") == 1,
            json.dumps(ano),
        )
        checks["optim.vote_yes_updates_weight_lr_epoch_ema"] = (
            ayes.get("weight_changed") is True
            and ayes.get("last_epoch") == 1
            and _approx(ayes.get("lr"), lr_curve[1])
            and ayes.get("ema_calls") == 1
            and ayes.get("ema_call_args") == [[7]]
            and ayes.get("should_commit_calls") == 2,
            json.dumps(ayes),
        )
        checks["optim.excluded_lr_sched_preserved_across_retry"] = (
            eno.get("weight_changed") is False
            and eno.get("last_epoch") == 0
            and _approx(eno.get("lr"), ckpt_lr)
            and eno.get("ema_calls") == 0
            and eyes.get("weight_changed") is True
            and eyes.get("last_epoch") == 1
            and eyes.get("ema_calls") == 1,
            json.dumps({"no": eno, "yes": eyes, "expected_lr": ckpt_lr}),
        )
        checks["optim.semi_sync_bypasses_vote_gate"] = (
            ss.get("weight_changed") is True
            and ss.get("last_epoch") == 1
            and ss.get("ema_calls") == 1
            and ss.get("should_commit_calls") == 0,
            json.dumps(ss),
        )

    # 5. Engine optim_step recovery preservation
    if "engine_optim_step" in data and "engine_optim_step" not in errors:
        eo = data["engine_optim_step"]
        expected_trajectories = {
            "resume": [4, 4, 5, 23],
            "heal_vote_no": [1, 2, 19, 20],
            "sync_heal_vote_yes": [1, 20],
            "sync_heal_vote_no": [1, 19],
        }
        for cname, exp_steps in expected_trajectories.items():
            hist = eo.get(cname)
            ok = isinstance(hist, list) and len(hist) == len(exp_steps)
            if ok:
                for row, exp in zip(hist, exp_steps, strict=True):
                    if not (
                        row.get("num_completed_steps") == exp
                        and row.get("state_dict_step") == exp
                        and row.get("last_epoch") == exp
                        and _approx(row.get("lr"), lr_curve[exp])
                    ):
                        ok = False
                        break
            checks[f"engine.optim_step.{cname}"] = (ok, json.dumps({"actual": hist, "expected_steps": exp_steps}))

    # 6. train_step agreement, LR, reductions, metrics windows
    if "train_step" in data and "train_step" not in errors:
        ts = data["train_step"]
        ga, gb, gc, gd = ts.get("group_a", {}), ts.get("group_b", {}), ts.get("group_c", {}), ts.get("group_d", {})
        checks["train_step.replica_log_agreement"] = (
            ga.get("final_step") == 20
            and gb.get("final_step") == 20
            and gc.get("final_step") == 20
            and gd.get("final_step") == 20
            and ga.get("reduced_ft_pg", [False])[-1] is True
            and gb.get("reduced_ft_pg", [False])[-1] is True
            and gc.get("reduced_ft_pg", [False])[-1] is True
            and gd.get("reduced_ft_pg", [False])[-1] is True
            and [i for i, r in enumerate(ga.get("reduced_ft_pg", [])) if r] == [0, 9, 19]
            and [i for i, r in enumerate(gb.get("reduced_ft_pg", [])) if r] == [0, 9, 20]
            and gc.get("last_epoch") == 20
            and gd.get("last_epoch") == 20
            and bool(ga.get("logged"))
            and bool(gc.get("logged"))
            and bool(gd.get("logged"))
            and ga["logged"][-1]["step"] == 20
            and _approx(ga["logged"][-1]["avg_loss"], 2.0)
            and _approx(gc["logged"][-1]["avg_loss"], 2.0)
            and _approx(gc["logged"][-1]["lr"], lr_curve[19])
            and _approx(gd["logged"][-1]["lr"], lr_curve[19])
            and _approx(gc["logged"][-1]["lr"], ga["logged"][-1]["lr"])
            and [r["divisor"] for r in ga["logged"]] == [1, 9, 10]
            and gc["logged"][-1]["divisor"] == 2,
            json.dumps({"a_last": ga.get("logged", [])[-1:], "b_step": gb.get("final_step"), "c": gc, "d": gd}),
        )

        du = ts.get("dp_uncommitted", {})
        dc_ft = ts.get("dp_committed_ft", {})
        dc_no = ts.get("dp_committed_no_ft", {})
        checks["train_step.uncommitted_skips_log_and_reductions"] = (
            du.get("logged") == []
            and du.get("reduced_ft_pg") == [False]
            and du.get("max_reduced") == [False]
            and du.get("final_step") == 0,
            json.dumps(du),
        )
        checks["train_step.dp_cp_committed_loss_and_flops"] = (
            len(dc_ft.get("logged", [])) == 1
            and _approx(dc_ft["logged"][0]["avg_loss"], 2.0)
            and _approx(dc_ft["logged"][0]["num_flops"], step_flops)
            and len(dc_no.get("logged", [])) == 1
            and _approx(dc_no["logged"][0]["avg_loss"], 6.0)
            and _approx(dc_no["logged"][0]["num_flops"], step_flops),
            json.dumps({"ft": dc_ft, "no_ft": dc_no}),
        )

        ex_y = ts.get("excluded_sched_yes", {})
        ex_ny = ts.get("excluded_sched_no_yes", {})
        checks["train_step.logged_lr_matches_stepped_lr"] = (
            ex_y.get("final_step") == 20
            and ex_y.get("last_epoch") == 1
            and len(ex_y.get("logged", [])) == 1
            and _approx(ex_y["logged"][0]["lr"], ckpt_lr)
            and ex_ny.get("final_step") == 20
            and ex_ny.get("last_epoch") == 1
            and len(ex_ny.get("logged", [])) == 1
            and _approx(ex_ny["logged"][0]["lr"], ckpt_lr),
            json.dumps({"yes": ex_y, "no_yes": ex_ny, "expected_lr": ckpt_lr}),
        )

        mw_cases = {
            "mw_heal_forward": (3, 20, [1, 12], [0, 1], step_flops * 13),
            "mw_heal_backward": (0, 20, [1], [0], step_flops * 2),
            "mw_heal_backward_log": (0, 30, [1], [0], step_flops * 2),
            "mw_retry": (10, 20, [1, 9, 10], [0, 1, 10], step_flops * 11),
        }
        for key, (rec_idx, exp_step, exp_divs, exp_resets, exp_last_flops) in mw_cases.items():
            row = ts.get(key, {})
            reduced = row.get("reduced_ft_pg", [])
            logged = row.get("logged", [])
            ok = (
                len(reduced) > rec_idx
                and reduced[rec_idx] is False
                and bool(reduced)
                and reduced[-1] is True
                and row.get("final_step") == exp_step
                and row.get("last_epoch") == exp_step
                and bool(logged)
                and logged[-1]["step"] == exp_step
                and _approx(logged[-1]["lr"], lr_curve[exp_step - 1])
                and [r["divisor"] for r in logged] == exp_divs
                and row.get("resets") == exp_resets
                and _approx(logged[-1]["num_flops"], exp_last_flops)
            )
            checks[f"train_step.{key}"] = (ok, json.dumps(row))

        ss_plain = ts.get("semi_sync_plain_opt", {})
        checks["train_step.semi_sync_plain_optimizer_fallback"] = (
            ss_plain.get("final_step") == 1
            and len(ss_plain.get("logged", [])) == 1
            and ss_plain["logged"][0]["step"] == 1
            and _approx(ss_plain["logged"][0]["lr"], ckpt_lr),
            json.dumps(ss_plain),
        )

    # 7. Full train() loop side-effect & timeout gating
    if "train_loop" in data and "train_loop" not in errors:
        tl = data["train_loop"]
        loop_cases = {
            "vote_no": (3, 2, [{"step": 1, "last_step": False}, {"step": 2, "last_step": True}], [1, 2], 2, 1),
            "recovery_vote_no": (3, 7, [{"step": 6, "last_step": False}, {"step": 7, "last_step": True}], [6, 7], 2, 6),
            "resume_past_one": (2, resume_step + 2, [{"step": resume_step + 1, "last_step": False}, {"step": resume_step + 2, "last_step": True}], [resume_step + 1, resume_step + 2], 2, resume_step + 1),
        }
        for cname, (exp_attempts, exp_final, exp_saves, exp_vals, exp_prof, exp_timeout_step) in loop_cases.items():
            row = tl.get(cname, {})
            timeouts = row.get("timeouts", [])
            ok = (
                row.get("attempts") == exp_attempts
                and row.get("final_step") == exp_final
                and row.get("saves") == exp_saves
                and row.get("validates") == exp_vals
                and row.get("profiler_steps") == exp_prof
                and len(timeouts) == 1
                and _approx(timeouts[0].get("seconds"), float(timeout_sec))
                and timeouts[0].get("step") == exp_timeout_step
            )
            checks[f"train_loop.{cname}"] = (ok, json.dumps(row))

    return checks


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo", required=True)
    parser.add_argument("--log-dir", required=True)
    parser.add_argument("--agent-user", default="agent")
    args = parser.parse_args()

    log_dir = Path(args.log_dir)
    reward_path = log_dir / "reward.txt"
    verifier_lib.sanitize_verifier_log_dir(log_dir)
    verifier_lib.write_reward_atomic(reward_path, 0)

    import pwd

    agent_uid = pwd.getpwnam(args.agent_user).pw_uid
    verifier_lib.terminate_agent_processes(agent_uid)

    work_dir = Path(tempfile.mkdtemp(prefix="tt-ft-verify-"))
    os.chmod(work_dir, 0o755)
    try:
        snapshot_dir = work_dir / "candidate"
        verifier_lib.copy_tree_nofollow(Path(args.repo), snapshot_dir)

        rng = secrets.SystemRandom()
        params = {
            "base_lr": 0.1,
            "checkpoint_lr": round(rng.uniform(0.041, 0.089), 4),
            "ckpt_step": rng.randint(12, 24),
            "ckpt_batches": rng.randint(25, 60),
            "sentinel_step": rng.randint(2, 7),
            "max_retries_val": rng.randint(3, 9),
            "step_flops": rng.choice([256, 400, 512, 640]),
            "resume_step": rng.randint(3, 9),
            "timeout_sec": rng.randint(15, 120),
        }

        worker_script = work_dir / "worker.py"
        shutil.copy2(Path(__file__).resolve().parent / "worker.py", worker_script)
        os.chown(worker_script, 0, 0)
        os.chmod(worker_script, 0o444)

        report: dict = {"params": params, "checks": {}}
        try:
            result = verifier_lib.run_unprivileged_observation_worker(
                worker_script=worker_script,
                candidate_snapshot_dir=snapshot_dir,
                input_payload={"params": params},
                work_dir=work_dir / "worker_stage",
                timeout_sec=180,
                required_keys=("schema_version", "run_nonce", "checks", "errors"),
            )
        except Exception as exc:
            report["error"] = f"worker failed: {exc}"
            print(f"WORKER_FAILED: {exc}", flush=True)
            (log_dir / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
            verifier_lib.write_reward_atomic(reward_path, 0)
            return 1

        report["returncode"] = result["returncode"]
        report["stdout_tail"] = result["stdout"][-4000:]
        report["stderr_tail"] = result["stderr"][-4000:]
        obs = result["observations"]
        nonce = result["run_nonce"]

        checks = _evaluate_observations(obs, nonce=nonce, params=params)
        passed = sum(1 for ok, _ in checks.values() if ok)
        total = len(checks)
        all_ok = total > 0 and passed == total and not (obs.get("errors") or {})
        report["passed"] = passed
        report["total"] = total
        report["checks"] = {k: {"ok": ok, "detail": detail} for k, (ok, detail) in checks.items()}
        (log_dir / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")

        for k, (ok, detail) in checks.items():
            status = "PASS" if ok else "FAIL"
            print(f"[{status}] {k}" + ("" if ok else f" :: {detail}"), flush=True)
        for k, err in (obs.get("errors") or {}).items():
            print(f"[WORKER_ERROR] {k}:\n{err[-1500:]}", flush=True)
        print(f"SUMMARY: {passed}/{total} passed (reward={1 if all_ok else 0})", flush=True)
        verifier_lib.write_reward_atomic(reward_path, 1 if all_ok else 0)
        return 0 if all_ok else 1
    finally:
        for root, dirs, files in os.walk(work_dir, topdown=True):
            for name in dirs:
                try:
                    os.chmod(os.path.join(root, name), 0o700)
                except OSError:
                    pass
            for name in files:
                try:
                    os.chmod(os.path.join(root, name), 0o600)
                except OSError:
                    pass
        shutil.rmtree(work_dir, ignore_errors=True)


if __name__ == "__main__":
    import traceback

    try:
        raise SystemExit(main())
    except Exception as _exc:
        print(f"GRADER_EXCEPTION: {type(_exc).__name__}: {_exc}", flush=True)
        traceback.print_exc()
        raise SystemExit(1)
