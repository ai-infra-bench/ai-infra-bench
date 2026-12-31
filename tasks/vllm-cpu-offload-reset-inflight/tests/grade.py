#!/usr/bin/env python3
"""Trusted root-parent verifier for vllm-cpu-offload-reset-inflight.

Never imports candidate vLLM code. Safely snapshots `/workspace/vllm/vllm` into
a root-owned read-only directory using `O_NOFOLLOW + fstat`, runs the
observation-only worker under UID/GID 65534:65534 with `env -i` and an
`O_CLOEXEC` result pipe, evaluates all 30 behavioral scenarios and both
multiprocessing lifecycle modes strictly in this trusted root process, and
publishes an atomic Mode B continuous [0.0, 1.0] milestone reward to
`reward.txt` / `reward.json` (plus `rubric.json` when the hard gate passes,
unlinking any stale `rubric.json` when the hard gate or verifier fails).
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import pwd
import secrets
import shutil
import sys
import tempfile
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))
import float_reward
import verifier_lib
import verifier_pipe

# verifier-allow: cr5-missing-drift-check (Non-timed Mode B functional milestone verifier; time.monotonic() in verifier_pipe.py is used only for subprocess timeout polling)
UNPRIV_UID = 65534
UNPRIV_GID = 65534
FRESH_EXPECTED_TOKENS = 32  # 2 blocks * BLOCK_SIZE(16)

HARD_GATE_CHECKS: tuple[str, ...] = (
    "idle_eager_short",
    "idle_eager_long",
    "idle_lazy_short",
    "idle_lazy_long",
    "reset_connector_false_eager",
    "reset_connector_false_lazy",
    "ownership_store_eager",
    "ownership_load_eager",
    "ownership_store_lazy",
    "ownership_load_lazy",
)

# (milestone_name, weight, check_names, required_milestones)
MILESTONE_SPEC: tuple[tuple[str, float, tuple[str, ...], tuple[str, ...]], ...] = (
    (
        "inflight_drain_and_pool_reset",
        0.20,
        (
            "repeated_cycles_eager",
            "repeated_cycles_lazy",
            "inflight_store_eager_short",
            "inflight_store_eager_medium",
            "inflight_store_eager_long",
            "inflight_store_lazy_short",
            "inflight_store_lazy_medium",
            "inflight_store_lazy_long",
            "out_of_order_store",
            "partial_worker_store",
            "inflight_load_eager_short",
            "inflight_load_eager_long",
            "inflight_load_lazy_short",
            "inflight_load_lazy_long",
            "simultaneous_store_load_eager",
            "simultaneous_store_load_lazy",
        ),
        (),
    ),
    (
        "store_polling_liveness",
        0.25,
        (
            "liveness_store_eager",
            "liveness_store_lazy",
        ),
        (),
    ),
    (
        "load_polling_liveness",
        0.25,
        (
            "liveness_load_eager",
            "liveness_load_lazy",
        ),
        (),
    ),
    (
        "real_engine_e2e_lifecycle",
        0.30,
        (
            "lifecycle_spawn_worker",
            "lifecycle_eager",
            "lifecycle_lazy",
        ),
        ("store_polling_liveness", "load_polling_liveness"),
    ),
)

ALL_EXPECTED_CHECKS: tuple[str, ...] = (
    *HARD_GATE_CHECKS,
    *(check for _, _, checks, _ in MILESTONE_SPEC for check in checks),
)


def _score_checks(all_checks: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """Compute hard-gated Mode B milestone rubric from the 33 check verdicts."""
    if len(all_checks) != len(ALL_EXPECTED_CHECKS) or set(all_checks) != set(
        ALL_EXPECTED_CHECKS
    ):
        missing = sorted(set(ALL_EXPECTED_CHECKS) - set(all_checks))
        extra = sorted(set(all_checks) - set(ALL_EXPECTED_CHECKS))
        raise RuntimeError(
            f"unexpected check set: missing={missing!r} extra={extra!r}"
        )

    passed_count = sum(1 for item in all_checks.values() if item["passed"])
    total_count = len(all_checks)
    all_passed = passed_count == total_count
    hard_gate_passed = all(
        bool(all_checks[name]["passed"]) for name in HARD_GATE_CHECKS
    )

    milestone_details: dict[str, dict[str, Any]] | None
    if not hard_gate_passed:
        rubric: dict[str, float] | None = None
        milestone_details = None
        score = 0.0
    else:
        rubric = {}
        milestone_details = {}
        milestone_passed: dict[str, bool] = {}
        for milestone_name, weight, check_names, requires in MILESTONE_SPEC:
            checks_ok = all(bool(all_checks[name]["passed"]) for name in check_names)
            for req in requires:
                if req not in milestone_passed:
                    raise RuntimeError(
                        f"milestone {milestone_name!r} requires unknown or later milestone {req!r}"
                    )
            requires_ok = all(milestone_passed[req] for req in requires)
            passed = checks_ok and requires_ok
            milestone_passed[milestone_name] = passed
            earned = weight if passed else 0.0
            rubric[milestone_name] = earned
            milestone_details[milestone_name] = {
                "passed": passed,
                "checks_passed": checks_ok,
                "requires": list(requires),
                "requires_passed": requires_ok,
                "weight": weight,
                "score": earned,
            }
        score = round(sum(rubric.values()), 6)

    score = float_reward.validate_float_reward(score)
    return {
        "passed": passed_count,
        "total": total_count,
        "all_passed": all_passed,
        "hard_gate_passed": hard_gate_passed,
        "score": score,
        "reward": score,
        "rubric": rubric,
        "milestones": milestone_details,
    }


def _unlink_stale_rubric(log_dir: Path) -> None:
    rubric = log_dir / "rubric.json"
    try:
        os.unlink(rubric)
    except FileNotFoundError:
        pass
    except IsADirectoryError:
        os.rename(rubric, log_dir / f".planted-{os.urandom(8).hex()}")


def _check_reservation(obs: Any) -> bool:
    if not isinstance(obs, dict):
        return False
    return (
        isinstance(obs.get("owned_count"), int)
        and obs["owned_count"] > 0
        and obs.get("free_after_drain") == 0
        and obs.get("overlap_count") == 0
        and obs.get("over_alloc_error") == "ValueError"
        and "Cannot get 1 free blocks" in str(obs.get("over_alloc_message") or "")
    )


def _check_fresh(obs: Any) -> bool:
    return (
        isinstance(obs, dict)
        and obs.get("hit_tokens") == FRESH_EXPECTED_TOKENS
        and obs.get("async_load") is True
    )


def _check_gated(data: dict[str, Any]) -> bool:
    return (
        data.get("reset_1") is False
        and data.get("reset_2") is False
        and data.get("thread_alive") is False
        and data.get("thread_errors") == []
        and data.get("reset_after") is True
    )


def _grade_suite(cases_obs: dict[str, Any]) -> dict[str, dict[str, Any]]:
    checks: dict[str, dict[str, Any]] = {}

    def _record(name: str, ok: bool, detail: str = "") -> None:
        checks[name] = {"passed": bool(ok), "detail": detail}

    def _extract(name: str) -> tuple[dict[str, Any] | None, str]:
        entry = cases_obs.get(name)
        if not isinstance(entry, dict):
            return None, "missing case record"
        if entry.get("error") is not None:
            return None, str(entry.get("error"))
        data = entry.get("data")
        if not isinstance(data, dict):
            return None, "missing case data"
        return data, ""

    # 1. Ownership reservation (4 cases)
    for mode in ("eager", "lazy"):
        for kind in ("store", "load"):
            name = f"ownership_{kind}_{mode}"
            data, err = _extract(name)
            if data is None:
                _record(name, False, err)
                continue
            ok = (
                data.get("reset_before") is False
                and _check_reservation(data.get("gpu_reservation"))
                and _check_reservation(data.get("cpu_reservation"))
                and data.get("reset_after") is True
                and data.get("old_hit_tokens") == 0
                and _check_fresh(data.get("fresh"))
            )
            _record(name, ok, "" if ok else json.dumps(data, sort_keys=True))

    # 2. Idle reset & idempotence (4 cases)
    for mode in ("eager", "lazy"):
        for size_label in ("short", "long"):
            name = f"idle_{mode}_{size_label}"
            data, err = _extract(name)
            if data is None:
                _record(name, False, err)
                continue
            ok = (
                isinstance(data.get("hit_before"), int)
                and data["hit_before"] > 0
                and data.get("reset_1") is True
                and data.get("hit_after") == 0
                and data.get("reset_2") is True
                and _check_fresh(data.get("fresh"))
            )
            _record(name, ok, "" if ok else json.dumps(data, sort_keys=True))

    # 3. In-flight store (6 cases)
    for mode in ("eager", "lazy"):
        for size_label in ("short", "medium", "long"):
            name = f"inflight_store_{mode}_{size_label}"
            data, err = _extract(name)
            if data is None:
                _record(name, False, err)
                continue
            ok = (
                _check_gated(data)
                and data.get("old_hit_tokens") == 0
                and _check_fresh(data.get("fresh"))
            )
            _record(name, ok, "" if ok else json.dumps(data, sort_keys=True))

    # 4. In-flight load (4 cases)
    for mode in ("eager", "lazy"):
        for size_label in ("short", "long"):
            name = f"inflight_load_{mode}_{size_label}"
            data, err = _extract(name)
            if data is None:
                _record(name, False, err)
                continue
            ok = (
                _check_gated(data)
                and data.get("old_hit_tokens") == 0
                and _check_fresh(data.get("fresh"))
            )
            _record(name, ok, "" if ok else json.dumps(data, sort_keys=True))

    # 5. reset_connector=False (2 cases)
    for mode in ("eager", "lazy"):
        name = f"reset_connector_false_{mode}"
        data, err = _extract(name)
        if data is None:
            _record(name, False, err)
            continue
        ok = (
            data.get("reset_false") is True
            and isinstance(data.get("hit_after_local"), int)
            and data["hit_after_local"] > 0
            and data.get("reset_true") is True
            and data.get("hit_after_reset") == 0
        )
        _record(name, ok, "" if ok else json.dumps(data, sort_keys=True))

    # 6. Out-of-order store (1 case)
    data, err = _extract("out_of_order_store")
    if data is None:
        _record("out_of_order_store", False, err)
    else:
        ok = (
            data.get("reset_0") is False
            and data.get("reset_1") is False
            and data.get("reset_2") is True
            and data.get("first_old_hit") == 0
            and data.get("second_old_hit") == 0
        )
        _record("out_of_order_store", ok, "" if ok else json.dumps(data, sort_keys=True))

    # 7. Partial worker store (1 case)
    data, err = _extract("partial_worker_store")
    if data is None:
        _record("partial_worker_store", False, err)
    else:
        ok = (
            data.get("reset_0") is False
            and data.get("reset_1") is False
            and data.get("reset_2") is True
            and data.get("old_hit_tokens") == 0
        )
        _record("partial_worker_store", ok, "" if ok else json.dumps(data, sort_keys=True))

    # 8. Simultaneous store and load (2 cases)
    for mode in ("eager", "lazy"):
        name = f"simultaneous_store_load_{mode}"
        data, err = _extract(name)
        if data is None:
            _record(name, False, err)
            continue
        ok = (
            data.get("reset_0") is False
            and data.get("reset_1") is False
            and data.get("reset_2") is True
            and data.get("cached_old_hit") == 0
            and data.get("storing_old_hit") == 0
        )
        _record(name, ok, "" if ok else json.dumps(data, sort_keys=True))

    # 9. Repeated reset cycles (2 cases)
    for mode in ("eager", "lazy"):
        name = f"repeated_cycles_{mode}"
        data, err = _extract(name)
        if data is None:
            _record(name, False, err)
            continue
        cycles = data.get("cycles")
        ok = (
            isinstance(cycles, list)
            and len(cycles) == 5
            and all(
                isinstance(c, dict)
                and c.get("reset_before") is False
                and c.get("reset_after") is True
                and c.get("old_hit_tokens") == 0
                for c in cycles
            )
            and _check_fresh(data.get("fresh"))
        )
        _record(name, ok, "" if ok else json.dumps(data, sort_keys=True))

    # 10. Final request liveness (4 cases)
    for mode in ("eager", "lazy"):
        for kind in ("store", "load"):
            name = f"liveness_{kind}_{mode}"
            data, err = _extract(name)
            if data is None:
                _record(name, False, err)
                continue
            ok = (
                data.get("reset_before") is False
                and data.get("pending_push_before") is True
                and data.get("has_requests_before") is True
                and data.get("pending_push_after") is False
                and data.get("has_requests_after") is False
                and data.get("reset_after") is True
                and data.get("old_hit_tokens") == 0
            )
            _record(name, ok, "" if ok else json.dumps(data, sort_keys=True))

    return checks


def _grade_lifecycle(lifecycle_obs: dict[str, Any], token_prefix: str) -> dict[str, dict[str, Any]]:
    checks: dict[str, dict[str, Any]] = {}
    worker_ok = (
        lifecycle_obs.get("worker_pid_nonzero") is True
        and isinstance(lifecycle_obs.get("active_children_count"), int)
        and lifecycle_obs["active_children_count"] >= 1
    )
    checks["lifecycle_spawn_worker"] = {
        "passed": worker_ok,
        "detail": "" if worker_ok else "spawn completion worker not active",
    }

    modes_obs = lifecycle_obs.get("modes")
    if not isinstance(modes_obs, dict):
        for mode in ("eager", "lazy"):
            checks[f"lifecycle_{mode}"] = {"passed": False, "detail": "missing modes map"}
        return checks

    def _step_ok(step: Any, expected_echo: str) -> bool:
        return (
            isinstance(step, dict)
            and step.get("pending_push") is True
            and step.get("has_requests") is True
            and step.get("echoed") == expected_echo
        )

    for mode in ("eager", "lazy"):
        entry = modes_obs.get(mode)
        if not isinstance(entry, dict) or entry.get("error") is not None:
            detail = (
                str(entry.get("error"))
                if isinstance(entry, dict)
                else "missing mode record"
            )
            checks[f"lifecycle_{mode}"] = {"passed": False, "detail": detail}
            continue
        data = entry.get("data")
        if not isinstance(data, dict):
            checks[f"lifecycle_{mode}"] = {"passed": False, "detail": "missing mode data"}
            continue
        ok = (
            data.get("reset_store_before") is False
            and _check_reservation(data.get("store_gpu_reservation"))
            and _check_reservation(data.get("store_cpu_reservation"))
            and _step_ok(data.get("step_store"), f"{token_prefix}-{mode}-store")
            and data.get("reset_store_after") is True
            and data.get("old_store_hit") == 0
            and _step_ok(data.get("step_fresh"), f"{token_prefix}-{mode}-fresh-store")
            and isinstance(data.get("fresh_hit"), int)
            and data["fresh_hit"] > 0
            and data.get("reset_overlap_0") is False
            and _check_reservation(data.get("overlap_gpu_reservation"))
            and _check_reservation(data.get("overlap_cpu_reservation"))
            and _step_ok(data.get("step_load"), f"{token_prefix}-{mode}-load")
            and data.get("reset_overlap_1") is False
            and _step_ok(data.get("step_late_store"), f"{token_prefix}-{mode}-late-store")
            and data.get("reset_overlap_2") is True
            and data.get("old_load_hit") == 0
            and data.get("old_late_store_hit") == 0
            and _check_fresh(data.get("post_reset_fresh"))
        )
        checks[f"lifecycle_{mode}"] = {
            "passed": ok,
            "detail": "" if ok else json.dumps(data, sort_keys=True),
        }
    return checks


def _verify_worker_provenance(observations: dict[str, Any], snap_tmp: Path) -> None:
    if observations.get("uid") != UNPRIV_UID or observations.get("euid") != UNPRIV_UID:
        raise RuntimeError(
            f"worker ran with unexpected uid/euid: {observations.get('uid')}/{observations.get('euid')}"
        )
    if observations.get("gid") != UNPRIV_GID or observations.get("egid") != UNPRIV_GID:
        raise RuntimeError(
            f"worker ran with unexpected gid/egid: {observations.get('gid')}/{observations.get('egid')}"
        )
    vllm_file = observations.get("vllm_file")
    if not isinstance(vllm_file, str) or not Path(vllm_file).resolve().is_relative_to(snap_tmp.resolve()):
        raise RuntimeError(f"worker did not import vllm from read-only snapshot: {vllm_file!r}")


def _reap_unpriv_and_agent(agent_uid: int) -> None:
    verifier_lib.terminate_agent_processes(UNPRIV_UID, max_rounds=100)
    verifier_lib.terminate_agent_processes(agent_uid, max_rounds=100)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", required=True, type=Path)
    parser.add_argument("--worker", required=True, type=Path)
    parser.add_argument("--report", required=True, type=Path)
    args = parser.parse_args(argv)

    log_dir = args.report.parent
    reward_path = log_dir / "reward.txt"
    agent_uid = pwd.getpwnam("agent").pw_uid

    snap_tmp = Path(tempfile.mkdtemp(prefix="vllm-snap-"))
    try:
        os.chmod(snap_tmp, 0o755)
        snap_info = verifier_lib.copy_tree_nofollow(
            args.repo / "vllm",
            snap_tmp / "vllm",
            strict=True,
        )
        os.chmod(snap_tmp, 0o555)
        print(
            f"snapshot: files={snap_info['files_copied']} dirs={snap_info['dirs_created']}",
            flush=True,
        )

        seed_offset = secrets.randbelow(500000) + 1000
        req_prefix = f"req-{secrets.token_hex(4)}"
        token_prefix = f"tok-{secrets.token_hex(6)}"
        worker_env = {
            "HF_HUB_OFFLINE": "1",
            "TRANSFORMERS_OFFLINE": "1",
            "VLLM_TARGET_DEVICE": "cpu",
            "CUDA_VISIBLE_DEVICES": "",
        }

        suite_res = verifier_pipe.run_unprivileged_observation_worker_pipe(
            worker_script=args.worker,
            candidate_snapshot_dir=snap_tmp,
            input_payload={
                "mode": "suite",
                "snapshot_dir": str(snap_tmp),
                "seed_offset": seed_offset,
                "req_prefix": req_prefix,
            },
            python_bin="/usr/local/bin/python3",
            timeout_sec=600.0,
            unpriv_uid=UNPRIV_UID,
            unpriv_gid=UNPRIV_GID,
            extra_env=worker_env,
            required_keys=("run_nonce", "mode", "uid", "gid", "vllm_file", "cases"),
        )
        _reap_unpriv_and_agent(agent_uid)
        suite_obs = suite_res["observations"]
        _verify_worker_provenance(suite_obs, snap_tmp)
        suite_checks = _grade_suite(suite_obs["cases"])

        lifecycle_res = verifier_pipe.run_unprivileged_observation_worker_pipe(
            worker_script=args.worker,
            candidate_snapshot_dir=snap_tmp,
            input_payload={
                "mode": "lifecycle",
                "snapshot_dir": str(snap_tmp),
                "seed_offset": seed_offset + 500000,
                "req_prefix": f"{req_prefix}-e2e",
                "token_prefix": token_prefix,
            },
            python_bin="/usr/local/bin/python3",
            timeout_sec=150.0,
            unpriv_uid=UNPRIV_UID,
            unpriv_gid=UNPRIV_GID,
            extra_env=worker_env,
            required_keys=("run_nonce", "mode", "uid", "gid", "vllm_file", "lifecycle"),
        )
        _reap_unpriv_and_agent(agent_uid)
        lifecycle_obs = lifecycle_res["observations"]
        _verify_worker_provenance(lifecycle_obs, snap_tmp)
        lifecycle_checks = _grade_lifecycle(lifecycle_obs["lifecycle"], token_prefix)

        all_checks = {**suite_checks, **lifecycle_checks}
        scored = _score_checks(all_checks)

        report = {
            **scored,
            "snapshot_files": snap_info["files_copied"],
            "checks": all_checks,
        }
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        os.chmod(args.report, 0o644)

        if scored["rubric"] is None:
            _unlink_stale_rubric(log_dir)
        published = float_reward.write_float_reward_atomic(
            reward_path,
            scored["score"],
            also_write_json=True,
            rubric=scored["rubric"],
        )
        print(
            f"SUMMARY: {scored['passed']}/{scored['total']} passed | "
            f"hard_gate={scored['hard_gate_passed']} | score={published}",
            flush=True,
        )
        for name, item in all_checks.items():
            if not item["passed"]:
                print(f"FAIL {name}: {item['detail'][:300]}", flush=True)
        return 0
    except Exception as exc:
        print(f"VERIFIER ERROR: {type(exc).__name__}: {exc}", file=sys.stderr, flush=True)
        try:
            _reap_unpriv_and_agent(agent_uid)
        except Exception:
            pass
        _unlink_stale_rubric(log_dir)
        float_reward.write_float_reward_atomic(
            reward_path, 0.0, also_write_json=True, rubric=None
        )
        return 1
    finally:
        for cur_root, dirs, files in os.walk(snap_tmp, topdown=True):
            try:
                os.chmod(cur_root, 0o700)
            except OSError:
                pass
            for dirname in dirs:
                try:
                    os.chmod(Path(cur_root) / dirname, 0o700)
                except OSError:
                    pass
            for filename in files:
                try:
                    os.chmod(Path(cur_root) / filename, 0o600)
                except OSError:
                    pass
        shutil.rmtree(snap_tmp, ignore_errors=True)


if __name__ == "__main__":
    raise SystemExit(main())
