"""Trusted root parent verifier. Never imports candidate code here."""

from __future__ import annotations

import json
import os
from pathlib import Path
import pwd
import secrets
import shutil
import sys
import tempfile
import traceback
from typing import Any

sys.path.insert(0, "/tests")
from verifier_lib import (
    copy_tree_nofollow,
    sanitize_verifier_log_dir,
    terminate_agent_processes,
    write_reward_atomic,
)
from verifier_pipe import run_unprivileged_observation_worker_pipe

# Exact unmodified upstream symlinks in LMCache@7296a2692f911b12722648ee504164ffcac5e8ec.
ALLOWED_UPSTREAM_SYMLINKS: dict[str, str] = {
    ".agents/skills": "../.claude/skills",
    "CLAUDE.md": "AGENTS.md",
    "docs/design/tools/transfer_channel_benchmark/README.md": (
        "../../../../lmcache/tools/transfer_channel_benchmark/README.md"
    ),
    "docs/design/usage_telemetry/README.md": (
        "../../../lmcache/usage_telemetry/README.md"
    ),
    "lmcache/v1/distributed/bitmap_ops/README.md": (
        "../../../../docs/design/v1/distributed/bitmap_ops/README.md"
    ),
}

FORBIDDEN_INJECTION_NAMES = {"sitecustomize.py", "usercustomize.py"}


def _verify_snapshot_safety(workspace: Path, snapshot: Path, rejected: list[dict[str, str]]) -> list[str]:
    errors: list[str] = []
    for entry in rejected:
        rel = entry.get("path", "")
        reason = entry.get("reason", "")
        if reason != "symlink":
            errors.append(f"rejected non-symlink entry {rel!r}: {reason}")
            continue
        expected_target = ALLOWED_UPSTREAM_SYMLINKS.get(rel)
        if expected_target is None:
            errors.append(f"unexpected symlink {rel!r}")
            continue
        try:
            actual_target = os.readlink(workspace / rel)
        except OSError as exc:
            errors.append(f"failed to readlink {rel!r}: {exc}")
            continue
        if actual_target != expected_target:
            errors.append(
                f"upstream symlink {rel!r} retargeted: {actual_target!r} != {expected_target!r}"
            )

    for root, _dirs, files in os.walk(snapshot):
        for name in files:
            if name in FORBIDDEN_INJECTION_NAMES or name.endswith(".pth"):
                rel = (Path(root) / name).relative_to(snapshot).as_posix()
                errors.append(f"forbidden startup-injection file in snapshot: {rel}")
    return errors


def _build_expected(count: int) -> dict[str, Any]:
    modern_op = {
        "single_batch": True,
        "batch_len_ok": True,
        "mid_finished": False,
        "freed_mid": [],
        "done_finished": True,
        "succeeded_mask": [True] * count,
        "undrained_norm": [False] * count,
        "freed_once": True,
        "repoll_errors": [],
        "second_key_err": True,
    }
    legacy_op = {
        "split_ok": True,
        "per_buf_ok": True,
        "mid1_finished": False,
        "mid2_finished": False,
        "done_finished": True,
        "succeeded_mask": [True, False] + [True] * (count - 2),
        "undrained_norm": [False] * count,
        "batch0_poll_counts": [1, 1, 1],
        "repoll_errors": [],
        "second_key_err": True,
        "unknown_key_err": True,
    }
    partial_ok = {
        "submit_raised": False,
        "submitted_count": 2,
        "freed_before_poll": [],
        "m0_finished": False,
        "m1_finished": False,
        "done_finished": True,
        "succeeded_mask": [True, True, False, False],
        "undrained_norm": [False, False, False, False],
        "freed_match": True,
        "repoll_errors": [],
        "second_key_err": True,
    }
    first_fail_ok = {
        "raised_runtime": True,
        "submit_count": 0,
        "no_task_registered": True,
    }
    return {
        "api_contract": {
            "has_undrained_mask": True,
            "default_empty": True,
            "independent": True,
            "roundtrip_ok": True,
        },
        "modern": {
            "READ": modern_op,
            "WRITE": modern_op,
            "drained_minus_one": {
                "finished": True,
                "succeeded_mask": [False] * count,
                "undrained_norm": [False] * count,
                "repoll_errors": [],
                "second_key_err": True,
            },
            "timeout_minus_two": {
                "finished": True,
                "succeeded_mask": [False] * count,
                "undrained_norm": [True] * count,
                "repoll_errors": [],
            },
            "one_failed_one_inflight": {
                "finished": True,
                "succeeded_mask": [False, False],
                "undrained_norm": [True, True],
                "freed_once": True,
                "repoll_errors": [],
                "second_key_err": True,
            },
            "unexpected_status": {
                "raised_runtime": True,
                "dropped_after": True,
            },
        },
        "legacy": {
            "READ": legacy_op,
            "WRITE": legacy_op,
            "undrained_isolation": {
                "split_ok": True,
                "mid_finished": False,
                "done_finished": True,
                "succeeded_mask": [False, False],
                "undrained_norm": [False, True],
                "repoll_errors": [],
                "second_key_err": True,
            },
            "single_buffer": {
                "submit_count": 1,
                "mid_finished": False,
                "done_finished": True,
                "succeeded_mask": [True],
                "repoll_errors": [],
            },
        },
        "partial_submit": {
            "later_fail": {
                f"{mode}_{op}": partial_ok
                for mode in ("zero", "invalid", "negative", "raises")
                for op in ("READ", "WRITE")
            },
            "first_fail": {
                mode: first_fail_ok
                for mode in ("zero", "invalid", "negative", "raises")
            },
        },
        "poll_exception_retirement": {
            "split_ok": True,
            "first_raised": True,
            "polls_b0_before": 1,
            "polls_b0_after": 1,
            "done_finished": True,
            "succeeded_mask": [True, True],
            "undrained_norm": [False, False],
            "repoll_errors": [],
        },
        "empty_validation_close": {
            "empty_submits": 0,
            "empty_finished": True,
            "empty_succeeded": [],
            "empty_second_err": True,
            "bad_region": True,
            "bad_len": True,
            "bad_size": True,
            "close_with_free_ok": True,
            "close_no_free_ok": True,
            "close_free_raises_ok": True,
        },
        "quarantine": {
            "case_a_p2p": {
                "bitmap_popcount": 0,
                "all_pinned": True,
                "repoll_errors": [],
                "adapter_q_count": 2,
                "adapter_q_bytes": 512,
            },
            "case_a_l1": {
                "del_ok": True,
                "staging_bytes": 0,
                "quarantined_bytes": 512,
                "usage": [512, 1024],
                "after_free_usage": [512, 1024],
                "status_q_count": 2,
                "status_q_bytes": 512,
                "memcheck": True,
                "disjoint_ok": True,
                "oom_ok": True,
            },
            "case_b_drained": {
                "bitmap_popcount": 0,
                "any_pinned": False,
                "usage": [512, 1024],
                "quarantined_bytes": 512,
            },
            "case_c_no_attr_mock": {
                "bitmap_popcount": 2,
                "any_pinned": False,
                "adapter_q_count": 0,
                "usage": [512, 1024],
            },
            "case_d_legacy_mixed": {
                "mid_is_none": True,
                "bitmap_popcount": 0,
                "pinned_mask": [False, True],
                "adapter_q_count": 1,
                "adapter_q_bytes": 256,
                "usage": [768, 1024],
                "quarantined_bytes": 768,
            },
            "case_e_timeout": {
                "bitmap_popcount": 0,
                "pinned": True,
                "adapter_q_count": 1,
                "adapter_q_bytes": 256,
                "usage": [1024, 1024],
                "quarantined_bytes": 1024,
                "status_q_count": 4,
                "status_q_bytes": 1024,
            },
            "after_close_quarantined_bytes": 0,
            "case_f_not_impl_pin": {
                "del_ok": True,
                "usage": [0, 512],
                "quarantined_bytes": 0,
            },
        },
        "concurrent_polling": {
            "split_ok": True,
            "all_joined": True,
            "unexpected_errors": [],
            "repoll_errors": [],
            "terminal_count": 6,
            "terminal_match": True,
        },
    }


def main() -> None:
    logs = Path("/logs/verifier")
    sanitize_verifier_log_dir(logs)
    reward = logs / "reward.txt"
    write_reward_atomic(reward, 0)

    agent_uid = pwd.getpwnam("agent").pw_uid
    terminate_agent_processes(agent_uid)

    rng = secrets.SystemRandom()
    count = rng.choice([3, 4])
    local_base = rng.randrange(0x1000_0000, 0x1F00_0000, 4096)
    remote_base = rng.randrange(0x2000_0000, 0x2F00_0000, 4096)
    start_bid = rng.randint(100, 900)
    unexpected_code = rng.choice([42, 77, 99])
    mask_sample = [rng.choice([True, False]) for _ in range(3)]
    expected = _build_expected(count)

    workspace = Path("/workspace/LMCache")
    with tempfile.TemporaryDirectory(dir="/var/tmp") as tmp:
        stage = Path(tmp)
        stage.chmod(0o755)
        snapshot = stage / "source"
        copy_info = copy_tree_nofollow(workspace, snapshot)
        safety_errors = _verify_snapshot_safety(
            workspace, snapshot, copy_info["rejected_entries"]
        )
        if safety_errors:
            for err in safety_errors:
                print(f"SAFETY FAIL: {err}")
            return

        worker = stage / "worker.py"
        shutil.copyfile("/tests/worker.py", worker)
        worker.chmod(0o444)
        os.chmod("/tests", 0o700)
        if Path("/solution").is_dir() and not Path("/solution").is_symlink():
            os.chmod("/solution", 0o700)

        try:
            result = run_unprivileged_observation_worker_pipe(
                worker,
                snapshot,
                {
                    "local_base": local_base,
                    "remote_base": remote_base,
                    "count": count,
                    "start_bid": start_bid,
                    "unexpected_code": unexpected_code,
                    "mask_sample": mask_sample,
                },
                work_dir=stage / "run",
                timeout_sec=180,
                extra_env={"OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1"},
                required_keys=("run_nonce", *expected),
                require_nonce=True,
            )
        finally:
            terminate_agent_processes(agent_uid)

        observed = result["observations"]
        failures: list[str] = []
        for name, want in expected.items():
            got = observed.get(name)
            if json.dumps(got, sort_keys=True) != json.dumps(want, sort_keys=True):
                print(f"FAIL {name}:")
                print(f"  expected={json.dumps(want, sort_keys=True)}")
                print(f"  observed={json.dumps(got, sort_keys=True)}")
                failures.append(name)
            else:
                print(f"PASS {name}")
        if failures:
            print(f"Failed checks: {', '.join(failures)}")
            return

    write_reward_atomic(reward, 1)


if __name__ == "__main__":
    try:
        main()
    except Exception:
        print("Verification incomplete:")
        traceback.print_exc()
