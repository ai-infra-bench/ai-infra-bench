"""Root-side interactive comparison and Mode B milestone grading.

Never import the submitted package here.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import pwd
import secrets
import shutil
import sys
import tempfile
import time
import traceback
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))
import float_reward
from interactive_session import InteractiveWorkerSession
from verifier_lib import (
    copy_tree_nofollow,
    sanitize_verifier_log_dir,
    terminate_agent_processes,
)
from verifier_pipe import _chmod_dirs_nofollow

HARD_GATE_CHECKS: tuple[str, ...] = ("default", "zero", "configuration")
MILESTONE_SPEC: tuple[tuple[str, float, tuple[str, ...]], ...] = (
    ("pool_admission_and_tx", 0.20, ("admission", "transactions")),
    ("prefix_lookup_and_locks", 0.15, ("prefix",)),
    ("retry_extra_ranges_locks", 0.15, ("retry",)),
    ("tail_eviction_and_pressure", 0.30, ("eviction", "cross_pool_pressure")),
    ("l2_offload_and_skip_l1", 0.20, ("offload", "skip")),
)
ALL_PROBES: tuple[str, ...] = (
    *HARD_GATE_CHECKS,
    *(probe for _, _, probes in MILESTONE_SPEC for probe in probes),
)
UNPRIV_UID = 65534
# Ignore the single upstream documentation symlink (v1/distributed/bitmap_ops/README.md)
# and build/VCS caches while enforcing strict=True on every Python/native artifact.
_SNAPSHOT_IGNORE_NAMES: tuple[str, ...] = (
    ".git",
    "__pycache__",
    ".pytest_cache",
    "README.md",
)


def reference(chunk: int, values: list[int]) -> dict[str, Any]:
    unit = 65536
    x, y, z = [v * unit for v in values[:3]]
    empty = [0, 12 * unit]
    mixed = [[False, True, False, True], [True, False, True, False]]
    full = [True] + [False] * 19
    first = [False, True, False] + [True] * 17
    second = [False, False] + [True] * 18

    def offload(keep: bool) -> list[Any]:
        return [
            True,
            [True, True],
            [False, True],
            [[keep, False], [False, True]],
            chunk + 7,
            [x, y],
            [True, False],
            1,
        ]

    return {
        "default": [False, 1, chunk],
        "zero": [False, 1, chunk],
        "configuration": {
            "tags": ["a", "b", "_unfull_chunks"],
            "sizes": [8 * unit, 8 * unit, 12 * unit],
            "params": [False, 8192, 23, 45],
            "lazy": False,
            "invalid": [True] * 7,
        },
        "admission": {
            "initial": empty,
            "tails": [4, [False, True], [5 * unit, 12 * unit], [0, 4]],
            "main": [8, [True, False], [9 * unit, 12 * unit], [0, 8]],
            "released": empty,
            "mixed": [[True] * 4, [False] * 4, mixed, [4, 0], empty],
        },
        "transactions": {
            "grants": [[True, True, False, False], [False, False, True, True]],
            "staged": [[False] * 4] * 2,
            "pending": [[0, 2], [2 * unit, 12 * unit]],
            "gap": 0,
            "retry": [True, True, False, False],
            "read": [2 * chunk + 8, [values[4] * unit, z, values[3] * unit]],
            "tail_full": [[False, True], [0, 4], [1, 0]],
            "main_full": [[True, False], [11 * unit, 12 * unit]],
            "still_live": [
                chunk + 4,
                [values[4] * unit, values[5] * unit],
                [values[4] * unit, z, values[3] * unit],
            ],
            "independent": [2, 2],
            "drained": [[3, 0], empty],
            "reverse": [
                [[True, False, False, False], [False, True, False, False]],
                [2, 0],
                empty,
            ],
        },
        "prefix": {
            "hits": [chunk, 2 * chunk + 8, 2 * chunk + 8],
            "bytes": [x, x, z],
            "locked": [1, 3],
            "shared": [0, 3],
            "suffix": [1, 2],
            "prefix": [2, 0],
            "empty": [0, 28 * unit],
            "reader": [x],
            "short": [7, 7, 0],
        },
        "retry": {
            "hits": [2 * chunk + 8, 2 * chunk + 8, 4],
            "peer": [x, y],
            "held": [0, 3],
            "released": [2, 0],
            "current": [z],
            "last": [1, 0],
            "usage": [0, 28 * unit],
        },
        "cross_pool_pressure": {
            "cold": [[False] * 3, [False, False, True]],
            "hits": [2 * chunk + 8] * 2,
            "first": [x, y, z],
            "peer_only": [[unit, 16 * unit], [z]],
            "shared": [2 * chunk + 8, 2 * chunk + 8, [0, 3]],
            "pressure": [[x, y, z], [[False, False], [False, True]]],
            "released": [7 * unit, 16 * unit],
            "evicted": [2 * chunk, [x, y]],
            "cleanup": [7, 0],
            "rewrite": [True],
            "reused": [2 * chunk + 8, [x, y, values[3] * unit]],
            "final": [[1, 0], [0, 16 * unit], 2],
        },
        "eviction": [0.95, 0.05, 1, [full, first], [x], [full, second], 0],
        "offload": offload(True),
        "skip": offload(False),
    }


def snapshot_lmcache_package(repo_root: Path, dst_root: Path) -> dict[str, Any]:
    """Snapshot <repo_root>/lmcache with strict O_NOFOLLOW verification."""
    pkg = Path(repo_root) / "lmcache"
    if not pkg.is_dir() or pkg.is_symlink():
        raise ValueError(f"missing or unsafe lmcache package directory: {pkg}")
    dst_root.mkdir(mode=0o755, parents=True, exist_ok=False)
    stats = copy_tree_nofollow(
        pkg,
        dst_root / "lmcache",
        ignore_names=_SNAPSHOT_IGNORE_NAMES,
        strict=True,
    )
    os.chmod(dst_root, 0o555)
    return stats


def score_observations(observed: dict[str, Any], expected: dict[str, Any]) -> dict[str, Any]:
    """Compare worker observations against reference and compute Mode B rubric."""
    checks: dict[str, dict[str, bool]] = {}
    for name in ALL_PROBES:
        want = expected[name]
        got = observed[name]
        passed = json.dumps(got, sort_keys=True) == json.dumps(want, sort_keys=True)
        checks[name] = {"passed": passed}
        if not passed:
            print(name, "expected", want, "observed", got)
        else:
            print(name, "passed")

    passed_count = sum(1 for c in checks.values() if c["passed"])
    total_count = len(checks)
    all_passed = passed_count == total_count
    hard_gate_passed = all(checks[name]["passed"] for name in HARD_GATE_CHECKS)

    if not hard_gate_passed:
        rubric: dict[str, float] | None = None
        score = 0.0
    else:
        rubric = {
            milestone_name: (
                weight
                if all(checks[probe]["passed"] for probe in probes)
                else 0.0
            )
            for milestone_name, weight, probes in MILESTONE_SPEC
        }
        score = round(sum(rubric.values()), 6)

    score = float_reward.validate_float_reward(score)
    return {
        "passed": passed_count,
        "total": total_count,
        "all_passed": all_passed,
        "hard_gate_passed": hard_gate_passed,
        "score": score,
        "rubric": rubric,
        "checks": checks,
    }


def run_interactive_probes(
    worker_path: Path,
    snapshot_dir: Path,
    *,
    work_dir: Path,
    total_timeout_sec: float = 300.0,
    use_setpriv: bool | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Drive all probes step-by-step over O_CLOEXEC pipes with fresh per-probe inputs."""
    sys_rng = secrets.SystemRandom()
    hard_order = list(HARD_GATE_CHECKS)
    milestone_order = [p for p in ALL_PROBES if p not in HARD_GATE_CHECKS]
    sys_rng.shuffle(hard_order)
    sys_rng.shuffle(milestone_order)
    probe_order = [*hard_order, *milestone_order]

    observed: dict[str, Any] = {}
    expected: dict[str, Any] = {}
    deadline = time.monotonic() + total_timeout_sec

    with InteractiveWorkerSession(
        worker_path,
        snapshot_dir,
        work_dir=work_dir,
        default_timeout_sec=120.0,
        extra_env={"OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1"},
        use_setpriv=use_setpriv,
    ) as session:
        ready = session.recv_json(timeout_sec=min(60.0, max(1.0, deadline - time.monotonic())))
        if ready.get("event") != "ready":
            raise RuntimeError(f"worker failed to initialize cleanly: {ready!r}")

        for probe_name in probe_order:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError(
                    f"interactive probe suite exceeded total timeout ({total_timeout_sec}s)"
                )
            step_nonce = secrets.token_hex(16)
            seed = secrets.randbits(64)
            chunk = secrets.choice([32, 64])
            values = sys_rng.sample(range(1, 255), 8)
            expected[probe_name] = reference(chunk, values)[probe_name]

            session.send_json(
                {
                    "op": "run_probe",
                    "probe": probe_name,
                    "step_nonce": step_nonce,
                    "seed": seed,
                    "chunk": chunk,
                    "values": values,
                }
            )
            reply = session.recv_json(timeout_sec=min(120.0, remaining))
            if (
                reply.get("event") != "probe_result"
                or reply.get("probe") != probe_name
                or reply.get("step_nonce") != step_nonce
                or "result" not in reply
            ):
                raise RuntimeError(
                    f"invalid worker reply for probe {probe_name!r}: {reply!r}"
                )
            observed[probe_name] = reply["result"]

        shutdown_nonce = secrets.token_hex(16)
        session.send_json({"op": "shutdown", "step_nonce": shutdown_nonce})
        bye = session.recv_json(timeout_sec=min(15.0, max(1.0, deadline - time.monotonic())))
        if bye.get("event") != "bye" or bye.get("step_nonce") != shutdown_nonce:
            raise RuntimeError(f"unexpected worker shutdown reply: {bye!r}")
        rc = session.wait_exit(timeout_sec=10.0)
        if rc != 0:
            raise RuntimeError(f"interactive worker exited with status {rc}")

    return observed, expected


def main() -> None:
    logs = Path("/logs/verifier")
    sanitize_verifier_log_dir(logs)
    reward = logs / "reward.txt"
    float_reward.write_float_reward_atomic(
        reward, 0.0, also_write_json=True, rubric=None
    )
    agent_uid = pwd.getpwnam("agent").pw_uid
    terminate_agent_processes(agent_uid)

    with tempfile.TemporaryDirectory(dir="/var/tmp") as tmp:
        stage = Path(tmp)
        stage.chmod(0o755)
        try:
            snapshot = stage / "source"
            snapshot_lmcache_package(Path("/workspace/LMCache"), snapshot)
            worker = stage / "observe.py"
            shutil.copyfile("/tests/observe.py", worker)
            worker.chmod(0o444)
            os.chmod("/tests", 0o700)
            if Path("/solution").is_dir() and not Path("/solution").is_symlink():
                os.chmod("/solution", 0o700)
            try:
                observed, expected = run_interactive_probes(
                    worker,
                    snapshot,
                    work_dir=stage / "run",
                    total_timeout_sec=300.0,
                )
            finally:
                terminate_agent_processes(agent_uid)
                if os.geteuid() == 0:
                    terminate_agent_processes(UNPRIV_UID)
            report = score_observations(observed, expected)
        finally:
            _chmod_dirs_nofollow(stage, 0o700)

    report_path = logs / "report.json"
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    os.chmod(report_path, 0o644)
    published = float_reward.write_float_reward_atomic(
        reward,
        report["score"],
        also_write_json=True,
        rubric=report["rubric"],
    )
    print(
        f"SUMMARY: {report['passed']}/{report['total']} passed | "
        f"hard_gate={report['hard_gate_passed']} | score={published}"
    )


if __name__ == "__main__":
    try:
        main()
    except Exception:
        print("Verification incomplete:")
        traceback.print_exc()
        float_reward.write_float_reward_atomic(
            Path("/logs/verifier/reward.txt"),
            0.0,
            also_write_json=True,
            rubric=None,
        )
