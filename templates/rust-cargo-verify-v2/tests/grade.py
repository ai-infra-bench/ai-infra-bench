#!/usr/bin/env python3
"""Parent-owned Verify v2 root grader for Rust / Cargo benchmark tasks."""

from __future__ import annotations

import os
from pathlib import Path
import secrets
import shutil
import subprocess
import sys
import tempfile
from typing import Any

TESTS_DIR = Path(__file__).resolve().parent
REPO_ROOT = TESTS_DIR.parents[2] if len(TESTS_DIR.parents) >= 3 else TESTS_DIR
for extra in (
    TESTS_DIR,
    REPO_ROOT / "templates" / "verify-v2",
    REPO_ROOT / "templates" / "python-harbor-nonroot",
):
    if extra.is_dir() and str(extra) not in sys.path:
        sys.path.insert(0, str(extra))

import float_reward  # noqa: E402
import ipc_harness  # noqa: E402
import phase_isolator  # noqa: E402
import profiler  # noqa: E402
import verifier_lib  # noqa: E402

WORKSPACE_DIR = Path(os.environ.get("TASK_WORKDIR", "/workspace/repo"))
LOG_DIR = Path(os.environ.get("VERIFIER_LOG_DIR", "/logs/verifier"))
REWARD_TXT = LOG_DIR / "reward.txt"
AGENT_USER = os.environ.get("TASK_AGENT_USER", "agent")
HARNESS_RS = TESTS_DIR / "harness_driver.rs"

WARMUP_ROUNDS = 3
TIMED_ROUNDS = 9
MAX_DRIFT = 0.10
UNPRIV_UID = phase_isolator.DEFAULT_UNPRIV_UID
UNPRIV_GID = phase_isolator.DEFAULT_UNPRIV_UID

OPS_PER_SEC_ANCHOR = float_reward.HardwareAnchor(
    hardware_id="rust-throughput-roofline",
    baseline_metric=500_000.0,    # ops/s hardened baseline
    roofline_metric=5_000_000.0,  # ops/s analytical roofline
    higher_is_better=True,
    metric_unit="ops/s",
)
P90_ANCHOR = float_reward.HardwareAnchor(
    hardware_id="rust-tail-latency-roofline",
    baseline_metric=0.040,  # 40 ms p90 baseline
    roofline_metric=0.004,  # 4 ms p90 roofline
    higher_is_better=False,
    metric_unit="seconds",
)


def _cgroup_build_jobs() -> int:
    env_jobs = os.environ.get("VERIFY_BUILD_JOBS", "").strip()
    if env_jobs.isdigit() and int(env_jobs) > 0:
        return int(env_jobs)
    cpu_max = Path("/sys/fs/cgroup/cpu.max")
    if cpu_max.is_file():
        parts = cpu_max.read_text(encoding="utf-8", errors="ignore").split()
        if len(parts) == 2 and parts[0].isdigit() and parts[1].isdigit() and int(parts[1]) > 0:
            return max(1, (int(parts[0]) + int(parts[1]) - 1) // int(parts[1]))
    return max(1, os.cpu_count() or 1)


def _setpriv_prefix() -> list[str]:
    if os.geteuid() != 0:
        return []
    if shutil.which("setpriv") is None:
        raise RuntimeError("setpriv is required for unprivileged Cargo build/execution")
    return [
        "setpriv",
        f"--reuid={UNPRIV_UID}",
        f"--regid={UNPRIV_GID}",
        "--clear-groups",
        "--no-new-privs",
    ]


def _build_unprivileged_rust_driver(snapshot_dir: Path, build_dir: Path, jobs: int) -> Path:
    """Build candidate Cargo crate (offline/locked) and observation driver unprivileged."""
    build_dir.mkdir(parents=True, exist_ok=True)
    target_dir = build_dir / "target"
    target_dir.mkdir(exist_ok=True)
    if os.geteuid() == 0:
        os.chown(build_dir, UNPRIV_UID, UNPRIV_GID)
        os.chown(target_dir, UNPRIV_UID, UNPRIV_GID)
    os.chmod(build_dir, 0o700)
    os.chmod(target_dir, 0o700)

    cargo_home = os.environ.get("CARGO_HOME", "/usr/local/cargo")
    rustup_home = os.environ.get("RUSTUP_HOME", "/usr/local/rustup")
    clean_env = {
        "PATH": f"{cargo_home}/bin:/usr/local/bin:/usr/bin:/bin",
        "HOME": str(build_dir),
        "TMPDIR": str(build_dir),
        "CARGO_HOME": cargo_home,
        "RUSTUP_HOME": rustup_home,
        "CARGO_TARGET_DIR": str(target_dir),
        "CARGO_BUILD_JOBS": str(jobs),
    }
    env_cmd = ["env", "-i", *(f"{k}={v}" for k, v in sorted(clean_env.items()))]

    if (snapshot_dir / "Cargo.toml").is_file():
        bld = subprocess.run(
            [
                *_setpriv_prefix(),
                *env_cmd,
                "cargo",
                "build",
                "--release",
                "--offline",
                "--locked",
                "--manifest-path",
                str(snapshot_dir / "Cargo.toml"),
                "-j",
                str(jobs),
            ],
            cwd=str(build_dir),
            capture_output=True,
            text=True,
            timeout=900,
            check=False,
        )
        if bld.returncode != 0:
            raise RuntimeError(f"cargo build failed: {bld.stderr[-800:]}")

    driver_src = build_dir / "harness_driver.rs"
    driver_bin = build_dir / "harness_driver"
    shutil.copyfile(HARNESS_RS, driver_src)
    os.chmod(driver_src, 0o444)

    comp = subprocess.run(
        [*_setpriv_prefix(), *env_cmd, "rustc", "-O", "--edition=2021", str(driver_src), "-o", str(driver_bin)],
        cwd=str(build_dir),
        capture_output=True,
        text=True,
        timeout=180,
        check=False,
    )
    if comp.returncode != 0:
        raise RuntimeError(f"rustc driver compile failed: {comp.stderr[-800:]}")
    return driver_bin


def _run_rust_driver_rounds(driver_bin: Path, scratch_dir: Path) -> tuple[list[dict[str, Any]], profiler.TimingStats]:
    """Run compiled Rust observation binary unprivileged over O_CLOEXEC framed pipes."""
    cmd_r, cmd_w = ipc_harness.create_cloexec_pipe()
    obs_r, obs_w = ipc_harness.create_cloexec_pipe()
    run_nonce = secrets.token_hex(16)
    clean_env = [
        "env",
        "-i",
        "PATH=/usr/local/bin:/usr/bin:/bin",
        f"HOME={scratch_dir}",
        f"TMPDIR={scratch_dir}",
    ]
    proc = subprocess.Popen(
        [*_setpriv_prefix(), *clean_env, str(driver_bin), str(cmd_r), str(obs_w)],
        cwd=str(scratch_dir),
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        close_fds=True,
        pass_fds=(cmd_r, obs_w),
        start_new_session=True,
    )
    os.close(cmd_r)
    os.close(obs_w)
    os.set_blocking(cmd_w, False)
    os.set_blocking(obs_r, False)
    try:
        def _exec_round(idx: int) -> dict[str, Any]:
            round_nonce = secrets.token_hex(16)
            ipc_harness.send_framed_message(
                cmd_w,
                {
                    "op": "round",
                    "round_index": idx,
                    "run_nonce": run_nonce,
                    "round_nonce": round_nonce,
                    "ops": 65536,
                    "seed": secrets.randbelow(1_000_000) + 1,
                },
                timeout_sec=60.0,
            )
            reply = ipc_harness.recv_framed_message(obs_r, timeout_sec=60.0)
            if reply.get("run_nonce") != run_nonce or reply.get("round_nonce") != round_nonce:
                raise ipc_harness.IpcHarnessError("rust driver nonce mismatch")
            return reply

        observations, stats = profiler.run_timed_rounds(
            _exec_round,
            rounds=TIMED_ROUNDS,
            warmup_rounds=WARMUP_ROUNDS,
        )
        ipc_harness.send_framed_message(cmd_w, {"op": "shutdown", "run_nonce": run_nonce}, timeout_sec=5.0)
        os.close(cmd_w)
        cmd_w = -1
        os.close(obs_r)
        obs_r = -1
        proc.communicate(timeout=10.0)
        if proc.returncode != 0:
            raise RuntimeError(f"rust driver exited with code {proc.returncode}")
        return observations, stats
    finally:
        for fd in (cmd_w, obs_r):
            if fd >= 0:
                try:
                    os.close(fd)
                except OSError:
                    pass
        if proc.poll() is None:
            ipc_harness._kill_process_group(proc)


def main() -> int:
    verifier_lib.sanitize_verifier_log_dir(LOG_DIR)

    try:
        agent_uid = phase_isolator.resolve_agent_uid(AGENT_USER)
    except (phase_isolator.PhaseIsolationError, ValueError):
        agent_uid = UNPRIV_UID

    phase_isolator.isolate_phase(agent_uid, check_gpu=False)

    hard_gates: dict[str, bool] = {
        "snapshot_clean": False,
        "build_succeeded": False,
        "output_correctness": False,
        "drift_stable": False,
    }

    with tempfile.TemporaryDirectory(prefix="verify-v2-rust-") as work_tmp:
        work_root = Path(work_tmp)
        os.chmod(work_root, 0o755)
        snapshot_dir = work_root / "candidate"
        build_dir = work_root / "build"

        snap_info = verifier_lib.copy_tree_nofollow(WORKSPACE_DIR, snapshot_dir, strict=True)
        hard_gates["snapshot_clean"] = not snap_info["rejected_entries"]

        try:
            driver_bin = _build_unprivileged_rust_driver(snapshot_dir, build_dir, _cgroup_build_jobs())
            hard_gates["build_succeeded"] = driver_bin.is_file()
        except Exception:
            float_reward.publish_gated_reward(REWARD_TXT, hard_gates=hard_gates, score=0.0)
            return 0

        try:
            (observations, timing_stats), _drift = profiler.measure_with_drift_gate(
                lambda: _run_rust_driver_rounds(driver_bin, build_dir),
                max_drift=MAX_DRIFT,
                max_retries=2,
            )
            hard_gates["drift_stable"] = True
        except Exception:
            float_reward.publish_gated_reward(REWARD_TXT, hard_gates=hard_gates, score=0.0)
            return 0

    phase_isolator.isolate_phase(UNPRIV_UID, check_gpu=False)

    hard_gates["output_correctness"] = bool(observations) and all(
        obs.get("status") == "ok" and isinstance(obs.get("checksum"), int)
        for obs in observations
    )
    if not all(hard_gates.values()):
        float_reward.publish_gated_reward(REWARD_TXT, hard_gates=hard_gates, score=0.0)
        return 0

    achieved_ops_per_sec = 65536.0 / timing_stats.median_sec
    throughput_score = float_reward.compute_hardware_anchored_efficiency(
        achieved_ops_per_sec,
        OPS_PER_SEC_ANCHOR,
        curve="log",
        gamma=1.0,
    )["score"]
    tail_score = float_reward.compute_hardware_anchored_efficiency(
        timing_stats.p90_sec,
        P90_ANCHOR,
        curve="linear",
    )["score"]

    final_score = float_reward.coupled_min_floor_score(
        {"throughput_roofline": throughput_score, "tail_latency": tail_score},
        weights={"throughput_roofline": 0.70, "tail_latency": 0.30},
    )
    rubric = {"coupled_rust_efficiency": round(final_score, 6)}
    float_reward.write_rubric_reward_atomic(
        REWARD_TXT,
        rubric,
        reward=round(final_score, 6),
        hard_gates=hard_gates,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
