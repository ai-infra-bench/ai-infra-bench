#!/usr/bin/env python3
"""Parent-owned Verify v2 root grader for C++ / CMake benchmark tasks."""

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
HARNESS_CPP = TESTS_DIR / "harness_driver.cpp"

WARMUP_ROUNDS = 3
TIMED_ROUNDS = 9
MAX_DRIFT = 0.10
UNPRIV_UID = phase_isolator.DEFAULT_UNPRIV_UID
UNPRIV_GID = phase_isolator.DEFAULT_UNPRIV_UID

THROUGHPUT_ANCHOR = float_reward.HardwareAnchor(
    hardware_id="cpp-host-memory-bw",
    baseline_metric=5.0,    # GB/s hardened baseline
    roofline_metric=40.0,   # GB/s target memory-bandwidth roofline
    higher_is_better=True,
    metric_unit="GB/s",
)
RSS_ANCHOR = float_reward.HardwareAnchor(
    hardware_id="cpp-peak-rss",
    baseline_metric=512.0 * 1024 * 1024,  # 512 MiB baseline RSS
    roofline_metric=64.0 * 1024 * 1024,   # 64 MiB compact roofline RSS
    higher_is_better=False,
    metric_unit="bytes",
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
        raise RuntimeError("setpriv is required for unprivileged native build/execution")
    return [
        "setpriv",
        f"--reuid={UNPRIV_UID}",
        f"--regid={UNPRIV_GID}",
        "--clear-groups",
        "--no-new-privs",
    ]


def _build_unprivileged_driver(snapshot_dir: Path, build_dir: Path, jobs: int) -> Path:
    """Configure and compile candidate CMake project + observation driver unprivileged."""
    build_dir.mkdir(parents=True, exist_ok=True)
    if os.geteuid() == 0:
        os.chown(build_dir, UNPRIV_UID, UNPRIV_GID)
    os.chmod(build_dir, 0o700)

    clean_env = {
        "PATH": "/usr/local/bin:/usr/bin:/bin",
        "HOME": str(build_dir),
        "TMPDIR": str(build_dir),
    }
    env_cmd = ["env", "-i", *(f"{k}={v}" for k, v in sorted(clean_env.items()))]

    # Configure and build candidate library if CMakeLists.txt exists.
    if (snapshot_dir / "CMakeLists.txt").is_file():
        cfg = subprocess.run(
            [*_setpriv_prefix(), *env_cmd, "cmake", "-S", str(snapshot_dir), "-B", str(build_dir), "-DCMAKE_BUILD_TYPE=Release"],
            cwd=str(build_dir),
            capture_output=True,
            text=True,
            timeout=600,
            check=False,
        )
        if cfg.returncode != 0:
            raise RuntimeError(f"CMake configure failed: {cfg.stderr[-800:]}")
        bld = subprocess.run(
            [*_setpriv_prefix(), *env_cmd, "cmake", "--build", str(build_dir), "-j", str(jobs)],
            cwd=str(build_dir),
            capture_output=True,
            text=True,
            timeout=900,
            check=False,
        )
        if bld.returncode != 0:
            raise RuntimeError(f"CMake build failed: {bld.stderr[-800:]}")

    # Compile standalone observation driver binary.
    driver_bin = build_dir / "harness_driver"
    driver_src = build_dir / "harness_driver.cpp"
    shutil.copyfile(HARNESS_CPP, driver_src)
    os.chmod(driver_src, 0o444)

    cxx = shutil.which("g++") or shutil.which("clang++") or "c++"
    comp = subprocess.run(
        [*_setpriv_prefix(), *env_cmd, cxx, "-O3", "-std=c++17", str(driver_src), "-o", str(driver_bin)],
        cwd=str(build_dir),
        capture_output=True,
        text=True,
        timeout=180,
        check=False,
    )
    if comp.returncode != 0:
        raise RuntimeError(f"driver compile failed: {comp.stderr[-800:]}")
    return driver_bin


def _run_native_driver_rounds(driver_bin: Path, scratch_dir: Path) -> tuple[list[dict[str, Any]], profiler.TimingStats]:
    """Execute compiled C++ observation binary unprivileged over O_CLOEXEC framed pipes."""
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
                    "elements": 262144,
                    "seed": secrets.randbelow(1_000_000) + 1,
                },
                timeout_sec=60.0,
            )
            reply = ipc_harness.recv_framed_message(obs_r, timeout_sec=60.0)
            if reply.get("run_nonce") != run_nonce or reply.get("round_nonce") != round_nonce:
                raise ipc_harness.IpcHarnessError("native driver nonce mismatch")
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
            raise RuntimeError(f"native driver exited with code {proc.returncode}")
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

    with tempfile.TemporaryDirectory(prefix="verify-v2-cpp-") as work_tmp:
        work_root = Path(work_tmp)
        os.chmod(work_root, 0o755)
        snapshot_dir = work_root / "candidate"
        build_dir = work_root / "build"

        snap_info = verifier_lib.copy_tree_nofollow(WORKSPACE_DIR, snapshot_dir, strict=True)
        hard_gates["snapshot_clean"] = not snap_info["rejected_entries"]

        try:
            driver_bin = _build_unprivileged_driver(snapshot_dir, build_dir, _cgroup_build_jobs())
            hard_gates["build_succeeded"] = driver_bin.is_file()
        except Exception:
            float_reward.publish_gated_reward(REWARD_TXT, hard_gates=hard_gates, score=0.0)
            return 0

        try:
            (observations, timing_stats), _drift = profiler.measure_with_drift_gate(
                lambda: _run_native_driver_rounds(driver_bin, build_dir),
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

    bytes_per_round = float(262144 * 8)
    achieved_gbps = (bytes_per_round / timing_stats.median_sec) / 1e9
    peak_rss_bytes = float(max(int(obs.get("peak_rss_bytes", 1)) for obs in observations))

    bw_score = float_reward.compute_hardware_anchored_efficiency(
        achieved_gbps,
        THROUGHPUT_ANCHOR,
        curve="linear",
    )["score"]
    rss_score = float_reward.compute_hardware_anchored_efficiency(
        max(1.0, peak_rss_bytes),
        RSS_ANCHOR,
        curve="linear",
    )["score"]

    final_score = float_reward.coupled_geometric_score(
        {"bandwidth_roofline": bw_score, "rss_efficiency": rss_score},
        weights={"bandwidth_roofline": 0.75, "rss_efficiency": 0.25},
    )
    rubric = {"coupled_native_efficiency": round(final_score, 6)}
    float_reward.write_rubric_reward_atomic(
        REWARD_TXT,
        rubric,
        reward=round(final_score, 6),
        hard_gates=hard_gates,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
