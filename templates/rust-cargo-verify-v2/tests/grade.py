#!/usr/bin/env python3
"""Parent-owned Verify v2 root grader for Rust / Cargo benchmark tasks.

Security & measurement contract:
- Untrusted `cargo build --release --offline --locked` runs as UID 65534 inside
  `build_dir` (`0700`).
- `phase_isolator.isolate_phase(UNPRIV_UID)` sweeps all UID 65534 processes
  immediately AFTER the untrusted build and BEFORE compiling/running the driver.
- `harness_driver` is compiled and stored in a ROOT-OWNED `0755` directory
  (`0444` source, `0555` binary); root never writes into `65534`-owned dirs.
- All output verification (parent-computed exact `u64` FNV-1a checksum) and
  timing (`median_sec`, `p90_sec`) run strictly in the trusted root parent.
"""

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
OPS_PER_ROUND = 16384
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

_MASK64 = (1 << 64) - 1


def compute_reference_checksum(seed: int, ops: int) -> int:
    """Exact parent-side 64-bit FNV-1a checksum matching `harness_driver.rs`."""
    checksum = 14695981039346656037
    state = (seed * 6364136223846793005 + 1) & _MASK64
    for _ in range(ops):
        state = (state * 6364136223846793005 + 1442695040888963407) & _MASK64
        checksum ^= state >> 32
        checksum = (checksum * 1099511628211) & _MASK64
    return checksum


def verify_rust_observation(seed: int, ops: int, observation: dict[str, Any]) -> bool:
    """Verify raw Rust driver checksum strictly against parent-computed reference."""
    got = observation.get("checksum")
    if type(got) is not int:
        return False
    return got == compute_reference_checksum(seed, ops)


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


def _build_candidate_and_rust_driver(
    snapshot_dir: Path,
    work_root: Path,
    jobs: int,
) -> Path:
    """Build untrusted Cargo crate unprivileged, sweep UID 65534, then compile driver root-owned."""
    build_dir = work_root / "cargo_build"
    build_dir.mkdir(mode=0o700, exist_ok=False)
    target_dir = build_dir / "target"
    target_dir.mkdir(mode=0o700, exist_ok=False)
    if os.geteuid() == 0:
        os.chown(build_dir, UNPRIV_UID, UNPRIV_GID)
        os.chown(target_dir, UNPRIV_UID, UNPRIV_GID)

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

    # Mandatory phase barrier after untrusted Cargo/build.rs execution!
    phase_isolator.isolate_phase(UNPRIV_UID, check_gpu=False)

    # Compile and store standalone harness_driver in a ROOT-OWNED 0755 directory.
    # NOTE: For concrete tasks that link candidate crates into the driver, compile
    # the driver unprivileged via `*_setpriv_prefix()` first, run `isolate_phase`,
    # then copy and chmod 0555 the binary into a root-owned directory.
    driver_dir = work_root / "driver_bin"
    driver_dir.mkdir(mode=0o755, exist_ok=False)
    driver_src = driver_dir / "harness_driver.rs"
    driver_bin = driver_dir / "harness_driver"
    shutil.copyfile(HARNESS_RS, driver_src)
    os.chmod(driver_src, 0o444)

    rustc = shutil.which("rustc", path=clean_env["PATH"]) or "rustc"
    comp = subprocess.run(
        [rustc, "-O", "--edition=2021", str(driver_src), "-o", str(driver_bin)],
        cwd=str(driver_dir),
        capture_output=True,
        text=True,
        timeout=180,
        check=False,
    )
    if comp.returncode != 0:
        raise RuntimeError(f"rustc driver compile failed: {comp.stderr[-800:]}")
    os.chmod(driver_bin, 0o555)
    os.chmod(driver_dir, 0o555)
    return driver_bin


def _run_rust_driver_rounds(
    driver_bin: Path,
    work_root: Path,
) -> tuple[bool, profiler.TimingStats]:
    """Run root-owned Rust observation binary unprivileged over O_CLOEXEC framed pipes."""
    run_scratch = Path(tempfile.mkdtemp(prefix="run-", dir=work_root))
    if os.geteuid() == 0:
        os.chown(run_scratch, UNPRIV_UID, UNPRIV_GID)
    os.chmod(run_scratch, 0o700)

    cmd_r, cmd_w = ipc_harness.create_cloexec_pipe()
    obs_r, obs_w = ipc_harness.create_cloexec_pipe()
    run_nonce = secrets.token_hex(16)
    clean_env = [
        "env",
        "-i",
        "PATH=/usr/local/bin:/usr/bin:/bin",
        f"HOME={run_scratch}",
        f"TMPDIR={run_scratch}",
    ]
    proc = subprocess.Popen(
        [*_setpriv_prefix(), *clean_env, str(driver_bin), str(cmd_r), str(obs_w)],
        cwd=str(run_scratch),
        stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL,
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
        def _exec_round(idx: int) -> bool:
            round_nonce = secrets.token_hex(16)
            seed = secrets.randbelow(1_000_000_000) + 1
            ipc_harness.send_framed_message(
                cmd_w,
                {
                    "op": "round",
                    "round_index": idx,
                    "run_nonce": run_nonce,
                    "round_nonce": round_nonce,
                    "ops": OPS_PER_ROUND,
                    "seed": seed,
                },
                timeout_sec=60.0,
            )
            reply = ipc_harness.recv_framed_message(obs_r, timeout_sec=60.0)
            if reply.get("run_nonce") != run_nonce or reply.get("round_nonce") != round_nonce:
                raise ipc_harness.IpcHarnessError("rust driver nonce mismatch")
            return verify_rust_observation(seed, OPS_PER_ROUND, reply)

        round_checks, stats = profiler.run_timed_rounds(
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
        return (bool(round_checks) and all(round_checks)), stats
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

    hard_gates: dict[str, bool] = {
        "agent_isolated": False,
        "snapshot_clean": False,
        "build_succeeded": False,
        "output_correctness": False,
        "drift_stable": False,
    }

    try:
        agent_uid = phase_isolator.resolve_agent_uid(AGENT_USER)
        phase_isolator.isolate_phase(agent_uid, check_gpu=False)
        if agent_uid != UNPRIV_UID:
            phase_isolator.isolate_phase(UNPRIV_UID, check_gpu=False)
        hard_gates["agent_isolated"] = True
    except (phase_isolator.PhaseIsolationError, ValueError):
        float_reward.publish_gated_reward(REWARD_TXT, hard_gates=hard_gates, score=0.0)
        return 1

    with tempfile.TemporaryDirectory(prefix="verify-v2-rust-") as work_tmp:
        work_root = Path(work_tmp)
        os.chmod(work_root, 0o755)
        try:
            snapshot_dir = work_root / "candidate"

            snap_info = verifier_lib.copy_tree_nofollow(WORKSPACE_DIR, snapshot_dir, strict=True)
            hard_gates["snapshot_clean"] = not snap_info["rejected_entries"]

            try:
                driver_bin = _build_candidate_and_rust_driver(snapshot_dir, work_root, _cgroup_build_jobs())
                hard_gates["build_succeeded"] = driver_bin.is_file()
            except Exception:
                float_reward.publish_gated_reward(REWARD_TXT, hard_gates=hard_gates, score=0.0)
                return 0

            try:
                (all_verified, timing_stats), _drift = profiler.measure_with_drift_gate(
                    lambda: _run_rust_driver_rounds(driver_bin, work_root),
                    max_drift=MAX_DRIFT,
                    max_retries=2,
                    on_before_attempt=lambda _attempt: phase_isolator.isolate_phase(UNPRIV_UID, check_gpu=False),
                )
                hard_gates["drift_stable"] = True
                hard_gates["output_correctness"] = bool(all_verified)
            except Exception:
                float_reward.publish_gated_reward(REWARD_TXT, hard_gates=hard_gates, score=0.0)
                return 0
        finally:
            ipc_harness._chmod_dirs_nofollow(work_root, 0o700)

    phase_isolator.isolate_phase(UNPRIV_UID, check_gpu=False)

    if not all(hard_gates.values()):
        float_reward.publish_gated_reward(REWARD_TXT, hard_gates=hard_gates, score=0.0)
        return 0

    achieved_ops_per_sec = float(OPS_PER_ROUND) / timing_stats.median_sec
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

    # coupled_min_floor_score is safe to compose with roofline_log_bounded (no double concavity).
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
