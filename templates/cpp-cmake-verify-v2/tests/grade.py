#!/usr/bin/env python3
"""Parent-owned Verify v2 root grader for C++ / CMake benchmark tasks.

Security & measurement contract:
- Untrusted CMake configure/build runs as UID 65534 inside `build_dir` (`0700`).
- `phase_isolator.isolate_phase(UNPRIV_UID)` sweeps all UID 65534 processes
  immediately AFTER the untrusted build and BEFORE compiling/running the driver.
- `harness_driver` is compiled and stored in a ROOT-OWNED `0755` directory
  (`0444` source, `0555` binary); root never writes into `65534`-owned dirs.
- All output verification (parent-computed exact FNV-1a checksum and spot-check
  values), timing (`run_timed_rounds`), and peak RSS (`os.wait4` kernel rusage)
  are measured strictly in the trusted root parent — zero worker self-reports.
"""

from __future__ import annotations

import os
from pathlib import Path
import secrets
import shutil
import struct
import subprocess
import sys
import tempfile
from typing import Any, Sequence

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
# 2,097,152 float32 elements (8 MiB read + 8 MiB write = 16 MiB per round) so
# native memory bandwidth dominates framed IPC overhead.
TIMED_ELEMENTS = 2_097_152
FULL_CHECKSUM_ELEMENTS = 4096
SPOT_CHECK_COUNT = 32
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

_MASK64 = (1 << 64) - 1


def _splitmix64(x: int) -> int:
    z = (x + 0x9E3779B97F4A7C15) & _MASK64
    z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & _MASK64
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & _MASK64
    return (z ^ (z >> 31)) & _MASK64


def reference_element_f32_bits(seed: int, index: int) -> int:
    """Exact parent-side IEEE-754 float32 bit pattern for `(seed, index)`."""
    h = _splitmix64((seed + index) & _MASK64)
    val = float((h >> 40) & 0xFFFF) * (1.0 / 65536.0)
    out = val * 1.5 + 0.25
    return struct.unpack("<I", struct.pack("<f", out))[0]


def compute_reference_checksum(seed: int, elements: int) -> int:
    """Exact parent-side FNV-1a 64-bit checksum over all `elements` float32 bits."""
    h = 14695981039346656037
    for idx in range(elements):
        bits = reference_element_f32_bits(seed, idx)
        h ^= bits
        h = (h * 1099511628211) & _MASK64
    return h


def verify_cpp_observation(
    seed: int,
    elements: int,
    sample_indices: Sequence[int],
    observation: dict[str, Any],
    *,
    verify_full_checksum: bool = False,
) -> bool:
    """Verify raw C++ driver observation strictly against parent-computed reference."""
    got_samples = observation.get("sample_bits")
    if not isinstance(got_samples, list) or len(got_samples) != len(sample_indices):
        return False
    for idx, got_bits in zip(sample_indices, got_samples):
        if type(got_bits) is not int:
            return False
        if got_bits != reference_element_f32_bits(seed, idx):
            return False
    got_cksum = observation.get("checksum")
    if type(got_cksum) is not int:
        return False
    if verify_full_checksum:
        if got_cksum != compute_reference_checksum(seed, elements):
            return False
    return True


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


def _build_candidate_and_driver(
    snapshot_dir: Path,
    work_root: Path,
    jobs: int,
) -> Path:
    """Build untrusted CMake unprivileged, sweep UID 65534, then compile driver root-owned."""
    build_dir = work_root / "cmake_build"
    build_dir.mkdir(mode=0o700, exist_ok=False)
    if os.geteuid() == 0:
        os.chown(build_dir, UNPRIV_UID, UNPRIV_GID)

    clean_env = {
        "PATH": "/usr/local/bin:/usr/bin:/bin",
        "HOME": str(build_dir),
        "TMPDIR": str(build_dir),
    }
    env_cmd = ["env", "-i", *(f"{k}={v}" for k, v in sorted(clean_env.items()))]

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

    # Mandatory phase barrier after untrusted CMake build before compiling/running driver!
    phase_isolator.isolate_phase(UNPRIV_UID, check_gpu=False)

    # Compile and keep standalone harness_driver in a ROOT-OWNED 0755 directory.
    # NOTE: Because this template's standalone driver has zero candidate headers,
    # compiling it here reads only root-owned HARNESS_CPP. In concrete tasks where
    # the driver #includes candidate headers or links candidate objects, compile
    # the driver unprivileged via `*_setpriv_prefix()` in a clean staging dir,
    # run `isolate_phase(UNPRIV_UID)`, then copy/chmod 0555 the binary into a
    # root-owned directory.
    driver_dir = work_root / "driver_bin"
    driver_dir.mkdir(mode=0o755, exist_ok=False)
    driver_src = driver_dir / "harness_driver.cpp"
    driver_bin = driver_dir / "harness_driver"
    shutil.copyfile(HARNESS_CPP, driver_src)
    os.chmod(driver_src, 0o444)

    cxx = shutil.which("g++") or shutil.which("clang++") or "c++"
    comp = subprocess.run(
        [cxx, "-O3", "-std=c++17", str(driver_src), "-o", str(driver_bin)],
        cwd=str(driver_dir),
        capture_output=True,
        text=True,
        timeout=180,
        check=False,
    )
    if comp.returncode != 0:
        raise RuntimeError(f"driver compile failed: {comp.stderr[-800:]}")
    os.chmod(driver_bin, 0o555)
    os.chmod(driver_dir, 0o555)
    return driver_bin


def _run_native_driver_rounds(
    driver_bin: Path,
    work_root: Path,
) -> tuple[bool, profiler.TimingStats, int]:
    """Execute root-owned C++ driver unprivileged; return `(all_verified, stats, kernel_peak_rss)`."""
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
        # Step A: full bit-for-bit checksum verification on a fresh randomized small buffer.
        full_seed = secrets.randbelow(1_000_000_000) + 1
        full_indices = [secrets.randbelow(FULL_CHECKSUM_ELEMENTS) for _ in range(SPOT_CHECK_COUNT)]
        full_nonce = secrets.token_hex(16)
        ipc_harness.send_framed_message(
            cmd_w,
            {
                "op": "round",
                "run_nonce": run_nonce,
                "round_nonce": full_nonce,
                "elements": FULL_CHECKSUM_ELEMENTS,
                "seed": full_seed,
                "sample_indices": full_indices,
            },
            timeout_sec=60.0,
        )
        full_reply = ipc_harness.recv_framed_message(obs_r, timeout_sec=60.0)
        if full_reply.get("run_nonce") != run_nonce or full_reply.get("round_nonce") != full_nonce:
            raise ipc_harness.IpcHarnessError("native driver nonce mismatch")
        all_ok = verify_cpp_observation(
            full_seed,
            FULL_CHECKSUM_ELEMENTS,
            full_indices,
            full_reply,
            verify_full_checksum=True,
        )

        # Step B: parent-timed large memory-bandwidth rounds with fresh randomized spot-checks.
        timed_records: list[tuple[int, list[int], dict[str, Any]]] = []

        def _exec_round(idx: int) -> bool:
            round_nonce = secrets.token_hex(16)
            seed = secrets.randbelow(1_000_000_000) + 1
            sample_indices = [secrets.randbelow(TIMED_ELEMENTS) for _ in range(SPOT_CHECK_COUNT)]
            ipc_harness.send_framed_message(
                cmd_w,
                {
                    "op": "round",
                    "round_index": idx,
                    "run_nonce": run_nonce,
                    "round_nonce": round_nonce,
                    "elements": TIMED_ELEMENTS,
                    "seed": seed,
                    "sample_indices": sample_indices,
                },
                timeout_sec=60.0,
            )
            reply = ipc_harness.recv_framed_message(obs_r, timeout_sec=60.0)
            if reply.get("run_nonce") != run_nonce or reply.get("round_nonce") != round_nonce:
                raise ipc_harness.IpcHarnessError("native driver nonce mismatch")
            if idx >= 0:
                timed_records.append((seed, sample_indices, reply))
            return verify_cpp_observation(seed, TIMED_ELEMENTS, sample_indices, reply)

        round_checks, stats = profiler.run_timed_rounds(
            _exec_round,
            rounds=TIMED_ROUNDS,
            warmup_rounds=WARMUP_ROUNDS,
        )
        all_ok = all_ok and bool(round_checks) and all(round_checks)

        # Post-timing full-buffer checksum audit on a randomly chosen timed round
        # (defeats spot-check-only forgery without adding Python overhead to timed rounds).
        if all_ok and timed_records:
            audit_seed, audit_indices, audit_reply = timed_records[secrets.randbelow(len(timed_records))]
            all_ok = verify_cpp_observation(
                audit_seed,
                TIMED_ELEMENTS,
                audit_indices,
                audit_reply,
                verify_full_checksum=True,
            )

        ipc_harness.send_framed_message(cmd_w, {"op": "shutdown", "run_nonce": run_nonce}, timeout_sec=5.0)
        os.close(cmd_w)
        cmd_w = -1
        os.close(obs_r)
        obs_r = -1

        # Reap child via os.wait4 to read kernel-authoritative peak RSS (ru_maxrss in KiB).
        _pid, wait_status, rusage = os.wait4(proc.pid, 0)
        proc.returncode = os.waitstatus_to_exitcode(wait_status)
        if proc.returncode != 0:
            raise RuntimeError(f"native driver exited with code {proc.returncode}")
        kernel_peak_rss_bytes = int(rusage.ru_maxrss) * 1024
        return all_ok, stats, kernel_peak_rss_bytes
    finally:
        for fd in (cmd_w, obs_r):
            if fd >= 0:
                try:
                    os.close(fd)
                except OSError:
                    pass
        if proc.stderr is not None:
            try:
                proc.stderr.close()
            except OSError:
                pass
        if proc.returncode is None and proc.poll() is None:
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

    # Fail closed if AGENT_USER cannot be resolved (never silently fall back to 65534).
    try:
        agent_uid = phase_isolator.resolve_agent_uid(AGENT_USER)
        phase_isolator.isolate_phase(agent_uid, check_gpu=False)
        if agent_uid != UNPRIV_UID:
            phase_isolator.isolate_phase(UNPRIV_UID, check_gpu=False)
        hard_gates["agent_isolated"] = True
    except (phase_isolator.PhaseIsolationError, ValueError):
        float_reward.publish_gated_reward(REWARD_TXT, hard_gates=hard_gates, score=0.0)
        return 1

    with tempfile.TemporaryDirectory(prefix="verify-v2-cpp-") as work_tmp:
        work_root = Path(work_tmp)
        os.chmod(work_root, 0o755)
        try:
            snapshot_dir = work_root / "candidate"

            snap_info = verifier_lib.copy_tree_nofollow(WORKSPACE_DIR, snapshot_dir, strict=True)
            hard_gates["snapshot_clean"] = not snap_info["rejected_entries"]

            try:
                driver_bin = _build_candidate_and_driver(snapshot_dir, work_root, _cgroup_build_jobs())
                hard_gates["build_succeeded"] = driver_bin.is_file()
            except Exception:
                float_reward.publish_gated_reward(REWARD_TXT, hard_gates=hard_gates, score=0.0)
                return 0

            try:
                (all_verified, timing_stats, kernel_peak_rss_bytes), _drift = profiler.measure_with_drift_gate(
                    lambda: _run_native_driver_rounds(driver_bin, work_root),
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

    bytes_per_round = float(TIMED_ELEMENTS * 4 * 2)  # float32 read + float32 write
    achieved_gbps = (bytes_per_round / timing_stats.median_sec) / 1e9

    bw_score = float_reward.compute_hardware_anchored_efficiency(
        achieved_gbps,
        THROUGHPUT_ANCHOR,
        curve="linear",
    )["score"]
    rss_score = float_reward.compute_hardware_anchored_efficiency(
        max(1.0, float(kernel_peak_rss_bytes)),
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
