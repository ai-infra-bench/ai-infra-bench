#!/usr/bin/env python3
"""Parent-owned Verify v2 root grader for Python + GPU benchmark tasks.

Security & measurement contract:
- `/tests` remains `0700` root-only; only `worker.py` and `ipc_harness.py` are
  staged into a dedicated root-owned `0555` directory (`0444` files) alongside
  the read-only candidate snapshot under a `0755` parent directory.
- Unresolvable `TASK_AGENT_USER` fails closed (never silently falls back).
- The unprivileged UID 65534 worker emits raw output bytes only; all reference
  computation, numerical verification, real-GPU NVML PID verification, timing,
  VRAM profiling, and coupled scoring happen strictly in the root parent.
- Every drift-gate retry sweeps UID 65534 and generates fresh random inputs.
"""

from __future__ import annotations

import array
import base64
import math
import os
from pathlib import Path
import random
import secrets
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
WORKER_SCRIPT = TESTS_DIR / "worker.py"
UNPRIV_UID = phase_isolator.DEFAULT_UNPRIV_UID

WARMUP_ROUNDS = 3
TIMED_ROUNDS = 9
ROUND_ELEMENTS = 4096
MAX_DRIFT = 0.15
MAX_VRAM_DELTA_BYTES = 4 * 1024 * 1024 * 1024  # 4 GiB hard safety ceiling
RTOL = 1e-4
ATOL = 1e-4

# Linear hardware anchors safely composed with coupled_geometric_score (zero double concavity).
SPEED_ANCHOR = float_reward.HardwareAnchor(
    hardware_id="nvidia-gpu-baseline-vs-roofline",
    baseline_metric=0.050,  # 50 ms hardened baseline latency
    roofline_metric=0.005,  # 5 ms analytical hardware roofline
    higher_is_better=False,
    metric_unit="seconds",
)
VRAM_ANCHOR = float_reward.HardwareAnchor(
    hardware_id="nvidia-gpu-vram-footprint",
    baseline_metric=2.0 * 1024 * 1024 * 1024,  # 2.0 GiB baseline delta
    roofline_metric=0.5 * 1024 * 1024 * 1024,  # 512 MiB realistic CUDA context + workspace delta
    higher_is_better=False,
    metric_unit="bytes",
)


def generate_round_inputs(seed: int, size: int) -> tuple[list[float], str]:
    """Generate deterministic parent-owned float32 input vector and base64 payload."""
    rng = random.Random(seed)
    arr = array.array("f", (rng.uniform(-4.0, 4.0) for _ in range(size)))
    return list(arr), base64.b64encode(arr.tobytes()).decode("ascii")


def verify_round_observation(
    expected_inputs: Sequence[float],
    observation: dict[str, Any],
    *,
    rtol: float = RTOL,
    atol: float = ATOL,
) -> bool:
    """Verify raw float32 worker output bytes directly against parent-computed SiLU reference."""
    raw_b64 = observation.get("output_f32_b64")
    if not isinstance(raw_b64, str) or not raw_b64:
        return False
    try:
        raw_bytes = base64.b64decode(raw_b64.encode("ascii"), validate=True)
    except Exception:
        return False
    expected_nbytes = len(expected_inputs) * 4
    if len(raw_bytes) != expected_nbytes:
        return False
    got = array.array("f")
    got.frombytes(raw_bytes)
    if len(got) != len(expected_inputs):
        return False
    for x, y_got in zip(expected_inputs, got):
        if not math.isfinite(y_got):
            return False
        y_ref = x / (1.0 + math.exp(-x))
        if abs(y_got - y_ref) > (atol + rtol * abs(y_ref)):
            return False
    return True


def main() -> int:
    verifier_lib.sanitize_verifier_log_dir(LOG_DIR)

    hard_gates: dict[str, bool] = {
        "agent_isolated": False,
        "snapshot_clean": False,
        "gpu_nvml_verified": False,
        "numerical_correctness": False,
        "vram_safety_bound": False,
        "drift_stable": False,
        "worker_clean_exit": False,
    }

    # 1. Fail closed if AGENT_USER cannot be resolved (never silently fall back to 65534).
    try:
        agent_uid = phase_isolator.resolve_agent_uid(AGENT_USER)
        phase_isolator.isolate_phase(agent_uid, check_gpu=True, require_gpu_probe=True)
        if agent_uid != UNPRIV_UID:
            phase_isolator.isolate_phase(UNPRIV_UID, check_gpu=True, require_gpu_probe=True)
        hard_gates["agent_isolated"] = True
    except (phase_isolator.PhaseIsolationError, ValueError):
        float_reward.publish_gated_reward(REWARD_TXT, hard_gates=hard_gates, score=0.0)
        return 1

    # 2. Capture pre-import baseline GPU VRAM strictly before worker launch.
    nvml_profiler = profiler.ParentNvmlProfiler(
        poll_interval_sec=0.02,
        enforce_no_foreign_pids=True,
    )
    nvml_profiler.capture_pre_import_baseline()

    try:
        with tempfile.TemporaryDirectory(prefix="verify-v2-gpu-") as work_tmp:
            work_root = Path(work_tmp)
            os.chmod(work_root, 0o755)
            try:
                snapshot_dir = work_root / "candidate"
                snap_info = verifier_lib.copy_tree_nofollow(
                    WORKSPACE_DIR,
                    snapshot_dir,
                    strict=True,
                )
                hard_gates["snapshot_clean"] = not snap_info["rejected_entries"]

                # Stage ONLY worker.py and ipc_harness.py into a dedicated 0555 dir so
                # /tests stays 0700 root-only while UID 65534 can read the observation worker.
                worker_stage = ipc_harness.stage_readonly_worker_dir(
                    work_root,
                    [WORKER_SCRIPT, Path(ipc_harness.__file__)],
                )
                staged_worker = worker_stage / WORKER_SCRIPT.name

                def _sweep_before_attempt(_attempt: int) -> None:
                    phase_isolator.isolate_phase(UNPRIV_UID, check_gpu=True, require_gpu_probe=True)

                def _run_commit_reveal_session() -> tuple[
                    list[tuple[list[float], dict[str, Any]]],
                    profiler.TimingStats,
                    profiler.NvmlWindowReport,
                    int | None,
                ]:
                    # Fresh sealed memfd & fresh random seeds on EVERY drift-gate attempt.
                    with ipc_harness.SealedMemfdBuffer("gpu_round_spec") as memfd:
                        memfd.write_and_seal_readonly(
                            ipc_harness.canonical_json_bytes({"elements": ROUND_ELEMENTS}),
                            require_seal=True,
                        )
                        with ipc_harness.CommitThenRevealSession(
                            staged_worker,
                            snapshot_dir,
                            init_payload={"device": "cuda"},
                            timeout_sec=180.0,
                            extra_pass_fds=(memfd.fileno(),),
                            extra_worker_args=("--spec-fd", str(memfd.fileno())),
                        ) as session:
                            worker_pid = session.pid
                            allowed_pids = {os.getpid()}
                            if worker_pid is not None:
                                allowed_pids.add(worker_pid)
                            with nvml_profiler.window(allowed_pids=allowed_pids) as active_nvml:
                                def _exec_round(idx: int) -> tuple[list[float], dict[str, Any]]:
                                    seed = secrets.randbelow(1_000_000_000) + 1
                                    inputs, inputs_b64 = generate_round_inputs(seed, ROUND_ELEMENTS)
                                    res = session.execute_round(
                                        idx,
                                        {"elements": ROUND_ELEMENTS, "input_f32_b64": inputs_b64},
                                    )
                                    return inputs, res.observation

                                round_pairs, stats = profiler.run_timed_rounds(
                                    _exec_round,
                                    rounds=TIMED_ROUNDS,
                                    warmup_rounds=WARMUP_ROUNDS,
                                )
                            rc, _stdout, _stderr = session.finish()
                            hard_gates["worker_clean_exit"] = rc == 0
                            assert active_nvml.report is not None
                            return round_pairs, stats, active_nvml.report, worker_pid

                try:
                    (round_pairs, timing_stats, nvml_report, worker_pid), _drift = (
                        profiler.measure_with_drift_gate(
                            _run_commit_reveal_session,
                            max_drift=MAX_DRIFT,
                            max_retries=2,
                            on_before_attempt=_sweep_before_attempt,
                        )
                    )
                    hard_gates["drift_stable"] = True
                except (profiler.DriftGateError, ipc_harness.IpcHarnessError, profiler.ProfilerError):
                    float_reward.publish_gated_reward(REWARD_TXT, hard_gates=hard_gates, score=0.0)
                    return 0
            finally:
                ipc_harness._chmod_dirs_nofollow(work_root, 0o700)
    finally:
        nvml_profiler.close()

    phase_isolator.isolate_phase(UNPRIV_UID, check_gpu=True, require_gpu_probe=True)

    # 3. Parent-owned verification ONLY (zero worker-self-reported pass flags or metrics).
    hard_gates["gpu_nvml_verified"] = (
        worker_pid is not None
        and worker_pid in nvml_report.observed_pids
        and not nvml_report.foreign_pids
    )
    hard_gates["numerical_correctness"] = bool(round_pairs) and all(
        verify_round_observation(inputs, obs) for inputs, obs in round_pairs
    )
    hard_gates["vram_safety_bound"] = (
        nvml_report.delta_peak_vram_bytes <= MAX_VRAM_DELTA_BYTES
        and not nvml_report.foreign_pids
    )

    if not all(hard_gates.values()):
        float_reward.publish_gated_reward(REWARD_TXT, hard_gates=hard_gates, score=0.0)
        return 0

    # 4. Linear hardware-anchored roofline curves + geometric coupling (no double concavity).
    speed_axis = float_reward.compute_hardware_anchored_efficiency(
        timing_stats.median_sec,
        SPEED_ANCHOR,
        curve="linear",
    )["score"]
    vram_axis = float_reward.compute_hardware_anchored_efficiency(
        max(1.0, float(nvml_report.delta_peak_vram_bytes)),
        VRAM_ANCHOR,
        curve="linear",
    )["score"]

    coupled_score = float_reward.coupled_geometric_score(
        {"latency_roofline": speed_axis, "vram_roofline": vram_axis},
        weights={"latency_roofline": 0.70, "vram_roofline": 0.30},
    )
    rubric = {"coupled_gpu_efficiency": round(coupled_score, 6)}
    float_reward.write_rubric_reward_atomic(
        REWARD_TXT,
        rubric,
        reward=round(coupled_score, 6),
        hard_gates=hard_gates,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
