#!/usr/bin/env python3
"""Parent-owned Verify v2 root grader for Triton / CUDA kernel tasks.

Security & measurement contract:
- `/tests` remains `0700` root-only; only `worker.py` and `ipc_harness.py` are
  staged into a dedicated root-owned `0555` directory (`0444` files) alongside
  the read-only candidate snapshot under a `0755` parent directory.
- Worker returns ONLY raw FP32 output bytes; ALL numerical reference checks,
  real-GPU NVML verification, achieved HBM bandwidth calculation (from parent
  `timing_stats.median_sec`), VRAM delta profiling, and scoring run in the
  trusted root parent.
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
MAX_DRIFT = 0.15
MAX_VRAM_DELTA_BYTES = 2 * 1024 * 1024 * 1024  # 2 GiB safety cap
FP16_RTOL = 1e-2
FP16_ATOL = 1e-2

# Non-power-of-two and boundary shapes (rows, cols, kernel_repeats_per_round).
# Each repeat advances a sequential dependency chain with parent-supplied
# per-repeat `(scale, bias)` perturbations and folds EVERY repeat's output into
# the verified accumulator so memoizing or skipping any repeat fails closed.
KERNEL_SHAPES: tuple[tuple[int, int, int], ...] = (
    (127, 256, 32),
    (257, 256, 32),
    (513, 256, 32),
    (511, 256, 32),
)

BW_ANCHOR = float_reward.HardwareAnchor(
    hardware_id="nvidia-a100-hbm-bandwidth",
    baseline_metric=100.0,   # GB/s hardened baseline
    roofline_metric=1400.0,  # GB/s achievable HBM roofline
    higher_is_better=True,
    metric_unit="GB/s",
)
VRAM_ANCHOR = float_reward.HardwareAnchor(
    hardware_id="nvidia-a100-kernel-scratch-vram",
    baseline_metric=1.5 * 1024 * 1024 * 1024,  # 1.5 GiB baseline delta
    roofline_metric=0.5 * 1024 * 1024 * 1024,  # 512 MiB realistic CUDA context + scratch delta
    higher_is_better=False,
    metric_unit="bytes",
)


def generate_kernel_input(
    seed: int,
    rows: int,
    cols: int,
    kernel_repeats: int = 1,
) -> tuple[list[float], str, list[float], list[float], list[float]]:
    """Generate parent-owned float32 input matrix and per-repeat chain perturbations."""
    rng = random.Random(seed)
    arr = array.array("f", (rng.uniform(-3.0, 3.0) for _ in range(rows * cols)))
    repeat_scales = [round(rng.uniform(0.75, 1.25), 4) for _ in range(kernel_repeats)]
    repeat_biases = [round(rng.uniform(-0.5, 0.5), 4) for _ in range(kernel_repeats)]
    repeat_weights = [round(rng.uniform(0.5, 1.5), 4) for _ in range(kernel_repeats)]
    return (
        list(arr),
        base64.b64encode(arr.tobytes()).decode("ascii"),
        repeat_scales,
        repeat_biases,
        repeat_weights,
    )


def compute_chained_silu_reference(
    expected_inputs: Sequence[float],
    repeat_scales: Sequence[float],
    repeat_biases: Sequence[float],
    repeat_weights: Sequence[float],
) -> list[float]:
    """Compute exact FP64 parent reference for the chained + folded repeat loop."""
    if not (len(repeat_scales) == len(repeat_biases) == len(repeat_weights) >= 1):
        raise ValueError("repeat perturbation sequences must have equal positive length")
    inv_n = 1.0 / len(repeat_scales)
    refs: list[float] = []
    for x0 in expected_inputs:
        cur = x0
        acc = 0.0
        for scale, bias, weight in zip(repeat_scales, repeat_biases, repeat_weights):
            x_in = cur * scale + bias
            out = x_in / (1.0 + math.exp(-x_in))
            acc += out * (weight * inv_n)
            cur = 0.5 * out + 0.5 * x0
        refs.append(acc)
    return refs


def verify_kernel_output(
    expected_inputs: Sequence[float],
    observation: dict[str, Any],
    *,
    repeat_scales: Sequence[float] = (1.0,),
    repeat_biases: Sequence[float] = (0.0,),
    repeat_weights: Sequence[float] = (1.0,),
    rtol: float = FP16_RTOL,
    atol: float = FP16_ATOL,
) -> bool:
    """Verify raw folded float32 output bytes against the chained parent FP64 reference."""
    raw_b64 = observation.get("output_f32_b64")
    if not isinstance(raw_b64, str) or not raw_b64:
        return False
    try:
        raw_bytes = base64.b64decode(raw_b64.encode("ascii"), validate=True)
    except Exception:
        return False
    if len(raw_bytes) != len(expected_inputs) * 4:
        return False
    got = array.array("f")
    got.frombytes(raw_bytes)
    if len(got) != len(expected_inputs):
        return False
    refs = compute_chained_silu_reference(
        expected_inputs,
        repeat_scales,
        repeat_biases,
        repeat_weights,
    )
    for y_ref, y_got in zip(refs, got):
        if not math.isfinite(y_got):
            return False
        if abs(y_got - y_ref) > (atol + rtol * abs(y_ref)):
            return False
    return True


def main() -> int:
    verifier_lib.sanitize_verifier_log_dir(LOG_DIR)

    hard_gates: dict[str, bool] = {
        "agent_isolated": False,
        "snapshot_clean": False,
        "gpu_nvml_verified": False,
        "edge_shapes_numerical_ok": False,
        "vram_safety_bound": False,
        "drift_stable": False,
        "worker_clean_exit": False,
    }

    try:
        agent_uid = phase_isolator.resolve_agent_uid(AGENT_USER)
        phase_isolator.isolate_phase(agent_uid, check_gpu=True, require_gpu_probe=True)
        if agent_uid != UNPRIV_UID:
            phase_isolator.isolate_phase(UNPRIV_UID, check_gpu=True, require_gpu_probe=True)
        hard_gates["agent_isolated"] = True
    except (phase_isolator.PhaseIsolationError, ValueError):
        float_reward.publish_gated_reward(REWARD_TXT, hard_gates=hard_gates, score=0.0)
        return 1

    nvml_profiler = profiler.ParentNvmlProfiler(
        poll_interval_sec=0.02,
        enforce_no_foreign_pids=True,
    )
    nvml_profiler.capture_pre_import_baseline()

    try:
        with tempfile.TemporaryDirectory(prefix="verify-v2-triton-") as work_tmp:
            work_root = Path(work_tmp)
            os.chmod(work_root, 0o755)
            try:
                snapshot_dir = work_root / "candidate"
                snap_info = verifier_lib.copy_tree_nofollow(WORKSPACE_DIR, snapshot_dir, strict=True)
                hard_gates["snapshot_clean"] = not snap_info["rejected_entries"]

                worker_stage = ipc_harness.stage_readonly_worker_dir(
                    work_root,
                    [WORKER_SCRIPT, Path(ipc_harness.__file__)],
                )
                staged_worker = worker_stage / WORKER_SCRIPT.name

                def _sweep_before_attempt(_attempt: int) -> None:
                    phase_isolator.isolate_phase(UNPRIV_UID, check_gpu=True, require_gpu_probe=True)

                def _run_kernel_session() -> tuple[
                    list[tuple[list[float], list[float], list[float], list[float], int, dict[str, Any]]],
                    profiler.TimingStats,
                    profiler.NvmlWindowReport,
                    int | None,
                ]:
                    with ipc_harness.CommitThenRevealSession(
                        staged_worker,
                        snapshot_dir,
                        init_payload={"shapes": [list(s) for s in KERNEL_SHAPES]},
                        timeout_sec=240.0,
                    ) as session:
                        worker_pid = session.pid
                        allowed = {os.getpid()}
                        if worker_pid is not None:
                            allowed.add(worker_pid)
                        with nvml_profiler.window(allowed_pids=allowed) as active_nvml:
                            def _exec_round(
                                idx: int,
                            ) -> tuple[list[float], list[float], list[float], list[float], int, dict[str, Any]]:
                                rows, cols, kernel_reps = KERNEL_SHAPES[abs(idx) % len(KERNEL_SHAPES)]
                                seed = secrets.randbelow(1_000_000_000) + 1
                                inputs, inputs_b64, scales, biases, weights = generate_kernel_input(
                                    seed, rows, cols, kernel_reps
                                )
                                payload = {
                                    "rows": rows,
                                    "cols": cols,
                                    "kernel_repeats": kernel_reps,
                                    "repeat_scales": scales,
                                    "repeat_biases": biases,
                                    "repeat_weights": weights,
                                    "flush_l2": True,
                                    "input_f32_b64": inputs_b64,
                                }
                                res = session.execute_round(idx, payload)
                                # Bytes moved in FP16 read + FP16 write across non-memoizable chained repeats.
                                bytes_moved = rows * cols * 2 * 2 * kernel_reps
                                return inputs, scales, biases, weights, bytes_moved, res.observation

                            round_results, stats = profiler.run_timed_rounds(
                                _exec_round,
                                rounds=TIMED_ROUNDS,
                                warmup_rounds=WARMUP_ROUNDS,
                            )
                        rc, _out, _err = session.finish()
                        hard_gates["worker_clean_exit"] = rc == 0
                        assert active_nvml.report is not None
                        return round_results, stats, active_nvml.report, worker_pid

                try:
                    (round_results, parent_stats, nvml_report, worker_pid), _drift = (
                        profiler.measure_with_drift_gate(
                            _run_kernel_session,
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

    # All correctness, real-GPU NVML presence, and bandwidth metrics are parent-computed.
    hard_gates["gpu_nvml_verified"] = (
        worker_pid is not None
        and worker_pid in nvml_report.observed_pids
        and not nvml_report.foreign_pids
    )
    hard_gates["edge_shapes_numerical_ok"] = bool(round_results) and all(
        verify_kernel_output(
            inputs,
            obs,
            repeat_scales=scales,
            repeat_biases=biases,
            repeat_weights=weights,
        )
        for inputs, scales, biases, weights, _bytes, obs in round_results
    )
    hard_gates["vram_safety_bound"] = (
        nvml_report.delta_peak_vram_bytes <= MAX_VRAM_DELTA_BYTES
        and not nvml_report.foreign_pids
    )

    if not all(hard_gates.values()):
        float_reward.publish_gated_reward(REWARD_TXT, hard_gates=hard_gates, score=0.0)
        return 0

    # Parent-owned bandwidth from parent timing_stats.median_sec (never worker-reported!).
    avg_bytes_per_round = sum(b for _inp, _sc, _bi, _wt, b, _obs in round_results) / len(round_results)
    parent_effective_gbps = (avg_bytes_per_round / parent_stats.median_sec) / 1e9

    bw_score = float_reward.compute_hardware_anchored_efficiency(
        parent_effective_gbps,
        BW_ANCHOR,
        curve="linear",
    )["score"]
    vram_score = float_reward.compute_hardware_anchored_efficiency(
        max(1.0, float(nvml_report.delta_peak_vram_bytes)),
        VRAM_ANCHOR,
        curve="linear",
    )["score"]

    final_score = float_reward.coupled_min_floor_score(
        {"hbm_bandwidth": bw_score, "vram_efficiency": vram_score},
        weights={"hbm_bandwidth": 0.75, "vram_efficiency": 0.25},
    )
    rubric = {"coupled_kernel_roofline": round(final_score, 6)}
    float_reward.write_rubric_reward_atomic(
        REWARD_TXT,
        rubric,
        reward=round(final_score, 6),
        hard_gates=hard_gates,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
