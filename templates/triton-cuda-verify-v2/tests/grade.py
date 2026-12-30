#!/usr/bin/env python3
"""Parent-owned Verify v2 root grader for Triton / CUDA kernel tasks."""

from __future__ import annotations

import os
from pathlib import Path
import secrets
import statistics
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
WORKER_SCRIPT = TESTS_DIR / "worker.py"

WARMUP_ROUNDS = 3
TIMED_ROUNDS = 9
MAX_DRIFT = 0.15
MAX_VRAM_DELTA_BYTES = 2 * 1024 * 1024 * 1024  # 2 GiB safety cap

# Non-power-of-two and boundary shapes to reject shape-hardcoded kernels.
KERNEL_SHAPES: tuple[tuple[int, int], ...] = (
    (127, 1024),
    (513, 2048),
    (2048, 4096),
    (4097, 4096),
)

# Example HBM bandwidth anchor (GB/s) for an A100-class device; calibrate per target kernel.
BW_ANCHOR = float_reward.HardwareAnchor(
    hardware_id="nvidia-a100-hbm-bandwidth",
    baseline_metric=350.0,   # GB/s hardened baseline
    roofline_metric=1600.0,  # GB/s achievable HBM roofline (~80% of 2039 GB/s peak)
    higher_is_better=True,
    metric_unit="GB/s",
)
VRAM_ANCHOR = float_reward.HardwareAnchor(
    hardware_id="nvidia-a100-kernel-scratch-vram",
    baseline_metric=1.0 * 1024 * 1024 * 1024,
    roofline_metric=128.0 * 1024 * 1024,
    higher_is_better=False,
    metric_unit="bytes",
)


def main() -> int:
    verifier_lib.sanitize_verifier_log_dir(LOG_DIR)

    try:
        agent_uid = phase_isolator.resolve_agent_uid(AGENT_USER)
    except (phase_isolator.PhaseIsolationError, ValueError):
        agent_uid = phase_isolator.DEFAULT_UNPRIV_UID

    phase_isolator.isolate_phase(agent_uid, check_gpu=True, require_gpu_probe=True)

    nvml_profiler = profiler.ParentNvmlProfiler(
        poll_interval_sec=0.02,
        enforce_no_foreign_pids=True,
    )
    nvml_profiler.capture_pre_import_baseline()

    hard_gates: dict[str, bool] = {
        "snapshot_clean": False,
        "cuda_device_verified": False,
        "edge_shapes_numerical_ok": False,
        "vram_safety_bound": False,
        "drift_stable": False,
        "worker_clean_exit": False,
    }

    with tempfile.TemporaryDirectory(prefix="verify-v2-triton-") as snap_tmp:
        snapshot_dir = Path(snap_tmp) / "candidate"
        snap_info = verifier_lib.copy_tree_nofollow(WORKSPACE_DIR, snapshot_dir, strict=True)
        hard_gates["snapshot_clean"] = not snap_info["rejected_entries"]

        def _run_kernel_session() -> tuple[list[dict[str, Any]], profiler.TimingStats, profiler.NvmlWindowReport]:
            with ipc_harness.CommitThenRevealSession(
                WORKER_SCRIPT,
                snapshot_dir,
                init_payload={"shapes": [list(s) for s in KERNEL_SHAPES]},
                timeout_sec=240.0,
            ) as session:
                allowed = {os.getpid()}
                if session.pid is not None:
                    allowed.add(session.pid)
                with nvml_profiler.window(allowed_pids=allowed) as active_nvml:
                    def _exec_round(idx: int) -> dict[str, Any]:
                        shape = KERNEL_SHAPES[abs(idx) % len(KERNEL_SHAPES)]
                        payload = {
                            "seed": secrets.randbelow(1_000_000) + 1,
                            "rows": shape[0],
                            "cols": shape[1],
                            "flush_l2": True,
                        }
                        return session.execute_round(idx, payload).observation

                    observations, stats = profiler.run_timed_rounds(
                        _exec_round,
                        rounds=TIMED_ROUNDS,
                        warmup_rounds=WARMUP_ROUNDS,
                    )
                rc, _out, _err = session.finish()
                hard_gates["worker_clean_exit"] = rc == 0
                assert active_nvml.report is not None
                return observations, stats, active_nvml.report

        try:
            (observations, _parent_stats, nvml_report), _drift = profiler.measure_with_drift_gate(
                _run_kernel_session,
                max_drift=MAX_DRIFT,
                max_retries=2,
            )
            hard_gates["drift_stable"] = True
        except profiler.DriftGateError:
            float_reward.publish_gated_reward(REWARD_TXT, hard_gates=hard_gates, score=0.0)
            return 0

    phase_isolator.isolate_phase(
        phase_isolator.DEFAULT_UNPRIV_UID,
        check_gpu=True,
        require_gpu_probe=True,
    )

    hard_gates["cuda_device_verified"] = bool(observations) and all(
        obs.get("cuda_available") is True and obs.get("device_type") == "cuda"
        for obs in observations
    )
    hard_gates["edge_shapes_numerical_ok"] = bool(observations) and all(
        obs.get("allclose_fp32_ref") is True
        and obs.get("non_aliased") is True
        and isinstance(obs.get("output_sha256"), str)
        for obs in observations
    )
    hard_gates["vram_safety_bound"] = (
        nvml_report.delta_peak_vram_bytes <= MAX_VRAM_DELTA_BYTES
        and not nvml_report.foreign_pids
    )

    if not all(hard_gates.values()):
        float_reward.publish_gated_reward(REWARD_TXT, hard_gates=hard_gates, score=0.0)
        return 0

    # Aggregate achieved effective HBM bandwidth (GB/s) from CUDA Event timings.
    bw_samples = [
        float(obs["effective_gbps"])
        for obs in observations
        if isinstance(obs.get("effective_gbps"), (int, float)) and obs["effective_gbps"] > 0
    ]
    if len(bw_samples) < profiler.MIN_TIMING_ROUNDS:
        float_reward.publish_gated_reward(REWARD_TXT, hard_gates=hard_gates, score=0.0)
        return 0

    median_gbps = float(statistics.median(bw_samples))
    bw_score = float_reward.compute_hardware_anchored_efficiency(
        median_gbps,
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
