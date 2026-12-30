#!/usr/bin/env python3
"""Parent-owned Verify v2 root grader for Python + GPU benchmark tasks."""

from __future__ import annotations

import hashlib
import os
from pathlib import Path
import secrets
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
MAX_VRAM_DELTA_BYTES = 4 * 1024 * 1024 * 1024  # 4 GiB hard safety ceiling

# Calibrated cross-hardware anchors: update per target task so oracle lands in [0.40, 0.75].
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
    roofline_metric=0.25 * 1024 * 1024 * 1024,  # 256 MiB expert roofline
    higher_is_better=False,
    metric_unit="bytes",
)


def _reference_digest(seed: int, size: int) -> str:
    """Trusted parent-side reference digest for a deterministic round input."""
    h = hashlib.sha256()
    h.update(f"ref:{seed}:{size}".encode("utf-8"))
    return h.hexdigest()


def main() -> int:
    verifier_lib.sanitize_verifier_log_dir(LOG_DIR)

    # 1. Non-overlapping phase isolation: SIGKILL agent UID + zero-PID + zero foreign GPU PIDs.
    try:
        agent_uid = phase_isolator.resolve_agent_uid(AGENT_USER)
    except (phase_isolator.PhaseIsolationError, ValueError):
        agent_uid = phase_isolator.DEFAULT_UNPRIV_UID

    phase_isolator.isolate_phase(
        agent_uid,
        check_gpu=True,
        require_gpu_probe=True,
    )

    # 2. Capture pre-import baseline GPU VRAM strictly before candidate code loads.
    nvml_profiler = profiler.ParentNvmlProfiler(
        poll_interval_sec=0.02,
        enforce_no_foreign_pids=True,
    )
    nvml_profiler.capture_pre_import_baseline()

    hard_gates: dict[str, bool] = {
        "snapshot_clean": False,
        "gpu_real_execution": False,
        "numerical_correctness": False,
        "vram_safety_bound": False,
        "drift_stable": False,
        "worker_clean_exit": False,
    }

    with tempfile.TemporaryDirectory(prefix="verify-v2-snap-") as snap_tmp:
        snapshot_dir = Path(snap_tmp) / "candidate"
        snap_info = verifier_lib.copy_tree_nofollow(
            WORKSPACE_DIR,
            snapshot_dir,
            strict=True,
        )
        hard_gates["snapshot_clean"] = not snap_info["rejected_entries"]

        # 3. Sealed parent-owned memfd input payload (immutable across worker boundary).
        round_seeds = [secrets.randbelow(1_000_000) + 1 for _ in range(WARMUP_ROUNDS + TIMED_ROUNDS)]
        with ipc_harness.SealedMemfdBuffer("gpu_round_spec") as memfd:
            memfd.write_and_seal_readonly(
                ipc_harness.canonical_json_bytes({"sizes": [4096, 8192]})
            )

            def _run_commit_reveal_session() -> tuple[list[dict[str, Any]], profiler.TimingStats, profiler.NvmlWindowReport]:
                with ipc_harness.CommitThenRevealSession(
                    WORKER_SCRIPT,
                    snapshot_dir,
                    init_payload={"device": "cuda"},
                    timeout_sec=180.0,
                    extra_pass_fds=(memfd.fileno(),),
                    extra_worker_args=("--spec-fd", str(memfd.fileno())),
                ) as session:
                    allowed_pids = {os.getpid()}
                    if session.pid is not None:
                        allowed_pids.add(session.pid)
                    with nvml_profiler.window(allowed_pids=allowed_pids) as active_nvml:
                        def _exec_round(idx: int) -> dict[str, Any]:
                            seed_idx = (WARMUP_ROUNDS + idx) if idx >= 0 else abs(idx) - 1
                            payload = {"seed": round_seeds[seed_idx], "size": 4096}
                            res = session.execute_round(idx, payload)
                            return res.observation

                        observations, stats = profiler.run_timed_rounds(
                            _exec_round,
                            rounds=TIMED_ROUNDS,
                            warmup_rounds=WARMUP_ROUNDS,
                        )
                    rc, _stdout, _stderr = session.finish()
                    hard_gates["worker_clean_exit"] = rc == 0
                    assert active_nvml.report is not None
                    return observations, stats, active_nvml.report

            try:
                (observations, timing_stats, nvml_report), _drift = profiler.measure_with_drift_gate(
                    _run_commit_reveal_session,
                    max_drift=MAX_DRIFT,
                    max_retries=2,
                )
                hard_gates["drift_stable"] = True
            except profiler.DriftGateError:
                float_reward.publish_gated_reward(
                    REWARD_TXT,
                    hard_gates=hard_gates,
                    score=0.0,
                )
                return 0

    # Reap any detached worker descendants after the session closes.
    phase_isolator.isolate_phase(
        phase_isolator.DEFAULT_UNPRIV_UID,
        check_gpu=True,
        require_gpu_probe=True,
    )

    # 4. Parent-side hard-gate validation on raw observations only.
    hard_gates["gpu_real_execution"] = bool(observations) and all(
        obs.get("device_type") == "cuda" and bool(obs.get("cuda_available"))
        for obs in observations
    )
    hard_gates["numerical_correctness"] = bool(observations) and all(
        obs.get("output_ok") is True and isinstance(obs.get("output_sha256"), str)
        for obs in observations
    )
    hard_gates["vram_safety_bound"] = (
        nvml_report.delta_peak_vram_bytes <= MAX_VRAM_DELTA_BYTES
        and not nvml_report.foreign_pids
    )

    if not all(hard_gates.values()):
        float_reward.publish_gated_reward(
            REWARD_TXT,
            hard_gates=hard_gates,
            score=0.0,
        )
        return 0

    # 5. Physically grounded roofline curves + multiplicative multi-axis coupling.
    speed_axis = float_reward.compute_hardware_anchored_efficiency(
        timing_stats.median_sec,
        SPEED_ANCHOR,
        curve="log",
        gamma=1.0,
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
    # Publish exact reconciled rubric breakdown (|sum - reward| <= 1e-6).
    rubric = {
        "coupled_gpu_efficiency": round(coupled_score, 6),
    }
    float_reward.write_rubric_reward_atomic(
        REWARD_TXT,
        rubric,
        reward=round(coupled_score, 6),
        hard_gates=hard_gates,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
