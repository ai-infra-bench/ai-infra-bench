#!/usr/bin/env python3
"""Trusted root-parent verifier for vllm-kv-offload-store-on-preemption.

Never imports candidate vLLM code. Safely snapshots /workspace/vllm/vllm into a
root-owned read-only directory, runs worker.py as uid=65534 with a randomized
seed and nonce, and grades all behavioral observations strictly here.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import secrets
import shutil
import sys
import tempfile
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))
import verifier_lib


def _grade(obs: dict[str, Any]) -> list[str]:
    failures: list[str] = []

    for name, val in sorted(obs.items()):
        if isinstance(val, dict) and "_error" in val:
            failures.append(
                f"{name}: worker error: {val['_error']}\n{val.get('_traceback', '')}"
            )
    if failures:
        return failures

    suites: list[tuple[str, tuple[str, ...]]] = [
        (
            "config_and_spec_validation",
            (
                "store_trigger_enum_values_ok",
                "cpu_default_ok",
                "cpu_on_compute_prompt_only_false_ok",
                "cpu_on_preemption_ok",
                "cpu_on_preemption_explicit_prompt_only_true_rejected",
                "cpu_on_preemption_explicit_prompt_only_false_rejected",
                "tiering_on_preemption_rejected",
                "tiering_on_compute_ok",
                "fs_on_preemption_rejected",
                "fs_on_compute_ok",
                "invalid_triggers_all_rejected",
                "mamba_prefix_caching_on_preemption_rejected",
                "mamba_prefix_caching_on_compute_ok",
            ),
        ),
        (
            "preemption_spill_reload_prefix_reuse_sync",
            (
                "zero_stores_during_prefill_and_decode",
                "preemption_spills_prompt_and_decode",
                "preemption_store_flushed",
                "preemption_trigger_is_on_preemption",
                "resumed_reloads_all_spilled_chunks",
                "fresh_peer_reuses_spilled_prefix",
                "normal_completion_without_preemption_stores_nothing",
            ),
        ),
        (
            "preemption_spill_reload_prefix_reuse_async",
            (
                "zero_stores_during_prefill_and_decode",
                "preemption_spills_prompt_and_decode",
                "preemption_store_flushed",
                "preemption_trigger_is_on_preemption",
                "resumed_reloads_all_spilled_chunks",
                "fresh_peer_reuses_spilled_prefix",
            ),
        ),
        (
            "double_preemption_and_partial_capacity",
            (
                "first_preemption_spills_and_flushes_3_chunks",
                "first_resume_reloads_3_chunks",
                "second_preemption_spills_and_flushes_delta_only",
                "second_resume_reloads_all_4_chunks",
                "partial_capacity_spills_and_flushes_earliest_prefix",
                "partial_capacity_resume_reloads_earliest_prefix",
            ),
        ),
        (
            "speculative_rejected_draft_committed_cap",
            (
                "preempted_after_rejected_draft",
                "store_job_flushed",
                "stores_only_committed_block",
            ),
        ),
        (
            "hybrid_swa_same_step_reuse",
            (
                "no_eager_stores_before_preemption",
                "same_step_reallocated_active_swa_block",
                "store_job_flushed",
                "swa_window_blocks_preserved_in_store",
                "resumed_reloads_both_swa_and_full",
            ),
        ),
        (
            "swa_null_block_filtering",
            (
                "case_out_of_window_null_stores_with_placeholder",
                "case_out_of_window_null_peer_hits",
                "case_in_window_null_skips_swa_chunk",
                "case_in_window_null_peer_misses",
                "case_all_null_skips_swa_chunk",
                "case_all_null_peer_misses",
            ),
        ),
        (
            "reset_running_readmit_and_on_compute_regression",
            (
                "reset_readmit_zero_stores_on_reset_step",
                "reset_readmit_recomputed_all_20_tokens",
                "post_reset_preemption_spills_and_flushes_2_chunks",
                "post_reset_resume_reloads_2_chunks",
                "on_compute_default_stores_prompt_only_eagerly",
                "on_compute_prompt_only_false_stores_prompt_and_decode_eagerly",
            ),
        ),
        (
            "inflight_transfer_job_conflict",
            (
                "setup_preempt_spilled_3_chunks",
                "sync_load_scheduled_for_inflight",
                "preempted_while_load_inflight",
                "no_store_while_inflight_load_pending",
            ),
        ),
        (
            "req_id_reuse_lifecycle_cleanup",
            (
                "aborted_request_stores_nothing",
                "reused_req_id_preempt_stores_only_new_chunk",
                "reused_req_id_resume_reloads_only_new_chunk",
            ),
        ),
    ]

    for suite_name, required_flags in suites:
        suite_obs = obs.get(suite_name) or {}
        for flag in required_flags:
            if suite_obs.get(flag) is not True:
                failures.append(
                    f"{suite_name}[{flag}]: {suite_obs.get(flag)!r} "
                    f"(details={suite_obs.get('details')})"
                )

    return failures


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo", required=True)
    parser.add_argument("--worker", required=True)
    parser.add_argument("--report", required=True)
    args = parser.parse_args()

    repo = Path(args.repo)
    pkg_src = repo / "vllm"
    if not pkg_src.is_dir():
        print(f"[verifier] FAIL: missing package directory {pkg_src}", file=sys.stderr)
        return 1

    snap_tmp = Path(tempfile.mkdtemp(prefix="vllm-snap-", dir="/tmp"))
    try:
        os.chmod(snap_tmp, 0o755)
        verifier_lib.copy_tree_nofollow(pkg_src, snap_tmp / "vllm", strict=True)
        os.chmod(snap_tmp, 0o555)

        params = {"seed": 100 + secrets.randbelow(50000)}
        run_res = verifier_lib.run_unprivileged_observation_worker(
            worker_script=Path(args.worker),
            candidate_snapshot_dir=snap_tmp,
            input_payload={"params": params},
            python_bin="/usr/local/bin/python3",
            timeout_sec=600,
            unpriv_uid=65534,
            unpriv_gid=65534,
            extra_env={
                "CUDA_VISIBLE_DEVICES": "",
                "PYTHONDONTWRITEBYTECODE": "1",
                "PYTHONPATH": str(snap_tmp),
                "HF_HUB_OFFLINE": "1",
                "TRANSFORMERS_OFFLINE": "1",
                "VLLM_TARGET_DEVICE": "cpu",
                "VLLM_LOGGING_LEVEL": "ERROR",
            },
            required_keys=("run_nonce", "observations"),
        )
        obs = run_res["observations"]["observations"]
        failures = _grade(obs)
        report = {
            "passed": len(failures) == 0,
            "failure_count": len(failures),
            "failures": failures,
            "observations": obs,
        }
        Path(args.report).parent.mkdir(parents=True, exist_ok=True)
        Path(args.report).write_text(
            json.dumps(report, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        if failures:
            for item in failures:
                print(f"[verifier] FAIL: {item}", file=sys.stderr)
            return 1
        print(
            "[verifier] PASS: all KV offloading on_preemption store trigger checks succeeded"
        )
        return 0
    except Exception as exc:
        print(f"[verifier] ERROR: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1
    finally:
        for root_d, dirs, files in os.walk(snap_tmp, topdown=True):
            try:
                os.chmod(root_d, 0o700)
            except OSError:
                pass
            for d in dirs:
                try:
                    os.chmod(Path(root_d) / d, 0o700)
                except OSError:
                    pass
            for f in files:
                try:
                    os.chmod(Path(root_d) / f, 0o600)
                except OSError:
                    pass
        shutil.rmtree(snap_tmp, ignore_errors=True)


if __name__ == "__main__":
    raise SystemExit(main())
