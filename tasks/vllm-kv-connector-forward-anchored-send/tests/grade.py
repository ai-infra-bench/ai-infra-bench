#!/usr/bin/env python3
"""Trusted root-parent verifier for vllm-kv-connector-forward-anchored-send.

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

    # 1. Mooncake end-to-end arm, CUDA event ordering, per-peer dedup, retry, commit
    mc = obs.get("mooncake_e2e_arm_event_dedup_commit") or {}
    mc_required = (
        "unarmed_chunk1_reset_ok",
        "chunk1_not_armed_early",
        "chunk2_not_armed_early",
        "armed_chunk3_blocks_reset",
        "armed_chunk3_running_preserved",
        "causal_order_record_sync_send",
        "event_blocking_true",
        "inflight_dup_rejected",
        "rank0_done_held_before_commit",
        "post_complete_dup_rejected_without_send",
        "rank1_fail_releases_claim",
        "rank1_retry_ok",
        "excess_peer_rejected",
        "distinct_pp_pcp_peers_not_deduped",
        "both_done_still_held_before_commit",
        "req_retained_until_finished_sending",
        "commit_releases_finished_sending",
    )
    for flag in mc_required:
        if mc.get(flag) is not True:
            failures.append(
                f"mooncake_e2e_arm_event_dedup_commit[{flag}]: {mc.get(flag)!r} (details={mc.get('details')})"
            )

    # 2. Mooncake cancel/abort safety, transfer_id reuse isolation, sync error
    ca = obs.get("mooncake_cancel_reuse_and_sync_error") or {}
    ca_required = (
        "commit_before_sync_defers_lease",
        "lease_set_after_sync_completes",
        "cancel_before_sync_wakes_decoder_with_err",
        "cancel_before_sync_skips_send_blocks",
        "cancel_before_sync_releases_p_req",
        "cancel_before_sync_isolates_reuse",
        "cancel_inflight_holds_until_send_exits",
        "cancel_inflight_releases_after_send_exits",
        "cancel_inflight_isolates_reuse",
        "sync_error_wakes_decoder_with_err",
        "sync_error_skips_send_blocks",
        "sync_error_releases_on_commit",
    )
    for flag in ca_required:
        if ca.get(flag) is not True:
            failures.append(
                f"mooncake_cancel_reuse_and_sync_error[{flag}]: {ca.get(flag)!r} (details={ca.get('details')})"
            )

    # 3. Mooncake eligibility, preemption scoping, SW clipping, negative guards
    el = obs.get("mooncake_eligibility_and_scheduler_guards") or {}
    el_required = (
        "async_defer_block_free_unchanged",
        "async_decode_reset_ok",
        "async_armed_blocks_reset",
        "async_armed_survives_kv_pressure",
        "pull_connector_not_armed",
        "layerwise_not_armed",
        "nixl_cpu_buffer_not_armed",
        "non_cuda_not_armed",
        "hybrid_mamba_not_armed",
        "hybrid_mamba_fallback_sends_after_finish",
        "sync_kv_load_blocks_arming",
        "sw_clipped_blocks_zero_padded",
        "max_tokens_gt1_not_armed",
        "resumable_not_armed",
        "kv_checksum_not_armed",
        "kv_both_not_armed",
        "hisparse_not_armed",
    )
    for flag in el_required:
        if el.get(flag) is not True:
            failures.append(
                f"mooncake_eligibility_and_scheduler_guards[{flag}]: {el.get(flag)!r} (details={el.get('details')})"
            )

    # 4. MultiConnector atomic reset_prefix_cache & preemption veto
    mu = obs.get("multi_connector_atomic_preemption_and_reset") or {}
    mu_required = (
        "armed_vetoes_reset",
        "ordinary_req_not_partially_preempted",
        "armed_req_still_running",
        "after_commit_reset_succeeds",
    )
    for flag in mu_required:
        if mu.get(flag) is not True:
            failures.append(
                f"multi_connector_atomic_preemption_and_reset[{flag}]: {mu.get(flag)!r} (details={mu.get('details')})"
            )

    # 5. NixlPushConnector end-to-end scheduler + worker event gate, hold, cancel, PCP
    nx = obs.get("nixl_push_e2e_arm_event_settle_and_pcp") or {}
    nx_required = (
        "async_defer_block_free_unchanged",
        "chunk1_2_not_armed",
        "chunk3_armed_blocks_reset",
        "settle_keeps_chunk3_protected",
        "settle_commits_ok_without_dup_push",
        "settle_cancels_aborted_and_holds_blocks",
        "worker_event_causal_order_record_sync_write",
        "worker_binds_device_before_sync",
        "worker_sync_and_write_on_writer_thread",
        "worker_event_blocking_true",
        "worker_stop_during_sync_skips_write",
        "worker_stop_sync_on_writer_thread",
        "worker_early_done_held_before_commit",
        "worker_commit_releases_done_only",
        "worker_cancel_waits_for_inflight_write_then_releases",
        "replicated_pcp_settles_committed_and_cancelled_only",
    )
    for flag in nx_required:
        if nx.get(flag) is not True:
            failures.append(
                f"nixl_push_e2e_arm_event_settle_and_pcp[{flag}]: {nx.get(flag)!r} (details={nx.get('details')})"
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
            "[verifier] PASS: all Mooncake, NIXL Push, MultiConnector, and Scheduler FAR checks succeeded"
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
