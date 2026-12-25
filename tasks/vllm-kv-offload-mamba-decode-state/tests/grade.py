#!/usr/bin/env python3
"""Trusted root-parent verifier for vllm-kv-offload-mamba-decode-state.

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
            "decode_checkpoint_roundtrip_modes",
            (
                "full_past_boundary_ok",
                "exact_on_boundary_ok",
                "prompt_only_true_ok",
                "max_offload_tokens_cap_ok",
            ),
        ),
        (
            "common_grid_alignment",
            (
                "mismatched_attn32_mamba16_ok",
                "dcp2_attn16_mamba16_ok",
                "boundary_inside_prompt_skipped_ok",
            ),
        ),
        (
            "deferred_fence_reuse",
            (
                "same_step_reuse_fenced_ok",
                "cross_step_reuse_fenced_ok",
            ),
        ),
        (
            "connector_reset_flushes_store",
            (
                "reset_flushes_pending_checkpoint_ok",
            ),
        ),
        (
            "async_in_flight_stop",
            (
                "confirmed_boundary_stored_with_inflight_ok",
                "unconfirmed_boundary_not_stored_with_inflight_ok",
            ),
        ),
        (
            "eligibility_and_guardrails",
            (
                "aborted_not_stored_ok",
                "preempted_not_stored_ok",
                "resumable_not_stored_ok",
                "speculative_not_stored_ok",
                "eos_sync_stored_ok",
                "retention_none_clean_ok",
                "prefix_caching_disabled_not_stored_ok",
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
            "[verifier] PASS: all Mamba/GDN finish-time decode checkpoint offload checks succeeded"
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
