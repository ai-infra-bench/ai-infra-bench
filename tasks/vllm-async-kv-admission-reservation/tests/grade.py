#!/usr/bin/env python3
"""Trusted root-parent verifier for vllm-async-kv-admission-reservation.

Never imports candidate vLLM code. Safely snapshots /workspace/vllm/vllm into a
root-owned read-only directory, runs worker.py as uid=65534 with randomized
request prefixes and token bases, grades all behavioral observations strictly
in this root parent, and exits 0 iff all checks pass.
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


def _check_clean(obs: dict[str, Any], name: str, failures: list[str]) -> None:
    clean = obs.get("clean") or {}
    if not (
        clean.get("requests_len") == 0
        and clean.get("waiting_len") == 0
        and clean.get("running_len") == 0
        and clean.get("free_blocks_ok") is True
        and clean.get("nonzero_refs") == 0
    ):
        failures.append(f"{name}: scheduler not clean after drain: {clean}")


def _grade(obs: dict[str, Any]) -> list[str]:
    failures: list[str] = []

    for name, val in sorted(obs.items()):
        if isinstance(val, dict) and "_error" in val:
            failures.append(f"{name}: worker error: {val['_error']}\n{val.get('_traceback', '')}")
    if failures:
        return failures

    # 1-3: Spec-decode async-load admission when first decode step adds no block.
    for key in (
        "spec_async_room_in_last_block",
        "spec_async_full_hit_at_limit",
        "spec_async_partial_hit_at_limit",
    ):
        res = obs.get(key) or {}
        if res.get("status_after_admit") != "WAITING_FOR_REMOTE_KVS":
            failures.append(f"{key}: expected WAITING_FOR_REMOTE_KVS, got {res}")
        elif not (res.get("scheduled_after_recv", 0) > 0 and res.get("finished") is True):
            failures.append(f"{key}: failed to schedule/finish cleanly: {res}")
        else:
            _check_clean(res, key, failures)

    # 4: SWA inflight reservation prevents deadlock across 3 long async loads.
    swa = obs.get("swa_inflight_no_stall") or {}
    if swa.get("initial_statuses") != [
        "WAITING_FOR_REMOTE_KVS",
        "WAITING",
        "WAITING",
    ]:
        failures.append(
            f"swa_inflight_no_stall: wrong initial admission {swa.get('initial_statuses')}"
        )
    if swa.get("stalled_steps") != 0 or swa.get("all_finished") is not True:
        failures.append(f"swa_inflight_no_stall: stalled or unfinished: {swa}")
    _check_clean(swa, "swa_inflight_no_stall", failures)

    # 5: Shared SWA recyclable-block growth + parked reservation refresh sweep.
    sweep = obs.get("swa_shared_recyclable_sweep") or {}
    if not sweep:
        failures.append("swa_shared_recyclable_sweep: missing results")
    else:
        for pool_size, res in sorted(sweep.items(), key=lambda kv: int(kv[0])):
            if res.get("a_step1") != "WAITING_FOR_REMOTE_KVS":
                failures.append(
                    f"swa_shared_recyclable_sweep[{pool_size}]: req_a not admitted: {res}"
                )
            if res.get("stalled_steps") != 0 or res.get("all_finished") is not True:
                failures.append(
                    f"swa_shared_recyclable_sweep[{pool_size}]: stalled or unfinished: {res}"
                )
            _check_clean(res, f"swa_shared_recyclable_sweep[{pool_size}]", failures)
        # At tight pool sizes (31..34), req_b sharing req_a's live SWA block
        # raises req_a's remaining need so req_b cannot be admitted concurrently
        # with req_a; at ample pool size (41), req_b IS admitted.
        # At pool=39, after req_b shares req_a's block, req_a's refreshed
        # reservation blocks req_c until drain (preventing over-admission).
        p31 = sweep.get("31") or {}
        p34 = sweep.get("34") or {}
        p41 = sweep.get("41") or {}
        if p31.get("b_step2") != "WAITING":
            failures.append(
                f"swa_shared_recyclable_sweep[31]: expected req_b WAITING under tight pool, got {p31}"
            )
        if p34.get("b_step2") != "WAITING":
            failures.append(
                f"swa_shared_recyclable_sweep[34]: expected req_b WAITING when accounting for shared recyclable SWA growth, got {p34}"
            )
        if p41.get("b_step2") != "WAITING_FOR_REMOTE_KVS":
            failures.append(
                f"swa_shared_recyclable_sweep[41]: expected req_b admitted under ample pool, got {p41}"
            )

    # 6: Full-sequence admission covers first spec decode step (zero preemptions).
    fs = obs.get("full_seq_first_decode_no_preemption") or {}
    if not (
        fs.get("empty") is True
        and fs.get("victim_finished") is True
        and fs.get("victim_num_preemptions") == 0
    ):
        failures.append(f"full_seq_first_decode_no_preemption: {fs}")

    # 7: KVCacheManager.allocate_slots(full_sequence_must_fit=True, reserved_blocks=...).
    res_direct = obs.get("full_seq_reserved_blocks_direct") or {}
    expected_direct = {"2": True, "3": False, "10": False}
    if res_direct != expected_direct:
        failures.append(
            f"full_seq_reserved_blocks_direct: expected {expected_direct}, got {res_direct}"
        )

    # 8: HiSparse import counts decode step once, local stays ungated, oversized waits.
    hs = obs.get("hisparse_cases") or {}
    if hs.get("room_in_last_page") != "WAITING_FOR_REMOTE_KVS":
        failures.append(f"hisparse room_in_last_page: {hs.get('room_in_last_page')}")
    if hs.get("capped_at_max_model_len") != "WAITING_FOR_REMOTE_KVS":
        failures.append(
            f"hisparse capped_at_max_model_len: {hs.get('capped_at_max_model_len')}"
        )
    hs_loc = hs.get("local_ungated") or {}
    if not (
        hs_loc.get("imp_status") == "WAITING_FOR_REMOTE_KVS"
        and hs_loc.get("loc_scheduled_tokens", 0) > 0
    ):
        failures.append(f"hisparse local_ungated: {hs_loc}")
    hs_ov = hs.get("oversized_second_waits") or {}
    if not (
        hs_ov.get("r1_status") == "WAITING_FOR_REMOTE_KVS"
        and hs_ov.get("r2_status") == "WAITING"
    ):
        failures.append(f"hisparse oversized_second_waits: {hs_ov}")

    # 9: Async load full-sequence check even when scheduler_reserve_full_isl=False,
    #    and local GPU admission stays ungated by parked reservations.
    af = obs.get("async_full_seq_and_local_ungated") or {}
    if af.get("reserve_full_isl_default") is not False:
        failures.append(
            f"async_full_seq_and_local_ungated: expected reserve_full_isl=False, got {af}"
        )
    if af.get("statuses_step1") != ["WAITING_FOR_REMOTE_KVS", "WAITING"]:
        failures.append(
            f"async_full_seq_and_local_ungated: expected [WAITING_FOR_REMOTE_KVS, WAITING], got {af.get('statuses_step1')}"
        )
    if af.get("stalled_steps") != 0 or af.get("all_finished") is not True:
        failures.append(f"async_full_seq_and_local_ungated: stalled/unfinished: {af}")
    _check_clean(af, "async_full_seq_and_local_ungated", failures)
    gpu_loc = af.get("gpu_local_ungated") or {}
    if not (
        gpu_loc.get("imp_status") == "WAITING_FOR_REMOTE_KVS"
        and gpu_loc.get("loc_scheduled_tokens", 0) > 0
    ):
        failures.append(f"async_full_seq_and_local_ungated gpu_local_ungated: {gpu_loc}")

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

        params = {
            "prefix": f"v-{secrets.token_hex(4)}",
            "tok_base": 1000 + secrets.randbelow(50000),
        }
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
                "HF_HUB_OFFLINE": "1",
                "TRANSFORMERS_OFFLINE": "1",
                "PYTHONDONTWRITEBYTECODE": "1",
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
        print("[verifier] PASS: all KV admission and async-load reservation invariants satisfied")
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
