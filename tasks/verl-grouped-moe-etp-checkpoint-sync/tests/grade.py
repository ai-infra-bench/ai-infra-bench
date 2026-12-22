#!/usr/bin/env python3
"""Trusted root-side grader for verl-grouped-moe-etp-checkpoint-sync.

Never imports candidate code or third-party packages. Snapshots the candidate's
verl package into a root-owned read-only tree, runs worker.py as uid=65534
with randomized per-run parameters, independently verifies all 8 behavioral
pillars, and atomically writes binary 0/1 rewards.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import pwd
import random
import shutil
import sys
import tempfile
import traceback
from typing import Any

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

import verifier_lib


def check_p1(obs: dict[str, Any]) -> list[str]:
    errs: list[str] = []
    if obs.get("contributing") != [True, True]:
        errs.append(f"expected both standalone ETP ranks to contribute, got {obs.get('contributing')}")
    if not obs.get("gather_groups_non_none"):
        errs.append("expected non-None gather_group for standalone ETP>1 expert")
    if not obs.get("gather_groups_are_etp_ep"):
        errs.append("expected etp x ep gather_group for standalone ETP>1 expert")
    if obs.get("disjoint_count_sum") != obs.get("expected_numel"):
        errs.append(
            f"standalone ETP>1 shard count mismatch: {obs.get('disjoint_count_sum')} != {obs.get('expected_numel')}"
        )
    if not obs.get("exact_match"):
        errs.append("standalone ETP>1 reassembled expert tensor did not match ground truth")
    return errs


def check_p2(obs: dict[str, Any]) -> list[str]:
    errs: list[str] = []
    for key in ("ep_etp_ok", "bias_ok", "multikey_ok", "nongrouped_ok", "slot_mismatch_ok"):
        if not obs.get(key):
            errs.append(f"{key} failed")
    ge = obs.get("guard_errors")
    if not isinstance(ge, dict):
        errs.append("missing guard_errors")
    else:
        for mode in ("indexed", "scan"):
            for sub in ("valid", "wrong_experts", "already_stacked"):
                if ge.get(f"{mode}_{sub}") is not True:
                    errs.append(f"checkpoint guard {mode}_{sub} failed: {ge.get(f'{mode}_{sub}')!r}")
    da = obs.get("dtype_align")
    if not isinstance(da, dict):
        errs.append("missing dtype_align")
    else:
        for k in ("small_pp_none", "small_empty_owned", "large_pp_none", "large_empty_owned"):
            if da.get(k) is not True:
                errs.append(f"dtype_align.{k} failed: {da.get(k)!r}")
    return errs


def check_p3(obs: dict[str, Any]) -> list[str]:
    errs: list[str] = []
    for proj in ("gate_up_proj", "down_proj"):
        for mode in ("native", "transposed", "no-header"):
            tag = f"{proj}_{mode}"
            entry = obs.get(tag)
            if not isinstance(entry, dict):
                errs.append(f"missing {tag}")
                continue
            for k in ("delta_ok", "shard_ok", "sparse_after_ok", "ph_ok"):
                if entry.get(k) is not True:
                    errs.append(f"{tag}.{k} failed: {entry.get(k)!r}")
    return errs


def check_p4(obs: dict[str, Any]) -> list[str]:
    errs: list[str] = []
    for mode in ("non_grouped", "grouped"):
        entry = obs.get(mode)
        if not isinstance(entry, dict):
            errs.append(f"missing {mode}")
            continue
        if not entry.get("all_ok"):
            errs.append(f"{mode}: coalesced shard export values/indices/counts incorrect")
        if not entry.get("rr_ok"):
            errs.append(f"{mode}: expected round-robin ETP ownership across expert params")
        if entry.get("delta_collective_called"):
            errs.append(f"{mode}: mcore_hf_delta_entry must remain collective-free")
        if not isinstance(entry.get("shard_collective_called"), int) or entry["shard_collective_called"] < 4:
            errs.append(f"{mode}: expected etp all_gather_into_tensor calls, got {entry.get('shard_collective_called')}")
    return errs


def check_p5(obs: dict[str, Any]) -> list[str]:
    errs: list[str] = []
    if obs.get("gather_calls_per_rank") != 1:
        errs.append(f"expected 1 all_gather_object per rank for grouped layout, got {obs.get('gather_calls_per_rank')}")
    if obs.get("ng_gather_calls") != 0:
        errs.append(f"expected 0 extra all_gather_object calls for non-grouped layout, got {obs.get('ng_gather_calls')}")
    if obs.get("digests_unique") != 1:
        errs.append(f"expected identical layout digest across ranks, got {obs.get('digests_unique')} unique")
    if obs.get("num_entries") != 12:
        errs.append(f"expected 12 unique 2D expert entries, got {obs.get('num_entries')}")
    if not obs.get("ep_ok"):
        errs.append("EP ownership filtering or byte-exact reassembly failed")
    if not obs.get("raw_drift_rejected"):
        errs.append("send_weights failed to reject raw slot key drift between syncs")
    return errs


def check_p6(obs: dict[str, Any]) -> list[str]:
    errs: list[str] = []
    for mode in ("named", "rank_local"):
        entry = obs.get(mode)
        if not isinstance(entry, dict):
            errs.append(f"missing {mode}")
            continue
        if not entry.get("mid_progress_ok"):
            errs.append(f"{mode}: empty ETP rank did not send completed bucket SNX before next global row")
        if entry.get("sent") != list(range(8)):
            errs.append(f"{mode}: expected SNX buckets {list(range(8))}, got {entry.get('sent')}")
    return errs


def check_p7(obs: dict[str, Any]) -> list[str]:
    errs: list[str] = []
    for k in ("id_ok", "id_small_int32", "encoded_o1_exact", "dec0_ok", "dec2_ok", "unaligned_ok", "bad_widths_rejected"):
        if obs.get(k) is not True:
            errs.append(f"{k} failed: {obs.get(k)!r}")
    if obs.get("bucket_nbytes") != 22:
        errs.append(f"expected mixed-width bucket_nbytes=22, got {obs.get('bucket_nbytes')}")
    if obs.get("wire_bytes") != 22:
        errs.append(f"expected mixed-width wire_bytes=22, got {obs.get('wire_bytes')}")
    if obs.get("pos_widths") != [4, 8, 4]:
        errs.append(f"expected pos_widths=[4, 8, 4], got {obs.get('pos_widths')}")
    return errs


def check_p8(obs: dict[str, Any]) -> list[str]:
    errs: list[str] = []
    seed = obs.get("seed")
    delta = obs.get("delta")
    errors = obs.get("errors")
    tags = ("gate_up_proj_N", "gate_up_proj_T", "down_proj_N", "down_proj_T")
    if not isinstance(seed, dict) or not isinstance(delta, dict) or not isinstance(errors, dict):
        return ["malformed p8 observations"]
    for tag in tags:
        se = seed.get(tag)
        if not isinstance(se, dict) or not all(
            se.get(k) is True for k in ("count_ok", "all_int32", "shape_ok", "total_elems_ok", "no_fused_name")
        ):
            errs.append(f"seed[{tag}] failed: {se!r}")
        de = delta.get(tag)
        if not isinstance(de, dict) or not (de.get("all_int32") is True and de.get("exact_map") is True):
            errs.append(f"delta[{tag}] failed: {de!r}")
    for btag in ("embed_2d", "gpt_oss", "missing_hidden", "single_expert_too_big"):
        if errors.get(btag) != "ValueError":
            errs.append(f"unsupported layout {btag}: expected ValueError, got {errors.get(btag)!r}")
    if obs.get("small_ok") is not True:
        errs.append("non-oversized <2**31 sparse_nccl regression failed")
    return errs


SCENARIO_CHECKERS = {
    "p1_etp_standalone_routing": check_p1,
    "p2_grouped_export_delta_and_replay": check_p2,
    "p3_transposed_fused_experts_and_shard_axes": check_p3,
    "p4_etp_rowparallel_shard_coalescing": check_p4,
    "p5_sharded_nixl_grouped_layout_and_ep": check_p5,
    "p6_sharded_nixl_empty_etp_bucket_progress": check_p6,
    "p7_large_indices_identity_and_delta_wire": check_p7,
    "p8_vllm_sparse_nccl_oversized_experts": check_p8,
}


def build_challenge() -> dict[str, Any]:
    rng = random.SystemRandom()
    return {
        "seed_int": rng.randrange(1000, 999999),
        "p1_rows": rng.choice([4, 6]),
        "p1_cols": rng.choice([4, 5]),
        "p7_o0": rng.choice([1, 2, 3]),
        "p7_o1_delta": rng.choice([0, 17, 1024]),
        "p7_o2": rng.choice([0, 1]),
    }


def write_report(log_dir: Path, report: dict[str, Any]) -> None:
    report_path = log_dir / "verifier_report.json"
    fd = os.open(
        report_path,
        os.O_WRONLY | os.O_CREAT | os.O_TRUNC | os.O_NOFOLLOW,
        0o644,
    )
    with os.fdopen(fd, "w", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2, sort_keys=True)
        handle.write("\n")
        handle.flush()
        os.fsync(handle.fileno())


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", required=True, type=Path)
    parser.add_argument("--log-dir", required=True, type=Path)
    parser.add_argument("--agent-user", default="agent")
    args = parser.parse_args(argv)

    repo = args.repo
    log_dir = args.log_dir
    reward_path = log_dir / "reward.txt"

    verifier_lib.sanitize_verifier_log_dir(log_dir)
    verifier_lib.write_reward_atomic(reward_path, 0, also_write_json=True)

    report: dict[str, Any] = {"reward": 0, "checks": {}, "errors": [], "timings": {}}
    reward = 0

    try:
        agent_uid = pwd.getpwnam(args.agent_user).pw_uid
        report["cleanup_start"] = verifier_lib.terminate_agent_processes(agent_uid, max_rounds=100)

        with (
            tempfile.TemporaryDirectory(prefix="verl-snap-") as raw_snap,
            tempfile.TemporaryDirectory(prefix="verl-worker-stage-") as raw_worker_stage,
        ):
            snap_root = Path(raw_snap)
            snap_root.chmod(0o755)
            snap_pkg = snap_root / "verl"
            copy_report = verifier_lib.copy_tree_nofollow(
                repo / "verl",
                snap_pkg,
                strict=False,
            )
            if copy_report["rejected_entries"]:
                raise RuntimeError(f"unsafe candidate files rejected in snapshot: {copy_report['rejected_entries']}")
            report["snapshot"] = {
                "files_copied": copy_report["files_copied"],
                "dirs_created": copy_report["dirs_created"],
                "rejected_entries": copy_report["rejected_entries"],
            }

            worker_stage = Path(raw_worker_stage)
            worker_stage.chmod(0o755)
            staged_worker = worker_stage / "worker.py"
            shutil.copyfile(THIS_DIR / "worker.py", staged_worker)
            os.chown(staged_worker, 0, 0)
            os.chmod(staged_worker, 0o444)

            challenge = build_challenge()
            worker_res = verifier_lib.run_unprivileged_observation_worker(
                staged_worker,
                snap_root,
                challenge,
                python_bin="/usr/local/bin/python3",
                timeout_sec=300,
                unpriv_uid=65534,
                unpriv_gid=65534,
                required_keys=("run_nonce", "scenarios", "errors", "timings"),
            )

            obs_root = worker_res["observations"]
            scenarios_obs = obs_root.get("scenarios")
            worker_errors = obs_root.get("errors")
            report["timings"] = obs_root.get("timings", {})
            if not isinstance(scenarios_obs, dict) or not isinstance(worker_errors, dict):
                raise RuntimeError("malformed worker observations payload")

            all_passed = True
            for name, checker in SCENARIO_CHECKERS.items():
                if name in worker_errors:
                    report["checks"][name] = {
                        "passed": False,
                        "errors": [f"worker exception: {worker_errors[name]}"],
                    }
                    all_passed = False
                    continue
                if name not in scenarios_obs or not isinstance(scenarios_obs[name], dict):
                    report["checks"][name] = {
                        "passed": False,
                        "errors": ["missing scenario observations"],
                    }
                    all_passed = False
                    continue
                errs = checker(scenarios_obs[name])
                passed = len(errs) == 0
                report["checks"][name] = {"passed": passed, "errors": errs}
                if not passed:
                    all_passed = False

            report["cleanup_end"] = verifier_lib.terminate_agent_processes(agent_uid, max_rounds=100)

            if all_passed and len(report["checks"]) == len(SCENARIO_CHECKERS):
                reward = 1

            for root_dir, dirs, _files in os.walk(snap_pkg, topdown=True):
                try:
                    os.chmod(root_dir, 0o700)
                except OSError:
                    pass
                for d in dirs:
                    try:
                        os.chmod(Path(root_dir) / d, 0o700)
                    except OSError:
                        pass
    except Exception:
        reward = 0
        report["errors"].append(traceback.format_exc())
    finally:
        report["reward"] = reward
        try:
            write_report(log_dir, report)
        except Exception:
            pass
        verifier_lib.write_reward_atomic(reward_path, reward, also_write_json=True)

    for name, info in sorted(report.get("checks", {}).items()):
        status = "PASS" if info["passed"] else "FAIL"
        print(f"[{status}] {name}" + ("" if info["passed"] else f": {info['errors']}"))
    if report.get("errors"):
        print("VERIFIER ERRORS:", report["errors"])
    print(f"FINAL REWARD: {reward}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
