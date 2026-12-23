#!/usr/bin/env python3
"""Trusted root-side grader for lmcache-l2-write-backpressure.

Never imports candidate code or third-party packages. Snapshots the candidate's
lmcache package into a root-owned read-only tree, runs worker.py as uid=65534
with randomized per-run inputs, independently checks every behavioral invariant
and cryptographic tensor digest, and atomically writes binary 0/1 rewards.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import pwd
import secrets
import shutil
import sys
import tempfile
import traceback
from typing import Any

# Ensure /tests (same directory as this script) is importable under python3 -I.
THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

import verifier_lib

CHUNK_BYTES = 2 * 16 * 8 * 128 * 2  # 65536 bytes

# The only benign upstream symlink inside lmcache/ at base_commit.
ALLOWED_REJECTED_ENTRIES = {
    ("v1/distributed/bitmap_ops/README.md", "symlink"),
}


def expected_digest(seed: str, tag: str, num_bytes: int = CHUNK_BYTES) -> str:
    block = hashlib.sha256(f"{seed}:{tag}".encode("utf-8")).digest()
    repeats = (num_bytes + len(block) - 1) // len(block)
    buf = (block * repeats)[:num_bytes]
    return hashlib.sha256(buf).hexdigest()


def check_s1(obs: dict[str, Any], seed: str) -> list[str]:
    errs: list[str] = []
    if obs.get("first7_written") != [4] * 7:
        errs.append(f"expected first 7 batches to write 4 chunks each, got {obs.get('first7_written')}")
    inflight_7 = obs.get("inflight_after_7")
    sub_count = obs.get("submitted_keys_after_7_count")
    if not isinstance(inflight_7, int) or not (1 <= inflight_7 <= 3):
        errs.append(f"expected 1..3 in-flight tasks after 7 batches (budget=10 chunks, 4/batch), got {inflight_7}")
    if not isinstance(sub_count, int) or not (4 <= sub_count <= 12):
        errs.append(f"expected 4..12 submitted keys after 7 batches (budget=10 chunks), got {sub_count}")
    if obs.get("read_locked_after_7") != sub_count:
        errs.append(f"expected read_locked_after_7 ({obs.get('read_locked_after_7')}) == submitted keys ({sub_count})")
    sample = obs.get("waiting_evictable_sample")
    if not isinstance(sample, list) or len(sample) != 4 or not all(sample):
        errs.append(f"waiting keys must remain evictable/unlocked, got {sample}")
    if not obs.get("eviction_reclaimed"):
        errs.append(
            f"L1 eviction failed to reclaim unlocked keys under stalled L2 "
            f"(used={obs.get('used_after_eviction')}, total={obs.get('total_l1')})"
        )
    if obs.get("extra_written") != [4, 4, 4]:
        errs.append(f"subsequent writes past L1 capacity failed under stalled L2: {obs.get('extra_written')}")
    if obs.get("inflight_still_stalled") != inflight_7:
        errs.append(f"expected in-flight count to stay bounded at {inflight_7} while L2 stalled, got {obs.get('inflight_still_stalled')}")
    if obs.get("final_read_locked") != 0:
        errs.append(f"leaked read locks after drain: {obs.get('final_read_locked')}")

    stored = obs.get("stored_digests") or {}
    all_batches = obs.get("all_batch_keys") or []
    initial_submitted = set(obs.get("submitted_keys_after_7") or [])
    if len(all_batches) != 10:
        errs.append("missing batch key inventory")
    else:
        key_to_exp: dict[str, str] = {}
        for b in range(10):
            for idx, k in enumerate(all_batches[b]):
                key_to_exp[k] = expected_digest(seed, f"s1:b{b}:{idx}")
        # Every initially in-flight key must be stored with exact digest.
        for k in sorted(initial_submitted):
            exp = key_to_exp.get(k)
            if stored.get(k) != exp:
                errs.append(f"initial in-flight key {k} digest mismatch: got {stored.get(k)!r}, expected {exp!r}")
        # Any surviving queued key that reached L2 must also have an exact intact digest.
        surviving_stored = 0
        for k, exp in key_to_exp.items():
            if k not in initial_submitted and k in stored:
                surviving_stored += 1
                if stored[k] != exp:
                    errs.append(f"surviving queued key {k} digest mismatch")
        if surviving_stored < 4:
            errs.append(f"expected surviving waiting keys to reach L2 after unblock, only got {surviving_stored}")
    return errs


def check_s2(obs: dict[str, Any], seed: str) -> list[str]:
    errs: list[str] = []
    inflight_del = obs.get("inflight_before_del")
    sub_del = obs.get("submitted_before_del_count")
    if inflight_del not in (1, 2):
        errs.append(f"expected 1 or 2 in-flight tasks (budget=6 chunks, 4/batch), got {inflight_del}")
    if not isinstance(sub_del, int) or not (4 <= sub_del <= 8):
        errs.append(f"expected 4..8 submitted keys before deletion (budget=6 chunks), got {sub_del}")
    if obs.get("read_locked_before_del") != sub_del:
        errs.append(f"expected read_locked_before_del ({obs.get('read_locked_before_del')}) == submitted ({sub_del})")
    if obs.get("batch2_evictable") != [True, True, True, True]:
        errs.append(f"waiting batch 2 keys must be evictable, got {obs.get('batch2_evictable')}")
    if obs.get("deleted_cnt") != 4 or obs.get("skipped_cnt") != 0:
        errs.append(f"expected all 4 waiting keys deleted, got deleted={obs.get('deleted_cnt')} skipped={obs.get('skipped_cnt')}")

    batches = obs.get("batch_keys") or []
    submitted = set(obs.get("all_submitted_keys") or [])
    stored = obs.get("stored_digests") or {}
    if len(batches) != 3:
        errs.append("missing batch_keys")
    else:
        for b in (0, 1):
            for idx, k in enumerate(batches[b]):
                exp = expected_digest(seed, f"s2:b{b}:{idx}")
                if stored.get(k) != exp:
                    errs.append(f"batch {b} key {idx} missing or corrupt in L2")
        for k in batches[2]:
            if k in submitted or k in stored:
                errs.append(f"deleted waiting key {k} must never be submitted/stored to L2")

        reported_keys: set[str] = set()
        for ev in obs.get("read_failures") or []:
            if ev.get("during") == "l2_store" and ev.get("reason") == "not_found":
                reported_keys.update(ev.get("keys") or [])
        if set(batches[2]) != reported_keys:
            errs.append(
                f"expected L1_READ_FAILED(l2_store, not_found) for deleted waiting keys "
                f"{sorted(batches[2])}, got {sorted(reported_keys)}"
            )
    if obs.get("final_read_locked") != 0:
        errs.append(f"leaked read locks: {obs.get('final_read_locked')}")
    return errs


def check_s3(obs: dict[str, Any], seed: str) -> list[str]:
    errs: list[str] = []
    if obs.get("inflight_while_queued") != 1:
        errs.append(f"expected 1 in-flight task while batch1 queued, got {obs.get('inflight_while_queued')}")
    if obs.get("del_cnt") != 4 or obs.get("skip_cnt") != 0:
        errs.append(f"expected waiting batch1 deleted cleanly, got del={obs.get('del_cnt')} skip={obs.get('skip_cnt')}")
    stored = obs.get("stored_digests") or {}
    for idx, k in enumerate(obs.get("batch0_keys") or []):
        exp = expected_digest(seed, f"s3:b0:{idx}")
        if stored.get(k) != exp:
            errs.append(f"batch0 key {idx} digest mismatch")
    for idx, k in enumerate(obs.get("batch1_keys") or []):
        exp_v2 = expected_digest(seed, f"s3:b1_v2:{idx}")
        if stored.get(k) != exp_v2:
            errs.append(f"rewritten batch1 key {idx} did not store V2 digest (got {stored.get(k)!r}, expected {exp_v2!r})")
    if obs.get("final_read_locked") != 0:
        errs.append(f"leaked read locks: {obs.get('final_read_locked')}")
    return errs


def check_s4(obs: dict[str, Any], seed: str) -> list[str]:
    errs: list[str] = []
    pa = obs.get("part_a") or {}
    if pa.get("inflight_during_large") != 1:
        errs.append(f"part_a: oversized batch must go alone (1 in flight), got {pa.get('inflight_during_large')}")
    held_large = pa.get("held_keys_count_during_large")
    if not isinstance(held_large, int) or not (6 <= held_large <= 10):
        errs.append(f"part_a: expected 6..10 held keys for oversized batch (budget=6), got {held_large}")
    if pa.get("small_evictable") != [True, True, True, True]:
        errs.append(f"part_a: small batch waiting behind oversized batch must stay unlocked, got {pa.get('small_evictable')}")
    stored_a = pa.get("stored_digests") or {}
    for idx, k in enumerate(pa.get("large_keys") or []):
        if stored_a.get(k) != expected_digest(seed, f"s4a:large:{idx}"):
            errs.append(f"part_a: large key {idx} digest mismatch")
    for idx, k in enumerate(pa.get("small_keys") or []):
        if stored_a.get(k) != expected_digest(seed, f"s4a:small:{idx}"):
            errs.append(f"part_a: small key {idx} digest mismatch")
    if pa.get("final_read_locked") != 0:
        errs.append(f"part_a: leaked read locks: {pa.get('final_read_locked')}")

    pb = obs.get("part_b") or {}
    steps = pb.get("steps") or []
    if not (3 <= len(steps) <= 12):
        errs.append(f"part_b: expected 3..12 step snapshots (3 batches / 12 keys), got {len(steps)}")
    else:
        for i, st in enumerate(steps):
            if st.get("held_count") != 1 or st.get("submission_count") != i + 1:
                errs.append(f"part_b: step {i} expected held=1, subs={i+1}, got {st}")
            rl = st.get("read_locked_count")
            if not isinstance(rl, int) or not (1 <= rl <= 4):
                errs.append(f"part_b: step {i} expected 1..4 read-locked keys, got {rl}")
    stored_b = pb.get("stored_digests") or {}
    for b_idx, keys in enumerate(pb.get("batch_keys") or []):
        for idx, k in enumerate(keys):
            if stored_b.get(k) != expected_digest(seed, f"s4b:b{b_idx}:{idx}"):
                errs.append(f"part_b: batch {b_idx} key {idx} digest mismatch")
    if pb.get("final_read_locked") != 0:
        errs.append(f"part_b: leaked read locks: {pb.get('final_read_locked')}")
    return errs


def check_s5(obs: dict[str, Any], _seed: str) -> list[str]:
    errs: list[str] = []
    pa = obs.get("part_a") or {}
    if not pa.get("all_3_in_flight") or pa.get("noop_held") != 3:
        errs.append(f"part_a: noop eviction must allow all 3 batches in flight concurrently, got {pa}")
    if pa.get("final_read_locked") != 0:
        errs.append(f"part_a: leaked read locks: {pa.get('final_read_locked')}")

    pb = obs.get("part_b") or {}
    if pb.get("override_held") != 1:
        errs.append(f"part_b: per-L1 eviction override must cap in-flight to 1, got {pb.get('override_held')}")
    if pb.get("override_b1_evictable") != [True, True, True, True]:
        errs.append(f"part_b: waiting batch under per-L1 override must be unlocked, got {pb.get('override_b1_evictable')}")
    if pb.get("final_read_locked") != 0:
        errs.append(f"part_b: leaked read locks: {pb.get('final_read_locked')}")
    return errs


def check_s6(obs: dict[str, Any], seed: str) -> list[str]:
    errs: list[str] = []
    init = obs.get("initial") or {}
    if init != {"fast_held": 2, "slow_held": 2, "fast_subs": 2, "slow_subs": 2}:
        errs.append(f"expected 2 batches submitted to both adapters (counted once per L1 object), got {init}")
    after_fast = obs.get("after_fast_done") or {}
    if after_fast != {"fast_subs": 2, "slow_held": 2, "slow_subs": 2}:
        errs.append(f"batch 2 must still wait while slow adapter holds both batches, got {after_fast}")
    after_slow0 = obs.get("after_slow0") or {}
    if not after_slow0.get("batch2_submitted") or after_slow0.get("fast_subs") != 3 or after_slow0.get("slow_subs") != 3:
        errs.append(f"batch 2 must submit to both adapters once slow adapter finishes batch 0, got {after_slow0}")

    batches = obs.get("batch_keys") or []
    fast_stored = obs.get("fast_stored") or {}
    slow_stored = obs.get("slow_stored") or {}
    for b_idx, keys in enumerate(batches):
        for idx, k in enumerate(keys):
            exp = expected_digest(seed, f"s6:b{b_idx}:{idx}")
            if fast_stored.get(k) != exp:
                errs.append(f"fast adapter batch {b_idx} key {idx} digest mismatch")
            if slow_stored.get(k) != exp:
                errs.append(f"slow adapter batch {b_idx} key {idx} digest mismatch")
    if obs.get("final_read_locked") != 0:
        errs.append(f"leaked read locks: {obs.get('final_read_locked')}")
    return errs


def check_s7(obs: dict[str, Any], _seed: str) -> list[str]:
    errs: list[str] = []
    if obs.get("immediately_held") != 1:
        errs.append(f"expected 1 in-flight batch before TTL lapse, got {obs.get('immediately_held')}")
    if not obs.get("b1_submitted_after_lapse") or obs.get("held_after_lapse") != 2:
        errs.append(f"expected queued batch to submit once read_ttl_seconds lapsed, got {obs}")
    if obs.get("held_after_b2_b3") != 1:
        errs.append(
            f"late completion of lapsed task must not double-release budget "
            f"(expected 1 held after b2+b3, got {obs.get('held_after_b2_b3')})"
        )
    b3_ev = obs.get("b3_evictable_while_b2_held")
    if not isinstance(b3_ev, list) or not b3_ev or not all(b3_ev):
        errs.append(f"b3 must wait unlocked behind b2, got {b3_ev}")
    if obs.get("final_read_locked") != 0:
        errs.append(f"leaked read locks: {obs.get('final_read_locked')}")
    return errs


def check_s8(obs: dict[str, Any], seed: str) -> list[str]:
    errs: list[str] = []
    if obs.get("held_before_fail") != 1:
        errs.append(f"expected 1 held task before failure, got {obs.get('held_before_fail')}")
    if not obs.get("b1_submitted_after_fail"):
        errs.append("queued b1 did not submit after b0 failed at L2")
    if obs.get("b0_evictable_after_fail") != [True, True, True, True]:
        errs.append(f"b0 read locks leaked after L2 failure: {obs.get('b0_evictable_after_fail')}")
    if obs.get("b2_evictable_after_exc") != [True, True, True, True]:
        errs.append(f"b2 read locks leaked after submit_store_task exception: {obs.get('b2_evictable_after_exc')}")
    if not obs.get("b3_stored"):
        errs.append("b3 failed to store after submit_store_task exception on b2")
    stored = obs.get("stored_digests") or {}
    for idx, k in enumerate(obs.get("b1_keys") or []):
        if stored.get(k) != expected_digest(seed, f"s8:b1:{idx}"):
            errs.append(f"b1 key {idx} digest mismatch")
    for idx, k in enumerate(obs.get("b3_keys") or []):
        if stored.get(k) != expected_digest(seed, f"s8:b3:{idx}"):
            errs.append(f"b3 key {idx} digest mismatch")
    if obs.get("final_read_locked") != 0:
        errs.append(f"leaked read locks: {obs.get('final_read_locked')}")
    return errs


def check_s9(obs: dict[str, Any], _seed: str) -> list[str]:
    errs: list[str] = []
    if obs.get("held_before_close") != 1:
        errs.append(f"expected 1 held batch before close, got {obs.get('held_before_close')}")
    rl = obs.get("read_locked_before_close")
    if not isinstance(rl, int) or not (1 <= rl <= 4):
        errs.append(f"expected 1..4 read-locked keys before close, got {rl}")
    b0 = set(obs.get("batch0_keys") or [])
    submitted = set(obs.get("submitted_keys") or [])
    released = set(obs.get("read_finished_on_close") or [])
    if not submitted or not submitted.issubset(b0):
        errs.append(f"waiting batches must not be submitted on close: submitted={sorted(submitted)} vs b0={sorted(b0)}")
    if not submitted.issubset(released):
        errs.append(f"in-flight batch0 read locks were not released on close: released={sorted(released)} vs submitted={sorted(submitted)}")
    return errs


def check_s10(obs: dict[str, Any], seed: str) -> list[str]:
    errs: list[str] = []
    if not obs.get("all_stored"):
        errs.append("built-in MockL2Adapter failed to store all 3 batches under backpressure")
    if obs.get("del_cnt") != 4 or obs.get("skip_cnt") != 0:
        errs.append(f"failed to delete stored batch1 from L1 before prefetch: del={obs.get('del_cnt')} skip={obs.get('skip_cnt')}")
    if not obs.get("prefetch_ready") or obs.get("l2_hit_count") != 4:
        errs.append(f"prefetch from MockL2Adapter failed: ready={obs.get('prefetch_ready')} l2_hits={obs.get('l2_hit_count')}")
    prefetched = obs.get("prefetched_digests") or {}
    for idx, k in enumerate(obs.get("batch1_keys") or []):
        exp = expected_digest(seed, f"s10:b1:{idx}")
        if prefetched.get(k) != exp:
            errs.append(f"prefetched batch1 key {idx} digest mismatch: got {prefetched.get(k)!r}, expected {exp!r}")
    if obs.get("final_read_locked") != 0:
        errs.append(f"leaked read locks after prefetch roundtrip: {obs.get('final_read_locked')}")
    return errs


SCENARIO_CHECKERS = {
    "s1_budget_and_eviction": check_s1,
    "s2_waiting_deletion_event": check_s2,
    "s3_delete_and_rewrite": check_s3,
    "s4_oversized_and_ratio_one": check_s4,
    "s5_noop_and_per_l1_eviction": check_s5,
    "s6_multi_adapter_counts_once": check_s6,
    "s7_ttl_lapse_and_no_double_release": check_s7,
    "s8_failures_and_submit_exception": check_s8,
    "s9_close_releases_locks": check_s9,
    "s10_mock_l2_prefetch_roundtrip": check_s10,
}


def write_report(log_dir: Path, report: dict[str, Any]) -> None:
    report_path = log_dir / "report.json"
    fd, tmp_name = tempfile.mkstemp(prefix=".report.", dir=log_dir)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
            handle.flush()
            os.fchmod(handle.fileno(), 0o644)
            os.fsync(handle.fileno())
        os.replace(tmp_name, report_path)
    finally:
        Path(tmp_name).unlink(missing_ok=True)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo", required=True)
    parser.add_argument("--log-dir", required=True)
    parser.add_argument("--agent-user", default="agent")
    args = parser.parse_args()

    repo = Path(args.repo).resolve()
    log_dir = Path(args.log_dir).resolve()
    reward_path = log_dir / "reward.txt"
    reward = 0
    report: dict[str, Any] = {
        "reward": 0,
        "checks": {},
        "errors": [],
    }

    try:
        agent_uid = pwd.getpwnam(args.agent_user).pw_uid
        cleanup_start = verifier_lib.terminate_agent_processes(agent_uid, max_rounds=100)
        report["cleanup_start"] = cleanup_start

        verifier_lib.sanitize_verifier_log_dir(log_dir)
        verifier_lib.write_reward_atomic(reward_path, 0)

        with tempfile.TemporaryDirectory(prefix="lmcache-snap-") as raw_snap, \
             tempfile.TemporaryDirectory(prefix="lmcache-worker-") as raw_worker_stage:
            snap_root = Path(raw_snap)
            snap_root.chmod(0o755)
            snap_pkg = snap_root / "lmcache"
            copy_report = verifier_lib.copy_tree_nofollow(
                repo / "lmcache",
                snap_pkg,
                strict=False,
            )
            unexpected_rejected = [
                entry
                for entry in copy_report["rejected_entries"]
                if (entry["path"], entry["reason"]) not in ALLOWED_REJECTED_ENTRIES
            ]
            if unexpected_rejected:
                raise RuntimeError(f"unsafe candidate files rejected in snapshot: {unexpected_rejected}")
            report["snapshot"] = {
                "files_copied": copy_report["files_copied"],
                "dirs_created": copy_report["dirs_created"],
                "rejected_entries": copy_report["rejected_entries"],
            }

            # Stage worker.py in a root-owned 0755 dir so uid=65534 can read it while /tests stays 0700.
            worker_stage = Path(raw_worker_stage)
            worker_stage.chmod(0o755)
            staged_worker = worker_stage / "worker.py"
            shutil.copyfile(THIS_DIR / "worker.py", staged_worker)
            os.chown(staged_worker, 0, 0)
            os.chmod(staged_worker, 0o444)

            seed = secrets.token_hex(16)
            base_chunk_id = 100000 + secrets.randbelow(500000)
            model_name = f"verify_model_{secrets.token_hex(4)}"
            challenge = {
                "seed": seed,
                "base_chunk_id": base_chunk_id,
                "model_name": model_name,
            }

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
                errs = checker(scenarios_obs[name], seed)
                passed = len(errs) == 0
                report["checks"][name] = {"passed": passed, "errors": errs}
                if not passed:
                    all_passed = False

            cleanup_end = verifier_lib.terminate_agent_processes(agent_uid, max_rounds=100)
            report["cleanup_end"] = cleanup_end

            if all_passed and len(report["checks"]) == len(SCENARIO_CHECKERS):
                reward = 1

            # Restore writable perms on snap_pkg dirs before TemporaryDirectory cleanup.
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
        verifier_lib.write_reward_atomic(reward_path, reward)

    # Print concise summary to stdout for Harbor logs.
    for name, info in sorted(report.get("checks", {}).items()):
        status = "PASS" if info["passed"] else "FAIL"
        print(f"[{status}] {name}" + ("" if info["passed"] else f": {info['errors']}"))
    if report.get("errors"):
        print("VERIFIER ERRORS:", report["errors"])
    print(f"FINAL REWARD: {reward}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
