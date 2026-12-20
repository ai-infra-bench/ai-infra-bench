#!/usr/bin/env python3
"""Trusted root-side grader for lmcache-p2p-peer-circuit-breaker.

Never imports candidate code or third-party packages. Snapshots the candidate's
lmcache package into a root-owned read-only tree, runs worker.py as uid=65534
with randomized per-run inputs, independently checks every behavioral invariant
and cryptographic KV tensor digest, and atomically writes binary 0/1 rewards.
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

CHUNK_BYTES = 2 * 8 * 8 * 128 * 2  # 32768 bytes

# The only benign upstream symlink inside lmcache/ at base_commit.
ALLOWED_REJECTED_ENTRIES = {
    ("v1/distributed/bitmap_ops/README.md", "symlink"),
}


def expected_digest(seed: str, tag: str, num_bytes: int = CHUNK_BYTES) -> str:
    block = hashlib.sha256(f"{seed}:{tag}".encode("utf-8")).digest()
    repeats = (num_bytes + len(block) - 1) // len(block)
    buf = (block * repeats)[:num_bytes]
    return hashlib.sha256(buf).hexdigest()


def check_s1(obs: dict[str, Any], seed: str, base_chunk_id: int) -> list[str]:
    errs: list[str] = []
    # S1a: down peer lookup fails fast and does not queue.
    if not obs.get("down_lookup_is_unavailable"):
        errs.append(
            f"down-peer lookup must raise MPServerUnavailableError, got "
            f"type={obs.get('down_lookup_exc_type')} code={obs.get('down_lookup_exc_code')}"
        )
    down_elapsed = obs.get("down_lookup_elapsed_s")
    if not isinstance(down_elapsed, (int, float)) or down_elapsed > 1.8:
        errs.append(f"down-peer lookup did not fail fast: elapsed={down_elapsed}s")
    if obs.get("queued_lookups_after_restart") != 0:
        errs.append(
            f"down-peer lookup queued and delivered on restart: "
            f"received={obs.get('queued_lookups_after_restart')}"
        )

    # S1b: query keeps wait_for_ready=True across transient disconnect.
    if obs.get("query_finished_while_down") is not False:
        errs.append(
            f"query failed/finished prematurely while peer was down: "
            f"{obs.get('query_finished_while_down')}"
        )
    if obs.get("query_recovered_ok") is not True:
        errs.append(
            f"query failed to recover when peer started: {obs.get('query_recovered_exc')}"
        )
    expected_offset = 4096 * (1 + (base_chunk_id % 13))
    if obs.get("query_recovered_addrs") != [[expected_offset, CHUNK_BYTES]]:
        errs.append(
            f"unexpected recovered query addresses: {obs.get('query_recovered_addrs')}, "
            f"expected [[{expected_offset}, {CHUNK_BYTES}]]"
        )

    # S1c: frozen peer lookup fails at ~3 s RPC deadline with DEADLINE_EXCEEDED.
    if not obs.get("frozen_lookup_is_request_err") or obs.get("frozen_lookup_exc_code") != "DEADLINE_EXCEEDED":
        errs.append(
            f"frozen-peer lookup must fail with MPRequestError(DEADLINE_EXCEEDED), got "
            f"type={obs.get('frozen_lookup_exc_type')} code={obs.get('frozen_lookup_exc_code')}"
        )
    frozen_elapsed = obs.get("frozen_lookup_elapsed_s")
    if not isinstance(frozen_elapsed, (int, float)) or frozen_elapsed < 1.5 or frozen_elapsed > 6.5:
        errs.append(
            f"frozen-peer lookup deadline out of expected ~3s range: elapsed={frozen_elapsed}s"
        )
    return errs


def check_s2(obs: dict[str, Any], seed: str, base_chunk_id: int) -> list[str]:
    errs: list[str] = []
    if obs.get("initial_healthy") is not True:
        errs.append(f"expected initial_healthy=True, got {obs.get('initial_healthy')}")
    if obs.get("initial_hit_count") != 1 or obs.get("initial_load_hits") != 1:
        errs.append(
            f"initial healthy lookup/load failed: hit={obs.get('initial_hit_count')} "
            f"load={obs.get('initial_load_hits')}"
        )
    if obs.get("initial_k0_digest") != expected_digest(seed, "s2:k0"):
        errs.append("initial k0 KV digest mismatch")
    if obs.get("initial_peer_read_locked") != 0:
        errs.append(
            f"peer read lock not released after initial unlock: {obs.get('initial_peer_read_locked')}"
        )

    if obs.get("trip_popcount") != 0:
        errs.append(f"down-peer lookup must return 0 hits, got {obs.get('trip_popcount')}")
    trip_elapsed = obs.get("trip_elapsed_s")
    if not isinstance(trip_elapsed, (int, float)) or trip_elapsed > 2.5:
        errs.append(f"down-peer trip stalled instead of failing fast: {trip_elapsed}s")
    if obs.get("unhealthy_after_down") is not False:
        errs.append(
            f"adapter must report is_healthy=False after down-peer failure, got {obs.get('unhealthy_after_down')}"
        )

    if obs.get("skip_immediate_fd_signals") != 10:
        errs.append(
            f"expected all 10 skipped lookups to signal lookup_fd immediately, "
            f"got {obs.get('skip_immediate_fd_signals')}"
        )
    if obs.get("skip_popcounts") != [0] * 10:
        errs.append(f"skipped lookups must return 0-hit bitmaps, got {obs.get('skip_popcounts')}")
    skip_elapsed = obs.get("skip_batch_elapsed_s")
    if not isinstance(skip_elapsed, (int, float)) or skip_elapsed > 1.5:
        errs.append(f"skipped lookup batch was too slow: {skip_elapsed}s")
    if obs.get("unhealthy_after_skips") is not False:
        errs.append("adapter flipped healthy while peer was still down")

    if obs.get("recovered") is not True or obs.get("healthy_after_recovery") is not True:
        errs.append(
            f"adapter failed to recover after peer restarted: recovered={obs.get('recovered')} "
            f"healthy={obs.get('healthy_after_recovery')}"
        )
    rec_counts = obs.get("peer_counts_at_recovery") or {}
    if rec_counts.get("non_empty_lookups") != 0:
        errs.append(
            f"key-bearing lookup leaked to peer before recovery: {rec_counts}"
        )
    if (rec_counts.get("empty_probes") or 0) < 1:
        errs.append(f"expected >=1 empty probe on restarted peer, got {rec_counts}")
    if obs.get("peer_read_locked_at_recovery") != 0:
        errs.append(
            f"probe left read locks on real peer L1: {obs.get('peer_read_locked_at_recovery')}"
        )

    if obs.get("post_recovery_hit_count") != 2:
        errs.append(
            f"expected 2 hits after peer recovery, got {obs.get('post_recovery_hit_count')}"
        )
    if obs.get("post_recovery_k1_digest") != expected_digest(seed, "s2:k1"):
        errs.append("post-recovery k1 KV digest mismatch")
    if obs.get("post_recovery_peer_read_locked") != 0:
        errs.append(
            f"peer read lock leaked after post-recovery unlock: "
            f"{obs.get('post_recovery_peer_read_locked')}"
        )
    return errs


def check_s3(obs: dict[str, Any], seed: str, base_chunk_id: int) -> list[str]:
    errs: list[str] = []
    if obs.get("baseline_hit") != 1 or obs.get("baseline_healthy") is not True:
        errs.append(
            f"s3 baseline failed: hit={obs.get('baseline_hit')} healthy={obs.get('baseline_healthy')}"
        )
    if obs.get("freeze_trip_popcount") != 0:
        errs.append(f"frozen trip must return 0 hits, got {obs.get('freeze_trip_popcount')}")
    trip_elapsed = obs.get("freeze_trip_elapsed_s")
    if not isinstance(trip_elapsed, (int, float)) or trip_elapsed > 7.5:
        errs.append(f"frozen peer trip waited too long (expected ~3s): {trip_elapsed}s")
    if obs.get("unhealthy_after_freeze") is not False:
        errs.append(
            f"frozen peer must mark is_healthy=False, got {obs.get('unhealthy_after_freeze')}"
        )

    if obs.get("phase1_fd_ready") != 12:
        errs.append(
            f"expected all 12 skipped lookups in phase1 to signal lookup_fd immediately, "
            f"got {obs.get('phase1_fd_ready')}"
        )
    if obs.get("phase1_popcounts") != [0] * 12:
        errs.append(f"phase1 skipped lookups must return 0-hit bitmaps, got {obs.get('phase1_popcounts')}")
    if obs.get("phase1_healthy") is not False:
        errs.append("peer flipped healthy during phase1 while still frozen")

    p1_counts = obs.get("phase1_counts") or {}
    if p1_counts.get("non_empty_lookups") != 0:
        errs.append(f"key-bearing lookups sent to frozen unhealthy peer: {p1_counts}")
    if p1_counts.get("empty_probes") != 1:
        errs.append(
            f"expected exactly 1 single-flight probe during phase1 burst, got {p1_counts}"
        )
    if p1_counts.get("max_concurrent_probes") != 1:
        errs.append(
            f"expected max_concurrent_probes==1, got {p1_counts}"
        )

    if obs.get("probe1_ended") is not True:
        errs.append("first probe did not terminate at RPC deadline against frozen peer")
    if obs.get("healthy_after_failed_probe1") is not False:
        errs.append(
            f"failed probe must NOT clear unhealthy state, got {obs.get('healthy_after_failed_probe1')}"
        )

    if obs.get("probe2_seen") is not True:
        errs.append("no second probe was sent after first probe failed (permanent ban?)")
    p2_counts = obs.get("phase2_counts") or {}
    if p2_counts.get("non_empty_lookups") != 0:
        errs.append(f"key-bearing lookups sent during phase2 while frozen: {p2_counts}")
    if p2_counts.get("empty_probes") != 2:
        errs.append(f"expected exactly 2 total probes after phase2 re-probe, got {p2_counts}")
    if p2_counts.get("max_concurrent_probes") != 1:
        errs.append(f"concurrent probes exceeded 1 during phase2: {p2_counts}")
    if obs.get("phase2_healthy") is not False:
        errs.append("peer flipped healthy during phase2 while still frozen")

    if obs.get("thaw_recovered") is not True or obs.get("healthy_after_thaw") is not True:
        errs.append(
            f"peer failed to recover after thaw: recovered={obs.get('thaw_recovered')} "
            f"healthy={obs.get('healthy_after_thaw')}"
        )
    if obs.get("post_thaw_hit") != 1:
        errs.append(f"post-thaw lookup failed to hit: {obs.get('post_thaw_hit')}")
    return errs


def check_s4(obs: dict[str, Any], seed: str, base_chunk_id: int) -> list[str]:
    errs: list[str] = []
    if obs.get("internal_err_popcount") != 0:
        errs.append(
            f"INTERNAL server error should return 0-hit miss, got {obs.get('internal_err_popcount')}"
        )
    if obs.get("healthy_after_internal_err") is not True:
        errs.append(
            f"INTERNAL server error must NOT mark peer unhealthy, got {obs.get('healthy_after_internal_err')}"
        )
    if obs.get("after_internal_next_hit") != 1:
        errs.append(
            f"lookup after INTERNAL server error was skipped or failed: {obs.get('after_internal_next_hit')}"
        )
    s4a_counts = obs.get("s4a_counts") or {}
    if s4a_counts.get("empty_probes") != 0:
        errs.append(f"INTERNAL server error must not trigger probe: {s4a_counts}")
    if s4a_counts.get("non_empty_lookups") != 2:
        errs.append(f"expected 2 direct lookups in S4a, got {s4a_counts}")

    if obs.get("healthy_after_close_inflight") is not True:
        errs.append(
            f"closing adapter with in-flight lookup must NOT mark peer unhealthy, "
            f"got {obs.get('healthy_after_close_inflight')}"
        )
    return errs


def check_s5(obs: dict[str, Any], seed: str, base_chunk_id: int) -> list[str]:
    errs: list[str] = []
    if obs.get("first_prefetch_hits") != 1:
        errs.append(f"first multi-peer prefetch failed: hits={obs.get('first_prefetch_hits')}")
    if obs.get("bad_healthy_after_first") is not False:
        errs.append(f"bad peer did not trip unhealthy: {obs.get('bad_healthy_after_first')}")
    if obs.get("good_healthy_after_first") is not True:
        errs.append(f"good peer falsely marked unhealthy: {obs.get('good_healthy_after_first')}")

    if obs.get("subsequent_hits") != [1, 1, 1]:
        errs.append(f"subsequent prefetches did not hit healthy peer: {obs.get('subsequent_hits')}")
    sub_elapsed = obs.get("subsequent_elapsed_s") or []
    if len(sub_elapsed) != 3 or any(e > 1.5 for e in sub_elapsed) or sum(sub_elapsed) > 2.5:
        errs.append(
            f"subsequent prefetches stalled behind tripped peer: elapsed={sub_elapsed}s"
        )
    if obs.get("bad_non_empty_during_subsequent") != 0:
        errs.append(
            f"tripped peer received key-bearing lookups during subsequent prefetches: "
            f"{obs.get('bad_non_empty_during_subsequent')}"
        )
    if obs.get("bad_healthy_final") is not False or obs.get("good_healthy_final") is not True:
        errs.append(
            f"final health state mismatch: bad={obs.get('bad_healthy_final')} "
            f"good={obs.get('good_healthy_final')}"
        )
    if obs.get("good_peer_read_locked_final") != 0:
        errs.append(
            f"healthy peer leaked read locks: {obs.get('good_peer_read_locked_final')}"
        )

    digests = obs.get("digests") or {}
    for i in range(4):
        exp = expected_digest(seed, f"s5:k{i}")
        if digests.get(f"k{i}") != exp:
            errs.append(f"s5 k{i} KV digest mismatch: got {digests.get(f'k{i}')!r}")
    return errs


def check_s6(obs: dict[str, Any], seed: str, base_chunk_id: int) -> list[str]:
    errs: list[str] = []
    if obs.get("initial_healthy") is not True:
        errs.append("borrowing adapter initial_healthy must be True")
    if obs.get("trip_popcount") != 0:
        errs.append(f"borrowing adapter down trip must return 0 hits, got {obs.get('trip_popcount')}")
    if obs.get("unhealthy_after_down") is not False:
        errs.append(
            f"borrowing adapter did not inherit unhealthy marking: {obs.get('unhealthy_after_down')}"
        )
    if obs.get("skip_fd_ready") is not True or obs.get("skip_popcount") != 0:
        errs.append(
            f"borrowing adapter did not skip with immediate fd signal: "
            f"fd_ready={obs.get('skip_fd_ready')} popcount={obs.get('skip_popcount')}"
        )
    if obs.get("recovered") is not True or obs.get("healthy_after_recovery") is not True:
        errs.append(
            f"borrowing adapter failed to recover via probe: recovered={obs.get('recovered')} "
            f"healthy={obs.get('healthy_after_recovery')}"
        )
    counts = obs.get("counts_at_recovery") or {}
    if counts.get("non_empty_lookups") != 0 or (counts.get("empty_probes") or 0) < 1:
        errs.append(f"borrowing adapter unexpected recovery RPC counts: {counts}")
    if obs.get("post_recovery_hit") != 1:
        errs.append(f"borrowing adapter post-recovery lookup failed: {obs.get('post_recovery_hit')}")
    return errs


SCENARIO_CHECKERS = {
    "s1_rpc_semantics": check_s1,
    "s2_down_peer_and_recovery": check_s2,
    "s3_frozen_singleflight_and_reprobe": check_s3,
    "s4_non_unreachable_and_close": check_s4,
    "s5_multi_peer_isolation": check_s5,
    "s6_borrowing_adapter_inherits": check_s6,
}


def write_report(log_dir: Path, report: dict[str, Any]) -> None:
    report_path = log_dir / "verification-report.json"
    report_path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    os.chmod(report_path, 0o644)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo", required=True)
    parser.add_argument("--log-dir", required=True)
    parser.add_argument("--agent-user", default="agent")
    args = parser.parse_args()

    repo = Path(args.repo)
    log_dir = Path(args.log_dir)
    reward_path = log_dir / "reward.txt"
    reward = 0
    report: dict[str, Any] = {"reward": 0, "checks": {}, "errors": []}

    try:
        verifier_lib.sanitize_verifier_log_dir(log_dir)
        agent_uid = pwd.getpwnam(args.agent_user).pw_uid
        cleanup_start = verifier_lib.terminate_agent_processes(
            agent_uid, max_rounds=100
        )
        report["cleanup_start"] = cleanup_start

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
                raise RuntimeError(
                    f"unsafe candidate files rejected in snapshot: {unexpected_rejected}"
                )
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
            model_name = f"verify_p2p_{secrets.token_hex(4)}"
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
                timeout_sec=180,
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
                errs = checker(scenarios_obs[name], seed, base_chunk_id)
                passed = len(errs) == 0
                report["checks"][name] = {"passed": passed, "errors": errs}
                if not passed:
                    all_passed = False

            cleanup_end = verifier_lib.terminate_agent_processes(
                agent_uid, max_rounds=100
            )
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
