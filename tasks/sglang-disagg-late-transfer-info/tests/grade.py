#!/usr/bin/env python3
"""Trusted root verifier for sglang-disagg-late-transfer-info.

Snapshots the candidate workspace safely (O_NOFOLLOW), runs the unprivileged
observation worker under setpriv + env -i + python3 -I, and grades all
behavioral invariants in the trusted parent process before publishing binary
0/1 rewards atomically.
"""

from __future__ import annotations

import argparse
import json
import random
import shutil
import sys
import tempfile
from pathlib import Path
from typing import Any

TESTS_DIR = Path(__file__).resolve().parent
if str(TESTS_DIR) not in sys.path:
    sys.path.insert(0, str(TESTS_DIR))

from verifier_lib import (
    copy_tree_nofollow,
    run_unprivileged_observation_worker,
    write_reward_atomic,
)

BACKENDS = ("mooncake", "nixl", "mori")
MAX_PROBE_DELTA_BYTES = 1_500_000  # 1.5 MB ceiling over 50k rooms (~3-5 MB if unbounded)


def _check_completed(res: dict[str, Any], label: str, failures: list[str]) -> dict[str, Any] | None:
    if not isinstance(res, dict):
        failures.append(f"{label}: invalid observation structure")
        return None
    if res.get("timed_out"):
        failures.append(f"{label}: timed out (likely lock deadlock)")
        return None
    if res.get("error"):
        failures.append(f"{label}: raised {res['error']}")
        return None
    if not res.get("completed"):
        failures.append(f"{label}: did not complete")
        return None
    return res.get("value")


def _assert_absent(snap: dict[str, Any], label: str, failures: list[str]) -> None:
    if snap.get("in_status"):
        failures.append(f"{label}: room resurrected in request_status ({snap.get('status')})")
    if snap.get("in_transfer_infos"):
        failures.append(f"{label}: room resurrected in transfer_infos ({snap.get('transfer_info_peers')})")
    if snap.get("in_prefix_len"):
        failures.append(f"{label}: room resurrected in req_to_decode_prefix_len ({snap.get('prefix_len')})")


def grade_observations(obs: dict[str, Any], cfg: dict[str, Any]) -> list[str]:
    failures: list[str] = []
    kvpoll = obs.get("kvpoll") or {}
    waiting = kvpoll.get("WaitingForInput")
    bootstrapping = kvpoll.get("Bootstrapping")
    success = kvpoll.get("Success")
    if None in (waiting, bootstrapping, success):
        return ["missing KVPoll enum values in observations"]

    peer_a = cfg["peer_a"]
    peer_b = cfg["peer_b"]
    new_prefix = cfg["new_prefix_len"]

    # 1. Late single-peer dropped across all backends
    for backend in BACKENDS:
        val = _check_completed(
            (obs.get("late_single_peer") or {}).get(backend),
            f"late_single_peer[{backend}]",
            failures,
        )
        if val is not None:
            _assert_absent(val, f"late_single_peer[{backend}]", failures)

    # 2. Late multi-peer fan-in leaves no partial info
    for backend in BACKENDS:
        val = _check_completed(
            (obs.get("late_multi_peer_fanin") or {}).get(backend),
            f"late_multi_peer_fanin[{backend}]",
            failures,
        )
        if val is not None:
            _assert_absent(val["after_first"], f"late_multi_peer_fanin[{backend}].first", failures)
            _assert_absent(val["after_second"], f"late_multi_peer_fanin[{backend}].second", failures)
            if val.get("transfer_infos_len") != 0:
                failures.append(
                    f"late_multi_peer_fanin[{backend}]: leftover transfer_infos entries ({val.get('transfer_infos_len')})"
                )

    # 3. PPConsensusStore 2-rank replication
    pp_val = _check_completed(
        obs.get("pp_consensus_no_resurrection"),
        "pp_consensus_no_resurrection",
        failures,
    )
    if pp_val is not None:
        if pp_val.get("before_clear") != [success, success]:
            failures.append(f"pp_consensus: unexpected initial state {pp_val.get('before_clear')}")
        if pp_val.get("after_clear") != [success, None]:
            failures.append(f"pp_consensus: unexpected post-clear state {pp_val.get('after_clear')}")
        if pp_val.get("after_late") != [success, None]:
            failures.append(f"pp_consensus: late TransferInfo resurrected PP state: {pp_val.get('after_late')}")
        if pp_val.get("in_transfer_infos") or pp_val.get("in_prefix_len"):
            failures.append("pp_consensus: late TransferInfo left local transfer_infos or prefix_len")

    # 4. Legitimate pre-sender arrival (None -> WaitingForInput)
    for backend in BACKENDS:
        val = _check_completed(
            (obs.get("presender_arrival") or {}).get(backend),
            f"presender_arrival[{backend}]",
            failures,
        )
        if val is not None:
            for stage in ("before_sender", "after_sender"):
                snap = val[stage]
                if snap.get("status") != waiting:
                    failures.append(
                        f"presender_arrival[{backend}].{stage}: expected WaitingForInput ({waiting}), got {snap.get('status')}"
                    )
                if snap.get("transfer_info_peers") != [peer_a]:
                    failures.append(
                        f"presender_arrival[{backend}].{stage}: expected peer {[peer_a]}, got {snap.get('transfer_info_peers')}"
                    )
                if snap.get("prefix_len") != new_prefix:
                    failures.append(
                        f"presender_arrival[{backend}].{stage}: expected prefix_len {new_prefix}, got {snap.get('prefix_len')}"
                    )

    # 5. Explicit room reuse via update_status(room, Bootstrapping)
    for backend in BACKENDS:
        val = _check_completed(
            (obs.get("room_reuse_bootstrapping") or {}).get(backend),
            f"room_reuse_bootstrapping[{backend}]",
            failures,
        )
        if val is not None:
            _assert_absent(val["after_stale"], f"room_reuse[{backend}].after_stale", failures)
            if val["after_reopen"].get("status") != bootstrapping:
                failures.append(
                    f"room_reuse[{backend}].after_reopen: expected Bootstrapping ({bootstrapping}), got {val['after_reopen'].get('status')}"
                )
            fresh = val["after_fresh"]
            if fresh.get("status") != waiting:
                failures.append(
                    f"room_reuse[{backend}].after_fresh: expected WaitingForInput ({waiting}), got {fresh.get('status')}"
                )
            if fresh.get("transfer_info_peers") != [peer_b]:
                failures.append(
                    f"room_reuse[{backend}].after_fresh: expected peer {[peer_b]}, got {fresh.get('transfer_info_peers')}"
                )
            if fresh.get("prefix_len") != new_prefix:
                failures.append(
                    f"room_reuse[{backend}].after_fresh: expected prefix_len {new_prefix}, got {fresh.get('prefix_len')}"
                )

    # 6. Mooncake pp_local_result_last_stage_layers vote ordering
    pp_order = _check_completed(
        obs.get("mooncake_pp_local_result_order"),
        "mooncake_pp_local_result_order",
        failures,
    )
    if pp_order is not None:
        expected_writes = [
            [pp_order["expected_vote_key"], 1],
            [pp_order["room"], waiting],
        ]
        if pp_order.get("writes") != expected_writes:
            failures.append(
                f"mooncake_pp_local_result_order: expected {expected_writes}, got {pp_order.get('writes')}"
            )

    # 7. Held sends released without deadlock on TransferInfo arrival
    for idx, backend in enumerate(BACKENDS):
        room = cfg["base_room"] + 130 + idx
        val = _check_completed(
            (obs.get("held_sends_released") or {}).get(backend),
            f"held_sends_released[{backend}]",
            failures,
        )
        if val is not None:
            if not val.get("held"):
                failures.append(f"held_sends_released[{backend}]: send was not held during Bootstrapping")
            if val.get("queued_before") != []:
                failures.append(f"held_sends_released[{backend}]: send queued prematurely: {val.get('queued_before')}")
            if val.get("queued_after") != [room]:
                failures.append(f"held_sends_released[{backend}]: expected queued {[room]}, got {val.get('queued_after')}")
            if val["snap"].get("status") != waiting:
                failures.append(f"held_sends_released[{backend}]: expected WaitingForInput, got {val['snap'].get('status')}")

    # 8. Bounded memory & recent-room retention
    bm = _check_completed(obs.get("bounded_memory"), "bounded_memory", failures)
    if bm is not None:
        _assert_absent(bm["sentinel_snap"], "bounded_memory.recent_retention", failures)
        _assert_absent(bm["latest_snap"], "bounded_memory.latest_protected", failures)
        delta_bytes = bm.get("delta_bytes")
        if not isinstance(delta_bytes, int) or delta_bytes > MAX_PROBE_DELTA_BYTES:
            failures.append(
                f"bounded_memory: unbounded closed-room growth detected (delta_bytes={delta_bytes}, max={MAX_PROBE_DELTA_BYTES})"
            )

    # 9. Multi-threaded race stress across all backends
    for backend in BACKENDS:
        val = _check_completed(
            (obs.get("concurrency_stress") or {}).get(backend),
            f"concurrency_stress[{backend}]",
            failures,
        )
        if val is not None:
            if val.get("alive_threads", 1) != 0:
                failures.append(f"concurrency_stress[{backend}]: {val.get('alive_threads')} thread(s) hung/deadlocked")
            if val.get("errors"):
                failures.append(f"concurrency_stress[{backend}]: errors={val.get('errors')[:3]}")
            if (
                val.get("remaining_status") != 0
                or val.get("remaining_transfer_infos") != 0
                or val.get("remaining_prefix_len") != 0
            ):
                failures.append(
                    f"concurrency_stress[{backend}]: orphan state left behind "
                    f"(status={val.get('remaining_status')}, "
                    f"transfer_infos={val.get('remaining_transfer_infos')}, "
                    f"prefix_len={val.get('remaining_prefix_len')})"
                )

    return failures


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo", required=True, type=Path)
    parser.add_argument("--worker", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()

    reward_txt = args.output / "reward.txt"
    write_reward_atomic(reward_txt, 0)

    rng = random.SystemRandom()
    params = {
        "base_room": rng.randint(10_000, 90_000),
        "dst_port": rng.randint(10_000, 29_000),
        "old_prefix_len": rng.randint(4, 32),
        "new_prefix_len": rng.randint(64, 256),
        "peer_a": f"peer-a-{rng.randint(1000, 9999)}",
        "peer_b": f"peer-b-{rng.randint(1000, 9999)}",
    }

    tmp_root = Path(tempfile.mkdtemp(prefix="sglang-verify-"))
    os.chmod(tmp_root, 0o755)
    try:
        # Snapshot only the candidate python/ package tree safely with O_NOFOLLOW
        snapshot_dir = tmp_root / "candidate_python"
        copy_tree_nofollow(args.repo / "python", snapshot_dir)

        worker_result = run_unprivileged_observation_worker(
            worker_script=args.worker,
            candidate_snapshot_dir=snapshot_dir,
            input_payload={"params": params},
            timeout_sec=120,
            required_keys=(
                "run_nonce",
                "kvpoll",
                "late_single_peer",
                "late_multi_peer_fanin",
                "pp_consensus_no_resurrection",
                "presender_arrival",
                "room_reuse_bootstrapping",
                "mooncake_pp_local_result_order",
                "held_sends_released",
                "bounded_memory",
                "concurrency_stress",
            ),
        )
        observations = worker_result["observations"]
        failures = grade_observations(observations, params)
        report = {
            "passed": len(failures) == 0,
            "failure_count": len(failures),
            "failures": failures,
        }
        (args.output / "verification-summary.json").write_text(
            json.dumps(report, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        if failures:
            print("VERIFICATION FAILED:", file=sys.stderr)
            for item in failures:
                print(f"  - {item}", file=sys.stderr)
            write_reward_atomic(reward_txt, 0)
            return 0

        print("VERIFICATION PASSED: all 9 behavioral scenarios succeeded across Mooncake, NIXL, and Mori.")
        write_reward_atomic(reward_txt, 1)
        return 0
    except Exception as exc:
        print(f"VERIFICATION ERROR: {type(exc).__name__}: {exc}", file=sys.stderr)
        write_reward_atomic(reward_txt, 0)
        return 0
    finally:
        # Restore writable perms before removing the read-only snapshot tree.
        for path in [tmp_root, *tmp_root.rglob("*")]:
            try:
                if path.is_dir():
                    path.chmod(0o700)
                else:
                    path.chmod(0o600)
            except OSError:
                pass
        shutil.rmtree(tmp_root, ignore_errors=True)


if __name__ == "__main__":
    raise SystemExit(main())
