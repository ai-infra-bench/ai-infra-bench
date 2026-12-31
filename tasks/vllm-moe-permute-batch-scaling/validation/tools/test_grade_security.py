"""CPU regression tests for vLLM parent reaper and anti-memoization accumulator."""

from __future__ import annotations

import hashlib
from pathlib import Path
import secrets
import shutil
import signal
import struct
import sys
import tempfile
import unittest

TESTS_DIR = Path(__file__).resolve().parents[2] / "tests"
if str(TESTS_DIR) not in sys.path:
    sys.path.insert(0, str(TESTS_DIR))

import grade  # noqa: E402
import trusted_expected  # noqa: E402


def _write_fake_proc_pid(
    proc_root: Path,
    pid: int,
    *,
    uid: int | None,
    state: str = "S",
    with_task: bool = True,
) -> None:
    pdir = proc_root / str(pid)
    pdir.mkdir(parents=True, exist_ok=True)
    if uid is not None:
        (pdir / "status").write_text(
            f"Name:\tworker\nUid:\t{uid}\t{uid}\t{uid}\t{uid}\n",
            encoding="ascii",
        )
    stat_line = f"{pid} (worker) {state} 1 1 1 0 -1 0 0 0 0 0 0 0 0 20 0 1 0 100 0 0\n"
    (pdir / "stat").write_text(stat_line, encoding="ascii")
    if with_task:
        tdir = pdir / "task" / str(pid)
        tdir.mkdir(parents=True, exist_ok=True)
        (tdir / "stat").write_text(stat_line, encoding="ascii")


class ReaperFailClosedTests(unittest.TestCase):
    def test_vanished_pid_status_marks_scan_dirty_and_refuses_clean(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            proc_root = Path(td)
            _write_fake_proc_pid(proc_root, 1, uid=0)
            # PID 99999 has directory entry but no readable status file (vanished mid-scan).
            (proc_root / "99999").mkdir()

            with self.assertRaises(RuntimeError):
                grade.reap_uid_fail_closed(
                    65534,
                    max_rounds=4,
                    proc_root=proc_root,
                    kill_fn=lambda pid, sig: None,
                    sleep_fn=lambda _: None,
                )

    def test_vanished_thread_stat_marks_scan_dirty(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            proc_root = Path(td)
            _write_fake_proc_pid(proc_root, 1, uid=0)
            _write_fake_proc_pid(proc_root, 4242, uid=65534, with_task=False)
            # Empty task/ directory simulates a disappearing thread mid-scan.
            (proc_root / "4242" / "task").mkdir(parents=True, exist_ok=True)

            with self.assertRaises(RuntimeError):
                grade.reap_uid_fail_closed(
                    65534,
                    max_rounds=4,
                    proc_root=proc_root,
                    kill_fn=lambda pid, sig: None,
                    sleep_fn=lambda _: None,
                )

    def test_kills_live_worker_with_sigkill_and_converges_cleanly(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            proc_root = Path(td)
            _write_fake_proc_pid(proc_root, 1, uid=0)
            _write_fake_proc_pid(proc_root, 5001, uid=65534, state="R")
            killed: list[tuple[int, int]] = []

            def fake_kill(pid: int, sig: int) -> None:
                killed.append((pid, sig))
                shutil.rmtree(proc_root / str(pid), ignore_errors=True)

            grade.reap_uid_fail_closed(
                65534,
                max_rounds=10,
                proc_root=proc_root,
                kill_fn=fake_kill,
                sleep_fn=lambda _: None,
            )
            self.assertEqual(killed, [(5001, signal.SIGKILL)])


class AntiMemoizationAccumulatorTests(unittest.TestCase):
    def test_shifted_offsets_match_direct_routing_formula(self) -> None:
        for n_token in (1, 63, 512):
            for aligned in (False, True):
                for shift in (0, 1, 13, 37, 63):
                    counts = [0] * trusted_expected.N_EXPERT
                    for t in range(n_token):
                        for r in range(trusted_expected.TOPK):
                            counts[(t * 17 + r * 7 + shift) % trusted_expected.N_EXPERT] += 1
                    windows = (
                        [((c + trusted_expected.ALIGN - 1) // trusted_expected.ALIGN) * trusted_expected.ALIGN for c in counts]
                        if aligned
                        else counts
                    )
                    offsets = [0]
                    total = 0
                    for w in windows:
                        total += w
                        offsets.append(total)
                    want_bytes = struct.pack(f"<{len(offsets)}q", *offsets)

                    got_bytes, got_counts = trusted_expected.shifted_offsets_and_counts(
                        n_token, aligned, shift
                    )
                    self.assertEqual(got_counts, counts)
                    self.assertEqual(got_bytes, want_bytes)

    def test_stale_or_skipped_slot_breaks_repeat_accumulator(self) -> None:
        n_token = 128
        n_slots = 4
        init_acc = hashlib.sha256(b"session:128").hexdigest()
        specs = [
            {
                "route_shift": (s * 13 + 5) % trusted_expected.N_EXPERT,
                "probe_token": (s * 17) % n_token,
                "probe_k": s % trusted_expected.TOPK,
                "stamp_hex": secrets.token_hex(trusted_expected.STAMP_BYTES),
            }
            for s in range(n_slots)
        ]
        expected_acc = trusted_expected.compute_expected_repeat_accumulator(
            init_acc, n_token=n_token, repeat_idx=0, slot_specs=specs
        )

        # Simulate a memoizing kernel that skips slot 2 (leaving poisoned sentinel 0x5A / -1).
        acc_skipped = init_acc
        for i, spec in enumerate(specs):
            offsets_bytes, _ = trusted_expected.shifted_offsets_and_counts(
                n_token, True, spec["route_shift"]
            )
            expert = (spec["probe_token"] * 17 + spec["probe_k"] * 7 + spec["route_shift"]) % trusted_expected.N_EXPERT
            fwd = spec["probe_token"] * trusted_expected.TOPK + spec["probe_k"]
            if i == 2:
                acc_skipped = trusted_expected.fold_slot_accumulator(
                    acc_skipped,
                    n_token=n_token,
                    repeat_idx=0,
                    slot_idx=i,
                    offsets_bytes=struct.pack("<65q", *([-1] * 65)),
                    copied_bytes=b"",
                    fwd_val=-1,
                    mid_val=-1,
                    in_window=0,
                )
            else:
                acc_skipped = trusted_expected.fold_slot_accumulator(
                    acc_skipped,
                    n_token=n_token,
                    repeat_idx=0,
                    slot_idx=i,
                    offsets_bytes=offsets_bytes,
                    copied_bytes=bytes.fromhex(spec["stamp_hex"]),
                    fwd_val=fwd,
                    mid_val=expert,
                    in_window=1,
                )
        self.assertNotEqual(acc_skipped, expected_acc)

        # Simulate a kernel reusing stale warmup/previous-repeat payload bytes on slot 3.
        stale_specs = [dict(s) for s in specs]
        stale_specs[3]["stamp_hex"] = ("5a" * trusted_expected.STAMP_BYTES)
        acc_stale = trusted_expected.compute_expected_repeat_accumulator(
            init_acc, n_token=n_token, repeat_idx=0, slot_specs=stale_specs
        )
        self.assertNotEqual(acc_stale, expected_acc)


if __name__ == "__main__":
    unittest.main()
