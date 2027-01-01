#!/usr/bin/env python3
"""Unit tests for the hardened triton-reduce-scan-tuple-packing verifier."""

from __future__ import annotations

import errno
import json
import os
from pathlib import Path
import random
import re
import stat
import subprocess
import textwrap
import sys
import tempfile
import unittest
from unittest import mock

TESTS_DIR = Path(__file__).resolve().parents[2] / "tests"
sys.path.insert(0, str(TESTS_DIR))

import isolation  # noqa: E402
import judge  # noqa: E402
import reward  # noqa: E402
import gpu_executor  # noqa: E402


def _make_stat_line(comm: str, state: str, ppid: int, starttime: int) -> str:
    # Fields after '(comm) ': state(0), ppid(1), ..., starttime(19)
    rest = ["0"] * 20
    rest[0] = state
    rest[1] = str(ppid)
    rest[19] = str(starttime)
    return f"1 ({comm}) " + " ".join(rest) + "\n"


def _make_fake_proc_entry(
    proc_root: Path,
    pid: int,
    *,
    uid: int,
    state: str,
    ppid: int,
    starttime: int,
    cmdline: list[str],
    exe_target: str | None = None,
    thread_states: list[str] | None = None,
) -> None:
    pdir = proc_root / str(pid)
    pdir.mkdir(parents=True, exist_ok=True)
    (pdir / "status").write_text(f"Name:\tproc\nUid:\t{uid}\t{uid}\t{uid}\t{uid}\n", encoding="utf-8")
    (pdir / "stat").write_text(_make_stat_line("proc", state, ppid, starttime), encoding="utf-8")
    (pdir / "cmdline").write_bytes(b"\x00".join(s.encode() for s in cmdline) + b"\x00")
    if exe_target is not None:
        os.symlink(exe_target, pdir / "exe")
    if thread_states is not None:
        tdir = pdir / "task"
        tdir.mkdir(exist_ok=True)
        for i, tstate in enumerate(thread_states):
            td = tdir / str(pid + i)
            td.mkdir()
            (td / "stat").write_text(_make_stat_line("thr", tstate, ppid, starttime), encoding="utf-8")


def _interleaved_shared_ir(bit1_shift: int = 0, word_type: str = "i16") -> str:
    segment = "llvm.shl %second, %shift" if bit1_shift else "llvm.lshr %second, %one"
    return textwrap.dedent(f"""\
        llvm.func @scan(%shared: !llvm.ptr<3>, %value: {word_type}) {{
          %tid = nvvm.read.ptx.sreg.tid.x : i32
          %one = llvm.mlir.constant(1 : i32) : i32
          %two = llvm.mlir.constant(2 : i32) : i32
          %sixty = llvm.mlir.constant(60 : i32) : i32
          %shift = llvm.mlir.constant({bit1_shift} : i32) : i32
          %lo = llvm.and %tid, %one : i32
          %second = llvm.and %tid, %two : i32
          %rest = llvm.and %tid, %sixty : i32
          %odd = llvm.shl %lo, %one : i32
          %segment = {segment} : i32
          %col = llvm.or disjoint %rest, %odd : i32
          %idx = llvm.xor %col, %segment : i32
          %ptr = llvm.getelementptr %shared[%idx] : (!llvm.ptr<3>, i32) -> !llvm.ptr<3>, {word_type}
          llvm.store %value, %ptr <alignment = 2> : {word_type}, !llvm.ptr<3>
          %result = llvm.load %ptr <alignment = 2> : !llvm.ptr<3> -> {word_type}
          llvm.return
        }}
        """)


def _exchange_ptx(stores: tuple[str, ...], loads: tuple[str, ...], barriers: int = 1) -> str:
    return "\n".join([
        *(f"@%p1 st.shared::cta.{kind} [%r1], %r2;" for kind in stores),
        *["bar.sync 0;"] * barriers,
        *(f"ld.shared.{kind} %r2, [%r1];" for kind in loads),
    ])


def _passing_observations_and_expected() -> tuple[dict, dict, str, str]:
    rng = random.Random(42)
    _, expected = judge._generate_inputs_and_expected(rng)
    multi_launches = [
        {"a": list(range(start, start + 8)), "b": list(range(start, start + 8)), "c": list(range(start, start + 8))}
        for start in (0, 8, 16)
    ]
    for index, values in enumerate(multi_launches, 1):
        expected[f"multi_tile_tuple_scan_launch_{index}"] = values
    nonce = "deadbeef" * 6
    snap_prefix = "/tmp/triton-snap-xyz/python/triton/"
    obs = {
        "run_nonce": nonce,
        "triton_file": snap_prefix + "__init__.py",
        "landlock": {"supported": True, "enforced": True, "abi": 4},
        "cases": {
            "reduce_4field": {
                "out": list(expected["reduce_4field"]),
                "single_warp_out": list(expected["reduce_4field"]),
                "num_warps_2_out": list(expected["reduce_4field"]),
                "live_ptx": _exchange_ptx(("b8", "v4.b16"), ("b8", "v4.b16")),
                "sm80_ptx": _exchange_ptx(("b8", "v4.b16"), ("b8", "v4.b16")),
                "single_warp_ptx": _exchange_ptx(("b8", "v4.b16"), ("b8", "v4.b16")),
                "single_warp_sm80_ptx": _exchange_ptx(("b8", "v4.b16"), ("b8", "v4.b16")),
                "num_warps_2_ptx": _exchange_ptx(("b8", "v4.b16"), ("b8", "v4.b16")),
                "num_warps_2_sm80_ptx": _exchange_ptx(("b8", "v4.b16"), ("b8", "v4.b16")),
                "num_warps_8_ptx": _exchange_ptx(("b8", "v4.b16"), ("b8", "v4.b16")),
                "num_warps_8_sm80_ptx": _exchange_ptx(("b8", "v4.b16"), ("b8", "v4.b16")),
            },
            "reduce_mixed": {
                "out": list(expected["reduce_mixed"]),
                "live_ptx": _exchange_ptx(("b8", "v2.b32"), ("b8", "v2.b32")),
                "sm80_ptx": _exchange_ptx(("b8", "v2.b32"), ("b8", "v2.b32")),
            },
            "reduce_3xi64": {
                "out": list(expected["reduce_3xi64"]),
                "live_ptx": _exchange_ptx(("b64", "v2.b64"), ("b64", "v2.b64")),
                "sm80_ptx": _exchange_ptx(("b64", "v2.b64"), ("b64", "v2.b64")),
            },
            "scan_2xi64_fwd": {
                **expected["scan_2xi64_fwd"],
                "single_warp": dict(expected["scan_2xi64_fwd"]),
                "num_warps_2": dict(expected["scan_2xi64_fwd"]),
                "num_warps_8": dict(expected["scan_2xi64_fwd"]),
                "live_ptx": _exchange_ptx(("v2.b64",), ("v2.b64",)),
                "sm80_ptx": _exchange_ptx(("v2.b64", "v2.b64"), ("v2.b64",)),
                "single_warp_ptx": _exchange_ptx((), ()),
                "single_warp_sm80_ptx": _exchange_ptx((), ()),
                "num_warps_2_ptx": _exchange_ptx(("v2.b64",), ("v2.b64",)),
                "num_warps_2_sm80_ptx": _exchange_ptx(("v2.b64",), ("v2.b64",)),
                "num_warps_8_ptx": _exchange_ptx(("v2.b64",), ("v2.b64",)),
                "num_warps_8_sm80_ptx": _exchange_ptx(("v2.b64",), ("v2.b64",)),
            },
            "scan_2xi64_rev": {
                **expected["scan_2xi64_rev"],
                "single_warp": dict(expected["scan_2xi64_rev"]),
                "num_warps_8": dict(expected["scan_2xi64_rev"]),
                "live_ptx": _exchange_ptx(("v2.b64",), ("v2.b64",)),
                "sm80_ptx": _exchange_ptx(("v2.b64", "v2.b64"), ("v2.b64",)),
                "num_warps_2_ptx": _exchange_ptx(("v2.b64",), ("v2.b64",)),
                "num_warps_2_sm80_ptx": _exchange_ptx(("v2.b64",), ("v2.b64",)),
                "num_warps_8_ptx": _exchange_ptx(("v2.b64",), ("v2.b64",)),
                "num_warps_8_sm80_ptx": _exchange_ptx(("v2.b64",), ("v2.b64",)),
            },
            "reduce_2d_wide": {
                **expected["reduce_2d_wide"],
                "live_ptx": _exchange_ptx(("v4.b32", "v4.b32"), ("v4.b32", "v4.b32")),
                "sm80_ptx": _exchange_ptx(("v4.b32", "v4.b32"), ("v4.b32", "v4.b32")),
            },
            **{
                name: {
                    "launches": [dict(values) for values in expected[name]],
                    "live_ptx": _exchange_ptx(("v2.b64",), ("v2.b64",)),
                }
                for name in ("gluon_grouped_one", "gluon_grouped_two_rev", "gluon_grouped_interleaved")
            },
            "multi_tile_tuple_scan_runtime": {
                "launches": multi_launches,
                "live_ptx": _exchange_ptx(("v4.b32",), ("v4.b32",), barriers=3),
                "sm80_ptx": _exchange_ptx(("v4.b32",), ("v4.b32",), barriers=3),
            },
        },
        "mlir": {
            "grouped_interleaved_swizzle": {
                "returncode": 0,
                "stdout": _interleaved_shared_ir(),
            },
            "multi_tile_tuple_scan": {
                "returncode": 0,
                "stdout": (
                    "llvm.store %a, %p : vector<2xi64>, !llvm.ptr<3>\n"
                    "llvm.store %b, %p : vector<4xi32>, !llvm.ptr<3>\n"
                    "llvm.store %c, %p : vector<4xi32>, !llvm.ptr<3>\n"
                    "nvvm.barrier\n"
                    "%load0 = llvm.load %p0 : !llvm.ptr<3> -> vector<2xi64>\n"
                    "%load1 = llvm.load %p1 : !llvm.ptr<3> -> vector<2xi64>\n"
                    "%load2 = llvm.load %p2 : !llvm.ptr<3> -> vector<4xi32>\n"
                    "%load3 = llvm.load %p3 : !llvm.ptr<3> -> vector<4xi32>\n"
                    "nvvm.barrier\n"
                    "llvm.store %d, %p : vector<2xi64>, !llvm.ptr<3>\n"
                    "nvvm.barrier\n"
                    "%load4 = llvm.load %p4 : !llvm.ptr<3> -> vector<2xi64>\n"
                ),
            },
            "grouped_interwarp_packed_scan": {
                "returncode": 0,
                "stdout": "llvm.store %x, %p : vector<2xi64>, !llvm.ptr<3>\nnvvm.barrier\n%result = llvm.load %p : !llvm.ptr<3> -> vector<2xi64>\n",
            },
            "swizzle_asymmetric_vec": {
                "returncode": 0,
                "stdout": "llvm.load %p : !llvm.ptr<3> -> vector<2xf32>\n",
            },
            "swizzle_scratch_reuse_broadcast_lane": {
                "returncode": 0,
                "stdout": "module attributes {ttg.shared = 512 : i32} {\nllvm.store %v, %p : vector<4xi32>, !llvm.ptr<3>\n}\n",
            },
        },
    }
    return obs, expected, nonce, snap_prefix


class RewardTests(unittest.TestCase):
    def test_summary_sanitizer_and_atomic_writer_do_not_follow_symlinks(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            log_dir = root / "verifier"
            log_dir.mkdir()
            victim = root / "unrelated"
            victim.write_text("unchanged", encoding="utf-8")
            summary = log_dir / "summary.json"
            summary.symlink_to(victim)

            judge.sanitize_verifier_log_dir(log_dir)
            self.assertFalse(os.path.lexists(summary))

            summary.mkdir()
            (summary / "unrelated").symlink_to(victim)
            judge.sanitize_verifier_log_dir(log_dir)
            self.assertFalse(os.path.lexists(summary))

            summary.symlink_to(victim)
            old_umask = os.umask(0o077)
            try:
                judge._write_summary_atomic(log_dir, {"passed": True})
            finally:
                os.umask(old_umask)
            self.assertFalse(summary.is_symlink())
            self.assertEqual(json.loads(summary.read_text(encoding="utf-8")), {"passed": True})
            self.assertEqual(stat.S_IMODE(summary.stat().st_mode), 0o644)
            self.assertEqual(victim.read_text(encoding="utf-8"), "unchanged")
            self.assertEqual(list(log_dir.iterdir()), [summary])

    def test_sanitize_evicts_preexisting_files_symlinks_and_dirs(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            log_dir = Path(tmp) / "verifier"
            log_dir.mkdir()
            (log_dir / "reward.txt").mkdir()
            (log_dir / "reward.txt" / "nested").write_text("x", encoding="utf-8")
            os.symlink("/etc/passwd", log_dir / "reward.json")

            reward.sanitize_verifier_log_dir(log_dir, chown_root=False)
            self.assertFalse((log_dir / "reward.txt").exists())
            self.assertFalse((log_dir / "reward.json").exists())
            self.assertEqual(stat.S_IMODE(log_dir.stat().st_mode), 0o755)

    def test_write_reward_atomic_dual_0644_and_evicts_dir(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            log_dir = Path(tmp) / "verifier"
            log_dir.mkdir()
            (log_dir / "reward.txt").mkdir()
            reward.write_reward_atomic(log_dir / "reward.txt", 1)

            txt = log_dir / "reward.txt"
            js = log_dir / "reward.json"
            self.assertEqual(txt.read_text(encoding="utf-8"), "1\n")
            self.assertEqual(json.loads(js.read_text(encoding="utf-8")), {"reward": 1})
            self.assertEqual(stat.S_IMODE(txt.stat().st_mode), 0o644)
            self.assertEqual(stat.S_IMODE(js.stat().st_mode), 0o644)

            with self.assertRaises(ValueError):
                reward.write_reward_atomic(txt, 2)


class IsolationTests(unittest.TestCase):
    def test_keepalive_exe_verification_and_eacces_fallback(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            proc_root = Path(tmp)
            _make_fake_proc_entry(
                proc_root, 1, uid=0, state="S", ppid=0, starttime=100, cmdline=["/sbin/init"]
            )
            # Valid sleep keepalive with real /bin/sleep exe
            _make_fake_proc_entry(
                proc_root, 10, uid=1001, state="S", ppid=1, starttime=120,
                cmdline=["sleep", "infinity"], exe_target="/bin/sleep",
            )
            # Spoofed cmdline pointing to python binary must be rejected!
            _make_fake_proc_entry(
                proc_root, 11, uid=1001, state="S", ppid=1, starttime=120,
                cmdline=["sleep", "infinity"], exe_target="/usr/bin/python3",
            )
            self.assertTrue(isolation.is_verified_keepalive(10, pid1_starttime=100, proc_root=proc_root))
            self.assertFalse(isolation.is_verified_keepalive(11, pid1_starttime=100, proc_root=proc_root))

            # EACCES on readlink (Docker without CAP_SYS_PTRACE) falls back cleanly to cmdline+starttime.
            with mock.patch("os.readlink", side_effect=PermissionError(errno.EACCES, "denied")):
                self.assertTrue(isolation.is_verified_keepalive(10, pid1_starttime=100, proc_root=proc_root))

    def test_thread_group_zombie_leader_with_live_worker_thread_is_killed(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            proc_root = Path(tmp)
            _make_fake_proc_entry(
                proc_root, 1, uid=0, state="S", ppid=0, starttime=100, cmdline=["/sbin/init"]
            )
            _make_fake_proc_entry(
                proc_root, 42, uid=1001, state="Z", ppid=1, starttime=500,
                cmdline=["python3"], thread_states=["Z", "S"],
            )
            killed: list[int] = []

            def fake_kill(pid: int, sig: int) -> None:
                killed.append(pid)
                # Mark both threads zombie once killed so next two scans converge.
                for td in (proc_root / str(pid) / "task").iterdir():
                    (td / "stat").write_text(_make_stat_line("thr", "Z", 1, 500), encoding="utf-8")

            res = isolation.terminate_agent_processes(
                1001, proc_root=proc_root, sleep_sec=0, kill_fn=fake_kill, self_pid=999
            )
            self.assertTrue(res["converged"])
            self.assertEqual(killed, [42])

    def test_rmtree_keeps_external_file_and_removes_readonly_subdirectory(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            victim = root / "unrelated"
            victim.write_bytes(b"unchanged")
            victim.chmod(0o640)
            tree = root / "tree"
            locked = tree / "locked"
            locked.mkdir(parents=True)
            (locked / "file").touch()
            (locked / "link").symlink_to(victim)
            locked.chmod(0o000 if os.geteuid() == 0 else 0o555)
            tree.chmod(0o555)
            isolation.rmtree_nofollow(tree)
            self.assertFalse(tree.exists())
            self.assertEqual(victim.read_bytes(), b"unchanged")
            self.assertEqual(stat.S_IMODE(victim.stat().st_mode), 0o640)

    def test_copy_tree_nofollow_rejects_hardlink_symlink_fifo(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            # Hardlink rejection
            src_hl = root / "src_hl"
            src_hl.mkdir()
            (src_hl / "a.txt").write_text("hi", encoding="utf-8")
            os.link(src_hl / "a.txt", src_hl / "b.txt")
            with self.assertRaisesRegex(ValueError, "hardlink"):
                isolation.copy_tree_nofollow(src_hl, root / "dst_hl", strict=True)

            # Symlink rejection
            src_sym = root / "src_sym"
            src_sym.mkdir()
            os.symlink("/etc/passwd", src_sym / "link")
            with self.assertRaisesRegex(ValueError, "symlink"):
                isolation.copy_tree_nofollow(src_sym, root / "dst_sym", strict=True)

            # FIFO rejection
            src_fifo = root / "src_fifo"
            src_fifo.mkdir()
            os.mkfifo(src_fifo / "pipe")
            with self.assertRaisesRegex(ValueError, "fifo"):
                isolation.copy_tree_nofollow(src_fifo, root / "dst_fifo", strict=True)


class JudgeGradingTests(unittest.TestCase):
    def test_stage_b_rejects_candidate_import_paths_and_spoofed_ptx(self) -> None:
        gpu_executor.assert_clean_import_boundary(paths=["/opt/venv", "/tests"], loaded_modules={"json"})
        with self.assertRaisesRegex(RuntimeError, "candidate import boundary"):
            gpu_executor.assert_clean_import_boundary(paths=["/tmp/triton-snap-for-candidate/python"], loaded_modules=set())
        with self.assertRaisesRegex(ValueError, "exactly one entry"):
            gpu_executor.inspect_ptx_entry(".version 8.0\n.visible .entry fake() {}\n.entry spoof() {}")
        with self.assertRaisesRegex(ValueError, "non-global-pointer"):
            gpu_executor.validate_launch_ptx({
                "ptx": ".version 8.0\n.visible .entry fake(.param .u64 p) {}",
                "entry": "fake", "arguments": [], "grid": [1, 1, 1], "block": [32, 1, 1],
            })
    def test_passing_observations_accepted(self) -> None:
        obs, exp, nonce, prefix = _passing_observations_and_expected()
        self.assertEqual(
            judge.grade_observations(obs, exp, expected_nonce=nonce, expected_snapshot_prefix=prefix, mlir=obs["mlir"]),
            [],
        )

    def test_ptx_widths_are_measured_in_bits(self) -> None:
        for suffix, width in (("v2.b16", 32), ("v4.b16", 64), ("v4.b32", 128), ("v2.b64", 128)):
            with self.subTest(suffix=suffix):
                metrics = judge._ptx_metrics(_exchange_ptx((suffix,), (suffix,)))
                for op in ("st", "ld"):
                    self.assertEqual(metrics[f"{op}_shared"], 1)
                    self.assertEqual(metrics[f"max_{op}_bits"], width)
                    self.assertEqual(metrics[f"wide_{op}"], int(width >= 64))
                    self.assertEqual(metrics[f"v128_{op}"], int(width == 128))

    def test_ptx_additional_cta_barrier_spellings_fail_grading(self) -> None:
        obs, exp, nonce, prefix = _passing_observations_and_expected()
        case = obs["cases"]["reduce_4field"]
        baseline = case["live_ptx"]
        for opcode in ("barrier.sync", "bar.cta.sync", "barrier.cta.sync.aligned"):
            with self.subTest(opcode=opcode):
                case["live_ptx"] = f"{baseline}; {opcode} 0;"
                errors = judge.grade_observations(
                    obs, exp, expected_nonce=nonce, expected_snapshot_prefix=prefix, mlir=obs["mlir"],
                )
                self.assertEqual(errors, ["reduce_4field[live]: expected bar_sync==1, got 2"])

    def test_ptx_extra_same_line_shared_accesses_fail_grading(self) -> None:
        obs, exp, nonce, prefix = _passing_observations_and_expected()
        case = obs["cases"]["reduce_4field"]
        baseline = case["live_ptx"]
        for op, access in (("st", "st.shared.b32 [%r1], %r2"), ("ld", "@!%p1 ld.shared.b32 %r2, [%r1]")):
            with self.subTest(op=op):
                case["live_ptx"] = f"{baseline}\n{{ $extra: mov.u32 %r7, 0; {access}; }}"
                errors = judge.grade_observations(
                    obs, exp, expected_nonce=nonce, expected_snapshot_prefix=prefix, mlir=obs["mlir"],
                )
                self.assertEqual(len(errors), 1, errors)
                self.assertIn(f"'{op}_shared': 3", errors[0])

    def test_ptx_rejects_shared_conversions_and_generic_memory_accesses(self) -> None:
        for opcode, operands in (
            ("cvta.shared.u64", "%rd2, %rd1"), ("cvta.to.shared.u64", "%rd1, %rd2"),
            ("st.b32", "[%rd2], %r2"), ("ld.b32", "%r2, [%rd2]"),
        ):
            with self.subTest(opcode=opcode), self.assertRaisesRegex(ValueError, re.escape(opcode)):
                judge._ptx_metrics(f"mov.u32 %r2, 0; {opcode} {operands};")
        with self.assertRaisesRegex(ValueError, r"cvta\.shared\.u64"):
            judge._ptx_metrics("cvta.shared.u64 %rd2, %rd1; st.b32 [%rd2], %r2; ld.b32 %r3, [%rd2];")

    def test_compiler_bundle_checks_memory_space_for_every_target(self) -> None:
        key = "scan_2xi64_rev/nw1"
        spec = next(row for row in judge._compiler_plan()["kernels"] if row["key"] == key)
        count = len(spec["signature"]) + 2
        parameters = ", ".join(f".param .u64 .ptr .global p{index}" for index in range(count))
        entry = spec["function"]
        ptx = f".visible .entry {entry}({parameters}) "
        metadata = {
            "entry": entry, "parameters": count, "num_warps": spec["num_warps"],
            "shared_bytes": 0, "global_scratch_bytes": 0, "profile_scratch_bytes": 0,
        }
        bundle = {"schema_version": 1, "kernels": {key: {
            "live": metadata | {"ptx": ptx + "{ ret; }"},
            "sm80": metadata | {"ptx": ptx + "{ ld.b32 %r1, [%rd1]; ret; }"},
        }}}
        with self.assertRaisesRegex(ValueError, r"scan_2xi64_rev/nw1/sm80.*ld\.b32"):
            judge._validate_compiler_bundle(bundle, {"kernels": [spec]})

    def test_ptx_ignores_comments_and_explicit_nonshared_transfers(self) -> None:
        baseline = _exchange_ptx(("v2.b32",), ("v2.b32",))
        ptx = baseline + """
// barrier.cta.sync.aligned 0; st.b32 [%rd2], %r2;
/* bar.cta.sync 0; ld.shared.b32 %r2, [%r1]; */
.file 1 "source; barrier.sync 0; st.shared.b32 [%r1], %r2;"
ld.param.u64 %rd2, [input]; ld.const.b32 %r2, [constant_data];
ld.global.b32 %r2, [%rd2]; st.local.b32 [%r1], %r2; cvta.global.u64 %rd3, %rd2;
"""
        self.assertEqual(judge._ptx_metrics(ptx), judge._ptx_metrics(baseline))

    def test_wide_reduction_requires_saturated_ptx_for_both_targets(self) -> None:
        for key, target in (("live_ptx", "live"), ("sm80_ptx", "sm80")):
            for widths in ((), ("v2.b32",) * 2, ("v4.b32", "v4.b32", "v4.b64")):
                with self.subTest(key=key, widths=widths):
                    obs, exp, nonce, prefix = _passing_observations_and_expected()
                    reduction = obs["cases"]["reduce_2d_wide"]
                    if widths:
                        reduction[key] = _exchange_ptx(widths, widths)
                    else:
                        reduction.pop(key)
                    errors = judge.grade_observations(
                        obs, exp, expected_nonce=nonce, expected_snapshot_prefix=prefix, mlir=obs["mlir"],
                    )
                    self.assertEqual(len(errors), 1, errors)
                    self.assertIn(f"reduce_2d_wide[{target}]", errors[0])

    def test_checks_both_single_warp_outputs_and_every_grouped_launch(self) -> None:
        obs, exp, nonce, prefix = _passing_observations_and_expected()
        obs["cases"]["reduce_4field"]["single_warp_out"][0] = 0
        obs["cases"]["scan_2xi64_fwd"]["single_warp"] = {"om": [], "ob": []}
        obs["cases"]["gluon_grouped_one"]["launches"][0] = {}
        obs["cases"]["gluon_grouped_two_rev"]["launches"][1] = {}
        obs["cases"]["gluon_grouped_interleaved"]["launches"][2] = {}
        errors = judge.grade_observations(
            obs, exp, expected_nonce=nonce, expected_snapshot_prefix=prefix, mlir=obs["mlir"],
        )
        self.assertEqual(errors, [
            "reduce_4field[single warp]: numerical mismatch",
            "scan_2xi64_fwd[single warp]: numerical mismatch",
            "gluon_grouped_one[launch 1]: numerical mismatch",
            "gluon_grouped_two_rev[launch 2]: numerical mismatch",
            "gluon_grouped_interleaved[launch 3]: numerical mismatch",
        ])

    def test_single_warp_reverse_scan_compares_both_results(self) -> None:
        obs, exp, nonce, prefix = _passing_observations_and_expected()
        case = obs["cases"]["scan_2xi64_rev"]
        for field in ("om", "ob"):
            with self.subTest(field=field):
                case["single_warp"] = dict(exp["scan_2xi64_rev"])
                result = list(exp["scan_2xi64_rev"][field])
                result[0] += 1
                case["single_warp"][field] = result
                errors = judge.grade_observations(
                    obs, exp, expected_nonce=nonce, expected_snapshot_prefix=prefix, mlir=obs["mlir"],
                )
                self.assertEqual(errors, ["scan_2xi64_rev[single warp]: numerical mismatch"])

    def test_grouped_executor_launches_fresh_inputs_and_checks_each_result(self) -> None:
        params, expected = judge._generate_inputs_and_expected(random.Random(42))
        variants = {
            "gluon_grouped_one": (1, -9223372036854775808),
            "gluon_grouped_two_rev": (2, -9223372036854775808),
            "gluon_grouped_interleaved": (3, -32768),
        }
        bundle = {"kernels": {
            row["key"]: {
                "live": {"num_warps": row["num_warps"], "entry": row["function"], "ptx": ""},
                "sm80": {"ptx": ""},
            }
            for row in judge._compiler_plan()["kernels"]
        }}

        def simulate_executor(command, *, input, **kwargs):
            self.assertIsInstance(input, bytes)
            launches = json.loads(input)["launches"]
            results = {}
            for launch in launches:
                key = launch["id"]
                self.assertNotIn(key, results)
                results[key] = {cap["name"]: [0] * len(cap["indices"]) for cap in launch["captures"]}
            for name, (wrong_index, x_sentinel) in variants.items():
                grouped = [launch for launch in launches if launch["id"].startswith(f"{name}/")]
                self.assertEqual([launch["id"] for launch in grouped], [
                    f"{name}/nw4/{index}" for index in (1, 2, 3)
                ])
                for field, argument in (("x", 0), ("y", 1)):
                    inputs = [launch["arguments"][argument]["values"] for launch in grouped]
                    self.assertEqual(inputs, [values[field] for values in params[name]])
                    self.assertEqual(len({tuple(values) for values in inputs}), 3)
                for index, launch in enumerate(grouped, 1):
                    count = len(params[name][index - 1]["x"])
                    self.assertEqual(launch["arguments"][2]["values"], [x_sentinel] * count)
                    self.assertEqual(launch["arguments"][3]["values"], [-9223372036854775808] * count)
                    self.assertEqual(set(results[launch["id"]]), {"ox", "oy"})
                    results[launch["id"]] = {key: list(values) for key, values in expected[name][index - 1].items()}
                    if index == wrong_index:
                        results[launch["id"]]["oy"][0] = -9223372036854775808
            for index in (1, 2, 3):
                results[f"multi_tile_tuple_scan/nw4/{index}"] = {
                    f"multi_{index}_{name}": values
                    for name, values in expected[f"multi_tile_tuple_scan_launch_{index}"].items()
                }
            return subprocess.CompletedProcess(command, 0, json.dumps({"results": results}).encode(), b"")

        obs, passing_expected, nonce, prefix = _passing_observations_and_expected()
        with mock.patch.object(judge.subprocess, "run", simulate_executor):
            observed = judge._observations_from_executor(bundle, params, expected, obs["mlir"])
        for name in variants:
            obs["cases"][name]["launches"] = observed["cases"][name]["launches"]
            passing_expected[name] = expected[name]
        self.assertEqual(
            judge.grade_observations(
                obs, passing_expected, expected_nonce=nonce, expected_snapshot_prefix=prefix, mlir=obs["mlir"],
            ),
            [f"{name}[launch {index}]: numerical mismatch" for name, (index, _) in variants.items()],
        )

    def test_repeated_multi_round_runtime_mismatch_fails(self) -> None:
        obs, exp, nonce, prefix = _passing_observations_and_expected()
        exp["multi_tile_tuple_scan_launch_1"] = {"a": [1], "b": [1], "c": [1]}
        exp["multi_tile_tuple_scan_launch_2"] = {"a": [2], "b": [2], "c": [2]}
        exp["multi_tile_tuple_scan_launch_3"] = {"a": [3], "b": [3], "c": [3]}
        obs["cases"]["multi_tile_tuple_scan_runtime"] = {"launches": [{"a": [0], "b": [0], "c": [0]}] * 3}
        errors = judge.grade_observations(
            obs, exp, expected_nonce=nonce, expected_snapshot_prefix=prefix, mlir=obs["mlir"],
        )
        self.assertIn("multi_tile_tuple_scan_runtime: repeated multi-round numerical mismatch", errors)

    def test_mlir_grading_uses_parent_observations(self) -> None:
        obs, exp, nonce, prefix = _passing_observations_and_expected()
        parent_mlir = dict(obs["mlir"], grouped_interleaved_swizzle={
            "returncode": 0, "stdout": _interleaved_shared_ir(6),
        })
        errors = judge.grade_observations(
            obs, exp, expected_nonce=nonce, expected_snapshot_prefix=prefix, mlir=parent_mlir,
        )
        self.assertEqual(len(errors), 1, errors)
        self.assertIn("grouped_interleaved_swizzle: 32-bank conflict", errors[0])

    def test_matches_128bit_shared_load_and_store_by_width(self) -> None:
        for value_type, expected in (
            ("vector<2xi64>", True), ("vector<4xi32>", True),
            ("vector<4xf32>", True), ("vector<8xi16>", True),
            ("vector<8xf16>", True), ("vector<16xi8>", True),
            ("i128", True), ("i64", False), ("vector<2xi32>", False),
        ):
            for addrspace in (1, 3):
                with self.subTest(value_type=value_type, addrspace=addrspace):
                    ptr = f"!llvm.ptr<{addrspace}>"
                    ir = f"llvm.store %v, %ptr : {value_type}, {ptr}\n%r = llvm.load %ptr : {ptr} -> {value_type}"
                    for op in ("load", "store"):
                        self.assertEqual(judge._has_128bit_shared_access(ir, op), expected and addrspace == 3)
        self.assertFalse(judge._has_128bit_shared_access(
            "%x = llvm.undef : vector<4xi32>", "store",
        ))

    def test_packed_scan_grading_accepts_equivalent_128bit_representations(self) -> None:
        obs, exp, nonce, prefix = _passing_observations_and_expected()
        for name in ("multi_tile_tuple_scan", "grouped_interwarp_packed_scan"):
            row = obs["mlir"][name]
            row["stdout"] = row["stdout"].replace("vector<2xi64>", "vector<4xi32>")
        errors = judge.grade_observations(obs, exp, expected_nonce=nonce, expected_snapshot_prefix=prefix, mlir=obs["mlir"])
        self.assertEqual(errors, [])
        row = obs["mlir"]["grouped_interwarp_packed_scan"]
        row["stdout"] = row["stdout"].replace("-> vector<4xi32>", "-> i64")
        errors = judge.grade_observations(obs, exp, expected_nonce=nonce, expected_snapshot_prefix=prefix, mlir=obs["mlir"])
        self.assertTrue(any("grouped_interwarp_packed_scan" in e and "128-bit" in e for e in errors))

    def test_multi_tile_schedule_accepts_side_effecting_inline_ptx_stores(self) -> None:
        obs, exp, nonce, prefix = _passing_observations_and_expected()
        store64 = (
            '%489 = llvm.inline_asm has_side_effects asm_dialect = att operand_attrs = [] '
            '"@$3 st.shared::cta.v2.b64 [ $0 + 0 ], { $1, $2 };", "r,l,l,b" '
            '%484, %487, %488, %460 : (!llvm.ptr<3>, i64, i64, i1) -> !llvm.void'
        )
        store32 = (
            '%515 = llvm.inline_asm has_side_effects asm_dialect = att operand_attrs = [] '
            '"@$5 st.shared::cta.v4.b32 [ $0 + 0 ], { $1, $2, $3, $4 };", "r,r,r,r,r,b" '
            '%506, %511, %512, %513, %514, %460 : (!llvm.ptr<3>, i32, i32, i32, i32, i1) -> !llvm.void'
        )
        schedule = "\n".join([store64, store32, store32, "nvvm.barrier",
                             *["%562 = llvm.load %561 <alignment = 16> : !llvm.ptr<3> -> vector<2xi64>"] * 6,
                             "nvvm.barrier", store64, "nvvm.barrier",
                             *["%719 = llvm.load %718 <alignment = 16> : !llvm.ptr<3> -> vector<2xi64>"] * 2])
        store_then_barrier = store32.replace(';",', '; bar.cta.sync 0;",')
        barrier_then_store = store32.replace('"@$5', '"bar.cta.sync 0; @$5')
        for lowering, problem in (
            (schedule, None),
            (schedule.replace(store32 + "\nnvvm.barrier", store_then_barrier), None),
            (schedule.replace(store32 + "\nnvvm.barrier", barrier_then_store), "unexpected store/barrier/load schedule"),
            (schedule.replace(store32, "", 1), "unexpected store/barrier/load schedule"),
            (schedule.replace(".v2.b64", ".b64").replace(".v4.b32", ".v2.b32"), "128-bit shared stores"),
            (schedule.replace("nvvm.barrier\n" + store64, store64 + "\nnvvm.barrier"), "unexpected store/barrier/load schedule"),
            (schedule.replace("has_side_effects ", "", 1), "unexpected store/barrier/load schedule"),
            (schedule.replace('"@$3 st.shared', '"// @$3 st.shared', 1), "unexpected store/barrier/load schedule"),
        ):
            with self.subTest(problem=problem):
                obs["mlir"]["multi_tile_tuple_scan"]["stdout"] = lowering
                errors = judge.grade_observations(
                    obs, exp, expected_nonce=nonce, expected_snapshot_prefix=prefix, mlir=obs["mlir"],
                )
                if problem is None:
                    self.assertEqual(errors, [])
                else:
                    self.assertEqual(len(errors), 1, errors)
                    self.assertIn(problem, errors[0])

    def test_inline_ptx_store_widths_include_narrower_transfers(self) -> None:
        for suffix, width in (("v4.b32", 128), ("v2.b64", 128), ("v2.b32", 64), ("b64", 64),
                              ("b32", 32), ("b16", 16), ("b8", 8)):
            with self.subTest(suffix=suffix):
                line = f'llvm.inline_asm has_side_effects "st.shared.{suffix} [$0], $1;", "r,r"'
                self.assertEqual(list(judge._inline_shared_stores(line)), [(0, width)])

    def test_side_effecting_inline_ptx_barriers_count_in_both_mlir_fixtures(self) -> None:
        obs, exp, nonce, prefix = _passing_observations_and_expected()
        for name, count in (("multi_tile_tuple_scan", 3), ("grouped_interwarp_packed_scan", 1)):
            row = obs["mlir"][name]
            baseline = row["stdout"]
            asm = r'llvm.inline_asm has_side_effects "mov.u32 $0, 0;\0Abarrier.cta.sync.aligned 0;", "=r" : () -> i32'
            for lowering, error_count in (
                (baseline.replace("nvvm.barrier", asm, 1), None),
                (baseline + asm + "\n", count + 1),
                (baseline + asm.replace("has_side_effects ", "") + "\n", None),
                (baseline + asm.replace(r"\0Abarrier", r"\0A// barrier") + "\n", None),
            ):
                with self.subTest(fixture=name, count=error_count):
                    row["stdout"] = lowering
                    errors = judge.grade_observations(
                        obs, exp, expected_nonce=nonce, expected_snapshot_prefix=prefix, mlir=obs["mlir"],
                    )
                    if error_count is None:
                        self.assertEqual(errors, [])
                    else:
                        self.assertEqual(len(errors), 1, errors)
                        self.assertTrue(errors[0].startswith(f"mlir {name}:"))
                        self.assertTrue(errors[0].endswith(f"got {error_count}"))
            row["stdout"] = baseline

    def test_static_bank_conflicts_with_broadcast_and_transaction_phases(self) -> None:
        self.assertIsNone(judge._first_bank_conflict(_interleaved_shared_ir()))
        conflict = judge._first_bank_conflict(_interleaved_shared_ir(6))
        self.assertIsNotNone(conflict)
        self.assertRegex(conflict, r"store.*2 distinct words")
        for value_type in ("i64", "vector<4xi32>"):
            self.assertIsNone(judge._first_bank_conflict(_interleaved_shared_ir(0, value_type)))
        broadcast = _interleaved_shared_ir().replace("%shared[%idx]", "%shared[0]")
        self.assertIsNone(judge._first_bank_conflict(broadcast))
        unsupported = _interleaved_shared_ir().replace("llvm.xor %col, %segment", "llvm.freeze %col")
        with self.assertRaisesRegex(ValueError, "llvm.freeze"):
            judge._first_bank_conflict(unsupported)

    def test_broadcast_scratch_reuse_uses_width_and_bytes(self) -> None:
        obs, exp, nonce, prefix = _passing_observations_and_expected()
        row = obs["mlir"]["swizzle_scratch_reuse_broadcast_lane"]
        valid = row["stdout"].replace("llvm.store", ("llvm.and %a, %b\nllvm.shl %c, %d\n" * 8) + "llvm.store")
        for ir, expected in (
            (valid, None),
            (valid.replace("512", "1024"), "512"),
            (valid.replace("vector<4xi32>", "vector<2xi32>"), "128-bit"),
        ):
            row["stdout"] = ir
            errors = judge.grade_observations(obs, exp, expected_nonce=nonce, expected_snapshot_prefix=prefix, mlir=obs["mlir"])
            if expected:
                self.assertTrue(any("swizzle_scratch_reuse_broadcast_lane" in e and expected in e for e in errors))
            else:
                self.assertEqual(errors, [])

    def test_work_root_scripts_are_readable_under_restrictive_umask(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            scripts = root / "uploaded"
            scripts.mkdir()
            for name in ("isolation.py", "worker.py"):
                path = scripts / name
                path.write_text(name, encoding="utf-8")
                path.chmod(0o600)
            work = root / "work"
            work.mkdir(mode=0o700)
            with mock.patch.object(judge, "TESTS_DIR", scripts):
                old_umask = os.umask(0o077)
                try:
                    scripts_dir = judge._stage_worker_scripts(work)
                finally:
                    os.umask(old_umask)
            self.assertEqual(stat.S_IMODE(work.stat().st_mode), 0o755)
            self.assertEqual(stat.S_IMODE(scripts_dir.stat().st_mode), 0o555)
            self.assertEqual(scripts_dir.stat().st_uid, os.geteuid())
            self.assertEqual({p.name for p in scripts_dir.iterdir()}, {"isolation.py", "worker.py"})
            for staged in scripts_dir.iterdir():
                self.assertEqual(staged.read_text(encoding="utf-8"), staged.name)
                self.assertEqual(stat.S_IMODE(staged.stat().st_mode), 0o444)
                self.assertEqual(staged.stat().st_uid, os.geteuid())

    def test_rejects_nonce_mismatch_and_untrusted_triton_path(self) -> None:
        obs, exp, nonce, prefix = _passing_observations_and_expected()
        obs["run_nonce"] = "forged"
        errs = judge.grade_observations(obs, exp, expected_nonce=nonce, expected_snapshot_prefix=prefix, mlir=obs["mlir"])
        self.assertTrue(any("nonce" in e for e in errs))

        obs2, exp2, nonce2, prefix2 = _passing_observations_and_expected()
        obs2["triton_file"] = "/workspace/triton/python/triton/__init__.py"
        errs2 = judge.grade_observations(obs2, exp2, expected_nonce=nonce2, expected_snapshot_prefix=prefix2, mlir=obs2["mlir"])
        self.assertTrue(any("unexpected path" in e for e in errs2))

    def test_rejects_barrier_packing_reuse_swizzle_and_numerical_failures(self) -> None:
        # 1. Redundant barriers
        obs, exp, nonce, prefix = _passing_observations_and_expected()
        obs["cases"]["reduce_4field"]["sm80_ptx"] = _exchange_ptx(("b8", "b64"), ("b8", "b64"), barriers=4)
        errs = judge.grade_observations(obs, exp, expected_nonce=nonce, expected_snapshot_prefix=prefix, mlir=obs["mlir"])
        self.assertTrue(any("reduce_4field[sm80]" in e and "bar_sync" in e for e in errs))

        # 2. Unpacked narrow smem ops (neg_no_packing)
        obs, exp, nonce, prefix = _passing_observations_and_expected()
        obs["cases"]["reduce_4field"]["live_ptx"] = _exchange_ptx(("b16",) * 4, ("b16",) * 4)
        errs = judge.grade_observations(obs, exp, expected_nonce=nonce, expected_snapshot_prefix=prefix, mlir=obs["mlir"])
        self.assertTrue(any("packed" in e for e in errs))

        # 3. Missing protective reuse barrier (neg_missing_reuse_barrier)
        obs, exp, nonce, prefix = _passing_observations_and_expected()
        obs["mlir"]["multi_tile_tuple_scan"]["stdout"] = (
            "llvm.store %a : vector<2xi64>\nllvm.store %b : vector<4xi32>\n"
            "nvvm.barrier\nllvm.load %p0 : vector<2xi64>\n"
            "llvm.store %d : vector<2xi64>\nnvvm.barrier\nllvm.load %p4 : vector<2xi64>\n"
        )
        errs = judge.grade_observations(obs, exp, expected_nonce=nonce, expected_snapshot_prefix=prefix, mlir=obs["mlir"])
        self.assertTrue(any("expected exactly 3 CTA barriers" in e for e in errs))

        # 4. Unswizzled asymmetric vectorization and interleaved bank conflicts.
        obs, exp, nonce, prefix = _passing_observations_and_expected()
        obs["mlir"]["swizzle_asymmetric_vec"]["stdout"] = "llvm.load %p : !llvm.ptr<3> -> f32\n"
        obs["mlir"]["grouped_interleaved_swizzle"]["stdout"] = _interleaved_shared_ir(6)
        errs = judge.grade_observations(obs, exp, expected_nonce=nonce, expected_snapshot_prefix=prefix, mlir=obs["mlir"])
        self.assertTrue(any("swizzle_asymmetric_vec" in e for e in errs))
        self.assertTrue(any("grouped_interleaved_swizzle" in e and "2 distinct words" in e for e in errs))

        # 5. Numerical mismatch
        obs, exp, nonce, prefix = _passing_observations_and_expected()
        obs["cases"]["reduce_3xi64"]["out"][0] += 1
        errs = judge.grade_observations(obs, exp, expected_nonce=nonce, expected_snapshot_prefix=prefix, mlir=obs["mlir"])
        self.assertTrue(any("reduce_3xi64 numerical mismatch" in e for e in errs))


if __name__ == "__main__":
    unittest.main()
