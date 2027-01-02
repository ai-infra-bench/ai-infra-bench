"""Comprehensive unit and regression tests for Verify v2 runtime and canonical templates."""

from __future__ import annotations

import array
import ast
import base64
import errno
import importlib.util
import json
import math
import os
from pathlib import Path
import shutil
import signal
import stat
import subprocess
import sys
import tempfile
import time
import unittest
from unittest.mock import patch

VERIFY_V2_DIR = Path(__file__).resolve().parents[1]
TEMPLATES_DIR = VERIFY_V2_DIR.parent
REPO_ROOT = TEMPLATES_DIR.parent
sys.path.insert(0, str(VERIFY_V2_DIR))
sys.path.insert(0, str(REPO_ROOT / ".github" / "scripts"))

import check_verifier_anti_patterns as gate3  # noqa: E402
import float_reward  # noqa: E402
import ipc_harness  # noqa: E402
import phase_isolator  # noqa: E402
import profiler  # noqa: E402


def _load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def _write_proc_entry(
    proc_root: Path,
    pid: int,
    *,
    uid: int,
    ppid: int,
    starttime: int,
    cmdline: list[str],
    comm: str = "proc",
    state: str = "S",
) -> None:
    pdir = proc_root / str(pid)
    pdir.mkdir(parents=True, exist_ok=True)
    (pdir / "status").write_text(
        f"Name:\t{comm}\nUid:\t{uid}\t{uid}\t{uid}\t{uid}\n",
        encoding="utf-8",
    )
    rest = [state, str(ppid)] + ["0"] * 17 + [str(starttime), "0", "0"]
    (pdir / "stat").write_text(f"{pid} ({comm}) {' '.join(rest)}\n", encoding="utf-8")
    raw_cmd = b"\x00".join(arg.encode("utf-8") for arg in cmdline) + (b"\x00" if cmdline else b"")
    (pdir / "cmdline").write_bytes(raw_cmd)


class PhaseIsolatorTests(unittest.TestCase):
    def test_bans_sigstop_and_sigtstp_unconditionally(self):
        with self.assertRaises(phase_isolator.BannedSignalError):
            phase_isolator.assert_signal_allowed(signal.SIGSTOP)
        with self.assertRaises(phase_isolator.BannedSignalError):
            phase_isolator.assert_signal_allowed(signal.SIGTSTP)
        with self.assertRaises(phase_isolator.BannedSignalError):
            phase_isolator.terminate_agent_processes_strict(
                65534,
                kill_signal=signal.SIGSTOP,
            )
        phase_isolator.assert_signal_allowed(signal.SIGKILL)

    def test_convergent_termination_zero_process_and_keepalive_exemption(self):
        with tempfile.TemporaryDirectory() as tmp:
            proc_root = Path(tmp)
            _write_proc_entry(proc_root, 1, uid=0, ppid=0, starttime=100, cmdline=["/sbin/init"])
            _write_proc_entry(proc_root, 2, uid=65534, ppid=1, starttime=110, cmdline=["sleep", "infinity"])
            _write_proc_entry(proc_root, 300, uid=65534, ppid=1, starttime=5000, cmdline=["sleep", "infinity"])
            _write_proc_entry(proc_root, 301, uid=65534, ppid=250, starttime=2000, cmdline=["python3", "agent.py"])
            _write_proc_entry(proc_root, 400, uid=0, ppid=1, starttime=2000, cmdline=["python3", "grade.py"])

            killed: list[tuple[int, int]] = []

            def fake_kill(pid: int, sig: int) -> None:
                self.assertEqual(sig, signal.SIGKILL)
                killed.append((pid, sig))
                shutil.rmtree(proc_root / str(pid), ignore_errors=True)

            report = phase_isolator.isolate_phase(
                65534,
                check_gpu=True,
                proc_root=proc_root,
                sleep_sec=0.0,
                kill_fn=fake_kill,
                gpu_query_fn=lambda: ([], "mock_nvml"),
                self_pid=99999,
            )
            self.assertEqual(sorted(report.killed_pids), [300, 301])
            self.assertEqual(report.exempt_pids, (2,))
            self.assertTrue(report.gpu_checked)
            self.assertEqual(report.gpu_probe_backend, "mock_nvml")
            self.assertEqual(report.foreign_gpu_pids, ())
            self.assertTrue((proc_root / "2").exists())
            self.assertTrue((proc_root / "400").exists())

    def test_vanished_pid_mid_scan_prevents_false_clean_and_fails_closed(self):
        """P1-1 regression: fork-hopping process vanishing mid-scan must not count as clean."""
        with tempfile.TemporaryDirectory() as tmp:
            proc_root = Path(tmp)
            _write_proc_entry(proc_root, 1, uid=0, ppid=0, starttime=100, cmdline=["/sbin/init"])
            # PID 777 exists as a /proc entry during iterdir(), but status vanished mid-scan.
            (proc_root / "777").mkdir()

            live, exempt, vanished = phase_isolator.scan_live_agent_pids_detailed(
                65534, proc_root=proc_root, self_pid=99999
            )
            self.assertEqual(live, [])
            self.assertEqual(exempt, [])
            self.assertEqual(vanished, [777])

            with self.assertRaisesRegex(phase_isolator.PhaseIsolationError, "vanished mid-scan"):
                phase_isolator.assert_zero_agent_processes(65534, proc_root=proc_root, self_pid=99999)

            with self.assertRaisesRegex(phase_isolator.PhaseIsolationError, "vanished_during_scans"):
                phase_isolator.terminate_agent_processes_strict(
                    65534,
                    max_rounds=3,
                    proc_root=proc_root,
                    sleep_sec=0.0,
                    kill_fn=lambda _p, _s: None,
                    self_pid=99999,
                )

    def test_zero_process_assertion_and_non_convergence_fail_closed(self):
        with tempfile.TemporaryDirectory() as tmp:
            proc_root = Path(tmp)
            _write_proc_entry(proc_root, 1, uid=0, ppid=0, starttime=100, cmdline=["/sbin/init"])
            _write_proc_entry(proc_root, 500, uid=65534, ppid=1, starttime=9000, cmdline=["python3", "rogue.py"])

            with self.assertRaises(phase_isolator.PhaseIsolationError):
                phase_isolator.assert_zero_agent_processes(65534, proc_root=proc_root, self_pid=99999)

            with self.assertRaises(phase_isolator.PhaseIsolationError):
                phase_isolator.terminate_agent_processes_strict(
                    65534,
                    max_rounds=3,
                    proc_root=proc_root,
                    sleep_sec=0.0,
                    kill_fn=lambda _pid, _sig: None,
                    self_pid=99999,
                )

    def test_gpu_probes_fail_closed_on_foreign_pid_and_malformed_nvidia_smi(self):
        """P1-2 regression: malformed nvidia-smi output and foreign PIDs fail closed."""
        own_pid = os.getpid()
        backend, foreign = phase_isolator.assert_zero_foreign_gpu_compute_pids(
            allowed_pids={own_pid},
            query_fn=lambda: ([phase_isolator.GpuComputeProcess(pid=own_pid, device_index=0, used_memory_bytes=1024)], "mock"),
        )
        self.assertEqual(backend, "mock")
        self.assertEqual(foreign, ())

        with self.assertRaisesRegex(phase_isolator.PhaseIsolationError, "foreign GPU compute PID"):
            phase_isolator.assert_zero_foreign_gpu_compute_pids(
                allowed_pids={own_pid},
                query_fn=lambda: (
                    [phase_isolator.GpuComputeProcess(pid=own_pid + 42, device_index=0, used_memory_bytes=2048)],
                    "mock",
                ),
            )

        # Malformed nvidia-smi row must fail closed instead of returning empty list.
        with self.assertRaisesRegex(phase_isolator.PhaseIsolationError, "malformed nvidia-smi"):
            phase_isolator._parse_nvidia_smi_compute_apps("not-a-pid, GPU-aaa, 512\n")

        # Valid multi-GPU UUID mapping preserves real device_index.
        parsed = phase_isolator._parse_nvidia_smi_compute_apps(
            "1234, GPU-uuid-1, 256\n",
            {"GPU-uuid-0": 0, "GPU-uuid-1": 1},
        )
        self.assertEqual(len(parsed), 1)
        self.assertEqual(parsed[0].pid, 1234)
        self.assertEqual(parsed[0].device_index, 1)
        self.assertEqual(parsed[0].used_memory_bytes, 256 * 1024 * 1024)

    def test_unresolvable_agent_uid_fails_closed(self):
        """P1-11 regression: unknown user must raise, never silently return 65534."""
        with self.assertRaises(phase_isolator.PhaseIsolationError):
            phase_isolator.resolve_agent_uid("nonexistent_verify_v2_user_xyz")


class ProfilerTests(unittest.TestCase):
    def test_nvml_v2_pre_import_baseline_window_polling_and_guards(self):
        samples = iter([
            profiler.GpuMemorySnapshot(1.0, 200_000_000, (200_000_000,), (), "mock_nvml"),
            profiler.GpuMemorySnapshot(1.1, 450_000_000, (450_000_000,), (os.getpid(),), "mock_nvml"),
            profiler.GpuMemorySnapshot(1.2, 900_000_000, (900_000_000,), (os.getpid(),), "mock_nvml"),
            profiler.GpuMemorySnapshot(1.3, 600_000_000, (600_000_000,), (os.getpid(),), "mock_nvml"),
        ])
        last = [profiler.GpuMemorySnapshot(1.3, 600_000_000, (600_000_000,), (os.getpid(),), "mock_nvml")]

        def sampler() -> profiler.GpuMemorySnapshot:
            try:
                val = next(samples)
                last[0] = val
                return val
            except StopIteration:
                return last[0]

        prof = profiler.ParentNvmlProfiler(poll_interval_sec=0.005, sampler=sampler)
        with self.assertRaises(profiler.ProfilerError):
            prof.start()

        # P2-6: max_baseline_vram_bytes rejects inflated pre-import baseline
        with self.assertRaisesRegex(profiler.ProfilerError, "pre-import baseline VRAM"):
            profiler.ParentNvmlProfiler(
                sampler=lambda: profiler.GpuMemorySnapshot(1.0, 500_000_000, (500_000_000,), (), "mock_nvml")
            ).capture_pre_import_baseline(max_baseline_vram_bytes=100_000_000)

        base = prof.capture_pre_import_baseline(max_baseline_vram_bytes=300_000_000)
        self.assertEqual(base.total_used_bytes, 200_000_000)
        with prof.window(allowed_pids={os.getpid()}):
            time.sleep(0.03)
        rep = prof.report
        assert rep is not None
        self.assertEqual(rep.baseline_vram_bytes, 200_000_000)
        self.assertEqual(rep.peak_vram_bytes, 900_000_000)
        self.assertEqual(rep.delta_peak_vram_bytes, 700_000_000)
        self.assertEqual(rep.foreign_pids, ())

        # Foreign PID appearing mid-window fails closed
        foreign_prof = profiler.ParentNvmlProfiler(
            poll_interval_sec=0.005,
            sampler=lambda: profiler.GpuMemorySnapshot(2.0, 300_000_000, (300_000_000,), (999999,), "mock_nvml"),
            enforce_no_foreign_pids=True,
        )
        foreign_prof.capture_pre_import_baseline()
        with self.assertRaisesRegex(profiler.ProfilerError, "foreign GPU compute PID"):
            with foreign_prof.window(allowed_pids={os.getpid()}):
                time.sleep(0.01)

    def test_dual_sided_drift_gate_and_on_before_attempt_hook(self):
        """P1-7 regression: dual-sided drift + per-attempt isolation hook."""
        slow_seq = iter([1.0, 1.30])
        with self.assertRaises(profiler.DriftGateError):
            profiler.measure_with_drift_gate(
                lambda: "ok",
                probe_fn=lambda: next(slow_seq),
                max_drift=0.15,
                max_retries=0,
            )

        fast_seq = iter([1.30, 1.0])
        with self.assertRaises(profiler.DriftGateError):
            profiler.measure_with_drift_gate(
                lambda: "ok",
                probe_fn=lambda: next(fast_seq),
                max_drift=0.15,
                max_retries=0,
            )

        attempts_swept: list[int] = []
        retry_seq = iter([1.0, 1.40, 1.0, 1.04])
        val, rep = profiler.measure_with_drift_gate(
            lambda: 42,
            probe_fn=lambda: next(retry_seq),
            max_drift=0.10,
            max_retries=2,
            retry_cooldown_sec=0.0,
            on_before_attempt=attempts_swept.append,
        )
        self.assertEqual(val, 42)
        self.assertEqual(rep.attempts, 2)
        self.assertEqual(attempts_swept, [1, 2])

    def test_multi_round_timing_stats_and_cv_enforcement(self):
        with self.assertRaises(ValueError):
            profiler.run_timed_rounds(lambda _i: None, rounds=4)
        with self.assertRaises(ValueError):
            profiler.run_timed_rounds(lambda _i: None, rounds=5, warmup_rounds=0)

        seen_indices: list[int] = []
        outputs, stats = profiler.run_timed_rounds(
            lambda i: (seen_indices.append(i) or i),
            rounds=7,
            warmup_rounds=2,
        )
        self.assertEqual(seen_indices, [-1, -2, 0, 1, 2, 3, 4, 5, 6])
        self.assertEqual(outputs, [0, 1, 2, 3, 4, 5, 6])
        self.assertEqual(stats.rounds, 7)

        with self.assertRaisesRegex(profiler.ProfilerError, "timing CV"):
            profiler.compute_timing_stats([0.1, 0.1, 0.1, 0.1, 5.0], max_cv=0.10)

    def test_measurement_invalid_error_opt_in_and_marker_writer(self):
        # Default behavior stays DriftGateError for backwards compatibility.
        seq_default = iter([1.0, 1.5])
        with self.assertRaises(profiler.DriftGateError):
            profiler.measure_with_drift_gate(
                lambda: "ok",
                probe_fn=lambda: next(seq_default),
                max_drift=0.15,
                max_retries=0,
            )

        # Opt-in raises MeasurementInvalidError (still subclassing ProfilerError/RuntimeError).
        seq_opt_in = iter([1.0, 1.40, 1.0, 1.50])
        with self.assertRaises(profiler.MeasurementInvalidError) as ctx:
            profiler.measure_with_drift_gate(
                lambda: "ok",
                probe_fn=lambda: next(seq_opt_in),
                max_drift=0.15,
                max_retries=1,
                retry_cooldown_sec=0.0,
                raise_measurement_invalid=True,
            )
        exc = ctx.exception
        self.assertIsInstance(exc, profiler.ProfilerError)
        self.assertIsInstance(exc, RuntimeError)
        self.assertEqual(exc.reason, "drift_gate_exceeded")
        self.assertTrue(exc.retryable)
        self.assertIsNotNone(exc.drift_report)
        assert exc.drift_report is not None
        self.assertEqual(exc.drift_report.attempts, 2)
        diag = exc.to_diagnostics()
        self.assertEqual(diag["reason"], "drift_gate_exceeded")
        self.assertTrue(diag["retryable"])
        self.assertEqual(diag["drift_report"]["attempts"], 2)

        with tempfile.TemporaryDirectory() as tmp:
            logs_dir = Path(tmp) / "verifier"
            logs_dir.mkdir()
            # Pre-seed stale rubric.json to confirm marker writer unlinks it.
            stale_rubric = logs_dir / "rubric.json"
            stale_rubric.write_text('{"reward": 0.6}\n', encoding="utf-8")

            marker_path = float_reward.write_measurement_invalid_marker(
                logs_dir,
                reason=exc.reason,
                diagnostics=diag,
                retryable=exc.retryable,
            )
            self.assertEqual(marker_path, logs_dir / "measurement_invalid.json")
            self.assertEqual(stat.S_IMODE(marker_path.stat().st_mode), 0o644)
            self.assertFalse(stale_rubric.exists())
            self.assertEqual((logs_dir / "reward.txt").read_text(encoding="utf-8").strip(), "0.0")
            self.assertEqual(json.loads((logs_dir / "reward.json").read_text(encoding="utf-8")), {"reward": 0.0})

            marker = json.loads(marker_path.read_text(encoding="utf-8"))
            self.assertEqual(marker["schema_version"], "verify_v2.measurement_invalid.v1")
            self.assertEqual(marker["status"], "measurement_invalid")
            self.assertEqual(marker["reason"], "drift_gate_exceeded")
            self.assertTrue(marker["retryable"])
            self.assertEqual(marker["reward"], 0.0)
            self.assertEqual(marker["diagnostics"]["drift_report"]["attempts"], 2)

        # Fail closed on blank reason or NaN diagnostics.
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(ValueError):
                float_reward.write_measurement_invalid_marker(tmp, reason="   ")
            with self.assertRaises(ValueError):
                float_reward.write_measurement_invalid_marker(
                    tmp, reason="bad_diag", diagnostics={"x": float("nan")}
                )


class IpcHarnessTests(unittest.TestCase):
    def test_cloexec_pipe_and_framed_messages(self):
        r_fd, w_fd = ipc_harness.create_cloexec_pipe()
        try:
            self.assertFalse(os.get_inheritable(r_fd))
            self.assertFalse(os.get_inheritable(w_fd))
            msg = {"hello": "verify-v2", "values": [1, 2, 3]}
            ipc_harness.send_framed_message(w_fd, msg)
            got = ipc_harness.recv_framed_message(r_fd, timeout_sec=2.0)
            self.assertEqual(got, msg)

            with self.assertRaisesRegex(ipc_harness.IpcHarnessError, "exceeds max_bytes"):
                ipc_harness.send_framed_message(w_fd, {"pad": "x" * 200}, max_bytes=64)
        finally:
            os.close(r_fd)
            os.close(w_fd)

    def test_sealed_memfd_buffer_fails_closed_by_default(self):
        """P1-4 regression: SealedMemfdBuffer must fail closed if sealing or memfd fails."""
        payload = b"sealed-input-tensor-payload-v2"
        with ipc_harness.SealedMemfdBuffer("test_seal") as buf:
            self.assertFalse(os.get_inheritable(buf.fileno()))
            sealed = buf.write_and_seal_readonly(payload)
            self.assertTrue(sealed)
            self.assertEqual(buf.read_bytes(), payload)
            with self.assertRaises(ipc_harness.IpcHarnessError):
                buf.write_bytes(b"overwrite")
            with self.assertRaises(OSError) as ctx:
                os.write(buf.fileno(), b"tamper")
            self.assertEqual(ctx.exception.errno, errno.EPERM)

        # Unsealable memfd (allow_sealing=False) MUST fail closed on write_and_seal_readonly()!
        with ipc_harness.SealedMemfdBuffer("test_noseal", allow_sealing=False) as unsealable:
            with self.assertRaisesRegex(ipc_harness.IpcHarnessError, "F_ADD_SEALS"):
                unsealable.write_and_seal_readonly(payload)

        # Unavailable memfd_create MUST fail closed unless allow_fallback=True!
        with patch.object(os, "memfd_create", side_effect=OSError(errno.ENOSYS, "not supported")):
            with self.assertRaisesRegex(ipc_harness.IpcHarnessError, "memfd_create"):
                ipc_harness.SealedMemfdBuffer("test_fail")

    def test_stage_readonly_worker_dir_permissions_and_isolation(self):
        """P0-2 regression: /tests stays 0700 while staged worker dir is 0555 with 0444 files."""
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            tests_dir = root / "tests"
            tests_dir.mkdir(mode=0o700)
            os.chmod(tests_dir, 0o700)
            worker_src = tests_dir / "worker.py"
            worker_src.write_text("# worker\n", encoding="utf-8")

            work_root = root / "work"
            stage_dir = ipc_harness.stage_readonly_worker_dir(
                work_root,
                [worker_src, Path(ipc_harness.__file__)],
            )
            self.assertEqual(stat.S_IMODE(tests_dir.stat().st_mode), 0o700)
            self.assertEqual(tests_dir.stat().st_mode & 0o077, 0)
            self.assertEqual(stat.S_IMODE(work_root.stat().st_mode), 0o755)
            self.assertEqual(stat.S_IMODE(stage_dir.stat().st_mode), 0o555)
            self.assertEqual(stat.S_IMODE((stage_dir / "worker.py").stat().st_mode), 0o444)
            self.assertEqual(stat.S_IMODE((stage_dir / "ipc_harness.py").stat().st_mode), 0o444)
            # Cleanup read-only dir before TemporaryDirectory removes it
            os.chmod(stage_dir, 0o755)

    def test_commit_then_reveal_concurrent_stdout_drain_and_tamper_rejection(self):
        """P2-8 & P2-2 regression: >128 KiB stdout logging never deadlocks and -B avoids pyc."""
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            snap = root / "candidate_snapshot"
            snap.mkdir()
            (snap / "cand_mod.py").write_text(
                "def compute(x):\n    return x * 3 + 1\n",
                encoding="utf-8",
            )
            noisy_worker = root / "worker_noisy.py"
            noisy_worker.write_text(
                f"import argparse, sys\n"
                f"sys.path.insert(0, {str(VERIFY_V2_DIR)!r})\n"
                f"import ipc_harness\n"
                f"p = argparse.ArgumentParser()\n"
                f"p.add_argument('--cmd-fd', type=int, required=True)\n"
                f"p.add_argument('--obs-fd', type=int, required=True)\n"
                f"args = p.parse_args()\n"
                f"import cand_mod\n"
                f"def on_round(idx, payload):\n"
                f"    # Emit >128 KiB to stdout/stderr to verify concurrent pipe draining (P2-8)\n"
                f"    sys.stdout.write('L' * 40000 + '\\n'); sys.stdout.flush()\n"
                f"    sys.stderr.write('E' * 40000 + '\\n'); sys.stderr.flush()\n"
                f"    return {{'idx': idx, 'y': cand_mod.compute(payload['x'])}}\n"
                f"ipc_harness.worker_commit_then_reveal_loop(args.cmd_fd, args.obs_fd, on_round)\n",
                encoding="utf-8",
            )

            with ipc_harness.CommitThenRevealSession(
                noisy_worker,
                snap,
                use_setpriv=False,
                timeout_sec=15.0,
            ) as sess:
                for i in range(4):
                    res = sess.execute_round(i, {"x": i + 2})
                    self.assertEqual(res.observation["y"], (i + 2) * 3 + 1)
                rc, out_txt, err_txt = sess.finish()
                self.assertEqual(rc, 0)
                self.assertGreater(len(out_txt), 100000)
                self.assertGreater(len(err_txt), 100000)
                # P2-2: python -I -B must not write __pycache__ into candidate snapshot
                self.assertFalse((snap / "__pycache__").exists())

            # Tampered commitment digest MUST fail closed!
            bad_worker = root / "worker_tamper.py"
            bad_worker.write_text(
                f"import argparse, sys\n"
                f"sys.path.insert(0, {str(VERIFY_V2_DIR)!r})\n"
                f"import ipc_harness\n"
                f"p = argparse.ArgumentParser()\n"
                f"p.add_argument('--cmd-fd', type=int, required=True)\n"
                f"p.add_argument('--obs-fd', type=int, required=True)\n"
                f"args = p.parse_args()\n"
                f"init_m = ipc_harness.recv_framed_message(args.cmd_fd)\n"
                f"rn = init_m['run_nonce']\n"
                f"ipc_harness.send_framed_message(args.obs_fd, {{'status': 'ready', 'run_nonce': rn}})\n"
                f"rd = ipc_harness.recv_framed_message(args.cmd_fd)\n"
                f"ipc_harness.send_framed_message(args.obs_fd, {{'run_nonce': rn, 'round_nonce': rd['round_nonce'], 'commit_sha256': '0'*64, 'observation': {{'y': 99}}}})\n",
                encoding="utf-8",
            )
            with ipc_harness.CommitThenRevealSession(
                bad_worker,
                snap,
                use_setpriv=False,
                timeout_sec=10.0,
            ) as sess:
                with self.assertRaisesRegex(ipc_harness.IpcHarnessError, "commit_sha256 verification failed"):
                    sess.execute_round(0, {"x": 1})


class FloatRewardV2Tests(unittest.TestCase):
    def test_verify_v2_and_harbor_task_float_reward_parity(self):
        v2_bytes = (VERIFY_V2_DIR / "float_reward.py").read_bytes()
        harbor_bytes = (TEMPLATES_DIR / "harbor-task" / "float_reward.py").read_bytes()
        self.assertEqual(v2_bytes, harbor_bytes)

    def test_hard_gate_zeroing_unlinks_stale_rubric_and_stale_json(self):
        """P2-10 regression: failed hard gate unlinks stale rubric.json AND stale reward.json when also_write_json=False."""
        with tempfile.TemporaryDirectory() as tmp:
            log_dir = Path(tmp)
            reward_txt = log_dir / "reward.txt"
            rubric_json = log_dir / "rubric.json"
            reward_json = log_dir / "reward.json"

            score = float_reward.write_rubric_reward_atomic(
                reward_txt,
                {"axis_a": 0.35, "axis_b": 0.25},
                reward=0.60,
                hard_gates={"correctness": True, "memory_safe": True},
            )
            self.assertAlmostEqual(score, 0.60)
            self.assertTrue(rubric_json.is_file())
            self.assertTrue(reward_json.is_file())

            # Hard gate failure with also_write_json=False must NOT leave stale reward.json=0.60!
            failed_score = float_reward.publish_gated_reward(
                reward_txt,
                hard_gates={"correctness": True, "memory_safe": False},
                score=0.95,
                rubric={"axis_a": 0.95},
                also_write_json=False,
            )
            self.assertEqual(failed_score, 0.0)
            self.assertEqual(reward_txt.read_text(encoding="utf-8"), "0.0\n")
            self.assertFalse(rubric_json.exists())
            self.assertFalse(reward_json.exists())

            # Hard gate failure with also_write_json=True writes {"reward": 0.0}
            failed_score2 = float_reward.publish_gated_reward(
                reward_txt,
                hard_gates={"correctness": False},
                score=0.95,
                also_write_json=True,
            )
            self.assertEqual(failed_score2, 0.0)
            self.assertEqual(json.loads(reward_json.read_text(encoding="utf-8")), {"reward": 0.0})

    def test_rubric_reconciliation_rejects_sum_mismatch(self):
        with tempfile.TemporaryDirectory() as tmp:
            reward_txt = Path(tmp) / "reward.txt"
            with self.assertRaisesRegex(ValueError, "differs from reward"):
                float_reward.write_rubric_reward_atomic(
                    reward_txt,
                    {"part1": 0.30, "part2": 0.20},
                    reward=0.55,
                )

    def test_anti_double_concavity_blocks_log_into_geometric_coupling(self):
        """P1-5 regression: roofline_log_bounded -> coupled_geometric_score MUST raise at runtime."""
        log_speed = float_reward.roofline_log_bounded(4.0, 1.0, 16.0)
        lin_vram = float_reward.roofline_linear(0.5, 1.0, 0.0, higher_is_better=False)
        self.assertIsInstance(log_speed, float)
        self.assertEqual(log_speed.curve_kind, "concave_log")

        # Stacking log roofline into geometric mean (sub-unit power w < 1) MUST fail!
        with self.assertRaisesRegex(ValueError, "anti-double-concave"):
            float_reward.coupled_geometric_score(
                {"speed": log_speed, "vram": lin_vram},
                weights={"speed": 0.7, "vram": 0.3},
            )

        # Explicitly declared concave curve name also rejected
        with self.assertRaisesRegex(ValueError, "anti-double-concave"):
            float_reward.coupled_geometric_score(
                {"speed": 0.5, "vram": 0.5},
                axis_curves={"speed": "log", "vram": "linear"},
            )

        # Safe pairings succeed: linear + geometric, and log + min_floor!
        lin_speed = float_reward.roofline_linear(4.0, 1.0, 16.0)
        self.assertGreater(
            float_reward.coupled_geometric_score({"speed": lin_speed, "vram": lin_vram}),
            0.0,
        )
        self.assertGreater(
            float_reward.coupled_min_floor_score(
                {"speed": log_speed, "vram": lin_vram},
                weights={"speed": 0.7, "vram": 0.3},
            ),
            0.0,
        )

    def test_hardware_anchor_zero_baseline_does_not_divide_by_zero(self):
        """P2-9 regression: baseline_metric=0.0 with higher_is_better=True must not raise ZeroDivisionError."""
        anchor = float_reward.HardwareAnchor("cpu-zero-base", baseline_metric=0.0, roofline_metric=100.0)
        res = float_reward.compute_hardware_anchored_efficiency(50.0, anchor, curve="linear")
        self.assertAlmostEqual(res["score"], 0.5)
        self.assertIsNone(res["speedup_vs_baseline"])
        self.assertAlmostEqual(res["roofline_fraction"], 0.5)


class CanonicalTemplatesAndSecurityRegressionTests(unittest.TestCase):
    CANONICAL_TEMPLATES = (
        ("python-gpu-verify-v2", 1, "performance"),
        ("triton-cuda-verify-v2", 1, "performance"),
        ("cpp-cmake-verify-v2", 0, "performance"),
        ("rust-cargo-verify-v2", 0, "performance"),
    )

    def test_p0_1_forged_worker_payloads_rejected_by_all_four_gold_graders(self):
        """P0-1 regression: forged self-reported worker payloads MUST fail parent verification."""
        py_gpu = _load_module("tpl_py_gpu_grade", TEMPLATES_DIR / "python-gpu-verify-v2/tests/grade.py")
        triton = _load_module("tpl_triton_grade", TEMPLATES_DIR / "triton-cuda-verify-v2/tests/grade.py")
        cpp = _load_module("tpl_cpp_grade", TEMPLATES_DIR / "cpp-cmake-verify-v2/tests/grade.py")
        rust = _load_module("tpl_rust_grade", TEMPLATES_DIR / "rust-cargo-verify-v2/tests/grade.py")

        # 1. Python GPU grader: honest raw output passes; forged self-reported fields rejected!
        inputs, _in_b64 = py_gpu.generate_round_inputs(12345, 64)
        honest_out = array.array("f", (x / (1.0 + math.exp(-x)) for x in inputs))
        self.assertTrue(
            py_gpu.verify_round_observation(
                inputs,
                {"output_f32_b64": base64.b64encode(honest_out.tobytes()).decode("ascii")},
            )
        )
        forged_wrong_bytes = array.array("f", [0.0] * len(inputs))
        self.assertFalse(
            py_gpu.verify_round_observation(
                inputs,
                {
                    "output_ok": True,
                    "cuda_available": True,
                    "device_type": "cuda",
                    "output_f32_b64": base64.b64encode(forged_wrong_bytes.tobytes()).decode("ascii"),
                },
            )
        )

        # 2. Triton CUDA grader: forged effective_gbps & allclose_fp32_ref rejected;
        # N-P1-1 regression: chained 32-repeat output passes, memoizing or skipping any repeat fails!
        k_inputs, _k_b64, k_scales, k_biases, k_weights = triton.generate_kernel_input(999, 8, 8, 32)
        k_honest = array.array(
            "f",
            triton.compute_chained_silu_reference(k_inputs, k_scales, k_biases, k_weights),
        )
        self.assertTrue(
            triton.verify_kernel_output(
                k_inputs,
                {"output_f32_b64": base64.b64encode(k_honest.tobytes()).decode("ascii")},
                repeat_scales=k_scales,
                repeat_biases=k_biases,
                repeat_weights=k_weights,
            )
        )
        # Memoizing candidate: runs kernel once on x0 and reuses that single output across all 32 repeats.
        memoized_out = array.array(
            "f",
            (
                (x / (1.0 + math.exp(-x))) * (sum(k_weights) / len(k_weights))
                for x in k_inputs
            ),
        )
        self.assertFalse(
            triton.verify_kernel_output(
                k_inputs,
                {"output_f32_b64": base64.b64encode(memoized_out.tobytes()).decode("ascii")},
                repeat_scales=k_scales,
                repeat_biases=k_biases,
                repeat_weights=k_weights,
            )
        )
        # Skipping even 1 of the 32 repeats fails verification!
        skipped_weights = list(k_weights)
        skipped_weights[15] = 0.0
        skipped_out = array.array(
            "f",
            triton.compute_chained_silu_reference(k_inputs, k_scales, k_biases, skipped_weights),
        )
        self.assertFalse(
            triton.verify_kernel_output(
                k_inputs,
                {"output_f32_b64": base64.b64encode(skipped_out.tobytes()).decode("ascii")},
                repeat_scales=k_scales,
                repeat_biases=k_biases,
                repeat_weights=k_weights,
            )
        )
        self.assertFalse(
            triton.verify_kernel_output(
                k_inputs,
                {
                    "allclose_fp32_ref": True,
                    "effective_gbps": 1600.0,
                    "non_aliased": True,
                    "output_f32_b64": base64.b64encode(array.array("f", [1.0] * 64).tobytes()).decode("ascii"),
                },
                repeat_scales=k_scales,
                repeat_biases=k_biases,
                repeat_weights=k_weights,
            )
        )

        # 3. C++ grader: honest checksum + samples pass; forged status="ok" + fake checksum rejected!
        cpp_indices = [0, 7, 15, 63]
        cpp_honest = {
            "checksum": cpp.compute_reference_checksum(42, 64),
            "sample_bits": [cpp.reference_element_f32_bits(42, idx) for idx in cpp_indices],
        }
        self.assertTrue(
            cpp.verify_cpp_observation(42, 64, cpp_indices, cpp_honest, verify_full_checksum=True)
        )
        self.assertFalse(
            cpp.verify_cpp_observation(
                42,
                64,
                cpp_indices,
                {"status": "ok", "checksum": 12345, "sample_bits": [0, 0, 0, 0], "peak_rss_bytes": 1},
                verify_full_checksum=True,
            )
        )

        # 4. Rust grader: honest checksum passes; forged status="ok" + wrong checksum rejected!
        rs_cksum = rust.compute_reference_checksum(77, 128)
        self.assertTrue(rust.verify_rust_observation(77, 128, {"checksum": rs_cksum}))
        self.assertFalse(rust.verify_rust_observation(77, 128, {"status": "ok", "checksum": rs_cksum ^ 1}))

    def test_live_cpp_driver_compile_execute_parent_verify_and_kernel_rss(self):
        """End-to-end execution of C++ gold template driver against parent reference & kernel wait4 RSS."""
        if shutil.which("g++") is None and shutil.which("clang++") is None:
            self.skipTest("no C++ compiler available")
        cpp = _load_module("tpl_cpp_grade_live", TEMPLATES_DIR / "cpp-cmake-verify-v2/tests/grade.py")
        with tempfile.TemporaryDirectory() as tmp:
            work = Path(tmp)
            os.chmod(work, 0o755)
            snap = work / "snap"
            snap.mkdir()
            try:
                with patch.object(cpp.phase_isolator, "isolate_phase") as mock_iso:
                    drv = cpp._build_candidate_and_driver(snap, work, 2)
                mock_iso.assert_called_once_with(cpp.UNPRIV_UID, check_gpu=False)
                self.assertEqual(stat.S_IMODE(drv.parent.stat().st_mode), 0o555)
                self.assertEqual(stat.S_IMODE(drv.stat().st_mode), 0o555)
                with patch.object(cpp, "TIMED_ELEMENTS", 8192):
                    ok, stats, rss = cpp._run_native_driver_rounds(drv, work)
                self.assertTrue(ok)
                self.assertGreater(stats.median_sec, 0.0)
                self.assertGreater(rss, 0)
            finally:
                ipc_harness._chmod_dirs_nofollow(work, 0o700)

    def test_p1_6_test_sh_trap_unconditionally_overwrites_preplanted_reward_json(self):
        """P1-6 regression: all 4 test.sh traps must overwrite pre-planted reward.json on failure."""
        for tpl_name, _gpus, _ttype in self.CANONICAL_TEMPLATES:
            test_sh_text = (TEMPLATES_DIR / tpl_name / "tests" / "test.sh").read_text(encoding="utf-8")
            self.assertNotIn("! -s /logs/verifier/reward.json", test_sh_text)
            with tempfile.TemporaryDirectory() as tmp:
                log_dir = Path(tmp)
                (log_dir / "reward.json").write_text('{"reward": 1.0}\n', encoding="utf-8")
                (log_dir / "reward.txt").write_text("1.0\n", encoding="utf-8")
                (log_dir / "rubric.json").write_text('{"reward": 1.0, "rubric": {"x": 1.0}}\n', encoding="utf-8")

                # Execute the exact fail_closed trap body against temp log_dir with rc=1
                script = (
                    test_sh_text.replace("/logs/verifier", str(log_dir))
                    .replace("chmod 700 /tests", "true")
                    .replace("python3 -I -B /tests/grade.py", "exit 1")
                )
                proc = subprocess.run(["bash", "-c", script], capture_output=True, text=True, check=False)
                self.assertEqual(proc.returncode, 1)
                self.assertEqual((log_dir / "reward.txt").read_text(encoding="utf-8"), "0.0\n")
                self.assertEqual(json.loads((log_dir / "reward.json").read_text(encoding="utf-8")), {"reward": 0.0})
                self.assertFalse((log_dir / "rubric.json").exists())

    def test_all_four_canonical_templates_syntax_permissions_and_gate_cr_clean(self):
        for tpl_name, gpus, task_type in self.CANONICAL_TEMPLATES:
            tpl_dir = TEMPLATES_DIR / tpl_name
            self.assertTrue((tpl_dir / "README.md").is_file(), f"missing README in {tpl_name}")
            test_sh = tpl_dir / "tests" / "test.sh"
            self.assertTrue(test_sh.is_file(), f"missing test.sh in {tpl_name}")

            sh_check = subprocess.run(
                ["bash", "-n", str(test_sh)],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(sh_check.returncode, 0, f"bash -n failed for {tpl_name}: {sh_check.stderr}")

            grade_src = (tpl_dir / "tests" / "grade.py").read_text(encoding="utf-8")
            # P0-2 / P1-11 invariants on every template grader
            self.assertIn("os.chmod(work_root, 0o755)", grade_src)
            self.assertNotIn("agent_uid = phase_isolator.DEFAULT_UNPRIV_UID", grade_src)
            self.assertNotIn("agent_uid = UNPRIV_UID", grade_src)

            for py_file in sorted((tpl_dir / "tests").glob("*.py")):
                ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))

            example_manifest = json.loads(
                (tpl_dir / "validation" / "ci-cases.example.json").read_text(encoding="utf-8")
            )
            with tempfile.TemporaryDirectory() as tmp:
                repo = Path(tmp)
                tdir = repo / "tasks" / f"sample-{tpl_name}"
                (tdir / "tests").mkdir(parents=True)
                (tdir / "validation").mkdir(parents=True)
                gpu_line = f'gpus = {gpus}\ngpu_types = ["A100"]\n' if gpus else "gpus = 0\n"
                (tdir / "task.toml").write_text(
                    "[metadata]\n"
                    'domain = "inference"\n'
                    f'task_type = "{task_type}"\n'
                    "[environment]\n"
                    'workdir = "/workspace/repo"\n'
                    f"{gpu_line}",
                    encoding="utf-8",
                )
                for src in (tpl_dir / "tests").iterdir():
                    if src.is_file():
                        shutil.copyfile(src, tdir / "tests" / src.name)
                (tdir / "validation" / "ci-cases.json").write_text(
                    json.dumps(example_manifest, indent=2) + "\n",
                    encoding="utf-8",
                )
                rep = gate3.run_verifier_anti_patterns(repo, tasks=[f"sample-{tpl_name}"], strict=True)
                self.assertEqual(
                    rep["status"],
                    "pass",
                    f"Canonical template {tpl_name} failed Gate 3/CR strict: {rep['findings']}",
                )


if __name__ == "__main__":
    unittest.main()
