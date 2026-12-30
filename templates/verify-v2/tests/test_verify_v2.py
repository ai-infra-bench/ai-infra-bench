"""Comprehensive unit tests for Verify v2 shared runtime and canonical templates."""

from __future__ import annotations

import ast
import errno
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
            # Verified startup keepalive child (exempt)
            _write_proc_entry(proc_root, 2, uid=65534, ppid=1, starttime=110, cmdline=["sleep", "infinity"])
            # Spoofed late-started keepalive (must be killed!)
            _write_proc_entry(proc_root, 300, uid=65534, ppid=1, starttime=5000, cmdline=["sleep", "infinity"])
            # Ordinary lingering agent worker (must be killed!)
            _write_proc_entry(proc_root, 301, uid=65534, ppid=250, starttime=2000, cmdline=["python3", "agent.py"])
            # Root process (must never be targeted)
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

    def test_zero_process_assertion_and_non_convergence_fail_closed(self):
        with tempfile.TemporaryDirectory() as tmp:
            proc_root = Path(tmp)
            _write_proc_entry(proc_root, 1, uid=0, ppid=0, starttime=100, cmdline=["/sbin/init"])
            _write_proc_entry(proc_root, 500, uid=65534, ppid=1, starttime=9000, cmdline=["python3", "rogue.py"])

            with self.assertRaises(phase_isolator.PhaseIsolationError):
                phase_isolator.assert_zero_agent_processes(65534, proc_root=proc_root, self_pid=99999)

            # Stubborn process that survives fake_kill fails closed after max_rounds
            with self.assertRaises(phase_isolator.PhaseIsolationError):
                phase_isolator.terminate_agent_processes_strict(
                    65534,
                    max_rounds=3,
                    proc_root=proc_root,
                    sleep_sec=0.0,
                    kill_fn=lambda _pid, _sig: None,
                    self_pid=99999,
                )

    def test_foreign_gpu_compute_pid_fails_closed(self):
        own_pid = os.getpid()
        # Only own PID -> passes
        backend, foreign = phase_isolator.assert_zero_foreign_gpu_compute_pids(
            allowed_pids={own_pid},
            query_fn=lambda: ([phase_isolator.GpuComputeProcess(pid=own_pid, device_index=0, used_memory_bytes=1024)], "mock"),
        )
        self.assertEqual(backend, "mock")
        self.assertEqual(foreign, ())

        # Foreign PID -> fails closed
        with self.assertRaisesRegex(phase_isolator.PhaseIsolationError, "foreign GPU compute PID"):
            phase_isolator.assert_zero_foreign_gpu_compute_pids(
                allowed_pids={own_pid},
                query_fn=lambda: (
                    [phase_isolator.GpuComputeProcess(pid=own_pid + 42, device_index=0, used_memory_bytes=2048)],
                    "mock",
                ),
            )

        # Unavailable required probe -> fails closed
        def failing_probe():
            raise phase_isolator.PhaseIsolationError("no GPU")

        with self.assertRaises(phase_isolator.PhaseIsolationError):
            phase_isolator.assert_zero_foreign_gpu_compute_pids(query_fn=failing_probe, require_gpu_probe=True)


class ProfilerTests(unittest.TestCase):
    def test_nvml_v2_pre_import_baseline_window_polling_and_foreign_pid_guard(self):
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
        # Starting before capture_pre_import_baseline must fail closed
        with self.assertRaises(profiler.ProfilerError):
            prof.start()

        base = prof.capture_pre_import_baseline()
        self.assertEqual(base.total_used_bytes, 200_000_000)
        with prof.window(allowed_pids={os.getpid()}):
            time.sleep(0.03)
        rep = prof.report
        assert rep is not None
        self.assertEqual(rep.baseline_vram_bytes, 200_000_000)
        self.assertEqual(rep.peak_vram_bytes, 900_000_000)
        self.assertEqual(rep.delta_peak_vram_bytes, 700_000_000)
        self.assertGreaterEqual(rep.sample_count, 2)
        self.assertEqual(rep.foreign_pids, ())

        # Foreign PID appearing mid-window must fail closed on stop()
        foreign_prof = profiler.ParentNvmlProfiler(
            poll_interval_sec=0.005,
            sampler=lambda: profiler.GpuMemorySnapshot(2.0, 300_000_000, (300_000_000,), (999999,), "mock_nvml"),
            enforce_no_foreign_pids=True,
        )
        foreign_prof.capture_pre_import_baseline()
        with self.assertRaisesRegex(profiler.ProfilerError, "foreign GPU compute PID"):
            with foreign_prof.window(allowed_pids={os.getpid()}):
                time.sleep(0.01)

    def test_dual_sided_drift_gate_catches_both_slowdown_and_speedup_and_retries(self):
        # Slowdown (post >> pre) fails closed
        slow_seq = iter([1.0, 1.30])
        with self.assertRaises(profiler.DriftGateError):
            profiler.measure_with_drift_gate(
                lambda: "ok",
                probe_fn=lambda: next(slow_seq),
                max_drift=0.15,
                max_retries=0,
            )

        # Speedup (post << pre) ALSO fails closed (dual-sided!)
        fast_seq = iter([1.30, 1.0])
        with self.assertRaises(profiler.DriftGateError):
            profiler.measure_with_drift_gate(
                lambda: "ok",
                probe_fn=lambda: next(fast_seq),
                max_drift=0.15,
                max_retries=0,
            )

        # Transient spike on attempt 1 recovers on attempt 2
        retry_seq = iter([1.0, 1.40, 1.0, 1.04])
        val, rep = profiler.measure_with_drift_gate(
            lambda: 42,
            probe_fn=lambda: next(retry_seq),
            max_drift=0.10,
            max_retries=2,
            retry_cooldown_sec=0.0,
        )
        self.assertEqual(val, 42)
        self.assertEqual(rep.attempts, 2)
        self.assertAlmostEqual(rep.drift_ratio, 0.04, places=6)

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
        self.assertEqual(stats.warmup_rounds, 2)
        self.assertGreater(stats.median_sec, 0.0)

        # High CV fails closed when max_cv is set
        with self.assertRaisesRegex(profiler.ProfilerError, "timing CV"):
            profiler.compute_timing_stats([0.1, 0.1, 0.1, 0.1, 5.0], max_cv=0.10)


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

            # Oversized frame rejected
            with self.assertRaisesRegex(ipc_harness.IpcHarnessError, "exceeds max_bytes"):
                ipc_harness.send_framed_message(w_fd, {"pad": "x" * 200}, max_bytes=64)
        finally:
            os.close(r_fd)
            os.close(w_fd)

    def test_sealed_memfd_buffer_enforces_readonly_seal(self):
        payload = b"sealed-input-tensor-payload-v2"
        with ipc_harness.SealedMemfdBuffer("test_seal") as buf:
            self.assertFalse(os.get_inheritable(buf.fileno()))
            sealed = buf.write_and_seal_readonly(payload)
            self.assertEqual(buf.read_bytes(), payload)
            with self.assertRaises(ipc_harness.IpcHarnessError):
                buf.write_bytes(b"overwrite")
            if buf.is_memfd and sealed:
                # Kernel-level F_SEAL_WRITE must reject raw os.write with EPERM!
                with self.assertRaises(OSError) as ctx:
                    os.write(buf.fileno(), b"tamper")
                self.assertEqual(ctx.exception.errno, errno.EPERM)

    def test_commit_then_reveal_closure_sealed_bootstrap_and_tamper_rejection(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            snap = root / "candidate_snapshot"
            snap.mkdir()
            (snap / "cand_mod.py").write_text(
                "def compute(x):\n    return x * 3 + 1\n",
                encoding="utf-8",
            )
            honest_worker = root / "worker_honest.py"
            honest_worker.write_text(
                f"import argparse, sys\n"
                f"sys.path.insert(0, {str(VERIFY_V2_DIR)!r})\n"
                f"import ipc_harness\n"
                f"p = argparse.ArgumentParser()\n"
                f"p.add_argument('--cmd-fd', type=int, required=True)\n"
                f"p.add_argument('--obs-fd', type=int, required=True)\n"
                f"args = p.parse_args()\n"
                f"main_keys = sorted(sys.modules['__main__'].__dict__.keys())\n"
                f"import cand_mod\n"
                f"def on_round(idx, payload):\n"
                f"    return {{'idx': idx, 'y': cand_mod.compute(payload['x']), 'bootstrap_leaked': '_bootstrap_sealed' in main_keys}}\n"
                f"ipc_harness.worker_commit_then_reveal_loop(args.cmd_fd, args.obs_fd, on_round)\n",
                encoding="utf-8",
            )

            with ipc_harness.CommitThenRevealSession(
                honest_worker,
                snap,
                use_setpriv=False,
                timeout_sec=15.0,
            ) as sess:
                for i in range(5):
                    res = sess.execute_round(i, {"x": i + 2})
                    self.assertEqual(res.observation["y"], (i + 2) * 3 + 1)
                    # Closure-sealed bootstrap MUST scrub `_bootstrap_sealed` from __main__.__dict__
                    self.assertFalse(res.observation["bootstrap_leaked"])
                    self.assertEqual(len(res.commit_sha256), 64)
                    self.assertGreater(res.parent_elapsed_sec, 0.0)
                rc, _out, _err = sess.finish()
                self.assertEqual(rc, 0)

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

    def test_hard_gate_zeroing_unlinks_stale_rubric(self):
        with tempfile.TemporaryDirectory() as tmp:
            log_dir = Path(tmp)
            reward_txt = log_dir / "reward.txt"
            rubric_json = log_dir / "rubric.json"
            reward_json = log_dir / "reward.json"

            # First publish a passing rubric reward
            score = float_reward.write_rubric_reward_atomic(
                reward_txt,
                {"axis_a": 0.35, "axis_b": 0.25},
                reward=0.60,
                hard_gates={"correctness": True, "memory_safe": True},
            )
            self.assertAlmostEqual(score, 0.60)
            self.assertTrue(rubric_json.is_file())
            self.assertEqual(stat.S_IMODE(reward_txt.stat().st_mode), 0o644)
            self.assertEqual(stat.S_IMODE(reward_json.stat().st_mode), 0o644)
            self.assertEqual(stat.S_IMODE(rubric_json.stat().st_mode), 0o644)

            # Now fail a hard gate -> MUST zero reward and UNLINK rubric.json!
            failed_score = float_reward.publish_gated_reward(
                reward_txt,
                hard_gates={"correctness": True, "memory_safe": False},
                score=0.95,
                rubric={"axis_a": 0.95},
            )
            self.assertEqual(failed_score, 0.0)
            self.assertEqual(reward_txt.read_text(encoding="utf-8"), "0.0\n")
            self.assertEqual(json.loads(reward_json.read_text(encoding="utf-8")), {"reward": 0.0})
            self.assertFalse(rubric_json.exists())

    def test_rubric_reconciliation_rejects_sum_mismatch(self):
        with tempfile.TemporaryDirectory() as tmp:
            reward_txt = Path(tmp) / "reward.txt"
            with self.assertRaisesRegex(ValueError, "differs from reward"):
                float_reward.write_rubric_reward_atomic(
                    reward_txt,
                    {"part1": 0.30, "part2": 0.20},
                    reward=0.55,
                )

    def test_multi_axis_coupling_forbids_linear_tradeoff(self):
        # Collapsing one axis to 0.0 collapses both coupled helpers to 0.0
        self.assertEqual(
            float_reward.coupled_min_floor_score({"speed": 1.0, "memory": 0.0}),
            0.0,
        )
        self.assertEqual(
            float_reward.coupled_min_floor_score(
                {"speed": 1.0, "memory": 0.0},
                weights={"speed": 0.8, "memory": 0.2},
            ),
            0.0,
        )
        self.assertEqual(
            float_reward.coupled_geometric_score({"speed": 1.0, "memory": 0.0}),
            0.0,
        )
        # Balanced perfection yields 1.0
        self.assertAlmostEqual(
            float_reward.coupled_min_floor_score(
                {"speed": 1.0, "memory": 1.0},
                weights={"speed": 0.7, "memory": 0.3},
            ),
            1.0,
        )
        self.assertAlmostEqual(
            float_reward.coupled_geometric_score(
                {"speed": 0.64, "memory": 0.25},
                weights={"speed": 0.5, "memory": 0.5},
            ),
            math.sqrt(0.64 * 0.25),
        )
        # Rejects < 2 axes and concave floor_power < 1
        with self.assertRaises(ValueError):
            float_reward.coupled_geometric_score({"only_one": 0.5})
        with self.assertRaises(ValueError):
            float_reward.coupled_min_floor_score({"a": 0.5, "b": 0.5}, floor_power=0.5)

    def test_roofline_curves_anti_double_concave_and_hardware_anchor(self):
        self.assertAlmostEqual(float_reward.roofline_linear(15.0, 10.0, 20.0), 0.5)
        self.assertEqual(float_reward.roofline_linear(5.0, 10.0, 20.0), 0.0)
        self.assertEqual(float_reward.roofline_linear(30.0, 10.0, 20.0), 1.0)
        self.assertAlmostEqual(
            float_reward.roofline_linear(15.0, 20.0, 10.0, higher_is_better=False),
            0.5,
        )

        # Log-bounded roofline
        self.assertAlmostEqual(
            float_reward.roofline_log_bounded(4.0, 1.0, 16.0, higher_is_better=True),
            0.5,
        )
        self.assertAlmostEqual(
            float_reward.roofline_log_bounded(4.0, 16.0, 1.0, higher_is_better=False),
            0.5,
        )
        # Anti-double-concave guard rejects gamma < 1.0 and stacked concave transforms
        with self.assertRaisesRegex(ValueError, "anti-double-concave"):
            float_reward.roofline_log_bounded(4.0, 1.0, 16.0, gamma=0.5)
        with self.assertRaisesRegex(ValueError, "anti-double-concave"):
            float_reward.assert_no_double_concavity(["log", "sqrt"])
        float_reward.assert_no_double_concavity(["log", "linear"])

        # Cross-hardware anchor
        a100 = float_reward.HardwareAnchor("a100", baseline_metric=400.0, roofline_metric=1600.0, metric_unit="GB/s")
        res = float_reward.compute_hardware_anchored_efficiency(1000.0, a100, curve="linear")
        self.assertAlmostEqual(res["score"], 0.5)
        self.assertAlmostEqual(res["speedup_vs_baseline"], 2.5)
        self.assertAlmostEqual(res["roofline_fraction"], 1000.0 / 1600.0)


class CanonicalTemplatesValidationTests(unittest.TestCase):
    CANONICAL_TEMPLATES = (
        ("python-gpu-verify-v2", 1, "performance"),
        ("triton-cuda-verify-v2", 1, "performance"),
        ("cpp-cmake-verify-v2", 0, "performance"),
        ("rust-cargo-verify-v2", 0, "performance"),
    )

    def test_all_four_canonical_templates_syntax_and_gate_cr_clean(self):
        for tpl_name, gpus, task_type in self.CANONICAL_TEMPLATES:
            tpl_dir = TEMPLATES_DIR / tpl_name
            self.assertTrue((tpl_dir / "README.md").is_file(), f"missing README in {tpl_name}")
            test_sh = tpl_dir / "tests" / "test.sh"
            self.assertTrue(test_sh.is_file(), f"missing test.sh in {tpl_name}")

            # Validate bash syntax
            sh_check = subprocess.run(
                ["bash", "-n", str(test_sh)],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(sh_check.returncode, 0, f"bash -n failed for {tpl_name}: {sh_check.stderr}")

            # Validate Python AST syntax for every .py file in template
            for py_file in sorted((tpl_dir / "tests").glob("*.py")):
                ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))

            # Validate example manifest JSON and materialize synthetic task to run Gate 3 + Gate CR strict!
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
