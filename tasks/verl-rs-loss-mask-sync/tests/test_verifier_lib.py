"""Regression tests for verifier process cleanup and reward publication."""

import json
import os
from pathlib import Path
import signal
import stat
import tempfile
import unittest

import verl_verifier_lib as verifier_lib


class VerifierTests(unittest.TestCase):
    def test_zero_exit_and_stdout_cannot_replace_observations(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            root.chmod(0o755)
            worker = root / "worker.py"
            for code in ("raise SystemExit(0)", "import os; os._exit(0)"):
                with self.subTest(code=code):
                    worker.write_text(
                        'print("{\\"reward\\":1}", flush=True)\n' + code + "\n",
                        encoding="utf-8",
                    )
                    worker.chmod(0o644)
                    with self.assertRaisesRegex(RuntimeError, "missing worker observation"):
                        verifier_lib.run_unprivileged_observation_worker(worker, root, {})

    @unittest.skipUnless(os.geteuid() == 0, "requires root-owned reward publication")
    def test_stale_rewards_are_quarantined_and_replaced(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            unrelated = root / "unrelated"
            unrelated.write_text("preserve", encoding="utf-8")
            logs = root / "verifier"
            logs.mkdir(mode=0o777)
            text = logs / "reward.txt"
            report = logs / "reward.json"
            manifest = logs / "manifest.json"
            text.symlink_to(unrelated)
            report.mkdir()
            (report / "nested").touch()
            manifest.write_text('{"reward":1}', encoding="utf-8")
            verifier_lib.sanitize_verifier_log_dir(logs, additional_names=("manifest.json",))
            verifier_lib.write_reward_atomic(text, 0)
            self.assertEqual(text.read_text(), "0\n")
            self.assertEqual(json.loads(report.read_text()), {"reward": 0})
            self.assertEqual(unrelated.read_text(), "preserve")
            self.assertFalse(manifest.exists())
            self.assertEqual(stat.S_IMODE(logs.stat().st_mode), 0o755)
            for reward in (text, report):
                self.assertEqual(stat.S_IMODE(reward.lstat().st_mode), 0o644)
                self.assertFalse(reward.is_symlink())

    def test_zombie_leader_with_live_thread_is_killed(self):
        with tempfile.TemporaryDirectory() as directory:
            proc = Path(directory)
            leader = proc / "42"
            worker = leader / "task" / "43"
            worker.mkdir(parents=True)
            (leader / "status").write_text("Uid:\t1000\t1000\t1000\t1000\n")

            def write_stat(path, state):
                path.write_text(f"42 (fixture) {state} " + " ".join(["1"] * 19))

            write_stat(leader / "stat", "Z")
            write_stat(worker / "stat", "S")
            calls = []

            def kill(pid, sig):
                calls.append((pid, sig))
                write_stat(worker / "stat", "Z")

            report = verifier_lib.terminate_agent_processes(
                1000, proc_root=proc, kill_fn=kill, sleep_sec=0, self_pid=2,
            )
            self.assertTrue(report["converged"])
            self.assertEqual(calls, [(42, signal.SIGKILL)])


if __name__ == "__main__":
    unittest.main()
