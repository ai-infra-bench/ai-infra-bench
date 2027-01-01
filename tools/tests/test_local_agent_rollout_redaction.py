"""Unit tests for secret redaction in tools/local_agent_rollout.sh and local tool flags."""

from __future__ import annotations

import json
import os
from pathlib import Path
import stat
import subprocess
import sys
import tempfile
import unittest

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "tools"))
import local_task_validation


class LocalAgentRolloutRedactionTests(unittest.TestCase):
    def test_secrets_are_redacted_before_writing_harbor_log(self):
        fake_openai = "sk-test-fake-openai-secret-9876543210"
        fake_xai = "xai-secret-value-abcdef123456"
        fake_custom = "custom-token-xyz987654"
        with tempfile.TemporaryDirectory() as raw_tmp:
            tmp = Path(raw_tmp)
            scratch = tmp / "scratch"
            scratch.mkdir()

            rollout_env = tmp / "rollout.env"
            rollout_env.write_text(
                f"OPENAI_API_KEY={fake_openai}\n"
                f"XAI_API_KEY={fake_xai}\n"
                f"MY_PROVIDER_TOKEN={fake_custom}\n",
                encoding="utf-8",
            )

            # Stub harbor binary that echoes raw secrets to stdout and stderr and writes result.json
            stub_harbor = tmp / "fake-harbor"
            stub_harbor.write_text(
                "#!/usr/bin/env python3\n"
                "import json, os, sys\n"
                "from pathlib import Path\n"
                "args = sys.argv[1:]\n"
                "jobs_dir = Path(args[args.index('--jobs-dir') + 1])\n"
                "job_name = args[args.index('--job-name') + 1]\n"
                "print('DEBUG leaked openai=' + os.environ.get('OPENAI_API_KEY', ''))\n"
                "print('DEBUG leaked xai=' + os.environ.get('XAI_API_KEY', ''), file=sys.stderr)\n"
                "print('DEBUG leaked custom=' + os.environ.get('MY_PROVIDER_TOKEN', ''))\n"
                "job_dir = jobs_dir / job_name\n"
                "job_dir.mkdir(parents=True, exist_ok=True)\n"
                "(job_dir / 'result.json').write_text(json.dumps({'stats': {'n_completed_trials': 1}}))\n",
                encoding="utf-8",
            )
            stub_harbor.chmod(stub_harbor.stat().st_mode | stat.S_IXUSR)

            env = {
                **os.environ,
                "ROLLOUT_ENV": str(rollout_env),
                "AI_INFRA_SCRATCH": str(scratch),
                "ROLLOUT_USE_PROXY": "public",
                "ROLLOUT_SKIP_PREFLIGHT": "1",
                "HARBOR_BIN": str(stub_harbor),
            }
            proc = subprocess.run(
                [
                    "bash",
                    str(REPO_ROOT / "tools" / "local_agent_rollout.sh"),
                    "vllm-cpu-offload-reset-inflight",
                    "example/image:local",
                    "gpt-test",
                    "0.05",
                    "codex",
                ],
                cwd=REPO_ROOT,
                env=env,
                text=True,
                capture_output=True,
                check=False,
            )
            self.assertEqual(proc.returncode, 0, f"stdout={proc.stdout}\nstderr={proc.stderr}")

            logs = list((scratch / "harbor-jobs" / "rollouts").glob("*.harbor.log"))
            self.assertEqual(len(logs), 1)
            log_text = logs[0].read_text(encoding="utf-8")
            self.assertIn("[REDACTED]", log_text)
            for secret in (fake_openai, fake_xai, fake_custom):
                self.assertNotIn(secret, log_text)
                self.assertNotIn(secret, proc.stdout)
                self.assertNotIn(secret, proc.stderr)


class LocalTaskValidationFlagsTests(unittest.TestCase):
    def test_ci_parity_and_harbor_bin_args(self):
        cmd_cpu = local_task_validation.build_harbor_run_args(
            ["/opt/harbor/bin/harbor"],
            case_dir=Path("/tmp/case"),
            agent="oracle",
            jobs_dir=Path("/tmp/jobs"),
            job_name="demo--oracle",
            ci_parity=True,
            gpu_count=0,
        )
        self.assertIn("--cpus", cmd_cpu)
        self.assertEqual(cmd_cpu[cmd_cpu.index("--cpus") + 1], "limit")
        self.assertEqual(cmd_cpu[cmd_cpu.index("--memory") + 1], "limit")
        self.assertEqual(cmd_cpu[cmd_cpu.index("--override-cpus") + 1], "4")

        cmd_gpu = local_task_validation.build_harbor_run_args(
            local_task_validation.resolve_harbor_command("uvx --from harbor==0.22.0 harbor"),
            case_dir=Path("/tmp/case"),
            agent="oracle",
            jobs_dir=Path("/tmp/jobs"),
            job_name="demo--oracle",
            ci_parity=True,
            gpu_count=1,
        )
        self.assertEqual(cmd_gpu[:4], ["uvx", "--from", "harbor==0.22.0", "harbor"])
        self.assertEqual(cmd_gpu[cmd_gpu.index("--cpus") + 1], "limit")
        self.assertNotIn("--override-cpus", cmd_gpu)

        cmd_local = local_task_validation.build_harbor_run_args(
            ["harbor"],
            case_dir=Path("/tmp/case"),
            agent="nop",
            jobs_dir=Path("/tmp/jobs"),
            job_name="demo--base",
            ci_parity=False,
            gpu_count=0,
        )
        self.assertEqual(cmd_local[cmd_local.index("--cpus") + 1], "ignore")
        self.assertEqual(cmd_local[cmd_local.index("--memory") + 1], "ignore")


class LocalPreflightFallbackTests(unittest.TestCase):
    def test_preflight_falls_back_to_python3_when_node_missing(self):
        with tempfile.TemporaryDirectory() as raw_tmp:
            tmp = Path(raw_tmp)
            fake_docker = tmp / "docker"
            # Simulate `docker image inspect` -> amd64, `--entrypoint node` -> fail (no node),
            # `--entrypoint python3` -> print 0.2 ms drift.
            fake_docker.write_text(
                "#!/usr/bin/env bash\n"
                "if [ \"$1\" = image ] && [ \"$2\" = inspect ]; then echo amd64; exit 0; fi\n"
                "for arg in \"$@\"; do\n"
                "  if [ \"$arg\" = node ]; then exit 127; fi\n"
                "  if [ \"$arg\" = python3 ]; then echo 0.2; exit 0; fi\n"
                "done\n"
                "exit 1\n",
                encoding="utf-8",
            )
            fake_docker.chmod(fake_docker.stat().st_mode | stat.S_IXUSR)
            env = {
                **os.environ,
                "PATH": f"{tmp}:{os.environ.get('PATH', '')}",
                "PREFLIGHT_CLOCK_SAMPLE_SEC": "1",
            }
            proc = subprocess.run(
                ["bash", str(REPO_ROOT / "tools" / "local_preflight.sh"), "example/py:local"],
                cwd=REPO_ROOT,
                env=env,
                text=True,
                capture_output=True,
                check=False,
            )
            self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
            self.assertIn("differ by 0.2 ms", proc.stdout)
            self.assertNotIn("clock check skipped", proc.stdout)


if __name__ == "__main__":
    unittest.main()
