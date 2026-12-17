# SPDX-License-Identifier: Apache-2.0
"""Tests for the local developer CLI."""

from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import subprocess
import sys
import unittest
from unittest.mock import call, patch

TOOLS_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TOOLS_DIR))
import benchctl


class BenchctlTests(unittest.TestCase):
    def test_help_lists_all_commands(self):
        result = subprocess.run([sys.executable, "-B", str(TOOLS_DIR / "benchctl.py"), "--help"],
                                capture_output=True, text=True, check=True)
        for name in (*benchctl.TOOLS, "doctor", "validate", "normalize"):
            self.assertIn(name, result.stdout)
        self.assertIn("usage:", result.stdout)

    def test_dispatch_passes_arguments_and_exit_codes_through(self):
        with patch.object(benchctl.subprocess, "call", return_value=7) as run:
            result = benchctl.main(["local-validate", "--ci-parity", "slug", "image", "base"])
        self.assertEqual(result, 7)
        run.assert_called_once_with(
            [sys.executable, "-B", str(TOOLS_DIR / "local_task_validation.py"), "--ci-parity",
             "slug", "image", "base"], cwd=benchctl.REPO_ROOT,
        )
        with patch.object(benchctl.subprocess, "call", return_value=0) as run:
            benchctl.main(["rollout", "slug", "image"])
        run.assert_called_once_with(
            ["bash", str(TOOLS_DIR / "local_agent_rollout.sh"), "slug", "image"], cwd=benchctl.REPO_ROOT,
        )

    def test_validate_and_normalize_call_all_expected_checks(self):
        with patch.object(benchctl.subprocess, "call", side_effect=[4, 0, 0, 0]) as run:
            self.assertEqual(benchctl.main(["validate"]), 4)
        self.assertEqual(run.call_args_list, [
            call(benchctl.script_command(benchctl.TASK_CI, "validate"), cwd=benchctl.REPO_ROOT),
            *(call(benchctl.script_command(script, "--check"), cwd=benchctl.REPO_ROOT)
              for script in benchctl.NORMALIZERS),
        ])
        with patch.object(benchctl.subprocess, "call", return_value=0) as run:
            self.assertEqual(benchctl.main(["normalize"]), 0)
        self.assertEqual(run.call_args_list, [
            call(benchctl.script_command(script), cwd=benchctl.REPO_ROOT) for script in benchctl.NORMALIZERS
        ])

    def test_doctor_json_reports_schema_and_legacy_harbor(self):
        def outcome(command, **kwargs):
            detail = "harbor 0.22.0" if command[-1] == "--version" else "checked"
            return subprocess.CompletedProcess(command, 0, stdout=detail, stderr="")

        output = io.StringIO()
        with patch.dict(benchctl.os.environ, {"HARBOR_BIN": "harbor", "AI_INFRA_RUNNER_CLASSES_OVERLAY": ""}), \
             patch.object(benchctl.subprocess, "run", side_effect=outcome) as run, redirect_stdout(output):
            self.assertEqual(benchctl.main(["doctor", "--json"]), 0)
        result = json.loads(output.getvalue())
        self.assertEqual(set(result), {"schema_version", "ok", "checks"})
        self.assertEqual(result["schema_version"], "ai_infra_bench_doctor.v1")
        self.assertTrue(result["ok"])
        checks = result["checks"]
        self.assertEqual(set(checks), {"python", "docker", "harbor", "projects", "runner_classes",
                                       "normalizers", "validation"})
        self.assertEqual(checks["harbor"]["compatibility"], "legacy verifier log handling")
        self.assertEqual(checks["harbor"]["version"], "0.22.0")
        self.assertIn("vllm", checks["projects"]["names"])
        self.assertIn("CPU", checks["runner_classes"]["names"])
        self.assertIsNone(checks["runner_classes"]["overlay"])
        self.assertEqual(len(checks["normalizers"]), 3)
        harbor_probe = next(invocation for invocation in run.call_args_list if invocation.args[0][-1] == "--version")
        self.assertEqual(harbor_probe.kwargs["env"]["UV_OFFLINE"], "1")


if __name__ == "__main__":
    unittest.main()
