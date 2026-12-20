"""Offline fixture unit tests for tools/check_dependency_cutoff.py."""

from __future__ import annotations

import io
import json
from contextlib import redirect_stdout
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import MagicMock, patch
from urllib.error import URLError

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "tools"))
import check_dependency_cutoff as cutoff_tool


class CheckDependencyCutoffTests(unittest.TestCase):
    def test_transient_request_failure_is_retried(self):
        response = MagicMock()
        response.__enter__.return_value.read.return_value = b'{"urls": []}'
        with (
            patch.object(cutoff_tool, "urlopen", side_effect=[URLError(TimeoutError("handshake")), response]) as urlopen,
            patch.object(cutoff_tool.time, "sleep") as sleep,
        ):
            self.assertEqual(cutoff_tool._fetch_json("https://pypi.org/example"), {"urls": []})
        self.assertEqual(urlopen.call_count, 2)
        sleep.assert_called_once_with(0.5)

    def _write_fixture(self, directory: Path) -> tuple[Path, Path]:
        req = directory / "requirements.txt"
        req.write_text(
            "# Pinned lock\n"
            "numpy==2.5.5\n"
            "torch==2.13.0+cpu\n"
            "pytest==9.2.0\n",
            encoding="utf-8",
        )
        fixture = directory / "fixture.json"
        fixture.write_text(
            json.dumps(
                {
                    "packages": {
                        "numpy==2.5.5": {"upload_time": "2026-11-10T12:00:00Z", "source": "pypi"},
                        "torch==2.13.0+cpu": {"upload_time": "2026-12-01T00:00:00Z", "source": "pytorch-cpu"},
                        "pytest==9.2.0": {"upload_time": "2026-12-04T04:05:56Z", "source": "pypi"},
                    }
                }
            ),
            encoding="utf-8",
        )
        return req, fixture

    def test_pass_when_all_packages_at_or_before_cutoff(self):
        with tempfile.TemporaryDirectory() as raw_tmp:
            tmp = Path(raw_tmp)
            req, fixture = self._write_fixture(tmp)
            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = cutoff_tool.main([
                    "--requirements", str(req),
                    "--cutoff", "2026-12-04T04:05:56Z",
                    "--offline-fixture", str(fixture),
                    "--json",
                ])
            self.assertEqual(rc, 0)
            data = json.loads(buf.getvalue())
            self.assertTrue(data["ok"])
            self.assertEqual(data["passed_count"], 3)
            self.assertEqual(data["violation_count"], 0)

    def test_fail_on_post_cutoff_violation_and_pass_with_explicit_override(self):
        with tempfile.TemporaryDirectory() as raw_tmp:
            tmp = Path(raw_tmp)
            req, fixture = self._write_fixture(tmp)
            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = cutoff_tool.main([
                    "--requirements", str(req),
                    "--cutoff", "2026-12-02T00:00:00Z",
                    "--offline-fixture", str(fixture),
                    "--json",
                ])
            self.assertEqual(rc, 1)
            data = json.loads(buf.getvalue())
            self.assertFalse(data["ok"])
            self.assertEqual(data["violation_count"], 1)
            self.assertEqual(data["violations"][0]["package"], "pytest")

            # Explicit override allowlist makes it pass
            buf2 = io.StringIO()
            with redirect_stdout(buf2):
                rc2 = cutoff_tool.main([
                    "--requirements", str(req),
                    "--cutoff", "2026-12-02T00:00:00Z",
                    "--override", "pytest=2026-12-05T00:00:00Z",
                    "--offline-fixture", str(fixture),
                    "--json",
                ])
            self.assertEqual(rc2, 0)
            data2 = json.loads(buf2.getvalue())
            self.assertTrue(data2["ok"])
            pytest_entry = next(p for p in data2["passed"] if p["package"] == "pytest")
            self.assertTrue(pytest_entry["override_applied"])

    def test_task_mode_loads_manifest_overrides_and_fails_on_missing_package(self):
        with tempfile.TemporaryDirectory() as raw_tmp:
            tmp = Path(raw_tmp)
            task_dir = tmp / "sample-task"
            lock_dir = task_dir / "environment" / "lock"
            lock_dir.mkdir(parents=True)
            (task_dir / "task.toml").write_text(
                '[metadata]\ndependency_cutoff = "2026-12-02T00:00:00Z"\n',
                encoding="utf-8",
            )
            (lock_dir / "requirements.txt").write_text("pytest==9.2.0\nmissingpkg==1.0.0\n", encoding="utf-8")
            (lock_dir / "manifest.json").write_text(
                json.dumps({"dependency_cutoff_overrides": ["pytest=2026-12-05T00:00:00Z"]}),
                encoding="utf-8",
            )
            fixture = tmp / "fixture.json"
            fixture.write_text(json.dumps({"pytest==9.2.0": "2026-12-04T04:05:56Z"}), encoding="utf-8")
            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = cutoff_tool.main([
                    "--task", str(task_dir),
                    "--offline-fixture", str(fixture),
                    "--json",
                ])
            self.assertEqual(rc, 1)
            data = json.loads(buf.getvalue())
            self.assertEqual(data["passed_count"], 1)
            self.assertEqual(data["error_count"], 1)
            self.assertEqual(data["errors"][0]["package"], "missingpkg")


if __name__ == "__main__":
    unittest.main()
