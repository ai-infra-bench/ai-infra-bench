"""PR/issue template and pre-PR repository/task hygiene checks (#145)."""

from __future__ import annotations

import argparse
from contextlib import redirect_stdout
import io
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import tomllib
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / ".github/scripts"))
sys.path.insert(0, str(ROOT / "tools"))
from normalize_task_configs import normalize_config
from sync_collect_hooks import updated_config
import task_ci


def _clone_task(source_slug: str, dest_dir: Path, new_slug: str | None = None, agent_user: str | None = None) -> Path:
    slug = new_slug or source_slug
    target = dest_dir / slug
    shutil.copytree(ROOT / "tasks" / source_slug, target, ignore=shutil.ignore_patterns("__pycache__"))
    if new_slug is not None or agent_user is not None:
        task_toml = target / "task.toml"
        text = task_toml.read_text()
        if new_slug is not None:
            text = text.replace(f'name = "ai-infra-bench/{source_slug}"', f'name = "ai-infra-bench/{slug}"', 1)
        if agent_user is not None:
            text = re.sub(
                r'(?m)^(\[agent\]\n(?:[^\[]*\n)*?)user = "[^"]+"',
                rf'\1user = "{agent_user}"',
                text,
                count=1,
            )
            text = re.sub(
                r'(?m)^(\[\[verifier\.collect\]\]\n(?:[^\[]*\n)*?)user = "[^"]+"',
                rf'\1user = "{agent_user}"',
                text,
                count=1,
            )
        text = updated_config(normalize_config(text))
        task_toml.write_text(text)
    return target


class RootAgentPolicyTests(unittest.TestCase):
    def test_legacy_root_allowlist_matches_current_root_tasks(self):
        actual_root_tasks = {
            path.parent.name
            for path in (ROOT / "tasks").glob("*/task.toml")
            if tomllib.loads(path.read_text()).get("agent", {}).get("user") == "root"
        }
        self.assertEqual(
            actual_root_tasks,
            set(task_ci.LEGACY_ROOT_AGENT_TASKS),
            "Update LEGACY_ROOT_AGENT_TASKS in .github/scripts/task_ci.py when migrating legacy root tasks (#144)",
        )

    def test_rejects_new_root_agent_task(self):
        for bad_user in ("root", "0", "root:root", "0:0", "ROOT"):
            with self.subTest(user=bad_user), tempfile.TemporaryDirectory() as directory:
                task = _clone_task(
                    "vllm-multimodal-encoder-cache-accounting",
                    Path(directory),
                    new_slug="vllm-new-root-agent-example",
                    agent_user=bad_user,
                )
                with self.assertRaisesRegex(task_ci.ContractError, "non-root.*#144"):
                    task_ci.validate_task(task)

    def test_allows_new_nonroot_task_and_legacy_root_or_migrated_task(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            new_nonroot = _clone_task(
                "vllm-multimodal-encoder-cache-accounting",
                root,
                new_slug="vllm-new-nonroot-example",
                agent_user="agent",
            )
            task_ci.validate_task(new_nonroot)

            legacy_root = _clone_task("vllm-concurrent-config-refresh", root)
            task_ci.validate_task(legacy_root)

            migrated_legacy = _clone_task(
                "vllm-concurrent-config-refresh",
                root / "migrated",
                agent_user="agent",
            )
            task_ci.validate_task(migrated_legacy)


class TaskHygieneTests(unittest.TestCase):
    def test_validate_task_rejects_runs_trajectories_and_zip_files(self):
        cases = (
            ("runs/trial-1/result.json", "{}\n"),
            ("environment/runs/output.log", "log\n"),
            ("trajectories/attempt.json", "{}\n"),
            ("validation/trajectories/trace.txt", "trace\n"),
            ("rollouts.zip", "PK\x05\x06"),
            ("environment/BUNDLE.ZIP", "PK\x05\x06"),
            ("runs", None),  # empty directory
            ("trajectories", None),  # empty directory
        )
        for rel_path, content in cases:
            with self.subTest(path=rel_path), tempfile.TemporaryDirectory() as directory:
                task = _clone_task("vllm-multimodal-encoder-cache-accounting", Path(directory))
                artifact = task / rel_path
                if content is None:
                    artifact.mkdir(parents=True)
                else:
                    artifact.parent.mkdir(parents=True, exist_ok=True)
                    artifact.write_text(content)
                with self.assertRaisesRegex(task_ci.ContractError, "forbidden run/trajectory/zip"):
                    task_ci.validate_task(task)


class RepoHygieneTests(unittest.TestCase):
    def _init_repo(self, root: Path) -> None:
        subprocess.run(["git", "init", "-q", str(root)], check=True)
        (root / "README.md").write_text("clean repo\n")
        (root / "tools").mkdir()
        (root / "tools/run_something.py").write_text("print('ok')\n")
        subprocess.run(["git", "-C", str(root), "add", "."], check=True)

    def test_validate_repo_hygiene_passes_on_real_repo(self):
        task_ci.validate_repo_hygiene(ROOT)

    def test_validate_repo_hygiene_rejects_tracked_forbidden_artifacts_in_git_repo(self):
        for rel_path in (
            "runs/job1/result.json",
            "tasks/demo/runs/trial.log",
            "trajectories/rollout.json",
            "docs/trajectories/sample.json",
            "evidence.zip",
            "artifacts/TRIALS.ZIP",
        ):
            with self.subTest(path=rel_path), tempfile.TemporaryDirectory() as directory:
                repo = Path(directory)
                self._init_repo(repo)
                task_ci.validate_repo_hygiene(repo)

                bad = repo / rel_path
                bad.parent.mkdir(parents=True, exist_ok=True)
                bad.write_text("artifact\n")
                # Untracked local scratch does not fail git ls-files check.
                task_ci.validate_repo_hygiene(repo)

                subprocess.run(["git", "-C", str(repo), "add", rel_path], check=True)
                with self.assertRaisesRegex(task_ci.ContractError, "forbidden run/trajectory/zip"):
                    task_ci.validate_repo_hygiene(repo)

    def test_validate_repo_hygiene_fallback_walk_without_git(self):
        for rel_path in ("runs/result.json", "trajectories/t.json", "bundle.ZIP"):
            with self.subTest(path=rel_path), tempfile.TemporaryDirectory() as directory:
                repo = Path(directory)
                (repo / "README.md").write_text("clean\n")
                (repo / "tools").mkdir()
                (repo / "tools/runs_helper.py").write_text("pass\n")
                task_ci.validate_repo_hygiene(repo)

                bad = repo / rel_path
                bad.parent.mkdir(parents=True, exist_ok=True)
                bad.write_text("artifact\n")
                with self.assertRaisesRegex(task_ci.ContractError, "forbidden run/trajectory/zip"):
                    task_ci.validate_repo_hygiene(repo)

    def test_command_validate_full_repo_runs_repo_hygiene(self):
        with tempfile.TemporaryDirectory() as directory:
            repo = Path(directory)
            self._init_repo(repo)
            (repo / "runs").mkdir()
            (repo / "runs/leak.json").write_text("{}\n")
            subprocess.run(["git", "-C", str(repo), "add", "runs/leak.json"], check=True)
            with (
                patch.object(task_ci, "REPO_ROOT", repo),
                patch.object(task_ci, "TASKS_DIR", repo / "tasks"),
                redirect_stdout(io.StringIO()),
                self.assertRaisesRegex(task_ci.ContractError, "forbidden run/trajectory/zip"),
            ):
                task_ci.command_validate(argparse.Namespace(tasks=[]))


class GitHubTemplateTests(unittest.TestCase):
    def test_pull_request_template_covers_issue_145_checklist(self):
        template_path = ROOT / ".github/PULL_REQUEST_TEMPLATE.md"
        self.assertTrue(template_path.is_file(), "missing .github/PULL_REQUEST_TEMPLATE.md")
        content = template_path.read_text(encoding="utf-8")
        self.assertTrue(content.strip())
        for needle in (
            ".github/projects.json",
            "[agent].user",
            "#128",
            "reward.txt",
            "reward.json",
            "runs/",
            "trajectories/",
            "*.zip",
            "CONTRIBUTING.md",
            "tools/rollout_hack_screen.py",
        ):
            self.assertIn(needle, content, f"PR template missing required item: {needle}")

    def test_task_claim_issue_template_is_valid_github_issue_form(self):
        form_path = ROOT / ".github/ISSUE_TEMPLATE/task-claim.yml"
        self.assertTrue(form_path.is_file(), "missing .github/ISSUE_TEMPLATE/task-claim.yml")
        raw = form_path.read_text(encoding="utf-8")
        # Stdlib structural checks (run even if PyYAML is unavailable)
        self.assertIn("name:", raw)
        self.assertIn("description:", raw)
        self.assertIn("body:", raw)
        for expected_id in (
            "task_slug",
            "upstream_source",
            "stack_layer",
            "domain",
            "hardware",
            "problem_and_boundary",
            "feasibility_probe",
            "leakage_and_cutoff",
        ):
            self.assertRegex(raw, rf"(?m)^\s+id:\s+{re.escape(expected_id)}\s*$")

        try:
            import yaml  # type: ignore[import-untyped]
        except ImportError:
            return

        data = yaml.safe_load(raw)
        self.assertIsInstance(data, dict)
        self.assertIsInstance(data.get("name"), str)
        self.assertTrue(data["name"].strip())
        self.assertIsInstance(data.get("description"), str)
        self.assertTrue(data["description"].strip())
        body = data.get("body")
        self.assertIsInstance(body, list)
        self.assertTrue(body)

        valid_types = {"markdown", "input", "textarea", "dropdown", "checkboxes"}
        seen_ids: set[str] = set()
        by_id: dict[str, dict] = {}
        for item in body:
            self.assertIsInstance(item, dict)
            item_type = item.get("type")
            self.assertIn(item_type, valid_types)
            self.assertIsInstance(item.get("attributes"), dict)
            if item_type != "markdown":
                field_id = item.get("id")
                self.assertIsInstance(field_id, str)
                self.assertNotIn(field_id, seen_ids)
                seen_ids.add(field_id)
                by_id[field_id] = item
                self.assertIsInstance(item["attributes"].get("label"), str)
            if item_type == "dropdown":
                options = item["attributes"].get("options")
                self.assertIsInstance(options, list)
                self.assertTrue(options)
            if item_type == "checkboxes":
                options = item["attributes"].get("options")
                self.assertIsInstance(options, list)
                self.assertTrue(all(isinstance(opt, dict) and isinstance(opt.get("label"), str) for opt in options))
                self.assertNotIn("validations", item)

        self.assertEqual(by_id["domain"]["attributes"]["options"], list(task_ci.TASK_DOMAINS))
        stack_options = "\n".join(by_id["stack_layer"]["attributes"]["options"])
        for layer in ("L1", "L2", "L3", "L4", "L5"):
            self.assertIn(layer, stack_options)
        hw_options = "\n".join(by_id["hardware"]["attributes"]["options"])
        self.assertIn("gpus = 0", hw_options)
        self.assertIn("A100", hw_options)


if __name__ == "__main__":
    unittest.main()
