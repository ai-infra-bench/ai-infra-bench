"""Unit and adversarial regression tests for CI verification and sandbox gates.

Covers:
  - pr_lint.py diff-ratchet and anti-stale allowlist enforcement
  - check_archival_integrity.py tree-SHA equality, immutability, and silent deletion guards
  - check_frozen_contract.py lockfile drift checks and frozen-contract-guard.yml metadata invariants
  - check_github_actions_pins.py YAML pin/checkout/Harbor auditing and check_tests_nonzero.py
  - check_sandbox_hermeticity.py Docker history audit and runtime probe generation
  - gpu_pool.py GPU hygiene checks, retry bounds, and exit-code preservation
  - check_mock_surface_parity.py safe static AST and sandbox runtime reflection parity checks
"""

from __future__ import annotations

from contextlib import redirect_stderr, redirect_stdout
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

REPO_ROOT = Path(__file__).resolve().parents[3]
SCRIPTS_DIR = REPO_ROOT / ".github" / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import check_archival_integrity as archival
import check_frozen_contract as frozen
import check_github_actions_pins as action_pins
import check_mock_surface_parity as mock_parity
import check_sandbox_hermeticity as sandbox
import check_tests_nonzero as nonzero
import gpu_pool
import pr_lint


def _git(repo: Path, *args: str) -> str:
    env = dict(os.environ, GIT_CONFIG_NOSYSTEM="1")
    proc = subprocess.run(
        ["git", "-C", str(repo), *args],
        env=env,
        check=True,
        capture_output=True,
        text=True,
    )
    return proc.stdout.strip()


def _init_git_repo(repo: Path) -> None:
    _git(repo, "init", "-q", "-b", "main")
    _git(repo, "config", "user.name", "Test User")
    _git(repo, "config", "user.email", "test@example.org")


class PrLintTests(unittest.TestCase):
    def test_resolve_merge_base_in_real_git_repo(self):
        with tempfile.TemporaryDirectory() as raw:
            repo = Path(raw)
            _init_git_repo(repo)
            (repo / "README.md").write_text("base\n")
            _git(repo, "add", "README.md")
            _git(repo, "commit", "-qm", "base")
            base_sha = _git(repo, "rev-parse", "HEAD")

            _git(repo, "checkout", "-qb", "feature")
            (repo / "feature.txt").write_text("feat\n")
            _git(repo, "add", "feature.txt")
            _git(repo, "commit", "-qm", "feat")

            _git(repo, "checkout", "-q", "main")
            (repo / "main_only.txt").write_text("main\n")
            _git(repo, "add", "main_only.txt")
            _git(repo, "commit", "-qm", "main advance")

            self.assertEqual(pr_lint.resolve_merge_base(repo, "main", "feature"), base_sha)

    def test_parse_allowlist_valid_and_invalid_entries(self):
        with tempfile.TemporaryDirectory() as raw:
            p = Path(raw) / "lint-allowlist.txt"
            p.write_text(
                "# header comment\n\n"
                "tasks/demo/tests/test.sh:G1-08:nonroot_exec # legacy migration tracked in #144\n"
                "tasks/demo/environment/Dockerfile:G1-05 # pinned in follow-up\n",
                encoding="utf-8",
            )
            entries = pr_lint.parse_allowlist(p)
            self.assertEqual(len(entries), 2)
            self.assertEqual(entries[0].path, "tasks/demo/tests/test.sh")
            self.assertEqual(entries[0].gate_id, "G1-08")
            self.assertEqual(entries[0].rule, "nonroot_exec")
            self.assertEqual(entries[1].rule, None)

            bad_cases = [
                "tasks/demo/test.sh:G1-08\n",
                "tasks/demo/test.sh:G1-08 #   \n",
                "/abs/path.py:G1-08 # absolute path\n",
                "../escape.py:G1-08 # parent traversal\n",
                "tasks/demo/test.sh:BADGATE # bad gate format\n",
                "tasks/demo/test.sh:G1-08 # first\ntasks/demo/test.sh:G1-08 # duplicate\n",
            ]
            for bad in bad_cases:
                with self.subTest(bad=bad.strip()):
                    p.write_text(bad, encoding="utf-8")
                    with self.assertRaises(pr_lint.AllowlistFormatError):
                        pr_lint.parse_allowlist(p)

    def test_ratchet_and_mandatory_anti_stale_enforcement(self):
        with tempfile.TemporaryDirectory() as raw:
            repo = Path(raw)
            (repo / "tasks" / "demo").mkdir(parents=True)
            (repo / "tasks" / "demo" / "a.py").write_text("x = 1\n")
            allow_path = repo / "lint-allowlist.txt"
            allow_path.write_text(
                "tasks/demo/a.py:G1-07:source_scan # temporary legacy exemption\n",
                encoding="utf-8",
            )
            entries = pr_lint.parse_allowlist(allow_path)

            # Neutral/decreased counts pass without allowlist
            self.assertEqual(
                pr_lint.check_ratchet({("tasks/demo/b.py", "G1-07", "mock_only"): 2}, {("tasks/demo/b.py", "G1-07", "mock_only"): 2}),
                [],
            )
            # Net increase fails without allowlist
            violations = pr_lint.check_ratchet(
                {("tasks/demo/b.py", "G1-07", "mock_only"): 1},
                {("tasks/demo/b.py", "G1-07", "mock_only"): 2},
                entries,
            )
            self.assertEqual(len(violations), 1)
            self.assertEqual(violations[0]["delta"], 1)

            # --check-allowlist without --findings or --findings-json fails closed (exit 2)
            stderr = io.StringIO()
            with redirect_stderr(stderr):
                rc_no_findings = pr_lint.main([
                    "--repo-root", str(repo),
                    "--allowlist", str(allow_path),
                    "--check-allowlist",
                ])
            self.assertEqual(rc_no_findings, 2)

            # --check-allowlist --findings-json '[]' rejects stale entry even though file exists on disk
            stderr2 = io.StringIO()
            with redirect_stderr(stderr2):
                rc_stale = pr_lint.main([
                    "--repo-root", str(repo),
                    "--allowlist", str(allow_path),
                    "--check-allowlist",
                    "--findings-json", "[]",
                ])
            self.assertEqual(rc_stale, 1)
            self.assertIn("stale allowlist entry", stderr2.getvalue())

            # Matching active finding passes
            stdout3 = io.StringIO()
            with redirect_stdout(stdout3):
                rc_ok = pr_lint.main([
                    "--repo-root", str(repo),
                    "--allowlist", str(allow_path),
                    "--check-allowlist",
                    "--findings-json",
                    json.dumps([{"path": "tasks/demo/a.py", "gate_id": "G1-07", "rule": "source_scan"}]),
                ])
            self.assertEqual(rc_ok, 0)

            # Malformed ratchet JSON exits 2 cleanly instead of uncaught traceback
            bad_json = repo / "bad.json"
            bad_json.write_text("{invalid json", encoding="utf-8")
            stderr4 = io.StringIO()
            with redirect_stderr(stderr4):
                rc_bad = pr_lint.main([
                    "--repo-root", str(repo),
                    "--allowlist", str(allow_path),
                    "--syntax-only",
                    "--ratchet-base", str(bad_json),
                    "--ratchet-head", str(bad_json),
                ])
            self.assertEqual(rc_bad, 2)


class FrozenContractTests(unittest.TestCase):
    def test_real_repo_lockfile_passes(self):
        report = frozen.check_lock(REPO_ROOT, REPO_ROOT / ".github" / "harness_contract.lock")
        self.assertTrue(report["ok"], f"lockfile drift detected: {report}")

    def test_detects_constant_signature_and_json_drift_but_ignores_comments(self):
        with tempfile.TemporaryDirectory() as raw:
            repo = Path(raw)
            (repo / ".github" / "scripts").mkdir(parents=True)
            (repo / ".github" / "workflows").mkdir(parents=True)
            (repo / "tools").mkdir(parents=True)
            (repo / ".github" / "runner-classes.json").write_text('{"schema_version": "v1", "accelerators": {}}\n')
            (repo / ".github" / "scripts" / "task_ci.py").write_text(
                "FIXED_CONFIG = {'cpus': 8}\ndef validate_task(task_dir: str) -> None:\n    pass\n"
            )
            (repo / ".github" / "scripts" / "ci_gpu_docker.py").write_text("class Env:\n    def start(self): pass\n")
            (repo / ".github" / "scripts" / "gpu_pool.py").write_text("POOL_LABEL = 'x'\ndef main(): pass\n")
            (repo / ".github" / "workflows" / "frozen-contract-guard.yml").write_text("name: Guard\n")
            (repo / ".github" / "workflows" / "task-validation.yml").write_text("name: Validate\n")
            (repo / ".github" / "workflows" / "ci-runner-tests.yml").write_text("name: CI\n")
            (repo / "tools" / "eval_receipt.py").write_text("WILSON_Z_95 = 1.96\ndef verify_receipt(r): pass\n")
            lock_path = repo / ".github" / "harness_contract.lock"

            frozen.update_lock(repo, lock_path)
            self.assertTrue(frozen.check_lock(repo, lock_path)["ok"])

            # Comment-only change does not trigger drift
            (repo / ".github" / "scripts" / "task_ci.py").write_text(
                "# harmless comment\nFIXED_CONFIG = {'cpus': 8}\ndef validate_task(task_dir: str) -> None:\n    pass\n"
            )
            self.assertTrue(frozen.check_lock(repo, lock_path)["ok"])

            # Mutating FIXED_CONFIG constant fails immediately
            (repo / ".github" / "scripts" / "task_ci.py").write_text(
                "FIXED_CONFIG = {'cpus': 16}\ndef validate_task(task_dir: str) -> None:\n    pass\n"
            )
            res = frozen.check_lock(repo, lock_path)
            self.assertFalse(res["ok"])
            self.assertEqual(res["diffs"][0]["reason"], "CONTRACT_DRIFT")
            self.assertEqual(res["diffs"][0]["target"], ".github/scripts/task_ci.py")

            # Mutating runner-classes.json fails immediately
            (repo / ".github" / "scripts" / "task_ci.py").write_text(
                "FIXED_CONFIG = {'cpus': 8}\ndef validate_task(task_dir: str) -> None:\n    pass\n"
            )
            (repo / ".github" / "runner-classes.json").write_text('{"schema_version": "v2", "accelerators": {}}\n')
            res_json = frozen.check_lock(repo, lock_path)
            self.assertFalse(res_json["ok"])
            self.assertEqual(res_json["diffs"][0]["target"], ".github/runner-classes.json")

            # Mutating frozen-contract-guard.yml fails immediately
            (repo / ".github" / "runner-classes.json").write_text('{"schema_version": "v1", "accelerators": {}}\n')
            (repo / ".github" / "workflows" / "frozen-contract-guard.yml").write_text("name: Tampered\n")
            res_wf = frozen.check_lock(repo, lock_path)
            self.assertFalse(res_wf["ok"])
            self.assertEqual(res_wf["diffs"][0]["reason"], "CONTRACT_DRIFT")
            self.assertEqual(res_wf["diffs"][0]["target"], ".github/workflows/frozen-contract-guard.yml")

    def test_frozen_contract_guard_workflow_invariants_truncation_and_commit_binding(self):
        import yaml

        wf_path = REPO_ROOT / ".github" / "workflows" / "frozen-contract-guard.yml"
        self.assertTrue(wf_path.is_file())
        text = wf_path.read_text(encoding="utf-8")
        doc = yaml.safe_load(text)
        # PyYAML 1.1 parses bare `on:` as boolean True.
        triggers = doc.get("on", doc.get(True))
        self.assertIsInstance(triggers, dict)
        self.assertIn("pull_request", triggers)
        self.assertNotIn("pull_request_target", triggers)
        self.assertEqual(
            set(triggers["pull_request"]["types"]),
            {"opened", "synchronize", "reopened", "ready_for_review", "labeled", "unlabeled"},
        )
        self.assertIn("concurrency", doc)
        self.assertEqual(
            doc["concurrency"]["cancel-in-progress"],
            "${{ github.event.action == 'synchronize' }}",
        )
        self.assertNotIn("actions/checkout", text)
        steps = doc["jobs"]["guard-harness-paths"]["steps"]
        self.assertEqual(len(steps), 1)
        script_body = steps[0]["with"]["script"]
        # Zero GitHub Actions template interpolation inside the JS script body.
        self.assertNotIn("${{", script_body)
        self.assertIn("contents: read", text)
        self.assertIn("pull-requests: read", text)
        self.assertIn("allow-harness-change", text)
        # Safe read-only fork fallback via author_association (OWNER / MEMBER) gated strictly on HTTP 403/404.
        self.assertIn("MAINTAINER_ASSOCIATIONS", script_body)
        self.assertIn("'OWNER'", script_body)
        self.assertIn("'MEMBER'", script_body)
        self.assertIn("status === 403 || status === 404", script_body)
        self.assertIn("pr.author_association", script_body)
        self.assertIn("rev.author_association", script_body)
        self.assertNotIn("sender.author_association", script_body)
        # CODEOWNERS protects /.github/ and /tools/
        codeowners = (REPO_ROOT / ".github" / "CODEOWNERS").read_text(encoding="utf-8")
        self.assertIn("/.github/", codeowners)
        self.assertIn("/tools/", codeowners)
        # Fail-closed on GitHub's 3,000-file pulls.listFiles cap
        self.assertIn("pr.changed_files", text)
        self.assertIn("3000", text)
        # Label approval is strictly gated on the live maintainer `labeled` event
        self.assertIn("context.payload.action === 'labeled'", text)
        self.assertIn("context.payload.label.name === 'allow-harness-change'", text)
        self.assertIn("context.payload.sender", text)
        # No spoofable commit-date or force-push timestamp comparisons
        self.assertNotIn("repos.getCommit", text)
        self.assertNotIn("issues.listEvents", text)
        self.assertNotIn("head_ref_force_pushed", text)
        self.assertNotIn("committer.date", text)
        # Commit-bound review check tracks latest decisive state per reviewer on exact pr.head.sha
        self.assertIn("pulls.listReviews", text)
        self.assertIn("rev.commit_id !== headSha", text)
        self.assertIn("latestDecisiveByReviewer", text)
        self.assertIn("CHANGES_REQUESTED", text)
        self.assertIn("DISMISSED", text)

        # ci-runner-tests.yml ensures PyYAML availability before running YAML pin checks
        ci_wf_text = (REPO_ROOT / ".github" / "workflows" / "ci-runner-tests.yml").read_text(encoding="utf-8")
        self.assertIn("python3-yaml", ci_wf_text)
        self.assertIn("import yaml", ci_wf_text)


class GitHubActionsPinsAndNonZeroTests(unittest.TestCase):
    def test_real_repo_workflows_and_tools_pass_strict_pin_audit(self):
        report = action_pins.audit_workflows_dir(
            REPO_ROOT / ".github" / "workflows",
            REPO_ROOT / ".github" / "HARBOR_VERSION",
            strict=True,
            repo_root=REPO_ROOT,
            check_tools=True,
        )
        self.assertTrue(report["ok"], f"workflow/tool pin findings: {report['findings']}")

    def test_catches_adversarial_yaml_forms_case_variants_duplicate_keys_and_harbor_drift(self):
        sha = "a" * 40
        good_wf = f"""name: Good
on: push
jobs:
  test:
    runs-on: ubuntu-24.04
    env:
      HARBOR_VERSION: 0.22.0
    steps:
      - uses: ./.github/actions/local-helper
      - uses: actions/checkout@{sha} # v7
        with:
          persist-credentials: false
      - name: Script with uses text inside run
        run: |
          echo "uses: fake/unpinned@v1"
          python -m pip install "harbor==${{HARBOR_VERSION}}"
"""
        self.assertEqual(action_pins.audit_workflow_text("good.yml", good_wf, "0.22.0", strict=True), [])

        canonical_read_wf = f"""name: CanonicalRead
on: push
jobs:
  test:
    runs-on: ubuntu-24.04
    steps:
      - uses: actions/checkout@{sha}
        with:
          persist-credentials: false
      - name: Install Harbor from canonical file
        run: |
          HARBOR_VERSION="$(tr -d '[:space:]' < .github/HARBOR_VERSION)"
          python -m pip install "harbor==${{HARBOR_VERSION}}"
"""
        self.assertEqual(
            action_pins.audit_workflow_text("canonical.yml", canonical_read_wf, "0.22.0", strict=True),
            [],
        )

        adversarial_cases = [
            (
                "non_canonical_harbor_file_read",
                'name: T\non: push\njobs:\n  j:\n    runs-on: ubuntu-24.04\n    steps:\n      - run: |\n          HARBOR_VERSION="$(cat /tmp/other)"\n          pip install "harbor==${HARBOR_VERSION}"\n',
                "HARBOR_VERSION_DRIFT",
            ),
            (
                "injected_canonical_harbor_read",
                'name: T\non: push\njobs:\n  j:\n    runs-on: ubuntu-24.04\n    steps:\n      - run: |\n          HARBOR_VERSION="$(cat .github/HARBOR_VERSION; echo 9.9.9)"\n          pip install "harbor==${HARBOR_VERSION}"\n',
                "HARBOR_VERSION_DRIFT",
            ),
            (
                "quoted_uses_key",
                'name: T\non: push\njobs:\n  j:\n    runs-on: ubuntu-24.04\n    steps:\n      - "uses": evil/action@main\n',
                "UNPINNED_ACTION",
            ),
            (
                "flow_mapping_uses",
                "name: T\non: push\njobs:\n  j:\n    runs-on: ubuntu-24.04\n    steps:\n      - {uses: evil/action@main}\n",
                "UNPINNED_ACTION",
            ),
            (
                "comment_pipe_trap",
                "name: T\non: push\njobs:\n  j:\n    runs-on: ubuntu-24.04\n    steps:\n      - name: Setup # note: |\n        uses: evil/action@main\n",
                "UNPINNED_ACTION",
            ),
            (
                "colon_gt_trap",
                "name: T\non: push\njobs:\n  j:\n    runs-on: ubuntu-24.04\n    steps:\n      - name: ratio a:>\n        uses: evil/action@main\n",
                "UNPINNED_ACTION",
            ),
            (
                "explicit_yaml_key",
                "name: T\non: push\njobs:\n  j:\n    runs-on: ubuntu-24.04\n    steps:\n      - ? uses\n        : evil/action@main\n",
                "UNPINNED_ACTION",
            ),
            (
                "case_insensitive_checkout_missing_persist_cred",
                f"name: T\non: push\njobs:\n  j:\n    runs-on: ubuntu-24.04\n    steps:\n      - uses: Actions/Checkout@{sha}\n",
                "CHECKOUT_PERSIST_CREDENTIALS",
            ),
            (
                "duplicate_persist_credentials_key",
                f"name: T\non: push\njobs:\n  j:\n    runs-on: ubuntu-24.04\n    steps:\n      - uses: actions/checkout@{sha}\n        with:\n          persist-credentials: false\n          persist-credentials: true\n",
                "DUPLICATE_YAML_KEY",
            ),
            (
                "reusable_workflow_unpinned",
                "name: T\non: push\njobs:\n  call:\n    uses: org/repo/.github/workflows/ci.yml@main\n",
                "UNPINNED_ACTION",
            ),
            (
                "multiline_pip_install_harbor",
                "name: T\non: push\njobs:\n  j:\n    runs-on: ubuntu-24.04\n    steps:\n      - run: |\n          pip install \\\n            harbor\n",
                "UNPINNED_HARBOR_INSTALL",
            ),
            (
                "uvx_from_unpinned_harbor",
                "name: T\non: push\njobs:\n  j:\n    runs-on: ubuntu-24.04\n    steps:\n      - run: uvx --from harbor harbor --version\n",
                "UNPINNED_HARBOR_INSTALL",
            ),
            (
                "uv_tool_install_unpinned_harbor",
                "name: T\non: push\njobs:\n  j:\n    runs-on: ubuntu-24.04\n    steps:\n      - run: uv tool install harbor\n",
                "UNPINNED_HARBOR_INSTALL",
            ),
            (
                "shell_harbor_version_drift",
                "name: T\non: push\njobs:\n  j:\n    runs-on: ubuntu-24.04\n    steps:\n      - run: |\n          HARBOR_VERSION=9.9.9\n          pip install harbor==$HARBOR_VERSION\n",
                "HARBOR_VERSION_DRIFT",
            ),
            (
                "flow_env_harbor_drift",
                "name: T\non: push\njobs:\n  j:\n    runs-on: ubuntu-24.04\n    env: {HARBOR_VERSION: 9.9.9}\n    steps:\n      - run: echo ok\n",
                "HARBOR_VERSION_DRIFT",
            ),
            (
                "dynamic_input_harbor_version",
                "name: T\non: workflow_dispatch\njobs:\n  j:\n    runs-on: ubuntu-24.04\n    env:\n      HARBOR_VERSION: ${{ inputs.v }}\n    steps:\n      - run: echo ok\n",
                "HARBOR_VERSION_DRIFT",
            ),
        ]
        for label, wf_text, expected_code in adversarial_cases:
            with self.subTest(case=label):
                findings = action_pins.audit_workflow_text(f"{label}.yml", wf_text, "0.22.0", strict=True)
                codes = {f.code for f in findings}
                self.assertIn(expected_code, codes, f"{label}: got {findings}")

    def test_tool_harbor_default_drift_detected(self):
        with tempfile.TemporaryDirectory() as raw:
            repo = Path(raw)
            (repo / "tools").mkdir()
            (repo / "tools" / "benchctl.py").write_text('v = os.environ.get("HARBOR_VERSION", "0.99.0")\n')
            findings = action_pins.audit_tool_harbor_defaults(repo, "0.22.0")
            self.assertEqual([f.code for f in findings], ["TOOL_HARBOR_VERSION_DRIFT"])

    def test_nonzero_test_guard_rejects_zero_and_all_skipped_suites(self):
        with tempfile.TemporaryDirectory() as raw:
            empty_dir = Path(raw) / "empty_tests"
            empty_dir.mkdir()
            with redirect_stderr(io.StringIO()):
                rc, count, ok = nonzero.run_unittest_discovery(str(empty_dir), verbosity=0)
            self.assertEqual(rc, 1)
            self.assertEqual(count, 0)
            self.assertTrue(ok)

            skipped_dir = Path(raw) / "skipped_tests"
            skipped_dir.mkdir()
            (skipped_dir / "test_skip.py").write_text(
                "import unittest\nclass T(unittest.TestCase):\n"
                "    @unittest.skip('all skipped')\n    def test_s(self): pass\n"
            )
            with redirect_stderr(io.StringIO()):
                rc_skip, count_skip, _ = nonzero.run_unittest_discovery(str(skipped_dir), verbosity=0)
            self.assertEqual(rc_skip, 1)
            self.assertEqual(count_skip, 0)

            good_dir = Path(raw) / "good_tests"
            good_dir.mkdir()
            (good_dir / "test_sample.py").write_text(
                "import unittest\nclass T(unittest.TestCase):\n    def test_ok(self): self.assertEqual(1+1, 2)\n"
            )
            rc2, count2, ok2 = nonzero.run_unittest_discovery(str(good_dir), verbosity=0)
            self.assertEqual(rc2, 0)
            self.assertEqual(count2, 1)
            self.assertTrue(ok2)

            # --cmd mode rejects 0 executed tests and accepts node --test pass count
            with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
                rc3, parsed3 = nonzero.run_command_with_nonzero_guard(
                    [sys.executable, "-c", "print('Ran 0 tests in 0.000s\\n\\nOK')"]
                )
            self.assertEqual(rc3, 1)
            self.assertEqual(parsed3, 0)
            self.assertEqual(nonzero.parse_tests_run_from_output("ℹ tests 5\nℹ pass 5\nℹ fail 0\n"), 5)
            self.assertEqual(nonzero.parse_tests_run_from_output("ℹ tests 5\nℹ pass 0\nℹ skipped 5\n"), 0)


class ArchivalIntegrityTests(unittest.TestCase):
    def test_exact_move_passes_and_tamper_duplicate_mutation_or_deletion_fails(self):
        with tempfile.TemporaryDirectory() as raw:
            repo = Path(raw)
            _init_git_repo(repo)
            task = repo / "tasks" / "demo-task"
            (task / "tests").mkdir(parents=True)
            (task / "instruction.md").write_text("solve problem\n")
            (task / "tests" / "test.sh").write_text("#!/bin/sh\nexit 0\n")
            old_archived = repo / "archived_tasks" / "legacy-task"
            old_archived.mkdir(parents=True)
            (old_archived / "instruction.md").write_text("frozen archived task\n")
            _git(repo, "add", ".")
            _git(repo, "commit", "-qm", "add task and legacy archive")

            # 1. Clean archival move passes
            _git(repo, "checkout", "-qb", "clean-archive")
            _git(repo, "mv", "tasks/demo-task", "archived_tasks/demo-task")
            _git(repo, "commit", "-qm", "archive demo-task cleanly")
            ok_report = archival.check_archival_integrity(repo, "main", "clean-archive")
            self.assertTrue(ok_report["ok"], ok_report)
            self.assertEqual(len(ok_report["verified_archivals"]), 1)

            # 2. Tampered archival move fails
            _git(repo, "checkout", "-q", "main")
            _git(repo, "checkout", "-qb", "tampered-archive")
            _git(repo, "mv", "tasks/demo-task", "archived_tasks/demo-task")
            (repo / "archived_tasks" / "demo-task" / "instruction.md").write_text("tampered!\n")
            _git(repo, "add", ".")
            _git(repo, "commit", "-qm", "tampered archive")
            bad_report = archival.check_archival_integrity(repo, "main", "tampered-archive")
            self.assertFalse(bad_report["ok"])
            self.assertEqual(bad_report["violations"][0]["code"], "ARCHIVAL_TREE_SHA_MISMATCH")

            # 3. Duplicate active task fails
            _git(repo, "checkout", "-q", "main")
            _git(repo, "checkout", "-qb", "dup-archive")
            (repo / "archived_tasks" / "demo-task" / "tests").mkdir(parents=True)
            (repo / "archived_tasks" / "demo-task" / "instruction.md").write_text("solve problem\n")
            (repo / "archived_tasks" / "demo-task" / "tests" / "test.sh").write_text("#!/bin/sh\nexit 0\n")
            _git(repo, "add", ".")
            _git(repo, "commit", "-qm", "duplicate archive")
            dup_report = archival.check_archival_integrity(repo, "main", "dup-archive")
            self.assertFalse(dup_report["ok"])
            self.assertEqual(dup_report["violations"][0]["code"], "ARCHIVAL_DUPLICATE_ACTIVE_TASK")

            # 4. Mutating an already-archived task fails
            _git(repo, "checkout", "-q", "main")
            _git(repo, "checkout", "-qb", "mutate-archived")
            (repo / "archived_tasks" / "legacy-task" / "instruction.md").write_text("edited!\n")
            _git(repo, "add", ".")
            _git(repo, "commit", "-qm", "mutate archived task")
            mut_report = archival.check_archival_integrity(repo, "main", "mutate-archived")
            self.assertFalse(mut_report["ok"])
            self.assertEqual(mut_report["violations"][0]["code"], "ARCHIVED_TASK_MUTATED")

            # 5. Deleting an active task without archiving fails
            _git(repo, "checkout", "-q", "main")
            _git(repo, "checkout", "-qb", "delete-task")
            _git(repo, "rm", "-rfq", "tasks/demo-task")
            _git(repo, "commit", "-qm", "delete task without archiving")
            del_report = archival.check_archival_integrity(repo, "main", "delete-task")
            self.assertFalse(del_report["ok"])
            self.assertEqual(del_report["violations"][0]["code"], "TASK_DELETED_WITHOUT_ARCHIVAL")


class MockSurfaceParityTests(unittest.TestCase):
    def test_ast_catches_sync_async_counterpart_pass_not_implemented_and_patch_kwarg(self):
        source = """
from unittest.mock import patch

class UpstreamFS:
    async def _cat_ranges(self, paths):
        return []
    def cat_ranges(self, paths):
        return []
    async def fetch(self, key):
        return key
    def close(self):
        return None

class BadDouble(UpstreamFS):
    def fetch(self, key):
        return key
    def cat_ranges(self, paths):
        return []
    def close(self):
        pass
        raise NotImplementedError("not needed")

class ExemptDouble(UpstreamFS):
    def close(self):  # mock-parity-exempt: local in-memory double has no socket
        raise NotImplementedError("exempt")

def sync_repl(self, key):
    return key

def test_monkey(monkeypatch):
    monkeypatch.setattr(UpstreamFS, "fetch", sync_repl)
    patch.object(UpstreamFS, "fetch", new=sync_repl)
"""
        findings = mock_parity.audit_source_ast(source, filename="test_sample.py")
        codes_by_symbol = {(f.symbol, f.code) for f in findings}
        self.assertIn(("BadDouble.fetch", "ASYNC_SYNC_PARITY_MISMATCH"), codes_by_symbol)
        self.assertIn(("BadDouble.cat_ranges", "ASYNC_COUNTERPART_MISSING"), codes_by_symbol)
        self.assertIn(("BadDouble.close", "NOT_IMPLEMENTED_STUB"), codes_by_symbol)
        self.assertEqual(
            sum(1 for f in findings if f.code == "MONKEYPATCH_ASYNC_SYNC_MISMATCH"),
            2,
        )
        self.assertNotIn(("ExemptDouble.close", "NOT_IMPLEMENTED_STUB"), codes_by_symbol)

    def test_static_mode_never_executes_untrusted_imports_and_rejects_empty_or_missing_paths(self):
        with tempfile.TemporaryDirectory() as raw:
            tmp = Path(raw)
            marker = tmp / "pwned.txt"
            (tmp / "evil_mod.py").write_text(
                f"from pathlib import Path\nPath({str(marker)!r}).write_text('executed')\nclass Base: pass\n"
            )
            target = tmp / "test_evil.py"
            target.write_text("from evil_mod import Base\nclass Sub(Base):\n    def x(self): return 1\n")
            sys.path.insert(0, str(tmp))
            try:
                mock_parity.audit_file(target, runtime=False)
                self.assertFalse(marker.exists(), "static AST mode must NEVER execute imported PR code")
            finally:
                sys.path.remove(str(tmp))
                sys.modules.pop("evil_mod", None)

            # Nonexistent path and empty directory must exit 2
            with redirect_stderr(io.StringIO()):
                self.assertEqual(mock_parity.main([str(tmp / "does_not_exist.py")]), 2)
            empty_dir = tmp / "empty"
            empty_dir.mkdir()
            with redirect_stderr(io.StringIO()):
                self.assertEqual(mock_parity.main([str(empty_dir)]), 2)

    def test_runtime_subclass_and_duck_fake_parity(self):
        class UpstreamMesh:
            async def sync_barriers(self):
                return True

            def get_coordinate(self):
                return (0,)

            def get_rank(self):
                return 0

        class GoodSub(UpstreamMesh):
            async def sync_barriers(self):
                return True

        class BadSub(UpstreamMesh):
            def sync_barriers(self):
                return False

        class IncompleteFake:
            def get_rank(self):
                return 0

        self.assertEqual(mock_parity.audit_subclass_parity(GoodSub, UpstreamMesh), [])
        sub_findings = mock_parity.audit_subclass_parity(BadSub, UpstreamMesh)
        self.assertEqual([f.code for f in sub_findings], ["ASYNC_SYNC_PARITY_MISMATCH"])

        fake_findings = mock_parity.audit_fake_against_upstream(IncompleteFake, UpstreamMesh)
        missing_syms = {f.symbol for f in fake_findings if f.code == "MISSING_UPSTREAM_METHOD"}
        self.assertIn("IncompleteFake.get_coordinate", missing_syms)
        self.assertIn("IncompleteFake.sync_barriers", missing_syms)


class SandboxHermeticityTests(unittest.TestCase):
    def test_docker_history_audit_catches_leaks_and_accepts_clean_layers(self):
        clean_layers = [
            "/bin/sh -c apt-get update && apt-get install -y git",
            "COPY --from=builder /workspace /workspace",
        ]
        self.assertEqual(sandbox.audit_docker_history(clean_layers, forbidden_shas=["deadbeef" * 5]), [])

        bad_sha = "1234abcd" * 5
        dirty_layers = [
            f"/bin/sh -c git fetch origin refs/pull/999/head && git checkout {bad_sha}",
            "/bin/sh -c cp -r /tests /tmp/copy",
            "/bin/sh -c curl https://patch-diff.githubusercontent.com/raw/org/repo/pull/42.patch",
            "/bin/sh -c curl https://api.github.com/repos/org/repo/pulls/42",
        ]
        findings = sandbox.audit_docker_history(dirty_layers, forbidden_shas=[bad_sha])
        codes = {f["code"] for f in findings}
        self.assertIn("LEAKED_GIT_FETCH_REF", codes)
        self.assertIn("LEAKED_FORBIDDEN_COMMIT_SHA", codes)
        self.assertIn("LEAKED_VERIFIER_OR_SOLUTION_PATH", codes)
        self.assertIn("LEAKED_POST_CUTOFF_PR_URL", codes)

    def test_probes_resist_hostile_agent_user_and_reject_broad_workdirs(self):
        for bad_wd in ("", "/", "/usr", "/opt", "relative/path", "/workspace/../etc"):
            with self.subTest(workdir=bad_wd), self.assertRaises(ValueError):
                sandbox.validate_workdir(bad_wd)

        # Hostile agent_user values must remain bash -n valid with zero command substitution
        for hostile_user in ("agent", "a'b", 'a"b', "$(touch /tmp/pwn)", "`id`"):
            with self.subTest(user=hostile_user):
                script = sandbox.build_nonroot_permission_probe_script(
                    "/workspace", hostile_user, home_dir="/home/agent"
                )
                proc = subprocess.run(["bash", "-n"], input=script, text=True, capture_output=True)
                self.assertEqual(proc.returncode, 0, proc.stderr)
                self.assertNotIn(f'"{hostile_user}"', script)

        g2_01 = sandbox.build_git_provenance_probe_script(
            "/workspace", "a" * 40, dependency_cutoff_epoch=1760000000
        )
        g2_03 = sandbox.build_network_isolation_probe_script()
        for label, script in (("G2-01", g2_01), ("G2-03", g2_03)):
            proc = subprocess.run(["bash", "-n"], input=script, text=True, capture_output=True)
            self.assertEqual(proc.returncode, 0, f"{label}: {proc.stderr}")

    def test_orchestrator_uses_noprofile_norc_and_surfaces_probe_failures(self):
        seen_cmds: list[list[str]] = []

        def fake_run_ok(cmd, **kwargs):
            seen_cmds.append(list(cmd))
            if cmd[:2] == ["docker", "history"]:
                return subprocess.CompletedProcess(cmd, 0, stdout="COPY --from=builder /workspace /workspace\n", stderr="")
            return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

        ok_res = sandbox.run_sandbox_hermeticity_audit(
            image="demo:latest",
            workdir="/workspace",
            expected_head="b" * 40,
            agent_user="agent",
            dependency_cutoff="2026-01-01T00:00:00Z",
            run_fn=fake_run_ok,
        )
        self.assertTrue(ok_res["ok"])
        docker_runs = [c for c in seen_cmds if c[:2] == ["docker", "run"]]
        self.assertEqual(len(docker_runs), 3)
        for cmd in docker_runs:
            self.assertIn("--noprofile", cmd)
            self.assertIn("--norc", cmd)
            self.assertNotIn("-lc", cmd)


class GpuHygieneGateTests(unittest.TestCase):
    def _healthy_telemetry(self, **overrides):
        base = dict(
            gpu_id="0",
            uuid="GPU-00000000-0000-0000-0000-000000000000",
            memory_used_mib=64.0,
            temperature_c=42.0,
            hw_thermal_slowdown="Not Active",
            uncorrected_ecc_total=0,
            compute_cap="8.0",
            driver_version="550.90.07",
            compute_apps=(),
        )
        base.update(overrides)
        return gpu_pool.GpuTelemetry(**base)

    def test_parse_and_accept_healthy_and_na_thermal_gpu_telemetry(self):
        csv_gpu = "GPU-00000000-0000-0000-0000-000000000000, 128, 45, Not Active, 0, 8.0, 550.90.07\n"
        t = gpu_pool.parse_nvidia_smi_hygiene(0, csv_gpu, "")
        self.assertEqual(gpu_pool.evaluate_gpu_hygiene(t), [])

        # [N/A] / [Not Supported] thermal status on VMs/older GPUs does not spuriously fail
        t_na = self._healthy_telemetry(hw_thermal_slowdown="[N/A]")
        self.assertEqual(gpu_pool.evaluate_gpu_hygiene(t_na), [])

    def test_catches_adversarial_gpu_violations_including_nan_and_inf(self):
        cases = [
            ("compute_apps", dict(compute_apps=("1234, python3, 4096",)), "residual compute apps"),
            ("vram_512", dict(memory_used_mib=512.0), "memory.used"),
            ("vram_nan", dict(memory_used_mib=float("nan")), "non-finite"),
            ("temp_80", dict(temperature_c=80.0), "temperature.gpu"),
            ("temp_nan", dict(temperature_c=float("nan")), "non-finite"),
            ("temp_inf", dict(temperature_c=float("inf")), "non-finite"),
            ("thermal_slowdown", dict(hw_thermal_slowdown="Active"), "hw_thermal_slowdown"),
            ("ecc_uncorrected", dict(uncorrected_ecc_total=2), "ecc.errors.uncorrected"),
        ]
        for label, overrides, needle in cases:
            with self.subTest(case=label):
                t = self._healthy_telemetry(**overrides)
                violations = gpu_pool.evaluate_gpu_hygiene(t)
                self.assertTrue(any(needle in v for v in violations), violations)

        with self.assertRaises(ValueError):
            gpu_pool.parse_nvidia_smi_hygiene(
                0, "GPU-00000000-0000-0000-0000-000000000000, nan, 45, Not Active, 0, 8.0, 550.90.07\n", ""
            )

    def test_bounded_retry_recovers_and_persistent_failure_exits_infra_code(self):
        sleeps: list[float] = []
        seq = [
            self._healthy_telemetry(temperature_c=84.0),
            self._healthy_telemetry(temperature_c=60.0),
        ]
        calls = {"n": 0}

        def flaky_query(_):
            idx = calls["n"]
            calls["n"] += 1
            return seq[idx]

        res = gpu_pool.check_gpu_hygiene(
            0, retries=3, cooldown_sec=5.0, query_fn=flaky_query, sleep_fn=sleeps.append
        )
        self.assertTrue(res["ok"])
        self.assertEqual(res["attempts"], 2)
        self.assertEqual(sleeps, [5.0])

        bad_t = self._healthy_telemetry(memory_used_mib=2048.0, temperature_c=86.0)
        out = io.StringIO()
        with patch.object(gpu_pool, "query_nvidia_smi_hygiene", return_value=bad_t), \
             patch.object(gpu_pool.time, "sleep", return_value=None), \
             redirect_stdout(out):
            rc = gpu_pool.main(["health-check", "--gpu", "0", "--retries", "2", "--cooldown-sec", "0", "--json"])
        self.assertEqual(rc, gpu_pool.INFRA_ERROR_EXIT_CODE)
        self.assertEqual(json.loads(out.getvalue())["exit_code"], gpu_pool.INFRA_ERROR_EXIT_CODE)


if __name__ == "__main__":
    unittest.main()
