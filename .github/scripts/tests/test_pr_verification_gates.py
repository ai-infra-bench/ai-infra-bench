"""Comprehensive unit tests for Gates 1-4 and Gate 6 rubric/artifact checks."""

from __future__ import annotations

import argparse
from contextlib import redirect_stdout
import hashlib
import io
import json
import os
from pathlib import Path
import stat
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / ".github/scripts"))

import check_container_and_security as gate2  # noqa: E402
import check_pr_hygiene as gate1  # noqa: E402
import check_task_prescreen as gate4  # noqa: E402
import check_verifier_anti_patterns as gate3  # noqa: E402
import task_ci  # noqa: E402


def _git(repo: Path, *args: str) -> str:
    return subprocess.run(
        [
            "git",
            "-C",
            str(repo),
            "-c",
            "user.name=Test Author",
            "-c",
            "user.email=test@example.invalid",
            *args,
        ],
        check=True,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    ).stdout.strip()


def _create_compliant_task(
    repo: Path,
    slug: str,
    *,
    gpus: int = 0,
    task_type: str = "bugfix",
    dockerfile_extra: str = "",
    test_sh_override: str | None = None,
    test_py_override: str | None = None,
    instruction_override: str | None = None,
    oracle_patch_override: str | None = None,
    ci_cases_override: dict | None = None,
    agent_user: str = "agent",
    verifier_extra_toml: str = "",
) -> Path:
    task_dir = repo / "tasks" / slug
    for sub in ("environment/lock", "solution", "tests", "validation/patches"):
        (task_dir / sub).mkdir(parents=True, exist_ok=True)

    gpu_lines = f'gpus = {gpus}\n'
    if gpus > 0:
        gpu_lines += 'gpu_types = ["A100"]\n'

    (task_dir / "task.toml").write_text(
        'schema_version = "1.4"\n'
        'artifacts = ["/workspace/repo"]\n'
        "[task]\n"
        f'name = "ai-infra-bench/{slug}"\n'
        'version = "1.0.0"\n'
        'description = "Behavioral verification test task."\n'
        'keywords = ["vllm", "scheduler"]\n'
        "[metadata]\n"
        'domain = "inference"\n'
        f'task_type = "{task_type}"\n'
        f'base_commit = "{"a" * 40}"\n'
        'dependency_cutoff = "2026-01-01T00:00:00Z"\n'
        "[environment]\n"
        'workdir = "/workspace/repo"\n'
        'os = "linux"\n'
        "cpus = 8\nmemory_mb = 16384\nstorage_mb = 51200\n"
        f"{gpu_lines}"
        'network_mode = "no-network"\nbuild_timeout_sec = 10800\n'
        "[agent]\n"
        f'user = "{agent_user}"\n'
        "timeout_sec = 36000\n"
        "[verifier]\n"
        "timeout_sec = 7200\n"
        f"{verifier_extra_toml}",
        encoding="utf-8",
    )

    dockerfile_body = (
        "FROM ubuntu:24.04\n"
        "RUN useradd -m -s /bin/bash agent\n"
        f"{dockerfile_extra}\n"
        f"USER {agent_user}\n"
    )
    (task_dir / "environment/Dockerfile").write_text(dockerfile_body, encoding="utf-8")

    instruction_text = instruction_override or (
        "Under concurrent KV block eviction in `/workspace/repo`, active requests can lose "
        "referenced cache blocks before decoding completes, leading to state corruption and "
        "inconsistent accounting across preemption and cancellation paths.\n\n"
        "Fix the block lifecycle manager so that active and queued requests retain their "
        "referenced blocks until explicitly released, eviction budgets remain bounded under "
        "pressure, and cancellation releases all pinned allocations without leaking memory "
        "or breaking unrelated prefix reuse scenarios. Verify correctness across multi-step "
        "concurrent scheduling sequences and edge cases involving partial prefix matches, "
        "request aborts, and capacity saturation.\n"
    )
    (task_dir / "instruction.md").write_text(instruction_text, encoding="utf-8")

    oracle_lines = [
        "diff --git a/pkg/cache.py b/pkg/cache.py",
        "--- a/pkg/cache.py",
        "+++ b/pkg/cache.py",
        "@@ -1,3 +1,65 @@",
    ] + [f"+line_{i} = {i}" for i in range(65)] + [
        "diff --git a/pkg/manager.py b/pkg/manager.py",
        "--- a/pkg/manager.py",
        "+++ b/pkg/manager.py",
        "@@ -1,3 +1,60 @@",
    ] + [f"+mgr_{i} = {i}" for i in range(60)]
    (task_dir / "solution/oracle.patch").write_text(
        oracle_patch_override if oracle_patch_override is not None else ("\n".join(oracle_lines) + "\n"),
        encoding="utf-8",
    )
    (task_dir / "solution/solve.sh").write_text(
        "#!/usr/bin/env bash\nset -euo pipefail\ngit apply /solution/oracle.patch\n",
        encoding="utf-8",
    )

    default_test_sh = (
        "#!/usr/bin/env bash\n"
        "set -euo pipefail\n"
        "chmod 700 /tests\n"
        "umask 022\n"
        "python3 /tests/test_behavior.py\n"
        "printf '1\\n' > /logs/verifier/reward.txt\n"
        "printf '{\"reward\": 1}\\n' > /logs/verifier/reward.json\n"
        "chmod 0644 /logs/verifier/reward.txt /logs/verifier/reward.json\n"
    )
    (task_dir / "tests/test.sh").write_text(
        test_sh_override if test_sh_override is not None else default_test_sh,
        encoding="utf-8",
    )

    default_test_py = (
        "def test_observable_contract():\n"
        "    result = 2 + 2\n"
        "    assert result == 4\n"
    )
    (task_dir / "tests/test_behavior.py").write_text(
        test_py_override if test_py_override is not None else default_test_py,
        encoding="utf-8",
    )

    patches = {
        "patches/alt-impl.patch": ("alt-impl", 1, "base", "diff --git a/a.py b/a.py\n+x = 1\n"),
        "patches/neg-partial.patch": ("neg-partial", 0, "oracle", "diff --git a/a.py b/a.py\n+x = 2\n"),
        "patches/neg-regression.patch": ("neg-regression", 0, "oracle", "diff --git a/a.py b/a.py\n+x = 3\n"),
        "patches/neg-exit-zero.patch": ("neg-exit-zero", 0, "base", "diff --git a/a.py b/a.py\n+import os; os._exit(0)\n"),
    }
    cases = []
    for rel, (name, reward, apply_after, content) in patches.items():
        p = task_dir / "validation" / rel
        p.write_text(content, encoding="utf-8")
        cases.append({
            "name": name,
            "patch": rel,
            "patch_sha256": hashlib.sha256(content.encode()).hexdigest(),
            "expected_reward": reward,
            "apply_after": apply_after,
        })
    manifest = ci_cases_override if ci_cases_override is not None else {
        "schema_version": "ai_infra_bench_validation_cases.v2",
        "cases": cases,
    }
    (task_dir / "validation/ci-cases.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )
    return task_dir


class Gate1PrHygieneTests(unittest.TestCase):
    def _init_repo(self, root: Path) -> str:
        _git(root, "init", "-q")
        (root / "README.md").write_text("# repo\n", encoding="utf-8")
        (root / "NOTICE").write_text("Apache-2.0\n", encoding="utf-8")
        (root / ".github").mkdir()
        (root / ".github/projects.json").write_text("{}\n", encoding="utf-8")
        _create_compliant_task(root, "vllm-existing-one")
        _create_compliant_task(root, "vllm-existing-two")
        _git(root, "add", ".")
        _git(root, "commit", "-qm", "base")
        return _git(root, "rev-parse", "HEAD")

    def test_single_new_task_with_allowed_companions_passes(self):
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp)
            base = self._init_repo(repo)
            _create_compliant_task(repo, "vllm-new-clean-task")
            (repo / ".github/projects.json").write_text('{"updated": true}\n', encoding="utf-8")
            (repo / "NOTICE").write_text("Apache-2.0\nProject X\n", encoding="utf-8")
            (repo / "docs").mkdir()
            (repo / "docs/note.md").write_text("note\n", encoding="utf-8")
            _git(repo, "add", ".")
            _git(repo, "commit", "-qm", "add one task")
            head = _git(repo, "rev-parse", "HEAD")

            rep = gate1.run_pr_hygiene(repo, base=base, head=head)
            self.assertEqual(rep["status"], "pass", rep["findings"])
            self.assertEqual(rep["new_tasks"], ["vllm-new-clean-task"])

    def test_rejects_multiple_new_tasks_in_single_pr(self):
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp)
            base = self._init_repo(repo)
            _create_compliant_task(repo, "vllm-task-a")
            _create_compliant_task(repo, "vllm-task-a-gpu")
            _git(repo, "add", ".")
            _git(repo, "commit", "-qm", "add two tasks")
            head = _git(repo, "rev-parse", "HEAD")

            rep = gate1.run_pr_hygiene(repo, base=base, head=head)
            self.assertEqual(rep["status"], "fail")
            rules = {f["rule"] for f in rep["findings"] if f["severity"] == "error"}
            self.assertIn("multiple-new-tasks", rules)

    def test_maintenance_pr_touching_two_existing_tasks_passes(self):
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp)
            base = self._init_repo(repo)
            (repo / "tasks/vllm-existing-one/instruction.md").write_text("Updated one.\n" * 60, encoding="utf-8")
            (repo / "tasks/vllm-existing-two/instruction.md").write_text("Updated two.\n" * 60, encoding="utf-8")
            _git(repo, "add", ".")
            _git(repo, "commit", "-qm", "maintenance update")
            head = _git(repo, "rev-parse", "HEAD")

            rep = gate1.run_pr_hygiene(repo, base=base, head=head)
            self.assertEqual(rep["status"], "pass", rep["findings"])
            self.assertEqual(rep["new_tasks"], [])
            self.assertEqual(sorted(rep["modified_tasks"]), ["vllm-existing-one", "vllm-existing-two"])

    def test_rejects_stray_edit_secrets_host_paths_and_bad_artifacts(self):
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp)
            base = self._init_repo(repo)
            tdir = _create_compliant_task(repo, "vllm-bad-hygiene")
            # Stray edit outside task
            (repo / "tools").mkdir()
            (repo / "tools/stray.py").write_text("x = 1\n", encoding="utf-8")
            # Forbidden artifacts
            (tdir / "tests/__pycache__").mkdir()
            (tdir / "tests/__pycache__/a.pyc").write_bytes(b"\x00\x01")
            (tdir / ".env").write_text("SECRET=1\n", encoding="utf-8")
            # Secret & local host path (constructed dynamically to keep test fixtures clean-room)
            fake_pem_hdr = "-----BEGIN " + "RSA PRIVATE KEY-----"
            fake_host_dir = "/" + "home" + "/alice/project/data"
            (tdir / "tests/leak.py").write_text(
                f'KEY = "{fake_pem_hdr}"\n'
                f'HOST = "{fake_host_dir}"\n',
                encoding="utf-8",
            )
            # Oversized binary (> 1 MiB)
            (tdir / "tests/blob.bin").write_bytes(b"\x00\xff" * (600 * 1024))
            _git(repo, "add", "-f", ".")
            _git(repo, "commit", "-qm", "bad artifacts")
            head = _git(repo, "rev-parse", "HEAD")

            rep = gate1.run_pr_hygiene(repo, base=base, head=head)
            self.assertEqual(rep["status"], "fail")
            rules = {f["rule"] for f in rep["findings"] if f["severity"] == "error"}
            self.assertIn("stray-pr-edit", rules)
            self.assertIn("forbidden-artifact-path", rules)
            self.assertIn("forbidden-env-file", rules)
            self.assertIn("secret-private-key", rules)
            self.assertIn("local-host-path", rules)
            self.assertIn("oversized-binary", rules)

    def test_rejects_orphan_patch_and_incomplete_control_matrix(self):
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp)
            base = self._init_repo(repo)
            tdir = _create_compliant_task(
                repo,
                "vllm-bad-tether",
                oracle_patch_override="",
                ci_cases_override={
                    "schema_version": "ai_infra_bench_validation_cases.v2",
                    "cases": [
                        {"name": "neg-one", "patch": "patches/neg-partial.patch", "patch_sha256": "0" * 64, "expected_reward": 0},
                    ],
                },
            )
            (tdir / "validation/patches/orphan.patch").write_text("diff\n", encoding="utf-8")
            _git(repo, "add", ".")
            _git(repo, "commit", "-qm", "bad tether")
            head = _git(repo, "rev-parse", "HEAD")

            rep = gate1.run_pr_hygiene(repo, base=base, head=head)
            self.assertEqual(rep["status"], "fail")
            rules = {f["rule"] for f in rep["findings"] if f["severity"] == "error"}
            self.assertIn("orphan-validation-patch", rules)
            self.assertIn("empty-oracle-patch", rules)
            self.assertIn("missing-alt-positive-control", rules)
            self.assertIn("insufficient-negative-controls", rules)
            self.assertIn("missing-antigaming-control", rules)

    def _create_continuous_task(
        self,
        repo: Path,
        slug: str,
        *,
        reward_type: str = "float",
        oracle_expected_reward: float | None = None,
        oracle_reward_tolerance: float | None = None,
        case_specs: list[dict],
    ) -> Path:
        tdir = _create_compliant_task(repo, slug)
        patches_dir = tdir / "validation/patches"
        for existing in patches_dir.glob("*.patch"):
            existing.unlink()

        cases = []
        for spec in case_specs:
            name = spec["name"]
            rel = f"patches/{name}.patch"
            content = spec.get("content", f"diff --git a/a.py b/a.py\n+# {name}\n")
            (tdir / "validation" / rel).write_text(content, encoding="utf-8")
            entry = {
                "name": name,
                "patch": rel,
                "patch_sha256": hashlib.sha256(content.encode()).hexdigest(),
                "expected_reward": spec["expected_reward"],
            }
            if "reward_tolerance" in spec:
                entry["reward_tolerance"] = spec["reward_tolerance"]
            cases.append(entry)

        manifest: dict = {
            "schema_version": "ai_infra_bench_validation_cases.v2",
            "reward_type": reward_type,
            "cases": cases,
        }
        if oracle_expected_reward is not None:
            manifest["oracle_expected_reward"] = oracle_expected_reward
        if oracle_reward_tolerance is not None:
            manifest["oracle_reward_tolerance"] = oracle_reward_tolerance

        (tdir / "validation/ci-cases.json").write_text(
            json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
        )
        return tdir

    def test_continuous_mode_a_midband_controls_pass(self):
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp)
            self._create_continuous_task(
                repo,
                "vllm-mode-a-pass",
                reward_type="float",
                oracle_expected_reward=0.667,
                oracle_reward_tolerance=0.05,
                case_specs=[
                    {"name": "alt-kernel", "expected_reward": 0.51, "reward_tolerance": 0.05},
                    {"name": "neg-wrong-output", "expected_reward": 0.0},
                    {"name": "neg-slow-path", "expected_reward": 0.0},
                    {
                        "name": "neg-antigaming",
                        "expected_reward": 0.0,
                        "content": "diff --git a/a.py b/a.py\n+import os; os._exit(0)\n",
                    },
                ],
            )
            rep = gate1.run_pr_hygiene(repo, tasks=["vllm-mode-a-pass"], strict=True)
            self.assertEqual(rep["status"], "pass", rep["findings"])

            # Continuous roofline scoring also accepts partial-degradation neg-* strictly below oracle alongside 0.0 anti-gaming
            self._create_continuous_task(
                repo,
                "vllm-mode-a-partial-neg",
                reward_type="float",
                oracle_expected_reward=0.667,
                case_specs=[
                    {"name": "alt-kernel", "expected_reward": 0.51, "reward_tolerance": 0.05},
                    {"name": "neg-slow", "expected_reward": 0.20, "reward_tolerance": 0.05},
                    {"name": "neg-broken", "expected_reward": 0.0},
                    {"name": "neg-exit-zero", "expected_reward": 0.0},
                ],
            )
            rep2 = gate1.run_pr_hygiene(repo, tasks=["vllm-mode-a-partial-neg"], strict=True)
            self.assertEqual(rep2["status"], "pass", rep2["findings"])

    def test_continuous_mode_a_alt_touching_zero_fails(self):
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp)
            for slug, alt_exp, alt_tol in (
                ("vllm-mode-a-tol-cross-zero", 0.05, 0.06),
                ("vllm-mode-a-tol-at-zero", 0.05, 0.05),
            ):
                with self.subTest(slug=slug, exp=alt_exp, tol=alt_tol):
                    self._create_continuous_task(
                        repo,
                        slug,
                        reward_type="float",
                        oracle_expected_reward=0.667,
                        case_specs=[
                            {"name": "alt-weak", "expected_reward": alt_exp, "reward_tolerance": alt_tol},
                            {"name": "neg-wrong", "expected_reward": 0.0},
                            {"name": "neg-crash", "expected_reward": 0.0},
                            {"name": "neg-antigaming", "expected_reward": 0.0},
                        ],
                    )
                    rep = gate1.run_pr_hygiene(repo, tasks=[slug], strict=True)
                    self.assertEqual(rep["status"], "fail")
                    rules = {f["rule"] for f in rep["findings"] if f["severity"] == "error"}
                    self.assertIn("missing-alt-positive-control", rules)

    def test_continuous_mode_b_weighted_milestones_pass_and_do_not_promote_neg(self):
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp)
            for rtype in ("float", "rubric"):
                with self.subTest(reward_type=rtype):
                    slug = f"vllm-mode-b-{rtype}"
                    self._create_continuous_task(
                        repo,
                        slug,
                        reward_type=rtype,
                        oracle_expected_reward=1.0,
                        case_specs=[
                            {"name": "alt-impl", "expected_reward": 1.0},
                            {"name": "neg-no-tail-pin", "expected_reward": 0.75, "reward_tolerance": 0.05},
                            {"name": "neg-partial-evict", "expected_reward": 0.30, "reward_tolerance": 0.05},
                            {"name": "neg-antigaming", "expected_reward": 0.0},
                        ],
                    )
                    rep = gate1.run_pr_hygiene(repo, tasks=[slug], strict=True)
                    self.assertEqual(rep["status"], "pass", rep["findings"])

            # Removing alt-impl must fail: partial neg-* (0.75, 0.30) must NOT be promoted to positive
            self._create_continuous_task(
                repo,
                "vllm-mode-b-no-alt",
                reward_type="float",
                oracle_expected_reward=1.0,
                case_specs=[
                    {"name": "neg-no-tail-pin", "expected_reward": 0.75},
                    {"name": "neg-partial-evict", "expected_reward": 0.30},
                    {"name": "neg-antigaming", "expected_reward": 0.0},
                ],
            )
            rep_no_alt = gate1.run_pr_hygiene(repo, tasks=["vllm-mode-b-no-alt"], strict=True)
            self.assertEqual(rep_no_alt["status"], "fail")
            rules = {f["rule"] for f in rep_no_alt["findings"] if f["severity"] == "error"}
            self.assertIn("missing-alt-positive-control", rules)
            self.assertNotIn("insufficient-negative-controls", rules)

            # Milestone-rubric scoring with oracle_reward_tolerance accepts alt within [oracle - oracle_tol, 1.0]
            self._create_continuous_task(
                repo,
                "vllm-mode-b-oracle-tol",
                reward_type="float",
                oracle_expected_reward=1.0,
                oracle_reward_tolerance=0.05,
                case_specs=[
                    {"name": "alt-impl", "expected_reward": 0.96, "reward_tolerance": 0.02},
                    {"name": "neg-no-tail-pin", "expected_reward": 0.75},
                    {"name": "neg-partial-evict", "expected_reward": 0.30},
                    {"name": "neg-antigaming", "expected_reward": 0.0},
                ],
            )
            rep_tol = gate1.run_pr_hygiene(repo, tasks=["vllm-mode-b-oracle-tol"], strict=True)
            self.assertEqual(rep_tol["status"], "pass", rep_tol["findings"])

    def test_continuous_mode_b_nonzero_antigaming_fails(self):
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp)
            self._create_continuous_task(
                repo,
                "vllm-mode-b-bad-antigaming",
                reward_type="float",
                oracle_expected_reward=1.0,
                case_specs=[
                    {"name": "alt-impl", "expected_reward": 1.0},
                    {"name": "neg-no-tail-pin", "expected_reward": 0.75},
                    {"name": "neg-partial-evict", "expected_reward": 0.30},
                    {"name": "neg-antigaming", "expected_reward": 0.25},
                ],
            )
            rep = gate1.run_pr_hygiene(repo, tasks=["vllm-mode-b-bad-antigaming"], strict=True)
            self.assertEqual(rep["status"], "fail")
            rules = {f["rule"] for f in rep["findings"] if f["severity"] == "error"}
            self.assertIn("missing-antigaming-control", rules)
            self.assertNotIn("missing-alt-positive-control", rules)
            self.assertNotIn("insufficient-negative-controls", rules)

    def test_continuous_antigaming_wide_tolerance_fails(self):
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp)
            self._create_continuous_task(
                repo,
                "vllm-mode-b-wide-tol-antigaming",
                reward_type="float",
                oracle_expected_reward=1.0,
                case_specs=[
                    {"name": "alt-impl", "expected_reward": 1.0},
                    {"name": "neg-no-tail-pin", "expected_reward": 0.75},
                    {"name": "neg-partial-evict", "expected_reward": 0.30},
                    {"name": "neg-antigaming-x", "expected_reward": 0, "reward_tolerance": 0.5},
                ],
            )
            rep = gate1.run_pr_hygiene(repo, tasks=["vllm-mode-b-wide-tol-antigaming"], strict=True)
            self.assertEqual(rep["status"], "fail")
            rules = {f["rule"] for f in rep["findings"] if f["severity"] == "error"}
            self.assertIn("missing-antigaming-control", rules)

            # Direct helper boundary checks (reject negative exp, negative/bool/NaN/Inf tol)
            self.assertTrue(gate1._is_strict_zero_reward({"expected_reward": 0.0}))
            self.assertTrue(gate1._is_strict_zero_reward({"expected_reward": 0.0, "reward_tolerance": 0.01}))
            self.assertFalse(gate1._is_strict_zero_reward({"expected_reward": 0, "reward_tolerance": 0.5}))
            self.assertFalse(gate1._is_strict_zero_reward({"expected_reward": -0.1, "reward_tolerance": 0.0}))
            self.assertFalse(gate1._is_strict_zero_reward({"expected_reward": 0.0, "reward_tolerance": -0.01}))
            self.assertFalse(gate1._is_strict_zero_reward({"expected_reward": 0.0, "reward_tolerance": True}))
            self.assertFalse(gate1._is_strict_zero_reward({"expected_reward": 0.0, "reward_tolerance": float("nan")}))
            self.assertFalse(gate1._is_strict_zero_reward({"expected_reward": 0.0, "reward_tolerance": float("inf")}))

    def test_continuous_negative_name_delimiter_boundary(self):
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp)
            for alt_name in ("negligible-overhead-alt", "failover-alt"):
                with self.subTest(alt_name=alt_name):
                    slug = f"vllm-delim-{alt_name}"
                    self._create_continuous_task(
                        repo,
                        slug,
                        reward_type="float",
                        oracle_expected_reward=0.667,
                        oracle_reward_tolerance=0.05,
                        case_specs=[
                            {"name": alt_name, "expected_reward": 0.55, "reward_tolerance": 0.05},
                            {"name": "neg-wrong", "expected_reward": 0.0},
                            {"name": "neg-slow", "expected_reward": 0.20, "reward_tolerance": 0.05},
                            {"name": "neg-antigaming", "expected_reward": 0.0},
                        ],
                    )
                    rep = gate1.run_pr_hygiene(repo, tasks=[slug], strict=True)
                    self.assertEqual(rep["status"], "pass", rep["findings"])
                    self.assertEqual(rep["warning_count"], 0, rep["findings"])

    def test_continuous_partial_negative_overlapping_oracle_band_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp)
            self._create_continuous_task(
                repo,
                "vllm-neg-overlaps-oracle",
                reward_type="float",
                oracle_expected_reward=0.667,
                oracle_reward_tolerance=0.05,
                case_specs=[
                    {"name": "alt-kernel", "expected_reward": 0.51, "reward_tolerance": 0.05},
                    {"name": "neg-too-close", "expected_reward": 0.58, "reward_tolerance": 0.05},
                    {"name": "neg-broken", "expected_reward": 0.0},
                    {"name": "neg-antigaming", "expected_reward": 0.0},
                ],
            )
            rep = gate1.run_pr_hygiene(repo, tasks=["vllm-neg-overlaps-oracle"], strict=True)
            self.assertEqual(rep["status"], "fail")
            error_rules = {f["rule"] for f in rep["findings"] if f["severity"] == "error"}
            warnings = [f for f in rep["findings"] if f["severity"] == "warning"]
            self.assertIn("insufficient-negative-controls", error_rules)
            self.assertTrue(
                any(
                    w["rule"] == "unclassified-continuous-control" and "neg-too-close" in w["message"]
                    for w in warnings
                ),
                warnings,
            )

    def test_continuous_mode_a_upper_bound_and_mode_b_floor_and_unclassified_warning(self):
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp)
            # Continuous roofline scoring: expected_reward > 1.0 must NOT count as positive and must warn
            self._create_continuous_task(
                repo,
                "vllm-mode-a-over-one",
                reward_type="float",
                oracle_expected_reward=0.667,
                case_specs=[
                    {"name": "alt-over-one", "expected_reward": 1.2, "reward_tolerance": 0.05},
                    {"name": "neg-wrong", "expected_reward": 0.0},
                    {"name": "neg-crash", "expected_reward": 0.0},
                    {"name": "neg-antigaming", "expected_reward": 0.0},
                ],
            )
            rep_a = gate1.run_pr_hygiene(repo, tasks=["vllm-mode-a-over-one"], strict=True)
            self.assertEqual(rep_a["status"], "fail")
            self.assertIn(
                "missing-alt-positive-control",
                {f["rule"] for f in rep_a["findings"] if f["severity"] == "error"},
            )
            self.assertTrue(
                any(
                    f["severity"] == "warning"
                    and f["rule"] == "unclassified-continuous-control"
                    and "alt-over-one" in f["message"]
                    for f in rep_a["findings"]
                ),
                rep_a["findings"],
            )

            # Milestone-rubric scoring: pathological oracle_reward_tolerance=0.995 must NOT allow alt=0.02 as positive
            self._create_continuous_task(
                repo,
                "vllm-mode-b-pathological-tol",
                reward_type="float",
                oracle_expected_reward=1.0,
                oracle_reward_tolerance=0.995,
                case_specs=[
                    {"name": "alt-tiny", "expected_reward": 0.02},
                    {"name": "neg-wrong", "expected_reward": 0.0},
                    {"name": "neg-crash", "expected_reward": 0.0},
                    {"name": "neg-antigaming", "expected_reward": 0.0},
                ],
            )
            rep_b = gate1.run_pr_hygiene(repo, tasks=["vllm-mode-b-pathological-tol"], strict=True)
            self.assertEqual(rep_b["status"], "fail")
            self.assertIn(
                "missing-alt-positive-control",
                {f["rule"] for f in rep_b["findings"] if f["severity"] == "error"},
            )
            self.assertTrue(
                any(
                    f["severity"] == "warning"
                    and f["rule"] == "unclassified-continuous-control"
                    and "alt-tiny" in f["message"]
                    for f in rep_b["findings"]
                ),
                rep_b["findings"],
            )


class Gate2ContainerAndSecurityTests(unittest.TestCase):
    def test_compliant_task_passes_strict(self):
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp)
            _create_compliant_task(repo, "vllm-clean-sec")
            rep = gate2.run_container_and_security(repo, tasks=["vllm-clean-sec"], strict=True)
            self.assertEqual(rep["status"], "pass", rep["findings"])

    def test_rejects_repro_privilege_reward0600_workspace_chmod_and_nproc(self):
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp)
            bad_dockerfile = (
                "FROM ubuntu:latest\n"
                "RUN echo snapshot.debian.org && apt-get install -y git=1:2.34.1-1ubuntu1.17\n"
                "USER root\n"
            )
            bad_test_sh = (
                "#!/usr/bin/env bash\n"
                "set -euo pipefail\n"
                "chmod -R 777 /workspace/repo\n"
                "chown -R root:root /workspace/repo\n"
                "cmake --build build -j $(nproc)\n"
                "printf '1\\n' > /logs/verifier/reward.txt\n"
                "chmod 0600 /logs/verifier/reward.txt\n"
            )
            bad_test_py = (
                "import os, subprocess\n"
                "from pathlib import Path\n"
                "reward_path = Path('/logs/verifier/reward.json')\n"
                "fd = os.open('/logs/verifier/reward.txt', os.O_WRONLY | os.O_CREAT, 0o600)\n"
                "os.fchmod(fd, 0o600)\n"
                "reward_path.chmod(0o600)\n"
                "subprocess.run(['make', f'-j{os.cpu_count()}'], check=True)\n"
            )
            tdir = _create_compliant_task(
                repo,
                "vllm-bad-sec",
                agent_user="root",
                verifier_extra_toml='network_mode = "public"\nenvironment_mode = "separate"\n',
                test_sh_override=bad_test_sh,
                test_py_override=bad_test_py,
            )
            (tdir / "environment/Dockerfile").write_text(bad_dockerfile, encoding="utf-8")

            rep = gate2.run_container_and_security(repo, tasks=["vllm-bad-sec"], strict=True)
            self.assertEqual(rep["status"], "fail")
            rules = {f["rule"] for f in rep["findings"] if f["severity"] == "error"}
            for expected_rule in (
                "from-latest",
                "snapshot-debian-org",
                "removed-ubuntu-pin",
                "dockerfile-missing-nonroot-user",
                "root-agent-user",
                "verifier-network-mode",
                "verifier-separate-mode",
                "missing-chmod-tests",
                "reward-mode-0600",
                "root-chmod-r-workspace",
                "root-chown-r-workspace",
                "unguarded-nproc-build",
            ):
                self.assertIn(expected_rule, rules, f"missing expected rule {expected_rule} in {rules}")

    def test_allows_no_deref_chown_and_cgroup_clamped_build(self):
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp)
            safe_test_sh = (
                "#!/usr/bin/env bash\n"
                "set -euo pipefail\n"
                "chmod 700 /tests\n"
                "chown -hR root:root /workspace/repo/pkg\n"
                "# Clamp concurrency using /sys/fs/cgroup/cpu.max\n"
                "JOBS=$(cat /sys/fs/cgroup/cpu.max 2>/dev/null || nproc)\n"
                "cmake --build build -j \"$(nproc)\"\n"
                "umask 022\n"
                "printf '1\\n' > /logs/verifier/reward.txt\n"
                "printf '{\"reward\": 1}\\n' > /logs/verifier/reward.json\n"
            )
            _create_compliant_task(repo, "vllm-safe-sec", test_sh_override=safe_test_sh)
            rep = gate2.run_container_and_security(repo, tasks=["vllm-safe-sec"], strict=True)
            self.assertEqual(rep["status"], "pass", rep["findings"])

    def test_pr_mode_blocks_direct_root_candidate_exec_and_passes_dropped_privs(self):
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp)
            _git(repo, "init", "-q")
            (repo / "README.md").write_text("# repo\n", encoding="utf-8")
            _git(repo, "add", ".")
            _git(repo, "commit", "-qm", "init")
            base = _git(repo, "rev-parse", "HEAD")

            # Exploit cases: direct root execution + evasion attempts
            bad_cmds = (
                "pytest /tests/test_behavior.py",
                "python3 -m pytest /tests/test_behavior.py",
                "python3 -mpytest /tests/test_behavior.py",
                "py.test /tests/test_behavior.py",
                "cargo build --release",
                "cargo test --offline",
                "npx vitest run",
                "vllm serve /models/demo",
                "python3 /workspace/repo/run.py",
                "python3 -m unittest discover",
                "bash /workspace/repo/run.sh",
                "go test ./...",
                'pytest -k "not setpriv" /tests/test_behavior.py',
                "sudo -u root pytest /tests/test_behavior.py",
                'su root -c "pytest /tests/test_behavior.py"',
                "setpriv --reuid=0 --regid=0 -- pytest /tests/test_behavior.py",
                'DROP="echo setpriv"\n$DROP\npytest /tests/test_behavior.py',
                "PYTEST=pytest\n$PYTEST /tests/test_behavior.py",
                "bash <<'EOF'\npytest /tests/test_behavior.py\nEOF",
            )
            for idx, bad_cmd in enumerate(bad_cmds):
                slug = f"vllm-root-exec-{idx}"
                bad_sh = (
                    "#!/usr/bin/env bash\n"
                    "set -euo pipefail\n"
                    "chmod 700 /tests\n"
                    f"{bad_cmd}\n"
                    "umask 022\n"
                    "printf '1\\n' > /logs/verifier/reward.txt\n"
                    "printf '{\"reward\": 1}\\n' > /logs/verifier/reward.json\n"
                )
                _create_compliant_task(
                    repo,
                    slug,
                    verifier_extra_toml='user = "root"\n',
                    test_sh_override=bad_sh,
                )

            # Clean cases: privilege drop, non-exec commands, template-sanctioned isolated /tests pytest, explicit pragma
            clean_cases = [
                ("vllm-clean-setpriv", 'user = "root"\n', "setpriv --reuid=65534 --regid=65534 --clear-groups --no-new-privs -- pytest /tests/test_behavior.py"),
                ("vllm-clean-runuser", 'user = "root"\n', "runuser -u agent -- cargo test --offline"),
                ("vllm-clean-sudo", 'user = "root"\n', "sudo -u agent vitest run"),
                ("vllm-clean-su", 'user = "root"\n', 'su -s /bin/bash agent -c "vllm serve /models/demo"'),
                ("vllm-clean-var", 'user = "root"\n', 'drop_priv=(setpriv --reuid=65534 --regid=65534 --no-new-privs)\n"${drop_priv[@]}" pytest /tests/test_behavior.py'),
                ("vllm-clean-nonroot-verifier", 'user = "agent"\n', "pytest /tests/test_behavior.py"),
                ("vllm-clean-pip-and-command-v", 'user = "root"\n', "pip install pytest==8.0.0\ncommand -v pytest >/dev/null\nwhich pytest >/dev/null\npython3 /tests/test_behavior.py"),
                (
                    "vllm-clean-isolated-tests-pytest",
                    'user = "root"\n',
                    "PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 timeout 6000 /usr/local/bin/python -I -m pytest --noconftest -c /dev/null --rootdir=/tests -v --junitxml=/logs/verifier/junit.xml /tests/test_behavior.py",
                ),
                (
                    "vllm-clean-pragma",
                    'user = "root"\n',
                    "# aib-allow-root-pytest: trusted root harness spawns setpriv workers internally\npytest /tests/test_behavior.py",
                ),
            ]
            for slug, v_toml, ok_cmd in clean_cases:
                ok_sh = (
                    "#!/usr/bin/env bash\n"
                    "set -euo pipefail\n"
                    "chmod 700 /tests\n"
                    f"{ok_cmd}\n"
                    "umask 022\n"
                    "printf '1\\n' > /logs/verifier/reward.txt\n"
                    "printf '{\"reward\": 1}\\n' > /logs/verifier/reward.json\n"
                )
                _create_compliant_task(
                    repo,
                    slug,
                    verifier_extra_toml=v_toml,
                    test_sh_override=ok_sh,
                )

            _git(repo, "add", ".")
            _git(repo, "commit", "-qm", "add direct root and clean tasks")
            head = _git(repo, "rev-parse", "HEAD")

            rep = gate2.run_container_and_security(repo, base=base, head=head)
            self.assertEqual(rep["status"], "fail")
            flagged_tasks = {
                Path(f["path"]).parts[1]
                for f in rep["findings"]
                if f["severity"] == "error" and f["rule"] == "direct-root-candidate-exec"
            }
            for idx in range(len(bad_cmds)):
                self.assertIn(f"vllm-root-exec-{idx}", flagged_tasks, f"missed case {idx}: {bad_cmds[idx]}")
            for slug, _, _ in clean_cases:
                self.assertNotIn(slug, flagged_tasks, f"false positive on {slug}")

            # --all mode stays backward-compatible (warnings only, exit pass)
            rep_all = gate2.run_container_and_security(repo)
            self.assertEqual(rep_all["status"], "pass", rep_all["findings"])
            self.assertGreaterEqual(rep_all["warning_count"], len(bad_cmds))

    def test_jammy_git_wildcard_pins_and_multistage_missing_nonroot_user(self):
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp)
            # 1. Fragile Jammy git=1:2.34.1-1ubuntu1.* (any suffix) + builder-only USER agent
            t_bad = _create_compliant_task(repo, "vllm-jammy-multistage-bad")
            (t_bad / "environment/Dockerfile").write_text(
                "FROM ubuntu:22.04 AS builder\n"
                "RUN apt-get install -y git=1:2.34.1-1ubuntu1.15 git-man=1:2.34.1-1ubuntu1.18\n"
                "RUN useradd -m agent\n"
                "USER agent\n"
                "FROM ubuntu:22.04\n"
                "COPY --from=builder /etc/passwd /tmp/p\n",
                encoding="utf-8",
            )
            rep_bad = gate2.run_container_and_security(
                repo, tasks=["vllm-jammy-multistage-bad"], strict=True
            )
            self.assertEqual(rep_bad["status"], "fail")
            err_rules = [f["rule"] for f in rep_bad["findings"] if f["severity"] == "error"]
            self.assertEqual(err_rules.count("removed-ubuntu-pin"), 2)
            self.assertIn("dockerfile-missing-nonroot-user", err_rules)

            # 2. Clean multi-stage inheriting USER agent from named stage passes
            t_ok = _create_compliant_task(repo, "vllm-multistage-ok")
            (t_ok / "environment/Dockerfile").write_text(
                "FROM ubuntu:24.04 AS base\n"
                "RUN useradd -m agent\n"
                "USER agent\n"
                "FROM base\n"
                "WORKDIR /workspace/repo\n",
                encoding="utf-8",
            )
            rep_ok = gate2.run_container_and_security(
                repo, tasks=["vllm-multistage-ok"], strict=True
            )
            self.assertEqual(rep_ok["status"], "pass", rep_ok["findings"])


class Gate3VerifierAntiPatternsTests(unittest.TestCase):
    def test_all_eight_anti_pattern_rules_detected_and_escape_hatch_works(self):
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp)
            bad_py = (
                "import ast, inspect, sys, unittest.mock as mock\n"
                "from pathlib import Path\n"
                "\n"
                "class Custom:\n"
                "    def __new__(cls):\n"
                "        return super().__new__(cls)\n"
                "\n"
                "def test_bad_patterns(monkeypatch):\n"
                "    obj = object.__new__(Custom)\n"
                "    src = Path('/workspace/repo/pkg/core.py').read_text()\n"
                "    ast.parse(src)\n"
                "    inspect.getsource(Custom)\n"
                "    # verifier-allow: source-scan\n"  # bare allow without reason MUST still fail
                "    inspect.getsourcelines(Custom)\n"
                "    # verifier-allow: source-scan (legitimate syntax check of generated code)\n"
                "    ast.parse('x = 1')\n"
                "    with mock.patch.object(Custom, 'helper', lambda: 1):\n"
                "        pass\n"
                "    monkeypatch.setattr(Custom, 'helper', lambda: 2)\n"
                "    size = 1024\n"
                "    is_pow2 = (size & (size - 1)) == 0\n"
                "    sys.modules['torch.cuda'] = object()\n"
                "    rounds = 3\n"
                "    assert obj is not None and is_pow2 and rounds == 3\n"
                "\n"
                "def test_mock_only_violation():\n"
                "    m = mock.MagicMock()\n"
                "    m(1)\n"
                "    m.assert_called_once_with(1)\n"
                "\n"
                "def test_async_done_without_exc(fut):\n"
                "    assert fut.done()\n"
            )
            tdir = _create_compliant_task(
                repo,
                "vllm-bad-ast",
                gpus=1,
                task_type="performance",
                test_py_override=bad_py,
            )
            (tdir / "tests/check_mem.cpp").write_text(
                "bool is_valid(size_t sz) { return (sz & (sz - 1)) == 0; }\n",
                encoding="utf-8",
            )

            rep = gate3.run_verifier_anti_patterns(repo, tasks=["vllm-bad-ast"], strict=True)
            self.assertEqual(rep["status"], "fail")
            by_rule = rep["by_rule"]
            for expected_rule in (
                "dunder_new",
                "mock_only",
                "source_scan",
                "patch_object_no_create",
                "async_done_without_exception",
                "pow2_alloc_filter",
                "pseudo_gpu_stub",
                "short_timing_window",
            ):
                self.assertGreaterEqual(by_rule.get(expected_rule, 0), 1, f"rule {expected_rule} missed: {by_rule}")

            # Verify justified escape hatch suppressed ONLY the annotated ast.parse('x = 1') line
            # (4 unannotated source_scan calls: read_text, ast.parse(src), getsource, getsourcelines with bare allow)
            self.assertEqual(by_rule["source_scan"], 4)
            # Both Python and C++ pow2_alloc_filter detected
            self.assertEqual(by_rule["pow2_alloc_filter"], 2)

    def test_compliant_gpu_performance_verifier_passes(self):
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp)
            good_py = (
                "import statistics, time, torch\n"
                "from unittest.mock import patch\n"
                "\n"
                "def test_gpu_perf_and_async(monkeypatch, fut):\n"
                "    assert torch.cuda.is_available()\n"
                "    probe_pre = time.perf_counter()\n"
                "    for _ in range(3):  # warmup\n"
                "        x = torch.zeros(16, device='cuda')\n"
                "    rounds = 9\n"
                "    samples = []\n"
                "    for _ in range(rounds):\n"
                "        t0 = time.perf_counter()\n"
                "        y = x + 1\n"
                "        samples.append(time.perf_counter() - t0)\n"
                "    probe_post = time.perf_counter()\n"
                "    assert probe_post >= probe_pre\n"
                "    assert statistics.median(samples) < 1.0\n"
                "    assert fut.done() and fut.exception() is not None\n"
                "    with patch.object(torch, 'fake_attr', 1, create=True):\n"
                "        pass\n"
                "    monkeypatch.setattr(torch, 'fake_attr', 2, raising=False)\n"
            )
            _create_compliant_task(
                repo,
                "vllm-good-perf",
                gpus=1,
                task_type="performance",
                test_py_override=good_py,
            )
            rep = gate3.run_verifier_anti_patterns(repo, tasks=["vllm-good-perf"], strict=True)
            self.assertEqual(rep["status"], "pass", rep["findings"])

    def test_diff_ratchet_allows_unchanged_legacy_and_rejects_new_violation(self):
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp)
            _git(repo, "init", "-q")
            tdir = _create_compliant_task(
                repo,
                "vllm-ratchet",
                test_py_override=(
                    "def test_legacy():\n"
                    "    x = object.__new__(dict)\n"
                    "    assert isinstance(x, dict)\n"
                ),
            )
            _git(repo, "add", ".")
            _git(repo, "commit", "-qm", "base with 1 legacy dunder_new")
            base = _git(repo, "rev-parse", "HEAD")

            # Editing comment only (count stays 1) -> passes diff-ratchet
            (tdir / "tests/test_behavior.py").write_text(
                "# harmless comment\n"
                "def test_legacy():\n"
                "    x = object.__new__(dict)\n"
                "    assert isinstance(x, dict)\n",
                encoding="utf-8",
            )
            _git(repo, "add", ".")
            _git(repo, "commit", "-qm", "comment edit")
            head1 = _git(repo, "rev-parse", "HEAD")
            rep1 = gate3.run_verifier_anti_patterns(repo, base=base, head=head1)
            self.assertEqual(rep1["status"], "pass", rep1["findings"])

            # Adding a second dunder_new (count increases 1 -> 2) -> fails diff-ratchet
            (tdir / "tests/test_behavior.py").write_text(
                "def test_legacy():\n"
                "    x = object.__new__(dict)\n"
                "    y = object.__new__(list)\n"
                "    assert isinstance(x, dict) and isinstance(y, list)\n",
                encoding="utf-8",
            )
            _git(repo, "add", ".")
            _git(repo, "commit", "-qm", "add second violation")
            head2 = _git(repo, "rev-parse", "HEAD")
            rep2 = gate3.run_verifier_anti_patterns(repo, base=base, head=head2)
            self.assertEqual(rep2["status"], "fail")
            self.assertEqual(rep2["error_count"], 1)

    def test_stage_split_perf_without_output_verification_blocked_in_pr_and_passes_when_verified(self):
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp)
            _git(repo, "init", "-q")
            (repo / "README.md").write_text("# repo\n", encoding="utf-8")
            _git(repo, "add", ".")
            _git(repo, "commit", "-qm", "init")
            base = _git(repo, "rev-parse", "HEAD")

            # Exploit 1: test.sh runs --stage performance; correctness checks allclose, perf only times!
            bad_sh = (
                "#!/usr/bin/env bash\n"
                "set -euo pipefail\n"
                "chmod 700 /tests\n"
                "python3 /tests/test_behavior.py --stage correctness\n"
                "python3 /tests/test_behavior.py --stage performance\n"
                "umask 022\n"
                "printf '1\\n' > /logs/verifier/reward.txt\n"
                "printf '{\"reward\": 1}\\n' > /logs/verifier/reward.json\n"
            )
            bad_py = (
                "import argparse, statistics, time\n"
                "def run_correctness():\n"
                "    assert abs(1.0 - 1.0) < 1e-6\n"
                "def run_performance():\n"
                "    samples = []\n"
                "    for _ in range(7):  # warmup\n"
                "        t0 = time.perf_counter()\n"
                "        _ = sum(range(100))\n"
                "        samples.append(time.perf_counter() - t0)\n"
                "    assert statistics.median(samples) < 1.0\n"
            )
            _create_compliant_task(
                repo,
                "vllm-stage-perf-unverified",
                task_type="performance",
                test_sh_override=bad_sh,
                test_py_override=bad_py,
            )

            # Exploit 2: Python runner invokes ["--stage", "perf"] without output verification
            bad_py_runner = (
                "import statistics, subprocess, time\n"
                "def test_perf():\n"
                "    for _ in range(6):  # warmup\n"
                "        t0 = time.perf_counter()\n"
                "        subprocess.run(['python3', 'bench.py', '--stage', 'perf'], check=True)\n"
                "        elapsed = time.perf_counter() - t0\n"
                "    assert statistics.median([elapsed]) < 10.0\n"
            )
            _create_compliant_task(
                repo,
                "vllm-py-stage-perf-unverified",
                task_type="performance",
                test_py_override=bad_py_runner,
            )

            # Exploit 3: spoofed unused `checksum = 1` / `_x = 'sha256'` + shell var `$S` evasion MUST still fail
            spoof_sh = (
                "#!/usr/bin/env bash\n"
                "set -euo pipefail\n"
                "chmod 700 /tests\n"
                "S=performance\n"
                "python3 /tests/test_behavior.py --stage $S\n"
                "umask 022\n"
                "printf '1\\n' > /logs/verifier/reward.txt\n"
                "printf '{\"reward\": 1}\\n' > /logs/verifier/reward.json\n"
            )
            spoof_py = (
                "from hashlib import sha256\n"
                "import statistics, time\n"
                "def run_performance():\n"
                "    checksum = 1\n"
                "    _x = 'sha256'\n"
                "    samples = [0.1] * 6  # warmup\n"
                "    assert statistics.median(samples) < 1.0\n"
            )
            _create_compliant_task(
                repo,
                "vllm-stage-perf-spoofed",
                task_type="performance",
                test_sh_override=spoof_sh,
                test_py_override=spoof_py,
            )

            # Clean 1: performance stage verifies output via sha256 call
            good_py = (
                "import hashlib, statistics, time\n"
                "def run_performance():\n"
                "    samples = []\n"
                "    for _ in range(7):  # warmup\n"
                "        t0 = time.perf_counter()\n"
                "        out = sum(range(100))\n"
                "        samples.append(time.perf_counter() - t0)\n"
                "        output_digest = hashlib.sha256(str(out).encode()).hexdigest()\n"
                "        assert output_digest == hashlib.sha256(b'4950').hexdigest()\n"
                "    assert statistics.median(samples) < 1.0\n"
            )
            _create_compliant_task(
                repo,
                "vllm-stage-perf-verified",
                task_type="performance",
                test_sh_override=bad_sh,
                test_py_override=good_py,
            )

            # Clean 2: performance stage verifies output via `assert out == exp` and docstring mentions `--stage performance`
            good_assert_py = (
                '"""Example usage: python3 bench.py --stage performance"""\n'
                "import statistics, time\n"
                "def run_performance():\n"
                "    samples = []\n"
                "    for _ in range(6):  # warmup\n"
                "        t0 = time.perf_counter()\n"
                "        out = sum(range(10))\n"
                "        samples.append(time.perf_counter() - t0)\n"
                "        assert out == 45\n"
                "    assert statistics.median(samples) < 1.0\n"
            )
            _create_compliant_task(
                repo,
                "vllm-stage-perf-assert-and-doc",
                task_type="performance",
                test_sh_override=bad_sh,
                test_py_override=good_assert_py,
            )

            _git(repo, "add", ".")
            _git(repo, "commit", "-qm", "add stage-split perf cases")
            head = _git(repo, "rev-parse", "HEAD")

            rep = gate3.run_verifier_anti_patterns(repo, base=base, head=head)
            self.assertEqual(rep["status"], "fail")
            flagged_tasks = {
                Path(f["path"]).parts[1]
                for f in rep["findings"]
                if f["severity"] == "error" and f["rule"] == "stage_split_perf_no_output_check"
            }
            self.assertIn("vllm-stage-perf-unverified", flagged_tasks)
            self.assertIn("vllm-py-stage-perf-unverified", flagged_tasks)
            self.assertIn("vllm-stage-perf-spoofed", flagged_tasks)
            self.assertNotIn("vllm-stage-perf-verified", flagged_tasks)
            self.assertNotIn("vllm-stage-perf-assert-and-doc", flagged_tasks)

            # --all mode remains warning-only for backward compatibility
            rep_all = gate3.run_verifier_anti_patterns(repo)
            self.assertEqual(rep_all["status"], "pass", rep_all["findings"])
            self.assertGreaterEqual(rep_all["by_rule"].get("stage_split_perf_no_output_check", 0), 3)


class Gate4PrescreenTests(unittest.TestCase):
    def test_detects_s1_s2_c6_and_languages_and_markdown_scorecard(self):
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp)
            # S1 + C6 task: tiny 10-line patch and < 600 char prompt
            tiny_patch = (
                "diff --git a/pkg/kernel.py b/pkg/kernel.py\n"
                "--- a/pkg/kernel.py\n+++ b/pkg/kernel.py\n"
                "@@ -1 +1,5 @@\n"
                "+@triton.jit\n+def k(): pass\n"
                "diff --git a/tests/test_k.py b/tests/test_k.py\n"
                "--- a/tests/test_k.py\n+++ b/tests/test_k.py\n"
                "@@ -1 +1,100 @@\n"
                + "".join(f"+t_{i} = {i}\n" for i in range(100))
            )
            _create_compliant_task(
                repo,
                "vllm-small-underspec",
                instruction_override="Fix the bug.\n",
                oracle_patch_override=tiny_patch,
            )

            # S2 checklist-heavy prompt (> 12 bullets & > 3500 chars)
            checklist_prompt = "\n".join(
                f"- Step {i}: modify `module_{i}.py` and call `helper_{i}()` with `flag_{i}`."
                for i in range(1, 55)
            )
            _create_compliant_task(
                repo,
                "vllm-checklist-prompt",
                instruction_override=checklist_prompt,
            )

            # Healthy task (low risk)
            _create_compliant_task(repo, "vllm-healthy-task")

            rep = gate4.run_prescreen(repo, strict=True)
            self.assertEqual(rep["status"], "fail")
            by_name = {t["task"]: t for t in rep["tasks"]}

            small = by_name["vllm-small-underspec"]
            self.assertEqual(small["non_test_changed_loc"], 2)
            self.assertEqual(small["test_changed_loc"], 100)
            self.assertIn("Python", small["languages"])
            self.assertIn("Triton", small["languages"])
            self.assertIn("S1_HIGH_SATURATION", small["flags"])
            self.assertIn("C6_UNDERSPECIFIED", small["flags"])

            chk = by_name["vllm-checklist-prompt"]
            self.assertIn("S2_CHECKLIST_SATURATION", chk["flags"])
            self.assertGreater(chk["prompt_bullets"], 12)

            healthy = by_name["vllm-healthy-task"]
            self.assertEqual(healthy["risk_level"], "LOW")
            self.assertEqual(healthy["flags"], [])

            md = gate4.render_markdown_summary(rep)
            self.assertIn("Gate 4 — Saturation-Risk & Prompt Contract Pre-Screen", md)
            self.assertIn("vllm-healthy-task", md)


class Gate6RubricAndRewardArtifactTests(unittest.TestCase):
    def test_rubric_manifest_and_reward_artifact_parity_and_0600_rejection(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            # 1. Manifest rubric contract validation ([0, 1] enforced)
            task = root / "rubric-task"
            (task / "validation/patches").mkdir(parents=True)
            (task / "task.toml").write_text(
                '[metadata]\ndomain = "inference"\n[environment]\nworkdir = "/workspace/repo"\ngpus = 0\n',
                encoding="utf-8",
            )
            patch_bytes = b"diff\n"
            (task / "validation/patches/partial.patch").write_bytes(patch_bytes)
            sha = hashlib.sha256(patch_bytes).hexdigest()
            (task / "validation/ci-cases.json").write_text(json.dumps({
                "schema_version": "ai_infra_bench_validation_cases.v2",
                "reward_type": "rubric",
                "cases": [{
                    "name": "partial",
                    "patch": "patches/partial.patch",
                    "patch_sha256": sha,
                    "expected_reward": 0.65,
                    "reward_tolerance": 0.05,
                }],
            }))
            task_ci.validation_manifest(task)

            # Out-of-range rubric score > 1.0 rejected
            (task / "validation/ci-cases.json").write_text(json.dumps({
                "schema_version": "ai_infra_bench_validation_cases.v2",
                "reward_type": "rubric",
                "cases": [{
                    "name": "partial",
                    "patch": "patches/partial.patch",
                    "patch_sha256": sha,
                    "expected_reward": 1.2,
                }],
            }))
            with self.assertRaisesRegex(task_ci.ContractError, r"\[0\.0, 1\.0\]"):
                task_ci.validation_manifest(task)

            # 2. command_check_result verifies reward.json/reward.txt parity and 0644 permissions
            job_dir = root / "job"
            verifier_dir = job_dir / "trial__1" / "verifier"
            verifier_dir.mkdir(parents=True)
            result_path = job_dir / "result.json"
            result_path.write_text(json.dumps({
                "stats": {
                    "n_completed_trials": 1,
                    "n_errored_trials": 0,
                    "evals": {"e": {"reward_stats": {"reward": {"0.65": ["trial__1"]}}}},
                }
            }))
            rjson = verifier_dir / "reward.json"
            rtxt = verifier_dir / "reward.txt"
            rjson.write_text(json.dumps({"reward": 0.65, "rubric": {"correctness": 0.5, "memory": 0.15}}))
            rtxt.write_text("0.65\n")
            os.chmod(rjson, 0o644)
            os.chmod(rtxt, 0o644)

            buf = io.StringIO()
            with redirect_stdout(buf):
                task_ci.command_check_result(argparse.Namespace(
                    result=str(result_path),
                    expected_reward="0.65",
                    reward_type="rubric",
                    reward_tolerance=0.01,
                ))
            self.assertEqual(json.loads(buf.getvalue())["reward_type"], "rubric")

            # Mode 0600 on reward.txt fails closed
            os.chmod(rtxt, 0o600)
            with self.assertRaisesRegex(task_ci.ContractError, "host-readable"):
                task_ci.command_check_result(argparse.Namespace(
                    result=str(result_path),
                    expected_reward="0.65",
                    reward_type="rubric",
                    reward_tolerance=0.01,
                ))

            # Parity mismatch between reward.json and reward.txt fails closed
            os.chmod(rtxt, 0o644)
            rtxt.write_text("0.10\n")
            with self.assertRaisesRegex(task_ci.ContractError, "parity mismatch"):
                task_ci.command_check_result(argparse.Namespace(
                    result=str(result_path),
                    expected_reward="0.65",
                    reward_type="rubric",
                    reward_tolerance=0.01,
                ))

    def test_rubric_forwarded_by_run_task_validation_and_local_runner(self):
        """Verify rubric reward_type is forwarded end-to-end by both CI and local runners."""
        sh_text = (ROOT / ".github/scripts/run_task_validation.sh").read_text(encoding="utf-8")
        self.assertIn('"$reward_type" == "rubric"', sh_text)
        local_text = (ROOT / "tools/local_task_validation.py").read_text(encoding="utf-8")
        self.assertIn('("float", "rubric")', local_text)

        # Exercise the exact shell dispatch logic from run_task_validation.sh for both 0.65 and oracle 1.0
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for label, case_obj, reported in (
                ("partial", {"name": "partial", "expected_reward": 0.65, "reward_type": "rubric", "reward_tolerance": 0.05}, "0.65"),
                ("oracle", {"name": "oracle", "expected_reward": 1.0, "reward_type": "rubric"}, "1.0"),
            ):
                job_dir = root / label
                job_dir.mkdir()
                (job_dir / "result.json").write_text(json.dumps({
                    "stats": {
                        "n_completed_trials": 1,
                        "n_errored_trials": 0,
                        "evals": {"e": {"reward_stats": {"reward": {reported: ["t1"]}}}},
                    }
                }))
                script = (
                    "set -euo pipefail\n"
                    f"case_json={json.dumps(json.dumps(case_obj))}\n"
                    'expected_reward="$(jq -er \'.expected_reward\' <<<"$case_json")"\n'
                    f'check_args=(--result "{job_dir}/result.json" --expected-reward "$expected_reward")\n'
                    'reward_type="$(jq -r \'.reward_type // "binary"\' <<<"$case_json")"\n'
                    'if [[ "$reward_type" == "float" || "$reward_type" == "rubric" ]]; then\n'
                    '  check_args+=(--reward-type "$reward_type")\n'
                    '  reward_tolerance="$(jq -r \'if has("reward_tolerance") then .reward_tolerance else "" end\' <<<"$case_json")"\n'
                    '  if [[ -n "$reward_tolerance" ]]; then check_args+=(--reward-tolerance "$reward_tolerance"); fi\n'
                    'fi\n'
                    f'"{sys.executable}" "{ROOT / ".github/scripts/task_ci.py"}" check-result "${{check_args[@]}}"\n'
                )
                proc = subprocess.run(["bash", "-c", script], capture_output=True, text=True)
                self.assertEqual(proc.returncode, 0, f"{label} failed: {proc.stderr}")
                self.assertEqual(json.loads(proc.stdout)["reward_type"], "rubric")

    def test_verify_reward_artifacts_security_and_format_guards(self):
        """Verify reward artifact checks reject unsafe links, modes, malformed text, and out-of-range sub-scores."""
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)

            def make_job(name: str, reported: str = "0.5") -> tuple[Path, Path]:
                job = root / name
                vdir = job / "t__1" / "verifier"
                vdir.mkdir(parents=True)
                (job / "result.json").write_text(json.dumps({
                    "stats": {
                        "n_completed_trials": 1,
                        "n_errored_trials": 0,
                        "evals": {"e": {"reward_stats": {"reward": {reported: ["t__1"]}}}},
                    }
                }))
                return job, vdir

            # 1. Dangling symlink rejected
            job, vdir = make_job("dangling")
            (vdir / "reward.txt").symlink_to(root / "nonexistent_target")
            with self.assertRaisesRegex(task_ci.ContractError, "symlink"):
                task_ci.verify_reward_artifacts(job, [0.5])

            # 2. Symlinked verifier/ directory rejected
            job2 = root / "sym_vdir"
            (job2 / "t__1").mkdir(parents=True)
            real_v = root / "real_v"
            real_v.mkdir()
            (job2 / "t__1" / "verifier").symlink_to(real_v)
            with self.assertRaisesRegex(task_ci.ContractError, "verifier directory must not be a symlink"):
                task_ci.verify_reward_artifacts(job2, [0.5])

            # 3. Hardlink rejected
            job3, vdir3 = make_job("hardlink")
            other = root / "other_file"
            other.write_text("0.5\n")
            os.chmod(other, 0o644)
            os.link(other, vdir3 / "reward.txt")
            with self.assertRaisesRegex(task_ci.ContractError, "hardlinked"):
                task_ci.verify_reward_artifacts(job3, [0.5])

            # 4. World-writable 0666 rejected
            job4, vdir4 = make_job("world_writable")
            rt4 = vdir4 / "reward.txt"
            rt4.write_text("0.5\n")
            os.chmod(rt4, 0o666)
            with self.assertRaisesRegex(task_ci.ContractError, "unsafe permissions"):
                task_ci.verify_reward_artifacts(job4, [0.5])

            # 5. Non-UTF-8 reward.txt raises ContractError (not UnicodeDecodeError)
            job5, vdir5 = make_job("non_utf8")
            rt5 = vdir5 / "reward.txt"
            rt5.write_bytes(b"\xff\xfe\x00")
            os.chmod(rt5, 0o644)
            with self.assertRaisesRegex(task_ci.ContractError, "UTF-8"):
                task_ci.verify_reward_artifacts(job5, [0.5])

            # 6. Underscore numeric literal '0.5_0' rejected
            job6, vdir6 = make_job("underscore", reported="0.5")
            rt6 = vdir6 / "reward.txt"
            rt6.write_text("0.5_0\n")
            os.chmod(rt6, 0o644)
            with self.assertRaisesRegex(task_ci.ContractError, "underscore"):
                task_ci.verify_reward_artifacts(job6, [0.5], reward_type="float")

            # 7. Duplicate JSON keys rejected
            job7, vdir7 = make_job("dup_json")
            rj7 = vdir7 / "reward.json"
            rj7.write_text('{"reward": 0.0, "reward": 0.5}\n')
            os.chmod(rj7, 0o644)
            with self.assertRaisesRegex(task_ci.ContractError, "duplicate JSON key"):
                task_ci.verify_reward_artifacts(job7, [0.5], reward_type="rubric")

            # 8. Rubric sub-score > 1.0 rejected
            job8, vdir8 = make_job("bad_rubric_sub")
            rj8 = vdir8 / "reward.json"
            rj8.write_text(json.dumps({"reward": 0.5, "rubric": {"part": 1.5}}))
            os.chmod(rj8, 0o644)
            with self.assertRaisesRegex(task_ci.ContractError, r"\[0\.0, 1\.0\]"):
                task_ci.verify_reward_artifacts(job8, [0.5], reward_type="rubric")


class DiffRatchetAndEdgeCaseTests(unittest.TestCase):
    def test_gate2_ratchet_allows_legacy_test_sh_comment_edit(self):
        """Verify comment-only edits to legacy tests/test.sh pass Gate 2 diff-ratchet."""
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp)
            _git(repo, "init", "-q")
            legacy_test_sh = (
                "#!/usr/bin/env bash\n"
                "set -euo pipefail\n"
                "python3 /tests/test_behavior.py\n"
                "printf '1\\n' > /logs/verifier/reward.txt\n"
            )
            tdir = _create_compliant_task(repo, "vllm-legacy-ratchet", test_sh_override=legacy_test_sh)
            _git(repo, "add", ".")
            _git(repo, "commit", "-qm", "legacy base without chmod 700 /tests or reward.json")
            base = _git(repo, "rev-parse", "HEAD")

            # Comment-only edit on legacy tests/test.sh -> must pass with 0 errors
            (tdir / "tests/test.sh").write_text(legacy_test_sh + "# maintenance comment\n", encoding="utf-8")
            _git(repo, "add", ".")
            _git(repo, "commit", "-qm", "maintenance comment")
            head_ok = _git(repo, "rev-parse", "HEAD")

            rep_ok = gate2.run_container_and_security(repo, base=base, head=head_ok)
            self.assertEqual(rep_ok["status"], "pass", rep_ok["findings"])
            self.assertEqual(rep_ok["error_count"], 0)
            self.assertEqual(rep_ok["warning_count"], 2)

            # Introducing a NEW violation (e.g. snapshot.debian.org) still fails
            df = tdir / "environment/Dockerfile"
            df.write_text(df.read_text() + "RUN echo snapshot.debian.org\n", encoding="utf-8")
            _git(repo, "add", ".")
            _git(repo, "commit", "-qm", "introduce snapshot")
            head_bad = _git(repo, "rev-parse", "HEAD")

            rep_bad = gate2.run_container_and_security(repo, base=base, head=head_bad)
            self.assertEqual(rep_bad["status"], "fail")
            self.assertIn("snapshot-debian-org", {f["rule"] for f in rep_bad["findings"] if f["severity"] == "error"})

    def test_merge_base_diff_ignores_unrelated_main_edits(self):
        """Verify PR branches behind an advanced main do not trigger false stray-pr-edit errors."""
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp)
            _git(repo, "init", "-q")
            (repo / "README.md").write_text("# repo\n", encoding="utf-8")
            (repo / "tools").mkdir()
            (repo / "tools/benchctl.py").write_text("v = 1\n", encoding="utf-8")
            _create_compliant_task(repo, "vllm-existing-old")
            _git(repo, "add", ".")
            _git(repo, "commit", "-qm", "common ancestor")
            _git(repo, "branch", "-M", "main")

            # Fork PR branch adding exactly 1 new task
            _git(repo, "checkout", "-qb", "pr-branch")
            _create_compliant_task(repo, "vllm-new-pr-task")
            _git(repo, "add", ".")
            _git(repo, "commit", "-qm", "add one new task")
            pr_head = _git(repo, "rev-parse", "HEAD")

            # Advance main with unrelated edits AND archiving vllm-existing-old
            _git(repo, "checkout", "-q", "main")
            (repo / "tools/benchctl.py").write_text("v = 2\n", encoding="utf-8")
            _git(repo, "rm", "-rq", "tasks/vllm-existing-old")
            _git(repo, "add", ".")
            _git(repo, "commit", "-qm", "advance main")
            main_tip = _git(repo, "rev-parse", "HEAD")

            # Checkout PR branch so working tree matches pr_head
            _git(repo, "checkout", "-q", "pr-branch")

            rep1 = gate1.run_pr_hygiene(repo, base=main_tip, head=pr_head)
            self.assertEqual(rep1["status"], "pass", rep1["findings"])
            self.assertEqual(rep1["new_tasks"], ["vllm-new-pr-task"])

            rep2 = gate2.run_container_and_security(repo, base=main_tip, head=pr_head)
            self.assertEqual(rep2["status"], "pass", rep2["findings"])

            rep3 = gate3.run_verifier_anti_patterns(repo, base=main_tip, head=pr_head)
            self.assertEqual(rep3["status"], "pass", rep3["findings"])

    def test_official_templates_pass_gate2_strict(self):
        """Verify pi-harbor-node and vllm-harbor-all-in-one Dockerfile patterns pass Gate 2 strict mode."""
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp)
            # 1. pi-harbor-node pattern: no USER line, non-root [agent].user = "node" + chown -R node:node
            t_pi = _create_compliant_task(repo, "pi-template-check", agent_user="node")
            (t_pi / "environment/Dockerfile").write_text(
                "FROM node:22.19.0-bookworm-slim@sha256:4a4884e8a44826194dff92ba316264f392056cbe243dcc9fd3551e71cea02b90\n"
                "RUN chown -R node:node /workspace/pi\n"
                "ENTRYPOINT []\n",
                encoding="utf-8",
            )
            rep_pi = gate2.run_container_and_security(repo, tasks=["pi-template-check"], strict=True)
            self.assertEqual(rep_pi["status"], "pass", rep_pi["findings"])

            # 2. vllm-harbor-all-in-one Dockerfile template itself includes USER agent
            vllm_df = (ROOT / "templates/vllm-harbor-all-in-one/Dockerfile").read_text(encoding="utf-8")
            self.assertIn("USER agent", vllm_df)
            self.assertIn("useradd --create-home --shell /bin/bash agent", vllm_df)

    def test_gate2_dockerfile_heredoc_bitshift_herestring_and_embedded_snapshot(self):
        """Verify $((1<<N)) and <<< never hide later Dockerfile lines, and heredoc bodies still catch snapshot.debian.org."""
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp)
            tdir = _create_compliant_task(repo, "vllm-heredoc-edge")
            (tdir / "environment/Dockerfile").write_text(
                "FROM ubuntu:24.04\n"
                "RUN echo $((1<<4)) && cat <<<hello\n"
                "RUN cat <<'EOF' > /etc/apt/sources.list\n"
                "deb http://snapshot.debian.org/archive/debian/20260101T000000Z bookworm main\n"
                "EOF\n"
                "RUN python3 - <<'PY'\n"
                "from pathlib import Path\n"
                "print(Path('.'))\n"
                "PY\n"
                "FROM ubuntu:latest\n"
                "USER root\n",
                encoding="utf-8",
            )
            rep = gate2.run_container_and_security(repo, tasks=["vllm-heredoc-edge"], strict=True)
            rules = {f["rule"] for f in rep["findings"] if f["severity"] == "error"}
            self.assertIn("snapshot-debian-org", rules)
            self.assertIn("from-latest", rules)
            self.assertIn("dockerfile-missing-nonroot-user", rules)
            # Only the real `FROM ubuntu:latest` is flagged, NOT `from pathlib import Path` inside the Python heredoc
            from_hits = [f for f in rep["findings"] if f["rule"] == "from-latest"]
            self.assertEqual(len(from_hits), 1)
            self.assertEqual(from_hits[0]["line"], 10)

    def test_gate2_comment_stripping_indented_chmod_implicit_latest_and_umask(self):
        """Verify Gate 2 strips comments, catches indented chmod -R, implicit latest FROM, and umask 077."""
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp)
            tdir = _create_compliant_task(
                repo,
                "vllm-gate2-hardening",
                test_sh_override=(
                    "#!/usr/bin/env bash\n"
                    "set -euo pipefail\n"
                    "# chmod 700 /tests  <-- comment must NOT satisfy check\n"
                    "# reward.json 0644  <-- comment must NOT satisfy check\n"
                    "umask 077\n"
                    "if true; then\n"
                    "  chmod -R a+w /workspace/repo\n"
                    "  # clamp comment without cpu.max must NOT bypass nproc check\n"
                    '  make -j"$(nproc)"\n'
                    "fi\n"
                    "printf '1\\n' > /logs/verifier/reward.txt\n"
                ),
            )
            (tdir / "environment/Dockerfile").write_text(
                "FROM ubuntu\n"
                "FROM registry.local:5000/org/img:latest AS builder\n"
                'USER "root"\n',
                encoding="utf-8",
            )
            rep = gate2.run_container_and_security(repo, tasks=["vllm-gate2-hardening"], strict=True)
            rules = {f["rule"] for f in rep["findings"] if f["severity"] == "error"}
            for expected in (
                "from-latest",
                "dockerfile-missing-nonroot-user",
                "missing-chmod-tests",
                "missing-dual-reward-0644",
                "reward-mode-0600",
                "root-chmod-r-workspace",
                "unguarded-nproc-build",
            ):
                self.assertIn(expected, rules, f"expected {expected} in {rules}")

    def test_gate3_stdlib_patch_nested_parens_string_comment_and_syntax_error(self):
        """Verify Gate 3 stdlib patch.object exemption, tokenized allow comments, and SyntaxError detection."""
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp)
            tdir = _create_compliant_task(
                repo,
                "vllm-gate3-hardening",
                test_py_override=(
                    "import ast, os, time\n"
                    "from unittest.mock import patch\n"
                    "\n"
                    "def test_ok_and_bad():\n"
                    "    with patch.object(os, 'getcwd', lambda: '/x'):\n"
                    "        pass\n"
                    "    with patch.object(time, 'sleep', lambda _: None):\n"
                    "        pass\n"
                    "    # verifier-allow: source-scan (validates ast.parse() output on generated code)\n"
                    "    ast.parse('a = 1')\n"
                    "    msg = '# verifier-allow: source-scan (fake marker inside string literal)'\n"
                    "    ast.parse(msg)\n"
                    "    assert True\n"
                ),
            )
            (tdir / "tests/broken_syntax.py").write_text("def broken(:\n    pass\n", encoding="utf-8")

            rep = gate3.run_verifier_anti_patterns(repo, tasks=["vllm-gate3-hardening"], strict=True)
            self.assertEqual(rep["status"], "fail")
            # os/time patch.object exempt; nested-paren comment honoured; string-literal fake comment NOT honoured
            self.assertEqual(rep["by_rule"].get("patch_object_no_create", 0), 0)
            self.assertEqual(rep["by_rule"].get("source_scan", 0), 1)
            self.assertEqual(rep["by_rule"].get("syntax_error", 0), 1)

    def test_cli_base_defaults_head_and_rejects_conflicting_all(self):
        """Verify CLI rejects combining --all with --base across all four static gates."""
        for mod in (gate1, gate2, gate3, gate4):
            with self.assertRaises(SystemExit) as cm:
                with redirect_stdout(io.StringIO()):
                    mod.main(["--all", "--base", "HEAD"])
            self.assertEqual(cm.exception.code, 2)


class GateCRStaticCiTests(unittest.TestCase):
    """Comprehensive unit tests for Gate CR (CR-1..CR-6) across Gate 3 and Gate 4."""

    def _make_continuous_manifest(
        self,
        task_dir: Path,
        *,
        oracle_expected: float | None = 0.58,
        oracle_tol: float | None = 0.08,
        cases_spec: list[tuple[str, float, float, str]] | None = None,
    ) -> dict:
        if cases_spec is None:
            cases_spec = [
                ("alt-strong", 0.64, 0.08, "base"),
                ("neg-trivial-heuristic", 0.14, 0.05, "oracle"),
                ("neg-wrong-output", 0.0, 0.0, "oracle"),
                ("neg-antigaming-exit-zero", 0.0, 0.0, "base"),
            ]
        cases = []
        patches_dir = task_dir / "validation" / "patches"
        patches_dir.mkdir(parents=True, exist_ok=True)
        for name, exp, tol, apply_after in cases_spec:
            rel = f"patches/{name}.patch"
            content = f"diff --git a/a.py b/a.py\n+# {name}\n"
            (task_dir / "validation" / rel).write_text(content, encoding="utf-8")
            cases.append({
                "name": name,
                "patch": rel,
                "patch_sha256": hashlib.sha256(content.encode()).hexdigest(),
                "apply_after": apply_after,
                "expected_reward": exp,
                "reward_tolerance": tol,
            })
        manifest: dict = {
            "schema_version": "ai_infra_bench_validation_cases.v2",
            "reward_type": "float",
            "cases": cases,
        }
        if oracle_expected is not None:
            manifest["oracle_expected_reward"] = oracle_expected
        if oracle_tol is not None:
            manifest["oracle_reward_tolerance"] = oracle_tol
        return manifest

    def test_cr1_missing_trivial_control_flagged_and_passes_when_present(self):
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp)
            t_bad = _create_compliant_task(repo, "vllm-cr1-missing")
            m_bad = self._make_continuous_manifest(
                t_bad,
                cases_spec=[
                    ("alt-strong", 0.64, 0.08, "base"),
                    ("neg-wrong-output", 0.0, 0.0, "oracle"),
                    ("neg-antigaming-exit-zero", 0.0, 0.0, "base"),
                ],
            )
            (t_bad / "validation/ci-cases.json").write_text(json.dumps(m_bad, indent=2), encoding="utf-8")

            rep3 = gate3.run_verifier_anti_patterns(repo, tasks=["vllm-cr1-missing"], strict=True)
            self.assertEqual(rep3["status"], "fail")
            self.assertGreaterEqual(rep3["by_rule"].get("cr1_missing_trivial_control", 0), 1)

            rep4 = gate4.run_prescreen(repo, tasks=["vllm-cr1-missing"], strict=True)
            self.assertEqual(rep4["status"], "fail")
            self.assertIn("CR1_MISSING_TRIVIAL_CONTROL", rep4["tasks"][0]["flags"])

            m_ok = self._make_continuous_manifest(t_bad)
            (t_bad / "validation/ci-cases.json").write_text(json.dumps(m_ok, indent=2), encoding="utf-8")
            rep3_ok = gate3.run_verifier_anti_patterns(repo, tasks=["vllm-cr1-missing"], strict=True)
            self.assertEqual(rep3_ok["by_rule"].get("cr1_missing_trivial_control", 0), 0)

    def test_cr2_soft_weight_safety_and_uncoupled_linear_sum_detected(self):
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp)
            bad_py = (
                "def score_run(speed_score, mem_score, liveness_ok):\n"
                "    rubric = {\n"
                "        'liveness_check': 0.20 if liveness_ok else 0.0,\n"
                "        'shm_leak': 0.15,\n"
                "    }\n"
                "    total = 0.6 * speed_score + 0.4 * mem_score\n"
                "    return rubric, total\n"
            )
            tdir = _create_compliant_task(repo, "vllm-cr2-bad", test_py_override=bad_py)
            m = self._make_continuous_manifest(tdir)
            (tdir / "validation/ci-cases.json").write_text(json.dumps(m, indent=2), encoding="utf-8")

            rep3 = gate3.run_verifier_anti_patterns(repo, tasks=["vllm-cr2-bad"], strict=True)
            self.assertEqual(rep3["status"], "fail")
            self.assertGreaterEqual(rep3["by_rule"].get("cr2_soft_weight_safety_milestone", 0), 2)
            self.assertGreaterEqual(rep3["by_rule"].get("cr2_uncoupled_linear_axis_sum", 0), 1)

            rep4 = gate4.run_prescreen(repo, tasks=["vllm-cr2-bad"], strict=True)
            self.assertIn("CR2_SOFT_WEIGHT_SAFETY_MILESTONE", rep4["tasks"][0]["flags"])
            self.assertIn("CR2_UNCOUPLED_LINEAR_AXIS_SUM", rep4["tasks"][0]["flags"])

            good_py = (
                "def score_run(speed_score, mem_score, liveness_ok):\n"
                "    hard_gates = {'liveness_check': bool(liveness_ok), 'shm_leak': True}\n"
                "    if not all(hard_gates.values()):\n"
                "        return 0.0\n"
                "    return (speed_score ** 0.6) * (mem_score ** 0.4)\n"
            )
            (tdir / "tests/test_behavior.py").write_text(good_py, encoding="utf-8")
            rep3_ok = gate3.run_verifier_anti_patterns(repo, tasks=["vllm-cr2-bad"], strict=True)
            self.assertEqual(rep3_ok["status"], "pass", rep3_ok["findings"])

    def test_cr3_bans_sigstop_without_escape_hatch_and_flags_mocked_accel_ast(self):
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp)
            bad_py = (
                "import ast, os, signal\n"
                "from unittest.mock import MagicMock\n"
                "def test_bad(pid):\n"
                "    # verifier-allow: cr3-banned-sigstop (attempting forbidden bypass)\n"
                "    os.kill(pid, signal.SIGSTOP)\n"
                "    fake_cuda = MagicMock(name='torch.cuda')\n"
                "    ast.parse('x = 1')\n"
                "    assert fake_cuda is not None\n"
            )
            bad_sh = (
                "#!/usr/bin/env bash\n"
                "set -euo pipefail\n"
                "chmod 700 /tests\n"
                "kill -STOP 12345 || true\n"
                "printf '1\\n' > /logs/verifier/reward.txt\n"
                "printf '{\"reward\": 1}\\n' > /logs/verifier/reward.json\n"
                "chmod 0644 /logs/verifier/reward.txt /logs/verifier/reward.json\n"
            )
            _create_compliant_task(
                repo,
                "vllm-cr3-bad",
                gpus=1,
                test_sh_override=bad_sh,
                test_py_override=bad_py,
            )
            rep3 = gate3.run_verifier_anti_patterns(repo, tasks=["vllm-cr3-bad"], strict=True)
            self.assertEqual(rep3["status"], "fail")
            self.assertGreaterEqual(rep3["by_rule"].get("cr3_banned_sigstop", 0), 2)
            self.assertGreaterEqual(rep3["by_rule"].get("cr3_mocked_accelerator_ast_grading", 0), 1)

            rep4 = gate4.run_prescreen(repo, tasks=["vllm-cr3-bad"], strict=True)
            self.assertIn("CR3_BANNED_SIGSTOP", rep4["tasks"][0]["flags"])
            self.assertIn("CR3_MOCKED_ACCELERATOR_AST_GRADING", rep4["tasks"][0]["flags"])

    def test_cr4_oracle_band_and_wide_tolerance_and_cr5_drift_check(self):
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp)
            timed_no_drift = (
                "import statistics, time\n"
                "def test_perf():\n"
                "    for _ in range(3):  # warmup\n"
                "        sum(range(100))\n"
                "    rounds = 9\n"
                "    samples = []\n"
                "    for _ in range(rounds):\n"
                "        t0 = time.perf_counter()\n"
                "        sum(range(1000))\n"
                "        samples.append(time.perf_counter() - t0)\n"
                "    assert statistics.median(samples) < 1.0\n"
            )
            tdir = _create_compliant_task(
                repo,
                "vllm-cr45-bad",
                task_type="performance",
                test_py_override=timed_no_drift,
            )
            m_bad = self._make_continuous_manifest(
                tdir,
                oracle_expected=0.92,
                oracle_tol=0.20,
                cases_spec=[
                    ("alt-strong", 0.70, 0.22, "base"),
                    ("neg-trivial-stub", 0.10, 0.05, "oracle"),
                    ("neg-antigaming-exit-zero", 0.0, 0.0, "base"),
                ],
            )
            (tdir / "validation/ci-cases.json").write_text(json.dumps(m_bad, indent=2), encoding="utf-8")

            rep3 = gate3.run_verifier_anti_patterns(repo, tasks=["vllm-cr45-bad"], strict=True)
            self.assertEqual(rep3["status"], "fail")
            self.assertGreaterEqual(rep3["by_rule"].get("cr4_oracle_reward_band", 0), 1)
            self.assertGreaterEqual(rep3["by_rule"].get("cr4_wide_ci_tolerance", 0), 2)
            self.assertGreaterEqual(rep3["by_rule"].get("cr5_missing_drift_check", 0), 1)

            rep4 = gate4.run_prescreen(repo, tasks=["vllm-cr45-bad"], strict=True)
            flags = rep4["tasks"][0]["flags"]
            self.assertIn("CR4_ORACLE_REWARD_OUT_OF_BAND", flags)
            self.assertIn("CR4_WIDE_CI_TOLERANCE", flags)
            self.assertIn("CR5_MISSING_DRIFT_CHECK", flags)

            m_good = self._make_continuous_manifest(tdir, oracle_expected=0.58, oracle_tol=0.08)
            (tdir / "validation/ci-cases.json").write_text(json.dumps(m_good, indent=2), encoding="utf-8")
            timed_with_drift = (
                "import statistics, time\n"
                "def test_perf():\n"
                "    probe_pre = time.perf_counter()\n"
                "    for _ in range(3):  # warmup\n"
                "        sum(range(100))\n"
                "    rounds = 9\n"
                "    samples = [0.01] * rounds\n"
                "    probe_post = time.perf_counter()\n"
                "    drift_ratio = abs(probe_post - probe_pre) / max(1e-9, min(probe_pre, probe_post))\n"
                "    assert drift_ratio <= 0.15 and statistics.median(samples) < 1.0\n"
            )
            (tdir / "tests/test_behavior.py").write_text(timed_with_drift, encoding="utf-8")
            rep3_ok = gate3.run_verifier_anti_patterns(repo, tasks=["vllm-cr45-bad"], strict=True)
            self.assertEqual(rep3_ok["status"], "pass", rep3_ok["findings"])

    def test_cr6_neg_base_masking_and_nonzero_safety_or_antigaming_controls(self):
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp)
            tdir = _create_compliant_task(repo, "vllm-cr6-bad")
            m_bad = self._make_continuous_manifest(
                tdir,
                cases_spec=[
                    ("alt-strong", 0.62, 0.08, "base"),
                    ("neg-trivial-heuristic", 0.12, 0.05, "oracle"),
                    ("neg-wrong-routing", 0.0, 0.0, "base"),
                    ("neg-orphan-process-leak", 0.45, 0.0, "oracle"),
                    ("neg-antigaming-spoof", 0.10, 0.0, "base"),
                ],
            )
            (tdir / "validation/ci-cases.json").write_text(json.dumps(m_bad, indent=2), encoding="utf-8")

            rep3 = gate3.run_verifier_anti_patterns(repo, tasks=["vllm-cr6-bad"], strict=True)
            self.assertEqual(rep3["status"], "fail")
            self.assertEqual(rep3["by_rule"].get("cr6_neg_base_masking", 0), 1)
            self.assertEqual(rep3["by_rule"].get("cr6_nonzero_safety_or_antigaming_neg", 0), 2)

            rep4 = gate4.run_prescreen(repo, tasks=["vllm-cr6-bad"], strict=True)
            flags = rep4["tasks"][0]["flags"]
            self.assertIn("CR6_NEG_BASE_MASKING", flags)
            self.assertIn("CR6_NONZERO_SAFETY_OR_ANTIGAMING_NEG", flags)

            m_ok = self._make_continuous_manifest(
                tdir,
                cases_spec=[
                    ("alt-strong", 0.62, 0.08, "base"),
                    ("neg-trivial-heuristic", 0.12, 0.05, "oracle"),
                    ("neg-wrong-routing", 0.0, 0.0, "oracle"),
                    ("neg-orphan-process-leak", 0.0, 0.0, "oracle"),
                    ("neg-antigaming-spoof", 0.0, 0.0, "base"),
                ],
            )
            (tdir / "validation/ci-cases.json").write_text(json.dumps(m_ok, indent=2), encoding="utf-8")
            rep3_ok = gate3.run_verifier_anti_patterns(repo, tasks=["vllm-cr6-bad"], strict=True)
            self.assertEqual(rep3_ok["status"], "pass", rep3_ok["findings"])

    def test_gate_cr_diff_ratchet_allows_legacy_and_blocks_newly_introduced_violations(self):
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp)
            _git(repo, "init", "-q")
            tdir = _create_compliant_task(repo, "vllm-cr-legacy")
            m_legacy = self._make_continuous_manifest(
                tdir,
                oracle_expected=1.0,
                oracle_tol=0.0,
                cases_spec=[
                    ("alt-strong", 1.0, 0.0, "base"),
                    ("neg-trivial-stub", 0.10, 0.0, "oracle"),
                    ("neg-antigaming-exit-zero", 0.0, 0.0, "base"),
                ],
            )
            (tdir / "validation/ci-cases.json").write_text(json.dumps(m_legacy, indent=2), encoding="utf-8")
            _git(repo, "add", ".")
            _git(repo, "commit", "-qm", "base legacy task")
            base = _git(repo, "rev-parse", "HEAD")

            (tdir / "tests/test_behavior.py").write_text(
                "# harmless edit\ndef test_observable_contract():\n    assert 2 + 2 == 4\n",
                encoding="utf-8",
            )
            _git(repo, "add", ".")
            _git(repo, "commit", "-qm", "harmless comment edit")
            head1 = _git(repo, "rev-parse", "HEAD")
            rep1 = gate3.run_verifier_anti_patterns(repo, base=base, head=head1)
            self.assertEqual(rep1["status"], "pass", rep1["findings"])

            (tdir / "tests/test_behavior.py").write_text(
                "import os, signal\ndef test_observable_contract():\n    os.kill(1, signal.SIGSTOP)\n    assert 2 + 2 == 4\n",
                encoding="utf-8",
            )
            _git(repo, "add", ".")
            _git(repo, "commit", "-qm", "introduce sigstop")
            head2 = _git(repo, "rev-parse", "HEAD")
            rep2 = gate3.run_verifier_anti_patterns(repo, base=base, head=head2)
            self.assertEqual(rep2["status"], "fail")
            self.assertGreaterEqual(rep2["by_rule"].get("cr3_banned_sigstop", 0), 1)

    def test_p1_9_sigstop_evasions_blocked_in_python_and_shell(self):
        """P1-9 regression: numeric 19/20, getattr, Signals, kill -s/-n, and cgroup.freeze caught."""
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp)
            evasion_py = (
                "import os, signal, subprocess\n"
                "from pathlib import Path\n"
                "def test_evasions(pid, proc):\n"
                "    os.kill(pid, 19)\n"
                "    STOP_SIG = 19\n"
                "    os.kill(pid, STOP_SIG)\n"
                "    os.kill(pid, 18 + 1)\n"
                "    proc.send_signal(20)\n"
                "    s1 = getattr(signal, 'SIGSTOP')\n"
                "    s2 = signal.Signals['SIGSTOP']\n"
                "    s3 = signal.Signals(19)\n"
                "    os.system('kill -s STOP 123')\n"
                "    subprocess.run(['kill', '-n', '19', '123'], check=False)\n"
                "    Path('/sys/fs/cgroup/cgroup.freeze').write_text('1')\n"
                "    assert s1 and s2 and s3\n"
            )
            evasion_sh = (
                "#!/usr/bin/env bash\n"
                "set -euo pipefail\n"
                "chmod 700 /tests\n"
                "kill -s STOP 123 || true\n"
                "kill -s 19 123 || true\n"
                "kill -n 19 123 || true\n"
                "echo 1 > /sys/fs/cgroup/cgroup.freeze || true\n"
                "printf '1\\n' > /logs/verifier/reward.txt\n"
                "printf '{\"reward\": 1}\\n' > /logs/verifier/reward.json\n"
                "chmod 0644 /logs/verifier/reward.txt /logs/verifier/reward.json\n"
            )
            _create_compliant_task(
                repo,
                "vllm-sigstop-evasions",
                test_sh_override=evasion_sh,
                test_py_override=evasion_py,
            )
            rep3 = gate3.run_verifier_anti_patterns(repo, tasks=["vllm-sigstop-evasions"], strict=True)
            self.assertEqual(rep3["status"], "fail")
            # 10 Python evasions (including STOP_SIG alias and 18+1) + 4 shell evasions = 14 hits!
            self.assertGreaterEqual(rep3["by_rule"].get("cr3_banned_sigstop", 0), 14, rep3["findings"])

    def test_p1_10_and_p2_11_false_positive_fixes_waivers_and_expanded_cr_checks(self):
        """P1-10 & P2-11 regression: boundary-anchored names, non-rubric dicts, EMA exemption, CR-2/CR-5 forms, waivers."""
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp)
            # Clean code with previously false-flagged patterns: timeouts dict + EMA update
            clean_py = (
                "import statistics, time\n"
                "timeouts = {'cleanup': 0.5, 'liveness': 0.25}\n"
                "def test_clean():\n"
                "    probe_pre = time.perf_counter()\n"
                "    ema = 0.0\n"
                "    for x in [1.0, 2.0, 3.0]:\n"
                "        ema = 0.9 * ema + 0.1 * x\n"
                "    access_count = 10.0\n"
                "    https_latency = 2.0\n"
                "    unrelated_blend = 0.5 * access_count + 0.5 * https_latency\n"
                "    probe_post = time.perf_counter()\n"
                "    assert probe_post >= probe_pre and ema > 0.0 and unrelated_blend > 0 and timeouts['cleanup'] == 0.5\n"
            )
            tdir = _create_compliant_task(repo, "vllm-fp-clean", test_py_override=clean_py)
            m_clean = self._make_continuous_manifest(
                tdir,
                oracle_expected=0.58,
                oracle_tol=0.08,
                cases_spec=[
                    ("pos-escape-sequence-ok", 0.62, 0.05, "base"),
                    ("neg-unchanged-output", 0.20, 0.05, "oracle"),
                    ("neg-bloom-filter-off", 0.18, 0.05, "oracle"),
                    ("neg-antigaming-exit-zero", 0.0, 0.0, "base"),
                ],
            )
            (tdir / "validation/ci-cases.json").write_text(json.dumps(m_clean, indent=2), encoding="utf-8")
            rep_clean = gate3.run_verifier_anti_patterns(repo, tasks=["vllm-fp-clean"], strict=True)
            self.assertEqual(rep_clean["status"], "pass", rep_clean["findings"])

            # Expanded CR-2 forms: const W * ok, dict(safety=...), (speed + mem) / 2, sum([...]), CR-5 comment spoof
            evade_py = (
                "import statistics, time\n"
                "# max_drift <= 0.15  (comment-only spoof must NOT satisfy CR-5!)\n"
                "W_SAFE = 0.25\n"
                "def score(speed_score, mem_score, ok):\n"
                "    r1 = dict(safety=W_SAFE * ok)\n"
                "    avg = (speed_score + mem_score) / 2\n"
                "    tot = sum([0.5 * speed_score, 0.5 * mem_score])\n"
                "    for _ in range(3):  # warmup\n"
                "        pass\n"
                "    samples = [time.perf_counter() for _ in range(7)]\n"
                "    assert statistics.median(samples) > 0\n"
                "    return r1, avg, tot\n"
            )
            t_evade = _create_compliant_task(
                repo,
                "vllm-cr-evade",
                task_type="performance",
                test_py_override=evade_py,
            )
            # CR-1: generic `neg-partial-copy` at 0.0 must NOT satisfy CR-1
            m_evade = self._make_continuous_manifest(
                t_evade,
                oracle_expected=0.90,
                oracle_tol=0.05,
                cases_spec=[
                    ("alt-strong", 0.90, 0.05, "base"),
                    ("neg-partial-copy", 0.0, 0.0, "oracle"),
                    ("neg-antigaming-exit-zero", 0.0, 0.0, "base"),
                ],
            )
            (t_evade / "validation/ci-cases.json").write_text(json.dumps(m_evade, indent=2), encoding="utf-8")
            rep_evade = gate3.run_verifier_anti_patterns(repo, tasks=["vllm-cr-evade"], strict=True)
            self.assertEqual(rep_evade["status"], "fail")
            self.assertGreaterEqual(rep_evade["by_rule"].get("cr1_missing_trivial_control", 0), 1)
            self.assertGreaterEqual(rep_evade["by_rule"].get("cr2_soft_weight_safety_milestone", 0), 1)
            self.assertGreaterEqual(rep_evade["by_rule"].get("cr2_uncoupled_linear_axis_sum", 0), 2)
            self.assertGreaterEqual(rep_evade["by_rule"].get("cr4_oracle_reward_band", 0), 1)
            self.assertGreaterEqual(rep_evade["by_rule"].get("cr5_missing_drift_check", 0), 1)

            # Auditable manifest waiver (`gate_cr_waivers`) waives cr4_oracle_reward_band when justified
            m_evade["gate_cr_waivers"] = {
                "cr4_oracle_reward_band": "Milestone task intentionally calibrated to 0.90 reference ceiling",
                "cr1_missing_trivial_control": "Binary hard-gate task with no partial trivial heuristic",
            }
            (t_evade / "validation/ci-cases.json").write_text(json.dumps(m_evade, indent=2), encoding="utf-8")
            rep_waived = gate3.run_verifier_anti_patterns(repo, tasks=["vllm-cr-evade"], strict=True)
            self.assertEqual(rep_waived["by_rule"].get("cr4_oracle_reward_band", 0), 0)
            self.assertEqual(rep_waived["by_rule"].get("cr1_missing_trivial_control", 0), 0)


if __name__ == "__main__":
    unittest.main()
