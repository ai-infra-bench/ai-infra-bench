"""Unit tests for Issue #142: non-A100 runner-class overlays and float-reward contract."""

from __future__ import annotations

import argparse
from contextlib import redirect_stdout
import hashlib
import importlib.util
import io
import json
import math
import os
from pathlib import Path
import stat
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / ".github/scripts"))
import task_ci

FLOAT_REWARD_SPEC = importlib.util.spec_from_file_location(
    "float_reward", ROOT / "templates/harbor-task/float_reward.py"
)
float_reward = importlib.util.module_from_spec(FLOAT_REWARD_SPEC)
FLOAT_REWARD_SPEC.loader.exec_module(float_reward)


class RunnerClassOverlayTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.tasks_dir = self.root / "tasks"
        self.task = self.tasks_dir / "example-accel"
        (self.task / "validation").mkdir(parents=True)
        (self.task / "validation/ci-cases.json").write_text(json.dumps({
            "schema_version": "ai_infra_bench_validation_cases.v2",
            "cases": [],
        }))

    def write_task_toml(self, gpus: int, gpu_types: list[str] | None = None) -> None:
        lines = [
            "[metadata]",
            'domain = "inference"',
            "[environment]",
            'workdir = "/workspace/repo"',
            f"gpus = {gpus}",
        ]
        if gpu_types is not None:
            lines.append(f"gpu_types = {json.dumps(gpu_types)}")
        (self.task / "task.toml").write_text("\n".join(lines) + "\n")

    def test_defaults_remain_cpu_and_a100_only(self):
        with patch.dict(os.environ, {}, clear=False):
            os.environ.pop(task_ci.RUNNER_CLASSES_OVERLAY_ENV, None)
            classes = task_ci.load_runner_classes()
            self.assertEqual(sorted(classes), ["A100", "CPU"])
            self.assertEqual(task_ci.allowed_gpu_types(), ["A100"])

    def test_b200_overlay_routes_and_checks_amd64_nvidia(self):
        overlay = ROOT / "examples/runner-classes.b200.json"
        self.write_task_toml(1, ["B200"])
        with patch.dict(os.environ, {task_ci.RUNNER_CLASSES_OVERLAY_ENV: str(overlay)}):
            self.assertIn("B200", task_ci.allowed_gpu_types())
            entry = task_ci.matrix_entry(self.task, "pr")
            self.assertEqual(entry["gpus"], 1)
            self.assertEqual(entry["gpu_types"], ["B200"])
            self.assertEqual(entry["platform"], "linux/amd64")
            self.assertEqual(entry["device_backend"], "nvidia")
            self.assertIn("b200", entry["runs_on"])

            output = io.StringIO()
            with (
                patch.object(task_ci, "TASKS_DIR", self.tasks_dir),
                patch.object(task_ci.platform, "machine", return_value="x86_64"),
                patch.object(
                    task_ci.subprocess,
                    "run",
                    return_value=subprocess.CompletedProcess([], 0, stdout="NVIDIA B200\n"),
                ),
                redirect_stdout(output),
            ):
                task_ci.command_hardware_check(argparse.Namespace(task="example-accel"))
            result = json.loads(output.getvalue())
            self.assertEqual(result["gpus"], 1)
            self.assertEqual(result["visible_gpus"], ["NVIDIA B200"])

            # arm64 runner must be rejected for linux/amd64 B200 overlay.
            with (
                patch.object(task_ci, "TASKS_DIR", self.tasks_dir),
                patch.object(task_ci.platform, "machine", return_value="aarch64"),
                self.assertRaisesRegex(task_ci.ContractError, "expected one of"),
            ):
                task_ci.command_hardware_check(argparse.Namespace(task="example-accel"))

    def test_ascend_overlay_routes_and_checks_arm64_npu_smi(self):
        overlay = ROOT / "examples/runner-classes.ascend.json"
        self.write_task_toml(8, ["Ascend C"])
        npu_smi_output = "\n".join([
            "NPU ID   Chip ID   Chip Logic ID   Chip Name",
            "0        0         0               Ascend910_9362",
            "0        1         1               Ascend910_9362",
            "0        2         -               Mcu",
            "1        0         2               Ascend910_9362",
            "1        1         3               Ascend910_9362",
            "2        0         4               Ascend910_9362",
            "2        1         5               Ascend910_9362",
            "3        0         6               Ascend910_9362",
            "3        1         7               Ascend910_9362",
        ])
        with patch.dict(os.environ, {task_ci.RUNNER_CLASSES_OVERLAY_ENV: str(overlay)}):
            self.assertIn("Ascend C", task_ci.allowed_gpu_types())
            entry = task_ci.matrix_entry(self.task, "pr")
            self.assertEqual(entry["gpus"], 8)
            self.assertEqual(entry["gpu_types"], ["Ascend C"])
            self.assertEqual(entry["platform"], "linux/arm64")
            self.assertEqual(entry["device_backend"], "ascend")
            self.assertIn("ascend", entry["runs_on"])

            output = io.StringIO()
            with (
                patch.object(task_ci, "TASKS_DIR", self.tasks_dir),
                patch.object(task_ci.platform, "machine", return_value="aarch64"),
                patch.object(
                    task_ci.subprocess,
                    "run",
                    return_value=subprocess.CompletedProcess([], 0, stdout=npu_smi_output),
                ) as run_mock,
                redirect_stdout(output),
            ):
                task_ci.command_hardware_check(argparse.Namespace(task="example-accel"))
            run_mock.assert_called_once()
            self.assertEqual(run_mock.call_args.args[0], ["npu-smi", "info", "-m"])
            result = json.loads(output.getvalue())
            self.assertEqual(result["device_backend"], "ascend")
            self.assertEqual(len(result["visible_devices"]), 8)
            self.assertNotIn("Mcu", result["visible_devices"])

            # Insufficient NPU dies must fail closed.
            short_output = "\n".join(npu_smi_output.splitlines()[:4])
            with (
                patch.object(task_ci, "TASKS_DIR", self.tasks_dir),
                patch.object(task_ci.platform, "machine", return_value="aarch64"),
                patch.object(
                    task_ci.subprocess,
                    "run",
                    return_value=subprocess.CompletedProcess([], 0, stdout=short_output),
                ),
                self.assertRaisesRegex(task_ci.ContractError, "requires 8 Ascend NPU"),
            ):
                task_ci.command_hardware_check(argparse.Namespace(task="example-accel"))

            # x86_64 runner must be rejected for linux/arm64 Ascend overlay.
            with (
                patch.object(task_ci, "TASKS_DIR", self.tasks_dir),
                patch.object(task_ci.platform, "machine", return_value="x86_64"),
                self.assertRaisesRegex(task_ci.ContractError, "expected one of"),
            ):
                task_ci.command_hardware_check(argparse.Namespace(task="example-accel"))

    def test_runner_class_schema_rejects_malformed_overlays(self):
        invalid_entries = {
            "unknown_key": {"github_labels": ["self-hosted"], "platform": "linux/amd64", "gpu_types": ["X"], "allowed_gpu_counts": [1], "extra": True},
            "bad_platform": {"github_labels": ["self-hosted"], "platform": "darwin/arm64", "gpu_types": ["X"], "allowed_gpu_counts": [1]},
            "dup_labels": {"github_labels": ["self-hosted", "self-hosted"], "platform": "linux/amd64", "gpu_types": ["X"], "allowed_gpu_counts": [1]},
            "bool_count": {"github_labels": ["self-hosted"], "platform": "linux/amd64", "gpu_types": ["X"], "allowed_gpu_counts": [True]},
            "zero_count": {"github_labels": ["self-hosted"], "platform": "linux/amd64", "gpu_types": ["X"], "allowed_gpu_counts": [0]},
            "missing_gpu_types": {"github_labels": ["self-hosted"], "platform": "linux/amd64", "allowed_gpu_counts": [1]},
            "bad_backend": {"github_labels": ["self-hosted"], "platform": "linux/amd64", "gpu_types": ["X"], "allowed_gpu_counts": [1], "device_backend": "tpu"},
            "bad_proxy": {"github_labels": ["self-hosted"], "platform": "linux/amd64", "gpu_types": ["X"], "allowed_gpu_counts": [1], "data_proxy_url": "http://user:pass@127.0.0.1:7892"},
        }
        for label, entry in invalid_entries.items():
            with self.subTest(case=label):
                overlay = self.root / f"{label}.json"
                overlay.write_text(json.dumps({
                    "schema_version": "ai_infra_bench_runner_classes.v1",
                    "accelerators": {"Custom": entry},
                }))
                with patch.dict(os.environ, {task_ci.RUNNER_CLASSES_OVERLAY_ENV: str(overlay)}):
                    with self.assertRaises(task_ci.ContractError):
                        task_ci.load_runner_classes()

        cpu_bad = self.root / "cpu_bad.json"
        cpu_bad.write_text(json.dumps({
            "schema_version": "ai_infra_bench_runner_classes.v1",
            "accelerators": {"CPU": {"github_labels": ["ubuntu-24.04"], "platform": "linux/amd64", "gpu_types": ["A100"]}},
        }))
        with patch.dict(os.environ, {task_ci.RUNNER_CLASSES_OVERLAY_ENV: str(cpu_bad)}):
            with self.assertRaisesRegex(task_ci.ContractError, "CPU runner class"):
                task_ci.load_runner_classes()

    def test_runner_classes_cli_command_reports_overlay(self):
        overlay = ROOT / "examples/runner-classes.b200.json"
        output = io.StringIO()
        with patch.dict(os.environ, {task_ci.RUNNER_CLASSES_OVERLAY_ENV: str(overlay)}), redirect_stdout(output):
            task_ci.command_runner_classes(argparse.Namespace())
        payload = json.loads(output.getvalue())
        self.assertEqual(payload["schema_version"], "ai_infra_bench_runner_classes.v1")
        self.assertEqual(payload["overlay"], str(overlay))
        self.assertEqual(sorted(payload["accelerators"]), ["A100", "B200", "CPU"])

    def test_run_task_validation_fails_fast_for_ascend_backend(self):
        overlay = ROOT / "examples/runner-classes.ascend.json"
        task_root = self.root / "repo"
        scripts = task_root / ".github/scripts"
        scripts.mkdir(parents=True)
        for name in ("task_ci.py", "run_task_validation.sh"):
            (scripts / name).write_bytes((ROOT / ".github/scripts" / name).read_bytes())
        (task_root / ".github/runner-classes.json").write_bytes((ROOT / ".github/runner-classes.json").read_bytes())
        (task_root / ".github/projects.json").write_bytes((ROOT / ".github/projects.json").read_bytes())
        tools_dir = task_root / "tools"
        tools_dir.mkdir()
        for name in ("normalize_image_manifests.py", "normalize_task_configs.py", "sync_collect_hooks.py"):
            (tools_dir / name).write_bytes((ROOT / "tools" / name).read_bytes())

        # Create a minimal valid Ascend task skeleton.
        tdir = task_root / "tasks/ascend-demo"
        (tdir / "environment/lock").mkdir(parents=True)
        (tdir / "validation").mkdir()
        (tdir / "solution").mkdir()
        (tdir / "tests").mkdir()
        base = "a" * 40
        cutoff = "2026-01-01T00:00:00Z"
        lock = {"base_commit": base, "dependency_cutoff": cutoff, "output": {
            "path": "environment/lock/requirements.txt", "sha256": hashlib.sha256(b"").hexdigest(),
        }}
        inputs = {"Dockerfile": "FROM scratch\n", "lock/requirements.txt": "", "lock/manifest.json": json.dumps(lock) + "\n"}
        for rel, text in inputs.items():
            (tdir / "environment" / rel).write_text(text)
        (tdir / "environment/image-manifest.json").write_text(json.dumps({
            "image_id": "sha256:" + "a" * 64,
            "files": {rel: hashlib.sha256(text.encode()).hexdigest() for rel, text in inputs.items()},
        }, indent=2) + "\n")
        (tdir / "validation/ci-cases.json").write_text(json.dumps({
            "schema_version": "ai_infra_bench_validation_cases.v2",
            "reward_type": "float",
            "cases": [],
        }))
        (tdir / "instruction.md").write_text("Optimize Ascend throughput.\n")
        (tdir / "solution/solve.sh").write_text("exit 0\n")
        (tdir / "solution/oracle.patch").write_text("diff\n")
        (tdir / "tests/test.sh").write_text("exit 0\n")
        sys.path.insert(0, str(ROOT / "tools"))
        from sync_collect_hooks import updated_config
        config = updated_config(
            'schema_version = "1.4"\nartifacts = ["/workspace/repo"]\n'
            '[task]\nname = "ai-infra-bench/ascend-demo"\nversion = "1.0.0"\n'
            'description = "Optimize Ascend throughput."\nkeywords = ["vllm", "throughput"]\n'
            '[metadata]\ndomain = "inference"\ntask_type = "performance"\n'
            f'base_commit = "{base}"\ndependency_cutoff = "{cutoff}"\n'
            '[environment]\nworkdir = "/workspace/repo"\nos = "linux"\n'
            'cpus = 8\nmemory_mb = 16384\nstorage_mb = 51200\n'
            'gpus = 8\ngpu_types = ["Ascend C"]\n'
            'network_mode = "no-network"\nbuild_timeout_sec = 10800\n'
            '[agent]\nuser = "agent"\ntimeout_sec = 36000\n'
            '[verifier]\ntimeout_sec = 7200\n'
        )
        (tdir / "task.toml").write_text(config)

        fake_bin = self.root / "bin"
        fake_bin.mkdir()
        stub = fake_bin / "python3"
        stub.write_text(
            f"#!{sys.executable}\n"
            "import os, sys\n"
            "if sys.argv[1:3] == ['.github/scripts/task_ci.py', 'hardware-check']:\n"
            "    sys.exit(0)\n"
            "os.execv(sys.executable, [sys.executable, *sys.argv[1:]])\n"
        )
        stub.chmod(0o755)
        env = dict(os.environ)
        env.update({
            "PATH": f"{fake_bin}:{os.environ['PATH']}",
            "TASK_NAME": "ascend-demo",
            "TARGET_PLATFORM": "linux/arm64",
            "AI_INFRA_RUNNER_CLASSES_OVERLAY": str(overlay),
        })
        proc = subprocess.run(
            ["bash", str(scripts / "run_task_validation.sh")],
            cwd=task_root, env=env, capture_output=True, text=True, timeout=15,
        )
        self.assertEqual(proc.returncode, 2)
        self.assertIn("device_backend=nvidia only; got ascend", proc.stderr)


class FloatRewardContractTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.task = self.root / "float-task"
        (self.task / "validation/patches").mkdir(parents=True)
        (self.task / "task.toml").write_text(
            '[metadata]\ndomain = "inference"\n[environment]\nworkdir = "/workspace/repo"\ngpus = 0\n'
        )
        (self.task / "validation/patches/regression.patch").write_text("patch\n")
        self.patch_sha = hashlib.sha256(b"patch\n").hexdigest()

    def write_manifest(self, payload: dict) -> None:
        (self.task / "validation/ci-cases.json").write_text(json.dumps(payload))

    def test_manifest_float_opt_in_and_strict_binary_default(self):
        # Default (binary) rejects float and reward_tolerance.
        self.write_manifest({
            "schema_version": "ai_infra_bench_validation_cases.v2",
            "cases": [{
                "name": "regression",
                "patch": "patches/regression.patch",
                "patch_sha256": self.patch_sha,
                "expected_reward": 0,
                "reward_tolerance": 0.01,
            }],
        })
        with self.assertRaisesRegex(task_ci.ContractError, "reward_tolerance"):
            task_ci.validation_manifest(self.task)

        # Invalid reward_type rejected.
        self.write_manifest({
            "schema_version": "ai_infra_bench_validation_cases.v2",
            "reward_type": "percentile",
            "cases": [],
        })
        with self.assertRaisesRegex(task_ci.ContractError, "reward_type"):
            task_ci.validation_manifest(self.task)

        # Valid float opt-in manifest accepted and exposed via command_cases.
        self.write_manifest({
            "schema_version": "ai_infra_bench_validation_cases.v2",
            "reward_type": "float",
            "cases": [{
                "name": "regression",
                "patch": "patches/regression.patch",
                "patch_sha256": self.patch_sha,
                "expected_reward": 0.9850718020569478,
                "reward_tolerance": 0.02,
            }],
        })
        task_ci.validation_manifest(self.task)
        output = io.StringIO()
        with patch.object(task_ci, "TASKS_DIR", self.root), redirect_stdout(output):
            task_ci.command_cases(argparse.Namespace(task="float-task"))
        cases = json.loads(output.getvalue())
        self.assertEqual(cases, [
            {"name": "base", "expected_reward": 0.0, "reward_type": "float"},
            {"name": "oracle", "expected_reward": 1.0, "reward_type": "float"},
            {
                "name": "regression",
                "expected_reward": 0.9850718020569478,
                "reward_type": "float",
                "reward_tolerance": 0.02,
            },
        ])

        # Reject non-finite, boolean, string, negative, >1.0, and overflowing values in float manifests.
        for bad in (True, False, "1.0", -0.01, 1.01, 3.0, 10**400, float("nan"), float("inf"), float("-inf")):
            with self.subTest(bad=bad):
                self.write_manifest({
                    "schema_version": "ai_infra_bench_validation_cases.v2",
                    "reward_type": "float",
                    "cases": [{
                        "name": "regression",
                        "patch": "patches/regression.patch",
                        "patch_sha256": self.patch_sha,
                        "expected_reward": bad,
                    }],
                })
                with self.assertRaises(task_ci.ContractError):
                    task_ci.validation_manifest(self.task)

    def test_result_reward_rejects_nan_inf_and_bool(self):
        for bad_key in ("NaN", "nan", "Infinity", "inf", "-Infinity", "-inf"):
            with self.subTest(bad_key=bad_key):
                path = self.root / "result.json"
                path.write_text(json.dumps({"stats": {
                    "n_completed_trials": 1, "n_errored_trials": 0,
                    "evals": {"eval": {"reward_stats": {"reward": {bad_key: ["t1"]}}}},
                }}))
                with self.assertRaisesRegex(task_ci.ContractError, "finite"):
                    task_ci.result_reward(path)

        for bad_metric in (True, False, float("nan"), float("inf")):
            with self.subTest(bad_metric=bad_metric):
                path = self.root / "result.json"
                path.write_text(json.dumps({"stats": {
                    "n_completed_trials": 1, "n_errored_trials": 0,
                    "evals": {"eval": {"metrics": [{"reward": bad_metric}]}},
                }}))
                with self.assertRaises(task_ci.ContractError):
                    task_ci.result_reward(path)

    def test_check_result_float_matching_and_binary_guards(self):
        result_path = self.root / "result.json"
        result_path.write_text(json.dumps({"stats": {
            "n_completed_trials": 1, "n_errored_trials": 0,
            "evals": {"eval": {"reward_stats": {"reward": {"0.9850718020569478": ["t1"]}}}},
        }}))

        # Exact float match passes.
        out = io.StringIO()
        with redirect_stdout(out):
            task_ci.command_check_result(argparse.Namespace(
                result=str(result_path),
                expected_reward="0.9850718020569478",
                reward_type="float",
                reward_tolerance=None,
            ))
        self.assertEqual(json.loads(out.getvalue())["reward_type"], "float")

        # Tolerance match passes when within tolerance, fails outside.
        with redirect_stdout(io.StringIO()):
            task_ci.command_check_result(argparse.Namespace(
                result=str(result_path),
                expected_reward="0.97",
                reward_type="float",
                reward_tolerance=0.02,
            ))
        with self.assertRaises(task_ci.ContractError):
            task_ci.command_check_result(argparse.Namespace(
                result=str(result_path),
                expected_reward="0.97",
                reward_type="float",
                reward_tolerance=0.01,
            ))

        # Rewards > 1.0 in result fail closed even with tolerance.
        gt1_path = self.root / "gt1.json"
        gt1_path.write_text(json.dumps({"stats": {
            "n_completed_trials": 1, "n_errored_trials": 0,
            "evals": {"eval": {"reward_stats": {"reward": {"1.015": ["t1"]}}}},
        }}))
        with self.assertRaises(task_ci.ContractError):
            task_ci.command_check_result(argparse.Namespace(
                result=str(gt1_path),
                expected_reward="1.0",
                reward_type="float",
                reward_tolerance=0.1,
            ))

        # Binary mode rejects non-integer reward and rejects --reward-tolerance.
        with self.assertRaises(task_ci.ContractError):
            task_ci.command_check_result(argparse.Namespace(
                result=str(result_path),
                expected_reward=1,
                reward_type="binary",
                reward_tolerance=None,
            ))
        with self.assertRaisesRegex(task_ci.ContractError, "reward-tolerance"):
            task_ci.command_check_result(argparse.Namespace(
                result=str(result_path),
                expected_reward=1,
                reward_type="binary",
                reward_tolerance=0.0,
            ))

        # Negative float reward in result fails closed even with tolerance.
        neg_path = self.root / "neg.json"
        neg_path.write_text(json.dumps({"stats": {
            "n_completed_trials": 1, "n_errored_trials": 0,
            "evals": {"eval": {"reward_stats": {"reward": {"-0.01": ["t1"]}}}},
        }}))
        with self.assertRaises(task_ci.ContractError):
            task_ci.command_check_result(argparse.Namespace(
                result=str(neg_path),
                expected_reward="0.0",
                reward_type="float",
                reward_tolerance=0.1,
            ))

        # Non-finite tolerance / expected rejected.
        with self.assertRaisesRegex(task_ci.ContractError, "finite"):
            task_ci.command_check_result(argparse.Namespace(
                result=str(result_path),
                expected_reward="1.0",
                reward_type="float",
                reward_tolerance=math.nan,
            ))

    def test_write_float_reward_atomic_0644_dual_publish_and_symlink_safety(self):
        verifier_dir = self.root / "verifier"
        verifier_dir.mkdir()
        sentinel = self.root / "sentinel"
        sentinel.write_text("unchanged")
        reward_txt = verifier_dir / "reward.txt"
        reward_json = verifier_dir / "reward.json"
        reward_txt.symlink_to(sentinel)
        reward_json.symlink_to(sentinel)

        score = 0.9850718020569478
        published = float_reward.write_float_reward_atomic(reward_txt, score)
        self.assertEqual(published, score)
        self.assertFalse(reward_txt.is_symlink())
        self.assertFalse(reward_json.is_symlink())
        self.assertEqual(sentinel.read_text(), "unchanged")
        self.assertEqual(float(reward_txt.read_text().strip()), score)
        self.assertEqual(json.loads(reward_json.read_text()), {"reward": score})
        self.assertEqual(stat.S_IMODE(reward_txt.stat().st_mode), 0o644)
        self.assertEqual(stat.S_IMODE(reward_json.stat().st_mode), 0o644)

        # -0.0 normalizes cleanly to 0.0.
        self.assertEqual(float_reward.write_float_reward_atomic(reward_txt, -0.0), 0.0)
        self.assertEqual(reward_txt.read_text(), "0.0\n")
        self.assertEqual(reward_json.read_text(), '{"reward": 0.0}\n')

        # Reject invalid values (including >1.0 and overflowing ints) without mutating published files.
        for bad in (True, False, "1.0", -0.5, 1.01, 3.0, 10**400, float("nan"), float("inf"), float("-inf")):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                float_reward.write_float_reward_atomic(reward_txt, bad)
        self.assertEqual(reward_txt.read_text(), "0.0\n")
        self.assertEqual(json.loads(reward_json.read_text()), {"reward": 0.0})

    def test_oracle_expected_reward_and_tolerance_contract(self):
        # Mode A roofline float manifest with mid-band oracle expectation and tolerance.
        self.write_manifest({
            "schema_version": "ai_infra_bench_validation_cases.v2",
            "reward_type": "float",
            "oracle_expected_reward": 0.6,
            "oracle_reward_tolerance": 0.08,
            "cases": [{
                "name": "regression",
                "patch": "patches/regression.patch",
                "patch_sha256": self.patch_sha,
                "expected_reward": 0.0,
            }],
        })
        task_ci.validation_manifest(self.task)
        output = io.StringIO()
        with patch.object(task_ci, "TASKS_DIR", self.root), redirect_stdout(output):
            task_ci.command_cases(argparse.Namespace(task="float-task"))
        cases = json.loads(output.getvalue())
        self.assertEqual(cases, [
            {"name": "base", "expected_reward": 0.0, "reward_type": "float"},
            {
                "name": "oracle",
                "expected_reward": 0.6,
                "reward_type": "float",
                "reward_tolerance": 0.08,
            },
            {"name": "regression", "expected_reward": 0.0, "reward_type": "float"},
        ])

        # Binary mode rejects oracle_expected_reward and oracle_reward_tolerance.
        for key, val in (("oracle_expected_reward", 0.6), ("oracle_reward_tolerance", 0.05)):
            with self.subTest(binary_key=key):
                self.write_manifest({
                    "schema_version": "ai_infra_bench_validation_cases.v2",
                    key: val,
                    "cases": [{
                        "name": "regression",
                        "patch": "patches/regression.patch",
                        "patch_sha256": self.patch_sha,
                        "expected_reward": 0,
                    }],
                })
                with self.assertRaisesRegex(task_ci.ContractError, key):
                    task_ci.validation_manifest(self.task)

        # verifier_only rejects oracle_expected_reward and oracle_reward_tolerance.
        for key, val in (("oracle_expected_reward", 0.6), ("oracle_reward_tolerance", 0.05)):
            with self.subTest(verifier_only_key=key):
                self.write_manifest({
                    "schema_version": "ai_infra_bench_validation_cases.v2",
                    "validation_mode": "verifier_only",
                    "reward_type": "float",
                    key: val,
                    "cases": [{
                        "name": "regression",
                        "patch": "patches/regression.patch",
                        "patch_sha256": self.patch_sha,
                        "expected_reward": 0.0,
                    }],
                })
                with self.assertRaisesRegex(task_ci.ContractError, "verifier_only"):
                    task_ci.validation_manifest(self.task)

        # Reject invalid oracle_expected_reward (<=0, >1, non-finite, bool, str).
        for bad in (0.0, -0.1, 1.01, float("nan"), float("inf"), float("-inf"), True, False, "0.6"):
            with self.subTest(bad_oracle_expected=bad):
                self.write_manifest({
                    "schema_version": "ai_infra_bench_validation_cases.v2",
                    "reward_type": "float",
                    "oracle_expected_reward": bad,
                    "cases": [{
                        "name": "regression",
                        "patch": "patches/regression.patch",
                        "patch_sha256": self.patch_sha,
                        "expected_reward": 0.0,
                    }],
                })
                with self.assertRaises(task_ci.ContractError):
                    task_ci.validation_manifest(self.task)

        # Reject invalid oracle_reward_tolerance (<0, >= oracle_expected_reward, non-finite, bool, str).
        for bad in (-0.01, 0.6, 5.0, 10**400, float("nan"), float("inf"), float("-inf"), True, False, "0.05"):
            with self.subTest(bad_oracle_tol=bad):
                self.write_manifest({
                    "schema_version": "ai_infra_bench_validation_cases.v2",
                    "reward_type": "float",
                    "oracle_expected_reward": 0.6,
                    "oracle_reward_tolerance": bad,
                    "cases": [{
                        "name": "regression",
                        "patch": "patches/regression.patch",
                        "patch_sha256": self.patch_sha,
                        "expected_reward": 0.0,
                    }],
                })
                with self.assertRaises(task_ci.ContractError):
                    task_ci.validation_manifest(self.task)

        # Default oracle_expected_reward=1.0 also rejects tolerance >= 1.0 so base=0.0 cannot pass oracle.
        for bad_default_tol in (1.0, 5.0):
            with self.subTest(bad_default_tol=bad_default_tol):
                self.write_manifest({
                    "schema_version": "ai_infra_bench_validation_cases.v2",
                    "reward_type": "float",
                    "oracle_reward_tolerance": bad_default_tol,
                    "cases": [{
                        "name": "regression",
                        "patch": "patches/regression.patch",
                        "patch_sha256": self.patch_sha,
                        "expected_reward": 0.0,
                    }],
                })
                with self.assertRaisesRegex(task_ci.ContractError, "strictly less than"):
                    task_ci.validation_manifest(self.task)

    def test_write_float_reward_atomic_with_rubric_and_harbor_compat(self):
        verifier_dir = self.root / "verifier-rubric"
        verifier_dir.mkdir()
        sentinel = self.root / "rubric-sentinel"
        sentinel.write_text("untouched")
        reward_txt = verifier_dir / "reward.txt"
        reward_json = verifier_dir / "reward.json"
        rubric_json = verifier_dir / "rubric.json"
        reward_txt.symlink_to(sentinel)
        reward_json.symlink_to(sentinel)
        rubric_json.symlink_to(sentinel)

        milestones = {"core_contract": 0.4, "concurrency": 0.25, "edge_cases": -0.0}
        score = float_reward.write_float_reward_atomic(reward_txt, 0.65, rubric=milestones)
        self.assertEqual(score, 0.65)
        self.assertEqual(sentinel.read_text(), "untouched")
        for path in (reward_txt, reward_json, rubric_json):
            self.assertFalse(path.is_symlink())
            self.assertEqual(stat.S_IMODE(path.stat().st_mode), 0o644)

        self.assertEqual(reward_txt.read_text(), "0.65\n")
        reward_data = json.loads(reward_json.read_text())
        self.assertEqual(reward_data, {
            "reward": 0.65,
            "rubric.core_contract": 0.4,
            "rubric.concurrency": 0.25,
            "rubric.edge_cases": 0.0,
        })
        # Harbor 0.22/0.28 reward.json requires flat finite numeric values.
        for key, val in reward_data.items():
            self.assertIsInstance(key, str)
            self.assertIn(type(val), (int, float))
            self.assertTrue(math.isfinite(val))

        self.assertEqual(json.loads(rubric_json.read_text()), {
            "reward": 0.65,
            "rubric": {"core_contract": 0.4, "concurrency": 0.25, "edge_cases": 0.0},
        })

        # Verify task_ci.result_reward() parses Harbor stats containing multi-key reward_stats.
        harbor_result = self.root / "harbor-rubric-result.json"
        harbor_result.write_text(json.dumps({"stats": {
            "n_completed_trials": 1,
            "n_errored_trials": 0,
            "evals": {"eval": {
                "metrics": [reward_data],
                "reward_stats": {
                    "reward": {"0.65": ["t1"]},
                    "rubric.core_contract": {"0.4": ["t1"]},
                    "rubric.concurrency": {"0.25": ["t1"]},
                    "rubric.edge_cases": {"0.0": ["t1"]},
                },
            }},
        }}))
        self.assertEqual(task_ci.result_reward(harbor_result), (1, 0, [0.65]))

        # Nested rubric dicts flatten cleanly and preserve structure in rubric.json.
        float_reward.write_float_reward_atomic(
            reward_txt, 0.8, rubric={"milestones": {"core": 0.5, "recovery": 0.3}}
        )
        self.assertEqual(json.loads(reward_json.read_text()), {
            "reward": 0.8,
            "rubric.milestones.core": 0.5,
            "rubric.milestones.recovery": 0.3,
        })
        self.assertEqual(json.loads(rubric_json.read_text()), {
            "reward": 0.8,
            "rubric": {"milestones": {"core": 0.5, "recovery": 0.3}},
        })

        # Invalid rubrics fail closed without mutating previously published files.
        bad_rubrics = [
            {},
            {"milestones": {}},
            {"core": True},
            {"core": "0.5"},
            {"core": -0.1},
            {"core": 7.5},
            {"core": 10**400},
            {"core": float("nan")},
            {"core": float("inf")},
            {"reward": 0.5},
            {"bad key": 0.5},
            {"a.b": 0.5},
            {"a..b": 0.5},
            ["not", "a", "dict"],
        ]
        for bad in bad_rubrics:
            with self.subTest(bad_rubric=bad), self.assertRaises(ValueError):
                float_reward.write_float_reward_atomic(reward_txt, 0.5, rubric=bad)  # type: ignore[arg-type]
        self.assertEqual(reward_txt.read_text(), "0.8\n")
        self.assertEqual(json.loads(reward_json.read_text())["reward"], 0.8)
        self.assertTrue(rubric_json.is_file())

        # Writing a rubric-less reward clears stale rubric.json before publishing reward.json.
        float_reward.write_float_reward_atomic(reward_txt, 0.0)
        self.assertFalse(rubric_json.exists())
        self.assertEqual(reward_txt.read_text(), "0.0\n")
        self.assertEqual(json.loads(reward_json.read_text()), {"reward": 0.0})

    def test_reviewed_replay_rejects_float_reward(self):
        (self.task / "validation/patches/regression.patch").unlink()
        self.write_manifest({
            "schema_version": "ai_infra_bench_validation_cases.v2",
            "reward_type": "float",
            "cases": [],
        })
        with (
            patch.object(task_ci, "TASKS_DIR", self.root),
            patch.object(task_ci, "validate_task"),
            patch.object(task_ci, "reviewed_replay_config", return_value={"cases": {"base": {}}}),
            self.assertRaisesRegex(task_ci.ContractError, "binary rewards only"),
        ):
            task_ci.command_run_reviewed_case(argparse.Namespace(
                task="float-task",
                image="sha256:" + "0" * 64,
                case="base",
                output=str(self.root / "out"),
                override_cpus=None,
            ))


if __name__ == "__main__":
    unittest.main()
