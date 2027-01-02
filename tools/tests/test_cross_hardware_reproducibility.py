"""Unit tests for [hardware_contract], Gate CR-7, and audit_cross_hardware CLI."""

from __future__ import annotations

import json
from pathlib import Path
import sys
import tempfile
import tomllib
import unittest
from unittest.mock import patch

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / ".github" / "scripts"))
sys.path.insert(0, str(REPO_ROOT / "tools"))

import audit_cross_hardware  # noqa: E402
import check_verifier_anti_patterns as gate3  # noqa: E402
import normalize_task_configs  # noqa: E402
import task_ci  # noqa: E402


def _write_task(
    repo: Path,
    slug: str,
    *,
    gpus: int = 0,
    task_type: str = "performance",
    reward_type: str = "float",
    hardware_contract: str = "",
    tests_files: dict[str, str] | None = None,
) -> Path:
    tdir = repo / "tasks" / slug
    (tdir / "tests").mkdir(parents=True, exist_ok=True)
    (tdir / "validation").mkdir(parents=True, exist_ok=True)
    gpu_lines = f'gpus = {gpus}\ngpu_types = ["A100"]\n' if gpus > 0 else "gpus = 0\n"
    hc_block = f"\n{hardware_contract.strip()}\n" if hardware_contract.strip() else ""
    (tdir / "task.toml").write_text(
        "[metadata]\n"
        'domain = "inference"\n'
        f'task_type = "{task_type}"\n'
        "[environment]\n"
        'workdir = "/workspace/repo"\n'
        f"{gpu_lines}"
        f"{hc_block}",
        encoding="utf-8",
    )
    manifest: dict[str, object] = {
        "schema_version": "ai_infra_bench_validation_cases.v2",
        "reward_type": reward_type,
        "cases": [],
    }
    if reward_type in ("float", "rubric"):
        manifest["oracle_expected_reward"] = 0.6
        manifest["oracle_reward_tolerance"] = 0.05
    (tdir / "validation" / "ci-cases.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )
    for rel_name, content in (tests_files or {}).items():
        dest = tdir / "tests" / rel_name
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text(content, encoding="utf-8")
    return tdir


class HardwareContractSchemaTests(unittest.TestCase):
    def test_valid_optional_hardware_contract_and_normalization(self):
        cfg = {
            "hardware_contract": {
                "hardware_bound": True,
                "min_cpus": 4,
                "arch": ["x86_64"],
                "required_isa": ["avx2", "fma"],
                "pin_single_core": True,
                "reason": "Benchmarks AVX2+FMA fused LUT kernels with single-core pinning.",
            }
        }
        parsed = task_ci.validate_hardware_contract(cfg, "demo-task")
        self.assertEqual(parsed, cfg["hardware_contract"])

        # Absent table returns None (100% backwards-compatible).
        self.assertIsNone(task_ci.validate_hardware_contract({}, "demo-task"))

        # Portable explicit contract without reason is valid.
        portable = {"hardware_contract": {"hardware_bound": False, "min_cpus": 2}}
        self.assertEqual(
            task_ci.validate_hardware_contract(portable, "demo-task"),
            portable["hardware_contract"],
        )

        # normalize_task_configs orders hardware_contract fields deterministically.
        sample_toml = (
            'schema_version = "1.4"\n'
            "[hardware_contract]\n"
            'reason = "Needs AVX2."\n'
            'required_isa = ["avx2"]\n'
            "min_cpus = 2\n"
            "hardware_bound = true\n"
        )
        normalized = normalize_task_configs.normalize_config(sample_toml)
        lines = [ln for ln in normalized.splitlines() if "=" in ln and ln != 'schema_version = "1.4"']
        self.assertEqual(
            [ln.split("=", 1)[0].strip() for ln in lines],
            ["hardware_bound", "min_cpus", "required_isa", "reason"],
        )
        self.assertEqual(tomllib.loads(normalized), tomllib.loads(sample_toml))

    def test_invalid_hardware_contract_fields_fail_closed(self):
        bad_cases: list[tuple[str, dict[str, object]]] = [
            ("non_table", {"hardware_contract": "avx2"}),
            ("unknown_key", {"hardware_contract": {"foo": 1}}),
            ("bool_bound_str", {"hardware_contract": {"hardware_bound": "true"}}),
            ("pin_int", {"hardware_contract": {"pin_single_core": 1}}),
            ("min_cpus_zero", {"hardware_contract": {"min_cpus": 0}}),
            ("min_cpus_bool", {"hardware_contract": {"min_cpus": True}}),
            ("arch_bad", {"hardware_contract": {"arch": ["riscv64"]}}),
            ("arch_empty", {"hardware_contract": {"arch": []}}),
            ("arch_dup", {"hardware_contract": {"arch": ["x86_64", "x86_64"]}}),
            ("isa_dup", {"hardware_contract": {"required_isa": ["avx2", "avx2"], "reason": "SIMD"}}),
            ("isa_bad_token", {"hardware_contract": {"required_isa": ["-mavx2 bad"], "reason": "SIMD"}}),
            ("bound_missing_reason", {"hardware_contract": {"hardware_bound": True}}),
            ("isa_missing_reason", {"hardware_contract": {"required_isa": ["avx2"]}}),
            ("placeholder_reason", {"hardware_contract": {"hardware_bound": True, "reason": "TODO"}}),
        ]
        for label, cfg in bad_cases:
            with self.subTest(label=label):
                with self.assertRaises(task_ci.ContractError):
                    task_ci.validate_hardware_contract(cfg, "demo-task")

    def test_task_contract_validates_optional_hardware_contract(self):
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp)
            tdir = _write_task(
                repo,
                "demo-hc",
                hardware_contract=(
                    "[hardware_contract]\n"
                    "hardware_bound = true\n"
                    "min_cpus = 4\n"
                    'arch = ["x86_64", "aarch64"]\n'
                    'reason = "Requires 4 dedicated CPU cores."\n'
                ),
            )
            cfg, _ = task_ci.task_contract(tdir)
            self.assertEqual(cfg["hardware_contract"]["min_cpus"], 4)

            tdir_bad = _write_task(
                repo,
                "demo-hc-bad",
                hardware_contract="[hardware_contract]\nhardware_bound = true\n",
            )
            with self.assertRaises(task_ci.ContractError):
                task_ci.task_contract(tdir_bad)


class GateCr7Tests(unittest.TestCase):
    def test_oversubscription_warning_strict_cr7_and_exemptions(self):
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp)
            _write_task(
                repo,
                "demo-oversub",
                tests_files={
                    "grade.py": (
                        "from concurrent.futures import ThreadPoolExecutor\n"
                        "ENV = {'OMP_NUM_THREADS': '8', 'MKL_NUM_THREADS': '8'}\n"
                        "BG_REPORTERS = 7\n"
                        "pool = ThreadPoolExecutor(max_workers=6)\n"
                    ),
                    "run.sh": "export OPENBLAS_NUM_THREADS=6\n",
                },
            )
            # Default run emits WARNING (status=pass); even --strict keeps CR-7 as warning.
            rep_default = gate3.run_verifier_anti_patterns(repo, tasks=["demo-oversub"])
            cr7 = [f for f in rep_default["findings"] if f["rule"] == "cr7_hardcoded_oversubscription"]
            self.assertEqual(len(cr7), 5)
            self.assertTrue(all(f["severity"] == "warning" for f in cr7))
            self.assertEqual(rep_default["status"], "pass")

            rep_strict_only = gate3.run_verifier_anti_patterns(
                repo, tasks=["demo-oversub"], strict=True
            )
            cr7_strict_only = [
                f for f in rep_strict_only["findings"] if f["rule"] == "cr7_hardcoded_oversubscription"
            ]
            self.assertEqual(len(cr7_strict_only), 5)
            self.assertTrue(all(f["severity"] == "warning" for f in cr7_strict_only))

            # --strict-cr7 escalates CR-7 findings to hard errors.
            rep_strict = gate3.run_verifier_anti_patterns(
                repo, tasks=["demo-oversub"], strict_cr7=True
            )
            self.assertEqual(rep_strict["status"], "fail")
            self.assertEqual(rep_strict["error_count"], 5)

            # Unrelated os.sched_getaffinity pinning does NOT suppress oversubscription.
            _write_task(
                repo,
                "demo-pin-only",
                tests_files={
                    "grade.py": (
                        "import os\n"
                        "allowed = sorted(os.sched_getaffinity(0))\n"
                        "BG_REPORTERS = 7\n"
                    ),
                },
            )
            rep_pin = gate3.run_verifier_anti_patterns(repo, tasks=["demo-pin-only"])
            self.assertEqual(rep_pin["by_rule"].get("cr7_hardcoded_oversubscription"), 1)

            # Actual quota clamping suppresses oversubscription.
            _write_task(
                repo,
                "demo-clamped",
                tests_files={
                    "grade.py": (
                        "import os\n"
                        "n = min(8, len(os.sched_getaffinity(0)))\n"
                        "BG_REPORTERS = 7\n"
                    ),
                },
            )
            rep_clamp = gate3.run_verifier_anti_patterns(repo, tasks=["demo-clamped"])
            self.assertNotIn("cr7_hardcoded_oversubscription", rep_clamp["by_rule"])

            # Explicit [hardware_contract].min_cpus >= 8 suppresses oversubscription.
            _write_task(
                repo,
                "demo-contract-cpus",
                hardware_contract=(
                    "[hardware_contract]\n"
                    "min_cpus = 8\n"
                    'reason = "Needs 8 CPUs for saturated IO contention."\n'
                ),
                tests_files={"grade.py": "ENV = {'OMP_NUM_THREADS': '8'}\nBG_REPORTERS = 7\n"},
            )
            rep_hc = gate3.run_verifier_anti_patterns(repo, tasks=["demo-contract-cpus"])
            self.assertNotIn("cr7_hardcoded_oversubscription", rep_hc["by_rule"])

            # Inline allowlist with concrete reason suppresses; bare comment does not.
            _write_task(
                repo,
                "demo-allow",
                tests_files={
                    "grade.py": (
                        "# verifier-allow: cr7-hardcoded-oversubscription (intentional stress)\n"
                        "BG_REPORTERS = 7\n"
                        "# verifier-allow: cr7-hardcoded-oversubscription\n"
                        "NUM_WORKERS = 6\n"
                    ),
                },
            )
            rep_allow = gate3.run_verifier_anti_patterns(repo, tasks=["demo-allow"])
            self.assertEqual(rep_allow["by_rule"].get("cr7_hardcoded_oversubscription"), 1)

    def test_unnormalized_perf_cliff_rule(self):
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp)
            _write_task(
                repo,
                "demo-cliff",
                task_type="performance",
                reward_type="float",
                tests_files={
                    "grade.py": (
                        "MIN_P95_SPEEDUP = 2.0\n"
                        "MIN_P99_SPEEDUP = 2.0\n"
                        "MIN_SUSTAINED_RPS = 20.0\n"
                        "MAX_P99_TO_P90_RATIO = 2.5\n"
                    ),
                },
            )
            rep = gate3.run_verifier_anti_patterns(repo, tasks=["demo-cliff"], strict_cr7=True)
            self.assertEqual(rep["status"], "fail")
            self.assertEqual(rep["by_rule"].get("cr7_unnormalized_perf_cliff"), 4)

            # Binary tasks are exempt from the continuous-perf cliff rule.
            _write_task(
                repo,
                "demo-cliff-binary",
                task_type="performance",
                reward_type="binary",
                tests_files={"grade.py": "MIN_P95_SPEEDUP = 2.0\n"},
            )
            rep_bin = gate3.run_verifier_anti_patterns(repo, tasks=["demo-cliff-binary"])
            self.assertNotIn("cr7_unnormalized_perf_cliff", rep_bin["by_rule"])

    def test_undeclared_isa_flag_rule(self):
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp)
            _write_task(
                repo,
                "demo-isa",
                tests_files={
                    "grade.py": (
                        '"""Docstring mentions -mavx2 and -march=native safely."""\n'
                        'FORBIDDEN_BUILD_FLAG_PATTERNS = (r"(?:^|\\s)-march=native(?:\\s|$)",)\n'
                        'FLAGS = ["-O3", "-mavx2", "-mfma"]\n'
                        'CARGO_FLAGS = "RUSTFLAGS=-C target-cpu=native"\n'
                    ),
                    "build.sh": "g++ -O3 -mavx512f kernel.cpp\n",
                    "helper.cpp": "// -mavx2 comment ignored\n",
                },
            )
            rep = gate3.run_verifier_anti_patterns(repo, tasks=["demo-isa"], strict_cr7=True)
            self.assertEqual(rep["status"], "fail")
            isa_hits = [f for f in rep["findings"] if f["rule"] == "cr7_undeclared_isa_flag"]
            self.assertEqual(len(isa_hits), 3)

            # Declaring [hardware_contract].required_isa clears the finding.
            _write_task(
                repo,
                "demo-isa-declared",
                hardware_contract=(
                    "[hardware_contract]\n"
                    'required_isa = ["avx2", "fma"]\n'
                    'reason = "Benchmarks AVX2+FMA kernels."\n'
                ),
                tests_files={"grade.py": 'FLAGS = ["-O3", "-mavx2", "-mfma"]\n'},
            )
            rep_ok = gate3.run_verifier_anti_patterns(repo, tasks=["demo-isa-declared"], strict_cr7=True)
            self.assertEqual(rep_ok["status"], "pass")
            self.assertNotIn("cr7_undeclared_isa_flag", rep_ok["by_rule"])


class AuditCrossHardwareTests(unittest.TestCase):
    def test_classifies_all_four_tiers_and_exit_codes(self):
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp)
            _write_task(
                repo,
                "t1-det",
                task_type="bugfix",
                reward_type="binary",
                tests_files={"grade.py": "def test_ok():\n    assert 1 + 1 == 2\n"},
            )
            _write_task(
                repo,
                "t2-anchored",
                task_type="performance",
                reward_type="float",
                tests_files={"grade.py": "import time\nt = time.perf_counter()\n"},
            )
            _write_task(
                repo,
                "t3-gpu",
                gpus=1,
                task_type="performance",
                reward_type="binary",
                tests_files={"grade.py": "import torch\nx = torch.cuda.is_available()\n"},
            )
            _write_task(
                repo,
                "t3-contract",
                task_type="performance",
                reward_type="float",
                hardware_contract=(
                    "[hardware_contract]\n"
                    "hardware_bound = true\n"
                    'required_isa = ["avx2"]\n'
                    'reason = "AVX2 SIMD benchmark."\n'
                ),
                tests_files={"grade.py": 'FLAGS = ["-mavx2"]\n'},
            )
            _write_task(
                repo,
                "t4-remediate",
                task_type="performance",
                reward_type="float",
                tests_files={"grade.py": "MIN_P95_SPEEDUP = 2.0\n"},
            )

            report = audit_cross_hardware.audit_tasks(repo)
            self.assertEqual(report["schema_version"], "ai_infra_bench.cross_hardware_audit.v1")
            tiers = {rec["task"]: rec["tier"] for rec in report["tasks"]}
            self.assertEqual(
                tiers,
                {
                    "t1-det": 1,
                    "t2-anchored": 2,
                    "t3-gpu": 3,
                    "t3-contract": 3,
                    "t4-remediate": 4,
                },
            )
            self.assertEqual(report["summary"]["tier_counts"], {"1": 1, "2": 1, "3": 2, "4": 1})
            md = audit_cross_hardware.render_markdown(report)
            self.assertIn("| `t4-remediate` |", md)
            self.assertIn("cr7_unnormalized_perf_cliff", md)

            with patch("builtins.print"):
                self.assertEqual(audit_cross_hardware.main(["--repo-root", str(repo)]), 0)
                self.assertEqual(
                    audit_cross_hardware.main(["--repo-root", str(repo), "--fail-on-tier4"]), 1
                )
                self.assertEqual(
                    audit_cross_hardware.main(["--repo-root", str(repo), "--fail-on-cr7"]), 1
                )


if __name__ == "__main__":
    unittest.main()
