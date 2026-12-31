"""Unit tests for tools/eval_receipt.py including JS leaderboard-statistics cross-checks."""

from __future__ import annotations

from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "tools"))
import eval_receipt as er


class EvalReceiptStatisticsTests(unittest.TestCase):
    def test_repetition_statistics_and_wilson_ci_match_website_js_exactly(self):
        # Cross-check repetition_statistics directly against website/scripts/leaderboard-statistics.mjs
        matrix = [
            [{"reward": 1}, {"reward": 0}, {"reward": 1}, {"reward": 0}],
            [{"reward": 1}, {"reward": 1}, {"reward": 0}, {"reward": 0}],
            [{"reward": 1}, {"reward": 0}, {"reward": 0}, {"reward": 1}],
        ]
        py_stats = er.repetition_statistics(matrix, 4)
        assert py_stats is not None

        js_code = (
            "import { repetitionStatistics } from './website/scripts/leaderboard-statistics.mjs';\n"
            f"const matrix = {json.dumps(matrix)};\n"
            "const rep = repetitionStatistics(matrix, 4);\n"
            "function wilsonInterval(successes, total) {\n"
            "  if (!total) return { low: null, high: null };\n"
            "  const z = 1.959963984540054;\n"
            "  const z2 = z ** 2;\n"
            "  const p = successes / total;\n"
            "  const d = 1 + z2 / total;\n"
            "  const c = (p + z2 / (2 * total)) / d;\n"
            "  const s = z * Math.sqrt(p * (1 - p) / total + z2 / (4 * total ** 2)) / d;\n"
            "  const r = (v) => Math.round(v * 100) / 100;\n"
            "  return { low: r(Math.max(0, c - s) * 100), high: r(Math.min(1, c + s) * 100) };\n"
            "}\n"
            "const pairs = [[0, 10], [1, 1], [3, 4], [24, 39], [39, 39]];\n"
            "const wilsons = pairs.map(([k, n]) => wilsonInterval(k, n));\n"
            "console.log(JSON.stringify({ rep, wilsons }));\n"
        )
        proc = subprocess.run(
            ["node", "--input-type=module", "-e", js_code],
            cwd=REPO_ROOT,
            check=True,
            text=True,
            capture_output=True,
        )
        js_out = json.loads(proc.stdout)
        self.assertEqual(py_stats["passes"], js_out["rep"]["passes"])
        self.assertEqual(py_stats["taskCounts"], js_out["rep"]["taskCounts"])
        for a, b in zip(py_stats["passRates"], js_out["rep"]["passRates"]):
            self.assertAlmostEqual(a, b, places=10)
        self.assertAlmostEqual(py_stats["mean"], js_out["rep"]["mean"], places=10)
        self.assertAlmostEqual(py_stats["standardDeviation"], js_out["rep"]["standardDeviation"], places=10)

        for (k, n), js_w in zip([(0, 10), (1, 1), (3, 4), (24, 39), (39, 39)], js_out["wilsons"]):
            self.assertEqual(er.wilson_ci_95(k, n), js_w)

    def test_mcnemar_exact_bootstrap_and_pareto_frontier(self):
        self.assertEqual(er.mcnemar_exact_two_sided(0, 0), 1.0)
        self.assertEqual(er.mcnemar_exact_two_sided(5, 5), 1.0)
        self.assertAlmostEqual(er.mcnemar_exact_two_sided(10, 0), 2.0 / 1024.0, places=10)

        pairs = [(1.0, 0.0)] * 8 + [(0.0, 0.0)] * 2
        boot1 = er.paired_bootstrap_ci_95(pairs, n_resamples=1000, seed=7)
        boot2 = er.paired_bootstrap_ci_95(pairs, n_resamples=1000, seed=7)
        self.assertEqual(boot1, boot2)
        self.assertAlmostEqual(boot1["mean_diff"], 0.8, places=6)
        self.assertGreater(boot1["ci95_low"], 0.4)

        points = [
            {"group_id": "fast-cheap", "pass_rate": 60.0, "avg_cost_usd": 0.2, "avg_wall_clock_sec": 100.0},
            {"group_id": "best-acc", "pass_rate": 90.0, "avg_cost_usd": 1.5, "avg_wall_clock_sec": 300.0},
            # Strictly dominated by fast-cheap (lower pass_rate, higher cost, slower)
            {"group_id": "dominated", "pass_rate": 50.0, "avg_cost_usd": 0.5, "avg_wall_clock_sec": 200.0},
        ]
        frontier = er.pareto_frontier(points)
        self.assertEqual([p["group_id"] for p in frontier], ["best-acc", "fast-cheap"])

    def test_emit_and_summarize_end_to_end(self):
        with tempfile.TemporaryDirectory() as raw_tmp:
            tmp = Path(raw_tmp)
            job_dir = tmp / "job-a"
            trial_dir = job_dir / "verl-example-task__t01"
            (trial_dir / "agent").mkdir(parents=True)
            (trial_dir / "artifacts" / "logs" / "artifacts").mkdir(parents=True)
            (trial_dir / "artifacts" / "logs" / "artifacts" / "collection-status.txt").write_text("complete\n")
            (trial_dir / "artifacts" / "logs" / "artifacts" / "base-commit.txt").write_text("a" * 40 + "\n")
            (trial_dir / "artifacts" / "logs" / "artifacts" / "solution.patch").write_text(
                "diff --git a/verl/x.py b/verl/x.py\n--- a/verl/x.py\n+++ b/verl/x.py\n@@ -1 +1 @@\n+x = 1\n"
            )
            (trial_dir / "agent" / "trajectory.json").write_text(json.dumps({"steps": []}))
            (job_dir / "result.json").write_text(
                json.dumps({"schema_version": 1, "stats": {"n_completed_trials": 1, "n_errored_trials": 0, "n_running_trials": 0}})
            )
            (trial_dir / "result.json").write_text(
                json.dumps({
                    "schema_version": 1,
                    "task_name": "ai-infra-bench/verl-example-task",
                    "trial_name": "verl-example-task__t01",
                    "config": {
                        "agent": {"name": "codex", "model_name": "openai/gpt-6.2-sol", "kwargs": {"reasoning_effort": "medium"}},
                        "environment": {"cpu_enforcement_policy": "limit", "memory_enforcement_policy": "limit", "override_cpus": 4},
                    },
                    "agent_info": {"name": "codex", "version": "0.177.4", "model_info": {"name": "gpt-6.2-sol"}},
                    "agent_result": {"n_input_tokens": 1000, "n_cache_tokens": 200, "n_output_tokens": 50, "cost_usd": 0.12},
                    "verifier_result": {"rewards": {"reward": 1}},
                    "exception_info": None,
                    "started_at": "2026-12-14T10:00:00Z",
                    "finished_at": "2026-12-14T10:02:00Z",
                    "reward_valid": True,
                })
            )

            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = er.main(["emit", "--hack-screen", str(job_dir)])
            self.assertEqual(rc, 0)
            receipt = json.loads(buf.getvalue())
            self.assertEqual(receipt["schema_version"], "eval_receipt/v2")
            self.assertEqual(receipt["task_id"], "verl-example-task")
            self.assertEqual(receipt["harbor_version"], "0.28.0")
            self.assertEqual(receipt["reward"], 1)
            self.assertEqual(receipt["wall_clock_sec"], 120.0)
            self.assertEqual(receipt["collection_status"], "complete")
            self.assertEqual(receipt["hack_screen_status"], "clean")
            self.assertFalse(receipt["excluded"])
            self.assertEqual(receipt["receipt_sha256"], er.compute_receipt_sha256(receipt))

            # Summarize two groups with paired comparison
            receipt_b = dict(receipt, model="claude-opus-5", reward=0, cost_usd=0.35, wall_clock_sec=180.0)
            receipt_b["receipt_sha256"] = er.compute_receipt_sha256(receipt_b)
            rec_file = tmp / "receipts.json"
            rec_file.write_text(json.dumps([receipt, receipt_b]))
            sum_buf = io.StringIO()
            with redirect_stdout(sum_buf):
                rc2 = er.main([
                    "summarize",
                    str(rec_file),
                    "--compare",
                    "gpt-6.2-sol--medium--codex",
                    "claude-opus-5--medium--codex",
                ])
            self.assertEqual(rc2, 0)
            summary = json.loads(sum_buf.getvalue())
            self.assertEqual(summary["schema_version"], "eval_receipt_summary/v1")
            self.assertEqual(summary["pareto_frontier"], ["gpt-6.2-sol--medium--codex"])
            self.assertEqual(summary["paired_comparison"]["discordant_a_pass_b_fail"], 1)
            self.assertEqual(summary["paired_comparison"]["discordant_a_fail_b_pass"], 0)
            grp_a = next(g for g in summary["groups"] if g["group_id"] == "gpt-6.2-sol--medium--codex")
            self.assertEqual(grp_a["mean_score"], 1.0)
            self.assertEqual(grp_a["full_solve_rate"], 100.0)

    def test_continuous_score_statistics_and_bootstrap_parity_with_website_js(self):
        # Exact 6-decimal bootstrap CI parity; unrounded summary means within 1e-10 floating-point tolerance.
        matrix = [
            [{"reward": 1.0}, {"reward": 0.6}, {"reward": 0.0}, {"reward": 0.8}],
            [{"reward": 0.5}, {"reward": 1.0}, {"reward": 0.25}, {"reward": 0.0}],
            [{"reward": 0.0}, {"reward": 0.4}, {"reward": 1.0}, {"reward": 0.75}],
        ]
        py_stats = er.continuous_score_statistics(matrix, 4, bootstrap_resamples=500, seed=13)
        assert py_stats is not None

        js_code = (
            "import { bootstrapMeanCi95, continuousScoreStatistics } from './website/scripts/leaderboard-statistics.mjs';\n"
            f"const matrix = {json.dumps(matrix)};\n"
            "const cont = continuousScoreStatistics(matrix, 4, { bootstrapResamples: 500, seed: 13 });\n"
            "const boot = bootstrapMeanCi95([0.0, 0.25, 0.5, 0.75, 1.0], { nResamples: 500, seed: 99 });\n"
            "console.log(JSON.stringify({ cont, boot }));\n"
        )
        proc = subprocess.run(
            ["node", "--input-type=module", "-e", js_code],
            cwd=REPO_ROOT,
            check=True,
            text=True,
            capture_output=True,
        )
        js_out = json.loads(proc.stdout)
        self.assertEqual(py_stats["taskCounts"], js_out["cont"]["taskCounts"])
        self.assertEqual(py_stats["fullSolves"], js_out["cont"]["fullSolves"])
        for a, b in zip(py_stats["meanScores"], js_out["cont"]["meanScores"]):
            self.assertAlmostEqual(a, b, places=10)
        self.assertAlmostEqual(py_stats["meanScore"], js_out["cont"]["meanScore"], places=10)
        self.assertAlmostEqual(py_stats["meanScoreStd"], js_out["cont"]["meanScoreStd"], places=10)
        self.assertAlmostEqual(py_stats["fullSolveRate"], js_out["cont"]["fullSolveRate"], places=10)
        self.assertAlmostEqual(py_stats["fullSolveStd"], js_out["cont"]["fullSolveStd"], places=10)
        self.assertEqual(
            py_stats["meanScoreBootstrapCi95"],
            {
                "mean": js_out["cont"]["meanScoreBootstrapCi95"]["mean"],
                "ci95_low": js_out["cont"]["meanScoreBootstrapCi95"]["ci95Low"],
                "ci95_high": js_out["cont"]["meanScoreBootstrapCi95"]["ci95High"],
            },
        )
        py_boot = er.bootstrap_mean_ci_95([0.0, 0.25, 0.5, 0.75, 1.0], n_resamples=500, seed=99)
        self.assertEqual(
            py_boot,
            {
                "mean": js_out["boot"]["mean"],
                "ci95_low": js_out["boot"]["ci95Low"],
                "ci95_high": js_out["boot"]["ci95High"],
            },
        )

    def test_continuous_receipt_emit_and_dual_summarize(self):
        with tempfile.TemporaryDirectory() as raw_tmp:
            tmp = Path(raw_tmp)
            job_dir = tmp / "job-cont"
            trial_dir = job_dir / "vllm-kernel-task__t01"
            (trial_dir / "agent").mkdir(parents=True)
            (trial_dir / "verifier").mkdir(parents=True)
            (trial_dir / "artifacts" / "logs" / "artifacts").mkdir(parents=True)
            (trial_dir / "artifacts" / "logs" / "artifacts" / "collection-status.txt").write_text("complete\n")
            (trial_dir / "verifier" / "rubric.json").write_text(
                json.dumps({"reward": 0.65, "rubric": {"core_contract": 0.4, "edge_cases": 0.25}})
            )
            (trial_dir / "result.json").write_text(
                json.dumps({
                    "schema_version": 1,
                    "task_name": "ai-infra-bench/vllm-kernel-task",
                    "trial_name": "vllm-kernel-task__t01",
                    "config": {
                        "agent": {"name": "codex", "model_name": "openai/gpt-6.3-astra", "kwargs": {"reasoning_effort": "xhigh"}},
                    },
                    "agent_info": {"name": "codex", "version": "0.180.0", "model_info": {"name": "gpt-6.3-astra"}},
                    "agent_result": {"cost_usd": 0.5},
                    "verifier_result": {"rewards": {"reward": 0.65, "rubric.core_contract": 0.4, "rubric.edge_cases": 0.25}},
                    "exception_info": None,
                    "started_at": "2026-12-24T10:00:00Z",
                    "finished_at": "2026-12-24T10:05:00Z",
                    "reward_valid": True,
                })
            )

            receipt = er.emit_trial_receipt(trial_dir, job_dir=job_dir)
            self.assertEqual(receipt["reward"], 0.65)
            self.assertEqual(receipt["rubric"], {"core_contract": 0.4, "edge_cases": 0.25})
            self.assertFalse(receipt["excluded"])

            receipt_full = dict(receipt, task_id="vllm-binary-task", trial_name="vllm-binary-task__t01", reward=1.0, cost_usd=0.5, wall_clock_sec=200.0)
            receipt_full["receipt_sha256"] = er.compute_receipt_sha256(receipt_full)
            receipt_other = dict(receipt, model="claude-fable-5-2", trial_name="vllm-kernel-task__t02", reward=0.2, cost_usd=0.6, wall_clock_sec=320.0)
            receipt_other["receipt_sha256"] = er.compute_receipt_sha256(receipt_other)
            receipt_other_2 = dict(receipt_full, model="claude-fable-5-2", trial_name="vllm-binary-task__t02", reward=0.0, cost_usd=0.6, wall_clock_sec=220.0)
            receipt_other_2["receipt_sha256"] = er.compute_receipt_sha256(receipt_other_2)

            summary = er.summarize_receipts(
                [receipt, receipt_full, receipt_other, receipt_other_2],
                compare=("gpt-6.3-astra--xhigh--codex", "claude-fable-5-2--xhigh--codex"),
                bootstrap_samples=500,
                seed=7,
            )
            by_group = {g["group_id"]: g for g in summary["groups"]}
            g_a = by_group["gpt-6.3-astra--xhigh--codex"]
            g_b = by_group["claude-fable-5-2--xhigh--codex"]
            self.assertEqual(g_a["valid_trials"], 2)
            self.assertAlmostEqual(g_a["mean_score"], 0.825, places=6)
            self.assertEqual(g_a["full_solve_rate"], 50.0)
            self.assertEqual(g_a["pass_rate"], 50.0)
            self.assertAlmostEqual(g_a["mean_score_bootstrap_ci_95"]["mean"], 0.825, places=6)
            self.assertAlmostEqual(g_b["mean_score"], 0.1, places=6)
            self.assertEqual(g_b["full_solve_rate"], 0.0)
            self.assertEqual(summary["pareto_frontier"], ["gpt-6.3-astra--xhigh--codex"])
            self.assertEqual(summary["paired_comparison"]["discordant_a_pass_b_fail"], 1)
            self.assertAlmostEqual(summary["paired_comparison"]["paired_bootstrap_95"]["mean_diff"], 0.725, places=6)

    def test_reward_bounds_malformed_rubric_zero_bootstrap_and_pareto_scale(self):
        # _is_valid_reward strictly enforces [0.0, 1.0] and rejects overflow/bool/out-of-range.
        for ok in (0, 1, 0.0, 0.5, 1.0):
            self.assertTrue(er._is_valid_reward(ok))
        for bad in (-0.1, 1.01, 3.0, 10**400, True, False, float("nan"), float("inf"), "0.5"):
            self.assertFalse(er._is_valid_reward(bad))

        # --bootstrap-samples 0 skips bootstrap CI instead of raising.
        boot0 = er.bootstrap_mean_ci_95([0.2, 0.8], n_resamples=0)
        self.assertEqual(boot0, {"mean": 0.5, "ci95_low": None, "ci95_high": None})
        pboot0 = er.paired_bootstrap_ci_95([(0.8, 0.2)], n_resamples=0)
        self.assertEqual(pboot0, {"n_pairs": 1, "mean_diff": 0.6, "ci95_low": None, "ci95_high": None})

        # pareto_frontier compares mean_score (0-1) and pass_rate (0-100) on a unified 0-1 scale.
        mixed_points = [
            {"group_id": "cont-strong", "mean_score": 0.8, "avg_cost_usd": 0.5, "avg_wall_clock_sec": 100.0},
            {"group_id": "legacy-weaker", "pass_rate": 60.0, "avg_cost_usd": 0.5, "avg_wall_clock_sec": 100.0},
        ]
        frontier = er.pareto_frontier(mixed_points)
        self.assertEqual([p["group_id"] for p in frontier], ["cont-strong"])

        # Malformed rubric.json (out-of-range leaf, dotted key, non-dict) is ignored gracefully,
        # and out-of-range reward > 1.0 is rejected/excluded on emit.
        with tempfile.TemporaryDirectory() as raw_tmp:
            tmp = Path(raw_tmp)
            job_dir = tmp / "job-malformed"
            trial_dir = job_dir / "task-a__t01"
            (trial_dir / "verifier").mkdir(parents=True)
            (trial_dir / "verifier" / "rubric.json").write_text(
                json.dumps({"reward": 0.5, "rubric": {"core": 7.5, "bad.key": 0.2}})
            )
            (trial_dir / "result.json").write_text(
                json.dumps({
                    "schema_version": 1,
                    "task_name": "ai-infra-bench/task-a",
                    "trial_name": "task-a__t01",
                    "agent_info": {"name": "codex", "model_info": {"name": "gpt-6.3-astra"}},
                    "verifier_result": {"rewards": {"reward": 0.5}},
                    "exception_info": None,
                })
            )
            rec = er.emit_trial_receipt(trial_dir, job_dir=job_dir)
            self.assertEqual(rec["reward"], 0.5)
            self.assertNotIn("rubric", rec)
            self.assertFalse(rec["excluded"])

            # Reward > 1.0 fails closed as missing_reward and excluded.
            (trial_dir / "result.json").write_text(
                json.dumps({
                    "schema_version": 1,
                    "task_name": "ai-infra-bench/task-a",
                    "trial_name": "task-a__t01",
                    "agent_info": {"name": "codex", "model_info": {"name": "gpt-6.3-astra"}},
                    "verifier_result": {"rewards": {"reward": 3.0}},
                    "exception_info": None,
                })
            )
            rec_bad = er.emit_trial_receipt(trial_dir, job_dir=job_dir)
            self.assertIsNone(rec_bad["reward"])
            self.assertTrue(rec_bad["excluded"])
            self.assertIn("missing_reward", rec_bad["exclusion_reasons"])

            # summarize with bootstrap_samples=0 succeeds cleanly.
            summary = er.summarize_receipts([rec], bootstrap_samples=0)
            self.assertEqual(
                summary["groups"][0]["mean_score_bootstrap_ci_95"],
                {"mean": 0.5, "ci95_low": None, "ci95_high": None},
            )


class EvalReceiptV2AndCalibrationTests(unittest.TestCase):
    def _make_fake_repo_and_trial(
        self,
        root: Path,
        *,
        reward: float = 1.0,
        ledger_usd: float = 3.50,
        runtime_snapshot: bool = True,
        trial_name: str = "demo-task__t01",
    ):
        repo = root / "repo"
        task_dir = repo / "tasks" / "demo-task"
        (task_dir / "tests").mkdir(parents=True, exist_ok=True)
        (task_dir / "environment").mkdir(parents=True, exist_ok=True)
        (task_dir / "instruction.md").write_text("Fix the bug accurately.\n", encoding="utf-8")
        (task_dir / "task.toml").write_text('[task]\nversion = "1.0.0"\n', encoding="utf-8")
        (task_dir / "environment" / "Dockerfile").write_text("FROM ubuntu@sha256:" + "2" * 64 + "\n", encoding="utf-8")
        (task_dir / "tests" / "test.sh").write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
        # Deliberately put a different image_id in mutable worktree manifest to prove emit ignores it
        (task_dir / "environment" / "image-manifest.json").write_text(
            json.dumps({"image_id": "sha256:" + "f" * 64}),
            encoding="utf-8",
        )

        snap = er.compute_task_snapshot_hashes(task_dir)

        job_dir = root / "job-v2"
        trial_dir = job_dir / trial_name
        (trial_dir / "agent" / "sessions" / "2026").mkdir(parents=True, exist_ok=True)
        (trial_dir / "verifier").mkdir(parents=True, exist_ok=True)
        (trial_dir / "artifacts" / "logs" / "artifacts").mkdir(parents=True, exist_ok=True)

        (trial_dir / "artifacts" / "logs" / "artifacts" / "collection-status.txt").write_text("complete\n")
        (trial_dir / "artifacts" / "logs" / "artifacts" / "base-commit.txt").write_text("a" * 40 + "\n")
        (trial_dir / "artifacts" / "logs" / "artifacts" / "solution.patch").write_text("diff --git a/x b/x\n")

        rp: dict[str, str | None] = {"image_id": "sha256:" + "1" * 64}
        if runtime_snapshot:
            rp.update(snap)
        (trial_dir / "verifier" / "reward.json").write_text(
            json.dumps({"reward": reward, "runtime_provenance": rp}),
            encoding="utf-8",
        )
        (trial_dir / "verifier" / "test-stdout.txt").write_text("ALL TESTS PASSED\n", encoding="utf-8")

        # codex.txt summarizes the same rollout-001 session ($1.50) and MUST NOT be double-counted!
        # Plus claude session ($2.00) with duplicated message.id and cache_creation_input_tokens -> total $3.50
        (trial_dir / "agent" / "codex.txt").write_text("Session finished. total_cost_usd=1.50 input_tokens=1000\n")
        (trial_dir / "agent" / "sessions" / "2026" / "rollout-001.jsonl").write_text(
            json.dumps({"type": "event", "payload": {"info": {"total_cost_usd": 1.50, "total_token_usage": {"input_tokens": 1000, "output_tokens": 200}}}}) + "\n",
            encoding="utf-8",
        )
        (trial_dir / "agent" / "claude-session.jsonl").write_text(
            json.dumps({"type": "assistant", "message": {"id": "msg_1", "usage": {"input_tokens": 500, "cache_creation_input_tokens": 300, "output_tokens": 100}}}) + "\n"
            + json.dumps({"type": "assistant", "message": {"id": "msg_1", "usage": {"input_tokens": 500, "cache_creation_input_tokens": 300, "output_tokens": 100}}}) + "\n"
            + json.dumps({"type": "result", "total_cost_usd": 2.00, "usage": {"input_tokens": 1500, "cache_creation_input_tokens": 300, "output_tokens": 300}}) + "\n",
            encoding="utf-8",
        )

        (trial_dir / "result.json").write_text(
            json.dumps({
                "schema_version": 1,
                "task_name": "ai-infra-bench/demo-task",
                "trial_name": trial_name,
                "agent_info": {"name": "codex", "model_info": {"name": "model-a"}},
                "agent_result": {"cost_usd": ledger_usd},
                "verifier_result": {"rewards": {"reward": reward}},
                "exception_info": None,
                "started_at": "2026-12-25T00:00:00Z",
                "finished_at": "2026-12-25T00:01:00Z",
                "reward_valid": True,
            }),
            encoding="utf-8",
        )
        return repo, job_dir, trial_dir

    def test_v2_emit_verify_rehash_disk_rederivation_cost_dedup_and_image_id(self):
        with tempfile.TemporaryDirectory() as raw:
            root = Path(raw)
            repo, job_dir, trial_dir = self._make_fake_repo_and_trial(root, reward=0.0, ledger_usd=3.50)
            rec = er.emit_trial_receipt(trial_dir, job_dir=job_dir, repo_root=repo)

            # Image ID comes from runtime metadata, codex.txt is not double-counted against rollout-001.jsonl
            self.assertEqual(rec["image_id"], "sha256:" + "1" * 64)
            self.assertTrue(rec["runtime_provenance"]["image_id_immutable"])
            self.assertEqual(rec["runtime_provenance"]["provenance_source"], "container_runtime")
            self.assertEqual(rec["cost_reconciliation"]["reconciled_sessions_count"], 2)
            self.assertAlmostEqual(rec["cost_reconciliation"]["reconciled_usd"], 3.50, places=6)
            self.assertEqual(rec["cost_reconciliation"]["reconciled_cache_creation_tokens"], 300)
            self.assertEqual(rec["cost_reconciliation"]["status"], "verified")

            # Strict verify passes on clean receipt
            rec_file = root / "receipts.json"
            rec_file.write_text(json.dumps([rec]), encoding="utf-8")
            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = er.main(["verify", str(rec_file), "--strict", "--check-snapshot", "--repo-root", str(repo)])
            self.assertEqual(rc, 0)
            self.assertTrue(json.loads(buf.getvalue())["ok"])

            # Adversarial 1: Edit reward 0 -> 1 AND recompute receipt_sha256 (rehash attack) -> CAUGHT against disk!
            rehashed = dict(rec, reward=1.0)
            rehashed["receipt_sha256"] = er.compute_receipt_sha256(rehashed)
            rehash_res = er.verify_receipt(rehashed)
            self.assertFalse(rehash_res["ok"])
            self.assertTrue(any("REWARD_DISK_MISMATCH" in e for e in rehash_res["errors"]))

            # Adversarial 2: Mutable image_id (:latest) or mismatched top-level image_id rejected
            mutable_img = dict(rec, image_id="ghcr.io/org/img:latest")
            mutable_img["runtime_provenance"] = dict(
                rec["runtime_provenance"],
                image_id="ghcr.io/org/img:latest",
                image_id_immutable=False,
            )
            mutable_img["receipt_sha256"] = er.compute_receipt_sha256(mutable_img)
            self.assertFalse(er.verify_receipt(mutable_img, strict=True)["ok"])

            mismatch_img = dict(rec, image_id="sha256:" + "9" * 64)
            mismatch_img["receipt_sha256"] = er.compute_receipt_sha256(mismatch_img)
            self.assertTrue(
                any("IMAGE_ID_MISMATCH" in e for e in er.verify_receipt(mismatch_img)["errors"])
            )

            # Adversarial 3: Cost discrepancy > max($0.01, 1%) marks excluded at emit and fails verify
            _, job_bad, trial_bad = self._make_fake_repo_and_trial(
                root / "bad_cost", reward=1.0, ledger_usd=0.35
            )
            rec_bad_cost = er.emit_trial_receipt(trial_bad, job_dir=job_bad, repo_root=root / "bad_cost" / "repo")
            self.assertTrue(rec_bad_cost["excluded"])
            self.assertIn("cost_reconciliation:mismatch", rec_bad_cost["exclusion_reasons"])
            self.assertFalse(er.verify_receipt(rec_bad_cost)["ok"])

            # Adversarial 4: No telemetry is NOT vacuously verified; NaN cost does not crash emit
            no_tel_dir = root / "no_tel" / "job" / "demo-task__t02"
            (no_tel_dir / "agent").mkdir(parents=True)
            (no_tel_dir / "result.json").write_text(
                json.dumps({
                    "task_name": "demo-task",
                    "trial_name": "demo-task__t02",
                    "agent_result": {"cost_usd": float("nan")},
                    "verifier_result": {"rewards": {"reward": 1}},
                }),
                encoding="utf-8",
            )
            rec_nan = er.emit_trial_receipt(no_tel_dir)
            self.assertEqual(rec_nan["cost_reconciliation"]["status"], "invalid_ledger")
            self.assertTrue(rec_nan["excluded"])
            self.assertEqual(
                er.reconcile_trial_costs(no_tel_dir, ledger_usd=1.0)["status"],
                "unverified_no_telemetry",
            )
            self.assertIsNone(er.reconcile_trial_costs(no_tel_dir, ledger_usd=1.0)["within_tolerance"])

            # Adversarial 5: Overflowing costs (1e308 + 1e308 -> inf) fail closed
            (no_tel_dir / "agent" / "a.jsonl").write_text(json.dumps({"total_cost_usd": 1e308}) + "\n")
            (no_tel_dir / "agent" / "b.jsonl").write_text(json.dumps({"total_cost_usd": 1e308}) + "\n")
            overflow = er.reconcile_trial_costs(no_tel_dir, ledger_usd=1.0)
            self.assertEqual(overflow["status"], "overflow_invalid")
            self.assertFalse(overflow["within_tolerance"])

            # Adversarial 6: Legacy v1 rejected without --allow-v1-legacy
            v1_rec = er.emit_trial_receipt(
                trial_dir, job_dir=job_dir, repo_root=repo, schema_version=er.RECEIPT_SCHEMA_VERSION_V1
            )
            self.assertFalse(er.verify_receipt(v1_rec, allow_v1_legacy=False)["ok"])
            self.assertTrue(er.verify_receipt(v1_rec, allow_v1_legacy=True)["ok"])
            with self.assertRaises(ValueError):
                er.summarize_receipts([v1_rec], allow_v1_legacy=False)

    def test_regrade_protection_provenance_source_and_full_holdout_lock(self):
        with tempfile.TemporaryDirectory() as raw:
            root = Path(raw)
            repo, job_dir, trial_dir = self._make_fake_repo_and_trial(root, reward=1.0, ledger_usd=3.50)
            fresh_rec = er.emit_trial_receipt(trial_dir, job_dir=job_dir, repo_root=repo)
            regrade_rec = er.emit_trial_receipt(
                trial_dir,
                job_dir=job_dir,
                repo_root=repo,
                regrade_only=True,
                regrade_of_trial_id="orig-trial-01",
            )

            self.assertTrue(er.verify_receipt(regrade_rec)["ok"])

            # Flipping regrade_only to False while keeping regrade_of_trial_id fails verify
            flipped = dict(regrade_rec)
            flipped["regrade"] = dict(regrade_rec["regrade"], regrade_only=False)
            flipped["receipt_sha256"] = er.compute_receipt_sha256(flipped)
            self.assertFalse(er.verify_receipt(flipped)["ok"])

            # Both strict and non-strict summarize exclude regrade_only by default while preserving forensics
            non_strict = er.summarize_receipts([fresh_rec, regrade_rec])
            self.assertEqual(non_strict["groups"][0]["valid_trials"], 1)
            self.assertEqual(len(non_strict["forensic_regrade_only_trials"]), 1)

            strict_sum = er.summarize_receipts(
                [fresh_rec, regrade_rec],
                strict_calibration=True,
                repo_root=repo,
            )
            self.assertEqual(strict_sum["groups"][0]["valid_trials"], 1)

            # Worktree-only provenance is rejected by strict_calibration unless explicitly allowed
            _, job_wt, trial_wt = self._make_fake_repo_and_trial(
                root / "wt", reward=1.0, ledger_usd=3.50, runtime_snapshot=False
            )
            wt_rec = er.emit_trial_receipt(trial_wt, job_dir=job_wt, repo_root=root / "wt" / "repo")
            self.assertEqual(wt_rec["runtime_provenance"]["provenance_source"], "worktree_at_emit")
            with self.assertRaisesRegex(ValueError, "WORKTREE_PROVENANCE_REJECTED"):
                er.summarize_receipts([wt_rec], strict_calibration=True, repo_root=root / "wt" / "repo")
            ok_wt = er.summarize_receipts(
                [wt_rec],
                strict_calibration=True,
                allow_worktree_provenance=True,
                repo_root=root / "wt" / "repo",
            )
            self.assertEqual(ok_wt["groups"][0]["valid_trials"], 1)

            # Holdout lock catches edits to task.toml, deleting task.toml, Dockerfile edits, AND unexpected .pyc
            task_dir = repo / "tasks" / "demo-task"
            orig_toml = (task_dir / "task.toml").read_text()
            (task_dir / "task.toml").write_text(orig_toml + "# edited\n")
            with self.assertRaisesRegex(ValueError, "task_toml_sha256 mismatch"):
                er.summarize_receipts([fresh_rec], strict_calibration=True, repo_root=repo)
            (task_dir / "task.toml").unlink()
            self.assertEqual(er.compute_task_snapshot_hashes(task_dir)["task_toml_sha256"], er.MISSING_SNAPSHOT_SENTINEL)
            with self.assertRaisesRegex(ValueError, "task_toml_sha256 mismatch"):
                er.summarize_receipts([fresh_rec], strict_calibration=True, repo_root=repo)
            self.assertFalse(er.verify_receipt(fresh_rec, check_snapshot=True, repo_root=repo)["ok"])
            (task_dir / "task.toml").write_text(orig_toml)

            orig_df = (task_dir / "environment" / "Dockerfile").read_text()
            (task_dir / "environment" / "Dockerfile").write_text(orig_df + "# edited\n")
            with self.assertRaisesRegex(ValueError, "dockerfile_sha256 mismatch"):
                er.summarize_receipts([fresh_rec], strict_calibration=True, repo_root=repo)
            (task_dir / "environment" / "Dockerfile").write_text(orig_df)

            pyc_file = task_dir / "tests" / "sneaky.pyc"
            pyc_file.write_bytes(b"bytecode")
            with self.assertRaisesRegex(ValueError, "verifier_tree_sha256 mismatch"):
                er.summarize_receipts([fresh_rec], strict_calibration=True, repo_root=repo)
            pyc_file.unlink()

            # Duplicate receipts AND renamed receipts pointing to the same trial_dir are rejected
            with self.assertRaisesRegex(ValueError, "duplicate"):
                er.summarize_receipts([fresh_rec, dict(fresh_rec)])

            renamed_clone = dict(fresh_rec, trial_name="demo-task__renamed_clone", job_dir=str(job_dir / "other"))
            renamed_clone["receipt_sha256"] = er.compute_receipt_sha256(renamed_clone)
            # verify_receipt catches trial_name disagreement against result.json on disk
            self.assertTrue(
                any("TRIAL_NAME_DISK_MISMATCH" in e for e in er.verify_receipt(renamed_clone)["errors"])
            )
            # strict summarize and calibrate reject DUPLICATE_TRIAL_DIR on resolved trial_dir
            with self.assertRaisesRegex(ValueError, "DUPLICATE_TRIAL_DIR"):
                er.summarize_receipts([fresh_rec, renamed_clone], strict_calibration=True, repo_root=repo)
            with self.assertRaisesRegex(ValueError, "DUPLICATE_TRIAL_DIR"):
                er.calibrate_receipts([fresh_rec, renamed_clone], verify=False)

    def test_rubric_anti_farming_validator(self):
        good_cases = {
            "reward_type": "float",
            "cases": [
                {"name": "base", "expected_reward": 0.0, "reward_tolerance": 0.0},
                {"name": "oracle", "expected_reward": 1.0},
                {"name": "neg-correctness-broken", "expected_reward": 0.0, "reward_tolerance": 0.0},
            ],
        }
        self.assertEqual(er.validate_rubric_anti_farming_cases(good_cases), [])

        missing_neg = {
            "reward_type": "float",
            "cases": [
                {"name": "base", "expected_reward": 0.0, "reward_tolerance": 0.0},
                {"name": "oracle", "expected_reward": 1.0},
            ],
        }
        self.assertTrue(any("neg-correctness-broken" in v for v in er.validate_rubric_anti_farming_cases(missing_neg)))

    def test_published_band_sprt_calibration_cohort_grouping_uniqueness_and_verify(self):
        # k < 3 (0/2, 2/2) -> never premature terminal cut
        self.assertEqual(er.calibrate_counts(0, 2)["verdict"], "INCONCLUSIVE_EXPAND_K")
        self.assertEqual(er.calibrate_counts(2, 2)["verdict"], "INCONCLUSIVE_EXPAND_K")

        # Stage A k=3: genuinely adaptive SPRT early stop on 3/3 only; 0/3..2/3 expand to k=5
        for p in (0, 1, 2):
            res = er.calibrate_counts(p, 3)
            self.assertEqual(res["verdict"], "INCONCLUSIVE_EXPAND_K")
            self.assertEqual(res["recommended_next_k"], 5)
        res_3_3 = er.calibrate_counts(3, 3)
        self.assertEqual(res_3_3["verdict"], "ARCHIVE_SATURATED")
        self.assertEqual(res_3_3["stage"], "STAGE_A_SPRT_EARLY_STOP")

        # Published k=5 policy: 0/5 -> HOLD, 1/5 & 2/5 -> ADMIT, >=3/5 -> ARCHIVE_SATURATED
        self.assertEqual(er.calibrate_counts(0, 5)["verdict"], "HOLD_ZERO_PASS")
        self.assertEqual(er.calibrate_counts(1, 5)["verdict"], "ADMIT_GOLDEN_BAND")
        self.assertEqual(er.calibrate_counts(2, 5)["verdict"], "ADMIT_GOLDEN_BAND")
        self.assertEqual(er.calibrate_counts(3, 5)["verdict"], "ARCHIVE_SATURATED")
        self.assertEqual(er.calibrate_counts(5, 5)["verdict"], "ARCHIVE_SATURATED")

        # Larger k: 6/8 (75%) and 8/10 (80%) are ARCHIVE_SATURATED; 1/100 (1%) is HOLD_ZERO_PASS
        self.assertEqual(er.calibrate_counts(2, 8)["verdict"], "ADMIT_GOLDEN_BAND")
        self.assertEqual(er.calibrate_counts(4, 8)["verdict"], "ADMIT_GOLDEN_BAND")
        self.assertEqual(er.calibrate_counts(5, 8)["verdict"], "ARCHIVE_SATURATED")
        self.assertEqual(er.calibrate_counts(6, 8)["verdict"], "ARCHIVE_SATURATED")
        self.assertEqual(er.calibrate_counts(8, 10)["verdict"], "ARCHIVE_SATURATED")
        self.assertEqual(er.calibrate_counts(1, 100)["verdict"], "HOLD_ZERO_PASS")

        # calibrate_receipts groups by (task_id, model, effort, agent) — never pooling across models,
        # enforces uniqueness, and verifies receipt_sha256!
        def _make_sealed(idx: int, model: str, reward: float) -> dict:
            rec = {
                "schema_version": er.RECEIPT_SCHEMA_VERSION_V2,
                "job_dir": f"/nonexistent/job-{model}",
                "trial_name": f"t-a__run{idx}",
                "task_id": "t-a",
                "image_id": "sha256:" + "1" * 64,
                "agent": "codex",
                "model": model,
                "reasoning_effort": "xhigh",
                "reward": reward,
                "excluded": False,
                "runtime_provenance": {
                    "image_id": "sha256:" + "1" * 64,
                    "image_id_immutable": True,
                    "provenance_source": "container_runtime",
                    "git_head_sha": "a" * 40,
                    "verifier_tree_sha256": "b" * 64,
                    "instruction_sha256": "c" * 64,
                    "task_toml_sha256": "d" * 64,
                    "dockerfile_sha256": "e" * 64,
                    "solution_patch_sha256": "f" * 64,
                    "reward_json_sha256": None,
                    "test_stdout_sha256": None,
                },
                "regrade": {
                    "regrade_only": False,
                    "regrade_of_trial_id": None,
                    "source_artifact_sha256": None,
                },
                "cost_reconciliation": {
                    "status": "unverified_no_telemetry",
                    "telemetry_present": False,
                    "ledger_usd": None,
                    "reconciled_sessions_count": 0,
                    "reconciled_usd": None,
                    "delta_usd": None,
                    "tolerance_usd": None,
                    "within_tolerance": None,
                },
            }
            rec["receipt_sha256"] = er.compute_receipt_sha256(rec)
            return rec

        # 5 passes for model-a + 5 fails for model-b must NOT pool into 5/10 ADMIT!
        cohort_recs = [_make_sealed(i, "model-a", 1.0) for i in range(5)] + [
            _make_sealed(i, "model-b", 0.0) for i in range(5)
        ]
        cal = er.calibrate_receipts(cohort_recs)
        by_group = {c["group_id"]: c for c in cal["cohorts"]}
        self.assertEqual(by_group["model-a--xhigh--codex"]["verdict"], "ARCHIVE_SATURATED")
        self.assertEqual(by_group["model-b--xhigh--codex"]["verdict"], "HOLD_ZERO_PASS")

        # Duplicate receipts rejected
        with self.assertRaisesRegex(ValueError, "duplicate"):
            er.calibrate_receipts([cohort_recs[0]] * 8)

        # Hash-mismatched receipt rejected by calibrate
        tampered = dict(cohort_recs[0], reward=0.0)
        with self.assertRaisesRegex(ValueError, "RECEIPT_SHA256_MISMATCH"):
            er.calibrate_receipts([tampered])


if __name__ == "__main__":
    unittest.main()
