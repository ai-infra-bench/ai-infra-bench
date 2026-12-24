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
            self.assertEqual(receipt["schema_version"], "eval_receipt/v1")
            self.assertEqual(receipt["task_id"], "verl-example-task")
            self.assertEqual(receipt["harbor_version"], "0.28.0")
            self.assertEqual(receipt["reward"], 1)
            self.assertEqual(receipt["wall_clock_sec"], 120.0)
            self.assertEqual(receipt["collection_status"], "complete")
            self.assertEqual(receipt["hack_screen_status"], "clean")
            self.assertFalse(receipt["excluded"])

            # Summarize two groups with paired comparison
            receipt_b = dict(receipt, model="claude-opus-5", reward=0, cost_usd=0.35, wall_clock_sec=180.0)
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

            receipt_full = dict(receipt, task_id="vllm-binary-task", reward=1.0, cost_usd=0.5, wall_clock_sec=200.0)
            receipt_other = dict(receipt, model="claude-fable-5-2", reward=0.2, cost_usd=0.6, wall_clock_sec=320.0)
            receipt_other_2 = dict(receipt_full, model="claude-fable-5-2", reward=0.0, cost_usd=0.6, wall_clock_sec=220.0)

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


if __name__ == "__main__":
    unittest.main()
