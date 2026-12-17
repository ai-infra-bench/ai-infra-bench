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


if __name__ == "__main__":
    unittest.main()
