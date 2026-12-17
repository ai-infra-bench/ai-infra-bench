"""Offline fixture unit tests for tools/mine_pr_candidates.py."""

from __future__ import annotations

import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "tools"))
import mine_pr_candidates as miner


def _sample_pr(
    *,
    number: int = 101,
    title: str = "Fix stale loss_mask accounting in async trainer",
    body: str = "Fixes race condition in loss_mask sync. Verified with pytest and 12.5 ms latency drop.",
    base_oid: str = "a" * 40,
    merge_oid: str = "b" * 40,
    parent_oid: str = "c" * 40,
    files: list[str] | None = None,
    additions: int = 45,
    deletions: int = 12,
    comments: int = 6,
    reviews: int = 3,
) -> dict:
    file_list = files if files is not None else ["verl/trainer/ppo/trainer.py", "tests/trainer/test_ppo.py"]
    return {
        "number": number,
        "title": title,
        "url": f"https://github.com/volcengine/verl/pull/{number}",
        "mergedAt": "2026-11-15T10:00:00Z",
        "baseRefOid": base_oid,
        "mergeCommit": {
            "oid": merge_oid,
            "parents": {"nodes": [{"oid": parent_oid}, {"oid": "d" * 40}]},
        },
        "additions": additions,
        "deletions": deletions,
        "changedFiles": len(file_list),
        "comments": {"totalCount": comments},
        "reviews": {"totalCount": reviews},
        "labels": {"nodes": [{"name": "bug"}]},
        "files": {"nodes": [{"path": p, "additions": 20, "deletions": 5} for p in file_list]},
        "bodyText": body,
    }


class MinePrCandidatesTests(unittest.TestCase):
    def test_default_repo_config_loads_cleanly(self):
        cfg = miner.load_repo_config(miner.DEFAULT_CONFIG_PATH)
        self.assertEqual(cfg["schema_version"], "ai_infra_bench_miner_repos.v1")
        self.assertEqual(
            [(entry["repo"], entry["track"]) for entry in cfg["repos"]],
            [
                ("Dao-AILab/flash-attention", "L1: Kernels, Quantization & Numerics"),
                ("flashinfer-ai/flashinfer", "L1: Kernels, Quantization & Numerics"),
                ("triton-lang/triton", "L2: AI Compilers & Graph Runtime"),
                ("kvcache-ai/Mooncake", "L3: Communication, KV & Storage"),
                ("LMCache/LMCache", "L3: Communication, KV & Storage"),
                ("NVIDIA/Megatron-LM", "L4: Distributed Training & RL"),
                ("pytorch/torchtitan", "L4: Distributed Training & RL"),
                ("volcengine/verl", "L4: Distributed Training & RL"),
                ("sgl-project/sglang", "L5: Inference & Serving"),
                ("ggml-org/llama.cpp", "L5: Inference & Serving"),
            ],
        )

    def test_track_hardware_and_novelty_heuristics(self):
        pr = _sample_pr(title="Fix stale accounting", body="Observed on SM90.")
        for track, hardware, novelty in (
            ("L1: Kernels, Quantization & Numerics", "1x H20-3e (SM90)", 10),
            ("L2", "1x H20-3e (SM90)", 10),
            ("L3: Communication, KV & Storage", "CPU-only", 9),
            ("L4", "CPU-only", 9),
            ("L5: Inference & Serving", "CPU-only", 7),
            ("GPU Kernel / Compiler", "1x H20-3e (SM90)", 10),
            ("Training / RL", "CPU-only", 9),
            ("KV / Storage", "CPU-only", 9),
            ("Agent Harness", "CPU-only", 7),
        ):
            with self.subTest(track=track):
                scored = miner.score_pr("example/project", track, pr)
                self.assertIsNotNone(scored)
                self.assertEqual(scored["track"], track)
                self.assertEqual(scored["hw_profile"], hardware)
                self.assertEqual(scored["subscores"]["novelty"], novelty)

    def test_score_pr_captures_pre_merge_parent_and_fixes_regex_boundaries(self):
        pr = _sample_pr(
            title="Fix 8x batch cache accounting on aarch64 metal frame scheduler",
            body="This status update discusses possible github issues and system behavior.",
            files=["verl/trainer/ppo/trainer.py"],
        )
        scored = miner.score_pr("volcengine/verl", "L4: Distributed Training & RL", pr)
        self.assertIsNotNone(scored)
        assert scored is not None
        # `metal`, `8x`, `aarch64` must NOT disqualify valid PRs.
        self.assertEqual(scored["pre_merge_parent_commit"], "c" * 40)
        self.assertEqual(scored["base_commit_full"], "a" * 40)
        # Body has "status", "github", "possible" — must NOT trigger TEST_EVIDENCE_RE (+4 bonus)!
        self.assertEqual(scored["subscores"]["testability"], 4)

        # Now include a real latency unit with numeric prefix ("12.5 ms") -> triggers +4 bonus.
        pr_with_metric = _sample_pr(
            body="Observed 12.5 ms reduction in step overhead.",
            files=["verl/trainer/ppo/trainer.py"],
        )
        scored_metric = miner.score_pr("volcengine/verl", "L4: Distributed Training & RL", pr_with_metric)
        assert scored_metric is not None
        self.assertEqual(scored_metric["subscores"]["testability"], 8)

    def test_disqualifies_amd_gfx_rubin_and_bazel_ci_titles(self):
        for bad_title in (
            "Add Blackwell SM100 FP8 kernel",
            "Support Rubin R200 attention",
            "Fix ROCm gfx942 memory layout",
            "build(bazel): bump rules_python",
            "[UI] Adjust button padding",
        ):
            with self.subTest(title=bad_title):
                self.assertIsNone(miner.score_pr("sgl-project/sglang", "L5: Inference & Serving", _sample_pr(title=bad_title)))

    def test_graphql_cursor_pagination_fetches_multiple_pages(self):
        calls = []

        def fake_graphql(query, variables):
            calls.append(dict(variables))
            after = variables.get("after")
            if "repository(" in query:
                if after is None:
                    return {
                        "repository": {
                            "stargazerCount": 9999,
                            "pullRequests": {
                                "pageInfo": {"hasNextPage": True, "endCursor": "CUR_1"},
                                "nodes": [_sample_pr(number=1)],
                            },
                        }
                    }
                return {
                    "repository": {
                        "stargazerCount": 9999,
                        "pullRequests": {
                            "pageInfo": {"hasNextPage": False, "endCursor": None},
                            "nodes": [_sample_pr(number=2)],
                        },
                    }
                }
            return {
                "search": {
                    "pageInfo": {"hasNextPage": False, "endCursor": None},
                    "nodes": [_sample_pr(number=3)],
                }
            }

        result = miner.mine_candidates(
            [{"repo": "volcengine/verl", "track": "L4: Distributed Training & RL"}],
            since="2025-06-01",
            graphql_fn=fake_graphql,
            page_size=1,
            max_pages=3,
            sleep_sec=0.0,
        )
        self.assertEqual(result["schema_version"], "ai_infra_bench_pr_candidates.v1")
        self.assertFalse(result["partial_failure"])
        self.assertEqual(result["total_inspected_prs"], 3)
        self.assertEqual(result["total_qualified_prs"], 3)
        self.assertTrue(any(c.get("after") == "CUR_1" for c in calls))

    def test_strict_mode_fails_on_partial_graphql_errors(self):
        def failing_graphql(query, variables):
            if "search(" in query:
                raise RuntimeError("rate limit exceeded")
            return {
                "repository": {
                    "stargazerCount": 100,
                    "pullRequests": {
                        "pageInfo": {"hasNextPage": False, "endCursor": None},
                        "nodes": [_sample_pr(number=10)],
                    },
                }
            }

        with tempfile.TemporaryDirectory() as raw_tmp:
            tmp = Path(raw_tmp)
            cfg_path = tmp / "repos.json"
            cfg_path.write_text(
                json.dumps({
                    "schema_version": "ai_infra_bench_miner_repos.v1",
                    "default_since": "2025-06-01",
                    "repos": [{"repo": "volcengine/verl", "track": "L4: Distributed Training & RL"}],
                }),
                encoding="utf-8",
            )
            out_path = tmp / "out.json"
            with patch.object(miner, "gh_graphql", side_effect=failing_graphql):
                rc_nonstrict = miner.main(["--config", str(cfg_path), "--output", str(out_path), "--no-sleep"])
                rc_strict = miner.main(["--config", str(cfg_path), "--output", str(out_path), "--no-sleep", "--strict"])
            self.assertEqual(rc_nonstrict, 0)
            self.assertEqual(rc_strict, 1)
            saved = json.loads(out_path.read_text(encoding="utf-8"))
            self.assertTrue(saved["partial_failure"])
            self.assertEqual(saved["total_errors"], 1)


if __name__ == "__main__":
    unittest.main()
