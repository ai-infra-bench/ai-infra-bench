#!/usr/bin/env python3
"""Read-only multi-repo AI-infra PR candidate miner and Harbor/H20-3e feasibility scorer.

Queries GitHub GraphQL via `gh api graphql` with cursor pagination, scores merged PRs for
offline Harbor task suitability, captures both `base_commit` (`baseRefOid`) and
`pre_merge_parent_commit` (`mergeCommit.parents.nodes[0].oid`), and emits a versioned
`ai_infra_bench_pr_candidates.v1` JSON report.
"""

from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import re
import subprocess
import sys
import time
from typing import Any, Callable

TOOLS_DIR = Path(__file__).resolve().parent
DEFAULT_CONFIG_PATH = TOOLS_DIR / "miner_repos.default.json"
OUTPUT_SCHEMA_VERSION = "ai_infra_bench_pr_candidates.v1"
CONFIG_SCHEMA_VERSION = "ai_infra_bench_miner_repos.v1"

RECENT_QUERY = """
query($owner: String!, $name: String!, $first: Int!, $after: String) {
  repository(owner: $owner, name: $name) {
    stargazerCount
    pullRequests(states: MERGED, first: $first, after: $after, orderBy: {field: UPDATED_AT, direction: DESC}) {
      pageInfo {
        hasNextPage
        endCursor
      }
      nodes {
        number
        title
        url
        mergedAt
        baseRefOid
        mergeCommit {
          oid
          parents(first: 2) {
            nodes {
              oid
            }
          }
        }
        additions
        deletions
        changedFiles
        comments { totalCount }
        reviews { totalCount }
        labels(first: 10) { nodes { name } }
        files(first: 25) { nodes { path additions deletions } }
        bodyText
      }
    }
  }
}
"""

SEARCH_QUERY = """
query($q: String!, $first: Int!, $after: String) {
  search(query: $q, type: ISSUE, first: $first, after: $after) {
    pageInfo {
      hasNextPage
      endCursor
    }
    nodes {
      ... on PullRequest {
        number
        title
        url
        mergedAt
        baseRefOid
        mergeCommit {
          oid
          parents(first: 2) {
            nodes {
              oid
            }
          }
        }
        additions
        deletions
        changedFiles
        comments { totalCount }
        reviews { totalCount }
        labels(first: 10) { nodes { name } }
        files(first: 25) { nodes { path additions deletions } }
        bodyText
      }
    }
  }
}
"""

DISQUALIFY_TITLE_RE = re.compile(
    r"^\s*(\[?(docs?|ci|chore|build|style|lint|typo|fmt|format|bump|release|revert|deps?|"
    r"test-only|wip|bazel|ui|css|storybook)\]?[:\s/]|"
    r"bump\s|update\s+version|chore\(|docs\(|ci\(|build\(bazel\)|revert\s+\")",
    re.I,
)

# Excludes unreachable accelerators (Blackwell/Rubin/AMD gfx/ROCm/TPU/NPU) and cluster/UI-only PRs
# without falsely disqualifying generic words like metal/hip/8x/aarch64.
UNREACHABLE_HW_RE = re.compile(
    r"\b(blackwell|rubin|r100|r200|sm100|sm_100|sm103|sm120|b200|gb200|b100|"
    r"rocm|hipcc|mi300x?|mi250x?|mi325x?|mi350x?|gfx9\d+|gfx11\d+|amd\s+gpu|"
    r"tpu|ascend|npu|cann|xpu|intel\s+gpu|habana|gaudi|hpu|sycl|musa|"
    r"mac\s*os\s+only|windows\s+only|win32\s+only|multi-node|multinode|slurm|kubernetes|k8s|helm)\b",
    re.I,
)

GPU_SIGNAL_RE = re.compile(
    r"\b(cuda|triton|cutlass|cublas|cudnn|ptx|warp|shared\s*memory|sm90|sm_90|hopper|fp8|bf16|int8|"
    r"kernel|flashattn|flash_attn|flashinfer|moe|gemm|bmm|cuda\s*graph|nccl|gpu|vram|tensor\s*core|block_sparse)\b",
    re.I,
)

SM90_BONUS_RE = re.compile(
    r"\b(sm90|sm_90|hopper|fp8|wgmma|tma|cutlass|deepgemm|e4m3|e5m2|blockwise)\b",
    re.I,
)

PERF_RE = re.compile(
    r"\b(perf|speedup|faster|latency|throughput|memory\s+usage|peak\s+memory|vram|overhead|bandwidth|"
    r"optimi[zs]e|batch\s*scal|zero[- ]copy|alloc|oom|%\s*faster|\d+\.?\d*x\s*(faster|speedup))\b",
    re.I,
)

BUG_RE = re.compile(
    r"\b(fix|bug|race|deadlock|leak|crash|hang|corrupt|nan|inf|overflow|underflow|mismatch|"
    r"incorrect|wrong|accounting|evict|stale|drop|abort|timeout|regression|segfault|panic)\b",
    re.I,
)

DEPTH_KW_RE = re.compile(
    r"\b(race|deadlock|leak|oom|nan|corrupt|accounting|evict|async|overflow|hang|crash|"
    r"batch|fp8|warp|shared\s*memory|quant|checkpoint|reshard|rollback|compaction|stream|"
    r"prefix\s*cache|radix|speculative|chunked\s*prefill|disagg|refcount|in-flight|lifecycle|"
    r"zero[- ]copy|ring\s*buffer|state\s*machine|determinist|invariance|offload|supervisor)\b",
    re.I,
)

TEST_EVIDENCE_RE = re.compile(
    r"\b(reproduc\w*|benchmark\w*|pytest|unittest|cargo\s+test|vitest|assert)\b|"
    r"\b\d+(?:\.\d+)?\s*(?:us|µs|ms|gb|mib)\b",
    re.I,
)

CODE_EXT_RE = re.compile(
    r"\.(py|cu|cuh|c|cc|cpp|cxx|h|hpp|inl|rs|ts|tsx|js|mjs|go|mlir|td)$", re.I
)
UI_OR_CI_ONLY_PATH_RE = re.compile(
    r"(^|/)(\.github|docs|frontend|web|ui|bazel)/|\.(css|scss|html|svg|png|jpg|bzl|bazel)$|BUILD(\.bazel)?$",
    re.I,
)
TEST_PATH_RE = re.compile(
    r"(^|/)(tests?|testing|benchmarks?|bench)/|(_test\.|\.test\.|test_[^/]+\.py$)", re.I
)
EXTERNAL_NET_RISK_RE = re.compile(
    r"\b(rdma|infiniband|ibverbs|etcd|s3://|gcs|huggingface\.co|openai\s+api\s+key|anthropic\s+api\s+key|"
    r"distributed\s+cluster|ray\s+cluster|70b|235b|405b|671b|deepseek-r1|llama-3.*70b)\b",
    re.I,
)
MULTI_GPU_RE = re.compile(
    r"\b(tp\s*[>=]\s*2|pp\s*[>=]\s*2|ep\s*[>=]\s*2|dp\s*[>=]\s*2|tensor\s+parallel|pipeline\s+parallel|"
    r"expert\s+parallel|allreduce|allgather|all2all|all_to_all|nccl|2\s*gpu|4\s*gpu|multi[- ]gpu|world_size\s*>\s*1)\b",
    re.I,
)


def load_repo_config(path: Path) -> dict[str, Any]:
    data = json.loads(path.read_text(encoding="utf-8"))
    if data.get("schema_version") != CONFIG_SCHEMA_VERSION:
        raise ValueError(
            f"{path}: unsupported schema_version {data.get('schema_version')!r}, expected {CONFIG_SCHEMA_VERSION!r}"
        )
    repos = data.get("repos")
    if not isinstance(repos, list) or not repos:
        raise ValueError(f"{path}: repos must be a non-empty list")
    for entry in repos:
        if (
            not isinstance(entry, dict)
            or not isinstance(entry.get("repo"), str)
            or "/" not in entry["repo"]
            or not isinstance(entry.get("track"), str)
        ):
            raise ValueError(f"{path}: invalid repo entry {entry!r}")
    return data


def gh_graphql(query: str, variables: dict[str, Any]) -> dict[str, Any]:
    cmd = ["gh", "api", "graphql", "-f", f"query={query}"]
    for key, val in variables.items():
        if val is None:
            continue
        if isinstance(val, int):
            cmd.extend(["-F", f"{key}={val}"])
        else:
            cmd.extend(["-f", f"{key}={val}"])
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        raise RuntimeError(f"gh api graphql failed (rc={proc.returncode}): {proc.stderr.strip()}")
    data = json.loads(proc.stdout)
    if "errors" in data and not data.get("data"):
        raise RuntimeError(f"GraphQL error: {data['errors']}")
    return data["data"]


def extract_pre_merge_parent_commit(pr: dict[str, Any]) -> str | None:
    merge_commit = pr.get("mergeCommit") or {}
    parents = (merge_commit.get("parents") or {}).get("nodes") or []
    if parents and isinstance(parents[0], dict) and isinstance(parents[0].get("oid"), str):
        return parents[0]["oid"]
    return None


def score_pr(repo: str, track: str, pr: dict[str, Any]) -> dict[str, Any] | None:
    title = (pr.get("title") or "").strip()
    body = (pr.get("bodyText") or "")[:3000]
    text = f"{title}\n{body}"
    merged_at = pr.get("mergedAt") or ""
    base_ref_oid = pr.get("baseRefOid") or ""
    if not merged_at or not base_ref_oid:
        return None

    if DISQUALIFY_TITLE_RE.search(title):
        return None
    if UNREACHABLE_HW_RE.search(title):
        return None

    additions = pr.get("additions") or 0
    deletions = pr.get("deletions") or 0
    total_loc = additions + deletions
    changed_files = pr.get("changedFiles") or 0
    comments = (pr.get("comments") or {}).get("totalCount") or 0
    reviews = (pr.get("reviews") or {}).get("totalCount") or 0
    engagement = comments + reviews

    if changed_files == 0 or changed_files > 20 or total_loc > 1800:
        return None
    if total_loc < 10 and engagement < 5:
        return None

    files = [f.get("path", "") for f in ((pr.get("files") or {}).get("nodes") or [])]
    code_files = [
        p for p in files
        if CODE_EXT_RE.search(p) and not TEST_PATH_RE.search(p) and not UI_OR_CI_ONLY_PATH_RE.search(p)
    ]
    test_files = [p for p in files if TEST_PATH_RE.search(p)]
    if not code_files:
        return None

    if len(UNREACHABLE_HW_RE.findall(body)) >= 3:
        return None

    labels = [l.get("name", "").lower() for l in ((pr.get("labels") or {}).get("nodes") or [])]
    label_str = " ".join(labels)
    if PERF_RE.search(title) or "perf" in label_str or "performance" in label_str:
        task_type = "performance"
    elif BUG_RE.search(title) or "bug" in label_str:
        task_type = "bugfix"
    else:
        task_type = "feature"

    cuda_files = [p for p in code_files if re.search(r"\.(cu|cuh)$|triton|kernel|csrc/", p, re.I)]
    track_id = track.partition(":")[0].strip()
    is_kernel_or_compiler = track_id in ("L1", "L2", "GPU Kernel / Compiler")
    is_gpu = bool(cuda_files) or is_kernel_or_compiler or bool(GPU_SIGNAL_RE.search(title))
    is_multi_gpu = bool(MULTI_GPU_RE.search(title)) or len(MULTI_GPU_RE.findall(body)) >= 2
    is_sm90 = bool(SM90_BONUS_RE.search(text))

    if is_multi_gpu and is_gpu:
        hw_profile = "Multi-GPU (check 1-GPU mock)"
    elif is_gpu:
        hw_profile = "1x H20-3e (SM90)" if is_sm90 else "1x GPU (H20-3e)"
    else:
        hw_profile = "CPU-only"

    depth_hits = set(m.group(0).lower() for m in DEPTH_KW_RE.finditer(text))
    s_depth = min(15.0, len(depth_hits) * 4.0) + min(15.0, engagement * 1.5)

    s_test = 16 if test_files else 4
    if len(test_files) >= 2:
        s_test += 5
    if TEST_EVIDENCE_RE.search(body):
        s_test += 4
    s_test = min(25, s_test)

    if 1 <= changed_files <= 10 and 20 <= total_loc <= 650:
        s_scope = 20
    elif 1 <= changed_files <= 15 and 12 <= total_loc <= 1000:
        s_scope = 14
    else:
        s_scope = 8

    risks: list[str] = []
    s_fit = 15
    if is_multi_gpu:
        s_fit -= 6
        risks.append("multi-gpu-needs-single-gpu-or-mock")
    if EXTERNAL_NET_RISK_RE.search(text):
        s_fit -= 5
        risks.append("external-infra-or-large-weights")
    if task_type == "performance" and is_gpu:
        risks.append("calibrate-sm90-perf-threshold")
    if not test_files:
        risks.append("no-pr-tests-write-from-scratch")
    if is_sm90 and is_gpu:
        s_fit = min(15, s_fit + 3)
    s_fit = max(0, s_fit)

    s_novel = 7
    if is_kernel_or_compiler or track_id in ("L3", "L4", "Training / RL", "KV / Storage"):
        s_novel = 9
    if is_sm90 and is_kernel_or_compiler:
        s_novel = 10
    if task_type == "performance":
        s_novel = min(10, s_novel + 1)

    total_score = round(s_depth + s_test + s_scope + s_fit + s_novel, 1)
    merge_commit_oid = (pr.get("mergeCommit") or {}).get("oid")
    pre_merge_parent = extract_pre_merge_parent_commit(pr)

    return {
        "repo": repo,
        "track": track,
        "number": pr["number"],
        "title": title,
        "url": pr["url"],
        "merged_at": merged_at[:10],
        "base_commit": base_ref_oid[:10],
        "base_commit_full": base_ref_oid,
        "merge_commit": merge_commit_oid,
        "pre_merge_parent_commit": pre_merge_parent,
        "task_type": task_type,
        "hw_profile": hw_profile,
        "sm90_relevant": is_sm90,
        "changed_files": changed_files,
        "additions": additions,
        "deletions": deletions,
        "code_files_count": len(code_files),
        "test_files_count": len(test_files),
        "sample_code_files": code_files[:5],
        "comments": comments,
        "reviews": reviews,
        "labels": labels[:6],
        "depth_signals": sorted(depth_hits)[:6],
        "risks": risks,
        "score": total_score,
        "subscores": {
            "depth": round(s_depth, 1),
            "testability": s_test,
            "scope": s_scope,
            "h20_fit": s_fit,
            "novelty": s_novel,
        },
    }


def fetch_paginated_recent(
    owner: str,
    name: str,
    *,
    graphql_fn: Callable[[str, dict[str, Any]], dict[str, Any]],
    page_size: int = 50,
    max_pages: int = 2,
) -> tuple[int, list[dict[str, Any]]]:
    stars = 0
    nodes: list[dict[str, Any]] = []
    cursor: str | None = None
    for _ in range(max_pages):
        data = graphql_fn(RECENT_QUERY, {"owner": owner, "name": name, "first": page_size, "after": cursor})
        repo_obj = data.get("repository") or {}
        stars = repo_obj.get("stargazerCount") or stars
        pr_conn = repo_obj.get("pullRequests") or {}
        for node in pr_conn.get("nodes") or []:
            if node and node.get("number"):
                nodes.append(node)
        page_info = pr_conn.get("pageInfo") or {}
        if not page_info.get("hasNextPage") or not page_info.get("endCursor"):
            break
        cursor = page_info["endCursor"]
    return stars, nodes


def fetch_paginated_search(
    search_query: str,
    *,
    graphql_fn: Callable[[str, dict[str, Any]], dict[str, Any]],
    page_size: int = 40,
    max_pages: int = 2,
) -> list[dict[str, Any]]:
    nodes: list[dict[str, Any]] = []
    cursor: str | None = None
    for _ in range(max_pages):
        data = graphql_fn(SEARCH_QUERY, {"q": search_query, "first": page_size, "after": cursor})
        search_conn = data.get("search") or {}
        for node in search_conn.get("nodes") or []:
            if node and node.get("number"):
                nodes.append(node)
        page_info = search_conn.get("pageInfo") or {}
        if not page_info.get("hasNextPage") or not page_info.get("endCursor"):
            break
        cursor = page_info["endCursor"]
    return nodes


def mine_candidates(
    repos: list[dict[str, Any]],
    *,
    since: str,
    graphql_fn: Callable[[str, dict[str, Any]], dict[str, Any]] | None = None,
    page_size: int = 50,
    max_pages: int = 2,
    sleep_sec: float = 0.25,
) -> dict[str, Any]:
    if graphql_fn is None:
        graphql_fn = gh_graphql
    repo_stats: list[dict[str, Any]] = []
    candidates: list[dict[str, Any]] = []
    total_errors = 0

    for entry in repos:
        repo = entry["repo"]
        track = entry["track"]
        owner, name = repo.split("/", 1)
        seen: dict[int, dict[str, Any]] = {}
        stars = 0
        errors: list[str] = []

        try:
            stars, recent_nodes = fetch_paginated_recent(
                owner,
                name,
                graphql_fn=graphql_fn,
                page_size=page_size,
                max_pages=max_pages,
            )
            for node in recent_nodes:
                seen[node["number"]] = node
        except Exception as exc:
            errors.append(f"recent:{exc}")

        try:
            q = f"repo:{repo} is:pr is:merged merged:>={since} comments:>=4 sort:comments-desc"
            search_nodes = fetch_paginated_search(
                q,
                graphql_fn=graphql_fn,
                page_size=min(page_size, 50),
                max_pages=max_pages,
            )
            for node in search_nodes:
                seen[node["number"]] = node
        except Exception as exc:
            errors.append(f"search:{exc}")

        total_errors += len(errors)
        scored = []
        for pr in seen.values():
            item = score_pr(repo, track, pr)
            if item is not None:
                scored.append(item)
        scored.sort(key=lambda x: (-x["score"], -(x["comments"] + x["reviews"]), x["number"]))
        candidates.extend(scored)
        repo_stats.append({
            "repo": repo,
            "track": track,
            "stars": stars,
            "inspected_prs": len(seen),
            "qualified_prs": len(scored),
            "top_score": scored[0]["score"] if scored else 0,
            "errors": errors,
        })
        if sleep_sec > 0:
            time.sleep(sleep_sec)

    candidates.sort(key=lambda x: (-x["score"], -(x["comments"] + x["reviews"]), x["repo"], x["number"]))

    top_balanced: list[dict[str, Any]] = []
    per_repo: Counter[str] = Counter()
    picked_urls: set[str] = set()
    for cand in candidates:
        if per_repo[cand["repo"]] < 4 and len(top_balanced) < 40:
            top_balanced.append(cand)
            per_repo[cand["repo"]] += 1
            picked_urls.add(cand["url"])
    for cand in candidates:
        if len(top_balanced) >= 40:
            break
        if cand["url"] not in picked_urls:
            top_balanced.append(cand)
            picked_urls.add(cand["url"])

    return {
        "schema_version": OUTPUT_SCHEMA_VERSION,
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "since": since,
        "repos_scanned": len(repos),
        "total_inspected_prs": sum(r["inspected_prs"] for r in repo_stats),
        "total_qualified_prs": len(candidates),
        "total_errors": total_errors,
        "partial_failure": total_errors > 0,
        "repo_stats": repo_stats,
        "top_40_balanced": top_balanced,
        "all_qualified_top_120": candidates[:120],
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG_PATH, help="JSON repository list configuration")
    parser.add_argument("--since", default=None, help="Merged-date lower bound YYYY-MM-DD (defaults to config default_since)")
    parser.add_argument("--page-size", type=int, default=50, help="GraphQL page size (default: 50)")
    parser.add_argument("--max-pages", type=int, default=2, help="Maximum GraphQL pages per query (default: 2)")
    parser.add_argument("--output", type=Path, default=None, help="Output JSON file path (prints to stdout if omitted)")
    parser.add_argument("--strict", action="store_true", help="Exit non-zero if any repository query fails")
    parser.add_argument("--no-sleep", action="store_true", help="Disable inter-repository throttle sleep")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.page_size <= 0 or args.max_pages <= 0:
        parser.error("--page-size and --max-pages must be positive integers")

    cfg = load_repo_config(args.config)
    since = args.since or cfg.get("default_since", "2025-06-01")
    if not re.fullmatch(r"\d{4}-\d{2}-\d{2}", since):
        parser.error(f"--since must be YYYY-MM-DD, got {since!r}")

    result = mine_candidates(
        cfg["repos"],
        since=since,
        page_size=args.page_size,
        max_pages=args.max_pages,
        sleep_sec=0.0 if args.no_sleep else 0.25,
    )

    rendered = json.dumps(result, ensure_ascii=False, indent=2) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered, encoding="utf-8")
        print(
            f"Saved {args.output} (inspected={result['total_inspected_prs']}, "
            f"qualified={result['total_qualified_prs']}, errors={result['total_errors']})"
        )
    else:
        sys.stdout.write(rendered)

    if args.strict and result["partial_failure"]:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
