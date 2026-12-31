#!/usr/bin/env python3
"""Local replica of .github/scripts/run_task_validation.sh (no GHCR cache, no x64 hardware-check).

Runs Base, Oracle, and every validation/ci-cases.json control for one task through
the same task_ci.py + Harbor entrypoint that CI uses, and reports reward matches.

Usage:
    python3 tools/local_task_validation.py [--ci-parity] [--harbor-bin CMD] <task-name> <image> [case ...]

Requirements and local pitfalls:
- Python >= 3.11 (task_ci.py uses tomllib); Harbor is fetched with `uvx --from harbor==<ver>`
  unless `--harbor-bin` or `HARBOR_BIN` is specified.
- `--ci-parity` applies the same resource enforcement flags as CI (`--cpus limit --memory limit`,
  plus `--override-cpus 4` for CPU tasks).
- Harbor's no-network mode builds an egress sidecar with `docker buildx`; the CLI
  plugin must be installed (~/.docker/cli-plugins/docker-buildx).
- colima shares only $HOME with containers, so job and case directories default to
  ~/ai-infra-scratch/. Override with AI_INFRA_SCRATCH.
- AI_INFRA_MATRIX_JOBS=N runs N cases at once (about 3 GB per case; keep N small and do not
  overlap a matrix with a real-agent rollout).
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import sys
import tempfile
import time
import tomllib

REPO = Path(__file__).resolve().parents[1]
SCRATCH = Path(os.environ.get("AI_INFRA_SCRATCH", Path.home() / "ai-infra-scratch"))
HARBOR_VERSION = os.environ.get("HARBOR_VERSION", "0.22.0")
CI = REPO / ".github/scripts/task_ci.py"
PY = sys.executable


def resolve_harbor_command(harbor_bin: str | None = None, harbor_version: str | None = None) -> list[str]:
    selected = harbor_bin if harbor_bin is not None else os.environ.get("HARBOR_BIN", "").strip()
    if selected:
        parts = shlex.split(selected)
        if not parts:
            raise ValueError("--harbor-bin must not be empty")
        return parts
    version = harbor_version or HARBOR_VERSION
    return ["uvx", "--from", f"harbor=={version}", "harbor"]


def task_gpu_count(task_name: str, repo_root: Path = REPO) -> int:
    task_toml = repo_root / "tasks" / task_name / "task.toml"
    data = tomllib.loads(task_toml.read_text(encoding="utf-8"))
    return int(data.get("environment", {}).get("gpus", 0) or 0)


def build_harbor_run_args(
    harbor_cmd: list[str],
    *,
    case_dir: Path,
    agent: str,
    jobs_dir: Path,
    job_name: str,
    ci_parity: bool,
    gpu_count: int,
) -> list[str]:
    resource_args = ["--cpus", "ignore", "--memory", "ignore"]
    if ci_parity:
        resource_args = ["--cpus", "limit", "--memory", "limit"]
        if gpu_count == 0:
            resource_args += ["--override-cpus", "4"]
    return [
        *harbor_cmd,
        "run",
        "--path",
        str(case_dir),
        "--agent",
        agent,
        "--env",
        "docker",
        "--jobs-dir",
        str(jobs_dir),
        "--job-name",
        job_name,
        "--n-concurrent",
        "1",
        *resource_args,
        "--delete",
        "--yes",
    ]


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument(
        "--ci-parity",
        action="store_true",
        help="Apply CI resource limits (--cpus limit --memory limit, plus --override-cpus 4 for CPU tasks)",
    )
    parser.add_argument(
        "--harbor-bin",
        default=None,
        help="Explicit Harbor CLI command or binary path (e.g. '<path/to/harbor>' or 'uvx --from harbor==0.22.0 harbor')",
    )
    parser.add_argument("task", help="Task slug under tasks/")
    parser.add_argument("image", help="Local Docker image tag or immutable sha256 image ID")
    parser.add_argument("cases", nargs="*", help="Optional subset of case names to run")
    return parser


def ci(*args: str) -> str:
    return subprocess.run(
        [PY, str(CI), *args], cwd=REPO, check=True, text=True, capture_output=True
    ).stdout.strip()


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    task = args.task
    image = args.image
    wanted = args.cases
    harbor_cmd = resolve_harbor_command(args.harbor_bin)
    gpu_count = task_gpu_count(task)

    jobs = SCRATCH / "harbor-jobs" / task
    (SCRATCH / "cases").mkdir(parents=True, exist_ok=True)
    jobs.mkdir(parents=True, exist_ok=True)
    print(ci("validate", task))
    print(ci("image-check", "--task", task, "--image", image))
    # Host checks (docker VM clock, platform notes): see tools/local_preflight.sh.
    preflight = subprocess.run(["bash", str(REPO / "tools/local_preflight.sh"), image], check=False)
    if preflight.returncode == 3:
        print("preflight: refusing to run a matrix on an unreliable docker VM clock", file=sys.stderr)
        return 3
    cases = json.loads(ci("cases", "--task", task))
    case_meta = {c["name"]: c for c in cases}
    expected = {c["name"]: c["expected_reward"] for c in cases}
    names = wanted or [c["name"] for c in cases]
    parallel = max(1, int(os.environ.get("AI_INFRA_MATRIX_JOBS", "1")))

    def run_case(name: str) -> tuple[str, int, bool, int]:
        case_dir = Path(tempfile.mkdtemp(prefix="ai-infra-case.", dir=str(SCRATCH / "cases")))
        agent = ci(
            "prepare-case",
            "--task",
            task,
            "--image",
            image,
            "--case",
            name,
            "--output",
            str(case_dir),
        )
        job = f"{task}--{name}"
        shutil.rmtree(jobs / job, ignore_errors=True)
        print(
            f"=============== {job} agent={agent} expected={expected[name]} ci_parity={args.ci_parity}",
            flush=True,
        )
        start = time.time()
        cmd = build_harbor_run_args(
            harbor_cmd,
            case_dir=case_dir,
            agent=agent,
            jobs_dir=jobs,
            job_name=job,
            ci_parity=args.ci_parity,
            gpu_count=gpu_count,
        )
        with open(jobs / f"{job}.harbor.log", "w") as log:
            run = subprocess.run(
                cmd,
                stdout=log,
                stderr=subprocess.STDOUT,
                check=False,
            )
        elapsed = int(time.time() - start)
        check_cmd = [
            PY,
            str(CI),
            "check-result",
            "--result",
            str(jobs / job / "result.json"),
            "--expected-reward",
            str(expected[name]),
        ]
        reward_type = case_meta[name].get("reward_type", "binary")
        if reward_type in ("float", "rubric"):
            check_cmd += ["--reward-type", reward_type]
            if "reward_tolerance" in case_meta[name]:
                check_cmd += ["--reward-tolerance", str(case_meta[name]["reward_tolerance"])]
        check = subprocess.run(
            check_cmd,
            cwd=REPO,
            text=True,
            capture_output=True,
            check=False,
        )
        ok = check.returncode == 0
        print(
            f"RESULT {name}: {'OK' if ok else 'MISMATCH'} expected={expected[name]} "
            f"harbor_exit={run.returncode} elapsed={elapsed}s\n"
            f"{check.stdout.strip()[-400:]}{check.stderr.strip()[-400:]}",
            flush=True,
        )
        shutil.rmtree(case_dir, ignore_errors=True)
        return (name, expected[name], ok, elapsed)

    with ThreadPoolExecutor(max_workers=parallel) as pool:
        outcomes = list(pool.map(run_case, names))
    print("SUMMARY")
    for name, exp, ok, elapsed in outcomes:
        print(f"  {name:48s} expected={exp} {'OK' if ok else 'MISMATCH'} {elapsed}s")
    return 0 if all(o[2] for o in outcomes) else 1


if __name__ == "__main__":
    raise SystemExit(main())
