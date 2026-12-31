#!/usr/bin/env python3
"""Unprivileged (uid=65534) executor for trusted native compile/archive/link plan."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
from pathlib import Path
import subprocess
import sys


def _run_cmd(argv: list[str], cwd: str, label: str) -> None:
    proc = subprocess.run(
        argv,
        cwd=cwd,
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        raise RuntimeError(
            f"{label} failed (rc={proc.returncode}):\n"
            f"CMD: {' '.join(argv)}\n"
            f"STDOUT:\n{proc.stdout[-2000:]}\n"
            f"STDERR:\n{proc.stderr[-3000:]}"
        )


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--plan", required=True)
    args = ap.parse_args()

    plan = json.loads(Path(args.plan).read_text(encoding="utf-8"))
    build_dir = plan["build_dir"]
    max_workers = max(1, int(plan.get("max_workers", 4)))
    compile_tasks = plan["compile_tasks"]

    for task in compile_tasks:
        Path(task["output"]).parent.mkdir(parents=True, exist_ok=True)

    if compile_tasks:
        with ThreadPoolExecutor(max_workers=max_workers) as pool:
            futs = {
                pool.submit(_run_cmd, task["argv"], build_dir, f"compile {task['source']}"): task["source"]
                for task in compile_tasks
            }
            for fut in as_completed(futs):
                fut.result()

    for step in plan.get("post_steps", []):
        _run_cmd(step["argv"], build_dir, step["label"])

    print(f"build_candidate: compiled={len(compile_tasks)} post_steps={len(plan.get('post_steps', []))}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
