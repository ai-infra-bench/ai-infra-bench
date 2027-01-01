#!/usr/bin/env python3
"""Unprivileged uid=65534 CUDA/C++ builder for _moe_C_stable_libtorch.

Executes only the root-generated compile and link commands from a read-only
build_plan.json (derived strictly from /opt/vllm-trusted/CMakeLists.txt and
trusted compile_commands.json) against the root-owned read-only candidate
snapshot into a clean uid=65534 build directory.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import os
from pathlib import Path
import subprocess
import sys

if not (sys.flags.isolated and sys.flags.no_site):
    raise RuntimeError("build_candidate.py must run under python3 -I -S")
if any(p == "/workspace/vllm" or p.startswith("/workspace/") for p in sys.path):
    raise RuntimeError(f"untrusted workspace path leaked into sys.path: {sys.path}")


def _run_step(label: str, argv: list[str], cwd: str) -> tuple[str, int, str, str]:
    proc = subprocess.run(
        argv,
        cwd=cwd,
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        check=False,
    )
    return label, proc.returncode, proc.stdout, proc.stderr


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", required=True, type=Path)
    args = parser.parse_args(argv)

    if os.getuid() == 0 or os.geteuid() == 0:
        print("refusing to build candidate native code as root", file=sys.stderr)
        return 2

    plan = json.loads(args.plan.read_text(encoding="utf-8"))
    build_dir = str(plan["build_dir"])
    compile_tasks = plan["compile_tasks"]
    link_argv = plan["link_argv"]
    max_workers = max(1, min(int(plan.get("max_workers", 4)), 4))

    for task in compile_tasks:
        out_path = Path(task["output"])
        out_path.parent.mkdir(parents=True, exist_ok=True)

    failures: list[str] = []
    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        futs = [
            pool.submit(_run_step, task["source"], task["argv"], build_dir)
            for task in compile_tasks
        ]
        for fut in as_completed(futs):
            label, rc, out, err = fut.result()
            if rc != 0:
                failures.append(
                    f"COMPILE FAILED [{label}] rc={rc}\nSTDOUT:\n{out[-2000:]}\nSTDERR:\n{err[-2000:]}"
                )
            else:
                print(f"[build] compiled {label}", flush=True)

    if failures:
        for msg in failures:
            print(msg, file=sys.stderr, flush=True)
        return 1

    print("[build] linking _moe_C_stable_libtorch.abi3.so ...", flush=True)
    _, rc, out, err = _run_step("link", link_argv, build_dir)
    if rc != 0:
        print(
            f"LINK FAILED rc={rc}\nSTDOUT:\n{out[-2000:]}\nSTDERR:\n{err[-2000:]}",
            file=sys.stderr,
            flush=True,
        )
        return 1

    print("[build] linked cleanly", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
