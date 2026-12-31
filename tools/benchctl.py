#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Run AI Infra Bench developer tools from one local entry point."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import platform
import re
import runpy
import shlex
import shutil
import subprocess
import sys

REPO_ROOT = Path(__file__).resolve().parents[1]
TASK_CI = ".github/scripts/task_ci.py"
NORMALIZERS = (
    "tools/normalize_task_configs.py",
    "tools/sync_collect_hooks.py",
    "tools/normalize_image_manifests.py",
)
TOOLS = {
    "audit": (".agents/skills/ai-infra-bench-task-review/scripts/audit_task_artifacts.py", "Audit task artifacts"),
    "cutoff": ("tools/check_dependency_cutoff.py", "Check dependency cutoffs"),
    "local-validate": ("tools/local_task_validation.py", "Validate cases using local Harbor"),
    "rollout": ("tools/local_agent_rollout.sh", "Run an agent rollout"),
    "hack-screen": ("tools/rollout_hack_screen.py", "Screen saved rollouts"),
    "receipt": ("tools/eval_receipt.py", "Work with evaluation receipts"),
    "mine": ("tools/mine_pr_candidates.py", "Mine upstream PR candidates"),
}


def script_command(script: str, *args: str) -> list[str]:
    interpreter = [sys.executable, "-B"] if script.endswith(".py") else ["bash"]
    return [*interpreter, str(REPO_ROOT / script), *args]


def probe(command: list[str], *, offline: bool = False) -> dict:
    try:
        result = subprocess.run(
            command, cwd=REPO_ROOT, capture_output=True, text=True, timeout=15,
            env=os.environ | {"UV_OFFLINE": "1"} if offline else None,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        return {"ok": False, "detail": str(exc)}
    output = (result.stdout.strip() or result.stderr.strip()).splitlines()
    return {"ok": result.returncode == 0, "detail": output[-1] if output else f"exit {result.returncode}"}


def harbor_status() -> dict:
    try:
        command = shlex.split(os.environ.get("HARBOR_BIN", ""))
    except ValueError as exc:
        return {"ok": False, "detail": str(exc), "version": None, "compatibility": "unavailable"}
    if not command:
        if shutil.which("harbor"):
            command = ["harbor"]
        else:
            version = os.environ.get("HARBOR_VERSION", "0.22.0")
            command = ["uvx", "--offline", "--from", f"harbor=={version}", "harbor"]
    result = probe([*command, "--version"], offline=True)
    match = re.search(r"\b(\d+)\.(\d+)\.(\d+)\b", result["detail"]) if result["ok"] else None
    if match is None:
        return {**result, "ok": False, "version": None, "compatibility": "unavailable"}
    version = tuple(map(int, match.groups()))
    if version < (0, 22, 0):
        compatibility = "unsupported"
    elif version < (0, 25, 0):
        compatibility = "legacy verifier log handling"
    else:
        compatibility = "supported"
    return {**result, "ok": compatibility != "unsupported", "version": match[0], "compatibility": compatibility}


def registry_status() -> tuple[dict, dict]:
    overlay = os.environ.get("AI_INFRA_RUNNER_CLASSES_OVERLAY", "").strip() or None
    try:
        task_ci = runpy.run_path(str(REPO_ROOT / TASK_CI))
        projects = {"ok": True, "names": sorted(task_ci["PROJECT_KEYWORDS"]), "detail": ".github/projects.json"}
    except (OSError, ValueError) as exc:
        projects = {"ok": False, "names": [], "detail": str(exc)}
        return projects, {"ok": False, "names": [], "overlay": overlay, "detail": "task registry failed to load"}
    try:
        classes = sorted(task_ci["load_runner_classes"]())
        runners = {"ok": True, "names": classes, "overlay": overlay, "detail": ".github/runner-classes.json"}
    except (OSError, ValueError) as exc:
        runners = {"ok": False, "names": [], "overlay": overlay, "detail": str(exc)}
    return projects, runners


def doctor(json_output: bool) -> int:
    projects, runners = registry_status()
    checks = {
        "python": {"ok": sys.version_info >= (3, 12), "detail": platform.python_version()},
        "docker": probe(["docker", "info", "--format", "{{.ServerVersion}}"]),
        "harbor": harbor_status(),
        "projects": projects,
        "runner_classes": runners,
        "normalizers": {Path(script).stem: probe(script_command(script, "--check")) for script in NORMALIZERS},
        "validation": probe(script_command(TASK_CI, "validate")),
    }
    normalizers = checks["normalizers"]
    statuses = {key: value for key, value in checks.items() if key != "normalizers"} | normalizers
    ok = all(check["ok"] for check in statuses.values())
    if json_output:
        print(json.dumps({"schema_version": "ai_infra_bench_doctor.v1", "ok": ok, "checks": checks}, indent=2))
    else:
        for name, check in statuses.items():
            details = [check["detail"]]
            if "names" in check and check["names"]:
                details.append(", ".join(check["names"]))
            if name == "harbor":
                details.append(check["compatibility"])
            if name == "runner_classes":
                details.append(f"overlay={check['overlay'] or '(none)'}")
            status = "OK" if check["ok"] else "FAIL"
            print(f"{status:4} {name:26} {' | '.join(details)}")
    return 0 if ok else 1


def main(argv: list[str] | None = None) -> int:
    arguments = sys.argv[1:] if argv is None else argv
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    doctor_parser = commands.add_parser("doctor", help="Check local tools and repository contracts")
    doctor_parser.add_argument("--json", action="store_true", help="Emit a machine-readable report")
    commands.add_parser("validate", help="Check task contracts and normalizers")
    commands.add_parser("normalize", help="Apply task, collector, and image manifest normalizers")
    for name, (_, help_text) in TOOLS.items():
        commands.add_parser(name, help=help_text, add_help=False)

    command = parser.parse_args(arguments[:1]).command
    rest = arguments[1:]
    if command in TOOLS:
        script, _ = TOOLS[command]
        return subprocess.call(script_command(script, *rest), cwd=REPO_ROOT)

    options = parser.parse_args(arguments)
    if command == "doctor":
        return doctor(options.json)
    if command == "validate":
        steps = [script_command(TASK_CI, "validate"), *(script_command(path, "--check") for path in NORMALIZERS)]
    else:
        steps = [script_command(path) for path in NORMALIZERS]
    status = 0
    for step in steps:
        result = subprocess.call(step, cwd=REPO_ROOT)
        if result and not status:
            status = result
    return status


if __name__ == "__main__":
    raise SystemExit(main())
