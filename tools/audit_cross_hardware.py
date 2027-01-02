#!/usr/bin/env python3
"""Stdlib-only cross-hardware & cross-core reproducibility auditor for ai-infra-bench.

Scans tasks under `tasks/`, runs Gate CR-7 checks (reusing
`.github/scripts/check_verifier_anti_patterns.py`), classifies every task into
Tiers 1-4, and prints a Markdown or JSON report.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import re
import sys
import tomllib
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = REPO_ROOT / ".github" / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import check_verifier_anti_patterns as gate3  # noqa: E402

SCHEMA_VERSION = "ai_infra_bench.cross_hardware_audit.v1"

TIER_LABELS: dict[int, str] = {
    1: "Tier 1: Hardware-Invariant",
    2: "Tier 2: Self-Anchored Wall-Clock",
    3: "Tier 3: Hardware-Bound Contract",
    4: "Tier 4: Needs Remediation",
}

TIMING_REF_RE = re.compile(
    r"(?:perf_counter|monotonic|process_time|time\.time\s*\(|run_timed_rounds|"
    r"compute_timing_stats|measure_with_drift_gate|HardwareAnchor|elapsed_time)",
    re.IGNORECASE,
)


def _read_json(path: Path) -> dict[str, Any]:
    if not path.is_file():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}
    return data if isinstance(data, dict) else {}


def _read_toml(path: Path) -> dict[str, Any]:
    if not path.is_file():
        return {}
    try:
        data = tomllib.loads(path.read_text(encoding="utf-8"))
    except (OSError, tomllib.TOMLDecodeError):
        return {}
    return data if isinstance(data, dict) else {}


def _has_timing_signal(task_dir: Path) -> bool:
    tests_dir = task_dir / "tests"
    if not tests_dir.is_dir():
        return False
    for path in sorted(tests_dir.rglob("*")):
        if not path.is_file() or path.is_symlink():
            continue
        if path.suffix not in {".py", ".sh", ".cpp", ".cc", ".cu", ".h", ".hpp", ".rs"}:
            continue
        try:
            raw = path.read_text(encoding="utf-8", errors="ignore")
        except OSError:
            continue
        code = gate3._strip_code_comments(path.as_posix(), raw)
        if TIMING_REF_RE.search(code):
            return True
    return False


def _format_contract(contract: dict[str, Any]) -> str:
    if not contract:
        return "none"
    parts: list[str] = []
    if contract.get("hardware_bound") is True:
        parts.append("bound")
    if isinstance(contract.get("min_cpus"), int):
        parts.append(f"min_cpus={contract['min_cpus']}")
    if contract.get("arch"):
        parts.append("arch=" + ",".join(str(x) for x in contract["arch"]))
    if contract.get("required_isa"):
        parts.append("isa=" + ",".join(str(x) for x in contract["required_isa"]))
    if contract.get("pin_single_core") is True:
        parts.append("pin1")
    return ", ".join(parts) if parts else "declared(portable)"


def _classify_task(
    *,
    gpus: int,
    task_type: str,
    contract: dict[str, Any],
    cr7_findings: list[dict[str, Any]],
    has_timing: bool,
) -> tuple[int, str]:
    min_cpus = contract.get("min_cpus")
    is_contract_bound = (
        contract.get("hardware_bound") is True
        or bool(contract.get("required_isa"))
        or (type(min_cpus) is int and min_cpus > 4)
    )
    if gpus >= 1:
        return 3, f"requires {gpus} GPU(s)"
    if is_contract_bound:
        reason = str(contract.get("reason") or "declared hardware_contract").strip()
        return 3, reason
    if cr7_findings:
        rules = sorted({str(f["rule"]) for f in cr7_findings})
        return 4, "unresolved CR-7: " + ", ".join(rules)
    if task_type == "performance" or has_timing:
        return 2, "timed CPU task without CR-7 warnings"
    return 1, "deterministic/invariant CPU grading"


def audit_tasks(
    repo_root: Path = REPO_ROOT,
    *,
    tasks: list[str] | None = None,
) -> dict[str, Any]:
    tasks_root = repo_root / "tasks"
    if tasks:
        task_dirs = [tasks_root / slug for slug in tasks]
    elif tasks_root.is_dir():
        task_dirs = sorted(
            p for p in tasks_root.iterdir() if p.is_dir() and (p / "task.toml").is_file()
        )
    else:
        task_dirs = []

    records: list[dict[str, Any]] = []
    tier_counts: dict[str, int] = {str(t): 0 for t in (1, 2, 3, 4)}
    rule_counts: dict[str, int] = {}

    for task_dir in task_dirs:
        if not task_dir.is_dir() or not (task_dir / "task.toml").is_file():
            raise FileNotFoundError(f"Task directory not found: {task_dir}")
        cfg = _read_toml(task_dir / "task.toml")
        manifest = _read_json(task_dir / "validation" / "ci-cases.json")
        gpus = int(cfg.get("environment", {}).get("gpus", 0) or 0)
        task_type = str(cfg.get("metadata", {}).get("task_type", "bugfix") or "bugfix")
        reward_type = str(manifest.get("reward_type", "binary") or "binary")
        contract = cfg.get("hardware_contract")
        contract_dict = contract if isinstance(contract, dict) else {}

        all_findings = gate3.check_task(
            task_dir, repo_root=repo_root, severity="warning", strict_cr7=False
        )
        cr7_findings = [
            {
                "rule": f.rule,
                "severity": f.severity,
                "path": f.path,
                "line": f.line,
                "message": f.message,
            }
            for f in all_findings
            if f.rule in gate3.CR7_RULES
        ]
        for f in cr7_findings:
            r = str(f["rule"])
            rule_counts[r] = rule_counts.get(r, 0) + 1

        has_timing = _has_timing_signal(task_dir)
        tier, note = _classify_task(
            gpus=gpus,
            task_type=task_type,
            contract=contract_dict,
            cr7_findings=cr7_findings,
            has_timing=has_timing,
        )
        tier_counts[str(tier)] += 1
        records.append(
            {
                "task": task_dir.name,
                "gpus": gpus,
                "task_type": task_type,
                "reward_type": reward_type,
                "has_timing": has_timing,
                "hardware_contract": contract_dict,
                "tier": tier,
                "tier_label": TIER_LABELS[tier],
                "cr7_finding_count": len(cr7_findings),
                "cr7_findings": cr7_findings,
                "note": note,
            }
        )

    return {
        "schema_version": SCHEMA_VERSION,
        "summary": {
            "total_tasks": len(records),
            "tier_counts": tier_counts,
            "cr7_total_findings": sum(rule_counts.values()),
            "cr7_by_rule": dict(sorted(rule_counts.items())),
        },
        "tasks": records,
    }


def render_markdown(report: dict[str, Any]) -> str:
    summary = report["summary"]
    tc = summary["tier_counts"]
    lines = [
        "# Cross-Hardware Reproducibility Audit",
        "",
        (
            f"- Total tasks: `{summary['total_tasks']}` | "
            f"Tier 1: `{tc['1']}` | Tier 2: `{tc['2']}` | "
            f"Tier 3: `{tc['3']}` | Tier 4: `{tc['4']}`"
        ),
        (
            f"- Gate CR-7 findings: `{summary['cr7_total_findings']}` "
            f"({', '.join(f'`{k}`: {v}' for k, v in summary['cr7_by_rule'].items()) or 'none'})"
        ),
        "",
        "| Task | GPUs | Type | Reward | Contract | Tier | CR-7 | Notes |",
        "|---|---:|---|---|---|---:|---:|---|",
    ]
    for rec in report["tasks"]:
        contract_str = _format_contract(rec["hardware_contract"]).replace("|", "\\|")
        note = str(rec["note"]).replace("|", "\\|")
        lines.append(
            f"| `{rec['task']}` | {rec['gpus']} | {rec['task_type']} | "
            f"{rec['reward_type']} | {contract_str} | {rec['tier']} | "
            f"{rec['cr7_finding_count']} | {note} |"
        )
    lines.append("")
    return "\n".join(lines)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-root", type=Path, default=REPO_ROOT)
    parser.add_argument("--format", choices=("markdown", "json"), default="markdown")
    parser.add_argument("--task", action="append", dest="tasks", help="Specific task slug(s) to audit")
    parser.add_argument(
        "--fail-on-tier4",
        action="store_true",
        help="Exit with code 1 if any audited task is classified as Tier 4",
    )
    parser.add_argument(
        "--fail-on-cr7",
        action="store_true",
        help="Exit with code 1 if any Gate CR-7 finding is emitted",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    report = audit_tasks(args.repo_root.resolve(), tasks=args.tasks)
    if args.format == "json":
        print(json.dumps(report, indent=2))
    else:
        print(render_markdown(report), end="")

    if args.fail_on_tier4 and report["summary"]["tier_counts"]["4"] > 0:
        return 1
    if args.fail_on_cr7 and report["summary"]["cr7_total_findings"] > 0:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
