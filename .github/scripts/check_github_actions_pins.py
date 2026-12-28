#!/usr/bin/env python3
"""Supply-chain audit for GitHub Actions workflows and Harbor version pins (G1-03).

Uses PyYAML (`yaml.SafeLoader` with strict duplicate-key rejection) to parse every
workflow under `.github/workflows/*.yml` (and `*.yaml`):
  1. Every external `jobs.<id>.uses` (reusable workflow) and `jobs.<id>.steps[*].uses`
     must be pinned to a full 40-char lowercase hex commit SHA (local `./...` exempt;
     `docker://` requires `@sha256:<64-hex>`).
  2. Every `actions/checkout` step (matched case-insensitively) must set boolean
     `with.persist-credentials: false` (duplicate YAML keys rejected).
  3. Every Harbor version declaration (`env.HARBOR_VERSION`, shell `HARBOR_VERSION=...`)
     and every Harbor install (`pip install`, `uv pip install`, `uvx --from`,
     `uv tool install`, including backslash-continued multiline commands) must pin to
     `.github/HARBOR_VERSION`.
  4. Tool defaults in `tools/benchctl.py`, `tools/local_agent_rollout.sh`, and
     `tools/local_task_validation.py` must stay synced with `.github/HARBOR_VERSION`.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
from pathlib import Path
import re
import sys
from typing import Any

try:
    import yaml
except ImportError as exc:  # pragma: no cover - fail closed if PyYAML missing
    raise SystemExit(f"error: PyYAML is required for workflow supply-chain auditing: {exc}")

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_WORKFLOWS_DIR = REPO_ROOT / ".github" / "workflows"
DEFAULT_HARBOR_VERSION_FILE = REPO_ROOT / ".github" / "HARBOR_VERSION"

SHA40_RE = re.compile(r"^[0-9a-f]{40}$")
DOCKER_DIGEST_RE = re.compile(r"^docker://.+@sha256:[0-9a-f]{64}$")
EXTERNAL_USES_RE = re.compile(
    r"^([A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+(?:/[A-Za-z0-9_./-]+)?)@([^\s#]+)$"
)
HARBOR_VERSION_RE = re.compile(r"^[0-9][A-Za-z0-9._+-]*$")

# Shell command patterns (applied after joining `\<newline>` continuations)
SHELL_HARBOR_ASSIGN_RE = re.compile(
    r"(?:^|[;\s&|(])(?:export\s+)?HARBOR_VERSION\s*=\s*['\"]?([^'\"\s;#&|)]+)['\"]?"
)
SHELL_CANONICAL_HARBOR_READ_RE = re.compile(
    r"""(?:^|[;\s&|(])(?:export\s+)?HARBOR_VERSION\s*=\s*["']?\$\(\s*(?:cat\s+\.github/HARBOR_VERSION|tr\s+-d\s+['"]?\[:space:\]['"]?\s*<\s*\.github/HARBOR_VERSION)\s*\)["']?(?=$|[\s;|&)])"""
)
SHELL_HARBOR_PIN_RE = re.compile(r"\bharbor==([0-9][A-Za-z0-9._+-]*)")
SHELL_HARBOR_VAR_REF_RE = re.compile(
    r"""\bharbor==(?:"?\$\{?HARBOR_VERSION\}?"?|'\$\{?HARBOR_VERSION\}?')"""
)
SHELL_HARBOR_INSTALL_CMD_RE = re.compile(
    r"(?:^|[;\n&|])\s*(?:"
    r"(?:python(?:3(?:\.\d+)?)?\s+-m\s+)?pip(?:3)?\s+install\b"
    r"|uv\s+pip\s+install\b"
    r"|uv\s+tool\s+install\b"
    r"|uvx\b[^\n;|&]*--from\b"
    r")([^\n;|&]*)",
    re.IGNORECASE,
)
HARBOR_PKG_TOKEN_RE = re.compile(r"""(?:^|[\s'"=])harbor(?:$|[\s'"\[@=><!~;])""", re.IGNORECASE)

# Repository tool defaults checked against .github/HARBOR_VERSION
TOOL_DEFAULT_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "tools/benchctl.py",
        re.compile(r"""os\.environ\.get\(\s*["']HARBOR_VERSION["']\s*,\s*["']([^"']+)["']\s*\)"""),
    ),
    (
        "tools/local_agent_rollout.sh",
        re.compile(r"""HARBOR_VERSION=\$\{HARBOR_VERSION:-([^}]+)\}"""),
    ),
    (
        "tools/local_task_validation.py",
        re.compile(r"""os\.environ\.get\(\s*["']HARBOR_VERSION["']\s*,\s*["']([^"']+)["']\s*\)"""),
    ),
)


class DuplicateYamlKeyError(ValueError):
    """Raised when a YAML mapping contains duplicate keys."""

    def __init__(self, key: Any, line: int):
        super().__init__(f"duplicate YAML key {key!r} at line {line}")
        self.key = key
        self.line = line


class _UniqueKeySafeLoader(yaml.SafeLoader):
    """YAML SafeLoader that rejects duplicate keys and records line numbers."""


def _construct_mapping_unique(
    loader: _UniqueKeySafeLoader,
    node: yaml.MappingNode,
    deep: bool = False,
) -> dict[Any, Any]:
    mapping: dict[Any, Any] = {}
    for key_node, value_node in node.value:
        key = loader.construct_object(key_node, deep=deep)
        if key in mapping:
            raise DuplicateYamlKeyError(key, key_node.start_mark.line + 1)
        value = loader.construct_object(value_node, deep=deep)
        mapping[key] = value
    return mapping


_UniqueKeySafeLoader.add_constructor(
    yaml.resolver.BaseResolver.DEFAULT_MAPPING_TAG,
    _construct_mapping_unique,
)


@dataclass(frozen=True)
class PinFinding:
    workflow: str
    line: int
    code: str
    message: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "workflow": self.workflow,
            "line": self.line,
            "code": self.code,
            "message": self.message,
        }


def load_harbor_version(path: Path) -> str:
    if not path.is_file():
        raise FileNotFoundError(f"HARBOR_VERSION file not found: {path}")
    version = path.read_text(encoding="utf-8").strip()
    if not version or not HARBOR_VERSION_RE.fullmatch(version):
        raise ValueError(f"invalid HARBOR_VERSION value in {path}: {version!r}")
    return version


def _collapse_shell_continuations(script: str) -> str:
    return re.sub(r"\\\r?\n", " ", script)


def _strip_shell_comments(line: str) -> str:
    # Strip shell comments starting at unquoted `#`
    in_single = False
    in_double = False
    escaped = False
    for idx, ch in enumerate(line):
        if escaped:
            escaped = False
            continue
        if ch == "\\" and not in_single:
            escaped = True
            continue
        if ch == "'" and not in_double:
            in_single = not in_single
        elif ch == '"' and not in_single:
            in_double = not in_double
        elif ch == "#" and not in_single and not in_double:
            if idx == 0 or line[idx - 1].isspace():
                return line[:idx]
    return line


def _check_uses_ref(
    workflow_name: str,
    uses_val: Any,
    *,
    step_obj: dict[str, Any] | None,
    location_hint: str,
    findings: list[PinFinding],
) -> None:
    if not isinstance(uses_val, str) or not uses_val.strip():
        findings.append(
            PinFinding(
                workflow=workflow_name,
                line=1,
                code="UNPINNED_ACTION",
                message=f"{location_hint}: `uses` must be a non-empty string, got {uses_val!r}",
            )
        )
        return

    ref_str = uses_val.strip()
    if ref_str.startswith("./"):
        return

    if ref_str.startswith("docker://"):
        if not DOCKER_DIGEST_RE.fullmatch(ref_str):
            findings.append(
                PinFinding(
                    workflow=workflow_name,
                    line=1,
                    code="UNPINNED_ACTION",
                    message=f"{location_hint}: docker action {ref_str!r} must be pinned to @sha256:<64-hex>",
                )
            )
        return

    ext_match = EXTERNAL_USES_RE.fullmatch(ref_str)
    if not ext_match:
        findings.append(
            PinFinding(
                workflow=workflow_name,
                line=1,
                code="UNPINNED_ACTION",
                message=f"{location_hint}: external action {ref_str!r} must specify owner/repo@<40-char-sha>",
            )
        )
        return

    action_repo, ref = ext_match.group(1), ext_match.group(2)
    if not SHA40_RE.fullmatch(ref):
        findings.append(
            PinFinding(
                workflow=workflow_name,
                line=1,
                code="UNPINNED_ACTION",
                message=(
                    f"{location_hint}: external action {ref_str!r} is pinned to {ref!r}, "
                    "not a full 40-char lowercase hex commit SHA"
                ),
            )
        )

    if step_obj is not None and action_repo.lower() == "actions/checkout":
        with_block = step_obj.get("with")
        if not isinstance(with_block, dict) or with_block.get("persist-credentials") is not False:
            findings.append(
                PinFinding(
                    workflow=workflow_name,
                    line=1,
                    code="CHECKOUT_PERSIST_CREDENTIALS",
                    message=(
                        f"{location_hint}: actions/checkout step must explicitly set "
                        "`with: persist-credentials: false` (boolean false)"
                    ),
                )
            )


def _check_env_mapping(
    workflow_name: str,
    env_obj: Any,
    expected_harbor_version: str,
    *,
    location_hint: str,
    findings: list[PinFinding],
) -> bool:
    """Validate HARBOR_VERSION inside an `env:` mapping; return True if validly pinned."""
    if not isinstance(env_obj, dict):
        return False
    for key, val in env_obj.items():
        if str(key) != "HARBOR_VERSION":
            continue
        val_str = str(val).strip() if val is not None else ""
        if val_str != expected_harbor_version:
            findings.append(
                PinFinding(
                    workflow=workflow_name,
                    line=1,
                    code="HARBOR_VERSION_DRIFT",
                    message=(
                        f"{location_hint}: env HARBOR_VERSION={val!r} does not match "
                        f".github/HARBOR_VERSION ({expected_harbor_version!r})"
                    ),
                )
            )
            return False
        return True
    return False


def _check_run_script(
    workflow_name: str,
    run_script: Any,
    expected_harbor_version: str,
    *,
    env_harbor_pinned: bool,
    strict: bool,
    location_hint: str,
    findings: list[PinFinding],
) -> None:
    if not isinstance(run_script, str) or not run_script.strip():
        return
    collapsed = _collapse_shell_continuations(run_script)
    cleaned_lines = [_strip_shell_comments(line) for line in collapsed.splitlines()]
    joined = "\n".join(cleaned_lines)

    # 1. Check inline shell HARBOR_VERSION=... assignments
    shell_var_pinned = env_harbor_pinned
    canonical_read_spans = [
        (m.start(), m.end()) for m in SHELL_CANONICAL_HARBOR_READ_RE.finditer(joined)
    ]
    for m in SHELL_HARBOR_ASSIGN_RE.finditer(joined):
        if any(start <= m.start() < end for start, end in canonical_read_spans):
            shell_var_pinned = True
            continue
        assigned = m.group(1)
        if assigned != expected_harbor_version:
            findings.append(
                PinFinding(
                    workflow=workflow_name,
                    line=1,
                    code="HARBOR_VERSION_DRIFT",
                    message=(
                        f"{location_hint}: shell assignment HARBOR_VERSION={assigned!r} "
                        f"does not match .github/HARBOR_VERSION ({expected_harbor_version!r})"
                    ),
                )
            )
            shell_var_pinned = False
        else:
            shell_var_pinned = True

    # 2. Check explicit harbor==<version> pins anywhere in run script
    for m in SHELL_HARBOR_PIN_RE.finditer(joined):
        ver = m.group(1)
        if ver != expected_harbor_version:
            findings.append(
                PinFinding(
                    workflow=workflow_name,
                    line=1,
                    code="HARBOR_VERSION_DRIFT",
                    message=(
                        f"{location_hint}: harbor=={ver} does not match "
                        f".github/HARBOR_VERSION ({expected_harbor_version!r})"
                    ),
                )
            )

    # 3. Check harbor installs via pip / uv pip / uv tool / uvx --from
    for m in SHELL_HARBOR_INSTALL_CMD_RE.finditer(joined):
        cmd_tail = m.group(1)
        if not HARBOR_PKG_TOKEN_RE.search(cmd_tail):
            continue
        has_exact_literal = f"harbor=={expected_harbor_version}" in cmd_tail
        has_pinned_var = bool(SHELL_HARBOR_VAR_REF_RE.search(cmd_tail)) and shell_var_pinned
        has_wrong_literal = bool(SHELL_HARBOR_PIN_RE.search(cmd_tail)) and not has_exact_literal
        if has_wrong_literal:
            # Already reported by HARBOR_VERSION_DRIFT above
            continue
        if not has_exact_literal and not has_pinned_var:
            if strict or "harbor" in cmd_tail.lower():
                findings.append(
                    PinFinding(
                        workflow=workflow_name,
                        line=1,
                        code="UNPINNED_HARBOR_INSTALL",
                        message=(
                            f"{location_hint}: harbor install must pin =={expected_harbor_version} "
                            "(or ==${HARBOR_VERSION} with a pinned env HARBOR_VERSION)"
                        ),
                    )
                )


def audit_workflow_text(
    workflow_name: str,
    text: str,
    expected_harbor_version: str,
    *,
    strict: bool = False,
) -> list[PinFinding]:
    """Parse workflow YAML with duplicate-key rejection and audit pins + Harbor version."""
    findings: list[PinFinding] = []
    try:
        doc = yaml.load(text, Loader=_UniqueKeySafeLoader)
    except DuplicateYamlKeyError as exc:
        return [
            PinFinding(
                workflow=workflow_name,
                line=exc.line,
                code="DUPLICATE_YAML_KEY",
                message=str(exc),
            )
        ]
    except yaml.YAMLError as exc:
        mark = getattr(exc, "problem_mark", None)
        line = (mark.line + 1) if mark is not None else 1
        return [
            PinFinding(
                workflow=workflow_name,
                line=line,
                code="INVALID_YAML",
                message=f"failed to parse workflow YAML: {exc}",
            )
        ]

    if not isinstance(doc, dict):
        return [
            PinFinding(
                workflow=workflow_name,
                line=1,
                code="INVALID_WORKFLOW_STRUCTURE",
                message="workflow YAML root must be a mapping",
            )
        ]

    wf_harbor_pinned = _check_env_mapping(
        workflow_name,
        doc.get("env"),
        expected_harbor_version,
        location_hint="workflow.env",
        findings=findings,
    )

    jobs = doc.get("jobs")
    if not isinstance(jobs, dict):
        return findings

    for job_id, job_obj in jobs.items():
        if not isinstance(job_obj, dict):
            continue
        job_hint = f"jobs.{job_id}"
        job_harbor_pinned = wf_harbor_pinned
        if "env" in job_obj:
            if isinstance(job_obj["env"], dict) and "HARBOR_VERSION" in job_obj["env"]:
                job_harbor_pinned = _check_env_mapping(
                    workflow_name,
                    job_obj["env"],
                    expected_harbor_version,
                    location_hint=f"{job_hint}.env",
                    findings=findings,
                )

        # Reusable workflow call (`jobs.<id>.uses`)
        if "uses" in job_obj:
            _check_uses_ref(
                workflow_name,
                job_obj["uses"],
                step_obj=None,
                location_hint=f"{job_hint}.uses",
                findings=findings,
            )

        steps = job_obj.get("steps")
        if not isinstance(steps, list):
            continue
        for step_idx, step_obj in enumerate(steps):
            if not isinstance(step_obj, dict):
                continue
            step_name = step_obj.get("name") or f"step[{step_idx}]"
            step_hint = f"{job_hint}.steps[{step_idx}]({step_name})"
            step_harbor_pinned = job_harbor_pinned
            if isinstance(step_obj.get("env"), dict) and "HARBOR_VERSION" in step_obj["env"]:
                step_harbor_pinned = _check_env_mapping(
                    workflow_name,
                    step_obj["env"],
                    expected_harbor_version,
                    location_hint=f"{step_hint}.env",
                    findings=findings,
                )
            if "uses" in step_obj:
                _check_uses_ref(
                    workflow_name,
                    step_obj["uses"],
                    step_obj=step_obj,
                    location_hint=step_hint,
                    findings=findings,
                )
            if "run" in step_obj:
                _check_run_script(
                    workflow_name,
                    step_obj["run"],
                    expected_harbor_version,
                    env_harbor_pinned=step_harbor_pinned,
                    strict=strict,
                    location_hint=step_hint,
                    findings=findings,
                )

    return findings


def audit_tool_harbor_defaults(
    repo_root: Path,
    expected_harbor_version: str,
) -> list[PinFinding]:
    """Verify repository tool scripts keep their default HARBOR_VERSION synced."""
    findings: list[PinFinding] = []
    for rel_path, pattern in TOOL_DEFAULT_PATTERNS:
        full_path = repo_root / rel_path
        if not full_path.is_file():
            continue
        text = full_path.read_text(encoding="utf-8")
        matches = list(pattern.finditer(text))
        if not matches:
            findings.append(
                PinFinding(
                    workflow=rel_path,
                    line=1,
                    code="TOOL_HARBOR_DEFAULT_MISSING",
                    message=f"could not locate HARBOR_VERSION default declaration in {rel_path}",
                )
            )
            continue
        for match in matches:
            declared = match.group(1).strip()
            line_no = text.count("\n", 0, match.start()) + 1
            if declared != expected_harbor_version:
                findings.append(
                    PinFinding(
                        workflow=rel_path,
                        line=line_no,
                        code="TOOL_HARBOR_VERSION_DRIFT",
                        message=(
                            f"{rel_path} defaults HARBOR_VERSION to {declared!r}, "
                            f"expected {expected_harbor_version!r} from .github/HARBOR_VERSION"
                        ),
                    )
                )
    return findings


def audit_workflows_dir(
    workflows_dir: Path,
    harbor_version_file: Path,
    *,
    strict: bool = False,
    repo_root: Path | None = None,
    check_tools: bool = True,
) -> dict[str, Any]:
    expected_harbor = load_harbor_version(harbor_version_file)
    if not workflows_dir.is_dir():
        raise FileNotFoundError(f"workflows directory not found: {workflows_dir}")

    workflow_files = sorted(
        p for p in workflows_dir.iterdir()
        if p.is_file() and p.suffix in (".yml", ".yaml")
    )
    findings: list[PinFinding] = []
    for wf in workflow_files:
        findings.extend(
            audit_workflow_text(
                wf.name,
                wf.read_text(encoding="utf-8"),
                expected_harbor,
                strict=strict,
            )
        )

    effective_root = repo_root if repo_root is not None else workflows_dir.resolve().parent.parent
    if check_tools and (effective_root / "tools").is_dir():
        findings.extend(audit_tool_harbor_defaults(effective_root, expected_harbor))

    return {
        "workflows_dir": str(workflows_dir),
        "workflows_scanned": [p.name for p in workflow_files],
        "expected_harbor_version": expected_harbor,
        "strict": strict,
        "findings": [f.to_dict() for f in findings],
        "ok": not findings,
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--workflows-dir",
        type=Path,
        default=DEFAULT_WORKFLOWS_DIR,
        help="Directory containing GitHub Actions workflow YAML files",
    )
    parser.add_argument(
        "--harbor-version-file",
        type=Path,
        default=DEFAULT_HARBOR_VERSION_FILE,
        help="Path to canonical HARBOR_VERSION file",
    )
    parser.add_argument(
        "--repo-root",
        type=Path,
        default=None,
        help="Repository root for tool Harbor-default verification",
    )
    parser.add_argument(
        "--no-check-tools",
        action="store_true",
        help="Skip verifying default HARBOR_VERSION in tools/ scripts",
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="Audit workflows and exit non-zero on any finding (default)",
    )
    parser.add_argument(
        "--strict",
        action="store_true",
        help="Enable strict mode (also flag unpinned pip/uv/uvx harbor installs)",
    )
    parser.add_argument("--json", action="store_true", help="Emit JSON report")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        report = audit_workflows_dir(
            args.workflows_dir,
            args.harbor_version_file,
            strict=args.strict,
            repo_root=args.repo_root,
            check_tools=not args.no_check_tools,
        )
    except (FileNotFoundError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    if args.json:
        print(json.dumps(report, indent=2))
    elif report["findings"]:
        for finding in report["findings"]:
            print(
                f"FAIL [{finding['code']}] {finding['workflow']}:{finding['line']}: "
                f"{finding['message']}",
                file=sys.stderr,
            )
    else:
        print(
            f"OK: {len(report['workflows_scanned'])} workflow(s) audited "
            f"(HARBOR_VERSION={report['expected_harbor_version']})"
        )

    return 0 if report["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
