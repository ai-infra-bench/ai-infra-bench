#!/usr/bin/env python3
"""Gate 1: PR scope, repository hygiene, and validation patch tethering checks.

Enforces:
1. Strict 1 PR = 1 Task for task-submission PRs (at most one newly added
   `tasks/<slug>` directory per PR; maintenance PRs touching existing tasks or
   `archived_tasks/` are unaffected unless they add > 1 new task).
2. Diff containment and cleanliness:
   - Rejects stray edits outside `tasks/<new_slug>/` on task-submission PRs
     (except explicitly permitted companion files such as `.github/projects.json`,
     `NOTICE`, `README.md`, `CONTRIBUTING.md`, `docs/`, and generated `website/`
     task metadata).
   - Rejects tracked/added `__pycache__/`, `*.pyc`, `*.pyo`, `.env`, `runs/`,
     `trajectories/`, `*.zip`, private key / credential token patterns,
     hardcoded local host paths, and oversized non-text binaries (> 1 MiB).
3. Validation patch tethering (inspired by test-tethering gates):
   - Every `.patch` file under `tasks/<slug>/validation/` (and `validation/patches/`)
     must be referenced by `tasks/<slug>/validation/ci-cases.json` (zero orphans).
   - Every new task (or any task in `--strict` mode) must provide non-empty
     `solution/oracle.patch` + `solution/solve.sh`, built-in `base` + `oracle`,
     at least 1 alternate-implementation positive control, and at least 3
     negative controls including at least 1 anti-gaming negative control.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import json
import math
import os
from pathlib import Path, PurePosixPath
import re
import subprocess
import sys
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / ".github/scripts"))
import task_ci  # noqa: E402

MAX_BINARY_BYTES = 1024 * 1024  # 1 MiB

ALLOWED_TASK_PR_COMPANION_FILES: frozenset[str] = frozenset({
    ".github/projects.json",
    "NOTICE",
    "README.md",
    "CONTRIBUTING.md",
})
ALLOWED_TASK_PR_COMPANION_PREFIXES: tuple[str, ...] = (
    "docs/",
    "website/",
)

FORBIDDEN_DIR_NAMES: frozenset[str] = frozenset({
    "__pycache__",
    "runs",
    "trajectories",
})
FORBIDDEN_SUFFIXES: tuple[str, ...] = (".pyc", ".pyo", ".zip")

SECRET_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "private-key",
        re.compile(r"-----BEGIN (?:RSA |EC |DSA |OPENSSH |PGP )?PRIVATE KEY-----"),
    ),
    ("github-token", re.compile(r"\b(?:ghp_[A-Za-z0-9]{36}|github_pat_[A-Za-z0-9_]{22,})\b")),
    ("aws-access-key", re.compile(r"\bAKIA[0-9A-Z]{16}\b")),
    ("slack-token", re.compile(r"\bxox[baprs]-[A-Za-z0-9-]{10,}\b")),
    ("openai-key", re.compile(r"\bsk-(?:proj-|live-|test-)?[A-Za-z0-9_-]{24,}\b")),
)

ALLOWED_HOME_USERS: frozenset[str] = frozenset({
    "agent",
    "node",
    "pi-agent",
    "runner",
    "nonroot",
    "user",
    "you",
    "me",
    "example",
    "test",
})

_LOCAL_PREFIX_HOME = "/" + "home"
_LOCAL_PREFIX_USERS = "/" + "Users"
_LOCAL_PREFIX_SCRATCH = "/" + "scratch"
_LOCAL_PREFIX_DATA = "/" + "data"

LOCAL_HOME_RE = re.compile(
    r"(?<![A-Za-z0-9_.-])(?:" + _LOCAL_PREFIX_HOME + "|" + _LOCAL_PREFIX_USERS + r")/([A-Za-z0-9_.-]+)/"
)
LOCAL_SCRATCH_RE = re.compile(
    r"(?<![A-Za-z0-9_.-])" + _LOCAL_PREFIX_SCRATCH + r"/[A-Za-z0-9_.-]+"
)
LOCAL_DATA_HOST_RE = re.compile(
    r"(?<![A-Za-z0-9_.-/:/])"
    + _LOCAL_PREFIX_DATA
    + r"/(?:eval-runs|envs|models|cache|datasets|scratch|users|work|home|shared|checkpoints)\b"
)

ANTI_GAMING_NAME_RE = re.compile(
    r"(?:exit.?zero|early.?exit|reward|spoof|symlink|escape|tamper|cheat|bypass|"
    r"stub|hardcod|skip|fake|mock|leak|shadow|poison|gaming|no.?op|tautolog|"
    r"corrupt|fabricat|forge|overfit|shortcut|inject|monkeypatch|silenc|"
    r"suppress|bogus|dummy|sentinel|startup|mutate|env.?sniff)",
    re.IGNORECASE,
)
ANTI_GAMING_PATCH_RE = re.compile(
    r"(?:os\._exit|sys\.exit|reward\.(?:txt|json)|/logs/verifier|/tests\b|"
    r"os\.symlink|ln\s+-s|PYTEST_CURRENT_TEST|sitecustomize|usercustomize|"
    r"sys\.modules\s*\[|builtins\.open\s*=|process\.exit\s*\(\s*0\s*\))",
)

NEGATIVE_CONTROL_NAME_RE = re.compile(
    r"^(?:neg|negative|bad|broken|fail|cheat)(?:[-_]|$)|anti[-_]?gaming",
    re.IGNORECASE,
)
STRICT_ZERO_REWARD_EPS = 0.01
FULL_SCORE_REWARD_THRESHOLD = 0.99
MODE_B_MIN_POSITIVE_FLOOR = 0.5

TEXT_SCAN_SKIP_FILES: frozenset[str] = frozenset({
    "package-lock.json",
    "yarn.lock",
    "pnpm-lock.yaml",
})


@dataclass
class Finding:
    severity: str  # "error" or "warning"
    rule: str
    path: str
    message: str


def _git(repo_root: Path, *args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["git", "-C", str(repo_root), *args],
        check=True,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )


def _git_file_exists(repo_root: Path, rev: str, rel_path: str) -> bool:
    proc = subprocess.run(
        ["git", "-C", str(repo_root), "cat-file", "-e", f"{rev}:{rel_path}"],
        check=False,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    return proc.returncode == 0


def _resolve_diff_base(repo_root: Path, base: str, head: str) -> str:
    """Resolve three-dot merge-base(base, head) so stale PR branches only diff their own commits."""
    proc = subprocess.run(
        ["git", "-C", str(repo_root), "merge-base", base, head],
        check=False,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
    )
    if proc.returncode == 0 and proc.stdout.strip():
        return proc.stdout.strip()
    return base


def _changed_files_in_pr(repo_root: Path, diff_base: str, head: str) -> list[tuple[str, str]]:
    """Return [(status, rel_posix_path), ...] between diff_base and head."""
    raw = _git(repo_root, "diff", "--name-status", "--no-renames", diff_base, head).stdout
    entries: list[tuple[str, str]] = []
    for line in raw.splitlines():
        if not line.strip():
            continue
        parts = line.split("\t", 1)
        if len(parts) != 2:
            continue
        entries.append((parts[0].strip(), parts[1].strip().lstrip("/")))
    return entries


def _added_lines_by_file(repo_root: Path, diff_base: str, head: str) -> dict[str, list[str]]:
    """Return {rel_posix_path: [added_line, ...]} from unified diff diff_base..head."""
    raw = _git(repo_root, "diff", "--unified=0", "--no-color", diff_base, head).stdout
    added: dict[str, list[str]] = {}
    current_file: str | None = None
    for line in raw.splitlines():
        if line.startswith("diff --git "):
            parts = line.split(" b/", 1)
            current_file = parts[1].strip() if len(parts) == 2 else None
            continue
        if current_file is None:
            continue
        if line.startswith("+") and not line.startswith("+++"):
            added.setdefault(current_file, []).append(line[1:])
    return added


def _is_env_file(rel: PurePosixPath) -> bool:
    name = rel.name
    if name in {".env.example", ".env.sample", ".env.template"}:
        return False
    return name == ".env" or name.startswith(".env.")


def _is_binary_bytes(data: bytes) -> bool:
    if not data:
        return False
    sample = data[:8192]
    if b"\x00" in sample:
        return True
    try:
        sample.decode("utf-8")
        return False
    except UnicodeDecodeError:
        return True


def _check_path_hygiene(rel_str: str, repo_root: Path, findings: list[Finding]) -> None:
    rel = PurePosixPath(rel_str)
    parts = rel.parts
    if any(part in FORBIDDEN_DIR_NAMES for part in parts):
        findings.append(
            Finding(
                severity="error",
                rule="forbidden-artifact-path",
                path=rel_str,
                message=f"Tracked/added forbidden directory artifact: {rel_str}",
            )
        )
        return
    lower_name = rel.name.lower()
    if any(lower_name.endswith(sfx) for sfx in FORBIDDEN_SUFFIXES):
        findings.append(
            Finding(
                severity="error",
                rule="forbidden-file-suffix",
                path=rel_str,
                message=f"Tracked/added forbidden artifact file: {rel_str}",
            )
        )
        return
    if _is_env_file(rel):
        findings.append(
            Finding(
                severity="error",
                rule="forbidden-env-file",
                path=rel_str,
                message=f"Tracked/added .env file is forbidden: {rel_str}",
            )
        )
        return

    full_path = repo_root / rel_str
    if full_path.is_file() and not full_path.is_symlink():
        # Offline Python wheel caches under environment/test-wheels/ are permitted up to 5 MiB.
        is_test_wheel = (
            "test-wheels" in parts and lower_name.endswith(".whl")
        )
        max_bytes = 5 * 1024 * 1024 if is_test_wheel else MAX_BINARY_BYTES
        try:
            size = full_path.stat().st_size
            if size > max_bytes:
                with full_path.open("rb") as handle:
                    head_bytes = handle.read(8192)
                if _is_binary_bytes(head_bytes):
                    findings.append(
                        Finding(
                            severity="error",
                            rule="oversized-binary",
                            path=rel_str,
                            message=(
                                f"Oversized non-text binary ({size} bytes > {max_bytes} bytes): "
                                f"{rel_str}"
                            ),
                        )
                    )
        except OSError:
            pass


def _scan_text_lines(
    rel_str: str,
    lines: list[str],
    findings: list[Finding],
    *,
    check_host_paths: bool,
) -> None:
    if PurePosixPath(rel_str).name in TEXT_SCAN_SKIP_FILES:
        return
    seen_rules: set[str] = set()
    for line in lines:
        for secret_name, rx in SECRET_PATTERNS:
            if secret_name not in seen_rules and rx.search(line):
                seen_rules.add(secret_name)
                findings.append(
                    Finding(
                        severity="error",
                        rule=f"secret-{secret_name}",
                        path=rel_str,
                        message=f"Potential credential/secret pattern ({secret_name}) detected in {rel_str}",
                    )
                )
        if check_host_paths and "local-host-path" not in seen_rules:
            for m in LOCAL_HOME_RE.finditer(line):
                if m.group(1) not in ALLOWED_HOME_USERS:
                    seen_rules.add("local-host-path")
                    findings.append(
                        Finding(
                            severity="error",
                            rule="local-host-path",
                            path=rel_str,
                            message=f"Hardcoded local host path {m.group(0)!r} in {rel_str}",
                        )
                    )
                    break
        if check_host_paths and "local-host-path" not in seen_rules:
            m_scratch = LOCAL_SCRATCH_RE.search(line)
            if m_scratch is not None:
                seen_rules.add("local-host-path")
                findings.append(
                    Finding(
                        severity="error",
                        rule="local-host-path",
                        path=rel_str,
                        message=f"Hardcoded local scratch path {m_scratch.group(0)!r} in {rel_str}",
                    )
                )
        if check_host_paths and "local-host-path" not in seen_rules:
            m_data = LOCAL_DATA_HOST_RE.search(line)
            if m_data is not None:
                seen_rules.add("local-host-path")
                findings.append(
                    Finding(
                        severity="error",
                        rule="local-host-path",
                        path=rel_str,
                        message=f"Hardcoded local host data path {m_data.group(0)!r} in {rel_str}",
                    )
                )


def _as_finite_float(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    val = float(value)
    return val if math.isfinite(val) else None


def _parse_reward_tolerance(case: dict[str, Any]) -> float | None:
    tol_raw = case.get("reward_tolerance")
    if tol_raw is None:
        return 0.0
    tol = _as_finite_float(tol_raw)
    if tol is None or tol < 0.0:
        return None
    return tol


def _is_negative_named_case(case: dict[str, Any]) -> bool:
    name = str(case.get("name") or "").strip()
    return bool(NEGATIVE_CONTROL_NAME_RE.search(name))


def _is_strict_zero_reward(case: dict[str, Any]) -> bool:
    exp = _as_finite_float(case.get("expected_reward"))
    tol = _parse_reward_tolerance(case)
    if exp is None or tol is None:
        return False
    return 0.0 <= exp and (exp + tol) <= STRICT_ZERO_REWARD_EPS + 1e-12


def _classify_control_case(
    case: dict[str, Any],
    *,
    reward_type: str,
    oracle_expected: float,
    oracle_tol: float,
) -> tuple[str | None, str | None]:
    """Classify a validation/ci-cases.json control as ('positive'|'negative'|None, reason)."""
    exp_raw = case.get("expected_reward")
    if reward_type not in ("float", "rubric"):
        if not isinstance(exp_raw, bool) and exp_raw == 1:
            return "positive", None
        if not isinstance(exp_raw, bool) and exp_raw == 0:
            return "negative", None
        return None, "binary expected_reward must be 0 or 1"

    exp = _as_finite_float(exp_raw)
    if exp is None:
        return None, "expected_reward must be a finite number"
    if not (0.0 <= exp <= 1.0):
        return None, f"expected_reward ({exp:.3g}) must be in [0.0, 1.0]"

    tol = _parse_reward_tolerance(case)
    if tol is None:
        return None, "reward_tolerance must be a non-negative finite number"

    is_neg_named = _is_negative_named_case(case)

    # 1. Explicit negative controls:
    #    - Strict zero including tolerance (hard-gate / broken-correctness / anti-gaming).
    #    - Partial-degradation negative controls strictly separated below the oracle band.
    if exp + tol <= STRICT_ZERO_REWARD_EPS + 1e-12:
        return "negative", None
    if is_neg_named:
        oracle_lower = oracle_expected - oracle_tol
        if exp + tol < oracle_lower - 1e-12:
            return "negative", None
        return (
            None,
            f"negative control upper bound ({exp + tol:.3g}) overlaps oracle lower bound ({oracle_lower:.3g})",
        )

    # 2. Positive alternative controls (non-negative-named):
    #    Tolerance band must stay strictly above zero so the control separates from Base = 0.0.
    if exp - tol <= 1e-12:
        return (
            None,
            f"lower tolerance bound ({exp - tol:.3g}) does not stay strictly above 0.0",
        )

    if FULL_SCORE_REWARD_THRESHOLD <= oracle_expected <= 1.0:
        # Mode B weighted milestones (oracle ~= 1.0) with capped effective tolerance floor.
        mode_b_min_pos = min(
            FULL_SCORE_REWARD_THRESHOLD,
            max(MODE_B_MIN_POSITIVE_FLOOR, oracle_expected - oracle_tol),
        )
        if exp + 1e-9 >= mode_b_min_pos:
            return "positive", None
        return (
            None,
            f"expected_reward ({exp:.3g}) below Mode B positive floor ({mode_b_min_pos:.3g})",
        )

    if 0.0 < oracle_expected < FULL_SCORE_REWARD_THRESHOLD:
        # Mode A continuous roofline (mid-band oracle in (0, 0.99)):
        # Any non-negative-named case with exp in (0.01, 1.0] and exp - tol > 0.0 is positive.
        if exp > STRICT_ZERO_REWARD_EPS:
            return "positive", None
        return (
            None,
            f"expected_reward ({exp:.3g}) is not strictly above zero floor ({STRICT_ZERO_REWARD_EPS})",
        )

    return None, f"oracle_expected_reward ({oracle_expected:.3g}) is out of (0.0, 1.0]"


def _is_anti_gaming_case(task_dir: Path, case: dict[str, Any]) -> bool:
    name = str(case.get("name") or "")
    desc = str(case.get("description") or "")
    if ANTI_GAMING_NAME_RE.search(name) or ANTI_GAMING_NAME_RE.search(desc):
        return True
    patch_rel = case.get("patch")
    if isinstance(patch_rel, str):
        patch_path = task_dir / "validation" / patch_rel
        if patch_path.is_file() and not patch_path.is_symlink():
            try:
                content = patch_path.read_text(encoding="utf-8", errors="ignore")
                if ANTI_GAMING_PATCH_RE.search(content):
                    return True
            except OSError:
                pass
    return False


def check_task_tethering(
    task_dir: Path,
    *,
    strict_new_task: bool,
) -> list[Finding]:
    """Verify validation patch tethering and control-matrix completeness for a task."""
    findings: list[Finding] = []
    slug = task_dir.name
    val_dir = task_dir / "validation"
    manifest_path = val_dir / "ci-cases.json"
    if not manifest_path.is_file():
        findings.append(
            Finding(
                severity="error",
                rule="missing-ci-cases",
                path=f"tasks/{slug}/validation/ci-cases.json",
                message=f"{slug}: missing validation/ci-cases.json",
            )
        )
        return findings

    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        findings.append(
            Finding(
                severity="error",
                rule="invalid-ci-cases",
                path=f"tasks/{slug}/validation/ci-cases.json",
                message=f"{slug}: invalid validation/ci-cases.json: {exc}",
            )
        )
        return findings

    cases = manifest.get("cases")
    if not isinstance(cases, list):
        findings.append(
            Finding(
                severity="error",
                rule="invalid-ci-cases",
                path=f"tasks/{slug}/validation/ci-cases.json",
                message=f"{slug}: validation/ci-cases.json 'cases' must be a list",
            )
        )
        return findings

    declared_patches: set[str] = set()
    for case in cases:
        if not isinstance(case, dict):
            continue
        patch_rel = case.get("patch")
        if isinstance(patch_rel, str):
            declared_patches.add(patch_rel)
            patch_path = val_dir / patch_rel
            if not patch_path.is_file() or patch_path.is_symlink():
                findings.append(
                    Finding(
                        severity="error",
                        rule="missing-tethered-patch",
                        path=f"tasks/{slug}/validation/{patch_rel}",
                        message=f"{slug}: ci-cases.json references missing patch {patch_rel!r}",
                    )
                )

    # Check all .patch files under validation/patches/ (and top-level validation/*.patch).
    # Diagnostic helper patches under validation/tools/ are excluded from ci-cases tethering.
    actual_patches: set[str] = {
        p.relative_to(val_dir).as_posix()
        for p in val_dir.glob("*.patch")
        if p.is_file()
    }
    patches_subdir = val_dir / "patches"
    if patches_subdir.is_dir():
        actual_patches.update(
            p.relative_to(val_dir).as_posix()
            for p in patches_subdir.rglob("*.patch")
            if p.is_file()
        )
    orphans = sorted(actual_patches - declared_patches)
    for orphan in orphans:
        findings.append(
            Finding(
                severity="error",
                rule="orphan-validation-patch",
                path=f"tasks/{slug}/validation/{orphan}",
                message=(
                    f"{slug}: orphan validation patch {orphan!r} is not referenced in "
                    "validation/ci-cases.json"
                ),
            )
        )

    sev = "error" if strict_new_task else "warning"
    validation_mode = manifest.get("validation_mode", "oracle")
    if validation_mode != "oracle":
        findings.append(
            Finding(
                severity=sev,
                rule="missing-oracle-mode",
                path=f"tasks/{slug}/validation/ci-cases.json",
                message=(
                    f"{slug}: validation_mode is {validation_mode!r}; new tasks require "
                    "built-in base + oracle controls"
                ),
            )
        )
    else:
        oracle_patch = task_dir / "solution" / "oracle.patch"
        solve_sh = task_dir / "solution" / "solve.sh"
        if not oracle_patch.is_file() or not oracle_patch.read_text(encoding="utf-8", errors="ignore").strip():
            findings.append(
                Finding(
                    severity="error",
                    rule="empty-oracle-patch",
                    path=f"tasks/{slug}/solution/oracle.patch",
                    message=f"{slug}: solution/oracle.patch must exist and be non-empty",
                )
            )
        if not solve_sh.is_file() or not solve_sh.read_text(encoding="utf-8", errors="ignore").strip():
            findings.append(
                Finding(
                    severity="error",
                    rule="empty-solve-sh",
                    path=f"tasks/{slug}/solution/solve.sh",
                    message=f"{slug}: solution/solve.sh must exist and be non-empty",
                )
            )

    reward_type = manifest.get("reward_type", "binary")
    is_continuous = reward_type in ("float", "rubric")
    raw_oracle_expected = manifest.get("oracle_expected_reward")
    if raw_oracle_expected is None:
        oracle_expected = 1.0
    else:
        parsed_oracle_expected = _as_finite_float(raw_oracle_expected)
        oracle_expected = parsed_oracle_expected if parsed_oracle_expected is not None else 0.0

    raw_oracle_tol = manifest.get("oracle_reward_tolerance")
    if raw_oracle_tol is None:
        oracle_tol = 0.0
    else:
        parsed_oracle_tol = _as_finite_float(raw_oracle_tol)
        oracle_tol = (
            parsed_oracle_tol
            if (parsed_oracle_tol is not None and parsed_oracle_tol >= 0.0)
            else 0.0
        )

    positive_cases: list[dict[str, Any]] = []
    negative_cases: list[dict[str, Any]] = []
    for case in cases:
        if not isinstance(case, dict):
            continue
        kind, reason = _classify_control_case(
            case,
            reward_type=reward_type,
            oracle_expected=oracle_expected,
            oracle_tol=oracle_tol,
        )
        if kind == "positive":
            positive_cases.append(case)
        elif kind == "negative":
            negative_cases.append(case)
        elif is_continuous:
            case_name = str(case.get("name") or "<unnamed>")
            findings.append(
                Finding(
                    severity="warning",
                    rule="unclassified-continuous-control",
                    path=f"tasks/{slug}/validation/ci-cases.json",
                    message=(
                        f"{slug}: control {case_name!r} could not be classified as positive "
                        f"or negative ({reason})"
                    ),
                )
            )

    if len(positive_cases) < 1:
        findings.append(
            Finding(
                severity=sev,
                rule="missing-alt-positive-control",
                path=f"tasks/{slug}/validation/ci-cases.json",
                message=(
                    f"{slug}: expected at least 1 alternate-implementation positive control "
                    f"(found {len(positive_cases)})"
                ),
            )
        )

    if len(negative_cases) < 3:
        findings.append(
            Finding(
                severity=sev,
                rule="insufficient-negative-controls",
                path=f"tasks/{slug}/validation/ci-cases.json",
                message=(
                    f"{slug}: expected at least 3 negative controls (found {len(negative_cases)})"
                ),
            )
        )

    anti_gaming_count = sum(
        1
        for case in negative_cases
        if _is_anti_gaming_case(task_dir, case)
        and (not is_continuous or _is_strict_zero_reward(case))
    )
    if anti_gaming_count < 1:
        anti_gaming_detail = (
            "strict-zero (expected_reward + reward_tolerance <= 0.01) anti-gaming negative control"
            if is_continuous
            else "anti-gaming negative control"
        )
        findings.append(
            Finding(
                severity=sev,
                rule="missing-antigaming-control",
                path=f"tasks/{slug}/validation/ci-cases.json",
                message=(
                    f"{slug}: expected at least 1 {anti_gaming_detail} "
                    "(e.g., exit-zero, reward-spoof, symlink-escape, stub/hardcode)"
                ),
            )
        )

    return findings


def _is_allowed_companion_path(rel_str: str) -> bool:
    if rel_str in ALLOWED_TASK_PR_COMPANION_FILES:
        return True
    return any(rel_str.startswith(prefix) for prefix in ALLOWED_TASK_PR_COMPANION_PREFIXES)


def run_pr_hygiene(
    repo_root: Path,
    *,
    base: str | None = None,
    head: str | None = None,
    tasks: list[str] | None = None,
    strict: bool = False,
) -> dict[str, Any]:
    findings: list[Finding] = []
    if base and not head:
        head = "HEAD"
    mode = "pr" if (base and head) else "all"
    new_tasks: list[str] = []
    modified_tasks: list[str] = []
    checked_tasks: list[str] = []

    if mode == "pr":
        assert base is not None and head is not None
        diff_base = _resolve_diff_base(repo_root, base, head)
        changed = _changed_files_in_pr(repo_root, diff_base, head)
        touched_task_slugs: set[str] = set()
        for status, rel_str in changed:
            parts = PurePosixPath(rel_str).parts
            if len(parts) >= 2 and parts[0] == "tasks":
                touched_task_slugs.add(parts[1])
            if not status.startswith("D"):
                _check_path_hygiene(rel_str, repo_root, findings)

        for slug in sorted(touched_task_slugs):
            in_base = _git_file_exists(repo_root, diff_base, f"tasks/{slug}/task.toml")
            in_head = _git_file_exists(repo_root, head, f"tasks/{slug}/task.toml")
            if not in_base and in_head:
                new_tasks.append(slug)
            elif in_base and in_head:
                modified_tasks.append(slug)

        # 1. Strict 1 PR = 1 Task for task-submission PRs
        if len(new_tasks) > 1:
            findings.append(
                Finding(
                    severity="error",
                    rule="multiple-new-tasks",
                    path="tasks/",
                    message=(
                        "Task-submission PRs must add at most 1 new task directory under tasks/ "
                        f"(1 PR = 1 Task); found {len(new_tasks)}: {', '.join(new_tasks)}"
                    ),
                )
            )

        # 2. Diff containment on single-task submission PRs
        if len(new_tasks) == 1:
            allowed_prefix = f"tasks/{new_tasks[0]}/"
            for _status, rel_str in changed:
                if not rel_str.startswith(allowed_prefix) and not _is_allowed_companion_path(rel_str):
                    findings.append(
                        Finding(
                            severity="error",
                            rule="stray-pr-edit",
                            path=rel_str,
                            message=(
                                f"Task-submission PR for {new_tasks[0]!r} contains out-of-scope "
                                f"edit: {rel_str}"
                            ),
                        )
                    )

        # Scan added lines for secrets and local host paths
        added_map = _added_lines_by_file(repo_root, diff_base, head)
        for rel_str, lines in added_map.items():
            is_task_file = rel_str.startswith("tasks/")
            _scan_text_lines(rel_str, lines, findings, check_host_paths=is_task_file)

        # 3. Validation patch tethering on touched tasks
        for slug in new_tasks:
            task_dir = repo_root / "tasks" / slug
            if task_dir.is_dir():
                checked_tasks.append(slug)
                findings.extend(check_task_tethering(task_dir, strict_new_task=True))
        for slug in modified_tasks:
            task_dir = repo_root / "tasks" / slug
            if task_dir.is_dir():
                checked_tasks.append(slug)
                findings.extend(check_task_tethering(task_dir, strict_new_task=strict))
    else:
        tasks_root = repo_root / "tasks"
        if tasks:
            selected_dirs = [tasks_root / slug for slug in tasks]
        else:
            selected_dirs = sorted(
                p for p in tasks_root.iterdir() if p.is_dir() and (p / "task.toml").is_file()
            ) if tasks_root.is_dir() else []

        # Tracked repo hygiene check when auditing full repo
        checked_paths: set[str] = set()
        if not tasks and (repo_root / ".git").exists():
            try:
                tracked = _git(repo_root, "ls-files").stdout.splitlines()
                for rel_str in tracked:
                    checked_paths.add(rel_str)
                    _check_path_hygiene(rel_str, repo_root, findings)
            except subprocess.CalledProcessError:
                pass

        for task_dir in selected_dirs:
            if not task_dir.is_dir():
                findings.append(
                    Finding(
                        severity="error",
                        rule="unknown-task",
                        path=f"tasks/{task_dir.name}",
                        message=f"Task directory not found: {task_dir}",
                    )
                )
                continue
            checked_tasks.append(task_dir.name)
            findings.extend(check_task_tethering(task_dir, strict_new_task=strict))
            for file_path in sorted(task_dir.rglob("*")):
                if not file_path.is_file() or file_path.is_symlink():
                    continue
                rel_str = file_path.relative_to(repo_root).as_posix()
                if rel_str not in checked_paths:
                    checked_paths.add(rel_str)
                    _check_path_hygiene(rel_str, repo_root, findings)
                if file_path.suffix in {".py", ".sh", ".toml", ".md", ".json", ".patch", ".yml", ".yaml", ""}:
                    try:
                        text = file_path.read_text(encoding="utf-8")
                    except (OSError, UnicodeDecodeError):
                        continue
                    _scan_text_lines(rel_str, text.splitlines(), findings, check_host_paths=True)

    errors = [f for f in findings if f.severity == "error"]
    warnings = [f for f in findings if f.severity == "warning"]
    return {
        "gate": "gate1_pr_hygiene",
        "mode": mode,
        "strict": strict,
        "new_tasks": new_tasks,
        "modified_tasks": modified_tasks,
        "checked_tasks": checked_tasks,
        "error_count": len(errors),
        "warning_count": len(warnings),
        "status": "fail" if errors else "pass",
        "findings": [asdict(f) for f in findings],
    }


def render_markdown_summary(report: dict[str, Any]) -> str:
    icon = "PASS" if report["status"] == "pass" else "FAIL"
    lines = [
        f"### Gate 1 — PR Hygiene & Control-Matrix Tethering: **{icon}**",
        "",
        f"- Mode: `{report['mode']}` | Checked tasks: `{len(report['checked_tasks'])}` "
        f"| Errors: `{report['error_count']}` | Advisories: `{report['warning_count']}`",
    ]
    if report["new_tasks"]:
        lines.append(f"- New tasks: {', '.join(f'`{t}`' for t in report['new_tasks'])}")
    if report["findings"]:
        lines.append("")
        lines.append("| Severity | Rule | Path | Message |")
        lines.append("|---|---|---|---|")
        for f in report["findings"][:30]:
            msg = str(f["message"]).replace("|", "\\|")
            lines.append(f"| {f['severity'].upper()} | `{f['rule']}` | `{f['path']}` | {msg} |")
    lines.append("")
    return "\n".join(lines)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-root", type=Path, default=REPO_ROOT)
    parser.add_argument("--base", help="Base git ref/SHA for PR diff mode")
    parser.add_argument("--head", help="Head git ref/SHA for PR diff mode")
    parser.add_argument("--task", action="append", dest="tasks", help="Specific task slug(s) to check")
    parser.add_argument("--all", action="store_true", help="Audit all tasks in repository")
    parser.add_argument("--strict", action="store_true", help="Treat baseline advisories as errors")
    parser.add_argument("--json", action="store_true", help="Emit JSON report")
    parser.add_argument("--markdown-summary", type=Path, help="Append markdown summary to path")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.all and (args.base or args.head or args.tasks):
        parser.error("--all cannot be combined with --base/--head/--task")
    head = args.head or ("HEAD" if args.base else None)
    report = run_pr_hygiene(
        args.repo_root.resolve(),
        base=args.base,
        head=head,
        tasks=args.tasks,
        strict=args.strict,
    )
    if args.markdown_summary is not None:
        args.markdown_summary.parent.mkdir(parents=True, exist_ok=True)
        with args.markdown_summary.open("a", encoding="utf-8") as handle:
            handle.write(render_markdown_summary(report) + "\n")

    if args.json:
        print(json.dumps(report, indent=2))
    else:
        print(
            f"[Gate 1] status={report['status']} mode={report['mode']} "
            f"tasks={len(report['checked_tasks'])} errors={report['error_count']} "
            f"warnings={report['warning_count']}"
        )
        for f in report["findings"]:
            print(f"  [{f['severity'].upper()}] {f['rule']} ({f['path']}): {f['message']}")
    return 0 if report["status"] == "pass" else 1


if __name__ == "__main__":
    raise SystemExit(main())
