#!/usr/bin/env python3
"""Unified diff-ratchet and anti-stale allowlist engine (G0-02).

Provides shared primitives for Stage 0/1 static linters:
  - resolve_merge_base(repo_root, base, head)
  - parse_allowlist(path)
  - check_ratchet(base_counts, head_counts, allowlist)
  - find_stale_allowlist_entries(allowlist, active_findings)
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
from pathlib import Path, PurePosixPath
import re
import subprocess
import sys
from typing import Any, Iterable, Mapping, Sequence

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_ALLOWLIST_PATH = REPO_ROOT / ".github" / "lint-allowlist.txt"

GATE_ID_RE = re.compile(r"^G\d+-\d{2}$")
RULE_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]*$")


class AllowlistFormatError(ValueError):
    """Raised when an allowlist file violates the canonical entry syntax."""


@dataclass(frozen=True)
class AllowlistEntry:
    path: str
    gate_id: str
    rule: str | None
    reason: str
    line_number: int

    @property
    def key(self) -> tuple[str, str, str | None]:
        return (self.path, self.gate_id, self.rule)

    def format_target(self) -> str:
        if self.rule:
            return f"{self.path}:{self.gate_id}:{self.rule}"
        return f"{self.path}:{self.gate_id}"

    def matches(self, path: str, gate_id: str, rule: str | None = None) -> bool:
        if self.path != path or self.gate_id != gate_id:
            return False
        if self.rule is None:
            return True
        return self.rule == rule


def _normalize_repo_rel_path(raw: str, line_number: int) -> str:
    if not raw or raw != raw.strip():
        raise AllowlistFormatError(f"line {line_number}: path must be non-empty without surrounding spaces")
    if "\\" in raw:
        raise AllowlistFormatError(f"line {line_number}: path must use POSIX '/' separators: {raw!r}")
    if raw.startswith("/"):
        raise AllowlistFormatError(f"line {line_number}: path must be repo-relative, not absolute: {raw!r}")
    parts = PurePosixPath(raw).parts
    if not parts or any(part in ("..", ".", "") for part in parts):
        raise AllowlistFormatError(f"line {line_number}: path must be normalized without '.' or '..': {raw!r}")
    return "/".join(parts)


def resolve_merge_base(repo_root: Path, base: str, head: str = "HEAD") -> str:
    """Resolve the git merge-base commit SHA between `base` and `head`."""
    proc = subprocess.run(
        ["git", "-C", str(repo_root), "merge-base", base, head],
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        detail = (proc.stderr or proc.stdout).strip() or f"exit {proc.returncode}"
        raise RuntimeError(f"git merge-base {base!r} {head!r} failed: {detail}")
    sha = proc.stdout.strip()
    if not re.fullmatch(r"[0-9a-f]{40}", sha):
        raise RuntimeError(f"unexpected merge-base SHA: {sha!r}")
    return sha


def parse_allowlist(path: Path) -> list[AllowlistEntry]:
    """Parse `.github/lint-allowlist.txt` into validated AllowlistEntry records."""
    if not path.is_file():
        raise FileNotFoundError(f"allowlist file not found: {path}")

    entries: list[AllowlistEntry] = []
    seen_keys: dict[tuple[str, str, str | None], int] = {}

    for line_number, raw_line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        stripped = raw_line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        if "#" not in raw_line:
            raise AllowlistFormatError(
                f"line {line_number}: missing mandatory '# <reason>' justification"
            )
        spec_part, reason_part = raw_line.split("#", 1)
        spec = spec_part.strip()
        reason = reason_part.strip()
        if not reason:
            raise AllowlistFormatError(
                f"line {line_number}: justification after '#' must not be empty"
            )
        fields = spec.split(":")
        if len(fields) not in (2, 3):
            raise AllowlistFormatError(
                f"line {line_number}: expected '<repo-relative-path>:<gate-id>[:<rule>]', got {spec!r}"
            )
        rel_path = _normalize_repo_rel_path(fields[0], line_number)
        gate_id = fields[1].strip()
        if not GATE_ID_RE.fullmatch(gate_id):
            raise AllowlistFormatError(
                f"line {line_number}: invalid gate id {gate_id!r} (expected G<stage>-<NN>)"
            )
        rule: str | None = None
        if len(fields) == 3:
            rule = fields[2].strip()
            if not RULE_ID_RE.fullmatch(rule):
                raise AllowlistFormatError(
                    f"line {line_number}: invalid rule identifier {rule!r}"
                )

        entry = AllowlistEntry(
            path=rel_path,
            gate_id=gate_id,
            rule=rule,
            reason=reason,
            line_number=line_number,
        )
        if entry.key in seen_keys:
            raise AllowlistFormatError(
                f"line {line_number}: duplicate allowlist entry {entry.format_target()!r} "
                f"(first defined on line {seen_keys[entry.key]})"
            )
        seen_keys[entry.key] = line_number
        entries.append(entry)

    return entries


def _normalize_finding_key(
    item: str | tuple[str, ...] | Mapping[str, Any],
) -> tuple[str, str, str | None]:
    if isinstance(item, Mapping):
        path = str(item.get("path", "")).strip()
        gate_id = str(item.get("gate_id", "")).strip()
        raw_rule = item.get("rule")
        rule = str(raw_rule).strip() if raw_rule is not None and str(raw_rule).strip() else None
        if not path or not gate_id:
            raise ValueError(f"finding mapping must contain non-empty 'path' and 'gate_id': {item!r}")
        return (path, gate_id, rule)
    if isinstance(item, tuple):
        if len(item) == 2:
            return (str(item[0]), str(item[1]), None)
        if len(item) == 3:
            rule_val = str(item[2]) if item[2] is not None and str(item[2]) != "" else None
            return (str(item[0]), str(item[1]), rule_val)
        raise ValueError(f"finding tuple must have length 2 or 3: {item!r}")
    if isinstance(item, str):
        parts = item.split(":")
        if len(parts) == 2:
            return (parts[0], parts[1], None)
        if len(parts) == 3:
            return (parts[0], parts[1], parts[2] or None)
        raise ValueError(f"finding key string must be 'path:gate_id[:rule]': {item!r}")
    raise TypeError(f"unsupported finding representation: {type(item).__name__}")


def check_ratchet(
    base_counts: Mapping[Any, int],
    head_counts: Mapping[Any, int],
    allowlist: Sequence[AllowlistEntry] = (),
) -> list[dict[str, Any]]:
    """Fail when any finding count increases in `head` vs `base` without an allowlist match."""
    norm_base: dict[tuple[str, str, str | None], int] = {}
    for raw_key, count in base_counts.items():
        if isinstance(count, bool) or not isinstance(count, int) or count < 0:
            raise ValueError(f"base count for {raw_key!r} must be a non-negative int, got {count!r}")
        norm_base[_normalize_finding_key(raw_key)] = count

    norm_head: dict[tuple[str, str, str | None], int] = {}
    for raw_key, count in head_counts.items():
        if isinstance(count, bool) or not isinstance(count, int) or count < 0:
            raise ValueError(f"head count for {raw_key!r} must be a non-negative int, got {count!r}")
        norm_head[_normalize_finding_key(raw_key)] = count

    violations: list[dict[str, Any]] = []
    for key in sorted(norm_head, key=lambda k: (k[0], k[1], k[2] or "")):
        head_count = norm_head[key]
        base_count = norm_base.get(key, 0)
        if head_count <= base_count:
            continue
        path, gate_id, rule = key
        if any(entry.matches(path, gate_id, rule) for entry in allowlist):
            continue
        violations.append(
            {
                "path": path,
                "gate_id": gate_id,
                "rule": rule,
                "base_count": base_count,
                "head_count": head_count,
                "delta": head_count - base_count,
            }
        )
    return violations


def find_stale_allowlist_entries(
    allowlist: Sequence[AllowlistEntry],
    active_findings: Iterable[str | tuple[str, ...] | Mapping[str, Any]],
) -> list[AllowlistEntry]:
    """Return every allowlist entry that matches zero active findings."""
    normalized_findings = [_normalize_finding_key(item) for item in active_findings]
    stale: list[AllowlistEntry] = []
    for entry in allowlist:
        matched = any(
            entry.matches(path, gate_id, rule)
            for path, gate_id, rule in normalized_findings
        )
        if not matched:
            stale.append(entry)
    return stale


def check_allowlist_paths_exist(
    allowlist: Sequence[AllowlistEntry],
    repo_root: Path,
) -> list[AllowlistEntry]:
    """Return allowlist entries whose referenced repo-relative path no longer exists."""
    return [entry for entry in allowlist if not (repo_root / entry.path).exists()]


def _load_findings_json(path: Path) -> list[Any]:
    data = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(data, list):
        return data
    if isinstance(data, dict) and isinstance(data.get("findings"), list):
        return data["findings"]
    raise ValueError(f"expected JSON list or object with 'findings' list in {path}")


def _load_counts_json(path: Path) -> dict[str, int]:
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"expected JSON object mapping finding keys to counts in {path}")
    return data


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--repo-root",
        type=Path,
        default=REPO_ROOT,
        help="Repository root directory (default: detected repo root)",
    )
    parser.add_argument(
        "--allowlist",
        type=Path,
        default=None,
        help="Path to lint allowlist file (default: <repo-root>/.github/lint-allowlist.txt)",
    )
    parser.add_argument(
        "--check-allowlist",
        action="store_true",
        help="Validate allowlist syntax, path existence, and zero stale entries (requires --findings or --findings-json unless --syntax-only)",
    )
    parser.add_argument(
        "--syntax-only",
        action="store_true",
        help="Explicit opt-out to check allowlist syntax and path existence without active findings",
    )
    parser.add_argument(
        "--findings",
        type=Path,
        default=None,
        help="JSON file of active findings for anti-stale allowlist verification",
    )
    parser.add_argument(
        "--findings-json",
        default=None,
        help="Inline JSON string of active findings (e.g. '[]') for anti-stale allowlist verification",
    )
    parser.add_argument(
        "--ratchet-base",
        type=Path,
        default=None,
        help="Optional JSON file of base finding counts for diff-ratchet check",
    )
    parser.add_argument(
        "--ratchet-head",
        type=Path,
        default=None,
        help="Optional JSON file of head finding counts for diff-ratchet check",
    )
    parser.add_argument(
        "--merge-base",
        nargs=2,
        metavar=("BASE", "HEAD"),
        default=None,
        help="Print git merge-base SHA between BASE and HEAD",
    )
    parser.add_argument("--json", action="store_true", help="Emit machine-readable JSON output")
    return parser


def _parse_findings_payload(data: Any, source_label: str) -> list[Any]:
    if isinstance(data, list):
        return data
    if isinstance(data, dict) and isinstance(data.get("findings"), list):
        return data["findings"]
    raise ValueError(f"expected JSON list or object with 'findings' list in {source_label}")


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    repo_root = args.repo_root.resolve()
    allowlist_path = (args.allowlist or (repo_root / ".github" / "lint-allowlist.txt")).resolve()

    if args.merge_base is not None:
        try:
            sha = resolve_merge_base(repo_root, args.merge_base[0], args.merge_base[1])
        except RuntimeError as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 2
        if args.json:
            print(json.dumps({"merge_base": sha}))
        else:
            print(sha)
        return 0

    if not args.check_allowlist and args.ratchet_base is None and args.ratchet_head is None:
        args.check_allowlist = True

    if args.findings is not None and args.findings_json is not None:
        print("error: --findings and --findings-json are mutually exclusive", file=sys.stderr)
        return 2

    if args.check_allowlist and not args.syntax_only and args.findings is None and args.findings_json is None:
        print(
            "error: --check-allowlist requires --findings <path> or --findings-json <json> "
            "(or explicit --syntax-only) so stale entries cannot silently pass",
            file=sys.stderr,
        )
        return 2

    try:
        entries = parse_allowlist(allowlist_path)
    except (FileNotFoundError, AllowlistFormatError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1

    errors: list[str] = []
    missing_paths = check_allowlist_paths_exist(entries, repo_root)
    for entry in missing_paths:
        errors.append(
            f"stale allowlist entry (missing path) on line {entry.line_number}: {entry.format_target()}"
        )

    stale_entries: list[AllowlistEntry] = []
    try:
        active_findings: list[Any] | None = None
        if args.findings is not None:
            active_findings = _load_findings_json(args.findings)
        elif args.findings_json is not None:
            active_findings = _parse_findings_payload(
                json.loads(args.findings_json),
                "--findings-json",
            )
        if active_findings is not None:
            stale_entries = find_stale_allowlist_entries(entries, active_findings)
            for entry in stale_entries:
                errors.append(
                    f"stale allowlist entry (0 active findings) on line {entry.line_number}: {entry.format_target()}"
                )

        ratchet_violations: list[dict[str, Any]] = []
        if args.ratchet_base is not None or args.ratchet_head is not None:
            if args.ratchet_base is None or args.ratchet_head is None:
                print("error: --ratchet-base and --ratchet-head must be provided together", file=sys.stderr)
                return 2
            ratchet_violations = check_ratchet(
                _load_counts_json(args.ratchet_base),
                _load_counts_json(args.ratchet_head),
                entries,
            )
            for violation in ratchet_violations:
                target = (
                    f"{violation['path']}:{violation['gate_id']}:{violation['rule']}"
                    if violation["rule"]
                    else f"{violation['path']}:{violation['gate_id']}"
                )
                errors.append(
                    f"ratchet regression on {target}: base={violation['base_count']} head={violation['head_count']}"
                )
    except (OSError, json.JSONDecodeError, ValueError, TypeError) as exc:
        print(f"error: invalid findings or ratchet input: {exc}", file=sys.stderr)
        return 2

    payload = {
        "allowlist": str(allowlist_path),
        "entries": len(entries),
        "missing_paths": [e.format_target() for e in missing_paths],
        "stale_entries": [e.format_target() for e in stale_entries],
        "ratchet_violations": ratchet_violations,
        "ok": not errors,
    }
    if args.json:
        print(json.dumps(payload, indent=2))
    elif errors:
        for err in errors:
            print(f"FAIL: {err}", file=sys.stderr)
    else:
        print(f"OK: {len(entries)} allowlist entries verified ({allowlist_path.name})")

    return 0 if not errors else 1


if __name__ == "__main__":
    sys.exit(main())
