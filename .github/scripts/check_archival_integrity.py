#!/usr/bin/env python3
"""Archival tree-SHA integrity check using `git diff --no-renames` (G1-01).

Detects tasks moved from `tasks/<slug>` to `archived_tasks/<slug>` between
`<merge-base>` and `<head>` and asserts exact Git tree-SHA equality:
  `git rev-parse <merge-base>:tasks/<slug>^{tree} == git rev-parse <head>:archived_tasks/<slug>^{tree}`
so no file can be silently altered, added, or removed during archival.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
from pathlib import Path
import subprocess
import sys
from typing import Any

SCRIPTS_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPTS_DIR.parent.parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from pr_lint import resolve_merge_base


@dataclass(frozen=True)
class ArchivalViolation:
    slug: str
    code: str
    message: str
    base_tree_sha: str | None = None
    head_tree_sha: str | None = None
    changed_files: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "slug": self.slug,
            "code": self.code,
            "message": self.message,
            "base_tree_sha": self.base_tree_sha,
            "head_tree_sha": self.head_tree_sha,
            "changed_files": list(self.changed_files),
        }


def _git(repo_root: Path, *args: str, check: bool = True) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["git", "-C", str(repo_root), *args],
        capture_output=True,
        text=True,
        check=check,
    )


def _rev_parse_tree(repo_root: Path, spec: str) -> str | None:
    proc = _git(repo_root, "rev-parse", "--verify", "--quiet", spec, check=False)
    if proc.returncode != 0:
        return None
    sha = proc.stdout.strip()
    if not sha:
        return None
    kind = _git(repo_root, "cat-file", "-t", sha, check=False)
    if kind.returncode != 0 or kind.stdout.strip() != "tree":
        return None
    return sha


def _parse_no_renames_name_status(output: str) -> list[tuple[str, str]]:
    records: list[tuple[str, str]] = []
    for raw_line in output.splitlines():
        if not raw_line.strip():
            continue
        parts = raw_line.split("\t")
        if len(parts) < 2:
            continue
        status = parts[0].strip()
        path = parts[1].strip()
        records.append((status, path))
    return records


def check_archival_integrity(
    repo_root: Path,
    base: str,
    head: str = "HEAD",
    *,
    allow_task_deletion: bool = False,
) -> dict[str, Any]:
    """Verify archival tree-SHA equality, archived-task immutability, and no silent task deletions."""
    repo_root = repo_root.resolve()
    merge_base = resolve_merge_base(repo_root, base, head)
    diff_proc = _git(
        repo_root,
        "diff",
        "--no-renames",
        "--name-status",
        f"{merge_base}..{head}",
    )
    entries = _parse_no_renames_name_status(diff_proc.stdout)

    deleted_task_slugs: set[str] = set()
    touched_archived_slugs: set[str] = set()
    for status, path in entries:
        parts = path.split("/")
        if len(parts) >= 2 and parts[0] == "tasks" and status == "D":
            deleted_task_slugs.add(parts[1])
        elif len(parts) >= 2 and parts[0] == "archived_tasks" and status in ("A", "M", "T", "D"):
            touched_archived_slugs.add(parts[1])

    verified_slugs: list[dict[str, str]] = []
    violations: list[ArchivalViolation] = []

    for slug in sorted(touched_archived_slugs):
        base_task_tree = _rev_parse_tree(repo_root, f"{merge_base}:tasks/{slug}")
        base_archived_tree = _rev_parse_tree(repo_root, f"{merge_base}:archived_tasks/{slug}")
        head_archived_tree = _rev_parse_tree(repo_root, f"{head}:archived_tasks/{slug}")

        # Case 1: Already-archived task modified or removed in a later PR
        if base_task_tree is None and base_archived_tree is not None:
            if head_archived_tree != base_archived_tree:
                changed: tuple[str, ...] = ()
                if head_archived_tree is not None:
                    tree_diff = _git(
                        repo_root,
                        "diff",
                        "--no-renames",
                        "--name-status",
                        base_archived_tree,
                        head_archived_tree,
                    )
                    changed = tuple(
                        line.strip() for line in tree_diff.stdout.splitlines() if line.strip()
                    )
                violations.append(
                    ArchivalViolation(
                        slug=slug,
                        code="ARCHIVED_TASK_MUTATED",
                        message=(
                            f"archived_tasks/{slug} is immutable once archived "
                            f"(base={base_archived_tree}, head={head_archived_tree})"
                        ),
                        base_tree_sha=base_archived_tree,
                        head_tree_sha=head_archived_tree,
                        changed_files=changed,
                    )
                )
            continue

        # Case 2: Archival move from tasks/<slug> to archived_tasks/<slug>
        if base_task_tree is None or head_archived_tree is None:
            continue

        head_active_tree = _rev_parse_tree(repo_root, f"{head}:tasks/{slug}")
        if head_active_tree is not None:
            violations.append(
                ArchivalViolation(
                    slug=slug,
                    code="ARCHIVAL_DUPLICATE_ACTIVE_TASK",
                    message=(
                        f"tasks/{slug} still exists at {head} alongside archived_tasks/{slug}; "
                        "archival must move the task cleanly without leaving a duplicate active copy"
                    ),
                    base_tree_sha=base_task_tree,
                    head_tree_sha=head_archived_tree,
                )
            )

        if base_task_tree != head_archived_tree:
            tree_diff = _git(
                repo_root,
                "diff",
                "--no-renames",
                "--name-status",
                base_task_tree,
                head_archived_tree,
            )
            changed = tuple(
                line.strip() for line in tree_diff.stdout.splitlines() if line.strip()
            )
            violations.append(
                ArchivalViolation(
                    slug=slug,
                    code="ARCHIVAL_TREE_SHA_MISMATCH",
                    message=(
                        f"archived_tasks/{slug} tree SHA ({head_archived_tree}) differs from "
                        f"{merge_base}:tasks/{slug} ({base_task_tree}); files were modified during archival"
                    ),
                    base_tree_sha=base_task_tree,
                    head_tree_sha=head_archived_tree,
                    changed_files=changed,
                )
            )
        elif slug in deleted_task_slugs and head_active_tree is None:
            verified_slugs.append(
                {
                    "slug": slug,
                    "tree_sha": head_archived_tree,
                }
            )

    # Case 3: Entire task deleted from tasks/<slug> without archival under archived_tasks/<slug>
    if not allow_task_deletion:
        for slug in sorted(deleted_task_slugs):
            base_task_tree = _rev_parse_tree(repo_root, f"{merge_base}:tasks/{slug}")
            head_active_tree = _rev_parse_tree(repo_root, f"{head}:tasks/{slug}")
            head_archived_tree = _rev_parse_tree(repo_root, f"{head}:archived_tasks/{slug}")
            if base_task_tree is not None and head_active_tree is None and head_archived_tree is None:
                violations.append(
                    ArchivalViolation(
                        slug=slug,
                        code="TASK_DELETED_WITHOUT_ARCHIVAL",
                        message=(
                            f"tasks/{slug} was deleted without moving an identical copy to "
                            f"archived_tasks/{slug}"
                        ),
                        base_tree_sha=base_task_tree,
                        head_tree_sha=None,
                    )
                )

    return {
        "merge_base": merge_base,
        "head": head,
        "verified_archivals": verified_slugs,
        "violations": [v.to_dict() for v in violations],
        "ok": not violations,
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-root", type=Path, default=REPO_ROOT)
    parser.add_argument("--base", required=True, help="Base branch or commit SHA")
    parser.add_argument("--head", default="HEAD", help="Head branch or commit SHA (default: HEAD)")
    parser.add_argument(
        "--allow-task-deletion",
        action="store_true",
        help="Allow deleting a task under tasks/<slug> without archiving it under archived_tasks/<slug>",
    )
    parser.add_argument("--json", action="store_true", help="Emit JSON output")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        report = check_archival_integrity(
            args.repo_root,
            args.base,
            args.head,
            allow_task_deletion=args.allow_task_deletion,
        )
    except (RuntimeError, subprocess.CalledProcessError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    if args.json:
        print(json.dumps(report, indent=2))
    elif report["violations"]:
        for v in report["violations"]:
            print(f"FAIL [{v['code']}] {v['slug']}: {v['message']}", file=sys.stderr)
            for item in v["changed_files"]:
                print(f"  {item}", file=sys.stderr)
    else:
        count = len(report["verified_archivals"])
        print(f"OK: {count} task archival(s) verified with exact tree-SHA equality")

    return 0 if report["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
