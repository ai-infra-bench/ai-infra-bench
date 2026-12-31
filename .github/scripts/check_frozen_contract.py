#!/usr/bin/env python3
"""Frozen harness contract lockfile verifier and generator (G1-02).

Computes deterministic AST, canonical JSON, and exact file SHA-256 hashes
across the trusted evaluation harness and CI guard workflows:
  - .github/scripts/task_ci.py
  - .github/scripts/ci_gpu_docker.py
  - .github/scripts/gpu_pool.py
  - tools/eval_receipt.py
  - .github/runner-classes.json
  - .github/workflows/frozen-contract-guard.yml
  - .github/workflows/task-validation.yml
  - .github/workflows/ci-runner-tests.yml

Usage:
  python3 .github/scripts/check_frozen_contract.py --check
  python3 .github/scripts/check_frozen_contract.py --update-lock
"""

from __future__ import annotations

import argparse
import ast
import hashlib
import json
from pathlib import Path
import re
import sys
from typing import Any, Sequence

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_LOCK_PATH = REPO_ROOT / ".github" / "harness_contract.lock"
LOCK_SCHEMA_VERSION = "harness_contract_lock/v1"

CONTRACT_TARGETS: tuple[str, ...] = (
    ".github/runner-classes.json",
    ".github/scripts/ci_gpu_docker.py",
    ".github/scripts/gpu_pool.py",
    ".github/scripts/task_ci.py",
    ".github/workflows/ci-runner-tests.yml",
    ".github/workflows/frozen-contract-guard.yml",
    ".github/workflows/task-validation.yml",
    "tools/eval_receipt.py",
)

CONSTANT_NAME_RE = re.compile(r"^[A-Z][A-Z0-9_]*$")


def _canonical_json(obj: Any) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _ast_dump_node(node: ast.AST | None) -> str | None:
    if node is None:
        return None
    return ast.dump(node, annotate_fields=True, include_attributes=False)


def _extract_func_signature(node: ast.FunctionDef | ast.AsyncFunctionDef) -> dict[str, Any]:
    return {
        "name": node.name,
        "async": isinstance(node, ast.AsyncFunctionDef),
        "args": _ast_dump_node(node.args),
        "returns": _ast_dump_node(node.returns),
        "decorators": [_ast_dump_node(d) for d in node.decorator_list],
    }


def extract_python_contract(path: Path) -> dict[str, Any]:
    """Extract deterministic public signatures and module/class constants via AST."""
    source = path.read_text(encoding="utf-8")
    tree = ast.parse(source, filename=str(path))

    constants: dict[str, dict[str, Any]] = {}
    functions: dict[str, dict[str, Any]] = {}
    classes: dict[str, dict[str, Any]] = {}

    for stmt in tree.body:
        if isinstance(stmt, ast.Assign):
            for target in stmt.targets:
                if isinstance(target, ast.Name) and CONSTANT_NAME_RE.fullmatch(target.id):
                    constants[target.id] = {
                        "annotation": None,
                        "value": _ast_dump_node(stmt.value),
                    }
        elif isinstance(stmt, ast.AnnAssign):
            if isinstance(stmt.target, ast.Name) and CONSTANT_NAME_RE.fullmatch(stmt.target.id):
                constants[stmt.target.id] = {
                    "annotation": _ast_dump_node(stmt.annotation),
                    "value": _ast_dump_node(stmt.value),
                }
        elif isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)):
            if not stmt.name.startswith("_"):
                functions[stmt.name] = _extract_func_signature(stmt)
        elif isinstance(stmt, ast.ClassDef):
            if stmt.name.startswith("_"):
                continue
            cls_constants: dict[str, dict[str, Any]] = {}
            cls_methods: dict[str, dict[str, Any]] = {}
            for item in stmt.body:
                if isinstance(item, ast.Assign):
                    for target in item.targets:
                        if isinstance(target, ast.Name) and CONSTANT_NAME_RE.fullmatch(target.id):
                            cls_constants[target.id] = {
                                "annotation": None,
                                "value": _ast_dump_node(item.value),
                            }
                elif isinstance(item, ast.AnnAssign):
                    if isinstance(item.target, ast.Name) and CONSTANT_NAME_RE.fullmatch(item.target.id):
                        cls_constants[item.target.id] = {
                            "annotation": _ast_dump_node(item.annotation),
                            "value": _ast_dump_node(item.value),
                        }
                elif isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    if not item.name.startswith("_") or item.name == "__init__":
                        cls_methods[item.name] = _extract_func_signature(item)
            classes[stmt.name] = {
                "bases": [_ast_dump_node(b) for b in stmt.bases],
                "decorators": [_ast_dump_node(d) for d in stmt.decorator_list],
                "constants": cls_constants,
                "methods": cls_methods,
            }

    contract_surface = {
        "constants": constants,
        "functions": functions,
        "classes": classes,
    }
    return {
        "kind": "python_ast",
        "sha256": _sha256_text(_canonical_json(contract_surface)),
        "constants": sorted(constants),
        "functions": sorted(functions),
        "classes": {name: sorted(meta["methods"]) for name, meta in sorted(classes.items())},
    }


def extract_json_contract(path: Path) -> dict[str, Any]:
    """Compute canonical JSON SHA-256 hash for structured contract files."""
    data = json.loads(path.read_text(encoding="utf-8"))
    canonical = _canonical_json(data)
    return {
        "kind": "canonical_json",
        "sha256": _sha256_text(canonical),
        "top_level_keys": sorted(data.keys()) if isinstance(data, dict) else [],
    }


def extract_file_sha256_contract(path: Path) -> dict[str, Any]:
    """Compute exact byte SHA-256 hash for frozen workflow contract files."""
    raw = path.read_bytes()
    return {
        "kind": "file_sha256",
        "sha256": hashlib.sha256(raw).hexdigest(),
        "size_bytes": len(raw),
    }


def build_lock_payload(
    repo_root: Path,
    targets: Sequence[str] = CONTRACT_TARGETS,
) -> dict[str, Any]:
    repo_root = repo_root.resolve()
    entries: dict[str, Any] = {}
    for rel_path in sorted(targets):
        full_path = repo_root / rel_path
        if not full_path.is_file():
            raise FileNotFoundError(f"frozen contract target missing: {rel_path}")
        if full_path.suffix == ".py":
            entries[rel_path] = extract_python_contract(full_path)
        elif full_path.suffix == ".json":
            entries[rel_path] = extract_json_contract(full_path)
        elif full_path.suffix in {".yml", ".yaml"}:
            entries[rel_path] = extract_file_sha256_contract(full_path)
        else:
            raise ValueError(f"unsupported contract target type: {rel_path}")
    return {
        "schema_version": LOCK_SCHEMA_VERSION,
        "targets": entries,
    }


def check_lock(
    repo_root: Path,
    lock_path: Path,
    targets: Sequence[str] = CONTRACT_TARGETS,
) -> dict[str, Any]:
    if not lock_path.is_file():
        return {
            "ok": False,
            "lock_file": str(lock_path),
            "diffs": [
                {
                    "target": str(lock_path),
                    "reason": "LOCKFILE_MISSING",
                    "message": f"lockfile not found: {lock_path}",
                }
            ],
        }

    recorded = json.loads(lock_path.read_text(encoding="utf-8"))
    current = build_lock_payload(repo_root, targets=targets)

    diffs: list[dict[str, Any]] = []
    if recorded.get("schema_version") != LOCK_SCHEMA_VERSION:
        diffs.append(
            {
                "target": str(lock_path),
                "reason": "SCHEMA_VERSION_MISMATCH",
                "expected": LOCK_SCHEMA_VERSION,
                "actual": recorded.get("schema_version"),
            }
        )

    rec_targets = recorded.get("targets") if isinstance(recorded.get("targets"), dict) else {}
    cur_targets = current["targets"]

    for target in sorted(set(rec_targets) | set(cur_targets)):
        if target not in rec_targets:
            diffs.append({"target": target, "reason": "MISSING_IN_LOCK"})
            continue
        if target not in cur_targets:
            diffs.append({"target": target, "reason": "EXTRA_IN_LOCK"})
            continue
        if rec_targets[target] != cur_targets[target]:
            diffs.append(
                {
                    "target": target,
                    "reason": "CONTRACT_DRIFT",
                    "locked_sha256": rec_targets[target].get("sha256"),
                    "current_sha256": cur_targets[target].get("sha256"),
                }
            )

    return {
        "ok": not diffs,
        "lock_file": str(lock_path),
        "targets_checked": sorted(cur_targets),
        "diffs": diffs,
    }


def update_lock(
    repo_root: Path,
    lock_path: Path,
    targets: Sequence[str] = CONTRACT_TARGETS,
) -> dict[str, Any]:
    payload = build_lock_payload(repo_root, targets=targets)
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    lock_path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return payload


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-root", type=Path, default=REPO_ROOT)
    parser.add_argument("--lock-file", type=Path, default=None)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--check", action="store_true", help="Verify current repo matches harness_contract.lock (default)")
    mode.add_argument("--update-lock", action="store_true", help="Recompute and write harness_contract.lock")
    parser.add_argument("--json", action="store_true", help="Emit JSON output")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    repo_root = args.repo_root.resolve()
    lock_path = (args.lock_file or (repo_root / ".github" / "harness_contract.lock")).resolve()

    try:
        if args.update_lock:
            payload = update_lock(repo_root, lock_path)
            if args.json:
                print(json.dumps(payload, indent=2, sort_keys=True))
            else:
                print(f"UPDATED: {lock_path} ({len(payload['targets'])} targets)")
            return 0

        report = check_lock(repo_root, lock_path)
    except (FileNotFoundError, ValueError, SyntaxError, json.JSONDecodeError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    if args.json:
        print(json.dumps(report, indent=2))
    elif report["diffs"]:
        for diff in report["diffs"]:
            print(
                f"FAIL [{diff['reason']}] {diff['target']} "
                f"(locked={diff.get('locked_sha256')}, current={diff.get('current_sha256')})",
                file=sys.stderr,
            )
        print(
            "Run `python3 .github/scripts/check_frozen_contract.py --update-lock` "
            "in an approved harness PR to refresh .github/harness_contract.lock.",
            file=sys.stderr,
        )
    else:
        print(f"OK: {len(report['targets_checked'])} frozen harness contract target(s) verified")

    return 0 if report["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
