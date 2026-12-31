#!/usr/bin/env python3
"""Mock-API surface parity audit for verifier test doubles (G2-07).

Performs AST and optional runtime reflection checks verifying that test doubles
subclassing or monkeypatching upstream classes:
  1. Preserve sync/async (`inspect.iscoroutinefunction` / `AsyncFunctionDef`) method parity.
  2. Preserve sync/async counterpart pairs (e.g., overriding `cat_ranges` without `_cat_ranges`).
  3. Do not leave standard upstream methods raising `NotImplementedError`
     (unless annotated with `# mock-parity-exempt: <reason>`).
"""

from __future__ import annotations

import argparse
import ast
from dataclasses import dataclass
import importlib
import importlib.util
import inspect
import json
from pathlib import Path
import re
import sys
from typing import Any

EXEMPT_COMMENT_RE = re.compile(r"#\s*mock-parity-exempt\s*:\s*(.+?)\s*$")
IGNORED_BASE_NAMES = frozenset({
    "object",
    "TestCase",
    "IsolatedAsyncioTestCase",
    "Exception",
    "RuntimeError",
    "ValueError",
    "Protocol",
    "ABC",
    "Enum",
    "IntEnum",
    "StrEnum",
    "NamedTuple",
    "TypedDict",
    "Generic",
})
DUNDER_CHECKED = frozenset({"__call__", "__enter__", "__exit__", "__aenter__", "__aexit__"})


@dataclass(frozen=True)
class ParityFinding:
    file: str
    line: int
    symbol: str
    code: str
    message: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "file": self.file,
            "line": self.line,
            "symbol": self.symbol,
            "code": self.code,
            "message": self.message,
        }


def _extract_exempt_lines(source: str) -> dict[int, str]:
    exempt: dict[int, str] = {}
    for lineno, line in enumerate(source.splitlines(), start=1):
        match = EXEMPT_COMMENT_RE.search(line)
        if match and match.group(1).strip():
            exempt[lineno] = match.group(1).strip()
    return exempt


def _is_line_exempt(lineno: int, exempt_lines: dict[int, str]) -> bool:
    return lineno in exempt_lines or (lineno - 1) in exempt_lines


def _body_raises_only_not_implemented(stmts: list[ast.stmt]) -> bool:
    """Return True if a method body (ignoring docstrings, pass, and ellipsis) only raises NotImplementedError."""
    effective: list[ast.stmt] = []
    for stmt in stmts:
        if isinstance(stmt, ast.Pass):
            continue
        if isinstance(stmt, ast.Expr) and isinstance(stmt.value, ast.Constant):
            if isinstance(stmt.value.value, str) or stmt.value.value is Ellipsis:
                continue
        effective.append(stmt)
    if len(effective) != 1 or not isinstance(effective[0], ast.Raise):
        return False
    exc = effective[0].exc
    if exc is None:
        return False
    if isinstance(exc, ast.Name):
        return exc.id == "NotImplementedError"
    if isinstance(exc, ast.Call):
        if isinstance(exc.func, ast.Name):
            return exc.func.id == "NotImplementedError"
        if isinstance(exc.func, ast.Attribute):
            return exc.func.attr == "NotImplementedError"
    return False


def _dotted_name(node: ast.AST) -> str | None:
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        parent = _dotted_name(node.value)
        return f"{parent}.{node.attr}" if parent else None
    return None


def _is_abstract_method(obj: Any) -> bool:
    return bool(getattr(obj, "__isabstractmethod__", False))


def _unwrap_callable(raw: Any) -> Any:
    if isinstance(raw, (staticmethod, classmethod)):
        return raw.__func__
    if isinstance(raw, property):
        return raw.fget
    return raw


def _is_async_callable(fn: Any) -> bool:
    fn = _unwrap_callable(fn)
    if fn is None:
        return False
    return inspect.iscoroutinefunction(fn) or inspect.isasyncgenfunction(fn)


def _method_raises_not_implemented_runtime(fn: Any) -> bool:
    fn = _unwrap_callable(fn)
    if fn is None or not callable(fn):
        return False
    try:
        src = inspect.getsource(fn)
    except (OSError, TypeError):
        return False
    lines = src.splitlines()
    # Dedent before AST parsing
    min_indent = min(
        (len(line) - len(line.lstrip()) for line in lines if line.strip()),
        default=0,
    )
    dedented = "\n".join(line[min_indent:] for line in lines)
    try:
        tree = ast.parse(dedented)
    except SyntaxError:
        return False
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            return _body_raises_only_not_implemented(node.body)
    return False


def _source_line_of(obj: Any) -> tuple[str, int]:
    try:
        filename = inspect.getsourcefile(obj) or "<runtime>"
    except TypeError:
        filename = "<runtime>"
    try:
        _, lineno = inspect.getsourcelines(obj)
    except (OSError, TypeError):
        lineno = 1
    return (filename, lineno)


def _should_check_method(name: str) -> bool:
    if name.startswith("__") and name.endswith("__"):
        return name in DUNDER_CHECKED
    return True


def audit_subclass_parity(
    double_cls: type,
    base_cls: type,
    *,
    exempt_methods: set[str] | frozenset[str] = frozenset(),
    filename: str | None = None,
) -> list[ParityFinding]:
    """Runtime reflection check comparing a test double class against an upstream base class."""
    findings: list[ParityFinding] = []
    cls_file, cls_line = _source_line_of(double_cls)
    report_file = filename or cls_file

    exempt_lines: dict[int, str] = {}
    if Path(cls_file).is_file():
        try:
            exempt_lines = _extract_exempt_lines(Path(cls_file).read_text(encoding="utf-8"))
        except OSError:
            pass

    if _is_line_exempt(cls_line, exempt_lines):
        return []

    own_attrs = double_cls.__dict__

    for name, raw_member in own_attrs.items():
        if not _should_check_method(name) or name in exempt_methods:
            continue
        member_fn = _unwrap_callable(raw_member)
        if not callable(member_fn):
            continue

        _, member_line = _source_line_of(member_fn)
        if _is_line_exempt(member_line, exempt_lines):
            continue

        base_member = getattr(base_cls, name, None)
        if base_member is not None and callable(_unwrap_callable(base_member)):
            base_is_async = _is_async_callable(base_member)
            double_is_async = _is_async_callable(member_fn)
            if base_is_async != double_is_async:
                findings.append(
                    ParityFinding(
                        file=report_file,
                        line=member_line,
                        symbol=f"{double_cls.__name__}.{name}",
                        code="ASYNC_SYNC_PARITY_MISMATCH",
                        message=(
                            f"{double_cls.__name__}.{name} is "
                            f"{'async' if double_is_async else 'sync'} but "
                            f"{base_cls.__name__}.{name} is "
                            f"{'async' if base_is_async else 'sync'}"
                        ),
                    )
                )

            if not _is_abstract_method(base_member) and _method_raises_not_implemented_runtime(member_fn):
                findings.append(
                    ParityFinding(
                        file=report_file,
                        line=member_line,
                        symbol=f"{double_cls.__name__}.{name}",
                        code="NOT_IMPLEMENTED_STUB",
                        message=(
                            f"{double_cls.__name__}.{name} raises NotImplementedError "
                            f"on standard upstream method {base_cls.__name__}.{name}"
                        ),
                    )
                )

        # Sync/async counterpart pair check (e.g. fsspec AsyncFileSystem: `foo` vs `_foo`)
        if not name.startswith("_"):
            async_counterpart = f"_{name}"
            base_async = getattr(base_cls, async_counterpart, None)
            if (
                base_async is not None
                and _is_async_callable(base_async)
                and not _is_async_callable(member_fn)
                and async_counterpart not in own_attrs
                and async_counterpart not in exempt_methods
            ):
                findings.append(
                    ParityFinding(
                        file=report_file,
                        line=member_line,
                        symbol=f"{double_cls.__name__}.{name}",
                        code="ASYNC_COUNTERPART_MISSING",
                        message=(
                            f"{double_cls.__name__} overrides sync `{name}` without "
                            f"overriding async counterpart `{async_counterpart}` defined on {base_cls.__name__}"
                        ),
                    )
                )

    return findings


def audit_fake_against_upstream(
    fake_cls: type,
    upstream_cls: type,
    *,
    required_methods: set[str] | frozenset[str] | None = None,
    exempt_methods: set[str] | frozenset[str] = frozenset(),
    filename: str | None = None,
) -> list[ParityFinding]:
    """Audit a duck-typed fake class against an upstream class for missing or mismatched methods."""
    findings = audit_subclass_parity(
        fake_cls,
        upstream_cls,
        exempt_methods=exempt_methods,
        filename=filename,
    )
    cls_file, cls_line = _source_line_of(fake_cls)
    report_file = filename or cls_file

    candidates = required_methods
    if candidates is None:
        candidates = {
            name
            for name, raw in upstream_cls.__dict__.items()
            if not name.startswith("_")
            and callable(_unwrap_callable(raw))
            and not _is_abstract_method(raw)
        }

    for name in sorted(candidates):
        if name in exempt_methods:
            continue
        if not hasattr(fake_cls, name):
            findings.append(
                ParityFinding(
                    file=report_file,
                    line=cls_line,
                    symbol=f"{fake_cls.__name__}.{name}",
                    code="MISSING_UPSTREAM_METHOD",
                    message=(
                        f"fake class {fake_cls.__name__} is missing standard upstream method "
                        f"`{name}` from {upstream_cls.__name__}"
                    ),
                )
            )
    return findings


def _resolve_imported_symbol(
    target_name: str,
    imports: dict[str, tuple[str, str | None]],
) -> Any | None:
    """Best-effort resolution of an imported symbol for reflection parity checks."""
    parts = target_name.split(".")
    root = parts[0]
    if root not in imports:
        return None
    mod_name, attr_name = imports[root]
    try:
        obj: Any = importlib.import_module(mod_name)
    except Exception:
        return None
    if attr_name is not None:
        obj = getattr(obj, attr_name, None)
        if obj is None:
            return None
    for part in parts[1:]:
        obj = getattr(obj, part, None)
        if obj is None:
            return None
    return obj


def _collect_imports(tree: ast.Module) -> dict[str, tuple[str, str | None]]:
    imports: dict[str, tuple[str, str | None]] = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                local = alias.asname or alias.name.split(".")[0]
                imports[local] = (alias.name, None)
        elif isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
            for alias in node.names:
                if alias.name == "*":
                    continue
                local = alias.asname or alias.name
                imports[local] = (node.module, alias.name)
    return imports


def audit_source_ast(
    source: str,
    filename: str = "<memory>",
    *,
    resolve_imports: bool = False,
) -> list[ParityFinding]:
    """Static AST audit of test doubles and monkeypatches.

    SECURITY: `resolve_imports` defaults to False so static AST scanning NEVER
    imports or executes untrusted PR-controlled modules. Only pass
    `resolve_imports=True` or `--runtime` inside an isolated sandbox/container.
    """
    try:
        tree = ast.parse(source, filename=filename)
    except SyntaxError as exc:
        return [
            ParityFinding(
                file=filename,
                line=exc.lineno or 1,
                symbol="<module>",
                code="SYNTAX_ERROR",
                message=f"failed to parse Python file: {exc.msg}",
            )
        ]

    exempt_lines = _extract_exempt_lines(source)
    imports = _collect_imports(tree)
    findings: list[ParityFinding] = []

    # Collect top-level functions and classes defined in this file
    local_funcs: dict[str, bool] = {}  # name -> is_async
    local_classes: dict[str, ast.ClassDef] = {}
    for node in tree.body:
        if isinstance(node, ast.FunctionDef):
            local_funcs[node.name] = False
        elif isinstance(node, ast.AsyncFunctionDef):
            local_funcs[node.name] = True
        elif isinstance(node, ast.ClassDef):
            local_classes[node.name] = node

    def _class_methods_ast(cls_node: ast.ClassDef) -> dict[str, ast.FunctionDef | ast.AsyncFunctionDef]:
        methods: dict[str, ast.FunctionDef | ast.AsyncFunctionDef] = {}
        for item in cls_node.body:
            if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)):
                methods[item.name] = item
        return methods

    # 1. Audit subclasses defined in this file
    for cls_node in ast.walk(tree):
        if not isinstance(cls_node, ast.ClassDef):
            continue
        if not cls_node.bases or _is_line_exempt(cls_node.lineno, exempt_lines):
            continue

        own_methods = _class_methods_ast(cls_node)
        for base_expr in cls_node.bases:
            base_name = _dotted_name(base_expr)
            if not base_name:
                continue
            leaf_name = base_name.rsplit(".", 1)[-1]
            if leaf_name in IGNORED_BASE_NAMES:
                continue

            # Case A: Base class defined in same file
            if base_name in local_classes:
                base_node = local_classes[base_name]
                base_methods = _class_methods_ast(base_node)
                for mname, mnode in own_methods.items():
                    if not _should_check_method(mname) or _is_line_exempt(mnode.lineno, exempt_lines):
                        continue
                    is_async = isinstance(mnode, ast.AsyncFunctionDef)
                    if mname in base_methods:
                        base_is_async = isinstance(base_methods[mname], ast.AsyncFunctionDef)
                        if is_async != base_is_async:
                            findings.append(
                                ParityFinding(
                                    file=filename,
                                    line=mnode.lineno,
                                    symbol=f"{cls_node.name}.{mname}",
                                    code="ASYNC_SYNC_PARITY_MISMATCH",
                                    message=(
                                        f"{cls_node.name}.{mname} is "
                                        f"{'async' if is_async else 'sync'} but "
                                        f"{base_name}.{mname} is "
                                        f"{'async' if base_is_async else 'sync'}"
                                    ),
                                )
                            )
                        base_has_abstractmethod = any(
                            (_dotted_name(dec) or "").endswith("abstractmethod")
                            for dec in base_methods[mname].decorator_list
                        )
                        if not base_has_abstractmethod and _body_raises_only_not_implemented(mnode.body):
                            findings.append(
                                ParityFinding(
                                    file=filename,
                                    line=mnode.lineno,
                                    symbol=f"{cls_node.name}.{mname}",
                                    code="NOT_IMPLEMENTED_STUB",
                                    message=(
                                        f"{cls_node.name}.{mname} raises NotImplementedError "
                                        f"on standard base method {base_name}.{mname}"
                                    ),
                                )
                            )
                    if not mname.startswith("_"):
                        counterpart = f"_{mname}"
                        if (
                            counterpart in base_methods
                            and isinstance(base_methods[counterpart], ast.AsyncFunctionDef)
                            and not is_async
                            and counterpart not in own_methods
                        ):
                            findings.append(
                                ParityFinding(
                                    file=filename,
                                    line=mnode.lineno,
                                    symbol=f"{cls_node.name}.{mname}",
                                    code="ASYNC_COUNTERPART_MISSING",
                                    message=(
                                        f"{cls_node.name} overrides sync `{mname}` without "
                                        f"overriding async counterpart `{counterpart}` on {base_name}"
                                    ),
                                )
                            )
                continue

            # Case B: Base class imported from an installed upstream module
            resolved_base = _resolve_imported_symbol(base_name, imports) if resolve_imports else None
            if inspect.isclass(resolved_base):
                for mname, mnode in own_methods.items():
                    if not _should_check_method(mname) or _is_line_exempt(mnode.lineno, exempt_lines):
                        continue
                    is_async = isinstance(mnode, ast.AsyncFunctionDef)
                    base_member = getattr(resolved_base, mname, None)
                    if base_member is not None and callable(_unwrap_callable(base_member)):
                        base_is_async = _is_async_callable(base_member)
                        if is_async != base_is_async:
                            findings.append(
                                ParityFinding(
                                    file=filename,
                                    line=mnode.lineno,
                                    symbol=f"{cls_node.name}.{mname}",
                                    code="ASYNC_SYNC_PARITY_MISMATCH",
                                    message=(
                                        f"{cls_node.name}.{mname} is "
                                        f"{'async' if is_async else 'sync'} but "
                                        f"{base_name}.{mname} is "
                                        f"{'async' if base_is_async else 'sync'}"
                                    ),
                                )
                            )
                        if not _is_abstract_method(base_member) and _body_raises_only_not_implemented(mnode.body):
                            findings.append(
                                ParityFinding(
                                    file=filename,
                                    line=mnode.lineno,
                                    symbol=f"{cls_node.name}.{mname}",
                                    code="NOT_IMPLEMENTED_STUB",
                                    message=(
                                        f"{cls_node.name}.{mname} raises NotImplementedError "
                                        f"on standard upstream method {base_name}.{mname}"
                                    ),
                                )
                            )
                    if not mname.startswith("_"):
                        counterpart = f"_{mname}"
                        base_async = getattr(resolved_base, counterpart, None)
                        if (
                            base_async is not None
                            and _is_async_callable(base_async)
                            and not is_async
                            and counterpart not in own_methods
                        ):
                            findings.append(
                                ParityFinding(
                                    file=filename,
                                    line=mnode.lineno,
                                    symbol=f"{cls_node.name}.{mname}",
                                    code="ASYNC_COUNTERPART_MISSING",
                                    message=(
                                        f"{cls_node.name} overrides sync `{mname}` without "
                                        f"overriding async counterpart `{counterpart}` on {base_name}"
                                    ),
                                )
                            )
            else:
                # Even without runtime resolution, catch NotImplementedError stubs on non-ABC subclasses
                for mname, mnode in own_methods.items():
                    if not _should_check_method(mname) or _is_line_exempt(mnode.lineno, exempt_lines):
                        continue
                    if _body_raises_only_not_implemented(mnode.body):
                        findings.append(
                            ParityFinding(
                                file=filename,
                                line=mnode.lineno,
                                symbol=f"{cls_node.name}.{mname}",
                                code="NOT_IMPLEMENTED_STUB",
                                message=(
                                    f"{cls_node.name}.{mname} raises NotImplementedError "
                                    f"on subclass of {base_name}"
                                ),
                            )
                        )

    # 2. Audit monkeypatch.setattr / patch.object calls for sync/async parity
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        if _is_line_exempt(node.lineno, exempt_lines):
            continue
        call_name = _dotted_name(node.func) or ""
        if not (
            call_name.endswith(".setattr")
            or call_name.endswith(".patch.object")
            or call_name == "patch.object"
        ):
            continue
        if len(node.args) >= 3:
            target_node, attr_node, repl_node = node.args[0], node.args[1], node.args[2]
        elif len(node.args) == 2:
            target_node, attr_node = node.args[0], node.args[1]
            repl_node = next(
                (kw.value for kw in node.keywords if kw.arg in ("new", "value", "raising")),
                None,
            )
            if repl_node is None:
                continue
        else:
            continue
        target_name = _dotted_name(target_node)
        if not target_name or not isinstance(attr_node, ast.Constant) or not isinstance(attr_node.value, str):
            continue
        attr_name = attr_node.value

        # Determine replacement async-ness from local function/lambda
        repl_is_async: bool | None = None
        if isinstance(repl_node, ast.Lambda):
            repl_is_async = False
        elif isinstance(repl_node, ast.Name) and repl_node.id in local_funcs:
            repl_is_async = local_funcs[repl_node.id]
        if repl_is_async is None:
            continue

        # Determine target attribute async-ness from local class or imported upstream object
        target_is_async: bool | None = None
        if target_name in local_classes:
            tmethods = _class_methods_ast(local_classes[target_name])
            if attr_name in tmethods:
                target_is_async = isinstance(tmethods[attr_name], ast.AsyncFunctionDef)
        elif resolve_imports:
            resolved_target = _resolve_imported_symbol(target_name, imports)
            if resolved_target is not None:
                orig = getattr(resolved_target, attr_name, None)
                if orig is not None and callable(_unwrap_callable(orig)):
                    target_is_async = _is_async_callable(orig)

        if target_is_async is not None and target_is_async != repl_is_async:
            findings.append(
                ParityFinding(
                    file=filename,
                    line=node.lineno,
                    symbol=f"{target_name}.{attr_name}",
                    code="MONKEYPATCH_ASYNC_SYNC_MISMATCH",
                    message=(
                        f"monkeypatch replaces {'async' if target_is_async else 'sync'} "
                        f"{target_name}.{attr_name} with {'async' if repl_is_async else 'sync'} callable"
                    ),
                )
            )

    return findings


def audit_module_runtime(module: Any) -> list[ParityFinding]:
    """Inspect all classes defined directly in an imported Python module for subclass parity."""
    findings: list[ParityFinding] = []
    mod_name = getattr(module, "__name__", "")
    for _, obj in inspect.getmembers(module, inspect.isclass):
        if getattr(obj, "__module__", None) != mod_name:
            continue
        for base in obj.__mro__[1:]:
            if base.__name__ in IGNORED_BASE_NAMES:
                continue
            findings.extend(audit_subclass_parity(obj, base))
    return findings


def audit_file(path: Path, *, runtime: bool = False) -> list[ParityFinding]:
    source = path.read_text(encoding="utf-8")
    findings = audit_source_ast(source, filename=str(path), resolve_imports=runtime)
    if runtime:
        spec = importlib.util.spec_from_file_location(f"_mock_parity_{path.stem}", path)
        if spec is not None and spec.loader is not None:
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
            seen = {(f.file, f.line, f.symbol, f.code) for f in findings}
            for rt_finding in audit_module_runtime(module):
                key = (rt_finding.file, rt_finding.line, rt_finding.symbol, rt_finding.code)
                if key not in seen:
                    seen.add(key)
                    findings.append(rt_finding)
    return findings


def _collect_python_files(paths: list[Path]) -> list[Path]:
    files: list[Path] = []
    for p in paths:
        if not p.exists():
            raise FileNotFoundError(f"audit target does not exist: {p}")
        if p.is_file():
            if p.suffix != ".py":
                raise ValueError(f"audit target is not a .py file: {p}")
            files.append(p)
        elif p.is_dir():
            files.extend(sorted(p.rglob("*.py")))
    return files


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("paths", nargs="+", type=Path, help="Python test files or directories to audit")
    parser.add_argument(
        "--runtime",
        action="store_true",
        help="Import modules and run live reflection checks (sandbox/in-container use ONLY; never on untrusted PR code)",
    )
    parser.add_argument("--json", action="store_true", help="Emit JSON report")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        files = _collect_python_files(args.paths)
    except (FileNotFoundError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    if not files:
        print("error: zero Python files found to audit", file=sys.stderr)
        return 2

    findings: list[ParityFinding] = []
    for path in files:
        findings.extend(audit_file(path, runtime=args.runtime))

    payload = {
        "files_scanned": [str(p) for p in files],
        "findings": [f.to_dict() for f in findings],
        "ok": not findings,
    }
    if args.json:
        print(json.dumps(payload, indent=2))
    elif findings:
        for finding in findings:
            print(
                f"FAIL [{finding.code}] {finding.file}:{finding.line} "
                f"({finding.symbol}): {finding.message}",
                file=sys.stderr,
            )
    else:
        print(f"OK: {len(files)} file(s) passed mock surface parity audit")
    return 0 if not findings else 1


if __name__ == "__main__":
    sys.exit(main())
