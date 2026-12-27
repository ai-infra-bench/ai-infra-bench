#!/usr/bin/env python3
"""Gate 3: Verifier anti-pattern and implementation-fairness AST gate.

Diff-ratcheting AST + static checker across `tasks/*/tests/*.py` and
`tasks/*/tests/*.{cpp,cc,cu,h,hpp}` enforcing behavioral, implementation-independent
verification:

1. `dunder_new`:
   Rejects `X.__new__(...)` / `object.__new__(...)` constructor bypasses
   (excluding `super().__new__`).
2. `mock_only`:
   Rejects `test_*` / `check_*` functions whose assertions only inspect
   mock call history (`assert_called*`, `call_args`, `call_args_list`,
   `call_count`, `called`, `mock_calls`) without asserting any observable
   result, state change, or error.
3. `source_scan`:
   Rejects `ast.parse`, `inspect.getsource`, `inspect.getsourcelines`, or
   `.read_text()` on `__file__` / candidate `.py`/`.cpp`/`.cu` source paths
   unless annotated `# verifier-allow: source-scan (<concrete reason>)`.
4. `patch_object_no_create`:
   Flags `unittest.mock.patch.object(...)` / `monkeypatch.setattr(...)`
   patching imported symbols on candidate modules without `create=True`
   (or `raising=False` for `monkeypatch.setattr`), unless annotated
   `# verifier-allow: patch-no-create (<reason>)`.
5. `async_done_without_exception`:
   Flags `task.done()` / `.done()` assertions inside test/check functions that
   never inspect `.exception()` (or `.result()`), preventing false negatives on
   fail-closed exception propagation.
6. `pow2_alloc_filter`:
   Flags brittle `(size & (size - 1)) == 0` power-of-two allocation filters
   in Python and C++/CUDA verifiers.
7. `pseudo_gpu_stub`:
   Rejects `sys.modules` stubbing of `torch.cuda`, `triton`, `cupy`, `nccl`,
   or `flash_attn` inside tasks declaring `gpus >= 1`, and verifies that
   `gpus >= 1` tasks actually reference real GPU execution in `tests/`.
8. `short_timing_window`:
   Flags `task_type == "performance"` verifiers with `rounds < 5`, missing
   warmup/statistical aggregation (median/percentile/trimmed), or lacking any
   quantitative timing/throughput/memory check.

Escape hatch:
  Add `# verifier-allow: <rule> (<concrete reason>)` on the flagged line or
  the immediately preceding line. A non-empty parenthesized reason (>= 5 chars)
  is mandatory; bare `# verifier-allow: <rule>` is rejected.
"""

from __future__ import annotations

import argparse
import ast
from dataclasses import asdict, dataclass
import io
import json
from pathlib import Path, PurePosixPath
import re
import subprocess
import sys
import tokenize
import tomllib
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]

RULE_ALIASES: dict[str, str] = {
    "dunder-new": "dunder_new",
    "dunder_new": "dunder_new",
    "mock-only": "mock_only",
    "mock_only": "mock_only",
    "source-scan": "source_scan",
    "source_scan": "source_scan",
    "patch-no-create": "patch_object_no_create",
    "patch-object-no-create": "patch_object_no_create",
    "patch_object_no_create": "patch_object_no_create",
    "async-done-without-exception": "async_done_without_exception",
    "async_done_without_exception": "async_done_without_exception",
    "pow2-alloc-filter": "pow2_alloc_filter",
    "pow2_alloc_filter": "pow2_alloc_filter",
    "pseudo-gpu-stub": "pseudo_gpu_stub",
    "pseudo_gpu_stub": "pseudo_gpu_stub",
    "short-timing-window": "short_timing_window",
    "short_timing_window": "short_timing_window",
}

VERIFIER_ALLOW_RE = re.compile(
    r"#\s*verifier-allow:\s*([A-Za-z0-9_-]+)(?:\s*\((.+)\))?\s*$"
)
CPP_VERIFIER_ALLOW_RE = re.compile(
    r"//\s*verifier-allow:\s*([A-Za-z0-9_-]+)(?:\s*\((.+)\))?\s*$"
)

MOCK_CALL_METHODS: frozenset[str] = frozenset({
    "assert_called",
    "assert_called_once",
    "assert_called_with",
    "assert_called_once_with",
    "assert_any_call",
    "assert_has_calls",
    "assert_not_called",
})
MOCK_ATTRS: frozenset[str] = frozenset({
    "call_args",
    "call_args_list",
    "call_count",
    "called",
    "mock_calls",
    "method_calls",
})
UNITTEST_ASSERT_PREFIX = "assert"

GPU_STUB_MODULES: tuple[str, ...] = (
    "torch.cuda",
    "triton",
    "cupy",
    "nccl",
    "flash_attn",
)
REAL_GPU_EXEC_RE = re.compile(
    r"(?:\.cuda\s*\(|torch\.cuda\b|device\s*=\s*['\"]cuda|to\s*\(\s*['\"]cuda|"
    r"\btriton\b|\bcupy\b|\bnccl\b|\bflash_attn\b|\b__global__\b|\bcudaMalloc\b|"
    r"\bcudaDeviceSynchronize\b|\bnvcc\b|\bhipMalloc\b|torch\.npu\b|CUDA_VISIBLE_DEVICES)"
)

PERF_METRIC_RE = re.compile(
    r"(?:perf_counter|monotonic|process_time|time\.time\s*\(|cuda\.Event|elapsed_time|"
    r"max_memory_allocated|memory_allocated|peak_memory|rss|throughput|latency|"
    r"tokens_per_sec|ms_per_|benchmark|timer|speedup|duration|elapsed)",
    re.IGNORECASE,
)
PERF_WARMUP_OR_STATS_RE = re.compile(
    r"(?:warmup|warm_up|median|percentile|quantile|statistics\.|np\.median|trimmed|iqr|stdev|mean)",
    re.IGNORECASE,
)

CPP_POW2_RE = re.compile(
    r"\(\s*([A-Za-z_]\w*)\s*&\s*\(\s*\1\s*-\s*1\s*\)\s*\)\s*[!=]=\s*0"
)
CANDIDATE_SRC_EXT_RE = re.compile(r"\.(?:py|cpp|cc|cxx|cu|cuh|h|hpp|rs|ts|tsx|js)\b")

STDLIB_PATCH_TARGETS: frozenset[str] = frozenset({
    "os",
    "sys",
    "time",
    "json",
    "random",
    "logging",
    "pathlib",
    "builtins",
    "subprocess",
    "shutil",
    "socket",
    "tempfile",
    "platform",
    "importlib",
    "threading",
    "asyncio",
})

CPP_EXTENSIONS: frozenset[str] = frozenset({".cpp", ".cc", ".cxx", ".cu", ".cuh", ".h", ".hpp"})


@dataclass
class Finding:
    severity: str  # "error" or "warning"
    rule: str
    path: str
    line: int | None
    message: str


def _git(repo_root: Path, *args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["git", "-C", str(repo_root), *args],
        check=True,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )


def _resolve_diff_base(repo_root: Path, base: str, head: str) -> str:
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


def _git_file_exists(repo_root: Path, rev: str, rel_path: str) -> bool:
    proc = subprocess.run(
        ["git", "-C", str(repo_root), "cat-file", "-e", f"{rev}:{rel_path}"],
        check=False,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    return proc.returncode == 0


def _git_show_text(repo_root: Path, rev: str, rel_path: str) -> str | None:
    proc = subprocess.run(
        ["git", "-C", str(repo_root), "show", f"{rev}:{rel_path}"],
        check=False,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
    )
    return proc.stdout if proc.returncode == 0 else None


def _extract_python_comments(text: str) -> dict[int, str]:
    """Return {lineno: comment_text} for real Python comment tokens (ignoring string literals)."""
    comments: dict[int, str] = {}
    try:
        for tok in tokenize.generate_tokens(io.StringIO(text).readline):
            if tok.type == tokenize.COMMENT:
                comments[tok.start[0]] = tok.string
    except (tokenize.TokenError, IndentationError):
        pass
    return comments


def _has_allow_comment(
    lines: list[str],
    lineno: int | None,
    rule: str,
    *,
    is_cpp: bool = False,
    py_comments: dict[int, str] | None = None,
) -> bool:
    """Return True iff the line or immediately preceding line has a justified verifier-allow comment."""
    if lineno is None or lineno < 1:
        return False
    rx = CPP_VERIFIER_ALLOW_RE if is_cpp else VERIFIER_ALLOW_RE
    candidates = [lineno]
    if lineno > 1:
        candidates.append(lineno - 1)
    for ln in candidates:
        if not is_cpp and py_comments is not None:
            comment = py_comments.get(ln)
            if not comment:
                continue
            m = rx.search(comment)
            if m is not None:
                raw_rule = m.group(1).strip().lower()
                canonical = RULE_ALIASES.get(raw_rule, raw_rule)
                reason = (m.group(2) or "").strip()
                if canonical == rule and len(reason) >= 5:
                    return True
        elif 1 <= ln <= len(lines):
            for m in rx.finditer(lines[ln - 1]):
                raw_rule = m.group(1).strip().lower()
                canonical = RULE_ALIASES.get(raw_rule, raw_rule)
                reason = (m.group(2) or "").strip()
                if canonical == rule and len(reason) >= 5:
                    return True
    return False


def _node_mentions_mock_attr(node: ast.AST) -> bool:
    for sub in ast.walk(node):
        if isinstance(sub, ast.Attribute) and sub.attr in MOCK_ATTRS:
            return True
        if isinstance(sub, ast.Attribute) and sub.attr in MOCK_CALL_METHODS:
            return True
    return False


def _is_mock_only_function(fn: ast.FunctionDef | ast.AsyncFunctionDef) -> bool:
    """Return True if a test_/check_ function only asserts mock call history."""
    mock_assertions = 0
    non_mock_assertions = 0

    for node in ast.walk(fn):
        if isinstance(node, ast.Assert):
            if _node_mentions_mock_attr(node.test):
                mock_assertions += 1
            else:
                non_mock_assertions += 1
        elif isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
            attr = node.func.attr
            if attr in MOCK_CALL_METHODS:
                mock_assertions += 1
            elif attr.startswith(UNITTEST_ASSERT_PREFIX) and len(attr) > len(UNITTEST_ASSERT_PREFIX):
                # e.g. self.assertEqual(mock.call_count, 1)
                if any(_node_mentions_mock_attr(arg) for arg in node.args) or any(
                    _node_mentions_mock_attr(kw.value) for kw in node.keywords
                ):
                    mock_assertions += 1
                else:
                    non_mock_assertions += 1
            elif attr == "raises" and isinstance(node.func.value, ast.Name) and node.func.value.id == "pytest":
                non_mock_assertions += 1
        elif isinstance(node, ast.Raise):
            # Explicit `if cond: raise AssertionError(...)` counts as observable state check
            non_mock_assertions += 1

    return mock_assertions > 0 and non_mock_assertions == 0


def _is_pow2_bitmask_expr(node: ast.AST) -> bool:
    """Detect `(x & (x - 1)) == 0` or `(x & (x - 1)) != 0`."""
    if not isinstance(node, ast.Compare) or len(node.ops) != 1 or len(node.comparators) != 1:
        return False
    if not isinstance(node.ops[0], (ast.Eq, ast.NotEq)):
        return False
    comp = node.comparators[0]
    if not (isinstance(comp, ast.Constant) and comp.value == 0):
        return False
    left = node.left
    if not isinstance(left, ast.BinOp) or not isinstance(left.op, ast.BitAnd):
        return False

    def is_x_minus_1(expr: ast.AST, target_src: str) -> bool:
        return (
            isinstance(expr, ast.BinOp)
            and isinstance(expr.op, ast.Sub)
            and ast.unparse(expr.left) == target_src
            and isinstance(expr.right, ast.Constant)
            and expr.right.value == 1
        )

    left_src = ast.unparse(left.left)
    right_src = ast.unparse(left.right)
    return is_x_minus_1(left.right, left_src) or is_x_minus_1(left.left, right_src)


def _is_candidate_source_read(node: ast.Call) -> bool:
    """Detect `.read_text()` / `.read_bytes()` on `__file__` itself or candidate source paths."""
    if not isinstance(node.func, ast.Attribute) or node.func.attr not in {"read_text", "read_bytes"}:
        return False
    target_src = ast.unparse(node.func.value)
    # Ignore reads of data/JSON/manifest/fixture/reward files next to __file__
    if re.search(r"\.(?:json|yaml|yml|toml|txt|xml|csv|md|log|bin|png|jpg|parquet)\b", target_src, re.IGNORECASE):
        return False
    if any(tok in target_src.lower() for tok in ("reward", "/logs/", "manifest", "fixture", "ci-cases", "inventory")):
        return False
    # Direct Path(__file__).read_text() or reading candidate .py/.cpp/.cu/.rs/.ts source
    if "__file__" in target_src:
        # Path(__file__).read_text() or Path(__file__).parent / 'foo.py'
        if CANDIDATE_SRC_EXT_RE.search(target_src) or re.fullmatch(
            r"(?:Path|pathlib\.Path)\s*\(\s*__file__\s*\)(?:\.resolve\(\))?",
            target_src.strip(),
        ):
            return True
        return False
    if CANDIDATE_SRC_EXT_RE.search(target_src):
        return True
    return False


def _is_sys_modules_gpu_stub(node: ast.AST) -> str | None:
    """Detect sys.modules['torch.cuda'|'triton'|'cupy'|'nccl'|'flash_attn'] = ..."""
    target_mod: str | None = None
    if isinstance(node, ast.Assign):
        for target in node.targets:
            if (
                isinstance(target, ast.Subscript)
                and ast.unparse(target.value) == "sys.modules"
                and isinstance(target.slice, ast.Constant)
                and isinstance(target.slice.value, str)
            ):
                target_mod = target.slice.value
    elif isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
        if ast.unparse(node.func.value) == "sys.modules" and node.func.attr in {"setdefault", "update"}:
            if node.func.attr == "setdefault" and node.args:
                if isinstance(node.args[0], ast.Constant) and isinstance(node.args[0].value, str):
                    target_mod = node.args[0].value
            elif node.func.attr == "update" and node.args and isinstance(node.args[0], ast.Dict):
                for key in node.args[0].keys:
                    if isinstance(key, ast.Constant) and isinstance(key.value, str):
                        for gpu_mod in GPU_STUB_MODULES:
                            if key.value == gpu_mod or key.value.startswith(gpu_mod + "."):
                                return key.value
    if target_mod is not None:
        for gpu_mod in GPU_STUB_MODULES:
            if target_mod == gpu_mod or target_mod.startswith(gpu_mod + "."):
                return target_mod
    return None


def _check_python_file(
    rel_path: str,
    text: str,
    *,
    gpus: int,
    task_type: str,
    severity: str,
) -> list[Finding]:
    findings: list[Finding] = []
    lines = text.splitlines()
    try:
        tree = ast.parse(text, filename=rel_path)
    except SyntaxError as exc:
        findings.append(
            Finding(
                severity=severity,
                rule="syntax_error",
                path=rel_path,
                line=exc.lineno,
                message=f"Python verifier test file has SyntaxError: {exc.msg}",
            )
        )
        return findings

    py_comments = _extract_python_comments(text)

    def emit(rule: str, lineno: int | None, message: str) -> None:
        if _has_allow_comment(lines, lineno, rule, is_cpp=False, py_comments=py_comments):
            return
        findings.append(Finding(severity=severity, rule=rule, path=rel_path, line=lineno, message=message))

    # Walk top-level and nested functions for function-scoped rules
    for node in ast.walk(tree):
        # Rule 1: dunder_new
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "__new__":
            # Exclude super().__new__(...)
            is_super = (
                isinstance(node.func.value, ast.Call)
                and isinstance(node.func.value.func, ast.Name)
                and node.func.value.func.id == "super"
            )
            if not is_super:
                emit(
                    "dunder_new",
                    node.lineno,
                    f"Constructor bypass `{ast.unparse(node.func)}(...)` constructs brittle synthetic "
                    "objects; instantiate via public constructors or factory APIs instead",
                )

        # Rule 2: mock_only (for test_* / check_* functions)
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            if node.name.startswith(("test_", "check_")) and _is_mock_only_function(node):
                emit(
                    "mock_only",
                    node.lineno,
                    f"Function `{node.name}` only asserts mock call history without verifying "
                    "observable behavior, output values, state transitions, or errors",
                )

            # Rule 5: async_done_without_exception
            if node.name.startswith(("test_", "check_")):
                done_lines: list[int] = []
                has_exception_check = False
                for sub in ast.walk(node):
                    if isinstance(sub, ast.Call) and isinstance(sub.func, ast.Attribute):
                        if sub.func.attr == "done" and not sub.args and not sub.keywords:
                            done_lines.append(sub.lineno)
                        elif sub.func.attr in {"exception", "result"}:
                            has_exception_check = True
                    elif isinstance(sub, ast.Await):
                        has_exception_check = True
                # Specifically flag asserting `.done()` without checking `.exception()`/`.result()`/`await`
                if done_lines and not has_exception_check:
                    # Confirm `.done()` is actually asserted
                    asserted_done_lines: list[int] = []
                    for sub in ast.walk(node):
                        if isinstance(sub, ast.Assert):
                            for inner in ast.walk(sub.test):
                                if (
                                    isinstance(inner, ast.Call)
                                    and isinstance(inner.func, ast.Attribute)
                                    and inner.func.attr == "done"
                                    and not inner.args
                                ):
                                    asserted_done_lines.append(sub.lineno)
                        elif (
                            isinstance(sub, ast.Call)
                            and isinstance(sub.func, ast.Attribute)
                            and sub.func.attr.startswith("assert")
                        ):
                            for inner in ast.walk(sub):
                                if (
                                    isinstance(inner, ast.Call)
                                    and isinstance(inner.func, ast.Attribute)
                                    and inner.func.attr == "done"
                                    and not inner.args
                                ):
                                    asserted_done_lines.append(sub.lineno)
                    if asserted_done_lines:
                        emit(
                            "async_done_without_exception",
                            asserted_done_lines[0],
                            f"Function `{node.name}` asserts `.done()` without inspecting "
                            "`.exception()` or `.result()`; verify failure propagation explicitly",
                        )

        # Rule 3: source_scan
        if isinstance(node, ast.Call):
            fn_src = ast.unparse(node.func)
            if fn_src in {"ast.parse", "inspect.getsource", "inspect.getsourcelines"}:
                emit(
                    "source_scan",
                    node.lineno,
                    f"Verifier inspects source code via `{fn_src}(...)`; test runtime behavior "
                    "instead (or add `# verifier-allow: source-scan (<reason>)`)",
                )
            elif _is_candidate_source_read(node):
                emit(
                    "source_scan",
                    node.lineno,
                    f"Verifier reads source text via `{ast.unparse(node)}`; test runtime behavior "
                    "instead (or add `# verifier-allow: source-scan (<reason>)`)",
                )

            # Rule 4: patch_object_no_create
            if fn_src in {"patch.object", "mock.patch.object", "unittest.mock.patch.object"}:
                has_create_true = any(
                    kw.arg == "create"
                    and isinstance(kw.value, ast.Constant)
                    and kw.value.value is True
                    for kw in node.keywords
                )
                is_stdlib_target = (
                    bool(node.args)
                    and isinstance(node.args[0], ast.Name)
                    and node.args[0].id in STDLIB_PATCH_TARGETS
                )
                if not has_create_true and not is_stdlib_target:
                    emit(
                        "patch_object_no_create",
                        node.lineno,
                        f"`{fn_src}(...)` without `create=True` breaks valid module refactors; "
                        "pass `create=True` or annotate `# verifier-allow: patch-no-create (<reason>)`",
                    )
            elif isinstance(node.func, ast.Attribute) and node.func.attr == "setattr":
                recv = ast.unparse(node.func.value)
                if recv == "monkeypatch" or recv.endswith(".monkeypatch"):
                    has_raising_false = any(
                        kw.arg == "raising"
                        and isinstance(kw.value, ast.Constant)
                        and kw.value.value is False
                        for kw in node.keywords
                    )
                    # Check target isn't stdlib module like os/sys/builtins
                    is_stdlib = False
                    if node.args:
                        first_arg = node.args[0]
                        if isinstance(first_arg, ast.Name) and first_arg.id in STDLIB_PATCH_TARGETS:
                            is_stdlib = True
                        elif isinstance(first_arg, ast.Constant) and isinstance(first_arg.value, str):
                            head_mod = first_arg.value.split(".", 1)[0]
                            if head_mod in STDLIB_PATCH_TARGETS:
                                is_stdlib = True
                    if not has_raising_false and not is_stdlib:
                        emit(
                            "patch_object_no_create",
                            node.lineno,
                            "`monkeypatch.setattr(...)` on candidate symbol without `raising=False` "
                            "breaks valid refactors; pass `raising=False` or annotate "
                            "`# verifier-allow: patch-no-create (<reason>)`",
                        )

        # Rule 6: pow2_alloc_filter
        if _is_pow2_bitmask_expr(node):
            emit(
                "pow2_alloc_filter",
                getattr(node, "lineno", None),
                "Brittle power-of-two allocation filter `(x & (x - 1)) == 0`; assert actual "
                "memory bounds or invariants instead",
            )

        # Rule 7a: pseudo_gpu_stub inside gpus >= 1 tasks
        if gpus >= 1:
            stubbed = _is_sys_modules_gpu_stub(node)
            if stubbed is not None:
                emit(
                    "pseudo_gpu_stub",
                    getattr(node, "lineno", None),
                    f"GPU task (gpus={gpus}) stubs `{stubbed}` via `sys.modules`; GPU task "
                    "verifiers must exercise real GPU execution",
                )

        # Rule 8a: short_timing_window (`rounds < 5` keyword/assignment in performance tasks)
        if task_type == "performance":
            if isinstance(node, ast.Assign):
                for target in node.targets:
                    if isinstance(target, ast.Name) and target.id.lower() in {
                        "rounds",
                        "num_rounds",
                        "bench_rounds",
                        "timing_rounds",
                        "n_rounds",
                        "repeats",
                        "num_repeats",
                    }:
                        if isinstance(node.value, ast.Constant) and type(node.value.value) is int:
                            if 0 < node.value.value < 5:
                                emit(
                                    "short_timing_window",
                                    node.lineno,
                                    f"Performance benchmark uses `{target.id} = {node.value.value}` "
                                    "(< 5 rounds); use >= 5 rounds with warmup and median/statistical aggregation",
                                )
            elif isinstance(node, ast.Call):
                for kw in node.keywords:
                    if (
                        kw.arg
                        and kw.arg.lower() in {"rounds", "num_rounds", "n_rounds", "repeats", "num_repeats"}
                        and isinstance(kw.value, ast.Constant)
                        and type(kw.value.value) is int
                        and 0 < kw.value.value < 5
                    ):
                        emit(
                            "short_timing_window",
                            node.lineno,
                            f"Performance benchmark passes `{kw.arg}={kw.value.value}` (< 5 rounds); "
                            "use >= 5 rounds with warmup and statistical aggregation",
                        )

    return findings


def _check_cpp_file(rel_path: str, text: str, *, severity: str) -> list[Finding]:
    findings: list[Finding] = []
    lines = text.splitlines()
    for lineno, line in enumerate(lines, start=1):
        stripped = line.lstrip()
        if stripped.startswith("//"):
            continue
        if CPP_POW2_RE.search(line):
            if not _has_allow_comment(lines, lineno, "pow2_alloc_filter", is_cpp=True):
                findings.append(
                    Finding(
                        severity=severity,
                        rule="pow2_alloc_filter",
                        path=rel_path,
                        line=lineno,
                        message=(
                            "Brittle power-of-two allocation filter `(x & (x - 1)) == 0` in "
                            "C++/CUDA verifier; assert actual memory bounds or invariants instead"
                        ),
                    )
                )
    return findings


def _check_task_level_rules(
    task_dir: Path,
    *,
    repo_root: Path,
    gpus: int,
    task_type: str,
    severity: str,
) -> list[Finding]:
    findings: list[Finding] = []
    tests_dir = task_dir / "tests"
    if not tests_dir.is_dir():
        return findings

    all_text_chunks: list[str] = []
    for p in sorted(tests_dir.rglob("*")):
        if not p.is_file() or p.is_symlink():
            continue
        if p.suffix in {".py", ".sh"} or p.suffix in CPP_EXTENSIONS:
            try:
                all_text_chunks.append(p.read_text(encoding="utf-8", errors="ignore"))
            except OSError:
                pass
    combined = "\n".join(all_text_chunks)
    rel_tests = tests_dir.relative_to(repo_root).as_posix()

    # Rule 7b: gpus >= 1 must reference real GPU execution in tests/
    if gpus >= 1 and not REAL_GPU_EXEC_RE.search(combined):
        findings.append(
            Finding(
                severity=severity,
                rule="pseudo_gpu_stub",
                path=rel_tests,
                line=None,
                message=(
                    f"Task declares gpus={gpus} in task.toml, but tests/ contains no "
                    "reference to real GPU execution (torch.cuda / triton / cupy / nccl / CUDA)"
                ),
            )
        )

    # Rule 8b: performance task must have quantitative timing/throughput/memory check + warmup/stats
    if task_type == "performance":
        if not PERF_METRIC_RE.search(combined):
            findings.append(
                Finding(
                    severity=severity,
                    rule="short_timing_window",
                    path=rel_tests,
                    line=None,
                    message=(
                        "task_type='performance' verifier lacks any quantitative timing, "
                        "throughput, or memory measurement"
                    ),
                )
            )
        elif not PERF_WARMUP_OR_STATS_RE.search(combined):
            findings.append(
                Finding(
                    severity=severity,
                    rule="short_timing_window",
                    path=rel_tests,
                    line=None,
                    message=(
                        "task_type='performance' verifier lacks warmup or statistical aggregation "
                        "(median/percentile/trimmed mean)"
                    ),
                )
            )

    return findings


def _load_task_meta(task_dir: Path) -> tuple[int, str]:
    toml_path = task_dir / "task.toml"
    if not toml_path.is_file():
        return 0, "bugfix"
    try:
        cfg = tomllib.loads(toml_path.read_text(encoding="utf-8"))
    except (OSError, tomllib.TOMLDecodeError):
        return 0, "bugfix"
    gpus = int(cfg.get("environment", {}).get("gpus", 0) or 0)
    task_type = str(cfg.get("metadata", {}).get("task_type", "bugfix") or "bugfix")
    return gpus, task_type


def check_task(
    task_dir: Path,
    *,
    repo_root: Path = REPO_ROOT,
    severity: str = "error",
) -> list[Finding]:
    findings: list[Finding] = []
    gpus, task_type = _load_task_meta(task_dir)
    tests_dir = task_dir / "tests"
    if tests_dir.is_dir():
        for p in sorted(tests_dir.rglob("*")):
            if not p.is_file() or p.is_symlink():
                continue
            rel_p = p.relative_to(repo_root).as_posix()
            if p.suffix == ".py":
                text = p.read_text(encoding="utf-8", errors="ignore")
                findings.extend(
                    _check_python_file(rel_p, text, gpus=gpus, task_type=task_type, severity=severity)
                )
            elif p.suffix in CPP_EXTENSIONS:
                text = p.read_text(encoding="utf-8", errors="ignore")
                findings.extend(_check_cpp_file(rel_p, text, severity=severity))
    findings.extend(
        _check_task_level_rules(
            task_dir, repo_root=repo_root, gpus=gpus, task_type=task_type, severity=severity
        )
    )
    return findings


def _count_base_file_violations(
    repo_root: Path, base: str, rel_path: str, *, gpus: int, task_type: str
) -> dict[str, int]:
    text = _git_show_text(repo_root, base, rel_path)
    if text is None:
        return {}
    if rel_path.endswith(".py"):
        sub = _check_python_file(rel_path, text, gpus=gpus, task_type=task_type, severity="error")
    elif Path(rel_path).suffix in CPP_EXTENSIONS:
        sub = _check_cpp_file(rel_path, text, severity="error")
    else:
        sub = []
    counts: dict[str, int] = {}
    for f in sub:
        counts[f.rule] = counts.get(f.rule, 0) + 1
    return counts


def run_verifier_anti_patterns(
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
    checked_tasks: list[str] = []

    if mode == "pr":
        assert base is not None and head is not None
        diff_base = _resolve_diff_base(repo_root, base, head)
        changed = _git(repo_root, "diff", "--name-only", diff_base, head).stdout.splitlines()
        touched_by_task: dict[str, list[str]] = {}
        for raw in changed:
            rel_str = raw.strip().lstrip("/")
            parts = PurePosixPath(rel_str).parts
            if len(parts) >= 3 and parts[0] == "tasks":
                touched_by_task.setdefault(parts[1], []).append(rel_str)

        for slug in sorted(touched_by_task):
            task_dir = repo_root / "tasks" / slug
            if not task_dir.is_dir() or not (task_dir / "task.toml").is_file():
                continue
            checked_tasks.append(slug)
            is_new = not _git_file_exists(repo_root, diff_base, f"tasks/{slug}/task.toml")
            gpus, task_type = _load_task_meta(task_dir)
            if is_new or strict:
                findings.extend(check_task(task_dir, repo_root=repo_root, severity="error"))
            else:
                # Diff-ratchet: check touched test files against diff_base counts
                for rel_str in sorted(touched_by_task[slug]):
                    full_path = repo_root / rel_str
                    if not full_path.is_file() or full_path.is_symlink():
                        continue
                    parts = PurePosixPath(rel_str).parts
                    if len(parts) < 4 or parts[2] != "tests":
                        continue
                    if full_path.suffix == ".py":
                        head_findings = _check_python_file(
                            rel_str,
                            full_path.read_text(encoding="utf-8", errors="ignore"),
                            gpus=gpus,
                            task_type=task_type,
                            severity="warning",
                        )
                    elif full_path.suffix in CPP_EXTENSIONS:
                        head_findings = _check_cpp_file(
                            rel_str,
                            full_path.read_text(encoding="utf-8", errors="ignore"),
                            severity="warning",
                        )
                    else:
                        continue
                    base_counts = _count_base_file_violations(
                        repo_root, diff_base, rel_str, gpus=gpus, task_type=task_type
                    )
                    seen: dict[str, int] = {}
                    for f in head_findings:
                        seen[f.rule] = seen.get(f.rule, 0) + 1
                        if seen[f.rule] > base_counts.get(f.rule, 0):
                            findings.append(
                                Finding(
                                    severity="error",
                                    rule=f.rule,
                                    path=f.path,
                                    line=f.line,
                                    message=f"Newly introduced anti-pattern: {f.message}",
                                )
                            )
                        else:
                            findings.append(f)
                # Task-level checks reported as warnings on untouched legacy tasks
                findings.extend(
                    _check_task_level_rules(
                        task_dir,
                        repo_root=repo_root,
                        gpus=gpus,
                        task_type=task_type,
                        severity="warning",
                    )
                )
    else:
        tasks_root = repo_root / "tasks"
        if tasks:
            selected_dirs = [tasks_root / slug for slug in tasks]
        else:
            selected_dirs = sorted(
                p for p in tasks_root.iterdir() if p.is_dir() and (p / "task.toml").is_file()
            ) if tasks_root.is_dir() else []

        sev = "error" if strict else "warning"
        for task_dir in selected_dirs:
            if not task_dir.is_dir():
                findings.append(
                    Finding(
                        severity="error",
                        rule="unknown-task",
                        path=f"tasks/{task_dir.name}",
                        line=None,
                        message=f"Task directory not found: {task_dir}",
                    )
                )
                continue
            checked_tasks.append(task_dir.name)
            findings.extend(check_task(task_dir, repo_root=repo_root, severity=sev))

    errors = [f for f in findings if f.severity == "error"]
    warnings = [f for f in findings if f.severity == "warning"]
    by_rule: dict[str, int] = {}
    for f in findings:
        by_rule[f.rule] = by_rule.get(f.rule, 0) + 1
    return {
        "gate": "gate3_verifier_anti_patterns",
        "mode": mode,
        "strict": strict,
        "checked_tasks": checked_tasks,
        "error_count": len(errors),
        "warning_count": len(warnings),
        "by_rule": dict(sorted(by_rule.items())),
        "status": "fail" if errors else "pass",
        "findings": [asdict(f) for f in findings],
    }


def render_markdown_summary(report: dict[str, Any]) -> str:
    icon = "PASS" if report["status"] == "pass" else "FAIL"
    lines = [
        f"### Gate 3 — Verifier Anti-Pattern & Implementation-Fairness AST Gate: **{icon}**",
        "",
        f"- Mode: `{report['mode']}` | Checked tasks: `{len(report['checked_tasks'])}` "
        f"| Errors: `{report['error_count']}` | Advisories: `{report['warning_count']}`",
    ]
    if report["by_rule"]:
        summary_bits = ", ".join(f"`{k}`: {v}" for k, v in report["by_rule"].items())
        lines.append(f"- Rule counts: {summary_bits}")
    if report["findings"]:
        lines.append("")
        lines.append("| Severity | Rule | Location | Message |")
        lines.append("|---|---|---|---|")
        for f in report["findings"][:30]:
            loc = f"{f['path']}:{f['line']}" if f["line"] is not None else f["path"]
            msg = str(f["message"]).replace("|", "\\|")
            lines.append(f"| {f['severity'].upper()} | `{f['rule']}` | `{loc}` | {msg} |")
    lines.append("")
    return "\n".join(lines)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-root", type=Path, default=REPO_ROOT)
    parser.add_argument("--base", help="Base git ref/SHA for PR diff-ratchet mode")
    parser.add_argument("--head", help="Head git ref/SHA for PR diff-ratchet mode")
    parser.add_argument("--task", action="append", dest="tasks", help="Specific task slug(s) to check")
    parser.add_argument("--all", action="store_true", help="Audit all tasks in repository")
    parser.add_argument("--strict", action="store_true", help="Treat all findings as hard errors")
    parser.add_argument("--json", action="store_true", help="Emit JSON report")
    parser.add_argument("--markdown-summary", type=Path, help="Append markdown summary to path")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.all and (args.base or args.head or args.tasks):
        parser.error("--all cannot be combined with --base/--head/--task")
    head = args.head or ("HEAD" if args.base else None)
    report = run_verifier_anti_patterns(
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
            f"[Gate 3] status={report['status']} mode={report['mode']} "
            f"tasks={len(report['checked_tasks'])} errors={report['error_count']} "
            f"warnings={report['warning_count']} by_rule={report['by_rule']}"
        )
        for f in report["findings"][:40]:
            loc = f"{f['path']}:{f['line']}" if f["line"] is not None else f["path"]
            print(f"  [{f['severity'].upper()}] {f['rule']} ({loc}): {f['message']}")
        if len(report["findings"]) > 40:
            print(f"  ... ({len(report['findings']) - 40} more findings omitted)")
    return 0 if report["status"] == "pass" else 1


if __name__ == "__main__":
    raise SystemExit(main())
