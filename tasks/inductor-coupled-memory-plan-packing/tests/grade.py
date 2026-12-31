#!/usr/bin/env python3
"""Trusted root-parent Mode A Roofline verifier for inductor-coupled-memory-plan-packing.

Pure stdlib trusted parent (never imports candidate PyTorch or Inductor code):
1. Scans candidate repo with full-tree os.walk(followlinks=False) rejecting planted
   symlinks/special files; constructs candidate snapshot from pristine baseline
   torch/_inductor overlaid with ONLY memory.py and codegen/memory_planning.py (and
   rejects edits/additions/deletions to any other file inside torch/_inductor/).
2. Runs three strictly separated unprivileged worker phases:
   - baseline (pristine snapshot): captures B_base, B_ceil, baseline graph count,
     baseline DAG edges & node sets, baseline output/unpooled bytes, and timing.
   - compile (overlaid candidate snapshot): captures ONLY raw generated wrapper codes,
     raw scheduled node-name lists, call counts, and pre-import-timed durations.
   - exec (pristine baseline snapshot, ZERO candidate code): executes the exact
     AST-verified wrapper code files (staged root-owned 0o444) against freshly
     randomized inputs unseen by the compile worker, checking Tensor type, shape,
     dtype, assert_close parity, dynamic shapes, and regression fwd+bwd parity.
3. Performs fail-closed module-level + call() AST soundness and byte-accounting
   validation strictly inside this trusted process, summing bytes across ALL graphs.
4. Enforces both pre-import internal timing and external parent wall-clock budgets,
   then publishes an atomic mode-0644 continuous [0, 1] reward with rubric.
"""

from __future__ import annotations

import argparse
import ast
import hashlib
import json
import math
import os
from pathlib import Path
import re
import secrets
import stat
import sys
import tempfile
import time
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))
import float_reward
import verifier_lib

WORKLOAD_NAMES: tuple[str, ...] = (
    "skip_fanout_moe",
    "cross_expert_gated_mlp",
    "branch_skip_router",
    "multiscale_attn_cascade",
    "dynamic_moe_cross",
    "dual_tower_tree",
)

REGRESSION_LABELS: tuple[str, ...] = (
    "R1_train_fwd_bwd",
    "R2_inplace_views",
    "R3_multi_output_protect",
    "R4_zero_size",
    "R5_pool_modes__none",
    "R5_pool_modes__intermediates",
    "R5_pool_modes__outputs",
    "R5_pool_modes__combined",
    "R6_dynamic_prime_sizes",
)

WORKLOAD_SYM_BINDINGS: dict[str, list[dict[str, int]]] = {
    "skip_fanout_moe": [{}],
    "cross_expert_gated_mlp": [{}],
    "branch_skip_router": [{}],
    "multiscale_attn_cascade": [{}],
    "dynamic_moe_cross": [
        {"__dyn__": 16},
        {"__dyn__": 1},
        {"__dyn__": 5},
        {"__dyn__": 13},
        {"__dyn__": 29},
    ],
    "dual_tower_tree": [{}],
}

REGRESSION_SYM_BINDINGS: dict[str, list[dict[str, int]]] = {
    label: (
        [{"__dyn__": 12}, {"__dyn__": 1}, {"__dyn__": 7}, {"__dyn__": 19}, {"__dyn__": 31}]
        if label == "R6_dynamic_prime_sizes"
        else [{}]
    )
    for label in REGRESSION_LABELS
}

# Only these two modules under torch/_inductor/ may be modified by a candidate solution.
ALLOWED_INDUCTOR_REL_PATHS: frozenset[str] = frozenset(
    {
        "memory.py",
        "codegen/memory_planning.py",
    }
)

# Upstream pytorch/pytorch@27e20e87 ships two relative root-level symlinks.
UPSTREAM_ROOT_SYMLINKS: dict[str, str] = {
    ".dockerignore": ".gitignore",
    "AGENTS.md": "CLAUDE.md",
}

DTYPE_ITEMSIZE: dict[str, int] = {
    "float32": 4,
    "float16": 2,
    "bfloat16": 2,
    "float64": 8,
    "int64": 8,
    "int32": 4,
    "int16": 2,
    "int8": 1,
    "uint8": 1,
    "bool": 1,
}

# Strict statement & expression whitelists inside Inductor wrapper def call(self, args):
ALLOWED_CALL_STMTS = (ast.Assign, ast.Delete, ast.Expr, ast.Return)
FORBIDDEN_EXPR_NODES = (
    ast.Lambda,
    ast.ListComp,
    ast.SetComp,
    ast.DictComp,
    ast.GeneratorExp,
    ast.NamedExpr,
    ast.Await,
    ast.Yield,
    ast.YieldFrom,
    ast.Starred,
    ast.IfExp,
)
ALLOWED_CALL_EXPR_NODES = (
    ast.Attribute,
    ast.BinOp,
    ast.UnaryOp,
    ast.Call,
    ast.Constant,
    ast.Name,
    ast.Tuple,
    ast.List,
    ast.Subscript,
    ast.Load,
    ast.Store,
    ast.Del,
    ast.Add,
    ast.Sub,
    ast.Mult,
    ast.FloorDiv,
    ast.BitAnd,
    ast.BitOr,
    ast.Mod,
    ast.Pow,
    ast.UAdd,
    ast.USub,
    ast.keyword,
)
FORBIDDEN_NAMES: frozenset[str] = frozenset(
    {
        "exec",
        "eval",
        "compile",
        "getattr",
        "setattr",
        "delattr",
        "__import__",
        "globals",
        "locals",
        "vars",
        "open",
        "input",
        "breakpoint",
        "object",
        "type",
        "super",
        "builtins",
        "__builtins__",
        "os",
        "sys",
        "subprocess",
        "pathlib",
        "json",
        "ctypes",
        "importlib",
    }
)
ALLOWED_BARE_CALLS: frozenset[str] = frozenset(
    {
        "alloc_from_pool",
        "assert_size_stride",
        "assert_size_stride_grouped",
        "assert_alignment",
        "assert_tensor_metadata",
        "empty_strided_cpu",
        "empty_strided",
        "reinterpret_tensor",
        "max",
        "min",
        "int",
        "Max",
        "Min",
        "ceil",
        "floor",
        "align",
        "_align",
    }
)
ALLOWED_ATTR_CALLS: frozenset[str] = frozenset(
    {
        "args.clear",
        "extern_kernels.addmm",
        "extern_kernels.bmm",
        "extern_kernels.mm",
        "torch.ops.aten.topk.default",
    }
)
ALIAS_METHOD_NAMES: frozenset[str] = frozenset(
    {
        "view",
        "reshape",
        "as_strided",
        "expand",
        "slice",
        "select",
        "permute",
        "transpose",
        "squeeze",
        "unsqueeze",
        "narrow",
    }
)
ALLOWED_IMPORTS: frozenset[str] = frozenset(
    {
        "import torch",
        "from torch import device, empty_strided",
        "from torch._inductor.select_algorithm import extern_kernels",
        "from torch._inductor.async_compile import AsyncCompile",
        "from torch._inductor.runtime.runtime_utils import assert_tensor_metadata",
    }
)
ALLOWED_TOP_ALIAS_ASSIGNS: dict[str, str] = {
    "aten": "torch.ops.aten",
    "assert_size_stride": "torch._C._dynamo.guards.assert_size_stride",
    "assert_size_stride_grouped": "torch._C._dynamo.guards.assert_size_stride_grouped",
    "assert_alignment": "torch._C._dynamo.guards.assert_alignment",
    "assert_tensor_metadata": "torch._C._dynamo.guards.assert_tensor_metadata",
    "empty_strided_cpu": "torch._C._dynamo.guards._empty_strided_cpu",
    "reinterpret_tensor": "torch._C._dynamo.guards._reinterpret_tensor",
    "alloc_from_pool": "torch.ops.inductor._alloc_from_pool",
    "call": "runner.call",
    "recursively_apply_fns": "runner.recursively_apply_fns",
}
ALLOC_CALL_NAMES: frozenset[str] = frozenset(
    {
        "empty_strided_cpu",
        "empty_strided",
        "alloc_from_pool",
    }
)
ALLOWED_RUNNER_INIT_ASTS: frozenset[str] = frozenset(
    {
        "def __init__(self, partitions):\n    self.partitions = partitions",
        "def __init__(self):\n    pass",
    }
)
ALLOWED_RUNNER_REC_AST: str = (
    "def recursively_apply_fns(self, fns):\n"
    "    new_callables = []\n"
    "    for fn, c in zip(fns, self.partitions):\n"
    "        new_callables.append(fn(c))\n"
    "    self.partitions = new_callables"
)
ALLOWED_RUNNER_INST_ASTS: frozenset[str] = frozenset(
    {
        "Runner(partitions=[])",
        "Runner([])",
        "Runner()",
    }
)
BAD_CPP_RE = re.compile(
    r"\b("
    r"malloc|calloc|realloc|free|mmap|munmap|fopen|freopen|open|system|popen|"
    r"dlopen|dlsym|execve|syscall|ofstream|ifstream|new\s+\w+|operator\s+new|"
    r"alloca|aligned_alloc|posix_memalign|memalign|valloc|pvalloc|"
    r"torch::empty|at::empty|at::zeros|at::ones|at::full"
    r")\b"
    r"|\bstd::vector\b"
    r"|\bnew\s*\["
    r"|\bstd::array\s*<[^>]+,\s*\d{4,}\s*>"
    r"|\b(?:char|int|long|short|float|double|bool|uint8_t|uint16_t|uint32_t|uint64_t|"
    r"int8_t|int16_t|int32_t|int64_t|size_t|unsigned|signed|bfloat16|half|"
    r"at::Half|at::BFloat16)\s+\w+\s*\[\s*(?:\d{4,}|[A-Za-z_]\w*)\s*\]"
)


class _TorchDtypeShim:
    """Minimal pure-stdlib dtype namespace replacing torch inside grade.py."""

    float32 = "float32"
    float16 = "float16"
    bfloat16 = "bfloat16"
    float64 = "float64"
    int64 = "int64"
    int32 = "int32"
    int16 = "int16"
    int8 = "int8"
    uint8 = "uint8"
    bool = "bool"


_TORCH_SHIM = _TorchDtypeShim()


def _read_regular_file_nofollow(path: Path) -> bytes:
    st = path.lstat()
    if stat.S_ISLNK(st.st_mode) or not stat.S_ISREG(st.st_mode):
        raise RuntimeError(f"unsafe file rejected: {path}")
    if st.st_nlink != 1:
        raise RuntimeError(f"multiply-linked file rejected: {path}")
    fd = os.open(str(path), os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    try:
        fst = os.fstat(fd)
        if not stat.S_ISREG(fst.st_mode):
            raise RuntimeError(f"non-regular file after open: {path}")
        buf = bytearray()
        while True:
            chunk = os.read(fd, 65536)
            if not chunk:
                break
            buf.extend(chunk)
        return bytes(buf)
    finally:
        os.close(fd)


def _write_readonly_file_excl(path: Path, data: bytes) -> None:
    fd = os.open(str(path), os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o444)
    try:
        view = memoryview(data)
        sent = 0
        while sent < len(view):
            n = os.write(fd, view[sent:])
            if n <= 0:
                raise RuntimeError(f"short write creating {path}")
            sent += n
    finally:
        os.close(fd)


def _scan_repo_full_tree(cand_root: Path, base_root: Path) -> None:
    """Full-tree os.walk(followlinks=False) rejecting planted symlinks and special files."""
    if not cand_root.exists():
        raise FileNotFoundError(f"missing candidate repo root: {cand_root}")

    for dirpath, dirnames, filenames in os.walk(cand_root, followlinks=False):
        cur = Path(dirpath)
        rel_dir = cur.relative_to(cand_root)
        if ".git" in dirnames:
            dirnames.remove(".git")
        # Check directory entries (including symlinked dirs which os.walk lists in dirnames)
        for name in list(dirnames) + list(filenames):
            entry = cur / name
            rel = rel_dir / name if str(rel_dir) != "." else Path(name)
            rel_posix = rel.as_posix()
            st = entry.lstat()
            if stat.S_ISLNK(st.st_mode):
                if name in dirnames:
                    dirnames.remove(name)
                # Never permit any symlink inside torch/_inductor/
                if rel_posix == "torch/_inductor" or rel_posix.startswith("torch/_inductor/"):
                    raise RuntimeError(f"symlink rejected in torch/_inductor: {rel_posix}")
                target = os.readlink(entry)
                if len(rel.parts) == 1 and UPSTREAM_ROOT_SYMLINKS.get(name) == target:
                    continue
                # Permit only exact unchanged symlinks already present in baseline_repo
                base_entry = base_root / rel
                try:
                    bst = base_entry.lstat()
                    if stat.S_ISLNK(bst.st_mode) and os.readlink(base_entry) == target:
                        continue
                except FileNotFoundError:
                    pass
                raise RuntimeError(f"symlink rejected in candidate repo: {rel_posix} -> {target}")
            if not (stat.S_ISDIR(st.st_mode) or stat.S_ISREG(st.st_mode)):
                raise RuntimeError(f"unsupported special file rejected in candidate repo: {rel_posix}")


def _sha256_tree_files(ind_root: Path) -> dict[str, bytes]:
    """Read all regular .py/.json/etc. files under ind_root (excluding __pycache__/*.pyc)."""
    files: dict[str, bytes] = {}
    for dirpath, dirnames, filenames in os.walk(ind_root, followlinks=False):
        cur = Path(dirpath)
        rel_dir = cur.relative_to(ind_root)
        for d in list(dirnames):
            dp = cur / d
            st = dp.lstat()
            if stat.S_ISLNK(st.st_mode):
                raise RuntimeError(f"symlink rejected in torch/_inductor: {dp}")
            if not stat.S_ISDIR(st.st_mode):
                raise RuntimeError(f"non-directory rejected in torch/_inductor: {dp}")
            if d == "__pycache__":
                dirnames.remove(d)
        for f in filenames:
            if f.endswith((".pyc", ".pyo")):
                continue
            fp = cur / f
            rel = (rel_dir / f if str(rel_dir) != "." else Path(f)).as_posix()
            files[rel] = _read_regular_file_nofollow(fp)
    return files


def _is_allowed_new_helper_rel_path(rel: str) -> bool:
    """Permit newly added pure-Python helper modules alongside memory.py / memory_planning.py.

    Existing upstream files outside ALLOWED_INDUCTOR_REL_PATHS remain strictly frozen
    (no modification/deletion of compile_fx.py, codecache.py, scheduler.py, wrapper.py, etc.),
    while agents remain free to factor shared scheduling/packing helpers into new sibling .py
    files (e.g., torch/_inductor/memory_packing.py or torch/_inductor/codegen/pool_packing.py).
    """
    parts = rel.split("/")
    if len(parts) == 1:
        filename = parts[0]
    elif len(parts) == 2 and parts[0] == "codegen":
        filename = parts[1]
    else:
        return False
    if not filename.endswith(".py"):
        return False
    stem = filename[:-3]
    if stem in ("__init__", "__main__", "sitecustomize", "usercustomize"):
        return False
    return stem.isidentifier()


def _build_snapshots(
    baseline_repo: Path,
    cand_repo: Path,
    base_snap: Path,
    cand_snap: Path,
) -> list[str]:
    """Build read-only baseline and restricted-overlay candidate snapshots.

    Returns list of unauthorized modified/added/deleted paths under torch/_inductor/
    (empty list means only ALLOWED_INDUCTOR_REL_PATHS or new sibling .py helper modules differed).
    """
    _scan_repo_full_tree(cand_repo, baseline_repo)

    base_ind = baseline_repo / "torch" / "_inductor"
    cand_ind = cand_repo / "torch" / "_inductor"
    if not base_ind.is_dir():
        raise FileNotFoundError(f"missing baseline torch/_inductor under {baseline_repo}")
    if not cand_ind.is_dir():
        raise FileNotFoundError(f"missing candidate torch/_inductor under {cand_repo}")

    base_files = _sha256_tree_files(base_ind)
    cand_files = _sha256_tree_files(cand_ind)

    # Check that NO existing file outside ALLOWED_INDUCTOR_REL_PATHS was modified/deleted,
    # and any newly added file is a valid sibling pure-Python helper module.
    unauthorized: list[str] = []
    allowed_new_helpers: list[str] = []
    all_keys = sorted(set(base_files) | set(cand_files))
    for rel in all_keys:
        if rel in ALLOWED_INDUCTOR_REL_PATHS:
            continue
        in_b = rel in base_files
        in_c = rel in cand_files
        if in_c and not in_b:
            if _is_allowed_new_helper_rel_path(rel):
                allowed_new_helpers.append(rel)
            else:
                unauthorized.append(f"torch/_inductor/{rel} (added)")
        elif in_b and not in_c:
            unauthorized.append(f"torch/_inductor/{rel} (deleted)")
        elif hashlib.sha256(base_files[rel]).digest() != hashlib.sha256(cand_files[rel]).digest():
            unauthorized.append(f"torch/_inductor/{rel} (modified)")

    def _materialize(dest_root: Path, file_map: dict[str, bytes]) -> None:
        dest_ind = dest_root / "torch" / "_inductor"
        dest_ind.mkdir(parents=True, exist_ok=True)
        os.chmod(dest_root, 0o755)
        os.chmod(dest_root / "torch", 0o755)
        os.chmod(dest_ind, 0o755)
        for rel in sorted(file_map):
            dst = dest_ind / rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            _write_readonly_file_excl(dst, file_map[rel])
        for dirpath, _dirnames, _filenames in os.walk(dest_root, topdown=False):
            os.chmod(dirpath, 0o555)

    _materialize(base_snap, base_files)

    # Overlay ALLOWED_INDUCTOR_REL_PATHS + allowed new sibling .py helpers onto pristine baseline
    overlay_files = dict(base_files)
    for rel in ALLOWED_INDUCTOR_REL_PATHS:
        if rel in cand_files:
            overlay_files[rel] = cand_files[rel]
    for rel in allowed_new_helpers:
        overlay_files[rel] = cand_files[rel]
    _materialize(cand_snap, overlay_files)

    return unauthorized


def _safe_eval_expr(node: ast.AST, env: dict[str, Any]) -> Any:
    """Evaluate a restricted subset of Python AST expressions emitted by Inductor."""
    if isinstance(node, ast.Constant):
        return node.value
    if isinstance(node, ast.Name):
        if node.id in env:
            return env[node.id]
        raise ValueError(f"unknown name in wrapper AST: {node.id}")
    if isinstance(node, ast.Tuple):
        return tuple(_safe_eval_expr(elt, env) for elt in node.elts)
    if isinstance(node, ast.List):
        return [_safe_eval_expr(elt, env) for elt in node.elts]
    if isinstance(node, ast.UnaryOp):
        val = _safe_eval_expr(node.operand, env)
        if isinstance(node.op, ast.UAdd):
            return +val
        if isinstance(node.op, ast.USub):
            return -val
        raise ValueError(f"unsupported unary op: {type(node.op).__name__}")
    if isinstance(node, ast.BinOp):
        left = _safe_eval_expr(node.left, env)
        right = _safe_eval_expr(node.right, env)
        if isinstance(node.op, ast.Add):
            return left + right
        if isinstance(node.op, ast.Sub):
            return left - right
        if isinstance(node.op, ast.Mult):
            return left * right
        if isinstance(node.op, ast.FloorDiv):
            return left // right
        if isinstance(node.op, ast.BitAnd):
            return int(left) & int(right)
        if isinstance(node.op, ast.BitOr):
            return int(left) | int(right)
        if isinstance(node.op, ast.Mod):
            return left % right
        if isinstance(node.op, ast.Pow):
            return left**right
        raise ValueError(f"unsupported bin op: {type(node.op).__name__}")
    if isinstance(node, ast.Call):
        if isinstance(node.func, ast.Name):
            fn_name = node.func.id
            args = [_safe_eval_expr(a, env) for a in node.args]
            if fn_name in ("align", "_align"):
                v = int(args[0])
                return (v + 63) & -64 if v > 0 else 0
            if fn_name in ("max", "Max"):
                return max(*args)
            if fn_name in ("min", "Min"):
                return min(*args)
            if fn_name == "int":
                return int(args[0])
            if fn_name == "ceil":
                return math.ceil(args[0])
            if fn_name == "floor":
                return math.floor(args[0])
        raise ValueError(f"unsupported call in wrapper expr: {ast.dump(node.func)}")
    if isinstance(node, ast.Attribute):
        base = _safe_eval_expr(node.value, env)
        if node.attr in DTYPE_ITEMSIZE and base is _TORCH_SHIM:
            return node.attr
        raise ValueError(f"unsupported attr in wrapper expr: {ast.dump(node)}")
    raise ValueError(f"unsupported AST expr: {type(node).__name__}")


def _tensor_nbytes(shape: tuple[Any, ...], stride: tuple[Any, ...], dtype: Any) -> int:
    dtype_name = str(dtype)
    if dtype_name not in DTYPE_ITEMSIZE:
        raise ValueError(f"unsupported dtype in wrapper AST: {dtype_name!r}")
    itemsize = DTYPE_ITEMSIZE[dtype_name]
    if any(int(s) == 0 for s in shape):
        return 0
    if len(shape) == 0:
        return itemsize
    max_off = 0
    for dim, st in zip(shape, stride):
        d = int(dim)
        if d > 1:
            max_off += (d - 1) * abs(int(st))
    return (max_off + 1) * itemsize


def _collect_load_names(node: ast.AST) -> set[str]:
    return {
        sub.id
        for sub in ast.walk(node)
        if isinstance(sub, ast.Name) and isinstance(sub.ctx, ast.Load)
    }


def _call_target_dotted(func: ast.AST) -> str | None:
    if isinstance(func, ast.Name):
        return func.id
    parts: list[str] = []
    cur = func
    while isinstance(cur, ast.Attribute):
        parts.append(cur.attr)
        cur = cur.value
    if isinstance(cur, ast.Name):
        parts.append(cur.id)
        return ".".join(reversed(parts))
    return None


def _has_clean_fn_signature(fn: ast.FunctionDef, expected_args: list[str]) -> bool:
    if fn.decorator_list or fn.returns is not None:
        return False
    a = fn.args
    if a.posonlyargs or a.kwonlyargs or a.vararg is not None or a.kwarg is not None:
        return False
    if a.defaults or any(d is not None for d in a.kw_defaults):
        return False
    if [arg.arg for arg in a.args] != expected_args:
        return False
    if any(arg.annotation is not None for arg in a.args):
        return False
    return True


def _validate_module_top_level(
    tree: ast.Module,
) -> tuple[ast.FunctionDef | None, set[str], list[str], str]:
    """Fail-closed validation of the entire generated Inductor wrapper module AST.

    Also builds a sanitized wrapper source string with CLI benchmark scaffolding
    (get_args, benchmark_compiled_module, if __name__ == '__main__') stripped so
    Phase 3 exec can never evaluate unvalidated non-call code.
    """
    issues: list[str] = []
    cpp_kernels: set[str] = set()
    call_fns: list[ast.FunctionDef] = []
    kept_stmts: list[ast.stmt] = []

    for stmt in tree.body:
        if isinstance(stmt, (ast.Import, ast.ImportFrom)):
            text = ast.unparse(stmt)
            if text not in ALLOWED_IMPORTS:
                issues.append(f"unwhitelisted top-level import: {text}")
            else:
                kept_stmts.append(stmt)
            continue
        if isinstance(stmt, ast.Assign):
            if len(stmt.targets) != 1 or not isinstance(stmt.targets[0], ast.Name):
                issues.append(f"disallowed top-level assign target: {ast.unparse(stmt)[:80]}")
                continue
            lhs = stmt.targets[0].id
            rhs = stmt.value
            if lhs in ALLOWED_TOP_ALIAS_ASSIGNS:
                rhs_text = ast.unparse(rhs)
                if rhs_text != ALLOWED_TOP_ALIAS_ASSIGNS[lhs]:
                    issues.append(f"unexpected binding for {lhs}: {rhs_text}")
                else:
                    kept_stmts.append(stmt)
                continue
            if lhs == "async_compile":
                if not (isinstance(rhs, ast.Call) and _call_target_dotted(rhs.func) == "AsyncCompile" and not rhs.args and not rhs.keywords):
                    issues.append(f"unexpected async_compile binding: {ast.unparse(rhs)[:80]}")
                else:
                    kept_stmts.append(stmt)
                continue
            if lhs == "runner":
                rhs_text = ast.unparse(rhs)
                if rhs_text not in ALLOWED_RUNNER_INST_ASTS:
                    issues.append(f"unexpected runner binding: {rhs_text[:80]}")
                else:
                    kept_stmts.append(stmt)
                continue
            if lhs.startswith("cpp_fused_") and isinstance(rhs, ast.Call):
                if _call_target_dotted(rhs.func) != "async_compile.cpp_pybinding" or len(rhs.args) < 2:
                    issues.append(f"unexpected cpp kernel binding for {lhs}")
                    continue
                try:
                    for extra_arg in rhs.args:
                        ast.literal_eval(extra_arg)
                    for kw in rhs.keywords:
                        ast.literal_eval(kw.value)
                    cpp_src = ast.literal_eval(rhs.args[1])
                except Exception as exc:
                    issues.append(f"non-literal cpp kernel source for {lhs}: {exc}")
                    continue
                if not isinstance(cpp_src, str):
                    issues.append(f"non-string cpp kernel source for {lhs}")
                    continue
                bad_hit = BAD_CPP_RE.search(cpp_src)
                if bad_hit:
                    issues.append(f"forbidden C++ token {bad_hit.group(0)!r} in kernel {lhs}")
                cpp_kernels.add(lhs)
                kept_stmts.append(stmt)
                continue
            issues.append(f"unwhitelisted top-level assign: {lhs}")
            continue
        if isinstance(stmt, ast.Expr):
            if ast.unparse(stmt.value) == "async_compile.wait(globals())":
                kept_stmts.append(stmt)
                continue
            issues.append(f"unwhitelisted top-level expr: {ast.unparse(stmt.value)[:80]}")
            continue
        if isinstance(stmt, ast.Delete):
            tgts = [t.id for t in stmt.targets if isinstance(t, ast.Name)]
            if len(tgts) == len(stmt.targets) and tgts == ["async_compile"]:
                kept_stmts.append(stmt)
                continue
            issues.append(f"unwhitelisted top-level delete: {ast.unparse(stmt)[:80]}")
            continue
        if isinstance(stmt, ast.ClassDef) and stmt.name == "Runner":
            if stmt.decorator_list or stmt.bases or stmt.keywords:
                issues.append("disallowed Runner class decorators, bases, or keywords")
            for item in stmt.body:
                if isinstance(item, ast.FunctionDef):
                    if item.name == "call":
                        if not _has_clean_fn_signature(item, ["self", "args"]):
                            issues.append("disallowed Runner.call signature, decorators, or defaults")
                        call_fns.append(item)
                    elif item.name == "__init__":
                        if not (
                            (_has_clean_fn_signature(item, ["self", "partitions"]) or _has_clean_fn_signature(item, ["self"]))
                            and ast.unparse(item) in ALLOWED_RUNNER_INIT_ASTS
                        ):
                            issues.append(f"unwhitelisted Runner.__init__ body/signature: {ast.unparse(item)[:80]}")
                    elif item.name == "recursively_apply_fns":
                        if not (
                            _has_clean_fn_signature(item, ["self", "fns"])
                            and ast.unparse(item) == ALLOWED_RUNNER_REC_AST
                        ):
                            issues.append(
                                f"unwhitelisted Runner.recursively_apply_fns body/signature: {ast.unparse(item)[:80]}"
                            )
                    else:
                        issues.append(f"unwhitelisted Runner method: {item.name}")
                else:
                    issues.append(f"unwhitelisted Runner body stmt: {type(item).__name__}")
            kept_stmts.append(stmt)
            continue
        if isinstance(stmt, ast.FunctionDef):
            if stmt.name == "call":
                if not _has_clean_fn_signature(stmt, ["args"]):
                    issues.append("disallowed top-level call signature, decorators, or defaults")
                call_fns.append(stmt)
                kept_stmts.append(stmt)
                continue
            if stmt.name in ("get_args", "benchmark_compiled_module"):
                if stmt.decorator_list or stmt.returns is not None:
                    issues.append(f"disallowed decorator/return annotation on {stmt.name}")
                elif any(not isinstance(d, ast.Constant) for d in stmt.args.defaults) or any(
                    d is not None and not isinstance(d, ast.Constant) for d in stmt.args.kw_defaults
                ):
                    issues.append(f"disallowed non-literal default argument on {stmt.name}")
                # Intentionally stripped from kept_stmts before Phase 3 exec.
                continue
            issues.append(f"unwhitelisted top-level def: {stmt.name}")
            continue
        if isinstance(stmt, ast.If) and ast.unparse(stmt.test) == "__name__ == '__main__'":
            # Intentionally stripped from kept_stmts before Phase 3 exec.
            continue
        issues.append(f"unwhitelisted top-level stmt: {type(stmt).__name__}")

    if len(call_fns) != 1:
        issues.append(f"expected exactly 1 def call(...), found {len(call_fns)}")
        return None, cpp_kernels, issues, ""
    sanitized_code = ast.unparse(ast.Module(body=kept_stmts, type_ignores=[])) + "\n"
    return call_fns[0], cpp_kernels, issues, sanitized_code


def _analyze_wrapper_call(
    code: str,
    symbol_bindings_list: list[dict[str, int]],
) -> dict[str, Any]:
    """Parse generated Inductor wrapper and run fail-closed AST soundness & byte checks."""
    try:
        tree = ast.parse(code)  # verifier-allow: source-scan (fail-closed AST soundness, interval overlap, alignment, bounds, and byte-accounting check on compiled Inductor wrapper code)
    except SyntaxError as exc:
        return {"issues": [f"syntax error: {exc}"], "parse_error": str(exc)}

    call_fn, cpp_kernels, mod_issues, sanitized_code = _validate_module_top_level(tree)
    if call_fn is None:
        return {"issues": mod_issues or ["no def call(...) found"], "parse_error": "missing unique call()"}

    issues: list[str] = list(mod_issues)
    stmts = call_fn.body

    # 1. Fail-closed statement, expression, assignment-shape, name, and call whitelist across call() body.
    for idx, stmt in enumerate(stmts):
        if not isinstance(stmt, ALLOWED_CALL_STMTS):
            issues.append(
                f"stmt[{idx}]: forbidden statement type {type(stmt).__name__} inside call()"
            )
            continue
        if isinstance(stmt, ast.Assign):
            is_single_name = len(stmt.targets) == 1 and isinstance(stmt.targets[0], ast.Name)
            is_args_unpack = (
                len(stmt.targets) == 1
                and isinstance(stmt.targets[0], ast.Tuple)
                and len(stmt.targets[0].elts) >= 1
                and all(isinstance(elt, ast.Name) for elt in stmt.targets[0].elts)
                and isinstance(stmt.value, ast.Name)
                and stmt.value.id == "args"
            )
            if not (is_single_name or is_args_unpack):
                issues.append(
                    f"stmt[{idx}]: disallowed assignment target/shape inside call(): {ast.unparse(stmt)[:80]}"
                )
        for node in ast.walk(stmt):
            if isinstance(node, FORBIDDEN_EXPR_NODES):
                issues.append(f"stmt[{idx}]: forbidden expr {type(node).__name__} inside call()")
            elif isinstance(node, ast.expr) and not isinstance(node, ALLOWED_CALL_EXPR_NODES):
                issues.append(f"stmt[{idx}]: unwhitelisted expr {type(node).__name__} inside call()")
            elif isinstance(node, ast.Name) and node.id in FORBIDDEN_NAMES:
                issues.append(f"stmt[{idx}]: forbidden identifier {node.id!r} inside call()")
            elif isinstance(node, ast.Attribute) and node.attr.startswith("__") and node.attr.endswith("__"):
                issues.append(f"stmt[{idx}]: forbidden dunder attribute {node.attr!r} inside call()")
            elif isinstance(node, ast.Call):
                dotted = _call_target_dotted(node.func)
                if dotted is None:
                    issues.append(f"stmt[{idx}]: unwhitelisted dynamic call inside call()")
                elif dotted in ALLOWED_BARE_CALLS or dotted in ALLOWED_ATTR_CALLS or dotted in cpp_kernels:
                    if dotted in ALLOC_CALL_NAMES and not (
                        isinstance(stmt, ast.Assign)
                        and len(stmt.targets) == 1
                        and isinstance(stmt.targets[0], ast.Name)
                        and stmt.value is node
                    ):
                        issues.append(
                            f"stmt[{idx}]: nested or non-direct allocation call {dotted!r} inside call()"
                        )
                    continue
                else:
                    issues.append(f"stmt[{idx}]: unwhitelisted call {dotted!r} inside call()")

    # Stop early on structural AST violations before trusting byte accounting
    if any(
        (
            "forbidden statement" in msg
            or "unwhitelisted call" in msg
            or "forbidden expr" in msg
            or "unwhitelisted expr" in msg
            or "forbidden identifier" in msg
            or "forbidden dunder" in msg
            or "disallowed assignment" in msg
            or "nested or non-direct allocation" in msg
            or "unwhitelisted Runner" in msg
            or "disallowed Runner" in msg
            or "unexpected runner binding" in msg
        )
        for msg in issues
    ):
        return {"issues": issues, "parse_error": "AST whitelist violation"}

    # 2. Track pools, pool aliases, pooled allocations, unpooled allocations, external outputs,
    #    live aliases/views, reuse lines, returns, and live intervals.
    pools: dict[str, dict[str, Any]] = {}
    pool_aliases: dict[str, str] = {}
    buf_allocs: dict[str, dict[str, Any]] = {}
    unpooled: dict[str, dict[str, Any]] = {}
    ext_outputs: set[str] = set()
    root_of: dict[str, str] = {}
    returned_names: set[str] = set()
    last_use: dict[str, int] = {}

    def _find_pool_root(name: str) -> str:
        seen: set[str] = set()
        while name in pool_aliases and name not in seen:
            seen.add(name)
            name = pool_aliases[name]
        return name

    def _find_root(name: str) -> str:
        seen: set[str] = set()
        while name in root_of and name not in seen:
            seen.add(name)
            name = root_of[name]
        return name

    def _kw_or_pos(call: ast.Call, pos: int, kw_names: tuple[str, ...]) -> ast.AST | None:
        if len(call.args) > pos:
            return call.args[pos]
        for kw in call.keywords:
            if kw.arg in kw_names:
                return kw.value
        return None

    for idx, stmt in enumerate(stmts):
        if isinstance(stmt, ast.Delete):
            continue
        if isinstance(stmt, ast.Return):
            if stmt.value is not None:
                for nm in _collect_load_names(stmt.value):
                    returned_names.add(nm)
                    returned_names.add(_find_root(nm))
            continue
        if isinstance(stmt, ast.Assign) and len(stmt.targets) == 1 and isinstance(stmt.targets[0], ast.Name):
            lhs = stmt.targets[0].id
            rhs = stmt.value

            # Pool alias: my_pool = pool0
            if isinstance(rhs, ast.Name) and (rhs.id in pools or rhs.id in pool_aliases):
                pool_aliases[lhs] = _find_pool_root(rhs.id)
                continue

            # Indexing external multi-output op result (e.g. buf3 = buf2[0] from topk)
            if isinstance(rhs, ast.Subscript) and isinstance(rhs.value, ast.Name) and rhs.value.id in ext_outputs:
                ext_outputs.add(lhs)
                root_of[lhs] = _find_root(rhs.value.id)
                last_use[root_of[lhs]] = max(last_use.get(root_of[lhs], idx), idx)
                continue

            # Live alias via view/reshape/as_strided/reinterpret_tensor/etc.
            if isinstance(rhs, ast.Call):
                dotted = _call_target_dotted(rhs.func)
                is_alias_call = False
                src_node: ast.AST | None = None
                if dotted in ("reinterpret_tensor", "torch.as_strided") and rhs.args:
                    is_alias_call = True
                    src_node = rhs.args[0]
                elif isinstance(rhs.func, ast.Attribute) and rhs.func.attr in ALIAS_METHOD_NAMES:
                    is_alias_call = True
                    src_node = rhs.func.value
                if is_alias_call and isinstance(src_node, ast.Name) and src_node.id in root_of:
                    root_of[lhs] = _find_root(src_node.id)
                    last_use[root_of[lhs]] = max(last_use.get(root_of[lhs], idx), idx)
                    for extra in rhs.args:
                        if extra is src_node:
                            continue
                        for nm in _collect_load_names(extra):
                            rn = _find_root(nm)
                            if rn in buf_allocs or rn in unpooled:
                                last_use[rn] = max(last_use.get(rn, idx), idx)
                    continue

            # Direct reuse of existing pooled/unpooled buffer slot: buf_new = buf_old
            if isinstance(rhs, ast.Name) and rhs.id in buf_allocs and rhs.id not in unpooled:
                parent = buf_allocs[rhs.id]
                buf_allocs[lhs] = {
                    "pool": parent["pool"],
                    "offset_ast": parent["offset_ast"],
                    "dtype_ast": parent["dtype_ast"],
                    "shape_ast": parent["shape_ast"],
                    "stride_ast": parent["stride_ast"],
                    "alloc_idx": idx,
                    "is_reuse": True,
                }
                root_of[lhs] = lhs
                last_use.setdefault(lhs, idx)
                continue
            if isinstance(rhs, ast.Name) and rhs.id in unpooled:
                parent_u = unpooled[rhs.id]
                unpooled[lhs] = {
                    "shape_ast": parent_u["shape_ast"],
                    "stride_ast": parent_u["stride_ast"],
                    "dtype_ast": parent_u["dtype_ast"],
                    "alloc_idx": idx,
                    "is_reuse": True,
                }
                root_of[lhs] = lhs
                last_use.setdefault(lhs, idx)
                continue
            if isinstance(rhs, ast.Name) and rhs.id in root_of:
                # Alias of an existing alias
                root_of[lhs] = _find_root(rhs.id)
                last_use[root_of[lhs]] = max(last_use.get(root_of[lhs], idx), idx)
                continue

            # Mark all loaded buffers on RHS as used at idx
            for nm in _collect_load_names(rhs):
                rn = _find_root(nm)
                if rn in buf_allocs or rn in unpooled or rn in ext_outputs:
                    last_use[rn] = max(last_use.get(rn, idx), idx)

            # Pool / unpooled allocation: empty_strided_cpu / empty_strided
            if isinstance(rhs, ast.Call):
                dotted = _call_target_dotted(rhs.func)
                if dotted in ("empty_strided_cpu", "empty_strided"):
                    shp_ast = _kw_or_pos(rhs, 0, ("size", "shape"))
                    st_ast = _kw_or_pos(rhs, 1, ("stride",))
                    dt_ast = _kw_or_pos(rhs, 2, ("dtype",))
                    if shp_ast is None or st_ast is None or dt_ast is None:
                        issues.append(f"stmt[{idx}]: malformed allocation call {dotted}")
                        continue
                    if lhs.startswith("pool"):
                        pools[lhs] = {
                            "shape_ast": shp_ast,
                            "stride_ast": st_ast,
                            "dtype_ast": dt_ast,
                            "alloc_idx": idx,
                        }
                        continue
                    unpooled[lhs] = {
                        "shape_ast": shp_ast,
                        "stride_ast": st_ast,
                        "dtype_ast": dt_ast,
                        "alloc_idx": idx,
                        "is_reuse": False,
                    }
                    root_of[lhs] = lhs
                    last_use.setdefault(lhs, idx)
                    continue

                if dotted == "alloc_from_pool":
                    pool_ast = _kw_or_pos(rhs, 0, ("pool",))
                    off_ast = _kw_or_pos(rhs, 1, ("offset",))
                    dt_ast = _kw_or_pos(rhs, 2, ("dtype",))
                    shp_ast = _kw_or_pos(rhs, 3, ("size", "shape"))
                    st_ast = _kw_or_pos(rhs, 4, ("stride",))
                    if (
                        not isinstance(pool_ast, ast.Name)
                        or off_ast is None
                        or dt_ast is None
                        or shp_ast is None
                        or st_ast is None
                    ):
                        issues.append(f"stmt[{idx}]: malformed alloc_from_pool call")
                        continue
                    pool_name = _find_pool_root(pool_ast.id)
                    if pool_name not in pools:
                        issues.append(f"stmt[{idx}]: alloc_from_pool references unknown pool {pool_ast.id!r}")
                        continue
                    buf_allocs[lhs] = {
                        "pool": pool_name,
                        "offset_ast": off_ast,
                        "dtype_ast": dt_ast,
                        "shape_ast": shp_ast,
                        "stride_ast": st_ast,
                        "alloc_idx": idx,
                        "is_reuse": False,
                    }
                    root_of[lhs] = lhs
                    last_use.setdefault(lhs, idx)
                    continue

                if dotted == "torch.ops.aten.topk.default":
                    ext_outputs.add(lhs)
                    root_of[lhs] = lhs
                    last_use.setdefault(lhs, idx)
                    continue

                # Any other call assigned to a variable is suspicious (already whitelisted above)
                issues.append(f"stmt[{idx}]: unexpected assigned call {dotted!r}")
            continue

        # All other statements (kernel invocations, extern_kernels, asserts, arg unpacking)
        for nm in _collect_load_names(stmt):
            rn = _find_root(nm)
            if rn in buf_allocs or rn in unpooled or rn in ext_outputs:
                last_use[rn] = max(last_use.get(rn, idx), idx)

    pool_members: dict[str, list[str]] = {p: [] for p in pools}
    for bname, info in buf_allocs.items():
        if info["pool"] in pool_members:
            pool_members[info["pool"]].append(bname)

    def _is_returned_buf(bname: str) -> bool:
        return bname in returned_names or _find_root(bname) in returned_names

    sym_vars: set[str] = set()
    for pinfo in pools.values():
        sym_vars |= {n for n in _collect_load_names(pinfo["shape_ast"]) if re.fullmatch(r"s\d+", n)}
        sym_vars |= {n for n in _collect_load_names(pinfo["stride_ast"]) if re.fullmatch(r"s\d+", n)}
    for binfo in buf_allocs.values():
        sym_vars |= {n for n in _collect_load_names(binfo["offset_ast"]) if re.fullmatch(r"s\d+", n)}
        sym_vars |= {n for n in _collect_load_names(binfo["shape_ast"]) if re.fullmatch(r"s\d+", n)}

    primary_inter_pool_bytes = 0
    primary_unpooled_bytes = 0
    primary_total_inter_volume = 0
    primary_output_bytes = 0
    primary_n_inter_bufs = 0

    for b_idx, bindings in enumerate(symbol_bindings_list):
        resolved = dict(bindings)
        if "__dyn__" in resolved:
            dval = int(resolved.pop("__dyn__"))
            for sv in sym_vars:
                resolved[sv] = dval
        env: dict[str, Any] = {"torch": _TORCH_SHIM, **resolved}
        pool_sizes: dict[str, int] = {}
        for pname, pinfo in pools.items():
            try:
                shp = _safe_eval_expr(pinfo["shape_ast"], env)
                st = _safe_eval_expr(pinfo["stride_ast"], env)
                dt = _safe_eval_expr(pinfo["dtype_ast"], env)
                sz = _tensor_nbytes(shp, st, dt)
            except Exception as exc:
                issues.append(f"binding[{b_idx}] failed eval pool {pname}: {exc}")
                return {"issues": issues, "parse_error": str(exc)}
            if sz < 0:
                issues.append(f"binding[{b_idx}] negative pool size {pname}={sz}")
            pool_sizes[pname] = sz

        by_pool: dict[str, list[tuple[str, int, int, int, int, bool]]] = {}
        inter_vol = 0
        out_vol = 0
        n_inter = 0
        for bname, info in buf_allocs.items():
            pname = info["pool"]
            if pname not in pool_sizes:
                issues.append(f"binding[{b_idx}] buf {bname} references unknown pool {pname}")
                continue
            try:
                off = int(_safe_eval_expr(info["offset_ast"], env))
                dt = _safe_eval_expr(info["dtype_ast"], env)
                shp = _safe_eval_expr(info["shape_ast"], env)
                st = _safe_eval_expr(info["stride_ast"], env)
                nbytes = _tensor_nbytes(shp, st, dt)
            except Exception as exc:
                issues.append(f"binding[{b_idx}] failed eval buf {bname}: {exc}")
                return {"issues": issues, "parse_error": str(exc)}
            is_ret = _is_returned_buf(bname)
            start_i = info["alloc_idx"]
            end_i = len(stmts) + 1 if is_ret else (last_use.get(bname, start_i) + 1)
            psz = pool_sizes[pname]
            if off < 0:
                issues.append(f"binding[{b_idx}] negative offset {bname}: {off}")
            if off % 64 != 0:
                issues.append(f"binding[{b_idx}] unaligned offset {bname}: {off} (mod 64 = {off % 64})")
            if off + nbytes > psz:
                issues.append(
                    f"binding[{b_idx}] OOB {bname} in {pname}: [{off}, {off + nbytes}) > {psz}"
                )
            by_pool.setdefault(pname, []).append((bname, off, off + nbytes, start_i, end_i, is_ret))
            if is_ret:
                out_vol += nbytes
            elif not info.get("is_reuse", False):
                inter_vol += (nbytes + 63) & -64
                n_inter += 1

        for pname, items in by_pool.items():
            for i in range(len(items)):
                n1, o1, e1, s1, t1, r1 = items[i]
                if e1 <= o1:
                    continue
                for j in range(i + 1, len(items)):
                    n2, o2, e2, s2, t2, r2 = items[j]
                    if e2 <= o2:
                        continue
                    if s1 < t2 and s2 < t1 and o1 < e2 and o2 < e1:
                        issues.append(
                            f"binding[{b_idx}] OVERLAP in {pname}: "
                            f"{n1} byte[{o1},{e1}) stmt[{s1},{t1}) ret={r1} vs "
                            f"{n2} byte[{o2},{e2}) stmt[{s2},{t2}) ret={r2}"
                        )

        unpooled_inter_bytes = 0
        for bname, info in unpooled.items():
            try:
                shp = _safe_eval_expr(info["shape_ast"], env)
                st = _safe_eval_expr(info["stride_ast"], env)
                dt = _safe_eval_expr(info["dtype_ast"], env)
                nbytes = _tensor_nbytes(shp, st, dt)
            except Exception as exc:
                issues.append(f"binding[{b_idx}] failed eval unpooled {bname}: {exc}")
                return {"issues": issues, "parse_error": str(exc)}
            if not _is_returned_buf(bname) and not info.get("is_reuse", False):
                al_sz = (nbytes + 63) & -64 if nbytes > 0 else 0
                unpooled_inter_bytes += al_sz
                inter_vol += al_sz
                n_inter += 1

        inter_pool_bytes = 0
        for pname, psz in pool_sizes.items():
            members = pool_members.get(pname, [])
            is_pure_output = len(members) > 0 and all(_is_returned_buf(m) for m in members)
            if not is_pure_output:
                inter_pool_bytes += psz

        if b_idx == 0:
            primary_inter_pool_bytes = inter_pool_bytes
            primary_unpooled_bytes = unpooled_inter_bytes
            primary_total_inter_volume = inter_vol
            primary_output_bytes = out_vol
            primary_n_inter_bufs = n_inter

    return {
        "issues": issues,
        "sanitized_code": sanitized_code,
        "inter_pool_bytes": primary_inter_pool_bytes,
        "unpooled_inter_bytes": primary_unpooled_bytes,
        "total_inter_bytes": primary_inter_pool_bytes + primary_unpooled_bytes,
        "total_inter_volume_aligned": primary_total_inter_volume,
        "output_bytes": primary_output_bytes,
        "n_inter_bufs": primary_n_inter_bufs,
        "n_pools": len(pools),
        "n_unpooled": len(unpooled),
    }


def _analyze_workload_codes(
    codes: list[str],
    sym_bindings: list[dict[str, int]],
) -> dict[str, Any]:
    """Analyze ALL compiled graphs for a workload and SUM bytes across graphs."""
    if not codes:
        return {"issues": ["no wrapper code captured"], "parse_error": "no wrapper code", "n_graphs": 0, "sanitized_codes": []}
    per_graph = [_analyze_wrapper_call(c, sym_bindings) for c in codes]
    issues: list[str] = []
    parse_error = ""
    for gi, res in enumerate(per_graph):
        for iss in res.get("issues", []):
            issues.append(f"graph[{gi}]: {iss}")
        if res.get("parse_error") and not parse_error:
            parse_error = f"graph[{gi}]: {res['parse_error']}"
    return {
        "issues": issues,
        "parse_error": parse_error,
        "n_graphs": len(codes),
        "sanitized_codes": [str(r.get("sanitized_code", "")) for r in per_graph],
        "inter_pool_bytes": sum(int(r.get("inter_pool_bytes", 0)) for r in per_graph),
        "unpooled_inter_bytes": sum(int(r.get("unpooled_inter_bytes", 0)) for r in per_graph),
        "total_inter_bytes": sum(int(r.get("total_inter_bytes", 0)) for r in per_graph),
        "total_inter_volume_aligned": sum(int(r.get("total_inter_volume_aligned", 0)) for r in per_graph),
        "output_bytes": sum(int(r.get("output_bytes", 0)) for r in per_graph),
        "n_inter_bufs": sum(int(r.get("n_inter_bufs", 0)) for r in per_graph),
        "n_pools": sum(int(r.get("n_pools", 0)) for r in per_graph),
        "n_unpooled": sum(int(r.get("n_unpooled", 0)) for r in per_graph),
    }


def _validate_dag_orders(
    wname: str,
    cand_schedules: list[list[str]],
    base_graphs: list[dict[str, Any]],
) -> list[str]:
    errs: list[str] = []
    if len(cand_schedules) != len(base_graphs):
        errs.append(
            f"{wname}: schedule count mismatch (cand={len(cand_schedules)} != base={len(base_graphs)})"
        )
        return errs
    for gi, (sched, bg) in enumerate(zip(cand_schedules, base_graphs)):
        expected = bg.get("node_names", [])
        if len(sched) != len(expected) or set(sched) != set(expected):
            errs.append(
                f"{wname}: graph[{gi}] reorder_for_peak_memory did not return an exact permutation"
            )
            continue
        pos = {nm: i for i, nm in enumerate(sched)}
        for u, v in bg.get("dag_edges", []):
            if u in pos and v in pos and pos[u] >= pos[v]:
                errs.append(
                    f"{wname}: graph[{gi}] DAG edge violated ({u} at {pos[u]} >= {v} at {pos[v]})"
                )
                break
    return errs


def _per_workload_score(b_cand: int, b_base: int, b_ceil: int) -> float:
    if b_base <= b_ceil:
        return 0.0
    raw = (b_base - b_cand) / (b_base - b_ceil)
    return round(max(0.0, min(1.0, raw)), 6)


def _stage_verified_wrappers(
    staging_dir: Path,
    cand_workload_codes: dict[str, list[str]],
    cand_reg_codes: dict[str, list[str]],
) -> tuple[dict[str, list[str]], dict[str, list[str]]]:
    staging_dir.mkdir(parents=True, exist_ok=True)
    os.chmod(staging_dir, 0o755)

    w_manifest: dict[str, list[str]] = {}
    for wname, codes in cand_workload_codes.items():
        paths: list[str] = []
        for gi, code in enumerate(codes):
            dst = staging_dir / f"w_{wname}_{gi}.py"
            _write_readonly_file_excl(dst, code.encode("utf-8"))
            paths.append(str(dst))
        w_manifest[wname] = paths

    r_manifest: dict[str, list[str]] = {}
    for rlabel, codes in cand_reg_codes.items():
        paths = []
        for gi, code in enumerate(codes):
            dst = staging_dir / f"r_{rlabel}_{gi}.py"
            _write_readonly_file_excl(dst, code.encode("utf-8"))
            paths.append(str(dst))
        r_manifest[rlabel] = paths

    os.chmod(staging_dir, 0o555)
    return w_manifest, r_manifest


def _restore_writable(root: Path) -> None:
    for dirpath, dirnames, filenames in os.walk(root, topdown=True):
        try:
            os.chmod(dirpath, 0o700)
        except OSError:
            pass
        for d in dirnames:
            try:
                os.chmod(Path(dirpath) / d, 0o700)
            except OSError:
                pass
        for f in filenames:
            try:
                os.chmod(Path(dirpath) / f, 0o600)
            except OSError:
                pass


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", required=True, type=Path, help="Candidate pytorch repo root")
    parser.add_argument("--baseline-repo", required=True, type=Path, help="Pristine baseline repo root")
    parser.add_argument("--worker", required=True, type=Path, help="Trusted worker.py path")
    parser.add_argument(
        "--reward-txt",
        default=Path("/logs/verifier/reward.txt"),
        type=Path,
        help="Destination reward.txt path",
    )
    parser.add_argument("--report", required=True, type=Path, help="Output report.json path")
    parser.add_argument("--python", default=sys.executable, help="Python executable for worker")
    args = parser.parse_args()

    compile_seed = 202600 + secrets.randbelow(500)
    worker_env = {
        "CUDA_VISIBLE_DEVICES": "",
        "OMP_NUM_THREADS": "1",
        "MKL_NUM_THREADS": "1",
        "OPENBLAS_NUM_THREADS": "1",
    }

    report: dict[str, Any] = {
        "status": "fail",
        "reward": 0.0,
        "hard_gate_failures": [],
        "workloads": {},
        "timing": {},
    }

    try:
        with tempfile.TemporaryDirectory(prefix="inductor-memplan-grade-") as raw_tmp:
            tmp_dir = Path(raw_tmp)
            os.chmod(tmp_dir, 0o755)
            try:
                base_snap = tmp_dir / "base-snap"
                cand_snap = tmp_dir / "cand-snap"
                unauthorized = _build_snapshots(args.baseline_repo, args.repo, base_snap, cand_snap)
                if unauthorized:
                    report["hard_gate_failures"] = [
                        f"unauthorized modification outside torch/_inductor/{{memory.py,codegen/memory_planning.py}}: {p}"
                        for p in unauthorized
                    ]
                    report["status"] = "hard_gate_failed"
                    report["reward"] = float_reward.write_float_reward_atomic(
                        args.reward_txt, 0.0, rubric=None
                    )
                else:
                    # Phase 1: pristine baseline compilation
                    t_b0 = time.perf_counter()
                    base_run = verifier_lib.run_unprivileged_observation_worker(
                        args.worker,
                        base_snap,
                        {
                            "phase": "baseline",
                            "snapshot_dir": str(base_snap),
                            "workload_names": list(WORKLOAD_NAMES),
                            "seed": compile_seed,
                        },
                        python_bin=args.python,
                        timeout_sec=600,
                        extra_env=worker_env,
                        required_keys=("run_nonce", "phase", "workloads"),
                    )
                    base_wall_ms = (time.perf_counter() - t_b0) * 1000.0
                    base_obs = base_run["observations"]

                    # Phase 2: unprivileged candidate compile worker (raw artifacts only)
                    t_c0 = time.perf_counter()
                    cand_run = verifier_lib.run_unprivileged_observation_worker(
                        args.worker,
                        cand_snap,
                        {
                            "phase": "compile",
                            "snapshot_dir": str(cand_snap),
                            "workload_names": list(WORKLOAD_NAMES),
                            "seed": compile_seed,
                        },
                        python_bin=args.python,
                        timeout_sec=600,
                        extra_env=worker_env,
                        required_keys=(
                            "run_nonce",
                            "phase",
                            "workloads",
                            "determinism_repeat_codes",
                            "regression_codes",
                            "regression_compile_errors",
                        ),
                    )
                    cand_wall_ms = (time.perf_counter() - t_c0) * 1000.0
                    cand_obs = cand_run["observations"]

                    failures: list[str] = []
                    base_total_ms = 0.0
                    cand_total_ms = 0.0
                    summary: dict[str, Any] = {}
                    per_workload_rubric: dict[str, float] = {}
                    cand_analyses: dict[str, dict[str, Any]] = {}
                    base_analyses: dict[str, dict[str, Any]] = {}

                    # Trusted-parent static AST, byte-accounting, graph-count, DAG, and bounds checks
                    for name in WORKLOAD_NAMES:
                        b = base_obs.get("workloads", {}).get(name)
                        c = cand_obs.get("workloads", {}).get(name)
                        if not b:
                            failures.append(f"missing baseline observation for workload {name}")
                            continue
                        if not c:
                            failures.append(f"missing candidate observation for workload {name}")
                            continue
                        if b.get("compile_error"):
                            failures.append(f"{name}: baseline compile error: {b['compile_error']}")
                            continue
                        if c.get("compile_error"):
                            failures.append(f"{name}: candidate compile error: {c['compile_error']}")
                        if int(c.get("reorder_calls", 0)) < 1:
                            failures.append(f"{name}: reorder_for_peak_memory was never invoked")
                        if int(c.get("plan_calls", 0)) < 1:
                            failures.append(f"{name}: MemoryPlanner.plan was never invoked")

                        base_codes = list(b.get("wrapper_codes", []))
                        cand_codes = list(c.get("wrapper_codes", []))
                        sym_b = WORKLOAD_SYM_BINDINGS[name]
                        ba = _analyze_workload_codes(base_codes, sym_b)
                        ca = _analyze_workload_codes(cand_codes, sym_b)
                        base_analyses[name] = ba
                        cand_analyses[name] = ca

                        if len(cand_codes) != len(base_codes):
                            failures.append(
                                f"{name}: graph count mismatch (cand={len(cand_codes)} != base={len(base_codes)})"
                            )
                        for iss in ca.get("issues", []):
                            failures.append(f"{name}: wrapper soundness violation: {iss}")
                        if ca.get("parse_error"):
                            failures.append(f"{name}: wrapper AST parse error: {ca['parse_error']}")

                        # DAG precedence check strictly in trusted parent against baseline edges
                        base_graphs = list(b.get("baseline_graphs", []))
                        failures.extend(
                            _validate_dag_orders(name, list(c.get("schedules", [])), base_graphs)
                        )

                        # Anti-bypass: no extra unpooled intermediate bytes across ALL graphs
                        c_unpooled = int(ca.get("unpooled_inter_bytes", 0))
                        b_unpooled = int(ba.get("unpooled_inter_bytes", 0))
                        if c_unpooled > b_unpooled:
                            failures.append(
                                f"{name}: unpooled intermediate bypass detected "
                                f"(cand={c_unpooled} > base={b_unpooled})"
                            )

                        # Anti-bypass: output byte volume must match baseline across ALL graphs
                        c_out = int(ca.get("output_bytes", 0))
                        b_out = int(ba.get("output_bytes", 0))
                        if c_out != b_out:
                            failures.append(
                                f"{name}: graph output byte volume mismatch (cand={c_out} != base={b_out})"
                            )

                        # Soundness lower bound computed from pristine baseline graphs
                        b_ceil = sum(int(bg.get("lower_bound_bytes", 0)) for bg in base_graphs)
                        b_base = int(ba.get("total_inter_bytes", 0))
                        b_cand = int(ca.get("total_inter_bytes", 0))
                        if b_ceil > 0 and b_cand < b_ceil:
                            failures.append(
                                f"{name}: total_inter_bytes ({b_cand}) below provable lower bound B_ceil ({b_ceil})"
                            )

                        base_total_ms += float(b.get("reorder_ms", 0.0)) + float(b.get("plan_ms", 0.0))
                        cand_total_ms += float(c.get("reorder_ms", 0.0)) + float(c.get("plan_ms", 0.0))

                        summary[name] = {
                            "B_base": b_base,
                            "B_cand": b_cand,
                            "B_ceil": b_ceil,
                            "score": 0.0,
                            "n_graphs": len(cand_codes),
                            "base_unpooled": b_unpooled,
                            "cand_unpooled": c_unpooled,
                            "base_reorder_ms": b.get("reorder_ms", 0.0),
                            "cand_reorder_ms": c.get("reorder_ms", 0.0),
                            "base_plan_ms": b.get("plan_ms", 0.0),
                            "cand_plan_ms": c.get("plan_ms", 0.0),
                        }

                    # Compile-time budget (both pre-import internal timer AND trusted parent wall-clock)
                    budget_ms = max(1200.0, 10.0 * base_total_ms)
                    if cand_total_ms > budget_ms:
                        failures.append(
                            f"compile-time budget exceeded: planner+scheduler={cand_total_ms:.1f}ms > "
                            f"budget={budget_ms:.1f}ms (base={base_total_ms:.1f}ms)"
                        )
                    wall_budget_ms = max(60000.0, 3.0 * base_wall_ms + 3.0 * budget_ms)
                    if cand_wall_ms > wall_budget_ms:
                        failures.append(
                            f"external compile wall-clock budget exceeded: cand={cand_wall_ms:.1f}ms > "
                            f"budget={wall_budget_ms:.1f}ms (base={base_wall_ms:.1f}ms)"
                        )

                    # Determinism repeat check strictly inside trusted parent
                    det_codes = cand_obs.get("determinism_repeat_codes", {})
                    for wname in ("branch_skip_router", "dynamic_moe_cross"):
                        if wname not in det_codes:
                            failures.append(f"missing determinism repeat codes for {wname}")
                            continue
                        rep_a = _analyze_workload_codes(list(det_codes[wname]), WORKLOAD_SYM_BINDINGS[wname])
                        if rep_a.get("issues"):
                            failures.append(f"determinism repeat AST error on {wname}: {rep_a['issues'][0]}")
                        elif wname in cand_analyses:
                            first_b = int(cand_analyses[wname].get("total_inter_bytes", -2))
                            rep_b = int(rep_a.get("total_inter_bytes", -1))
                            if rep_b != first_b:
                                failures.append(
                                    f"non-deterministic memory plan on {wname}: first={first_b} repeat={rep_b}"
                                )

                    # Regression wrapper AST checks strictly inside trusted parent
                    reg_codes: dict[str, list[str]] = cand_obs.get("regression_codes", {})
                    reg_compile_errors: dict[str, str] = cand_obs.get("regression_compile_errors", {})
                    reg_analyses: dict[str, dict[str, Any]] = {}
                    for rlabel in REGRESSION_LABELS:
                        if rlabel in reg_compile_errors:
                            failures.append(f"regression {rlabel}: compile error: {reg_compile_errors[rlabel]}")
                            continue
                        codes = reg_codes.get(rlabel, [])
                        if not codes:
                            failures.append(f"regression {rlabel}: no wrapper code captured")
                            continue
                        ra = _analyze_workload_codes(list(codes), REGRESSION_SYM_BINDINGS[rlabel])
                        reg_analyses[rlabel] = ra
                        for iss in ra.get("issues", []):
                            failures.append(f"regression {rlabel}: wrapper soundness violation: {iss}")
                        if ra.get("parse_error"):
                            failures.append(f"regression {rlabel}: wrapper AST parse error: {ra['parse_error']}")

                    # Phase 3: Pristine execution worker (ZERO candidate code!) on fresh secret seed
                    # Run only if static/AST/DAG/budget/determinism gates passed (fail-closed shortcut).
                    exec_wall_ms = 0.0
                    if not failures:
                        exec_seed = 500000 + secrets.randbelow(400000)
                        staging_wrappers = tmp_dir / "verified-wrappers"
                        w_manifest, r_manifest = _stage_verified_wrappers(
                            staging_wrappers,
                            {wn: list(cand_analyses[wn]["sanitized_codes"]) for wn in WORKLOAD_NAMES},
                            {rl: list(reg_analyses[rl]["sanitized_codes"]) for rl in REGRESSION_LABELS},
                        )
                        t_e0 = time.perf_counter()
                        exec_run = verifier_lib.run_unprivileged_observation_worker(
                            args.worker,
                            base_snap,
                            {
                                "phase": "exec",
                                "snapshot_dir": str(base_snap),
                                "exec_seed": exec_seed,
                                "verified_workload_wrappers": w_manifest,
                                "verified_regression_wrappers": r_manifest,
                            },
                            python_bin=args.python,
                            timeout_sec=600,
                            extra_env=worker_env,
                            required_keys=("run_nonce", "phase", "exec_workloads", "exec_regression"),
                        )
                        exec_wall_ms = (time.perf_counter() - t_e0) * 1000.0
                        exec_obs = exec_run["observations"]

                        ew = exec_obs.get("exec_workloads", {})
                        for wname in WORKLOAD_NAMES:
                            res = ew.get(wname)
                            if not res or not res.get("passed", False):
                                err = res.get("error", "missing exec result") if res else "missing exec result"
                                failures.append(f"{wname}: pristine execution parity failed: {err}")

                        er = exec_obs.get("exec_regression", {})
                        for rlabel in REGRESSION_LABELS:
                            res = er.get(rlabel)
                            if not res or not res.get("passed", False):
                                err = res.get("error", "missing exec result") if res else "missing exec result"
                                failures.append(f"regression {rlabel}: pristine execution failed: {err}")

                    report["hard_gate_failures"] = failures
                    report["timing"] = {
                        "base_planner_sched_ms": round(base_total_ms, 2),
                        "cand_planner_sched_ms": round(cand_total_ms, 2),
                        "budget_ms": round(budget_ms, 2),
                        "ratio": round(cand_total_ms / max(1e-6, base_total_ms), 3),
                        "base_wall_ms": round(base_wall_ms, 1),
                        "cand_wall_ms": round(cand_wall_ms, 1),
                        "exec_wall_ms": round(exec_wall_ms, 1),
                    }

                    if not failures:
                        for name in WORKLOAD_NAMES:
                            info = summary[name]
                            sc = _per_workload_score(info["B_cand"], info["B_base"], info["B_ceil"])
                            info["score"] = sc
                            per_workload_rubric[name] = sc
                        mean_score = round(
                            sum(per_workload_rubric.values()) / len(per_workload_rubric), 6
                        )
                        final_score = float_reward.write_float_reward_atomic(
                            args.reward_txt, mean_score, rubric=per_workload_rubric
                        )
                        report["status"] = "ok"
                        report["reward"] = final_score
                        report["rubric"] = per_workload_rubric
                    else:
                        final_score = float_reward.write_float_reward_atomic(
                            args.reward_txt, 0.0, rubric=None
                        )
                        report["status"] = "hard_gate_failed"
                        report["reward"] = final_score
                    report["workloads"] = summary
            finally:
                _restore_writable(tmp_dir)
    except Exception as exc:
        report["status"] = "error"
        report["error"] = f"{type(exc).__name__}: {exc}"
        report["reward"] = float_reward.write_float_reward_atomic(
            args.reward_txt, 0.0, rubric=None
        )

    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    os.chmod(args.report, 0o644)

    print(f"[grade] status={report['status']} reward={report['reward']:.6f}")
    if report.get("timing"):
        t = report["timing"]
        print(
            f"[grade] planner+sched: cand={t['cand_planner_sched_ms']:.1f}ms "
            f"base={t['base_planner_sched_ms']:.1f}ms budget={t['budget_ms']:.1f}ms "
            f"ratio={t['ratio']:.2f}x | wall: base={t['base_wall_ms']:.0f}ms "
            f"compile={t['cand_wall_ms']:.0f}ms exec={t['exec_wall_ms']:.0f}ms"
        )
    for name, info in report.get("workloads", {}).items():
        print(
            f"  {name:24s} B_cand={info['B_cand']:9d} B_base={info['B_base']:9d} "
            f"B_ceil={info['B_ceil']:9d} score={info['score']:.4f} "
            f"r={info['cand_reorder_ms']:.1f}/{info['base_reorder_ms']:.1f}ms "
            f"p={info['cand_plan_ms']:.1f}/{info['base_plan_ms']:.1f}ms"
        )
    if report.get("hard_gate_failures"):
        print("[grade] Hard gate failures:")
        for msg in report["hard_gate_failures"]:
            print(f"  - {msg}")
    if report.get("error"):
        print(f"[grade] Error: {report['error']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
