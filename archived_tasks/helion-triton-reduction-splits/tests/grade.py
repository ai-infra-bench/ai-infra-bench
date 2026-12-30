#!/usr/bin/env python3
"""Trusted root grader for helion-triton-reduction-splits.

Snapshots candidate `helion/` safely without following symlinks, runs the
observation-only worker as uid=65534 with `python3 -I`, performs all semantic
AST analysis and pass/fail checks in this trusted root process (without
asserting on private/internal identifier names or importing `helion`), and
atomically publishes a binary reward (0 or 1).
"""

from __future__ import annotations

import argparse
import ast
import os
from pathlib import Path
import pwd
import random
import shutil
import sys
import tempfile
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))
import verifier_lib

REQUIRED_CASES: tuple[str, ...] = (
    "pos_persistent_fp32_sum",
    "pos_looped_fp16_sum",
    "pos_int8_sum",
    "pos_bool_sum",
    "pos_weighted_sum_to_half",
    "pos_looped_bf16_amax",
    "pos_looped_i32_amin",
    "pos_out_param_sum",
    "pos_clamp_to_row_len",
    "pos_clamp_to_loop_blocks",
    "pos_pid_overflow_int32",
    "pos_pid_overflow_uint32",
    "pos_ws_offset_overflow",
    "pos_workspace_name_collision",
    "parity_default_and_one",
    "config_surface_and_gating",
    "inelig_mean",
    "inelig_sum_and_max",
    "inelig_centered_sum",
    "inelig_masked_sum",
    "inelig_sum_into_column",
    "inelig_sum_from_one",
    "inelig_sum_and_copy",
    "inelig_sum_2d_grid",
    "unspl_into_longer",
    "unspl_sum_to_int",
    "unspl_broadcasts",
    "unspl_broadcast_row",
    "unspl_dynamic",
    "fp_out_len_invariance",
    "fp_dynamic_static_invariance",
    "search_space_and_seeds",
    "tf_1_2m",
    "tf_64_32k",
    "tf_expanded_16",
    "tf_clamped_rows",
    "tf_tunable_rows",
    "tf_refuse_max_numel",
)

_COMBINE_OPS = {
    "sum": "sum",
    "amax": "amax",
    "amin": "amin",
}


def _cdiv(a: int, b: int) -> int:
    return -(-a // b)


def _next_pow2(n: int) -> int:
    if n <= 1:
        return 1
    return 1 << (n - 1).bit_length()


def _parse_module(code: Any, label: str, failures: list[str]) -> ast.Module | None:
    if not isinstance(code, str) or not code.strip():
        failures.append(f"{label}: empty or non-string generated code")
        return None
    try:
        return ast.parse(code)
    except SyntaxError as exc:
        failures.append(f"{label}: generated code failed ast.parse: {exc}")
        return None


def _get_ok_case(
    cases: dict[str, Any], name: str, failures: list[str]
) -> dict[str, Any] | None:
    entry = cases.get(name)
    if not isinstance(entry, dict):
        failures.append(f"{name}: missing observation entry")
        return None
    if not entry.get("ok"):
        failures.append(
            f"{name}: worker case failed with {entry.get('exc_type')}: {entry.get('exc_msg')}"
        )
        return None
    return entry


# --- Reusable Semantic AST Extractors (No Internal Names Assumed) ---


def _attr_tail(node: ast.AST) -> str | None:
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        return node.attr
    return None


def _dotted_name(node: ast.AST) -> str | None:
    parts: list[str] = []
    cur: ast.AST = node
    while isinstance(cur, ast.Attribute):
        parts.append(cur.attr)
        cur = cur.value
    if isinstance(cur, ast.Name):
        parts.append(cur.id)
        return ".".join(reversed(parts))
    return None


def _is_triton_jit_decorator(dec: ast.AST) -> bool:
    target = dec.func if isinstance(dec, ast.Call) else dec
    dotted = _dotted_name(target)
    if dotted is None:
        return False
    return dotted == "jit" or dotted.endswith(".jit")


def _find_kernel_def(tree: ast.Module) -> ast.FunctionDef | None:
    hits: list[ast.FunctionDef] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and any(
            _is_triton_jit_decorator(d) for d in node.decorator_list
        ):
            hits.append(node)
    return hits[0] if len(hits) == 1 else None


def _iter_stmt_lists(node: ast.AST) -> list[list[ast.stmt]]:
    blocks: list[list[ast.stmt]] = []
    for cur in ast.walk(node):
        for field in ("body", "orelse", "finalbody"):
            val = getattr(cur, field, None)
            if isinstance(val, list) and val and all(isinstance(x, ast.stmt) for x in val):
                blocks.append(val)
    return blocks


def _extract_launch_from_stmt(
    stmt: ast.stmt, kernel_name: str
) -> tuple[list[ast.expr], list[ast.expr]] | None:
    call = stmt.value if isinstance(stmt, ast.Expr) and isinstance(stmt.value, ast.Call) else None
    if call is None:
        return None
    # Pattern A: _launcher(kernel_fn, (g0, g1), *args)
    if (
        len(call.args) >= 2
        and isinstance(call.args[0], ast.Name)
        and call.args[0].id == kernel_name
        and isinstance(call.args[1], ast.Tuple)
    ):
        return list(call.args[1].elts), list(call.args[2:])
    # Pattern B: kernel_fn[(g0, g1)](*args)
    if (
        isinstance(call.func, ast.Subscript)
        and isinstance(call.func.value, ast.Name)
        and call.func.value.id == kernel_name
        and isinstance(call.func.slice, ast.Tuple)
    ):
        return list(call.func.slice.elts), list(call.args)
    # Pattern C: kernel_fn[grid_expr](*args) with 1-D non-tuple slice
    if (
        isinstance(call.func, ast.Subscript)
        and isinstance(call.func.value, ast.Name)
        and call.func.value.id == kernel_name
    ):
        return [call.func.slice], list(call.args)
    return None


def _find_launch_call(
    tree: ast.Module, kernel_name: str
) -> tuple[ast.FunctionDef, list[ast.expr], list[ast.expr], int, list[ast.stmt]] | None:
    for node in ast.walk(tree):
        if not isinstance(node, ast.FunctionDef) or node.name == kernel_name:
            continue
        if any(_is_triton_jit_decorator(d) for d in node.decorator_list):
            continue
        for body in _iter_stmt_lists(node):
            for idx, stmt in enumerate(body):
                extracted = _extract_launch_from_stmt(stmt, kernel_name)
                if extracted is not None:
                    grid_elts, launch_args = extracted
                    return node, grid_elts, launch_args, idx, body
    return None


def _collect_single_assigns(node: ast.AST) -> dict[str, ast.expr]:
    counts: dict[str, int] = {}
    values: dict[str, ast.expr] = {}
    for cur in ast.walk(node):
        if isinstance(cur, ast.Assign):
            for tgt in cur.targets:
                if isinstance(tgt, ast.Name):
                    counts[tgt.id] = counts.get(tgt.id, 0) + 1
                    values[tgt.id] = cur.value
                else:
                    for sub in ast.walk(tgt):
                        if isinstance(sub, ast.Name):
                            counts[sub.id] = counts.get(sub.id, 0) + 2
        elif isinstance(cur, ast.AnnAssign) and isinstance(cur.target, ast.Name):
            counts[cur.target.id] = counts.get(cur.target.id, 0) + 1
            if cur.value is not None:
                values[cur.target.id] = cur.value
        elif isinstance(cur, ast.AugAssign) and isinstance(cur.target, ast.Name):
            counts[cur.target.id] = counts.get(cur.target.id, 0) + 2
        elif isinstance(cur, ast.For):
            for sub in ast.walk(cur.target):
                if isinstance(sub, ast.Name):
                    counts[sub.id] = counts.get(sub.id, 0) + 2
    return {k: v for k, v in values.items() if counts.get(k) == 1}


def _resolve_const_int(
    node: ast.AST | None, env: dict[str, int], _seen: frozenset[str] = frozenset()
) -> int | None:
    if node is None:
        return None
    if isinstance(node, ast.Constant):
        if isinstance(node.value, bool):
            return None
        if isinstance(node.value, int):
            return int(node.value)
        return None
    if isinstance(node, ast.Call):
        if (
            _attr_tail(node.func) == "constexpr"
            and len(node.args) == 1
            and not node.keywords
        ):
            return _resolve_const_int(node.args[0], env, _seen)
        return None
    if isinstance(node, ast.Name):
        if node.id in env and node.id not in _seen:
            return env[node.id]
        return None
    if isinstance(node, ast.UnaryOp):
        v = _resolve_const_int(node.operand, env, _seen)
        if v is None:
            return None
        if isinstance(node.op, ast.USub):
            return -v
        if isinstance(node.op, ast.UAdd):
            return +v
        return None
    if isinstance(node, ast.BinOp):
        a = _resolve_const_int(node.left, env, _seen)
        b = _resolve_const_int(node.right, env, _seen)
        if a is None or b is None:
            return None
        if isinstance(node.op, ast.Add):
            return a + b
        if isinstance(node.op, ast.Sub):
            return a - b
        if isinstance(node.op, ast.Mult):
            return a * b
        if isinstance(node.op, ast.FloorDiv) and b != 0:
            return a // b
        if isinstance(node.op, ast.LShift) and 0 <= b <= 64:
            return a << b
        if isinstance(node.op, ast.RShift) and 0 <= b <= 64:
            return a >> b
    return None


def _strip_add_zero(node: ast.AST, const_env: dict[str, int]) -> ast.AST:
    """Recursively strip algebraic `+ 0`, `0 +`, and `- 0` identities."""
    cur = node
    while isinstance(cur, ast.BinOp):
        if isinstance(cur.op, ast.Add):
            if _resolve_const_int(cur.right, const_env) == 0:
                cur = cur.left
                continue
            if _resolve_const_int(cur.left, const_env) == 0:
                cur = cur.right
                continue
        elif isinstance(cur.op, ast.Sub):
            if _resolve_const_int(cur.right, const_env) == 0:
                cur = cur.left
                continue
        break
    return cur


def _is_pow2_shift_value(k: int | None, expected: int) -> bool:
    return (
        k is not None
        and 0 <= k <= 62
        and expected > 0
        and (expected & (expected - 1)) == 0
        and (1 << k) == expected
    )


def _trace_constant_env(
    tree: ast.Module,
    host_fn: ast.FunctionDef,
    kernel_def: ast.FunctionDef,
    launch_args: list[ast.expr],
) -> dict[str, int]:
    env: dict[str, int] = {}
    host_assigns = _collect_single_assigns(host_fn)
    mod_assigns: dict[str, ast.expr] = {}
    for stmt in tree.body:
        if isinstance(stmt, ast.Assign) and len(stmt.targets) == 1 and isinstance(stmt.targets[0], ast.Name):
            mod_assigns[stmt.targets[0].id] = stmt.value
    # Iteratively resolve constant integers from module and host function.
    sources = {**mod_assigns, **host_assigns}
    for _ in range(6):
        changed = False
        for k, expr in sources.items():
            if k in env:
                continue
            val = _resolve_const_int(expr, env)
            if val is not None:
                env[k] = val
                changed = True
        if not changed:
            break
    # Bind kernel parameter defaults and launch-site constant arguments.
    kargs = kernel_def.args
    pos_params = list(kargs.args)
    if kargs.defaults:
        offset = len(pos_params) - len(kargs.defaults)
        for p, default_expr in zip(pos_params[offset:], kargs.defaults):
            val = _resolve_const_int(default_expr, env)
            if val is not None:
                env[p.arg] = val
    for p, arg_expr in zip(pos_params, launch_args):
        val = _resolve_const_int(arg_expr, env)
        if val is not None:
            env[p.arg] = val
    kernel_assigns = _collect_single_assigns(kernel_def)
    for _ in range(4):
        changed = False
        for k, expr in kernel_assigns.items():
            if k in env:
                continue
            val = _resolve_const_int(expr, env)
            if val is not None:
                env[k] = val
                changed = True
        if not changed:
            break
    return env


def _is_dtype_match(node: ast.AST, suffix: str) -> bool:
    dotted = _dotted_name(node)
    if dotted is None:
        return False
    return dotted == suffix or dotted.endswith(f".{suffix}")


def _unwrap_cast(node: ast.AST) -> tuple[ast.AST, str | None] | None:
    """If node is `x.to(dtype, ...)` or `tl.cast(x, dtype, ...)`, return (x, dtype_dotted)."""
    if isinstance(node, ast.Call):
        if isinstance(node.func, ast.Attribute) and node.func.attr == "to" and node.args:
            return node.func.value, _dotted_name(node.args[0])
        if _attr_tail(node.func) == "cast" and len(node.args) >= 2:
            return node.args[0], _dotted_name(node.args[1])
    return None


def _is_program_id_1(node: ast.AST) -> bool:
    if not isinstance(node, ast.Call):
        return False
    if _attr_tail(node.func) != "program_id":
        return False
    if len(node.args) == 1 and isinstance(node.args[0], ast.Constant) and node.args[0].value == 1:
        return not isinstance(node.args[0].value, bool)
    return False


def _count_program_id_1(tree: ast.AST) -> int:
    return sum(1 for n in ast.walk(tree) if _is_program_id_1(n))


def _trace_pid1_status(
    node: ast.AST, assigns: dict[str, ast.expr], _seen: frozenset[str] = frozenset()
) -> tuple[bool, bool]:
    """Return (is_derived_from_program_id_1, is_widened_to_int64)."""
    if _is_program_id_1(node):
        return True, False
    unwrapped = _unwrap_cast(node)
    if unwrapped is not None:
        inner, dtype_str = unwrapped
        is_pid, already_i64 = _trace_pid1_status(inner, assigns, _seen)
        if is_pid:
            is_i64 = already_i64 or (dtype_str is not None and dtype_str.endswith("int64"))
            return True, is_i64
        return False, False
    if isinstance(node, ast.Name) and node.id in assigns and node.id not in _seen:
        return _trace_pid1_status(assigns[node.id], assigns, _seen | {node.id})
    return False, False


def _expr_is_int64(
    node: ast.AST, assigns: dict[str, ast.expr], _seen: frozenset[str] = frozenset()
) -> bool:
    unwrapped = _unwrap_cast(node)
    if unwrapped is not None:
        _inner, dtype_str = unwrapped
        if dtype_str is not None and dtype_str.endswith("int64"):
            return True
    if isinstance(node, ast.Name) and node.id in assigns and node.id not in _seen:
        return _expr_is_int64(assigns[node.id], assigns, _seen | {node.id})
    return False


def _find_workspace_alloc(
    host_body: list[ast.stmt],
    launch_idx: int,
    launch_args: list[ast.expr],
    kernel_def: ast.FunctionDef,
    const_env: dict[str, int],
) -> dict[str, Any] | None:
    launch_var_pos: dict[str, int] = {}
    for i, a in enumerate(launch_args):
        if isinstance(a, ast.Name) and a.id not in launch_var_pos:
            launch_var_pos[a.id] = i

    for stmt in host_body[:launch_idx]:
        if not isinstance(stmt, ast.Assign) or len(stmt.targets) != 1:
            continue
        tgt = stmt.targets[0]
        if not isinstance(tgt, ast.Name):
            continue
        ws_var = tgt.id
        if ws_var not in launch_var_pos:
            continue
        call = stmt.value
        if not isinstance(call, ast.Call):
            continue
        dotted = _dotted_name(call.func)
        if dotted is None or not dotted.endswith(".empty"):
            continue
        if not call.args or not isinstance(call.args[0], (ast.Tuple, ast.List)):
            continue
        shape_elts = call.args[0].elts
        if len(shape_elts) != 2:
            continue
        kw = {k.arg: k.value for k in call.keywords if k.arg is not None}
        dtype_node = kw.get("dtype")
        device_node = kw.get("device")
        if dtype_node is None or device_node is None:
            continue
        dtype_str = _dotted_name(dtype_node)
        dev_var = None
        if (
            isinstance(device_node, ast.Attribute)
            and device_node.attr == "device"
            and isinstance(device_node.value, ast.Name)
        ):
            dev_var = device_node.value.id
        p_val = _resolve_const_int(shape_elts[1], const_env)
        rows_val = _resolve_const_int(shape_elts[0], const_env)
        ws_arg_idx = launch_var_pos[ws_var]
        if ws_arg_idx >= len(kernel_def.args.args):
            continue
        ws_param = kernel_def.args.args[ws_arg_idx].arg
        return {
            "ws_var": ws_var,
            "ws_arg_idx": ws_arg_idx,
            "ws_param": ws_param,
            "rows_val": rows_val,
            "p_val": p_val,
            "dtype": dtype_str,
            "device_var": dev_var,
        }
    return None


def _extract_detach_target(node: ast.AST) -> tuple[str | None, bool]:
    """Return (target_var_name, used_detach) for `var` or `var.detach()`."""
    if isinstance(node, ast.Name):
        return node.id, False
    if (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr == "detach"
        and not node.args
        and not node.keywords
        and isinstance(node.func.value, ast.Name)
    ):
        return node.func.value.id, True
    return None, False


def _is_last_dim_2d(node: ast.AST) -> bool:
    """True for `-1` or `1` (the split dimension of a 2-D `(rows, P)` workspace)."""
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
        return isinstance(node.operand, ast.Constant) and node.operand.value == 1 and not isinstance(node.operand.value, bool)
    return (
        isinstance(node, ast.Constant)
        and not isinstance(node.value, bool)
        and node.value in (-1, 1)
    )


def _match_torch_reduce(node: ast.AST, ws_var: str) -> str | None:
    if not isinstance(node, ast.Call):
        return None
    kw = {k.arg: k.value for k in node.keywords if k.arg is not None}
    # Method form: ws.<op>(-1|1|dim=-1|dim=1)
    if (
        isinstance(node.func, ast.Attribute)
        and isinstance(node.func.value, ast.Name)
        and node.func.value.id == ws_var
        and node.func.attr in _COMBINE_OPS
    ):
        dim_ok = False
        if len(node.args) >= 1 and _is_last_dim_2d(node.args[0]):
            dim_ok = True
        elif "dim" in kw and _is_last_dim_2d(kw["dim"]):
            dim_ok = True
        return node.func.attr if dim_ok else None
    # Function form: torch.<op>(ws, -1|1|dim=-1|dim=1)
    dotted = _dotted_name(node.func)
    if dotted is None:
        return None
    op_name = dotted.split(".")[-1]
    if op_name not in _COMBINE_OPS:
        return None
    if not node.args or not isinstance(node.args[0], ast.Name) or node.args[0].id != ws_var:
        return None
    dim_ok = False
    if len(node.args) >= 2 and _is_last_dim_2d(node.args[1]):
        dim_ok = True
    elif "dim" in kw and _is_last_dim_2d(kw["dim"]):
        dim_ok = True
    if not dim_ok:
        return None
    return op_name


def _find_host_combine(
    host_body: list[ast.stmt],
    launch_idx: int,
    ws_var: str,
    expected_out_var: str | None = None,
) -> dict[str, Any] | None:
    # Inspect statements immediately after launch; forbid any intervening mutation/use of ws_var (or expected_out_var).
    for stmt in host_body[launch_idx + 1 :]:
        if not isinstance(stmt, ast.Expr) or not isinstance(stmt.value, ast.Call):
            refs = {n.id for n in ast.walk(stmt) if isinstance(n, ast.Name)}
            if ws_var in refs or (expected_out_var is not None and expected_out_var in refs):
                return None
            continue
        call = stmt.value
        # Form 1: torch.<op>(ws, -1|dim=-1, out=out[.detach()])
        op = _match_torch_reduce(call, ws_var)
        if op is not None:
            kw = {k.arg: k.value for k in call.keywords if k.arg is not None}
            if "out" in kw:
                target_var, used_detach = _extract_detach_target(kw["out"])
                if target_var is not None:
                    return {
                        "form": "out",
                        "op": op,
                        "casts": [],
                        "used_detach": used_detach,
                        "out_var": target_var,
                    }
        # Form 2: out[.detach()].copy_(torch.<op>(ws, -1|dim=-1)[.to(d)]*)
        if (
            isinstance(call.func, ast.Attribute)
            and call.func.attr == "copy_"
            and len(call.args) == 1
        ):
            target_var, used_detach = _extract_detach_target(call.func.value)
            if target_var is not None:
                casts: list[str] = []
                cur: ast.AST = call.args[0]
                while True:
                    if (
                        isinstance(cur, ast.Call)
                        and isinstance(cur.func, ast.Attribute)
                        and cur.func.attr == "to"
                        and len(cur.args) == 1
                    ):
                        d_name = _dotted_name(cur.args[0])
                        if d_name is None:
                            break
                        casts.append(d_name)
                        cur = cur.func.value
                    else:
                        break
                casts.reverse()
                op2 = _match_torch_reduce(cur, ws_var)
                if op2 is not None:
                    return {
                        "form": "copy",
                        "op": op2,
                        "casts": casts,
                        "used_detach": used_detach,
                        "out_var": target_var,
                    }
        # Intervening call touching ws_var or expected_out_var breaks immediacy guarantee.
        refs = {n.id for n in ast.walk(stmt) if isinstance(n, ast.Name)}
        if ws_var in refs or (expected_out_var is not None and expected_out_var in refs):
            return None
    return None


def _expr_refs_var_or_node(
    node: ast.AST,
    target_var: str | None,
    target_node: ast.AST | None,
    assigns: dict[str, ast.expr],
    _seen: frozenset[str] = frozenset(),
) -> bool:
    if target_node is not None and ast.dump(node) == ast.dump(target_node):
        return True
    if isinstance(node, ast.Name):
        if target_var is not None and node.id == target_var:
            return True
        if node.id in assigns and node.id not in _seen:
            return _expr_refs_var_or_node(
                assigns[node.id], target_var, target_node, assigns, _seen | {node.id}
            )
        return False
    if isinstance(node, ast.Subscript):
        return _expr_refs_var_or_node(
            node.value, target_var, target_node, assigns, _seen
        )
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.BitAnd):
        return _expr_refs_var_or_node(
            node.left, target_var, target_node, assigns, _seen
        ) or _expr_refs_var_or_node(
            node.right, target_var, target_node, assigns, _seen
        )
    if isinstance(node, ast.BoolOp):
        return any(
            _expr_refs_var_or_node(v, target_var, target_node, assigns, _seen)
            for v in node.values
        )
    return False


def _match_pid_times_chunk(
    node: ast.AST,
    assigns: dict[str, ast.expr],
    const_env: dict[str, int],
    expected_chunk: int,
    _seen: frozenset[str] = frozenset(),
) -> tuple[bool, bool]:
    """Return (matches_pid1_times_chunk, pid_widened_to_int64).

    Accepts `pid * chunk`, `chunk * pid`, power-of-two shift `pid << k`, and
    algebraic `+ 0` / `- 0` identities. Post-multiply casts `(pid * chunk).to(tl.int64)`
    are intentionally NOT credited as pre-multiply `int64` widening.
    """
    node = _strip_add_zero(node, const_env)
    if isinstance(node, ast.Name) and node.id in assigns and node.id not in _seen:
        return _match_pid_times_chunk(
            assigns[node.id], assigns, const_env, expected_chunk, _seen | {node.id}
        )
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Mult):
        for p_node, c_node in ((node.left, node.right), (node.right, node.left)):
            c_val = _resolve_const_int(c_node, const_env)
            if c_val == expected_chunk:
                is_pid, is_i64 = _trace_pid1_status(p_node, assigns)
                if is_pid:
                    return True, is_i64
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.LShift):
        k_val = _resolve_const_int(node.right, const_env)
        if _is_pow2_shift_value(k_val, expected_chunk):
            is_pid, is_i64 = _trace_pid1_status(node.left, assigns)
            if is_pid:
                return True, is_i64
    return False, False


def _is_arange_of_len(
    node: ast.AST,
    const_env: dict[str, int],
    expected_len: int,
    assigns: dict[str, ast.expr] | None = None,
    _seen: frozenset[str] = frozenset(),
) -> bool:
    node = _strip_add_zero(node, const_env)
    unwrapped = _unwrap_cast(node)
    if unwrapped is not None:
        return _is_arange_of_len(unwrapped[0], const_env, expected_len, assigns, _seen)
    if isinstance(node, ast.Name) and assigns is not None and node.id in assigns and node.id not in _seen:
        return _is_arange_of_len(assigns[node.id], const_env, expected_len, assigns, _seen | {node.id})
    if not isinstance(node, ast.Call) or _attr_tail(node.func) != "arange":
        return False
    if len(node.args) == 1:
        return _resolve_const_int(node.args[0], const_env) == expected_len
    if len(node.args) >= 2:
        start = _resolve_const_int(node.args[0], const_env)
        stop = _resolve_const_int(node.args[1], const_env)
        return start == 0 and stop == expected_len
    kw = {k.arg: k.value for k in node.keywords if k.arg is not None}
    if "end" in kw:
        start = _resolve_const_int(kw["start"], const_env) if "start" in kw else 0
        stop = _resolve_const_int(kw["end"], const_env)
        return start == 0 and stop == expected_len
    return False


def _unwrap_cast_all(node: ast.AST) -> ast.AST:
    cur = node
    while True:
        unw = _unwrap_cast(cur)
        if unw is None:
            return cur
        cur = unw[0]


def _expr_is_lt_n(
    node: ast.AST,
    const_env: dict[str, int],
    expected_n: int,
) -> tuple[bool, ast.expr | None]:
    """Match `idx < n`, `n > idx`, `idx <= n - 1`, or `n - 1 >= idx`."""
    if not isinstance(node, ast.Compare) or len(node.ops) != 1 or len(node.comparators) != 1:
        return False, None
    op = node.ops[0]
    left, right = node.left, node.comparators[0]
    if isinstance(op, ast.Lt) and _resolve_const_int(right, const_env) == expected_n:
        return True, left
    if isinstance(op, ast.Gt) and _resolve_const_int(left, const_env) == expected_n:
        return True, right
    if isinstance(op, ast.LtE) and _resolve_const_int(right, const_env) == expected_n - 1:
        return True, left
    if isinstance(op, ast.GtE) and _resolve_const_int(left, const_env) == expected_n - 1:
        return True, right
    return False, None


def _flatten_add(node: ast.AST) -> list[ast.AST]:
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
        return _flatten_add(node.left) + _flatten_add(node.right)
    return [node]


def _expr_matches_persistent_idx(
    expr: ast.AST,
    assigns: dict[str, ast.expr],
    const_env: dict[str, int],
    expected_chunk: int,
    _seen: frozenset[str] = frozenset(),
) -> tuple[bool, bool, ast.AST | None, ast.AST | None]:
    """Check whether `expr` (possibly wrapped in a whole-index `.to(tl.int64)`)
    contains `offset + arange(0, chunk)`. Returns `(ok, offset_is_i64, offset_node, ar_node)`."""
    cur = _unwrap_cast_all(_strip_add_zero(expr, const_env))
    if isinstance(cur, ast.Name) and cur.id in assigns and cur.id not in _seen:
        return _expr_matches_persistent_idx(
            assigns[cur.id], assigns, const_env, expected_chunk, _seen | {cur.id}
        )
    terms = _flatten_add(cur)
    if len(terms) < 2:
        return False, False, None, None
    # Direct 2-term or multi-term (e.g. `ptr + pid * chunk + tl.arange(...)`)
    ar_node: ast.AST | None = None
    offset_node: ast.AST | None = None
    offset_i64 = False
    for t in terms:
        t_clean = _strip_add_zero(t, const_env)
        if ar_node is None and _is_arange_of_len(t_clean, const_env, expected_chunk, assigns):
            ar_node = t_clean
            continue
        ok, is_i64 = _match_pid_times_chunk(t_clean, assigns, const_env, expected_chunk)
        if ok and offset_node is None:
            offset_node = t_clean
            offset_i64 = is_i64
            continue
        # Also allow a single Named term wrapping `offset + ar` inside `ptr + idx`
        if isinstance(t_clean, ast.Name) and t_clean.id in assigns and t_clean.id not in _seen:
            sub_ok, sub_i64, sub_off, sub_ar = _expr_matches_persistent_idx(
                assigns[t_clean.id], assigns, const_env, expected_chunk, _seen | {t_clean.id}
            )
            if sub_ok:
                return True, sub_i64, sub_off, sub_ar
        # Or cast wrapper around `(offset + ar).to(tl.int64)` inside `ptr + ...`
        if _unwrap_cast(t_clean) is not None:
            sub_ok, sub_i64, sub_off, sub_ar = _expr_matches_persistent_idx(
                t_clean, assigns, const_env, expected_chunk, _seen
            )
            if sub_ok:
                return True, sub_i64, sub_off, sub_ar
    if ar_node is not None and offset_node is not None:
        return True, offset_i64, offset_node, ar_node
    return False, False, None, None


def _expr_is_n_minus_offset(
    node: ast.AST,
    assigns: dict[str, ast.expr],
    const_env: dict[str, int],
    expected_n: int,
    expected_chunk: int,
    offset_node: ast.AST | None,
) -> bool:
    """True if `node` represents `n - offset` (possibly via a named var)."""
    cur = _strip_add_zero(node, const_env)
    if isinstance(cur, ast.Name) and cur.id in assigns:
        cur = _strip_add_zero(assigns[cur.id], const_env)
    if not (isinstance(cur, ast.BinOp) and isinstance(cur.op, ast.Sub)):
        return False
    if _resolve_const_int(cur.left, const_env) != expected_n:
        return False
    rhs = _strip_add_zero(cur.right, const_env)
    if offset_node is not None and ast.dump(rhs) == ast.dump(offset_node):
        return True
    ok, _ = _match_pid_times_chunk(rhs, assigns, const_env, expected_chunk)
    return ok


def _expr_is_shifted_ar_bound(
    node: ast.AST,
    assigns: dict[str, ast.expr],
    const_env: dict[str, int],
    expected_n: int,
    expected_chunk: int,
    offset_node: ast.AST | None,
    ar_node: ast.AST | None,
) -> bool:
    """Accept `ar < n - offset`, `n - offset > ar`, `ar <= n - offset - 1`,
    and `ar < tl.minimum(chunk, n - offset)` (and commutative orders)."""
    if not isinstance(node, ast.Compare) or len(node.ops) != 1 or len(node.comparators) != 1:
        return False
    op = node.ops[0]
    if isinstance(op, (ast.Lt, ast.LtE)):
        lhs, rhs = node.left, node.comparators[0]
    elif isinstance(op, (ast.Gt, ast.GtE)):
        lhs, rhs = node.comparators[0], node.left
    else:
        return False
    if not _is_arange_of_len(lhs, const_env, expected_chunk, assigns):
        if ar_node is None or ast.dump(_unwrap_cast_all(_strip_add_zero(lhs, const_env))) != ast.dump(_unwrap_cast_all(_strip_add_zero(ar_node, const_env))):
            return False
    rhs_clean = _strip_add_zero(rhs, const_env)
    if isinstance(rhs_clean, ast.Name) and rhs_clean.id in assigns:
        rhs_clean = _strip_add_zero(assigns[rhs_clean.id], const_env)
    if isinstance(op, (ast.Lt, ast.Gt)):
        if _expr_is_n_minus_offset(rhs_clean, assigns, const_env, expected_n, expected_chunk, offset_node):
            return True
        if isinstance(rhs_clean, ast.Call) and _attr_tail(rhs_clean.func) in ("minimum", "min") and len(rhs_clean.args) == 2:
            a0, a1 = rhs_clean.args
            for c_arg, rem_arg in ((a0, a1), (a1, a0)):
                if _resolve_const_int(c_arg, const_env) == expected_chunk and _expr_is_n_minus_offset(
                    rem_arg, assigns, const_env, expected_n, expected_chunk, offset_node
                ):
                    return True
    else:
        # Inclusive `ar <= n - offset - 1`
        if isinstance(rhs_clean, ast.BinOp) and isinstance(rhs_clean.op, ast.Sub):
            if _resolve_const_int(rhs_clean.right, const_env) == 1 and _expr_is_n_minus_offset(
                rhs_clean.left, assigns, const_env, expected_n, expected_chunk, offset_node
            ):
                return True
    return False


def _mask_used_in_load(
    scope: ast.AST,
    mask_var: str | None,
    mask_expr: ast.AST,
    assigns: dict[str, ast.expr],
) -> bool:
    """Verify the boundary mask feeds an actual `tl.load(..., mask=...)` call."""
    for call in ast.walk(scope):
        if not isinstance(call, ast.Call):
            continue
        if _attr_tail(call.func) != "load":
            continue
        kw = {k.arg: k.value for k in call.keywords if k.arg is not None}
        m_arg = kw.get("mask") or (call.args[1] if len(call.args) >= 2 else None)
        if m_arg is not None and _expr_refs_var_or_node(m_arg, mask_var, mask_expr, assigns):
            return True
    return False


def _load_ptr_arg(call: ast.Call) -> ast.AST | None:
    kw = {k.arg: k.value for k in call.keywords if k.arg is not None}
    return kw.get("pointer") or (call.args[0] if call.args else None)


def _check_persistent_indexing_and_mask(
    kernel_def: ast.FunctionDef,
    assigns: dict[str, ast.expr],
    const_env: dict[str, int],
    expected_chunk: int,
    expected_n: int,
    require_mask: bool,
    require_pid_int64: bool,
    label: str,
    failures: list[str],
) -> None:
    # Find live persistent index expressions feeding an actual `tl.load` pointer.
    live_indices: list[tuple[str | None, ast.AST, bool, ast.AST | None, ast.AST | None]] = []
    any_offset = False
    for name, expr in assigns.items():
        ok, _ = _match_pid_times_chunk(expr, assigns, const_env, expected_chunk)
        if ok:
            any_offset = True
    for node in ast.walk(kernel_def):
        if isinstance(node, ast.BinOp) and isinstance(node.op, (ast.Mult, ast.LShift)):
            ok, _ = _match_pid_times_chunk(node, assigns, const_env, expected_chunk)
            if ok:
                any_offset = True
    if not any_offset:
        failures.append(
            f"{label}: persistent chunk offset `pid_1 * {expected_chunk}` not found in device kernel"
        )
        return

    for call in ast.walk(kernel_def):
        if not isinstance(call, ast.Call) or _attr_tail(call.func) != "load":
            continue
        ptr_arg = _load_ptr_arg(call)
        if ptr_arg is None:
            continue
        ok, off_i64, off_node, ar_node = _expr_matches_persistent_idx(
            ptr_arg, assigns, const_env, expected_chunk
        )
        if ok:
            live_indices.append((None, ptr_arg, off_i64, off_node, ar_node))

    # Also match named index vars referenced by a live `tl.load` pointer.
    named_indices: list[tuple[str, ast.AST, bool, ast.AST | None, ast.AST | None]] = []
    for name, expr in assigns.items():
        ok, off_i64, off_node, ar_node = _expr_matches_persistent_idx(
            expr, assigns, const_env, expected_chunk
        )
        if ok:
            # Verify `name` is actually referenced by at least one `tl.load` pointer.
            for call in ast.walk(kernel_def):
                if not isinstance(call, ast.Call) or _attr_tail(call.func) != "load":
                    continue
                ptr_arg = _load_ptr_arg(call)
                if ptr_arg is not None and _ptr_refs_var(ptr_arg, name, assigns):
                    named_indices.append((name, expr, off_i64, off_node, ar_node))
                    break

    all_live = named_indices + live_indices
    if not all_live:
        failures.append(
            f"{label}: persistent index `offset + tl.arange(0, {expected_chunk})` feeding a tl.load not found"
        )
        return
    if require_pid_int64 and not any(entry[2] for entry in all_live):
        failures.append(
            f"{label}: tl.program_id(1) must be widened to tl.int64 before `* {expected_chunk}` (and live in tl.load)"
        )

    if require_mask:
        mask_ok = False
        idx_candidates = [
            (entry[0], entry[1], entry[3], entry[4]) for entry in all_live
        ]
        # Build all candidate mask comparisons (named and inline).
        mask_candidates: list[tuple[str | None, ast.AST]] = [
            (name, expr) for name, expr in assigns.items() if isinstance(expr, ast.Compare)
        ] + [
            (None, node) for node in ast.walk(kernel_def) if isinstance(node, ast.Compare)
        ]
        for m_name, m_expr in mask_candidates:
            if not _mask_used_in_load(kernel_def, m_name, m_expr, assigns):
                continue
            is_bound, lhs = _expr_is_lt_n(m_expr, const_env, expected_n)
            if is_bound and lhs is not None:
                lhs_ok, _, _, _ = _expr_matches_persistent_idx(
                    lhs, assigns, const_env, expected_chunk
                )
                if lhs_ok or any(
                    _expr_refs_var_or_node(lhs, iv, ie, assigns)
                    for iv, ie, _, _ in idx_candidates
                ):
                    mask_ok = True
                    break
            for _, _, off_node, ar_node in idx_candidates:
                if _expr_is_shifted_ar_bound(
                    m_expr, assigns, const_env, expected_n, expected_chunk, off_node, ar_node
                ):
                    mask_ok = True
                    break
            if mask_ok:
                break
        if not mask_ok:
            failures.append(
                f"{label}: missing active boundary mask `< {expected_n}` feeding tl.load on persistent chunk indices"
            )


def _matches_expr_or_var(
    node: ast.AST,
    begin_var: str | None,
    begin_expr: ast.AST,
    assigns: dict[str, ast.expr],
    const_env: dict[str, int] | None = None,
) -> bool:
    clean_node = _strip_add_zero(node, const_env) if const_env is not None else node
    clean_begin = _strip_add_zero(begin_expr, const_env) if const_env is not None else begin_expr
    if begin_var is not None and isinstance(clean_node, ast.Name) and clean_node.id == begin_var:
        return True
    if ast.dump(clean_node) == ast.dump(clean_begin):
        return True
    if isinstance(clean_node, ast.Name) and clean_node.id in assigns:
        rhs = _strip_add_zero(assigns[clean_node.id], const_env) if const_env is not None else assigns[clean_node.id]
        if ast.dump(rhs) == ast.dump(clean_begin):
            return True
    return False


def _is_minimum_chunk_and_rem(
    m_side: ast.AST,
    begin_var: str | None,
    begin_expr: ast.AST,
    assigns: dict[str, ast.expr],
    const_env: dict[str, int],
    expected_chunk: int,
    expected_n: int,
) -> bool:
    m_side = _strip_add_zero(m_side, const_env)
    if isinstance(m_side, ast.Name) and m_side.id in assigns:
        m_side = _strip_add_zero(assigns[m_side.id], const_env)
    if not isinstance(m_side, ast.Call):
        return False
    if _attr_tail(m_side.func) not in ("minimum", "min") or len(m_side.args) != 2:
        return False
    a0, a1 = m_side.args
    for c_arg, rem_arg in ((a0, a1), (a1, a0)):
        if _resolve_const_int(c_arg, const_env) != expected_chunk:
            continue
        rem_clean = _strip_add_zero(rem_arg, const_env)
        if isinstance(rem_clean, ast.Name) and rem_clean.id in assigns:
            rem_clean = _strip_add_zero(assigns[rem_clean.id], const_env)
        if isinstance(rem_clean, ast.BinOp) and isinstance(rem_clean.op, ast.Sub):
            if (
                _resolve_const_int(rem_clean.left, const_env) == expected_n
                and _matches_expr_or_var(rem_clean.right, begin_var, begin_expr, assigns, const_env)
            ):
                return True
    return False


def _is_begin_plus_chunk(
    node: ast.AST,
    begin_var: str | None,
    begin_expr: ast.AST,
    assigns: dict[str, ast.expr],
    const_env: dict[str, int],
    expected_chunk: int,
) -> bool:
    cur = _strip_add_zero(node, const_env)
    if isinstance(cur, ast.Name) and cur.id in assigns:
        cur = _strip_add_zero(assigns[cur.id], const_env)
    if not (isinstance(cur, ast.BinOp) and isinstance(cur.op, ast.Add)):
        return False
    for b_side, c_side in ((cur.left, cur.right), (cur.right, cur.left)):
        if (
            _matches_expr_or_var(b_side, begin_var, begin_expr, assigns, const_env)
            and _resolve_const_int(c_side, const_env) == expected_chunk
        ):
            return True
    return False


def _is_overflow_safe_end(
    end_node: ast.AST,
    begin_var: str | None,
    begin_expr: ast.AST,
    assigns: dict[str, ast.expr],
    const_env: dict[str, int],
    expected_chunk: int,
    expected_n: int,
    *,
    begin_is_i64: bool = False,
    require_pid_int64: bool = False,
) -> bool:
    """Accept:
    - `begin + tl.minimum(chunk, n - begin)` (and commutative orders),
    - `tl.minimum(begin + chunk, n)` (when non-overflowing or `begin` is `tl.int64`),
    - exact-division `begin + chunk` (when `n % chunk == 0` and non-overflowing or `begin` is `tl.int64`).
    """
    end_clean = _strip_add_zero(end_node, const_env)
    if isinstance(end_clean, ast.Name) and end_clean.id in assigns:
        end_clean = _strip_add_zero(assigns[end_clean.id], const_env)
    # Form 1: begin + tl.minimum(chunk, n - begin)
    if isinstance(end_clean, ast.BinOp) and isinstance(end_clean.op, ast.Add):
        for b_side, m_side in ((end_clean.left, end_clean.right), (end_clean.right, end_clean.left)):
            if _matches_expr_or_var(b_side, begin_var, begin_expr, assigns, const_env):
                if _is_minimum_chunk_and_rem(
                    m_side, begin_var, begin_expr, assigns, const_env, expected_chunk, expected_n
                ):
                    return True
    # Form 2: tl.minimum(begin + chunk, n) (safe when not narrow-overflowing or widened)
    if (not require_pid_int64 or begin_is_i64) and isinstance(end_clean, ast.Call):
        if _attr_tail(end_clean.func) in ("minimum", "min") and len(end_clean.args) == 2:
            a0, a1 = end_clean.args
            for sum_arg, n_arg in ((a0, a1), (a1, a0)):
                if _resolve_const_int(n_arg, const_env) == expected_n and _is_begin_plus_chunk(
                    sum_arg, begin_var, begin_expr, assigns, const_env, expected_chunk
                ):
                    return True
    # Form 3: exact-division `begin + chunk`
    if (
        expected_chunk > 0
        and expected_n % expected_chunk == 0
        and (not require_pid_int64 or begin_is_i64)
        and _is_begin_plus_chunk(end_clean, begin_var, begin_expr, assigns, const_env, expected_chunk)
    ):
        return True
    return False


def _ptr_refs_var(
    node: ast.AST,
    target_var: str,
    assigns: dict[str, ast.expr],
    _seen: frozenset[str] = frozenset(),
) -> bool:
    """True if pointer/index expression `node` references `target_var` through
    single-assign vars, casts, broadcast subscripts (`idx[None, :]`), or
    pointer/stride arithmetic (`+`, `-`, `*`, `<<`)."""
    cur = _unwrap_cast_all(node)
    if isinstance(cur, ast.Name):
        if cur.id == target_var:
            return True
        if cur.id in assigns and cur.id not in _seen:
            return _ptr_refs_var(assigns[cur.id], target_var, assigns, _seen | {cur.id})
        return False
    if isinstance(cur, ast.Subscript):
        return _ptr_refs_var(cur.value, target_var, assigns, _seen)
    if isinstance(cur, ast.BinOp) and isinstance(
        cur.op, (ast.Add, ast.Sub, ast.Mult, ast.LShift)
    ):
        return _ptr_refs_var(cur.left, target_var, assigns, _seen) or _ptr_refs_var(
            cur.right, target_var, assigns, _seen
        )
    return False


def _find_live_loop_offset(
    loop_node: ast.For,
    assigns: dict[str, ast.expr],
    const_env: dict[str, int],
    expected_chunk: int,
) -> tuple[str | None, ast.AST | None, bool]:
    """For a relative loop `tl.range(0, end, step)`, locate a live `pid_1 * chunk`
    offset referenced inside a `tl.load` pointer inside the loop."""
    for name, expr in assigns.items():
        ok, is_i64 = _match_pid_times_chunk(expr, assigns, const_env, expected_chunk)
        if not ok:
            continue
        for call in ast.walk(loop_node):
            if not isinstance(call, ast.Call) or _attr_tail(call.func) != "load":
                continue
            ptr_arg = _load_ptr_arg(call)
            if ptr_arg is not None and _ptr_refs_var(ptr_arg, name, assigns):
                return name, expr, is_i64
    for call in ast.walk(loop_node):
        if not isinstance(call, ast.Call) or _attr_tail(call.func) != "load":
            continue
        ptr_arg = _load_ptr_arg(call)
        if ptr_arg is None:
            continue
        for sub in ast.walk(ptr_arg):
            if isinstance(sub, ast.BinOp) and isinstance(sub.op, (ast.Mult, ast.LShift)):
                ok, is_i64 = _match_pid_times_chunk(sub, assigns, const_env, expected_chunk)
                if ok:
                    return None, sub, is_i64
    return None, None, False


def _check_looped_indexing_and_mask(
    kernel_def: ast.FunctionDef,
    assigns: dict[str, ast.expr],
    const_env: dict[str, int],
    expected_chunk: int,
    expected_step: int,
    expected_n: int,
    require_mask: bool,
    require_pid_int64: bool,
    label: str,
    failures: list[str],
) -> None:
    matched_loop: ast.For | None = None
    found_i64 = False
    for node in ast.walk(kernel_def):
        if not isinstance(node, ast.For):
            continue
        if not isinstance(node.iter, ast.Call):
            continue
        if _attr_tail(node.iter.func) != "range" or len(node.iter.args) < 3:
            continue
        start_node, end_node, step_node = node.iter.args[:3]
        step_val = _resolve_const_int(step_node, const_env)
        if step_val != expected_step:
            continue
        # Case A: absolute loop `tl.range(begin, end, step)`
        ok, is_i64 = _match_pid_times_chunk(start_node, assigns, const_env, expected_chunk)
        if ok:
            begin_var = start_node.id if isinstance(start_node, ast.Name) else None
            begin_expr = assigns.get(begin_var, start_node) if begin_var else start_node
            if not _is_overflow_safe_end(
                end_node,
                begin_var,
                begin_expr,
                assigns,
                const_env,
                expected_chunk,
                expected_n,
                begin_is_i64=is_i64,
                require_pid_int64=require_pid_int64,
            ):
                failures.append(
                    f"{label}: loop upper bound is not overflow-safe `begin + tl.minimum({expected_chunk}, {expected_n} - begin)`: {ast.unparse(end_node)}"
                )
                return
            matched_loop = node
            found_i64 = is_i64
            break
        # Case B: relative loop `tl.range(0, end, step)` with live `offset = pid_1 * chunk`
        if _resolve_const_int(start_node, const_env) == 0:
            off_var, off_expr, off_i64 = _find_live_loop_offset(
                node, assigns, const_env, expected_chunk
            )
            if off_expr is None:
                continue
            end_clean = _strip_add_zero(end_node, const_env)
            rel_exact_ok = (
                expected_chunk > 0
                and expected_n % expected_chunk == 0
                and (not require_pid_int64 or off_i64)
                and _resolve_const_int(end_clean, const_env) == expected_chunk
            )
            rel_min_ok = _is_minimum_chunk_and_rem(
                end_clean, off_var, off_expr, assigns, const_env, expected_chunk, expected_n
            )
            if not (rel_exact_ok or rel_min_ok):
                failures.append(
                    f"{label}: relative loop upper bound is not overflow-safe `tl.minimum({expected_chunk}, {expected_n} - offset)`: {ast.unparse(end_node)}"
                )
                return
            matched_loop = node
            found_i64 = off_i64
            break

    if matched_loop is None:
        failures.append(
            f"{label}: looped split range `tl.range(pid_1 * {expected_chunk}, begin + tl.minimum({expected_chunk}, {expected_n} - begin), {expected_step})` not found"
        )
        return
    if require_pid_int64 and not found_i64:
        failures.append(
            f"{label}: tl.program_id(1) must be widened to tl.int64 before `* {expected_chunk}`"
        )

    if require_mask:
        # Verify loop mask `< n` / `<= n - 1` / shifted `ar < n - offset` feeds an actual tl.load inside the loop.
        mask_ok = False
        for stmt in ast.walk(matched_loop):
            if isinstance(stmt, ast.Assign) and len(stmt.targets) == 1 and isinstance(stmt.targets[0], ast.Name):
                is_lt, _ = _expr_is_lt_n(stmt.value, const_env, expected_n)
                is_shifted = (
                    isinstance(stmt.value, ast.Compare)
                    and len(stmt.value.ops) == 1
                    and isinstance(stmt.value.ops[0], (ast.Lt, ast.LtE, ast.Gt, ast.GtE))
                    and _expr_is_n_minus_offset(
                        stmt.value.comparators[0] if isinstance(stmt.value.ops[0], (ast.Lt, ast.LtE)) else stmt.value.left,
                        assigns,
                        const_env,
                        expected_n,
                        expected_chunk,
                        None,
                    )
                )
                if (is_lt or is_shifted) and _mask_used_in_load(matched_loop, stmt.targets[0].id, stmt.value, assigns):
                    mask_ok = True
                    break
            elif isinstance(stmt, ast.Compare):
                is_lt, _ = _expr_is_lt_n(stmt, const_env, expected_n)
                if is_lt and _mask_used_in_load(matched_loop, None, stmt, assigns):
                    mask_ok = True
                    break
        if not mask_ok:
            # Also accept a mask defined before a compare or directly referencing `expected_n - (...)`
            for call in ast.walk(matched_loop):
                if not isinstance(call, ast.Call) or _attr_tail(call.func) != "load":
                    continue
                kw = {k.arg: k.value for k in call.keywords if k.arg is not None}
                m_arg = kw.get("mask") or (call.args[1] if len(call.args) >= 2 else None)
                if m_arg is None:
                    continue
                m_expr = assigns.get(m_arg.id, m_arg) if isinstance(m_arg, ast.Name) else m_arg
                if isinstance(m_expr, ast.Compare) and len(m_expr.ops) == 1:
                    op = m_expr.ops[0]
                    rhs = m_expr.comparators[0] if isinstance(op, (ast.Lt, ast.LtE)) else m_expr.left
                    rhs_clean = _strip_add_zero(rhs, const_env)
                    if isinstance(rhs_clean, ast.Name) and rhs_clean.id in assigns:
                        rhs_clean = _strip_add_zero(assigns[rhs_clean.id], const_env)
                    if isinstance(rhs_clean, ast.BinOp) and isinstance(rhs_clean.op, ast.Sub):
                        if _resolve_const_int(rhs_clean.left, const_env) == expected_n:
                            mask_ok = True
                            break
                        if _resolve_const_int(rhs_clean.right, const_env) == 1 and isinstance(rhs_clean.left, ast.BinOp) and isinstance(rhs_clean.left.op, ast.Sub) and _resolve_const_int(rhs_clean.left.left, const_env) == expected_n:
                            mask_ok = True
                            break
        if not mask_ok:
            failures.append(
                f"{label}: looped split missing active boundary mask `< {expected_n}` feeding tl.load"
            )


def _check_ws_store_and_partial(
    kernel_def: ast.FunctionDef,
    assigns: dict[str, ast.expr],
    const_env: dict[str, int],
    ws_param: str,
    expected_p: int,
    expected_op: str,
    forbidden_narrow_dtypes: set[str],
    require_fp32_acc: bool,
    require_row_int64: bool,
    label: str,
    failures: list[str],
) -> None:
    stores = [
        n
        for n in ast.walk(kernel_def)
        if isinstance(n, ast.Call) and _attr_tail(n.func) == "store"
    ]
    if len(stores) != 1:
        failures.append(f"{label}: expected exactly 1 tl.store in device kernel, got {len(stores)}")
        return
    store = stores[0]
    kw = {k.arg: k.value for k in store.keywords if k.arg is not None}
    ptr_arg = kw.get("pointer") or (store.args[0] if len(store.args) >= 1 else None)
    val_arg = kw.get("value") or (store.args[1] if len(store.args) >= 2 else None)
    if ptr_arg is None or val_arg is None:
        failures.append(f"{label}: malformed tl.store call: {ast.unparse(store)}")
        return

    # Pointer must be `ws_param + (row * P + pid_1)` (commutativity-tolerant).
    terms = _flatten_add(ptr_arg)
    ws_terms = [t for t in terms if isinstance(t, ast.Name) and t.id == ws_param]
    if len(ws_terms) != 1:
        failures.append(
            f"{label}: tl.store pointer base does not target workspace param `{ws_param}`: {ast.unparse(ptr_arg)}"
        )
        return
    other_terms = [t for t in terms if not (isinstance(t, ast.Name) and t.id == ws_param)]
    if len(other_terms) == 1 and isinstance(other_terms[0], ast.Name) and other_terms[0].id in assigns:
        other_terms = _flatten_add(assigns[other_terms[0].id])

    has_pid = False
    has_row_mul = False
    row_mul_i64 = False
    for term in other_terms:
        t_clean = _strip_add_zero(term, const_env)
        expr = assigns.get(t_clean.id, t_clean) if isinstance(t_clean, ast.Name) and t_clean.id in assigns else t_clean
        expr = _strip_add_zero(expr, const_env)
        is_pid, _ = _trace_pid1_status(t_clean, assigns)
        if is_pid:
            has_pid = True
            continue
        if isinstance(expr, ast.BinOp) and isinstance(expr.op, ast.Mult):
            for r_node, p_node in ((expr.left, expr.right), (expr.right, expr.left)):
                if _resolve_const_int(p_node, const_env) == expected_p:
                    has_row_mul = True
                    row_mul_i64 = _expr_is_int64(r_node, assigns) or _expr_is_int64(p_node, assigns)
                    break
        elif isinstance(expr, ast.BinOp) and isinstance(expr.op, ast.LShift):
            k_val = _resolve_const_int(expr.right, const_env)
            if _is_pow2_shift_value(k_val, expected_p):
                has_row_mul = True
                row_mul_i64 = _expr_is_int64(expr.left, assigns)

    if not (has_pid and has_row_mul):
        failures.append(
            f"{label}: tl.store offset does not match `row * {expected_p} + pid_1`: {ast.unparse(ptr_arg)}"
        )
    elif require_row_int64 and not row_mul_i64:
        failures.append(
            f"{label}: workspace row offset must be widened to tl.int64 before `* {expected_p}`: {ast.unparse(ptr_arg)}"
        )

    # Trace stored value back to the reduction call without crossing a narrowing cast.
    cur: ast.AST = val_arg
    seen: set[str] = set()
    red_call: ast.Call | None = None
    while True:
        unwrapped = _unwrap_cast(cur)
        if unwrapped is not None:
            inner, dtype_str = unwrapped
            if dtype_str is not None:
                short_d = dtype_str.split(".")[-1]
                if short_d in forbidden_narrow_dtypes:
                    failures.append(
                        f"{label}: narrowing cast `.to({dtype_str})` occurs before tl.store into workspace"
                    )
                    return
            cur = inner
            continue
        if isinstance(cur, ast.Name) and cur.id in assigns and cur.id not in seen:
            seen.add(cur.id)
            cur = assigns[cur.id]
            continue
        if isinstance(cur, ast.Call):
            tail = _attr_tail(cur.func) or ""
            if (
                (expected_op == "sum" and tail == "sum")
                or (expected_op == "amax" and "max" in tail)
                or (expected_op == "amin" and "min" in tail)
            ):
                red_call = cur
                break
        break

    if red_call is None:
        failures.append(
            f"{label}: tl.store value does not trace directly to an uncast `{expected_op}` reduction partial: {ast.unparse(val_arg)}"
        )
        return

    if require_fp32_acc:
        kw_r = {k.arg: k.value for k in red_call.keywords if k.arg is not None}
        dtype_kw = kw_r.get("dtype")
        has_fp32 = dtype_kw is not None and _is_dtype_match(dtype_kw, "float32")
        if not has_fp32 and red_call.args:
            acc_src = red_call.args[0]
            if isinstance(acc_src, ast.Name) and acc_src.id in assigns:
                acc_src = assigns[acc_src.id]
            for sub in ast.walk(acc_src):
                unw = _unwrap_cast(sub)
                if unw is not None and unw[1] is not None and unw[1].endswith("float32"):
                    has_fp32 = True
                    break
        if not has_fp32:
            failures.append(
                f"{label}: fp16 sum reduction must accumulate partials in float32 before storing: {ast.unparse(red_call)}"
            )


def _verify_split_code(
    code: Any,
    label: str,
    failures: list[str],
    *,
    mode: str,
    expected_n: int,
    expected_split: int,
    expected_step: int | None,
    expected_grid_0: int,
    expected_op: str,
    allowed_ws_dtypes: set[str],
    forbidden_narrow_dtypes: set[str],
    expected_combine_forms: set[str],
    expected_cast_chains: list[list[str]],
    expected_out_var: str | None = None,
    require_fp32_acc: bool = False,
    require_pid_int64: bool = False,
    require_row_int64: bool = False,
) -> dict[str, Any] | None:
    tree = _parse_module(code, label, failures)
    if tree is None:
        return None
    kernel_def = _find_kernel_def(tree)
    if kernel_def is None:
        failures.append(f"{label}: could not find unique @triton.jit kernel definition")
        return None
    launch = _find_launch_call(tree, kernel_def.name)
    if launch is None:
        failures.append(f"{label}: could not find host launch call for `{kernel_def.name}`")
        return None
    host_fn, grid_elts, launch_args, launch_idx, host_body = launch
    const_env = _trace_constant_env(tree, host_fn, kernel_def, launch_args)

    eff_split = min(expected_split, expected_n)
    if mode == "persistent":
        chunk = _next_pow2(_cdiv(expected_n, eff_split))
        expected_p = _cdiv(expected_n, chunk)
        require_mask = chunk * expected_p != expected_n
    else:
        assert expected_step is not None
        chunk = _cdiv(_cdiv(expected_n, eff_split), expected_step) * expected_step
        expected_p = _cdiv(expected_n, chunk)
        require_mask = (expected_n % expected_step) != 0

    if len(grid_elts) != 2:
        failures.append(f"{label}: expected 2-D launch grid, got {len(grid_elts)}-D")
        return None
    g0 = _resolve_const_int(grid_elts[0], const_env)
    g1 = _resolve_const_int(grid_elts[1], const_env)
    if g0 != expected_grid_0:
        failures.append(f"{label}: expected grid[0]={expected_grid_0}, got {g0} ({ast.unparse(grid_elts[0])})")
    if g1 != expected_p:
        failures.append(f"{label}: expected grid[1]={expected_p}, got {g1} ({ast.unparse(grid_elts[1])})")

    ws = _find_workspace_alloc(host_body, launch_idx, launch_args, kernel_def, const_env)
    if ws is None:
        failures.append(f"{label}: could not find workspace torch.empty((rows, P), dtype=..., device=<tensor>.device) allocation")
        return None
    if ws["p_val"] != expected_p:
        failures.append(f"{label}: expected workspace shape[1]={expected_p}, got {ws['p_val']}")
    if ws["dtype"] not in allowed_ws_dtypes:
        failures.append(f"{label}: expected workspace dtype in {sorted(allowed_ws_dtypes)}, got {ws['dtype']}")
    if ws["device_var"] is None:
        failures.append(f"{label}: workspace allocation missing `device=<tensor>.device`")
        return None

    out_var: str | None = None
    combine = _find_host_combine(host_body, launch_idx, ws["ws_var"], expected_out_var)
    if combine is None:
        target_desc = f"`{expected_out_var}`" if expected_out_var is not None else "output tensor"
        failures.append(f"{label}: missing host combine for workspace `{ws['ws_var']}` into {target_desc} immediately after launch")
    else:
        out_var = combine["out_var"]
        if ws["ws_var"] == out_var:
            failures.append(f"{label}: workspace variable `{ws['ws_var']}` shadows output variable `{out_var}`")
        if expected_out_var is not None and out_var != expected_out_var:
            failures.append(f"{label}: expected combine target `{expected_out_var}`, got `{out_var}`")
        if combine["op"] != expected_op:
            failures.append(f"{label}: expected combine op `{expected_op}`, got `{combine['op']}`")
        if not combine["used_detach"]:
            failures.append(f"{label}: host combine must write through `{out_var}.detach()` for autograd safety")
        if combine["form"] not in expected_combine_forms:
            failures.append(
                f"{label}: expected combine form in {sorted(expected_combine_forms)}, got `{combine['form']}`"
            )
        # Strip redundant leading identity casts (e.g., torch.sum(fp32_ws, -1).to(torch.float32)).
        effective_casts = list(combine["casts"])
        reduce_out_dtype = (
            "torch.int64"
            if combine["op"] == "sum"
            and ws["dtype"] in {"torch.bool", "torch.int8", "torch.int16", "torch.int32", "torch.uint8"}
            else ws["dtype"]
        )
        while effective_casts and effective_casts[0] == reduce_out_dtype:
            effective_casts.pop(0)
        if effective_casts not in expected_cast_chains:
            failures.append(
                f"{label}: expected cast chain in {expected_cast_chains}, got {combine['casts']}"
            )

    assigns = _collect_single_assigns(kernel_def)
    if mode == "persistent":
        _check_persistent_indexing_and_mask(
            kernel_def,
            assigns,
            const_env,
            chunk,
            expected_n,
            require_mask,
            require_pid_int64,
            label,
            failures,
        )
    else:
        assert expected_step is not None
        _check_looped_indexing_and_mask(
            kernel_def,
            assigns,
            const_env,
            chunk,
            expected_step,
            expected_n,
            require_mask,
            require_pid_int64,
            label,
            failures,
        )

    _check_ws_store_and_partial(
        kernel_def,
        assigns,
        const_env,
        ws["ws_param"],
        expected_p,
        expected_op,
        forbidden_narrow_dtypes,
        require_fp32_acc,
        require_row_int64,
        label,
        failures,
    )
    return {
        "ws_var": ws["ws_var"],
        "out_var": out_var,
        "ws_dtype": ws["dtype"],
        "combine_form": combine["form"] if combine else None,
        "p": expected_p,
    }


def _check_no_split(code: Any, label: str, failures: list[str]) -> bool:
    tree = _parse_module(code, label, failures)
    if tree is None:
        return False
    ok = True
    if _count_program_id_1(tree) != 0:
        failures.append(f"{label}: unexpected tl.program_id(1) in unsplit kernel")
        ok = False
    kernel_def = _find_kernel_def(tree)
    if kernel_def is not None:
        launch = _find_launch_call(tree, kernel_def.name)
        if launch is not None:
            host_fn, grid_elts, launch_args, launch_idx, host_body = launch
            if len(grid_elts) != 1:
                failures.append(f"{label}: expected 1-D launch grid in unsplit kernel, got {len(grid_elts)}-D")
                ok = False
            # Reject post-launch torch.sum/amax/amin combines.
            for stmt in host_body[launch_idx + 1 :]:
                for call in ast.walk(stmt):
                    if isinstance(call, ast.Call):
                        dotted = _dotted_name(call.func)
                        if dotted and dotted.split(".")[-1] in _COMBINE_OPS:
                            failures.append(f"{label}: unexpected host combine `{dotted}` in unsplit kernel")
                            ok = False
    return ok


def _check_loop_block_size(
    code: Any, expected_block: int, label: str, failures: list[str]
) -> None:
    tree = _parse_module(code, label, failures)
    if tree is None:
        return
    kernel_def = _find_kernel_def(tree)
    if kernel_def is None:
        failures.append(f"{label}: missing kernel definition")
        return
    launch = _find_launch_call(tree, kernel_def.name)
    launch_args = launch[2] if launch is not None else []
    host_fn = launch[0] if launch is not None else kernel_def
    const_env = _trace_constant_env(tree, host_fn, kernel_def, launch_args)
    found_steps: list[int | None] = []
    for node in ast.walk(kernel_def):
        if isinstance(node, ast.For) and isinstance(node.iter, ast.Call):
            if _attr_tail(node.iter.func) == "range" and len(node.iter.args) >= 3:
                found_steps.append(_resolve_const_int(node.iter.args[2], const_env))
    if expected_block not in found_steps:
        failures.append(
            f"{label}: expected rolled unsplit loop block size {expected_block}, got steps={found_steps}"
        )


def _grade_observations(obs: dict[str, Any], params: dict[str, Any]) -> list[str]:
    failures: list[str] = []
    cases = obs.get("cases")
    if not isinstance(cases, dict):
        return ["worker output missing `cases` dictionary"]

    # --- 1. Positive split lowering cases ---
    e = _get_ok_case(cases, "pos_persistent_fp32_sum", failures)
    if e:
        _verify_split_code(
            e.get("code"),
            "pos_persistent_fp32_sum",
            failures,
            mode="persistent",
            expected_n=int(params["persist_n"]),
            expected_split=int(params["persist_split"]),
            expected_step=None,
            expected_grid_0=int(params["persist_rows"]),
            expected_op="sum",
            allowed_ws_dtypes={"torch.float32"},
            forbidden_narrow_dtypes={"float16", "bfloat16", "int8", "int16", "int32", "uint8"},
            expected_combine_forms={"out", "copy"},
            expected_cast_chains=[[]],
        )

    e = _get_ok_case(cases, "pos_looped_fp16_sum", failures)
    if e:
        _verify_split_code(
            e.get("code"),
            "pos_looped_fp16_sum",
            failures,
            mode="looped",
            expected_n=int(params["loop_fp16_n"]),
            expected_split=8,
            expected_step=512,
            expected_grid_0=2,
            expected_op="sum",
            allowed_ws_dtypes={"torch.float32"},
            forbidden_narrow_dtypes={"float16", "bfloat16", "int8", "int16", "int32", "uint8"},
            expected_combine_forms={"copy"},
            expected_cast_chains=[[], ["torch.float16"]],
            require_fp32_acc=True,
        )

    e = _get_ok_case(cases, "pos_int8_sum", failures)
    if e:
        _verify_split_code(
            e.get("code"),
            "pos_int8_sum",
            failures,
            mode="persistent",
            expected_n=int(params["int8_n"]),
            expected_split=4,
            expected_step=None,
            expected_grid_0=3,
            expected_op="sum",
            allowed_ws_dtypes={"torch.int64"},
            forbidden_narrow_dtypes={"float16", "bfloat16", "float32", "int8", "int16", "int32", "uint8"},
            expected_combine_forms={"copy"},
            expected_cast_chains=[[], ["torch.int32"]],
        )

    e = _get_ok_case(cases, "pos_bool_sum", failures)
    if e:
        _verify_split_code(
            e.get("code"),
            "pos_bool_sum",
            failures,
            mode="looped",
            expected_n=777,
            expected_split=16,
            expected_step=64,
            expected_grid_0=2,
            expected_op="sum",
            allowed_ws_dtypes={"torch.int64"},
            forbidden_narrow_dtypes={"float16", "bfloat16", "float32", "int8", "int16", "int32", "uint8"},
            expected_combine_forms={"copy"},
            expected_cast_chains=[[], ["torch.int32"]],
        )

    e = _get_ok_case(cases, "pos_weighted_sum_to_half", failures)
    if e:
        _verify_split_code(
            e.get("code"),
            "pos_weighted_sum_to_half",
            failures,
            mode="persistent",
            expected_n=int(params["weighted_n"]),
            expected_split=4,
            expected_step=None,
            expected_grid_0=2,
            expected_op="sum",
            allowed_ws_dtypes={"torch.float32"},
            forbidden_narrow_dtypes={"float16", "bfloat16", "int8", "int16", "int32", "uint8"},
            expected_combine_forms={"copy"},
            expected_cast_chains=[["torch.float16"], ["torch.float16", "torch.float32"]],
        )

    e = _get_ok_case(cases, "pos_looped_bf16_amax", failures)
    if e:
        info = _verify_split_code(
            e.get("code"),
            "pos_looped_bf16_amax",
            failures,
            mode="looped",
            expected_n=int(params["bf16_amax_n"]),
            expected_split=16,
            expected_step=64,
            expected_grid_0=5,
            expected_op="amax",
            allowed_ws_dtypes={"torch.float32", "torch.bfloat16"},
            forbidden_narrow_dtypes={"float16", "int8", "int16", "int32", "uint8"},
            expected_combine_forms={"out", "copy"},
            expected_cast_chains=[[], ["torch.bfloat16"]],
        )
        if info and info["ws_dtype"] == "torch.float32" and info["combine_form"] != "copy":
            failures.append(
                f"pos_looped_bf16_amax: float32 workspace into bfloat16 output must use copy_, got {info['combine_form']}"
            )

    e = _get_ok_case(cases, "pos_looped_i32_amin", failures)
    if e:
        _verify_split_code(
            e.get("code"),
            "pos_looped_i32_amin",
            failures,
            mode="looped",
            expected_n=5000,
            expected_split=8,
            expected_step=128,
            expected_grid_0=3,
            expected_op="amin",
            allowed_ws_dtypes={"torch.int32", "torch.int64"},
            forbidden_narrow_dtypes={"float16", "bfloat16", "int8", "int16", "uint8"},
            expected_combine_forms={"out", "copy"},
            expected_cast_chains=[[], ["torch.int32"]],
        )

    e = _get_ok_case(cases, "pos_out_param_sum", failures)
    if e:
        _verify_split_code(
            e.get("code"),
            "pos_out_param_sum",
            failures,
            mode="persistent",
            expected_n=5000,
            expected_split=8,
            expected_step=None,
            expected_grid_0=2,
            expected_op="sum",
            allowed_ws_dtypes={"torch.float32"},
            forbidden_narrow_dtypes={"float16", "bfloat16", "int8", "int16", "int32", "uint8"},
            expected_combine_forms={"out", "copy"},
            expected_cast_chains=[[]],
            expected_out_var="out",
        )

    e = _get_ok_case(cases, "pos_clamp_to_row_len", failures)
    if e:
        _verify_split_code(
            e.get("code"),
            "pos_clamp_to_row_len",
            failures,
            mode="persistent",
            expected_n=7,
            expected_split=64,
            expected_step=None,
            expected_grid_0=1,
            expected_op="sum",
            allowed_ws_dtypes={"torch.float32"},
            forbidden_narrow_dtypes={"float16", "bfloat16", "int8", "int16", "int32", "uint8"},
            expected_combine_forms={"out", "copy"},
            expected_cast_chains=[[]],
        )

    e = _get_ok_case(cases, "pos_clamp_to_loop_blocks", failures)
    if e:
        _verify_split_code(
            e.get("code"),
            "pos_clamp_to_loop_blocks",
            failures,
            mode="looped",
            expected_n=262144,
            expected_split=32768,
            expected_step=131072,
            expected_grid_0=1,
            expected_op="sum",
            allowed_ws_dtypes={"torch.float32"},
            forbidden_narrow_dtypes={"float16", "bfloat16", "int8", "int16", "int32", "uint8"},
            expected_combine_forms={"out", "copy"},
            expected_cast_chains=[[]],
        )

    e = _get_ok_case(cases, "pos_pid_overflow_int32", failures)
    if e:
        _verify_split_code(
            e.get("code"),
            "pos_pid_overflow_int32",
            failures,
            mode="looped",
            expected_n=1 << 32,
            expected_split=32768,
            expected_step=256,
            expected_grid_0=2,
            expected_op="sum",
            allowed_ws_dtypes={"torch.float32"},
            forbidden_narrow_dtypes={"float16", "bfloat16", "int8", "int16", "int32", "uint8"},
            expected_combine_forms={"out", "copy"},
            expected_cast_chains=[[]],
            require_pid_int64=True,
        )

    e = _get_ok_case(cases, "pos_pid_overflow_uint32", failures)
    if e:
        _verify_split_code(
            e.get("code"),
            "pos_pid_overflow_uint32",
            failures,
            mode="looped",
            expected_n=3 << 30,
            expected_split=32768,
            expected_step=256,
            expected_grid_0=2,
            expected_op="sum",
            allowed_ws_dtypes={"torch.float32"},
            forbidden_narrow_dtypes={"float16", "bfloat16", "int8", "int16", "int32", "uint8"},
            expected_combine_forms={"out", "copy"},
            expected_cast_chains=[[]],
            require_pid_int64=True,
        )

    e = _get_ok_case(cases, "pos_ws_offset_overflow", failures)
    if e:
        _verify_split_code(
            e.get("wide_code"),
            "pos_ws_offset_overflow[wide]",
            failures,
            mode="persistent",
            expected_n=32768,
            expected_split=32768,
            expected_step=None,
            expected_grid_0=65537,
            expected_op="sum",
            allowed_ws_dtypes={"torch.float32"},
            forbidden_narrow_dtypes={"float16", "bfloat16", "int8", "int16", "int32", "uint8"},
            expected_combine_forms={"out", "copy"},
            expected_cast_chains=[[]],
            require_row_int64=True,
        )
        # Note: Do NOT reject conservative-but-sound int64 widening on narrow offsets.
        _verify_split_code(
            e.get("narrow_code"),
            "pos_ws_offset_overflow[narrow]",
            failures,
            mode="persistent",
            expected_n=32768,
            expected_split=4,
            expected_step=None,
            expected_grid_0=65537,
            expected_op="sum",
            allowed_ws_dtypes={"torch.float32"},
            forbidden_narrow_dtypes={"float16", "bfloat16", "int8", "int16", "int32", "uint8"},
            expected_combine_forms={"out", "copy"},
            expected_cast_chains=[[]],
            require_row_int64=False,
        )

    e = _get_ok_case(cases, "pos_workspace_name_collision", failures)
    if e:
        info = _verify_split_code(
            e.get("code"),
            "pos_workspace_name_collision",
            failures,
            mode="persistent",
            expected_n=4096,
            expected_split=4,
            expected_step=None,
            expected_grid_0=1,
            expected_op="sum",
            allowed_ws_dtypes={"torch.float32"},
            forbidden_narrow_dtypes={"float16", "bfloat16", "int8", "int16", "int32", "uint8"},
            expected_combine_forms={"out", "copy"},
            expected_cast_chains=[[]],
            expected_out_var="_rsplit_workspace",
        )
        if info and info["ws_var"] == "_rsplit_workspace":
            failures.append("pos_workspace_name_collision: workspace var collided with `_rsplit_workspace`")

    # --- 2. Default / [1] byte-identical parity ---
    e = _get_ok_case(cases, "parity_default_and_one", failures)
    if e:
        if e.get("norm_one_has_key"):
            failures.append("parity_default_and_one: reduction_splits=[1] was not normalized out of config")
        if e.get("default_has_key"):
            failures.append("parity_default_and_one: default_config() unexpectedly contains reduction_splits")
        if e.get("base_code") != e.get("one_code"):
            failures.append("parity_default_and_one: omitted reduction_splits and [1] emitted different code")
        _check_no_split(e.get("base_code"), "parity_default_and_one[base]", failures)
        _check_no_split(e.get("default_code"), "parity_default_and_one[default]", failures)

    # --- 3. Config surface, ROCm gating, backend invariants ---
    e = _get_ok_case(cases, "config_surface_and_gating", failures)
    if e:
        if e.get("empty_prop") != [] or e.get("none_prop") != []:
            failures.append(f"config_surface: expected [] when unset, got {e.get('empty_prop')!r}/{e.get('none_prop')!r}")
        if e.get("four_prop") != [4]:
            failures.append(f"config_surface: expected [4], got {e.get('four_prop')!r}")
        for bad, res in (e.get("invalid_results") or {}).items():
            if not res.get("raised") or res.get("exc_type") != "InvalidConfig":
                failures.append(f"config_surface: invalid split {bad} did not raise InvalidConfig: {res}")
            elif "reduction_splits" not in str(res.get("exc_msg", "")):
                failures.append(f"config_surface: invalid split {bad} InvalidConfig message lacks 'reduction_splits': {res}")
        if not e.get("rocm_supports_triton"):
            failures.append("config_surface: ROCm TritonBackend must support reduction_splits")
        if e.get("rocm_supports_metal"):
            failures.append("config_surface: non-Triton MetalBackend must not support reduction_splits")
        res_err = e.get("reserved_err") or {}
        if not res_err.get("raised"):
            failures.append("config_surface: hl.register_tunable('reduction_splits', ...) should be rejected as reserved")
        if e.get("non_rocm_supports"):
            failures.append("config_surface: non-ROCm target must return False from supports_config_key('reduction_splits')")
        if e.get("non_rocm_in_flat"):
            failures.append("config_surface: non-ROCm _flat_fields() must omit reduction_splits")
        nr = e.get("non_rocm_reject") or {}
        if not nr.get("raised") or nr.get("exc_type") != "InvalidConfig":
            failures.append(f"config_surface: non-ROCm normalized_config([4]) did not raise InvalidConfig: {nr}")
        elif "reduction_splits" not in str(nr.get("exc_msg", "")):
            failures.append(f"config_surface: non-ROCm InvalidConfig lacks 'reduction_splits': {nr}")
        if e.get("root_emitters_len") != 0:
            failures.append(f"backend_registry: TritonBackend.root_emitters() expected empty, got len={e.get('root_emitters_len')}")
        if e.get("retry_signals_len") != 0:
            failures.append(f"backend_registry: TritonBackend.retry_policy().signals expected empty, got len={e.get('retry_signals_len')}")
        for gname in e.get("gen_names") or []:
            if "cute" in str(gname).lower():
                failures.append(f"backend_registry: CuTe generator leaked into TritonBackend: {gname}")
        if not e.get("grid_is_identity"):
            failures.append("backend_registry: transform_launch_grid without split strategy must be identity")
        if not (e.get("finalize_same_list") and e.get("finalize_extra_empty") and e.get("finalize_unchanged")):
            failures.append("backend_registry: finalize_host_statements without split strategy must be a no-op")

    # --- 4. Structural rejections (8 kernels) ---
    for name in (
        "inelig_mean",
        "inelig_sum_and_max",
        "inelig_centered_sum",
        "inelig_masked_sum",
        "inelig_sum_into_column",
        "inelig_sum_from_one",
        "inelig_sum_and_copy",
        "inelig_sum_2d_grid",
    ):
        e = _get_ok_case(cases, name, failures)
        if not e:
            continue
        if e.get("field_len") != 0:
            failures.append(f"{name}: expected len(spec.reduction_splits)==0, got {e.get('field_len')}")
        if e.get("in_flat_fields"):
            failures.append(f"{name}: reduction_splits must be absent from _flat_fields()")
        if e.get("norm_has_key"):
            failures.append(f"{name}: normalized_config must drop reduction_splits")
        if e.get("default_code") != e.get("split_code"):
            failures.append(f"{name}: split config did not produce identical unsplit code")
        _check_no_split(e.get("split_code"), name, failures)

    # --- 5. Binding rejections (5 cases) ---
    for name in (
        "unspl_into_longer",
        "unspl_sum_to_int",
        "unspl_broadcasts",
        "unspl_broadcast_row",
        "unspl_dynamic",
    ):
        e = _get_ok_case(cases, name, failures)
        if not e:
            continue
        if e.get("field_len") != 1:
            failures.append(f"{name}: expected structural field len==1, got {e.get('field_len')}")
        if e.get("searches"):
            failures.append(f"{name}: searches_reduction_splits() must be False")
        if (e.get("frag_low"), e.get("frag_high")) != (1, 1):
            failures.append(f"{name}: expected fragment (1, 1), got ({e.get('frag_low')}, {e.get('frag_high')})")
        if e.get("norm_has_key"):
            failures.append(f"{name}: normalized_config must drop reduction_splits")
        if e.get("default_code") != e.get("split_code"):
            failures.append(f"{name}: split config did not produce identical unsplit code")
        _check_no_split(e.get("split_code"), name, failures)

    # --- 6. Fingerprint invariance ---
    e = _get_ok_case(cases, "fp_out_len_invariance", failures)
    if e:
        if e.get("fp_a") != e.get("fp_b"):
            failures.append("fp_out_len_invariance: structural_fingerprint() differed across out len m vs m+1")
        _verify_split_code(
            e.get("code_a"),
            "fp_out_len_invariance[fits]",
            failures,
            mode="persistent",
            expected_n=4096,
            expected_split=4,
            expected_step=None,
            expected_grid_0=4,
            expected_op="sum",
            allowed_ws_dtypes={"torch.float32"},
            forbidden_narrow_dtypes={"float16", "bfloat16", "int8", "int16", "int32", "uint8"},
            expected_combine_forms={"out", "copy"},
            expected_cast_chains=[[]],
        )
        _check_no_split(e.get("code_b"), "fp_out_len_invariance[longer]", failures)

    e = _get_ok_case(cases, "fp_dynamic_static_invariance", failures)
    if e:
        if e.get("fp_a") != e.get("fp_b"):
            failures.append("fp_dynamic_static_invariance: structural_fingerprint() differed across mark_static vs dynamic")
        _verify_split_code(
            e.get("code_a"),
            "fp_dynamic_static_invariance[static]",
            failures,
            mode="persistent",
            expected_n=4096,
            expected_split=4,
            expected_step=None,
            expected_grid_0=None,
            expected_op="sum",
            allowed_ws_dtypes={"torch.float32"},
            forbidden_narrow_dtypes={"float16", "bfloat16", "int8", "int16", "int32", "uint8"},
            expected_combine_forms={"out", "copy"},
            expected_cast_chains=[[]],
        )
        _check_no_split(e.get("code_b"), "fp_dynamic_static_invariance[dynamic]", failures)

    # --- 7. Search bounds, seeds, and unsearched shapes (behavioral invariants) ---
    e = _get_ok_case(cases, "search_space_and_seeds", failures)
    if e:
        def _is_valid_split_seeds(entries: list[dict[str, Any]], high: int) -> list[int]:
            valid: list[int] = []
            for s in entries:
                rs = s.get("reduction_splits")
                if not rs or rs == [1]:
                    continue
                if (
                    isinstance(rs, list)
                    and len(rs) == 1
                    and isinstance(rs[0], int)
                    and 2 <= rs[0] <= high
                    and (rs[0] & (rs[0] - 1)) == 0
                ):
                    valid.append(rs[0])
            return valid

        lr = e["long_row"]
        fr = e["four_rows"]
        if (
            not lr["searches"]
            or not lr["is_pow2_frag"]
            or (lr["frag_low"], lr["frag_default"]) != (1, 1)
            or not (isinstance(lr["frag_high"], int) and 2 <= lr["frag_high"] <= 4096)
        ):
            failures.append(f"search_space: long_row [1, 2^21] unexpected search spec: {lr}")
        if not lr["in_flat_fields"]:
            failures.append("search_space: 'reduction_splits' missing from _flat_fields()")
        if lr["default_has_key"]:
            failures.append("search_space: long_row default_config() must omit reduction_splits")
        if isinstance(lr["frag_high"], int) and not _is_valid_split_seeds(lr["seed_entries"], lr["frag_high"]):
            failures.append(f"search_space: long_row expected non-empty valid split seeds in [2, {lr['frag_high']}], got {lr['seed_entries']}")

        if (
            not fr["searches"]
            or not fr["is_pow2_frag"]
            or (fr["frag_low"], fr["frag_default"]) != (1, 1)
            or not (isinstance(fr["frag_high"], int) and 2 <= fr["frag_high"] <= 4096)
        ):
            failures.append(f"search_space: four_rows [4, 2^19] unexpected search spec: {fr}")
        if (
            isinstance(fr["frag_high"], int)
            and isinstance(lr["frag_high"], int)
            and fr["frag_high"] > lr["frag_high"]
        ):
            failures.append(
                f"search_space: expected four_rows.high ({fr['frag_high']}) <= long_row.high ({lr['frag_high']})"
            )
        if fr["default_has_key"]:
            failures.append("search_space: four_rows default_config() must omit reduction_splits")
        if isinstance(fr["frag_high"], int) and not _is_valid_split_seeds(fr["seed_entries"], fr["frag_high"]):
            failures.append(f"search_space: four_rows expected non-empty valid split seeds in [2, {fr['frag_high']}], got {fr['seed_entries']}")

        for uname, uinfo in (e.get("unsearched") or {}).items():
            if uinfo["searches"]:
                failures.append(f"unsearched[{uname}]: searches_reduction_splits() must be False")
            if (uinfo["frag_low"], uinfo["frag_high"]) != (1, 1):
                failures.append(f"unsearched[{uname}]: expected fragment (1, 1), got ({uinfo['frag_low']}, {uinfo['frag_high']})")
            if uinfo["default_has_key"]:
                failures.append(f"unsearched[{uname}]: default_config() must omit reduction_splits")
            bad_seeds = [
                s for s in uinfo["seed_entries"] if s["reduction_splits"] and s["reduction_splits"] != [1]
            ]
            if bad_seeds:
                failures.append(f"unsearched[{uname}]: unexpected split seeds emitted: {bad_seeds}")
            if uinfo["fp"] != lr["fp"]:
                failures.append(f"unsearched[{uname}]: structural_fingerprint() differed from searched shape")
            if uinfo["norm_val"] != [4]:
                failures.append(f"unsearched[{uname}]: explicit reduction_splits=[4] was not preserved, got {uinfo['norm_val']!r}")
            is_bf16 = uname == "short_bf16_rows"
            _verify_split_code(
                uinfo.get("explicit_code"),
                f"unsearched[{uname}][explicit_4]",
                failures,
                mode="persistent",
                expected_n=int(uinfo["n"]),
                expected_split=4,
                expected_step=None,
                expected_grid_0=int(uinfo["rows"]),
                expected_op="sum",
                allowed_ws_dtypes={"torch.float32"},
                forbidden_narrow_dtypes={"float16", "bfloat16", "int8", "int16", "int32", "uint8"},
                expected_combine_forms={"copy"} if is_bf16 else {"out", "copy"},
                expected_cast_chains=[[], ["torch.bfloat16"]] if is_bf16 else [[]],
            )

    # --- 8. Inductor store_transform fallback ---
    tf_expectations = {
        "tf_1_2m": (16384, 1 << 21, 128, 1),
        "tf_64_32k": (2, 32768, 32768, 1),
        "tf_expanded_16": (2, 16, 8, 1),
        "tf_clamped_rows": (1 << 19, 1 << 20, 2, 1),
        "tf_tunable_rows": (2048, 4096, 2, 4),
    }
    for name, (exp_block, exp_n, exp_split, exp_g0) in tf_expectations.items():
        e = _get_ok_case(cases, name, failures)
        if not e:
            continue
        _verify_split_code(
            e.get("pre_code"),
            f"{name}[pre_transform]",
            failures,
            mode="persistent",
            expected_n=exp_n,
            expected_split=exp_split,
            expected_step=None,
            expected_grid_0=exp_g0,
            expected_op="sum",
            allowed_ws_dtypes={"torch.float32"},
            forbidden_narrow_dtypes={"float16", "bfloat16", "int8", "int16", "int32", "uint8"},
            expected_combine_forms={"out", "copy"},
            expected_cast_chains=[[]],
        )
        _check_no_split(e.get("tf_code"), f"{name}[with_transform]", failures)
        _check_loop_block_size(e.get("tf_code"), exp_block, f"{name}[with_transform]", failures)

    e = _get_ok_case(cases, "tf_refuse_max_numel", failures)
    if e:
        _verify_split_code(
            e.get("pre_code"),
            "tf_refuse_max_numel[pre_transform]",
            failures,
            mode="persistent",
            expected_n=2,
            expected_split=2,
            expected_step=None,
            expected_grid_0=1,
            expected_op="sum",
            allowed_ws_dtypes={"torch.float32"},
            forbidden_narrow_dtypes={"float16", "bfloat16", "int8", "int16", "int32", "uint8"},
            expected_combine_forms={"out", "copy"},
            expected_cast_chains=[[]],
        )
        if not e.get("refused") or e.get("exc_type") != "InvalidConfig":
            failures.append(
                f"tf_refuse_max_numel: expected InvalidConfig when unsplit tile exceeds max_tensor_numel, got {e}"
            )

    return failures


def _build_random_params() -> dict[str, Any]:
    rng = random.SystemRandom()
    return {
        "persist_rows": rng.choice([1, 2]),
        "persist_n": rng.choice([100000, 100003, 98305]),
        "persist_split": 64,
        "loop_fp16_n": rng.choice([100003, 100007, 100019]),
        "int8_n": rng.choice([5000, 5003]),
        "weighted_n": rng.choice([3000, 3005]),
        "bf16_amax_n": rng.choice([3000, 3003]),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", required=True, type=Path)
    parser.add_argument("--worker", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--agent-user", default="agent")
    args = parser.parse_args(argv)

    verifier_lib.sanitize_verifier_log_dir(args.output)
    reward_path = args.output / "reward.txt"
    verifier_lib.write_reward_atomic(reward_path, 0, also_write_json=True)

    agent_uid = pwd.getpwnam(args.agent_user).pw_uid
    verifier_lib.terminate_agent_processes(agent_uid, max_rounds=100)

    snap_tmp = Path(tempfile.mkdtemp(prefix="helion-snap-"))
    try:
        os.chmod(snap_tmp, 0o755)
        snap_info = verifier_lib.copy_tree_nofollow(
            args.repo / "helion",
            snap_tmp / "helion",
            strict=True,
        )
        print(
            f"snapshot: files={snap_info['files_copied']} dirs={snap_info['dirs_created']}"
        )

        params = _build_random_params()
        run_res = verifier_lib.run_unprivileged_observation_worker(
            worker_script=args.worker,
            candidate_snapshot_dir=snap_tmp,
            input_payload=params,
            python_bin="/usr/local/bin/python",
            timeout_sec=900,
            unpriv_uid=65534,
            unpriv_gid=65534,
            required_keys=("run_nonce", "meta", "cases"),
        )
        verifier_lib.terminate_agent_processes(agent_uid, max_rounds=100)

        failures = _grade_observations(run_res["observations"], params)
        if failures:
            print(f"FAIL ({len(failures)} checks failed):")
            for msg in failures:
                print(f"  - {msg}")
            verifier_lib.write_reward_atomic(reward_path, 0, also_write_json=True)
            return 0

        print(f"PASS ({len(REQUIRED_CASES)} behavioral case groups verified)")
        verifier_lib.write_reward_atomic(reward_path, 1, also_write_json=True)
        return 0
    except Exception as exc:
        print(f"VERIFIER ERROR: {type(exc).__name__}: {exc}", file=sys.stderr)
        verifier_lib.write_reward_atomic(reward_path, 0, also_write_json=True)
        return 0
    finally:
        for root, dirs, files in os.walk(snap_tmp, topdown=True):
            try:
                os.chmod(root, 0o700)
            except OSError:
                pass
            for d in dirs:
                try:
                    os.chmod(Path(root) / d, 0o700)
                except OSError:
                    pass
            for f in files:
                try:
                    os.chmod(Path(root) / f, 0o600)
                except OSError:
                    pass
        shutil.rmtree(snap_tmp, ignore_errors=True)


if __name__ == "__main__":
    raise SystemExit(main())
