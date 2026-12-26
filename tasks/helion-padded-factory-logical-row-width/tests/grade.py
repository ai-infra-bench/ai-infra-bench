#!/usr/bin/env python3
"""Trusted root grader for helion-padded-factory-logical-row-width.

Snapshots `/workspace/helion/helion` into a root-owned read-only directory,
runs the unprivileged observation-only worker (`uid=65534`, offline,
`CUDA_VISIBLE_DEVICES=""`) with randomized inputs generated strictly in this
root process, and verifies all numerical, generated-code, non-regression, and
CuTe serial row-nest invariants strictly in pure Python.
"""

from __future__ import annotations

import argparse
import ast
import math
import os
from pathlib import Path
import pwd
import random
import shutil
import sys
import tempfile
from typing import Any

_TESTS_DIR = str(Path(__file__).resolve().parent)
if _TESTS_DIR not in sys.path:
    sys.path.insert(0, _TESTS_DIR)

import verifier_lib

REQUIRED_CASES: tuple[str, ...] = (
    "triton_stats_96",
    "triton_multi_width",
    "rms_norm_bwd",
    "non_regression_guards",
    "triton_codegen",
    "tileir_codegen",
    "cute_non_regression",
)


def _check_case_ok(
    cases: dict[str, Any], name: str, failures: list[str]
) -> dict[str, Any] | None:
    entry = cases.get(name)
    if not isinstance(entry, dict):
        failures.append(f"{name}: missing observation entry")
        return None
    if not entry.get("ok"):
        failures.append(
            f"{name}: raised {entry.get('exc_type')}: {entry.get('exc_msg')}"
        )
        return None
    value = entry.get("value")
    if not isinstance(value, dict):
        failures.append(f"{name}: invalid observation payload type")
        return None
    return value


def _max_abs_diff_2d(
    actual: Any, expected: list[list[float]]
) -> tuple[bool, float, str]:
    if not isinstance(actual, list) or len(actual) != len(expected):
        return False, float("inf"), f"outer len mismatch got={type(actual).__name__}/{len(actual) if isinstance(actual, list) else 'na'} exp={len(expected)}"
    max_err = 0.0
    for r, (arow, erow) in enumerate(zip(actual, expected, strict=True)):
        if not isinstance(arow, list) or len(arow) != len(erow):
            return False, float("inf"), f"row {r} len mismatch"
        for c, (av, ev) in enumerate(zip(arow, erow, strict=True)):
            if not isinstance(av, (int, float)) or not math.isfinite(av):
                return False, float("inf"), f"non-finite value at ({r}, {c}): {av!r}"
            err = abs(float(av) - float(ev))
            if err > max_err:
                max_err = err
    return True, max_err, ""


def _max_abs_diff_1d(
    actual: Any, expected: list[float]
) -> tuple[bool, float, str]:
    if not isinstance(actual, list) or len(actual) != len(expected):
        return False, float("inf"), f"len mismatch got={len(actual) if isinstance(actual, list) else 'na'} exp={len(expected)}"
    max_err = 0.0
    for i, (av, ev) in enumerate(zip(actual, expected, strict=True)):
        if not isinstance(av, (int, float)) or not math.isfinite(av):
            return False, float("inf"), f"non-finite value at ({i}): {av!r}"
        err = abs(float(av) - float(ev))
        if err > max_err:
            max_err = err
    return True, max_err, ""


def _assert_close_2d(
    actual: Any,
    expected: list[list[float]],
    label: str,
    failures: list[str],
    *,
    atol: float = 1e-4,
    rtol: float = 1e-4,
) -> None:
    ok, max_err, msg = _max_abs_diff_2d(actual, expected)
    if not ok:
        failures.append(f"{label}: {msg}")
        return
    for r, (arow, erow) in enumerate(zip(actual, expected, strict=True)):
        for c, (av, ev) in enumerate(zip(arow, erow, strict=True)):
            if not math.isclose(float(av), float(ev), rel_tol=rtol, abs_tol=atol):
                failures.append(
                    f"{label}: mismatch max_abs={max_err:.6g} first at ({r},{c}) got={av:.6g} exp={ev:.6g}"
                )
                return


def _assert_close_1d(
    actual: Any,
    expected: list[float],
    label: str,
    failures: list[str],
    *,
    atol: float = 1e-4,
    rtol: float = 1e-4,
) -> None:
    ok, max_err, msg = _max_abs_diff_1d(actual, expected)
    if not ok:
        failures.append(f"{label}: {msg}")
        return
    for i, (av, ev) in enumerate(zip(actual, expected, strict=True)):
        if not math.isclose(float(av), float(ev), rel_tol=rtol, abs_tol=atol):
            failures.append(
                f"{label}: mismatch max_abs={max_err:.6g} first at ({i}) got={av:.6g} exp={ev:.6g}"
            )
            return


# ---------------------------------------------------------------------------
# Pure-Python reference statistics (no torch dependency in trusted root)
# ---------------------------------------------------------------------------


def _row_mean(row: list[float]) -> float:
    return sum(row) / len(row)


def _row_var(row: list[float]) -> float:
    m = _row_mean(row)
    return sum((v - m) ** 2 for v in row) / len(row)


def _row_std(row: list[float]) -> float:
    return math.sqrt(_row_var(row))


def _expected_row_stat(x: list[list[float]], op: str) -> list[list[float]]:
    out: list[list[float]] = []
    for row in x:
        if op == "mean":
            s = _row_mean(row)
        elif op == "var":
            s = _row_var(row)
        elif op == "std":
            s = _row_std(row)
        elif op == "var_mean":
            s = _row_var(row) + _row_mean(row)
        elif op == "std_mean":
            s = _row_std(row) + _row_mean(row)
        else:
            raise ValueError(f"unknown op: {op}")
        out.append([v * s for v in row])
    return out


def _expected_rms_norm_bwd(
    grad: list[list[float]],
    x: list[list[float]],
    w: list[float],
    inv_rms: list[list[float]],
) -> tuple[list[list[float]], list[float]]:
    rows = len(x)
    cols = len(w)
    grad_x: list[list[float]] = []
    grad_w = [0.0] * cols
    for r in range(rows):
        ir = inv_rms[r][0]
        ir3 = ir * ir * ir
        dot = sum(w[c] * grad[r][c] * x[r][c] for c in range(cols))
        mean_term = dot / cols
        gx_row: list[float] = []
        for c in range(cols):
            grad_w[c] += x[r][c] * grad[r][c] * ir
            gx_row.append(w[c] * grad[r][c] * ir - x[r][c] * ir3 * mean_term)
        grad_x.append(gx_row)
    return grad_x, grad_w


def _expected_column_stats(x: list[list[float]]) -> list[list[float]]:
    rows = len(x)
    cols = len(x[0])
    col_means = [sum(x[r][c] for r in range(rows)) / rows for c in range(cols)]
    col_vars = [
        sum((x[r][c] - col_means[c]) ** 2 for r in range(rows)) / rows
        for c in range(cols)
    ]
    out: list[list[float]] = []
    for r in range(rows):
        rsum = sum(x[r])
        out.append([rsum + col_vars[c] + col_means[c] for c in range(cols)])
    return out


# ---------------------------------------------------------------------------
# Generalized AST checks for generated Triton / TileIR code
# ---------------------------------------------------------------------------


def _eval_int_const(node: ast.AST, env: dict[str, int]) -> int | None:
    if isinstance(node, ast.Constant) and isinstance(node.value, int) and not isinstance(node.value, bool):
        return int(node.value)
    if isinstance(node, ast.Name) and node.id in env:
        return env[node.id]
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
        inner = _eval_int_const(node.operand, env)
        return -inner if inner is not None else None
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
        a = _eval_int_const(node.left, env)
        b = _eval_int_const(node.right, env)
        return a + b if a is not None and b is not None else None
    return None


def _eval_float_const(node: ast.AST) -> float | None:
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
        return float(node.value)
    return None


def _collect_range_stops(code: str) -> list[int]:
    tree = ast.parse(code)
    stops: list[int] = []
    for fn in ast.walk(tree):
        if not isinstance(fn, (ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        env: dict[str, int] = {}
        for stmt in ast.walk(fn):
            if (
                isinstance(stmt, ast.Assign)
                and len(stmt.targets) == 1
                and isinstance(stmt.targets[0], ast.Name)
            ):
                val = _eval_int_const(stmt.value, env)
                if val is not None:
                    env[stmt.targets[0].id] = val
        for node in ast.walk(fn):
            if not isinstance(node, ast.For):
                continue
            call = node.iter
            if not isinstance(call, ast.Call):
                continue
            func = call.func
            is_range = (
                (isinstance(func, ast.Name) and func.id == "range")
                or (
                    isinstance(func, ast.Attribute)
                    and func.attr == "range"
                    and isinstance(func.value, ast.Name)
                    and func.value.id == "tl"
                )
            )
            if not is_range or not call.args:
                continue
            stop_expr = call.args[0] if len(call.args) == 1 else call.args[1]
            stop = _eval_int_const(stop_expr, env)
            if stop is not None:
                stops.append(stop)
    return stops


def _has_padded_128_divisor(code: str) -> bool:
    tree = ast.parse(code)
    inv_128 = 1.0 / 128.0
    for node in ast.walk(tree):
        if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Div):
            val = _eval_float_const(node.right)
            if val is not None and math.isclose(val, 128.0, rel_tol=0.0, abs_tol=1e-9):
                return True
        if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Mult):
            for side in (node.left, node.right):
                val = _eval_float_const(side)
                if val is not None and math.isclose(val, inv_128, rel_tol=1e-6, abs_tol=1e-9):
                    return True
    return False


def _check_codegen_payload(
    payload: dict[str, Any], backend_label: str, failures: list[str]
) -> None:
    for rolled_key in ("var_mean_rolled", "mean_rolled"):
        code = payload.get(rolled_key)
        if not isinstance(code, str) or not code.strip():
            failures.append(f"{backend_label}.{rolled_key}: missing generated code")
            continue
        try:
            stops = _collect_range_stops(code)
        except SyntaxError as exc:
            failures.append(f"{backend_label}.{rolled_key}: syntax error {exc}")
            continue
        if 128 in stops:
            failures.append(
                f"{backend_label}.{rolled_key}: rolled reduction iterates over padded bound 128 (stops={stops})"
            )
        if 96 not in stops:
            failures.append(
                f"{backend_label}.{rolled_key}: rolled reduction missing logical bound 96 (stops={stops})"
            )

    for unrolled_key in ("var_mean_unrolled", "mean_unrolled"):
        code = payload.get(unrolled_key)
        if not isinstance(code, str) or not code.strip():
            failures.append(f"{backend_label}.{unrolled_key}: missing generated code")
            continue
        try:
            if _has_padded_128_divisor(code):
                failures.append(
                    f"{backend_label}.{unrolled_key}: generated code divides by padded width 128"
                )
        except SyntaxError as exc:
            failures.append(f"{backend_label}.{unrolled_key}: syntax error {exc}")


# ---------------------------------------------------------------------------
# Grading logic
# ---------------------------------------------------------------------------


def _grade_observations(
    obs: dict[str, Any], params: dict[str, Any]
) -> list[str]:
    failures: list[str] = []
    cases = obs.get("cases")
    if not isinstance(cases, dict):
        return ["missing cases dict in worker output"]

    # 1. Triton stats at width 96 (unrolled & rolled) + literal factory
    e = _check_case_ok(cases, "triton_stats_96", failures)
    if e:
        x96 = params["stats96_x"]
        ops = e.get("ops") or {}
        for op in ("mean", "var", "std", "var_mean", "std_mean"):
            expected = _expected_row_stat(x96, op)
            per_sched = ops.get(op) or {}
            for sched in ("unrolled", "rolled"):
                _assert_close_2d(
                    per_sched.get(sched),
                    expected,
                    f"triton_stats_96.{op}.{sched}",
                    failures,
                    atol=1e-4,
                    rtol=1e-4,
                )
        _assert_close_2d(
            e.get("mean_literal_factory"),
            _expected_row_stat(x96, "mean"),
            "triton_stats_96.mean_literal_factory",
            failures,
            atol=1e-4,
            rtol=1e-4,
        )

    # 2. Triton var_mean across multiple non-power-of-two widths
    e = _check_case_ok(cases, "triton_multi_width", failures)
    if e:
        for width in ("48", "80", "100"):
            x = params["multi_width"][width]["x"]
            expected = _expected_row_stat(x, "var_mean")
            per_sched = e.get(width) or {}
            for sched in ("unrolled", "rolled"):
                _assert_close_2d(
                    per_sched.get(sched),
                    expected,
                    f"triton_multi_width.{width}.{sched}",
                    failures,
                    atol=1e-4,
                    rtol=1e-4,
                )

    # 3. RMSNorm backward input and weight gradients
    e = _check_case_ok(cases, "rms_norm_bwd", failures)
    if e:
        for key in ("32x96", "16x48"):
            spec = params["rms_norm_bwd"][key]
            exp_gx, exp_gw = _expected_rms_norm_bwd(
                spec["grad"], spec["x"], spec["w"], spec["inv_rms"]
            )
            got = e.get(key) or {}
            _assert_close_2d(
                got.get("grad_x"),
                exp_gx,
                f"rms_norm_bwd.{key}.grad_x",
                failures,
                atol=1e-4,
                rtol=1e-4,
            )
            _assert_close_1d(
                got.get("grad_w"),
                exp_gw,
                f"rms_norm_bwd.{key}.grad_w",
                failures,
                atol=1e-4,
                rtol=1e-4,
            )

    # 4. Non-regression guards on Triton (layout & saved reduction_loops slots)
    e = _check_case_ok(cases, "non_regression_guards", failures)
    if e:
        gp = params["guards"]
        x96 = gp["x96"]
        w96 = gp["w96"]
        x24 = gp["x24"]
        x8 = gp["x8"]
        wmean = sum(w96) / len(w96)
        _assert_close_2d(
            e.get("explicit_range_slot"),
            [[v + wmean for v in row] for row in x96],
            "non_regression_guards.explicit_range_slot",
            failures,
        )
        _assert_close_2d(
            e.get("repeated_factory_axes"),
            [[v + 1.0 for v in row] for row in x24],
            "non_regression_guards.repeated_factory_axes",
            failures,
        )
        _assert_close_2d(
            e.get("column_stats_slot"),
            _expected_column_stats(x8),
            "non_regression_guards.column_stats_slot",
            failures,
        )
        for name in ("factory_size_in_shape", "factory_shape_getattr", "factory_len_guard"):
            _assert_close_2d(
                e.get(name),
                [[v + 2.0 for v in row] for row in x96],
                f"non_regression_guards.{name}",
                failures,
            )

    # 5. Generated Triton & built-in TileIR codegen
    e = _check_case_ok(cases, "triton_codegen", failures)
    if e:
        _check_codegen_payload(e, "triton_codegen", failures)

    e = _check_case_ok(cases, "tileir_codegen", failures)
    if e:
        _check_codegen_payload(e, "tileir_codegen", failures)

    # 6. CuTe serial row-nest non-regression
    e = _check_case_ok(cases, "cute_non_regression", failures)
    if e:
        for pos_case in ("rms_norm_bwd", "sum_only_nest"):
            rec = e.get(pos_case)
            if not isinstance(rec, dict) or rec.get("joins") is not True or rec.get("joined_extents") != [2560]:
                failures.append(
                    f"cute_non_regression.{pos_case}: expected joins=True and joined_extents=[2560], got {rec!r}"
                )
        for neg_case in (
            "two_row_loops",
            "arange_call",
            "helper_call",
            "matmul_operator",
            "while_row_loop",
        ):
            rec = e.get(neg_case)
            if not isinstance(rec, dict) or rec.get("joins") is not False or rec.get("joined_extents") != []:
                failures.append(
                    f"cute_non_regression.{neg_case}: expected joins=False and joined_extents=[], got {rec!r}"
                )

    return failures


def _rand_vec(rng: random.Random, n: int, *, shift: float = 0.0) -> list[float]:
    return [round(rng.gauss(shift, 1.0), 4) for _ in range(n)]


def _rand_mat(
    rng: random.Random, rows: int, cols: int, *, shift: float = 0.0
) -> list[list[float]]:
    return [_rand_vec(rng, cols, shift=shift) for _ in range(rows)]


def _build_random_params() -> dict[str, Any]:
    rng = random.Random(random.SystemRandom().getrandbits(128))
    rms_entries: dict[str, Any] = {}
    for rows, cols in ((32, 96), (16, 48)):
        x = _rand_mat(rng, rows, cols)
        w = _rand_vec(rng, cols)
        grad = _rand_mat(rng, rows, cols)
        inv_rms = [
            [1.0 / math.sqrt(sum(v * v for v in row) / cols + 1e-5)] for row in x
        ]
        rms_entries[f"{rows}x{cols}"] = {
            "x": x,
            "w": w,
            "grad": grad,
            "inv_rms": inv_rms,
        }
    return {
        "stats96_x": _rand_mat(rng, 17, 96, shift=2.0),
        "stats96_w": _rand_vec(rng, 96),
        "multi_width": {
            str(w): {
                "x": _rand_mat(rng, 13, w, shift=2.0),
                "w": _rand_vec(rng, w),
            }
            for w in (48, 80, 100)
        },
        "rms_norm_bwd": rms_entries,
        "guards": {
            "x96": _rand_mat(rng, 16, 96),
            "w96": _rand_vec(rng, 96),
            "x24": _rand_mat(rng, 16, 24),
            "x8": _rand_mat(rng, 8, 96),
        },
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
            extra_env={"CUDA_VISIBLE_DEVICES": ""},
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

        print(f"PASS ({len(REQUIRED_CASES)} behavioral, codegen & non-regression case groups verified)")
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
