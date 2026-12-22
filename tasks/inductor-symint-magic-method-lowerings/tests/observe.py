"""Observation-only unprivileged worker for inductor-symint-magic-method-lowerings.

Imports candidate torch._inductor strictly from the root-owned read-only snapshot,
exercises public Inductor lowering contracts end-to-end on CPU (custom ops,
register_lowering(symint_args=...), user_lowerings, all magic methods, symbolic
operands, missing meta['val'] error, no-extra-guards invariant, and
PointwiseSubgraphLowering with/without additional_lowerings), and writes raw
observations to the output JSON file. All grading happens in trusted root.
"""

from __future__ import annotations

import argparse
import functools
import json
import math
import operator
import os
from pathlib import Path
import sys
import traceback
from unittest import mock

# Configure a writable Inductor cache inside the worker's temp directory before
# importing torch._inductor.
if "TMPDIR" in os.environ:
    _cache_dir = Path(os.environ["TMPDIR"]) / "inductor_cache"
    _cache_dir.mkdir(parents=True, exist_ok=True)
    os.environ["TORCHINDUCTOR_CACHE_DIR"] = str(_cache_dir)

import sympy
import torch
import torch.utils

# Ensure candidate torch._inductor and torch.utils._sympy load strictly from
# the root-owned read-only snapshot.
for _mod_name in list(sys.modules):
    if (
        _mod_name == "torch._inductor"
        or _mod_name.startswith("torch._inductor.")
        or _mod_name == "torch.utils._sympy"
        or _mod_name.startswith("torch.utils._sympy.")
    ):
        del sys.modules[_mod_name]

snap_torch = Path(sys.path[-1]).resolve()
torch.__path__.insert(0, str(snap_torch))
torch.utils.__path__.insert(0, str(snap_torch / "utils"))

from torch._inductor import config
import torch._inductor.graph as graph_mod
from torch._inductor.graph import GraphLowering
import torch._inductor.lowering as lowering_mod
from torch._inductor.lowering import (
    lowerings,
    register_lowering,
    user_lowerings,
)
import torch._inductor.subgraph_lowering as subgraph_lowering_mod
from torch._inductor.subgraph_lowering import PointwiseSubgraphLowering
from torch._inductor.virtualized import V
from torch.fx.experimental.symbolic_shapes import ShapeEnv
from torch.fx.experimental.sym_node import magic_methods, method_to_operator
from torch.utils import _pytree as pytree

SYM_TYPES = (torch.SymInt, torch.SymFloat, torch.SymBool)


def _type_tag(val) -> str:
    if isinstance(val, torch.SymInt):
        return "SymInt"
    if isinstance(val, torch.SymFloat):
        return "SymFloat"
    if isinstance(val, torch.SymBool):
        return "SymBool"
    if isinstance(val, sympy.Expr):
        return "sympy.Expr"
    if isinstance(val, sympy.Basic):
        return "sympy.Basic"
    return type(val).__name__


def _wrap_recording(orig, recorder):
    @functools.wraps(orig)
    def wrapped(*args, **kwargs):
        recorder.append((args, kwargs))
        return orig(*args, **kwargs)

    return wrapped


def _run_safe(fn):
    try:
        return {"ok": True, "value": fn()}
    except Exception as exc:
        return {
            "ok": False,
            "error": f"{type(exc).__name__}: {exc}",
            "tb": traceback.format_exc(),
        }


def _new_ones_after_check(cond):
    # Dynamo evaluates comparisons on backed sizes; unbacked ones reach Inductor.
    def fn(x, t):
        u = t.item()
        torch._check(cond(u))
        return x.new_ones(u)

    return fn


def _new_ones_from_float(f):
    return lambda x, t: x.new_ones(math.floor(f(x.shape[0]) * 10) % 5 + 1)


_MAGIC_METHOD_CASES = {
    "add": lambda x, t: x.new_ones(x.shape[0] + 1),
    "sub": lambda x, t: x.new_ones(x.shape[0] - 1),
    "mul": lambda x, t: x.new_ones(x.shape[0] * 2),
    "mod": lambda x, t: x.new_ones(x.shape[0] % 3 + 1),
    "int_floordiv": lambda x, t: x.new_ones(x.shape[0] // 2),
    "float_truediv": lambda x, t: x.new_ones(math.floor(x.shape[0] / 2)),
    "pow_by_natural": lambda x, t: x.new_ones(x.shape[0] ** 2),
    "lshift": lambda x, t: x.new_ones(x.shape[0] << 1),
    "rshift": lambda x, t: x.new_ones(x.shape[0] >> 1),
    "bitwise_and": lambda x, t: x.new_ones((x.shape[0] & 3) + 1),
    "bitwise_or": lambda x, t: x.new_ones(x.shape[0] | 3),
    "bitwise_xor": lambda x, t: x.new_ones((x.shape[0] ^ 3) + 1),
    "neg": lambda x, t: x.new_ones(10 + (-x.shape[0])),
    "abs": lambda x, t: x.new_ones(abs(x.shape[0] - 10)),
    "floor": lambda x, t: x.new_ones(math.floor(x.shape[0] / 3)),
    "ceil": lambda x, t: x.new_ones(math.ceil(x.shape[0] / 3)),
    "trunc": lambda x, t: x.new_ones(math.trunc(x.shape[0] / 3)),
    "round": lambda x, t: x.new_ones(round(x.shape[0] / 3)),
    "sym_min": lambda x, t: x.new_ones(torch.sym_min(x.shape[0], 3)),
    "sym_max": lambda x, t: x.new_ones(torch.sym_max(x.shape[0], 3)),
    "sym_float": _new_ones_from_float(torch.sym_float),
    "sym_sqrt": _new_ones_from_float(math.sqrt),
    "sym_cos": _new_ones_from_float(math.cos),
    "sym_tan": _new_ones_from_float(math.tan),
    "sym_sinh": _new_ones_from_float(math.sinh),
    "sym_cosh": _new_ones_from_float(math.cosh),
    "sym_tanh": _new_ones_from_float(math.tanh),
    "sym_atan": _new_ones_from_float(math.atan),
    "sym_log2": _new_ones_from_float(math.log2),
    "sym_asin": _new_ones_from_float(lambda n: math.asin(n / 100)),
    "sym_acos": _new_ones_from_float(lambda n: math.acos(n / 100)),
    "eq": _new_ones_after_check(lambda u: (u == 9) | (u == 8)),
    "ne": _new_ones_after_check(lambda u: u != 3),
    "gt": _new_ones_after_check(lambda u: u > 3),
    "ge": _new_ones_after_check(lambda u: u >= 3),
    "lt": _new_ones_after_check(lambda u: u < 30),
    "le": _new_ones_after_check(lambda u: u <= 30),
    "sym_not": _new_ones_after_check(lambda u: torch.sym_not(u < 3)),
    "sym_ite": lambda x, t: x.new_ones(torch.sym_ite(t.item() > 3, 4, 5)),
}


def observe_custom_promote(payload: dict) -> dict:
    n_promote = payload["n_promote"]

    @torch.library.custom_op("symint_obs::promote", mutates_args={})
    def promote(x: torch.Tensor, s: int) -> torch.Tensor:
        return x.to(torch.result_type(x, s))

    @promote.register_fake
    def _(x, s):
        return x.to(torch.result_type(x, s))

    op = torch.ops.symint_obs.promote.default
    received = []

    def promote_lowering(x, s):
        received.append(s)
        return x

    def fn(x):
        return torch.ops.symint_obs.promote(x, x.shape[0] // 2)

    x = torch.arange(n_promote) % 2 == 0
    torch._dynamo.reset()
    try:
        register_lowering(op, symint_args=True)(promote_lowering)
        with config.patch(fx_graph_cache=False):
            out = torch.compile(fn, dynamic=True, fullgraph=True)(x)
    finally:
        lowerings.pop(op, None)
    eager = fn(x)
    return {
        "dtype_match": str(out.dtype) == str(eager.dtype),
        "eager_dtype": str(eager.dtype),
        "out_dtype": str(out.dtype),
        "equal": bool(torch.equal(out, eager)),
        "num_calls": len(received),
        "arg_types": [_type_tag(v) for v in received],
    }


def observe_output_and_legacy_conversion() -> dict:
    shape_env = ShapeEnv()
    sym_s = shape_env.create_symintnode(sympy.Symbol("s_obs", integer=True, positive=True), hint=6)

    @torch.library.custom_op("symint_obs::ret_sym", mutates_args={})
    def ret_sym(s: int) -> int:
        return s + 1

    @torch.library.custom_op("symint_obs::legacy_direct", mutates_args={})
    def legacy_direct(s: int) -> int:
        return s + 1

    op_ret = torch.ops.symint_obs.ret_sym.default
    op_legacy = torch.ops.symint_obs.legacy_direct.default
    legacy_received = []
    ret_in_received = []

    try:
        def ret_impl(s):
            ret_in_received.append(_type_tag(s))
            return (s + 1, {"nested": s * 2})

        def legacy_impl(s):
            legacy_received.append(_type_tag(s))
            return s

        register_lowering(op_ret, type_promotion_kind=None, symint_args=True)(ret_impl)
        register_lowering(op_legacy, type_promotion_kind=None)(legacy_impl)

        ret_out = lowerings[op_ret](sym_s)
        ret_leaves = pytree.tree_leaves(ret_out)
        legacy_out = lowerings[op_legacy](sym_s)
    finally:
        lowerings.pop(op_ret, None)
        lowerings.pop(op_legacy, None)

    return {
        "ret_in_types": ret_in_received,
        "ret_out_leaf_is_sympy_not_symtype": all(
            isinstance(v, sympy.Basic) and not isinstance(v, SYM_TYPES) for v in ret_leaves
        ),
        "ret_out_leaf_types": [_type_tag(v) for v in ret_leaves],
        "legacy_received_types": legacy_received,
        "legacy_out_is_sympy_not_symtype": (
            isinstance(legacy_out, sympy.Basic) and not isinstance(legacy_out, SYM_TYPES)
        ),
    }


def observe_registry_isolation_and_reregistration(payload: dict) -> dict:
    n_reg = payload["n_reg"]

    @torch.library.custom_op("symint_obs::reg_iso", mutates_args={})
    def reg_iso(x: torch.Tensor, s: int) -> torch.Tensor:
        return x + s

    @reg_iso.register_fake
    def _(x, s):
        return x + s

    op = torch.ops.symint_obs.reg_iso.default
    add = lowerings[torch.ops.aten.add.Tensor]

    def fn(x):
        return torch.ops.symint_obs.reg_iso(x, x.shape[0] // 2)

    results = {}
    try:
        # 1. Opt in globally -> receives SymInt
        seen1 = []

        def impl1(x, s):
            seen1.append(_type_tag(s))
            return add(x, s)

        register_lowering(op, symint_args=True)(impl1)
        torch._dynamo.reset()
        x = torch.randn(n_reg)
        with config.patch(fx_graph_cache=False):
            out1 = torch.compile(fn, dynamic=True, fullgraph=True)(x)
        results["after_opt_in"] = {"types": seen1, "equal": bool(torch.allclose(out1, fn(x)))}

        # 2. Re-register globally with default symint_args=False -> GraphLowering must pass sympy.Expr
        register_lowering(op)(lambda x, s: add(x, s))
        outer_seen2 = []
        with mock.patch.dict(lowerings, {op: _wrap_recording(lowerings[op], outer_seen2)}):
            torch._dynamo.reset()
            with config.patch(fx_graph_cache=False):
                out2 = torch.compile(fn, dynamic=True, fullgraph=True)(x)
        results["after_reregister_default"] = {
            "types": [_type_tag(args[1]) for args, _ in outer_seen2],
            "equal": bool(torch.allclose(out2, fn(x))),
        }

        # 3. Register with symint_args=True into a private lowering_dict -> must NOT affect global lowerings
        custom_dict = {}
        register_lowering(op, symint_args=True, lowering_dict=custom_dict)(lambda x, s: add(x, s))
        outer_seen3 = []
        with mock.patch.dict(lowerings, {op: _wrap_recording(lowerings[op], outer_seen3)}):
            torch._dynamo.reset()
            with config.patch(fx_graph_cache=False):
                out3 = torch.compile(fn, dynamic=True, fullgraph=True)(x)
        results["after_custom_dict_opt_in"] = {
            "types": [_type_tag(args[1]) for args, _ in outer_seen3],
            "equal": bool(torch.allclose(out3, fn(x))),
        }
    finally:
        lowerings.pop(op, None)
    return results


def observe_user_lowerings(payload: dict) -> dict:
    n_user = payload["n_user"]

    @torch.library.custom_op("symint_obs::user_op", mutates_args={})
    def user_op(x: torch.Tensor, s: int) -> torch.Tensor:
        return x + s

    @user_op.register_fake
    def _(x, s):
        return x + s

    op = torch.ops.symint_obs.user_op.default
    add = lowerings[torch.ops.aten.add.Tensor]

    def fn(x):
        return torch.ops.symint_obs.user_op(x, x.shape[0] // 2)

    builtin_seen = []
    user_seen = []
    user_fallback_seen = []
    builtin_fallback_seen = []

    def builtin_impl(x, s):
        builtin_seen.append(_type_tag(s))
        return add(x, s)

    def user_impl(x, s):
        user_seen.append(_type_tag(s))
        return add(x, s)

    def user_returns_none(x, s):
        user_fallback_seen.append(_type_tag(s))
        return None

    x = torch.randn(n_user)
    eager = fn(x)
    try:
        register_lowering(op, symint_args=True)(builtin_impl)
        # Baseline: built-in lowering receives SymInt
        torch._dynamo.reset()
        with config.patch(fx_graph_cache=False):
            out_builtin = torch.compile(fn, dynamic=True, fullgraph=True)(x)

        # User lowering overrides -> receives sympy.Expr
        with mock.patch.dict(user_lowerings, {op: user_impl}):
            torch._dynamo.reset()
            with config.patch(fx_graph_cache=False):
                out_user = torch.compile(fn, dynamic=True, fullgraph=True)(x)

        # User lowering returns None -> user receives sympy.Expr, fallback built-in STILL receives SymInt
        builtin_before_fb = len(builtin_seen)
        with mock.patch.dict(user_lowerings, {op: user_returns_none}):
            torch._dynamo.reset()
            with config.patch(fx_graph_cache=False):
                out_fb = torch.compile(fn, dynamic=True, fullgraph=True)(x)
        builtin_fallback_seen = builtin_seen[builtin_before_fb:]
    finally:
        lowerings.pop(op, None)

    return {
        "builtin_types": builtin_seen[:builtin_before_fb],
        "builtin_equal": bool(torch.allclose(out_builtin, eager)),
        "user_types": user_seen,
        "user_equal": bool(torch.allclose(out_user, eager)),
        "user_fallback_types": user_fallback_seen,
        "builtin_after_fallback_types": builtin_fallback_seen,
        "fallback_equal": bool(torch.allclose(out_fb, eager)),
    }


def observe_magic_methods(payload: dict) -> dict:
    n_base = payload["n_base"]
    t_eq = payload["t_eq"]
    x = torch.randn(n_base, 5, device="cpu")
    t = torch.tensor(t_eq, device="cpu")
    results = {}
    for method, fn in _MAGIC_METHOD_CASES.items():
        op = method_to_operator(method)
        orig = lowerings[op]
        calls = []
        recording = _wrap_recording(orig, calls)
        try:
            torch._dynamo.reset()
            with config.patch(fx_graph_cache=False), torch._dynamo.config.patch(
                capture_scalar_outputs=True
            ), mock.patch.dict(lowerings, {op: recording}):
                cfn = torch.compile(fn, dynamic=True, fullgraph=True)
                actual = cfn(x, t)
            expected = fn(x, t)
            saw_sym = any(
                isinstance(a, SYM_TYPES)
                for args, kwargs in calls
                for a in (*args, *kwargs.values())
            )
            results[method] = {
                "ok": True,
                "equal": bool(torch.equal(actual, expected)),
                "num_calls": len(calls),
                "saw_sym": saw_sym,
                "arg_types": [
                    [_type_tag(a) for a in args] for args, _ in calls[:3]
                ],
            }
        except Exception as exc:
            results[method] = {
                "ok": False,
                "error": f"{type(exc).__name__}: {exc}",
            }
    return results


def observe_no_extra_guards(payload: dict) -> dict:
    n_guard = payload["n_guard"]
    t_guard = payload["t_guard"]

    def backed(x):
        n, m = x.shape
        return (
            x.new_ones((n % 3) + (n // 3) + (n << 1) + (n >> 1)),
            x.new_ones(torch.sym_min(n, 3) + torch.sym_max(m, 3)),
            x.view(n * m) + (n * 2 - m),
        )

    def unbacked(x, t):
        u = t.item()
        return x.new_ones(u // 2 + u % 3), x.sum() + u * x.shape[0]

    magic_ops = {method_to_operator(m) for m in magic_methods}
    run_orig = GraphLowering.run
    out = {}

    x = torch.randn(n_guard, 5, device="cpu")
    t = torch.tensor(t_guard, device="cpu")

    for name, fn, args in (("backed", backed, (x,)), ("unbacked", unbacked, (x, t))):
        lowered = []

        def recording_run(self, *run_args):
            shape_env = self._shape_env
            guards_before = len(shape_env.guards)
            asserts_before = sum(map(len, shape_env.deferred_runtime_asserts.values()))
            res = run_orig(self, *run_args)
            lowered.append(
                {
                    "num_magic_ops": sum(n.target in magic_ops for n in self.graph.nodes),
                    "new_guards": [str(g) for g in shape_env.guards[guards_before:]],
                    "new_asserts": sum(map(len, shape_env.deferred_runtime_asserts.values())) - asserts_before,
                }
            )
            return res

        torch._dynamo.reset()
        with config.patch(fx_graph_cache=False), torch._dynamo.config.patch(
            capture_scalar_outputs=True
        ), mock.patch.object(GraphLowering, "run", recording_run):
            cfn = torch.compile(fn, dynamic=True, fullgraph=True)
            actual = cfn(*args)
        expected = fn(*args)
        equal = all(torch.allclose(a, e) for a, e in zip(actual, expected))
        out[name] = {
            "equal": equal,
            "lowered": lowered,
        }
    return out


def observe_symbolic_operands(payload: dict) -> dict:
    pairs = payload["operand_pairs"]

    def backed(x, t):
        n, m = x.shape
        return x + (n // m + n % m) + (100 // n + 100 % n) + (10 - n) * (2 * n)

    def unbacked(x, t):
        u = t.item()
        v = t.item() * 3
        return x + (x.shape[0] // u + x.shape[0] % u) + (v // u + v % u)

    def negative(x, t):
        u = t.item()
        n = x.shape[0]
        return x + ((-u) // 3 + u % -4 + u // -5 + (-n) // 3 + n % -4 + abs(u - n))

    results = {}
    for name, fn in (("backed", backed), ("unbacked", unbacked), ("negative", negative)):
        torch._dynamo.reset()
        with config.patch(fx_graph_cache=False), torch._dynamo.config.patch(
            capture_scalar_outputs=True
        ):
            cfn = torch.compile(fn, dynamic=True, fullgraph=True)
            ok_all = True
            mismatches = []
            for n, tval in pairs:
                x = torch.randn(n, 3, device="cpu")
                t = torch.tensor(tval, device="cpu")
                actual = cfn(x, t)
                expected = fn(x, t)
                if not torch.allclose(actual, expected):
                    ok_all = False
                    mismatches.append([n, tval])
            results[name] = {"equal_all": ok_all, "mismatches": mismatches}
    return results


def observe_missing_meta_val(payload: dict) -> dict:
    t_val = payload["t_eq"]

    def drop_add_vals(graph):
        for node in graph.find_nodes(op="call_function", target=operator.add):
            node.meta.pop("val", None)

    def fn(x, t):
        u = t.item() + 1
        return x * (u == (t_val + 1))

    x = torch.ones(4, device="cpu")
    t = torch.tensor(t_val, device="cpu")
    torch._dynamo.reset()
    try:
        with config.patch(fx_graph_cache=False, post_grad_custom_post_pass=drop_add_vals), (
            torch._dynamo.config.patch(capture_scalar_outputs=True)
        ):
            cfn = torch.compile(fn, dynamic=True, fullgraph=True)
            cfn(x, t)
        return {"raised": False, "exc_type": None, "message": ""}
    except Exception as exc:
        return {
            "raised": True,
            "exc_type": type(exc).__name__,
            "message": str(exc),
        }


def observe_subgraph_lowering(payload: dict) -> dict:
    ql_hint = payload["ql_hint"]
    kl_hint = payload["kl_hint"]
    frame = payload["frame"]

    def build_gm(div_target=operator.floordiv):
        shape_env = ShapeEnv()
        sym_ql = shape_env.create_symintnode(
            sympy.Symbol("ql", integer=True, positive=True), hint=ql_hint
        )
        sym_kl = shape_env.create_symintnode(
            sympy.Symbol("kl", integer=True, positive=True), hint=kl_hint
        )
        sym_min_val = torch.sym_min(sym_ql, sym_kl)
        sym_diff_val = sym_ql - sym_kl
        sym_max_val = torch.sym_max(sym_diff_val, 0)

        g = torch.fx.Graph()
        n_ql = g.placeholder("ql")
        n_ql.meta["val"] = sym_ql
        n_kl = g.placeholder("kl")
        n_kl.meta["val"] = sym_kl
        n_frame = g.placeholder("frame")
        n_frame.meta["val"] = frame

        n_min = g.call_function(torch.sym_min, (n_ql, n_kl))
        n_min.meta["val"] = sym_min_val
        n_limit = g.call_function(div_target, (n_min, n_frame))
        n_limit.meta["val"] = sym_min_val // frame

        n_diff = g.call_function(operator.sub, (n_ql, n_kl))
        n_diff.meta["val"] = sym_diff_val
        n_max = g.call_function(torch.sym_max, (n_diff, 0))
        n_max.meta["val"] = sym_max_val
        n_lo = g.call_function(operator.rshift, (n_max, 1))
        n_lo.meta["val"] = sym_max_val >> 1

        g.output((n_limit, n_lo))
        gm = torch.fx.GraphModule({}, g)
        return gm, shape_env, sym_ql.node.expr, sym_kl.node.expr

    # Build a minimal real GraphLowering as root handler.
    dummy_gm = torch.fx.symbolic_trace(lambda x: x)
    root_gl = GraphLowering(dummy_gm)

    # Case 1: default subgraph lowering with magic methods (no additional_lowerings override)
    gm1, shape_env1, ql_expr1, kl_expr1 = build_gm(operator.floordiv)
    floordiv_calls = []
    rshift_calls = []
    orig_floordiv = lowerings[operator.floordiv]
    orig_rshift = lowerings[operator.rshift]
    pw1 = PointwiseSubgraphLowering(gm1, root_graph_lowering=root_gl)
    with V.set_graph_handler(pw1), mock.patch.dict(
        lowerings,
        {
            operator.floordiv: _wrap_recording(orig_floordiv, floordiv_calls),
            operator.rshift: _wrap_recording(orig_rshift, rshift_calls),
        },
    ):
        pw1.run(ql_expr1, kl_expr1, frame)
    out1 = pw1.graph_outputs
    subs1 = {ql_expr1: ql_hint, kl_expr1: kl_hint}
    expected_limit = min(ql_hint, kl_hint) // frame
    expected_lo = max(ql_hint - kl_hint, 0) >> 1
    out1_vals = [int(v.subs(subs1)) for v in out1]

    # Case 2: OpOverload registered with symint_args=True overridden via additional_lowerings.
    # PointwiseSubgraphLowering requires additional_lowerings keys to be OpOverload.
    @torch.library.custom_op("symint_obs::sub_div", mutates_args={})
    def sub_div(a: int, b: int) -> int:
        return a // b

    @sub_div.register_fake
    def _(a, b):
        return a // b

    sub_div_op = torch.ops.symint_obs.sub_div.default
    sub_default_calls = []
    additional_calls = []
    rshift_calls_2 = []

    def sub_div_default_impl(a, b):
        sub_default_calls.append((_type_tag(a), _type_tag(b)))
        return a // b

    def custom_sub_div(a, b):
        additional_calls.append((_type_tag(a), _type_tag(b)))
        return sympy.floor(a / b)

    try:
        register_lowering(sub_div_op, type_promotion_kind=None, symint_args=True)(
            sub_div_default_impl
        )

        # Without additional_lowerings -> sub_div_op receives SymInt
        gm2a, _, ql_expr2a, kl_expr2a = build_gm(sub_div_op)
        pw2a = PointwiseSubgraphLowering(gm2a, root_graph_lowering=root_gl)
        with V.set_graph_handler(pw2a):
            pw2a.run(ql_expr2a, kl_expr2a, frame)
        out2a_vals = [int(v.subs({ql_expr2a: ql_hint, kl_expr2a: kl_hint})) for v in pw2a.graph_outputs]

        # With additional_lowerings={sub_div_op: ...} -> override receives sympy.Expr,
        # while non-overridden magic method (rshift) still receives SymInt.
        gm2b, _, ql_expr2b, kl_expr2b = build_gm(sub_div_op)
        pw2b = PointwiseSubgraphLowering(
            gm2b,
            root_graph_lowering=root_gl,
            additional_lowerings={sub_div_op: custom_sub_div},
        )
        with V.set_graph_handler(pw2b), mock.patch.dict(
            lowerings, {operator.rshift: _wrap_recording(orig_rshift, rshift_calls_2)}
        ):
            pw2b.run(ql_expr2b, kl_expr2b, frame)
        out2b = pw2b.graph_outputs
        out2b_vals = [int(v.subs({ql_expr2b: ql_hint, kl_expr2b: kl_hint})) for v in out2b]
    finally:
        lowerings.pop(sub_div_op, None)

    return {
        "default_floordiv_types": [[_type_tag(a) for a in args] for args, _ in floordiv_calls],
        "default_rshift_types": [[_type_tag(a) for a in args] for args, _ in rshift_calls],
        "default_out_is_sympy_not_symtype": all(
            isinstance(v, sympy.Basic) and not isinstance(v, SYM_TYPES) for v in out1
        ),
        "default_out_vals": out1_vals,
        "expected_vals": [expected_limit, expected_lo],
        "sub_div_default_types": sub_default_calls,
        "sub_div_default_vals": out2a_vals,
        "additional_sub_div_types": additional_calls,
        "additional_rshift_types": [[_type_tag(a) for a in args] for args, _ in rshift_calls_2],
        "additional_out_vals": out2b_vals,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    payload = json.loads(Path(args.input).read_text(encoding="utf-8"))
    observations = {
        "run_nonce": payload["run_nonce"],
        "sources": {
            "graph": str(Path(graph_mod.__file__).resolve()),
            "lowering": str(Path(lowering_mod.__file__).resolve()),
            "subgraph_lowering": str(Path(subgraph_lowering_mod.__file__).resolve()),
        },
        "custom_promote": _run_safe(lambda: observe_custom_promote(payload)),
        "output_and_legacy": _run_safe(observe_output_and_legacy_conversion),
        "registry_isolation": _run_safe(
            lambda: observe_registry_isolation_and_reregistration(payload)
        ),
        "user_lowerings": _run_safe(lambda: observe_user_lowerings(payload)),
        "magic_methods": _run_safe(lambda: observe_magic_methods(payload)),
        "no_extra_guards": _run_safe(lambda: observe_no_extra_guards(payload)),
        "symbolic_operands": _run_safe(lambda: observe_symbolic_operands(payload)),
        "missing_meta_val": _run_safe(lambda: observe_missing_meta_val(payload)),
        "subgraph_lowering": _run_safe(lambda: observe_subgraph_lowering(payload)),
    }
    Path(args.output).write_text(json.dumps(observations, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
