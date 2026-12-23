"""Observation-only unprivileged worker for inductor-signed-symbolic-divisibility.

Imports candidate torch._inductor strictly from the root-owned read-only snapshot,
exercises public Inductor APIs on randomized inputs supplied by the trusted root
parent, and writes raw observations JSON. All pass/fail grading happens in root.
"""

from __future__ import annotations

import json
from pathlib import Path
import sys
import traceback
from unittest import mock

import sympy
import torch
import torch.utils

# Ensure candidate torch/_inductor and torch/utils/_sympy load strictly from snapshot.
for mod_name in list(sys.modules):
    if (
        mod_name == "torch._inductor"
        or mod_name.startswith("torch._inductor.")
        or mod_name == "torch.utils._sympy"
        or mod_name.startswith("torch.utils._sympy.")
    ):
        del sys.modules[mod_name]

snap_torch = Path(sys.path[-1]).resolve()
torch.__path__.insert(0, str(snap_torch))
torch.utils.__path__.insert(0, str(snap_torch / "utils"))

import torch._inductor.codegen.block_analysis as block_analysis_mod
from torch._inductor.codegen.block_analysis import BlockPatternMatcher
from torch._inductor.codegen.simd import SIMDKernel
import torch._inductor.ir as ir
import torch._inductor.sizevars as sizevars_mod
from torch._inductor.sizevars import SizeVarAllocator
from torch._inductor.virtualized import V
from torch.fx.experimental.symbolic_shapes import ShapeEnv
from torch.utils._sympy.functions import FloorDiv, ModularIndexing
from torch.utils._sympy.printers import PythonPrinter
from torch.utils._sympy.symbol import make_symbol, SymT
from torch.utils._sympy.value_ranges import ValueRanges


def _has_negative_power(expr: sympy.Basic) -> bool:
    return any(
        power.args[1].is_negative is True
        for power in expr.atoms(sympy.Pow)
    )


def _run_group(fn):
    try:
        return {"ok": True, "value": fn()}
    except Exception:
        return {"ok": False, "error": traceback.format_exc()}


def _observe_signed_divisibility(cfg: dict) -> dict:
    base_bound = int(cfg["base_bound"])
    start_hint = int(cfg["start_hint"])
    f_small = int(cfg["f_small"])
    f_large = int(cfg["f_large"])
    prime = int(cfg["prime"])

    out = {}
    for factor in (f_small, f_large, -f_large):
        env = ShapeEnv()
        start = env.create_unbacked_symint().node.expr
        env.var_to_range[start] = ValueRanges(2, base_bound - 2)
        env.var_to_hint_override[start] = start_hint
        heavy = base_bound - start
        numerator = sympy.expand(factor * heavy)
        sizevars = SizeVarAllocator(env)
        with (
            V.set_graph_handler(mock.Mock(sizevars=sizevars)),
            mock.patch.object(
                sizevars,
                "optimization_hint",
                side_effect=AssertionError("unexpected optimization hint"),
            ),
        ):
            pos = bool(sizevars.statically_known_multiple_of(numerator, heavy))
            neg = bool(sizevars.statically_known_multiple_of(numerator, -heavy))
            off_pos = bool(sizevars.statically_known_multiple_of(numerator + 1, heavy))
            off_neg = bool(sizevars.statically_known_multiple_of(numerator - 1, -heavy))
            compat = bool(
                SIMDKernel.is_compatible(
                    [f_large * heavy, prime, 1], [[heavy, f_large, prime], []]
                )
            )
        out[f"factor_{factor}"] = {
            "pos": pos,
            "neg": neg,
            "off_pos": off_pos,
            "off_neg": off_neg,
            "compat": compat,
            "guards_empty": env.guards == [],
            "asserts_empty": env.deferred_runtime_asserts == {},
        }
    return out


def _observe_rational_and_hints(cfg: dict) -> dict:
    base_bound = int(cfg["base_bound"])
    start_hint = int(cfg["start_hint"])
    f_large = int(cfg["f_large"])
    prime = int(cfg["prime"])

    out = {}
    for num, den in ((1, 2), (-1, 2), (3, 2)):
        factor = sympy.Rational(num, den)
        env = ShapeEnv()
        start = env.create_unbacked_symint().node.expr
        env.var_to_range[start] = ValueRanges(2, base_bound - 2)
        env.var_to_hint_override[start] = start_hint
        heavy = base_bound - start
        sizevars = SizeVarAllocator(env)
        with mock.patch.object(
            sizevars,
            "optimization_hint",
            side_effect=AssertionError("unexpected optimization hint"),
        ):
            raw_pos = bool(sizevars.statically_known_multiple_of(factor * heavy, heavy))
            raw_neg = bool(sizevars.statically_known_multiple_of(factor * heavy, -heavy))
            exp_pos = bool(
                sizevars.statically_known_multiple_of(sympy.expand(factor * heavy), heavy)
            )
            exp_neg = bool(
                sizevars.statically_known_multiple_of(sympy.expand(factor * heavy), -heavy)
            )
        out[f"rat_{num}_{den}"] = {
            "raw_pos": raw_pos,
            "raw_neg": raw_neg,
            "exp_pos": exp_pos,
            "exp_neg": exp_neg,
            "guards_empty": env.guards == [],
            "asserts_empty": env.deferred_runtime_asserts == {},
        }

    # Independent symbol whose hint equals base_bound - start_hint (heavy's hint value).
    env = ShapeEnv()
    start = env.create_unbacked_symint().node.expr
    other = env.create_unbacked_symint().node.expr
    env.var_to_range[start] = ValueRanges(2, base_bound - 2)
    env.var_to_range[other] = ValueRanges(2, base_bound - 2)
    env.var_to_hint_override[start] = start_hint
    env.var_to_hint_override[other] = base_bound - start_hint
    heavy = base_bound - start
    sizevars = SizeVarAllocator(env)
    with (
        V.set_graph_handler(mock.Mock(sizevars=sizevars)),
        mock.patch.object(
            sizevars,
            "optimization_hint",
            side_effect=AssertionError("unexpected optimization hint"),
        ),
    ):
        mult_other = bool(sizevars.statically_known_multiple_of(f_large * heavy, other))
        compat_other = bool(
            SIMDKernel.is_compatible(
                [f_large * heavy, prime, 1], [[other, f_large, prime], []]
            )
        )
    out["independent_hints"] = {
        "mult_other": mult_other,
        "compat_other": compat_other,
        "guards_empty": env.guards == [],
        "asserts_empty": env.deferred_runtime_asserts == {},
    }
    return out


def _observe_wide_sums(cfg: dict) -> dict:
    base_bound = int(cfg["base_bound"])
    f_large = int(cfg["f_large"])
    wide_degree = int(cfg["wide_degree"])

    # Case 1: wide structural quotient (Mul with evaluate=False)
    env1 = ShapeEnv()
    value = env1.create_unbacked_symint().node.expr
    env1.var_to_range[value] = ValueRanges(2, base_bound - 2)
    denom1 = sum(value**degree for degree in range(wide_degree))
    num1 = sympy.Mul(sympy.Integer(f_large), denom1, evaluate=False)
    sv1 = SizeVarAllocator(env1)
    with mock.patch(
        "sympy.cancel",
        side_effect=AssertionError("unnecessary polynomial cancellation"),
    ):
        structural_ok = bool(sv1.statically_known_multiple_of(num1, denom1))

    # Case 2: wide expanded per-term divisible sum
    env2 = ShapeEnv()
    x = env2.create_unbacked_symint().node.expr
    y = env2.create_unbacked_symint().node.expr
    z = env2.create_unbacked_symint().node.expr
    env2.constrain_symbol_range(x, 2, base_bound - 2)
    env2.constrain_symbol_range(y, 2, base_bound - 2)
    env2.constrain_symbol_range(z, 2, base_bound - 2)
    num2 = sum(x * y**degree for degree in range(wide_degree))
    sv2 = SizeVarAllocator(env2)
    is_int_none = (num2 / x).is_integer is None
    with mock.patch(
        "sympy.cancel",
        side_effect=AssertionError("wide polynomial cancellation"),
    ):
        div_x = bool(sv2.statically_known_multiple_of(num2, x))
        div_neg_x = bool(sv2.statically_known_multiple_of(num2, -x))
        div_4x = bool(sv2.statically_known_multiple_of(4 * num2, 4 * x))
        div_8x = bool(sv2.statically_known_multiple_of(4 * num2, 8 * x))
        div_half = bool(sv2.statically_known_multiple_of(num2 / 2, x))
        div_plus1 = bool(sv2.statically_known_multiple_of(num2 + 1, x))

    # Case 3: wide unresolved expanded sum where per-term division fails.
    num3 = sympy.expand(sum((x + y) * z**degree for degree in range(13)))
    denom3 = x + y
    with mock.patch(
        "sympy.cancel",
        side_effect=AssertionError("wide unresolved polynomial cancellation"),
    ):
        mixed_result = sv2.statically_known_multiple_of(num3, denom3)

    return {
        "structural": {
            "ok": structural_ok,
            "guards_empty": env1.guards == [],
            "asserts_empty": env1.deferred_runtime_asserts == {},
        },
        "expanded": {
            "is_int_none": is_int_none,
            "div_x": div_x,
            "div_neg_x": div_neg_x,
            "div_4x": div_4x,
            "div_8x": div_8x,
            "div_half": div_half,
            "div_plus1": div_plus1,
            "guards_empty": env2.guards == [],
            "asserts_empty": env2.deferred_runtime_asserts == {},
        },
        "mixed_unresolved": {
            "is_bool": isinstance(mixed_result, bool),
        },
    }


def _observe_block_analysis(cfg: dict) -> dict:
    src_id = int(cfg["src_id"])
    lead_id = int(cfg["lead_id"])
    scale = int(cfg["block_scale"])
    printer = PythonPrinter()
    out = {}
    for unbacked in (False, True):
        kind = SymT.UNBACKED_INT if unbacked else SymT.SIZE
        source = make_symbol(kind, src_id, integer=True, nonpositive=True)
        leading = make_symbol(kind, lead_id, integer=True, positive=True)
        index = sympy.Symbol("xindex", integer=True, nonnegative=True)
        divisor = scale * (1 - source)
        numel = sympy.expand(leading * divisor)
        indexing = divisor * FloorDiv(index, divisor) + ModularIndexing(
            index, 1, divisor
        )
        env = ShapeEnv()
        sizevars = SizeVarAllocator(env)
        with V.set_graph_handler(mock.Mock(sizevars=sizevars)):
            result = BlockPatternMatcher.match_mod_div_block_expr(
                indexing, index, numel, 2
            )
        if result is None:
            out[f"unbacked_{unbacked}"] = {"matched": False}
        else:
            dim0 = result[0][0]
            printed = printer.doprint(dim0)
            out[f"unbacked_{unbacked}"] = {
                "matched": True,
                "exact_eq": bool(dim0 == leading),
                "simplified_eq": bool(sympy.simplify(dim0 - leading) == 0),
                "has_negative_power": _has_negative_power(dim0),
                "printed": printed,
                "expected_printed": str(leading),
                "has_slash": "/" in printed,
                "guards_empty": env.guards == [],
                "asserts_empty": env.deferred_runtime_asserts == {},
            }
    return out


def _observe_stride_ordering(cfg: dict) -> dict:
    base_bound = int(cfg["base_bound"])
    start_hint = int(cfg["start_hint"])
    stride_scale = int(cfg["stride_scale"])
    out = {}

    # 1. Multiplier lower bound 0 vs 1, on direct and derived right stride.
    mult_cases = {}
    for minimum in (0, 1):
        for derived in (False, True):
            env = ShapeEnv()
            start = env.create_unbacked_symint().node.expr
            multiplier = env.create_unbacked_symint().node.expr
            env.var_to_range[start] = ValueRanges(2, base_bound - 2)
            env.var_to_range[multiplier] = ValueRanges(minimum, 4)
            env.var_to_hint_override[start] = start_hint
            env.var_to_hint_override[multiplier] = 2
            right = base_bound - start if derived else start
            left = sympy.expand(multiplier * right)
            sizevars = SizeVarAllocator(env)
            with (
                V.set_graph_handler(mock.Mock(sizevars=sizevars)),
                mock.patch.object(
                    sizevars,
                    "optimization_hint",
                    side_effect=AssertionError("unexpected optimization hint"),
                ),
            ):
                direct_ge = bool(ir.Layout._stride_expr_ge_or_false(left, right))
                layout = ir.FixedLayout(
                    torch.device("cpu"), torch.float32, [2, 2], [right, left]
                )
                ordered = bool(layout.is_stride_ordered([0, 1]))
            mult_cases[f"min_{minimum}_derived_{derived}"] = {
                "direct_ge": direct_ge,
                "ordered": ordered,
                "guards_empty": env.guards == [],
                "asserts_empty": env.deferred_runtime_asserts == {},
            }
    out["multiplier_bounds"] = mult_cases

    # 2. Negative multiplier is divisible but must NOT satisfy left >= right.
    env_neg = ShapeEnv()
    start = env_neg.create_unbacked_symint().node.expr
    env_neg.var_to_range[start] = ValueRanges(2, base_bound - 2)
    env_neg.var_to_hint_override[start] = start_hint
    right_neg = base_bound - start
    left_neg = sympy.expand(-2 * right_neg)
    sv_neg = SizeVarAllocator(env_neg)
    with (
        V.set_graph_handler(mock.Mock(sizevars=sv_neg)),
        mock.patch.object(
            sv_neg,
            "optimization_hint",
            side_effect=AssertionError("unexpected optimization hint"),
        ),
    ):
        neg_mult_of = bool(sv_neg.statically_known_multiple_of(left_neg, right_neg))
        neg_direct_ge = bool(ir.Layout._stride_expr_ge_or_false(left_neg, right_neg))
        neg_ordered = bool(
            ir.FixedLayout(
                torch.device("cpu"), torch.float32, [2, 2], [right_neg, left_neg]
            ).is_stride_ordered([0, 1])
        )
    out["negative_multiplier"] = {
        "mult_of": neg_mult_of,
        "direct_ge": neg_direct_ge,
        "ordered": neg_ordered,
        "guards_empty": env_neg.guards == [],
        "asserts_empty": env_neg.deferred_runtime_asserts == {},
    }

    # 3. Zero-capable multiplier equal to a layout dimension vs unrelated.
    dim_cases = {}
    for dimension_multiplier in (False, True):
        env = ShapeEnv()
        seq = env.create_unbacked_symint().node.expr
        sv = SizeVarAllocator(env)
        layout = ir.FixedLayout(
            torch.device("cpu"),
            torch.float32,
            size=[seq if dimension_multiplier else 2, 8, 16],
            stride=[stride_scale * seq, stride_scale, 1],
        )
        with (
            V.set_graph_handler(mock.Mock(sizevars=sv)),
            mock.patch.object(
                sv,
                "optimization_hint",
                side_effect=AssertionError("unexpected optimization hint"),
            ),
        ):
            ordered = bool(layout.is_stride_ordered([2, 1, 0]))
            standalone = bool(
                ir.Layout._stride_expr_ge_or_false(stride_scale * seq, stride_scale)
            )
        dim_cases[f"dim_{dimension_multiplier}"] = {
            "ordered": ordered,
            "standalone": standalone,
            "guards_empty": env.guards == [],
            "asserts_empty": env.deferred_runtime_asserts == {},
        }
    out["dim_multiplier"] = dim_cases

    # 4. Derived multiple with zero-capable count equal to a layout dimension vs unrelated.
    derived_cases = {}
    for dimension_multiplier in (False, True):
        env = ShapeEnv()
        start = env.create_unbacked_symint().node.expr
        count = env.create_unbacked_symint().node.expr
        env.constrain_symbol_range(start, 2, base_bound - 2)
        env.constrain_symbol_range(count, 0, base_bound - 2)
        inner = base_bound - start
        outer = sympy.expand(count * inner)
        sv = SizeVarAllocator(env)
        layout = ir.FixedLayout(
            torch.device("cpu"),
            torch.float32,
            size=[count if dimension_multiplier else 2, 2],
            stride=[outer, inner],
        )
        with (
            V.set_graph_handler(mock.Mock(sizevars=sv)),
            mock.patch.object(
                sv,
                "optimization_hint",
                side_effect=AssertionError("unexpected optimization hint"),
            ),
        ):
            ordered = bool(layout.is_stride_ordered([1, 0]))
            standalone = bool(ir.Layout._stride_expr_ge_or_false(outer, inner))
        derived_cases[f"dim_{dimension_multiplier}"] = {
            "ordered": ordered,
            "standalone": standalone,
            "guards_empty": env.guards == [],
            "asserts_empty": env.deferred_runtime_asserts == {},
        }
    out["derived_dim_multiplier"] = derived_cases

    # 5. Fallback modulo guard must not introduce reciprocal powers.
    env_rec = ShapeEnv()
    seq = env_rec.create_unbacked_symint().node.expr
    env_rec.constrain_symbol_range(seq, 4, 1024)
    half = FloorDiv(seq, 2)
    reduced = FloorDiv(half**2, half)
    left_rec = 16 * reduced - 30
    right_rec = 16 * (64 * half * reduced - 120 * half - 120 * reduced + 225)
    sv_rec = SizeVarAllocator(env_rec)
    layout_rec = ir.FixedLayout(
        torch.device("cpu"), torch.float32, size=[seq, 2], stride=[left_rec, right_rec]
    )
    with (
        V.set_graph_handler(mock.Mock(sizevars=sv_rec)),
        mock.patch.object(
            sv_rec,
            "optimization_hint",
            side_effect=AssertionError("unexpected optimization hint"),
        ),
    ):
        rec_ordered = bool(layout_rec.is_stride_ordered([0, 1]))

    fallback_sv = mock.Mock()
    fallback_sv.guard_or_false.return_value = False
    fallback_sv.statically_known_multiple_of.return_value = False
    fallback_sv.statically_known_gt.return_value = True
    with V.set_graph_handler(mock.Mock(sizevars=fallback_sv)):
        fallback_ge = bool(ir.Layout._stride_expr_ge_or_false(left_rec, right_rec))

    printer = PythonPrinter()
    guards = [call.args[0] for call in fallback_sv.guard_or_false.call_args_list if call.args]
    out["reciprocal_fallback"] = {
        "rec_ordered": rec_ordered,
        "fallback_ge": fallback_ge,
        "guards_count": len(guards),
        "any_negative_power": any(_has_negative_power(g) for g in guards),
        "has_mod_guard": any("%" in printer.doprint(g) for g in guards),
    }
    return out


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    payload = json.loads(Path(args.input).read_text(encoding="utf-8"))
    observations = {
        "run_nonce": payload["run_nonce"],
        "sources": {
            "sizevars": str(Path(sizevars_mod.__file__).resolve()),
            "ir": str(Path(ir.__file__).resolve()),
            "block_analysis": str(Path(block_analysis_mod.__file__).resolve()),
        },
        "signed_divisibility": _run_group(lambda: _observe_signed_divisibility(payload)),
        "rational_and_hints": _run_group(lambda: _observe_rational_and_hints(payload)),
        "wide_sums": _run_group(lambda: _observe_wide_sums(payload)),
        "block_analysis": _run_group(lambda: _observe_block_analysis(payload)),
        "stride_ordering": _run_group(lambda: _observe_stride_ordering(payload)),
    }
    Path(args.output).write_text(json.dumps(observations), encoding="utf-8")


if __name__ == "__main__":
    main()
