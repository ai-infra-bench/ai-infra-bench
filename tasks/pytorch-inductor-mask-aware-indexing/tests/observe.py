"""Observation-only unprivileged worker for pytorch-inductor-mask-aware-indexing.

Imports candidate torch._inductor strictly from the root-owned read-only snapshot,
exercises public Inductor APIs (config flag, SizeVarAllocator, TritonCSEVariable,
TritonKernelOverrides, and TritonKernel.load codegen on CPU) on randomized inputs,
and writes raw observations to the output JSON file. All grading happens in root.
"""

from __future__ import annotations

import json
from pathlib import Path
import sys
import traceback
from unittest.mock import patch

import sympy
import torch
import torch.utils

# Ensure candidate torch/_inductor is loaded strictly from the read-only snapshot.
for mod_name in list(sys.modules):
    if mod_name == "torch._inductor" or mod_name.startswith("torch._inductor."):
        del sys.modules[mod_name]

snap_torch = Path(sys.path[-1]).resolve()
torch.__path__.insert(0, str(snap_torch))
torch.utils.__path__.insert(0, str(snap_torch / "utils"))

from torch._inductor import config
import torch._inductor.config as config_mod
import torch._inductor.codegen.triton as triton_mod
from torch._inductor.codegen.simd_kernel_features import SIMDKernelFeatures
from torch._inductor.codegen.triton import (
    TritonKernel,
    TritonKernelOverrides,
)
from torch._inductor.graph import GraphLowering
from torch._inductor.ir import FixedLayout, InputBuffer
import torch._inductor.sizevars as sizevars_mod
from torch._inductor.sizevars import SizeVarAllocator
from torch._inductor.utils import sympy_index_symbol_with_prefix
from torch._inductor.virtualized import V
from torch.utils._sympy.functions import FloorDiv, ModularIndexing
from torch.utils._sympy.symbol import SymT
from torch.utils._sympy.value_ranges import ValueRanges


def make_graph(buf_name: str = "arg0_1", dtype: torch.dtype = torch.float32) -> GraphLowering:
    class DummyModule(torch.nn.Module):
        def forward(self, x):
            return x * 2

    gm = torch.fx.symbolic_trace(DummyModule())
    g = GraphLowering(gm)
    g.graph_inputs[buf_name] = InputBuffer(
        name=buf_name,
        layout=FixedLayout(torch.device("cpu"), dtype, [1024], [1]),
    )
    return g


def make_kernel(
    ranges: dict[str, sympy.Expr],
    *,
    index_dtype: torch.dtype = torch.int32,
) -> TritonKernel:
    xnumel = ranges["x"]
    rnumel = ranges.get("r0_", sympy.S.One)
    kernel = TritonKernel(
        ranges,
        features=SIMDKernelFeatures([], xnumel, rnumel),
        override_persistent_reduction=False,
        override_cooperative_reduction=False,
        override_index_dtype=index_dtype,
    )
    return kernel


def run_safe(fn):
    try:
        return {"ok": True, "value": fn()}
    except Exception as exc:
        return {"ok": False, "error": f"{type(exc).__name__}: {exc}", "tb": traceback.format_exc()}


def extract_load_line(kernel: TritonKernel) -> str:
    combined = kernel.compute.getvalue() + "\n" + kernel.loads.getvalue()
    lines = [ln.strip() for ln in combined.splitlines() if "tl.load(" in ln]
    if len(lines) != 1:
        raise AssertionError(f"expected exactly 1 tl.load line, got {lines!r}")
    return lines[0]


def make_mask_var(kernel: TritonKernel, op_name: str, args: tuple, tag: str):
    mask_var = kernel.cse.generate(
        kernel.compute,
        f"({tag})",
        bounds=ValueRanges.unknown(),
        dtype=torch.bool,
        shape=(1,),
    )
    mask_var.update_on_args(op_name, args, {})
    return mask_var


def main() -> None:
    input_path = Path(sys.argv[2])
    output_path = Path(sys.argv[4])
    payload = json.loads(input_path.read_text(encoding="utf-8"))

    stride = int(payload["stride"])
    r_range = int(payload["r_range"])
    loop_bound = int(payload["loop_bound"])
    group_bound = int(payload["group_bound"])
    xnumel = int(payload["xnumel"])
    const_div = int(payload["const_div"])

    obs: dict = {
        "run_nonce": payload["run_nonce"],
        "sources": {
            "config": str(Path(config_mod.__file__).resolve()),
            "sizevars": str(Path(sizevars_mod.__file__).resolve()),
            "triton": str(Path(triton_mod.__file__).resolve()),
        },
    }

    # 1. Default-off config flag
    def observe_config_flag():
        default_val = config.triton.mask_aware_index_simplification
        with config.patch({"triton.mask_aware_index_simplification": True}):
            patched_true = config.triton.mask_aware_index_simplification
        restored_val = config.triton.mask_aware_index_simplification
        return {
            "default_is_bool": isinstance(default_val, bool),
            "default_val": default_val,
            "patched_true": patched_true,
            "restored_val": restored_val,
        }

    # 2. SizeVarAllocator.simplify_with_ranges with lane-local axioms
    def observe_sizevars_axioms():
        sizevars = SizeVarAllocator()
        i = sympy.Symbol("i", integer=True, nonnegative=True)
        r = sympy.Symbol("r", integer=True, nonnegative=True)
        modulus = sympy.Symbol("modulus", integer=True, positive=True)
        base = i + stride * r
        bound = stride * modulus
        ranges = {i: sympy.Integer(stride), r: sympy.Integer(r_range)}

        direct = ModularIndexing(base, 1, bound)
        quotient = ModularIndexing(base, stride, modulus)

        # Plain integer symbols (without nonnegative=True) for captured split-reduction base
        loop = sympy.Symbol("loop", integer=True)
        group = sympy.Symbol("group", integer=True)
        extent = sympy.Symbol("extent", integer=True, positive=True)
        captured_base = loop + group * FloorDiv(
            loop_bound * extent + (group_bound - 1), group_bound
        )
        captured_bound = loop_bound * extent
        captured_ranges = {
            loop: sympy.Integer(loop_bound),
            group: sympy.Integer(group_bound),
        }
        captured_axiom = sympy.Lt(captured_base, captured_bound)
        captured_direct = ModularIndexing(captured_base, 1, captured_bound)
        captured_quot = ModularIndexing(captured_base, loop_bound, extent)

        negative_base = loop - 1
        neg_mod = ModularIndexing(negative_base, 1, captured_bound)

        # Constant-address simplification check (for later TritonKernel.load guard)
        xc = sympy.Symbol("xc", integer=True, nonnegative=True)
        const_expr = ModularIndexing(xc, const_div, 4)
        const_simplified = sizevars.simplify_with_ranges(
            const_expr, {xc: sympy.Integer(xnumel)}, (sympy.Lt(xc, const_div),)
        )

        return {
            "direct_no_axiom_unchanged": sizevars.simplify_with_ranges(direct, ranges) == direct,
            "quotient_no_axiom": sizevars.simplify_with_ranges(quotient, ranges) == ModularIndexing(r, 1, modulus),
            "direct_lt": sizevars.simplify_with_ranges(direct, ranges, (sympy.Lt(base, bound),)) == base,
            "direct_le": sizevars.simplify_with_ranges(direct, ranges, (sympy.Le(base, bound - 1),)) == base,
            "direct_gt": sizevars.simplify_with_ranges(direct, ranges, (sympy.Gt(bound, base),)) == base,
            "direct_ge": sizevars.simplify_with_ranges(direct, ranges, (sympy.Ge(bound - 1, base),)) == base,
            "quotient_lt": sizevars.simplify_with_ranges(quotient, ranges, (sympy.Lt(base, bound),)) == r,
            "unrelated_unchanged": sizevars.simplify_with_ranges(
                direct, ranges, (sympy.Lt(base, stride * (modulus + 1)),)
            ) == direct,
            "false_unchanged": sizevars.simplify_with_ranges(direct, ranges, (sympy.false,)) == direct,
            "conj_false_unchanged": sizevars.simplify_with_ranges(
                direct, ranges, (sympy.Lt(base, bound), sympy.false)
            ) == direct,
            "captured_default_unchanged": sizevars.simplify_with_ranges(
                captured_direct, captured_ranges
            ) == captured_direct,
            "captured_direct_lt": sizevars.simplify_with_ranges(
                captured_direct, captured_ranges, (captured_axiom,)
            ) == captured_base,
            "captured_quot_lt": sizevars.simplify_with_ranges(
                captured_quot, captured_ranges, (captured_axiom,)
            ) == FloorDiv(captured_base, loop_bound),
            "negative_base_unchanged": sizevars.simplify_with_ranges(
                neg_mod, captured_ranges, (sympy.Lt(negative_base, captured_bound),)
            ) == neg_mod,
            "direct_method_supports_axioms": sizevars._simplify_with_ranges(
                direct, ranges, (sympy.Lt(base, bound),)
            ) == base,
            "const_expr_simplifies_to_zero": const_simplified == sympy.Integer(0),
            "const_expr_default_unchanged": sizevars.simplify_with_ranges(
                const_expr, {xc: sympy.Integer(xnumel)}
            ) == const_expr,
        }

    # 3. Memoization cache isolation and cache reuse
    def observe_sizevars_cache():
        index = sympy.Symbol("idx", integer=True, nonnegative=True)
        extent = sympy.Symbol("ext", integer=True, positive=True)
        expr = ModularIndexing(index, 1, extent)
        ranges = {index: sympy.Integer(r_range)}
        axiom = sympy.Lt(index, extent)
        unrelated = sympy.Lt(index, extent + 1)

        # Axiom-first isolation (no mocks)
        sv1 = SizeVarAllocator()
        r_with_axiom = sv1.simplify_with_ranges(expr, ranges, (axiom,))
        r_no_axiom = sv1.simplify_with_ranges(expr, ranges)
        r_unrelated = sv1.simplify_with_ranges(expr, ranges, (unrelated,))

        # Empty-first isolation (no mocks)
        sv2 = SizeVarAllocator()
        e_no_axiom = sv2.simplify_with_ranges(expr, ranges)
        e_with_axiom = sv2.simplify_with_ranges(expr, ranges, (axiom,))

        # Cache hit check
        sv3 = SizeVarAllocator()
        with patch.object(
            sv3,
            "_simplify_with_ranges",
            wraps=sv3._simplify_with_ranges,
        ) as spy:
            first = sv3.simplify_with_ranges(expr, ranges, (axiom,))
            c1 = spy.call_count
            second = sv3.simplify_with_ranges(expr, ranges, (axiom,))
            c2 = spy.call_count

        return {
            "axiom_first_simplified": r_with_axiom == index,
            "axiom_did_not_leak_empty": r_no_axiom == expr,
            "axiom_did_not_leak_unrelated": r_unrelated == expr,
            "empty_first_unchanged": e_no_axiom == expr,
            "empty_did_not_block_axiom": e_with_axiom == index,
            "cache_hit_same_result": first == index and second == index,
            "cache_hit_no_recompute": c2 == c1,
        }

    # 4. End-to-end TritonKernel.load codegen (representation-agnostic!)
    def run_load_case(
        *,
        flag: bool,
        ranges: dict[str, sympy.Expr],
        build_mask_and_index,
        index_dtype: torch.dtype = torch.int32,
        setup_graph=None,
    ) -> str:
        g = make_graph()
        if setup_graph is not None:
            setup_graph(g)
        with (
            V.set_graph_handler(g),
            g.set_current_device(torch.device("cpu")),
            config.patch({"triton.mask_aware_index_simplification": flag}),
        ):
            kernel = make_kernel(ranges, index_dtype=index_dtype)
            with V.set_kernel_handler(kernel):
                mask_var, load_index = build_mask_and_index(g, kernel)
                with kernel.mask_loads(mask_var, value=0.0):
                    kernel.load("arg0_1", load_index)
                return extract_load_line(kernel)

    def observe_triton_loads():
        extent = sympy.Symbol("ks0", integer=True, positive=True)
        out: dict[str, str] = {}

        # A. Basic guarded load: flag off vs flag on across lt/le/gt/ge
        def make_basic(op_name: str, lhs_kind: str = "int32"):
            def _builder(_g, kernel):
                x_sym = kernel.range_trees[0].full_range().symbol()
                bound = extent
                if lhs_kind == "float32":
                    lhs = TritonKernelOverrides.index_expr(x_sym, torch.float32)
                else:
                    lhs = TritonKernelOverrides.index_expr(x_sym, torch.int32)
                if op_name == "lt":
                    mask = make_mask_var(kernel, "lt", (lhs, bound), "m_lt")
                elif op_name == "le":
                    mask = make_mask_var(kernel, "le", (lhs, bound - 1), "m_le")
                elif op_name == "gt":
                    mask = make_mask_var(kernel, "gt", (bound, lhs), "m_gt")
                elif op_name == "ge":
                    mask = make_mask_var(kernel, "ge", (bound - 1, lhs), "m_ge")
                elif op_name == "unrelated":
                    mask = make_mask_var(kernel, "lt", (lhs, bound + 1), "m_unrel")
                elif op_name == "always_false":
                    mask = make_mask_var(kernel, "lt", (lhs, lhs), "m_false")
                elif op_name == "always_true":
                    mask = make_mask_var(kernel, "le", (lhs, lhs), "m_true")
                elif op_name == "bool_bound":
                    mask = make_mask_var(kernel, "lt", (lhs, True), "m_bool")
                elif op_name == "non_int_bound":
                    mask = make_mask_var(kernel, "lt", (lhs, sympy.Rational(1, 2)), "m_rat")
                elif op_name in ("and_", "logical_and"):
                    unrel = make_mask_var(kernel, "lt", (lhs, bound + 1), "m_unrel")
                    valid = make_mask_var(kernel, "lt", (lhs, bound), "m_valid")
                    mask = make_mask_var(kernel, op_name, (unrel, valid), f"m_{op_name}")
                elif op_name == "conj_false":
                    valid = make_mask_var(kernel, "lt", (lhs, bound), "m_valid")
                    false_m = make_mask_var(kernel, "lt", (lhs, lhs), "m_false")
                    mask = make_mask_var(kernel, "logical_and", (valid, false_m), "m_cfalse")
                else:
                    raise ValueError(op_name)
                return mask, ModularIndexing(x_sym, 1, bound)

            return _builder

        base_ranges = {"x": sympy.Integer(xnumel)}
        out["flag_off_lt"] = run_load_case(flag=False, ranges=base_ranges, build_mask_and_index=make_basic("lt"))
        for op in ("lt", "le", "gt", "ge", "and_", "logical_and", "unrelated", "always_false", "always_true", "bool_bound", "non_int_bound", "conj_false"):
            out[f"op_{op}"] = run_load_case(flag=True, ranges=base_ranges, build_mask_and_index=make_basic(op))
        out["float_cast_rejected"] = run_load_case(
            flag=True, ranges=base_ranges, build_mask_and_index=make_basic("lt", lhs_kind="float32")
        )

        # B. Negative base guard (even with lt axiom)
        def make_neg_base(_g, kernel):
            x_sym = kernel.range_trees[0].full_range().symbol()
            neg_expr = x_sym - 1
            lhs = TritonKernelOverrides.index_expr(neg_expr, torch.int32)
            mask = make_mask_var(kernel, "lt", (lhs, extent), "m_neg")
            return mask, ModularIndexing(neg_expr, 1, extent)

        out["neg_base_rejected"] = run_load_case(flag=True, ranges=base_ranges, build_mask_and_index=make_neg_base)

        # C. Quotient elimination: ModularIndexing(r + stride * x, stride, modulus)
        def make_quotient(_g, kernel):
            x_sym = kernel.range_trees[0].full_range().symbol()
            r_sym = kernel.range_trees[1].full_range().symbol()
            base = r_sym + stride * x_sym
            bound = stride * extent
            lhs = TritonKernelOverrides.index_expr(base, torch.int32)
            mask = make_mask_var(kernel, "lt", (lhs, bound), "m_quot")
            return mask, ModularIndexing(base, stride, extent)

        quot_ranges = {"x": sympy.Integer(r_range), "r0_": sympy.Integer(stride)}
        out["quotient_flag_off"] = run_load_case(flag=False, ranges=quot_ranges, build_mask_and_index=make_quotient)
        out["quotient_flag_on"] = run_load_case(flag=True, ranges=quot_ranges, build_mask_and_index=make_quotient)

        # D. Precomputed-size replacement restoration (exact split-reduction provenance case)
        precomp_extent = sympy.Symbol("ks1", integer=True, positive=True)
        precomp_expr = FloorDiv(
            loop_bound * precomp_extent + (group_bound - 1), group_bound
        )
        ps0 = sympy_index_symbol_with_prefix(SymT.PRECOMPUTED_SIZE, 0)

        def setup_precomp(g: GraphLowering):
            g.sizevars.precomputed_replacements[precomp_expr] = ps0
            g.sizevars.inv_precomputed_replacements[ps0] = precomp_expr

        def make_precomp(_g, kernel):
            x_sym = kernel.range_trees[0].full_range().symbol()
            r_sym = kernel.range_trees[1].full_range().symbol()
            # Mask uses precomputed ps0 form; load index uses un-substituted symbolic form!
            lhs = TritonKernelOverrides.index_expr(r_sym + x_sym * ps0, torch.int32)
            bound = loop_bound * precomp_extent
            mask = make_mask_var(kernel, "lt", (lhs, bound), "m_precomp")
            raw_base = r_sym + x_sym * precomp_expr
            return mask, ModularIndexing(raw_base, 1, bound)

        precomp_ranges = {
            "x": sympy.Integer(group_bound),
            "r0_": sympy.Integer(loop_bound),
        }
        out["precomp_flag_off"] = run_load_case(
            flag=False, ranges=precomp_ranges, build_mask_and_index=make_precomp, setup_graph=setup_precomp
        )
        out["precomp_flag_on"] = run_load_case(
            flag=True, ranges=precomp_ranges, build_mask_and_index=make_precomp, setup_graph=setup_precomp
        )

        # E. Lossless vs lossy int64 -> int32 narrowing via kernel iteration ranges
        def make_narrowing(offset: int):
            def _builder(_g, kernel):
                x_sym = kernel.range_trees[0].full_range().symbol()
                expr = x_sym + offset
                kernel._index_dtype = torch.int64
                narrowed = TritonKernelOverrides.value_expr(expr, torch.int32)
                mask = make_mask_var(kernel, "lt", (narrowed, extent), "m_narrow")
                return mask, ModularIndexing(expr, 1, extent)

            return _builder

        out["narrow_in_range"] = run_load_case(
            flag=True, ranges=base_ranges, build_mask_and_index=make_narrowing(0), index_dtype=torch.int64
        )
        out["narrow_boundary_ok"] = run_load_case(
            flag=True,
            ranges=base_ranges,
            build_mask_and_index=make_narrowing(2**31 - xnumel),
            index_dtype=torch.int64,
        )
        out["narrow_boundary_overflow"] = run_load_case(
            flag=True,
            ranges=base_ranges,
            build_mask_and_index=make_narrowing(2**31 - xnumel + 1),
            index_dtype=torch.int64,
        )
        out["narrow_out_of_range"] = run_load_case(
            flag=True,
            ranges=base_ranges,
            build_mask_and_index=make_narrowing(2**31),
            index_dtype=torch.int64,
        )

        # F. Mask-derived constant address guard (must NOT emit unmasked constant load!)
        def make_const_addr(_g, kernel):
            x_sym = kernel.range_trees[0].full_range().symbol()
            lhs = TritonKernelOverrides.index_expr(x_sym, torch.int32)
            mask = make_mask_var(kernel, "lt", (lhs, const_div), "m_const")
            return mask, ModularIndexing(x_sym, const_div, 4)

        out["const_addr_guarded"] = run_load_case(
            flag=True, ranges=base_ranges, build_mask_and_index=make_const_addr
        )

        return out

    obs["config_flag"] = run_safe(observe_config_flag)
    obs["sizevars_axioms"] = run_safe(observe_sizevars_axioms)
    obs["sizevars_cache"] = run_safe(observe_sizevars_cache)
    obs["triton_loads"] = run_safe(observe_triton_loads)

    output_path.write_text(json.dumps(obs, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
