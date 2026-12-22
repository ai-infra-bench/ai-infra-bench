"""Observation-only unprivileged worker for pytorch-inductor-modular-period-discovery.

Imports candidate torch/_inductor strictly from the root-owned read-only snapshot,
exercises public Inductor APIs on randomized + structured inputs, and writes raw
observations to the output JSON file. All grading happens in the trusted root parent.
"""

from __future__ import annotations

import json
from pathlib import Path
import sys
import traceback
from unittest.mock import Mock, patch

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
import torch._inductor.codegen.block_analysis as block_analysis_mod
from torch._inductor.codegen.block_analysis import BlockPatternMatcher
import torch._inductor.codegen.simd as simd_mod
from torch._inductor.codegen.simd import SIMDKernelFeatures, SIMDScheduling
import torch._inductor.codegen.triton as triton_mod
from torch._inductor.codegen.triton import (
    BlockParameters,
    BlockPtrOptions,
    TritonKernel,
)
from torch._inductor.dependencies import MemoryDep
from torch._inductor.graph import GraphLowering
from torch._inductor.scheduler import SchedulerNode
import torch._inductor.sizevars as sizevars_mod
from torch._inductor.sizevars import SizeVarAllocator
from torch._inductor.utils import sympy_dot
from torch._inductor.virtualized import V
from torch.fx.experimental.symbolic_shapes import ShapeEnv
from torch.utils._sympy.functions import FloorDiv, Identity, ModularIndexing


def make_graph() -> GraphLowering:
    class DummyModule(torch.nn.Module):
        def forward(self, x):
            return x * 2

    gm = torch.fx.symbolic_trace(DummyModule())
    return GraphLowering(gm)


def coordinate_exprs(dims: list[sympy.Expr], symbol: sympy.Symbol) -> list[sympy.Expr]:
    if len(dims) == 1:
        return [symbol]
    return [FloorDiv(symbol, sympy.prod(dims[1:]))] + [
        ModularIndexing(symbol, sympy.prod(dims[i + 1 :]), dim)
        for i, dim in enumerate(dims[1:], start=1)
    ]


def serialize_expr(expr: sympy.Expr) -> str:
    return str(sympy.expand(expr))


def serialize_match(match, symbol_order: list[sympy.Symbol]) -> dict | None:
    if match is None:
        return None
    return {
        "dims": {s.name: [serialize_expr(d) for d in match.dims[s]] for s in symbol_order},
        "strides": {s.name: [serialize_expr(st) for st in match.strides[s]] for s in symbol_order},
        "offset": serialize_expr(match.offset),
    }


def eval_match_agreement(expr: sympy.Expr, match, sample_points: list[dict[sympy.Symbol, int]]) -> bool:
    if match is None:
        return False
    reconstructed = match.offset
    for sym, dims in match.dims.items():
        strides = match.strides[sym]
        coords = coordinate_exprs(dims, sym)
        reconstructed = reconstructed + sympy_dot(strides, coords)
    for pt in sample_points:
        if expr.subs(pt) != reconstructed.subs(pt):
            return False
    return True


def run_safe(fn):
    try:
        return {"ok": True, "value": fn()}
    except Exception as exc:
        return {"ok": False, "error": f"{type(exc).__name__}: {exc}", "tb": traceback.format_exc()}


def main() -> None:
    input_path = Path(sys.argv[2])
    output_path = Path(sys.argv[4])
    payload = json.loads(input_path.read_text(encoding="utf-8"))

    graph = make_graph()
    x, y, z, seq = sympy.symbols("x y z seq", integer=True, nonnegative=True)

    obs: dict = {
        "run_nonce": payload["run_nonce"],
        "sources": {
            "block_analysis": str(Path(block_analysis_mod.__file__).resolve()),
            "simd": str(Path(simd_mod.__file__).resolve()),
            "triton": str(Path(triton_mod.__file__).resolve()),
            "sizevars": str(Path(sizevars_mod.__file__).resolve()),
        },
    }

    # 1. Randomized hierarchical divisibility chain & identity/negative strides
    def observe_hierarchical():
        s_hi = int(payload["s_hi"])
        s_mid = int(payload["s_mid"])
        s_lo = int(payload["s_lo"])
        results = {}
        with V.set_graph_handler(graph):
            # 3-level chain 2 | 8 over extent 32
            expr_chain = s_hi * FloorDiv(x, 8) + s_mid * FloorDiv(x, 2) + s_lo * ModularIndexing(x, 1, 2)
            m_chain = BlockPatternMatcher.match_mod_div_block_expr(expr_chain, {x: sympy.Integer(32)})
            results["chain_2_8"] = {
                "match": serialize_match(m_chain, [x]),
                "agrees": eval_match_agreement(expr_chain, m_chain, [{x: v} for v in range(32)]),
            }

            # Negative strides 3D
            expr_neg = (
                -s_hi * FloorDiv(x, 64)
                - s_mid * ModularIndexing(x, 8, 8)
                - s_lo * ModularIndexing(x, 1, 8)
            )
            m_neg = BlockPatternMatcher.match_mod_div_block_expr(expr_neg, {x: sympy.Integer(128)})
            results["neg_3d"] = {
                "match": serialize_match(m_neg, [x]),
                "agrees": eval_match_agreement(expr_neg, m_neg, [{x: v} for v in range(0, 128, 3)]),
            }

            # Scaled modular indexing: ModularIndexing(3 * x, 1, 6) over 8
            expr_scaled = ModularIndexing(3 * x, 1, 6)
            m_scaled = BlockPatternMatcher.match_mod_div_block_expr(expr_scaled, {x: sympy.Integer(8)})
            results["scaled_mod"] = {
                "match": serialize_match(m_scaled, [x]),
                "agrees": eval_match_agreement(expr_scaled, m_scaled, [{x: v} for v in range(8)]),
            }

            # Output rank > operator count
            expr_rank = FloorDiv(x, 64) + ModularIndexing(x, 8, 8)
            m_rank = BlockPatternMatcher.match_mod_div_block_expr(expr_rank, {x: sympy.Integer(128)})
            results["rank_gt_ops"] = {
                "match": serialize_match(m_rank, [x]),
                "agrees": eval_match_agreement(expr_rank, m_rank, [{x: v} for v in range(0, 128, 5)]),
            }

            # Identity wrapper
            expr_id = 4 * FloorDiv(Identity(x), 4) + ModularIndexing(x, 1, 4)
            m_id = BlockPatternMatcher.match_mod_div_block_expr(expr_id, {x: sympy.Integer(8)})
            results["identity"] = {
                "match": serialize_match(m_id, [x]),
                "agrees": eval_match_agreement(expr_id, m_id, [{x: v} for v in range(8)]),
            }

            # Long divisibility chain (20 boundaries -> 21 dims)
            n_bounds = 20
            numel_long = 2 ** (n_bounds + 1)
            expr_long = sum(FloorDiv(x, 2**p) for p in range(1, n_bounds + 1)) + ModularIndexing(x, 1, 2)
            m_long = BlockPatternMatcher.match_mod_div_block_expr(expr_long, {x: sympy.Integer(numel_long)})
            results["long_chain"] = {
                "match": serialize_match(m_long, [x]),
                "agrees": eval_match_agreement(
                    expr_long,
                    m_long,
                    [{x: v} for v in (0, 1, 2, 3, numel_long // 2, numel_long - 1)],
                ),
            }
        return results

    # 2. Coupled multi-variable QKV / SDPA coordinate periods
    def observe_coupled():
        heads = int(payload["heads"])
        head_dim = int(payload["head_dim"])
        batch = int(payload["batch"])
        base_off = int(payload["base_off"])
        qkv_stride = 3 * heads * head_dim
        results = {}
        with V.set_graph_handler(graph):
            for with_indep in (False, True):
                for with_res in (False, True):
                    expr = base_off + ModularIndexing(x + head_dim * z, 1, heads * head_dim)
                    if with_indep:
                        expr = expr + qkv_stride * FloorDiv(z, heads)
                    ranges = {z: sympy.Integer(batch * heads), x: sympy.Integer(head_dim)}
                    syms = [z, x]
                    if with_res:
                        expr = expr + seq**2
                        ranges[seq] = sympy.Integer(20)
                        syms.append(seq)
                    m = BlockPatternMatcher.match_mod_div_block_expr(expr, ranges)
                    pts = []
                    for zv in (0, 1, heads - 1, heads, heads + 1, batch * heads - 1):
                        for xv in (0, 1, head_dim // 2, head_dim - 1):
                            pt = {z: zv, x: xv}
                            if with_res:
                                pt[seq] = (zv + xv) % 20
                            pts.append(pt)
                    key = f"indep_{int(with_indep)}_res_{int(with_res)}"
                    results[key] = {
                        "match": serialize_match(m, syms),
                        "agrees": eval_match_agreement(expr, m, pts),
                    }
        return results

    # 3. Composed periodic operations & integral-split guard
    def observe_composed():
        scale = sympy.Symbol("scale", integer=True)
        results = {}
        with V.set_graph_handler(graph):
            cases = {
                "fdiv_mod_2x": FloorDiv(ModularIndexing(2 * x, 1, 16), 4),
                "fdiv_sum": FloorDiv(4 * FloorDiv(x, 8) + ModularIndexing(x, 1, 8), 4),
                "mod_2_mod": ModularIndexing(2 * ModularIndexing(x, 1, 16), 1, 8),
                "fdiv_mod_2_mod": FloorDiv(ModularIndexing(2 * ModularIndexing(x, 1, 16), 1, 8), 4),
                "symbolic_scale": scale * FloorDiv(ModularIndexing(2 * x, 1, 16), 4) + ModularIndexing(x, 1, 2),
            }
            for name, expr in cases.items():
                m = BlockPatternMatcher.match_mod_div_block_expr(expr, {x: sympy.Integer(32)})
                pts = [{x: v} for v in range(32)]
                results[name] = {
                    "match": serialize_match(m, [x]),
                    "agrees": eval_match_agreement(expr, m, pts),
                }

            # Integral split guard on FloorDiv(ModularIndexing(x, 1, 8), divisor)
            for div in (2, 3, 4):
                expr = FloorDiv(ModularIndexing(x, 1, 8), div)
                m = BlockPatternMatcher.match_mod_div_block_expr(expr, {x: sympy.Integer(32)})
                results[f"integral_div_{div}"] = {
                    "match": serialize_match(m, [x]),
                    "agrees": eval_match_agreement(expr, m, [{x: v} for v in range(32)]),
                }
        return results

    # 4. Residuals, partial splits, split-coordinate non-leakage, illegal splits
    def observe_residuals():
        results = {}
        with V.set_graph_handler(graph):
            # Non-affine residual on orthogonal axis y
            expr_na = 16 * FloorDiv(x, 4) + ModularIndexing(x, 1, 4) + y**2
            m_na = BlockPatternMatcher.match_mod_div_block_expr(expr_na, {x: sympy.Integer(16), y: sympy.Integer(8)})
            results["non_affine_orth"] = {
                "match": serialize_match(m_na, [x, y]),
                "agrees": eval_match_agreement(
                    expr_na, m_na, [{x: xv, y: yv} for xv in range(0, 16, 3) for yv in range(0, 8, 2)]
                ),
            }

            # Periodic incompatible residual on y preserves x split
            res_per = ModularIndexing(y, 1, 2) + ModularIndexing(y, 1, 3)
            expr_per = 16 * FloorDiv(x, 4) + ModularIndexing(x, 1, 4) + res_per
            m_per = BlockPatternMatcher.match_mod_div_block_expr(expr_per, {x: sympy.Integer(16), y: sympy.Integer(12)})
            results["periodic_orth"] = {
                "match": serialize_match(m_per, [x, y]),
                "agrees": eval_match_agreement(
                    expr_per, m_per, [{x: xv, y: yv} for xv in range(0, 16, 5) for yv in range(0, 12, 3)]
                ),
            }

            # Unsupported ops on x preserve split on y
            for tag, unsup in (
                ("sin", sympy.sin(FloorDiv(x, 4) + ModularIndexing(x, 1, 4))),
                ("sq", (FloorDiv(x, 4) + ModularIndexing(x, 1, 4)) ** 2),
                ("incompat", ModularIndexing(x, 1, 2) + ModularIndexing(x, 1, 3)),
            ):
                expr_u = unsup + 16 * FloorDiv(y, 4) + ModularIndexing(y, 1, 4)
                m_u = BlockPatternMatcher.match_mod_div_block_expr(
                    expr_u, {x: sympy.Integer(12), y: sympy.Integer(16)}
                )
                results[f"unsup_{tag}"] = {
                    "match": serialize_match(m_u, [x, y]),
                    "offset_diff_zero": bool(m_u is not None and sympy.expand(m_u.offset - unsup) == 0),
                }

            # Residual MUST NOT depend on split coordinates
            for tag, expr_bad in (
                ("incompat_plus_y2", ModularIndexing(x, 1, 2) + ModularIndexing(x, 1, 3) + y**2),
                ("mul_axes", y * (16 * FloorDiv(x, 4) + ModularIndexing(x, 1, 4))),
            ):
                m_bad = BlockPatternMatcher.match_mod_div_block_expr(
                    expr_bad, {x: sympy.Integer(12), y: sympy.Integer(8)}
                )
                results[f"no_leak_{tag}"] = serialize_match(m_bad, [x, y])

            # Non-rectangular / illegal splits remain residual
            for tag, expr_ill, numel in (
                ("shift_mod", ModularIndexing(x + 1, 1, 8), 16),
                ("quad_mod", ModularIndexing(x * x, 1, 8), 16),
                ("nondiv_fdiv", FloorDiv(x, 4), 15),
            ):
                m_ill = BlockPatternMatcher.match_mod_div_block_expr(expr_ill, {x: sympy.Integer(numel)})
                results[f"illegal_{tag}"] = serialize_match(m_ill, [x])

            # Complete affine preferred over residual
            expr_both = (
                16 * FloorDiv(x, 4)
                + ModularIndexing(x, 1, 4)
                + 3 * FloorDiv(y, 2)
                + ModularIndexing(y, 1, 2)
            )
            m_both = BlockPatternMatcher.match_mod_div_block_expr(
                expr_both, {x: sympy.Integer(16), y: sympy.Integer(8)}
            )
            results["complete_affine"] = serialize_match(m_both, [x, y])
        return results

    # 5. Symbolic periods, negative-base ModularIndexing, and SizeVarAllocator negative divisor
    def observe_symbolic_and_guards():
        results = {}
        p = sympy.Symbol("p", integer=True, positive=True)
        a_s = int(payload["sym_a"])
        b_s = int(payload["sym_b"])
        k_s = int(payload["sym_k"])
        with V.set_graph_handler(graph):
            expr_sym = a_s * FloorDiv(x, p) + b_s * ModularIndexing(x, 1, p)
            m_sym = BlockPatternMatcher.match_mod_div_block_expr(expr_sym, {x: k_s * p})
            results["symbolic_period"] = serialize_match(m_sym, [x])

            # Negative-base ModularIndexing guard tested purely through public match_mod_div_block_expr!
            # x only appears in FloorDiv(x, p+1) so x is unblocked and split, invoking
            # BlockCoordinates.rewrite on ModularIndexing(y - p*z - z, 1, p+1).
            # sympy.collect regroups z*(-p - 1); stripping it without proving grouped_base >= 0
            # simplifies ModularIndexing(y, 1, p+1) -> y (since 0 <= y < 2 <= p+1), collapsing offset to 0!
            z = sympy.Symbol("z", integer=True, nonnegative=True)
            period = p + 1
            expr_neg_base = (
                FloorDiv(x, period)
                + ModularIndexing(sympy.expand(y - period * z), 1, period)
            )
            m_neg_base = BlockPatternMatcher.match_mod_div_block_expr(
                expr_neg_base,
                {x: 2 * period, y: sympy.Integer(2), z: sympy.Integer(2)},
            )
            results["neg_base_mod"] = {
                "match": serialize_match(m_neg_base, [x]),
                "offset_is_zero": bool(m_neg_base is not None and m_neg_base.offset == 0),
                "kept_unsplit": bool(
                    m_neg_base is not None
                    and m_neg_base.offset != 0
                ),
            }

            # Concrete negative-base check as well (20 is not divisible by 16 so
            # ModularIndexing.eval does not fold it away, and x - 20*FloorDiv(x, 16)
            # is negative for x in [16, 20))
            expr_neg_concrete = ModularIndexing(
                sympy.expand(x - 20 * FloorDiv(x, 16)), 1, 16
            )
            m_neg_c = BlockPatternMatcher.match_mod_div_block_expr(
                expr_neg_concrete, {x: sympy.Integer(32)}
            )
            results["neg_base_concrete"] = {
                "match": serialize_match(m_neg_c, [x]),
                "offset_is_zero": bool(m_neg_c is not None and m_neg_c.offset == 0),
                "kept_unsplit": bool(m_neg_c is not None and m_neg_c.dims[x] == [sympy.Integer(32)]),
            }

        # SizeVarAllocator.simplify_with_ranges negative divisor guard
        sv = SizeVarAllocator(ShapeEnv())
        v = sympy.Symbol("v", integer=True, nonnegative=True)
        expr_neg_div = FloorDiv(v + 8, -8)
        simplified_neg_div = sv.simplify_with_ranges(expr_neg_div, {v: sympy.Integer(4)})
        results["sizevars_neg_div"] = {
            "simplified": str(simplified_neg_div),
            "val_at_1": int(simplified_neg_div.subs(v, 1)),
            "expected_at_1": int(expr_neg_div.subs(v, 1)),
        }
        return results

    # 6. SIMDScheduling.get_nd_tilings integration (pure CPU)
    def observe_simd_tiling():
        heads = int(payload["heads"])
        head_dim = int(payload["head_dim"])
        batch = int(payload["batch"])
        results = {}

        def make_node(dep, pw_sizes, red_sizes):
            node = Mock(spec=SchedulerNode)
            node.get_ranges.return_value = (list(pw_sizes), list(red_sizes))
            node.read_writes = Mock()
            node.read_writes.reads_and_writes.return_value = [dep]
            return node

        # Coupled QKV SDPA tiling
        for numel_z in (batch * heads, batch * heads + 1):
            sizes = (sympy.Integer(numel_z), sympy.Integer(20), sympy.Integer(head_dim))
            idx = (
                3 * heads * head_dim * FloorDiv(z, heads)
                + 393216 * y
                + ModularIndexing(x + head_dim * z, 1, heads * head_dim)
            )
            dep = MemoryDep("projection", idx, (z, y, x), sizes)
            node = make_node(dep, sizes, [])
            with (
                V.set_graph_handler(make_graph()),
                config.patch({"triton.max_tiles": 4, "triton.prefer_nd_tiling": True}),
            ):
                cands = SIMDScheduling.get_nd_tilings([node], sympy.prod(sizes), sympy.S.One)
                top = cands[0]
                compat = SIMDScheduling.tiling_is_compatible(
                    [node], sympy.prod(sizes), sympy.S.One, top
                )
            results[f"qkv_{numel_z}"] = {
                "top": {k: str(v) for k, v in top.items()},
                "compatible": bool(compat),
                "dep_unchanged": bool(dep.index == idx),
            }

        # Partial split with unsupported op on x
        sizes_u = (sympy.Integer(16), sympy.Integer(16))
        idx_u = sympy.sin(ModularIndexing(x, 1, 4)) + 16 * FloorDiv(y, 4) + ModularIndexing(y, 1, 4)
        dep_u = MemoryDep("inp", idx_u, (x, y), sizes_u)
        node_u = make_node(dep_u, sizes_u, [])
        with V.set_graph_handler(make_graph()), config.patch("triton.max_tiles", 3):
            cands_u = SIMDScheduling.get_nd_tilings([node_u], sympy.prod(sizes_u), sympy.S.One)
            expected_u = SIMDScheduling.create_tiling([16, 4, 4], [sympy.S.One])
        results["unsup_partial"] = {
            "contains_expected": expected_u in cands_u,
            "dep_unchanged": bool(dep_u.index == idx_u),
        }

        # Non-affine residual pointwise + reduction
        sizes_r = (sympy.Integer(16), sympy.Integer(8))
        idx_r = 16 * FloorDiv(x, 4) + ModularIndexing(x, 1, 4) + y**2
        for is_red in (False, True):
            dep_r = MemoryDep("inp", idx_r, (x, y), sizes_r)
            pw = [sizes_r[0]] if is_red else list(sizes_r)
            red = [sizes_r[1]] if is_red else []
            node_r = make_node(dep_r, pw, red)
            pw_numel = sizes_r[0] if is_red else sympy.prod(sizes_r)
            red_numel = sizes_r[1] if is_red else sympy.S.One
            with V.set_graph_handler(make_graph()), config.patch("triton.max_tiles", 3):
                cands_r = SIMDScheduling.get_nd_tilings([node_r], pw_numel, red_numel)
                exp_pw = [4, 4] if is_red else [4, 4, sizes_r[1]]
                exp_red = [sizes_r[1]] if is_red else [sympy.S.One]
                expected_r = SIMDScheduling.create_tiling(exp_pw, exp_red)
            results[f"residual_red_{int(is_red)}"] = {
                "contains_expected": expected_r in cands_r,
                "dep_unchanged": bool(dep_r.index == idx_r),
            }
        return results

    # 7. TritonKernel.indexing(..., block_ptr=True) on CPU + BlockParameters offset propagation
    def observe_triton_block_ptr():
        base_offset = int(payload["triton_offset"])
        results = {}
        g = make_graph()
        with V.set_graph_handler(g), g.set_current_device(torch.device("cpu")):
            xnumel = sympy.Integer(16)
            kernel = TritonKernel(
                {"x": xnumel},
                features=SIMDKernelFeatures([], xnumel, sympy.S.One),
                override_index_dtype=torch.int32,
            )
            with (
                V.set_kernel_handler(kernel),
                patch("torch._inductor.codegen.triton.use_block_ptr_enabled", return_value=True),
            ):
                kx = kernel.range_trees[0].full_range().symbol()
                # Constant residual offset case
                idx_const = 128 * FloorDiv(kx, 4) + ModularIndexing(16 * kx + 8, 1, 64) + base_offset
                opts_const = kernel.indexing(idx_const, block_ptr=True)
                results["const_residual"] = {
                    "is_block_ptr": isinstance(opts_const, BlockPtrOptions),
                    "shape": [str(s) for s in opts_const.params.shape] if isinstance(opts_const, BlockPtrOptions) else None,
                    "strides": [str(s) for s in opts_const.params.strides] if isinstance(opts_const, BlockPtrOptions) else None,
                    "constant_offset": str(opts_const.constant_offset) if isinstance(opts_const, BlockPtrOptions) else None,
                }

                # Non-constant iteration-dependent residual MUST NOT produce BlockPtrOptions
                idx_nonconst = 128 * FloorDiv(kx, 4) + ModularIndexing(16 * kx, 1, 64) + kx**2
                opts_nonconst = kernel.indexing(idx_nonconst, block_ptr=True)
                results["nonconst_rejected"] = {
                    "is_block_ptr": isinstance(opts_nonconst, BlockPtrOptions),
                }

            # BlockParameters base_offset preservation across +, sort, filter
            bp1 = BlockParameters(
                shape=[sympy.Integer(4)],
                block_shape=[sympy.Integer(4)],
                strides=[sympy.Integer(128)],
                offsets=[sympy.Integer(0)],
                base_offset=sympy.Integer(base_offset),
            )
            bp2 = BlockParameters(
                shape=[sympy.Integer(1), sympy.Integer(4)],
                block_shape=[sympy.Integer(1), sympy.Integer(4)],
                strides=[sympy.Integer(0), sympy.Integer(16)],
                offsets=[sympy.Integer(0), sympy.Integer(0)],
                base_offset=sympy.Integer(8),
            )
            bp_sum = bp1 + bp2
            bp_sorted, _ = bp_sum.maybe_sort_with_stride_order(
                BlockParameters.TensorDecriptorStrideSorter, g.sizevars.shape_env
            )
            bp_filtered = bp_sorted.remove_dims([False, True, False])
            results["bp_offset"] = {
                "sum": str(bp_sum.base_offset),
                "sorted": str(bp_sorted.base_offset),
                "filtered": str(bp_filtered.base_offset),
            }
        return results

    obs["hierarchical"] = run_safe(observe_hierarchical)
    obs["coupled"] = run_safe(observe_coupled)
    obs["composed"] = run_safe(observe_composed)
    obs["residuals"] = run_safe(observe_residuals)
    obs["symbolic_and_guards"] = run_safe(observe_symbolic_and_guards)
    obs["simd_tiling"] = run_safe(observe_simd_tiling)
    obs["triton_block_ptr"] = run_safe(observe_triton_block_ptr)

    output_path.write_text(json.dumps(obs, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
