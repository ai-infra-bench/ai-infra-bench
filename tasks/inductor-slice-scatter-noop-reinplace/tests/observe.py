"""Observation-only unprivileged worker for inductor-slice-scatter-noop-reinplace.

Imports candidate torch._inductor strictly from the root-owned read-only snapshot,
exercises public Inductor APIs (torch.compile, count_numel via metrics, post-grad
FX graph capture, reinplace_inplaceable_ops, and should_reinplace_scatter) on
randomized inputs supplied by the trusted root parent, and writes raw observations
JSON. All pass/fail grading happens in root.
"""

from __future__ import annotations

import json
from pathlib import Path
import sys
import traceback

import torch

# Ensure candidate torch/_inductor loads strictly from the read-only snapshot.
for mod_name in list(sys.modules):
    if mod_name == "torch._inductor" or mod_name.startswith("torch._inductor."):
        del sys.modules[mod_name]

snap_torch = Path(sys.path[-1]).resolve()
torch.__path__.insert(0, str(snap_torch))

from functorch import make_fx
from torch import Tensor
from torch._dispatch.python import enable_python_dispatcher
from torch._higher_order_ops.auto_functionalize import (
    auto_functionalized,
    auto_functionalized_v2,
)
from torch._inductor import config as inductor_config
from torch._inductor import metrics
from torch._inductor.compile_fx import compile_fx, compile_fx_inner
import torch._inductor.fx_passes.post_grad as post_grad_mod
import torch._inductor.fx_passes.reinplace as reinplace_mod
from torch._inductor.fx_passes.reinplace import (
    canonicalize_view_scatter_ops,
    reinplace_inplaceable_ops,
    should_reinplace_scatter,
)
from torch._inductor.fx_utils import FakeTensorUpdater
from torch.testing._internal.logging_utils import logs_to_string

aten = torch.ops.aten

# Enable inductor_metrics collection for count_numel measurements.
torch._logging.set_logs(inductor_metrics=True)


@torch.library.custom_op("_verify_203888::sin_out", mutates_args={"result"})
def sin_out(x: Tensor, result: Tensor) -> None:
    result.copy_(x.sin())


@sin_out.register_fake
def _(x: Tensor, result: Tensor) -> None:
    return None


@torch.library.custom_op("_verify_203888::sin_and_return_cos", mutates_args={"out"})
def sin_and_return_cos(x: Tensor, out: Tensor) -> Tensor:
    out.copy_(x.sin())
    return x.cos()


@sin_and_return_cos.register_fake
def _(x: Tensor, out: Tensor) -> Tensor:
    return torch.empty_like(x)


@torch.library.custom_op(
    "_verify_203888::write3_views", mutates_args={"b", "c", "d"}
)
def write3_views(x: Tensor, b: Tensor, c: Tensor, d: Tensor) -> None:
    b.copy_(x)
    c.copy_(x + 1)
    d.copy_(x + 2)


@write3_views.register_fake
def _(x: Tensor, b: Tensor, c: Tensor, d: Tensor) -> None:
    return None


def _unfusible(x: Tensor) -> Tensor:
    return aten._lazy_clone(x)


def _compile_but_use_eager(gm, example_inputs):
    def inner_compile(gm, *args, **kwargs):
        compile_fx_inner(gm, *args, **kwargs)
        return gm

    return compile_fx(gm, example_inputs, inner_compile=inner_compile)


def _measure_numel(fn, *args) -> int:
    torch._dynamo.reset()
    metrics.reset()
    torch.compile(fn, backend=_compile_but_use_eager)(*args)
    return int(metrics.num_bytes_accessed // 4)


def _count_post_grad_scatters(graphs: str) -> int:
    # Restrict to sections after "AFTER POST GRAD" and ignore comment/traceback lines
    # (FX print_readable includes `# File: ..., code: ...` lines containing source text).
    import re

    pat = re.compile(r"=\s*(?:torch\.ops\.)?aten\.slice_scatter\b")
    count = 0
    for section in graphs.split("AFTER POST GRAD")[1:]:
        for line in section.splitlines():
            stripped = line.lstrip()
            if stripped.startswith("#"):
                continue
            if pat.search(stripped):
                count += 1
    return count


def _compile_and_capture(fn, *args, enable_af_v2: bool = False, dynamic: bool = False):
    expected = fn(*[a.clone() if isinstance(a, Tensor) else a for a in args])
    log_stream, ctx = logs_to_string(
        "torch._inductor.compile_fx", "post_grad_graphs"
    )
    torch._dynamo.reset()
    compiled_args = [a.clone() if isinstance(a, Tensor) else a for a in args]
    with inductor_config.patch(enable_auto_functionalized_v2=enable_af_v2), ctx():
        compiled_fn = torch.compile(fn, dynamic=dynamic)
        actual = compiled_fn(*compiled_args)
    graphs = log_stream.getvalue()
    diff = float((actual - expected).abs().max().item()) if expected.numel() > 0 else 0.0
    return {
        "numel_expected": int(expected.numel()),
        "max_abs_diff": diff,
        "has_after_post_grad": "AFTER POST GRAD" in graphs,
        "scatter_count": _count_post_grad_scatters(graphs),
        "actual": actual,
        "expected": expected,
    }


def _count_fx_ops(graph: torch.fx.Graph) -> dict[str, int]:
    scatters = sum(
        1
        for n in graph.nodes
        if n.op == "call_function"
        and n.target in (aten.slice_scatter.default, aten.slice_scatter)
    )
    copies = sum(
        1
        for n in graph.nodes
        if n.op == "call_function" and n.target is aten.copy_.default
    )
    return {"scatters": scatters, "copies": copies}


def _run_noop_perf(p: dict) -> dict:
    gen = torch.Generator(device="cpu").manual_seed(int(p["seed"]))
    R = int(p["rows"])
    C = int(p["cols"])
    s = int(p["start"])
    e = int(p["end"])
    tail = int(p["tail"])
    a = torch.randn((R, C), dtype=torch.float32, generator=gen)

    cases = {
        "same_interior": lambda x: _unfusible(
            aten.slice_scatter(x, aten.slice(x, 1, s, e), 1, s, e)
        ),
        "same_tail": lambda x: _unfusible(
            aten.slice_scatter(x, x[:, (C - tail) :], 1, C - tail)
        ),
        "same_negative_tail": lambda x: _unfusible(
            aten.slice_scatter(x, x[:, -tail:], 1, -tail)
        ),
        "same_negative_mixed_clamped": lambda x: _unfusible(
            aten.slice_scatter(x, aten.slice(x, -1, -tail, C + 5), 1, C - tail, None)
        ),
        "same_oob_end": lambda x: _unfusible(
            aten.slice_scatter(x, aten.slice(x, 1, s, C + 9), 1, s, C + 3)
        ),
        "same_neg_oob_start": lambda x: _unfusible(
            aten.slice_scatter(x, aten.slice(x, 1, -(C + 7), e), 1, 0, e)
        ),
        "split_with_sizes_same": lambda x: _unfusible(
            aten.slice_scatter(
                x, aten.split_with_sizes(x, [s, e - s, C - e], 1)[1], 1, s, e
            )
        ),
    }

    out = {"expected_numel": 2 * R * C, "unopt_numel": 4 * R * C}
    for name, fn in cases.items():
        cap = _compile_and_capture(fn, a)
        numel = _measure_numel(fn, a)
        out[name] = {
            "numel": numel,
            "max_abs_diff": cap["max_abs_diff"],
            "has_after_post_grad": cap["has_after_post_grad"],
            "scatter_count": cap["scatter_count"],
        }
    return out


def _run_noop_soundness(p: dict) -> dict:
    gen = torch.Generator(device="cpu").manual_seed(int(p["seed"]) + 101)
    R = int(p["rows"])
    C = int(p["cols"])
    width = int(p["width"])
    s1 = int(p["start"])
    s2 = 0 if s1 >= width else s1 + 1
    e1 = s1 + width
    e2 = s2 + width
    tail = int(p["tail"])
    a = torch.randn((R, C), dtype=torch.float32, generator=gen)
    other = torch.randn((R, C), dtype=torch.float32, generator=gen)

    # Ensure C is even for step-2 test.
    C_even = C if C % 2 == 0 else C + 1
    a_even = torch.randn((R, C_even), dtype=torch.float32, generator=gen)

    def diff_slice(x):
        return _unfusible(aten.slice_scatter(x, aten.slice(x, 1, s1, e1), 1, s2, e2))

    def step2_same(x):
        return _unfusible(
            aten.slice_scatter(x, aten.slice(x, 1, 0, C_even, 2), 1, 0, C_even, 2)
        )

    def step2_vs_step1_same_shape(x):
        src = aten.slice(x, 1, 0, C_even, 2)
        return _unfusible(aten.slice_scatter(x, src, 1, 0, C_even // 2, 1))

    diff_cap = _compile_and_capture(diff_slice, a)
    diff_numel = _measure_numel(diff_slice, a)

    step2_cap = _compile_and_capture(step2_same, a_even)
    step2_numel = _measure_numel(step2_same, a_even)

    step_mismatch_cap = _compile_and_capture(step2_vs_step1_same_shape, a_even)
    step_mismatch_numel = _measure_numel(step2_vs_step1_same_shape, a_even)

    # Symbolic / dynamic dimension tail slice: must stay correct and keep scatter.
    k = max(1, min(tail, C - 3))
    a_dyn1 = torch.randn((R, C), dtype=torch.float32, generator=gen)
    a_dyn2 = torch.randn((R, C + 5), dtype=torch.float32, generator=gen)

    def sym_tail(x):
        return _unfusible(aten.slice_scatter(x, x[:, k:], 1, k))

    torch._dynamo.reset()
    log_stream, ctx = logs_to_string(
        "torch._inductor.compile_fx", "post_grad_graphs"
    )
    a_dyn1_mark = a_dyn1.clone()
    torch._dynamo.mark_dynamic(a_dyn1_mark, 1)
    with ctx():
        compiled_sym = torch.compile(sym_tail, dynamic=True)
        res1 = compiled_sym(a_dyn1_mark)
        res2 = compiled_sym(a_dyn2.clone())
    sym_graphs = log_stream.getvalue()
    sym_diff1 = float((res1 - sym_tail(a_dyn1)).abs().max().item())
    sym_diff2 = float((res2 - sym_tail(a_dyn2)).abs().max().item())

    # Symbolic hint trap: negative tail slice scattered to [C-tail : C] (hint-matching).
    # At runtime C2 = C + 4, the source is the last `tail` columns of C2, NOT [C-tail : C].
    def sym_hint_trap(x):
        src = aten.slice(x, 1, -tail, None)
        return _unfusible(aten.slice_scatter(x, src, 1, C - tail, C))

    torch._dynamo.reset()
    a_h1 = torch.randn((R, C), dtype=torch.float32, generator=gen)
    a_h2 = torch.randn((R, C + 4), dtype=torch.float32, generator=gen)
    a_h1_mark = a_h1.clone()
    torch._dynamo.mark_dynamic(a_h1_mark, 1)
    compiled_trap = torch.compile(sym_hint_trap, dynamic=True)
    th1 = compiled_trap(a_h1_mark)
    th2 = compiled_trap(a_h2.clone())
    trap_diff1 = float((th1 - sym_hint_trap(a_h1)).abs().max().item())
    trap_diff2 = float((th2 - sym_hint_trap(a_h2)).abs().max().item())
    trap_diff_from_id2 = float((th2 - a_h2).abs().max().item())

    # 0-dim tensor safety (must not crash and must match eager).
    scalar = torch.tensor(float(p["tail"]) + 0.5, dtype=torch.float32)

    def zero_dim_fn(x):
        return _unfusible(x.clone() + 1.0)

    zd_cap = _compile_and_capture(zero_dim_fn, scalar)

    # Alias / mutation guard inside remove_noop_ops.
    def alias_mut_fn(x, o):
        y = x.clone()
        b = aten.slice_scatter(y, aten.slice(y, 1, s1, e1), 1, s1, e1)
        y.copy_(o)
        return b

    am_exp = alias_mut_fn(a.clone(), other.clone())
    torch._dynamo.reset()
    a_am = a.clone()
    o_am = other.clone()
    am_act = torch.compile(alias_mut_fn)(a_am, o_am)
    am_diff = float((am_act - am_exp).abs().max().item())
    am_aliases_input = (
        am_act.untyped_storage().data_ptr() == a_am.untyped_storage().data_ptr()
    )

    return {
        "expected_unopt_numel": 4 * R * C,
        "expected_unopt_numel_even": 4 * R * C_even,
        "diff_slice": {
            "numel": diff_numel,
            "max_abs_diff": diff_cap["max_abs_diff"],
            "scatter_count": diff_cap["scatter_count"],
            "diff_from_input": float((diff_cap["actual"] - a).abs().max().item()),
        },
        "step2_same": {
            "numel": step2_numel,
            "max_abs_diff": step2_cap["max_abs_diff"],
            "scatter_count": step2_cap["scatter_count"],
        },
        "step_mismatch": {
            "numel": step_mismatch_numel,
            "max_abs_diff": step_mismatch_cap["max_abs_diff"],
            "scatter_count": step_mismatch_cap["scatter_count"],
            "diff_from_input": float(
                (step_mismatch_cap["actual"] - a_even).abs().max().item()
            ),
        },
        "symbolic_tail": {
            "has_after_post_grad": "AFTER POST GRAD" in sym_graphs,
            "scatter_count": _count_post_grad_scatters(sym_graphs),
            "diff1": sym_diff1,
            "diff2": sym_diff2,
        },
        "symbolic_hint_trap": {
            "diff1": trap_diff1,
            "diff2": trap_diff2,
            "diff_from_id2": trap_diff_from_id2,
        },
        "zero_dim": {
            "max_abs_diff": zd_cap["max_abs_diff"],
        },
        "alias_mutation": {
            "max_abs_diff": am_diff,
            "aliases_input": am_aliases_input,
        },
    }


def _run_mutated_base_compile(p: dict) -> dict:
    gen = torch.Generator(device="cpu").manual_seed(int(p["seed"]) + 202)
    M = int(p["m"])
    W = int(p["w"])
    x = torch.randn((M, W), dtype=torch.float32, generator=gen)
    weight = torch.randn((4 * W, W), dtype=torch.float32, generator=gen)

    def mutated_base_scatter(inp, w_mat):
        ww = inp.shape[1]
        buf = torch.empty((inp.shape[0], 4 * ww), dtype=inp.dtype, device=inp.device)
        a, b, c, d = [buf[:, i * ww : (i + 1) * ww] for i in range(4)]
        write3_views(inp, b, c, d)
        a.copy_(inp * 0.5)
        return buf @ w_mat

    def mutated_base_scatter_copy_back(inp, w_mat):
        ww = inp.shape[1]
        buf = torch.empty((inp.shape[0], 4 * ww), dtype=inp.dtype, device=inp.device)
        a, b, c, d = [buf[:, i * ww : (i + 1) * ww] for i in range(4)]
        write3_views(inp, b, c, d)
        b.copy_(b)
        c.copy_(c)
        d.copy_(d)
        a.copy_(inp * 0.5)
        return buf @ w_mat

    def mutated_base_scatter_tail_copy_back(inp, w_mat):
        ww = inp.shape[1]
        buf = torch.empty((inp.shape[0], 4 * ww), dtype=inp.dtype, device=inp.device)
        a, b, c, d = [buf[:, i * ww : (i + 1) * ww] for i in range(4)]
        write3_views(inp, a, b, c)
        a.copy_(a)
        b.copy_(b)
        c.copy_(buf[:, 2 * ww : 3 * ww])
        d.copy_(inp * 0.25)
        return buf @ w_mat

    base_cap = _compile_and_capture(
        mutated_base_scatter, x, weight, enable_af_v2=True
    )
    copy_back_cap = _compile_and_capture(
        mutated_base_scatter_copy_back, x, weight, enable_af_v2=True
    )
    tail_cap = _compile_and_capture(
        mutated_base_scatter_tail_copy_back, x, weight, enable_af_v2=True
    )

    # Custom autograd backward using the copy-back + scatter pattern.
    weight_fixed = (
        torch.arange(4 * W * W, dtype=torch.float32).reshape(4 * W, W) * 0.01
    )

    class RaggedFn(torch.autograd.Function):
        @staticmethod
        def forward(ctx, q):
            return q * 2.0

        @staticmethod
        def backward(ctx, grad):
            return mutated_base_scatter_copy_back(grad, weight_fixed)

    upstream = torch.randn((M, W), dtype=torch.float32, generator=gen)
    seed_q = torch.randn((M, W), dtype=torch.float32, generator=gen)

    def train_step(q):
        return (RaggedFn.apply(q) * upstream).sum()

    q_ref = seed_q.clone().detach().requires_grad_(True)
    train_step(q_ref).backward()

    log_stream, ctx = logs_to_string(
        "torch._inductor.compile_fx", "post_grad_graphs"
    )
    torch._dynamo.reset()
    q_comp = seed_q.clone().detach().requires_grad_(True)
    with inductor_config.patch(enable_auto_functionalized_v2=True), ctx():
        torch.compile(train_step)(q_comp).backward()
    bwd_graphs = log_stream.getvalue()
    grad_diff = float((q_comp.grad - q_ref.grad).abs().max().item())

    # Graph input mutation safety: must NOT reinplace into graph input / corrupt via epilogue copy_.
    half = W
    inp_results = {}
    for writes in ("one_op", "two_ops", "index_put_then_op"):
        def f_inp(x_in, a_in, src_in, y_in, _writes=writes):
            if _writes == "index_put_then_op":
                x_in.index_put_((torch.tensor([0], device=x_in.device),), a_in[:1])
            sin_out(a_in, x_in)
            if _writes == "two_ops":
                sin_out(a_in, x_in)
            sc = x_in.clone()
            sc[:, :half] = src_in
            x_in.copy_(y_in)
            return sc

        x0 = torch.randn((M, 2 * W), dtype=torch.float32, generator=gen)
        a0 = torch.randn((M, 2 * W), dtype=torch.float32, generator=gen)
        src0 = torch.randn((M, half), dtype=torch.float32, generator=gen)
        y0 = torch.randn((M, 2 * W), dtype=torch.float32, generator=gen)

        x_ref = x0.clone()
        exp = f_inp(x_ref, a0, src0, y0)
        x_comp = x0.clone()
        ls, c_ctx = logs_to_string(
            "torch._inductor.compile_fx", "post_grad_graphs"
        )
        torch._dynamo.reset()
        with inductor_config.patch(enable_auto_functionalized_v2=True), c_ctx():
            act = torch.compile(f_inp)(x_comp, a0, src0, y0)
        g_txt = ls.getvalue()
        inp_results[writes] = {
            "s_diff": float((act - exp).abs().max().item()),
            "x_diff": float((x_comp - x_ref).abs().max().item()),
            "aliases_x": (
                act.untyped_storage().data_ptr() == x_comp.untyped_storage().data_ptr()
            ),
            "has_after_post_grad": "AFTER POST GRAD" in g_txt,
            "scatter_count": _count_post_grad_scatters(g_txt),
        }

    return {
        "base_scatter": {
            "max_abs_diff": base_cap["max_abs_diff"],
            "has_after_post_grad": base_cap["has_after_post_grad"],
            "scatter_count": base_cap["scatter_count"],
        },
        "copy_back_scatter": {
            "max_abs_diff": copy_back_cap["max_abs_diff"],
            "has_after_post_grad": copy_back_cap["has_after_post_grad"],
            "scatter_count": copy_back_cap["scatter_count"],
        },
        "tail_copy_back_scatter": {
            "max_abs_diff": tail_cap["max_abs_diff"],
            "has_after_post_grad": tail_cap["has_after_post_grad"],
            "scatter_count": tail_cap["scatter_count"],
        },
        "autograd_bwd": {
            "grad_diff": grad_diff,
            "has_after_post_grad": "AFTER POST GRAD" in bwd_graphs,
            "scatter_count": _count_post_grad_scatters(bwd_graphs),
        },
        "mutated_graph_input": inp_results,
    }


def _extract_fake_mode(graph: torch.fx.Graph):
    from torch._guards import detect_fake_mode

    vals = [
        n.meta["val"]
        for n in graph.nodes
        if isinstance(n.meta.get("val"), torch.Tensor)
    ]
    fake_mode = detect_fake_mode(vals)
    if fake_mode is None:
        raise AssertionError("expected FakeTensorMode in make_fx graph")
    return fake_mode


def _reinplace_nonrewiring_counts(fn, *args) -> dict[str, int]:
    from torch._inductor.virtualized import V

    gm = make_fx(fn, tracing_mode="fake")(*args)
    fake_mode = _extract_fake_mode(gm.graph)
    updater = FakeTensorUpdater(gm)
    with V.set_fake_mode(fake_mode):
        reinplace_inplaceable_ops(
            updater,
            gm.graph,
            rewire_auto_functionalized_outputs=False,
        )
    return _count_fx_ops(gm.graph)


def _should_reinplace_for_single_gs(gm: torch.fx.GraphModule) -> bool:
    from torch._inductor.virtualized import V

    fake_mode = _extract_fake_mode(gm.graph)
    with V.set_fake_mode(fake_mode), enable_python_dispatcher():
        canonicalize_view_scatter_ops(gm.graph)
        gs_nodes = [
            n
            for n in gm.graph.nodes
            if n.op == "call_function"
            and n.target is reinplace_mod._generalized_scatter
        ]
        if len(gs_nodes) != 1:
            raise AssertionError(f"expected 1 _generalized_scatter, got {len(gs_nodes)}")
        return bool(should_reinplace_scatter(gs_nodes[0]))


def _run_reinplace_direct_fx(p: dict) -> dict:
    gen = torch.Generator(device="cpu").manual_seed(int(p["seed"]) + 303)
    M = int(p["m"])
    W = int(p["w"])
    half = W
    x = torch.randn((M, 2 * W), dtype=torch.float32, generator=gen)
    src = torch.randn((M, half), dtype=torch.float32, generator=gen)
    weight = torch.randn((2 * W, W), dtype=torch.float32, generator=gen)
    out_inp = torch.randn((M, 2 * W), dtype=torch.float32, generator=gen)

    # 1. All 4 fresh allocation ops in non-rewiring mode must reinplace.
    def make_fresh_factory(name: str):
        def f(x_in, src_in, w_mat):
            if name == "empty":
                buf = torch.empty((M, 2 * W), dtype=x_in.dtype, device=x_in.device)
            elif name == "empty_strided":
                buf = torch.empty_strided(
                    (M, 2 * W), (2 * W, 1), dtype=x_in.dtype, device=x_in.device
                )
            elif name == "new_empty_strided":
                buf = x_in.new_empty_strided((M, 2 * W), (2 * W, 1))
            elif name == "full":
                buf = torch.full(
                    (M, 2 * W), 0.0, dtype=x_in.dtype, device=x_in.device
                )
            else:
                raise ValueError(name)
            _, new_buf = auto_functionalized_v2(
                sin_out._opoverload,
                x=x_in,
                _result_base_index=0,
                _result_size=(M, 2 * W),
                _result_stride=(2 * W, 1),
                _result_storage_offset=0,
                _all_bases=[buf],
            )
            sc = aten.slice_scatter(new_buf, src_in, 1, 0, half)
            return sc @ w_mat

        return f

    fresh_factories = {}
    for fname in ("empty", "empty_strided", "new_empty_strided", "full"):
        fresh_factories[fname] = _reinplace_nonrewiring_counts(
            make_fresh_factory(fname), x, src, weight
        )

    # 2. Chained 2 auto_functionalized_v2 ops on fresh buffer vs graph input.
    def chain_body(x_in, base, src_in, w_mat):
        cur = base
        for _ in range(2):
            _, cur = auto_functionalized_v2(
                sin_out._opoverload,
                x=x_in,
                _result_base_index=0,
                _result_size=(M, 2 * W),
                _result_stride=(2 * W, 1),
                _result_storage_offset=0,
                _all_bases=[cur],
            )
        sc = aten.slice_scatter(cur, src_in, 1, 0, half)
        return sc @ w_mat

    def fresh_chain2(x_in, src_in, w_mat):
        return chain_body(
            x_in,
            torch.empty((M, 2 * W), dtype=x_in.dtype, device=x_in.device),
            src_in,
            w_mat,
        )

    def input_chain2(x_in, base, src_in, w_mat):
        return chain_body(x_in, base, src_in, w_mat)

    def input_single(x_in, base, src_in, w_mat):
        _, new_buf = auto_functionalized_v2(
            sin_out._opoverload,
            x=x_in,
            _result_base_index=0,
            _result_size=(M, 2 * W),
            _result_stride=(2 * W, 1),
            _result_storage_offset=0,
            _all_bases=[base],
        )
        sc = aten.slice_scatter(new_buf, src_in, 1, 0, half)
        return sc @ w_mat

    def input_view(x_in, base_flat, src_in, w_mat):
        v = base_flat.view(M, 2 * W)
        _, new_v = auto_functionalized_v2(
            sin_out._opoverload,
            x=x_in,
            _result_base_index=0,
            _result_size=(M, 2 * W),
            _result_stride=(2 * W, 1),
            _result_storage_offset=0,
            _all_bases=[v],
        )
        sc = aten.slice_scatter(new_v, src_in, 1, 0, half)
        return sc @ w_mat

    def fresh_view(x_in, src_in, w_mat):
        raw = torch.empty((M * 2 * W,), dtype=x_in.dtype, device=x_in.device)
        v = raw.view(M, 2 * W)
        _, new_v = auto_functionalized_v2(
            sin_out._opoverload,
            x=x_in,
            _result_base_index=0,
            _result_size=(M, 2 * W),
            _result_stride=(2 * W, 1),
            _result_storage_offset=0,
            _all_bases=[v],
        )
        sc = aten.slice_scatter(new_v, src_in, 1, 0, half)
        return sc @ w_mat

    # 3. Non-updated-base outputs must NOT reinplace.
    def op_return_value(x_in, src_in, w_mat):
        buf = torch.empty((M, 2 * W), dtype=x_in.dtype, device=x_in.device)
        ret, new_buf = auto_functionalized_v2(
            sin_and_return_cos._opoverload,
            x=x_in,
            _out_base_index=0,
            _out_size=(M, 2 * W),
            _out_stride=(2 * W, 1),
            _out_storage_offset=0,
            _all_bases=[buf],
        )
        sc = aten.slice_scatter(ret, src_in, 1, 0, half)
        return sc @ w_mat, new_buf * 2.0

    def v1_output(x_in, src_in, w_mat):
        buf = torch.empty((M, 2 * W), dtype=x_in.dtype, device=x_in.device)
        _, v1_out = auto_functionalized(
            sin_out._opoverload, x=x_in, result=buf
        )
        sc = aten.slice_scatter(v1_out, src_in, 1, 0, half)
        return sc @ w_mat

    def consumer_of_base(x_in, src_in, w_mat):
        buf = torch.empty((M, 2 * W), dtype=x_in.dtype, device=x_in.device)
        _, new_buf = auto_functionalized_v2(
            sin_out._opoverload,
            x=x_in,
            _result_base_index=0,
            _result_size=(M, 2 * W),
            _result_stride=(2 * W, 1),
            _result_storage_offset=0,
            _all_bases=[buf],
        )
        cons = new_buf * 3.0
        sc = aten.slice_scatter(cons, src_in, 1, 0, half)
        return sc @ w_mat

    nonrewiring = {
        "fresh_chain2": _reinplace_nonrewiring_counts(fresh_chain2, x, src, weight),
        "input_chain2": _reinplace_nonrewiring_counts(
            input_chain2, x, out_inp, src, weight
        ),
        "input_single": _reinplace_nonrewiring_counts(
            input_single, x, out_inp, src, weight
        ),
        "input_view": _reinplace_nonrewiring_counts(
            input_view, x, out_inp.view(-1), src, weight
        ),
        "fresh_view": _reinplace_nonrewiring_counts(fresh_view, x, src, weight),
        "op_return_value": _reinplace_nonrewiring_counts(
            op_return_value, x, src, weight
        ),
        "v1_output": _reinplace_nonrewiring_counts(v1_output, x, src, weight),
        "consumer_of_base": _reinplace_nonrewiring_counts(
            consumer_of_base, x, src, weight
        ),
    }

    # 4. Rewiring mode: public should_reinplace_scatter checks only_clone_these_tensors
    # and fresh-allocation root (via view of graph input so is_node_realized(inp) is False).
    def rewiring_fresh(x_in, src_in, w_mat):
        buf = torch.empty((M, 2 * W), dtype=x_in.dtype, device=x_in.device)
        ret, _ = auto_functionalized_v2(
            sin_and_return_cos._opoverload,
            x=x_in,
            _out_base_index=0,
            _out_size=(M, 2 * W),
            _out_stride=(2 * W, 1),
            _out_storage_offset=0,
            _all_bases=[buf],
        )
        sc = aten.slice_scatter(buf, src_in, 1, 0, half)
        return sc @ w_mat, ret * 2.0

    def rewiring_input_view(x_in, base_flat, src_in, w_mat):
        v = base_flat.view(M, 2 * W)
        ret, _ = auto_functionalized_v2(
            sin_and_return_cos._opoverload,
            x=x_in,
            _out_base_index=0,
            _out_size=(M, 2 * W),
            _out_stride=(2 * W, 1),
            _out_storage_offset=0,
            _all_bases=[v],
        )
        sc = aten.slice_scatter(v, src_in, 1, 0, half)
        return sc @ w_mat, ret * 2.0

    rewiring = {}
    for state_name, meta_val in (
        ("meta_absent", None),
        ("cloned_0", [0]),
        ("inplaced_empty", []),
    ):
        gm = make_fx(rewiring_fresh, tracing_mode="fake")(x, src, weight)
        (af,) = [
            n
            for n in gm.graph.nodes
            if n.target is torch.ops.higher_order.auto_functionalized_v2
        ]
        if meta_val is not None:
            af.meta["only_clone_these_tensors"] = list(meta_val)
        rewiring[state_name] = _should_reinplace_for_single_gs(gm)

    gm_iv = make_fx(rewiring_input_view, tracing_mode="fake")(
        x, out_inp.view(-1), src, weight
    )
    (af_iv,) = [
        n
        for n in gm_iv.graph.nodes
        if n.target is torch.ops.higher_order.auto_functionalized_v2
    ]
    af_iv.meta["only_clone_these_tensors"] = []
    rewiring["input_view_inplaced_empty"] = _should_reinplace_for_single_gs(gm_iv)

    def rewiring_v1_fresh(x_in, src_in, w_mat):
        buf = torch.empty((M, 2 * W), dtype=x_in.dtype, device=x_in.device)
        _, v1_out = auto_functionalized(sin_out._opoverload, x=x_in, result=buf)
        sc = aten.slice_scatter(buf, src_in, 1, 0, half)
        return sc @ w_mat, v1_out * 2.0

    gm_v1 = make_fx(rewiring_v1_fresh, tracing_mode="fake")(x, src, weight)
    (af_v1,) = [
        n
        for n in gm_v1.graph.nodes
        if n.target is torch.ops.higher_order.auto_functionalized
    ]
    af_v1.meta["only_clone_these_tensors"] = []
    rewiring["v1_fresh_inplaced_empty"] = _should_reinplace_for_single_gs(gm_v1)

    return {
        "fresh_factories": fresh_factories,
        "nonrewiring": nonrewiring,
        "rewiring": rewiring,
    }


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    payload = json.loads(Path(args.input).read_text(encoding="utf-8"))
    obs: dict = {
        "run_nonce": payload["run_nonce"],
        "sources": {
            "post_grad": str(Path(post_grad_mod.__file__).resolve()),
            "reinplace": str(Path(reinplace_mod.__file__).resolve()),
        },
    }
    groups = (
        ("noop_perf", _run_noop_perf),
        ("noop_soundness", _run_noop_soundness),
        ("mutated_base_compile", _run_mutated_base_compile),
        ("reinplace_direct_fx", _run_reinplace_direct_fx),
    )
    for name, fn in groups:
        try:
            obs[name] = {"ok": True, "value": fn(payload)}
        except Exception:
            obs[name] = {"ok": False, "error": traceback.format_exc()}
    Path(args.output).write_text(json.dumps(obs), encoding="utf-8")


if __name__ == "__main__":
    main()
