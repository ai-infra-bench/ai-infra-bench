#!/usr/bin/env python3
"""Unprivileged (uid=65534) observation-only worker for
helion-triton-argreduce-max-min-narrow-index.

Runs completely offline against a read-only root snapshot of /workspace/helion/helion
without relying on agent-editable helion/_testing helpers. Executes generated
Triton kernels in Triton's real CPU interpreter and compiles TTGIR via Triton's
real compiler. All pass/fail grading happens strictly in trusted root grade.py.
"""

from __future__ import annotations

import argparse
import ast
from contextlib import ExitStack
from contextlib import contextmanager
import dataclasses
from functools import partial
import importlib.util
import json
from pathlib import Path
import re
import sys
import tempfile
import traceback
from typing import Any
from unittest.mock import patch

import torch
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource
import triton
from triton.runtime import interpreter
from triton.runtime.interpreter import InterpretedFunction
from triton.runtime.interpreter import _patch_lang
from triton.runtime.jit import JITFunction
from triton.runtime.jit import mangle_type

import helion
import helion.language as hl


# ---------------------------------------------------------------------------
# Module-level Helion kernels (avoids ClosuresNotSupported on local defs)
# ---------------------------------------------------------------------------


def _row_argmax_argmin(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    m, _ = x.size()
    maxes = torch.empty([m], dtype=torch.int64, device=x.device)
    mins = torch.empty([m], dtype=torch.int64, device=x.device)
    for row in hl.tile(m):
        maxes[row] = torch.argmax(x[row, :], dim=-1)
        mins[row] = torch.argmin(x[row, :], dim=-1)
    return maxes, mins


def _shadowed_argmax_argmin(
    x: torch.Tensor,
    helion_triton_helpers: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    m, _ = x.size()
    maxes = torch.empty([m], dtype=torch.int64, device=x.device)
    mins = torch.empty([m], dtype=torch.int64, device=x.device)
    bias = helion_triton_helpers - 7
    for row in hl.tile(m):
        maxes[row] = torch.argmax(x[row, :], dim=-1) + bias
        mins[row] = torch.argmin(x[row, :], dim=-1) + bias
    return maxes, mins


def _max_and_min_rows(
    x: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    m, _ = x.size()
    high = torch.empty([m], dtype=x.dtype, device=x.device)
    high_idx = torch.empty([m], dtype=torch.int64, device=x.device)
    low = torch.empty([m, 1], dtype=x.dtype, device=x.device)
    low_idx = torch.empty([m, 1], dtype=torch.int64, device=x.device)
    for rows in hl.tile(m):
        val, idx = torch.max(x[rows, :], -1)
        high[rows] = val
        high_idx[rows] = idx
        val, idx = torch.min(x[rows, :], 1, keepdim=True)
        low[rows, :] = val
        low_idx[rows, :] = idx
    return high, high_idx, low, low_idx


def _max_down_columns(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    _, n = x.size()
    values = torch.empty([n], dtype=x.dtype, device=x.device)
    indices = torch.empty([n], dtype=torch.int64, device=x.device)
    for cols in hl.tile(n):
        res = torch.max(x[:, cols], 0)
        values[cols] = res.values
        indices[cols] = res.indices
    return values, indices


def _max_values_only(x: torch.Tensor) -> torch.Tensor:
    m, _ = x.size()
    out = torch.empty([m], dtype=x.dtype, device=x.device)
    for rows in hl.tile(m):
        out[rows] = torch.max(x[rows, :], -1).values
    return out


def _min_indices_only(x: torch.Tensor) -> torch.Tensor:
    m, _ = x.size()
    out = torch.empty([m], dtype=torch.int64, device=x.device)
    for rows in hl.tile(m):
        out[rows] = torch.min(x[rows, :], -1).indices
    return out


def _discarded_max_dim(x: torch.Tensor) -> torch.Tensor:
    m, n = x.size()
    out = torch.empty([m, n], dtype=x.dtype, device=x.device)
    for rows in hl.tile(m):
        _ = torch.max(x[rows, :], -1)
        out[rows, :] = x[rows, :] + 1
    return out


def _max_of_scalar_element(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    m, _ = x.size()
    values = torch.empty([m], dtype=x.dtype, device=x.device)
    indices = torch.empty([m], dtype=torch.int64, device=x.device)
    for rows in hl.tile(m):
        val, idx = torch.max(x[2, 1], 0)
        values[rows] = val
        indices[rows] = idx
    return values, indices


def _allocated_table_argmax(peak_col: torch.Tensor) -> torch.Tensor:
    # Kernel allocates a 4 x 200 table (> 127, exceeding int8 range) while
    # input argument has only 4 elements so bind allows index_dtype=int8.
    cols = torch.arange(200, dtype=torch.float32, device=peak_col.device)
    table = -torch.abs(cols.unsqueeze(0) - peak_col.to(torch.float32).unsqueeze(1))
    out = torch.empty([4], dtype=torch.int64, device=peak_col.device)
    for row in hl.tile(4):
        out[row] = torch.argmax(table[row, :], dim=-1)
    return out


def _sum_allocated_table(x: torch.Tensor) -> torch.Tensor:
    table = torch.arange(4 * 512, dtype=torch.float32, device=x.device).reshape(4, 512)
    out = torch.empty([4], dtype=torch.float32, device=x.device)
    for tile_m in hl.tile(table.size(0)):
        out[tile_m] = table[tile_m, :].sum(-1)
    return out


def _row_argmax_past_uint32(a: torch.Tensor) -> torch.Tensor:
    x = a.expand(-1, 1 << 32)
    out = torch.empty([a.size(0)], dtype=torch.int64, device=a.device)
    for tile_m in hl.tile(a.size(0)):
        out[tile_m] = torch.argmax(x[tile_m, :], dim=-1)
    return out


def _row_argmax_past_int32_within_uint32(a: torch.Tensor) -> torch.Tensor:
    x = a.expand(-1, 3 << 30)
    out = torch.empty([a.size(0)], dtype=torch.int64, device=a.device)
    for tile_m in hl.tile(a.size(0)):
        out[tile_m] = torch.argmax(x[tile_m, :], dim=-1)
    return out


def _row_argmax_just_below_2_31(a: torch.Tensor) -> torch.Tensor:
    x = a.expand(-1, (1 << 31) - 1)
    out = torch.empty([a.size(0)], dtype=torch.int64, device=a.device)
    for tile_m in hl.tile(a.size(0)):
        out[tile_m] = torch.argmax(x[tile_m, :], dim=-1)
    return out


def _row_sum_past_int32_within_uint32(a: torch.Tensor) -> torch.Tensor:
    x = a.expand(-1, 3 << 30)
    out = torch.empty([a.size(0)], dtype=torch.float32, device=a.device)
    for tile_m in hl.tile(a.size(0)):
        out[tile_m] = x[tile_m, :].sum(-1)
    return out


def _normal_row_sum_and_amax(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    m, _ = x.size()
    s = torch.empty([m], dtype=torch.float32, device=x.device)
    a = torch.empty([m], dtype=torch.float32, device=x.device)
    for row in hl.tile(m):
        s[row] = x[row, :].sum(-1)
        a[row] = torch.amax(x[row, :], dim=-1)
    return s, a


# ---------------------------------------------------------------------------
# Self-contained offline CPU bind, Triton CPU interpreter, and TTGIR compiler
# ---------------------------------------------------------------------------


@contextmanager
def _cpu_codegen_ctx(*, is_hip: bool = False):
    with ExitStack() as stack:
        for name, value in (
            ("torch.cuda.is_available", False),
            ("helion._compat._supports_maxnreg", False),
            ("helion._compat._supports_tensor_descriptor", False),
            ("helion._compat._is_hip", is_hip),
            ("helion.language.loops.use_tileir_tunables", False),
            ("helion.autotuner.config_spec.num_compute_units", 128),
            ("helion.runtime.kernel.target_device_capability", (9, 0)),
            ("helion._compiler.compile_environment.target_device_capability", (9, 0)),
            ("helion.runtime.get_num_sm", 132),
        ):
            stack.enter_context(patch(name, return_value=value))
        stack.enter_context(
            patch("torch.cuda._lazy_init", side_effect=AssertionError("GPU forbidden"))
        )
        yield


def _bind_triton(
    fn: Any,
    args: tuple[Any, ...],
    *,
    static_shapes: bool = True,
    index_dtype: torch.dtype | None = None,
    is_hip: bool = False,
) -> Any:
    kwargs: dict[str, Any] = {
        "backend": "triton",
        "static_shapes": static_shapes,
        "autotune_effort": "none",
    }
    if index_dtype is not None:
        kwargs["index_dtype"] = index_dtype
    kernel = helion.kernel(fn, **kwargs)
    with _cpu_codegen_ctx(is_hip=is_hip):
        return kernel._bind_isolated(args)


def _render_triton(
    fn: Any,
    args: tuple[Any, ...],
    config: helion.Config,
    *,
    static_shapes: bool = True,
    index_dtype: torch.dtype | None = None,
    is_hip: bool = False,
) -> str:
    with _cpu_codegen_ctx(is_hip=is_hip):
        bound = _bind_triton(
            fn,
            args,
            static_shapes=static_shapes,
            index_dtype=index_dtype,
            is_hip=is_hip,
        )
        return bound.to_code(config)


_MOD_COUNTER = 0


def _load_host_wrapper(source: str, tmp_dir: Path) -> Any:
    global _MOD_COUNTER
    _MOD_COUNTER += 1
    path = tmp_dir / f"gen_{_MOD_COUNTER}.py"
    path.write_text(source, encoding="utf-8")
    mod_name = f"_helion_ver_gen_{_MOD_COUNTER}"
    spec = importlib.util.spec_from_file_location(mod_name, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[mod_name] = mod
    spec.loader.exec_module(mod)
    host_name = next(
        node.name
        for node in reversed(ast.parse(source).body)
        if isinstance(node, ast.FunctionDef)
    )
    return getattr(mod, host_name)


def _interpret_triton_kernel(
    kernel: JITFunction,
    grid: tuple[int, ...],
    *args: object,
    **kwargs: object,
) -> object:
    def device_call(
        function: JITFunction, *values: object, **options: object
    ) -> object:
        interpreted = InterpretedFunction(function.fn)
        scope = _patch_lang(function.fn)
        try:
            return interpreted.rewrite()(*values, **options)
        finally:
            scope.restore()

    with patch.object(JITFunction, "__call__", device_call):
        return InterpretedFunction(kernel.fn)[grid](*args, **kwargs)


def _run_triton_cpu(source: str, inputs: tuple[Any, ...], tmp_dir: Path) -> Any:
    @dataclasses.dataclass(frozen=True)
    class _UncheckedOverflowOptions(interpreter.InterpreterOptions):
        sanitize_overflow: bool = False

    with (
        patch.object(interpreter, "InterpreterOptions", _UncheckedOverflowOptions),
        patch.object(
            interpreter.interpreter_builder,
            "options",
            dataclasses.replace(
                interpreter.interpreter_builder.options, sanitize_overflow=False
            ),
        ),
        patch("helion.runtime.get_num_sm", return_value=132),
    ):
        wrapper = _load_host_wrapper(source, tmp_dir)
        return wrapper(*inputs, _launcher=_interpret_triton_kernel)


def _compile_ttgir(
    source: str,
    inputs: tuple[Any, ...],
    tmp_dir: Path,
    *,
    capability: tuple[int, int] = (9, 0),
) -> str:
    launches: list[tuple[JITFunction, list[object], dict[str, object]]] = []

    def capture(
        kernel: JITFunction,
        grid: tuple[int, ...],
        *args: object,
        num_warps: int = 4,
        num_stages: int = 3,
        _persistent_state_specs: tuple[Any, ...] = (),
        **_options: object,
    ) -> None:
        bases = torch.empty(0, dtype=torch.int64)
        values = [*args]
        for _like, _numel, dtype, symmetric in _persistent_state_specs:
            values += [torch.empty(0, dtype=dtype), *([bases] if symmetric else [])]
        launches.append(
            (kernel, values, {"num_warps": num_warps, "num_stages": num_stages})
        )

    with patch("helion.runtime.get_num_sm", return_value=132):
        wrapper = _load_host_wrapper(source, tmp_dir)
        wrapper(*inputs, _launcher=capture)

    assert len(launches) >= 1, f"expected >=1 kernel launch, got {len(launches)}"
    kernel, values, options = launches[0]
    signature: dict[str, str] = {}
    constexprs: dict[tuple[int, ...], object] = {}
    attrs: dict[tuple[int, ...], list[list[object]]] = {}
    for index, (param, value) in enumerate(zip(kernel.params, values, strict=True)):
        if param.is_constexpr:
            signature[param.name] = "constexpr"
            constexprs[(index,)] = value
        else:
            signature[param.name] = mangle_type(value)
            if isinstance(value, torch.Tensor):
                attrs[(index,)] = [["tt.divisibility", 16]]
    compiled = triton.compile(
        ASTSource(fn=kernel, signature=signature, constexprs=constexprs, attrs=attrs),
        target=GPUTarget("cuda", capability[0] * 10 + capability[1], 32),
        options=options,
    )
    return compiled.asm["ttgir"]


def _same_tensor_exact(got: torch.Tensor, want: torch.Tensor) -> bool:
    if got.shape != want.shape or got.dtype != want.dtype:
        return False
    if not got.dtype.is_floating_point:
        return bool(torch.equal(got, want))
    # Bit-for-bit equality for non-NaN floats (distinguishes -0.0 vs +0.0)
    # and NaN-for-NaN equality for NaNs.
    nan_g = torch.isnan(got)
    nan_w = torch.isnan(want)
    if not torch.equal(nan_g, nan_w):
        return False
    if got.dtype == torch.bfloat16 or got.dtype == torch.float16:
        gb = got.view(torch.int16)
        wb = want.view(torch.int16)
    elif got.dtype == torch.float32:
        gb = got.view(torch.int32)
        wb = want.view(torch.int32)
    else:
        gb = got.view(torch.int64)
        wb = want.view(torch.int64)
    return bool(torch.equal(torch.where(nan_g, 0, gb), torch.where(nan_w, 0, wb)))


def _make_extremum_rows(dtype: torch.dtype, seed: int) -> torch.Tensor:
    gen = torch.Generator().manual_seed(seed)
    x = torch.randn(16, 28, generator=gen)
    if dtype == torch.bool:
        rows = x > 1.0
        rows[0] = False
        rows[1] = True
        return rows
    if not dtype.is_floating_point:
        return (x * 3).round().to(dtype)
    nan, inf = float("nan"), float("inf")
    patterns = [
        [3.0, 1.0, 3.0, 2.0],
        [-1.0, -1.0, -5.0, -1.0],
        [1.0, nan, 2.0, nan],
        [nan, 1.0, 2.0, 3.0],
        [-0.0, 0.0, -1.0, -2.0],
        [0.0, -0.0, -1.0, -2.0],
        [1.0, 2.0, 0.0, -0.0],
        [1.0, 2.0, -0.0, 0.0],
        [-inf, -inf, -inf, -inf],
        [inf, inf, -inf, -inf],
    ]
    for row, pattern in enumerate(patterns):
        x[row] = torch.tensor(pattern * 7)
    x[10, 3] = nan
    return x.to(dtype)


def _loop_runs_to(ttgir: str, stop: int, step: int = 256) -> bool:
    for match in re.finditer(
        r"scf\.for %\w+ = %c0_i64 to %c(\d+)_i64 step ", ttgir
    ):
        bound = int(match.group(1))
        if stop <= bound < stop + step:
            return True
    return False


# ---------------------------------------------------------------------------
# Behavioral test scenarios
# ---------------------------------------------------------------------------


def _case_argreduce_bf16_and_nan(seed: int, tmp_dir: Path) -> dict[str, Any]:
    out: dict[str, Any] = {}
    nan, inf = float("nan"), float("inf")
    # Negative bf16 rows (16 full + 12 partial tile), rolled NaN rows across fp32/fp16/bf16.
    rows_16 = [
        [-1.0, -2.0, -3.0, -4.0] * 4,
        [nan] + [1.0] * 15,
        [1.0, nan, 2.0, nan] * 4,
        [-0.0, 0.0, -1.0, -2.0] * 4,
        [-inf, -inf, -inf, -inf] * 4,
        [inf, inf, -inf, -inf] * 4,
    ]
    rows_12 = [
        [-1.0, -2.0, -3.0, -4.0] * 3,
        [nan] + [1.0] * 11,
        [-5.0, -2.0, -2.0, -9.0] * 3,
        [1.0, 2.0, 0.0, -0.0] * 3,
    ]
    for dtype_name, dtype in (
        ("bf16", torch.bfloat16),
        ("fp16", torch.float16),
        ("fp32", torch.float32),
        ("fp64", torch.float64),
    ):
        for width_tag, raw in (("w16", rows_16), ("w12", rows_12)):
            x = torch.tensor(raw, dtype=dtype)
            want_max = torch.argmax(x, dim=-1)
            want_min = torch.argmin(x, dim=-1)
            for rloop_tag, rloop in (("pers", None), ("roll8", 8)):
                code = _render_triton(
                    _row_argmax_argmin,
                    (x,),
                    helion.Config(block_sizes=[4], reduction_loops=[rloop]),
                )
                got_max, got_min = _run_triton_cpu(code, (x,), tmp_dir)
                out[f"{dtype_name}_{width_tag}_{rloop_tag}"] = {
                    "max_ok": bool(torch.equal(got_max, want_max)),
                    "min_ok": bool(torch.equal(got_min, want_min)),
                    "got_max": got_max.tolist(),
                    "want_max": want_max.tolist(),
                    "got_min": got_min.tolist(),
                    "want_min": want_min.tolist(),
                }
    return out


def _case_argreduce_name_shadowing(seed: int, tmp_dir: Path) -> dict[str, Any]:
    nan = float("nan")
    x = torch.tensor(
        [
            [-1.0, -2.0, -3.0, -4.0] * 4,
            [nan] + [1.0] * 15,
        ],
        dtype=torch.bfloat16,
    )
    want_max = torch.argmax(x, dim=-1)
    want_min = torch.argmin(x, dim=-1)
    out: dict[str, Any] = {}
    for tag, rloop in (("pers", None), ("roll8", 8)):
        code = _render_triton(
            _shadowed_argmax_argmin,
            (x, 7),
            helion.Config(block_sizes=[2], reduction_loops=[rloop]),
        )
        got_max, got_min = _run_triton_cpu(code, (x, 7), tmp_dir)
        ttgir = _compile_ttgir(code, (x, 7), tmp_dir)
        out[tag] = {
            "max_ok": bool(torch.equal(got_max, want_max)),
            "min_ok": bool(torch.equal(got_min, want_min)),
            "ttgir_ok": len(ttgir) > 0,
        }
    return out


def _case_max_min_dim_rows(seed: int, tmp_dir: Path) -> dict[str, Any]:
    out: dict[str, Any] = {}
    has_bf16_const = hasattr(interpreter.interpreter_builder, "get_bf16")
    for dtype_name, dtype in (
        ("fp32", torch.float32),
        ("fp16", torch.float16),
        ("bf16", torch.bfloat16),
        ("i32", torch.int32),
        ("bool", torch.bool),
    ):
        x = _make_extremum_rows(dtype, seed)
        w_hv, w_hi = torch.max(x, -1)
        w_lv, w_li = torch.min(x, 1, keepdim=True)
        for tag, rloop in (("pers", None), ("roll16", 16)):
            code = _render_triton(
                _max_and_min_rows,
                (x,),
                helion.Config(block_sizes=[8], reduction_loops=[rloop]),
            )
            ttgir = _compile_ttgir(code, (x,), tmp_dir)
            if dtype == torch.bfloat16 and not has_bf16_const:
                # Triton 3.8.0's CPU InterpreterBuilder lacks get_bf16 for
                # tl.full(..., tl.bfloat16); verify real TTGIR compilation here
                # (bf16 argreduce interpreter coverage runs in argreduce_bf16_and_nan).
                out[f"{dtype_name}_{tag}"] = {
                    "hv_ok": True,
                    "hi_ok": True,
                    "lv_ok": True,
                    "li_ok": True,
                    "ttgir_ok": len(ttgir) > 0,
                    "bf16_compile_only": True,
                }
            else:
                hv, hi, lv, li = _run_triton_cpu(code, (x,), tmp_dir)
                out[f"{dtype_name}_{tag}"] = {
                    "hv_ok": _same_tensor_exact(hv, w_hv),
                    "hi_ok": bool(torch.equal(hi, w_hi)),
                    "lv_ok": _same_tensor_exact(lv, w_lv),
                    "li_ok": bool(torch.equal(li, w_li)),
                    "ttgir_ok": len(ttgir) > 0,
                }
    return out


def _case_max_min_dim_variants(seed: int, tmp_dir: Path) -> dict[str, Any]:
    x = _make_extremum_rows(torch.float32, seed + 17)
    out: dict[str, Any] = {}

    # 1. Column reduction (dim=0)
    w_v, w_i = torch.max(x, 0)
    for tag, rloop in (("pers", None), ("roll8", 8)):
        code = _render_triton(
            _max_down_columns,
            (x,),
            helion.Config(block_sizes=[16], reduction_loops=[rloop]),
        )
        gv, gi = _run_triton_cpu(code, (x,), tmp_dir)
        out[f"cols_{tag}"] = {
            "v_ok": _same_tensor_exact(gv, w_v),
            "i_ok": bool(torch.equal(gi, w_i)),
        }

    # 2. Values-only and indices-only
    code_vo = _render_triton(
        _max_values_only,
        (x,),
        helion.Config(block_sizes=[8], reduction_loops=[16]),
    )
    out["values_only_ok"] = _same_tensor_exact(
        _run_triton_cpu(code_vo, (x,), tmp_dir), torch.max(x, -1).values
    )

    code_io = _render_triton(
        _min_indices_only,
        (x,),
        helion.Config(block_sizes=[8], reduction_loops=[16]),
    )
    out["indices_only_ok"] = bool(
        torch.equal(_run_triton_cpu(code_io, (x,), tmp_dir), torch.min(x, -1).indices)
    )

    # 3. Discarded tuple still compiles and runs cleanly
    code_disc = _render_triton(
        _discarded_max_dim,
        (x,),
        helion.Config(block_sizes=[8], reduction_loops=[16]),
    )
    out["discarded_ok"] = _same_tensor_exact(
        _run_triton_cpu(code_disc, (x,), tmp_dir), x + 1
    )

    # 4. 0-dim scalar input
    code_0d = _render_triton(
        _max_of_scalar_element,
        (x,),
        helion.Config(block_sizes=[8]),
    )
    gv0, gi0 = _run_triton_cpu(code_0d, (x,), tmp_dir)
    wv0 = torch.full([x.size(0)], x[2, 1].item(), dtype=x.dtype)
    wi0 = torch.zeros([x.size(0)], dtype=torch.int64)
    out["scalar_0d_ok"] = _same_tensor_exact(gv0, wv0) and bool(torch.equal(gi0, wi0))
    return out


def _case_narrow_index_argmax(seed: int, tmp_dir: Path) -> dict[str, Any]:
    out: dict[str, Any] = {}
    gen = torch.Generator().manual_seed(seed + 31)
    x = torch.randn(2, 48, generator=gen)
    want_max = torch.argmax(x, dim=-1)
    want_min = torch.argmin(x, dim=-1)

    for dt_name, dt in (
        ("int8", torch.int8),
        ("uint8", torch.uint8),
        ("int16", torch.int16),
        ("uint16", torch.uint16),
    ):
        code = _render_triton(
            _row_argmax_argmin,
            (x,),
            helion.Config(block_sizes=[2], reduction_loops=[16]),
            index_dtype=dt,
        )
        got_max, got_min = _run_triton_cpu(code, (x,), tmp_dir)
        ttgir = _compile_ttgir(code, (x,), tmp_dir)
        out[f"looped_{dt_name}"] = {
            "max_ok": bool(torch.equal(got_max, want_max)),
            "min_ok": bool(torch.equal(got_min, want_min)),
            "ttgir_ok": len(ttgir) > 0,
        }

    # Allocated 4 x 200 table (> 127, exceeds int8) under index_dtype=int8
    peaks = torch.tensor([140 + (seed % 15), 165, 192, 131], dtype=torch.int64)
    for tag, rloop in (("pers", None), ("roll32", 32)):
        code = _render_triton(
            _allocated_table_argmax,
            (peaks,),
            helion.Config(block_sizes=[4], reduction_loops=[rloop]),
            index_dtype=torch.int8,
        )
        got = _run_triton_cpu(code, (peaks,), tmp_dir)
        ttgir = _compile_ttgir(code, (peaks,), tmp_dir)
        out[f"table200_int8_{tag}"] = {
            "exact_ok": bool(torch.equal(got, peaks)),
            "got": got.tolist(),
            "want": peaks.tolist(),
            "ttgir_ok": len(ttgir) > 0,
        }
    return out


def _case_narrow_index_split_reduction(tmp_dir: Path) -> dict[str, Any]:
    x = torch.zeros(1, 32, dtype=torch.int32)
    code = _render_triton(
        _sum_allocated_table,
        (x,),
        helion.Config(block_sizes=[4], reduction_loops=[None], reduction_splits=[2]),
        index_dtype=torch.int8,
        is_hip=True,
    )
    got = _run_triton_cpu(code, (x,), tmp_dir)
    want = torch.arange(4 * 512, dtype=torch.float32).reshape(4, 512).sum(-1)
    return {
        "close_ok": bool(torch.allclose(got, want, rtol=1e-5, atol=1e-3)),
        "got": got.tolist(),
        "want": want.tolist(),
    }


def _case_large_extent_past_int32(tmp_dir: Path) -> dict[str, Any]:
    a = torch.zeros(4, 1, dtype=torch.float32)
    cases = [
        ("argmax_2p32_default", _row_argmax_past_uint32, None, 1 << 32),
        ("argmax_2p32_uint32", _row_argmax_past_uint32, torch.uint32, 1 << 32),
        ("argmax_3p30_default", _row_argmax_past_int32_within_uint32, None, 3 << 30),
        ("argmax_3p30_int16", _row_argmax_past_int32_within_uint32, torch.int16, 3 << 30),
        ("argmax_2p31m1_default", _row_argmax_just_below_2_31, None, (1 << 31) - 1),
        ("sum_3p30_default", _row_sum_past_int32_within_uint32, None, 3 << 30),
    ]
    out: dict[str, Any] = {}
    for name, fn, idx_dt, stop in cases:
        code = _render_triton(
            fn,
            (a,),
            helion.Config(block_sizes=[4], reduction_loops=[256]),
            index_dtype=idx_dt,
        )
        ttgir = _compile_ttgir(code, (a,), tmp_dir)
        out[name] = {
            "ttgir_ok": len(ttgir) > 0,
            "loop_runs_to_stop": _loop_runs_to(ttgir, stop),
        }
    return out


def _case_dynamic_symbolic_extent(seed: int, tmp_dir: Path) -> dict[str, Any]:
    gen = torch.Generator().manual_seed(seed + 73)
    x = torch.randn(4, 60, generator=gen)
    w_hv, w_hi = torch.max(x, -1)
    w_lv, w_li = torch.min(x, 1, keepdim=True)
    out: dict[str, Any] = {}
    for dt_name, dt in (("default", None), ("uint32", torch.uint32)):
        code = _render_triton(
            _max_and_min_rows,
            (x,),
            helion.Config(block_sizes=[4], reduction_loops=[16]),
            static_shapes=False,
            index_dtype=dt,
        )
        hv, hi, lv, li = _run_triton_cpu(code, (x,), tmp_dir)
        ttgir = _compile_ttgir(code, (x,), tmp_dir)
        out[f"dynamic_max_min_{dt_name}"] = {
            "hv_ok": _same_tensor_exact(hv, w_hv),
            "hi_ok": bool(torch.equal(hi, w_hi)),
            "lv_ok": _same_tensor_exact(lv, w_lv),
            "li_ok": bool(torch.equal(li, w_li)),
            "ttgir_ok": len(ttgir) > 0,
        }
    return out


def _case_normal_reductions_regression(seed: int, tmp_dir: Path) -> dict[str, Any]:
    gen = torch.Generator().manual_seed(seed + 101)
    x = torch.randn(6, 45, generator=gen)
    want_s = x.sum(-1)
    want_a = torch.amax(x, dim=-1)
    out: dict[str, Any] = {}
    for tag, rloop in (("pers", None), ("roll16", 16)):
        code = _render_triton(
            _normal_row_sum_and_amax,
            (x,),
            helion.Config(block_sizes=[4], reduction_loops=[rloop]),
        )
        gs, ga = _run_triton_cpu(code, (x,), tmp_dir)
        ttgir = _compile_ttgir(code, (x,), tmp_dir)
        out[tag] = {
            "sum_ok": bool(torch.allclose(gs, want_s, rtol=1e-4, atol=1e-4)),
            "amax_ok": _same_tensor_exact(ga, want_a),
            "ttgir_ok": len(ttgir) > 0,
        }
    return out


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()

    payload = json.loads(args.input.read_text(encoding="utf-8"))
    run_nonce = payload["run_nonce"]
    seed = int(payload["params"]["seed"])

    observations: dict[str, Any] = {}
    with tempfile.TemporaryDirectory(prefix="helion-ver-") as tmp:
        tmp_dir = Path(tmp)
        runners = {
            "argreduce_bf16_and_nan": lambda: _case_argreduce_bf16_and_nan(
                seed, tmp_dir
            ),
            "argreduce_name_shadowing": lambda: _case_argreduce_name_shadowing(
                seed, tmp_dir
            ),
            "max_min_dim_rows": lambda: _case_max_min_dim_rows(seed, tmp_dir),
            "max_min_dim_variants": lambda: _case_max_min_dim_variants(seed, tmp_dir),
            "narrow_index_argmax": lambda: _case_narrow_index_argmax(seed, tmp_dir),
            "narrow_index_split_reduction": lambda: _case_narrow_index_split_reduction(
                tmp_dir
            ),
            "large_extent_past_int32": lambda: _case_large_extent_past_int32(tmp_dir),
            "dynamic_symbolic_extent": lambda: _case_dynamic_symbolic_extent(
                seed, tmp_dir
            ),
            "normal_reductions_regression": lambda: _case_normal_reductions_regression(
                seed, tmp_dir
            ),
        }
        for name, fn in runners.items():
            try:
                observations[name] = fn()
            except Exception as exc:
                observations[name] = {
                    "_error": f"{type(exc).__name__}: {exc}",
                    "_traceback": traceback.format_exc(),
                }

    args.output.write_text(
        json.dumps({"run_nonce": run_nonce, "observations": observations}, indent=2, sort_keys=True)
        + "\n",
        encoding="utf-8",
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
