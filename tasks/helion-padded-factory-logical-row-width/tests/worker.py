#!/usr/bin/env python3
"""Observation-only unprivileged worker for helion-padded-factory-logical-row-width.

Runs as uid=65534 against a root-owned read-only snapshot of candidate `helion/`.
Completely offline, CPU-only (TRITON_INTERPRET=1), zero imports of `helion._testing`,
and zero references to PR-introduced internal names or attributes. Records raw
observed tensor outputs, generated Triton/TileIR source text, and CuTe backend
observations to `--output` JSON for grading in the trusted root parent.
"""

from __future__ import annotations

import argparse
from contextlib import ExitStack
from contextlib import contextmanager
import json
import os
from pathlib import Path
import sys
from typing import Any
from unittest.mock import patch

import torch
from torch.utils._triton import has_triton

import helion
import helion.language as hl


# ---------------------------------------------------------------------------
# Self-contained CPU Triton interpreter & bind contexts (no helion._testing)
# ---------------------------------------------------------------------------


def _interpret_triton_kernel(
    kernel: Any,
    grid: tuple[int, ...],
    *args: object,
    **kwargs: object,
) -> object:
    from triton.runtime.interpreter import InterpretedFunction
    from triton.runtime.interpreter import _patch_lang
    from triton.runtime.jit import JITFunction

    def device_call(
        function: Any, *values: object, **options: object
    ) -> object:
        interpreted = InterpretedFunction(function.fn)
        scope = _patch_lang(function.fn)
        try:
            return interpreted.rewrite()(*values, **options)
        finally:
            scope.restore()

    with patch.object(JITFunction, "__call__", device_call):
        return InterpretedFunction(kernel.fn)[grid](*args, **kwargs)


@contextmanager
def _cpu_triton_env() -> Any:
    """Force offline CPU-only Triton interpreter execution without CUDA."""
    from triton.runtime.jit import JITFunction

    def run(
        kernel: Any,
        *args: object,
        grid: tuple[int, ...],
        warmup: bool,
        **kwargs: object,
    ) -> object:
        if warmup:
            return None
        return _interpret_triton_kernel(kernel, grid, *args, **kwargs)

    prev_interpret = os.environ.get("TRITON_INTERPRET")
    os.environ["TRITON_INTERPRET"] = "1"
    has_triton.cache_clear()
    try:
        with ExitStack() as stack:
            stack.enter_context(patch.object(JITFunction, "run", run))
            stack.enter_context(patch("torch.cuda.is_available", return_value=False))
            stack.enter_context(
                patch(
                    "torch.cuda._lazy_init",
                    side_effect=AssertionError("GPU forbidden"),
                )
            )
            stack.enter_context(
                patch("helion._compat._target_device_capability", return_value=None)
            )
            stack.enter_context(
                patch("helion._compat._supports_maxnreg", return_value=False)
            )
            stack.enter_context(
                patch("helion._compat._supports_tensor_descriptor", return_value=False)
            )
            stack.enter_context(patch("helion._compat._is_hip", return_value=False))
            stack.enter_context(
                patch("helion.language.loops.use_tileir_tunables", return_value=False)
            )
            stack.enter_context(
                patch("helion.autotuner.config_spec.num_compute_units", return_value=128)
            )
            yield
    finally:
        if prev_interpret is None:
            os.environ.pop("TRITON_INTERPRET", None)
        else:
            os.environ["TRITON_INTERPRET"] = prev_interpret
        has_triton.cache_clear()


@contextmanager
def _cpu_bind_env(*, enable_tile: bool = False) -> Any:
    """CPU-only bind/codegen environment mirroring a modelled target without CUDA."""
    prev_tile = os.environ.get("ENABLE_TILE")
    if enable_tile:
        os.environ["ENABLE_TILE"] = "1"
    has_triton.cache_clear()
    try:
        with ExitStack() as stack:
            stack.enter_context(
                patch(
                    "helion._compiler.cute.backend.CuteBackend.validate_environment",
                    return_value=None,
                )
            )
            stack.enter_context(patch("torch.cuda.is_available", return_value=False))
            stack.enter_context(
                patch(
                    "torch.cuda._lazy_init",
                    side_effect=AssertionError("GPU forbidden"),
                )
            )
            stack.enter_context(
                patch("helion._compat._target_device_capability", return_value=(10, 0))
            )
            stack.enter_context(
                patch("helion._compat.target_device_capability", return_value=(10, 0))
            )
            stack.enter_context(
                patch(
                    "helion.runtime.kernel.target_device_capability",
                    return_value=(10, 0),
                )
            )
            stack.enter_context(
                patch(
                    "helion._compiler.compile_environment.target_device_capability",
                    return_value=(10, 0),
                )
            )
            stack.enter_context(
                patch("helion.autotuner.config_spec.device_num_sm", return_value=148)
            )
            stack.enter_context(patch("helion.runtime.get_num_sm", return_value=148))
            stack.enter_context(
                patch("helion._compat._supports_maxnreg", return_value=False)
            )
            stack.enter_context(
                patch("helion._compat._supports_tensor_descriptor", return_value=False)
            )
            stack.enter_context(patch("helion._compat._is_hip", return_value=False))
            stack.enter_context(
                patch("helion.language.loops.use_tileir_tunables", return_value=False)
            )
            stack.enter_context(
                patch("helion.autotuner.config_spec.num_compute_units", return_value=128)
            )
            yield
    finally:
        if enable_tile:
            if prev_tile is None:
                os.environ.pop("ENABLE_TILE", None)
            else:
                os.environ["ENABLE_TILE"] = prev_tile
        has_triton.cache_clear()


def _to_nested_list(t: torch.Tensor) -> Any:
    return t.detach().cpu().tolist()


def _run_case(fn: Any) -> dict[str, Any]:
    try:
        return {"ok": True, "value": fn()}
    except Exception as exc:
        return {
            "ok": False,
            "exc_type": type(exc).__name__,
            "exc_msg": str(exc),
        }


def _identity_scale(row: torch.Tensor) -> torch.Tensor:
    return row * 1.0


# ---------------------------------------------------------------------------
# Module-level Helion kernels (no closures; explicit static_shapes/backends)
# ---------------------------------------------------------------------------


@helion.kernel(backend="triton", static_shapes=True, autotune_effort="none")
def _k_mean(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    n = hl.specialize(weight.size(0))
    out = torch.empty_like(x)
    for rows in hl.tile(x.size(0)):
        acc = weight.new_zeros(n)
        values = x[rows, :]
        out[rows, :] = values * values.mean(-1)[:, None] + acc[None, :]
    return out


@helion.kernel(backend="triton", static_shapes=True, autotune_effort="none")
def _k_mean_literal_factory(x: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(x)
    for rows in hl.tile(x.size(0)):
        acc = x.new_zeros(96)
        values = x[rows, :]
        out[rows, :] = values * values.mean(-1)[:, None] + acc[None, :]
    return out


@helion.kernel(backend="triton", static_shapes=True, autotune_effort="none")
def _k_var(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    n = hl.specialize(weight.size(0))
    out = torch.empty_like(x)
    for rows in hl.tile(x.size(0)):
        acc = weight.new_zeros(n)
        values = x[rows, :]
        out[rows, :] = values * torch.var(values, -1, correction=0)[:, None] + acc[None, :]
    return out


@helion.kernel(backend="triton", static_shapes=True, autotune_effort="none")
def _k_std(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    n = hl.specialize(weight.size(0))
    out = torch.empty_like(x)
    for rows in hl.tile(x.size(0)):
        acc = weight.new_zeros(n)
        values = x[rows, :]
        out[rows, :] = values * torch.std(values, -1, correction=0)[:, None] + acc[None, :]
    return out


@helion.kernel(backend="triton", static_shapes=True, autotune_effort="none")
def _k_var_mean(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    n = hl.specialize(weight.size(0))
    out = torch.empty_like(x)
    for rows in hl.tile(x.size(0)):
        acc = weight.new_zeros(n)
        values = x[rows, :]
        variance, mean = torch.var_mean(values, -1, correction=0)
        out[rows, :] = values * (variance + mean)[:, None] + acc[None, :]
    return out


@helion.kernel(backend="triton", static_shapes=True, autotune_effort="none")
def _k_std_mean(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    n = hl.specialize(weight.size(0))
    out = torch.empty_like(x)
    for rows in hl.tile(x.size(0)):
        acc = weight.new_zeros(n)
        values = x[rows, :]
        stdev, mean = torch.std_mean(values, -1, correction=0)
        out[rows, :] = values * (stdev + mean)[:, None] + acc[None, :]
    return out


@helion.kernel(
    backend="triton",
    autotune_effort="none",
    ignore_warnings=[helion.exc.TensorOperationInWrapper],
)
def _k_rms_norm_bwd(
    grad_out: torch.Tensor,
    x: torch.Tensor,
    weight: torch.Tensor,
    rsqrt: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    m_block = hl.register_block_size(x.size(0))
    grad_x = torch.empty_like(x)
    grad_weight = x.new_empty(
        [(x.size(0) + m_block - 1) // m_block, *weight.shape], dtype=torch.float32
    )
    weight_shape = hl.specialize(weight.size(0))
    for mb_cta in hl.tile(x.size(0), block_size=m_block):
        grad_w_m = weight.new_zeros(weight_shape, dtype=torch.float32)
        for mb in hl.tile(mb_cta.begin, mb_cta.end):
            x_m = x[mb, :].to(torch.float32)
            do_m = grad_out[mb, :].to(torch.float32)
            rsqrt_m = rsqrt[mb, :].to(torch.float32)
            grad_w_m += (x_m * do_m * rsqrt_m).sum(0)
            w_m = weight[None, :].to(torch.float32)
            grad_x[mb, :] = (
                w_m * do_m * rsqrt_m
                - x_m * rsqrt_m**3 * (w_m * do_m * x_m).mean(-1)[:, None]
            ).to(x.dtype)
        grad_weight[mb_cta.id, :] = grad_w_m
    return grad_x, grad_weight.sum(0).to(weight.dtype)


@helion.kernel(backend="tileir", static_shapes=True, autotune_effort="none")
def _k_tileir_var_mean(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    n = hl.specialize(weight.size(0))
    out = torch.empty_like(x)
    for rows in hl.tile(x.size(0)):
        acc = weight.new_zeros(n)
        values = x[rows, :]
        variance, mean = torch.var_mean(values, -1, correction=0)
        out[rows, :] = values * (variance + mean)[:, None] + acc[None, :]
    return out


@helion.kernel(backend="tileir", static_shapes=True, autotune_effort="none")
def _k_tileir_mean(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    n = hl.specialize(weight.size(0))
    out = torch.empty_like(x)
    for rows in hl.tile(x.size(0)):
        acc = weight.new_zeros(n)
        values = x[rows, :]
        out[rows, :] = values * values.mean(-1)[:, None] + acc[None, :]
    return out


# Non-regression kernels (Triton)


@helion.kernel(backend="triton", static_shapes=True, autotune_effort="none")
def _k_explicit_range_slot(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(x)
    for rows in hl.tile(x.size(0)):
        acc = w.new_zeros(96)
        values = x[rows, :] + acc[None, :]
        out[rows, :] = values + w[hl.arange(96)].mean()
    return out


@helion.kernel(backend="triton", static_shapes=True, autotune_effort="none")
def _k_repeated_factory_axes(x: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(x)
    for rows in hl.tile(x.size(0)):
        v = hl.full([24, 24], 1.0, dtype=x.dtype)
        out[rows, :] = x[rows, :] + v.mean(-1)[None, :]
    return out


@helion.kernel(backend="triton", static_shapes=True, autotune_effort="none")
def _k_column_stats_slot(x: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(x)
    for rows in hl.tile(x.size(0)):
        acc = hl.full([96], 0.0, dtype=x.dtype)
        values = x[rows, :] + acc[None, :]
        variance, mean = torch.var_mean(values, 0, correction=0)
        out[rows, :] = values.sum(-1)[:, None] + (variance + mean)[None, :]
    return out


@helion.kernel(backend="triton", static_shapes=True, autotune_effort="none")
def _k_factory_size_in_shape(x: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(x)
    for rows in hl.tile(x.size(0)):
        v = hl.full([96], 1.0, dtype=x.dtype)
        extra = hl.full([rows, 2 * v.size(0)], 1.0, dtype=x.dtype)
        out[rows, :] = x[rows, :] + v[None, :] + extra.mean(-1)[:, None]
    return out


@helion.kernel(backend="triton", static_shapes=True, autotune_effort="none")
def _k_factory_shape_getattr(x: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(x)
    for rows in hl.tile(16):
        v = hl.full([96], 1.0, dtype=x.dtype)
        width = getattr(v, "shape")[0]  # noqa: B009
        scale = 1.0 if width > 64 else 2.0
        out[rows, :] = x[rows, :] + v[None, :] + scale * v.mean(0)
    return out


@helion.kernel(backend="triton", static_shapes=True, autotune_effort="none")
def _k_factory_len_guard(x: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(x)
    for rows in hl.tile(16):
        v = hl.full([96], 1.0, dtype=x.dtype)
        scale = 1.0 if len(v) > 64 else 2.0
        out[rows, :] = x[rows, :] + v[None, :] + scale * v.mean(0)
    return out


# CuTe serial row-nest non-regression kernels


@helion.kernel(
    backend="cute",
    autotune_effort="none",
    ignore_warnings=[helion.exc.TensorOperationInWrapper],
)
def _cute_rms_norm_bwd(
    grad_out: torch.Tensor,
    x: torch.Tensor,
    weight: torch.Tensor,
    rsqrt: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    m_block = hl.register_block_size(x.size(0))
    grad_x = torch.empty_like(x)
    grad_weight = x.new_empty(
        [(x.size(0) + m_block - 1) // m_block, *weight.shape], dtype=torch.float32
    )
    weight_shape = hl.specialize(weight.size(0))
    for mb_cta in hl.tile(x.size(0), block_size=m_block):
        grad_w_m = weight.new_zeros(weight_shape, dtype=torch.float32)
        for mb in hl.tile(mb_cta.begin, mb_cta.end):
            x_m = x[mb, :].to(torch.float32)
            do_m = grad_out[mb, :].to(torch.float32)
            rsqrt_m = rsqrt[mb, :].to(torch.float32)
            grad_w_m += (x_m * do_m * rsqrt_m).sum(0)
            w_m = weight[None, :].to(torch.float32)
            grad_x[mb, :] = (
                w_m * do_m * rsqrt_m
                - x_m * rsqrt_m**3 * (w_m * do_m * x_m).mean(-1)[:, None]
            ).to(x.dtype)
        grad_weight[mb_cta.id, :] = grad_w_m
    return grad_x, grad_weight.sum(0).to(weight.dtype)


@helion.kernel(
    backend="cute",
    autotune_effort="none",
    ignore_warnings=[helion.exc.TensorOperationInWrapper],
)
def _cute_sum_only_nest(
    grad_out: torch.Tensor,
    x: torch.Tensor,
    weight: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    m_block = hl.register_block_size(x.size(0))
    grad_x = torch.empty_like(x)
    partial = x.new_empty(
        [(x.size(0) + m_block - 1) // m_block, *weight.shape], dtype=torch.float32
    )
    n = hl.specialize(weight.size(0))
    for mb_cta in hl.tile(x.size(0), block_size=m_block):
        acc = weight.new_zeros(n, dtype=torch.float32)
        for mb in hl.tile(mb_cta.begin, mb_cta.end):
            x_m = x[mb, :].to(torch.float32)
            do_m = grad_out[mb, :].to(torch.float32)
            w_m = weight[None, :].to(torch.float32)
            acc += (x_m * do_m).sum(0)
            grad_x[mb, :] = (x_m * w_m * do_m).to(x.dtype)
        partial[mb_cta.id, :] = acc
    return grad_x, partial.sum(0)


@helion.kernel(
    backend="cute",
    autotune_effort="none",
    ignore_warnings=[helion.exc.TensorOperationInWrapper],
)
def _cute_two_row_loops(
    grad_out: torch.Tensor,
    x: torch.Tensor,
    weight: torch.Tensor,
    rsqrt: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    m_block = hl.register_block_size(x.size(0))
    grad_x = torch.empty_like(x)
    partial = x.new_empty(
        [(x.size(0) + m_block - 1) // m_block, *weight.shape], dtype=torch.float32
    )
    n = hl.specialize(weight.size(0))
    for mb_cta in hl.tile(x.size(0), block_size=m_block):
        acc = weight.new_zeros(n, dtype=torch.float32)
        for mb in hl.tile(mb_cta.begin, mb_cta.end):
            x_m = x[mb, :].to(torch.float32)
            do_m = grad_out[mb, :].to(torch.float32)
            acc += (x_m * do_m * rsqrt[mb, :].to(torch.float32)).sum(0)
        for mb in hl.tile(mb_cta.begin, mb_cta.end):
            x_m = x[mb, :].to(torch.float32)
            do_m = grad_out[mb, :].to(torch.float32)
            r_m = rsqrt[mb, :].to(torch.float32)
            w_m = weight[None, :].to(torch.float32)
            grad_x[mb, :] = (
                w_m * do_m * r_m - x_m * r_m**3 * (w_m * do_m * x_m).mean(-1)[:, None]
            ).to(x.dtype)
        partial[mb_cta.id, :] = acc
    return grad_x, partial.sum(0)


@helion.kernel(
    backend="cute",
    autotune_effort="none",
    ignore_warnings=[helion.exc.TensorOperationInWrapper],
)
def _cute_arange_call(
    grad_out: torch.Tensor,
    x: torch.Tensor,
    weight: torch.Tensor,
    rsqrt: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    m_block = hl.register_block_size(x.size(0))
    grad_x = torch.empty_like(x)
    partial = x.new_empty(
        [(x.size(0) + m_block - 1) // m_block, *weight.shape], dtype=torch.float32
    )
    n = hl.specialize(weight.size(0))
    for mb_cta in hl.tile(x.size(0), block_size=m_block):
        acc = weight.new_zeros(n, dtype=torch.float32)
        for mb in hl.tile(mb_cta.begin, mb_cta.end):
            x_m = x[mb, :].to(torch.float32)
            do_m = grad_out[mb, :].to(torch.float32)
            r_m = rsqrt[mb, :].to(torch.float32) + hl.arange(n)[None, :] * 0.0
            acc += (x_m * do_m * r_m).sum(0)
            w_m = weight[None, :].to(torch.float32)
            grad_x[mb, :] = (
                w_m * do_m * r_m - x_m * r_m**3 * (w_m * do_m * x_m).mean(-1)[:, None]
            ).to(x.dtype)
        partial[mb_cta.id, :] = acc
    return grad_x, partial.sum(0)


@helion.kernel(
    backend="cute",
    autotune_effort="none",
    ignore_warnings=[helion.exc.TensorOperationInWrapper],
)
def _cute_helper_call(
    grad_out: torch.Tensor,
    x: torch.Tensor,
    weight: torch.Tensor,
    rsqrt: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    m_block = hl.register_block_size(x.size(0))
    grad_x = torch.empty_like(x)
    partial = x.new_empty(
        [(x.size(0) + m_block - 1) // m_block, *weight.shape], dtype=torch.float32
    )
    n = hl.specialize(weight.size(0))
    for mb_cta in hl.tile(x.size(0), block_size=m_block):
        acc = weight.new_zeros(n, dtype=torch.float32)
        for mb in hl.tile(mb_cta.begin, mb_cta.end):
            x_m = x[mb, :].to(torch.float32)
            do_m = grad_out[mb, :].to(torch.float32)
            r_m = _identity_scale(rsqrt[mb, :].to(torch.float32))
            acc += (x_m * do_m * r_m).sum(0)
            w_m = weight[None, :].to(torch.float32)
            grad_x[mb, :] = (
                w_m * do_m * r_m - x_m * r_m**3 * (w_m * do_m * x_m).mean(-1)[:, None]
            ).to(x.dtype)
        partial[mb_cta.id, :] = acc
    return grad_x, partial.sum(0)


@helion.kernel(
    backend="cute",
    autotune_effort="none",
    ignore_warnings=[helion.exc.TensorOperationInWrapper],
)
def _cute_matmul_operator(
    grad_out: torch.Tensor,
    x: torch.Tensor,
    weight: torch.Tensor,
    rsqrt: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    m_block = hl.register_block_size(x.size(0))
    grad_x = torch.empty_like(x)
    partial = x.new_empty(
        [(x.size(0) + m_block - 1) // m_block, *weight.shape], dtype=torch.float32
    )
    n = hl.specialize(weight.size(0))
    for mb_cta in hl.tile(x.size(0), block_size=m_block):
        acc = weight.new_zeros(n, dtype=torch.float32)
        for mb in hl.tile(mb_cta.begin, mb_cta.end):
            x_m = x[mb, :].to(torch.float32)
            do_m = grad_out[mb, :].to(torch.float32)
            r_m = rsqrt[mb, :].to(torch.float32) + (x_m @ acc[:, None]) * 0.0
            acc += (x_m * do_m * r_m).sum(0)
            w_m = weight[None, :].to(torch.float32)
            grad_x[mb, :] = (
                w_m * do_m * r_m - x_m * r_m**3 * (w_m * do_m * x_m).mean(-1)[:, None]
            ).to(x.dtype)
        partial[mb_cta.id, :] = acc
    return grad_x, partial.sum(0)


@helion.kernel(
    backend="cute",
    autotune_effort="none",
    ignore_warnings=[helion.exc.TensorOperationInWrapper],
)
def _cute_while_row_loop(
    grad_out: torch.Tensor,
    x: torch.Tensor,
    weight: torch.Tensor,
    rsqrt: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    m_block = hl.register_block_size(x.size(0))
    grad_x = torch.empty_like(x)
    partial = x.new_empty(
        [(x.size(0) + m_block - 1) // m_block, *weight.shape], dtype=torch.float32
    )
    n = hl.specialize(weight.size(0))
    for mb in hl.tile(x.size(0), block_size=m_block):
        acc = weight.new_zeros(n, dtype=torch.float32)
        steps = weight[0] * 0.0
        while steps < 1.0:
            x_m = x[mb, :].to(torch.float32)
            do_m = grad_out[mb, :].to(torch.float32)
            r_m = rsqrt[mb, :].to(torch.float32)
            acc = acc + (x_m * do_m * r_m).sum(0)
            w_m = weight[None, :].to(torch.float32)
            grad_x[mb, :] = (
                w_m * do_m * r_m - x_m * r_m**3 * (w_m * do_m * x_m).mean(-1)[:, None]
            ).to(x.dtype)
            steps = steps + 1.0
        partial[mb.id, :] = acc
    return grad_x, partial.sum(0)


# ---------------------------------------------------------------------------
# Observation collection
# ---------------------------------------------------------------------------


def _run_compiled(
    kernel: Any,
    args: tuple[torch.Tensor, ...],
    config: helion.Config,
) -> Any:
    bound = kernel.bind(args)
    compiled = bound.compile_config(config)
    return compiled(*args)


def _collect_observations(params: dict[str, Any]) -> dict[str, Any]:
    obs: dict[str, Any] = {
        "run_nonce": params["run_nonce"],
        "meta": {
            "torch_version": torch.__version__,
            "python_version": sys.version,
        },
        "cases": {},
    }
    cases = obs["cases"]

    # 1. Triton numerical row statistics across ops, schedules, and widths
    with _cpu_triton_env():
        def _case_triton_stats_96() -> dict[str, Any]:
            x = torch.tensor(params["stats96_x"], dtype=torch.float32)
            w = torch.tensor(params["stats96_w"], dtype=torch.float32)
            results: dict[str, Any] = {"ops": {}}
            for name, fn in (
                ("mean", _k_mean),
                ("var", _k_var),
                ("std", _k_std),
                ("var_mean", _k_var_mean),
                ("std_mean", _k_std_mean),
            ):
                per_sched: dict[str, Any] = {}
                for sched_name, chunk in (("unrolled", None), ("rolled", 32)):
                    cfg = helion.Config(block_sizes=[8], reduction_loops=[chunk])
                    out = _run_compiled(fn, (x, w), cfg)
                    per_sched[sched_name] = _to_nested_list(out)
                results["ops"][name] = per_sched
            lit_out = _run_compiled(
                _k_mean_literal_factory,
                (x,),
                helion.Config(block_sizes=[8], reduction_loops=[None]),
            )
            results["mean_literal_factory"] = _to_nested_list(lit_out)
            return results

        cases["triton_stats_96"] = _run_case(_case_triton_stats_96)

        def _case_triton_multi_width() -> dict[str, Any]:
            entries: dict[str, Any] = {}
            for width, chunk in ((48, 16), (80, 32), (100, 32)):
                spec = params["multi_width"][str(width)]
                x = torch.tensor(spec["x"], dtype=torch.float32)
                w = torch.tensor(spec["w"], dtype=torch.float32)
                per_sched: dict[str, Any] = {}
                for sched_name, rloop in (("unrolled", None), ("rolled", chunk)):
                    cfg = helion.Config(block_sizes=[8], reduction_loops=[rloop])
                    out = _run_compiled(_k_var_mean, (x, w), cfg)
                    per_sched[sched_name] = _to_nested_list(out)
                entries[str(width)] = per_sched
            return entries

        cases["triton_multi_width"] = _run_case(_case_triton_multi_width)

        def _case_rms_norm_bwd() -> dict[str, Any]:
            entries: dict[str, Any] = {}
            for key, m_blk in (("32x96", 32), ("16x48", 16)):
                spec = params["rms_norm_bwd"][key]
                x = torch.tensor(spec["x"], dtype=torch.float32)
                w = torch.tensor(spec["w"], dtype=torch.float32)
                grad = torch.tensor(spec["grad"], dtype=torch.float32)
                inv_rms = torch.tensor(spec["inv_rms"], dtype=torch.float32)
                cfg = helion.Config(block_sizes=[m_blk, 1])
                gx, gw = _run_compiled(_k_rms_norm_bwd, (grad, x, w, inv_rms), cfg)
                entries[key] = {
                    "grad_x": _to_nested_list(gx),
                    "grad_w": _to_nested_list(gw),
                }
            return entries

        cases["rms_norm_bwd"] = _run_case(_case_rms_norm_bwd)

        # 2. Triton non-regression guards (must keep existing layout & slots)
        def _case_non_regression_guards() -> dict[str, Any]:
            gp = params["guards"]
            x96 = torch.tensor(gp["x96"], dtype=torch.float32)
            w96 = torch.tensor(gp["w96"], dtype=torch.float32)
            x24 = torch.tensor(gp["x24"], dtype=torch.float32)
            x8 = torch.tensor(gp["x8"], dtype=torch.float32)

            out_range = _run_compiled(
                _k_explicit_range_slot,
                (x96, w96),
                helion.Config(block_sizes=[8], reduction_loops=[None]),
            )
            out_rep = _run_compiled(
                _k_repeated_factory_axes,
                (x24,),
                helion.Config(block_sizes=[8], reduction_loops=[None]),
            )
            out_col = _run_compiled(
                _k_column_stats_slot,
                (x8,),
                helion.Config(block_sizes=[8], reduction_loops=[None]),
            )
            out_size = _run_compiled(
                _k_factory_size_in_shape,
                (x96,),
                helion.Config(block_sizes=[8]),
            )
            out_getattr = _run_compiled(
                _k_factory_shape_getattr,
                (x96,),
                helion.Config(block_sizes=[8]),
            )
            out_len = _run_compiled(
                _k_factory_len_guard,
                (x96,),
                helion.Config(block_sizes=[8]),
            )
            return {
                "explicit_range_slot": _to_nested_list(out_range),
                "repeated_factory_axes": _to_nested_list(out_rep),
                "column_stats_slot": _to_nested_list(out_col),
                "factory_size_in_shape": _to_nested_list(out_size),
                "factory_shape_getattr": _to_nested_list(out_getattr),
                "factory_len_guard": _to_nested_list(out_len),
            }

        cases["non_regression_guards"] = _run_case(_case_non_regression_guards)

    # 3. Triton & built-in TileIR generated code inspection (CPU only)
    def _collect_codegen(backend_name: str, vm_k: Any, m_k: Any) -> dict[str, Any]:
        with _cpu_bind_env(enable_tile=(backend_name == "tileir")):
            x = torch.ones((17, 96), dtype=torch.float32)
            w = torch.ones((96,), dtype=torch.float32)
            bound_vm = vm_k._bind_isolated((x, w))
            bound_m = m_k._bind_isolated((x, w))
            rolled_cfg = helion.Config(block_sizes=[8], reduction_loops=[32])
            unrolled_cfg = helion.Config(block_sizes=[8], reduction_loops=[None])
            return {
                "var_mean_rolled": bound_vm.to_code(rolled_cfg),
                "var_mean_unrolled": bound_vm.to_code(unrolled_cfg),
                "mean_rolled": bound_m.to_code(rolled_cfg),
                "mean_unrolled": bound_m.to_code(unrolled_cfg),
            }

    cases["triton_codegen"] = _run_case(
        lambda: _collect_codegen("triton", _k_var_mean, _k_mean)
    )
    cases["tileir_codegen"] = _run_case(
        lambda: _collect_codegen("tileir", _k_tileir_var_mean, _k_tileir_mean)
    )

    # 4. CuTe serial row-nest non-regression (CPU only, no cutlass)
    def _case_cute_non_regression() -> dict[str, Any]:
        from helion._compiler.backend_registry import get_backend

        with _cpu_bind_env(enable_tile=False):
            cute_backend = get_backend("cute")
            cols = 2560
            rows = 32
            x = torch.empty((rows, cols), dtype=torch.float32)
            g = torch.empty((rows, cols), dtype=torch.float32)
            w = torch.empty((cols,), dtype=torch.float32)
            r = torch.empty((rows, 1), dtype=torch.float32)

            def _probe(kernel: Any, args: tuple[torch.Tensor, ...]) -> dict[str, Any]:
                bound = kernel._bind_isolated(args)
                return {
                    "joins": bool(cute_backend.joins_factory_extents(bound.host_function)),
                    "joined_extents": sorted(bound.env.factory_joined_extents),
                }

            return {
                "rms_norm_bwd": _probe(_cute_rms_norm_bwd, (g, x, w, r)),
                "sum_only_nest": _probe(_cute_sum_only_nest, (g, x, w)),
                "two_row_loops": _probe(_cute_two_row_loops, (g, x, w, r)),
                "arange_call": _probe(_cute_arange_call, (g, x, w, r)),
                "helper_call": _probe(_cute_helper_call, (g, x, w, r)),
                "matmul_operator": _probe(_cute_matmul_operator, (g, x, w, r)),
                "while_row_loop": _probe(_cute_while_row_loop, (g, x, w, r)),
            }

    cases["cute_non_regression"] = _run_case(_case_cute_non_regression)

    return obs


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args(argv)

    params = json.loads(args.input.read_text(encoding="utf-8"))
    observations = _collect_observations(params)
    args.output.write_text(
        json.dumps(observations, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
