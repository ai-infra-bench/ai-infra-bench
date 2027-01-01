#!/usr/bin/env python3
"""Observation-only unprivileged worker for helion-whole-tile-mask-elision.

Runs as uid=65534 against a root-owned read-only snapshot of candidate `helion/`.
Compiles Helion kernels on CPU and records raw generated source code (never
pass/fail verdicts) to `--output` JSON for the trusted root grader.
"""

from __future__ import annotations

import argparse
from contextlib import ExitStack
import json
from pathlib import Path
import sys
from typing import Any
from unittest.mock import patch

import torch

import helion
from helion import _compat
from helion._compiler import indexing_strategy
from helion._compiler.backend import Backend
from helion._compiler.metal.backend import MetalBackend
from helion._compiler.triton.backend import TritonBackend
import helion.language as hl


# --- Module-level Helion kernels (no closures) ---


@helion.kernel(backend="triton", static_shapes=True, autotune_effort="none")
def k_block_sparse_row_sum(
    x: torch.Tensor,
    blocks: torch.Tensor,
    span: hl.constexpr,
    stride: hl.constexpr,
) -> torch.Tensor:
    m, n = x.shape
    out = torch.zeros([m], dtype=torch.float32, device=x.device)
    bn = hl.register_block_size(span)
    for tile_m in hl.tile(m):
        acc = hl.zeros([tile_m], dtype=torch.float32)
        for b in hl.tile(blocks.size(0), block_size=1):
            start = blocks[b.id] * stride
            end = torch.minimum(start + span, start.new_full([], n))
            for tile_n in hl.tile(start, end, block_size=bn):
                acc = acc + torch.sum(x[tile_m, tile_n], dim=-1)
        out[tile_m] = acc
    return out


@helion.kernel(backend="triton", static_shapes=True, autotune_effort="none")
def k_block_sparse_store(
    x: torch.Tensor,
    blocks: torch.Tensor,
    span: hl.constexpr,
    stride: hl.constexpr,
) -> torch.Tensor:
    m, n = x.shape
    out = torch.zeros_like(x)
    bn = hl.register_block_size(span)
    for tile_m in hl.tile(m):
        for b in hl.tile(blocks.size(0), block_size=1):
            start = blocks[b.id] * stride
            end = torch.minimum(start + span, start.new_full([], n))
            for tile_n in hl.tile(start, end, block_size=bn):
                out[tile_m, tile_n] = x[tile_m, tile_n] * 2
    return out


@helion.kernel(backend="triton", static_shapes=True, autotune_effort="none")
def k_affine_clamp_cast(
    x: torch.Tensor,
    blocks_i64: torch.Tensor,
    stride: hl.constexpr,
    shift: hl.constexpr,
    span: hl.constexpr,
) -> torch.Tensor:
    m, n = x.shape
    out = torch.zeros([m], dtype=torch.float32, device=x.device)
    bn = hl.register_block_size(span)
    for tile_m in hl.tile(m):
        acc = hl.zeros([tile_m], dtype=torch.float32)
        for b in hl.tile(blocks_i64.size(0), block_size=1):
            narrow = (blocks_i64[b.id] * stride).to(torch.int32)
            start = torch.clamp_min(narrow - shift, 0)
            end = torch.clamp(start + span, 0, n)
            for tile_n in hl.tile(start, end, block_size=bn):
                acc = acc + torch.sum(x[tile_m, tile_n], dim=-1)
        out[tile_m] = acc
    return out


@helion.kernel(backend="triton", static_shapes=True, autotune_effort="none")
def k_neg_max_alpha(
    x: torch.Tensor,
    blocks: torch.Tensor,
    stride: hl.constexpr,
    step_size: hl.constexpr,
    alpha_val: hl.constexpr,
) -> torch.Tensor:
    m, n = x.shape
    out = torch.zeros([m], dtype=torch.float32, device=x.device)
    bn = hl.register_block_size(stride)
    for tile_m in hl.tile(m):
        acc = hl.zeros([tile_m], dtype=torch.float32)
        for b in hl.tile(blocks.size(0), block_size=1):
            neg_b = -blocks[b.id]
            start = torch.maximum(neg_b * stride, hl.full([], 0, dtype=torch.int32))
            delta = blocks[b.id] * step_size
            if alpha_val == 1:
                added = torch.add(start, delta)
            else:
                added = torch.add(start, delta, alpha=alpha_val)
            end = torch.minimum(added, start.new_full([], n))
            for tile_n in hl.tile(start, end, block_size=bn):
                acc = acc + torch.sum(x[tile_m, tile_n], dim=-1)
        out[tile_m] = acc
    return out


@helion.kernel(backend="triton", static_shapes=True, autotune_effort="none")
def k_product_factors(
    x: torch.Tensor,
    blocks: torch.Tensor,
    f1: hl.constexpr,
    f2: hl.constexpr,
) -> torch.Tensor:
    m, n = x.shape
    out = torch.zeros([m], dtype=torch.float32, device=x.device)
    bn = hl.register_block_size(f1 * f2)
    for tile_m in hl.tile(m):
        acc = hl.zeros([tile_m], dtype=torch.float32)
        for b in hl.tile(blocks.size(0), block_size=1):
            start = (blocks[b.id] * f1) * f2
            end = torch.minimum(start + (f1 * f2), start.new_full([], n))
            for tile_n in hl.tile(start, end, block_size=bn):
                acc = acc + torch.sum(x[tile_m, tile_n], dim=-1)
        out[tile_m] = acc
    return out


@helion.kernel(backend="triton", static_shapes=True, autotune_effort="none")
def k_2d_mixed_store(
    x: torch.Tensor,
    row_blocks: torch.Tensor,
    col_blocks: torch.Tensor,
    r_span: hl.constexpr,
    c_span: hl.constexpr,
    stride: hl.constexpr,
    bn: hl.constexpr,
) -> torch.Tensor:
    m, n = x.shape
    out = torch.zeros_like(x)
    for b in hl.tile(row_blocks.size(0), block_size=1):
        sr = row_blocks[b.id] * stride
        er = torch.minimum(sr + r_span, sr.new_full([], m))
        sc = col_blocks[b.id] * stride
        ec = torch.minimum(sc + c_span, sc.new_full([], n))
        for tile_r, tile_c in hl.tile([sr, sc], [er, ec], block_size=[bn, bn]):
            out[tile_r, tile_c] = x[tile_r, tile_c] * 2
    return out


@helion.kernel(
    backend="triton",
    static_shapes=False,
    index_dtype=torch.int32,
    autotune_effort="none",
)
def k_wide_end_fill(
    x: torch.Tensor,
    out: torch.Tensor,
    scale: int,
    variant: hl.constexpr,
) -> torch.Tensor:
    m, _ = out.shape
    for tile_m in hl.tile(m):
        if variant == 2:
            value = x[0]
            zero = hl.full([1], 0, dtype=torch.int32)
            picked = torch.where(value < 0, value, zero).reshape(())
            end = torch.clamp_max(picked * hl.full([], 4, dtype=torch.int32), 0)
        else:
            end = torch.clamp_max((x[0] * 4) * scale, 0)
            if variant == 1:
                end = torch.ops.prims.convert_element_type.default(end, torch.int32)
            elif variant == 3:
                end = end.to(torch.int32)
        for tile_n in hl.tile(0, end, block_size=4):
            out[tile_m, tile_n] = torch.ones(
                [tile_m, tile_n], dtype=out.dtype, device=out.device
            )
    return out


@helion.kernel(backend="triton", static_shapes=True, autotune_effort="none")
def k_float_cast_bounds(
    x: torch.Tensor,
    blocks_f32: torch.Tensor,
    stride_f: hl.constexpr,
    span: hl.constexpr,
    bn: hl.constexpr,
) -> torch.Tensor:
    m, n = x.shape
    out = torch.zeros([m], dtype=torch.float32, device=x.device)
    for tile_m in hl.tile(m):
        acc = hl.zeros([tile_m], dtype=torch.float32)
        for b in hl.tile(blocks_f32.size(0), block_size=1):
            start = (blocks_f32[b.id] * stride_f).to(torch.int32)
            end = torch.minimum(start + span, start.new_full([], n))
            for tile_n in hl.tile(start, end, block_size=bn):
                acc = acc + torch.sum(x[tile_m, tile_n], dim=-1)
        out[tile_m] = acc
    return out


@helion.kernel(backend="triton", static_shapes=True, autotune_effort="none")
def k_bool_offset_bounds(
    x: torch.Tensor,
    blocks: torch.Tensor,
    stride: hl.constexpr,
    span: hl.constexpr,
    bn: hl.constexpr,
) -> torch.Tensor:
    m, n = x.shape
    out = torch.zeros([m], dtype=torch.float32, device=x.device)
    for tile_m in hl.tile(m):
        acc = hl.zeros([tile_m], dtype=torch.float32)
        for b in hl.tile(blocks.size(0), block_size=1):
            flag = (blocks[b.id] > 0).to(torch.int32)
            start = blocks[b.id] * stride + flag
            end = torch.minimum(start + span, start.new_full([], n))
            for tile_n in hl.tile(start, end, block_size=bn):
                acc = acc + torch.sum(x[tile_m, tile_n], dim=-1)
        out[tile_m] = acc
    return out


@helion.kernel(backend="triton", static_shapes=True, autotune_effort="none")
def k_unaligned_clamp_bound(
    x: torch.Tensor,
    blocks: torch.Tensor,
    stride: hl.constexpr,
    span: hl.constexpr,
    min_bound: hl.constexpr,
    bn: hl.constexpr,
) -> torch.Tensor:
    m, n = x.shape
    out = torch.zeros([m], dtype=torch.float32, device=x.device)
    for tile_m in hl.tile(m):
        acc = hl.zeros([tile_m], dtype=torch.float32)
        for b in hl.tile(blocks.size(0), block_size=1):
            start = torch.clamp_min(blocks[b.id] * stride, min_bound)
            end = torch.minimum(start + span, start.new_full([], n))
            for tile_n in hl.tile(start, end, block_size=bn):
                acc = acc + torch.sum(x[tile_m, tile_n], dim=-1)
        out[tile_m] = acc
    return out


@helion.kernel(backend="triton", static_shapes=True, autotune_effort="none")
def k_jagged_bounds(
    x: torch.Tensor,
    lens: torch.Tensor,
    stride: hl.constexpr,
) -> torch.Tensor:
    m, n = x.shape
    out = torch.zeros([m], dtype=torch.float32, device=x.device)
    for tile_m in hl.tile(m):
        acc = hl.zeros([tile_m], dtype=torch.float32)
        row_lens = torch.minimum(
            lens[tile_m] * stride, torch.full_like(lens[tile_m], n)
        )
        for tile_n in hl.jagged_tile(row_lens):
            acc = acc + torch.sum(x[tile_m, tile_n], dim=-1)
        out[tile_m] = acc
    return out


def _cpu_codegen_stack() -> ExitStack:
    stack = ExitStack()
    for name, value in (
        ("torch.cuda.is_available", False),
        ("helion._compat._supports_maxnreg", False),
        ("helion._compat._supports_tensor_descriptor", False),
        ("helion._compat._is_hip", False),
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
    return stack


def _run_case(fn: Any) -> dict[str, Any]:
    try:
        return {"ok": True, "code": fn()}
    except Exception as exc:
        return {
            "ok": False,
            "exc_type": type(exc).__name__,
            "exc_msg": str(exc),
        }


def _collect_observations(params: dict[str, Any]) -> dict[str, Any]:
    m_rows: int = int(params["m_rows"])
    m_block: int = int(params["m_block"])
    block_n: int = int(params["block_n"])
    n_exact: int = int(params["n_exact"])
    n_partial: int = int(params["n_partial"])
    span_exact: int = int(params["span_exact"])
    stride_exact: int = int(params["stride_exact"])
    span_clamped: int = int(params["span_clamped"])
    stride_clamped: int = int(params["stride_clamped"])
    span_partial: int = int(params["span_partial"])
    stride_partial: int = int(params["stride_partial"])
    num_blocks: int = int(params["num_blocks"])
    wide_scale: int = int(params["wide_scale"])

    obs: dict[str, Any] = {
        "run_nonce": params["run_nonce"],
        "meta": {
            "torch_file": str(getattr(torch, "__file__", "")),
            "helion_file": str(getattr(helion, "__file__", "")),
            "triton_in_sys_modules": "triton" in sys.modules,
        },
        "cases": {},
    }

    with _cpu_codegen_stack():
        x_exact = torch.zeros(m_rows, n_exact)
        x_partial = torch.zeros(m_rows, n_partial)
        b_i32 = torch.zeros(num_blocks, dtype=torch.int32)
        b_i64 = torch.zeros(num_blocks, dtype=torch.int64)
        b_u32 = torch.zeros(num_blocks, dtype=torch.uint32)
        b_f32 = torch.zeros(num_blocks, dtype=torch.float32)

        cfg_bn_m = helion.Config(block_sizes=[block_n, m_block])

        # --- Positive cases ---
        obs["cases"]["pos_block_sparse_exact"] = _run_case(
            lambda: k_block_sparse_row_sum._bind_isolated(
                (x_exact, b_i32, span_exact, stride_exact)
            ).to_triton_code(cfg_bn_m)
        )
        obs["cases"]["pos_block_sparse_clamped"] = _run_case(
            lambda: k_block_sparse_row_sum._bind_isolated(
                (x_exact, b_i32, span_clamped, stride_clamped)
            ).to_triton_code(cfg_bn_m)
        )
        obs["cases"]["pos_block_sparse_wide_span"] = _run_case(
            lambda: k_block_sparse_row_sum._bind_isolated(
                (x_exact, b_i32, 1 << 20, 1 << 20)
            ).to_triton_code(cfg_bn_m)
        )
        obs["cases"]["pos_affine_clamp_cast"] = _run_case(
            lambda: k_affine_clamp_cast._bind_isolated(
                (x_exact, b_i64, stride_exact, block_n, span_exact)
            ).to_triton_code(cfg_bn_m)
        )
        obs["cases"]["pos_neg_max_alpha"] = _run_case(
            lambda: k_neg_max_alpha._bind_isolated(
                (x_exact, b_i32, stride_exact, block_n, 1)
            ).to_triton_code(cfg_bn_m)
        )
        obs["cases"]["pos_product_factors"] = _run_case(
            lambda: k_product_factors._bind_isolated(
                (x_exact, b_i32, 4, block_n // 4)
            ).to_triton_code(cfg_bn_m)
        )

        def _case_int64_index() -> str:
            k64 = helion.kernel(
                k_block_sparse_row_sum.fn,
                backend="triton",
                static_shapes=True,
                autotune_effort="none",
                index_dtype=torch.int64,
            )
            return k64._bind_isolated(
                (x_exact, b_i64, span_exact, stride_exact)
            ).to_triton_code(cfg_bn_m)

        obs["cases"]["pos_int64_index_dtype"] = _run_case(_case_int64_index)

        def _case_block_ptr(span_val: int) -> str:
            bound = k_block_sparse_store._bind_isolated(
                (x_exact, b_i32, span_val, stride_exact)
            )
            with (
                patch.object(_compat, "_supports_block_ptr", lambda: True, create=True),
                patch.object(
                    indexing_strategy, "block_ptr_offsets_must_fit_int32", lambda: True, create=True
                ),
            ):
                return bound.to_triton_code(
                    helion.Config(block_sizes=[block_n, m_block], indexing="block_ptr")
                )

        obs["cases"]["pos_block_ptr_store_whole"] = _run_case(
            lambda: _case_block_ptr(span_exact)
        )
        obs["cases"]["pos_2d_mixed_store"] = _run_case(
            lambda: k_2d_mixed_store._bind_isolated(
                (
                    torch.zeros(n_exact, n_exact),
                    b_i32,
                    b_i32,
                    span_exact,
                    span_partial,
                    stride_exact,
                    block_n,
                )
            ).to_triton_code(helion.Config(block_sizes=[]))
        )

        # --- Deep Soundness Guards ---
        obs["cases"]["sound_partial_n"] = _run_case(
            lambda: k_block_sparse_row_sum._bind_isolated(
                (x_partial, b_i32, span_exact, stride_exact)
            ).to_triton_code(cfg_bn_m)
        )
        obs["cases"]["sound_partial_span"] = _run_case(
            lambda: k_block_sparse_row_sum._bind_isolated(
                (x_exact, b_i32, span_partial, stride_exact)
            ).to_triton_code(cfg_bn_m)
        )
        obs["cases"]["sound_partial_stride"] = _run_case(
            lambda: k_block_sparse_row_sum._bind_isolated(
                (x_exact, b_i32, span_exact, stride_partial)
            ).to_triton_code(cfg_bn_m)
        )
        obs["cases"]["sound_odd_alpha"] = _run_case(
            lambda: k_neg_max_alpha._bind_isolated(
                (x_exact, b_i32, stride_exact, block_n // 2, 3)
            ).to_triton_code(cfg_bn_m)
        )
        obs["cases"]["sound_block_ptr_store_partial"] = _run_case(
            lambda: _case_block_ptr(span_partial)
        )

        # FX-traced int32 / Triton-computed int64 traps
        out_wide = torch.zeros(4, 64)
        cfg_wide = helion.Config(block_sizes=[4])
        obs["cases"]["sound_wide_host_mul"] = _run_case(
            lambda: k_wide_end_fill._bind_isolated(
                (
                    torch.tensor([-268435455], dtype=torch.int32),
                    out_wide,
                    wide_scale,
                    0,
                )
            ).to_triton_code(cfg_wide)
        )
        obs["cases"]["sound_wide_noop_cast_prim"] = _run_case(
            lambda: k_wide_end_fill._bind_isolated(
                (
                    torch.tensor([-268435455], dtype=torch.int32),
                    out_wide,
                    wide_scale,
                    1,
                )
            ).to_triton_code(cfg_wide)
        )
        obs["cases"]["sound_wide_noop_cast_to"] = _run_case(
            lambda: k_wide_end_fill._bind_isolated(
                (
                    torch.tensor([-268435455], dtype=torch.int32),
                    out_wide,
                    wide_scale,
                    3,
                )
            ).to_triton_code(cfg_wide)
        )
        obs["cases"]["sound_wide_where_i64_i32"] = _run_case(
            lambda: k_wide_end_fill._bind_isolated(
                (
                    torch.tensor([-(2**32) + 16], dtype=torch.int64),
                    out_wide,
                    1,
                    2,
                )
            ).to_triton_code(cfg_wide)
        )

        # Unsigned index_dtype=torch.uint32 trap
        def _case_uint32_index() -> str:
            ku32 = helion.kernel(
                k_block_sparse_row_sum.fn,
                backend="triton",
                static_shapes=True,
                autotune_effort="none",
                index_dtype=torch.uint32,
            )
            return ku32._bind_isolated(
                (x_exact, b_u32, span_exact, stride_exact)
            ).to_triton_code(cfg_bn_m)

        obs["cases"]["sound_unsigned_index_uint32"] = _run_case(_case_uint32_index)

        # int64 bounds on int32 index dtype
        obs["cases"]["sound_int64_bounds_on_int32_index"] = _run_case(
            lambda: k_block_sparse_row_sum._bind_isolated(
                (x_exact, b_i64, span_exact, stride_exact)
            ).to_triton_code(cfg_bn_m)
        )

        # Float arithmetic cast to int32
        obs["cases"]["sound_float_cast_bounds"] = _run_case(
            lambda: k_float_cast_bounds._bind_isolated(
                (x_exact, b_f32, float(stride_exact), span_exact, block_n)
            ).to_triton_code(helion.Config(block_sizes=[m_block]))
        )

        # Dynamic SymInt N (static_shapes=False)
        def _case_dynamic_n() -> str:
            k_dyn = helion.kernel(
                k_block_sparse_row_sum.fn,
                backend="triton",
                static_shapes=False,
                autotune_effort="none",
            )
            return k_dyn._bind_isolated(
                (x_exact, b_i32, span_exact, stride_exact)
            ).to_triton_code(cfg_bn_m)

        obs["cases"]["sound_dynamic_n_symint"] = _run_case(_case_dynamic_n)

        # Bool-derived offset
        obs["cases"]["sound_bool_offset_bounds"] = _run_case(
            lambda: k_bool_offset_bounds._bind_isolated(
                (x_exact, b_i32, stride_exact, span_exact, block_n)
            ).to_triton_code(helion.Config(block_sizes=[m_block]))
        )

        # Unaligned clamp bound
        obs["cases"]["sound_unaligned_clamp_bound"] = _run_case(
            lambda: k_unaligned_clamp_bound._bind_isolated(
                (x_exact, b_i32, stride_exact, span_exact, block_n // 2, block_n)
            ).to_triton_code(helion.Config(block_sizes=[m_block]))
        )

        # Jagged tile
        obs["cases"]["sound_jagged_tile"] = _run_case(
            lambda: k_jagged_bounds._bind_isolated(
                (x_exact, torch.zeros(m_rows, dtype=torch.int32), stride_exact)
            ).to_triton_code(helion.Config(block_sizes=[m_block, block_n]))
        )

        # Explicit force_tile_mask() override
        def _case_force_tile_mask() -> str:
            with patch.object(TritonBackend, "force_tile_mask", return_value=True, create=True):
                return k_block_sparse_row_sum._bind_isolated(
                    (x_exact, b_i32, span_exact, stride_exact)
                ).to_triton_code(cfg_bn_m)

        obs["cases"]["sound_force_tile_mask"] = _run_case(_case_force_tile_mask)

        # Non-Triton backend must not opt in by default
        def _case_non_triton_metal() -> str:
            k_metal = helion.kernel(
                k_block_sparse_row_sum.fn,
                backend="metal",
                static_shapes=True,
                index_dtype=torch.int32,
                autotune_effort="none",
            )
            with (
                patch.object(MetalBackend, "force_tile_mask", return_value=False, create=True),
                patch.object(
                    MetalBackend, "launches_surplus_tile_threads", return_value=False, create=True
                ),
                patch.object(
                    MetalBackend, "allows_elided_tile_mask", return_value=True, create=True
                ),
                patch.object(
                    MetalBackend,
                    "create_loop_strategy",
                    Backend.create_loop_strategy,
                    create=True,
                ),
            ):
                return k_metal._bind_isolated(
                    (x_exact, b_i32, span_exact, stride_exact)
                ).to_triton_code(cfg_bn_m)

        obs["cases"]["sound_non_triton_metal_backend"] = _run_case(
            _case_non_triton_metal
        )

    return obs


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args(argv)

    params = json.loads(args.input.read_text(encoding="utf-8"))
    observations = _collect_observations(params)
    args.output.write_text(
        json.dumps(observations, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
