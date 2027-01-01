#!/usr/bin/env python3
"""Observation-only unprivileged worker for helion-triton-reduction-splits.

Runs as uid=65534 against a root-owned read-only snapshot of candidate `helion/`.
Compiles Helion kernels on pure CPU against a mocked ROCm Triton target and
records raw generated source code, config metadata, fingerprints, seeds, and
raised exception types/messages (never pass/fail verdicts) to `--output` JSON
for the trusted root grader.
"""

from __future__ import annotations

import argparse
import ast
import contextlib
import json
from pathlib import Path
import sys
from types import SimpleNamespace
from typing import Any
from unittest.mock import patch

import torch

import helion
from helion._compiler.generate_ast import generate_ast
from helion._compiler.metal.backend import MetalBackend
from helion._compiler.triton.backend import TritonBackend
from helion._testing import cpu_render_target
from helion._testing.cute_codegen import patch_target_facts
from helion.autotuner.config_fragment import PowerOfTwoFragment
import helion.language as hl

_NUM_SM = 256
_ROCM_ACTIVE = True


@contextlib.contextmanager
def _rocm(enabled: bool = True) -> Any:
    """Patch both public `is_hip` and underlying `_is_hip` around pure-CPU
    binding without invoking Triton-wheel SkipTest guards."""
    global _ROCM_ACTIVE
    prev = _ROCM_ACTIVE
    _ROCM_ACTIVE = enabled
    try:
        with (
            cpu_render_target(num_sm=_NUM_SM),
            patch("helion._compat.is_hip", return_value=enabled),
            patch("helion._compat._is_hip", return_value=enabled),
        ):
            yield
    finally:
        _ROCM_ACTIVE = prev


def _bind(kernel: object, *args: object) -> Any:
    with (
        patch_target_facts(capability=(10, 0), num_sm=_NUM_SM, is_hip=False),
        patch("helion._compat.is_hip", return_value=_ROCM_ACTIVE),
        patch("helion._compat._is_hip", return_value=_ROCM_ACTIVE),
    ):
        return kernel._bind_isolated(args)  # type: ignore[attr-defined]


def _canon(value: Any) -> Any:
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    if isinstance(value, bytes):
        return {"__bytes__": value.hex()}
    if isinstance(value, (tuple, list)):
        return {"__seq__": type(value).__name__, "items": [_canon(v) for v in value]}
    if isinstance(value, (set, frozenset)):
        items = sorted((_canon(v) for v in value), key=lambda x: json.dumps(x, sort_keys=True))
        return {"__set__": type(value).__name__, "items": items}
    if isinstance(value, dict):
        return {
            "__dict__": [
                [_canon(k), _canon(v)]
                for k, v in sorted(value.items(), key=lambda kv: repr(kv[0]))
            ]
        }
    return {"__repr__": repr(value)}


def _run_case(fn: Any) -> dict[str, Any]:
    try:
        data = fn()
        if isinstance(data, dict):
            return {"ok": True, **data}
        return {"ok": True, "value": data}
    except Exception as exc:
        return {
            "ok": False,
            "exc_type": type(exc).__name__,
            "exc_msg": str(exc),
        }


# --- Module-level Helion kernels (no closures) ---


@helion.kernel(backend="triton", static_shapes=True)
def _sum(x: torch.Tensor) -> torch.Tensor:
    m, _ = x.shape
    narrow = (torch.bool, torch.int8)
    out = torch.empty(
        [m], dtype=torch.int32 if x.dtype in narrow else x.dtype, device=x.device
    )
    for tile_m in hl.tile(m):
        out[tile_m] = x[tile_m, :].sum(-1)
    return out


@helion.kernel(backend="triton", static_shapes=True)
def _sum_into(x: torch.Tensor, out: torch.Tensor) -> torch.Tensor:
    for tile_m in hl.tile(x.size(0)):
        out[tile_m] = x[tile_m, :].sum(-1)
    return out


@helion.kernel(backend="triton", static_shapes=True)
def _amax(x: torch.Tensor) -> torch.Tensor:
    m, _ = x.shape
    out = torch.empty([m], dtype=x.dtype, device=x.device)
    for tile_m in hl.tile(m):
        out[tile_m] = torch.amax(x[tile_m, :], -1)
    return out


@helion.kernel(backend="triton", static_shapes=True)
def _amin(x: torch.Tensor) -> torch.Tensor:
    m, _ = x.shape
    out = torch.empty([m], dtype=x.dtype, device=x.device)
    for tile_m in hl.tile(m):
        out[tile_m] = torch.amin(x[tile_m, :], -1)
    return out


@helion.kernel(backend="triton", static_shapes=True)
def _weighted_sum_to_half(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    m, _ = x.shape
    out = torch.empty([m], dtype=torch.float32, device=x.device)
    for tile_m in hl.tile(m):
        out[tile_m] = (x[tile_m, :] * w[:] + 1.0).sum(-1).to(torch.float16)
    return out


@helion.kernel(backend="triton", static_shapes=True)
def _sum_of_long_rows(a: torch.Tensor) -> torch.Tensor:
    x = a.expand(-1, 1 << 32)
    out = torch.empty([a.size(0)], dtype=a.dtype, device=a.device)
    for tile_m in hl.tile(a.size(0)):
        out[tile_m] = x[tile_m, :].sum(-1)
    return out


@helion.kernel(backend="triton", static_shapes=True, index_dtype=torch.uint32)
def _sum_of_long_rows_uint32(a: torch.Tensor) -> torch.Tensor:
    x = a.expand(-1, 3 << 30)
    out = torch.empty([a.size(0)], dtype=a.dtype, device=a.device)
    for tile_m in hl.tile(a.size(0)):
        out[tile_m] = x[tile_m, :].sum(-1)
    return out


@helion.kernel(backend="triton", static_shapes=True)
def _sum_of_expanded_rows(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    x = a.expand(-1, b.size(0))
    out = torch.empty([a.size(0)], dtype=a.dtype, device=a.device)
    for tile_m in hl.tile(a.size(0)):
        out[tile_m] = (x[tile_m, :] + b[None, :]).sum(-1)
    return out


@helion.kernel(backend="triton", static_shapes=True)
def _sum_with_workspace_name(x: torch.Tensor) -> torch.Tensor:
    m, _ = x.shape
    _rsplit_workspace = torch.empty([m], dtype=x.dtype, device=x.device)
    for tile_m in hl.tile(m):
        _rsplit_workspace[tile_m] = x[tile_m, :].sum(-1)
    return _rsplit_workspace


@helion.kernel(backend="triton", static_shapes=True)
def _sum_tunable_rows(x: torch.Tensor) -> torch.Tensor:
    m, _ = x.shape
    w = hl.register_tunable("w", PowerOfTwoFragment(1, 4, 1))
    out = torch.empty([m], dtype=x.dtype, device=x.device)
    for tile_m in hl.tile(m, block_size=2 * w):
        out[tile_m] = x[tile_m, :].sum(-1)
    return out


@helion.kernel(backend="triton", static_shapes=True)
def _tunable_reserved_key(x: torch.Tensor) -> torch.Tensor:
    m, _ = x.shape
    k = hl.register_tunable("reduction_splits", PowerOfTwoFragment(1, 4, 1))
    out = torch.empty([m], dtype=x.dtype, device=x.device)
    for tile_m in hl.tile(m, block_size=k):
        out[tile_m] = x[tile_m, :].sum(-1)
    return out


# Structurally ineligible kernels (8 cases)
@helion.kernel(backend="triton", static_shapes=True)
def _mean(x: torch.Tensor) -> torch.Tensor:
    m, _ = x.shape
    out = torch.empty([m], dtype=x.dtype, device=x.device)
    for tile_m in hl.tile(m):
        out[tile_m] = x[tile_m, :].mean(-1)
    return out


@helion.kernel(backend="triton", static_shapes=True)
def _sum_and_max(x: torch.Tensor) -> torch.Tensor:
    m, _ = x.shape
    out = torch.empty([m], dtype=x.dtype, device=x.device)
    for tile_m in hl.tile(m):
        row = x[tile_m, :]
        out[tile_m] = row.sum(-1) + torch.amax(row, -1)
    return out


@helion.kernel(backend="triton", static_shapes=True)
def _centered_sum(x: torch.Tensor) -> torch.Tensor:
    m, _ = x.shape
    out = torch.empty([m], dtype=x.dtype, device=x.device)
    for tile_m in hl.tile(m):
        row = x[tile_m, :]
        out[tile_m] = (row - torch.amax(row, -1, keepdim=True)).sum(-1)
    return out


@helion.kernel(backend="triton", static_shapes=True)
def _masked_sum(x: torch.Tensor, keep: torch.Tensor) -> torch.Tensor:
    m, _ = x.shape
    out = torch.empty([m], dtype=x.dtype, device=x.device)
    for tile_m in hl.tile(m):
        row = hl.load(x, [tile_m, slice(None)], extra_mask=keep[tile_m, None])
        out[tile_m] = row.sum(-1)
    return out


@helion.kernel(backend="triton", static_shapes=True)
def _sum_into_column(x: torch.Tensor, out: torch.Tensor) -> torch.Tensor:
    m, _ = x.shape
    for tile_m in hl.tile(m):
        out[tile_m, 0] = x[tile_m, :].sum(-1)
    return out


@helion.kernel(backend="triton", static_shapes=True)
def _sum_from_one(x: torch.Tensor) -> torch.Tensor:
    m, _ = x.shape
    out = torch.zeros([m], dtype=x.dtype, device=x.device)
    for tile_m in hl.tile(1, m):
        out[tile_m] = x[tile_m, :].sum(-1)
    return out


@helion.kernel(backend="triton", static_shapes=True)
def _sum_and_copy(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    m, _ = x.shape
    out = torch.empty([m], dtype=x.dtype, device=x.device)
    first = torch.empty([m], dtype=x.dtype, device=x.device)
    for tile_m in hl.tile(m):
        out[tile_m] = x[tile_m, :].sum(-1)
        first[tile_m] = x[tile_m, 0]
    return out, first


@helion.kernel(backend="triton", static_shapes=True)
def _sum_2d_grid(x: torch.Tensor) -> torch.Tensor:
    b, m, _ = x.shape
    out = torch.empty([b, m], dtype=x.dtype, device=x.device)
    for tile_b, tile_m in hl.tile([b, m]):
        out[tile_b, tile_m] = x[tile_b, tile_m, :].sum(-1)
    return out


# Unsplittable binding kernels (5 cases)
@helion.kernel(backend="triton", static_shapes=True)
def _sum_into_longer(x: torch.Tensor) -> torch.Tensor:
    m, _ = x.shape
    out = torch.zeros([m + 1], dtype=x.dtype, device=x.device)
    for tile_m in hl.tile(m):
        out[tile_m] = x[tile_m, :].sum(-1)
    return out


@helion.kernel(backend="triton", static_shapes=True)
def _sum_to_int(x: torch.Tensor) -> torch.Tensor:
    m, _ = x.shape
    out = torch.empty([m], dtype=torch.int32, device=x.device)
    for tile_m in hl.tile(m):
        out[tile_m] = x[tile_m, :].sum(-1)
    return out


@helion.kernel(backend="triton", static_shapes=True)
def _sum_of_broadcasts(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    out = torch.empty([a.size(0)], dtype=a.dtype, device=a.device)
    for tile_m in hl.tile(a.size(0)):
        out[tile_m] = (a[tile_m, None] + b[None, :]).sum(-1)
    return out


@helion.kernel(backend="triton", static_shapes=True)
def _sum_of_broadcast_row(x: torch.Tensor, out: torch.Tensor) -> torch.Tensor:
    for tile_m in hl.tile(out.size(0)):
        out[tile_m] = x[tile_m, :].sum(-1)
    return out


@helion.kernel(backend="triton", static_shapes=False)
def _sum_dynamic(x: torch.Tensor) -> torch.Tensor:
    m, _ = x.shape
    out = torch.empty([m], dtype=x.dtype, device=x.device)
    for tile_m in hl.tile(m):
        out[tile_m] = x[tile_m, :].sum(-1)
    return out


def _store_as_is(
    state: object,
    tensor: object,
    subscript: object,
    value: object,
    extra_mask: object,
    cache_modifier: object,
    codegen_store: Any,
) -> ast.AST:
    return codegen_store(state, tensor, subscript, value, extra_mask, cache_modifier)


def _rs_field_and_frag(spec: Any) -> tuple[int, Any]:
    flat = spec._flat_fields()
    if "reduction_splits" not in flat:
        return 0, None
    entry = flat["reduction_splits"]
    if isinstance(entry, PowerOfTwoFragment):
        return 1, entry
    if hasattr(entry, "inner") and isinstance(entry.inner, PowerOfTwoFragment):
        return int(getattr(entry, "length", 1)), entry.inner
    if hasattr(entry, "__len__"):
        items = list(entry)
        if not items:
            return 0, None
        first = items[0]
        if isinstance(first, PowerOfTwoFragment):
            return len(items), first
        if hasattr(first, "_fragment"):
            return len(items), first._fragment(spec)
    return 1, None


def _seed_entries(seeds: list[Any]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for cfg in seeds:
        rs = getattr(cfg, "reduction_splits", [])
        rl = getattr(cfg, "reduction_loops", [])
        out.append(
            {
                "reduction_splits": list(rs) if rs else [],
                "reduction_loops": list(rl) if rl else [],
                "has_key": "reduction_splits" in cfg.config,
            }
        )
    return out


def _collect_observations(params: dict[str, Any]) -> dict[str, Any]:
    obs: dict[str, Any] = {
        "run_nonce": params["run_nonce"],
        "meta": {
            "torch_version": torch.__version__,
            "python_version": sys.version,
            "num_sm": _NUM_SM,
        },
        "cases": {},
    }
    cases = obs["cases"]

    def _render_split(
        kernel: object, args: tuple[object, ...], **cfg_kwargs: Any
    ) -> dict[str, Any]:
        with _rocm(True):
            bound = _bind(kernel, *args)
            cfg = helion.Config(**cfg_kwargs)
            code = bound.to_code(cfg)
        return {"code": code}

    # --- 1. Positive split lowering cases ---
    p_rows = int(params["persist_rows"])
    p_n = int(params["persist_n"])
    p_split = int(params["persist_split"])
    cases["pos_persistent_fp32_sum"] = _run_case(
        lambda: _render_split(
            _sum,
            (torch.empty(p_rows, p_n, dtype=torch.float32),),
            block_sizes=[1],
            reduction_loops=[None],
            reduction_splits=[p_split],
        )
    )

    l_n = int(params["loop_fp16_n"])
    cases["pos_looped_fp16_sum"] = _run_case(
        lambda: _render_split(
            _sum,
            (torch.empty(4, l_n, dtype=torch.float16),),
            block_sizes=[2],
            reduction_loops=[512],
            reduction_splits=[8],
        )
    )

    i8_n = int(params["int8_n"])
    cases["pos_int8_sum"] = _run_case(
        lambda: _render_split(
            _sum,
            (torch.empty(3, i8_n, dtype=torch.int8),),
            block_sizes=[1],
            reduction_splits=[4],
        )
    )

    cases["pos_bool_sum"] = _run_case(
        lambda: _render_split(
            _sum,
            (torch.empty(2, 777, dtype=torch.bool),),
            block_sizes=[1],
            reduction_loops=[64],
            reduction_splits=[16],
        )
    )

    ws_n = int(params["weighted_n"])
    cases["pos_weighted_sum_to_half"] = _run_case(
        lambda: _render_split(
            _weighted_sum_to_half,
            (torch.empty(2, ws_n, dtype=torch.float32), torch.empty(ws_n, dtype=torch.float32)),
            block_sizes=[1],
            reduction_splits=[4],
        )
    )

    bf_n = int(params["bf16_amax_n"])
    cases["pos_looped_bf16_amax"] = _run_case(
        lambda: _render_split(
            _amax,
            (torch.empty(5, bf_n, dtype=torch.bfloat16),),
            block_sizes=[1],
            reduction_loops=[64],
            reduction_splits=[16],
        )
    )

    cases["pos_looped_i32_amin"] = _run_case(
        lambda: _render_split(
            _amin,
            (torch.empty(3, 5000, dtype=torch.int32),),
            block_sizes=[1],
            reduction_loops=[128],
            reduction_splits=[8],
        )
    )

    cases["pos_out_param_sum"] = _run_case(
        lambda: _render_split(
            _sum_into,
            (torch.empty(2, 5000, dtype=torch.float32), torch.empty(2, dtype=torch.float32)),
            block_sizes=[1],
            reduction_splits=[8],
        )
    )

    cases["pos_clamp_to_row_len"] = _run_case(
        lambda: _render_split(
            _sum,
            (torch.empty(1, 7, dtype=torch.float32),),
            block_sizes=[1],
            reduction_loops=[None],
            reduction_splits=[64],
        )
    )

    cases["pos_clamp_to_loop_blocks"] = _run_case(
        lambda: _render_split(
            _sum,
            (torch.empty(1, 262144, dtype=torch.float32),),
            block_sizes=[1],
            reduction_loops=[131072],
            reduction_splits=[32768],
        )
    )

    cases["pos_pid_overflow_int32"] = _run_case(
        lambda: _render_split(
            _sum_of_long_rows,
            (torch.empty(2, 1, dtype=torch.float32),),
            block_sizes=[1],
            reduction_loops=[256],
            reduction_splits=[32768],
        )
    )

    cases["pos_pid_overflow_uint32"] = _run_case(
        lambda: _render_split(
            _sum_of_long_rows_uint32,
            (torch.empty(2, 1, dtype=torch.float32),),
            block_sizes=[1],
            reduction_loops=[256],
            reduction_splits=[32768],
        )
    )

    def _ws_overflow_case() -> dict[str, Any]:
        with _rocm(True):
            bound = _bind(_sum_of_expanded_rows, torch.empty(65537, 1), torch.empty(32768))
            wide = bound.to_code(helion.Config(block_sizes=[1], reduction_splits=[32768]))
            narrow = bound.to_code(helion.Config(block_sizes=[1], reduction_splits=[4]))
        return {"wide_code": wide, "narrow_code": narrow}

    cases["pos_ws_offset_overflow"] = _run_case(_ws_overflow_case)

    cases["pos_workspace_name_collision"] = _run_case(
        lambda: _render_split(
            _sum_with_workspace_name,
            (torch.empty(1, 4096, dtype=torch.float32),),
            block_sizes=[1],
            reduction_splits=[4],
        )
    )

    # --- 2. Default / [1] parity ---
    def _parity_case() -> dict[str, Any]:
        base = {"block_sizes": [1], "reduction_loops": [4096], "num_warps": 8}
        with _rocm(True):
            bound = _bind(_sum, torch.empty(1, 1 << 21))
            norm_one = bound.config_spec.normalized_config(
                helion.Config(**base, reduction_splits=[1])
            )
            base_code = bound.to_code(helion.Config(**base))
            one_code = bound.to_code(helion.Config(**base, reduction_splits=[1]))
            default_cfg = bound.config_spec.default_config()
            default_code = bound.to_code(default_cfg)
        return {
            "norm_one_has_key": "reduction_splits" in norm_one.config,
            "default_has_key": "reduction_splits" in default_cfg.config,
            "base_code": base_code,
            "one_code": one_code,
            "default_code": default_code,
        }

    cases["parity_default_and_one"] = _run_case(_parity_case)

    # --- 3. Config surface, invalid rejections, ROCm gating, backend invariants ---
    def _config_surface_case() -> dict[str, Any]:
        cfg_empty = helion.Config()
        cfg_none = helion.Config(reduction_splits=None)
        cfg_four = helion.Config(reduction_splits=[4])
        invalid_results: dict[str, dict[str, Any]] = {}
        with _rocm(True):
            spec = _bind(_sum, torch.empty(1, 1 << 16)).config_spec
            for bad in ([3], [65536], [4, 4]):
                label = repr(bad)
                try:
                    spec.normalized_config(
                        helion.Config(block_sizes=[1], reduction_splits=bad)
                    )
                    invalid_results[label] = {"raised": False}
                except Exception as exc:
                    invalid_results[label] = {
                        "raised": True,
                        "exc_type": type(exc).__name__,
                        "exc_msg": str(exc),
                    }
            rocm_supports_triton = spec.supports_config_key("reduction_splits")
            rocm_supports_metal = MetalBackend().supports_config_key("reduction_splits")
            reserved_err: dict[str, Any] = {"raised": False}
            try:
                _bind(_tunable_reserved_key, torch.empty(1, 16))
            except Exception as exc:
                reserved_err = {
                    "raised": True,
                    "exc_type": type(exc).__name__,
                    "exc_msg": str(exc),
                }

        with _rocm(False):
            non_rocm_bound = _bind(_sum, torch.empty(1, 1 << 16))
            non_rocm_supports = non_rocm_bound.config_spec.supports_config_key(
                "reduction_splits"
            )
            non_rocm_in_flat = (
                "reduction_splits" in non_rocm_bound.config_spec._flat_fields()
            )
            non_rocm_reject: dict[str, Any] = {"raised": False}
            try:
                non_rocm_bound.config_spec.normalized_config(
                    helion.Config(block_sizes=[1], reduction_splits=[4])
                )
            except Exception as exc:
                non_rocm_reject = {
                    "raised": True,
                    "exc_type": type(exc).__name__,
                    "exc_msg": str(exc),
                }

        backend = TritonBackend()
        root_emitters_len = len(backend.root_emitters())
        retry_signals_len = len(backend.retry_policy().signals)
        gen_names = [g.name for g in backend.kernel_generators()]
        sentinel = object()
        fn_ns = SimpleNamespace(
            tile_strategy=SimpleNamespace(strategies=[]),
            config=helion.Config(),
        )
        grid_is_identity = backend.transform_launch_grid(fn_ns, sentinel) is sentinel
        codegen_ns = SimpleNamespace(device_function=fn_ns)
        stmts = [sentinel]
        fin_stmts, fin_extra = backend.finalize_host_statements(
            codegen_ns, sentinel, stmts
        )
        return {
            "empty_prop": list(cfg_empty.reduction_splits),
            "none_prop": list(cfg_none.reduction_splits),
            "four_prop": list(cfg_four.reduction_splits),
            "invalid_results": invalid_results,
            "rocm_supports_triton": bool(rocm_supports_triton),
            "rocm_supports_metal": bool(rocm_supports_metal),
            "reserved_err": reserved_err,
            "non_rocm_supports": bool(non_rocm_supports),
            "non_rocm_in_flat": bool(non_rocm_in_flat),
            "non_rocm_reject": non_rocm_reject,
            "root_emitters_len": root_emitters_len,
            "retry_signals_len": retry_signals_len,
            "gen_names": gen_names,
            "grid_is_identity": bool(grid_is_identity),
            "finalize_same_list": fin_stmts is stmts,
            "finalize_extra_empty": fin_extra == [],
            "finalize_unchanged": stmts == [sentinel],
        }

    cases["config_surface_and_gating"] = _run_case(_config_surface_case)

    # --- 4. Structural rejections (8 kernels) ---
    ineligible_specs: list[tuple[str, object, tuple[torch.Tensor, ...]]] = [
        ("inelig_mean", _mean, (torch.empty(4, 4096),)),
        ("inelig_sum_and_max", _sum_and_max, (torch.empty(4, 4096),)),
        ("inelig_centered_sum", _centered_sum, (torch.empty(4, 4096),)),
        (
            "inelig_masked_sum",
            _masked_sum,
            (torch.empty(4, 4096), torch.empty(4, dtype=torch.bool)),
        ),
        ("inelig_sum_into_column", _sum_into_column, (torch.empty(4, 4096), torch.empty(4, 2))),
        ("inelig_sum_from_one", _sum_from_one, (torch.empty(4, 4096),)),
        ("inelig_sum_and_copy", _sum_and_copy, (torch.empty(4, 4096),)),
        ("inelig_sum_2d_grid", _sum_2d_grid, (torch.empty(2, 4, 4096),)),
    ]
    for name, kernel, kargs in ineligible_specs:
        def _run_inelig(k: object = kernel, a: tuple[torch.Tensor, ...] = kargs) -> dict[str, Any]:
            with _rocm(True):
                bound = _bind(k, *a)
                spec = bound.config_spec
                default_cfg = spec.default_config()
                split_cfg = helion.Config(**default_cfg.config, reduction_splits=[4])
                norm_split = spec.normalized_config(split_cfg)
                field_len, _ = _rs_field_and_frag(spec)
                return {
                    "field_len": field_len,
                    "in_flat_fields": "reduction_splits" in spec._flat_fields(),
                    "norm_has_key": "reduction_splits" in norm_split.config,
                    "default_code": bound.to_code(default_cfg),
                    "split_code": bound.to_code(split_cfg),
                }

        cases[name] = _run_case(_run_inelig)

    # --- 5. Binding rejections (5 cases) ---
    unsplittable_specs: list[tuple[str, object, tuple[torch.Tensor, ...]]] = [
        ("unspl_into_longer", _sum_into_longer, (torch.empty(4, 4096),)),
        ("unspl_sum_to_int", _sum_to_int, (torch.empty(4, 4096),)),
        ("unspl_broadcasts", _sum_of_broadcasts, (torch.empty(8), torch.empty(4096))),
        ("unspl_broadcast_row", _sum_of_broadcast_row, (torch.empty(1, 4096), torch.empty(8))),
        ("unspl_dynamic", _sum_dynamic, (torch.empty(4, 4096),)),
    ]
    for name, kernel, kargs in unsplittable_specs:
        def _run_unspl(k: object = kernel, a: tuple[torch.Tensor, ...] = kargs) -> dict[str, Any]:
            with _rocm(True):
                bound = _bind(k, *a)
                spec = bound.config_spec
                field_len, frag = _rs_field_and_frag(spec)
                default_cfg = spec.default_config()
                split_cfg = helion.Config(**default_cfg.config, reduction_splits=[4])
                norm_split = spec.normalized_config(split_cfg)
                return {
                    "field_len": field_len,
                    "searches": bool(spec.searches_reduction_splits()),
                    "frag_low": None if frag is None else frag.low,
                    "frag_high": None if frag is None else frag.high,
                    "norm_has_key": "reduction_splits" in norm_split.config,
                    "default_code": bound.to_code(default_cfg),
                    "split_code": bound.to_code(split_cfg),
                }

        cases[name] = _run_case(_run_unspl)

    # --- 6. structural_fingerprint() invariance ---
    def _fp_out_len() -> dict[str, Any]:
        with _rocm(True):
            fits = _bind(_sum_into, torch.empty(4, 4096), torch.empty(4))
            longer = _bind(_sum_into, torch.empty(4, 4096), torch.empty(5))
            cfg = helion.Config(block_sizes=[1], reduction_splits=[4])
            return {
                "fp_a": _canon(fits.config_spec.structural_fingerprint()),
                "fp_b": _canon(longer.config_spec.structural_fingerprint()),
                "code_a": fits.to_code(cfg),
                "code_b": longer.to_code(cfg),
            }

    cases["fp_out_len_invariance"] = _run_case(_fp_out_len)

    def _fp_dynamic_static() -> dict[str, Any]:
        marked = torch.empty(4, 4096)
        torch._dynamo.mark_static(marked, 1)
        with _rocm(True):
            static_b = _bind(_sum_dynamic, marked)
            dyn_b = _bind(_sum_dynamic, torch.empty(4, 4096))
            cfg = helion.Config(block_sizes=[1], reduction_splits=[4])
            return {
                "fp_a": _canon(static_b.config_spec.structural_fingerprint()),
                "fp_b": _canon(dyn_b.config_spec.structural_fingerprint()),
                "code_a": static_b.to_code(cfg),
                "code_b": dyn_b.to_code(cfg),
            }

    cases["fp_dynamic_static_invariance"] = _run_case(_fp_dynamic_static)

    # --- 7. Search bounds, seeds, and unsearched shapes ---
    def _search_and_seeds() -> dict[str, Any]:
        with _rocm(True):
            long_row = _bind(_sum, torch.empty(1, 1 << 21))
            four_rows = _bind(_sum, torch.empty(4, 1 << 19))
            lr_spec = long_row.config_spec
            fr_spec = four_rows.config_spec
            _, lr_frag = _rs_field_and_frag(lr_spec)
            _, fr_frag = _rs_field_and_frag(fr_spec)
            lr_fp = _canon(lr_spec.structural_fingerprint())
            unsearched_inputs = {
                "short_fp32_rows": torch.empty(4, 131072),
                "short_bf16_rows": torch.empty(1, 1 << 19, dtype=torch.bfloat16),
                "rows_of_4096": torch.empty(512, 4096),
                "many_long_rows": torch.empty(1, 1 << 19).expand(8 * _NUM_SM, -1),
            }
            unsearched: dict[str, Any] = {}
            for uname, utensor in unsearched_inputs.items():
                ubound = _bind(_sum, utensor)
                uspec = ubound.config_spec
                _, ufrag = _rs_field_and_frag(uspec)
                ucfg = helion.Config(block_sizes=[1], reduction_splits=[4])
                unorm = uspec.normalized_config(ucfg)
                unsearched[uname] = {
                    "rows": int(utensor.size(0)),
                    "n": int(utensor.size(1)),
                    "searches": bool(uspec.searches_reduction_splits()),
                    "frag_low": None if ufrag is None else ufrag.low,
                    "frag_high": None if ufrag is None else ufrag.high,
                    "default_has_key": "reduction_splits" in uspec.default_config().config,
                    "seed_entries": _seed_entries(uspec.compiler_seed_configs),
                    "fp": _canon(uspec.structural_fingerprint()),
                    "norm_val": unorm.config.get("reduction_splits"),
                    "explicit_code": ubound.to_code(ucfg),
                }
            return {
                "long_row": {
                    "searches": bool(lr_spec.searches_reduction_splits()),
                    "is_pow2_frag": isinstance(lr_frag, PowerOfTwoFragment),
                    "frag_low": None if lr_frag is None else lr_frag.low,
                    "frag_high": None if lr_frag is None else lr_frag.high,
                    "frag_default": None if lr_frag is None else lr_frag.default_val,
                    "in_flat_fields": "reduction_splits" in lr_spec._flat_fields(),
                    "default_has_key": "reduction_splits" in lr_spec.default_config().config,
                    "seed_entries": _seed_entries(lr_spec.compiler_seed_configs),
                    "fp": lr_fp,
                },
                "four_rows": {
                    "searches": bool(fr_spec.searches_reduction_splits()),
                    "is_pow2_frag": isinstance(fr_frag, PowerOfTwoFragment),
                    "frag_low": None if fr_frag is None else fr_frag.low,
                    "frag_high": None if fr_frag is None else fr_frag.high,
                    "frag_default": None if fr_frag is None else fr_frag.default_val,
                    "default_has_key": "reduction_splits" in fr_spec.default_config().config,
                    "seed_entries": _seed_entries(fr_spec.compiler_seed_configs),
                },
                "unsearched": unsearched,
            }

    cases["search_space_and_seeds"] = _run_case(_search_and_seeds)

    # --- 8. Inductor store_transform fallback (5 rolling + 1 refusal) ---
    tf_cases = [
        ("tf_1_2m", _sum, lambda: torch.empty(1, 1 << 21), [1], 128, {}),
        ("tf_64_32k", _sum, lambda: torch.empty(64, 32768), [64], 32768, {}),
        (
            "tf_expanded_16",
            _sum,
            lambda: torch.empty(1, 16).expand(1 << 18, -1),
            [1 << 18],
            8,
            {},
        ),
        ("tf_clamped_rows", _sum, lambda: torch.empty(1, 1 << 20), [4], 2, {}),
        (
            "tf_tunable_rows",
            _sum_tunable_rows,
            lambda: torch.empty(16, 4096),
            [],
            2,
            {"w": 2},
        ),
    ]
    for name, kernel, make_x, bs, split_val, extra_cfg in tf_cases:
        def _run_tf(
            k: object = kernel,
            mx: Any = make_x,
            b: list[int] = bs,
            sv: int = split_val,
            ec: dict[str, Any] = extra_cfg,
        ) -> dict[str, Any]:
            with _rocm(True):
                bound = _bind(k, mx())
                cfg = bound.config_spec.normalized_config(
                    helion.Config(
                        block_sizes=b,
                        reduction_loops=[None],
                        reduction_splits=[sv],
                        **ec,
                    )
                )
                pre_code = bound.to_code(cfg)
                with bound.env:
                    mod = generate_ast(
                        bound.host_function,
                        cfg,
                        emit_repro_caller=False,
                        store_transform=_store_as_is,
                    )
                tf_code = ast.unparse(mod)
            return {"pre_code": pre_code, "tf_code": tf_code}

        cases[name] = _run_case(_run_tf)

    def _run_tf_refusal() -> dict[str, Any]:
        with _rocm(True):
            bound = _bind(_sum, torch.empty(1, 2).expand(1 << 20, -1))
            cfg = bound.config_spec.normalized_config(
                helion.Config(
                    block_sizes=[1 << 20],
                    reduction_loops=[None],
                    reduction_splits=[2],
                )
            )
            pre_code = bound.to_code(cfg)
            refused = False
            exc_type = None
            exc_msg = None
            try:
                with bound.env:
                    generate_ast(
                        bound.host_function,
                        cfg,
                        emit_repro_caller=False,
                        store_transform=_store_as_is,
                    )
            except Exception as exc:
                refused = True
                exc_type = type(exc).__name__
                exc_msg = str(exc)
        return {
            "pre_code": pre_code,
            "refused": refused,
            "exc_type": exc_type,
            "exc_msg": exc_msg,
        }

    cases["tf_refuse_max_numel"] = _run_case(_run_tf_refusal)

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
