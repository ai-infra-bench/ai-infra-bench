#!/usr/bin/env python3
"""Unprivileged observation worker for helion-triton-online-softmax-fold.

Runs as uid=65534 (`nobody`) with `python3 -I` against a root-owned read-only
snapshot of `/workspace/helion`. Renders Triton Python source through public
Helion APIs only (never importing private online-softmax pass modules) and
executes the generated `@triton.jit` kernels inside a pure-Python/NumPy Triton
simulator on root-supplied randomized and adversarial IEEE-754 inputs.

No pass/fail grading happens here; all judgments occur in trusted root `grade.py`.
"""

from __future__ import annotations

import ast
import dataclasses
import json
import math
from pathlib import Path
import sys
import traceback
import types
from typing import Any

import numpy as np
import torch

import helion
import helion._compiler.triton.backend as triton_backend_mod
from helion._testing import cpu_render_target, import_example
from helion._testing.cute_codegen import patch_target_facts
import helion.language as hl
import helion.runtime.config as config_mod
import helion.runtime.settings as settings_mod


# --- Module-level public Helion kernels (zero closures) ---
@helion.kernel(static_shapes=True, fast_math=True)
def lse_keepdim_true(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    n, _v = x.shape
    m_out = torch.empty([n], dtype=x.dtype, device=x.device)
    s_out = torch.empty([n], dtype=x.dtype, device=x.device)
    for tile_n in hl.tile(n):
        row = x[tile_n, :]
        m = torch.amax(row, dim=-1, keepdim=True)
        s = torch.sum(torch.exp(row - m), dim=-1, keepdim=True)
        m_out[tile_n] = m.squeeze(-1)
        s_out[tile_n] = s.squeeze(-1)
    return m_out, s_out


@helion.kernel(static_shapes=True, fast_math=True)
def lse_keepdim_false(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    n, _v = x.shape
    m_out = torch.empty([n], dtype=x.dtype, device=x.device)
    s_out = torch.empty([n], dtype=x.dtype, device=x.device)
    for tile_n in hl.tile(n):
        row = x[tile_n, :]
        m = torch.amax(row, dim=1)
        s = torch.sum(torch.exp(row - m[:, None]), dim=1)
        m_out[tile_n] = m
        s_out[tile_n] = s
    return m_out, s_out


@helion.kernel(static_shapes=True, fast_math=True)
def lse_transformed(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    n, _v = x.shape
    m_out = torch.empty([n], dtype=torch.float32, device=x.device)
    s_out = torch.empty([n], dtype=torch.float32, device=x.device)
    for tile_n in hl.tile(n):
        row = x[tile_n, :] * 1.5 + 0.25
        m = torch.amax(row, dim=-1, keepdim=True)
        s = torch.sum(torch.exp(row - m), dim=-1, keepdim=True)
        m_out[tile_n] = m.squeeze(-1)
        s_out[tile_n] = s.squeeze(-1)
    return m_out, s_out


@helion.kernel(static_shapes=True, fast_math=True)
def log_softmax_k(x: torch.Tensor) -> torch.Tensor:
    n, _m = x.size()
    out = torch.empty_like(x)
    for tile_n in hl.tile(n):
        out[tile_n, :] = torch.nn.functional.log_softmax(x[tile_n, :], dim=1)
    return out


@helion.kernel(static_shapes=True, fast_math=True)
def softmax_k(x: torch.Tensor) -> torch.Tensor:
    n, _m = x.size()
    out = torch.empty_like(x)
    for tile_n in hl.tile(n):
        row = x[tile_n, :].to(torch.float32)
        m = torch.amax(row, dim=-1, keepdim=True)
        s = torch.sum(torch.exp(row - m), dim=-1, keepdim=True)
        out[tile_n, :] = (torch.exp(row - m) / s).to(x.dtype)
    return out


@helion.kernel(static_shapes=True, fast_math=True)
def scaled_logsumexp(x: torch.Tensor) -> torch.Tensor:
    n, _v = x.shape
    out = torch.empty([n], dtype=torch.float32, device=x.device)
    for tile_n in hl.tile(n):
        row = x[tile_n, :]
        m = torch.amax(row, dim=-1, keepdim=True)
        s = torch.sum(torch.exp((row - m) * 0.5), dim=-1, keepdim=True)
        out[tile_n] = (m + torch.log(s)).squeeze(-1)
    return out


@helion.kernel(static_shapes=True, fast_math=True)
def other_rows_logsumexp(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    n, _v = x.shape
    out = torch.empty([n], dtype=torch.float32, device=x.device)
    for tile_n in hl.tile(n):
        m = torch.amax(x[tile_n, :], dim=-1, keepdim=True)
        s = torch.sum(torch.exp(y[tile_n, :] - m), dim=-1, keepdim=True)
        out[tile_n] = (m + torch.log(s)).squeeze(-1)
    return out


@helion.kernel(static_shapes=True, fast_math=True)
def torch_logsumexp_k(x: torch.Tensor) -> torch.Tensor:
    n, _v = x.shape
    out = torch.empty([n], dtype=x.dtype, device=x.device)
    for tile_n in hl.tile(n):
        out[tile_n] = torch.logsumexp(x[tile_n, :], dim=1)
    return out


@helion.kernel(static_shapes=True, fast_math=True)
def bf16_direct_lse(x: torch.Tensor) -> torch.Tensor:
    n, _v = x.shape
    out = torch.empty([n], dtype=torch.bfloat16, device=x.device)
    for tile_n in hl.tile(n):
        row = x[tile_n, :]
        m = torch.amax(row, dim=-1, keepdim=True)
        s = torch.sum(torch.exp(row - m), dim=-1, keepdim=True)
        out[tile_n] = (m + torch.log(s)).squeeze(-1)
    return out


@helion.kernel(static_shapes=True, fast_math=True)
def side_effect_between(x: torch.Tensor) -> torch.Tensor:
    n, _v = x.shape
    out = torch.empty([n], dtype=torch.float32, device=x.device)
    for tile_n in hl.tile(n):
        row = x[tile_n, :]
        m = torch.amax(row, dim=-1, keepdim=True)
        x[tile_n, :] = row + 1.0
        s = torch.sum(torch.exp(x[tile_n, :] - m), dim=-1, keepdim=True)
        out[tile_n] = (m + torch.log(s)).squeeze(-1)
    return out


@helion.kernel(static_shapes=True, fast_math=True)
def deep_chain_lse(x: torch.Tensor) -> torch.Tensor:
    n, _v = x.shape
    out = torch.empty([n], dtype=torch.float32, device=x.device)
    for tile_n in hl.tile(n):
        row = x[tile_n, :]
        y = row
        for _ in range(28):
            y = y * y
        m = torch.amax(y, dim=-1, keepdim=True)
        s = torch.sum(torch.exp(y - m), dim=-1, keepdim=True)
        out[tile_n] = (m + torch.log(s)).squeeze(-1)
    return out


# ---------------------------------------------------------------------------
# Minimal, faithful pure-NumPy Triton simulator (including fast_math tl.maximum
# NaN-dropping semantics so NaN propagation through online-softmax rescales is
# genuinely exercised on CPU).
# ---------------------------------------------------------------------------


class _SimDtype:
    def __init__(self, name: str, np_dtype: Any) -> None:
        self.name = name
        self.np_dtype = np_dtype

    def __repr__(self) -> str:
        return f"tl.{self.name}"


class _SimTensor:
    def __init__(self, data: Any, dtype: _SimDtype | None = None) -> None:
        if isinstance(data, _SimTensor):
            arr = data.arr
            dt = dtype or data.dtype
        elif isinstance(data, np.ndarray):
            arr = data
            dt = dtype or _np_to_sim_dtype(arr.dtype)
        else:
            dt = dtype or _infer_scalar_dtype(data)
            arr = np.asarray(data, dtype=dt.np_dtype)
        if dtype is not None and arr.dtype != dtype.np_dtype:
            arr = arr.astype(dtype.np_dtype)
        self.arr: np.ndarray = arr
        self.dtype: _SimDtype = dt

    @property
    def shape(self) -> tuple[int, ...]:
        return self.arr.shape

    def to(self, dtype: _SimDtype, bitcast: bool = False) -> _SimTensor:
        if bitcast:
            return _SimTensor(self.arr.view(dtype.np_dtype), dtype)
        return _SimTensor(self.arr.astype(dtype.np_dtype), dtype)

    def __getitem__(self, item: Any) -> _SimTensor:
        return _SimTensor(self.arr[item], self.dtype)

    def _binop(self, other: Any, op: Any) -> Any:
        if isinstance(other, _SimPointer):
            return other._add_offset(self)
        oa = _unwrap(other)
        with np.errstate(all="ignore"):
            res = op(self.arr, oa)
        return _SimTensor(res)

    def _rbinop(self, other: Any, op: Any) -> Any:
        if isinstance(other, _SimPointer):
            return other._add_offset(self)
        oa = _unwrap(other)
        with np.errstate(all="ignore"):
            res = op(oa, self.arr)
        return _SimTensor(res)

    def __add__(self, o: Any) -> Any:
        return self._binop(o, np.add)

    def __radd__(self, o: Any) -> Any:
        return self._rbinop(o, np.add)

    def __sub__(self, o: Any) -> Any:
        return self._binop(o, np.subtract)

    def __rsub__(self, o: Any) -> Any:
        return self._rbinop(o, np.subtract)

    def __mul__(self, o: Any) -> Any:
        return self._binop(o, np.multiply)

    def __rmul__(self, o: Any) -> Any:
        return self._rbinop(o, np.multiply)

    def __truediv__(self, o: Any) -> Any:
        return self._binop(o, np.true_divide)

    def __rtruediv__(self, o: Any) -> Any:
        return self._rbinop(o, np.true_divide)

    def __floordiv__(self, o: Any) -> Any:
        return self._binop(o, np.floor_divide)

    def __rfloordiv__(self, o: Any) -> Any:
        return self._rbinop(o, np.floor_divide)

    def __mod__(self, o: Any) -> Any:
        return self._binop(o, np.remainder)

    def __rmod__(self, o: Any) -> Any:
        return self._rbinop(o, np.remainder)

    def __neg__(self) -> _SimTensor:
        return _SimTensor(-self.arr, self.dtype)

    def __pos__(self) -> _SimTensor:
        return self

    def __eq__(self, o: Any) -> Any:
        return self._binop(o, np.equal)

    def __ne__(self, o: Any) -> Any:
        return self._binop(o, np.not_equal)

    def __lt__(self, o: Any) -> Any:
        return self._binop(o, np.less)

    def __le__(self, o: Any) -> Any:
        return self._binop(o, np.less_equal)

    def __gt__(self, o: Any) -> Any:
        return self._binop(o, np.greater)

    def __ge__(self, o: Any) -> Any:
        return self._binop(o, np.greater_equal)

    def __and__(self, o: Any) -> Any:
        return self._binop(o, np.bitwise_and)

    def __rand__(self, o: Any) -> Any:
        return self._rbinop(o, np.bitwise_and)

    def __or__(self, o: Any) -> Any:
        return self._binop(o, np.bitwise_or)

    def __ror__(self, o: Any) -> Any:
        return self._rbinop(o, np.bitwise_or)

    def __xor__(self, o: Any) -> Any:
        return self._binop(o, np.bitwise_xor)

    def __invert__(self) -> _SimTensor:
        return _SimTensor(np.logical_not(self.arr) if self.arr.dtype == np.bool_ else np.bitwise_not(self.arr))


class _SimPointer:
    def __init__(self, tensor: torch.Tensor, name: str = "", offset: np.ndarray | None = None) -> None:
        self.tensor = tensor
        self.name = name
        if tensor.dtype == torch.bfloat16:
            self.flat = tensor.detach().to(torch.float32).numpy().ravel()
            self.sim_dtype = _TL_FP32
            self.is_bf16 = True
        else:
            self.flat = tensor.detach().numpy().ravel()
            self.sim_dtype = _np_to_sim_dtype(self.flat.dtype)
            self.is_bf16 = False
        self.offset = np.asarray(0, dtype=np.int64) if offset is None else offset

    def _add_offset(self, delta: Any) -> _SimPointer:
        d = np.asarray(_unwrap(delta), dtype=np.int64)
        ptr = _SimPointer.__new__(_SimPointer)
        ptr.tensor = self.tensor
        ptr.name = self.name
        ptr.flat = self.flat
        ptr.sim_dtype = self.sim_dtype
        ptr.is_bf16 = self.is_bf16
        ptr.offset = self.offset + d
        return ptr

    def __add__(self, delta: Any) -> _SimPointer:
        return self._add_offset(delta)

    def __radd__(self, delta: Any) -> _SimPointer:
        return self._add_offset(delta)


_TL_BOOL = _SimDtype("int1", np.bool_)
_TL_INT8 = _SimDtype("int8", np.int8)
_TL_INT16 = _SimDtype("int16", np.int16)
_TL_INT32 = _SimDtype("int32", np.int32)
_TL_INT64 = _SimDtype("int64", np.int64)
_TL_UINT32 = _SimDtype("uint32", np.uint32)
_TL_UINT64 = _SimDtype("uint64", np.uint64)
_TL_FP16 = _SimDtype("float16", np.float16)
_TL_BF16 = _SimDtype("bfloat16", np.float32)
_TL_FP32 = _SimDtype("float32", np.float32)
_TL_FP64 = _SimDtype("float64", np.float64)


def _np_to_sim_dtype(dt: np.dtype[Any]) -> _SimDtype:
    m = {
        np.dtype(np.bool_): _TL_BOOL,
        np.dtype(np.int8): _TL_INT8,
        np.dtype(np.int16): _TL_INT16,
        np.dtype(np.int32): _TL_INT32,
        np.dtype(np.int64): _TL_INT64,
        np.dtype(np.uint32): _TL_UINT32,
        np.dtype(np.uint64): _TL_UINT64,
        np.dtype(np.float16): _TL_FP16,
        np.dtype(np.float32): _TL_FP32,
        np.dtype(np.float64): _TL_FP64,
    }
    return m.get(np.dtype(dt), _TL_FP32)


def _infer_scalar_dtype(val: Any) -> _SimDtype:
    if isinstance(val, bool):
        return _TL_BOOL
    if isinstance(val, int):
        return _TL_INT32 if -2**31 <= val < 2**31 else _TL_INT64
    return _TL_FP32


def _unwrap(x: Any) -> Any:
    if isinstance(x, _SimTensor):
        return x.arr
    return x


def _build_triton_sim_env(
    pid_ref: list[tuple[int, int, int]],
    grid_ref: list[tuple[int, int, int]],
    store_log: list[dict[str, Any]],
) -> dict[str, Any]:
    """Build fake `triton`, `tl`, `tl_math`, `triton_helpers` namespaces."""

    class _TLMath:
        @staticmethod
        def exp(x: Any) -> _SimTensor:
            a = np.asarray(_unwrap(x))
            if a.dtype not in (np.float32, np.float64, np.float16):
                a = a.astype(np.float32)
            with np.errstate(all="ignore"):
                return _SimTensor(np.exp(a))

        @staticmethod
        def exp2(x: Any) -> _SimTensor:
            a = np.asarray(_unwrap(x))
            if a.dtype not in (np.float32, np.float64, np.float16):
                a = a.astype(np.float32)
            with np.errstate(all="ignore"):
                return _SimTensor(np.exp2(a))

        @staticmethod
        def log(x: Any) -> _SimTensor:
            a = np.asarray(_unwrap(x))
            if a.dtype not in (np.float32, np.float64, np.float16):
                a = a.astype(np.float32)
            with np.errstate(all="ignore"):
                return _SimTensor(np.log(a))

        @staticmethod
        def log2(x: Any) -> _SimTensor:
            a = np.asarray(_unwrap(x))
            if a.dtype not in (np.float32, np.float64, np.float16):
                a = a.astype(np.float32)
            with np.errstate(all="ignore"):
                return _SimTensor(np.log2(a))

        @staticmethod
        def fma(a: Any, b: Any, c: Any) -> _SimTensor:
            return _TL.fma(a, b, c)

        @staticmethod
        def max(a: Any, b: Any) -> _SimTensor:
            return _TL.maximum(a, b)

        @staticmethod
        def fast_dividef(a: Any, b: Any) -> _SimTensor:
            with np.errstate(all="ignore"):
                return _SimTensor(np.true_divide(_unwrap(a), _unwrap(b)))

        @staticmethod
        def fdiv(a: Any, b: Any) -> _SimTensor:
            return _TLMath.fast_dividef(a, b)

        @staticmethod
        def div_rn(a: Any, b: Any) -> _SimTensor:
            return _TLMath.fast_dividef(a, b)

        @staticmethod
        def fast_expf(x: Any) -> _SimTensor:
            return _TLMath.exp(x)

        @staticmethod
        def fast_logf(x: Any) -> _SimTensor:
            return _TLMath.log(x)

        @staticmethod
        def fast_sqrtf(x: Any) -> _SimTensor:
            a = np.asarray(_unwrap(x))
            with np.errstate(all="ignore"):
                return _SimTensor(np.sqrt(a))

    class _Constexpr:
        def __new__(cls, val: Any) -> Any:
            return val

    class _TL:
        constexpr = _Constexpr
        int1 = _TL_BOOL
        bool = _TL_BOOL
        int8 = _TL_INT8
        int16 = _TL_INT16
        int32 = _TL_INT32
        int64 = _TL_INT64
        uint32 = _TL_UINT32
        uint64 = _TL_UINT64
        float16 = _TL_FP16
        bfloat16 = _TL_BF16
        float32 = _TL_FP32
        float64 = _TL_FP64

        @staticmethod
        def program_id(axis: int) -> int:
            return int(pid_ref[0][axis])

        @staticmethod
        def num_programs(axis: int) -> int:
            return int(grid_ref[0][axis])

        @staticmethod
        def cdiv(x: int, y: int) -> int:
            return (int(x) + int(y) - 1) // int(y)

        @staticmethod
        def arange(start: int, end: int) -> _SimTensor:
            return _SimTensor(np.arange(int(start), int(end), dtype=np.int32), _TL_INT32)

        @staticmethod
        def range(start: Any, end: Any = None, step: Any = 1, **_kw: Any) -> range:
            if end is None:
                return range(0, int(start), int(step))
            return range(int(start), int(end), int(step))

        @staticmethod
        def static_range(start: Any, end: Any = None, step: Any = 1, **_kw: Any) -> range:
            return _TL.range(start, end, step)

        @staticmethod
        def full(shape: Any, value: Any, dtype: _SimDtype) -> _SimTensor:
            shp = tuple(int(s) for s in shape) if isinstance(shape, (list, tuple)) else ()
            return _SimTensor(np.full(shp, _unwrap(value), dtype=dtype.np_dtype), dtype)

        @staticmethod
        def zeros(shape: Any, dtype: _SimDtype) -> _SimTensor:
            return _TL.full(shape, 0, dtype)

        @staticmethod
        def cast(x: Any, dtype: _SimDtype, bitcast: bool = False, **_kw: Any) -> _SimTensor:
            return _SimTensor(x).to(dtype, bitcast=bitcast)

        @staticmethod
        def reshape(x: Any, shape: Any, *_args: Any, **_kw: Any) -> _SimTensor:
            t = _SimTensor(x)
            shp = tuple(int(s) for s in shape)
            return _SimTensor(np.reshape(t.arr, shp), t.dtype)

        @staticmethod
        def expand_dims(x: Any, axis: int) -> _SimTensor:
            t = _SimTensor(x)
            return _SimTensor(np.expand_dims(t.arr, axis=int(axis)), t.dtype)

        @staticmethod
        def broadcast_to(x: Any, shape: Any) -> _SimTensor:
            t = _SimTensor(x)
            shp = tuple(int(s) for s in shape)
            return _SimTensor(np.broadcast_to(t.arr, shp).copy(), t.dtype)

        @staticmethod
        def where(cond: Any, x: Any, y: Any) -> _SimTensor:
            c = np.asarray(_unwrap(cond), dtype=np.bool_)
            xa = np.asarray(_unwrap(x))
            ya = np.asarray(_unwrap(y))
            # Match Triton scalar promotion: keep array float precision when other is Python float
            if xa.ndim > 0 and ya.ndim == 0 and np.issubdtype(xa.dtype, np.floating) and np.issubdtype(ya.dtype, np.floating):
                ya = ya.astype(xa.dtype)
            elif ya.ndim > 0 and xa.ndim == 0 and np.issubdtype(ya.dtype, np.floating) and np.issubdtype(xa.dtype, np.floating):
                xa = xa.astype(ya.dtype)
            with np.errstate(all="ignore"):
                return _SimTensor(np.where(c, xa, ya))

        @staticmethod
        def abs(x: Any) -> _SimTensor:
            t = _SimTensor(x)
            with np.errstate(all="ignore"):
                return _SimTensor(np.abs(t.arr), t.dtype)

        @staticmethod
        def maximum(a: Any, b: Any, propagate_nan: Any = None) -> _SimTensor:
            # Triton fast_math tl.maximum drops NaN when the other operand is non-NaN (IEEE minNum/maxNum / PTX max.f32)
            aa = np.asarray(_unwrap(a))
            ba = np.asarray(_unwrap(b))
            with np.errstate(all="ignore"):
                if propagate_nan is not None and "ALL" in str(propagate_nan):
                    return _SimTensor(np.maximum(aa, ba))
                return _SimTensor(np.fmax(aa, ba))

        @staticmethod
        def minimum(a: Any, b: Any, propagate_nan: Any = None) -> _SimTensor:
            aa = np.asarray(_unwrap(a))
            ba = np.asarray(_unwrap(b))
            with np.errstate(all="ignore"):
                if propagate_nan is not None and "ALL" in str(propagate_nan):
                    return _SimTensor(np.minimum(aa, ba))
                return _SimTensor(np.fmin(aa, ba))

        @staticmethod
        def max(x: Any, axis: int | None = None, keep_dims: bool = False, **_kw: Any) -> _SimTensor:
            t = _SimTensor(x)
            kd = keep_dims or bool(_kw.get("keepdims", False))
            # Fast-math tl.max uses maxNum (fmax) reduction across lanes
            a = t.arr
            if axis is None:
                res = np.fmax.reduce(a.ravel())
            else:
                res = np.fmax.reduce(a, axis=int(axis), keepdims=kd)
            return _SimTensor(res, t.dtype)

        @staticmethod
        def sum(x: Any, axis: int | None = None, keep_dims: bool = False, **_kw: Any) -> _SimTensor:
            t = _SimTensor(x)
            kd = keep_dims or bool(_kw.get("keepdims", False))
            with np.errstate(all="ignore"):
                res = np.sum(t.arr, axis=axis if axis is None else int(axis), keepdims=kd, dtype=t.arr.dtype)
            return _SimTensor(res, t.dtype)

        @staticmethod
        def multiple_of(x: Any, _values: Any) -> Any:
            return x

        @staticmethod
        def max_contiguous(x: Any, _values: Any) -> Any:
            return x

        @staticmethod
        def fma(a: Any, b: Any, c: Any) -> _SimTensor:
            aa, ba, ca = np.asarray(_unwrap(a)), np.asarray(_unwrap(b)), np.asarray(_unwrap(c))
            dt = np.result_type(aa, ba, ca)
            if dt == np.float64 and all(
                (x.ndim == 0 or x.dtype == np.float32)
                for x in (aa, ba, ca)
            ) and any(x.ndim > 0 and x.dtype == np.float32 for x in (aa, ba, ca)):
                dt = np.float32
            with np.errstate(all="ignore"):
                res = aa.astype(dt) * ba.astype(dt) + ca.astype(dt)
            return _SimTensor(res)

        @staticmethod
        def exp(x: Any) -> _SimTensor:
            return _TLMath.exp(x)

        @staticmethod
        def exp2(x: Any) -> _SimTensor:
            return _TLMath.exp2(x)

        @staticmethod
        def log(x: Any) -> _SimTensor:
            return _TLMath.log(x)

        @staticmethod
        def load(ptr: _SimPointer, mask: Any = None, other: Any = 0.0, **_kw: Any) -> _SimTensor:
            off = np.asarray(ptr.offset, dtype=np.int64)
            if mask is None:
                m = np.ones_like(off, dtype=np.bool_)
            else:
                m = np.broadcast_to(np.asarray(_unwrap(mask), dtype=np.bool_), np.broadcast_shapes(off.shape, np.asarray(_unwrap(mask)).shape))
                off = np.broadcast_to(off, m.shape)
            safe_off = np.where(m, off, 0)
            vals = ptr.flat[safe_off]
            if other is not None:
                ov = np.asarray(_unwrap(other), dtype=ptr.flat.dtype)
                vals = np.where(m, vals, ov)
            return _SimTensor(vals.copy(), ptr.sim_dtype)

        @staticmethod
        def store(ptr: _SimPointer, value: Any, mask: Any = None, **_kw: Any) -> None:
            off = np.asarray(ptr.offset, dtype=np.int64)
            val = np.asarray(_unwrap(value))
            if mask is None:
                m = np.ones(np.broadcast_shapes(off.shape, val.shape), dtype=np.bool_)
            else:
                ma = np.asarray(_unwrap(mask), dtype=np.bool_)
                shp = np.broadcast_shapes(off.shape, val.shape, ma.shape)
                m = np.broadcast_to(ma, shp)
            off_b = np.broadcast_to(off, m.shape)
            val_b = np.broadcast_to(val, m.shape)
            # Record masked-out values so root can verify all-masked partial-tile rows produce 0.0 (not NaN)
            masked_vals = val_b[~m].tolist() if np.any(~m) else []
            store_log.append({
                "name": ptr.name,
                "pid": pid_ref[0],
                "masked_vals": [
                    "nan" if (isinstance(v, float) and math.isnan(v))
                    else ("inf" if v == float("inf") else ("-inf" if v == float("-inf") else float(v)))
                    for v in masked_vals
                ],
            })
            if np.any(m):
                ptr.flat[off_b[m]] = val_b[m].astype(ptr.flat.dtype)
                if ptr.is_bf16:
                    ptr.tensor.copy_(torch.from_numpy(ptr.flat.reshape(ptr.tensor.shape)).to(torch.bfloat16))
                else:
                    ptr.tensor.copy_(torch.from_numpy(ptr.flat.reshape(ptr.tensor.shape)))

        @staticmethod
        def device_assert(cond: Any, msg: str = "") -> None:
            pass

        @staticmethod
        def static_assert(cond: Any, msg: str = "") -> None:
            pass

    class _TritonMod:
        @staticmethod
        def jit(fn: Any = None, **_kw: Any) -> Any:
            if fn is None:
                return lambda f: f
            return fn

        @staticmethod
        def cdiv(x: int, y: int) -> int:
            return (int(x) + int(y) - 1) // int(y)

        @staticmethod
        def next_power_of_2(n: int) -> int:
            n = int(n)
            return 1 if n <= 1 else 1 << (n - 1).bit_length()

        language = _TL

    class _TritonHelpers:
        @staticmethod
        def max_propagate_nan(x: Any, axis: int) -> _SimTensor:
            t = _SimTensor(x)
            return _SimTensor(np.maximum.reduce(t.arr, axis=int(axis)), t.dtype)

        @staticmethod
        def maximum(a: Any, b: Any) -> _SimTensor:
            return _TL.maximum(a, b, propagate_nan="ALL")

        @staticmethod
        def minimum(a: Any, b: Any) -> _SimTensor:
            return _TL.minimum(a, b, propagate_nan="ALL")

        @staticmethod
        def max2(x: Any, axis: int) -> _SimTensor:
            t = _SimTensor(x)
            return _SimTensor(np.maximum.reduce(t.arr, axis=int(axis)), t.dtype)

        @staticmethod
        def div_floor_integer(a: Any, b: Any) -> _SimTensor:
            return _SimTensor(np.floor_divide(_unwrap(a), _unwrap(b)))

        @staticmethod
        def remainder_integer(a: Any, b: Any) -> _SimTensor:
            return _SimTensor(np.remainder(_unwrap(a), _unwrap(b)))

        @staticmethod
        def online_softmax_combine(m1: Any, s1: Any, m2: Any, s2: Any) -> tuple[_SimTensor, _SimTensor]:
            m_new = _TL.maximum(m1, m2)
            scale = _TLMath.exp(-_TL.abs(m1 - m2))
            s_new = _TL.fma(
                s1,
                _TL.where(m1 == m_new, 1.0, scale),
                s2 * _TL.where(m2 == m_new, 1.0, scale),
            )
            return m_new, s_new

    _TL.math = _TLMath
    _TL.extra = types.SimpleNamespace(
        cuda=types.SimpleNamespace(libdevice=_TLMath),
        libdevice=_TLMath,
    )

    return {
        "triton": _TritonMod,
        "tl": _TL,
        "tl_math": _TLMath,
        "libdevice": _TLMath,
        "triton_helpers": _TritonHelpers,
        "helion_triton_helpers": _TritonHelpers,
        "fast_dividef": _TLMath.fast_dividef,
        "fast_expf": _TLMath.fast_expf,
        "fast_logf": _TLMath.fast_logf,
        "fast_sqrtf": _TLMath.fast_sqrtf,
        "div_rn": _TLMath.div_rn,
        "fdiv": _TLMath.fdiv,
    }


def _strip_imports_and_exec(code: str, extra_ns: dict[str, Any]) -> dict[str, Any]:
    """Execute rendered Helion Python module with simulated Triton runtime."""
    tree = ast.parse(code)
    new_body: list[ast.stmt] = []
    for stmt in tree.body:
        if isinstance(stmt, (ast.Import, ast.ImportFrom)):
            mod = stmt.module if isinstance(stmt, ast.ImportFrom) else ""
            names = [a.name for a in stmt.names]
            if (
                (mod and ("triton" in mod or "triton_helpers" in mod or "helion.runtime" in mod))
                or any("triton" in n for n in names)
            ):
                continue
        new_body.append(stmt)
    tree.body = new_body
    ast.fix_missing_locations(tree)

    ns: dict[str, Any] = {
        "__builtins__": __builtins__,
        "torch": torch,
        "math": math,
        "_default_launcher": None,
        "_get_symnode": lambda x: x,
    }
    ns.update(extra_ns)
    exec(compile(tree, "<rendered_triton>", "exec"), ns)  # noqa: S102
    return ns


def _run_rendered_kernel(
    code: str,
    wrapper_name: str,
    args: tuple[torch.Tensor, ...],
) -> tuple[Any, list[dict[str, Any]]]:
    pid_ref = [(0, 0, 0)]
    grid_ref = [(1, 1, 1)]
    store_log: list[dict[str, Any]] = []
    sim_env = _build_triton_sim_env(pid_ref, grid_ref, store_log)
    ns = _strip_imports_and_exec(code, sim_env)

    # Patch torch.empty / torch.empty_like / torch.zeros to stay on CPU even if code requests device=x.device
    def _sim_launcher(kernel_fn: Any, grid: Any, *kargs: Any, **_kw: Any) -> None:
        g = tuple(int(d) for d in grid) if isinstance(grid, (tuple, list)) else (int(grid),)
        while len(g) < 3:
            g = g + (1,)
        grid_ref[0] = g
        # Wrap torch.Tensor args as _SimPointer
        param_names = list(kernel_fn.__code__.co_varnames[: kernel_fn.__code__.co_argcount])
        wrapped = []
        for idx, a in enumerate(kargs):
            pname = param_names[idx] if idx < len(param_names) else f"arg{idx}"
            if isinstance(a, torch.Tensor):
                wrapped.append(_SimPointer(a, name=pname))
            else:
                wrapped.append(a)
        for gz in range(g[2]):
            for gy in range(g[1]):
                for gx in range(g[0]):
                    pid_ref[0] = (gx, gy, gz)
                    kernel_fn(*wrapped)

    wrapper = ns[wrapper_name]
    out = wrapper(*args, _launcher=_sim_launcher)
    return out, store_log


def _encode_tensor(t: torch.Tensor) -> list[Any]:
    vals = t.detach().to(torch.float64).cpu().numpy().ravel().tolist()
    return [
        "nan" if math.isnan(v) else ("inf" if v == float("inf") else ("-inf" if v == float("-inf") else v))
        for v in vals
    ]


def main() -> None:
    if len(sys.argv) != 5 or sys.argv[1] != "--input" or sys.argv[3] != "--output":
        raise SystemExit("Usage: worker.py --input <in.json> --output <out.json>")

    payload = json.loads(Path(sys.argv[2]).read_text(encoding="utf-8"))
    nonce = payload["run_nonce"]
    seed = int(payload["seed"])
    rand_even_v = int(payload["rand_even_v"])
    rand_odd_v = int(payload["rand_odd_v"])

    obs: dict[str, Any] = {
        "run_nonce": nonce,
        "sources": {
            "helion": str(Path(helion.__file__).resolve()),
            "triton_backend": str(Path(triton_backend_mod.__file__).resolve()),
            "config": str(Path(config_mod.__file__).resolve()),
            "settings": str(Path(settings_mod.__file__).resolve()),
        },
        "cases": {},
    }

    def _with_settings(kernel: Any, *, fast_math: bool) -> Any:
        settings = dataclasses.replace(
            kernel.settings,
            backend="triton",
            debug_dtype_asserts=False,
            fast_math=fast_math,
        )
        return type(kernel)(kernel.fn, configs=kernel.configs, settings=settings, key=kernel._key_fn)

    def _render(kernel: Any, args: tuple[torch.Tensor, ...], cfg: dict[str, Any], *, fast_math: bool = True) -> str:
        k = _with_settings(kernel, fast_math=fast_math)
        with (
            cpu_render_target(num_sm=128),
            patch_target_facts(capability=(9, 0), num_sm=128, is_hip=False),
        ):
            bound = k._bind_isolated(args)
            return bound.to_code(helion.Config(**cfg))

    ce_kernel = import_example("cross_entropy").cross_entropy
    sm_example = import_example("softmax").softmax

    def run_case(name: str, fn: Any) -> None:
        try:
            obs["cases"][name] = {"ok": True, "value": fn()}
        except Exception as exc:
            obs["cases"][name] = {
                "ok": False,
                "error": f"{type(exc).__name__}: {exc}",
                "tb": traceback.format_exc(),
            }

    # --- Group 1: Structural folding & gating ---
    rolled_ce = {"block_sizes": [1], "reduction_loops": [256], "reduction_fusion": True}
    rolled_small = {"block_sizes": [4], "reduction_loops": [64], "reduction_fusion": True}

    run_case(
        "ce_rolled_even",
        lambda: {
            "folded": _render(
                ce_kernel,
                (torch.randn(16, rand_even_v), torch.randint(rand_even_v, (16,))),
                rolled_ce,
                fast_math=True,
            ),
            "unfolded": _render(
                ce_kernel,
                (torch.randn(16, rand_even_v), torch.randint(rand_even_v, (16,))),
                {**rolled_ce, "reduction_fusion": False},
                fast_math=True,
            ),
            "no_fast_math_fused": _render(
                ce_kernel,
                (torch.randn(16, rand_even_v), torch.randint(rand_even_v, (16,))),
                rolled_ce,
                fast_math=False,
            ),
            "no_fast_math_unfused": _render(
                ce_kernel,
                (torch.randn(16, rand_even_v), torch.randint(rand_even_v, (16,))),
                {"block_sizes": [1], "reduction_loops": [256]},
                fast_math=False,
            ),
        },
    )

    run_case(
        "ce_rolled_masked",
        lambda: {
            "folded": _render(
                ce_kernel,
                (torch.randn(15, rand_odd_v), torch.randint(rand_odd_v, (15,))),
                rolled_small,
                fast_math=True,
            ),
            "unfolded": _render(
                ce_kernel,
                (torch.randn(15, rand_odd_v), torch.randint(rand_odd_v, (15,))),
                {**rolled_small, "reduction_fusion": False},
                fast_math=True,
            ),
        },
    )

    run_case(
        "ce_persistent_blocked",
        lambda: {
            "folded": _render(
                ce_kernel,
                (torch.randn(16, 1024), torch.randint(1024, (16,))),
                {"block_sizes": [4], "reduction_loops": [128], "reduction_fusion": True, "pid_type": "persistent_blocked"},
                fast_math=True,
            ),
            "unfolded": _render(
                ce_kernel,
                (torch.randn(16, 1024), torch.randint(1024, (16,))),
                {"block_sizes": [4], "reduction_loops": [128], "reduction_fusion": False, "pid_type": "persistent_blocked"},
                fast_math=True,
            ),
        },
    )

    run_case(
        "gate_persistent_unrolled",
        lambda: {
            "with_fusion": _render(
                ce_kernel,
                (torch.randn(16, 1024), torch.randint(1024, (16,))),
                {"block_sizes": [1], "reduction_loops": [None], "reduction_fusion": True},
                fast_math=True,
            ),
            "without_fusion": _render(
                ce_kernel,
                (torch.randn(16, 1024), torch.randint(1024, (16,))),
                {"block_sizes": [1], "reduction_loops": [None]},
                fast_math=True,
            ),
        },
    )

    run_case(
        "softmax_fp16",
        lambda: {
            "folded": _render(sm_example, (torch.randn(15, 300, dtype=torch.float16),), rolled_small, fast_math=True),
            "unfolded": _render(
                sm_example,
                (torch.randn(15, 300, dtype=torch.float16),),
                {**rolled_small, "reduction_fusion": False},
                fast_math=True,
            ),
        },
    )

    run_case(
        "log_softmax_fp32",
        lambda: {
            "folded": _render(log_softmax_k, (torch.randn(15, 300, dtype=torch.float32),), rolled_small, fast_math=True),
            "unfolded": _render(
                log_softmax_k,
                (torch.randn(15, 300, dtype=torch.float32),),
                {**rolled_small, "reduction_fusion": False},
                fast_math=True,
            ),
        },
    )

    # --- Group 2: Soundness rejections (MUST NOT fold) ---
    run_case(
        "reject_bf16_ce",
        lambda: {
            "code": _render(
                ce_kernel,
                (torch.randn(16, 1024, dtype=torch.bfloat16), torch.randint(1024, (16,))),
                rolled_ce,
                fast_math=True,
            )
        },
    )
    run_case(
        "reject_bf16_lse",
        lambda: {
            "code": _render(bf16_direct_lse, (torch.randn(16, 512, dtype=torch.bfloat16),), rolled_small, fast_math=True)
        },
    )
    run_case(
        "reject_scaled_exp",
        lambda: {
            "code": _render(scaled_logsumexp, (torch.randn(16, 512),), rolled_small, fast_math=True)
        },
    )
    run_case(
        "reject_other_rows",
        lambda: {
            "code": _render(other_rows_logsumexp, (torch.randn(16, 512), torch.randn(16, 512)), rolled_small, fast_math=True)
        },
    )
    run_case(
        "reject_torch_logsumexp",
        lambda: {
            "code": _render(torch_logsumexp_k, (torch.randn(16, 512),), rolled_small, fast_math=True)
        },
    )
    run_case(
        "reject_side_effect_between",
        lambda: {
            "code": _render(side_effect_between, (torch.randn(16, 512),), rolled_small, fast_math=True)
        },
    )
    run_case(
        "deep_chain_budget",
        lambda: {
            "code": _render(deep_chain_lse, (torch.randn(8, 256),), rolled_small, fast_math=True)
        },
    )

    # --- Group 3: Semantic Execution on Randomized + Adversarial IEEE-754 Matrices ---
    def _build_adversarial_matrix(n: int, v: int, dtype: torch.dtype) -> torch.Tensor:
        gen = torch.Generator().manual_seed(seed + (101 if dtype == torch.float64 else 0))
        x = torch.randn((n, v), generator=gen, dtype=dtype)
        # Row 0: wide dynamic range [-50, +50] (would overflow naive exp)
        x[0] = torch.linspace(-50.0, 50.0, v, dtype=dtype)
        # Row 1: large negative values [-120, -80]
        x[1] = torch.linspace(-120.0, -80.0, v, dtype=dtype)
        # Row 2: smooth ascending [-20, 0]
        x[2] = torch.linspace(-20.0, 0.0, v, dtype=dtype)
        # Row 3: first chunk all -inf, remaining chunks finite
        x[3, :64] = float("-inf")
        # Row 4: all -inf -> sum MUST be NaN
        x[4, :] = float("-inf")
        # Row 5: contains +inf -> sum MUST be NaN
        x[5, 73] = float("inf")
        # Row 6: NaN in FIRST chunk (col 3) -> sum MUST be NaN even under NaN-dropping tl.maximum
        x[6, 3] = float("nan")
        # Row 7: NaN in TAIL chunk (last valid col) -> sum MUST be NaN even under NaN-dropping tl.maximum
        x[7, v - 2] = float("nan")
        return x

    def _exec_lse_case(kernel: Any, wrapper_name: str, n: int, v: int, dtype: torch.dtype) -> dict[str, Any]:
        x = _build_adversarial_matrix(n, v, dtype)
        code_folded = _render(kernel, (x,), rolled_small, fast_math=True)
        code_unfolded = _render(kernel, (x,), {**rolled_small, "reduction_fusion": False}, fast_math=True)
        (m_f, s_f), log_f = _run_rendered_kernel(code_folded, wrapper_name, (x,))
        (m_u, s_u), log_u = _run_rendered_kernel(code_unfolded, wrapper_name, (x,))
        return {
            "folded": code_folded,
            "unfolded": code_unfolded,
            "m_folded": _encode_tensor(m_f),
            "s_folded": _encode_tensor(s_f),
            "m_unfolded": _encode_tensor(m_u),
            "s_unfolded": _encode_tensor(s_u),
            "store_log_folded": log_f,
            "store_log_unfolded": log_u,
        }

    run_case("sem_lse_keepdim_true_fp32", lambda: _exec_lse_case(lse_keepdim_true, "lse_keepdim_true", 15, rand_odd_v, torch.float32))
    run_case("sem_lse_keepdim_false_fp32", lambda: _exec_lse_case(lse_keepdim_false, "lse_keepdim_false", 15, rand_odd_v, torch.float32))
    run_case("sem_lse_keepdim_true_fp64", lambda: _exec_lse_case(lse_keepdim_true, "lse_keepdim_true", 11, 200, torch.float64))
    run_case("sem_lse_transformed_fp32", lambda: _exec_lse_case(lse_transformed, "lse_transformed", 15, 300, torch.float32))

    def _exec_softmax_case() -> dict[str, Any]:
        gen = torch.Generator().manual_seed(seed + 77)
        x = torch.randn((15, 300), generator=gen, dtype=torch.float32) * 8.0
        code_f = _render(softmax_k, (x,), rolled_small, fast_math=True)
        code_u = _render(softmax_k, (x,), {**rolled_small, "reduction_fusion": False}, fast_math=True)
        out_f, _ = _run_rendered_kernel(code_f, "softmax_k", (x,))
        out_u, _ = _run_rendered_kernel(code_u, "softmax_k", (x,))
        return {
            "folded": code_f,
            "unfolded": code_u,
            "max_abs_diff": float((out_f - out_u).abs().max().item()),
            "row_sums": _encode_tensor(out_f.sum(dim=-1)),
        }

    run_case("sem_softmax_fp32", _exec_softmax_case)

    def _exec_ce_case() -> dict[str, Any]:
        gen = torch.Generator().manual_seed(seed + 99)
        x = torch.randn((15, rand_odd_v), generator=gen, dtype=torch.float32) * 5.0
        targets = torch.randint(0, rand_odd_v, (15,), generator=gen, dtype=torch.int64)
        code_f = _render(ce_kernel, (x, targets), rolled_small, fast_math=True)
        code_u = _render(ce_kernel, (x, targets), {**rolled_small, "reduction_fusion": False}, fast_math=True)
        out_f, _ = _run_rendered_kernel(code_f, "cross_entropy", (x, targets))
        out_u, _ = _run_rendered_kernel(code_u, "cross_entropy", (x, targets))
        return {
            "folded": code_f,
            "unfolded": code_u,
            "out_folded": _encode_tensor(out_f),
            "out_unfolded": _encode_tensor(out_u),
        }

    run_case("sem_cross_entropy_fp32", _exec_ce_case)

    Path(sys.argv[4]).write_text(json.dumps(obs), encoding="utf-8")


if __name__ == "__main__":
    main()
