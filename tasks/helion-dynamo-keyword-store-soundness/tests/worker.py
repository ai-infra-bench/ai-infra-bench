#!/usr/bin/env python3
"""Observation-only unprivileged worker for helion-dynamo-keyword-store-soundness.

Runs as uid=65534 against a root-owned read-only snapshot of candidate `helion/`.
Completely offline, CPU-only (TRITON_INTERPRET=1), zero imports of `helion._testing`,
and zero references to PR-introduced internal names or attributes. Records raw
observed tensor outputs, identity checks, and raised exception metadata to
`--output` JSON for grading in the trusted root parent.
"""

from __future__ import annotations

import argparse
from contextlib import ExitStack
from contextlib import contextmanager
import json
import os
from pathlib import Path
import sys
from types import ModuleType
from typing import Any
from unittest.mock import patch

import torch
from torch._dynamo.eval_frame import remove_from_cache
from torch.utils._triton import has_triton
from torch.utils.checkpoint import checkpoint

import helion
import helion.language as hl


# ---------------------------------------------------------------------------
# Self-contained CPU Triton interpreter environment (no helion._testing)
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

    # verifier-allow: patch-no-create (patches third-party triton.runtime.jit.JITFunction for offline CPU interpreter)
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
            # verifier-allow: patch-no-create (patches third-party triton.runtime.jit.JITFunction for offline CPU interpreter)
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


def _to_list(t: torch.Tensor) -> list[float]:
    return [float(v) for v in t.detach().cpu().reshape(-1).tolist()]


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
            "is_runtime_error": isinstance(exc, RuntimeError),
            "exc_msg": str(exc),
        }


def _expect_error(fn: Any) -> dict[str, Any]:
    try:
        res = fn()
        return {"raised": False, "returned_type": type(res).__name__}
    except Exception as exc:
        return {
            "raised": True,
            "exc_type": type(exc).__name__,
            "is_runtime_error": isinstance(exc, RuntimeError),
            "exc_msg": str(exc),
        }


# ---------------------------------------------------------------------------
# Module-level Helion kernels (no closures; explicit backend="triton")
# ---------------------------------------------------------------------------


@helion.kernel(backend="triton", static_shapes=True, autotune_effort="none")
def _kw_store(src: torch.Tensor, dst: torch.Tensor, bias: float) -> None:
    for t in hl.tile(src.numel(), block_size=4):
        hl.store(tensor=dst, index=[t], value=src[t] + bias)


@helion.kernel(backend="triton", static_shapes=True, autotune_effort="none")
def _kw_atomic_add(src: torch.Tensor, dst: torch.Tensor) -> None:
    for t in hl.tile(src.numel(), block_size=4):
        hl.atomic_add(target=dst, index=[t], value=src[t])


@helion.kernel(backend="triton", static_shapes=True, autotune_effort="none")
def _kw_store_return_src(src: torch.Tensor, dst: torch.Tensor, bias: float) -> torch.Tensor:
    dst: torch.Tensor
    n = src.size(0)
    for t in hl.tile(n, block_size=4):
        hl.store(tensor=dst, index=[t], value=src[t] + bias)
    return src


@helion.kernel(backend="triton", static_shapes=True, autotune_effort="none")
def _kw_read_after_write(
    read: torch.Tensor, other: torch.Tensor, dst: torch.Tensor, fill_val: float
) -> torch.Tensor:
    for t in hl.tile(dst.numel(), block_size=4):
        hl.store(
            tensor=dst,
            index=[t],
            value=hl.full([t], 0.0, dtype=dst.dtype) + fill_val,
        )
        hl.atomic_add(target=dst, index=[t], value=read[t] + other[t] * 0)
    return dst


@helion.kernel(backend="triton", static_shapes=True, autotune_effort="none")
def _kw_mixed_return(a: torch.Tensor, b: torch.Tensor, fill_val: float) -> torch.Tensor:
    for t in hl.tile(a.numel(), block_size=4):
        a[t] = hl.full([t], 0.0, dtype=a.dtype) + fill_val
        hl.atomic_add(target=b, index=[t], value=a[t])
    return b


@helion.kernel(backend="triton", static_shapes=True, autotune_effort="none")
def _kw_two_sites_same_dst(
    src: torch.Tensor, dst: torch.Tensor, bias: float, inc: float
) -> None:
    for t in hl.tile(src.numel(), block_size=4):
        hl.store(tensor=dst, index=[t], value=src[t] + bias)
        hl.atomic_add(
            target=dst,
            index=[t],
            value=hl.full([t], 0.0, dtype=dst.dtype) + inc,
        )


@helion.kernel(backend="triton", static_shapes=True, config=helion.Config(block_sizes=[4]))
def _kw_conditional_target(
    src: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    scale: float,
    choose: hl.constexpr,
) -> None:
    span: int = torch.numel(src)
    width = hl.register_block_size(4, 8)
    for t in hl.tile(span, block_size=width):
        hl.store(tensor=a, index=[t], value=src[t] * scale) if choose else hl.store(
            tensor=b, index=[t], value=src[t] * scale
        )


@helion.kernel(backend="triton", static_shapes=True, autotune_effort="none")
def _kw_two_spellings_same_line(
    peer: torch.Tensor, dst: torch.Tensor, flag: hl.constexpr
) -> None:
    for t in hl.tile(peer.numel(), block_size=4):
        one = hl.full([t], 1, dtype=dst.dtype)
        hl.store(tensor=dst, index=[t], value=one) if flag else hl.store(dst, [t], one)


@helion.kernel(backend="triton", static_shapes=True, autotune_effort="none")
def _kw_dynamic_callee(src: torch.Tensor, out: torch.Tensor, bias: float) -> torch.Tensor:
    n = (torch.numel if out[:].stride(0) == 2 else torch.Tensor.dim)(src)
    for t in hl.tile(n, block_size=2):
        hl.store(tensor=out, index=[t], value=src[t] + bias)
    return src


_shape_module = ModuleType("_helion_verifier_kw_shape_module")
_shape_api: Any = torch


@helion.kernel(backend="triton", static_shapes=True, autotune_effort="none")
def _kw_user_module_shape(src: torch.Tensor, out: torch.Tensor) -> torch.Tensor:
    count = _shape_module._verifier_shape_query(out)
    for t in hl.tile(count, block_size=2):
        hl.store(tensor=out, index=[t], value=out[t] + 1)
    return src


@helion.kernel(backend="triton", static_shapes=True, autotune_effort="none")
def _kw_rebound_root_alias(src: torch.Tensor, out: torch.Tensor) -> torch.Tensor:
    count = _shape_api.numel(out)
    for t in hl.tile(count, block_size=2):
        hl.store(tensor=out, index=[t], value=out[t] + 1)
    return src


@helion.kernel(backend="triton", static_shapes=True, autotune_effort="none")
def _kw_annotation_receiver(src: torch.Tensor, out: torch.Tensor) -> torch.Tensor:
    out.fill_(out.stride(0)).unused: int
    for t in hl.tile(src.numel(), block_size=2):
        hl.store(tensor=out, index=[t], value=out[t] + 1)
    return src


# ---------------------------------------------------------------------------
# Observation collection
# ---------------------------------------------------------------------------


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

    src_vals = [float(v) for v in params["src_vals"]]
    slice_vals = [float(v) for v in params["slice_vals"]]
    bias = float(params["bias"])
    inc = float(params["inc"])
    gap_val = float(params["gap_val"])
    scale = float(params["scale"])
    fill_a = float(params["fill_a"])
    fill_b = float(params["fill_b"])
    sentinel_a = float(params["sentinel_a"])
    sentinel_b = float(params["sentinel_b"])

    with _cpu_triton_env():
        from helion._compat import supports_torch_compile_fusion
        from helion._compat import supports_torch_compile_template_lowering

        obs["meta"]["supports_fusion"] = bool(supports_torch_compile_fusion())
        obs["meta"]["supports_template"] = bool(supports_torch_compile_template_lowering())

        # 1. Direct keyword hl.store (dense & strided + return src identity)
        def _case_store() -> dict[str, Any]:
            def fn_drop(s: torch.Tensor, d: torch.Tensor, b: float) -> torch.Tensor:
                _kw_store(s, d, b)
                return d

            def fn_ret(s: torch.Tensor, d: torch.Tensor, b: float) -> torch.Tensor:
                return _kw_store_return_src(s, d, b)

            src = torch.tensor(src_vals, dtype=torch.float32)
            dense = torch.full_like(src, gap_val)
            run_drop = torch.compile(fn_drop, backend="aot_eager", fullgraph=True)
            ret_dense = run_drop(src, dense, bias)

            backing = torch.full((len(src_vals) * 2,), gap_val, dtype=torch.float32)
            strided = backing[::2]
            ret_strided = run_drop(src, strided, bias)

            run_ret = torch.compile(fn_ret, backend="aot_eager", fullgraph=True)
            left = src.clone()
            right = torch.full_like(src, gap_val)
            ret_id = run_ret(left, right, bias)
            return {
                "dense_is_same": ret_dense is dense,
                "dense_out": _to_list(dense),
                "strided_is_same": ret_strided is strided,
                "backing_out": _to_list(backing),
                "ret_is_left": ret_id is left,
                "ret_right": _to_list(right),
            }

        cases["direct_keyword_store"] = _run_case(_case_store)

        # 2. Direct keyword hl.atomic_add (dense & strided)
        def _case_atomic() -> dict[str, Any]:
            def fn_drop(s: torch.Tensor, d: torch.Tensor) -> torch.Tensor:
                _kw_atomic_add(s, d)
                return d

            src = torch.tensor(src_vals, dtype=torch.float32)
            dense = torch.full_like(src, gap_val)
            run_drop = torch.compile(fn_drop, backend="aot_eager", fullgraph=True)
            ret_dense = run_drop(src, dense)

            backing = torch.full((len(src_vals) * 2,), gap_val, dtype=torch.float32)
            strided = backing[::2]
            ret_strided = run_drop(src, strided)
            return {
                "dense_is_same": ret_dense is dense,
                "dense_out": _to_list(dense),
                "strided_is_same": ret_strided is strided,
                "backing_out": _to_list(backing),
            }

        cases["direct_keyword_atomic_add"] = _run_case(_case_atomic)

        # 3. Repeated tensor argument sharing one functional clone
        def _case_repeated_args() -> dict[str, Any]:
            def fn_dup_store(x: torch.Tensor, b: float) -> torch.Tensor:
                _kw_store(x, x, b)
                return x

            def fn_dup_atomic(x: torch.Tensor) -> torch.Tensor:
                _kw_atomic_add(x, x)
                return x

            def fn_raw(x: torch.Tensor, fv: float) -> torch.Tensor:
                return _kw_read_after_write(x, x, x, fv)

            def fn_mixed(x: torch.Tensor, fv: float) -> torch.Tensor:
                return _kw_mixed_return(x, x, fv)

            def fn_local_alias(x: torch.Tensor, fv: float) -> torch.Tensor:
                read = torch.zeros_like(x)
                other = read.view_as(read)
                return _kw_read_after_write(read, other, other, fv)

            src = torch.tensor(src_vals, dtype=torch.float32)
            d1 = src.clone()
            r1 = torch.compile(fn_dup_store, backend="aot_eager", fullgraph=True)(d1, bias)
            d2 = src.clone()
            r2 = torch.compile(fn_dup_atomic, backend="aot_eager", fullgraph=True)(d2)

            x1 = torch.zeros_like(src)
            r3 = torch.compile(fn_raw, backend="aot_eager", fullgraph=True)(x1, fill_a)
            x2 = torch.zeros_like(src)
            r4 = torch.compile(fn_mixed, backend="aot_eager", fullgraph=True)(x2, fill_b)

            local_err = _expect_error(
                lambda: torch.compile(fn_local_alias, backend="aot_eager", fullgraph=True)(
                    torch.zeros_like(src), fill_a
                )
            )
            return {
                "dup_store_same": r1 is d1,
                "dup_store_out": _to_list(d1),
                "dup_atomic_same": r2 is d2,
                "dup_atomic_out": _to_list(d2),
                "raw_same": r3 is x1,
                "raw_out": _to_list(x1),
                "mixed_same": r4 is x2,
                "mixed_out": _to_list(x2),
                "local_alias_err": local_err,
            }

        cases["repeated_tensor_args"] = _run_case(_case_repeated_args)

        # 4. Multiple call sites, conditional targets, mixed spellings same line
        def _case_multi_sites() -> dict[str, Any]:
            def fn_two_sites(
                s: torch.Tensor, d: torch.Tensor, b: float, inc_v: float
            ) -> torch.Tensor:
                _kw_two_sites_same_dst(s, d, b, inc_v)
                return d

            def fn_cond(
                s: torch.Tensor, a: torch.Tensor, b: torch.Tensor, sc: float, c: bool
            ) -> torch.Tensor:
                _kw_conditional_target(s, a, b, sc, c)
                return s

            def fn_same_line(p: torch.Tensor, d: torch.Tensor, f: bool) -> torch.Tensor:
                _kw_two_spellings_same_line(p, d, f)
                return d

            src = torch.tensor(src_vals, dtype=torch.float32)
            two_dst = torch.full_like(src, gap_val)
            r_two = torch.compile(fn_two_sites, backend="aot_eager", fullgraph=True)(
                src, two_dst, bias, inc
            )

            cond_run = torch.compile(fn_cond, backend="aot_eager", fullgraph=True)
            cond_results: dict[str, Any] = {}
            for choose in (False, True):
                a = torch.full_like(src, sentinel_a)
                b = torch.full_like(src, sentinel_b)
                cond_run(src, a, b, scale, choose)
                cond_results[str(choose)] = {"a": _to_list(a), "b": _to_list(b)}

            # Same source line: keyword (True) vs positional (False)
            sl_kw_dst = torch.zeros_like(src)
            torch.compile(fn_same_line, backend="aot_eager", fullgraph=True)(
                src, sl_kw_dst, True
            )
            whole = torch.zeros(len(src_vals) + 1, dtype=torch.float32)
            remove_from_cache(fn_same_line)
            sl_pos_ret = torch.compile(fn_same_line, backend="aot_eager", fullgraph=True)(
                whole[:-1], whole[1:], False
            )
            return {
                "two_sites_same": r_two is two_dst,
                "two_sites_out": _to_list(two_dst),
                "cond_results": cond_results,
                "same_line_kw": _to_list(sl_kw_dst),
                "same_line_pos_ret": _to_list(sl_pos_ret),
                "same_line_pos_whole": _to_list(whole),
            }

        cases["multiple_call_sites"] = _run_case(_case_multi_sites)

        # 5. Provably disjoint basic & interleaved slices of one graph input
        def _case_disjoint_slices() -> dict[str, Any]:
            def fn_adj(x: torch.Tensor, b: float) -> torch.Tensor:
                half = x.shape[0] // 2
                _kw_store_return_src(x[:half], x[half:], b)
                return x

            def fn_interleaved(x: torch.Tensor, b: float) -> torch.Tensor:
                _kw_store_return_src(x[::2], x[1::2], b)
                return x

            def fn_interleaved_atomic(x: torch.Tensor) -> torch.Tensor:
                _kw_atomic_add(x[::2], x[1::2])
                return x

            v1 = torch.tensor(slice_vals, dtype=torch.float32)
            adj_out = torch.compile(fn_adj, backend="aot_eager", fullgraph=True)(v1, bias)

            v2 = torch.tensor(slice_vals, dtype=torch.float32)
            il_out = torch.compile(fn_interleaved, backend="aot_eager", fullgraph=True)(
                v2, bias
            )

            v3 = torch.tensor(slice_vals, dtype=torch.float32)
            il_atom_out = torch.compile(
                fn_interleaved_atomic, backend="aot_eager", fullgraph=True
            )(v3)
            return {
                "adj_out": _to_list(adj_out),
                "interleaved_out": _to_list(il_out),
                "interleaved_atomic_out": _to_list(il_atom_out),
            }

        cases["disjoint_slices"] = _run_case(_case_disjoint_slices)

        # 6. Overlapping & unprovable alias rejections
        def _case_overlap_rejections() -> dict[str, Any]:
            def fn_store(s: torch.Tensor, d: torch.Tensor, b: float) -> torch.Tensor:
                _kw_store(s, d, b)
                return d

            def fn_atomic(s: torch.Tensor, d: torch.Tensor) -> torch.Tensor:
                _kw_atomic_add(s, d)
                return d

            def fn_read_peer(
                s: torch.Tensor, d: torch.Tensor, p: torch.Tensor, b: float
            ) -> torch.Tensor:
                _kw_store(s, d, b)
                return p + 1

            # Overlapping slices
            overlapping = torch.arange(len(src_vals) + 1, dtype=torch.float32)
            orig_overlap = overlapping.clone()
            overlap_err = _expect_error(
                lambda: torch.compile(fn_store, backend="aot_eager", fullgraph=True)(
                    overlapping[:-1], overlapping[1:], bias
                )
            )

            # Expanded broadcast view as destination
            src = torch.tensor(src_vals, dtype=torch.float32)
            scalar = torch.full((1,), sentinel_a, dtype=torch.float32)
            orig_scalar = scalar.clone()
            expand_err = _expect_error(
                lambda: torch.compile(fn_atomic, backend="aot_eager", fullgraph=True)(
                    src, scalar.expand_as(src)
                )
            )

            # Distinct untyped_storage wrapping overlapping bytes of a bytearray
            nbytes = (len(src_vals) + 1) * 4
            buf1 = bytearray(nbytes)
            left1 = torch.frombuffer(buf1, dtype=torch.float32, count=len(src_vals))
            right1 = torch.frombuffer(
                buf1, dtype=torch.float32, count=len(src_vals), offset=4
            )
            diff_storage_1 = left1.untyped_storage() != right1.untyped_storage()
            frombuf_write_err = _expect_error(
                lambda: torch.compile(fn_store, backend="aot_eager", fullgraph=True)(
                    left1, right1, bias
                )
            )

            buf2 = bytearray(nbytes)
            left2 = torch.frombuffer(buf2, dtype=torch.float32, count=len(src_vals))
            right2 = torch.frombuffer(
                buf2, dtype=torch.float32, count=len(src_vals), offset=4
            )
            frombuf_peer_err = _expect_error(
                lambda: torch.compile(fn_read_peer, backend="aot_eager", fullgraph=True)(
                    torch.ones(len(src_vals)), left2, right2, bias
                )
            )
            return {
                "overlap_err": overlap_err,
                "overlap_unchanged": torch.equal(overlapping, orig_overlap),
                "expand_err": expand_err,
                "scalar_unchanged": torch.equal(scalar, orig_scalar),
                "diff_storage_1": bool(diff_storage_1),
                "frombuf_write_err": frombuf_write_err,
                "buf1_unchanged": buf1 == bytearray(nbytes),
                "frombuf_peer_err": frombuf_peer_err,
                "buf2_unchanged": buf2 == bytearray(nbytes),
            }

        cases["overlap_rejections"] = _run_case(_case_overlap_rejections)

        # 7. Rebound wrappers, dynamic callees, evaluated annotations
        def _case_wrapper_rebinds() -> dict[str, Any]:
            def change(out: torch.Tensor) -> int:
                out.fill_(out.stride(0))
                return out.numel()

            def fn_dyn(s: torch.Tensor, o: torch.Tensor, b: float) -> torch.Tensor:
                return _kw_dynamic_callee(s, o, b)

            def fn_mod(s: torch.Tensor, o: torch.Tensor) -> torch.Tensor:
                return _kw_user_module_shape(s, o)

            def fn_root(s: torch.Tensor, o: torch.Tensor) -> torch.Tensor:
                return _kw_rebound_root_alias(s, o)

            def fn_ann(s: torch.Tensor, o: torch.Tensor) -> torch.Tensor:
                return _kw_annotation_receiver(s, o)

            src4 = torch.tensor(src_vals[:4], dtype=torch.float32)
            # Dynamic callee
            dyn_back = torch.full((8,), gap_val, dtype=torch.float32)
            dyn_ret = torch.compile(fn_dyn, backend="aot_eager", fullgraph=True)(
                src4, dyn_back[::2], bias
            )

            global _shape_api
            prev_mod = sys.modules.get(_shape_module.__name__)
            prev_api = _shape_api
            sys.modules[_shape_module.__name__] = _shape_module
            try:
                ones4 = torch.ones(4, dtype=torch.float32)
                # User module attribute rebind
                _shape_module._verifier_shape_query = torch.numel  # type: ignore[attr-defined]
                mod_back = torch.zeros(8, dtype=torch.float32)
                mod_out = mod_back[::2]
                mod_run = torch.compile(fn_mod, backend="aot_eager", fullgraph=True)
                mod_r1 = mod_run(ones4, mod_out)
                mod_out_1 = _to_list(mod_out)
                mod_back.zero_()
                _shape_module._verifier_shape_query = change  # type: ignore[attr-defined]
                mod_r2 = mod_run(ones4, mod_out)
                mod_back_2 = _to_list(mod_back)

                # Bare global alias rebind
                _shape_api = torch
                root_back = torch.zeros(8, dtype=torch.float32)
                root_out = root_back[::2]
                root_run = torch.compile(fn_root, backend="aot_eager", fullgraph=True)
                root_r1 = root_run(ones4, root_out)
                root_out_1 = _to_list(root_out)
                root_back.zero_()
                _shape_module.numel = change  # type: ignore[attr-defined]
                _shape_api = _shape_module
                root_r2 = root_run(ones4, root_out)
                root_back_2 = _to_list(root_back)
            finally:
                _shape_api = prev_api
                if prev_mod is None:
                    sys.modules.pop(_shape_module.__name__, None)
                else:
                    sys.modules[_shape_module.__name__] = prev_mod
                if hasattr(_shape_module, "_verifier_shape_query"):
                    delattr(_shape_module, "_verifier_shape_query")
                if hasattr(_shape_module, "numel"):
                    delattr(_shape_module, "numel")

            # Evaluated annotation with receiver
            ann_src = torch.ones(4, dtype=torch.float32)
            ann_back = torch.zeros(8, dtype=torch.float32)
            ann_out = ann_back[::2]
            ann_ret = torch.compile(fn_ann, backend="aot_eager", fullgraph=True)(
                ann_src, ann_out
            )
            return {
                "dyn_is_src": dyn_ret is src4,
                "dyn_backing": _to_list(dyn_back),
                "mod_r1_is_src": mod_r1 is ones4,
                "mod_out_1": mod_out_1,
                "mod_r2_is_src": mod_r2 is ones4,
                "mod_back_2": mod_back_2,
                "root_r1_is_src": root_r1 is ones4,
                "root_out_1": root_out_1,
                "root_r2_is_src": root_r2 is ones4,
                "root_back_2": root_back_2,
                "ann_is_src": ann_ret is ann_src,
                "ann_backing": _to_list(ann_back),
            }

        cases["wrapper_rebinds"] = _run_case(_case_wrapper_rebinds)

        # 8. Nested tracers & opaque ops soundness
        def _case_nested_and_opaque() -> dict[str, Any]:
            # (a) Root keyword write + torch.cond reading DLPack peer via as_strided
            def fn_cond_escape(
                dst: torch.Tensor, peer: torch.Tensor, flag: torch.Tensor, b: float
            ) -> torch.Tensor:
                _kw_store(peer, dst, b)
                return torch.cond(
                    flag,
                    lambda p: p.as_strided((4,), (1,), 0).sum(),
                    lambda p: p.sum(),
                    (peer,),
                )

            backing_a = torch.zeros(8, dtype=torch.float32)
            dst_a = backing_a[:4]
            peer_a = torch.from_dlpack(backing_a)[4:]
            cond_escape_err = _expect_error(
                lambda: torch.compile(fn_cond_escape, backend="aot_eager", fullgraph=True)(
                    dst_a, peer_a, torch.tensor(True), bias
                )
            )

            # (b) Direct keyword write INSIDE a torch.cond branch with DLPack peer
            def fn_nested_cond_write(
                src: torch.Tensor,
                dst: torch.Tensor,
                peer: torch.Tensor,
                flag: torch.Tensor,
                b: float,
            ) -> torch.Tensor:
                def true_branch(
                    s: torch.Tensor, d: torch.Tensor, p: torch.Tensor
                ) -> torch.Tensor:
                    _kw_store(s, d, b)
                    return d.sum() + p.sum()

                def false_branch(
                    s: torch.Tensor, d: torch.Tensor, p: torch.Tensor
                ) -> torch.Tensor:
                    return d.sum() + p.sum()

                return torch.cond(flag, true_branch, false_branch, (src, dst, peer))

            src_b = torch.tensor(src_vals[:4], dtype=torch.float32)
            dst_b = torch.zeros(4, dtype=torch.float32)
            peer_b = torch.from_dlpack(dst_b)
            nested_cond_err = _expect_error(
                lambda: torch.compile(
                    fn_nested_cond_write, backend="aot_eager", fullgraph=True
                )(src_b, dst_b, peer_b, torch.tensor(True), bias)
            )

            # (c) Direct keyword write inside checkpoint(use_reentrant=False)
            def fn_ckpt(
                src: torch.Tensor, dst: torch.Tensor, peer: torch.Tensor, b: float
            ) -> torch.Tensor:
                def body(
                    s: torch.Tensor, d: torch.Tensor, p: torch.Tensor
                ) -> torch.Tensor:
                    _kw_store(s, d, b)
                    return d.sum()

                return checkpoint(body, src, dst, peer, use_reentrant=False) + peer.sum()

            src_c = torch.zeros(4, dtype=torch.float32)
            dst_c = torch.zeros(4, dtype=torch.float32)
            peer_c = torch.from_dlpack(dst_c)
            ckpt_err = _expect_error(
                lambda: torch.compile(fn_ckpt, backend="aot_eager", fullgraph=True)(
                    src_c, dst_c, peer_c, bias
                )
            )

            return {
                "cond_escape_err": cond_escape_err,
                "backing_a_unchanged": torch.equal(backing_a, torch.zeros_like(backing_a)),
                "nested_cond_err": nested_cond_err,
                "dst_b_unchanged": torch.equal(dst_b, torch.zeros_like(dst_b)),
                "ckpt_err": ckpt_err,
                "dst_c_unchanged": torch.equal(dst_c, torch.zeros_like(dst_c)),
            }

        cases["nested_and_opaque"] = _run_case(_case_nested_and_opaque)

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
