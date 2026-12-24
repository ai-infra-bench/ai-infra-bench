#!/usr/bin/env python3
"""Observation-only unprivileged worker for inductor-dual-index-shared-body.

Runs real TorchInductor TritonScheduling/TritonKernel dual-index-dtype codegen
entirely on CPU (with mocked CUDA device metadata and no Triton runtime) against
the root-owned read-only candidate snapshot of torch/_inductor and
torch/utils/_sympy. Emits raw observations only; grading happens in grade.py.
"""

from __future__ import annotations

import argparse
import ast
import contextlib
import functools
import importlib.util
import json
import os
from pathlib import Path
import re
import sys
import traceback
from types import SimpleNamespace
from typing import Any
from unittest import mock


def _mount_snapshot_subpackages(snapshot_dir: Path) -> None:
    """Load ONLY torch._inductor and torch.utils._sympy from snapshot_dir.

    Removes snapshot_dir from sys.path first so candidate files cannot shadow
    stdlib, torch, sympy, numpy, or other root-owned dependencies.
    """
    snap_str = str(snapshot_dir.resolve())
    sys.path[:] = [p for p in sys.path if os.path.abspath(p or ".") != snap_str]

    import torch  # noqa: PLC0415
    import torch.utils  # noqa: PLC0415

    # Ensure torch._inductor / torch.utils._sympy are NOT cached from site-packages.
    for key in list(sys.modules):
        if (
            key == "torch._inductor"
            or key.startswith("torch._inductor.")
            or key == "torch.utils._sympy"
            or key.startswith("torch.utils._sympy.")
        ):
            del sys.modules[key]

    mounts = [
        ("torch._inductor", snapshot_dir / "torch" / "_inductor"),
        ("torch.utils._sympy", snapshot_dir / "torch" / "utils" / "_sympy"),
    ]
    for pkg_name, pkg_dir in mounts:
        init_file = pkg_dir / "__init__.py"
        if not init_file.is_file():
            raise RuntimeError(f"missing snapshotted package init: {init_file}")
        spec = importlib.util.spec_from_file_location(
            pkg_name,
            str(init_file),
            submodule_search_locations=[str(pkg_dir)],
        )
        if spec is None or spec.loader is None:
            raise RuntimeError(f"failed to create module spec for {pkg_name}")
        module = importlib.util.module_from_spec(spec)
        sys.modules[pkg_name] = module
        spec.loader.exec_module(module)
        # Attach onto parent package namespace as Python import machinery expects.
        parts = pkg_name.split(".")
        parent = sys.modules[".".join(parts[:-1])]
        setattr(parent, parts[-1], module)


def _cpu_cuda_mocks() -> contextlib.ExitStack:
    """Stub CUDA device queries and Triton availability flags for CPU codegen."""
    import torch  # noqa: PLC0415
    import torch._dynamo.device_interface as dev_if  # noqa: PLC0415
    import torch.utils._triton as util_triton  # noqa: PLC0415
    import torch._inductor.codegen.triton as triton_cg  # noqa: PLC0415
    import torch._inductor.codegen.triton_utils as triton_utils  # noqa: PLC0415
    import torch._inductor.runtime.hints as hints  # noqa: PLC0415
    import torch._inductor.scheduler as sched  # noqa: PLC0415
    import torch._inductor.utils as ind_utils  # noqa: PLC0415

    fake_props = SimpleNamespace(
        name="Mock A100",
        major=8,
        minor=0,
        multi_processor_count=108,
        shared_memory_per_block=49152,
        shared_memory_per_block_optin=166912,
        total_memory=40 * 1024**3,
        warp_size=32,
        regs_per_multiprocessor=65536,
        max_threads_per_multi_processor=2048,
        max_threads_per_block=1024,
        xcc_count=None,
    )
    fake_dp = hints.DeviceProperties(
        type="cuda",
        index=0,
        multi_processor_count=108,
        cc=80,
        major=8,
        regs_per_multiprocessor=65536,
        max_threads_per_multi_processor=2048,
        max_threads_per_block=1024,
        warp_size=32,
        xcc_count=None,
    )

    stack = contextlib.ExitStack()
    # Keep device metadata consistent across torch.cuda, DeviceInterface, and DeviceProperties.
    stack.enter_context(mock.patch.object(torch.cuda, "is_available", return_value=True))
    stack.enter_context(mock.patch.object(torch.cuda, "device_count", return_value=1))
    stack.enter_context(mock.patch.object(torch.cuda, "current_device", return_value=0))
    stack.enter_context(mock.patch.object(torch.cuda, "get_device_capability", return_value=(8, 0)))
    stack.enter_context(mock.patch.object(torch.cuda, "get_device_properties", return_value=fake_props))

    cuda_if = dev_if.CudaInterface
    stack.enter_context(mock.patch.object(cuda_if, "is_available", return_value=True))
    stack.enter_context(mock.patch.object(cuda_if, "get_compute_capability", return_value=80))
    stack.enter_context(mock.patch.object(cuda_if, "get_multi_processor_count", return_value=108))
    stack.enter_context(mock.patch.object(cuda_if, "get_device_properties", return_value=fake_props))

    stack.enter_context(
        mock.patch.object(
            hints.DeviceProperties,
            "create",
            classmethod(
                lambda cls, device: hints.DeviceProperties(
                    type="cuda",
                    index=getattr(device, "index", None),
                    multi_processor_count=108,
                    cc=80,
                    major=8,
                    regs_per_multiprocessor=65536,
                    max_threads_per_multi_processor=2048,
                    max_threads_per_block=1024,
                    warp_size=32,
                    xcc_count=None,
                )
            ),
        )
    )
    # Prevent Triton runtime import while enabling Triton source codegen.
    stack.enter_context(mock.patch.object(util_triton, "has_triton", return_value=True))
    stack.enter_context(mock.patch.object(util_triton, "has_triton_package", return_value=False))
    stack.enter_context(mock.patch.object(util_triton, "triton_hash_with_backend", return_value="cpu-mock-hash"))
    stack.enter_context(mock.patch.object(util_triton, "get_triton_version", return_value="3.2.0"))
    stack.enter_context(mock.patch.object(triton_cg, "has_triton_package", return_value=False))
    if hasattr(triton_cg, "has_triton"):
        stack.enter_context(mock.patch.object(triton_cg, "has_triton", return_value=True))
    stack.enter_context(mock.patch.object(sched, "has_triton", return_value=True))
    if hasattr(ind_utils, "has_triton"):
        stack.enter_context(mock.patch.object(ind_utils, "has_triton", return_value=True))
    if hasattr(triton_utils, "has_triton"):
        stack.enter_context(mock.patch.object(triton_utils, "has_triton", return_value=True))
    stack.enter_context(mock.patch.object(triton_cg, "gen_attr_descriptor_import", return_value=""))
    stack.enter_context(
        mock.patch.object(
            ind_utils,
            "get_gpu_shared_memory",
            return_value=49152,
        ) if hasattr(ind_utils, "get_gpu_shared_memory") else contextlib.nullcontext()
    )
    return stack


def _extract_kernel_blocks(code: str) -> list[dict[str, Any]]:
    """Parse emitted @triton_heuristics.* kernel definitions from wrapper source."""
    pattern = re.compile(
        r"(@triton_heuristics\..*?)(?=\n'''|\n\"\"\"|\n\n(?:# |@triton_heuristics\.|def call\(|async_compile\.|if __name__|$)|\Z)",
        flags=re.DOTALL,
    )
    blocks: list[dict[str, Any]] = []
    for match in pattern.finditer(code):
        raw = match.group(1)
        m_name = re.search(r"\bdef\s+(triton_\w+)\s*\(", raw)
        if not m_name:
            continue
        name = m_name.group(1)
        m_def = re.search(r"(def triton_\w+\(.*)", raw, flags=re.DOTALL)
        def_src = m_def.group(1) if m_def else ""
        # Check Python syntax of the entire decorated block.
        syntax_ok = True
        syntax_err = None
        try:
            ast.parse(raw)
        except SyntaxError as exc:
            syntax_ok = False
            syntax_err = str(exc)

        # Normalize for semantic comparison (matches PyTorch test convention).
        cleaned_full = re.sub(r"filename=[^\n]*\n", "", raw)
        norm_full = re.sub(r"\btriton_\w+\b", "KERNEL", cleaned_full)

        def _norm_body(src: str) -> str:
            s = re.sub(r"\bdef triton_\w+\b", "def KERNEL", src)
            names: dict[str, str] = {}
            return re.sub(r"\btmp\d+\b", lambda m: names.setdefault(m[0], f"t{len(names)}"), s)

        # Extract any referenced undefined placeholder-like identifier names in AST.
        bad_names: list[str] = []
        if syntax_ok:
            try:
                tree = ast.parse(def_src)
                for node in ast.walk(tree):
                    if isinstance(node, ast.Name):
                        nm = node.id
                        if "PLACEHOLDER" in nm.upper() or "INDUCTOR_INDEX_DTYPE" in nm.upper():
                            bad_names.append(nm)
            except SyntaxError:
                pass
        # Also catch raw text markers that might appear inside string/decorator or comments.
        raw_placeholder_hits = re.findall(
            r"INDUCTOR_INDEX_DTYPE\w*|<<[A-Z0-9_]*INDEX[A-Z0-9_]*>>|\{\{[A-Z0-9_]*INDEX[A-Z0-9_]*\}\}",
            raw,
        )

        # Extract signature size dtypes from triton_meta={'signature': {...}}
        # Note: Inductor intentionally keeps symbolic stride/size args (ks*) as i64;
        # the kernel's index width governs *numel args (xnumel, ynumel, znumel, r0_numel).
        sig_size_dtypes: dict[str, str] = {}
        m_sig = re.search(r"'signature':\s*\{([^}]*)\}", raw)
        if m_sig:
            for km, vm in re.findall(r"'([^']+)':\s*'([^']+)'", m_sig.group(1)):
                if km.endswith("numel") or km.startswith(("ks", "s")) or vm in ("i32", "i64"):
                    sig_size_dtypes[km] = vm

        # Extract explicit `dtype` occurrences inside def body for quick checks.
        has_tl_int64 = "tl.int64" in def_src
        has_tl_int32 = "tl.int32" in def_src
        is_i64 = "_i64_" in name
        is_i32 = "_i32_" in name

        blocks.append(
            {
                "name": name,
                "is_i64": is_i64,
                "is_i32": is_i32,
                "syntax_ok": syntax_ok,
                "syntax_err": syntax_err,
                "norm_full": norm_full,
                "norm_body": _norm_body(def_src),
                "def_src": def_src,
                "sig_size_dtypes": sig_size_dtypes,
                "has_tl_int64": has_tl_int64,
                "has_tl_int32": has_tl_int32,
                "bad_names": sorted(set(bad_names)),
                "raw_placeholder_hits": sorted(set(raw_placeholder_hits)),
            }
        )
    return blocks


def _codegen_graph(
    fn,
    shape: tuple[int, ...],
    *,
    dual: bool,
    shared: bool,
    same_i64_hints: bool = False,
    static_dims: tuple[int, ...] = (),
    extra_config: dict[str, Any] | None = None,
    hooks=None,
) -> dict[str, Any]:
    """Trace fn with dynamic CUDA FakeTensors and run GraphLowering.codegen() on CPU."""
    import torch  # noqa: PLC0415
    from torch._inductor import config, metrics  # noqa: PLC0415
    import torch._inductor.codegen.simd as simd  # noqa: PLC0415
    from torch._inductor.graph import GraphLowering  # noqa: PLC0415
    from torch._inductor.virtualized import V  # noqa: PLC0415
    from torch._subclasses.fake_tensor import FakeTensorMode  # noqa: PLC0415
    from torch.fx.experimental.proxy_tensor import make_fx  # noqa: PLC0415
    from torch.fx.experimental.symbolic_shapes import ShapeEnv  # noqa: PLC0415
    from torch._dynamo.utils import counters  # noqa: PLC0415

    metrics.reset()
    counters.clear()

    cfg_patch = {
        "dual_index_dtype_kernels": dual,
        "dual_index_dtype_shared_body": shared,
        "cpp_wrapper": False,
        "fx_wrapper": False,
        "benchmark_kernel": False,
        "force_disable_caches": True,
        "triton.autotune_at_compile_time": False,
        "triton.multi_kernel": 0,
        "triton.use_block_ptr": False,
        "triton.descriptive_names": "original_aten",
        "assume_32bit_indexing": False,
        "test_configs.runtime_triton_dtype_assert": False,
    }
    if extra_config:
        cfg_patch.update(extra_config)

    body_calls = 0
    orig_body = simd.SIMDScheduling.codegen_node_schedule_with_kernel
    defined_snapshots: list[dict[str, Any]] = []
    orig_define = simd.SIMDScheduling._define_node_schedule_kernels

    def counting_body(self, node_schedule, kernel):
        nonlocal body_calls
        body_calls += 1
        ret = orig_body(self, node_schedule, kernel)
        if hooks is not None and "after_body" in hooks:
            hooks["after_body"](self, node_schedule, kernel, body_calls)
        return ret

    def recording_define(self, kernels, node_schedule):
        if len(kernels) >= 2:
            k0, k1 = kernels[0], kernels[1]
            ws0 = [getattr(w, "outer_name", None) for w in getattr(k0.args, "workspace_args", ())]
            ws1 = [getattr(w, "outer_name", None) for w in getattr(k1.args, "workspace_args", ())]
            isolation = {
                "distinct_kernel_obj": k0 is not k1,
                "distinct_body": k0.body is not k1.body,
                "distinct_body_lines": k0.body._lines is not k1.body._lines,
                "distinct_cse": k0.cse is not k1.cse,
                "distinct_cse_cache": k0.cse._cache is not k1.cse._cache,
                "distinct_args": k0.args is not k1.args,
                "distinct_input_buffers": k0.args.input_buffers is not k1.args.input_buffers,
                "distinct_workspace_list": k0.args.workspace_args is not k1.args.workspace_args,
                "ws0": ws0,
                "ws1": ws1,
                "k0_has_hint_overrides": bool(getattr(k0, "optimization_hint_overrides", None)),
                "k1_has_hint_overrides": bool(getattr(k1, "optimization_hint_overrides", None)),
                "distinct_hint_overrides": (
                    getattr(k0, "optimization_hint_overrides", None)
                    is not getattr(k1, "optimization_hint_overrides", None)
                )
                if getattr(k1, "optimization_hint_overrides", None) is not None
                else True,
                "k0_dual_ver": getattr(k0, "dual_index_dtype_version", None),
                "k1_dual_ver": getattr(k1, "dual_index_dtype_version", None),
            }
            defined_snapshots.append(isolation)
        return orig_define(self, kernels, node_schedule)

    with contextlib.ExitStack() as stack:
        stack.enter_context(_cpu_cuda_mocks())
        stack.enter_context(config.patch(cfg_patch))
        if same_i64_hints:
            stack.enter_context(
                mock.patch.object(simd, "_int64_kernel_hint_overrides", lambda conditions: None)
            )
        stack.enter_context(
            mock.patch.object(simd.SIMDScheduling, "codegen_node_schedule_with_kernel", counting_body)
        )
        stack.enter_context(
            mock.patch.object(simd.SIMDScheduling, "_define_node_schedule_kernels", recording_define)
        )
        if hooks is not None and "patches" in hooks:
            for p in hooks["patches"]():
                stack.enter_context(p)

        from torch._dynamo.source import ConstantSource  # noqa: PLC0415
        from torch._inductor.choices import InductorChoices  # noqa: PLC0415
        from torch._inductor.debug import DebugContext  # noqa: PLC0415
        from torch._inductor.decomposition import select_decomp_table  # noqa: PLC0415

        shape_env = ShapeEnv(assume_static_by_default=False)
        fake_mode = FakeTensorMode(shape_env=shape_env)
        decomp_table = select_decomp_table()
        with fake_mode:
            sym_shape = [
                int(dim)
                if i in static_dims
                else shape_env.create_symintnode(
                    shape_env.create_symbol(int(dim), ConstantSource(f"x_dim_{i}")),
                    hint=int(dim),
                    source=ConstantSource(f"x_dim_{i}"),
                )
                for i, dim in enumerate(shape)
            ]
            real_x = torch.empty(sym_shape, dtype=torch.float32, device="cuda:0")
            gm = make_fx(fn, tracing_mode="fake", decomposition_table=decomp_table)(real_x)

        graph = GraphLowering(
            gm,
            example_inputs=[real_x],
            shape_env=shape_env,
            cpp_wrapper=False,
        )
        with (
            V.set_fake_mode(fake_mode),
            V.set_graph_handler(graph),
            V.set_debug_handler(DebugContext()),
            V.set_choices_handler(InductorChoices()),
            V.set_real_inputs([real_x]),
        ):
            graph.run(real_x)
            compiled_code = graph.codegen()

        if isinstance(compiled_code, tuple):
            raw_code = compiled_code[0]
        else:
            raw_code = compiled_code
        if hasattr(raw_code, "value"):
            code_str = raw_code.value
        else:
            code_str = str(raw_code)

        blocks = _extract_kernel_blocks(code_str)
        return {
            "body_calls": body_calls,
            "generated_kernel_count": int(metrics.generated_kernel_count),
            "blocks": blocks,
            "defined_snapshots": defined_snapshots,
            "num_i64": sum(1 for b in blocks if b["is_i64"]),
            "num_i32": sum(1 for b in blocks if b["is_i32"]),
            "num_other": sum(1 for b in blocks if not b["is_i64"]),
            "has_i64_tag": "_i64_" in code_str,
        }


def _summarize_op_pair(
    name: str, fn, shape: tuple[int, ...]
) -> dict[str, Any]:
    """Compare flag_off, shared=False (same hints), and shared=True (default & same hints)."""
    off = _codegen_graph(fn, shape, dual=False, shared=True)
    sep_same = _codegen_graph(fn, shape, dual=True, shared=False, same_i64_hints=True)
    sh_same = _codegen_graph(fn, shape, dual=True, shared=True, same_i64_hints=True)
    sh_def = _codegen_graph(fn, shape, dual=True, shared=True, same_i64_hints=False)
    return {
        "name": name,
        "flag_off": off,
        "sep_same_hints": sep_same,
        "shared_same_hints": sh_same,
        "shared_default_hints": sh_def,
    }


def _run_all_probes(nonce: str, seed: int) -> dict[str, Any]:
    import torch  # noqa: PLC0415
    from torch._inductor import config  # noqa: PLC0415
    from torch._inductor.codegen import common  # noqa: PLC0415
    from torch._inductor.codegen.simd import SIMDKernelFeatures  # noqa: PLC0415
    from torch._inductor.codegen.triton import TritonKernel, TritonKernelOverrides  # noqa: PLC0415
    from torch._inductor.utils import IndentedBuffer  # noqa: PLC0415
    from torch._inductor.virtualized import NullKernelHandler, V  # noqa: PLC0415
    from torch.utils._sympy.value_ranges import ValueRanges  # noqa: PLC0415
    import sympy  # noqa: PLC0415

    obs: dict[str, Any] = {
        "run_nonce": nonce,
        "seed": seed,
        "config_default_present": hasattr(config, "dual_index_dtype_shared_body"),
        "config_default_value": getattr(config, "dual_index_dtype_shared_body", None),
        "scenarios": {},
        "errors": {},
    }

    def run_case(case_name: str, thunk) -> None:
        try:
            obs["scenarios"][case_name] = thunk()
        except Exception as exc:
            obs["errors"][case_name] = f"{type(exc).__name__}: {exc}\n{traceback.format_exc()[-1200:]}"

    # Pick small randomized dynamic shapes (hints well below int32 max).
    s0 = 32 + (seed % 33)
    s1 = 48 + ((seed // 7) % 33)
    s2 = 4 + ((seed // 13) % 5)

    # --- Group 1: Shared-body end-to-end dual-kernel codegen ---
    run_case(
        "pointwise",
        lambda: _summarize_op_pair("pointwise", lambda x: (x * 1.5 + x.t()).sin(), (s0, s0)),
    )
    run_case(
        "cat_ge_where",
        lambda: _summarize_op_pair("cat_ge_where", lambda x: torch.cat([x, x * 2.0], 0) + 1.0, (s0, s1)),
    )
    run_case(
        "softmax_reduction",
        lambda: _summarize_op_pair("softmax_reduction", lambda x: torch.softmax(x, -1) * x.sum(0), (s0, s1)),
    )
    run_case(
        "layer_norm",
        lambda: _summarize_op_pair(
            "layer_norm",
            lambda x: torch.nn.functional.layer_norm(x, (x.shape[-1],)),
            (s0, 64),
        ),
    )
    run_case(
        "index_sum_explicit_int64",
        lambda: _summarize_op_pair(
            "index_sum_explicit_int64",
            lambda x: x + torch.arange(x.numel(), device=x.device).view_as(x).sum(-1, keepdim=True),
            (s0, s1),
        ),
    )
    run_case(
        "index_and_int32_value",
        lambda: _summarize_op_pair(
            "index_and_int32_value",
            lambda x: torch.cat([x, x * 2.0], 0).to(torch.int32)
            + torch.cat(
                [
                    torch.arange(x.shape[0], device=x.device).view(-1, 1),
                    torch.arange(x.shape[0], device=x.device).view(-1, 1) + x.shape[0],
                ],
                0,
            ).to(torch.int32),
            (s0, s1),
        ),
    )
    run_case(
        "z_grid_3d",
        lambda: _summarize_op_pair("z_grid_3d", lambda x: (x + 1.0).sin(), (s2, s0, s1)),
    )

    # --- Group 2: Mandatory fallback scenarios ---
    run_case(
        "fallback_argmax",
        lambda: _codegen_graph(
            lambda x: x.argmax(-1) + x.sum(-1).to(torch.int64),
            (s0, s1),
            dual=True,
            shared=True,
        ),
    )

    def _run_unknown_attr():
        def after_body(_self, _ns, kernel, _calls):
            kernel._verifier_opaque_state = object()

        return _codegen_graph(
            lambda x: (x.sin() + 1.0).sum(-1),
            (s0, s1),
            dual=True,
            shared=True,
            hooks={"after_body": after_body},
        )

    run_case("fallback_unknown_kernel_attr", _run_unknown_attr)

    def _run_block_ptr():
        import torch._inductor.codegen.triton_utils as tu  # noqa: PLC0415

        return _codegen_graph(
            lambda x: (x * 1.5 + 1.0).sin(),
            (s0, s1),
            dual=True,
            shared=True,
            extra_config={"triton.use_block_ptr": True},
            hooks={
                "patches": lambda: [
                    mock.patch.object(tu, "has_triton_block_ptr", return_value=True),
                    mock.patch.object(tu, "use_block_ptr_enabled", return_value=True),
                ]
            },
        )

    run_case("fallback_block_ptr", _run_block_ptr)

    def _run_multi_kernel():
        import torch._inductor.codegen.triton as triton_mod  # noqa: PLC0415

        return _codegen_graph(
            lambda x: torch.softmax(x, -1),
            (s0, 64),
            dual=True,
            shared=True,
            static_dims=(1,),
            extra_config={"triton.multi_kernel": 1},
            hooks={
                "patches": lambda: [
                    mock.patch.object(
                        triton_mod.TritonKernel,
                        "should_use_persistent_reduction",
                        return_value=True,
                    )
                ]
            },
        )

    run_case("fallback_multi_kernel", _run_multi_kernel)

    # Helper to inject public V.ops expressions inside the live kernel body context
    # (preserving any WrapperHandler or custom ops handler installed during codegen).
    def _run_with_ops_probe(
        probe_fn,
        *,
        extra_config: dict[str, Any] | None = None,
        extra_patches=None,
    ):
        import torch._inductor.codegen.triton as triton_mod  # noqa: PLC0415

        fired = False
        orig_store = triton_mod.TritonKernel.store

        def probing_store(self, name, index, value, mode=None):
            nonlocal fired
            ret = orig_store(self, name, index, value, mode=mode)
            if not fired and V.kernel is self:
                fired = True
                probe_fn(self)
            return ret

        def build_patches():
            ps = [mock.patch.object(triton_mod.TritonKernel, "store", probing_store)]
            if extra_patches is not None:
                ps.extend(extra_patches())
            return ps

        res = _codegen_graph(
            lambda x: (x * 1.5 + 1.0).sin(),
            (s0, s1),
            dual=True,
            shared=True,
            extra_config=extra_config,
            hooks={"patches": build_patches},
        )
        res["probe_fired"] = fired
        return res

    # Non-agnostic op (floordiv) consuming index-derived int32 value -> MUST fallback.
    run_case(
        "probe_non_agnostic_floordiv",
        lambda: _run_with_ops_probe(
            lambda k: V.ops.floordiv(
                V.ops.index_expr(k.range_trees[0].full_range().symbol(), torch.int32),
                V.ops.constant(2, torch.int32),
            )
        ),
    )

    # Multi-hop arithmetic (add -> mul) into non-agnostic bitwise_and -> MUST fallback.
    run_case(
        "probe_multihop_bitwise_and",
        lambda: _run_with_ops_probe(
            lambda k: V.ops.bitwise_and(
                V.ops.mul(
                    V.ops.add(
                        V.ops.index_expr(k.range_trees[0].full_range().symbol(), torch.int32),
                        V.ops.constant(3, torch.int32),
                    ),
                    V.ops.constant(5, torch.int32),
                ),
                V.ops.constant(7, torch.int32),
            )
        ),
    )

    # Comparison returns bool (NOT derived): feeding bool to to_dtype(int32) stays reusable!
    run_case(
        "probe_cmp_bool_not_derived",
        lambda: _run_with_ops_probe(
            lambda k: V.ops.to_dtype(
                V.ops.lt(
                    V.ops.index_expr(k.range_trees[0].full_range().symbol(), torch.int32),
                    V.ops.constant(16, torch.int32),
                ),
                torch.int32,
            )
        ),
    )

    # where(cmp, fixed, idx) propagates derived from RHS -> floordiv MUST fallback!
    run_case(
        "probe_where_rhs_propagates",
        lambda: _run_with_ops_probe(
            lambda k: (
                lambda idx, fix: V.ops.floordiv(
                    V.ops.where(V.ops.lt(idx, fix), fix, idx),
                    V.ops.constant(2, torch.int32),
                )
            )(
                V.ops.index_expr(k.range_trees[0].full_range().symbol(), torch.int32),
                V.ops.constant(16, torch.int32),
            )
        ),
    )

    # where(cmp, idx, fixed) propagates derived from LHS -> floordiv MUST fallback!
    run_case(
        "probe_where_lhs_propagates",
        lambda: _run_with_ops_probe(
            lambda k: (
                lambda idx, fix: V.ops.floordiv(
                    V.ops.where(V.ops.lt(idx, fix), idx, fix),
                    V.ops.constant(2, torch.int32),
                )
            )(
                V.ops.index_expr(k.range_trees[0].full_range().symbol(), torch.int32),
                V.ops.constant(16, torch.int32),
            )
        ),
    )

    # where(cmp, fixed, fixed) has NO derived branch -> floordiv stays reusable!
    run_case(
        "probe_where_neither_reusable",
        lambda: _run_with_ops_probe(
            lambda k: (
                lambda idx, fix: V.ops.floordiv(
                    V.ops.where(V.ops.lt(idx, fix), fix, fix),
                    V.ops.constant(2, torch.int32),
                )
            )(
                V.ops.index_expr(k.range_trees[0].full_range().symbol(), torch.int32),
                V.ops.constant(16, torch.int32),
            )
        ),
    )

    # Widened add(idx, int64) produces int64 (NOT derived) -> floordiv stays reusable!
    run_case(
        "probe_widened_int64_reusable",
        lambda: _run_with_ops_probe(
            lambda k: V.ops.floordiv(
                V.ops.add(
                    V.ops.index_expr(k.range_trees[0].full_range().symbol(), torch.int32),
                    V.ops.constant(1, torch.int64),
                ),
                V.ops.constant(2, torch.int64),
            )
        ),
    )

    # Store of an index-derived value -> MUST fallback!
    run_case(
        "probe_store_index_derived",
        lambda: _run_with_ops_probe(
            lambda k: V.ops.store(
                next(iter(sorted(k.store_buffer_names))),
                sympy.Integer(0),
                V.ops.index_expr(k.range_trees[0].full_range().symbol(), torch.int32),
            )
        ),
    )

    # Non-agnostic to_dtype(float32) consuming index-derived int32 -> MUST fallback!
    run_case(
        "probe_to_dtype_index_derived",
        lambda: _run_with_ops_probe(
            lambda k: V.ops.to_dtype(
                V.ops.index_expr(k.range_trees[0].full_range().symbol(), torch.int32),
                torch.float32,
            )
        ),
    )

    # value_expr under mask_aware_index_simplification:
    # out-of-range int32 narrowing MUST fallback; in-range stays reusable.
    run_case(
        "probe_mask_narrowing_oob_fallback",
        lambda: _run_with_ops_probe(
            lambda k: TritonKernelOverrides.value_expr(
                k.range_trees[0].full_range().symbol() + 2**31, torch.int32
            ),
            extra_config={"triton.mask_aware_index_simplification": True},
        ),
    )
    run_case(
        "probe_mask_narrowing_inrange_reusable",
        lambda: _run_with_ops_probe(
            lambda k: TritonKernelOverrides.value_expr(
                sympy.Mod(k.range_trees[0].full_range().symbol(), 64), torch.int32
            ),
            extra_config={"triton.mask_aware_index_simplification": True},
        ),
    )

    # Make sure explicit value_expr probe uses a real constant offset and runs inside TritonKernel context
    def _run_explicit_value_expr():
        captured_vars: dict[str, str] = {}

        def probe(k):
            sym = k.range_trees[0].full_range().symbol()
            v32 = TritonKernelOverrides.value_expr(sym + 11, torch.int32)
            v64 = TritonKernelOverrides.value_expr(sym + 13, torch.int64)
            captured_vars["v32"] = str(v32)
            captured_vars["v64"] = str(v64)
            # Also capture raw compute lines appended for these two emissions
            captured_vars["compute_tail"] = k.compute.getvalue()[-400:]

        res = _run_with_ops_probe(probe)
        res["captured_vars"] = captured_vars
        return res

    run_case("probe_explicit_value_expr", _run_explicit_value_expr)

    # WorkspaceArg outer_name must be distinct across the two specialized kernels.
    def _run_workspace_isolation():
        injected = False

        def after_body(_self, _ns, kernel, _calls):
            nonlocal injected
            if injected:
                return
            injected = True
            kernel.args.workspace_args.append(
                common.WorkspaceArg(
                    count=sympy.Integer(16),
                    dtype=torch.float32,
                    device=torch.device("cuda", 0),
                    inner_name="probe_ws",
                    outer_name=common.WorkspaceArg.unique_name(),
                    zero_mode=common.WorkspaceZeroMode.UNINITIALIZED,
                )
            )

        res = _codegen_graph(
            lambda x: (x * 1.5 + 1.0).sin(),
            (s0, s1),
            dual=True,
            shared=True,
            hooks={"after_body": after_body},
        )
        res["injected"] = injected
        return res

    run_case("probe_workspace_isolation", _run_workspace_isolation)

    # check_dtype static_assert emits each version's own dtype for index-derived vars.
    def _run_check_dtype_assert():
        captured_var: dict[str, str] = {}

        def probe(k):
            var = V.ops.index_expr(k.range_trees[0].full_range().symbol(), torch.int32)
            common.check_dtype(k.compute, var, torch.int32)
            captured_var["var"] = str(var)

        res = _run_with_ops_probe(
            probe,
            extra_config={"test_configs.runtime_triton_dtype_assert": True},
            extra_patches=lambda: [
                mock.patch.object(common, "_is_runtime_triton_assert_target", return_value=True)
            ],
        )
        res["captured_var"] = captured_var
        return res

    run_case("probe_check_dtype_assert", _run_check_dtype_assert)

    # NullKernelHandler outside active kernel must continue to work cleanly.
    def _run_null_handler():
        h = NullKernelHandler()
        out = {
            "default_index_dtype": h.index_dtype,
        }
        # Test base-existing public method get_index_dtype_as_torch_dtype if present,
        # else check index_dtype_or_placeholder / get_index_dtype_and_disable_body_reuse.
        if hasattr(h, "get_index_dtype_as_torch_dtype"):
            out["as_torch_dtype"] = str(h.get_index_dtype_as_torch_dtype())
        if hasattr(h, "get_index_dtype_and_disable_body_reuse"):
            out["disable_reuse_dtype"] = str(h.get_index_dtype_and_disable_body_reuse())
        if hasattr(h, "index_dtype_or_placeholder"):
            out["or_placeholder"] = h.index_dtype_or_placeholder
        return out

    run_case("null_kernel_handler", _run_null_handler)

    return obs


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    payload = json.loads(Path(args.input).read_text(encoding="utf-8"))
    nonce = payload["run_nonce"]
    seed = int(payload.get("seed", 17))
    # verifier_lib appends candidate snapshot dir as the last sys.path entry.
    snapshot_dir = Path(sys.path[-1])

    _mount_snapshot_subpackages(snapshot_dir)
    observations = _run_all_probes(nonce, seed)

    out_path = Path(args.output)
    out_path.write_text(json.dumps(observations, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
