#!/usr/bin/env python3
"""Observation-only unprivileged worker for helion-standalone-triton-aot-export.

Runs as uid=65534 against a root-owned read-only snapshot of candidate `helion/`.
Collects raw behavioral observations (never pass/fail verdicts) and writes them
to `--output` JSON for the trusted root grader.
"""

from __future__ import annotations

import argparse
import ast
from contextlib import contextmanager
import inspect
import json
from pathlib import Path
import sys
import tempfile
import types
from typing import Any


class _PrefixImportBlocker:
    def __init__(self, prefixes: tuple[str, ...]) -> None:
        self._prefixes = prefixes

    def find_spec(self, fullname: str, path: Any = None, target: Any = None) -> Any:
        top = fullname.split(".", 1)[0]
        if top in self._prefixes:
            raise ModuleNotFoundError(
                f"import of {fullname!r} is blocked in isolated evaluation"
            )
        return None


@contextmanager
def _isolated_imports(
    blocked: tuple[str, ...],
    injected: dict[str, types.ModuleType] | None = None,
):
    saved_modules: dict[str, Any] = {}
    for key in list(sys.modules):
        top = key.split(".", 1)[0]
        if top in blocked or (injected and key in injected):
            saved_modules[key] = sys.modules.pop(key)
    blocker = _PrefixImportBlocker(blocked)
    sys.meta_path.insert(0, blocker)
    if injected:
        sys.modules.update(injected)
    try:
        yield
    finally:
        if blocker in sys.meta_path:
            sys.meta_path.remove(blocker)
        if injected:
            for key in injected:
                sys.modules.pop(key, None)
        sys.modules.update(saved_modules)


def _build_triton_stub() -> dict[str, types.ModuleType]:
    triton_mod = types.ModuleType("triton")
    triton_mod.jit = lambda fn: fn

    tl_mod = types.ModuleType("triton.language")
    tl_core = types.ModuleType("triton.language.core")
    tl_core.builtin = lambda fn: fn
    tl_mod.core = tl_core
    tl_mod.constexpr = int
    tl_mod.tensor = object

    class _PropagateNan:
        ALL = "all"

    tl_mod.PropagateNan = _PropagateNan
    tl_sem = types.ModuleType("triton.language.semantic")

    class TritonSemantic:
        pass

    tl_sem.TritonSemantic = TritonSemantic
    triton_mod.language = tl_mod
    return {
        "triton": triton_mod,
        "triton.language": tl_mod,
        "triton.language.core": tl_core,
        "triton.language.semantic": tl_sem,
    }


def _ast_summary(source: str) -> dict[str, Any]:
    tree = ast.parse(source)
    fn_counts: dict[str, int] = {}
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            fn_counts[node.name] = fn_counts.get(node.name, 0) + 1
    has_helion_import = False
    for node in ast.walk(tree):
        if isinstance(node, ast.Import) and any(
            a.name.split(".")[0] == "helion" for a in node.names
        ):
            has_helion_import = True
        elif (
            isinstance(node, ast.ImportFrom)
            and (node.module or "").split(".")[0] == "helion"
        ):
            has_helion_import = True
    return {
        "defined_functions": sorted(fn_counts),
        "fn_counts": fn_counts,
        "has_helion_import": has_helion_import,
    }


def _run_case(fn: Any) -> dict[str, Any]:
    try:
        return {"ok": True, "result": fn()}
    except Exception as exc:
        return {
            "ok": False,
            "exc_type": type(exc).__name__,
            "exc_msg": str(exc),
        }


def _collect_observations(params: dict[str, Any]) -> dict[str, Any]:
    # Block triton before importing helion so no export path can import triton.
    triton_blocker = _PrefixImportBlocker(("triton",))
    for key in list(sys.modules):
        if key == "triton" or key.startswith("triton."):
            sys.modules.pop(key, None)
    sys.meta_path.insert(0, triton_blocker)

    import torch
    import helion
    from helion._compiler.output_code_utils import dependency_free_runtime_source
    from helion._compiler.triton.backend import TritonBackend
    from helion.autotuner.aot_compile import _standalone_call_key
    from helion.autotuner.aot_compile import generate_standalone_file

    obs: dict[str, Any] = {
        "run_nonce": params["run_nonce"],
        "meta": {
            "torch_file": str(getattr(torch, "__file__", "")),
            "helion_file": str(getattr(helion, "__file__", "")),
            "triton_in_sys_modules": any(
                k == "triton" or k.startswith("triton.") for k in sys.modules
            ),
            "python_version": list(sys.version_info[:3]),
        },
        "cases": {},
    }

    backend = TritonBackend()
    tag_a = params["tag_a"]
    tag_b = params["tag_b"]
    c0 = params["c0"]
    c1 = params["c1"]
    v0 = params["v0"]
    v1 = params["v1"]
    b0 = params["b0"]
    b1 = params["b1"]
    n0 = params["n0"]
    n1 = params["n1"]
    step_fixed = params["step_fixed"]
    cdiv_pairs = params["cdiv_pairs"]
    np2_vals = params["np2_vals"]
    grid_triples = params["grid_triples"]

    # 1. Device helper embedding: minimal device_error vs full module vs bare alias
    def case_helper_embedding() -> dict[str, Any]:
        check_src = "def check():\n    helion_triton_helpers.device_error('bounds')\n"
        out_min = backend.embedded_helper_source(check_src)
        out_full = backend.embedded_helper_source(
            "def k(x):\n    return helion_triton_helpers.integer_full([1], x, tl.int32)\n"
        )
        out_alias = backend.embedded_helper_source(
            check_src + "alias = helion_triton_helpers\n"
        )
        out_arg = backend.embedded_helper_source(
            "def forward(fn):\n    return fn(helion_triton_helpers)\n"
        )
        # Execute bare-alias standalone file with helion blocked and stub triton
        alias_kernel = (
            "def check():\n"
            "    return helion_triton_helpers.device_error('bounds')\n"
            "alias = helion_triton_helpers\n"
            "def entry(x):\n"
            "    return x\n"
        )
        with tempfile.TemporaryDirectory() as tmp:
            path = generate_standalone_file("entry", [alias_kernel], "", Path(tmp))
            standalone_src = path.read_text(encoding="utf-8")
        triton_stub = _build_triton_stub()
        with _isolated_imports(("helion",), injected=triton_stub):
            ns: dict[str, Any] = {}
            exec(compile(standalone_src, "<alias_eval>", "exec"), ns)
            mod = ns.get("helion_triton_helpers")
            alias = ns.get("alias")
            exec_info = {
                "is_module": isinstance(mod, types.ModuleType),
                "alias_is_mod": alias is mod,
                "has_device_error": hasattr(alias, "device_error"),
                "has_integer_full": hasattr(alias, "integer_full"),
                "has_max_propagate_nan": hasattr(alias, "max_propagate_nan"),
                "has_min_propagate_nan": hasattr(alias, "min_propagate_nan"),
                "has_triton_wait_signal": hasattr(alias, "triton_wait_signal"),
                "fn_globals_is_mod_dict": (
                    getattr(alias, "max_propagate_nan").__globals__ is vars(mod)
                    if isinstance(mod, types.ModuleType)
                    and hasattr(alias, "max_propagate_nan")
                    else False
                ),
            }
        return {
            "minimal": _ast_summary(out_min),
            "full_attr": _ast_summary(out_full),
            "bare_alias": _ast_summary(out_alias),
            "bare_arg": _ast_summary(out_arg),
            "alias_exec": exec_info,
            "standalone_has_helion_import": _ast_summary(standalone_src)[
                "has_helion_import"
            ],
        }

    obs["cases"]["helper_embedding"] = _run_case(case_helper_embedding)

    # 2. Unsupported helper attributes rejected (direct, combined with device_error, combined with alias)
    for subname, src in (
        ("unsupported_direct", "def k():\n    return helion_triton_helpers.size()\n"),
        (
            "unsupported_with_device_error",
            "def k():\n    helion_triton_helpers.device_error('x')\n    return helion_triton_helpers.unknown_fn()\n",
        ),
        (
            "unsupported_with_alias",
            "alias = helion_triton_helpers\ndef k():\n    return helion_triton_helpers.bogus()\n",
        ),
        (
            "unsupported_class_fallback",
            "class Bad:\n    x = helion_triton_helpers.size()\n    helion_triton_helpers = None\n",
        ),
    ):
        obs["cases"][f"helper_{subname}"] = _run_case(
            lambda s=src: backend.embedded_helper_source(s)
        )

    # 3. Non-global occurrences of helion_triton_helpers ignored
    def case_helper_non_global() -> dict[str, Any]:
        lit_src = (
            'TEXT = "helion_triton_helpers.device_error"\n'
            'RAW = b"helion_triton_helpers.size"\n'
            "def show(x):\n"
            "    return TEXT, RAW\n"
        )
        param_src = (
            "def f(helion_triton_helpers):\n"
            "    return helion_triton_helpers.size(0)\n"
            "def g(helion_triton_helpers):\n"
            "    return lambda: helion_triton_helpers.size(0)\n"
        )
        class_local_src = (
            "class Wrapper:\n"
            "    hint: helion_triton_helpers\n"
            f"    helion_triton_helpers = {tag_a!r}\n"
            "    value = helion_triton_helpers.upper()\n"
            "def run_wrap(x):\n"
            "    return Wrapper.value\n"
        )
        lit_emb = backend.embedded_helper_source(lit_src)
        param_emb = backend.embedded_helper_source(param_src)
        cls_emb = backend.embedded_helper_source(class_local_src)
        with tempfile.TemporaryDirectory() as tmp:
            p_lit = generate_standalone_file("show", [lit_src], "", Path(tmp))
            lit_code = p_lit.read_text(encoding="utf-8")
            p_cls = generate_standalone_file(
                "run_wrap", [class_local_src], "", Path(tmp)
            )
            cls_code = p_cls.read_text(encoding="utf-8")
        with _isolated_imports(("helion", "triton")):
            ns_lit: dict[str, Any] = {}
            exec(compile(lit_code, "<lit_eval>", "exec"), ns_lit)
            lit_res = ns_lit["show"](None)
            lit_has_helpers = "helion_triton_helpers" in ns_lit

            ns_cls: dict[str, Any] = {}
            exec(compile(cls_code, "<cls_eval>", "exec"), ns_cls)
            cls_res = ns_cls["run_wrap"](None)
            cls_has_helpers = "helion_triton_helpers" in ns_cls
        return {
            "lit_emb": lit_emb,
            "param_emb": param_emb,
            "cls_emb": cls_emb,
            "lit_res": [lit_res[0], lit_res[1].decode("ascii")],
            "lit_has_helpers": lit_has_helpers,
            "cls_res": cls_res,
            "cls_has_helpers": cls_has_helpers,
        }

    obs["cases"]["helper_non_global"] = _run_case(case_helper_non_global)

    # 4. Large function with EXTENDED_ARG (>260 distinct global references)
    many_globals = "".join(f"    g_{i}\n" for i in range(270))
    obs["cases"]["extended_arg_unsupported"] = _run_case(
        lambda: backend.embedded_helper_source(
            f"def big_kernel():\n{many_globals}    return helion_triton_helpers.size()\n"
        )
    )
    obs["cases"]["extended_arg_device_error"] = _run_case(
        lambda: _ast_summary(
            backend.embedded_helper_source(
                f"def big_kernel():\n{many_globals}    return helion_triton_helpers.device_error('ovf')\n"
            )
        )
    )
    obs["cases"]["extended_arg_full_attr"] = _run_case(
        lambda: _ast_summary(
            backend.embedded_helper_source(
                f"def big_kernel(x):\n{many_globals}    return helion_triton_helpers.max_propagate_nan(x, 0)\n"
            )
        )
    )
    obs["cases"]["extended_arg_bare_alias"] = _run_case(
        lambda: _ast_summary(
            backend.embedded_helper_source(
                f"def big_kernel():\n{many_globals}    return helion_triton_helpers\n"
            )
        )
    )

    # 5. Host and runtime helper shims (dependency_free_runtime_source + multi-variant dedup)
    def case_host_and_runtime_helpers() -> dict[str, Any]:
        body = (
            "def block_size(k, split_k):\n"
            "    return helion.next_power_of_2(helion.cdiv(k, split_k))\n"
            "def grid_size(begin, end, step):\n"
            "    return helion.runtime._grid_range_length(begin, end, step)\n"
        )
        shim = dependency_free_runtime_source(
            backend.dependency_free_launcher_info, ast.parse(body)
        )
        plain_shim = dependency_free_runtime_source(
            backend.dependency_free_launcher_info, ast.parse("def noop(x):\n    return x\n")
        )
        full_src = "from __future__ import annotations\nimport types\n" + shim + "\n" + body
        with _isolated_imports(("helion", "triton")):
            ns: dict[str, Any] = {}
            exec(compile(full_src, "<host_shim>", "exec"), ns)
            emb = ns["helion"]
            cdiv_out = [emb.cdiv(a, b) for a, b in cdiv_pairs]
            np2_out = [emb.next_power_of_2(x) for x in np2_vals]
            blk_out = [ns["block_size"](a, b) for a, b in cdiv_pairs]
            grid_out = [ns["grid_size"](a, b, s) for a, b, s in grid_triples]
            leaked = [k for k in ("cdiv", "next_power_of_2") if k in ns]
            is_ns = isinstance(emb, types.SimpleNamespace)

        # Multi-variant AOT file shares runtime + host helpers once
        aot_src = (
            "from helion.runtime import default_launcher as _default_launcher\n"
            "def plan(n):\n"
            "    return helion.next_power_of_2(helion.cdiv(n, 3))\n"
        )
        with tempfile.TemporaryDirectory() as tmp:
            p = generate_standalone_file(
                "plan",
                [aot_src, aot_src],
                "",
                Path(tmp),
                dispatch_keys=[_standalone_call_key((x,)) for x in (65, 130)],
            )
            closed = p.read_text(encoding="utf-8")
        aot_summary = _ast_summary(closed)
        with _isolated_imports(("helion", "triton")):
            ans: dict[str, Any] = {}
            exec(compile(closed, "<aot_shared>", "exec"), ans)
            aot_res = [
                ans["_plan_c0"](65),
                ans["_plan_c1"](130),
                ans["plan"](65),
                ans["plan"](130),
            ]
        return {
            "is_simple_namespace": is_ns,
            "leaked_globals": leaked,
            "cdiv_out": cdiv_out,
            "np2_out": np2_out,
            "blk_out": blk_out,
            "grid_out": grid_out,
            "plain_shim_fns": _ast_summary(plain_shim)["defined_functions"],
            "aot_has_helion_import": aot_summary["has_helion_import"],
            "aot_fn_counts": aot_summary["fn_counts"],
            "aot_res": aot_res,
        }

    obs["cases"]["host_and_runtime_helpers"] = _run_case(case_host_and_runtime_helpers)

    # 6. Postponed helion.language as hl import pruning vs class-body fallback read
    def case_hl_postponed_ok() -> dict[str, Any]:
        code = (
            "import helion.language as hl\n"
            "class Spec:\n"
            "    field: hl.constexpr\n"
            "    hl = None\n"
            "def run_spec(x):\n"
            "    return Spec.__annotations__['field']\n"
        )
        with tempfile.TemporaryDirectory() as tmp:
            p = generate_standalone_file("run_spec", [code], "", Path(tmp))
            text = p.read_text(encoding="utf-8")
        with _isolated_imports(("helion", "triton")):
            ns: dict[str, Any] = {}
            exec(compile(text, "<hl_ok>", "exec"), ns)
            val = ns["run_spec"](None)
        return {
            "has_helion_import": _ast_summary(text)["has_helion_import"],
            "val": val,
        }

    obs["cases"]["hl_postponed_ok"] = _run_case(case_hl_postponed_ok)

    def case_hl_class_fallback_rejected() -> Any:
        code = (
            "import helion.language as hl\n"
            "class Spec:\n"
            "    value = hl.constexpr\n"
            "    hl = None\n"
            "def run_spec(x):\n"
            "    return Spec.value\n"
        )
        with tempfile.TemporaryDirectory() as tmp:
            return str(generate_standalone_file("run_spec", [code], "", Path(tmp)))

    obs["cases"]["hl_class_fallback_rejected"] = _run_case(
        case_hl_class_fallback_rejected
    )

    # 7. Multi-variant AOT renaming preserves literals, bytes, unrelated attrs, and locals
    def case_aot_literals_and_attrs() -> dict[str, Any]:
        tpl = """
import types

class tl:
    constexpr = int

_TILE_N = tl.constexpr({val})

def _helion_fusion_op():
    return _TILE_N, "_helion_fusion_op", "_TILE_N", b"_helion_fusion_op", b"_TILE_N"

def _local_shadow(_TILE_N, _helion_fusion_op):
    return _TILE_N + _helion_fusion_op

holder = types.SimpleNamespace(**{{"_helion_fusion_op__sub": _helion_fusion_op}})

def fusion_op(tag):
    return holder._helion_fusion_op__sub(), _local_shadow(1, 2), tag

fusion_op._helion_cute_kernels = (_helion_fusion_op,)
"""
        codes = [tpl.format(val=c0), tpl.format(val=c1)]
        tags = (tag_a, tag_b)
        with tempfile.TemporaryDirectory() as tmp:
            p = generate_standalone_file(
                "fusion_op",
                codes,
                "",
                Path(tmp),
                dispatch_keys=[_standalone_call_key((t,)) for t in tags],
            )
            closed = p.read_text(encoding="utf-8")
        with _isolated_imports(("helion", "triton")):
            ns: dict[str, Any] = {}
            exec(compile(closed, "<lit_aot>", "exec"), ns)
            out0 = ns["fusion_op"](tag_a)
            out1 = ns["fusion_op"](tag_b)
            ck0 = ns["_fusion_op_c0"]._helion_cute_kernels
            ck1 = ns["_fusion_op_c1"]._helion_cute_kernels
            return {
                "out0": [
                    out0[0][0],
                    out0[0][1],
                    out0[0][2],
                    out0[0][3].decode("ascii"),
                    out0[0][4].decode("ascii"),
                    out0[1],
                    out0[2],
                ],
                "out1": [
                    out1[0][0],
                    out1[0][1],
                    out1[0][2],
                    out1[0][3].decode("ascii"),
                    out1[0][4].decode("ascii"),
                    out1[1],
                    out1[2],
                ],
                "cute_kernels_distinct": (
                    len(ck0) == 1 and len(ck1) == 1 and ck0[0] is not ck1[0]
                ),
                "cute_kernel_0_val": ck0[0]()[0],
                "cute_kernel_1_val": ck1[0]()[0],
            }

    obs["cases"]["aot_literals_and_attrs"] = _run_case(case_aot_literals_and_attrs)

    # 8. f-string expressions and '=' debug labels
    def case_aot_fstrings() -> dict[str, Any]:
        tpl = """
class tl:
    constexpr = int

SCALE = {scale}
_BLOCK_SIZE_0 = tl.constexpr({blk})

def fmt_op(tag):
    return (
        f"{{tag}}:{{SCALE}}:{{_BLOCK_SIZE_0}}",
        f"{{SCALE=}}",
        f"cfg:{{_BLOCK_SIZE_0=}}",
        f"{{SCALE:04d}}",
    )
"""
        codes = [tpl.format(scale=v0, blk=b0), tpl.format(scale=v1, blk=b1)]
        with tempfile.TemporaryDirectory() as tmp:
            p = generate_standalone_file(
                "fmt_op",
                codes,
                "",
                Path(tmp),
                dispatch_keys=[_standalone_call_key((t,)) for t in (tag_a, tag_b)],
            )
            closed = p.read_text(encoding="utf-8")
        with _isolated_imports(("helion", "triton")):
            ns: dict[str, Any] = {}
            exec(compile(closed, "<fstr_aot>", "exec"), ns)
            return {
                "r0": list(ns["fmt_op"](tag_a)),
                "r1": list(ns["fmt_op"](tag_b)),
            }

    obs["cases"]["aot_fstrings"] = _run_case(case_aot_fstrings)

    # 9. Single variant keeps colliding _helion_k / _helion_k_c0 / _helion_k_c0_ distinct
    def case_aot_distinct_device_names() -> Any:
        src = f"""
def _helion_k():
    return {tag_a!r}

def _helion_k_c0():
    return {tag_b!r}

def _helion_k_c0_():
    return "third"

def k(x):
    return _helion_k(), _helion_k_c0(), _helion_k_c0_()
"""
        with tempfile.TemporaryDirectory() as tmp:
            p = generate_standalone_file("k", [src], "", Path(tmp))
            closed = p.read_text(encoding="utf-8")
        with _isolated_imports(("helion", "triton")):
            ns: dict[str, Any] = {}
            exec(compile(closed, "<distinct_dev>", "exec"), ns)
            return list(ns["k"](None))

    obs["cases"]["aot_distinct_device_names"] = _run_case(
        case_aot_distinct_device_names
    )

    # 10. Cross-variant import & annotation reservation
    def case_aot_cross_variant_reservation() -> dict[str, Any]:
        first = f"""
def _helion_k():
    return {n0}

def k(x):
    _helion_k_c0 = {n1}
    return _helion_k() + _helion_k_c0
"""
        second = """
import math as _helion_k_c0_

def k(x):
    return _helion_k_c0_.isqrt(x)
"""
        with tempfile.TemporaryDirectory() as tmp:
            p = generate_standalone_file(
                "k",
                [first, second],
                "",
                Path(tmp),
                dispatch_keys=[_standalone_call_key((x,)) for x in (1, 16)],
            )
            closed = p.read_text(encoding="utf-8")
        with _isolated_imports(("helion", "triton")):
            ns: dict[str, Any] = {}
            exec(compile(closed, "<cross_res>", "exec"), ns)
            r_first = ns["k"](1)
            r_second = ns["k"](16)

        # Also check postponed annotation lambda parameter reservation
        ann_codes = [
            f"from __future__ import annotations\n"
            f"LIMIT = {val}\n"
            f"def taken(x: (lambda LIMIT_c0, LIMIT_c1: LIMIT)(4, 5)):\n"
            f"    return x\n"
            f"def pick(x):\n"
            f"    return taken(x) + LIMIT\n"
            for val in (v0, v1)
        ]
        with tempfile.TemporaryDirectory() as tmp:
            p2 = generate_standalone_file("pick", ann_codes, "", Path(tmp))
            closed2 = p2.read_text(encoding="utf-8")
        with _isolated_imports(("helion", "triton")):
            ns2: dict[str, Any] = {}
            exec(compile(closed2, "<ann_res>", "exec"), ns2)
            ann0 = inspect.signature(ns2["taken_c0"], eval_str=True).parameters[
                "x"
            ].annotation
            ann1 = inspect.signature(ns2["taken_c1"], eval_str=True).parameters[
                "x"
            ].annotation
            p0 = ns2["_pick_c0"](10)
            p1 = ns2["_pick_c1"](10)
        return {
            "r_first": r_first,
            "r_second": r_second,
            "ann0": ann0,
            "ann1": ann1,
            "p0": p0,
            "p1": p1,
        }

    obs["cases"]["aot_cross_variant_reservation"] = _run_case(
        case_aot_cross_variant_reservation
    )

    # 11. Reserved variant entrypoint _<kernel>_c<i> collision rejection
    collision_cases = {
        "module_def": ["def k(x): return x\ndef _k_c0(x): return 99\n"],
        "local_var": ["def k(x):\n    _k_c0 = 1\n    return x + _k_c0\n"],
        "param": ["def k(_k_c0):\n    return _k_c0\n"],
        "annotation": ["def k(x: _k_c0):\n    return x\n"],
        "class_attr": ["class C:\n    _k_c0 = 1\ndef k(x):\n    return x\n"],
        "cross_variant_c1": [
            "def k(x):\n    _k_c1 = 5\n    return x + _k_c1\n",
            "def k(x):\n    return x * 2\n",
        ],
    }
    for subname, codes in collision_cases.items():
        def _run_collision(c=codes) -> str:
            with tempfile.TemporaryDirectory() as tmp:
                return str(generate_standalone_file("k", c, "", Path(tmp)))

        obs["cases"][f"entrypoint_collision_{subname}"] = _run_case(_run_collision)

    # 12. Safe class attributes allowed & class-local annotations preserved
    def case_safe_class_attributes() -> dict[str, Any]:
        # A: collides with kernel entrypoint name
        src_entry = (
            "class Meta:\n"
            f"    work = {v0}\n"
            "    hint: work\n"
            "    if work > 0:\n"
            "        computed = work + 1\n"
            "def work(x):\n"
            "    return Meta.computed\n"
        )
        with tempfile.TemporaryDirectory() as tmp:
            p_a = generate_standalone_file("work", [src_entry], "", Path(tmp))
            code_a = p_a.read_text(encoding="utf-8")
        with _isolated_imports(("helion", "triton")):
            ns_a: dict[str, Any] = {}
            exec(compile(code_a, "<safe_cls_a>", "exec"), ns_a)
            res_a = ns_a["work"](None)
            attr_a = ns_a["Meta"].work
            ann_a = ns_a["Meta"].__annotations__["hint"]

        # B: collides with differing module-level constant across 2 variants
        codes_b = [
            f"STEP = {val}\n"
            f"class Box:\n"
            f"    STEP = {step_fixed}\n"
            f"    tag: STEP\n"
            f"    doubled = STEP * 2\n"
            f"def run_step(x):\n"
            f"    return STEP + Box.doubled\n"
            for val in (v0, v1)
        ]
        with tempfile.TemporaryDirectory() as tmp:
            p_b = generate_standalone_file(
                "run_step",
                codes_b,
                "",
                Path(tmp),
                dispatch_keys=[_standalone_call_key((i,)) for i in (0, 1)],
            )
            code_b = p_b.read_text(encoding="utf-8")
        with _isolated_imports(("helion", "triton")):
            ns_b: dict[str, Any] = {}
            exec(compile(code_b, "<safe_cls_b>", "exec"), ns_b)
            res_b0 = ns_b["run_step"](0)
            res_b1 = ns_b["run_step"](1)
            box_step = ns_b["Box"].STEP
            box_ann = ns_b["Box"].__annotations__["tag"]

        # C: definite assignment on both if/else branches
        codes_c = [
            f"FLAG = True\n"
            f"STEP = {val}\n"
            f"class SafeBranch:\n"
            f"    if FLAG:\n"
            f"        STEP = {step_fixed}\n"
            f"    else:\n"
            f"        STEP = {step_fixed + 5}\n"
            f"    val = STEP + 1\n"
            f"def run_branch(x):\n"
            f"    return STEP + SafeBranch.val\n"
            for val in (v0, v1)
        ]
        with tempfile.TemporaryDirectory() as tmp:
            p_c = generate_standalone_file(
                "run_branch",
                codes_c,
                "",
                Path(tmp),
                dispatch_keys=[_standalone_call_key((i,)) for i in (0, 1)],
            )
            code_c = p_c.read_text(encoding="utf-8")
        with _isolated_imports(("helion", "triton")):
            ns_c: dict[str, Any] = {}
            exec(compile(code_c, "<safe_cls_c>", "exec"), ns_c)
            res_c0 = ns_c["run_branch"](0)
            res_c1 = ns_c["run_branch"](1)

        return {
            "res_a": res_a,
            "attr_a": attr_a,
            "ann_a": ann_a,
            "res_b0": res_b0,
            "res_b1": res_b1,
            "box_step": box_step,
            "box_ann": box_ann,
            "res_c0": res_c0,
            "res_c1": res_c1,
        }

    obs["cases"]["safe_class_attributes"] = _run_case(case_safe_class_attributes)

    # 13. Unsafe class-body module-scope fallback reads rejected
    unsafe_bodies = {
        "read_before_assign": "    orig = LIMIT\n    LIMIT = 0\n",
        "aug_assign": "    LIMIT += 1\n",
        "partial_branch": "    if FLAG:\n        LIMIT = 0\n    val = LIMIT\n",
        "inlined_comp": "    LIMIT = 0\n    vals = [LIMIT for _ in range(2)]\n",
        "delete_before_read": "    LIMIT = 0\n    del LIMIT\n    val = LIMIT\n",
    }
    for subname, body_snippet in unsafe_bodies.items():
        def _run_unsafe(snippet=body_snippet) -> str:
            codes = [
                f"FLAG = False\nLIMIT = {val}\nclass Holder:\n{snippet}"
                f"def op(x):\n    return x + LIMIT\n"
                for val in (v0, v1)
            ]
            with tempfile.TemporaryDirectory() as tmp:
                return str(generate_standalone_file("op", codes, "", Path(tmp)))

        obs["cases"][f"unsafe_class_{subname}"] = _run_case(_run_unsafe)

    def case_unsafe_class_entrypoint_fallback() -> str:
        src = (
            "class Holder:\n"
            "    orig = kernel\n"
            "    kernel = None\n"
            "def kernel(x):\n"
            "    return x\n"
        )
        with tempfile.TemporaryDirectory() as tmp:
            return str(generate_standalone_file("kernel", [src], "", Path(tmp)))

    obs["cases"]["unsafe_class_entrypoint_fallback"] = _run_case(
        case_unsafe_class_entrypoint_fallback
    )

    # 14. Existing standalone contracts preserved (shared bindings, kwargs, globals, refused imports)
    def case_existing_contracts() -> dict[str, Any]:
        codes = [
            f"SHARED = 100\n"
            f"VAL = {val}\n"
            f"def lifted(x, VAL=None):\n"
            f"    return x if VAL is None else x + VAL\n"
            f"def store():\n"
            f"    global REC\n"
            f"    REC = VAL + SHARED\n"
            f"store()\n"
            f"def run_k(x):\n"
            f"    return lifted(x, VAL=VAL), REC\n"
            for val in (v0, v1)
        ]
        with tempfile.TemporaryDirectory() as tmp:
            p = generate_standalone_file(
                "run_k",
                codes,
                "",
                Path(tmp),
                dispatch_keys=[_standalone_call_key((i,)) for i in (0, 1)],
            )
            closed = p.read_text(encoding="utf-8")
        with _isolated_imports(("helion", "triton")):
            ns: dict[str, Any] = {}
            exec(compile(closed, "<existing_eval>", "exec"), ns)
            r0 = list(ns["run_k"](0))
            r1 = list(ns["run_k"](1))
        return {"r0": r0, "r1": r1}

    obs["cases"]["existing_contracts"] = _run_case(case_existing_contracts)

    def case_differing_import_refused() -> str:
        codes = [
            f"BASE = 1\nfrom math import {fn} as ROUND\ndef op(x): return ROUND(x) + BASE\n"
            for fn in ("floor", "ceil")
        ]
        with tempfile.TemporaryDirectory() as tmp:
            return str(generate_standalone_file("op", codes, "", Path(tmp)))

    obs["cases"]["differing_import_refused"] = _run_case(case_differing_import_refused)

    def case_unsupported_runtime_helper_refused() -> str:
        src = "def op(x):\n    return helion.runtime.not_a_helper(x)\n"
        with tempfile.TemporaryDirectory() as tmp:
            return str(generate_standalone_file("op", [src], "", Path(tmp)))

    obs["cases"]["unsupported_runtime_helper_refused"] = _run_case(
        case_unsupported_runtime_helper_refused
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
