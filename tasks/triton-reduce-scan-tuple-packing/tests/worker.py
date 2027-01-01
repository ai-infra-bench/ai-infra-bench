#!/usr/bin/env python3
"""Untrusted Stage A compiler for PTX that root later executes in a clean process."""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
from pathlib import Path
import re
import sys
from typing import Any


MAX_PLAN_BYTES = 2 * 1024 * 1024
MAX_BUNDLE_BYTES = 16 * 1024 * 1024


def _layout(layout_id: str, ttgl: Any) -> Any:
    layouts = {
        "grouped_one": ttgl.DistributedLinearLayout(
            [[1, 0], [4, 0], [8, 0], [16, 0], [64, 0]],
            [[0, 1], [0, 2], [0, 4], [0, 8], [0, 16]],
            [[2, 0], [32, 0]],
            [],
            [128, 32],
        ),
        "grouped_two": ttgl.DistributedLinearLayout(
            [[1, 0], [4, 0], [8, 0], [16, 0], [64, 0], [0, 1]],
            [[0, 2], [0, 4], [0, 8], [0, 16], [0, 32]],
            [[2, 0], [32, 0]],
            [],
            [128, 64],
        ),
        "grouped_interleaved": ttgl.DistributedLinearLayout(
            [[1, 0], [4, 0], [16, 0], [64, 0], [128, 0], [0, 1]],
            [[0, 2], [8, 0], [0, 4], [0, 8], [0, 16]],
            [[2, 0], [32, 0]],
            [],
            [256, 32],
        ),
        "multi_tile_tuple_scan": ttgl.DistributedLinearLayout(
            [[8, 0], [16, 0], [32, 0], [64, 0]],
            [[1, 0], [2, 0], [0, 1], [0, 2], [0, 4]],
            [[4, 0], [0, 0]],
            [],
            [128, 8],
        ),
    }
    try:
        return layouts[layout_id]
    except KeyError as exc:
        raise ValueError(f"unknown compiler layout {layout_id!r}") from exc


def _compile(plan: dict[str, Any]) -> dict[str, Any]:
    import triton
    from triton.backends.compiler import GPUTarget
    from triton.compiler import ASTSource
    from triton.experimental.gluon import language as ttgl
    from triton.experimental.gluon._runtime import GluonASTSource

    source = plan.get("kernel_source")
    specifications = plan.get("kernels")
    if not isinstance(source, str) or not isinstance(specifications, list) or not specifications:
        raise ValueError("compiler plan is incomplete")
    if len(source.encode("utf-8")) > MAX_PLAN_BYTES:
        raise ValueError("kernel source exceeds the compiler-plan size limit")

    source_path = Path.cwd() / "compiler_kernel_definitions.py"
    source_path.write_text(source, encoding="utf-8")
    source_spec = importlib.util.spec_from_file_location("_compiler_kernels", source_path)
    if source_spec is None or source_spec.loader is None:
        raise RuntimeError("cannot load compiler kernel definitions")
    module = importlib.util.module_from_spec(source_spec)
    source_spec.loader.exec_module(module)
    module_namespace = vars(module)
    live_target = triton.runtime.driver.active.get_current_target()
    if live_target.backend != "cuda":
        raise RuntimeError(f"live target is not CUDA: {live_target}")

    targets = {
        "live": live_target,
        "sm80": GPUTarget("cuda", 80, 32),
    }
    compiled: dict[str, Any] = {}
    for specification in specifications:
        key = specification.get("key")
        function_name = specification.get("function")
        num_warps = specification.get("num_warps")
        signature = specification.get("signature")
        constexprs = specification.get("constexprs", {})
        if (not isinstance(key, str) or not isinstance(function_name, str)
                or type(num_warps) is not int or num_warps not in (1, 2, 4, 8)
                or not isinstance(signature, dict) or not isinstance(constexprs, dict)):
            raise ValueError(f"invalid compile specification {specification!r}")
        if key in compiled or function_name not in module_namespace:
            raise ValueError(f"duplicate key or unknown kernel in compile specification {key!r}")
        function = module_namespace[function_name]
        compile_constants = dict(constexprs)
        if layout_id := specification.get("layout"):
            compile_constants["LAYOUT"] = _layout(layout_id, ttgl)
        source_type = GluonASTSource if specification.get("source") == "gluon" else ASTSource

        by_target: dict[str, Any] = {}
        for target_name, target in targets.items():
            kernel_source = source_type(fn=function, signature=signature, constexprs=compile_constants)
            kernel = triton.compile(
                kernel_source,
                target=target,
                options={"num_warps": num_warps},
            )
            ptx = kernel.asm.get("ptx")
            entry = getattr(kernel, "name", None)
            shared_bytes = getattr(getattr(kernel, "metadata", None), "shared", None)
            if not isinstance(ptx, str) or not isinstance(entry, str):
                raise RuntimeError(f"compiler returned incomplete PTX metadata for {key}/{target_name}")
            entry_match = re.search(r"(?m)(?:\.visible\s+)?\.entry\s+[\w$.-]+\s*\((.*?)\)", ptx, re.DOTALL)
            if entry_match is None:
                raise RuntimeError(f"compiler returned PTX without an entry parameter list for {key}/{target_name}")
            parameter_count = len(re.findall(r"(?m)^\s*\.param\s+", entry_match[1]))
            by_target[target_name] = {
                "ptx": ptx,
                "entry": entry,
                "num_warps": num_warps,
                "shared_bytes": int(shared_bytes or 0),
                "global_scratch_bytes": int(getattr(kernel.metadata, "global_scratch_size", 0) or 0),
                "profile_scratch_bytes": int(getattr(kernel.metadata, "profile_scratch_size", 0) or 0),
                "parameters": parameter_count,
            }
        compiled[key] = by_target

    return {
        "schema_version": 1,
        "live_arch": {
            "backend": live_target.backend,
            "arch": live_target.arch,
            "warp_size": live_target.warp_size,
        },
        "kernels": compiled,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--plan", required=True)
    parser.add_argument("--output", required=True)
    arguments = parser.parse_args()

    snapshot = os.environ.get("VERIFIER_SNAPSHOT")
    if not snapshot:
        raise RuntimeError("compiler snapshot is missing")
    sys.path[:] = [entry for entry in sys.path if not entry.startswith("/workspace")]
    sys.path.insert(0, str(Path(snapshot) / "python"))

    plan_path = Path(arguments.plan)
    plan_stat = plan_path.stat(follow_symlinks=False)
    if not plan_path.is_file() or plan_stat.st_nlink != 1:
        raise RuntimeError("compiler plan is not a single-link regular file")
    raw_plan = plan_path.read_bytes()
    if len(raw_plan) > MAX_PLAN_BYTES:
        raise RuntimeError("compiler plan exceeds its byte limit")
    plan = json.loads(raw_plan)
    bundle = _compile(plan)
    raw_bundle = json.dumps(bundle, allow_nan=False, separators=(",", ":")).encode("utf-8")
    if len(raw_bundle) > MAX_BUNDLE_BYTES:
        raise RuntimeError("compiler PTX bundle exceeds its byte limit")
    descriptor = os.open(
        arguments.output,
        os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW,
        0o600,
    )
    with os.fdopen(descriptor, "wb") as output:
        output.write(raw_bundle)
        output.flush()
        os.fsync(output.fileno())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
