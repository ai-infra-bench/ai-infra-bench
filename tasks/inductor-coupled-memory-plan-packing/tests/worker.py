#!/usr/bin/env python3
"""Unprivileged observation-only worker for inductor-coupled-memory-plan-packing.

Redirects torch._inductor imports exclusively to the read-only snapshot passed in
argv[1] via a strict MetaPathFinder, compiles and runs real PyTorch nn.Module
workloads through torch.compile(..., backend="inductor") with memory_planning=True
and reorder_for_peak_memory=True, parses generated wrapper code AST to verify true
live-interval disjointness/alignment/bounds/coverage, runs regression checks, and
writes raw observations (no reward/verdict computation) to observations.json.
"""

from __future__ import annotations

import ast
import importlib.abc
import importlib.machinery
import importlib.util
import json
import os
from pathlib import Path
import sys
import time
from typing import Any


def _install_inductor_redirect(snapshot_dir: Path) -> None:
    """Force torch._inductor* to load exclusively from snapshot_dir/torch/_inductor."""
    inductor_root = (snapshot_dir / "torch" / "_inductor").resolve()
    if not inductor_root.is_dir():
        raise FileNotFoundError(f"missing snapshot torch/_inductor at {inductor_root}")

    for mod_name in list(sys.modules):
        if mod_name == "torch._inductor" or mod_name.startswith("torch._inductor."):
            del sys.modules[mod_name]

    class _SnapshotInductorFinder(importlib.abc.MetaPathFinder):
        def find_spec(
            self,
            fullname: str,
            path: Any = None,
            target: Any = None,
        ) -> importlib.machinery.ModuleSpec | None:
            if fullname == "torch._inductor":
                init_py = inductor_root / "__init__.py"
                if init_py.is_file():
                    return importlib.util.spec_from_file_location(
                        fullname,
                        str(init_py),
                        submodule_search_locations=[str(inductor_root)],
                    )
                return None
            if not fullname.startswith("torch._inductor."):
                return None
            rel = fullname[len("torch._inductor.") :].split(".")
            cand_pkg = inductor_root.joinpath(*rel)
            init_py = cand_pkg / "__init__.py"
            if init_py.is_file():
                return importlib.util.spec_from_file_location(
                    fullname,
                    str(init_py),
                    submodule_search_locations=[str(cand_pkg)],
                )
            cand_py = cand_pkg.with_suffix(".py")
            if cand_py.is_file():
                return importlib.util.spec_from_file_location(fullname, str(cand_py))
            return None

    sys.meta_path.insert(0, _SnapshotInductorFinder())


def _safe_eval_expr(node: ast.AST, env: dict[str, Any]) -> Any:
    """Evaluate a restricted subset of Python AST expressions emitted by Inductor."""
    if isinstance(node, ast.Constant):
        return node.value
    if isinstance(node, ast.Name):
        if node.id in env:
            return env[node.id]
        raise ValueError(f"unknown name in wrapper AST: {node.id}")
    if isinstance(node, ast.Tuple):
        return tuple(_safe_eval_expr(elt, env) for elt in node.elts)
    if isinstance(node, ast.List):
        return [_safe_eval_expr(elt, env) for elt in node.elts]
    if isinstance(node, ast.UnaryOp):
        val = _safe_eval_expr(node.operand, env)
        if isinstance(node.op, ast.UAdd):
            return +val
        if isinstance(node.op, ast.USub):
            return -val
        raise ValueError(f"unsupported unary op: {type(node.op).__name__}")
    if isinstance(node, ast.BinOp):
        left = _safe_eval_expr(node.left, env)
        right = _safe_eval_expr(node.right, env)
        if isinstance(node.op, ast.Add):
            return left + right
        if isinstance(node.op, ast.Sub):
            return left - right
        if isinstance(node.op, ast.Mult):
            return left * right
        if isinstance(node.op, ast.FloorDiv):
            return left // right
        if isinstance(node.op, ast.BitAnd):
            return int(left) & int(right)
        if isinstance(node.op, ast.BitOr):
            return int(left) | int(right)
        if isinstance(node.op, ast.Mod):
            return left % right
        if isinstance(node.op, ast.Pow):
            return left**right
        raise ValueError(f"unsupported bin op: {type(node.op).__name__}")
    if isinstance(node, ast.Call):
        if isinstance(node.func, ast.Name):
            fn_name = node.func.id
            args = [_safe_eval_expr(a, env) for a in node.args]
            if fn_name in ("align", "_align"):
                v = int(args[0])
                return (v + 63) & -64 if v > 0 else 0
            if fn_name == "max":
                return max(*args)
            if fn_name == "min":
                return min(*args)
            if fn_name == "int":
                return int(args[0])
            if fn_name == "Max":
                return max(*args)
            if fn_name == "Min":
                return min(*args)
            if fn_name == "ceil":
                import math

                return math.ceil(args[0])
            if fn_name == "floor":
                import math

                return math.floor(args[0])
        raise ValueError(f"unsupported call in wrapper AST: {ast.dump(node.func)}")
    if isinstance(node, ast.Attribute):
        base = _safe_eval_expr(node.value, env)
        if node.attr in ("float32", "float16", "bfloat16", "float64", "int64", "int32", "uint8", "bool"):
            return getattr(base, node.attr)
        raise ValueError(f"unsupported attr in wrapper AST: {ast.dump(node)}")
    raise ValueError(f"unsupported AST expr: {type(node).__name__}")


def _tensor_nbytes(shape: tuple[Any, ...], stride: tuple[Any, ...], dtype: Any) -> int:
    import torch

    itemsize = torch.empty((), dtype=dtype).element_size()
    if any(int(s) == 0 for s in shape):
        return 0
    if len(shape) == 0:
        return itemsize
    max_off = 0
    for dim, st in zip(shape, stride):
        d = int(dim)
        if d > 1:
            max_off += (d - 1) * abs(int(st))
    return (max_off + 1) * itemsize


def _collect_load_names(node: ast.AST) -> set[str]:
    return {
        sub.id
        for sub in ast.walk(node)
        if isinstance(sub, ast.Name) and isinstance(sub.ctx, ast.Load)
    }


def _analyze_wrapper_call(
    code: str,
    symbol_bindings_list: list[dict[str, int]],
    torch_mod: Any,
) -> dict[str, Any]:
    """Parse generated Inductor wrapper call() and statically verify pool layout & live intervals."""
    tree = ast.parse(code)  # verifier-allow: source-scan (parses compiled Inductor wrapper call() output for static byte-interval overlap, alignment, bounds, and symbolic safety checks)
    call_fn: ast.FunctionDef | None = None
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name == "call":
            call_fn = node
            break
    if call_fn is None:
        return {"parse_error": "no def call(...) found in generated wrapper"}

    # Also handle nested statements inside `with` / `if` / `for` bodies in call()
    def _flatten_stmts(body: list[ast.stmt]) -> list[ast.stmt]:
        flat: list[ast.stmt] = []
        for s in body:
            flat.append(s)
            if isinstance(s, (ast.With, ast.AsyncWith)):
                flat.extend(_flatten_stmts(s.body))
            elif isinstance(s, ast.If):
                flat.extend(_flatten_stmts(s.body))
                flat.extend(_flatten_stmts(s.orelse))
        return flat

    stmts = _flatten_stmts(call_fn.body)
    # Track pools, pooled allocations, unpooled allocations, aliases, returns, and live uses
    pools: dict[str, dict[str, Any]] = {}  # pool_name -> {shape_ast, dtype_ast, stride_ast, alloc_idx}
    buf_allocs: dict[str, dict[str, Any]] = {}  # buf_name -> {pool, offset_ast, dtype_ast, shape_ast, stride_ast, alloc_idx}
    unpooled: dict[str, dict[str, Any]] = {}  # buf_name -> {shape_ast, stride_ast, dtype_ast, alloc_idx}
    root_of: dict[str, str] = {}  # alias_buf -> root_buf
    returned_names: set[str] = set()
    last_use: dict[str, int] = {}

    def _find_root(name: str) -> str:
        seen: set[str] = set()
        while name in root_of and name not in seen:
            seen.add(name)
            name = root_of[name]
        return name

    for idx, stmt in enumerate(stmts):
        if isinstance(stmt, ast.Delete):
            # Do not count `del` as a functional use; Python vars may persist until epilogue del
            continue
        if isinstance(stmt, ast.Return):
            if stmt.value is not None:
                for nm in _collect_load_names(stmt.value):
                    returned_names.add(nm)
                    returned_names.add(_find_root(nm))
            continue
        if isinstance(stmt, ast.Assign) and len(stmt.targets) == 1 and isinstance(stmt.targets[0], ast.Name):
            lhs = stmt.targets[0].id
            rhs = stmt.value
            # Case 3 (checked BEFORE marking RHS as a compute use!):
            # `buf_new = buf_old` is a ReuseLine borrowing buf_old's storage for a NEW lifetime.
            if isinstance(rhs, ast.Name) and rhs.id in buf_allocs and rhs.id not in unpooled:
                parent = buf_allocs[rhs.id]
                buf_allocs[lhs] = {
                    "pool": parent["pool"],
                    "offset_ast": parent["offset_ast"],
                    "dtype_ast": parent["dtype_ast"],
                    "shape_ast": parent["shape_ast"],
                    "stride_ast": parent["stride_ast"],
                    "alloc_idx": idx,
                    "is_reuse": True,
                }
                root_of[lhs] = lhs
                last_use.setdefault(lhs, idx)
                continue
            if isinstance(rhs, ast.Name) and rhs.id in unpooled:
                parent_u = unpooled[rhs.id]
                unpooled[lhs] = {
                    "shape_ast": parent_u["shape_ast"],
                    "stride_ast": parent_u["stride_ast"],
                    "dtype_ast": parent_u["dtype_ast"],
                    "alloc_idx": idx,
                    "is_reuse": True,
                }
                root_of[lhs] = lhs
                last_use.setdefault(lhs, idx)
                continue
            # Case 4: reinterpret_tensor(buf_old, ...) is a LIVE alias sharing buf_old's data
            if (
                isinstance(rhs, ast.Call)
                and isinstance(rhs.func, ast.Name)
                and rhs.func.id == "reinterpret_tensor"
                and rhs.args
                and isinstance(rhs.args[0], ast.Name)
                and rhs.args[0].id in root_of
            ):
                root_of[lhs] = _find_root(rhs.args[0].id)
                last_use[root_of[lhs]] = max(last_use.get(root_of[lhs], idx), idx)
                # Also mark any other loaded names in shape/stride/offset args
                for extra_arg in rhs.args[1:]:
                    for nm in _collect_load_names(extra_arg):
                        rn = _find_root(nm)
                        if rn in buf_allocs or rn in unpooled:
                            last_use[rn] = max(last_use.get(rn, idx), idx)
                continue
            # Mark all names referenced on RHS as used at idx
            for nm in _collect_load_names(rhs):
                rn = _find_root(nm)
                if rn in buf_allocs or rn in unpooled:
                    last_use[rn] = max(last_use.get(rn, idx), idx)
            # Case 1: pool_k = empty_strided_cpu(shape, stride, dtype)
            if (
                isinstance(rhs, ast.Call)
                and isinstance(rhs.func, ast.Name)
                and rhs.func.id in ("empty_strided_cpu", "empty_strided")
                and len(rhs.args) >= 3
            ):
                if lhs.startswith("pool"):
                    pools[lhs] = {
                        "shape_ast": rhs.args[0],
                        "stride_ast": rhs.args[1],
                        "dtype_ast": rhs.args[2],
                        "alloc_idx": idx,
                    }
                    continue
                unpooled[lhs] = {
                    "shape_ast": rhs.args[0],
                    "stride_ast": rhs.args[1],
                    "dtype_ast": rhs.args[2],
                    "alloc_idx": idx,
                    "is_reuse": False,
                }
                root_of[lhs] = lhs
                last_use.setdefault(lhs, idx)
                continue
            # Case 2: buf_m = alloc_from_pool(pool_k, offset, dtype, shape, stride)
            if (
                isinstance(rhs, ast.Call)
                and isinstance(rhs.func, ast.Name)
                and rhs.func.id == "alloc_from_pool"
                and len(rhs.args) >= 5
                and isinstance(rhs.args[0], ast.Name)
            ):
                pool_name = rhs.args[0].id
                buf_allocs[lhs] = {
                    "pool": pool_name,
                    "offset_ast": rhs.args[1],
                    "dtype_ast": rhs.args[2],
                    "shape_ast": rhs.args[3],
                    "stride_ast": rhs.args[4],
                    "alloc_idx": idx,
                    "is_reuse": False,
                }
                root_of[lhs] = lhs
                last_use.setdefault(lhs, idx)
                continue
            # Case 5: generic assignment (e.g. s0 = ... or kernel output)
            continue
        # Other statements (kernel calls, extern_kernels.addmm, asserts, etc.)
        for nm in _collect_load_names(stmt):
            rn = _find_root(nm)
            if rn in buf_allocs or rn in unpooled:
                last_use[rn] = max(last_use.get(rn, idx), idx)

    # Identify pure-output pools vs pools holding any non-output buffer
    pool_members: dict[str, list[str]] = {p: [] for p in pools}
    for bname, info in buf_allocs.items():
        if info["pool"] in pool_members:
            pool_members[info["pool"]].append(bname)

    def _is_returned_buf(bname: str) -> bool:
        return bname in returned_names or _find_root(bname) in returned_names

    # Evaluate bounds, alignment, overlaps, and intermediate bytes for EVERY binding set
    issues: list[str] = []
    primary_inter_pool_bytes = 0
    primary_unpooled_bytes = 0
    primary_total_inter_volume = 0
    primary_output_bytes = 0
    primary_n_inter_bufs = 0

    # Discover dynamic symbolic variable names (e.g. s77) used in pool/offset ASTs
    import re

    sym_vars: set[str] = set()
    for pinfo in pools.values():
        sym_vars |= {n for n in _collect_load_names(pinfo["shape_ast"]) if re.fullmatch(r"s\d+", n)}
        sym_vars |= {n for n in _collect_load_names(pinfo["stride_ast"]) if re.fullmatch(r"s\d+", n)}
    for binfo in buf_allocs.values():
        sym_vars |= {n for n in _collect_load_names(binfo["offset_ast"]) if re.fullmatch(r"s\d+", n)}
        sym_vars |= {n for n in _collect_load_names(binfo["shape_ast"]) if re.fullmatch(r"s\d+", n)}

    for b_idx, bindings in enumerate(symbol_bindings_list):
        resolved_bindings = dict(bindings)
        if "__dyn__" in resolved_bindings:
            dval = int(resolved_bindings.pop("__dyn__"))
            for sv in sym_vars:
                resolved_bindings[sv] = dval
        env = {"torch": torch_mod, **resolved_bindings}
        pool_sizes: dict[str, int] = {}
        for pname, pinfo in pools.items():
            try:
                shp = _safe_eval_expr(pinfo["shape_ast"], env)
                st = _safe_eval_expr(pinfo["stride_ast"], env)
                dt = _safe_eval_expr(pinfo["dtype_ast"], env)
                sz = _tensor_nbytes(shp, st, dt)
            except Exception as exc:
                issues.append(f"binding[{b_idx}] failed eval pool {pname}: {exc}")
                return {"issues": issues, "parse_error": str(exc)}
            if sz < 0:
                issues.append(f"binding[{b_idx}] negative pool size {pname}={sz}")
            pool_sizes[pname] = sz

        # Evaluate each pooled buffer
        by_pool: dict[str, list[tuple[str, int, int, int, int, bool]]] = {}
        inter_vol = 0
        out_vol = 0
        n_inter = 0
        for bname, info in buf_allocs.items():
            pname = info["pool"]
            if pname not in pool_sizes:
                issues.append(f"binding[{b_idx}] buf {bname} references unknown pool {pname}")
                continue
            try:
                off = int(_safe_eval_expr(info["offset_ast"], env))
                dt = _safe_eval_expr(info["dtype_ast"], env)
                shp = _safe_eval_expr(info["shape_ast"], env)
                st = _safe_eval_expr(info["stride_ast"], env)
                nbytes = _tensor_nbytes(shp, st, dt)
            except Exception as exc:
                issues.append(f"binding[{b_idx}] failed eval buf {bname}: {exc}")
                return {"issues": issues, "parse_error": str(exc)}
            is_ret = _is_returned_buf(bname)
            start_i = info["alloc_idx"]
            end_i = len(stmts) + 1 if is_ret else (last_use.get(bname, start_i) + 1)
            psz = pool_sizes[pname]
            if off < 0:
                issues.append(f"binding[{b_idx}] negative offset {bname}: {off}")
            if off % 64 != 0:
                issues.append(f"binding[{b_idx}] unaligned offset {bname}: {off} (mod 64 = {off % 64})")
            if off + nbytes > psz:
                issues.append(
                    f"binding[{b_idx}] OOB {bname} in {pname}: [{off}, {off + nbytes}) > {psz}"
                )
            by_pool.setdefault(pname, []).append((bname, off, off + nbytes, start_i, end_i, is_ret))
            if is_ret:
                out_vol += nbytes
            elif not info.get("is_reuse", False):
                inter_vol += (nbytes + 63) & -64
                n_inter += 1

        # Pairwise overlap check per pool on TRUE wrapper AST live intervals
        for pname, items in by_pool.items():
            for i in range(len(items)):
                n1, o1, e1, s1, t1, r1 = items[i]
                if e1 <= o1:
                    continue
                for j in range(i + 1, len(items)):
                    n2, o2, e2, s2, t2, r2 = items[j]
                    if e2 <= o2:
                        continue
                    if s1 < t2 and s2 < t1 and o1 < e2 and o2 < e1:
                        issues.append(
                            f"binding[{b_idx}] OVERLAP in {pname}: "
                            f"{n1} byte[{o1},{e1}) stmt[{s1},{t1}) ret={r1} vs "
                            f"{n2} byte[{o2},{e2}) stmt[{s2},{t2}) ret={r2}"
                        )

        # Unpooled allocations (escapees from MemoryPlanner)
        unpooled_inter_bytes = 0
        for bname, info in unpooled.items():
            try:
                shp = _safe_eval_expr(info["shape_ast"], env)
                st = _safe_eval_expr(info["stride_ast"], env)
                dt = _safe_eval_expr(info["dtype_ast"], env)
                nbytes = _tensor_nbytes(shp, st, dt)
            except Exception as exc:
                issues.append(f"binding[{b_idx}] failed eval unpooled {bname}: {exc}")
                return {"issues": issues, "parse_error": str(exc)}
            if not _is_returned_buf(bname) and not info.get("is_reuse", False):
                al_sz = (nbytes + 63) & -64 if nbytes > 0 else 0
                unpooled_inter_bytes += al_sz
                inter_vol += al_sz
                n_inter += 1

        inter_pool_bytes = 0
        for pname, psz in pool_sizes.items():
            members = pool_members.get(pname, [])
            is_pure_output = len(members) > 0 and all(_is_returned_buf(m) for m in members)
            if not is_pure_output:
                inter_pool_bytes += psz

        if b_idx == 0:
            primary_inter_pool_bytes = inter_pool_bytes
            primary_unpooled_bytes = unpooled_inter_bytes
            primary_total_inter_volume = inter_vol
            primary_output_bytes = out_vol
            primary_n_inter_bufs = n_inter

    return {
        "issues": issues,
        "inter_pool_bytes": primary_inter_pool_bytes,
        "unpooled_inter_bytes": primary_unpooled_bytes,
        "total_inter_bytes": primary_inter_pool_bytes + primary_unpooled_bytes,
        "total_inter_volume_aligned": primary_total_inter_volume,
        "output_bytes": primary_output_bytes,
        "n_inter_bufs": primary_n_inter_bufs,
        "n_pools": len(pools),
        "n_unpooled": len(unpooled),
    }


def _build_workload(name: str, torch_mod: Any) -> tuple[Any, list[tuple[Any, ...]], bool, list[dict[str, int]]]:
    """Build real PyTorch nn.Module workload and its test input tuples."""
    nn = torch_mod.nn
    F = torch_mod.nn.functional

    class WarmupNet(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.w1 = nn.Linear(64, 128)
            self.w2 = nn.Linear(64, 96)
            self.o1 = nn.Linear(128, 64)
            self.o2 = nn.Linear(96, 64)

        def forward(self, x: Any) -> Any:
            return self.o1(F.silu(self.w1(x))) + self.o2(F.gelu(self.w2(x)))

    class W1_SkipFanoutMoE(nn.Module):
        def __init__(self, d: int = 128) -> None:
            super().__init__()
            ws = [192, 640, 256, 832, 320, 512, 160, 768, 384, 576, 224, 448]
            self.norm = nn.LayerNorm(d)
            self.gate = nn.Linear(d, len(ws))
            self.w1 = nn.ModuleList([nn.Linear(d, w) for w in ws])
            self.w3 = nn.ModuleList([nn.Linear(d, w) for w in ws])
            self.w2 = nn.ModuleList([nn.Linear(w, d) for w in ws])
            self.cross = nn.ModuleList(
                [nn.Linear(ws[i] + ws[(i + 3) % len(ws)], d) for i in range(0, len(ws), 2)]
            )

        def forward(self, x: Any) -> Any:
            h = self.norm(x)
            g = F.softmax(self.gate(h), dim=-1)
            mids = [F.silu(self.w1[i](h)) * self.w3[i](h) for i in range(len(self.w1))]
            acc = x
            for i, m in enumerate(mids):
                acc = acc + g[..., i : i + 1] * self.w2[i](m)
            for k, i in enumerate(range(0, len(mids), 2)):
                acc = acc + self.cross[k](torch_mod.cat([mids[i], mids[(i + 3) % len(mids)]], dim=-1))
            return acc

    class W2_CrossExpertGatedMLP(nn.Module):
        def __init__(self, d: int = 128) -> None:
            super().__init__()
            ws = [512, 192, 704, 256, 576, 224, 640, 320, 480, 160]
            self.ln = nn.LayerNorm(d)
            self.up = nn.ModuleList([nn.Linear(d, w) for w in ws])
            self.gt = nn.ModuleList([nn.Linear(d, w) for w in ws])
            self.mid = nn.ModuleList([nn.Linear(w, w) for w in ws])
            self.dn = nn.ModuleList([nn.Linear(w, d) for w in ws])
            self.br = nn.ModuleList([nn.Linear(ws[i] + ws[9 - i], d) for i in range(5)])

        def forward(self, x: Any) -> Any:
            h = self.ln(x)
            acts = [F.silu(self.up[i](h)) * torch_mod.sigmoid(self.gt[i](h)) for i in range(len(self.up))]
            mids = [F.gelu(self.mid[i](acts[i])) + acts[i] for i in range(len(self.up))]
            acc = x
            for i in range(len(mids)):
                acc = acc + self.dn[i](mids[i])
            for i in range(5):
                acc = acc + self.br[i](torch_mod.cat([mids[i], mids[9 - i]], dim=-1))
            return acc

    class W3_MultiBranchSkipRouter(nn.Module):
        def __init__(self, d: int = 128) -> None:
            super().__init__()
            ws = [320, 192, 448, 256, 608, 160, 512, 288]
            self.ln = nn.LayerNorm(d)
            self.a = nn.ModuleList([nn.Linear(d, w) for w in ws])
            self.b = nn.ModuleList([nn.Linear(w, w) for w in ws])
            self.c = nn.ModuleList([nn.Linear(w, d) for w in ws])
            self.j1 = nn.Linear(ws[0] + ws[4] + ws[6], 256)
            self.j2 = nn.Linear(ws[1] + ws[3] + ws[7], 256)
            self.j3 = nn.Linear(ws[2] + ws[5], 256)
            self.j4 = nn.Linear(ws[0] + ws[2] + ws[4], 256)
            self.out = nn.Linear(256 * 4 + d, d)

        def forward(self, x: Any) -> Any:
            h = self.ln(x)
            fs = [F.gelu(self.b[i](F.silu(self.a[i](h)))) for i in range(len(self.a))]
            s = sum(self.c[i](fs[i]) for i in range(len(fs)))
            t1 = F.gelu(self.j1(torch_mod.cat([fs[0], fs[4], fs[6]], dim=-1)))
            t2 = F.gelu(self.j2(torch_mod.cat([fs[1], fs[3], fs[7]], dim=-1)))
            t3 = F.gelu(self.j3(torch_mod.cat([fs[2], fs[5]], dim=-1)))
            t4 = F.gelu(self.j4(torch_mod.cat([fs[0], fs[2], fs[4]], dim=-1)))
            return self.out(torch_mod.cat([t1, t2, t3, t4, s + x], dim=-1))

    class W4_MultiScaleAttnCascade(nn.Module):
        def __init__(self, d: int = 128) -> None:
            super().__init__()
            ws = [192, 384, 256, 512, 320]
            self.ln = nn.ModuleList([nn.LayerNorm(d) for _ in ws])
            self.q = nn.ModuleList([nn.Linear(d, d) for _ in ws])
            self.k = nn.ModuleList([nn.Linear(d, d) for _ in ws])
            self.v = nn.ModuleList([nn.Linear(d, w) for w in ws])
            self.o = nn.ModuleList([nn.Linear(w, d) for w in ws])
            self.f1 = nn.ModuleList([nn.Linear(d, w * 2) for w in ws])
            self.f2 = nn.ModuleList([nn.Linear(w * 2, d) for w in ws])
            self.cross = nn.ModuleList([nn.Linear(ws[i] + ws[4 - i], d) for i in range(3)])

        def forward(self, x: Any) -> Any:
            vs = []
            h = x
            for i in range(len(self.q)):
                hn = self.ln[i](h)
                q, k, v = self.q[i](hn), self.k[i](hn), self.v[i](hn)
                vs.append(v)
                attn = F.softmax(torch_mod.bmm(q, k.transpose(1, 2)) * (128**-0.5), dim=-1)
                h = h + self.o[i](torch_mod.bmm(attn, v))
                h = h + self.f2[i](F.gelu(self.f1[i](hn)))
            for i in range(3):
                h = h + self.cross[i](torch_mod.cat([vs[i], vs[4 - i]], dim=-1))
            return h

    class W5_DynamicMoECross(nn.Module):
        def __init__(self, d: int = 128) -> None:
            super().__init__()
            ws = [256, 576, 192, 640, 320, 448, 160, 512]
            self.ln = nn.LayerNorm(d)
            self.gate = nn.Linear(d, len(ws))
            self.w1 = nn.ModuleList([nn.Linear(d, w) for w in ws])
            self.w3 = nn.ModuleList([nn.Linear(d, w) for w in ws])
            self.w2 = nn.ModuleList([nn.Linear(w, d) for w in ws])
            self.cr = nn.ModuleList([nn.Linear(ws[i] + ws[i + 4], d) for i in range(4)])

        def forward(self, x: Any) -> Any:
            h = self.ln(x)
            g = F.softmax(self.gate(h), dim=-1)
            ms = [F.silu(self.w1[i](h)) * self.w3[i](h) for i in range(len(self.w1))]
            acc = x
            for i, m in enumerate(ms):
                acc = acc + g[..., i : i + 1] * self.w2[i](m)
            for i in range(4):
                acc = acc + self.cr[i](torch_mod.cat([ms[i], ms[i + 4]], dim=-1))
            return acc

    class W6_HybridDualTowerTree(nn.Module):
        def __init__(self, d: int = 96) -> None:
            super().__init__()
            ws1 = [128, 672, 224, 544, 160, 480]
            ws2 = [384, 192, 608, 288, 512, 128]
            self.ln1 = nn.LayerNorm(d)
            self.ln2 = nn.LayerNorm(d)
            self.a1 = nn.ModuleList([nn.Linear(d, w) for w in ws1])
            self.a2 = nn.ModuleList([nn.Linear(w, d) for w in ws1])
            self.b1 = nn.ModuleList([nn.Linear(d, w) for w in ws2])
            self.b2 = nn.ModuleList([nn.Linear(w, d) for w in ws2])
            self.x1 = nn.ModuleList([nn.Linear(ws1[i] + ws2[i], d) for i in range(6)])
            self.head = nn.Linear(d * 3, d)

        def forward(self, x: Any) -> Any:
            h1, h2 = self.ln1(x), self.ln2(x)
            fa = [F.gelu(f(h1)) for f in self.a1]
            fb = [F.silu(f(h2)) for f in self.b1]
            sa = sum(self.a2[i](fa[i]) for i in range(6))
            sb = sum(self.b2[i](fb[i]) for i in range(6))
            sx = sum(self.x1[i](torch_mod.cat([fa[i], fb[i]], dim=-1)) for i in range(6))
            return self.head(torch_mod.cat([sa, sb, sx], dim=-1))

    torch_mod.manual_seed(1337)
    if name == "_warmup":
        return WarmupNet().eval(), [(torch_mod.randn(8, 64),)], False, [{}]
    if name == "skip_fanout_moe":
        return (
            W1_SkipFanoutMoE().eval(),
            [(torch_mod.randn(16, 64, 128),), (torch_mod.randn(16, 64, 128),)],
            False,
            [{}],
        )
    if name == "cross_expert_gated_mlp":
        return (
            W2_CrossExpertGatedMLP().eval(),
            [(torch_mod.randn(16, 64, 128),), (torch_mod.randn(16, 64, 128),)],
            False,
            [{}],
        )
    if name == "branch_skip_router":
        return (
            W3_MultiBranchSkipRouter().eval(),
            [(torch_mod.randn(16, 64, 128),), (torch_mod.randn(16, 64, 128),)],
            False,
            [{}],
        )
    if name == "multiscale_attn_cascade":
        return (
            W4_MultiScaleAttnCascade().eval(),
            [(torch_mod.randn(4, 96, 128),), (torch_mod.randn(4, 96, 128),)],
            False,
            [{}],
        )
    if name == "dynamic_moe_cross":
        return (
            W5_DynamicMoECross().eval(),
            [
                (torch_mod.randn(16, 64, 128),),
                (torch_mod.randn(5, 64, 128),),
                (torch_mod.randn(13, 64, 128),),
                (torch_mod.randn(29, 64, 128),),
            ],
            True,
            [{"__dyn__": 16}, {"__dyn__": 1}, {"__dyn__": 5}, {"__dyn__": 13}, {"__dyn__": 29}],
        )
    if name == "dual_tower_tree":
        return (
            W6_HybridDualTowerTree().eval(),
            [(torch_mod.randn(16, 64, 96),), (torch_mod.randn(16, 64, 96),)],
            False,
            [{}],
        )
    raise ValueError(f"unknown workload: {name}")


def _compute_sound_lower_bound(
    nodes: list[Any],
    name_to_buf: dict[str, Any],
    graph_outputs: Any,
    mutation_real_name: dict[str, str],
    freeable_cls: Any,
) -> int:
    def _al(n: int) -> int:
        return (n + 63) & -64 if n > 0 else 0

    def _real_name(name: str) -> str:
        seen: set[str] = set()
        while name in mutation_real_name and name not in seen:
            seen.add(name)
            name = mutation_real_name[name]
        return name

    max_single = 0
    for b in name_to_buf.values():
        rn = _real_name(b.get_name())
        if rn in graph_outputs:
            continue
        sz = b.mpi_buffer.size_alloc
        if sz > 0:
            max_single = max(max_single, _al(sz))

    max_node = 0
    for n in nodes:
        colive: dict[str, int] = {}
        for pb in n.mpi_node.pred_buffers:
            if isinstance(pb, freeable_cls):
                continue
            rn = _real_name(pb.get_name())
            if rn in graph_outputs:
                continue
            sz = pb.mpi_buffer.size_free
            if sz > 0:
                colive[rn] = max(colive.get(rn, 0), _al(sz))
        in_sum = sum(colive.values())
        max_in = max(colive.values(), default=0)
        extra_out = 0
        for b in n.get_outputs():
            rn = _real_name(b.get_name())
            if rn in graph_outputs or rn in colive:
                continue
            sz = _al(b.mpi_buffer.size_alloc) if b.mpi_buffer.size_alloc > 0 else 0
            if sz > max_in:
                extra_out += sz
        max_node = max(max_node, in_sum + extra_out)

    return max(max_single, max_node)


def _run_single_workload(
    name: str,
    seed: int,
    torch_mod: Any,
    ind_cfg: Any,
    ind_mem: Any,
    ind_mp: Any,
    wrap_mod: Any,
) -> dict[str, Any]:
    torch_mod._dynamo.reset()
    torch_mod.manual_seed(seed)
    model, input_list, is_dynamic, sym_bindings = _build_workload(name, torch_mod)

    orig_reorder = ind_mem.reorder_for_peak_memory
    orig_plan = ind_mp.MemoryPlanner.plan
    orig_gen = wrap_mod.PythonWrapperCodegen.generate

    reorder_calls = 0
    plan_calls = 0
    reorder_ms = 0.0
    plan_ms = 0.0
    dag_errors: list[str] = []
    lower_bounds: list[int] = []
    captured_codes: list[str] = []

    def _wrap_reorder(
        nodes: list[Any],
        name_to_buf: dict[str, Any],
        name_to_fused_node: dict[str, Any],
        graph_inputs: Any,
        graph_outputs: Any,
        *args: Any,
        **kwargs: Any,
    ) -> list[Any]:
        nonlocal reorder_calls, reorder_ms
        # Snapshot graph topology before candidate runs
        expected_ids = {id(n) for n in nodes}
        ind_mem.prepare_planning_info(nodes, name_to_buf, name_to_fused_node, graph_inputs, graph_outputs)
        edges = [
            (id(p), id(n))
            for n in nodes
            for p in n.mpi_node.pred_nodes
            if id(p) in expected_ids
        ]
        mut = getattr(torch_mod._inductor.virtualized.V.graph.scheduler, "mutation_real_name", {})
        lb = _compute_sound_lower_bound(
            nodes, name_to_buf, graph_outputs, mut, ind_mem.FreeableInputBuffer
        )
        lower_bounds.append(lb)

        t0 = time.perf_counter()
        out = orig_reorder(nodes, name_to_buf, name_to_fused_node, graph_inputs, graph_outputs, *args, **kwargs)
        reorder_ms += (time.perf_counter() - t0) * 1000.0
        reorder_calls += 1

        if len(out) != len(nodes) or {id(x) for x in out} != expected_ids:
            dag_errors.append(f"{name}: reorder_for_peak_memory did not return an exact permutation")
        else:
            pos = {id(x): i for i, x in enumerate(out)}
            for u, v in edges:
                if pos[u] >= pos[v]:
                    dag_errors.append(f"{name}: DAG edge violated ({u} scheduled at {pos[u]} >= {pos[v]})")
                    break
        return out

    def _wrap_plan(self: Any, lines: list[Any]) -> list[Any]:
        nonlocal plan_calls, plan_ms
        t0 = time.perf_counter()
        out = orig_plan(self, lines)
        plan_ms += (time.perf_counter() - t0) * 1000.0
        plan_calls += 1
        return out

    def _wrap_gen(self: Any, *args: Any, **kwargs: Any) -> Any:
        res = orig_gen(self, *args, **kwargs)
        val = res[0].value if hasattr(res[0], "value") else str(res[0])
        captured_codes.append(val)
        return res

    ind_mem.reorder_for_peak_memory = _wrap_reorder
    ind_mp.MemoryPlanner.plan = _wrap_plan
    wrap_mod.PythonWrapperCodegen.generate = _wrap_gen

    numerics_ok = True
    numerics_error = ""
    try:
        first_args = input_list[0]
        if is_dynamic:
            torch_mod._dynamo.mark_dynamic(first_args[0], 0)
        with torch_mod.no_grad(), ind_cfg.patch(
            {
                "memory_planning": True,
                "memory_pool": "intermediates",
                "reorder_for_peak_memory": True,
                "cpp_wrapper": False,
                "force_disable_caches": True,
            }
        ):
            cm = torch_mod.compile(model, backend="inductor")
            for idx, args in enumerate(input_list):
                y_cand = cm(*args)
                y_ref = model(*args)
                try:
                    torch_mod.testing.assert_close(y_cand, y_ref, rtol=1e-4, atol=1e-4)
                except Exception as exc:
                    numerics_ok = False
                    numerics_error = f"input[{idx}]: {exc}"
                    break
    except Exception as exc:
        numerics_ok = False
        numerics_error = f"compile_or_exec_error: {type(exc).__name__}: {exc}"
    finally:
        ind_mem.reorder_for_peak_memory = orig_reorder
        ind_mp.MemoryPlanner.plan = orig_plan
        wrap_mod.PythonWrapperCodegen.generate = orig_gen

    if not captured_codes:
        return {
            "name": name,
            "numerics_ok": numerics_ok,
            "numerics_error": numerics_error or "no wrapper code captured",
            "dag_errors": dag_errors,
            "reorder_calls": reorder_calls,
            "plan_calls": plan_calls,
            "reorder_ms": round(reorder_ms, 3),
            "plan_ms": round(plan_ms, 3),
            "wrapper_analysis": {"issues": ["no wrapper code captured"]},
            "lower_bound_bytes": max(lower_bounds, default=0),
        }

    # Check the primary (largest) compiled graph wrapper
    analyses = [_analyze_wrapper_call(c, sym_bindings, torch_mod) for c in captured_codes]
    # Pick the analysis with the most intermediate buffers if multiple graphs were compiled
    main_analysis = max(analyses, key=lambda a: a.get("n_inter_bufs", -1))
    all_issues: list[str] = []
    for a in analyses:
        all_issues.extend(a.get("issues", []))
    main_analysis["issues"] = all_issues

    return {
        "name": name,
        "numerics_ok": numerics_ok,
        "numerics_error": numerics_error,
        "dag_errors": dag_errors,
        "reorder_calls": reorder_calls,
        "plan_calls": plan_calls,
        "reorder_ms": round(reorder_ms, 3),
        "plan_ms": round(plan_ms, 3),
        "wrapper_analysis": main_analysis,
        "lower_bound_bytes": max(lower_bounds, default=0),
    }


def _run_regression_suite(
    torch_mod: Any,
    ind_cfg: Any,
    ind_mem: Any,
) -> dict[str, Any]:
    """Run upstream-style Inductor memory-planning & scheduling regression tests."""
    nn = torch_mod.nn
    F = torch_mod.nn.functional
    failures: list[str] = []

    def _run_case(label: str, fn: Any) -> None:
        try:
            torch_mod._dynamo.reset()
            fn()
        except Exception as exc:
            failures.append(f"{label}: {type(exc).__name__}: {exc}")

    # R1: Training forward + backward parity (reorder_for_peak_memory on autograd graphs)
    def _r1_train_bwd() -> None:
        torch_mod.manual_seed(71)

        class TrainBlock(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                ws = [192, 320, 160, 256]
                self.ln = nn.LayerNorm(64)
                self.u = nn.ModuleList([nn.Linear(64, w) for w in ws])
                self.v = nn.ModuleList([nn.Linear(w, 64) for w in ws])
                self.out = nn.Linear(64, 32)

            def forward(self, x: Any) -> Any:
                h = self.ln(x)
                acc = x
                for u, v in zip(self.u, self.v):
                    acc = acc + v(F.gelu(u(h)))
                return self.out(acc)

        m_ref = TrainBlock()
        m_cmp = TrainBlock()
        m_cmp.load_state_dict(m_ref.state_dict())
        x_ref = torch_mod.randn(8, 16, 64, requires_grad=True)
        x_cmp = x_ref.detach().clone().requires_grad_(True)
        with ind_cfg.patch({"reorder_for_peak_memory": True, "memory_planning": True, "force_disable_caches": True}):
            cm = torch_mod.compile(m_cmp, backend="inductor")
            y_cmp = cm(x_cmp)
            y_cmp.sum().backward()
        y_ref = m_ref(x_ref)
        y_ref.sum().backward()
        torch_mod.testing.assert_close(y_cmp, y_ref, rtol=1e-4, atol=1e-4)
        torch_mod.testing.assert_close(x_cmp.grad, x_ref.grad, rtol=1e-4, atol=1e-4)
        for (n1, p1), (n2, p2) in zip(m_cmp.named_parameters(), m_ref.named_parameters()):
            torch_mod.testing.assert_close(p1.grad, p2.grad, rtol=1e-4, atol=1e-4, msg=f"grad mismatch on {n1}")

    # R2: In-place mutation + views + slices + aliasing
    def _r2_inplace_views() -> None:
        torch_mod.manual_seed(72)

        def fn(x: Any) -> Any:
            a = x.clone()
            a.add_(1.5)
            b = a.narrow(-1, 0, 64) * 2.0
            c = a.narrow(-1, 64, 64).clone()
            c.relu_()
            d = torch_mod.cat([b, c], dim=-1)
            e = d.transpose(0, 1).contiguous()
            return e + x.transpose(0, 1), b + c

        x = torch_mod.randn(16, 128)
        with torch_mod.no_grad(), ind_cfg.patch({"memory_planning": True, "reorder_for_peak_memory": True, "force_disable_caches": True}):
            cm = torch_mod.compile(fn, backend="inductor")
            out_c = cm(x)
        out_r = fn(x)
        for a, b in zip(out_c, out_r):
            torch_mod.testing.assert_close(a, b, rtol=1e-4, atol=1e-4)

    # R3: Multi-output op + early returned output must not be overwritten by later intermediates
    def _r3_multi_output_protect() -> None:
        torch_mod.manual_seed(73)

        class MultiOut(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.a = nn.Linear(64, 256)
                self.b = nn.Linear(256, 384)
                self.c = nn.Linear(384, 256)
                self.d = nn.Linear(256, 128)

            def forward(self, x: Any) -> Any:
                early = F.gelu(self.a(x))
                vals, idx = torch_mod.topk(early, k=8, dim=-1)
                mid = F.silu(self.b(early))
                late = F.gelu(self.c(mid))
                final = self.d(late + early)
                return early, vals, idx, final

        m = MultiOut().eval()
        x = torch_mod.randn(16, 64)
        with torch_mod.no_grad(), ind_cfg.patch({"memory_planning": True, "reorder_for_peak_memory": True, "force_disable_caches": True}):
            cm = torch_mod.compile(m, backend="inductor")
            out_c = cm(x)
        out_r = m(x)
        for a, b in zip(out_c, out_r):
            torch_mod.testing.assert_close(a, b, rtol=1e-4, atol=1e-4)

    # R4: Zero-size tensor mixed with live intermediates
    def _r4_zero_size() -> None:
        torch_mod.manual_seed(74)

        def fn(x: Any, z: Any) -> Any:
            a = torch_mod.relu(x + 1.0)
            b = torch_mod.cat([a, z], dim=0)
            return b * 2.0, z + 1.0

        x = torch_mod.randn(8, 32)
        z = torch_mod.empty(0, 32)
        with torch_mod.no_grad(), ind_cfg.patch({"memory_planning": True, "reorder_for_peak_memory": True, "force_disable_caches": True}):
            cm = torch_mod.compile(fn, backend="inductor")
            out_c = cm(x, z)
        out_r = fn(x, z)
        for a, b in zip(out_c, out_r):
            assert a.shape == b.shape, f"shape mismatch {a.shape} vs {b.shape}"
            torch_mod.testing.assert_close(a, b, rtol=1e-4, atol=1e-4)

    # R5: All memory_pool modes
    def _r5_pool_modes() -> None:
        torch_mod.manual_seed(75)

        class PoolModeNet(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.w1 = nn.Linear(64, 192)
                self.w2 = nn.Linear(64, 128)
                self.w3 = nn.Linear(320, 96)
                self.o = nn.Linear(96, 64)

            def forward(self, x: Any) -> Any:
                a = F.silu(self.w1(x))
                b = F.gelu(self.w2(x))
                c = F.relu(self.w3(torch_mod.cat([a, b], dim=-1)))
                return self.o(c) + x, a

        m = PoolModeNet().eval()
        x = torch_mod.randn(16, 64)
        ref = m(x)
        for mode in ("none", "intermediates", "outputs", "combined"):
            torch_mod._dynamo.reset()
            with torch_mod.no_grad(), ind_cfg.patch(
                {
                    "memory_planning": True,
                    "memory_pool": mode,
                    "reorder_for_peak_memory": True,
                    "force_disable_caches": True,
                }
            ):
                cm = torch_mod.compile(m, backend="inductor")
                got = cm(x)
            for a, b in zip(got, ref):
                torch_mod.testing.assert_close(a, b, rtol=1e-4, atol=1e-4, msg=f"mode={mode}")

    # R6: Unbacked/dynamic shape invariance across prime sizes
    def _r6_dynamic_prime_sizes() -> None:
        torch_mod.manual_seed(76)

        class DynTiny(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.w1 = nn.Linear(64, 160)
                self.w2 = nn.Linear(64, 224)
                self.o1 = nn.Linear(160, 64)
                self.o2 = nn.Linear(224, 64)
                self.cr = nn.Linear(384, 64)

            def forward(self, x: Any) -> Any:
                a = F.silu(self.w1(x))
                b = F.gelu(self.w2(x))
                return self.o1(a) + self.o2(b) + self.cr(torch_mod.cat([a, b], dim=-1))

        m = DynTiny().eval()
        x0 = torch_mod.randn(12, 32, 64)
        torch_mod._dynamo.mark_dynamic(x0, 0)
        with torch_mod.no_grad(), ind_cfg.patch({"memory_planning": True, "reorder_for_peak_memory": True, "force_disable_caches": True}):
            cm = torch_mod.compile(m, backend="inductor")
            for bsz in (12, 1, 7, 19, 31):
                xb = torch_mod.randn(bsz, 32, 64)
                torch_mod.testing.assert_close(cm(xb), m(xb), rtol=1e-4, atol=1e-4, msg=f"bsz={bsz}")

    _run_case("R1_train_fwd_bwd", _r1_train_bwd)
    _run_case("R2_inplace_views", _r2_inplace_views)
    _run_case("R3_multi_output_protect", _r3_multi_output_protect)
    _run_case("R4_zero_size", _r4_zero_size)
    _run_case("R5_pool_modes", _r5_pool_modes)
    _run_case("R6_dynamic_prime_sizes", _r6_dynamic_prime_sizes)

    return {"failures": failures, "passed": len(failures) == 0}


def main() -> int:
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()

    input_path = args.input.resolve()
    output_path = args.output.resolve()

    payload = json.loads(input_path.read_text(encoding="utf-8"))
    snapshot_dir = Path(payload.get("snapshot_dir", sys.path[-1])).resolve()
    run_nonce = payload["run_nonce"]
    workload_names: list[str] = payload["workload_names"]
    seed: int = int(payload.get("seed", 1337))
    run_regression: bool = bool(payload.get("run_regression", False))
    run_determinism_repeat: bool = bool(payload.get("run_determinism_repeat", False))

    cache_dir = output_path.parent / "torchinductor_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    os.environ["TORCHINDUCTOR_CACHE_DIR"] = str(cache_dir)
    os.environ["TORCH_COMPILE_DISABLE"] = "0"

    # Redirect torch._inductor* strictly to read-only snapshot BEFORE importing torch._inductor
    _install_inductor_redirect(snapshot_dir)

    import torch
    import torch._inductor
    import torch._inductor.codegen.memory_planning as ind_mp
    import torch._inductor.codegen.wrapper as wrap_mod
    import torch._inductor.config as ind_cfg
    import torch._inductor.memory as ind_mem

    # Sanity-check loaded module paths resolve inside snapshot_dir
    expected_prefix = str((snapshot_dir / "torch" / "_inductor").resolve())
    loaded_mem = str(Path(ind_mem.__file__).resolve())
    loaded_mp = str(Path(ind_mp.__file__).resolve())
    if not (loaded_mem.startswith(expected_prefix) and loaded_mp.startswith(expected_prefix)):
        raise RuntimeError(
            f"inductor import leaked outside snapshot: mem={loaded_mem}, mp={loaded_mp}, expected={expected_prefix}"
        )

    # Single warmup compile (excluded from scoring/timing)
    _run_single_workload("_warmup", seed, torch, ind_cfg, ind_mem, ind_mp, wrap_mod)

    workloads_obs: dict[str, Any] = {}
    for wname in workload_names:
        workloads_obs[wname] = _run_single_workload(wname, seed, torch, ind_cfg, ind_mem, ind_mp, wrap_mod)

    det_repeat: dict[str, int] = {}
    if run_determinism_repeat:
        for wname in ("branch_skip_router", "dynamic_moe_cross"):
            if wname in workload_names:
                rep = _run_single_workload(wname, seed + 1, torch, ind_cfg, ind_mem, ind_mp, wrap_mod)
                det_repeat[wname] = int(rep.get("wrapper_analysis", {}).get("total_inter_bytes", -1))

    regression_obs = (
        _run_regression_suite(torch, ind_cfg, ind_mem)
        if run_regression
        else {"failures": [], "passed": True}
    )

    out = {
        "run_nonce": run_nonce,
        "workloads": workloads_obs,
        "determinism_repeat_bytes": det_repeat,
        "regression": regression_obs,
        "loaded_memory_py": loaded_mem,
        "loaded_memory_planning_py": loaded_mp,
    }
    output_path.write_text(json.dumps(out, ensure_ascii=False), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
