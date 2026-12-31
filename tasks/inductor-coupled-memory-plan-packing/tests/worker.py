#!/usr/bin/env python3
"""Unprivileged multi-phase worker for inductor-coupled-memory-plan-packing.

Supports three strictly separated phases via payload["phase"]:
- "baseline": runs against pristine baseline snapshot to emit baseline raw wrapper
  codes, graph DAG edges/node names, provable lower bound B_ceil, and timing.
- "compile": runs against overlaid candidate snapshot (memory.py + memory_planning.py
  only) and emits ONLY raw wrapper codes, raw node-name schedules, call counts, and
  pre-import-timed durations. Never computes lower bounds, AST metrics, DAG verdicts,
  or numerical parity (assert_close).
- "exec": runs against pristine baseline snapshot ONLY (zero candidate torch/_inductor
  code on sys.path) and executes the trusted parent's AST-verified wrapper code files
  against freshly randomized inputs unseen by the compile worker, verifying exact
  Tensor type, shape, dtype, and assert_close parity (plus dynamic shapes and
  regression fwd+bwd parity).
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import sys
import time
from typing import Any, Callable


def _make_raw_json_writer(
    json_dumps: Callable[..., str],
    os_open: Callable[..., int],
    os_write: Callable[..., int],
    os_close: Callable[[int], None],
    os_fsync: Callable[[int], None],
) -> Callable[[Path, dict[str, Any]], None]:
    def _write_json_raw(output_path: Path, obj: dict[str, Any]) -> None:
        data = json_dumps(obj, ensure_ascii=False).encode("utf-8")
        fd = os_open(
            str(output_path),
            os.O_WRONLY | os.O_CREAT | os.O_TRUNC | os.O_NOFOLLOW,
            0o644,
        )
        try:
            view = memoryview(data)
            sent = 0
            while sent < len(view):
                n = os_write(fd, view[sent:])
                if n <= 0:
                    raise RuntimeError("short write emitting worker observations")
                sent += n
            os_fsync(fd)
        finally:
            os_close(fd)

    return _write_json_raw


def _install_inductor_redirect(snapshot_dir: Path) -> None:
    """Force torch._inductor* to load exclusively from snapshot_dir/torch/_inductor."""
    import importlib.abc
    import importlib.machinery
    import importlib.util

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


def _build_workload(
    name: str,
    torch_mod: Any,
    *,
    input_seed: int | None = None,
) -> tuple[Any, list[tuple[Any, ...]], bool]:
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

    def _reseed_inputs() -> None:
        if input_seed is not None:
            torch_mod.manual_seed(input_seed)

    torch_mod.manual_seed(1337)
    if name == "_warmup":
        m = WarmupNet().eval()
        _reseed_inputs()
        return m, [(torch_mod.randn(8, 64),)], False
    if name == "skip_fanout_moe":
        m = W1_SkipFanoutMoE().eval()
        _reseed_inputs()
        return (
            m,
            [(torch_mod.randn(16, 64, 128),), (torch_mod.randn(16, 64, 128),)],
            False,
        )
    if name == "cross_expert_gated_mlp":
        m = W2_CrossExpertGatedMLP().eval()
        _reseed_inputs()
        return (
            m,
            [(torch_mod.randn(16, 64, 128),), (torch_mod.randn(16, 64, 128),)],
            False,
        )
    if name == "branch_skip_router":
        m = W3_MultiBranchSkipRouter().eval()
        _reseed_inputs()
        return (
            m,
            [(torch_mod.randn(16, 64, 128),), (torch_mod.randn(16, 64, 128),)],
            False,
        )
    if name == "multiscale_attn_cascade":
        m = W4_MultiScaleAttnCascade().eval()
        _reseed_inputs()
        return (
            m,
            [(torch_mod.randn(4, 96, 128),), (torch_mod.randn(4, 96, 128),)],
            False,
        )
    if name == "dynamic_moe_cross":
        m = W5_DynamicMoECross().eval()
        _reseed_inputs()
        return (
            m,
            [
                (torch_mod.randn(16, 64, 128),),
                (torch_mod.randn(5, 64, 128),),
                (torch_mod.randn(13, 64, 128),),
                (torch_mod.randn(29, 64, 128),),
            ],
            True,
        )
    if name == "dual_tower_tree":
        m = W6_HybridDualTowerTree().eval()
        _reseed_inputs()
        return (
            m,
            [(torch_mod.randn(16, 64, 96),), (torch_mod.randn(16, 64, 96),)],
            False,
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


def _compile_single_workload(
    name: str,
    seed: int,
    torch_mod: Any,
    ind_cfg: Any,
    ind_mem: Any,
    ind_mp: Any,
    wrap_mod: Any,
    *,
    is_baseline: bool,
    orig_gen: Callable[..., Any] | None = None,
    perf_counter: Callable[[], float] | None = None,
) -> dict[str, Any]:
    torch_mod._dynamo.reset()
    torch_mod.manual_seed(seed)
    model, input_list, is_dynamic = _build_workload(name, torch_mod, input_seed=seed)

    orig_reorder = ind_mem.reorder_for_peak_memory
    orig_plan = ind_mp.MemoryPlanner.plan
    base_gen = orig_gen if orig_gen is not None else wrap_mod.PythonWrapperCodegen.generate
    clock = perf_counter if perf_counter is not None else time.perf_counter

    reorder_calls = 0
    plan_calls = 0
    reorder_ms = 0.0
    plan_ms = 0.0
    schedules: list[list[str]] = []
    captured_codes: list[str] = []
    baseline_graphs: list[dict[str, Any]] = []
    compile_error = ""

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
        if is_baseline:
            ind_mem.prepare_planning_info(
                nodes, name_to_buf, name_to_fused_node, graph_inputs, graph_outputs
            )
            expected_names = {n.get_name() for n in nodes}
            edges = [
                [p.get_name(), n.get_name()]
                for n in nodes
                for p in n.mpi_node.pred_nodes
                if p.get_name() in expected_names
            ]
            mut = getattr(torch_mod._inductor.virtualized.V.graph.scheduler, "mutation_real_name", {})
            lb = _compute_sound_lower_bound(
                nodes, name_to_buf, graph_outputs, mut, ind_mem.FreeableInputBuffer
            )
            baseline_graphs.append(
                {
                    "node_names": [n.get_name() for n in nodes],
                    "dag_edges": edges,
                    "lower_bound_bytes": lb,
                }
            )

        t0 = clock()
        out = orig_reorder(
            nodes, name_to_buf, name_to_fused_node, graph_inputs, graph_outputs, *args, **kwargs
        )
        reorder_ms += (clock() - t0) * 1000.0
        reorder_calls += 1
        schedules.append([n.get_name() for n in out])
        return out

    def _wrap_plan(self: Any, lines: list[Any]) -> list[Any]:
        nonlocal plan_calls, plan_ms
        t0 = clock()
        out = orig_plan(self, lines)
        plan_ms += (clock() - t0) * 1000.0
        plan_calls += 1
        return out

    def _wrap_gen(self: Any, *args: Any, **kwargs: Any) -> Any:
        res = base_gen(self, *args, **kwargs)
        val = res[0].value if hasattr(res[0], "value") else str(res[0])
        captured_codes.append(val)
        return res

    ind_mem.reorder_for_peak_memory = _wrap_reorder
    ind_mp.MemoryPlanner.plan = _wrap_plan
    wrap_mod.PythonWrapperCodegen.generate = _wrap_gen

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
            _ = cm(*first_args)
    except Exception as exc:
        compile_error = f"{type(exc).__name__}: {exc}"
    finally:
        ind_mem.reorder_for_peak_memory = orig_reorder
        ind_mp.MemoryPlanner.plan = orig_plan
        wrap_mod.PythonWrapperCodegen.generate = base_gen

    obs: dict[str, Any] = {
        "name": name,
        "compile_error": compile_error,
        "reorder_calls": reorder_calls,
        "plan_calls": plan_calls,
        "reorder_ms": round(reorder_ms, 3),
        "plan_ms": round(plan_ms, 3),
        "schedules": schedules,
        "wrapper_codes": captured_codes,
    }
    if is_baseline:
        obs["baseline_graphs"] = baseline_graphs
    return obs


def _build_regression_case(label: str, torch_mod: Any, *, input_seed: int | None = None) -> tuple[Any, dict[str, Any]]:
    """Build (runner, cfg_patch) metadata for one regression case."""
    nn = torch_mod.nn
    F = torch_mod.nn.functional

    def _reseed(default_seed: int) -> None:
        torch_mod.manual_seed(default_seed if input_seed is None else input_seed)

    if label == "R1_train_fwd_bwd":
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
        _reseed(71)
        x_ref = torch_mod.randn(8, 16, 64, requires_grad=True)
        x_cmp = x_ref.detach().clone().requires_grad_(True)
        return (
            {
                "kind": "train",
                "m_ref": m_ref,
                "m_cmp": m_cmp,
                "x_ref": x_ref,
                "x_cmp": x_cmp,
            },
            {"reorder_for_peak_memory": True, "memory_planning": True, "force_disable_caches": True},
        )

    if label == "R2_inplace_views":
        _reseed(72)

        def fn(x: Any) -> Any:
            a = x.clone()
            a.add_(1.5)
            b = a.narrow(-1, 0, 64) * 2.0
            c = a.narrow(-1, 64, 64).clone()
            c.relu_()
            d = torch_mod.cat([b, c], dim=-1)
            e = d.transpose(0, 1).contiguous()
            return e + x.transpose(0, 1), b + c

        return (
            {"kind": "infer", "fn": fn, "inputs": [(torch_mod.randn(16, 128),)], "dynamic": False},
            {"memory_planning": True, "reorder_for_peak_memory": True, "force_disable_caches": True},
        )

    if label == "R3_multi_output_protect":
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
        _reseed(73)
        return (
            {"kind": "infer", "fn": m, "inputs": [(torch_mod.randn(16, 64),)], "dynamic": False},
            {"memory_planning": True, "reorder_for_peak_memory": True, "force_disable_caches": True},
        )

    if label == "R4_zero_size":
        _reseed(74)

        def fn(x: Any, z: Any) -> Any:
            a = torch_mod.relu(x + 1.0)
            b = torch_mod.cat([a, z], dim=0)
            return b * 2.0, z + 1.0

        return (
            {
                "kind": "infer",
                "fn": fn,
                "inputs": [(torch_mod.randn(8, 32), torch_mod.empty(0, 32))],
                "dynamic": False,
            },
            {"memory_planning": True, "reorder_for_peak_memory": True, "force_disable_caches": True},
        )

    if label.startswith("R5_pool_modes__"):
        mode = label.split("__", 1)[1]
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
        _reseed(75)
        return (
            {"kind": "infer", "fn": m, "inputs": [(torch_mod.randn(16, 64),)], "dynamic": False},
            {
                "memory_planning": True,
                "memory_pool": mode,
                "reorder_for_peak_memory": True,
                "force_disable_caches": True,
            },
        )

    if label == "R6_dynamic_prime_sizes":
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
        _reseed(76)
        inputs = [(torch_mod.randn(bsz, 32, 64),) for bsz in (12, 1, 7, 19, 31)]
        return (
            {"kind": "infer", "fn": m, "inputs": inputs, "dynamic": True},
            {"memory_planning": True, "reorder_for_peak_memory": True, "force_disable_caches": True},
        )

    raise ValueError(f"unknown regression case: {label}")


REGRESSION_LABELS: tuple[str, ...] = (
    "R1_train_fwd_bwd",
    "R2_inplace_views",
    "R3_multi_output_protect",
    "R4_zero_size",
    "R5_pool_modes__none",
    "R5_pool_modes__intermediates",
    "R5_pool_modes__outputs",
    "R5_pool_modes__combined",
    "R6_dynamic_prime_sizes",
)


def _compile_regression_suite(
    torch_mod: Any,
    ind_cfg: Any,
    wrap_mod: Any,
    *,
    orig_gen: Callable[..., Any] | None = None,
) -> tuple[dict[str, list[str]], dict[str, str]]:
    codes_by_case: dict[str, list[str]] = {}
    errors_by_case: dict[str, str] = {}
    base_gen = orig_gen if orig_gen is not None else wrap_mod.PythonWrapperCodegen.generate

    for label in REGRESSION_LABELS:
        captured: list[str] = []

        def _wrap_gen(self: Any, *args: Any, **kwargs: Any) -> Any:
            res = base_gen(self, *args, **kwargs)
            val = res[0].value if hasattr(res[0], "value") else str(res[0])
            captured.append(val)
            return res

        wrap_mod.PythonWrapperCodegen.generate = _wrap_gen
        try:
            torch_mod._dynamo.reset()
            spec, cfg = _build_regression_case(label, torch_mod, input_seed=None)
            with ind_cfg.patch(cfg):
                if spec["kind"] == "train":
                    cm = torch_mod.compile(spec["m_cmp"], backend="inductor")
                    y = cm(spec["x_cmp"])
                    y.sum().backward()
                else:
                    if spec["dynamic"]:
                        torch_mod._dynamo.mark_dynamic(spec["inputs"][0][0], 0)
                    with torch_mod.no_grad():
                        cm = torch_mod.compile(spec["fn"], backend="inductor")
                        for args in spec["inputs"]:
                            _ = cm(*args)
        except Exception as exc:
            errors_by_case[label] = f"{type(exc).__name__}: {exc}"
        finally:
            wrap_mod.PythonWrapperCodegen.generate = base_gen
        codes_by_case[label] = captured

    return codes_by_case, errors_by_case


def _assert_tensor_output_close(
    y_cand: Any,
    y_ref: Any,
    torch_mod: Any,
    label: str,
) -> None:
    if isinstance(y_ref, tuple):
        if not isinstance(y_cand, tuple) or len(y_cand) != len(y_ref):
            raise AssertionError(f"{label}: tuple output mismatch")
        for i, (a, b) in enumerate(zip(y_cand, y_ref)):
            _assert_tensor_output_close(a, b, torch_mod, f"{label}[{i}]")
        return
    if type(y_cand) is not torch_mod.Tensor:
        raise AssertionError(f"{label}: expected torch.Tensor, got {type(y_cand).__name__}")
    if y_cand.shape != y_ref.shape:
        raise AssertionError(f"{label}: shape mismatch {y_cand.shape} != {y_ref.shape}")
    if y_cand.dtype != y_ref.dtype:
        raise AssertionError(f"{label}: dtype mismatch {y_cand.dtype} != {y_ref.dtype}")
    torch_mod.testing.assert_close(y_cand, y_ref, rtol=1e-4, atol=1e-4, msg=label)


def _exec_verified_wrappers(
    payload: dict[str, Any],
    torch_mod: Any,
    ind_cfg: Any,
    wrap_mod: Any,
) -> dict[str, Any]:
    from torch.utils._indented_buffer import ValueWithLineMap

    exec_seed = int(payload["exec_seed"])
    workload_manifests: dict[str, list[str]] = payload["verified_workload_wrappers"]
    reg_manifests: dict[str, list[str]] = payload["verified_regression_wrappers"]

    orig_gen = wrap_mod.PythonWrapperCodegen.generate

    workload_results: dict[str, Any] = {}
    for wname, code_paths in workload_manifests.items():
        codes = [Path(p).read_text(encoding="utf-8") for p in code_paths]
        cursor = [0]
        swap_errors: list[str] = []

        def _swap_gen(self: Any, *args: Any, **kwargs: Any) -> Any:
            _ = orig_gen(self, *args, **kwargs)
            idx = cursor[0]
            cursor[0] += 1
            if idx >= len(codes):
                swap_errors.append(
                    f"unexpected extra graph compile ({idx + 1} > {len(codes)})"
                )
                raise RuntimeError(swap_errors[-1])
            return (ValueWithLineMap(codes[idx], []), ValueWithLineMap("", []))

        passed = True
        error = ""
        wrap_mod.PythonWrapperCodegen.generate = _swap_gen
        try:
            torch_mod._dynamo.reset()
            wseed = exec_seed + (sum(ord(c) for c in wname) % 997)
            model, input_list, is_dynamic = _build_workload(wname, torch_mod, input_seed=wseed)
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
                    _assert_tensor_output_close(y_cand, y_ref, torch_mod, f"{wname}.input[{idx}]")
            if cursor[0] != len(codes):
                passed = False
                error = f"graph count mismatch during exec: consumed={cursor[0]} != expected={len(codes)}"
        except Exception as exc:
            passed = False
            error = f"{type(exc).__name__}: {exc}"
        finally:
            wrap_mod.PythonWrapperCodegen.generate = orig_gen

        workload_results[wname] = {
            "passed": passed and not swap_errors,
            "error": error or ("; ".join(swap_errors) if swap_errors else ""),
            "graphs_consumed": cursor[0],
            "graphs_expected": len(codes),
        }

    reg_results: dict[str, Any] = {}
    for rlabel, code_paths in reg_manifests.items():
        codes = [Path(p).read_text(encoding="utf-8") for p in code_paths]
        cursor = [0]
        swap_errors = []

        def _swap_reg_gen(self: Any, *args: Any, **kwargs: Any) -> Any:
            _ = orig_gen(self, *args, **kwargs)
            idx = cursor[0]
            cursor[0] += 1
            if idx >= len(codes):
                swap_errors.append(
                    f"unexpected extra graph compile ({idx + 1} > {len(codes)})"
                )
                raise RuntimeError(swap_errors[-1])
            return (ValueWithLineMap(codes[idx], []), ValueWithLineMap("", []))

        passed = True
        error = ""
        wrap_mod.PythonWrapperCodegen.generate = _swap_reg_gen
        try:
            torch_mod._dynamo.reset()
            rseed = exec_seed + 10000 + (sum(ord(c) for c in rlabel) % 997)
            spec, cfg = _build_regression_case(rlabel, torch_mod, input_seed=rseed)
            with ind_cfg.patch(cfg):
                if spec["kind"] == "train":
                    cm = torch_mod.compile(spec["m_cmp"], backend="inductor")
                    y_cmp = cm(spec["x_cmp"])
                    y_cmp.sum().backward()
                    y_ref = spec["m_ref"](spec["x_ref"])
                    y_ref.sum().backward()
                    _assert_tensor_output_close(y_cmp, y_ref, torch_mod, f"{rlabel}.fwd")
                    _assert_tensor_output_close(
                        spec["x_cmp"].grad, spec["x_ref"].grad, torch_mod, f"{rlabel}.x_grad"
                    )
                    for (n1, p1), (_n2, p2) in zip(
                        spec["m_cmp"].named_parameters(), spec["m_ref"].named_parameters()
                    ):
                        _assert_tensor_output_close(
                            p1.grad, p2.grad, torch_mod, f"{rlabel}.grad.{n1}"
                        )
                else:
                    if spec["dynamic"]:
                        torch_mod._dynamo.mark_dynamic(spec["inputs"][0][0], 0)
                    with torch_mod.no_grad():
                        cm = torch_mod.compile(spec["fn"], backend="inductor")
                        for idx, args in enumerate(spec["inputs"]):
                            y_cand = cm(*args)
                            y_ref = spec["fn"](*args)
                            _assert_tensor_output_close(
                                y_cand, y_ref, torch_mod, f"{rlabel}.input[{idx}]"
                            )
            if cursor[0] != len(codes):
                passed = False
                error = f"graph count mismatch during exec: consumed={cursor[0]} != expected={len(codes)}"
        except Exception as exc:
            passed = False
            error = f"{type(exc).__name__}: {exc}"
        finally:
            wrap_mod.PythonWrapperCodegen.generate = orig_gen

        reg_results[rlabel] = {
            "passed": passed and not swap_errors,
            "error": error or ("; ".join(swap_errors) if swap_errors else ""),
            "graphs_consumed": cursor[0],
            "graphs_expected": len(codes),
        }

    return {"workloads": workload_results, "regression": reg_results}


def main() -> int:
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()

    input_path = args.input.resolve()
    output_path = args.output.resolve()

    payload = json.loads(input_path.read_text(encoding="utf-8"))
    phase = str(payload.get("phase", "")).strip()
    if phase not in ("baseline", "compile", "exec"):
        raise ValueError(f"invalid worker phase: {phase!r}")

    snapshot_dir = Path(payload.get("snapshot_dir", sys.path[-1])).resolve()
    run_nonce = payload["run_nonce"]

    cache_dir = output_path.parent / f"torchinductor_cache_{phase}"
    cache_dir.mkdir(parents=True, exist_ok=True)
    os.environ["TORCHINDUCTOR_CACHE_DIR"] = str(cache_dir)
    os.environ["TORCH_COMPILE_DISABLE"] = "0"

    # Capture trusted stdlib primitives as local closures BEFORE importing torch or
    # any candidate module so sys.modules["__main__"] mutation cannot tamper timers or JSON output.
    perf_counter = time.perf_counter
    write_json_raw = _make_raw_json_writer(
        json.dumps, os.open, os.write, os.close, os.fsync
    )

    # For ALL phases, redirect torch._inductor* strictly to the read-only snapshot
    # supplied by the trusted parent (baseline snapshot for "baseline" and "exec",
    # overlaid candidate snapshot for "compile").
    _install_inductor_redirect(snapshot_dir)

    # Import pristine frozen wrapper.py and bind PythonWrapperCodegen.generate BEFORE
    # importing candidate memory.py / memory_planning.py so import-time hooks on
    # wrap_mod.PythonWrapperCodegen.generate cannot intercept wrapper generation.
    import torch
    import torch._inductor
    import torch._inductor.codegen.wrapper as wrap_mod
    import torch._inductor.config as ind_cfg

    orig_gen = wrap_mod.PythonWrapperCodegen.generate

    import torch._inductor.codegen.memory_planning as ind_mp
    import torch._inductor.memory as ind_mem

    expected_prefix = str((snapshot_dir / "torch" / "_inductor").resolve())
    loaded_mem = str(Path(ind_mem.__file__).resolve())
    loaded_mp = str(Path(ind_mp.__file__).resolve())
    if not (loaded_mem.startswith(expected_prefix) and loaded_mp.startswith(expected_prefix)):
        raise RuntimeError(
            f"inductor import leaked outside snapshot: mem={loaded_mem}, mp={loaded_mp}, expected={expected_prefix}"
        )

    if phase == "exec":
        exec_res = _exec_verified_wrappers(payload, torch, ind_cfg, wrap_mod)
        out: dict[str, Any] = {
            "run_nonce": run_nonce,
            "phase": phase,
            "exec_workloads": exec_res["workloads"],
            "exec_regression": exec_res["regression"],
            "loaded_memory_py": loaded_mem,
            "loaded_memory_planning_py": loaded_mp,
        }
        write_json_raw(output_path, out)
        return 0

    workload_names: list[str] = payload["workload_names"]
    seed = int(payload.get("seed", 1337))
    is_baseline = phase == "baseline"

    # Single warmup compile (excluded from scoring/timing)
    _compile_single_workload(
        "_warmup",
        seed,
        torch,
        ind_cfg,
        ind_mem,
        ind_mp,
        wrap_mod,
        is_baseline=False,
        orig_gen=orig_gen,
        perf_counter=perf_counter,
    )

    workloads_obs: dict[str, Any] = {}
    for wname in workload_names:
        workloads_obs[wname] = _compile_single_workload(
            wname,
            seed,
            torch,
            ind_cfg,
            ind_mem,
            ind_mp,
            wrap_mod,
            is_baseline=is_baseline,
            orig_gen=orig_gen,
            perf_counter=perf_counter,
        )

    out = {
        "run_nonce": run_nonce,
        "phase": phase,
        "workloads": workloads_obs,
        "loaded_memory_py": loaded_mem,
        "loaded_memory_planning_py": loaded_mp,
    }

    if not is_baseline:
        det_codes: dict[str, list[str]] = {}
        for wname in ("branch_skip_router", "dynamic_moe_cross"):
            if wname in workload_names:
                rep = _compile_single_workload(
                    wname,
                    seed + 1,
                    torch,
                    ind_cfg,
                    ind_mem,
                    ind_mp,
                    wrap_mod,
                    is_baseline=False,
                    orig_gen=orig_gen,
                    perf_counter=perf_counter,
                )
                det_codes[wname] = rep["wrapper_codes"]
        reg_codes, reg_compile_errors = _compile_regression_suite(
            torch, ind_cfg, wrap_mod, orig_gen=orig_gen
        )
        out["determinism_repeat_codes"] = det_codes
        out["regression_codes"] = reg_codes
        out["regression_compile_errors"] = reg_compile_errors

    write_json_raw(output_path, out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
