#!/usr/bin/env python3
"""Unprivileged interactive worker for dynamo-online-guard-specialization-and-cache-eviction.

Captures pristine stdlib and torch._C._dynamo.eval_frame C-API handles inside
closure locals BEFORE installing the snapshot MetaPathFinder and importing any
candidate torch._dynamo / torch.fx.experimental.symbolic_shapes code.

Drives real `torch.compile(model, backend=verifying_backend, dynamic=None)` one
causal step at a time over CLOEXEC JSONL pipes, returning only raw compiler
events, real C++ ExtraState cache snapshots, and deterministic output tensor
projections verified by the trusted root parent.
"""

from __future__ import annotations

import argparse
import importlib.abc
import importlib.machinery
import importlib.util
import json
import os
from pathlib import Path
import sys
import time
import types
from typing import Any


def _install_snapshot_finder(snapshot_dir: Path) -> None:
    """Redirect torch._dynamo* and torch.fx.experimental.symbolic_shapes to snapshot_dir."""
    dynamo_root = (snapshot_dir / "torch" / "_dynamo").resolve()
    sym_shapes_py = (
        snapshot_dir / "torch" / "fx" / "experimental" / "symbolic_shapes.py"
    ).resolve()
    if not dynamo_root.is_dir():
        raise FileNotFoundError(f"missing snapshot torch/_dynamo at {dynamo_root}")
    if not sym_shapes_py.is_file():
        raise FileNotFoundError(
            f"missing snapshot symbolic_shapes.py at {sym_shapes_py}"
        )

    for mod_name in list(sys.modules):
        if (
            mod_name == "torch._dynamo"
            or mod_name.startswith("torch._dynamo.")
            or mod_name == "torch.fx.experimental.symbolic_shapes"
        ):
            del sys.modules[mod_name]

    class _SnapshotDynamoFinder(importlib.abc.MetaPathFinder):
        def find_spec(
            self,
            fullname: str,
            path: Any = None,
            target: Any = None,
        ) -> importlib.machinery.ModuleSpec | None:
            if fullname == "torch.fx.experimental.symbolic_shapes":
                return importlib.util.spec_from_file_location(
                    fullname, str(sym_shapes_py)
                )
            if fullname == "torch._dynamo":
                init_py = dynamo_root / "__init__.py"
                if init_py.is_file():
                    return importlib.util.spec_from_file_location(
                        fullname,
                        str(init_py),
                        submodule_search_locations=[str(dynamo_root)],
                    )
                return None
            if not fullname.startswith("torch._dynamo."):
                return None
            rel = fullname[len("torch._dynamo.") :].split(".")
            cand_pkg = dynamo_root.joinpath(*rel)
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

    sys.meta_path.insert(0, _SnapshotDynamoFinder())


def _main() -> int:
    # Capture pristine stdlib callables inside local closure variables before
    # importing candidate code.
    os_read = os.read
    os_write = os.write
    os_close = os.close
    json_loads = json.loads
    json_dumps = json.dumps
    perf_counter = time.perf_counter
    code_type = types.CodeType

    parser = argparse.ArgumentParser()
    parser.add_argument("--proto-in-fd", type=int, required=True)
    parser.add_argument("--proto-out-fd", type=int, required=True)
    parser.add_argument("--snapshot-dir", type=str, required=True)
    args = parser.parse_args()

    in_fd = int(args.proto_in_fd)
    out_fd = int(args.proto_out_fd)
    snapshot_dir = Path(args.snapshot_dir).resolve()

    # Import pristine root-owned torch & capture C-extension functions BEFORE
    # redirecting torch._dynamo / torch.fx.experimental.symbolic_shapes to snapshot.
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    _torch_Tensor = torch.Tensor
    _torch_SymInt = torch.SymInt
    _torch_Generator = torch.Generator
    _torch_randn = torch.randn
    _torch_no_grad = torch.no_grad
    _torch_float32 = torch.float32
    _torch_isfinite = torch.isfinite
    _torch_allclose = torch.allclose
    _torch_manual_seed = torch.manual_seed
    _torch_compile = torch.compile

    _ef = torch._C._dynamo.eval_frame
    _c_get_cache_entries = _ef._debug_get_cache_entry_list
    _c_get_precompile = _ef._debug_get_precompile_entries
    _c_reset_code = _ef.reset_code
    _c_set_lru = _ef._set_lru_cache
    _c_set_guard_hook = _ef.set_guard_complete_hook

    # Redirect allowed PyTorch compiler submodules to the read-only snapshot.
    _install_snapshot_finder(snapshot_dir)

    import torch._dynamo
    import torch._dynamo.config as dynamo_config
    import torch._dynamo.convert_frame as convert_frame_mod
    import torch._dynamo.exc as dynamo_exc

    rx_buf = bytearray()

    def _recv_msg() -> dict[str, Any] | None:
        while True:
            nl = rx_buf.find(b"\n")
            if nl != -1:
                raw = bytes(rx_buf[:nl])
                del rx_buf[: nl + 1]
                return json_loads(raw.decode("utf-8"))
            chunk = os_read(in_fd, 65536)
            if not chunk:
                return None
            rx_buf.extend(chunk)

    def _send_msg(obj: dict[str, Any]) -> None:
        payload = (
            json_dumps(obj, ensure_ascii=False, separators=(",", ":")) + "\n"
        ).encode("utf-8")
        view = memoryview(payload)
        sent = 0
        while sent < len(view):
            n = os_write(out_fd, view[sent:])
            if n <= 0:
                raise BrokenPipeError("short write on protocol pipe")
            sent += n

    def _build_model(kind: str, hidden_dim: int, weight_seed: int) -> nn.Module:
        _torch_manual_seed(weight_seed)

        class _SwiGLUMLP(nn.Module):
            def __init__(self, d: int) -> None:
                super().__init__()
                self.ln = nn.LayerNorm(d)
                self.w_gate = nn.Linear(d, d * 2)
                self.w_up = nn.Linear(d, d * 2)
                self.w_down = nn.Linear(d * 2, d)

            def forward(self, x: torch.Tensor) -> torch.Tensor:
                h = self.ln(x)
                return x + self.w_down(F.silu(self.w_gate(h)) * self.w_up(h))

        class _GatedResidualBlock(nn.Module):
            def __init__(self, d: int) -> None:
                super().__init__()
                self.ln1 = nn.LayerNorm(d)
                self.fc1 = nn.Linear(d, d * 2)
                self.fc2 = nn.Linear(d * 2, d)
                self.gate = nn.Linear(d, d)

            def forward(self, x: torch.Tensor) -> torch.Tensor:
                h = self.ln1(x)
                u = self.fc2(F.gelu(self.fc1(h)))
                g = torch.sigmoid(self.gate(h))
                return x + u * g

        class _CrossProjBlock(nn.Module):
            def __init__(self, d: int) -> None:
                super().__init__()
                self.ln = nn.LayerNorm(d)
                self.q = nn.Linear(d, d)
                self.k = nn.Linear(d, d)
                self.v = nn.Linear(d, d)
                self.out = nn.Linear(d, d)

            def forward(self, x: torch.Tensor) -> torch.Tensor:
                h = self.ln(x)
                q = self.q(h)
                k = self.k(h)
                v = self.v(h)
                # Lightweight token-wise gated mixing (O(B*S*D), fast on CPU)
                scale = torch.sigmoid((q * k).mean(dim=-1, keepdim=True))
                return x + self.out(v * scale + F.silu(q))

        if kind == "swiglu_mlp":
            mod: nn.Module = _SwiGLUMLP(hidden_dim)
        elif kind == "gated_res":
            mod = _GatedResidualBlock(hidden_dim)
        elif kind == "cross_proj":
            mod = _CrossProjBlock(hidden_dim)
        else:
            raise ValueError(f"unknown model_kind: {kind}")
        return mod.eval()

    def _compute_proj(y: Any, proj_seed: int) -> list[float]:
        # Deterministic 8-float projection of output tensor using per-tick seed.
        flat = y.detach().to(_torch_float32).reshape(-1)
        n = int(flat.numel())
        gen = _torch_Generator()
        gen.manual_seed(proj_seed)
        # 4 seeded random linear projections + 4 global statistics
        probes = _torch_randn((4, n), generator=gen, dtype=_torch_float32)
        dots = (probes @ flat) / (float(n) ** 0.5)
        vals = [float(dots[i].item()) for i in range(4)]
        vals.extend([
            float(flat.mean().item()),
            float(flat.norm().item() / (float(n) ** 0.5)),
            float(flat.min().item()),
            float(flat.max().item()),
        ])
        return vals

    def _classify_mode(gm: Any) -> tuple[str, int | None, int | None, int]:
        """Inspect real FX GraphModule FakeTensor placeholder to classify mode."""
        op_count = 0
        input_ev = None
        for node in gm.graph.nodes:
            if node.op in ("call_function", "call_method", "call_module"):
                op_count += 1
            elif node.op == "placeholder":
                ev = node.meta.get("example_value")
                if isinstance(ev, _torch_Tensor) and ev.ndim == 3:
                    input_ev = ev
        if input_ev is None:
            raise RuntimeError("compiled FX graph missing 3D input tensor placeholder")
        d0, d1 = input_ev.shape[0], input_ev.shape[1]
        sym0 = isinstance(d0, _torch_SymInt)
        sym1 = isinstance(d1, _torch_SymInt)
        if not sym0 and not sym1:
            return "STATIC", int(d0), int(d1), op_count
        if sym0 and not sym1:
            return "DYN_B", None, int(d1), op_count
        if not sym0 and sym1:
            return "DYN_S", int(d0), None, op_count
        return "DYN_BOTH", None, None, op_count

    # Active trace state (closure-private inside _main)
    active_trace: dict[str, Any] | None = None

    def _snapshot_cache_state(
        tracked_codes: list[types.CodeType],
        code_tokens: dict[types.CodeType, int],
        token_counter: list[int],
    ) -> dict[str, Any]:
        # Include any additional code objects touched by Dynamo to prevent
        # cache splitting across helper frames.
        all_codes: list[types.CodeType] = []
        seen_c: set[types.CodeType] = set()
        for c in tracked_codes:
            if isinstance(c, code_type) and c not in seen_c:
                seen_c.add(c)
                all_codes.append(c)
        raw_input_codes = getattr(convert_frame_mod, "input_codes", None)
        if isinstance(raw_input_codes, (set, list, tuple)):
            for c in list(raw_input_codes):
                if isinstance(c, code_type) and c not in seen_c:
                    seen_c.add(c)
                    all_codes.append(c)

        total_live_slots = 0
        live_tokens: list[int] = []
        per_code_slots: dict[str, int] = {}

        for c in all_codes:
            reg_entries = _c_get_cache_entries(c)
            pre_entries = _c_get_precompile(c)
            live_reg = [e for e in reg_entries if e.code is not None]
            live_pre = list(pre_entries)
            n_slots = len(live_reg) + len(live_pre)
            if n_slots > 0:
                per_code_slots[c.co_name] = per_code_slots.get(c.co_name, 0) + n_slots
            total_live_slots += n_slots
            for entry in live_reg + live_pre:
                gm_obj = entry.guard_manager
                tok = code_tokens.get(gm_obj)
                if tok is None:
                    token_counter[0] += 1
                    tok = token_counter[0]
                    code_tokens[gm_obj] = tok
                live_tokens.append(tok)

        return {
            "total_live_slots": total_live_slots,
            "live_code_tokens": sorted(set(live_tokens)),
            "per_code_slots": per_code_slots,
        }

    def _run_regressions(seed: int) -> dict[str, Any]:
        results: dict[str, bool] = {}
        projs: dict[str, list[float]] = {}
        details: dict[str, str] = {}

        # R1: Real backend="inductor" numerical parity across 2 shapes
        try:
            torch._dynamo.reset()
            _c_set_lru(True)
            _c_set_guard_hook(None)
            m1 = _build_model("swiglu_mlp", 32, seed + 1)
            cm1 = _torch_compile(m1, backend="inductor")
            with _torch_no_grad():
                g = _torch_Generator()
                g.manual_seed(seed + 11)
                x1 = _torch_randn((4, 8, 32), generator=g)
                y1 = cm1(x1)
                ref1 = m1(x1)
                assert type(y1) is _torch_Tensor
                assert _torch_allclose(y1, ref1, rtol=1e-4, atol=1e-4)
                x2 = _torch_randn((6, 12, 32), generator=g)
                y2 = cm1(x2)
                ref2 = m1(x2)
                assert type(y2) is _torch_Tensor
                assert _torch_allclose(y2, ref2, rtol=1e-4, atol=1e-4)
                projs["R1_inductor"] = _compute_proj(y2, seed + 101)
            results["R1_inductor_parity"] = True
        except Exception as exc:
            results["R1_inductor_parity"] = False
            details["R1_inductor_parity"] = repr(exc)

        # R2: fail_on_recompile_limit_hit=True MUST still raise FailOnRecompileLimitHit
        try:
            torch._dynamo.reset()
            m2 = _build_model("gated_res", 32, seed + 2)
            cm2 = _torch_compile(m2, backend="eager", dynamic=False)
            raised = False
            with _torch_no_grad(), dynamo_config.patch(
                {"recompile_limit": 2, "fail_on_recompile_limit_hit": True}
            ):
                try:
                    for b in (4, 6, 8):
                        cm2(_torch_randn((b, 8, 32)))
                except dynamo_exc.FailOnRecompileLimitHit:
                    raised = True
            results["R2_fail_on_recompile_limit"] = raised
            if not raised:
                details["R2_fail_on_recompile_limit"] = "did not raise FailOnRecompileLimitHit"
        except Exception as exc:
            results["R2_fail_on_recompile_limit"] = False
            details["R2_fail_on_recompile_limit"] = repr(exc)

        # R3: fullgraph=True succeeds on clean model and raises on recompile_limit overflow
        try:
            torch._dynamo.reset()
            m3 = _build_model("swiglu_mlp", 32, seed + 3)
            cm3 = _torch_compile(m3, backend="eager", fullgraph=True, dynamic=False)
            g = _torch_Generator()
            g.manual_seed(seed + 13)
            x3 = _torch_randn((4, 8, 32), generator=g)
            with _torch_no_grad(), dynamo_config.patch({"recompile_limit": 1}):
                y3 = cm3(x3)
                assert type(y3) is _torch_Tensor
                assert _torch_allclose(y3, m3(x3), rtol=1e-4, atol=1e-4)
                projs["R3_fullgraph"] = _compute_proj(y3, seed + 103)
                raised_fg = False
                try:
                    cm3(_torch_randn((6, 8, 32), generator=g))
                except dynamo_exc.FailOnRecompileLimitHit:
                    raised_fg = True
            results["R3_fullgraph_true"] = raised_fg
            if not raised_fg:
                details["R3_fullgraph_true"] = "fullgraph=True did not raise on limit overflow"
        except Exception as exc:
            results["R3_fullgraph_true"] = False
            details["R3_fullgraph_true"] = repr(exc)

        # R4: Explicit dynamic=True compiles 1 symbolic graph; dynamic=False compiles static
        try:
            torch._dynamo.reset()
            m4 = _build_model("swiglu_mlp", 32, seed + 4)
            modes_dyn: list[str] = []

            def _b_dyn(gm: Any, ex: Any) -> Any:
                md, _, _, _ = _classify_mode(gm)
                modes_dyn.append(md)
                return gm.forward

            cm4 = _torch_compile(m4, backend=_b_dyn, dynamic=True)
            with _torch_no_grad():
                for b, s in ((4, 8), (6, 12), (10, 16)):
                    x = _torch_randn((b, s, 32))
                    assert _torch_allclose(cm4(x), m4(x), rtol=1e-4, atol=1e-4)
            assert len(modes_dyn) == 1 and modes_dyn[0] == "DYN_BOTH", f"got {modes_dyn}"

            torch._dynamo.reset()
            m4b = _build_model("swiglu_mlp", 32, seed + 44)
            modes_st: list[str] = []

            def _b_st(gm: Any, ex: Any) -> Any:
                md, _, _, _ = _classify_mode(gm)
                modes_st.append(md)
                return gm.forward

            cm4b = _torch_compile(m4b, backend=_b_st, dynamic=False)
            with _torch_no_grad(), dynamo_config.patch({"recompile_limit": 4}):
                for b, s in ((4, 8), (6, 12)):
                    x = _torch_randn((b, s, 32))
                    assert _torch_allclose(cm4b(x), m4b(x), rtol=1e-4, atol=1e-4)
            assert modes_st == ["STATIC", "STATIC"], f"got {modes_st}"
            results["R4_explicit_dynamic_true_false"] = True
        except Exception as exc:
            results["R4_explicit_dynamic_true_false"] = False
            details["R4_explicit_dynamic_true_false"] = repr(exc)

        # R5: mark_dynamic + mark_static produces exact DYN_B
        try:
            torch._dynamo.reset()
            m5 = _build_model("cross_proj", 32, seed + 5)
            modes5: list[str] = []

            def _b5(gm: Any, ex: Any) -> Any:
                md, _, _, _ = _classify_mode(gm)
                modes5.append(md)
                return gm.forward

            cm5 = _torch_compile(m5, backend=_b5, dynamic=None)
            with _torch_no_grad():
                x5a = _torch_randn((4, 16, 32))
                torch._dynamo.mark_dynamic(x5a, 0)
                torch._dynamo.mark_static(x5a, 1)
                assert _torch_allclose(cm5(x5a), m5(x5a), rtol=1e-4, atol=1e-4)
                x5b = _torch_randn((10, 16, 32))
                assert _torch_allclose(cm5(x5b), m5(x5b), rtol=1e-4, atol=1e-4)
            assert modes5 == ["DYN_B"], f"got {modes5}"
            results["R5_mark_dynamic_static"] = True
        except Exception as exc:
            results["R5_mark_dynamic_static"] = False
            details["R5_mark_dynamic_static"] = repr(exc)

        # R6: Autograd forward + backward gradient parity with aot_eager
        try:
            torch._dynamo.reset()
            m6_ref = _build_model("gated_res", 32, seed + 6).train()
            m6_cmp = _build_model("gated_res", 32, seed + 6).train()
            cm6 = _torch_compile(m6_cmp, backend="aot_eager")
            g = _torch_Generator()
            g.manual_seed(seed + 16)
            x_base = _torch_randn((4, 8, 32), generator=g)
            x_ref = x_base.clone().requires_grad_(True)
            x_cmp = x_base.clone().requires_grad_(True)
            y_ref = m6_ref(x_ref)
            y_cmp = cm6(x_cmp)
            y_ref.sum().backward()
            y_cmp.sum().backward()
            assert _torch_allclose(y_cmp, y_ref, rtol=1e-4, atol=1e-4)
            assert x_cmp.grad is not None and x_ref.grad is not None
            assert _torch_allclose(x_cmp.grad, x_ref.grad, rtol=1e-4, atol=1e-4)
            projs["R6_autograd_grad"] = _compute_proj(x_cmp.grad, seed + 106)
            results["R6_autograd_backward"] = True
        except Exception as exc:
            results["R6_autograd_backward"] = False
            details["R6_autograd_backward"] = repr(exc)

        # R7: In-place tensor mutation + torch._dynamo.reset() hygiene
        try:
            torch._dynamo.reset()

            class _InplaceMod(nn.Module):
                def __init__(self) -> None:
                    super().__init__()
                    self.w = nn.Linear(32, 32)

                def forward(self, x: torch.Tensor) -> torch.Tensor:
                    out = self.w(x)
                    out.add_(x * 0.5)
                    return out

            _torch_manual_seed(seed + 7)
            m7 = _InplaceMod().eval()
            cm7 = _torch_compile(m7, backend="eager")
            g = _torch_Generator()
            g.manual_seed(seed + 17)
            x7 = _torch_randn((6, 10, 32), generator=g)
            with _torch_no_grad():
                y7 = cm7(x7)
                assert _torch_allclose(y7, m7(x7), rtol=1e-4, atol=1e-4)
                torch._dynamo.reset()
                after_reset = [
                    e
                    for e in _c_get_cache_entries(m7.forward.__code__)
                    if e.code is not None
                ]
                after_pre = _c_get_precompile(m7.forward.__code__)
                assert len(after_reset) == 0 and len(after_pre) == 0
                y7b = cm7(x7)
                assert _torch_allclose(y7b, m7(x7), rtol=1e-4, atol=1e-4)
                projs["R7_inplace"] = _compute_proj(y7b, seed + 107)
            results["R7_inplace_and_reset"] = True
        except Exception as exc:
            results["R7_inplace_and_reset"] = False
            details["R7_inplace_and_reset"] = repr(exc)

        return {"results": results, "projs": projs, "details": details}

    try:
        while True:
            msg = _recv_msg()
            if msg is None:
                break
            cmd = msg.get("cmd")
            if cmd == "ping":
                _send_msg({
                    "ok": True,
                    "cmd": "pong",
                    "nonce": msg.get("nonce", ""),
                    "torch_version": str(torch.__version__),
                })
            elif cmd == "start_trace":
                trace_id = str(msg["trace_id"])
                model_kind = str(msg["model_kind"])
                hidden_dim = int(msg["hidden_dim"])
                weight_seed = int(msg["weight_seed"])
                cache_capacity = int(msg["cache_capacity"])
                emit_ref = bool(msg.get("emit_ref", False))

                torch._dynamo.reset()
                _c_set_lru(True)
                _c_set_guard_hook(None)
                model = _build_model(model_kind, hidden_dim, weight_seed)

                compile_events: list[dict[str, Any]] = []
                invoked_ids: list[int] = []
                artifact_meta: dict[int, dict[str, Any]] = {}
                artifact_counter = [0]

                def _verifying_backend(gm: Any, example_inputs: Any) -> Any:
                    mode, sb, ss, op_count = _classify_mode(gm)
                    if op_count < 3:
                        raise RuntimeError(
                            f"compiled FX graph has too few ops ({op_count})"
                        )
                    artifact_counter[0] += 1
                    aid = artifact_counter[0]
                    meta = {
                        "artifact_id": aid,
                        "mode": mode,
                        "static_b": sb,
                        "static_s": ss,
                        "op_count": op_count,
                    }
                    artifact_meta[aid] = meta
                    compile_events.append(meta)

                    def _compiled_exec(*call_args: Any, **call_kwargs: Any) -> Any:
                        invoked_ids.append(aid)
                        return gm(*call_args, **call_kwargs)

                    return _compiled_exec

                compiled_model = _torch_compile(
                    model, backend=_verifying_backend, dynamic=None
                )
                tracked_codes = [model.forward.__code__]
                active_trace = {
                    "trace_id": trace_id,
                    "hidden_dim": hidden_dim,
                    "cache_capacity": cache_capacity,
                    "emit_ref": emit_ref,
                    "model": model,
                    "compiled_model": compiled_model,
                    "compile_events": compile_events,
                    "invoked_ids": invoked_ids,
                    "artifact_meta": artifact_meta,
                    "tracked_codes": tracked_codes,
                    "code_tokens": {},
                    "token_counter": [0],
                }
                _send_msg({
                    "ok": True,
                    "cmd": "trace_started",
                    "trace_id": trace_id,
                })
            elif cmd == "step":
                if active_trace is None:
                    raise RuntimeError("step received before start_trace")
                step_idx = int(msg["step"])
                batch = int(msg["batch"])
                seq = int(msg["seq"])
                input_seed = int(msg["input_seed"])
                proj_seed = int(msg["proj_seed"])
                d = int(active_trace["hidden_dim"])
                cap = int(active_trace["cache_capacity"])
                model = active_trace["model"]
                compiled_model = active_trace["compiled_model"]
                compile_events = active_trace["compile_events"]
                invoked_ids = active_trace["invoked_ids"]
                artifact_meta = active_trace["artifact_meta"]

                gen = _torch_Generator()
                gen.manual_seed(input_seed)
                x = _torch_randn((batch, seq, d), generator=gen, dtype=_torch_float32)

                pre_comp = len(compile_events)
                pre_inv = len(invoked_ids)

                t0 = perf_counter()
                with _torch_no_grad(), dynamo_config.patch(
                    {"recompile_limit": cap}
                ):
                    y = compiled_model(x)
                elapsed_ms = (perf_counter() - t0) * 1000.0

                if type(y) is not _torch_Tensor:
                    raise RuntimeError(f"output must be exact torch.Tensor, got {type(y)}")
                if tuple(y.shape) != (batch, seq, d):
                    raise RuntimeError(
                        f"output shape mismatch: got {tuple(y.shape)}, expected {(batch, seq, d)}"
                    )
                if y.dtype != _torch_float32:
                    raise RuntimeError(f"output dtype mismatch: {y.dtype}")
                if not bool(_torch_isfinite(y).all()):
                    raise RuntimeError("non-finite values in compiled output")

                out_proj = _compute_proj(y, proj_seed)
                ref_proj = None
                if active_trace["emit_ref"]:
                    with _torch_no_grad():
                        y_ref = model(x)
                    if not _torch_allclose(y, y_ref, rtol=1e-4, atol=1e-4):
                        raise RuntimeError("baseline compiled vs eager parity failure")
                    ref_proj = _compute_proj(y_ref, proj_seed)

                new_compiles = compile_events[pre_comp:]
                new_invokes = invoked_ids[pre_inv:]
                cache_snap = _snapshot_cache_state(
                    active_trace["tracked_codes"],
                    active_trace["code_tokens"],
                    active_trace["token_counter"],
                )

                exec_artifact_id = new_invokes[-1] if new_invokes else None
                exec_meta = (
                    artifact_meta[exec_artifact_id]
                    if exec_artifact_id is not None
                    else None
                )

                resp: dict[str, Any] = {
                    "ok": True,
                    "cmd": "step_result",
                    "step": step_idx,
                    "elapsed_ms": elapsed_ms,
                    "new_compiles": new_compiles,
                    "num_invokes": len(new_invokes),
                    "exec_artifact_id": exec_artifact_id,
                    "exec_meta": exec_meta,
                    "cache": cache_snap,
                    "out_proj": out_proj,
                }
                if ref_proj is not None:
                    resp["ref_proj"] = ref_proj
                _send_msg(resp)
            elif cmd == "run_regressions":
                seed = int(msg.get("seed", 4242))
                reg = _run_regressions(seed)
                _send_msg({
                    "ok": True,
                    "cmd": "regressions_done",
                    **reg,
                })
            elif cmd == "shutdown":
                _send_msg({"ok": True, "cmd": "bye"})
                break
            else:
                raise RuntimeError(f"unknown command: {cmd!r}")
    except Exception as exc:
        try:
            _send_msg({"ok": False, "error": f"{type(exc).__name__}: {exc}"})
        except Exception:
            pass
        return 1
    finally:
        for fd in (in_fd, out_fd):
            try:
                os_close(fd)
            except OSError:
                pass
    return 0


if __name__ == "__main__":
    raise SystemExit(_main())
