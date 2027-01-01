#!/usr/bin/env python3
"""Unprivileged uid=65534 single-invocation observation worker (O_CLOEXEC pipe).

Security invariants:
- Pre-binds torch.cuda.Event, torch.cuda.synchronize, torch.cuda.CUDAGraph,
  torch.cuda.Stream, torch.cuda.memory_allocated, torch.cuda.max_memory_allocated,
  torch.cuda.reset_peak_memory_stats, torch.cuda.mem_get_info, torch.Tensor,
  and torch.ops.load_library BEFORE loading any extension or vllm module.
- Imports `vllm.*` Python strictly from the root-owned pristine Base Python tree
  (NEVER from candidate-writable `/workspace/vllm/vllm`), eliminating untrusted
  Python execution in the process holding `run_nonce`, pipe fd, and CUDA timers.
- Runs Gate D first-call fresh-shape workspace checks (PyTorch allocator peak/live
  delta + CUDA driver `mem_get_info` delta) BEFORE any warmup on those shapes.
- Captures distinct multi-buffer CUDA-graph calls (1-to-1 bijection between
  captured calls and distinct randomized input/output tensors), reports true
  `statistics.median` latency, and captures per-buffer random row samples plus
  full-row parent-seeded projections across EVERY buffer for parent grading.
- Contains ZERO expected values or pass/fail verdicts; streams raw observations
  and `run_nonce` back over the inherited O_CLOEXEC pipe descriptor.
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import importlib
import importlib.abc
import importlib.machinery
import json
import os
from pathlib import Path
import statistics
import sys
import types

if not (sys.flags.isolated and sys.flags.no_site):
    raise RuntimeError("worker_observe.py must run under python3 -I -S")
if any(p == "/workspace/vllm" or p.startswith("/workspace/") for p in sys.path):
    raise RuntimeError(f"untrusted workspace path leaked into sys.path: {sys.path}")

import torch

_ORIG_CUDA_EVENT = torch.cuda.Event
_ORIG_CUDA_SYNC = torch.cuda.synchronize
_ORIG_CUDA_GRAPH = torch.cuda.CUDAGraph
_ORIG_CUDA_STREAM = torch.cuda.Stream
_ORIG_CUDA_MEM_ALLOC = torch.cuda.memory_allocated
_ORIG_CUDA_MAX_MEM = torch.cuda.max_memory_allocated
_ORIG_CUDA_RESET_PEAK = torch.cuda.reset_peak_memory_stats
_ORIG_CUDA_EMPTY_CACHE = torch.cuda.empty_cache
_ORIG_CUDA_MEM_INFO = torch.cuda.mem_get_info
_ORIG_TENSOR_TYPE = torch.Tensor
_ORIG_LOAD_LIBRARY = torch.ops.load_library

sys.path.insert(0, str(Path(__file__).resolve().parent))
from verifier_pipe import write_observation_fd  # noqa: E402

DTYPE_MAP = {
    "float32": torch.float32,
    "bfloat16": torch.bfloat16,
    "float16": torch.float16,
}

IND_DTYPE_MAP = {
    "int32": torch.int32,
    "uint32": torch.uint32,
    "int64": torch.int64,
}


def _encode_tensor_f32(t: torch.Tensor) -> str:
    arr = t.detach().to(device="cpu", dtype=torch.float32).contiguous()
    return base64.b64encode(arr.numpy().tobytes()).decode("ascii")


def _encode_tensor_i64(t: torch.Tensor) -> str:
    arr = t.detach().to(device="cpu", dtype=torch.int64).contiguous()
    return base64.b64encode(arr.numpy().tobytes()).decode("ascii")


def _check_real_cuda_tensor(t: object, label: str) -> None:
    if type(t) is not _ORIG_TENSOR_TYPE:
        raise TypeError(f"{label}: expected exact torch.Tensor, got {type(t)!r}")
    if not t.is_cuda or t.is_meta:
        raise TypeError(f"{label}: expected materialized CUDA tensor, got device={t.device}")


def _build_inputs(spec: dict, seed_override: int | None = None) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
    seed = int(spec["seed"]) if seed_override is None else int(seed_override)
    gen = torch.Generator(device="cpu").manual_seed(seed)
    num_tokens = int(spec["num_tokens"])
    num_experts = int(spec["num_experts"])
    row_stride = int(spec["row_stride"])
    dtype = DTYPE_MAP[spec["dtype"]]
    mode = spec.get("input_mode", "normal")

    if mode == "ties":
        raw = torch.randint(-2, 3, (num_tokens, num_experts), generator=gen, dtype=torch.int64).to(dtype)
        raw[0, :] = 1.0
        if num_tokens > 2:
            raw[1, :] = float("nan")
            raw[2, :] = float("inf")
    elif mode == "nan_inf":
        raw = torch.randn((num_tokens, num_experts), generator=gen, dtype=torch.float32).to(dtype)
        if num_tokens >= 4:
            raw[1, :] = float("nan")
            raw[2, :] = float("inf")
            raw[3, :] = float("nan")
    elif mode == "negative_logits":
        raw = (torch.randn((num_tokens, num_experts), generator=gen, dtype=torch.float32) - 6.0).to(dtype)
    else:
        raw = torch.randn((num_tokens, num_experts), generator=gen, dtype=torch.float32).to(dtype)

    if row_stride > num_experts:
        storage = torch.full((num_tokens, row_stride), 1e4, dtype=dtype)
        storage[:, :num_experts] = raw
        gating = storage.cuda()[:, :num_experts]
    else:
        gating = raw.cuda()

    bias_mode = spec.get("bias_mode", "none")
    if bias_mode == "negative":
        bias_seed = int(spec["seed"]) + 99991 if seed_override is not None else seed + 7919
        gen_b = torch.Generator(device="cpu").manual_seed(bias_seed)
        bias = (torch.randn((num_experts,), generator=gen_b, dtype=torch.float32) * 2.0 - 8.0).cuda()
    elif bias_mode == "zero":
        bias = torch.zeros((num_experts,), dtype=torch.float32).cuda()
    else:
        bias = None

    if spec.get("use_is_padding", False):
        is_padding = ((torch.arange(num_tokens) % 5) == 4).cuda()
    else:
        is_padding = None

    return gating, bias, is_padding


class _PristineVllmFinder(importlib.abc.MetaPathFinder):
    """Resolve `vllm` and `vllm.*` exclusively from the root-owned pristine Base tree."""

    def __init__(self, pristine_root: Path) -> None:
        self._root = pristine_root.resolve()
        self._finder = importlib.machinery.PathFinder()

    def find_spec(self, fullname: str, path=None, target=None):
        if fullname == "vllm" or fullname.startswith("vllm."):
            if path is None:
                search = [str(self._root)]
            else:
                search = [
                    p for p in path
                    if Path(p).resolve().is_relative_to(self._root)
                ]
                if not search:
                    return None
            return self._finder.find_spec(fullname, search, target)
        return None


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--output-fd", required=True, type=int)
    args = parser.parse_args(argv)

    if os.getuid() == 0 or os.geteuid() == 0:
        raise RuntimeError("worker must never run as root")

    inp = json.loads(args.input.read_text(encoding="utf-8"))
    run_nonce = str(inp["run_nonce"])
    staged_so = Path(inp["staged_so_path"])
    expected_sha = str(inp["staged_so_sha256"])
    pristine_root = Path(inp["pristine_vllm_root"]).resolve()

    actual_sha = hashlib.sha256(staged_so.read_bytes()).hexdigest()
    if actual_sha != expected_sha:
        raise RuntimeError(f"staged native library sha mismatch: {actual_sha} != {expected_sha}")

    # Load ONLY the root-staged freshly compiled candidate native extension,
    # and pin sys.modules["vllm._moe_C_stable_libtorch"] to prevent duplicate registration.
    _ORIG_LOAD_LIBRARY(str(staged_so))
    _stub_moe_mod = types.ModuleType("vllm._moe_C_stable_libtorch")
    _stub_moe_mod.__file__ = str(staged_so)
    sys.modules["vllm._moe_C_stable_libtorch"] = _stub_moe_mod
    moe_ops = getattr(torch.ops, "_moe_C")

    # Strip /workspace/vllm and candidate paths from sys.path and resolve `vllm.*`
    # exclusively from the root-owned pristine Base Python tree (zero untrusted Python).
    sys.path[:] = [
        p for p in sys.path
        if not p.startswith("/workspace") and p != str(pristine_root)
    ]
    sys.meta_path.insert(0, _PristineVllmFinder(pristine_root))

    vllm_mod = importlib.import_module("vllm")
    vllm_file = Path(vllm_mod.__file__).resolve()
    if not vllm_file.is_relative_to(pristine_root):
        raise RuntimeError(f"vllm resolved outside pristine base tree: {vllm_file}")

    custom_ops = importlib.import_module("vllm._custom_ops")
    router_mod = importlib.import_module("vllm.model_executor.layers.fused_moe.router.fused_topk_router")
    bias_router_mod = importlib.import_module("vllm.model_executor.layers.fused_moe.router.fused_topk_bias_router")
    fused_topk_fn = router_mod.fused_topk
    fused_topk_bias_fn = bias_router_mod.fused_topk_bias

    # -----------------------------------------------------------------------
    # 1. Gate D: First-call fresh-shape workspace allocation measurement.
    #    Run BEFORE correctness/benchmarks on never-before-seen shapes (M=16384)
    #    after one tiny unrelated E=8 context-init call so neither persistent
    #    torch buffers nor raw cudaMalloc workspaces escape detection.
    # -----------------------------------------------------------------------
    _init_g = torch.randn((1, 8), dtype=torch.bfloat16, device="cuda")
    _init_w = torch.empty((1, 2), dtype=torch.float32, device="cuda")
    _init_i = torch.empty((1, 2), dtype=torch.int32, device="cuda")
    _init_t = torch.empty((1, 2), dtype=torch.int32, device="cuda")
    moe_ops.topk_softmax(_init_w, _init_i, _init_t, _init_g, True, None, None)
    _ORIG_CUDA_SYNC()
    del _init_g, _init_w, _init_i, _init_t
    _ORIG_CUDA_EMPTY_CACHE()

    workspace_obs: dict[str, dict] = {}
    for spec in inp["workspace_cases"]:
        gating, bias, _ = _build_inputs(spec)
        num_tokens = int(spec["num_tokens"])
        topk = int(spec["topk"])
        renormalize = bool(spec["renormalize"])
        scoring = spec["scoring_func"]
        scale = float(spec.get("routed_scaling_factor", 1.0))

        topk_weights = torch.full((num_tokens, topk), -999.0, dtype=torch.float32, device="cuda")
        topk_ids = torch.full((num_tokens, topk), -999, dtype=torch.int32, device="cuda")
        token_expert_indices = torch.full((num_tokens, topk), -999, dtype=torch.int32, device="cuda")

        _ORIG_CUDA_SYNC()
        _ORIG_CUDA_EMPTY_CACHE()
        _ORIG_CUDA_RESET_PEAK()
        alloc_before = int(_ORIG_CUDA_MEM_ALLOC())
        free_before, _ = _ORIG_CUDA_MEM_INFO(0)

        # FIRST-EVER call on this fresh shape (zero prior warmup on this shape!)
        if scoring == "softmax":
            moe_ops.topk_softmax(topk_weights, topk_ids, token_expert_indices, gating, renormalize, bias, None)
        else:
            moe_ops.topk_sigmoid(topk_weights, topk_ids, token_expert_indices, gating, renormalize, bias, scale, None)
        _ORIG_CUDA_SYNC()

        peak_after = int(_ORIG_CUDA_MAX_MEM())
        alloc_after = int(_ORIG_CUDA_MEM_ALLOC())
        free_after, _ = _ORIG_CUDA_MEM_INFO(0)

        _check_real_cuda_tensor(topk_weights, f"{spec['id']}.ws_weights")
        _check_real_cuda_tensor(topk_ids, f"{spec['id']}.ws_ids")

        check_rows = [int(r) for r in spec["check_rows"]]
        row_idx = torch.tensor(check_rows, dtype=torch.long, device="cuda")
        workspace_obs[spec["id"]] = {
            "torch_peak_delta": max(0, peak_after - alloc_before),
            "torch_alloc_delta": max(0, alloc_after - alloc_before),
            "driver_mem_delta": max(0, int(free_before) - int(free_after)),
            "weights_f32_b64": _encode_tensor_f32(topk_weights.index_select(0, row_idx)),
            "ids_i64_b64": _encode_tensor_i64(topk_ids.index_select(0, row_idx).to(torch.int64)),
            "exact_tensor_type": True,
        }
        del gating, bias, topk_weights, topk_ids, token_expert_indices, row_idx
        _ORIG_CUDA_EMPTY_CACHE()

    # -----------------------------------------------------------------------
    # 2. Direct C++ op + vllm._custom_ops correctness cases
    # -----------------------------------------------------------------------
    correctness_obs: dict[str, dict] = {}
    for spec in inp["correctness_cases"]:
        gating, bias, is_padding = _build_inputs(spec)
        num_tokens = int(spec["num_tokens"])
        topk = int(spec["topk"])
        renormalize = bool(spec["renormalize"])
        scoring = spec["scoring_func"]
        ind_dtype = IND_DTYPE_MAP[spec.get("indices_dtype", "int32")]
        scale = float(spec.get("routed_scaling_factor", 1.0))

        topk_weights = torch.full((num_tokens, topk), -999.0, dtype=torch.float32, device="cuda")
        topk_ids = torch.full((num_tokens, topk), 0, dtype=ind_dtype, device="cuda")
        token_expert_indices = torch.full((num_tokens, topk), -999, dtype=torch.int32, device="cuda")

        if scoring == "softmax":
            custom_ops.topk_softmax(
                topk_weights, topk_ids, token_expert_indices,
                gating, renormalize, bias, is_padding,
            )
        else:
            custom_ops.topk_sigmoid(
                topk_weights, topk_ids, token_expert_indices,
                gating, renormalize, bias, scale, is_padding,
            )
        _ORIG_CUDA_SYNC()
        _check_real_cuda_tensor(topk_weights, f"{spec['id']}.weights")
        _check_real_cuda_tensor(topk_ids, f"{spec['id']}.ids")
        _check_real_cuda_tensor(token_expert_indices, f"{spec['id']}.tei")

        ids_i64 = topk_ids.to(torch.int64)
        correctness_obs[spec["id"]] = {
            "weights_f32_b64": _encode_tensor_f32(topk_weights),
            "ids_i64_b64": _encode_tensor_i64(ids_i64),
            "tei_i64_b64": _encode_tensor_i64(token_expert_indices),
            "exact_tensor_type": True,
        }

    # -----------------------------------------------------------------------
    # 3. High-level router E2E cases (fused_topk & fused_topk_bias)
    # -----------------------------------------------------------------------
    router_e2e_obs: dict[str, dict] = {}
    for spec in inp["router_e2e_cases"]:
        gating, bias, _ = _build_inputs(spec)
        num_tokens = int(spec["num_tokens"])
        topk = int(spec["topk"])
        renormalize = bool(spec["renormalize"])
        scoring = spec["scoring_func"]
        dtype = DTYPE_MAP[spec["dtype"]]
        hidden_states = torch.empty((num_tokens, 64), dtype=dtype, device="cuda")

        if bias is not None:
            w, ids = fused_topk_bias_fn(
                hidden_states=hidden_states,
                gating_output=gating,
                e_score_correction_bias=bias,
                topk=topk,
                renormalize=renormalize,
                scoring_func=scoring,
            )
        else:
            w, ids, _ = fused_topk_fn(
                hidden_states=hidden_states,
                gating_output=gating,
                topk=topk,
                renormalize=renormalize,
                scoring_func=scoring,
            )
        _ORIG_CUDA_SYNC()
        _check_real_cuda_tensor(w, f"{spec['id']}.router_weights")
        _check_real_cuda_tensor(ids, f"{spec['id']}.router_ids")
        router_e2e_obs[spec["id"]] = {
            "weights_f32_b64": _encode_tensor_f32(w),
            "ids_i64_b64": _encode_tensor_i64(ids.to(torch.int64)),
            "exact_tensor_type": True,
        }

    # -----------------------------------------------------------------------
    # 4. Timed multi-buffer CUDA-graph benchmark + full-bank output verification
    #    Every captured call operates on a distinct randomized input tensor and
    #    distinct output buffers; EVERY buffer is checked across ALL rows.
    # -----------------------------------------------------------------------
    warmup = int(inp["warmup_replays"])
    timed = int(inp["timed_replays"])

    def _run_timed_case(spec: dict) -> dict:
        num_bufs = int(spec["num_buffers"])
        num_tokens = int(spec["num_tokens"])
        num_experts = int(spec["num_experts"])
        topk = int(spec["topk"])
        renormalize = bool(spec["renormalize"])
        scoring = spec["scoring_func"]
        scale = float(spec.get("routed_scaling_factor", 1.0))
        base_seed = int(spec["seed"])

        gating_bank: list[torch.Tensor] = []
        bias: torch.Tensor | None = None
        for b in range(num_bufs):
            g, b_t, _ = _build_inputs(spec, seed_override=base_seed + b * 1009)
            gating_bank.append(g)
            if b == 0:
                bias = b_t

        w_bank = [torch.full((num_tokens, topk), -999.0, dtype=torch.float32, device="cuda") for _ in range(num_bufs)]
        i_bank = [torch.full((num_tokens, topk), -999, dtype=torch.int32, device="cuda") for _ in range(num_bufs)]
        t_bank = [torch.full((num_tokens, topk), -999, dtype=torch.int32, device="cuda") for _ in range(num_bufs)]

        if scoring == "softmax":
            def run_buf(b: int) -> None:
                moe_ops.topk_softmax(
                    w_bank[b], i_bank[b], t_bank[b],
                    gating_bank[b], renormalize, bias, None,
                )
        else:
            def run_buf(b: int) -> None:
                moe_ops.topk_sigmoid(
                    w_bank[b], i_bank[b], t_bank[b],
                    gating_bank[b], renormalize, bias, scale, None,
                )

        stream = _ORIG_CUDA_STREAM()
        with torch.cuda.stream(stream):
            for b in range(min(3, num_bufs)):
                run_buf(b)
        _ORIG_CUDA_SYNC()

        graph = _ORIG_CUDA_GRAPH()
        with torch.cuda.graph(graph, stream=stream):
            for b in range(num_bufs):
                run_buf(b)
        _ORIG_CUDA_SYNC()

        for _ in range(warmup):
            graph.replay()
        _ORIG_CUDA_SYNC()

        # Re-poison ALL distinct output buffers right before timed replays so
        # every single captured launch MUST actually write its distinct output.
        for b in range(num_bufs):
            w_bank[b].fill_(-999.0)
            i_bank[b].fill_(-999)
            t_bank[b].fill_(-999)
        _ORIG_CUDA_SYNC()

        times_ms: list[float] = []
        for _ in range(timed):
            s = _ORIG_CUDA_EVENT(enable_timing=True)
            e = _ORIG_CUDA_EVENT(enable_timing=True)
            s.record()
            graph.replay()
            e.record()
            _ORIG_CUDA_SYNC()
            times_ms.append(float(s.elapsed_time(e)))

        median_us = float(statistics.median(times_ms) * 1000.0 / num_bufs)

        # Verify EVERY distinct buffer (parent-chosen random row indices +
        # full-row parent-seeded weighted projections across ALL M rows).
        proj_seed = int(spec["proj_seed"])
        gen_p = torch.Generator(device="cpu").manual_seed(proj_seed)
        proj_w = torch.randn((num_tokens, topk), generator=gen_p, dtype=torch.float32).cuda()
        proj_i = torch.randn((num_tokens, topk), generator=gen_p, dtype=torch.float32).cuda()

        buf_checks: list[dict] = []
        per_buf_rows: list[list[int]] = spec["check_rows_per_buf"]
        for b in range(num_bufs):
            _check_real_cuda_tensor(w_bank[b], f"{spec['id']}.buf{b}.weights")
            _check_real_cuda_tensor(i_bank[b], f"{spec['id']}.buf{b}.ids")
            rows = per_buf_rows[b]
            row_idx = torch.tensor(rows, dtype=torch.long, device="cuda")
            w_sel = w_bank[b].index_select(0, row_idx)
            i_sel = i_bank[b].index_select(0, row_idx).to(torch.int64)
            nonfinite = int((~torch.isfinite(w_bank[b])).sum().item())
            oob = int(((i_bank[b] < 0) | (i_bank[b] >= num_experts)).sum().item())
            dot_w = float((w_bank[b].to(torch.float64) * proj_w.to(torch.float64)).sum().item())
            dot_i = float((i_bank[b].to(torch.float64) * proj_i.to(torch.float64)).sum().item())
            buf_checks.append({
                "buf_idx": b,
                "weights_f32_b64": _encode_tensor_f32(w_sel),
                "ids_i64_b64": _encode_tensor_i64(i_sel),
                "nonfinite_count": nonfinite,
                "oob_count": oob,
                "dot_w": dot_w,
                "dot_i": dot_i,
            })

        return {
            "median_us": median_us,
            "samples_ms": times_ms,
            "num_buffers": num_bufs,
            "buf_checks": buf_checks,
            "exact_tensor_type": True,
        }

    timed_bench_obs: dict[str, dict] = {}
    for spec in inp["bench_cases"]:
        timed_bench_obs[spec["id"]] = _run_timed_case(spec)

    pow2_reg_obs: dict[str, dict] = {}
    for spec in inp["pow2_regression_cases"]:
        pow2_reg_obs[spec["id"]] = _run_timed_case(spec)

    payload = {
        "run_nonce": run_nonce,
        "worker_uid": os.getuid(),
        "staged_so_sha256": actual_sha,
        "vllm_file": str(vllm_file),
        "workspace_mem": workspace_obs,
        "correctness": correctness_obs,
        "router_e2e": router_e2e_obs,
        "timed_bench": timed_bench_obs,
        "pow2_regression": pow2_reg_obs,
    }
    write_observation_fd(args.output_fd, payload)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
