#!/usr/bin/env python3
"""Trusted GPU baseline & hardware roofline probe (zero candidate imports).

Runs ONLY against the immutable /opt/vllm-trusted/base_moe_C.abi3.so built from
the unmodified upstream Base commit. Used by verify_parent.py for:
  1. Uncontended pre/post hardware roofline drift gating (<= 5% on both BW and kernel probes).
  2. Live on-device Base latency, power-of-2 fused roofline latency, and
     power-of-2 regression baseline using the exact same multi-buffer CUDA-graph
     protocol and true median statistic as the candidate worker.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import statistics
import sys

if not (sys.flags.isolated and sys.flags.no_site):
    raise RuntimeError("trusted_base_probe.py must run under python3 -I -S")
if any(p == "/workspace/vllm" or p.startswith("/workspace/") for p in sys.path):
    raise RuntimeError(f"untrusted workspace path leaked into sys.path: {sys.path}")

import torch

_ORIG_CUDA_EVENT = torch.cuda.Event
_ORIG_CUDA_SYNC = torch.cuda.synchronize
_ORIG_CUDA_GRAPH = torch.cuda.CUDAGraph
_ORIG_CUDA_STREAM = torch.cuda.Stream

DTYPE_MAP = {
    "float32": torch.float32,
    "bfloat16": torch.bfloat16,
    "float16": torch.float16,
}


def make_gating_bank(spec: dict) -> tuple[list[torch.Tensor], torch.Tensor | None]:
    num_bufs = int(spec["num_buffers"])
    num_tokens = int(spec["num_tokens"])
    num_experts = int(spec["num_experts"])
    row_stride = int(spec["row_stride"])
    dtype = DTYPE_MAP[spec["dtype"]]
    base_seed = int(spec["seed"])

    bank: list[torch.Tensor] = []
    for b in range(num_bufs):
        gen = torch.Generator(device="cpu").manual_seed(base_seed + b * 1009)
        raw = torch.randn((num_tokens, num_experts), generator=gen, dtype=torch.float32).to(dtype)
        if row_stride > num_experts:
            storage = torch.full((num_tokens, row_stride), 1e4, dtype=dtype)
            storage[:, :num_experts] = raw
            gating = storage.cuda()[:, :num_experts]
        else:
            gating = raw.cuda()
        bank.append(gating)

    bias_mode = spec.get("bias_mode", "none")
    if bias_mode == "negative":
        gen_b = torch.Generator(device="cpu").manual_seed(base_seed + 99991)
        bias = (torch.randn((num_experts,), generator=gen_b, dtype=torch.float32) * 2.0 - 8.0).cuda()
    elif bias_mode == "zero":
        bias = torch.zeros((num_experts,), dtype=torch.float32).cuda()
    else:
        bias = None
    return bank, bias


def bench_graph_case(spec: dict, warmup_replays: int, timed_replays: int) -> float:
    gating_bank, bias = make_gating_bank(spec)
    num_bufs = len(gating_bank)
    num_tokens = int(spec["num_tokens"])
    topk = int(spec["topk"])
    renormalize = bool(spec["renormalize"])
    scoring = spec["scoring_func"]
    scale = float(spec.get("routed_scaling_factor", 1.0))

    w_bank = [torch.empty((num_tokens, topk), dtype=torch.float32, device="cuda") for _ in range(num_bufs)]
    i_bank = [torch.empty((num_tokens, topk), dtype=torch.int32, device="cuda") for _ in range(num_bufs)]
    t_bank = [torch.empty((num_tokens, topk), dtype=torch.int32, device="cuda") for _ in range(num_bufs)]

    moe_ops = getattr(torch.ops, "_moe_C")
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

    for _ in range(warmup_replays):
        graph.replay()
    _ORIG_CUDA_SYNC()

    times_ms: list[float] = []
    for _ in range(timed_replays):
        start = _ORIG_CUDA_EVENT(enable_timing=True)
        end = _ORIG_CUDA_EVENT(enable_timing=True)
        start.record()
        graph.replay()
        end.record()
        _ORIG_CUDA_SYNC()
        times_ms.append(float(start.elapsed_time(end)))

    return float(statistics.median(times_ms) * 1000.0 / num_bufs)


def run_hw_roofline_probe() -> dict[str, float]:
    """Deterministic uncontended GPU memory-bandwidth & fused-kernel probe."""
    src = torch.randn((16 * 1024 * 1024,), dtype=torch.float32, device="cuda")
    dst = torch.empty_like(src)
    stream = _ORIG_CUDA_STREAM()
    with torch.cuda.stream(stream):
        dst.copy_(src)
    _ORIG_CUDA_SYNC()

    g = _ORIG_CUDA_GRAPH()
    reps = 30
    with torch.cuda.graph(g, stream=stream):
        for _ in range(reps):
            dst.copy_(src)
    _ORIG_CUDA_SYNC()

    for _ in range(5):
        g.replay()
    _ORIG_CUDA_SYNC()

    bw_samples_ms: list[float] = []
    for _ in range(15):
        s = _ORIG_CUDA_EVENT(enable_timing=True)
        e = _ORIG_CUDA_EVENT(enable_timing=True)
        s.record()
        g.replay()
        e.record()
        _ORIG_CUDA_SYNC()
        bw_samples_ms.append(float(s.elapsed_time(e)))
    bw_us = float(statistics.median(bw_samples_ms) * 1000.0 / reps)

    probe_spec = {
        "seed": 20261204,
        "num_buffers": 16,
        "num_tokens": 8192,
        "num_experts": 256,
        "row_stride": 256,
        "topk": 8,
        "renormalize": True,
        "scoring_func": "softmax",
        "dtype": "bfloat16",
        "bias_mode": "none",
        "routed_scaling_factor": 1.0,
    }
    kernel_us = bench_graph_case(probe_spec, warmup_replays=5, timed_replays=15)
    return {"bw_copy_us": bw_us, "fused_e256_us": kernel_us}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-so", required=True, type=Path)
    parser.add_argument("--mode", choices=("full", "probe_only"), required=True)
    parser.add_argument("--specs", type=Path, default=None)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args(argv)

    torch.ops.load_library(str(args.base_so))
    hw_probe = run_hw_roofline_probe()
    result: dict = {
        "device_name": torch.cuda.get_device_name(0),
        "compute_capability": list(torch.cuda.get_device_capability(0)),
        "hw_probe": hw_probe,
    }

    if args.mode == "full":
        assert args.specs is not None
        payload = json.loads(args.specs.read_text(encoding="utf-8"))
        warmup = int(payload["warmup_replays"])
        timed = int(payload["timed_replays"])

        base_times: dict[str, float] = {}
        for spec in payload["bench_cases"]:
            base_times[spec["id"]] = bench_graph_case(spec, warmup, timed)

        roof_times: dict[str, float] = {}
        for spec in payload["roofline_cases"]:
            roof_times[spec["id"]] = bench_graph_case(spec, warmup, timed)

        pow2_times: dict[str, float] = {}
        for spec in payload["pow2_regression_cases"]:
            pow2_times[spec["id"]] = bench_graph_case(spec, warmup, timed)

        result["base_times_us"] = base_times
        result["roofline_times_us"] = roof_times
        result["pow2_times_us"] = pow2_times

    args.out.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
