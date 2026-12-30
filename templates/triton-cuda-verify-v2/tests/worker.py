#!/usr/bin/env python3
"""Unprivileged observation-only Triton / CUDA kernel worker.

Returns raw folded FP32 output bytes ONLY; contains zero reference checks or
self-reported timing/bandwidth metrics. Every kernel repeat advances a
sequential data dependency with fresh parent-supplied `(scale, bias)` inputs
and folds its output into the returned accumulator so memoization or skipping
any repeat fails parent verification.
"""

from __future__ import annotations

import argparse
import base64
import os
from pathlib import Path
import sys
from typing import Any

STAGE_DIR = Path(__file__).resolve().parent
if str(STAGE_DIR) not in sys.path:
    sys.path.insert(0, str(STAGE_DIR))

import ipc_harness  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Triton/CUDA kernel observation worker")
    parser.add_argument("--cmd-fd", type=int, required=True)
    parser.add_argument("--obs-fd", type=int, required=True)
    args = parser.parse_args(argv)

    scratch_root = Path(os.environ.get("TMPDIR", "/tmp"))
    os.environ["TRITON_CACHE_DIR"] = str(scratch_root / "triton_cache")
    os.environ["TORCHINDUCTOR_CACHE_DIR"] = str(scratch_root / "inductor_cache")

    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU required")

    l2_flush_buf = torch.empty(64 * 1024 * 1024 // 4, dtype=torch.int32, device="cuda")

    def handle_init(_payload: dict[str, Any]) -> dict[str, Any]:
        return {"device_name": torch.cuda.get_device_name(0)}

    def handle_round(round_index: int, payload: dict[str, Any]) -> dict[str, Any]:
        rows = int(payload["rows"])
        cols = int(payload["cols"])
        repeat_scales = [float(v) for v in payload.get("repeat_scales", [1.0])]
        repeat_biases = [float(v) for v in payload.get("repeat_biases", [0.0])]
        repeat_weights = [float(v) for v in payload.get("repeat_weights", [1.0])]
        if not (len(repeat_scales) == len(repeat_biases) == len(repeat_weights) >= 1):
            raise ValueError("mismatched repeat perturbation lengths")
        flush_l2 = bool(payload.get("flush_l2", True))

        raw_in = base64.b64decode(str(payload["input_f32_b64"]).encode("ascii"), validate=True)
        x_fp32 = torch.frombuffer(bytearray(raw_in), dtype=torch.float32).clone().view(rows, cols)
        x0 = x_fp32.to(device="cuda", dtype=torch.float16)

        # Flush L2 once before entering the chained kernel loop (outside per-repeat bytes).
        if flush_l2:
            l2_flush_buf.zero_()

        cur = x0
        acc = torch.zeros((rows, cols), device="cuda", dtype=torch.float32)
        inv_n = 1.0 / len(repeat_scales)

        torch.cuda.synchronize()
        for scale, bias, weight in zip(repeat_scales, repeat_biases, repeat_weights):
            x_in = (cur * scale + bias).to(dtype=torch.float16)
            # Replace with candidate Triton/CUDA kernel invocation in concrete tasks.
            out = torch.nn.functional.silu(x_in)
            acc = acc + out.to(dtype=torch.float32) * (weight * inv_n)
            cur = (0.5 * out + 0.5 * x0).to(dtype=torch.float16)
        torch.cuda.synchronize()

        out_bytes = acc.detach().to(device="cpu", dtype=torch.float32).contiguous().numpy().tobytes()
        return {
            "round_index": round_index,
            "output_f32_b64": base64.b64encode(out_bytes).decode("ascii"),
        }

    ipc_harness.worker_commit_then_reveal_loop(
        args.cmd_fd,
        args.obs_fd,
        handle_round,
        init_handler=handle_init,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
