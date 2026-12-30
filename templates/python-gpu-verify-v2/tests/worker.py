#!/usr/bin/env python3
"""Unprivileged observation-only GPU worker for Verify v2 sequential reveal.

Returns raw float32 output bytes ONLY; contains zero reference checks or
scoring logic.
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
    parser = argparse.ArgumentParser(description="Python GPU observation worker")
    parser.add_argument("--cmd-fd", type=int, required=True)
    parser.add_argument("--obs-fd", type=int, required=True)
    parser.add_argument("--spec-fd", type=int, default=-1)
    args = parser.parse_args(argv)

    import torch

    if args.spec_fd >= 0:
        os.lseek(args.spec_fd, 0, os.SEEK_SET)
        _spec_bytes = os.read(args.spec_fd, 65536)
        os.close(args.spec_fd)

    def handle_init(_payload: dict[str, Any]) -> dict[str, Any]:
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA GPU required")
        return {"device_name": torch.cuda.get_device_name(0)}

    def handle_round(round_index: int, payload: dict[str, Any]) -> dict[str, Any]:
        elements = int(payload["elements"])
        raw_in = base64.b64decode(str(payload["input_f32_b64"]).encode("ascii"), validate=True)
        x_cpu = torch.frombuffer(bytearray(raw_in), dtype=torch.float32).clone()
        if x_cpu.numel() != elements:
            raise ValueError("input length mismatch")
        x = x_cpu.to(device="cuda", dtype=torch.float32)
        # Replace with candidate public API invocation in concrete tasks.
        out = torch.nn.functional.silu(x)
        torch.cuda.synchronize()
        out_bytes = out.detach().to(device="cpu", dtype=torch.float32).contiguous().numpy().tobytes()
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
