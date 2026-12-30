#!/usr/bin/env python3
"""Unprivileged observation-only GPU worker for Verify v2 commit-then-reveal."""

from __future__ import annotations

import argparse
import hashlib
import os
from pathlib import Path
import sys
from typing import Any

TESTS_DIR = Path(__file__).resolve().parent
REPO_ROOT = TESTS_DIR.parents[2] if len(TESTS_DIR.parents) >= 3 else TESTS_DIR
for extra in (TESTS_DIR, REPO_ROOT / "templates" / "verify-v2"):
    if extra.is_dir() and str(extra) not in sys.path:
        sys.path.insert(0, str(extra))

import ipc_harness  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Python GPU observation worker")
    parser.add_argument("--cmd-fd", type=int, required=True)
    parser.add_argument("--obs-fd", type=int, required=True)
    parser.add_argument("--spec-fd", type=int, default=-1)
    args = parser.parse_args(argv)

    import torch  # Imported after closure-sealed bootstrap scrubbed __main__.__dict__

    if args.spec_fd >= 0:
        os.lseek(args.spec_fd, 0, os.SEEK_SET)
        _spec_bytes = os.read(args.spec_fd, 65536)
        os.close(args.spec_fd)

    def handle_init(_payload: dict[str, Any]) -> dict[str, Any]:
        return {
            "cuda_available": bool(torch.cuda.is_available()),
            "device_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        }

    def handle_round(round_index: int, payload: dict[str, Any]) -> dict[str, Any]:
        seed = int(payload["seed"])
        size = int(payload["size"])
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        gen = torch.Generator(device="cpu").manual_seed(seed)
        x = torch.randn(size, generator=gen, dtype=torch.float32).to(device)
        # Replace with candidate public API invocation in concrete tasks.
        out = torch.nn.functional.silu(x)
        if device.type == "cuda":
            torch.cuda.synchronize()
        out_cpu = out.detach().to("cpu").contiguous()
        digest = hashlib.sha256(out_cpu.numpy().tobytes()).hexdigest()
        return {
            "round_index": round_index,
            "device_type": device.type,
            "cuda_available": bool(torch.cuda.is_available()),
            "output_ok": bool(torch.isfinite(out_cpu).all().item()),
            "output_sha256": digest,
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
