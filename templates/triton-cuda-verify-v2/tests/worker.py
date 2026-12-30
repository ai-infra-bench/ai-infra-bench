#!/usr/bin/env python3
"""Unprivileged observation-only Triton / CUDA kernel worker."""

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
    parser = argparse.ArgumentParser(description="Triton/CUDA kernel observation worker")
    parser.add_argument("--cmd-fd", type=int, required=True)
    parser.add_argument("--obs-fd", type=int, required=True)
    args = parser.parse_args(argv)

    # Isolate Triton/Inductor JIT caches inside worker-owned TMPDIR.
    scratch_root = Path(os.environ.get("TMPDIR", "/tmp"))
    os.environ["TRITON_CACHE_DIR"] = str(scratch_root / "triton_cache")
    os.environ["TORCHINDUCTOR_CACHE_DIR"] = str(scratch_root / "inductor_cache")

    import torch

    l2_flush_buf = (
        torch.empty(64 * 1024 * 1024 // 4, dtype=torch.int32, device="cuda")
        if torch.cuda.is_available()
        else None
    )

    def handle_init(_payload: dict[str, Any]) -> dict[str, Any]:
        return {
            "cuda_available": bool(torch.cuda.is_available()),
            "device_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        }

    def handle_round(round_index: int, payload: dict[str, Any]) -> dict[str, Any]:
        seed = int(payload["seed"])
        rows = int(payload["rows"])
        cols = int(payload["cols"])
        flush_l2 = bool(payload.get("flush_l2", True))

        if not torch.cuda.is_available():
            return {
                "round_index": round_index,
                "cuda_available": False,
                "device_type": "cpu",
                "allclose_fp32_ref": False,
                "non_aliased": False,
                "effective_gbps": 0.0,
                "output_sha256": "",
            }

        gen = torch.Generator(device="cpu").manual_seed(seed)
        x_fp32 = torch.randn((rows, cols), generator=gen, dtype=torch.float32)
        x = x_fp32.to(device="cuda", dtype=torch.float16)

        if flush_l2 and l2_flush_buf is not None:
            l2_flush_buf.zero_()

        start_ev = torch.cuda.Event(enable_timing=True)
        end_ev = torch.cuda.Event(enable_timing=True)
        torch.cuda.synchronize()
        start_ev.record()
        # Replace with candidate Triton/CUDA kernel call in concrete tasks.
        out = torch.nn.functional.silu(x)
        end_ev.record()
        torch.cuda.synchronize()

        elapsed_ms = max(float(start_ev.elapsed_time(end_ev)), 1e-6)
        bytes_moved = float(x.numel() * x.element_size() + out.numel() * out.element_size())
        effective_gbps = (bytes_moved / (elapsed_ms * 1e-3)) / 1e9

        # High-precision reference comparison + non-aliasing verification.
        ref = torch.nn.functional.silu(x_fp32)
        out_cpu = out.detach().to(device="cpu", dtype=torch.float32).contiguous()
        allclose_ok = bool(torch.allclose(out_cpu, ref, rtol=1e-2, atol=1e-2))
        non_aliased = out.data_ptr() != x.data_ptr()
        digest = hashlib.sha256(out_cpu.numpy().tobytes()).hexdigest()

        return {
            "round_index": round_index,
            "cuda_available": True,
            "device_type": "cuda",
            "elapsed_ms": elapsed_ms,
            "effective_gbps": effective_gbps,
            "allclose_fp32_ref": allclose_ok,
            "non_aliased": non_aliased,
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
