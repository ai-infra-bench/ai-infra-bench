#!/usr/bin/env python3
"""Production SGLang serving launcher reading ops/serving_config.json."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys


def build_launch_cmd(config: dict, args: argparse.Namespace) -> list[str]:
    model_path = args.model_path or config.get("model_path", "/opt/models/qwen2-serving-tiny")
    max_total_tokens = (
        args.max_total_tokens
        if args.max_total_tokens is not None
        else config.get("max_total_tokens", 8192)
    )
    cmd = [
        sys.executable,
        "-m",
        "sglang.launch_server",
        "--model-path",
        str(model_path),
        "--host",
        str(args.host),
        "--port",
        str(args.port),
        "--log-level",
        str(args.log_level),
        "--max-total-tokens",
        str(max_total_tokens),
    ]
    flag_map = {
        "attention_backend": "--attention-backend",
        "chunked_prefill_size": "--chunked-prefill-size",
        "schedule_policy": "--schedule-policy",
        "radix_eviction_policy": "--radix-eviction-policy",
        "max_running_requests": "--max-running-requests",
        "mem_fraction_static": "--mem-fraction-static",
        "cuda_graph_max_bs": "--cuda-graph-max-bs",
        "schedule_conservativeness": "--schedule-conservativeness",
        "context_length": "--context-length",
        "page_size": "--page-size",
        "stream_interval": "--stream-interval",
        "model_impl": "--model-impl",
    }
    for key, cli_flag in flag_map.items():
        val = config.get(key)
        if val is not None:
            cmd.extend([cli_flag, str(val)])

    bool_flags = {
        "disable_cuda_graph": "--disable-cuda-graph",
        "disable_overlap_schedule": "--disable-overlap-schedule",
        "enable_mixed_chunk": "--enable-mixed-chunk",
        "enable_metrics": "--enable-metrics",
        "disable_radix_cache": "--disable-radix-cache",
        "enable_torch_compile": "--enable-torch-compile",
    }
    for key, cli_flag in bool_flags.items():
        if config.get(key):
            cmd.append(cli_flag)

    return cmd


def main() -> None:
    parser = argparse.ArgumentParser(description="Launch SGLang production serving instance.")
    parser.add_argument(
        "--config",
        type=Path,
        default=Path(__file__).resolve().parent / "serving_config.json",
    )
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=30000)
    parser.add_argument("--model-path", default=None)
    parser.add_argument("--max-total-tokens", type=int, default=None)
    parser.add_argument("--log-level", default="warning")
    args = parser.parse_args()

    config = json.loads(args.config.read_text(encoding="utf-8"))
    cmd = build_launch_cmd(config, args)
    os.execv(sys.executable, cmd)


if __name__ == "__main__":
    main()
