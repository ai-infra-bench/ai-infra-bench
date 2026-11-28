#!/usr/bin/env python3
"""CPU-cache benchmark worker; emits one JSON document, never a reward.

Run separately for base/candidate with PYTHONPATH=<source-root>/python. The
privileged parent must reconstruct base from immutable /opt/sglang-base.tar
(or a root-owned frozen git bundle), use root-owned tests, and run workers as
nobody in a neutral cwd with a clean environment and a separate writable HOME
(Torch creates import-time caches). Never import candidate code
into the baseline worker or the stdlib-only comparison process. Worker identity
fields are completeness checks, not an attestation against hostile Python.

Draft calibration only: Linux ARM64, four CPU quota, one Torch thread. These
measurements say nothing about model generation or GPU performance.
"""
from __future__ import annotations

import argparse
from array import array
import contextlib
import gc
import json
import os
from pathlib import Path
import sys
import time

LENGTHS = (8192, 131072)
PAGES = (1, 16)
OPERATIONS = ("match", "touch")
ROUNDS = 9
CALLS = 100
WARMUP = 32
TURNS = 128
SCHEMA = "sglang_prefix_performance.v1"


def workload(length, page, operation):
    import torch
    from sglang.srt.mem_cache.base_prefix_cache import InsertParams, MatchPrefixParams
    from sglang.srt.mem_cache.radix_cache import RadixCache, RadixKey

    cache = RadixCache.create_simulated(page_size=page)
    tokens = array("q", range(length))
    slots = torch.arange(length, dtype=torch.int64)
    stride = length // TURNS
    for end in range(stride, length + 1, stride):
        cache.insert(InsertParams(key=RadixKey(tokens[:end]), value=slots[:end]))
    params = MatchPrefixParams(key=RadixKey(array("q", tokens)))

    def check():
        result = cache.match_prefix(params)
        if result.device_prefix_len != length:
            raise AssertionError("full-hit prefix length changed")
        if not torch.equal(cache.path_device_indices(result.last_device_node), slots):
            raise AssertionError("full-hit KV indices changed")

    check()
    if operation == "match":
        call = lambda: cache.match_prefix(params)
    elif operation == "touch":
        call = lambda: cache.touch_prefix(params.key)
    else:
        raise ValueError(operation)
    return call, check


def measure_pair(page, operation):
    """Alternate short/long order; keep setup/checking outside both clocks."""
    workloads = [workload(length, page, operation) for length in LENGTHS]
    for call, _ in workloads:
        for _ in range(WARMUP):
            call()
    gc.collect()
    samples = [[], []]
    for round_index in range(ROUNDS):
        order = (0, 1) if round_index % 2 == 0 else (1, 0)
        for position, index in enumerate(order):
            call, check = workloads[index]
            wall_start = time.perf_counter_ns()
            cpu_start = time.thread_time_ns()
            for _ in range(CALLS):
                call()
            cpu_ns = time.thread_time_ns() - cpu_start
            wall_ns = time.perf_counter_ns() - wall_start
            samples[index].append({
                "round": round_index,
                "position": position,
                "thread_cpu_ns": cpu_ns,
                "wall_ns": wall_ns,
            })
            check()
    return [
        {"key": f"{operation}/page={page}/tokens={length}",
         "operation": operation, "page_size": page, "tokens": length,
         "matched_tokens": length, "samples": values}
        for length, values in zip(LENGTHS, samples)
    ]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--identity", choices=("base", "candidate"), required=True)
    parser.add_argument("--source-root", type=Path, required=True)
    args = parser.parse_args()
    source_root = args.source_root.resolve(strict=True)
    # Keep dependency diagnostics off the single-document JSON channel.
    with contextlib.redirect_stdout(sys.stderr):
        import torch
        import sglang.srt.mem_cache.radix_cache as radix_module

        expected = source_root / "python/sglang/srt/mem_cache/radix_cache.py"
        if Path(radix_module.__file__).resolve() != expected:
            raise RuntimeError(f"unexpected cache source: {radix_module.__file__}")
        torch.set_num_threads(1)
        cases = [case for page in PAGES for op in OPERATIONS
                 for case in measure_pair(page, op)]
    print(json.dumps({
        "schema": SCHEMA,
        "worker_identity": args.identity,
        "source_root": str(source_root),
        "pid": os.getpid(), "uid": os.getuid(),
        "torch_threads": 1, "turn_boundaries": TURNS,
        "warmup_calls": WARMUP, "rounds": ROUNDS, "calls_per_round": CALLS,
        "timing_unit": "ns_per_batch", "cases": cases,
    }, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
