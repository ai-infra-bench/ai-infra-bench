#!/usr/bin/env python3
"""Measure real SGLang cache lookup boundaries; not a reward-producing verifier.

Run with the frozen checkout's python/ on PYTHONPATH. Output must be outside
this task directory. No model, generated text, or end-to-end speedup is claimed.
"""
from __future__ import annotations

import argparse
import gc
import json
import platform
import random
import statistics
import time
import tracemalloc
from array import array
from pathlib import Path

import torch
from sglang.srt.mem_cache.base_prefix_cache import InsertParams, MatchPrefixParams
from sglang.srt.mem_cache.radix_cache import RadixCache, RadixKey


def fixture(length: int, turns: int, page_size: int, miss: bool):
    cache = RadixCache.create_simulated(page_size=page_size)
    tokens = array("q", range(length))
    slots = torch.arange(length, dtype=torch.int64)
    stride = length // turns
    assert stride % page_size == 0
    # Incremental insertion creates boundaries through the actual cache API,
    # not direct writes into its private tree representation.
    for end in range(stride, length + 1, stride):
        cache.insert(InsertParams(key=RadixKey(tokens[:end]), value=slots[:end]))
    query = array("q", tokens)
    if miss:
        query[0] = -7
    expected = 0 if miss else length
    return cache, query, expected


def measure(length: int, turns: int, page_size: int, miss: bool, operation: str):
    cache, tokens, expected = fixture(length, turns, page_size, miss)
    params = MatchPrefixParams(key=RadixKey(tokens))

    def check():
        result = cache.match_prefix(params)
        if result.device_prefix_len != expected:
            raise AssertionError((result.device_prefix_len, expected))
        actual = cache.path_device_indices(result.last_device_node)
        if not torch.equal(actual, torch.arange(expected, dtype=torch.int64)):
            raise AssertionError("KV slot indices changed")

    check()
    call = (lambda: cache.match_prefix(params)) if operation == "match" else (
        lambda: cache.touch_prefix(params.key)
    )
    for _ in range(32):
        call()
    gc.collect()
    rounds = []
    for _ in range(9):
        start = time.thread_time_ns()
        for _ in range(100):
            call()
        rounds.append((time.thread_time_ns() - start) / 100)
    gc.collect()
    tracemalloc.start()
    before, _ = tracemalloc.get_traced_memory()
    tracemalloc.reset_peak()
    call()
    current, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    check()
    return {
        "operation": operation,
        "tokens": length,
        "turn_boundaries": turns,
        "page_size": page_size,
        "case": "first_page_miss" if miss else "full_hit",
        "matched_tokens": expected,
        "thread_cpu_ns_median": statistics.median(rounds),
        "thread_cpu_ns_rounds": rounds,
        "python_peak_extra_bytes": peak - before,
        "python_retained_extra_bytes": current - before,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--smoke", action="store_true", help="Run six representative cases")
    parser.add_argument("--scaling", action="store_true", help="Compare lengths at fixed depth")
    args = parser.parse_args()
    task_dir = Path(__file__).resolve().parents[2]
    if args.output.resolve().is_relative_to(task_dir):
        parser.error("output must be outside the release task")
    torch.set_num_threads(1)
    cases = [
        (length, turns, page, miss, operation)
        for length in (8192, 32768, 131072)
        for turns in (16, 64, 128)
        for page in (1, 16, 64)
        for miss in (False, True)
        for operation in ("match", "touch")
    ]
    if args.smoke:
        cases = [(n, d, 16, miss, "match")
                 for n, d in ((8192, 16), (131072, 128))
                 for miss in (False, True)] + [
                     (131072, 128, 16, miss, "touch") for miss in (False, True)
                 ]
    if args.scaling:
        cases = [(n, 128, page, False, op)
                 for n in (8192, 131072) for page in (1, 16, 64)
                 for op in ("match", "touch")]
    random.Random(20261128).shuffle(cases)
    results = []
    for case in cases:
        row = measure(*case)
        results.append(row)
        print(json.dumps(row), flush=True)
    payload = {
        "scope": "CPU cache API only; no HTTP, scheduling, prefill or decode measurement",
        "python": platform.python_version(),
        "platform": platform.platform(),
        "torch": torch.__version__,
        "warmup_calls": 32,
        "rounds": 9,
        "calls_per_round": 100,
        "results": results,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2) + "\n")


if __name__ == "__main__":
    main()
