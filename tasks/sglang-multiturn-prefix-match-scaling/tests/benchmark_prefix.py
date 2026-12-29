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
OPERATIONS = ("match", "insert")
ROUNDS = 9
CALLS = 100
WARMUP = 32
TURNS = 128
SCHEMA = "sglang_prefix_performance.v2"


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
    size = cache.total_size()

    def prepare_calls(count):
        # Construct distinct request objects before timing. The measured calls
        # exercise cache work, not repeated use of one mutable params wrapper.
        if operation == "match":
            return [MatchPrefixParams(key=RadixKey(array("q", tokens)))
                    for _ in range(count)]
        if operation == "insert":
            return [InsertParams(key=RadixKey(array("q", tokens)), value=slots)
                    for _ in range(count)]
        raise ValueError(operation)

    def call(params):
        if operation == "match":
            return cache.match_prefix(params)
        # Re-insertion itself is timed; result validation is deliberately not.
        return cache.insert(params)

    def check(results):
        if cache.total_size() != size:
            raise AssertionError("re-inserting a cached prompt changed the tree size")
        if operation == "insert":
            if any(result.prefix_len != length for result in results):
                raise AssertionError("re-insert did not reuse the cached prefix")
            params = MatchPrefixParams(key=RadixKey(array("q", tokens)))
            results = [cache.match_prefix(params)]
        for result in results:
            if not torch.equal(result.device_indices, slots):
                raise AssertionError("full-hit KV indices changed")

    return prepare_calls, call, check


def measure_pair(page, operation):
    """Alternate short/long order; keep setup/checking outside both clocks."""
    workloads = [workload(length, page, operation) for length in LENGTHS]
    for prepare_calls, call, _ in workloads:
        for params in prepare_calls(WARMUP):
            call(params)
    gc.collect()
    samples = [[], []]
    for round_index in range(ROUNDS):
        order = (0, 1) if round_index % 2 == 0 else (1, 0)
        for position, index in enumerate(order):
            prepare_calls, call, check = workloads[index]
            # Simulate arriving requests without holding 100 long inputs and
            # outputs live. Each call still receives a fresh request. Only
            # cache calls contribute to the 100-call sample on either clock.
            cpu_ns = wall_ns = 0
            group_size = 4
            for start in range(0, CALLS, group_size):
                group = prepare_calls(min(group_size, CALLS - start))
                wall_start = time.perf_counter_ns()
                cpu_start = time.thread_time_ns()
                results = [call(params) for params in group]
                cpu_end = time.thread_time_ns()
                wall_end = time.perf_counter_ns()
                cpu_ns += cpu_end - cpu_start
                wall_ns += wall_end - wall_start
                check(results)
                del results, group
            samples[index].append({
                "round": round_index,
                "position": position,
                "thread_cpu_ns": cpu_ns,
                "wall_ns": wall_ns,
            })
    return [
        {"key": f"{operation}/page={page}/tokens={length}",
         "operation": operation, "page_size": page, "tokens": length,
         "matched_tokens": length, "samples": values}
        for length, values in zip(LENGTHS, samples)
    ]


def mixed_round():
    import torch
    from sglang.srt.mem_cache.base_prefix_cache import InsertParams, MatchPrefixParams
    from sglang.srt.mem_cache.radix_cache import RadixCache, RadixKey

    cache = RadixCache.create_simulated(page_size=16)
    history = array('q', range(32768))
    slots = torch.arange(len(history))
    for end in range(512, len(history) + 1, 512):
        cache.insert(InsertParams(key=RadixKey(history[:end]), value=slots[:end]))

    def lookup(tokens):
        return MatchPrefixParams(key=RadixKey(tokens[:]))

    # Each fork lands inside a different segment. KV slots are allocated in
    # turn order, so a branch's suffix is not a contiguous slice of the pool.
    forks = [16640, 20736, 24832, 28928]
    branches = [(history[:n], slots[:n]) for n in forks]
    cpu = wall = 0
    for turn in range(64):
        index = turn % len(branches)
        tokens, old = branches[index]
        start = len(history) + turn * 512
        tokens.extend([10000 + turn] * 512)
        expected = torch.cat((old, torch.arange(start, start + 512)))
        before, after = lookup(tokens), lookup(tokens)
        write = InsertParams(key=RadixKey(tokens[:]), value=expected.clone())
        w0 = time.perf_counter_ns()
        c0 = time.thread_time_ns()
        partial = cache.match_prefix(before)
        inserted = cache.insert(write)
        full = cache.match_prefix(after)
        c1 = time.thread_time_ns()
        w1 = time.perf_counter_ns()
        cpu += c1 - c0
        wall += w1 - w0
        if (inserted.prefix_len != len(old) or not torch.equal(partial.device_indices, old)
                or not torch.equal(full.device_indices, expected)):
            raise AssertionError(f'incorrect shared prefix or slots on turn {turn}')
        branches[index] = tokens, expected
        del partial, inserted, full
    for tokens, expected in [(history, slots), *branches]:
        if not torch.equal(cache.match_prefix(lookup(tokens)).device_indices, expected):
            raise AssertionError('fork changed an existing conversation')
    if cache.total_size() != len(history) + 64 * 512:
        raise AssertionError('shared history duplicated or lost')
    return {'thread_cpu_ns': cpu, 'wall_ns': wall, 'turns': 64}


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
        mixed_round()  # Warm up on a separate tree.
        mixed = [dict(round=r, **mixed_round()) for r in range(5)]
    print(json.dumps({
        "schema": SCHEMA, "mixed": mixed,
        "worker_identity": args.identity,
        "source_root": str(source_root),
        "pid": os.getpid(), "uid": os.getuid(),
        "torch_threads": 1, "turn_boundaries": TURNS,
        "warmup_calls": WARMUP, "rounds": ROUNDS, "calls_per_round": CALLS,
        "timing_unit": "ns_per_batch", "cases": cases,
    }, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
