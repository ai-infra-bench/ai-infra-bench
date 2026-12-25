#!/usr/bin/env python3
"""Stdlib-only parent scorer for separately executed benchmark_prefix workers.

Usage: python3 -I /tests/check_performance.py --base /logs/base.json \
    --candidate /logs/candidate.json --base-root /tmp/frozen-base \
    --candidate-root /workspace/sglang

The parent owns the logs, captures stdout itself, requires both worker exits to
be zero, and invokes this checker without candidate PYTHONPATH/site hooks. A
root-owned immutable full base snapshot and independent process execution are
parent responsibilities; worker JSON is not a security attestation. A fresh
log directory is required. No worker produces a reward or scores itself.

All thresholds are draft CPU-cache-only calibration, not GPU/service claims.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import statistics
import sys

SCHEMA = "sglang_prefix_performance.v2"
LENGTHS = (8192, 131072)
PAGES = (1, 16)
OPERATIONS = ("match", "insert")
ROUNDS = 9
CALLS = 100
METRICS = ("thread_cpu_ns", "wall_ns")
SHORT_LIMIT = 1.25
LONG_LIMIT = 0.70
SCALING_LIMIT = 3.0


def require(condition, message):
    if not condition:
        raise ValueError(message)


def integer(value):
    return type(value) is int


def unique_object(pairs):
    obj = {}
    for key, value in pairs:
        require(key not in obj, f"duplicate JSON field: {key}")
        obj[key] = value
    return obj


def load_report(path):
    def invalid_constant(value):
        raise ValueError(f"invalid JSON number: {value}")
    return json.loads(Path(path).read_text(), object_pairs_hook=unique_object,
                      parse_constant=invalid_constant)


def validate_report(report, identity, source_root, uid=65534):
    require(type(report) is dict, "worker report must be an object")
    expected = {
        "schema": SCHEMA, "worker_identity": identity,
        "source_root": str(Path(source_root).resolve()),
        "uid": uid, "torch_threads": 1, "turn_boundaries": 128,
        "warmup_calls": 32, "rounds": ROUNDS, "calls_per_round": CALLS,
        "timing_unit": "ns_per_batch",
    }
    for key, value in expected.items():
        require(type(report.get(key)) is type(value) and report[key] == value,
                f"{identity}: unexpected {key}")
    require(integer(report.get("pid")) and report["pid"] > 0,
            f"{identity}: invalid worker pid")
    expected_keys = {f"{op}/page={page}/tokens={length}"
                     for op in OPERATIONS for page in PAGES for length in LENGTHS}
    cases = report.get("cases")
    require(type(cases) is list and len(cases) == len(expected_keys),
            f"{identity}: expected all {len(expected_keys)} cases")
    result = {}
    for case in cases:
        require(type(case) is dict, f"{identity}: invalid case")
        key = case.get("key")
        require(type(key) is str and key in expected_keys and key not in result,
                f"{identity}: unknown or duplicate case {key!r}")
        op, page, length = case.get("operation"), case.get("page_size"), case.get("tokens")
        require(op in OPERATIONS and integer(page) and page in PAGES and
                integer(length) and length in LENGTHS and
                key == f"{op}/page={page}/tokens={length}",
                f"{identity}: inconsistent case identity")
        require(integer(case.get("matched_tokens")) and case["matched_tokens"] == length,
                f"{identity}: incomplete hit")
        samples = case.get("samples")
        require(type(samples) is list and len(samples) == ROUNDS,
                f"{identity}: {key} needs exactly nine samples")
        for round_index, sample in enumerate(samples):
            require(type(sample) is dict, f"{identity}: invalid sample")
            position = LENGTHS.index(length) if round_index % 2 == 0 else 1 - LENGTHS.index(length)
            require(integer(sample.get("round")) and sample["round"] == round_index,
                    f"{identity}: missing/duplicate/reordered round")
            require(integer(sample.get("position")) and sample["position"] == position,
                    f"{identity}: nonalternating workload order")
            for metric in METRICS:
                value = sample.get(metric)
                require(integer(value) and 0 < value < 10**15,
                        f"{identity}: invalid {metric} sample")
        result[key] = {metric: statistics.median(s[metric] for s in samples) / CALLS
                       for metric in METRICS}
    require(set(result) == expected_keys, f"{identity}: incomplete case set")
    mixed = report.get('mixed')
    require(type(mixed) is list and len(mixed) == 5, f'{identity}: missing mixed rounds')
    for r, sample in enumerate(mixed):
        require(type(sample) is dict and integer(sample.get('round')) and sample['round'] == r
                and integer(sample.get('turns')) and sample['turns'] == 64,
                f'{identity}: incomplete mixed round')
        for metric in METRICS:
            require(integer(sample.get(metric)) and 0 < sample[metric] < 10**15,
                    f'{identity}: invalid mixed {metric}')
    result['mixed'] = {m: statistics.median(s[m] for s in mixed) / (64 * 3) for m in METRICS}
    return result


def compare(base_report, candidate_report, base_root, candidate_root, uid=65534):
    require(Path(base_root).resolve() != Path(candidate_root).resolve(),
            "base and candidate must be separate source trees")
    base = validate_report(base_report, "base", base_root, uid)
    candidate = validate_report(candidate_report, "candidate", candidate_root, uid)
    checks = []
    for metric in METRICS:
        ratio = candidate['mixed'][metric] / base['mixed'][metric]
        checks.append(dict(operation='mixed', page_size=16, metric=metric,
                           check='mixed_vs_base', ratio=ratio, limit=0.70, passed=ratio <= 0.70))
    for op in OPERATIONS:
        for page in PAGES:
            short = f"{op}/page={page}/tokens={LENGTHS[0]}"
            long = f"{op}/page={page}/tokens={LENGTHS[1]}"
            for metric in METRICS:
                for name, numerator, denominator, limit in (
                    ("short_vs_base", candidate[short][metric], base[short][metric], SHORT_LIMIT),
                    ("long_vs_base", candidate[long][metric], base[long][metric], LONG_LIMIT),
                    ("candidate_scaling", candidate[long][metric], candidate[short][metric], SCALING_LIMIT),
                ):
                    ratio = numerator / denominator
                    checks.append({"operation": op, "page_size": page, "metric": metric,
                                   "check": name, "ratio": ratio, "limit": limit,
                                   "passed": math.isfinite(ratio) and ratio <= limit})
    return {"schema": "sglang_prefix_performance_check.v1",
            "passed": all(check["passed"] for check in checks),
            "checks": checks, "base_ns_per_call": base,
            "candidate_ns_per_call": candidate}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--candidate", type=Path, required=True)
    parser.add_argument("--base-root", type=Path, required=True)
    parser.add_argument("--candidate-root", type=Path, required=True)
    parser.add_argument("--expected-uid", type=int, default=65534,
                        help="actual nobody UID supplied by the trusted parent")
    args = parser.parse_args()
    try:
        result = compare(load_report(args.base), load_report(args.candidate),
                         args.base_root, args.candidate_root, args.expected_uid)
    except (ValueError, TypeError, KeyError, OSError) as exc:
        print(json.dumps({"passed": False, "error": str(exc)}))
        return 1
    # CI captures verifier stdout but does not retain the full performance log.
    for item in result['checks']:
        print(f"{item['operation']} page={item['page_size']} {item['metric']} "
              f"{item['check']}={item['ratio']:.4f} limit={item['limit']} "
              f"passed={item['passed']}", file=sys.stderr)
    print(json.dumps(result, allow_nan=False))
    return 0 if result["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
