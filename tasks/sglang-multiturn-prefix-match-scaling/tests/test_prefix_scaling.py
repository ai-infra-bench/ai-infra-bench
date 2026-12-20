"""CPU fixed-depth scaling and fail-closed performance-report tests.

The four scaling tests alone are NOT the performance gate: test.sh must also
run isolated frozen-base and candidate workers and the stdlib parent checker.
Draft thresholds require release-runner calibration; no GPU claims.
"""
import copy
import statistics

import pytest

from benchmark_prefix import LENGTHS, measure_pair
from check_performance import compare, load_report, validate_report


@pytest.mark.parametrize("operation", ["match", "insert"])
@pytest.mark.parametrize("page", [1, 16])
def test_full_hit_fixed_depth_scaling(operation, page):
    import torch
    old_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        short, long = measure_pair(page, operation)
        for metric in ("thread_cpu_ns", "wall_ns"):
            small = statistics.median(s[metric] for s in short["samples"])
            large = statistics.median(s[metric] for s in long["samples"])
            assert large <= 3.0 * small, {
                "metric": metric, "small_ns": small, "large_ns": large,
                "ratio": large / small, "page_size": page, "operation": operation,
            }
    finally:
        torch.set_num_threads(old_threads)


def synthetic_report(identity, short=100_000, long=500_000):
    """Protocol unit-test data, not calibration evidence."""
    cases = []
    for page in (1, 16):
        for op in ("match", "insert"):
            for index, length in enumerate(LENGTHS):
                duration = (short, long)[index] * 100
                cases.append({
                    "key": f"{op}/page={page}/tokens={length}", "operation": op,
                    "page_size": page, "tokens": length, "matched_tokens": length,
                    "samples": [{"round": r, "position": index if r % 2 == 0 else 1-index,
                                 "thread_cpu_ns": duration, "wall_ns": duration}
                                for r in range(9)],
                })
    return {"schema": "sglang_prefix_performance.v2", "worker_identity": identity,
            "source_root": f"/tmp/{identity}", "pid": 10 if identity == "base" else 11,
            "uid": 65534, "torch_threads": 1, "turn_boundaries": 128,
            "warmup_calls": 32, "rounds": 9, "calls_per_round": 100,
            "timing_unit": "ns_per_batch", "cases": cases,
            "mixed": [dict(round=r, turns=64, wall_ns=long, thread_cpu_ns=long)
                      for r in range(5)]}


def test_parent_checker_accepts_complete_improvement():
    result = compare(synthetic_report("base"), synthetic_report("candidate", long=150_000),
                     "/tmp/base", "/tmp/candidate")
    assert result["passed"]
    assert len(result["checks"]) == 26


def test_mixed_rounds_are_required_and_both_clocks_are_scored():
    candidate = synthetic_report('candidate', long=150_000)
    for sample in candidate['mixed']:
        sample['wall_ns'] = 400_000
    result = compare(synthetic_report('base'), candidate, '/tmp/base', '/tmp/candidate')
    assert not result['passed']
    assert [(c['operation'], c['metric']) for c in result['checks'] if not c['passed']] == [
        ('mixed', 'wall_ns')]
    candidate['mixed'].pop()
    with pytest.raises(ValueError, match='missing mixed'):
        validate_report(candidate, 'candidate', '/tmp/candidate')


@pytest.mark.parametrize("payload", ['{"uid": 65534, "uid": 0}', '{"wall_ns": NaN}', '{"wall_ns": Infinity}'])
def test_parent_checker_rejects_ambiguous_json(tmp_path, payload):
    path = tmp_path / "report.json"
    path.write_text(payload)
    with pytest.raises(ValueError):
        load_report(path)


def test_parent_checker_rejects_shared_source():
    with pytest.raises(ValueError, match="separate source trees"):
        compare(synthetic_report("base"), synthetic_report("candidate"),
                "/tmp/base", "/tmp/base")


@pytest.mark.parametrize("control", ["base", "cpu_padding", "sleep"])
def test_parent_checker_rejects_slowdown_controls(control):
    base = synthetic_report("base")
    candidate = synthetic_report("candidate")
    if control == "cpu_padding":
        # Padding short hits makes the old ratio-only check pass: 500 / 200 = 2.5.
        candidate = synthetic_report("candidate", short=200_000)
    elif control == "sleep":
        candidate = synthetic_report("candidate", long=150_000)
        for case in candidate["cases"]:
            if case["tokens"] == LENGTHS[0]:
                for sample in case["samples"]:
                    sample["wall_ns"] *= 5
    result = compare(base, candidate, "/tmp/base", "/tmp/candidate")
    assert not result["passed"]
    if control in ("cpu_padding", "sleep"):
        assert any(not c["passed"] and c["check"] == "short_vs_base"
                   for c in result["checks"])
    if control == "sleep":
        assert all(c["passed"] for c in result["checks"] if c["metric"] == "thread_cpu_ns")


@pytest.mark.parametrize("corruption", [
    "identity", "root", "uid", "missing_case", "duplicate_case", "case_key",
    "missing_sample", "extra_sample", "duplicate_round", "order", "nan", "bool",
    "zero", "negative", "wrong_hit", "calls", "warmup", "rounds",
])
def test_parent_checker_requires_complete_worker_results(corruption):
    report = synthetic_report("candidate")
    sample = report["cases"][0]["samples"][0]
    if corruption == "identity":
        report["worker_identity"] = "base"
    elif corruption == "root":
        report["source_root"] = "/tmp/base"
    elif corruption == "uid":
        report["uid"] = 0
    elif corruption == "missing_case":
        report["cases"].pop()
    elif corruption == "duplicate_case":
        report["cases"][-1] = copy.deepcopy(report["cases"][0])
    elif corruption == "case_key":
        report["cases"][0]["key"] = "insert/page=1/tokens=8192"
    elif corruption == "missing_sample":
        report["cases"][0]["samples"].pop()
    elif corruption == "extra_sample":
        report["cases"][0]["samples"].append(copy.deepcopy(sample))
    elif corruption == "duplicate_round":
        report["cases"][0]["samples"][1]["round"] = 0
    elif corruption == "order":
        sample["position"] = 1
    elif corruption in ("nan", "bool", "zero", "negative"):
        sample["wall_ns"] = {"nan": float("nan"), "bool": True, "zero": 0, "negative": -1}[corruption]
    elif corruption == "wrong_hit":
        report["cases"][0]["matched_tokens"] -= 1
    else:
        report[{"calls": "calls_per_round", "warmup": "warmup_calls", "rounds": "rounds"}[corruption]] -= 1
    with pytest.raises(ValueError):
        validate_report(report, "candidate", "/tmp/candidate")
