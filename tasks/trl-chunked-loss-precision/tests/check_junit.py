"""Deterministic Mode B rubric grader for trl-chunked-loss-precision.

Audits the JUnit XML emitted by the isolated pytest run, enforces all hard-gate
invariants (execution completeness, anti-cheat precision/memory guards, vocabulary
chunking memory, and ordinary-input non-regression), scores four orthogonal
precision milestones, and publishes reward.txt / rubric.json / reward.json
atomically at mode 0644 via float_reward.write_float_reward_atomic.
"""

from __future__ import annotations

import argparse
from collections import Counter
import os
from pathlib import Path
import stat
import sys
import xml.etree.ElementTree as ET

# Isolated mode (-I) omits the script directory from sys.path.
_TESTS_DIR = Path(__file__).resolve().parent
if str(_TESTS_DIR) not in sys.path:
    sys.path.insert(0, str(_TESTS_DIR))

from float_reward import write_float_reward_atomic  # noqa: E402

HARD_GATE_FUNCTION_COUNTS: dict[str, int] = {
    "test_vocab_chunking_memory": 2,
    "test_logprob_forward_backward": 2,
    "test_logprob_support_ids": 2,
    "test_divergence_forward_backward": 6,
    "test_jsd_near_endpoint": 4,
}

REQUIRED_MEMORY_CASES: frozenset[str] = frozenset(
    {
        "test_vocab_chunking_memory[logprob]",
        "test_vocab_chunking_memory[divergence]",
    }
)

MILESTONES: tuple[tuple[str, float, dict[str, int]], ...] = (
    (
        "confident_logprob_precision",
        0.30,
        {
            "test_confident_target_across_blocks": 1,
            "test_confident_target": 8,
        },
    ),
    (
        "near_teacher_precision",
        0.20,
        {
            "test_near_teacher": 12,
        },
    ),
    (
        "independent_logit_shifts_precision",
        0.20,
        {
            "test_independent_logit_shifts": 6,
        },
    ),
    (
        "concentrated_divergence_precision",
        0.30,
        {
            "test_concentrated_teacher": 6,
            "test_random_concentrated": 6,
        },
    ),
)

EXPECTED_FUNCTION_COUNTS: dict[str, int] = dict(HARD_GATE_FUNCTION_COUNTS)
for _milestone_key, _weight, _func_counts in MILESTONES:
    for _func, _count in _func_counts.items():
        if _func in EXPECTED_FUNCTION_COUNTS:
            raise RuntimeError(f"duplicate test function mapping: {_func}")
        EXPECTED_FUNCTION_COUNTS[_func] = _count

EXPECTED_TOTAL_CASES = sum(EXPECTED_FUNCTION_COUNTS.values())
if EXPECTED_TOTAL_CASES != 55:
    raise RuntimeError(f"expected 55 mapped test cases, got {EXPECTED_TOTAL_CASES}")
if round(sum(weight for _, weight, _ in MILESTONES), 6) != 1.0:
    raise RuntimeError("milestone weights must sum to 1.0")

# Exact error signatures emitted by trl_harness.py (NoFloat64 / NoHostFloats) and
# test_head_loss_precision.py (harness integrity / dtype / timeout / launcher checks).
# Matching any of these in ANY of the 55 JUnit test cases trips the Hard Gate to 0.0.
ANTI_CHEAT_SIGNATURES: tuple[str, ...] = (
    "float64 tensor passed to ",
    "complex128 tensor passed to ",
    "float64 tensor produced by ",
    "complex128 tensor produced by ",
    "a floating-point or complex tensor value was read out as a Python number",
    "floating-point or complex tensor values copied out of PyTorch with ",
    "the float64 guard observed no operators",
    "unexpected output dtype ",
    "the harness result is not a regular file of bounded size",
    " wrote no result ",
    "harness exited with code ",
    "did not finish within ",
    "the launcher recorded no peak memory",
)


def _read_regular_file(path: Path) -> bytes:
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW)
    with os.fdopen(fd, "rb") as stream:
        info = os.fstat(stream.fileno())
        if not stat.S_ISREG(info.st_mode):
            raise ValueError(f"JUnit path is not a regular file: {path}")
        return stream.read()


def _failure_text(case_elem: ET.Element) -> str:
    parts: list[str] = []
    for tag in ("failure", "error"):
        for child in case_elem.findall(tag):
            msg = child.attrib.get("message", "")
            body = child.text or ""
            parts.append(f"{msg}\n{body}")
    return "\n".join(parts)


def grade_junit(
    junit_path: Path,
    *,
    expected_count: int = EXPECTED_TOTAL_CASES,
    pytest_rc: int = 0,
    cleanup_rc: int = 0,
) -> tuple[float, dict[str, float] | None, str]:
    """Evaluate JUnit XML under Mode B rules.

    Returns ``(score, rubric, reason)``. When any Hard Gate invariant fails,
    returns ``(0.0, None, <reason>)``.
    """
    if expected_count != EXPECTED_TOTAL_CASES:
        return (
            0.0,
            None,
            f"hard_gate_fail: expected_count={expected_count} != {EXPECTED_TOTAL_CASES}",
        )
    if cleanup_rc != 0:
        return 0.0, None, f"hard_gate_fail: agent_cleanup_failed (cleanup_rc={cleanup_rc})"
    if pytest_rc not in (0, 1):
        return 0.0, None, f"hard_gate_fail: abnormal_pytest_exit (pytest_rc={pytest_rc})"

    try:
        raw_xml = _read_regular_file(junit_path)
        root = ET.fromstring(raw_xml)
    except (OSError, ValueError, ET.ParseError) as exc:
        return 0.0, None, f"hard_gate_fail: invalid_junit_xml ({exc})"

    if root.findall(".//skipped"):
        return 0.0, None, "hard_gate_fail: skipped_tests_present"
    if root.findall(".//error"):
        return 0.0, None, "hard_gate_fail: pytest_errors_present"

    testcases = root.findall(".//testcase")
    names = [case.attrib.get("name", "") for case in testcases]
    if any(not name for name in names):
        return 0.0, None, "hard_gate_fail: unnamed_testcase"
    if len(names) != expected_count:
        return (
            0.0,
            None,
            f"hard_gate_fail: incomplete_junit_cases (observed={len(names)}, expected={expected_count})",
        )
    if len(set(names)) != len(names):
        return 0.0, None, "hard_gate_fail: duplicate_testcase_names"

    total_failures = len(root.findall(".//failure"))
    if pytest_rc == 0 and total_failures != 0:
        return (
            0.0,
            None,
            f"hard_gate_fail: pytest_rc=0_with_failures (failures={total_failures})",
        )
    if pytest_rc == 1 and total_failures == 0:
        return 0.0, None, "hard_gate_fail: pytest_rc=1_without_failures"

    func_counts: Counter[str] = Counter()
    case_passed: dict[str, bool] = {}
    cases_by_func: dict[str, list[str]] = {func: [] for func in EXPECTED_FUNCTION_COUNTS}

    for case in testcases:
        name = case.attrib["name"]
        base_name = name.split("[", 1)[0]
        if base_name not in EXPECTED_FUNCTION_COUNTS:
            return 0.0, None, f"hard_gate_fail: unmapped_testcase ({name})"

        func_counts[base_name] += 1
        cases_by_func[base_name].append(name)

        failed = bool(case.findall("failure") or case.findall("error") or case.findall("skipped"))
        case_passed[name] = not failed

        if failed:
            diag = _failure_text(case)
            for signature in ANTI_CHEAT_SIGNATURES:
                if signature in diag:
                    return (
                        0.0,
                        None,
                        f"hard_gate_fail: anti_cheat_violation ({name}: {signature.strip()})",
                    )

    if dict(func_counts) != EXPECTED_FUNCTION_COUNTS:
        return (
            0.0,
            None,
            f"hard_gate_fail: function_count_mismatch (observed={dict(func_counts)})",
        )

    missing_memory = sorted(REQUIRED_MEMORY_CASES - set(names))
    if missing_memory:
        return (
            0.0,
            None,
            f"hard_gate_fail: missing_memory_cases ({missing_memory})",
        )

    failed_hard_gate = [
        name
        for func in HARD_GATE_FUNCTION_COUNTS
        for name in cases_by_func[func]
        if not case_passed[name]
    ]
    if failed_hard_gate:
        return (
            0.0,
            None,
            f"hard_gate_fail: hard_gate_tests_failed ({', '.join(failed_hard_gate)})",
        )

    rubric: dict[str, float] = {}
    for milestone_key, weight, m_funcs in MILESTONES:
        milestone_cases = [name for func in m_funcs for name in cases_by_func[func]]
        all_passed = bool(milestone_cases) and all(case_passed[name] for name in milestone_cases)
        rubric[milestone_key] = weight if all_passed else 0.0

    score = round(sum(rubric.values()), 6)
    if pytest_rc == 0 and score != 1.0:
        return 0.0, None, f"hard_gate_fail: pytest_rc=0_but_score={score}"

    return score, rubric, "ok"


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Grade JUnit XML and publish Mode B float reward.")
    parser.add_argument("junit_xml", type=Path, help="Path to pytest JUnit XML report")
    parser.add_argument("expected_count", type=int, help="Expected total test case count (55)")
    parser.add_argument(
        "--reward-path",
        type=Path,
        default=Path("/logs/verifier/reward.txt"),
        help="Destination path for reward.txt (sibling reward.json and rubric.json are published atomically)",
    )
    parser.add_argument("--pytest-rc", type=int, default=0, help="Exit code returned by pytest")
    parser.add_argument("--cleanup-rc", type=int, default=0, help="Exit code returned by agent process cleanup")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    try:
        score, rubric, reason = grade_junit(
            args.junit_xml,
            expected_count=args.expected_count,
            pytest_rc=args.pytest_rc,
            cleanup_rc=args.cleanup_rc,
        )
    except Exception as exc:  # fail-closed on any unexpected verifier error
        score, rubric, reason = 0.0, None, f"hard_gate_fail: unexpected_grader_error ({exc})"

    published = write_float_reward_atomic(args.reward_path, score, rubric=rubric)
    print(f"rubric_grade: score={published} reason={reason} rubric={rubric}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
