"""Deterministic Mode B rubric grader for vllm-responses-compound-tool-deltas.

Audits both JUnit XML reports (regression suite and real HTTP/SSE pipeline),
enforces all hard-gate invariants (agent process cleanup, clean exit codes,
exact test inventory with no skips/errors, and all six non-regression baseline
checks), scores four orthogonal milestones summing to 1.00, and atomically
publishes reward.txt, optional rubric.json, and reward.json at mode 0644 via
float_reward.write_float_reward_atomic.
"""

from __future__ import annotations

import argparse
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

HARD_GATE_REGRESSION_TESTS: frozenset[str] = frozenset(
    {
        "test_separately_delivered_name_and_arguments_still_work",
        "test_plain_text_stream_is_unchanged",
        "test_reasoning_only_stream_is_unchanged",
        "test_nonstream_text_response_is_unchanged",
        "test_malformed_bash_arguments_are_not_repaired",
        "test_repeated_requests_do_not_share_stream_state",
    }
)

MILESTONES: tuple[tuple[str, float, tuple[tuple[str, str], ...]], ...] = (
    (
        "single_compound_tool_delta",
        0.25,
        (
            ("regression", "test_single_bash_command_is_complete"),
            ("regression", "test_unicode_and_escaped_bash_command_is_exact"),
        ),
    ),
    (
        "mixed_content_and_tool_ordering",
        0.25,
        (
            ("regression", "test_text_and_bash_command_both_reach_client"),
        ),
    ),
    (
        "parallel_tool_call_grouping",
        0.25,
        (
            ("regression", "test_parallel_bash_commands_remain_separate"),
        ),
    ),
    (
        "http_sse_mini_swe_pipeline",
        0.25,
        (
            ("http", "test_required_http_sse_pipeline"),
        ),
    ),
)

EXPECTED_REGRESSION_TESTS: frozenset[str] = HARD_GATE_REGRESSION_TESTS | frozenset(
    name
    for _key, _weight, reqs in MILESTONES
    for suite, name in reqs
    if suite == "regression"
)

EXPECTED_HTTP_TESTS: frozenset[str] = frozenset(
    name
    for _key, _weight, reqs in MILESTONES
    for suite, name in reqs
    if suite == "http"
)

EXPECTED_BY_SUITE: dict[str, frozenset[str]] = {
    "regression": EXPECTED_REGRESSION_TESTS,
    "http": EXPECTED_HTTP_TESTS,
}

if len(EXPECTED_REGRESSION_TESTS) != 10:
    raise RuntimeError(
        f"expected 10 mapped regression tests, got {len(EXPECTED_REGRESSION_TESTS)}"
    )
if EXPECTED_HTTP_TESTS != frozenset({"test_required_http_sse_pipeline"}):
    raise RuntimeError(f"unexpected HTTP test mapping: {sorted(EXPECTED_HTTP_TESTS)}")
if round(sum(weight for _key, weight, _reqs in MILESTONES), 6) != 1.0:
    raise RuntimeError("milestone weights must sum to 1.0")


def _read_regular_file(path: Path) -> bytes:
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW)
    with os.fdopen(fd, "rb") as stream:
        info = os.fstat(stream.fileno())
        if not stat.S_ISREG(info.st_mode):
            raise ValueError(f"JUnit path is not a regular file: {path}")
        return stream.read()


def _parse_suite_junit(
    junit_path: Path,
    *,
    suite: str,
    exit_code: int,
) -> tuple[dict[str, bool] | None, str | None]:
    if exit_code not in (0, 1):
        return None, f"hard_gate_fail: abnormal_{suite}_exit (rc={exit_code})"

    try:
        raw_xml = _read_regular_file(junit_path)
        root = ET.fromstring(raw_xml)
    except (OSError, ValueError, ET.ParseError) as exc:
        return None, f"hard_gate_fail: invalid_{suite}_junit_xml ({exc})"

    if root.findall(".//skipped"):
        return None, f"hard_gate_fail: {suite}_skipped_tests_present"
    if root.findall(".//error"):
        return None, f"hard_gate_fail: {suite}_pytest_errors_present"

    testcases = root.findall(".//testcase")
    names = [case.attrib.get("name", "") for case in testcases]
    if any(not name for name in names):
        return None, f"hard_gate_fail: {suite}_unnamed_testcase"
    if len(names) != len(set(names)):
        return None, f"hard_gate_fail: {suite}_duplicate_testcase_names"

    expected = EXPECTED_BY_SUITE[suite]
    if set(names) != expected:
        return (
            None,
            f"hard_gate_fail: {suite}_test_inventory_mismatch "
            f"(observed={sorted(names)}, expected={sorted(expected)})",
        )

    total_failures = len(root.findall(".//failure"))
    if exit_code == 0 and total_failures != 0:
        return (
            None,
            f"hard_gate_fail: {suite}_rc=0_with_failures (failures={total_failures})",
        )
    if exit_code == 1 and total_failures == 0:
        return None, f"hard_gate_fail: {suite}_rc=1_without_failures"

    outcomes: dict[str, bool] = {}
    for case in testcases:
        name = case.attrib["name"]
        failed = bool(
            case.findall("failure") or case.findall("error") or case.findall("skipped")
        )
        outcomes[name] = not failed
    return outcomes, None


def grade_suites(
    regression_junit: Path,
    http_junit: Path,
    *,
    pytest_rc: int = 0,
    http_rc: int = 0,
    cleanup_rc: int = 0,
) -> tuple[float, dict[str, float] | None, str]:
    """Evaluate regression and HTTP/SSE JUnit reports under Mode B rules.

    Returns ``(score, rubric, reason)``. When any hard-gate invariant fails,
    returns ``(0.0, None, <reason>)`` so callers omit ``rubric.json``.
    """
    if cleanup_rc != 0:
        return (
            0.0,
            None,
            f"hard_gate_fail: agent_cleanup_failed (cleanup_rc={cleanup_rc})",
        )

    reg_outcomes, reg_err = _parse_suite_junit(
        regression_junit, suite="regression", exit_code=pytest_rc
    )
    if reg_err is not None or reg_outcomes is None:
        return 0.0, None, reg_err or "hard_gate_fail: regression_parse_error"

    http_outcomes, http_err = _parse_suite_junit(
        http_junit, suite="http", exit_code=http_rc
    )
    if http_err is not None or http_outcomes is None:
        return 0.0, None, http_err or "hard_gate_fail: http_parse_error"

    failed_hard_gate = sorted(
        name for name in HARD_GATE_REGRESSION_TESTS if not reg_outcomes[name]
    )
    if failed_hard_gate:
        return (
            0.0,
            None,
            f"hard_gate_fail: non_regression_failed ({', '.join(failed_hard_gate)})",
        )

    suite_outcomes: dict[str, dict[str, bool]] = {
        "regression": reg_outcomes,
        "http": http_outcomes,
    }
    rubric: dict[str, float] = {}
    for milestone_key, weight, reqs in MILESTONES:
        all_passed = bool(reqs) and all(
            suite_outcomes[suite][name] for suite, name in reqs
        )
        rubric[milestone_key] = weight if all_passed else 0.0

    score = round(sum(rubric.values()), 6)
    if pytest_rc == 0 and http_rc == 0 and score != 1.0:
        return 0.0, None, f"hard_gate_fail: clean_exit_but_score={score}"

    return score, rubric, "ok"


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Grade JUnit XML reports and publish Mode B float reward."
    )
    parser.add_argument(
        "--regression-junit",
        type=Path,
        required=True,
        help="Path to regression pytest JUnit XML report",
    )
    parser.add_argument(
        "--http-junit",
        type=Path,
        required=True,
        help="Path to real HTTP/SSE pytest JUnit XML report",
    )
    parser.add_argument(
        "--reward-path",
        type=Path,
        default=Path("/logs/verifier/reward.txt"),
        help="Destination path for reward.txt (sibling rubric.json and reward.json are published atomically)",
    )
    parser.add_argument(
        "--pytest-rc",
        type=int,
        default=0,
        help="Exit code returned by regression pytest",
    )
    parser.add_argument(
        "--http-rc",
        type=int,
        default=0,
        help="Exit code returned by test_real_http_sse.py",
    )
    parser.add_argument(
        "--cleanup-rc",
        type=int,
        default=0,
        help="Exit code returned by agent process cleanup",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    try:
        score, rubric, reason = grade_suites(
            args.regression_junit,
            args.http_junit,
            pytest_rc=args.pytest_rc,
            http_rc=args.http_rc,
            cleanup_rc=args.cleanup_rc,
        )
    except Exception as exc:  # fail-closed on any unexpected verifier error
        score, rubric, reason = (
            0.0,
            None,
            f"hard_gate_fail: unexpected_grader_error ({exc})",
        )

    published = write_float_reward_atomic(
        args.reward_path, score, also_write_json=True, rubric=rubric
    )
    print(f"rubric_grade: score={published} reason={reason} rubric={rubric}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
