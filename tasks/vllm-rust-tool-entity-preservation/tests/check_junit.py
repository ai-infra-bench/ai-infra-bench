"""Deterministic Mode B rubric grader for vllm-rust-tool-entity-preservation.

Audits the JUnit XML emitted by the isolated pytest run plus the structured JSON
summaries from test_real_rust_matrix.py and test_real_opencode_edit.py, enforces
all Hard Gate invariants (agent cleanup, offline unprivileged Cargo build,
vllm-tool-parser unit suite, JUnit completeness/consistency, anti-cheat probe
checks, and core baseline/non-regression tests), scores five orthogonal
milestones summing to exact 1.00, and publishes reward.txt / rubric.json
(omitted on hard-gate 0.0) / reward.json atomically at mode 0644 via
float_reward.write_float_reward_atomic.
"""

from __future__ import annotations

import argparse
import json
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

PARSERS = ("minimax_m2", "qwen_coder", "glm_xml", "deepseek_dsml")
MODES = ("complete", "stream")

HARD_GATE_SINGLE_CASES = (
    "test_numeric_and_structured_values_keep_schema_conversion",
    "test_typed_values_work_with_streaming_boundaries",
    "test_unknown_and_incomplete_entities_are_unchanged",
    "test_plain_assistant_text_is_preserved",
    "test_multiple_tool_calls_keep_order",
    "test_incomplete_tool_call_reports_an_error",
    "test_ordinary_strings_without_entities_are_unchanged",
)
HARD_GATE_MODE_CASES = (
    "test_existing_whitespace_normalization_is_unchanged",
)

HARD_GATE_EXPECTED: frozenset[str] = frozenset(
    {
        f"{case}[{parser}]"
        for case in HARD_GATE_SINGLE_CASES
        for parser in PARSERS
    }
    | {
        f"{case}[{parser}-{mode}]"
        for case in HARD_GATE_MODE_CASES
        for parser in PARSERS
        for mode in MODES
    }
)

JUNIT_MILESTONES: tuple[tuple[str, float, frozenset[str]], ...] = (
    (
        "literal_and_numeric_entities",
        0.20,
        frozenset(
            {
                f"{case}[{parser}]"
                for case in (
                    "test_literal_entities_are_preserved_complete",
                    "test_literal_entities_are_preserved_streaming",
                )
                for parser in PARSERS
            }
            | {
                f"test_numeric_entities_are_preserved_complete_and_streaming[{parser}-{mode}]"
                for parser in PARSERS
                for mode in MODES
            }
        ),
    ),
    (
        "general_tool_and_param_scope",
        0.20,
        frozenset(
            {
                f"test_entities_are_preserved_for_unrelated_tool_and_parameter[{parser}-{mode}]"
                for parser in PARSERS
                for mode in MODES
            }
        ),
    ),
    (
        "escaped_closing_delimiters",
        0.15,
        frozenset(
            {
                f"test_escaped_closing_delimiters_keep_legacy_decoding[{parser}-{mode}]"
                for parser in PARSERS
                for mode in MODES
            }
        ),
    ),
)

RUST_MATRIX_MILESTONE = "rust_fragmentation_matrix"
RUST_MATRIX_WEIGHT = 0.20
RUST_MATRIX_EXPECTED_CASES = 60

OPENCODE_E2E_MILESTONE = "opencode_http_e2e"
OPENCODE_E2E_WEIGHT = 0.25
OPENCODE_E2E_EXPECTED_CELLS = 8

EXPECTED: frozenset[str] = HARD_GATE_EXPECTED.union(
    *(cases for _, _, cases in JUNIT_MILESTONES)
)

_TOTAL_MILESTONE_WEIGHT = round(
    sum(weight for _, weight, _ in JUNIT_MILESTONES)
    + RUST_MATRIX_WEIGHT
    + OPENCODE_E2E_WEIGHT,
    6,
)
if len(HARD_GATE_EXPECTED) != 36:
    raise RuntimeError(f"expected 36 hard-gate cases, got {len(HARD_GATE_EXPECTED)}")
if len(EXPECTED) != 68:
    raise RuntimeError(f"expected 68 total mapped JUnit cases, got {len(EXPECTED)}")
if len(EXPECTED) != len(HARD_GATE_EXPECTED) + sum(len(c) for _, _, c in JUNIT_MILESTONES):
    raise RuntimeError("duplicate test case mapping across hard gate and milestones")
if _TOTAL_MILESTONE_WEIGHT != 1.0:
    raise RuntimeError(f"milestone weights must sum to 1.0, got {_TOTAL_MILESTONE_WEIGHT}")

# Failure signatures indicating early exit, malformed probe output, timeout, or
# privilege violation rather than an ordinary behavioral mismatch.
ANTI_CHEAT_SIGNATURES: tuple[str, ...] = (
    "anti_cheat: tool probe exited without JSON output",
    "list index out of range",
    "JSONDecodeError",
    "Expecting value",
    "TimeoutExpired",
    "PermissionError",
)


def _read_regular_file(path: Path) -> bytes:
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW)
    with os.fdopen(fd, "rb") as stream:
        info = os.fstat(stream.fileno())
        if not stat.S_ISREG(info.st_mode):
            raise ValueError(f"path is not a regular file: {path}")
        return stream.read()


def _failure_text(case_elem: ET.Element) -> str:
    parts: list[str] = []
    for tag in ("failure", "error"):
        for child in case_elem.findall(tag):
            msg = child.attrib.get("message", "")
            body = child.text or ""
            parts.append(f"{msg}\n{body}")
    return "\n".join(parts)


def _extract_json_summary(log_path: Path | None, required_key: str) -> dict | None:
    if log_path is None:
        return None
    try:
        raw = _read_regular_file(log_path).decode("utf-8", errors="replace")
    except (OSError, ValueError):
        return None
    for line in reversed(raw.splitlines()):
        stripped = line.strip()
        if not stripped.startswith("{"):
            continue
        try:
            payload = json.loads(stripped)
        except json.JSONDecodeError:
            continue
        if isinstance(payload, dict) and required_key in payload:
            return payload
    return None


def _rust_matrix_passed(rust_rc: int, rust_log: Path | None) -> bool:
    if rust_rc != 0:
        return False
    payload = _extract_json_summary(rust_log, "cases")
    if payload is None:
        return False
    cases = payload.get("cases")
    if not isinstance(cases, list) or len(cases) != RUST_MATRIX_EXPECTED_CASES:
        return False
    return all(isinstance(row, dict) and row.get("preserved") is True for row in cases)


def _opencode_e2e_passed(opencode_rc: int, opencode_log: Path | None) -> bool:
    if opencode_rc != 0:
        return False
    payload = _extract_json_summary(opencode_log, "story")
    if payload is None:
        return False
    story = payload.get("story")
    matrix = payload.get("matrix")
    if not isinstance(story, dict) or story.get("edit_succeeded") is not True:
        return False
    if not isinstance(matrix, list) or len(matrix) != OPENCODE_E2E_EXPECTED_CELLS:
        return False
    return all(
        isinstance(cell, dict)
        and cell.get("actual_edit_schema") is True
        and cell.get("edit_succeeded") is True
        for cell in matrix
    )


def grade_run(
    junit_path: Path,
    *,
    cleanup_rc: int = 1,
    build_rc: int = 1,
    source_tests_rc: int = 1,
    pytest_rc: int = 1,
    rust_rc: int = 1,
    opencode_rc: int = 1,
    rust_log: Path | None = None,
    opencode_log: Path | None = None,
) -> tuple[float, dict[str, float] | None, str]:
    """Evaluate all verifier signals under Mode B rules.

    Returns ``(score, rubric, reason)``. On any Hard Gate failure, returns
    ``(0.0, None, <reason>)`` so callers omit ``rubric.json``.
    """
    if cleanup_rc != 0:
        return 0.0, None, f"hard_gate_fail: agent_cleanup_failed (cleanup_rc={cleanup_rc})"
    if build_rc != 0:
        return 0.0, None, f"hard_gate_fail: cargo_build_failed (build_rc={build_rc})"
    if source_tests_rc != 0:
        return (
            0.0,
            None,
            f"hard_gate_fail: source_tests_failed (source_tests_rc={source_tests_rc})",
        )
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
    if len(names) != len(EXPECTED):
        return (
            0.0,
            None,
            f"hard_gate_fail: incomplete_junit_cases (observed={len(names)}, expected={len(EXPECTED)})",
        )
    if len(set(names)) != len(names):
        return 0.0, None, "hard_gate_fail: duplicate_testcase_names"
    if set(names) != EXPECTED:
        return 0.0, None, "hard_gate_fail: testcase_name_mismatch"

    total_failures = len(root.findall(".//failure"))
    if pytest_rc == 0 and total_failures != 0:
        return (
            0.0,
            None,
            f"hard_gate_fail: pytest_rc=0_with_failures (failures={total_failures})",
        )
    if pytest_rc == 1 and total_failures == 0:
        return 0.0, None, "hard_gate_fail: pytest_rc=1_without_failures"

    case_passed: dict[str, bool] = {}
    for case in testcases:
        name = case.attrib["name"]
        failed = bool(case.findall("failure") or case.findall("error") or case.findall("skipped"))
        case_passed[name] = not failed
        if failed:
            diag = _failure_text(case)
            for signature in ANTI_CHEAT_SIGNATURES:
                if signature in diag:
                    return (
                        0.0,
                        None,
                        f"hard_gate_fail: anti_cheat_violation ({name}: {signature})",
                    )

    failed_hard_gate = sorted(
        name for name in HARD_GATE_EXPECTED if not case_passed[name]
    )
    if failed_hard_gate:
        return (
            0.0,
            None,
            f"hard_gate_fail: baseline_checks_failed ({', '.join(failed_hard_gate)})",
        )

    rubric: dict[str, float] = {}
    for milestone_key, weight, req_cases in JUNIT_MILESTONES:
        rubric[milestone_key] = (
            weight if all(case_passed[name] for name in req_cases) else 0.0
        )

    rubric[RUST_MATRIX_MILESTONE] = (
        RUST_MATRIX_WEIGHT if _rust_matrix_passed(rust_rc, rust_log) else 0.0
    )
    rubric[OPENCODE_E2E_MILESTONE] = (
        OPENCODE_E2E_WEIGHT if _opencode_e2e_passed(opencode_rc, opencode_log) else 0.0
    )

    score = round(sum(rubric.values()), 6)
    return score, rubric, "ok"


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Grade Mode B rubric for vllm-rust-tool-entity-preservation."
    )
    parser.add_argument("junit_xml", type=Path, help="Path to pytest JUnit XML report")
    parser.add_argument(
        "--reward-path",
        type=Path,
        default=Path("/logs/verifier/reward.txt"),
        help="Destination path for reward.txt (sibling rubric.json and reward.json written atomically)",
    )
    parser.add_argument("--cleanup-rc", type=int, default=1)
    parser.add_argument("--build-rc", type=int, default=1)
    parser.add_argument("--source-tests-rc", type=int, default=1)
    parser.add_argument("--pytest-rc", type=int, default=1)
    parser.add_argument("--rust-rc", type=int, default=1)
    parser.add_argument("--opencode-rc", type=int, default=1)
    parser.add_argument("--rust-log", type=Path, default=None)
    parser.add_argument("--opencode-log", type=Path, default=None)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    try:
        score, rubric, reason = grade_run(
            args.junit_xml,
            cleanup_rc=args.cleanup_rc,
            build_rc=args.build_rc,
            source_tests_rc=args.source_tests_rc,
            pytest_rc=args.pytest_rc,
            rust_rc=args.rust_rc,
            opencode_rc=args.opencode_rc,
            rust_log=args.rust_log,
            opencode_log=args.opencode_log,
        )
    except Exception as exc:  # fail-closed on any unexpected verifier error
        score, rubric, reason = 0.0, None, f"hard_gate_fail: unexpected_grader_error ({exc})"

    published = write_float_reward_atomic(args.reward_path, score, rubric=rubric)
    print(f"rubric_grade: score={published} reason={reason} rubric={rubric}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
