#!/usr/bin/env python3
"""Non-zero test assertion wrapper for Python unittest and CI test suites (G1-03).

Prevents silent CI green passes when test discovery matches zero tests (for example,
due to a typo in `-s`, a broken `__init__.py`, or a mismatched `-p` pattern).

Usage:
  # Direct unittest discovery mode (default):
  python3 .github/scripts/check_tests_nonzero.py -s .github/scripts/tests -v

  # Arbitrary command output mode:
  python3 .github/scripts/check_tests_nonzero.py --cmd -- node --test foo.test.mjs
"""

from __future__ import annotations

import argparse
from pathlib import Path
import re
import subprocess
import sys
import unittest

UNITTEST_RAN_RE = re.compile(r"(?m)^Ran\s+(\d+)\s+tests?\s+in\b")
PYTEST_PASSED_RE = re.compile(r"\b(\d+)\s+passed\b")
NODE_PASS_RE = re.compile(r"(?m)^(?:ℹ|#)\s*pass\s+(\d+)\s*$")
NODE_TESTS_RE = re.compile(r"(?m)^(?:ℹ|#)\s*tests\s+(\d+)\s*$")


def parse_tests_run_from_output(output: str) -> int | None:
    """Extract executed (non-skipped) test count from unittest, pytest, or node --test output."""
    matches = UNITTEST_RAN_RE.findall(output)
    if matches:
        return sum(int(m) for m in matches)
    node_pass = NODE_PASS_RE.findall(output)
    if node_pass:
        return sum(int(m) for m in node_pass)
    node_matches = NODE_TESTS_RE.findall(output)
    if node_matches:
        return sum(int(m) for m in node_matches)
    pytest_matches = PYTEST_PASSED_RE.findall(output)
    if pytest_matches:
        return sum(int(m) for m in pytest_matches)
    return None


def run_unittest_discovery(
    start_dir: str,
    *,
    pattern: str = "test*.py",
    top_level_dir: str | None = None,
    verbosity: int = 1,
    min_tests: int = 1,
) -> tuple[int, int, bool]:
    """Discover and execute unittest tests, failing if tests_run < min_tests."""
    if min_tests < 1:
        raise ValueError("min_tests must be >= 1")
    start_path = Path(start_dir)
    if not start_path.is_dir():
        print(f"FAIL: test start directory does not exist: {start_dir}", file=sys.stderr)
        return (1, 0, False)

    loader = unittest.TestLoader()
    suite = loader.discover(
        start_dir=str(start_path),
        pattern=pattern,
        top_level_dir=top_level_dir,
    )
    runner = unittest.TextTestRunner(verbosity=verbosity)
    result = runner.run(suite)
    executed_tests = result.testsRun - len(result.skipped)
    ok = result.wasSuccessful() and executed_tests >= min_tests
    if executed_tests < min_tests:
        print(
            f"FAIL: expected >= {min_tests} non-skipped test(s) to execute under {start_dir!r}, "
            f"but only {executed_tests} executed (discovered={result.testsRun}, skipped={len(result.skipped)})",
            file=sys.stderr,
        )
    return (0 if ok else 1, executed_tests, result.wasSuccessful())


def run_command_with_nonzero_guard(
    command: list[str],
    *,
    min_tests: int = 1,
) -> tuple[int, int | None]:
    """Run an external test command and assert both exit code 0 and parsed tests >= min_tests."""
    if min_tests < 1:
        raise ValueError("min_tests must be >= 1")
    if not command:
        raise ValueError("command must be non-empty")

    proc = subprocess.run(
        command,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        check=False,
    )
    if proc.stdout:
        sys.stdout.write(proc.stdout)
        sys.stdout.flush()

    tests_run = parse_tests_run_from_output(proc.stdout or "")
    if proc.returncode != 0:
        return (proc.returncode, tests_run)
    if tests_run is None or tests_run < min_tests:
        print(
            f"FAIL: command exited 0 but reported tests_run={tests_run} "
            f"(required >= {min_tests}): {' '.join(command)}",
            file=sys.stderr,
        )
        return (1, tests_run)
    return (0, tests_run)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("-s", "--start-directory", default=".", help="Directory to start unittest discovery")
    parser.add_argument("-p", "--pattern", default="test*.py", help="Pattern to match test files")
    parser.add_argument("-t", "--top-level-directory", default=None, help="Top-level directory of project")
    parser.add_argument("-v", "--verbose", action="store_true", help="Verbose unittest output")
    parser.add_argument("--min-tests", type=int, default=1, help="Minimum required executed tests (default: 1)")
    parser.add_argument(
        "--cmd",
        action="store_true",
        help="Run arbitrary test command following '--' and assert tests_run >= --min-tests",
    )
    parser.add_argument("command", nargs=argparse.REMAINDER, help="Command to execute in --cmd mode")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.min_tests < 1:
        parser.error("--min-tests must be >= 1")

    if args.cmd:
        cmd = args.command[1:] if args.command[:1] == ["--"] else args.command
        if not cmd:
            parser.error("--cmd requires a command to execute")
        rc, _ = run_command_with_nonzero_guard(cmd, min_tests=args.min_tests)
        return rc

    rc, _, _ = run_unittest_discovery(
        args.start_directory,
        pattern=args.pattern,
        top_level_dir=args.top_level_directory,
        verbosity=2 if args.verbose else 1,
        min_tests=args.min_tests,
    )
    return rc


if __name__ == "__main__":
    sys.exit(main())
