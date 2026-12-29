#!/usr/bin/env python3
"""Grade outcomes distinguish product failure (including base) from infrastructure errors."""
import importlib.util
import sys
import unittest
from pathlib import Path

sys.dont_write_bytecode = True

path = Path(__file__).resolve().parents[2] / 'tests' / 'grade.py'
spec = importlib.util.spec_from_file_location('messaging_grade', path)
grade = importlib.util.module_from_spec(spec)
spec.loader.exec_module(grade)


def summary(passed=True, **fields):
    result = {'name': 'direct', 'passed': passed, **fields}
    return {'results': [result], 'case_count': 1, 'passed': int(passed)}


class GradingCompletion(unittest.TestCase):
    def test_complete_passing_behavior_scores_one(self):
        self.assertEqual(grade.score_completed_results(summary(), ['direct'], 0), 1)

    def test_base_and_product_failure_score_zero(self):
        self.assertEqual(
            grade.score_completed_results(
                summary(False, errors=['one/A: communication tools absent'], infrastructure_errors=[]),
                ['direct'],
                1,
            ),
            0,
        )

    def test_infrastructure_error_is_unscored(self):
        with self.assertRaisesRegex(grade.ScoringError, 'format_unsupported'):
            grade.score_completed_results(
                summary(False, infrastructure_errors=['format_unsupported: unknown envelope']),
                ['direct'],
                1,
            )

    def test_zero_exit_cannot_replace_missing_cases(self):
        with self.assertRaises(grade.ScoringError):
            grade.score_completed_results(summary(), ['direct', 'ordered'], 0)

    def test_non_bool_passed_is_rejected(self):
        data = {'results': [{'name': 'direct', 'passed': 1}], 'case_count': 1, 'passed': 1}
        with self.assertRaises(grade.ScoringError):
            grade.score_completed_results(data, ['direct'], 0)

    def test_corrupt_pass_count_is_rejected(self):
        data = summary(False)
        data['passed'] = 1
        with self.assertRaises(grade.ScoringError):
            grade.score_completed_results(data, ['direct'], 0)

    def test_nonzero_exit_after_all_pass_is_unscored(self):
        with self.assertRaises(grade.ScoringError):
            grade.score_completed_results(summary(), ['direct'], 1)


if __name__ == '__main__':
    unittest.main()
