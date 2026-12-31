"""Regression checks for Harbor 0.22.0 / 0.28.0 result summaries and control preparation."""
import argparse
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

spec = importlib.util.spec_from_file_location(
    'task_ci',
    Path(__file__).resolve().parents[1] / 'task_ci.py',
)
ci = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ci)


HARBOR_022_RESULT_PASS = {
    'id': 'harbor-022-pass-job',
    'started_at': '2026-09-08T10:00:00.000000Z',
    'finished_at': '2026-09-08T10:02:15.000000Z',
    'n_total_trials': 1,
    'stats': {
        'n_completed_trials': 1,
        'n_errored_trials': 0,
        'evals': {
            'oracle__adhoc': {
                'n_trials': 1,
                'n_errors': 0,
                'metrics': [{'mean': 1.0}],
                'reward_stats': {
                    'reward': {
                        '1.0': ['example-task__022pass'],
                    },
                },
                'exception_stats': {},
            },
        },
    },
}

HARBOR_022_RESULT_FAIL = {
    'id': 'harbor-022-fail-job',
    'started_at': '2026-09-08T10:05:00.000000Z',
    'finished_at': '2026-09-08T10:06:10.000000Z',
    'n_total_trials': 1,
    'stats': {
        'n_completed_trials': 1,
        'n_errored_trials': 0,
        'evals': {
            'nop__adhoc': {
                'n_trials': 1,
                'n_errors': 0,
                'metrics': [{'mean': 0.0}],
                'reward_stats': {
                    'reward': {
                        '0.0': ['example-task__022fail'],
                    },
                },
                'exception_stats': {},
            },
        },
    },
}

HARBOR_028_RESULT_PASS = {
    'schema_version': 1,
    'id': '8b5c9593-b073-4049-ba53-e8bf97799f34',
    'started_at': '2026-12-14T18:11:53.493002',
    'updated_at': '2026-12-14T18:17:33.740000',
    'finished_at': '2026-12-14T18:17:33.740000',
    'n_total_trials': 1,
    'stats': {
        'n_completed_trials': 1,
        'n_errored_trials': 0,
        'n_running_trials': 0,
        'n_pending_trials': 0,
        'n_cancelled_trials': 0,
        'n_retries': 0,
        'evals': {
            'codex__gpt-6.2-sol__adhoc': {
                'n_trials': 1,
                'n_errors': 0,
                'metrics': [{'mean': 1.0}],
                'pass_at_k': {},
                'reward_stats': {
                    'reward': {
                        '1': ['example-task__RaaUvbu'],
                    },
                },
                'exception_stats': {},
            },
        },
        'n_input_tokens': 631751,
        'n_cache_tokens': 564992,
        'n_output_tokens': 5317,
        'cost_usd': 0.2431872,
    },
}

HARBOR_028_RESULT_FAIL = {
    'schema_version': 1,
    'id': 'harbor-028-fail-job',
    'started_at': '2026-12-14T18:20:00.000000',
    'updated_at': '2026-12-14T18:21:00.000000',
    'finished_at': '2026-12-14T18:21:00.000000',
    'n_total_trials': 1,
    'stats': {
        'n_completed_trials': 1,
        'n_errored_trials': 0,
        'n_running_trials': 0,
        'n_pending_trials': 0,
        'n_cancelled_trials': 0,
        'n_retries': 0,
        'evals': {
            'nop__adhoc': {
                'n_trials': 1,
                'n_errors': 0,
                'metrics': [{'mean': 0.0}],
                'pass_at_k': {},
                'reward_stats': {
                    'reward': {
                        '0': ['example-task__028fail'],
                    },
                },
                'exception_stats': {},
            },
        },
        'n_input_tokens': 0,
        'n_cache_tokens': 0,
        'n_output_tokens': 0,
        'cost_usd': 0.0,
    },
}


class HarborResults(unittest.TestCase):
    def parse(self, stats):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'result.json'
            path.write_text(json.dumps({'stats': stats}))
            return ci.result_reward(path)

    def test_harbor_022_and_028_result_fixtures(self):
        cases = [
            ('harbor-0.22.0-pass', HARBOR_022_RESULT_PASS, 1),
            ('harbor-0.22.0-fail', HARBOR_022_RESULT_FAIL, 0),
            ('harbor-0.28.0-pass', HARBOR_028_RESULT_PASS, 1),
            ('harbor-0.28.0-fail', HARBOR_028_RESULT_FAIL, 0),
        ]
        for label, payload, expected in cases:
            with self.subTest(fixture=label), tempfile.TemporaryDirectory() as directory:
                path = Path(directory) / 'result.json'
                path.write_text(json.dumps(payload))
                self.assertEqual(ci.result_reward(path), (1, 0, [float(expected)]))
                ci.command_check_result(
                    argparse.Namespace(result=str(path), expected_reward=expected)
                )
                with self.assertRaises(ci.ContractError):
                    ci.command_check_result(
                        argparse.Namespace(result=str(path), expected_reward=1 - expected)
                    )

    def test_individual_rewards_override_aggregate_mean(self):
        stats = {'n_completed_trials': 2, 'n_errored_trials': 0,
                 'evals': {'eval': {'metrics': [{'reward': 0.5}],
                                    'reward_stats': {'reward': {'0': ['failed'], '1': ['passed']}}}}}
        self.assertEqual(self.parse(stats), (2, 0, [0.0, 1.0]))

    def test_empty_bucket_is_not_a_trial(self):
        stats = {'n_completed_trials': 1, 'n_errored_trials': 0,
                 'evals': {'eval': {'reward_stats': {'reward': {'0': [], '1': ['passed']}}}}}
        self.assertEqual(self.parse(stats), (1, 0, [1.0]))

    def test_duplicate_trial_and_incomplete_results_are_rejected(self):
        for buckets in [{'0': ['same'], '1': ['same']}, {'0': ['only-one']}]:
            with self.subTest(buckets=buckets), self.assertRaises(ci.ContractError):
                self.parse({'n_completed_trials': 2, 'n_errored_trials': 0,
                            'evals': {'eval': {'reward_stats': {'reward': buckets}}}})

    def test_invalid_reward_map_does_not_fall_back_to_mean(self):
        with self.assertRaises(ci.ContractError):
            self.parse({'n_completed_trials': 1, 'n_errored_trials': 0,
                        'evals': {'eval': {'metrics': [{'reward': 1}], 'reward_stats': {}}}})

    def test_legacy_summary_is_still_supported(self):
        self.assertEqual(self.parse({'n_completed_trials': 1, 'n_errored_trials': 0,
                                     'evals': {'eval': {'metrics': [{'reward': 0}]}}}),
                         (1, 0, [0.0]))

    def test_verifier_only_mode_is_preserved(self):
        self.assertEqual(ci.task_validation_mode(Path('unused'),
                         {'validation_mode': 'verifier_only'}), 'verifier_only')


class OracleRelativeControls(unittest.TestCase):
    def make_task(self, root):
        task = root / 'task'
        (task / 'solution').mkdir(parents=True)
        (task / 'validation').mkdir()
        (task / 'task.toml').write_text('[environment]\nworkdir="/workspace/repo"\n')
        (task / 'solution/solve.sh').write_text('git apply /solution/fix.patch\n')
        (task / 'solution/fix.patch').write_text('oracle patch\n')
        (task / 'validation/control.patch').write_text('control patch\n')
        return task

    def test_oracle_files_keep_absolute_solution_paths(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            task = self.make_task(root)
            case = {'name': 'control', 'patch': 'control.patch', 'apply_after': 'oracle'}
            with patch.object(ci, 'validation_manifest', return_value={'cases': [case]}):
                ci.prepare_case(task, 'example@sha256:abc', 'control', root / 'prepared')
            solution = root / 'prepared/solution'
            self.assertEqual((solution / 'fix.patch').read_text(), 'oracle patch\n')
            self.assertEqual((solution / 'oracle-solve.sh').read_text(),
                             'git apply /solution/fix.patch\n')
            script = (solution / 'solve.sh').read_text()
            self.assertLess(script.index('bash /solution/oracle-solve.sh'),
                            script.index('git apply --check /solution/ci-case.patch'))

    def test_reserved_name_collision_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            task = self.make_task(root)
            (task / 'solution/ci-case.patch').write_text('must not be overwritten')
            case = {'name': 'control', 'patch': 'control.patch', 'apply_after': 'oracle'}
            with patch.object(ci, 'validation_manifest', return_value={'cases': [case]}):
                with self.assertRaises(ci.ContractError):
                    ci.prepare_case(task, 'example@sha256:abc', 'control', root / 'prepared')


if __name__ == '__main__':
    unittest.main()
