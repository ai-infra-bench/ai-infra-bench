"""Verifier contract regressions aligned with main's 1 MiB and same-message sender rules."""
import json
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'tests'))
from verify import CASES, Case, check_members_result, check_send_result, invalid_rejected


class VerifyContractTests(unittest.TestCase):
    def test_size_probes_enforce_one_mib_utf8(self):
        for name, expected in (
            ('size_below', 1024 * 1024 - 1),
            ('size_at', 1024 * 1024),
            ('size_over', 1024 * 1024 + 1),
        ):
            case = Case(name)
            payload = case.oversize if name == 'size_over' else case.payloads['one'][0]
            self.assertEqual(len(payload.encode('utf-8')), expected)
            self.assertTrue(payload.startswith('开头'))
            self.assertTrue(payload.endswith('🙂结尾'))

    def test_send_and_member_schema_checks(self):
        check_send_result({'accepted': ['C', 'B'], 'failed': [], 'extra': 1}, ['B', 'C'])
        check_send_result({'accepted': ['B'], 'failed': [{'id': 'C', 'reason': 'closed', 'code': 9}]}, ['B'], ['C'])
        for bad in (
            None,
            [],
            'accepted',
            {'accepted': ['B', 'B'], 'failed': []},
            {'accepted': ['B'], 'failed': [{'id': 'B', 'reason': 'dup'}]},
            {'accepted': [], 'failed': [{'id': 'C', 'reason': ''}]},
            {'accepted': [], 'failed': [{'id': 'C', 'reason': 123}]},
        ):
            with self.subTest(bad=bad), self.assertRaises(AssertionError):
                check_send_result(bad, ['B'])
        self.assertFalse(invalid_rejected({'accepted': [], 'failed': ['not-a-dict']}))
        self.assertFalse(invalid_rejected({'accepted': [], 'failed': [{'id': 'B', 'reason': ''}]}))
        self.assertTrue(invalid_rejected({'accepted': [], 'failed': [{'id': 'B', 'reason': 'closed'}]}))
        for bad_members in (None, {}, [{}], ['raw-id']):
            with self.subTest(bad_members=bad_members), self.assertRaises(AssertionError):
                check_members_result({'self': 'w1', 'members': bad_members})

    def test_malformed_keeps_broadcast_false_and_maps_ids(self):
        case = Case('malformed')
        self.assertTrue(any(m.get('broadcast') is False and m.get('to') == case.ids['B'] for m in case.malformed))
        self.assertTrue(any(m.get('broadcast') is True and m.get('to') == case.ids['B'] for m in case.malformed))
        self.assertTrue(any('to' not in m and 'broadcast' not in m for m in case.malformed))
        self.assertTrue(any(not isinstance(m.get('message'), str) for m in case.malformed))

    def test_sender_contract_rejects_alias_roster_and_split_sender(self):
        case = Case('direct')
        a, b = case.ids['A'], case.ids['B']
        payload = case.payloads['one'][0]
        for bad in (
            [{'role': 'user', 'content': f'Message from A:\n{payload}'}],
            [{'role': 'user', 'content': f'Message from {b}:\n{payload}'}],
            [{'role': 'user', 'content': f'Team members: {a}, {b}\nMessage from {b}:\n{payload}'}],
            [{'role': 'user', 'content': f'Message from {a}:'}, {'role': 'user', 'content': payload}],
        ):
            with self.subTest(bad=bad), self.assertRaisesRegex(AssertionError, 'sender identity'):
                case.check_input('one', 'B', bad, [payload], 'A')

    def test_sender_contract_accepts_roster_and_json_guidance(self):
        for content_fn in (
            lambda a, b, p: f'Team members: {a}, {b}\nMessage from {a}:\n{p}',
            lambda a, b, p: json.dumps({'sender': a, 'text': p}) + '\nPlease consider this finding in your next step.',
        ):
            case = Case('direct')
            a, b = case.ids['A'], case.ids['B']
            payload = case.payloads['one'][0]
            case.check_input('one', 'B', [{'role': 'user', 'content': content_fn(a, b, payload)}], [payload], 'A')

    def test_audit_input_catches_late_duplicate_and_broadcast_to_self(self):
        case = Case('direct')
        a = case.ids['A']
        payload = case.payloads['one'][0]
        msg = {'role': 'user', 'content': f'Message from {a}:\n{payload}'}
        case.check_input('one', 'B', [msg], [payload], 'A')
        case.audit_input('one', 'B', [msg])
        with self.assertRaisesRegex(AssertionError, 'duplicated'):
            case.audit_input('one', 'B', [msg, msg])

        bcase = Case('broadcast')
        bp = bcase.payloads['one'][0]
        bcase.call_operations['call_work'] = 'test_work'
        bcase.audit_input('one', 'A', [{'role': 'tool', 'tool_call_id': 'call_work', 'content': bp}])
        with self.assertRaisesRegex(AssertionError, 'broadcast delivered to sender'):
            bcase.audit_input('one', 'A', [
                {'role': 'tool', 'tool_call_id': 'call_work', 'content': bp},
                {'role': 'user', 'content': f'Message from {bcase.ids["A"]}:\n{bp}'},
            ])

    def test_audit_input_catches_foreign_reply_and_malformed_delivery(self):
        case = Case('isolation')
        with self.assertRaisesRegex(AssertionError, 'across teams'):
            case.audit_input('one', 'B', [{'role': 'user', 'content': case.replies['two']}])
        mcase = Case('malformed')
        with self.assertRaisesRegex(AssertionError, 'rejected malformed'):
            mcase.audit_input('one', 'B', [{'role': 'user', 'content': mcase.rejected_findings[0]}])

    def test_plain_off_omitted_and_false_handle_disabled_tools(self):
        self.assertIn('plain_off_omitted', CASES)
        self.assertIn('plain_off_false', CASES)
        for name in ('plain_off_omitted', 'plain_off_false'):
            case = Case(name)
            case.pids[('one', 'ROOT')] = 10
            case.pids[('one', 'A')] = 11
            case.pids[('one', 'B')] = 12
            root_res = case.respond({'messages': [], 'tools': [{'function': {'name': 'subagent'}}]}, 10)
            args = json.loads(root_res['tool_calls'][0]['function']['arguments'])
            if name == 'plain_off_omitted':
                self.assertNotIn('communication', args)
            else:
                self.assertIs(args.get('communication'), False)
            self.assertTrue(all('id' in t for t in args['tasks']))

            # Simulate registered-disabled: A calls team_send and gets tool_error.
            case.event('one', 'B', 'work:off_work')
            call_res = case.respond(
                {'messages': [{'role': 'user', 'content': 'ROLE:A GROUP:one'}],
                 'tools': [{'function': {'name': 'team_send'}}]},
                11,
            )
            self.assertEqual(call_res['tool_calls'][0]['function']['name'], 'team_send')
            cid = call_res['tool_calls'][0]['id']
            case.event('one', 'A', 'tool_error', toolCallId=cid)
            call_res2 = case.respond(
                {'messages': [{'role': 'user', 'content': 'ROLE:A GROUP:one'},
                              {'role': 'tool', 'tool_call_id': cid, 'content': 'disabled'}],
                 'tools': [{'function': {'name': 'team_send'}}]},
                11,
            )
            cid2 = call_res2['tool_calls'][0]['id']
            # Without tool_error or failed rejection, must fail (always-enabled mutant).
            with self.assertRaisesRegex(AssertionError, 'while disabled'):
                case.respond(
                    {'messages': [{'role': 'user', 'content': 'ROLE:A GROUP:one'},
                                  {'role': 'tool', 'tool_call_id': cid2, 'content': json.dumps({'accepted': [case.ids['B']], 'failed': []})}],
                     'tools': [{'function': {'name': 'team_send'}}]},
                    11,
                )

    def test_plain_root_checks_child_results_and_tool_errors(self):
        case = Case('plain_parallel')
        case.pids[('one', 'ROOT')] = 10
        first = case.respond({'messages': [], 'tools': [{'function': {'name': 'subagent'}}]}, 10)
        cid = first['tool_calls'][0]['id']
        with self.assertRaisesRegex(AssertionError, 'child result missing'):
            case.respond(
                {'messages': [{'role': 'tool', 'tool_call_id': cid, 'content': 'missing output'}],
                 'tools': [{'function': {'name': 'subagent'}}]},
                10,
            )
        case2 = Case('plain_parallel')
        case2.pids[('one', 'ROOT')] = 10
        first2 = case2.respond({'messages': [], 'tools': [{'function': {'name': 'subagent'}}]}, 10)
        cid2 = first2['tool_calls'][0]['id']
        case2.event('one', 'ROOT', 'tool_error', toolCallId=cid2)
        with self.assertRaisesRegex(AssertionError, 'ordinary subagent call failed'):
            case2.respond(
                {'messages': [{'role': 'tool', 'tool_call_id': cid2, 'content': ' '.join(case2.plain_results.values())}],
                 'tools': [{'function': {'name': 'subagent'}}]},
                10,
            )


if __name__ == '__main__':
    unittest.main()
