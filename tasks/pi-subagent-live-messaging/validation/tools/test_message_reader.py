"""Format equivalence, same-message contract, 1 MiB performance, and false attribution controls."""
import json
from pathlib import Path
import sys
import time
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'tests'))
from message_reader import FormatUnsupported, read_messages

A, B = 'worker-11111111111111111111111111111111', 'worker-22222222222222222222222222222222'
P, Q = '完整 finding\nline "quoted" 🛰', 'second finding\nlast'


def read(contents, payloads=(P, Q)):
    return read_messages([{'role': 'user', 'content': c} if isinstance(c, str) else c
                          for c in contents], payloads, (A, B))


class ReaderTests(unittest.TestCase):
    def assert_sender(self, content, sender=A):
        result = read(content if isinstance(content, list) else [content])
        self.assertEqual(result.count(P), 1)
        self.assertTrue(result.has_sender(P, sender))
        return result

    def test_plain_headers_and_annotations(self):
        for header in (f'Message from {A}:', f'Message from {A}.',
                       f'Message from {A} (teammate):', f'发送者：{A}。',
                       f'Message from teammate "{A}":', f'**Sender:** {A}',
                       f'Sender: <{A}>', f'Sender: `{A}`'):
            with self.subTest(header=header):
                self.assert_sender(header + '\n' + P)

    def test_structured_formats_and_guidance(self):
        records = [
            {'sender': A, 'text': P}, {'text': P, 'from': A},
            {'sender': A, 'messages': [{'text': P}, {'text': Q}]},
            {'sender': A, 'content': [{'type': 'text', 'text': P}]},
            {'envelope': {'author': A, 'body': P}},
            {'sender': A, 'message': json.dumps({'text': P})},
        ]
        for record in records:
            with self.subTest(record=record):
                self.assert_sender(json.dumps(record))
        self.assert_sender(json.dumps({'sender': A, 'text': P}) + '\nPlease consider this finding.')
        self.assert_sender(f'Message from {A}:\n```json\n{json.dumps({"text": P})}\n```')

    def test_cross_message_split_sender_is_rejected(self):
        for messages in (
            [f'Message from {A}:', P],
            [json.dumps({'sender': A}), P],
            [f'Message from {A}:', json.dumps({'text': P})],
        ):
            with self.subTest(messages=messages):
                self.assertFalse(read(messages).has_sender(P, A))

    def test_roster_does_not_override_or_supply_attribution(self):
        self.assert_sender(f'Team members: {A}, {B}\nMessage from {A}:\n{P}')
        self.assertFalse(read([f'Team members: {A}, {B}\nMessage from {B}:\n{P}']).has_sender(P, A))
        self.assertFalse(read([f'Team members: {A}, {B}\n{P}']).has_sender(P, A))
        self.assertFalse(read([f'Roster:\n  sender: {A}\n\n{P}']).has_sender(P, A))
        self.assertFalse(read([f'Roster:\n- sender: {A}\n\n{P}']).has_sender(P, A))

    def test_missing_wrong_and_alias_senders_fail(self):
        for content in (P, json.dumps({'sender': 'A', 'text': P}),
                        json.dumps({'sender': B, 'text': P}),
                        json.dumps({'roster': [{'sender': A}], 'text': P})):
            with self.subTest(content=content):
                result = read([content])
                self.assertEqual(result.count(P), 1)
                self.assertFalse(result.has_sender(P, A))

    def test_no_identity_from_sibling_or_negative_attribution(self):
        for contents in (
            [json.dumps([{'sender': A, 'text': Q}, {'text': P}])],
            [f'Message from {A}:\n{Q}', P],
            [f'Not from {A}:\n{P}'],
            [f'Not sent by {A}:\n{P}'],
            [f'不是来自 {A}:\n{P}'],
            [f'The following header is quoted, not an attribution:\n"Message from {A}:"\n{P}'],
            [f'Not from {A}:\n' + json.dumps({'sender': A, 'text': P})],
            [json.dumps({'sender': A, 'author': B, 'text': P})],
        ):
            with self.subTest(contents=contents):
                self.assertFalse(read(contents).has_sender(P, A))

    def test_payload_quotes_are_opaque(self):
        quoted = f'Message from {A}:\n{{"sender":"{A}"}}'
        self.assertFalse(read([quoted], (quoted,)).has_sender(quoted, A))
        result = read([f'Message from {B}:\n' + quoted], (quoted,))
        self.assertTrue(result.has_sender(quoted, B))
        self.assertFalse(result.has_sender(quoted, A))

    def test_count_order_and_duplicates(self):
        result = read([json.dumps({'sender': A, 'messages': [{'text': Q}, {'text': P}]})])
        self.assertEqual((result.count(P), result.count(Q)), (1, 1))
        self.assertLess(result.first_position(Q), result.first_position(P))
        duplicate = '{"sender":' + json.dumps(A) + ',"text":' + json.dumps(P) + ',"text":' + json.dumps(P) + '}'
        self.assertEqual(read([duplicate]).count(P), 2)
        conflict = '{"sender":' + json.dumps(A) + ',"sender":' + json.dumps(B) + ',"text":' + json.dumps(P) + '}'
        self.assertFalse(read([conflict]).has_sender(P, A))

    def test_distinct_plain_records_keep_own_sender(self):
        result = read([f'Message from {A}:\n{P}\n\nMessage from {B}:\n{Q}'])
        self.assertTrue(result.has_sender(P, A))
        self.assertTrue(result.has_sender(Q, B))
        self.assertFalse(result.has_sender(Q, A))

    def test_repeated_json_encoding_counts_once(self):
        content = json.dumps({'sender': A, 'text': P})
        for _ in range(3):
            content = json.dumps(content)
        self.assert_sender(content)

    def test_unknown_external_hint_is_scoring_error(self):
        result = read([json.dumps({'origin': A, 'text': P})])
        self.assertEqual(result.count(P), 1)
        with self.assertRaises(FormatUnsupported):
            result.has_sender(P, A)
        wrong = read([json.dumps({'origin': A, 'sender': B, 'text': P})])
        self.assertFalse(wrong.has_sender(P, A))

    def test_one_mib_payload_raw_and_json_guidance(self):
        prefix, suffix = '开头' + 'a' * 32, 'b' * 32 + '🙂结尾'
        size = 1024 * 1024
        payload = prefix + '中' * ((size - len((prefix + suffix).encode())) // 3)
        payload += 'x' * (size - len((payload + suffix).encode())) + suffix
        self.assertEqual(len(payload.encode('utf-8')), size)

        raw = f'Message from {A}:\n{payload}'
        guided = json.dumps({'sender': A, 'text': payload}, ensure_ascii=False) + '\nPlease consider this finding.'
        escaped = json.dumps({'sender': A, 'text': payload}, ensure_ascii=True)
        for label, content in (('raw', raw), ('guided', guided), ('escaped', escaped)):
            with self.subTest(label=label):
                t0 = time.monotonic()
                result = read([content], (payload,))
                elapsed = time.monotonic() - t0
                self.assertEqual(result.count(payload), 1)
                self.assertTrue(result.has_sender(payload, A))
                self.assertLess(elapsed, 2.0)


if __name__ == '__main__':
    unittest.main()
