"""Construction tests for the verifier, never run against a candidate."""
import os
from pathlib import Path
import socket
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'tests'))
from freeze_submission import has_uid, snapshot


class FreezeTests(unittest.TestCase):
    def test_all_uid_columns(self):
        for index in range(4):
            fields = [b'0'] * 4
            fields[index] = b'1000'
            status = b'Uid:\t' + b'\t'.join(fields) + b'\nGid:\t42\n'
            self.assertTrue(has_uid(status, 1000))
            self.assertFalse(has_uid(status, 42))
            self.assertFalse(has_uid(status, 100))

    def test_special_entries_rejected_before_copy(self):
        for kind in ('fifo', 'socket'):
            with self.subTest(kind=kind), tempfile.TemporaryDirectory() as tmp, socket.socket(socket.AF_UNIX) as sock:
                src = Path(tmp) / 'src'
                nested = src / 'python' / 'pkg'
                nested.mkdir(parents=True)
                entry = nested / kind
                if kind == 'fifo':
                    os.mkfifo(entry)
                else:
                    sock.bind(str(entry))
                with patch('freeze_submission.shutil.copytree') as copy:
                    with self.assertRaisesRegex(ValueError, 'unsupported submission entry'):
                        snapshot(src, Path(tmp) / 'dest')
                    copy.assert_not_called()
