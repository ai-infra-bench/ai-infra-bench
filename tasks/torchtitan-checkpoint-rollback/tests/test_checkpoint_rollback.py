"""Trusted grader. Run with isolated Python, without site or candidate imports."""
import hashlib
import json
import os
import posixpath
import re
import secrets
import stat
import subprocess
import sys
import unittest
from contextlib import contextmanager
from pathlib import Path


class Worker:
    def __init__(self):
        home = str(Path.cwd() / 'home')
        self.process = subprocess.Popen(
            ['/usr/bin/setpriv', '--reuid=nobody', '--regid=nogroup', '--clear-groups',
             '--no-new-privs', sys.executable, '-I', '-B', 'worker.py', str(Path.cwd() / 'candidate')],
            env={'PATH': '/usr/local/bin:/usr/bin:/bin', 'HOME': home, 'TMPDIR': home,
                 'OMP_NUM_THREADS': '1'}, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
        )

    def send(self, operation, *args, **kwargs):
        self.nonce = secrets.token_hex(16)
        message = json.dumps([self.nonce, operation, args, kwargs])
        self.process.stdin.write(message.encode() + b'\n')
        self.process.stdin.flush()

    def receive(self):
        line = self.process.stdout.readline(1024 * 1024)
        if not line.endswith(b'\n'):
            raise RuntimeError(f'missing or oversized observation (exit={self.process.poll()})')
        response = json.loads(line)
        if not isinstance(response, list) or len(response) != 2 or response[0] != self.nonce:
            raise ValueError('invalid or out-of-order observation')
        return response[1]

    def __call__(self, *args, **kwargs):
        self.send(*args, **kwargs)
        return self.receive()

    def finish(self):
        try:
            self('stop')
            self.process.stdin.close()
            if self.process.wait(timeout=60) != 0 or self.process.stdout.read(1):
                raise RuntimeError('abnormal worker termination or extra observations')
        finally:
            self.process.kill()
            self.process.wait()


def local_tree(folder):
    # Only read bytes, never deserialize checkpoint data. Open each component
    # relative to an already-open directory; the worker can change entries.
    tree = {}
    flags = os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK

    def visit(directory, prefix):
        for name in os.listdir(directory):
            path = prefix + name
            fd = os.open(name, flags, dir_fd=directory)
            try:
                info = os.fstat(fd)
                if stat.S_ISDIR(info.st_mode):
                    tree[path] = 'dir'
                    visit(fd, path + '/')
                elif stat.S_ISREG(info.st_mode) and info.st_size <= 16 * 1024 * 1024:
                    with os.fdopen(fd, 'rb', closefd=False) as stream:
                        tree[path] = hashlib.file_digest(stream, 'sha256').hexdigest()
                else:
                    raise ValueError('invalid fixture file')
            finally:
                os.close(fd)

    home = os.open('home', flags | os.O_DIRECTORY)
    try:
        try:
            root = os.open(folder, flags | os.O_DIRECTORY, dir_fd=home)
        except FileNotFoundError:
            return None
        try:
            visit(root, '')
        finally:
            os.close(root)
    finally:
        os.close(home)
    return tree


def active(path):
    return re.fullmatch(r'exports|step-(0|[1-9][0-9]*)', path.split('/')[0]) is not None


def subtree(tree, name):
    return {p: v for p, v in tree.items() if p.startswith(name + '/')}


class CheckpointRollbackVerifierTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.worker = Worker()
        cls.addClassCleanup(cls.worker.finish)

    @contextmanager
    def scenario(self, backend, remote=False):
        self.backend = backend
        self.remote = remote
        name = secrets.token_hex(16)
        self.folder = f'memory://{name}/checkpoint' if remote else str(Path.cwd() / 'home' / name)
        with self.subTest(backend=backend, remote=remote):
            yield

    def scenarios(self, remote=False):
        for backend in ('dcp', 'tc'):
            yield self.scenario(backend)
        if remote:
            yield self.scenario('dcp', True)

    def tree(self):
        if not self.remote:
            return local_tree(Path(self.folder).name)
        tree = self.worker('remote_tree', self.folder)
        self.assertIsInstance(tree, dict)
        for path, digest in tree.items():
            self.assertNotRegex(path, r'(^|/)(\.{0,2})(/|$)')
            self.assertRegex(digest, r'^[0-9a-f]{64}$')
        return tree

    def config(self, folder=None, **options):
        return dict(folder=folder or self.folder, interval=1, keep_latest_k=0,
                    initial_load_model_only=False, last_save_model_only=False) | options

    @contextmanager
    def manager(self, **options):
        key = secrets.token_hex(8)
        self.worker('create', key, self.backend, self.config(**options))
        try:
            yield key
        finally:
            self.worker('close', key)

    def save(self, key, *steps, **options):
        for step in steps:
            prepare = self.backend == 'tc' and not options.get('last') and not options.get('pending')
            args = {'value': step, 'prepare': prepare} | options
            result = self.worker('save', key, step, **args)
            if not prepare:
                self.assertIs(result, True)

    def seed(self, *steps):
        with self.manager() as writer:
            self.save(writer, *steps)

    def state(self, obs, value):
        self.assertEqual(obs['values'], [value] * 3)
        self.assertEqual(obs['weights'], [[float(value)] * 2] * 2)
        self.assertEqual(obs['dtype'], 'torch.float32')
        self.assertEqual(obs['device'], 'cpu')

    def loaded(self, obs, value):
        self.assertIsNone(obs['error'])
        self.assertIs(obs['result'], True)
        self.state(obs, value)

    def load(self, key, step, expected, **kwargs):
        self.loaded(self.worker('load', key, step, **kwargs), expected)

    def raised(self, obs, *classes):
        self.assertIsNone(obs['result'])
        self.assertIsInstance(obs['error'], list)
        self.assertTrue(set(classes).intersection(obs['error']), obs)

    def archived(self, tree, *originals):
        hashes = {digest for path, digest in tree.items() if not active(path)}
        for original in originals:
            expected = set(original.values()) - {'dir'}
            self.assertTrue(expected, 'missing original checkpoint files')
            self.assertFalse(expected - hashes, 'missing archived checkpoint bytes')

    def test_rollback_archives_newer_checkpoints_and_skips_them_on_restart(self):
        for scenario in self.scenarios():
            with scenario, self.manager() as key:
                self.save(key, 2, 6)
                original = subtree(self.tree(), 'step-6')
                self.load(key, 2, 2, sentinel=-99)
                tree = self.tree()
                self.assertNotIn('step-6', tree)
                self.archived(tree, original)
                self.load(key, -1, 2, sentinel=-99)
                self.save(key, 6)
                tree = self.tree()
                self.assertEqual(tree['step-6'], 'dir')
                self.archived(tree, original)
                self.load(key, -1, 6, sentinel=-99)

    def test_rollback_archives_incomplete_and_staging_entries(self):
        for scenario in self.scenarios():
            with scenario, self.manager() as key:
                self.save(key, 2, 6)
                markers = ['step-8'] + (['tmp_step-9'] if self.backend == 'tc' else [])
                untouched = ['exports/step-10', 'step-11.partial']
                for name in markers + untouched:
                    self.worker('marker', self.folder + '/' + name, secrets.token_hex(16))
                before = self.tree()
                self.load(key, 2, 2)
                tree = self.tree()
                for name in ['step-6'] + markers:
                    self.assertNotIn(name, tree)
                    self.archived(tree, subtree(before, name))
                for name in untouched:
                    path = name + '/marker'
                    self.assertEqual(tree[path], before[path])

    def test_repeated_rollback_preserves_each_archived_generation(self):
        for scenario in self.scenarios():
            with scenario, self.manager() as key:
                self.save(key, 2, 6)
                first = subtree(self.tree(), 'step-6')
                self.load(key, 2, 2)
                self.assertNotIn('step-6', self.tree())
                self.save(key, 60)
                self.worker('rename', self.folder + '/step-60', self.folder + '/step-6')
                second = subtree(self.tree(), 'step-6')
                self.assertTrue(set(first.values()) - set(second.values()))
                self.load(key, 2, 2)
                self.archived(self.tree(), first, second)
                self.load(key, -1, 2, sentinel=-99)
                self.save(key, 4)
                self.load(key, -1, 4, sentinel=-99)

    def test_two_rank_rollback(self):
        # Issue each collective to both processes before waiting for either.
        peer = Worker()
        self.addCleanup(peer.finish)
        workers = (self.worker, peer)

        def both(op, *args, **kwargs):
            for worker in workers:
                worker.send(op, *args, **kwargs)
            return [worker.receive() for worker in workers]

        with self.scenario('dcp'):
            for rank, worker in enumerate(workers):
                worker.send('group', rank, self.folder + '-store')
            for worker in workers:
                worker.receive()
            try:
                both('create', 'shared', 'dcp', self.config())
                for step in (2, 6):
                    for saved in both('save', 'shared', step, value=step):
                        self.assertIs(saved, True)
                before = subtree(self.tree(), 'step-6')
                for rank, worker in enumerate(workers):
                    worker.send('load', 'shared', 2, reject=rank == 1)
                observations = [worker.receive() for worker in workers]
                for rank, obs in enumerate(observations):
                    self.raised(obs, 'Exception', 'CheckpointException')
                    self.assertEqual('weights' in obs['faults'], rank == 1)
                self.assertEqual(subtree(self.tree(), 'step-6'), before)
                both('close', 'shared')
                both('create', 'shared', 'dcp', self.config())
                for step, value in ((-1, 6), (2, 2)):
                    for obs in both('load', 'shared', step):
                        self.loaded(obs, value)
                tree = self.tree()
                self.assertNotIn('step-6', tree)
                self.archived(tree, before)
                self.worker('marker', self.folder + '/step-7', 'pending')
                self.worker('chmod', self.folder, 0o555)
                try:
                    for obs in both('load', 'shared', 2, sentinel=-99):
                        self.raised(obs, 'Exception')
                        self.state(obs, -99)
                finally:
                    self.worker('chmod', self.folder, 0o755)
                both('close', 'shared')
            finally:
                both('destroy')

    def test_retention_after_rollback(self):
        for scenario in self.scenarios():
            with scenario:
                self.seed(1, 2, 6)
                original = subtree(self.tree(), 'step-6')
                with self.manager(keep_latest_k=2) as key:
                    self.load(key, 2, 2)
                    self.assertNotIn('step-6', self.tree())
                    self.save(key, 6, value=66, last=True, mock_rank=True)
                tree = self.tree()
                self.assertNotIn('step-1', tree)
                for step in (2, 6):
                    self.assertEqual(tree[f'step-{step}'], 'dir')
                self.archived(tree, original)
                with self.manager() as reader:
                    self.load(reader, -1, 66)

    def test_failed_explicit_load_does_not_archive(self):
        for scenario in self.scenarios():
            with scenario, self.manager() as key:
                self.raised(self.worker('load', key, 2), 'FileNotFoundError')
                self.assertIsNone(self.tree())
                self.save(key, 6)
                before = self.tree()
                self.raised(self.worker('load', key, 2), 'FileNotFoundError')
                self.assertEqual(before, self.tree())
                self.worker('marker', self.folder + '/step-2', None)
                before = self.tree()
                self.raised(self.worker('load', key, 2), 'ValueError')
                self.assertEqual(before, self.tree())
                self.assertEqual(before['step-6'], 'dir')

    def test_load_only_does_not_archive(self):
        for scenario in self.scenarios():
            with scenario:
                self.seed(2, 6)
                before = self.tree()
                with self.manager(load_only=True) as key:
                    self.load(key, 2, 2)
                    self.assertIs(self.worker('save', key, 3), False)
                self.assertEqual(before, self.tree())

    def test_latest_explicit_and_automatic_resume_still_load(self):
        for scenario in self.scenarios():
            with scenario, self.manager() as key:
                self.save(key, 2, 6)
                before = self.tree()
                for step in (6, -1):
                    self.load(key, step, 6, sentinel=-99)
                self.assertEqual(before, self.tree())

    def test_remote_dcp_rollback_archives_with_fsspec(self):
        with self.scenario('dcp', True), self.manager() as key:
            self.save(key, 2, 6)
            original = subtree(self.tree(), 'step-6')
            self.load(key, 2, 2)
            self.assertIs(self.worker('exists', self.folder + '/step-6'), False)
            tree = self.tree()
            self.archived(tree, original)
            paths = [posixpath.dirname(p) for p in tree if p.endswith('/.metadata') and not active(p)]
            self.assertEqual(len(paths), 1)
            with self.manager(folder=self.folder + '-fresh', initial_load_path=self.folder + '/' + paths[0]) as reader:
                self.load(reader, None, 6)
            self.load(key, -1, 2, sentinel=-99)
            self.save(key, 6)
            self.archived(self.tree(), original)
            self.load(key, -1, 6, sentinel=-99)

    def test_interrupted_archive_keeps_previous_run(self):
        for scenario in self.scenarios():
            with scenario:
                self.seed(4, 8, 11, 15)
                before = self.tree()
                originals = {name: subtree(before, name) for name in ('step-8', 'step-11', 'step-15')}
                paths = [self.folder + '/' + name for name in originals]
                with self.manager() as key:
                    obs = self.worker('load', key, 4, sentinel=-99, interrupt=paths)
                    loaded = obs['result'] is True
                    if loaded:
                        self.loaded(obs, 4)
                    else:
                        self.assertEqual(obs['faults'], ['move'])
                        self.state(obs, -99)
                        tree = self.tree()
                        for name, original in originals.items():
                            self.assertEqual(subtree(tree, name), original)
                with self.manager() as key:
                    self.load(key, -1, 4 if loaded else 15)
                    if not loaded:
                        self.load(key, 4, 4)
                tree = self.tree()
                for name in originals:
                    self.assertNotIn(name, tree)
                self.archived(tree, *originals.values())

    def test_failed_restore_preserves_restart_and_retry(self):
        def active_files():
            return {p: v for p, v in self.tree().items() if p.startswith('step-')}

        for scenario in self.scenarios(remote=True):
            with scenario:
                self.seed(3, 7, 12)
                suffix = '*.distcp' if self.backend == 'dcp' else 'model_*.pt'
                self.assertTrue(self.worker('corrupt', self.folder + '/step-3/' + suffix))
                before = active_files()
                with self.manager() as key:
                    self.raised(self.worker('load', key, 3), 'Exception', 'CheckpointException')
                self.assertEqual(active_files(), before)
                with self.manager() as key:
                    self.load(key, -1, 12)
                self.worker('repair')
                for step in (3, -1):
                    with self.manager() as key:
                        self.load(key, step, 3)

    def test_replay_versions_survive_retention(self):
        for scenario in self.scenarios(remote=True):
            with scenario:
                self.seed(8)
                start = 100 + secrets.randbelow(100000)
                for i in range(3):
                    if i:
                        with self.manager() as key:
                            self.load(key, 8, 8)
                    with self.manager() as key:
                        self.load(key, -1, 8)
                        self.save(key, 9, value=start + i, last=True)
                for step in (10, 11):
                    with self.manager(keep_latest_k=2) as key:
                        self.load(key, -1, start + 2 if step == 10 else 10)
                        self.save(key, step, last=True, mock_rank=True)
                marker = '.metadata' if self.backend == 'dcp' else 'metadata.pkl'
                roots = {posixpath.dirname(p) for p in self.tree() if posixpath.basename(p) == marker}
                current = {p for p in roots if active(p)}
                self.assertEqual(current, {'step-10', 'step-11'})
                recovered = []
                for path in roots - current:
                    with self.manager(folder=self.folder + '-inspect', initial_load_path=self.folder + '/' + path) as key:
                        obs = self.worker('load', key)
                        value = obs['values'][2]
                        self.loaded(obs, value)
                        recovered.append(value)
                self.assertCountEqual(recovered, [start, start + 1])

    def test_retention_protects_current_and_future_entries(self):
        for scenario in self.scenarios():
            with scenario:
                self.seed(1, 2, 8)
                tc = self.backend == 'tc'
                self.worker('marker', self.folder + '/step-9', 'incomplete future')
                if tc:
                    self.worker('marker', self.folder + '/tmp_step-10', 'staging future')
                before = subtree(self.tree(), 'step-8')
                with self.manager(keep_latest_k=2) as key:
                    self.save(key, 4, mock_rank=True, pending=tc)
                tree = self.tree()
                self.assertNotIn('step-1', tree)
                for name in ('step-2', 'step-8', 'step-9', 'tmp_step-10' if tc else 'step-4'):
                    self.assertEqual(tree[name], 'dir')
                self.assertEqual(before, subtree(tree, 'step-8'))

    def test_fresh_folder_initial_load_then_restart_uses_new_run(self):
        for scenario in self.scenarios():
            with scenario:
                self.seed(2, 6)
                before = self.tree()
                new = self.folder + '-new'
                initial = self.folder + '/step-2'
                with self.manager(folder=new, initial_load_path=initial) as key:
                    self.load(key, None, 2)
                    self.save(key, 4)
                with self.manager(folder=new, initial_load_path=initial) as key:
                    self.load(key, None, 4)
                with self.manager(folder=new) as key:
                    self.load(key, None, 4)
                self.assertEqual(before, self.tree())
