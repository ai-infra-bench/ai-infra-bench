"""Run as root in the offline SDK image with the complete task mounted read-only."""
import json
import os
from pathlib import Path
import tempfile
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'tests'))
import run_verifier as verifier
from verifier_lib import terminate_agent_processes


def check_thread_group(proc):
    # A zombie leader alone does not mean the worker has stopped.
    for pid in (1, 42):
        group = proc / str(pid)
        group.mkdir(parents=True)
        (group / 'status').write_text('Uid:\t1000 1000 1000 1000\n')
        (group / 'stat').write_text(f'{pid} (leader) Z ' + '0 ' * 20)
        for tid, state in ((pid, 'Z'), (pid + 1, 'S')):
            thread = group / 'task' / str(tid)
            thread.mkdir(parents=True)
            (thread / 'stat').write_text(f'{tid} (a ) thread) {state} ' + '0 ' * 20)

    def kill(pid, sig):
        assert pid == 42
        (proc / '42/task/43/stat').write_text('43 (worker) Z ' + '0 ' * 20)

    result = terminate_agent_processes(1000, proc_root=proc, kill_fn=kill, self_pid=99, sleep_sec=0)
    assert result['killed_pids'] == [42] and result['rounds'] >= 3, result


def main():
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        check_thread_group(root / 'proc')
        marker = root / 'marker'
        marker.write_text('unchanged')
        source = root / 'source'
        source.mkdir()
        for kind in ('symlink', 'fifo'):
            path = source / kind
            if kind == 'symlink':
                path.symlink_to(marker)
            else:
                os.mkfifo(path)
            try:
                verifier.snapshot(source, root / kind)
            except ValueError as error:
                assert kind in str(error)
            else:
                raise AssertionError(f'accepted {kind}')
            path.unlink()
        verifier.LOG = root / 'logs'
        verifier.LOG.mkdir()
        (verifier.LOG / 'reward.txt').mkdir()
        (verifier.LOG / 'reward.json').symlink_to(marker)
        (verifier.LOG / 'test-stdout.txt').touch()
        verifier.initialize_logs()
        assert (verifier.LOG / 'test-stdout.txt').exists()
        assert (verifier.LOG / 'reward.txt').read_text() == '0\n'
        assert json.loads((verifier.LOG / 'reward.json').read_text()) == {'reward': 0}
        assert marker.read_text() == 'unchanged'
    print('Thread group, PID 1, unsafe inputs and stale outputs passed')


if __name__ == '__main__':
    main()
