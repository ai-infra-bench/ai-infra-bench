"""Stop candidate processes before trusting outputs or publishing rewards."""
import os
import pathlib
import signal
import time


def stop_user_processes(uid):
    if os.geteuid() != 0 or uid == 0:
        raise RuntimeError('candidate cleanup requires root and a non-root candidate UID')
    deadline = time.monotonic() + 5
    while True:
        active = []
        for path in pathlib.Path('/proc').glob('[0-9]*/status'):
            try:
                fields = dict(line.split(':', 1) for line in path.read_text().splitlines() if ':' in line)
                if fields['State'].strip().startswith(('Z', 'X')):
                    continue
                if uid in [int(value) for value in fields['Uid'].split()]:
                    active.append(int(path.parent.name))
            except (FileNotFoundError, ProcessLookupError, KeyError):
                continue
        if not active:
            return
        for pid in active:
            try:
                os.kill(pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
        if time.monotonic() > deadline:
            raise RuntimeError('candidate processes did not stop')
        time.sleep(0.01)
