"""Freeze the submitted Python tree before running any untrusted imports."""
import os
from pathlib import Path
import pwd
import shutil
import signal
import stat
import sys
import time


def process_info(proc):
    fields = (proc / 'stat').read_bytes().rsplit(b') ', 1)[1].split()
    return fields[0], int(fields[1]), int(fields[19])


def stop_agent():
    uid = pwd.getpwnam('agent').pw_uid
    proc = Path('/proc')
    started = process_info(proc / '1')[2]
    clean = 0
    for _ in range(12):
        found = False
        for entry in proc.iterdir():
            if not entry.name.isdecimal() or entry.name == '1':
                continue
            try:
                status = (entry / 'status').read_bytes().splitlines()
                real_uid = next(line for line in status if line.startswith(b'Uid:')).split()[1]
                if int(real_uid) != uid:
                    continue
                state, parent, birth = process_info(entry)
                if state == b'Z' and not any(
                    process_info(thread)[0] != b'Z' for thread in (entry / 'task').iterdir()
                ):
                    continue
                if parent == 1 and 0 <= birth - started <= os.sysconf('SC_CLK_TCK'):
                    # Docker Desktop wraps amd64 processes on Apple Silicon.
                    if (entry / 'cmdline').read_bytes() in (
                        b'sleep\0infinity\0',
                        b'/run/rosetta/rosetta\0/usr/bin/sleep\0sleep\0infinity\0',
                    ):
                        continue
                # Signal the whole thread group, including when its leader exits.
                os.kill(int(entry.name), signal.SIGKILL)
                found = True
            except (FileNotFoundError, ProcessLookupError):
                continue
        clean = 0 if found else clean + 1
        if clean == 2:
            return
        time.sleep(0.05)
    raise RuntimeError('agent processes still running')


def snapshot(source, dest):
    for directory in (source.parent, source, source / 'python'):
        if not stat.S_ISDIR(directory.lstat().st_mode):
            raise ValueError(f'expected real directory: {directory}')
    dest.mkdir()
    tree = dest / 'python'
    # Never follow links while copying. Retain only relative links within the copy.
    shutil.copytree(source / 'python', tree, symlinks=True, copy_function=shutil.copyfile)
    for path in tree.rglob('*'):
        if path.is_symlink():
            if path.readlink().is_absolute() or not path.resolve().is_relative_to(tree):
                raise ValueError(f'link outside submission: {path}')
        else:
            path.chmod(0o555 if path.is_dir() else 0o444)
    tree.chmod(0o555)
    dest.chmod(0o555)


if __name__ == '__main__':
    if os.geteuid() != 0 or not Path('/opt/sglang-base.tar').is_file():
        raise SystemExit('run only inside the task verifier')
    stop_agent()
    snapshot(Path('/workspace/sglang'), Path(sys.argv[1]))
