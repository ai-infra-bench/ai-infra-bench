#!/bin/bash
set -euo pipefail
# Shared verification follows the agent phase. Stop its remaining processes first: SIGKILL every process
# of the agent user until two consecutive /proc scans find none, thread groups included, exempting only
# PID 1 and its verified startup keepalive (including Rosetta binfmt wrapper).
/usr/local/bin/python -I - <<'CLEANUP' || echo "initial agent cleanup did not converge"
import os
import pwd
import signal
import time

UID = pwd.getpwnam("agent").pw_uid
ROSETTA = "/run/rosetta/rosetta"
KEEPALIVE = {
    ("sleep", "infinity"),
    ("/bin/sleep", "infinity"),
    ("/usr/bin/sleep", "infinity"),
}
ROSETTA_KEEPALIVE = {
    (ROSETTA, "/bin/sleep", "sleep", "infinity"),
    (ROSETTA, "/usr/bin/sleep", "sleep", "infinity"),
    (ROSETTA, "/bin/sleep", "/bin/sleep", "infinity"),
    (ROSETTA, "/usr/bin/sleep", "/usr/bin/sleep", "infinity"),
}


def stat_of(path):
    try:
        with open(path, "rb") as stream:
            text = stream.read().decode("utf-8", "replace")
        fields = text[text.rfind(")") + 2 :].split()
        return fields[0], int(fields[1]), int(fields[19])
    except (OSError, IndexError, ValueError):
        return None


def cmdline_of(path):
    try:
        with open(path, "rb") as stream:
            return tuple(arg.decode("utf-8", "replace") for arg in stream.read().split(b"\0") if arg)
    except OSError:
        return ()


def owned(pid):
    try:
        with open(f"/proc/{pid}/status", "rb") as stream:
            for line in stream.read().decode("utf-8", "replace").splitlines():
                if line.startswith("Uid:"):
                    return UID in {int(value) for value in line.split()[1:]}
    except (OSError, ValueError):
        pass
    return False


def exited(pid):
    try:
        tids = [tid for tid in os.listdir(f"/proc/{pid}/task") if tid.isdigit()]
    except OSError:
        state = stat_of(f"/proc/{pid}/stat")
        return state is not None and state[0] == "Z"
    states = [stat_of(f"/proc/{pid}/task/{tid}/stat") for tid in tids]
    return bool(states) and all(state is not None and state[0] == "Z" for state in states)


def keepalive(pid, pid1_start, pid1_cmd):
    state = stat_of(f"/proc/{pid}/stat")
    if pid1_start is None or state is None or state[1] != 1 or not 0 <= state[2] - pid1_start <= 1000:
        return False
    argv = cmdline_of(f"/proc/{pid}/cmdline")
    if argv in KEEPALIVE:
        return True
    if argv in ROSETTA_KEEPALIVE and pid1_cmd and pid1_cmd[0] == ROSETTA:
        return True
    return False


pid1_start = (stat_of("/proc/1/stat") or (None, None, None))[2]
pid1_cmd = cmdline_of("/proc/1/cmdline")
clean = 0
for _ in range(100):
    pids = [entry for entry in os.listdir("/proc") if entry.isdigit() and entry != "1"]
    targets = [int(pid) for pid in pids if owned(pid) and not exited(pid) and not keepalive(pid, pid1_start, pid1_cmd)]
    if not targets:
        clean += 1
        if clean == 2:
            raise SystemExit(0)
    else:
        clean = 0
        for pid in targets:
            try:
                os.kill(pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
    time.sleep(0.05)
raise SystemExit(1)
CLEANUP

/usr/local/bin/python -I - <<'PROTECT'
import os
import shutil
import stat
from pathlib import Path

logs = Path('/logs/verifier')
for directory in (Path('/logs'), logs):
    directory.mkdir(exist_ok=True)
    if not stat.S_ISDIR(directory.lstat().st_mode):
        raise RuntimeError(f'unsupported output directory: {directory}')
    os.chown(directory, 0, 0)
    os.chmod(directory, 0o755)
os.umask(0o022)
# Settle the reward names before anything else can fail (#128 fail-closed dual rewards).
flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW
for name, data in (('reward.json', b'{"reward":0}\n'), ('reward.txt', b'0\n')):
    entry = logs / name
    try:
        mode = entry.lstat().st_mode
    except FileNotFoundError:
        mode = None
    if mode is not None and stat.S_ISDIR(mode):
        os.rename(entry, logs / f'.planted-{os.urandom(8).hex()}')
    elif mode is not None:
        entry.unlink()
    fd = os.open(entry, flags, 0o644)
    with os.fdopen(fd, 'wb') as stream:
        stream.write(data)
        stream.flush()
        os.fsync(stream.fileno())

root = Path('/tests')
paths = [root]
for parent, dirs, files in os.walk(root, followlinks=False):
    paths.extend(Path(parent) / name for name in dirs + files)
for path in paths:
    mode = path.lstat().st_mode
    if not (stat.S_ISDIR(mode) or stat.S_ISREG(mode)):
        raise RuntimeError(f'unsupported verifier upload entry: {path}')
    if stat.S_ISREG(mode) and path.stat().st_nlink != 1:
        raise RuntimeError(f'multiply-linked verifier upload: {path}')
for path in paths:
    os.chown(path, 0, 0, follow_symlinks=False)
    os.chmod(path, 0o700 if path.is_dir() else 0o600)

for path in logs.iterdir():
    if path.name in ('reward.json', 'reward.txt'):
        continue
    if path.name == 'test-stdout.txt' and stat.S_ISREG(path.lstat().st_mode):
        continue
    if path.is_symlink() or not path.is_dir():
        path.unlink()
    else:
        shutil.rmtree(path)
PROTECT
chmod 700 /tests
umask 022

# Stage the unprivileged observation worker in a root-owned readable directory; /tests stays 0700.
rm -rf /opt/torchtitan-verifier
install -d -o root -g root -m 755 /opt/torchtitan-verifier
install -o root -g root -m 644 /tests/worker.py /opt/torchtitan-verifier/worker.py

cd /
unset PYTHONPATH PYTEST_ADDOPTS

grade_rc=0
/usr/local/bin/python -I /tests/grade.py \
  --repo /workspace/torchtitan \
  --worker /opt/torchtitan-verifier/worker.py \
  --output /logs/verifier || grade_rc=$?

if [ "$grade_rc" -ne 0 ]; then
  env -i PATH=/usr/local/bin:/usr/bin:/bin \
    /usr/local/bin/python -I - <<'FAILCLOSED'
import os

flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW
for name, text in (('reward.txt', '0\n'), ('reward.json', '{"reward":0}\n')):
    tmp = f'/logs/verifier/.{name}.tmp'
    try:
        os.unlink(tmp)
    except FileNotFoundError:
        pass
    fd = os.open(tmp, flags, 0o644)
    with os.fdopen(fd, 'w') as stream:
        stream.write(text)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(tmp, f'/logs/verifier/{name}')
FAILCLOSED
fi

chmod -R a+rX /logs/verifier
exit 0
