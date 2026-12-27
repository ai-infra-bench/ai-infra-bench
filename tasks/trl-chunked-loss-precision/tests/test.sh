#!/bin/bash
set -euo pipefail
# Shared verification follows the agent phase. Stop its remaining processes first: SIGKILL every process
# of the agent user until two consecutive /proc scans find none, thread groups included, exempting only
# PID 1 and its startup keepalive. This mirrors terminate_agent_processes in verifier_lib.py and is inline
# because it runs before /tests is protected; the library confirms it below before grading.
/usr/local/bin/python -I - <<'CLEANUP' || echo "initial agent cleanup did not converge"
import os
import pwd
import signal
import time

UID = pwd.getpwnam("agent").pw_uid
KEEPALIVE = {("sleep", "infinity"), ("/bin/sleep", "infinity"), ("/usr/bin/sleep", "infinity")}
# Under Rosetta (amd64 emulation on Apple Silicon) the keepalive shows the binfmt wrapper first.
ROSETTA = "/run/rosetta/rosetta"
ROSETTA_KEEPALIVE = {
    (ROSETTA, "/bin/sleep", "sleep", "infinity"),
    (ROSETTA, "/usr/bin/sleep", "sleep", "infinity"),
    (ROSETTA, "/bin/sleep", "/bin/sleep", "infinity"),
    (ROSETTA, "/usr/bin/sleep", "/usr/bin/sleep", "infinity"),
}


def stat_of(path):
    """(state, ppid, start time) from a /proc stat file, or None."""
    try:
        with open(path, "rb") as stream:
            text = stream.read().decode("utf-8", "replace")
        fields = text[text.rfind(")") + 2 :].split()
        return fields[0], int(fields[1]), int(fields[19])
    except (OSError, IndexError, ValueError):
        return None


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
    """True when every thread of the process is a zombie."""
    try:
        tids = [tid for tid in os.listdir(f"/proc/{pid}/task") if tid.isdigit()]
    except OSError:
        state = stat_of(f"/proc/{pid}/stat")
        return state is not None and state[0] == "Z"
    states = [stat_of(f"/proc/{pid}/task/{tid}/stat") for tid in tids]
    return bool(states) and all(state is not None and state[0] == "Z" for state in states)


def cmdline(pid):
    try:
        with open(f"/proc/{pid}/cmdline", "rb") as stream:
            parts = [arg.decode("utf-8", "replace") for arg in stream.read().split(b"\0")]
    except OSError:
        return ()
    while parts and parts[-1] == "":
        parts.pop()
    return tuple(parts)


def keepalive(pid, pid1_start):
    state = stat_of(f"/proc/{pid}/stat")
    if pid1_start is None or state is None or state[1] != 1 or not 0 <= state[2] - pid1_start <= 1000:
        return False
    argv = cmdline(pid)
    if argv in KEEPALIVE:
        return True
    # The wrapped form counts only when PID 1 itself runs under Rosetta, as in verifier_lib.py.
    if argv in ROSETTA_KEEPALIVE:
        pid1 = cmdline(1)
        return bool(pid1) and pid1[0] == ROSETTA
    return False


pid1_start = (stat_of("/proc/1/stat") or (None, None, None))[2]
clean = 0
for _ in range(100):
    pids = [entry for entry in os.listdir("/proc") if entry.isdigit() and entry != "1"]
    targets = [int(pid) for pid in pids if owned(pid) and not exited(pid) and not keepalive(pid, pid1_start)]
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
# Settle the reward names before anything else can fail: a planted directory is
# moved aside in constant time, anything else is unlinked, and honest zeros are
# written, so a later failure still leaves reward 0 instead of a planted value.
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
# Discard anything else the agent left in the output directory, except Harbor's
# live log of this script.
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
umask 022
# The harness runs as the agent user, so it gets its own readable copy; /tests stays root-only.
rm -rf /opt/trl-verifier
install -d -o root -g root -m 755 /opt/trl-verifier
install -o root -g root -m 644 /tests/trl_harness.py /opt/trl-verifier/

cd /
unset PYTHONPATH PYTEST_ADDOPTS
# verifier_lib.py is root-only now. Grade only after it confirms that no agent process is left.
stop_agent() {
  /usr/local/bin/python -I -c 'import pwd, sys; sys.path.insert(0, "/tests"); import verifier_lib; verifier_lib.terminate_agent_processes(pwd.getpwnam("agent").pw_uid, max_rounds=100)'
}
pytest_rc=0
integrity_rc=0
cleanup_rc=0
stop_agent || cleanup_rc=$?
if [ "$cleanup_rc" -eq 0 ]; then
  # Trusted Python runs isolated (-I) and never imports TRL: candidate code runs only in the harness, as agent.
  PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 timeout 6000 \
    /usr/local/bin/python -I -m pytest --noconftest -c /dev/null --rootdir=/tests \
      -p no:cacheprovider -v --junitxml=/logs/verifier/junit.xml \
      /tests/test_head_loss_precision.py || pytest_rc=$?
  stop_agent || cleanup_rc=$?
  /usr/local/bin/python -I /tests/check_junit.py /logs/verifier/junit.xml 55 || integrity_rc=$?
else
  echo "agent processes are still running; not grading"
fi
if [ "$cleanup_rc" -eq 0 ] && [ "$pytest_rc" -eq 0 ] && [ "$integrity_rc" -eq 0 ]; then reward=1; else reward=0; fi
# Final rewards: temp file plus atomic rename, never following a planted link.
env -i PATH=/usr/local/bin:/usr/bin:/bin \
  /usr/local/bin/python -I - "$reward" "$pytest_rc" "$integrity_rc" "$cleanup_rc" <<'FINAL'
import os
import sys

reward, pytest_rc, integrity, cleanup = sys.argv[1:5]
final = {
    'reward.json': '{"reward":%s,"pytest_exit_code":%s,"integrity_exit_code":%s,"cleanup_exit_code":%s}\n'
    % (reward, pytest_rc, integrity, cleanup),
    'reward.txt': reward + '\n',
}
flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW
for name, text in final.items():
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
FINAL
chmod -R a+rX /logs/verifier
exit 0
