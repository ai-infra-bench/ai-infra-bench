#!/bin/bash
set -euo pipefail

# Stop lingering agent processes before touching /tests or /logs/verifier.
/usr/bin/python3 -I - <<'CLEANUP' || echo "initial agent cleanup did not converge"
import os
import pwd
import signal
import time

UID = pwd.getpwnam("agent").pw_uid
KEEPALIVE = {("sleep", "infinity"), ("/bin/sleep", "infinity"), ("/usr/bin/sleep", "infinity")}
ROSETTA = "/run/rosetta/rosetta"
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

# Lock down /tests as root-only and initialize honest 0.0 reward files (and unlink stale rubric.json).
chmod 700 /tests
/usr/bin/python3 -I - <<'PROTECT'
import os
import shutil
import stat
from pathlib import Path

logs = Path("/logs/verifier")
for directory in (Path("/logs"), logs):
    directory.mkdir(exist_ok=True)
    if not stat.S_ISDIR(directory.lstat().st_mode):
        raise RuntimeError(f"unsupported output directory: {directory}")
    os.chown(directory, 0, 0)
    os.chmod(directory, 0o755)
os.umask(0o022)

rubric_path = logs / "rubric.json"
if rubric_path.exists() or rubric_path.is_symlink():
    if stat.S_ISDIR(rubric_path.lstat().st_mode):
        os.rename(rubric_path, logs / f".planted-rubric-{os.urandom(8).hex()}")
    else:
        rubric_path.unlink()

flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW
for name, data in (("reward.json", b'{"reward": 0.0}\n'), ("reward.txt", b"0.0\n")):
    entry = logs / name
    try:
        mode = entry.lstat().st_mode
    except FileNotFoundError:
        mode = None
    if mode is not None and stat.S_ISDIR(mode):
        os.rename(entry, logs / f".planted-{os.urandom(8).hex()}")
    elif mode is not None:
        entry.unlink()
    fd = os.open(entry, flags, 0o644)
    with os.fdopen(fd, "wb") as stream:
        stream.write(data)

root = Path("/tests")
paths = [root]
for parent, dirs, files in os.walk(root, followlinks=False):
    paths.extend(Path(parent) / name for name in dirs + files)
for path in paths:
    mode = path.lstat().st_mode
    if not (stat.S_ISDIR(mode) or stat.S_ISREG(mode)):
        raise RuntimeError(f"unsupported verifier upload entry: {path}")
    if stat.S_ISREG(mode) and path.stat().st_nlink != 1:
        raise RuntimeError(f"multiply-linked verifier upload: {path}")
for path in paths:
    os.chown(path, 0, 0, follow_symlinks=False)
    os.chmod(path, 0o700 if path.is_dir() else 0o600)

for path in logs.iterdir():
    if path.name in ("reward.json", "reward.txt"):
        continue
    if path.name == "test-stdout.txt" and stat.S_ISREG(path.lstat().st_mode):
        continue
    if path.is_symlink() or not path.is_dir():
        path.unlink()
    else:
        shutil.rmtree(path)
PROTECT

umask 022
cd /
unset PYTHONPATH PYTEST_ADDOPTS LD_PRELOAD LD_LIBRARY_PATH

stop_agent() {
  /usr/bin/python3 -I -c 'import pwd, sys; sys.path.insert(0, "/tests"); import verifier_lib; verifier_lib.terminate_agent_processes(pwd.getpwnam("agent").pw_uid, max_rounds=100)'
}

cleanup_rc=0
grade_rc=0
stop_agent || cleanup_rc=$?
if [ "$cleanup_rc" -eq 0 ]; then
  env -i \
    PATH=/usr/local/bin:/usr/bin:/bin \
    PKG_CONFIG_PATH=/usr/local/lib/pkgconfig:/usr/lib/x86_64-linux-gnu/pkgconfig \
    /usr/bin/python3 -I /tests/grade.py || grade_rc=$?
  stop_agent || cleanup_rc=$?
else
  echo "agent processes are still running; not grading" >&2
fi

if [ "$cleanup_rc" -ne 0 ] || [ "$grade_rc" -ne 0 ]; then
  env -i PATH=/usr/local/bin:/usr/bin:/bin \
    /usr/bin/python3 -I - <<'FALLBACK'
import sys
from pathlib import Path
sys.path.insert(0, "/tests")
from float_reward import write_float_reward_atomic
write_float_reward_atomic(Path("/logs/verifier/reward.txt"), 0.0, rubric=None)
FALLBACK
fi

chmod -R a+rX /logs/verifier
exit 0
