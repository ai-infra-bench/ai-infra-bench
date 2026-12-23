#!/bin/bash
set -euo pipefail

# Shared verification follows the agent phase. First terminate all remaining
# non-exempt processes owned by the agent user (mirroring verifier_lib.py,
# including Rosetta-wrapped keepalive detection on Apple Silicon amd64).
/usr/local/bin/python3 -I - <<'CLEANUP' || echo "initial agent cleanup did not converge"
import os
import pwd
import signal
import time

UID = pwd.getpwnam("agent").pw_uid
KEEPALIVE = {
    ("sleep", "infinity"),
    ("/bin/sleep", "infinity"),
    ("/usr/bin/sleep", "infinity"),
}
ROSETTA_PREFIX = "/run/rosetta/rosetta"
ROSETTA_KEEPALIVE = {
    (ROSETTA_PREFIX, "/bin/sleep", "sleep", "infinity"),
    (ROSETTA_PREFIX, "/usr/bin/sleep", "sleep", "infinity"),
    (ROSETTA_PREFIX, "/bin/sleep", "/bin/sleep", "infinity"),
    (ROSETTA_PREFIX, "/usr/bin/sleep", "/usr/bin/sleep", "infinity"),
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
            raw = stream.read()
    except OSError:
        return ()
    if not raw:
        return ()
    parts = [chunk.decode("utf-8", "replace") for chunk in raw.split(b"\x00")]
    while parts and parts[-1] == "":
        parts.pop()
    return tuple(parts)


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
    if argv in ROSETTA_KEEPALIVE:
        return bool(pid1_cmd) and pid1_cmd[0] == ROSETTA_PREFIX
    return False


pid1_start = (stat_of("/proc/1/stat") or (None, None, None))[2]
pid1_cmd = cmdline_of("/proc/1/cmdline")
clean = 0
for _ in range(100):
    pids = [entry for entry in os.listdir("/proc") if entry.isdigit() and entry != "1"]
    targets = [
        int(pid)
        for pid in pids
        if owned(pid) and not exited(pid) and not keepalive(pid, pid1_start, pid1_cmd)
    ]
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

# Protect /tests and sanitize /logs/verifier before importing any verifier code.
/usr/local/bin/python3 -I - <<'PROTECT'
import os
import shutil
import stat
from pathlib import Path

os.umask(0o022)

# Lock down /tests as root-only regular files/dirs (no symlinks, no hardlinks).
tests_root = Path("/tests")
paths = [tests_root]
for parent, dirs, files in os.walk(tests_root, followlinks=False):
    paths.extend(Path(parent) / name for name in dirs + files)
for path in paths:
    lst = path.lstat()
    if not (stat.S_ISDIR(lst.st_mode) or stat.S_ISREG(lst.st_mode)):
        raise RuntimeError(f"unsupported verifier upload entry: {path}")
    if stat.S_ISREG(lst.st_mode) and lst.st_nlink != 1:
        raise RuntimeError(f"multiply-linked verifier upload: {path}")
for path in paths:
    os.chown(path, 0, 0, follow_symlinks=False)
    os.chmod(path, 0o700 if stat.S_ISDIR(path.lstat().st_mode) else 0o600)

# Secure /logs and /logs/verifier and settle honest fail-closed reward=0 first.
logs = Path("/logs/verifier")
for directory in (Path("/logs"), logs):
    directory.mkdir(exist_ok=True)
    if not stat.S_ISDIR(directory.lstat().st_mode):
        raise RuntimeError(f"unsupported output directory: {directory}")
    os.chown(directory, 0, 0)
    os.chmod(directory, 0o755)

flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW
for name, data in (("reward.json", b'{"reward":0}\n'), ("reward.txt", b"0\n")):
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
        stream.flush()
        os.fsync(stream.fileno())

# Remove any other agent-planted artifacts in /logs/verifier except Harbor's live stdout log.
for path in list(logs.iterdir()):
    if path.name in ("reward.json", "reward.txt"):
        continue
    if path.name == "test-stdout.txt" and stat.S_ISREG(path.lstat().st_mode):
        continue
    if path.is_symlink() or not path.is_dir():
        path.unlink()
    else:
        shutil.rmtree(path)
PROTECT
chmod 700 /tests

cd /
unset PYTHONPATH PYTEST_ADDOPTS

rc=0
/usr/local/bin/python3 -I /tests/grade.py \
  --repo /workspace/torchtitan \
  --log-dir /logs/verifier \
  --agent-user agent || rc=$?

chmod -R a+rX /logs/verifier
exit 0
