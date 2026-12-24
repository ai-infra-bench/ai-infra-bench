#!/bin/bash
set -euo pipefail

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

# #134: reap any leftover agent processes convergently before grading.
/usr/local/bin/python3 -I - <<'REAP'
import pwd, sys
sys.path.insert(0, "/tests")
import verifier_lib
verifier_lib.terminate_agent_processes(pwd.getpwnam("agent").pw_uid, max_rounds=10)
REAP

rc=0
/usr/local/bin/python3 -I /tests/grade.py \
  --repo /workspace/pytorch \
  --log-dir /logs/verifier \
  --agent-user agent || rc=$?

chmod -R a+rX /logs/verifier
exit 0
