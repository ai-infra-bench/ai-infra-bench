#!/bin/bash
set -euo pipefail

# Shared verification runs in the agent container as root.
# First secure /logs, /logs/verifier, and /tests using stdlib-only isolated Python
# before importing anything from /tests or executing candidate code.
/usr/local/bin/python -I - <<'PROTECT'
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

# Initialize reward files to 0 atomically/safely before any grading step so an
# unexpected failure always fails closed and never reuses a planted file.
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

# Lock down uploaded /tests tree as root-only and reject symlinks/specials/hardlinks.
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

# Remove any leftover agent files in /logs/verifier (except Harbor's live stdout log).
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

# Stage only the observation-only worker script in a world-readable root-owned
# directory so the unprivileged worker (uid=65534) can execute it while /tests
# stays root-only (0700/0600).
rm -rf /opt/jax-verifier
install -d -o root -g root -m 755 /opt/jax-verifier
install -o root -g root -m 644 /tests/worker.py /opt/jax-verifier/worker.py

cd /
unset PYTHONPATH PYTEST_ADDOPTS

grade_rc=0
/usr/local/bin/python -I /tests/grade.py \
  --repo /workspace/jax \
  --worker /opt/jax-verifier/worker.py \
  --agent-user agent \
  --output-dir /logs/verifier || grade_rc=$?

if [ "$grade_rc" -ne 0 ]; then
  echo "grade.py exited unexpectedly with status $grade_rc; enforcing reward=0" >&2
  /usr/local/bin/python -I - <<'FAIL_CLOSED'
import sys
from pathlib import Path
sys.path.insert(0, "/tests")
import verifier_lib
verifier_lib.write_reward_atomic(Path("/logs/verifier/reward.txt"), 0, also_write_json=True)
FAIL_CLOSED
fi

chmod -R a+rX /logs/verifier
exit 0
