#!/bin/bash
set -euo pipefail

# 1. Harden /tests (root-only, regular files/dirs only) and fail-closed /logs/verifier reward files.
/usr/bin/python3 -I - <<'PROTECT'
import os
import stat
from pathlib import Path

logs = Path("/logs/verifier")
logs.mkdir(parents=True, exist_ok=True)
if not stat.S_ISDIR(logs.lstat().st_mode):
    raise RuntimeError(f"unsupported output directory: {logs}")
os.umask(0o022)

rubric_entry = logs / "rubric.json"
try:
    rubric_mode = rubric_entry.lstat().st_mode
except FileNotFoundError:
    rubric_mode = None
if rubric_mode is not None and stat.S_ISDIR(rubric_mode):
    os.rename(rubric_entry, logs / f".planted-{os.urandom(8).hex()}")
elif rubric_mode is not None:
    rubric_entry.unlink()

flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW
for name, data in (("reward.txt", b"0.0\n"), ("reward.json", b'{"reward": 0.0}\n')):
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
PROTECT

chmod 700 /tests
umask 022
rm -rf /opt/mcp-verifier
install -d -o root -g root -m 755 /opt/mcp-verifier
install -o root -g root -m 644 /tests/client-driver.mjs /opt/mcp-verifier/client-driver.mjs
trap 'rm -rf /opt/mcp-verifier' EXIT

cd /
unset PYTHONPATH

# 2. Run isolated Mode B verifier; preserve its atomic float reward & rubric on exit 0,
#    and fail closed to 0.0 (removing any stale rubric.json) on unexpected failure.
verifier_rc=0
env -i PATH=/usr/local/bin:/usr/bin:/bin \
  /usr/bin/python3 -I /tests/run_verifier.py \
    --driver /opt/mcp-verifier/client-driver.mjs || verifier_rc=$?

if [ "$verifier_rc" -ne 0 ]; then
  env -i PATH=/usr/local/bin:/usr/bin:/bin \
    /usr/bin/python3 -I - <<'FAILCLOSED'
import sys
from pathlib import Path

sys.path.insert(0, "/tests")
import float_reward

float_reward.write_float_reward_atomic(
    Path("/logs/verifier/reward.txt"), 0.0, also_write_json=True, rubric=None
)
FAILCLOSED
fi

chmod -R a+rX /logs/verifier
exit 0
