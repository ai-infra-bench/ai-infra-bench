#!/bin/bash
set -euo pipefail

# 1. Harden /logs/verifier (fail-closed reward=0.0) and /tests (root-only, regular files/dirs only).
/usr/local/bin/python3 -I - <<'PROTECT'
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

chmod 700 /tests
umask 022
rm -rf /opt/vllm-verifier
install -d -o root -g root -m 755 /opt/vllm-verifier
install -o root -g root -m 644 /tests/worker.py /opt/vllm-verifier/worker.py

cd /
unset PYTHONPATH PYTEST_ADDOPTS

# 2. Convergently terminate all non-exempt agent-uid processes via shared verifier_lib.py.
stop_agent() {
  /usr/local/bin/python3 -I -c 'import pwd, sys; sys.path.insert(0, "/tests"); import verifier_lib; verifier_lib.terminate_agent_processes(pwd.getpwnam("agent").pw_uid, max_rounds=100)'
}

grade_rc=0
cleanup_rc=0
stop_agent || cleanup_rc=$?
if [ "$cleanup_rc" -eq 0 ]; then
  timeout 1800 /usr/local/bin/python3 -I /tests/grade.py \
    --repo /workspace/vllm \
    --worker /opt/vllm-verifier/worker.py \
    --report /logs/verifier/report.json || grade_rc=$?
  stop_agent || cleanup_rc=$?
else
  echo "agent processes are still running; not grading"
fi

# 3. Preserve grade.py's atomic float reward & rubric on normal completion;
#    fail-closed to 0.0 (clearing any stale rubric.json) on early/post-grade failure.
if [ "$cleanup_rc" -ne 0 ] || [ "$grade_rc" -ne 0 ]; then
  env -i PATH=/usr/local/bin:/usr/bin:/bin \
    /usr/local/bin/python3 -I - <<'FAILCLOSED'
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
