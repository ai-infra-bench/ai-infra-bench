#!/bin/bash
set -euo pipefail
exec 2>&1

export PATH=/usr/sbin:/usr/bin:/sbin:/bin
umask 022

# 1. Harden /logs/verifier (fail-closed reward=0.0) and /tests (root-only, regular files/dirs only).
/usr/local/bin/python3 -I -B - <<'PROTECT'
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
for name, data in (("reward.txt", b"0.0\n"), ("reward.json", b'{"reward":0.0}\n')):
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

# 2. Stage ONLY worker.py and ipc_harness.py into a root-owned 0555 directory (0444 files).
chmod 700 /tests
rm -rf /opt/vllm-verifier
install -d -o root -g root -m 0755 /opt/vllm-verifier
install -d -o root -g root -m 0755 /opt/vllm-verifier/stage
install -o root -g root -m 0444 /tests/worker.py /opt/vllm-verifier/stage/worker.py
install -o root -g root -m 0444 /tests/ipc_harness.py /opt/vllm-verifier/stage/ipc_harness.py
chmod 0555 /opt/vllm-verifier/stage

cd /
unset PYTHONPATH PYTEST_ADDOPTS

# 3. Reap agent and unprivileged worker UIDs (65533, 65534) on entry and exit.
stop_unprivileged() {
  /usr/local/bin/python3 -I -B - <<'REAP'
import pwd
import sys

sys.path.insert(0, "/tests")
import phase_isolator
import verifier_lib

try:
    agent_uid = pwd.getpwnam("agent").pw_uid
except KeyError:
    agent_uid = None
if agent_uid and agent_uid != 0:
    verifier_lib.terminate_agent_processes(agent_uid, max_rounds=100)
for uid in (65533, 65534):
    phase_isolator.isolate_phase(uid, check_gpu=False)
REAP
}

cleanup_rc=0
grade_rc=0
trap 'stop_unprivileged || true; rm -rf /opt/vllm-verifier' EXIT

stop_unprivileged || cleanup_rc=$?
if [ "$cleanup_rc" -eq 0 ]; then
  timeout 1800 /usr/local/bin/python3 -I -B /tests/grade.py \
    --repo /workspace/vllm \
    --worker /opt/vllm-verifier/stage/worker.py \
    --ipc-helper /opt/vllm-verifier/stage/ipc_harness.py \
    --reward-txt /logs/verifier/reward.txt \
    --report /logs/verifier/report.json || grade_rc=$?
  stop_unprivileged || cleanup_rc=$?
else
  echo "unprivileged processes are still running; not grading"
fi

# 4. Fail closed to 0.0 (removing any stale rubric.json) if cleanup or grade.py failed.
if [ "$cleanup_rc" -ne 0 ] || [ "$grade_rc" -ne 0 ]; then
  env -i PATH=/usr/sbin:/usr/bin:/sbin:/bin \
    /usr/local/bin/python3 -I -B - <<'FAILCLOSE'
import sys
from pathlib import Path

sys.path.insert(0, "/tests")
import float_reward

float_reward.write_float_reward_atomic(
    Path("/logs/verifier/reward.txt"), 0.0, also_write_json=True, rubric=None
)
FAILCLOSE
fi

chmod -R a+rX /logs/verifier
exit 0
