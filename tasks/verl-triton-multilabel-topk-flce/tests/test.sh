#!/bin/bash
set -euo pipefail

stop_agent() {
  /usr/local/bin/python3 -I -S /tests/trusted_python.py -c '
import pwd, sys
sys.path.insert(0, "/tests")
import verifier_lib
verifier_lib.terminate_agent_processes(pwd.getpwnam("agent").pw_uid, max_rounds=100)
verifier_lib.terminate_agent_processes(65534, max_rounds=100)
'
}

# 1. Convergently terminate all remaining non-exempt processes owned by `agent`
# or `nobody` (uid=65534) via trusted `python3 -I -S` before touching /tests or /logs/verifier.
stop_agent || echo "initial agent cleanup did not converge"

# 2. Secure /logs/verifier (fail-closed 0.0, mode 0644, unlink stale rubric.json) and /tests (root-only).
/usr/local/bin/python3 -I -S /tests/trusted_python.py - <<'PROTECT'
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

stale_rubric = logs / "rubric.json"
if stale_rubric.exists() or stale_rubric.is_symlink():
    if stale_rubric.is_dir() and not stale_rubric.is_symlink():
        shutil.rmtree(stale_rubric)
    else:
        stale_rubric.unlink()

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
        stream.flush()
        os.fsync(stream.fileno())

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

# Copy ONLY the observation worker to a world-readable root-owned staging dir;
# /tests stays strictly root-only (0700/0600).
rm -rf /opt/verl-flce-verifier
install -d -o root -g root -m 755 /opt/verl-flce-verifier
install -o root -g root -m 644 /tests/worker.py /opt/verl-flce-verifier/worker.py

cd /
unset PYTHONPATH PYTEST_ADDOPTS

grade_rc=0
cleanup_rc=0
stop_agent || cleanup_rc=$?
if [ "$cleanup_rc" -eq 0 ]; then
  ENV_ARGS=(PATH=/usr/local/bin:/usr/bin:/bin)
  [ -n "${LD_LIBRARY_PATH:-}" ] && ENV_ARGS+=(LD_LIBRARY_PATH="$LD_LIBRARY_PATH")
  [ -n "${CUDA_VISIBLE_DEVICES:-}" ] && ENV_ARGS+=(CUDA_VISIBLE_DEVICES="$CUDA_VISIBLE_DEVICES")
  [ -n "${NVIDIA_VISIBLE_DEVICES:-}" ] && ENV_ARGS+=(NVIDIA_VISIBLE_DEVICES="$NVIDIA_VISIBLE_DEVICES")
  env -i "${ENV_ARGS[@]}" \
    /usr/local/bin/python3 -I -S /tests/trusted_python.py /tests/grade.py \
      --repo /workspace/verl \
      --worker /opt/verl-flce-verifier/worker.py \
      --output /logs/verifier || grade_rc=$?
  stop_agent || cleanup_rc=$?
else
  echo "agent processes did not converge before grading; failing closed"
fi

if [ "$cleanup_rc" -ne 0 ] || [ "$grade_rc" -ne 0 ]; then
  echo "grade.py or cleanup exited non-zero (cleanup=$cleanup_rc grade=$grade_rc); publishing fail-closed reward 0.0"
  rm -f /logs/verifier/rubric.json
  env -i PATH=/usr/local/bin:/usr/bin:/bin \
    /usr/local/bin/python3 -I -S /tests/trusted_python.py - <<'FAILCLOSED'
import sys
from pathlib import Path
sys.path.insert(0, "/tests")
import float_reward
float_reward.write_float_reward_atomic(
    Path("/logs/verifier/reward.txt"),
    0.0,
    also_write_json=True,
    rubric=None,
)
FAILCLOSED
fi

chmod -R a+rX /logs/verifier
exit 0
