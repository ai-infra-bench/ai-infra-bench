#!/bin/bash
set -euo pipefail

# 1. Harden /logs/verifier (fail-closed reward=0) and /tests (root-only, regular files/dirs only).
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
rm -rf /opt/helion-verifier
install -d -o root -g root -m 755 /opt/helion-verifier
install -o root -g root -m 644 /tests/worker.py /opt/helion-verifier/worker.py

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
    --repo /workspace/helion \
    --worker /opt/helion-verifier/worker.py \
    --report /logs/verifier/report.json || grade_rc=$?
  stop_agent || cleanup_rc=$?
else
  echo "agent processes are still running; not grading"
fi

if [ "$cleanup_rc" -eq 0 ] && [ "$grade_rc" -eq 0 ]; then
  reward=1
else
  reward=0
fi

# 3. Publish final binary reward atomically (mode 0644) to both reward.txt and reward.json.
env -i PATH=/usr/local/bin:/usr/bin:/bin \
  /usr/local/bin/python3 -I - "$reward" "$grade_rc" "$cleanup_rc" <<'FINAL'
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, "/tests")
import verifier_lib

reward = int(sys.argv[1])
grade_rc = int(sys.argv[2])
cleanup_rc = int(sys.argv[3])

verifier_lib.write_reward_atomic(Path("/logs/verifier/reward.txt"), reward, also_write_json=False)

payload = json.dumps(
    {"reward": reward, "grade_exit_code": grade_rc, "cleanup_exit_code": cleanup_rc},
    separators=(",", ":"),
) + "\n"
flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW
tmp = Path("/logs/verifier/.reward.json.tmp")
try:
    tmp.unlink()
except FileNotFoundError:
    pass
fd = os.open(tmp, flags, 0o644)
with os.fdopen(fd, "w", encoding="utf-8") as stream:
    stream.write(payload)
    stream.flush()
    os.fsync(stream.fileno())
os.replace(tmp, Path("/logs/verifier/reward.json"))
FINAL

chmod -R a+rX /logs/verifier
exit 0
