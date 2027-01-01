#!/usr/bin/env bash
set -euo pipefail
exec 2>&1

# 1. Harden /logs/verifier (fail-closed reward=0.0, mode 0644) and /tests (root-only 0700).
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

chmod 700 /tests
umask 022
cd /
unset PYTHONPATH PYTEST_ADDOPTS

fail_closed() {
  local rc=$?
  # Always reap unprivileged worker UIDs 65533/65534 in case timeout terminated grade.py early.
  /usr/bin/env -i PATH=/usr/local/bin:/usr/bin:/bin \
    /usr/local/bin/python3 -I -B - <<'REAP' || true
import os
import sys
from pathlib import Path

sys.path.insert(0, "/tests")
import phase_isolator

if os.geteuid() == 0 and Path("/proc").is_dir():
    for uid in (65533, 65534):
        try:
            phase_isolator.isolate_phase(uid, check_gpu=False)
        except Exception:
            pass
REAP
  if [ "$rc" -ne 0 ]; then
    /usr/bin/env -i PATH=/usr/local/bin:/usr/bin:/bin \
      /usr/local/bin/python3 -I -B - <<'FAILCLOSED' || true
import sys
from pathlib import Path

sys.path.insert(0, "/tests")
import float_reward

float_reward.write_float_reward_atomic(
    Path("/logs/verifier/reward.txt"), 0.0, also_write_json=True, rubric=None
)
FAILCLOSED
  fi
  chmod -R a+rX /logs/verifier || true
  exit 0
}
trap fail_closed EXIT

timeout 600 /usr/local/bin/python3 -I -B /tests/grade.py \
  --repo /workspace/LMCache \
  --baseline-repo /opt/lmcache-orig \
  --reward-txt /logs/verifier/reward.txt \
  --report /logs/verifier/report.json
