#!/usr/bin/env bash
set -uo pipefail
umask 022

python_bin=
for candidate in /opt/venv/bin/python /usr/local/bin/python /usr/local/bin/python3 /usr/bin/python3; do
  if [ -x "$candidate" ] && [ "$(stat -Lc '%U:%G' "$candidate")" = "root:root" ]; then
    python_bin="$candidate"
    break
  fi
done

if [ -z "$python_bin" ]; then
  mkdir -p /logs/verifier
  rm -f /logs/verifier/rubric.json
  printf '0.0\n' > /logs/verifier/reward.txt
  printf '{"reward": 0.0}\n' > /logs/verifier/reward.json
  chmod 0644 /logs/verifier/reward.txt /logs/verifier/reward.json
  chmod -R a+rX /logs/verifier
  exit 0
fi

# Stop any leftover processes belonging to the non-root `agent` user (and any
# stray unprivileged uid=65534 worker) via shared verifier_lib.py, exempting
# PID 1 and its verified startup keepalive (including Rosetta wrappers).
stop_uid_name() {
  local target="$1"
  /usr/bin/env -i PATH=/usr/local/bin:/usr/bin:/bin "$python_bin" -I - "$target" <<'CLEANUP'
import pwd
import sys

sys.path.insert(0, "/tests")
import verifier_lib

target = sys.argv[1]
if target.isdigit():
    uid = int(target)
else:
    try:
        uid = pwd.getpwnam(target).pw_uid
    except KeyError:
        raise SystemExit(0)

verifier_lib.terminate_agent_processes(uid, max_rounds=100)
CLEANUP
}

cleanup_rc=0
stop_uid_name agent || cleanup_rc=$?

# Restrict /tests to root-only regular files/dirs (no symlinks or hardlinks),
# matching the maintainer pattern from #272/#273.
protect_rc=0
"$python_bin" -I - <<'PROTECT' || protect_rc=$?
import os
import stat
from pathlib import Path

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

# Sanitize /logs/verifier (refusing symlinks/dirs on reward artifacts) and
# fail-closed initialize 0.0 via float_reward.write_float_reward_atomic.
sanitize_rc=0
"$python_bin" -I - <<'SANITIZE' || sanitize_rc=$?
import importlib.util
import os
import stat
import sys
from pathlib import Path

logs_root = Path("/logs")
log_dir = Path("/logs/verifier")
for directory in (logs_root, log_dir):
    directory.mkdir(exist_ok=True)
    dir_fd = os.open(str(directory), os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        os.fchown(dir_fd, 0, 0)
        os.fchmod(dir_fd, 0o755)
    finally:
        os.close(dir_fd)

spec = importlib.util.spec_from_file_location("float_reward", "/tests/float_reward.py")
float_reward = importlib.util.module_from_spec(spec)
spec.loader.exec_module(float_reward)

tampered = False
dir_fd = os.open(str(log_dir), os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
try:
    for name in ("reward.txt", "rubric.json", "reward.json", "summary.json"):
        try:
            st = os.lstat(name, dir_fd=dir_fd)
        except FileNotFoundError:
            continue
        if stat.S_ISLNK(st.st_mode):
            os.unlink(name, dir_fd=dir_fd)
            if name in ("reward.txt", "rubric.json", "reward.json"):
                tampered = True
        elif stat.S_ISDIR(st.st_mode):
            quarantined = f".refused-{name}-{os.urandom(8).hex()}"
            os.rename(name, quarantined, src_dir_fd=dir_fd, dst_dir_fd=dir_fd)
            if name in ("reward.txt", "rubric.json", "reward.json"):
                tampered = True
        else:
            os.unlink(name, dir_fd=dir_fd)
finally:
    os.close(dir_fd)

float_reward.write_float_reward_atomic(log_dir / "reward.txt", 0.0, rubric=None)

if tampered:
    print("Refused pre-existing symlink or directory at reward artifact path", file=sys.stderr, flush=True)
    raise SystemExit(2)
SANITIZE

verifier_rc=0
if [ "$cleanup_rc" -eq 0 ] && [ "$protect_rc" -eq 0 ] && [ "$sanitize_rc" -eq 0 ]; then
  unset PYTHONPATH PYTEST_ADDOPTS PYTHONHOME PYTHONSTARTUP
  if [ -d /workspace/repo ] && cd /; then
    "$python_bin" -I /tests/verify_dp_supervisor.py --output /logs/verifier || verifier_rc=$?
    stop_uid_name 65534 || verifier_rc=1
    stop_uid_name agent || verifier_rc=1
  else
    verifier_rc=1
  fi
else
  verifier_rc=1
fi

if [ "$verifier_rc" -ne 0 ]; then
  "$python_bin" -I - <<'FALLBACK'
import importlib.util
from pathlib import Path

spec = importlib.util.spec_from_file_location("float_reward", "/tests/float_reward.py")
float_reward = importlib.util.module_from_spec(spec)
spec.loader.exec_module(float_reward)
float_reward.write_float_reward_atomic(Path("/logs/verifier/reward.txt"), 0.0, rubric=None)
FALLBACK
fi

chmod -R a+rX /logs/verifier
exit 0
