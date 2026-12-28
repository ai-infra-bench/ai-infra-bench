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

# Stop any leftover processes belonging to the non-root `agent` user before
# locking /tests and sanitizing /logs/verifier, exempting PID 1 and its
# verified startup keepalive (including Rosetta wrappers on emulated hosts).
stop_agent() {
  "$python_bin" -I - <<'CLEANUP'
import os
import pwd
import signal
import time

try:
    UID = pwd.getpwnam("agent").pw_uid
except KeyError:
    raise SystemExit(0)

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
        rparen = text.rfind(")")
        if rparen == -1:
            return None
        fields = text[rparen + 2 :].split()
        if len(fields) < 20 or len(fields[0]) != 1:
            return None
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


def keepalive(pid, pid1_start):
    state = stat_of(f"/proc/{pid}/stat")
    if pid1_start is None or state is None or state[1] != 1 or not 0 <= state[2] - pid1_start <= 1000:
        return False
    argv = cmdline_of(f"/proc/{pid}/cmdline")
    if argv in KEEPALIVE:
        return True
    if argv in ROSETTA_KEEPALIVE:
        pid1_argv = cmdline_of("/proc/1/cmdline")
        return bool(pid1_argv) and pid1_argv[0] == ROSETTA_PREFIX
    return False


own_pid = str(os.getpid())
pid1_start = (stat_of("/proc/1/stat") or (None, None, None))[2]
clean = 0
for _ in range(100):
    pids = [entry for entry in os.listdir("/proc") if entry.isdigit() and entry not in ("1", own_pid)]
    targets = [int(pid) for pid in pids if owned(pid) and not exited(pid) and not keepalive(pid, pid1_start)]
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
}

cleanup_rc=0
stop_agent || cleanup_rc=$?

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
