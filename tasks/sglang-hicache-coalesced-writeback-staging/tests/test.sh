#!/bin/bash
set -euo pipefail

# 1. Convergently terminate all remaining non-exempt processes owned by `agent`
# or `nobody` (uid=65534) before touching /tests or /logs/verifier.
# Strictly fail-closed: if cleanup does not converge, publish 0.0 and exit
# without running grade.py under residual agent processes.
cleanup_rc=0
/usr/local/bin/python -I - <<'CLEANUP' || cleanup_rc=$?
import os
import pwd
import signal
import time

TARGET_UIDS = {pwd.getpwnam("agent").pw_uid, 65534}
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
        fields = text[text.rfind(")") + 2 :].split()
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


def owned_by_target(pid):
    try:
        with open(f"/proc/{pid}/status", "rb") as stream:
            for line in stream.read().decode("utf-8", "replace").splitlines():
                if line.startswith("Uid:"):
                    uids = {int(value) for value in line.split()[1:]}
                    return bool(uids & TARGET_UIDS)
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


def keepalive(pid, pid1_start, pid1_cmd):
    state = stat_of(f"/proc/{pid}/stat")
    if pid1_start is None or state is None or state[1] != 1 or not 0 <= state[2] - pid1_start <= 1000:
        return False
    argv = cmdline_of(f"/proc/{pid}/cmdline")
    if argv in KEEPALIVE:
        return True
    if argv in ROSETTA_KEEPALIVE:
        return bool(pid1_cmd) and pid1_cmd[0] == ROSETTA_PREFIX
    return False


def stop_agent_processes():
    pid1_start = (stat_of("/proc/1/stat") or (None, None, None))[2]
    pid1_cmd = cmdline_of("/proc/1/cmdline")
    clean = 0
    for _ in range(100):
        pids = [entry for entry in os.listdir("/proc") if entry.isdigit() and entry != "1"]
        targets = [
            int(pid)
            for pid in pids
            if owned_by_target(pid) and not exited(pid) and not keepalive(pid, pid1_start, pid1_cmd)
        ]
        if not targets:
            clean += 1
            if clean == 2:
                return
        else:
            clean = 0
            for pid in targets:
                try:
                    os.kill(pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
        time.sleep(0.05)
    raise SystemExit(1)


stop_agent_processes()
CLEANUP

# 2. Secure /logs/verifier and /tests before importing any verifier modules.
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

# Unlink any stale rubric.json and settle fail-closed 0.0 reward immediately.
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

# Discard anything else left by the agent in /logs/verifier except Harbor's live log.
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

if [ "$cleanup_rc" -ne 0 ]; then
  echo "[FAIL-CLOSED] initial agent/nobody process cleanup did not converge (rc=$cleanup_rc); refusing to run grader"
  rm -f /logs/verifier/rubric.json
  chmod -R a+rX /logs/verifier
  exit 0
fi

# Copy ONLY the observation worker and pipe helper to a world-readable root-owned
# staging dir; /tests stays strictly root-only (0700/0600).
rm -rf /opt/sglang-hicache-verifier
install -d -o root -g root -m 755 /opt/sglang-hicache-verifier
install -o root -g root -m 644 /tests/worker.py /opt/sglang-hicache-verifier/worker.py
install -o root -g root -m 644 /tests/verifier_pipe.py /opt/sglang-hicache-verifier/verifier_pipe.py

cd /
unset PYTHONPATH PYTEST_ADDOPTS

grade_rc=0
ENV_ARGS=(PATH=/usr/local/bin:/usr/bin:/bin)
[ -n "${LD_LIBRARY_PATH:-}" ] && ENV_ARGS+=(LD_LIBRARY_PATH="$LD_LIBRARY_PATH")
[ -n "${CUDA_VISIBLE_DEVICES:-}" ] && ENV_ARGS+=(CUDA_VISIBLE_DEVICES="$CUDA_VISIBLE_DEVICES")
[ -n "${NVIDIA_VISIBLE_DEVICES:-}" ] && ENV_ARGS+=(NVIDIA_VISIBLE_DEVICES="$NVIDIA_VISIBLE_DEVICES")
env -i "${ENV_ARGS[@]}" \
  /usr/local/bin/python -I /tests/grade.py \
    --repo /workspace/sglang \
    --worker /opt/sglang-hicache-verifier/worker.py \
    --output /logs/verifier || grade_rc=$?

if [ "$grade_rc" -ne 0 ]; then
  echo "grade.py exited non-zero ($grade_rc); publishing fail-closed reward 0.0"
  rm -f /logs/verifier/rubric.json
  env -i PATH=/usr/local/bin:/usr/bin:/bin \
    /usr/local/bin/python -I - <<'FAILCLOSED'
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
