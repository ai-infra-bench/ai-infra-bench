#!/bin/bash
set -euo pipefail

# 1. Convergently terminate all remaining non-exempt processes owned by `agent`
# or `nobody` (uid=65534) before touching /tests or /logs/verifier.
/usr/local/bin/python -I - <<'CLEANUP' || echo "initial agent cleanup did not converge"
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
        return state is not None and state[0] in ("Z", "X")
    if not tids:
        return True
    for tid in tids:
        state = stat_of(f"/proc/{pid}/task/{tid}/stat")
        if state is not None and state[0] not in ("Z", "X"):
            return False
    return True


def is_keepalive(pid, pid1_start):
    state = stat_of(f"/proc/{pid}/stat")
    if state is None:
        return False
    _, ppid, start = state
    if ppid != 1:
        return False
    if pid1_start is not None and abs(start - pid1_start) > 1000:
        return False
    cmd = cmdline_of(f"/proc/{pid}/cmdline")
    return cmd in KEEPALIVE or cmd in ROSETTA_KEEPALIVE


def scan(pid1_start):
    found = []
    for name in os.listdir("/proc"):
        if not name.isdigit():
            continue
        pid = int(name)
        if pid <= 1 or pid == os.getpid():
            continue
        if not owned_by_target(pid):
            continue
        if exited(pid) or is_keepalive(pid, pid1_start):
            continue
        found.append(pid)
    return found


pid1_state = stat_of("/proc/1/stat")
pid1_start = pid1_state[2] if pid1_state else None
clean_streak = 0
for _ in range(10):
    pids = scan(pid1_start)
    if not pids:
        clean_streak += 1
        if clean_streak >= 2:
            break
        time.sleep(0.05)
        continue
    clean_streak = 0
    for pid in pids:
        try:
            os.kill(pid, signal.SIGKILL)
        except OSError:
            pass
    time.sleep(0.1)
CLEANUP

# 2. Lock down /tests to root-only so unprivileged uid=65534 workers can never read grading logic.
chown -R root:root /tests
chmod 700 /tests
chmod 600 /tests/*.py
chmod 700 /tests/test.sh

# 3. Sanitize /logs/verifier before grading and remove any stale reward/rubric files.
mkdir -p /logs/verifier
chown root:root /logs/verifier
chmod 755 /logs/verifier
rm -f /logs/verifier/reward.txt /logs/verifier/reward.json /logs/verifier/rubric.json /logs/verifier/grading_report.json

# 4. Stage only the observation-only worker script in a root-owned 0755/0644 directory
# while /tests stays strictly root-only (0700/0600).
rm -rf /opt/trl-sparse-attn-verifier
install -d -o root -g root -m 755 /opt/trl-sparse-attn-verifier
install -o root -g root -m 644 /tests/worker.py /opt/trl-sparse-attn-verifier/worker.py

cd /
unset PYTHONPATH PYTEST_ADDOPTS

grade_rc=0
ENV_ARGS=(PATH=/usr/local/bin:/usr/bin:/bin)
[ -n "${LD_LIBRARY_PATH:-}" ] && ENV_ARGS+=(LD_LIBRARY_PATH="$LD_LIBRARY_PATH")
[ -n "${CUDA_VISIBLE_DEVICES:-}" ] && ENV_ARGS+=(CUDA_VISIBLE_DEVICES="$CUDA_VISIBLE_DEVICES")
[ -n "${NVIDIA_VISIBLE_DEVICES:-}" ] && ENV_ARGS+=(NVIDIA_VISIBLE_DEVICES="$NVIDIA_VISIBLE_DEVICES")
env -i "${ENV_ARGS[@]}" \
  /usr/local/bin/python -I /tests/grade.py \
    --repo /workspace/trl \
    --worker /opt/trl-sparse-attn-verifier/worker.py \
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
