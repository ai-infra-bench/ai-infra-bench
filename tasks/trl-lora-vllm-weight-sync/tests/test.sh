#!/bin/bash
set -euo pipefail

# 1. Stop any remaining agent processes before trusting /tests or grading.
/usr/local/bin/python -I - <<'CLEANUP' || echo "initial agent cleanup did not converge"
import os
import pwd
import signal
import time

UID = pwd.getpwnam("agent").pw_uid
KEEPALIVE = {("sleep", "infinity"), ("/bin/sleep", "infinity"), ("/usr/bin/sleep", "infinity")}


def stat_of(path):
    try:
        with open(path, "rb") as stream:
            text = stream.read().decode("utf-8", "replace")
        fields = text[text.rfind(")") + 2 :].split()
        return fields[0], int(fields[1]), int(fields[19])
    except (OSError, IndexError, ValueError):
        return None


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
    try:
        with open(f"/proc/{pid}/cmdline", "rb") as stream:
            argv = tuple(arg.decode("utf-8", "replace") for arg in stream.read().split(b"\0") if arg)
    except OSError:
        return False
    if argv in KEEPALIVE:
        return True
    if (
        len(argv) == 4
        and argv[0] == "/run/rosetta/rosetta"
        and argv[1] in ("/bin/sleep", "/usr/bin/sleep")
        and argv[2:] == ("sleep", "infinity")
    ):
        try:
            with open("/proc/1/cmdline", "rb") as stream:
                p1 = tuple(arg.decode("utf-8", "replace") for arg in stream.read().split(b"\0") if arg)
            return bool(p1) and p1[0] == "/run/rosetta/rosetta"
        except OSError:
            return False
    return False


pid1_start = (stat_of("/proc/1/stat") or (None, None, None))[2]
clean = 0
for _ in range(100):
    pids = [entry for entry in os.listdir("/proc") if entry.isdigit() and entry != "1"]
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

# 2. Harden /logs/verifier (fail-closed reward=0) and /tests (root-only).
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

umask 022
rm -rf /opt/trl-verifier
install -d -o root -g root -m 755 /opt/trl-verifier
install -o root -g root -m 644 /tests/worker.py /opt/trl-verifier/worker.py

cd /
unset PYTHONPATH PYTEST_ADDOPTS

stop_agent() {
  /usr/local/bin/python -I - <<'STOP_AGENT'
import pwd
import sys
from pathlib import Path

sys.path.insert(0, "/tests")
import verifier_lib

p1 = verifier_lib._read_proc_cmdline(Path("/proc/1/cmdline"))
if p1 and p1[0] == "/run/rosetta/rosetta":
    verifier_lib.EXEMPT_KEEPALIVE_CMDLINES |= {
        ("/run/rosetta/rosetta", "/bin/sleep", "sleep", "infinity"),
        ("/run/rosetta/rosetta", "/usr/bin/sleep", "sleep", "infinity"),
    }
verifier_lib.terminate_agent_processes(pwd.getpwnam("agent").pw_uid, max_rounds=100)
STOP_AGENT
}

grade_rc=0
cleanup_rc=0
stop_agent || cleanup_rc=$?
if [ "$cleanup_rc" -eq 0 ]; then
  timeout 3600 /usr/local/bin/python -I /tests/grade.py \
    --worker /opt/trl-verifier/worker.py \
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
  /usr/local/bin/python -I - "$reward" "$grade_rc" "$cleanup_rc" <<'FINAL'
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
