#!/bin/bash
set -u
umask 022

# Stop leftover and timed-out agent processes (#134) before touching /tests,
# /logs/verifier, or runtime files. Exempt only PID 1 and its verified startup
# keepalive (including Rosetta binfmt wrappers on emulated hosts).
stop_agent() {
    python3 -I - <<'CLEANUP'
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

publish_file() {
    local dest="$1"
    local content="$2"
    local tmp
    tmp=$(mktemp "$(dirname "$dest")/.$(basename "$dest").tmp.XXXXXX") || return 1
    if ! printf '%s' "$content" > "$tmp" || ! chmod 0644 "$tmp" || ! mv -f "$tmp" "$dest"; then
        rm -f "$tmp"
        return 1
    fi
}

publish_copy() {
    local src="$1"
    local dest="$2"
    local tmp
    tmp=$(mktemp "$(dirname "$dest")/.$(basename "$dest").tmp.XXXXXX") || return 1
    if ! cp "$src" "$tmp" || ! chmod 0644 "$tmp" || ! mv -f "$tmp" "$dest"; then
        rm -f "$tmp"
        return 1
    fi
}

verifier_dir=""
cleanup() {
    if [ -n "$verifier_dir" ] && [ -d "$verifier_dir" ]; then
        rm -rf "$verifier_dir"
    fi
    stop_agent || true
}
trap cleanup EXIT

stop_agent || echo "initial agent cleanup did not converge"

# Startup reward cleanup (#128): remove stale rewards before grading begins.
rm -f /logs/verifier/reward.txt /logs/verifier/reward.json

verifier_dir="$(mktemp -d /opt/pi-context-verifier.XXXXXXXX)" || exit 2
python3 -I - "$verifier_dir" <<'PY'
import json
import os
from pathlib import Path
import shutil
import stat
import sys

stage = Path(sys.argv[1])
output = Path('/logs/verifier')
output_ready = False
try:
    for directory in (Path('/logs'), output):
        if directory.is_symlink() or (directory.exists() and not directory.is_dir()):
            raise RuntimeError('Verifier output must be a real directory')
        directory.mkdir(exist_ok=True)
        os.chown(directory, 0, 0)
        directory.chmod(0o755)
    output_ready = True
    for name in ('reward.txt', 'reward.json', 'grading-status.json', 'behavior/grading-status.json'):
        (output / name).unlink(missing_ok=True)

    # Seal /tests strictly at 0700 (root-only). Stage a separate root-owned
    # directory containing only the assets verify.py needs, exposing only
    # provider.ts and context_observation.mjs as 0644 for candidate Pi.
    directory = Path('/tests')
    descriptor = os.open(directory, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    stage_fd = os.open(stage, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        os.fchown(descriptor, 0, 0)
        os.fchmod(descriptor, 0o700)
        os.fchown(stage_fd, 0, 0)
        os.fchmod(stage_fd, 0o755)
        for name in ('test.sh', 'verify.py', 'runtime_observer.py', 'provider.ts', 'context_observation.mjs'):
            fd = os.open(name, os.O_RDONLY | os.O_NOFOLLOW, dir_fd=descriptor)
            try:
                if not stat.S_ISREG(os.fstat(fd).st_mode):
                    raise RuntimeError('Trusted asset must be a regular file: ' + name)
                os.fchown(fd, 0, 0)
                os.fchmod(fd, 0o600)
                data = os.read(fd, os.fstat(fd).st_size + 1)
                if name.endswith('.py'):
                    compile(data.decode('utf-8'), str(directory / name), 'exec')
                if name != 'test.sh':
                    out_mode = 0o600 if name.endswith('.py') else 0o644
                    out_fd = os.open(name, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, out_mode, dir_fd=stage_fd)
                    try:
                        os.fchown(out_fd, 0, 0)
                        os.fchmod(out_fd, out_mode)
                        view = memoryview(data)
                        written = 0
                        while written < len(view):
                            written += os.write(out_fd, view[written:])
                    finally:
                        os.close(out_fd)
            finally:
                os.close(fd)
    finally:
        os.close(stage_fd)
        os.close(descriptor)
except Exception as exc:
    shutil.rmtree(stage, ignore_errors=True)
    # Only clean a directory whose identity and write boundary were established.
    if output_ready:
        for name in ('reward.txt', 'reward.json'):
            (output / name).unlink(missing_ok=True)
        payload = json.dumps({
            'status': 'scoring_error', 'reason': str(exc),
            'scenario_inventory': [], 'completed_scenarios': [], 'command_exit_code': 2,
        })
        tmp = output / '.grading-status.json.tmp'
        tmp.write_text(payload)
        os.chmod(tmp, 0o644)
        os.replace(tmp, output / 'grading-status.json')
    print('Verifier preflight failed: ' + str(exc), flush=True)
    raise SystemExit(2)
PY
status=$?
if [ "$status" -ne 0 ]; then
    exit 2
fi

python3 -I "$verifier_dir/verify.py" --repo /workspace/pi --output /logs/verifier/behavior
status=$?
if [ -f /logs/verifier/behavior/grading-status.json ]; then
    publish_copy /logs/verifier/behavior/grading-status.json /logs/verifier/grading-status.json || status=2
else
    status=2
    publish_file /logs/verifier/grading-status.json $'{"status":"scoring_error","reason":"Verifier did not produce grading status","command_exit_code":2}\n' || true
fi

# Harbor reads reward files independently of command exit status, and prefers
# JSON. Infrastructure failures must leave neither format behind (#128).
if [ "$status" -eq 0 ] || [ "$status" -eq 1 ]; then
    reward=0
    if [ "$status" -eq 0 ]; then reward=1; fi
    if ! publish_file /logs/verifier/reward.txt "${reward}"$'\n' \
        || ! publish_file /logs/verifier/reward.json "{\"reward\":${reward}}"$'\n'; then
        rm -f /logs/verifier/reward.txt /logs/verifier/reward.json
        exit 2
    fi
else
    rm -f /logs/verifier/reward.txt /logs/verifier/reward.json
    exit 2
fi
exit "$status"
