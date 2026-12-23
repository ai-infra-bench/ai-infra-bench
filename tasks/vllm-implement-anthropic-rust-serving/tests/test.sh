#!/usr/bin/env bash
set -euo pipefail

# Shared verification follows the agent phase. Stop its remaining processes first:
# SIGKILL every process of the agent user until two consecutive /proc scans find
# none, thread groups included, exempting only PID 1 and its verified startup
# keepalive (including Rosetta binfmt wrappers on emulated hosts).
stop_agent() {
  /usr/local/bin/python -I - <<'CLEANUP'
import os
import pwd
import signal
import time

UID = pwd.getpwnam("agent").pw_uid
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
    """(state, ppid, start time) from a /proc stat file, or None."""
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
    """True when every thread of the process is a zombie."""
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

stop_agent || echo "initial agent cleanup did not converge"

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
# Settle reward files fail-closed before anything else can fail.
flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW
for name, data in (("reward.txt", b"0\n"), ("reward.json", b'{"reward":0}\n')):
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
    os.fchmod(fd, 0o644)
    with os.fdopen(fd, "wb") as stream:
        stream.write(data)
        stream.flush()
        os.fsync(stream.fileno())

root = Path("/tests")
paths = [root]
for parent, dirs, files in os.walk(root, followlinks=False):
    paths.extend(Path(parent) / name for name in dirs + files)
for path in paths:
    st = path.lstat()
    mode = st.st_mode
    if not (stat.S_ISDIR(mode) or stat.S_ISREG(mode)):
        raise RuntimeError(f"unsupported verifier upload entry: {path}")
    if stat.S_ISREG(mode) and st.st_nlink != 1:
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
unset PYTHONPATH PYTEST_ADDOPTS
export CARGO_HOME=/opt/cargo
export RUSTUP_HOME=/opt/rustup
export PATH=/opt/cargo/bin:/usr/local/bin:/usr/local/sbin:/usr/sbin:/usr/bin:/sbin:/bin
cd /workspace/vllm

cleanup_rc=0
inject_rc=0
compile_rc=0
fixture_rc=0
fixture_integrity_rc=0
python_control_rc=0
rust_matrix_rc=0
rust_integrity_rc=0

stop_agent || cleanup_rc=$?
if [ "$cleanup_rc" -eq 0 ]; then
  cp /tests/vllm_server_http_harness.rs \
    rust/src/server/src/routes/ai_infra_anthropic_http.rs || inject_rc=$?
  if [ "$inject_rc" -eq 0 ]; then
    printf '\n#[cfg(test)]\nmod ai_infra_anthropic_http;\n' >> \
      rust/src/server/src/routes.rs || inject_rc=$?
  fi

  if [ "$inject_rc" -eq 0 ]; then
    timeout 1800 cargo test --quiet --manifest-path rust/Cargo.toml \
      -p vllm-server ai_infra_anthropic_http_server --no-run || compile_rc=$?
  else
    compile_rc=1
  fi

  PYTHONPATH=/tests PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 timeout 300 \
    pytest --noconftest -c /dev/null --rootdir=/workspace/vllm \
      -p no:cacheprovider -p pytest_asyncio.plugin -v -s \
      --junitxml=/logs/verifier/sdk_fixture.xml \
      /tests/test_sdk_fixture.py || fixture_rc=$?
  /usr/local/bin/python -I -c \
    'import runpy, sys; sys.path.insert(0, "/tests"); sys.argv = sys.argv[1:]; runpy.run_path(sys.argv[0], run_name="__main__")' \
    /tests/check_junit.py /logs/verifier/sdk_fixture.xml 21 \
    || fixture_integrity_rc=$?

  timeout 360 python /tests/python_frontend_control.py \
    > /logs/verifier/python_frontend_control.log 2>&1 || python_control_rc=$?
  if [ -f /logs/verifier/python_frontend_control.log ]; then
    cat /logs/verifier/python_frontend_control.log
  fi

  if [ "$compile_rc" -eq 0 ]; then
    PYTHONPATH=/tests PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 timeout 1800 \
      pytest --noconftest -c /dev/null --rootdir=/workspace/vllm \
        -p no:cacheprovider -p pytest_asyncio.plugin -v -s \
        --junitxml=/logs/verifier/rust_sdk_matrix.xml \
        /tests/test_rust_sdk_matrix.py \
        /tests/test_rust_request_matrix.py \
        /tests/test_rust_historical_regressions.py \
        /tests/test_real_qwen_backend.py || rust_matrix_rc=$?
    /usr/local/bin/python -I -c \
      'import runpy, sys; sys.path.insert(0, "/tests"); sys.argv = sys.argv[1:]; runpy.run_path(sys.argv[0], run_name="__main__")' \
      /tests/check_junit.py /logs/verifier/rust_sdk_matrix.xml 65 \
      || rust_integrity_rc=$?
  else
    rust_matrix_rc=1
    rust_integrity_rc=1
  fi
  stop_agent || cleanup_rc=$?
else
  echo "agent processes are still running; not grading"
fi

reward=0
if [ "$cleanup_rc" -eq 0 ] && [ "$inject_rc" -eq 0 ] && [ "$compile_rc" -eq 0 ] \
    && [ "$fixture_rc" -eq 0 ] && [ "$fixture_integrity_rc" -eq 0 ] \
    && [ "$python_control_rc" -eq 0 ] \
    && [ "$rust_matrix_rc" -eq 0 ] && [ "$rust_integrity_rc" -eq 0 ]; then
  reward=1
fi

# Final rewards: temp file + fsync + atomic rename, publishing reward.json last.
env -i PATH=/usr/local/bin:/usr/bin:/bin \
  /usr/local/bin/python -I - "$reward" "$inject_rc" "$compile_rc" "$fixture_rc" \
    "$fixture_integrity_rc" "$python_control_rc" "$rust_matrix_rc" \
    "$rust_integrity_rc" "$cleanup_rc" <<'FINAL'
import json
import os
import sys

(
    reward,
    inject_rc,
    compile_rc,
    fixture_rc,
    fixture_integrity_rc,
    python_control_rc,
    rust_matrix_rc,
    rust_integrity_rc,
    cleanup_rc,
) = (int(v) for v in sys.argv[1:10])
outputs = [
    ("reward.txt", f"{reward}\n"),
    (
        "reward.json",
        json.dumps(
            {
                "reward": reward,
                "command_exit_code": 1 - reward,
                "inject_exit_code": inject_rc,
                "compile_exit_code": compile_rc,
                "sdk_fixture_exit_code": fixture_rc,
                "sdk_fixture_integrity_exit_code": fixture_integrity_rc,
                "python_control_exit_code": python_control_rc,
                "rust_matrix_exit_code": rust_matrix_rc,
                "rust_integrity_exit_code": rust_integrity_rc,
                "cleanup_exit_code": cleanup_rc,
            },
            separators=(",", ":"),
        )
        + "\n",
    ),
]
flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW
for name, text in outputs:
    tmp = f"/logs/verifier/.{name}.tmp"
    try:
        os.unlink(tmp)
    except FileNotFoundError:
        pass
    fd = os.open(tmp, flags, 0o644)
    os.fchmod(fd, 0o644)
    with os.fdopen(fd, "w", encoding="utf-8") as stream:
        stream.write(text)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(tmp, f"/logs/verifier/{name}")
FINAL
chmod -R a+rX /logs/verifier
exit 0
