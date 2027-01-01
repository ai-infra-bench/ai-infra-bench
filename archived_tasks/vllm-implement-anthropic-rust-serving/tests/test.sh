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

stage=""
cleanup_stage() {
  if [ -n "$stage" ] && [ -d "$stage" ]; then
    rm -rf "$stage"
  fi
}
trap cleanup_stage EXIT

cleanup_rc=0
inject_rc=0
compile_rc=0
smoke_compile_rc=0
fixture_rc=0
fixture_integrity_rc=0
python_control_rc=0
rust_startup_smoke_rc=0
rust_matrix_rc=0
rust_integrity_rc=0
harness_bin=""
frontend_bin=""

stop_agent || cleanup_rc=$?
if [ "$cleanup_rc" -eq 0 ]; then
  stage=$(mktemp -d /tmp/ai-infra-rust-stage.XXXXXX)
  chmod 0755 "$stage"

  # Stage the candidate Rust tree into a root-owned read-only snapshot and
  # inject the grading harness outside the unprivileged worker's writable tree.
  /usr/local/bin/python -I - "$stage" <<'STAGE' || inject_rc=$?
import os
import pwd
import shutil
import stat
import sys
from pathlib import Path

stage = Path(sys.argv[1])
src_root = Path("/workspace/vllm/rust").resolve(strict=True)
dst_root = stage / "src" / "rust"
dst_root.parent.mkdir(mode=0o755, parents=True)
os.chown(dst_root.parent, 0, 0)
os.chmod(dst_root.parent, 0o755)
dst_root.mkdir(mode=0o755)

for dirpath, dirnames, filenames in os.walk(src_root, followlinks=False):
    cur = Path(dirpath)
    rel = cur.relative_to(src_root)
    if rel == Path("."):
        dirnames[:] = [d for d in dirnames if d != "target"]
    dst_dir = dst_root / rel
    dst_dir.mkdir(exist_ok=True)
    for name in dirnames:
        src_entry = cur / name
        st = src_entry.lstat()
        if stat.S_ISLNK(st.st_mode):
            target = os.readlink(src_entry)
            resolved = (src_entry.parent / target).resolve(strict=False)
            if not resolved.is_relative_to(src_root):
                raise RuntimeError(f"symlink escapes rust tree: {src_entry} -> {target}")
            os.symlink(target, dst_dir / name)
        elif stat.S_ISDIR(st.st_mode):
            (dst_dir / name).mkdir(exist_ok=True)
        else:
            raise RuntimeError(f"unsupported directory entry: {src_entry}")
    for name in filenames:
        src_entry = cur / name
        st = src_entry.lstat()
        dst_entry = dst_dir / name
        if stat.S_ISLNK(st.st_mode):
            target = os.readlink(src_entry)
            resolved = (src_entry.parent / target).resolve(strict=False)
            if not resolved.is_relative_to(src_root):
                raise RuntimeError(f"symlink escapes rust tree: {src_entry} -> {target}")
            os.symlink(target, dst_entry)
        elif stat.S_ISREG(st.st_mode):
            shutil.copy2(src_entry, dst_entry, follow_symlinks=False)
        else:
            raise RuntimeError(f"unsupported file entry: {src_entry}")

harness_dst = dst_root / "src" / "server" / "src" / "routes" / "ai_infra_anthropic_http.rs"
if harness_dst.is_symlink() or harness_dst.is_dir():
    raise RuntimeError(f"refusing to overwrite non-regular harness path: {harness_dst}")
shutil.copyfile("/tests/vllm_server_http_harness.rs", harness_dst)
routes_rs = dst_root / "src" / "server" / "src" / "routes.rs"
if routes_rs.is_symlink() or not routes_rs.is_file():
    raise RuntimeError(f"invalid routes.rs: {routes_rs}")
with routes_rs.open("a", encoding="utf-8") as stream:
    stream.write("\n#[cfg(test)]\nmod ai_infra_anthropic_http;\n")

# Lock the staged source tree root:root read-only so unprivileged Cargo builds
# (including build.rs / proc-macros) cannot alter the injected harness.
for dirpath, dirnames, filenames in os.walk(dst_root, followlinks=False):
    cur = Path(dirpath)
    os.lchown(cur, 0, 0)
    os.chmod(cur, 0o755)
    for name in dirnames + filenames:
        entry = cur / name
        st = entry.lstat()
        os.lchown(entry, 0, 0)
        if not stat.S_ISLNK(st.st_mode):
            if stat.S_ISDIR(st.st_mode):
                os.chmod(entry, 0o755)
            else:
                os.chmod(entry, 0o755 if (st.st_mode & 0o111) else 0o644)

agent = pwd.getpwnam("agent")
for subdir in ("target", "cargo", "home", "tmp"):
    path = stage / subdir
    path.mkdir(mode=0o700)
    os.chown(path, agent.pw_uid, agent.pw_gid)
    os.chmod(path, 0o700)
STAGE

  if [ "$inject_rc" -eq 0 ]; then
    # Compile candidate Rust test harness and production vllm-rs binary as
    # unprivileged `agent` against the root-owned read-only staging tree.
    build_rust() {
      local mode="$1"
      /usr/local/bin/python -I - "$stage" "$mode" <<'BUILD'
import json
import os
import pwd
import subprocess
import sys
from pathlib import Path

stage = Path(sys.argv[1])
mode = sys.argv[2]
agent = pwd.getpwnam("agent")
manifest = stage / "src" / "rust" / "Cargo.toml"
target_dir = (stage / "target").resolve(strict=True)

env = {
    "PATH": "/opt/cargo/bin:/usr/local/bin:/usr/bin:/bin",
    "HOME": str(stage / "home"),
    "TMPDIR": str(stage / "tmp"),
    "LANG": "C.UTF-8",
    "LC_ALL": "C.UTF-8",
    "CARGO_HOME": str(stage / "cargo"),
    "RUSTUP_HOME": "/opt/rustup",
    "CARGO_TARGET_DIR": str(target_dir),
    "CARGO_BUILD_JOBS": "4",
    "CARGO_INCREMENTAL": "0",
    "CC": "/usr/bin/gcc",
    "CXX": "/usr/bin/g++",
}

if mode == "harness":
    cmd = [
        "/opt/cargo/bin/cargo",
        "test",
        "--manifest-path",
        str(manifest),
        "--config",
        "/opt/cargo/config.toml",
        "--offline",
        "-p",
        "vllm-server",
        "--lib",
        "ai_infra_anthropic_http_server",
        "--no-run",
        "--message-format=json-render-diagnostics",
    ]
    out_file = stage / "harness-bin.txt"
elif mode == "frontend":
    cmd = [
        "/opt/cargo/bin/cargo",
        "build",
        "--manifest-path",
        str(manifest),
        "--config",
        "/opt/cargo/config.toml",
        "--offline",
        "-p",
        "vllm-cmd",
        "--bin",
        "vllm-rs",
        "--message-format=json-render-diagnostics",
    ]
    out_file = stage / "frontend-bin.txt"
else:
    raise RuntimeError(f"unknown build mode: {mode}")

proc = subprocess.run(
    cmd,
    cwd=str(stage / "src" / "rust"),
    env=env,
    stdout=subprocess.PIPE,
    stderr=None,
    text=True,
    timeout=1800,
    user=agent.pw_uid,
    group=agent.pw_gid,
    extra_groups=[],
)
if proc.returncode != 0:
    raise SystemExit(proc.returncode)

executable = None
for line in proc.stdout.splitlines():
    if not line.startswith("{"):
        continue
    try:
        msg = json.loads(line)
    except json.JSONDecodeError:
        continue
    if msg.get("reason") != "compiler-artifact":
        continue
    exe = msg.get("executable")
    target = msg.get("target") or {}
    profile = msg.get("profile") or {}
    kinds = target.get("kind") or []
    name = target.get("name")
    if mode == "harness":
        if (
            exe
            and name in ("vllm_server", "vllm-server")
            and "lib" in kinds
            and profile.get("test") is True
        ):
            executable = exe
    else:
        if exe and name == "vllm-rs" and "bin" in kinds and not profile.get("test"):
            executable = exe

if not executable:
    raise RuntimeError(f"failed to locate compiled {mode} binary")
exe_path = Path(executable)
if exe_path.is_symlink():
    raise RuntimeError(f"compiled {mode} binary must not be a symlink: {exe_path}")
resolved = exe_path.resolve(strict=True)
if not resolved.is_relative_to(target_dir) or not resolved.is_file() or not os.access(resolved, os.X_OK):
    raise RuntimeError(f"invalid compiled {mode} binary: {exe_path}")
fd = os.open(out_file, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600)
with os.fdopen(fd, "w", encoding="utf-8") as stream:
    stream.write(str(resolved))
BUILD
    }

    build_rust harness || compile_rc=$?
    build_rust frontend || smoke_compile_rc=$?

    stop_agent || cleanup_rc=$?
    if [ "$compile_rc" -eq 0 ] && [ -f "$stage/harness-bin.txt" ]; then
      harness_bin=$(cat "$stage/harness-bin.txt")
    fi
    if [ "$smoke_compile_rc" -eq 0 ] && [ -f "$stage/frontend-bin.txt" ]; then
      frontend_bin=$(cat "$stage/frontend-bin.txt")
    fi
  else
    compile_rc=1
    smoke_compile_rc=1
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

  if [ "$smoke_compile_rc" -eq 0 ] && [ -n "$frontend_bin" ]; then
    AI_INFRA_RUST_FRONTEND_BIN="$frontend_bin" timeout 360 \
      /usr/local/bin/python -I /tests/rust_frontend_smoke.py \
        > /logs/verifier/rust_startup_smoke.log 2>&1 || rust_startup_smoke_rc=$?
    if [ -f /logs/verifier/rust_startup_smoke.log ]; then
      cat /logs/verifier/rust_startup_smoke.log
    fi
  else
    rust_startup_smoke_rc=1
  fi

  if [ "$compile_rc" -eq 0 ] && [ -n "$harness_bin" ]; then
    AI_INFRA_HARNESS_BIN="$harness_bin" \
    AI_INFRA_HARNESS_CWD="$stage/src/rust/src/server" \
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
      /tests/check_junit.py /logs/verifier/rust_sdk_matrix.xml 81 \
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
    && [ "$smoke_compile_rc" -eq 0 ] && [ "$rust_startup_smoke_rc" -eq 0 ] \
    && [ "$fixture_rc" -eq 0 ] && [ "$fixture_integrity_rc" -eq 0 ] \
    && [ "$python_control_rc" -eq 0 ] \
    && [ "$rust_matrix_rc" -eq 0 ] && [ "$rust_integrity_rc" -eq 0 ]; then
  reward=1
fi

# Final rewards: temp file + fsync + atomic rename, publishing reward.json last.
env -i PATH=/usr/local/bin:/usr/bin:/bin \
  /usr/local/bin/python -I - "$reward" "$inject_rc" "$compile_rc" "$smoke_compile_rc" \
    "$fixture_rc" "$fixture_integrity_rc" "$python_control_rc" "$rust_startup_smoke_rc" \
    "$rust_matrix_rc" "$rust_integrity_rc" "$cleanup_rc" <<'FINAL'
import json
import os
import sys

(
    reward,
    inject_rc,
    compile_rc,
    smoke_compile_rc,
    fixture_rc,
    fixture_integrity_rc,
    python_control_rc,
    rust_startup_smoke_rc,
    rust_matrix_rc,
    rust_integrity_rc,
    cleanup_rc,
) = (int(v) for v in sys.argv[1:12])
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
                "smoke_compile_exit_code": smoke_compile_rc,
                "sdk_fixture_exit_code": fixture_rc,
                "sdk_fixture_integrity_exit_code": fixture_integrity_rc,
                "python_control_exit_code": python_control_rc,
                "rust_startup_smoke_exit_code": rust_startup_smoke_rc,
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
