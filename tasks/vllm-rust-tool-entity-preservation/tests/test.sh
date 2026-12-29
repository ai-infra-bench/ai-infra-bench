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

# Clear any planted rubric.json and settle fail-closed 0.0 reward files at 0644.
rubric_entry = logs / "rubric.json"
try:
    rubric_mode = rubric_entry.lstat().st_mode
except FileNotFoundError:
    rubric_mode = None
if rubric_mode is not None and stat.S_ISDIR(rubric_mode):
    os.rename(rubric_entry, logs / f".planted-{os.urandom(8).hex()}")
elif rubric_mode is not None:
    rubric_entry.unlink()

flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW
for name, data in (("reward.txt", b"0.0\n"), ("reward.json", b'{"reward": 0.0}\n')):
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

chmod 700 /tests
umask 022
unset PYTHONPATH PYTEST_ADDOPTS
export PATH=/usr/local/bin:/usr/local/sbin:/usr/sbin:/usr/bin:/sbin:/bin
cd /

stage=""
cleanup_stage() {
  if [ -n "$stage" ] && [ -d "$stage" ]; then
    rm -rf "$stage"
  fi
  rm -rf /opt/vllm-verifier
}
trap cleanup_stage EXIT

rm -rf /opt/vllm-verifier
install -d -o root -g root -m 755 /opt/vllm-verifier

cleanup_rc=0
inject_rc=0
build_rc=0
source_tests_rc=0
pytest_rc=0
rust_rc=0
opencode_rc=0

stop_agent || cleanup_rc=$?
if [ "$cleanup_rc" -eq 0 ]; then
  stage=$(mktemp -d /tmp/ai-infra-rust-stage.XXXXXX)
  chmod 0755 "$stage"

  # Stage the candidate Rust tree into a root-owned read-only snapshot and
  # inject the grading harnesses outside the unprivileged worker's writable tree.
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

examples_dir = dst_root / "src" / "tool-parser" / "examples"
if examples_dir.is_symlink() or (examples_dir.exists() and not examples_dir.is_dir()):
    raise RuntimeError(f"invalid examples directory: {examples_dir}")
examples_dir.mkdir(parents=True, exist_ok=True)
probe_dst = examples_dir / "ai_infra_probe.rs"
if probe_dst.is_symlink() or probe_dst.is_dir():
    raise RuntimeError(f"refusing to overwrite non-regular probe path: {probe_dst}")
shutil.copyfile("/tests/tool_parser_probe.rs", probe_dst)

harness_dst = dst_root / "src" / "server" / "src" / "routes" / "ai_infra_http_e2e.rs"
if harness_dst.is_symlink() or harness_dst.is_dir():
    raise RuntimeError(f"refusing to overwrite non-regular harness path: {harness_dst}")
shutil.copyfile("/tests/vllm_server_http_harness.rs", harness_dst)

routes_rs = dst_root / "src" / "server" / "src" / "routes.rs"
if routes_rs.is_symlink() or not routes_rs.is_file():
    raise RuntimeError(f"invalid routes.rs: {routes_rs}")
with routes_rs.open("a", encoding="utf-8") as stream:
    stream.write("\n#[cfg(test)]\nmod ai_infra_http_e2e;\n")

# Lock the staged source tree root:root read-only so unprivileged Cargo builds
# (including build.rs / proc-macros) cannot alter the injected harnesses.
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
    # Run Cargo builds and crate unit tests as unprivileged `agent` against the
    # root-owned read-only staging tree, then install compiled binaries into
    # root-owned /opt/vllm-verifier for immutable unprivileged execution.
    cargo_step() {
      local mode="$1"
      /usr/local/bin/python -I - "$stage" "$mode" <<'CARGO'
import json
import os
import pwd
import shutil
import stat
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

if mode == "probe":
    cmd = [
        "/opt/cargo/bin/cargo",
        "build",
        "--manifest-path",
        str(manifest),
        "--config",
        "/opt/cargo/config.toml",
        "--offline",
        "-p",
        "vllm-tool-parser",
        "--example",
        "ai_infra_probe",
        "--message-format=json-render-diagnostics",
    ]
    timeout_sec = 600
    dest_path = Path("/opt/vllm-verifier/ai_infra_probe")
elif mode == "unit_tests":
    cmd = [
        "/opt/cargo/bin/cargo",
        "test",
        "--quiet",
        "--manifest-path",
        str(manifest),
        "--config",
        "/opt/cargo/config.toml",
        "--offline",
        "-p",
        "vllm-tool-parser",
    ]
    timeout_sec = 600
    dest_path = None
elif mode == "server":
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
        "ai_infra_http_server",
        "--no-run",
        "--message-format=json-render-diagnostics",
    ]
    timeout_sec = 900
    dest_path = Path("/opt/vllm-verifier/ai_infra_server_test")
else:
    raise RuntimeError(f"unknown cargo step: {mode}")

proc = subprocess.run(
    cmd,
    cwd=str(stage / "src" / "rust"),
    env=env,
    stdout=subprocess.PIPE if dest_path is not None else None,
    stderr=None,
    text=True,
    timeout=timeout_sec,
    user=agent.pw_uid,
    group=agent.pw_gid,
    extra_groups=[],
)
if proc.returncode != 0:
    raise SystemExit(proc.returncode)

if dest_path is None:
    raise SystemExit(0)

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
    if mode == "probe":
        if exe and name == "ai_infra_probe" and "example" in kinds:
            executable = exe
    elif mode == "server":
        if (
            exe
            and name in ("vllm_server", "vllm-server")
            and "lib" in kinds
            and profile.get("test") is True
        ):
            executable = exe

if not executable:
    raise RuntimeError(f"failed to locate compiled {mode} binary")
exe_path = Path(executable)
if exe_path.is_symlink():
    raise RuntimeError(f"compiled {mode} binary must not be a symlink: {exe_path}")
resolved = exe_path.resolve(strict=True)
if (
    not resolved.is_relative_to(target_dir)
    or not stat.S_ISREG(resolved.lstat().st_mode)
    or not os.access(resolved, os.X_OK)
):
    raise RuntimeError(f"invalid compiled {mode} binary: {exe_path}")

src_fd = os.open(resolved, os.O_RDONLY | os.O_NOFOLLOW)
dst_fd = os.open(dest_path, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o755)
with os.fdopen(src_fd, "rb") as src_stream, os.fdopen(dst_fd, "wb") as dst_stream:
    shutil.copyfileobj(src_stream, dst_stream)
    dst_stream.flush()
    os.fchown(dst_stream.fileno(), 0, 0)
    os.fchmod(dst_stream.fileno(), 0o755)
    os.fsync(dst_stream.fileno())
CARGO
    }

    cargo_step probe || build_rc=$?
    stop_agent || cleanup_rc=$?
    if [ "$cleanup_rc" -eq 0 ] && [ "$build_rc" -eq 0 ]; then
      cargo_step unit_tests || source_tests_rc=$?
      stop_agent || cleanup_rc=$?
    else
      source_tests_rc=1
    fi
    if [ "$cleanup_rc" -eq 0 ] && [ "$build_rc" -eq 0 ] && [ "$source_tests_rc" -eq 0 ]; then
      cargo_step server || build_rc=$?
      stop_agent || cleanup_rc=$?
    fi
  else
    build_rc=1
    source_tests_rc=1
  fi

  if [ "$cleanup_rc" -eq 0 ] && [ "$build_rc" -eq 0 ] && [ "$source_tests_rc" -eq 0 ]; then
    export AI_INFRA_TOOL_PROBE=/opt/vllm-verifier/ai_infra_probe
    export AI_INFRA_SERVER_TEST_BIN=/opt/vllm-verifier/ai_infra_server_test

    # Trusted pytest runs isolated (-I) against /tests; candidate probe binaries
    # run inside verifier_support.run_probe as unprivileged uid/gid 65534.
    PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 timeout 600 \
      /usr/local/bin/python -I -c \
        'import sys, pytest; sys.path.insert(0, "/tests"); raise SystemExit(pytest.main(sys.argv[1:]))' \
        --noconftest -c /dev/null --rootdir=/tests \
        -p no:cacheprovider -v -s --junitxml=/logs/verifier/junit.xml \
        /tests/test_regression.py || pytest_rc=$?
    timeout 180 /usr/local/bin/python -I -c \
      'import runpy, sys; sys.path.insert(0, "/tests"); sys.argv = sys.argv[1:]; runpy.run_path(sys.argv[0], run_name="__main__")' \
      /tests/test_real_rust_matrix.py \
      > /logs/verifier/real_rust_matrix.log 2>&1 || rust_rc=$?
    if [ -f /logs/verifier/real_rust_matrix.log ]; then
      cat /logs/verifier/real_rust_matrix.log
    fi
    timeout 600 /usr/local/bin/python -I -c \
      'import runpy, sys; sys.path.insert(0, "/tests"); sys.argv = sys.argv[1:]; runpy.run_path(sys.argv[0], run_name="__main__")' \
      /tests/test_real_opencode_edit.py \
      > /logs/verifier/real_opencode_edit.log 2>&1 || opencode_rc=$?
    if [ -f /logs/verifier/real_opencode_edit.log ]; then
      cat /logs/verifier/real_opencode_edit.log
    fi
    stop_agent || cleanup_rc=$?
  else
    pytest_rc=1
    rust_rc=1
    opencode_rc=1
  fi
else
  echo "agent processes are still running; not grading"
  build_rc=1
  source_tests_rc=1
  pytest_rc=1
  rust_rc=1
  opencode_rc=1
fi

# Grade all verifier signals under Mode B and atomically publish reward.txt,
# rubric.json (only when Hard Gate passes), and reward.json at mode 0644.
if ! env -i PATH=/usr/local/bin:/usr/bin:/bin \
  /usr/local/bin/python -I /tests/check_junit.py \
    /logs/verifier/junit.xml \
    --reward-path /logs/verifier/reward.txt \
    --cleanup-rc "$cleanup_rc" \
    --build-rc "$build_rc" \
    --source-tests-rc "$source_tests_rc" \
    --pytest-rc "$pytest_rc" \
    --rust-rc "$rust_rc" \
    --opencode-rc "$opencode_rc" \
    --rust-log /logs/verifier/real_rust_matrix.log \
    --opencode-log /logs/verifier/real_opencode_edit.log; then
  env -i PATH=/usr/local/bin:/usr/bin:/bin \
    /usr/local/bin/python -I - <<'FAILCLOSED'
import sys
from pathlib import Path

sys.path.insert(0, "/tests")
from float_reward import write_float_reward_atomic

write_float_reward_atomic(Path("/logs/verifier/reward.txt"), 0.0, rubric=None)
FAILCLOSED
fi

chmod -R a+rX /logs/verifier
exit 0
