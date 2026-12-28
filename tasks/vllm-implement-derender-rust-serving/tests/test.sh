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
chmod 700 /tests

umask 022
unset PYTHONPATH PYTEST_ADDOPTS
export CARGO_HOME=/opt/cargo
export RUSTUP_HOME=/opt/rustup
export PATH=/opt/cargo/bin:/usr/local/bin:/usr/local/sbin:/usr/sbin:/usr/bin:/sbin:/bin

stage=""
cleanup_stage() {
  if [ -n "$stage" ] && [ -d "$stage" ]; then
    rm -rf "$stage"
  fi
}
trap cleanup_stage EXIT

cleanup_rc=0
stage_rc=0
compile_rc=0
regression_rc=0
pytest_rc=0
integrity_rc=0
verified_bin=""

stop_agent || cleanup_rc=$?
if [ "$cleanup_rc" -eq 0 ]; then
  stage=$(mktemp -d /tmp/ai-infra-derender-stage.XXXXXX)
  chmod 0755 "$stage"

  # Stage the candidate Rust tree into a root-owned read-only snapshot outside
  # the unprivileged agent's writable tree before invoking Cargo.
  /usr/local/bin/python -I - "$stage" <<'STAGE' || stage_rc=$?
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

bin_dir = stage / "bin"
bin_dir.mkdir(mode=0o755)
os.chown(bin_dir, 0, 0)
os.chmod(bin_dir, 0o755)

agent = pwd.getpwnam("agent")
for subdir in ("target", "cargo", "home", "tmp"):
    path = stage / subdir
    path.mkdir(mode=0o700)
    os.chown(path, agent.pw_uid, agent.pw_gid)
    os.chmod(path, 0o700)

# Upstream vllm-server unit test
# lora::tests::lora_path_rejects_existing_bare_relative_paths_without_prefixes
# creates a temp subdir under relative `target/` inside CARGO_MANIFEST_DIR.
server_scratch_target = dst_root / "src" / "server" / "target"
if server_scratch_target.parent.is_dir() and not server_scratch_target.exists():
    server_scratch_target.mkdir(mode=0o700)
    os.chown(server_scratch_target, agent.pw_uid, agent.pw_gid)
    os.chmod(server_scratch_target, 0o700)
STAGE

  if [ "$stage_rc" -eq 0 ]; then
    # Build the release vllm-rs binary and run crate regression tests as
    # unprivileged `agent` against the root-owned read-only staging tree.
    /usr/local/bin/python -I - "$stage" <<'BUILD' || compile_rc=$?
import json
import os
import pwd
import shutil
import stat
import subprocess
import sys
from pathlib import Path

stage = Path(sys.argv[1])
agent = pwd.getpwnam("agent")
manifest = stage / "src" / "rust" / "Cargo.toml"
target_dir = (stage / "target").resolve(strict=True)
build_log = Path("/logs/verifier/build.log")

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

cmd = [
    "/opt/cargo/bin/cargo",
    "build",
    "--locked",
    "--offline",
    "--release",
    "--manifest-path",
    str(manifest),
    "--config",
    "/opt/cargo/config.toml",
    "-p",
    "vllm-cmd",
    "--bin",
    "vllm-rs",
    "--message-format=json-render-diagnostics",
]

try:
    proc = subprocess.run(
        cmd,
        cwd=str(stage / "src" / "rust"),
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        errors="replace",
        timeout=1800,
        user=agent.pw_uid,
        group=agent.pw_gid,
        extra_groups=[],
    )
except subprocess.TimeoutExpired as exc:
    stderr = exc.stderr
    if isinstance(stderr, bytes):
        stderr = stderr.decode("utf-8", "replace")
    build_log.write_text((stderr or "") + "\n[verifier] build timed out after 1800s\n", encoding="utf-8")
    raise SystemExit(124)
build_log.write_text(proc.stderr, encoding="utf-8")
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
    if exe and name == "vllm-rs" and "bin" in kinds and not profile.get("test"):
        executable = exe

if not executable:
    raise RuntimeError("failed to locate compiled vllm-rs binary")
exe_path = Path(executable)
if exe_path.is_symlink():
    raise RuntimeError(f"compiled vllm-rs binary must not be a symlink: {exe_path}")
resolved = exe_path.resolve(strict=True)
if not resolved.is_relative_to(target_dir) or not resolved.is_file() or not os.access(resolved, os.X_OK):
    raise RuntimeError(f"invalid compiled vllm-rs binary: {exe_path}")
dst_bin = stage / "bin" / "vllm-rs"
in_fd = os.open(resolved, os.O_RDONLY | os.O_NOFOLLOW)
out_fd = os.open(dst_bin, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o555)
try:
    with os.fdopen(in_fd, "rb") as src, os.fdopen(out_fd, "wb") as dst:
        shutil.copyfileobj(src, dst)
        dst.flush()
        os.fsync(dst.fileno())
except BaseException:
    raise
os.chown(dst_bin, 0, 0)
os.chmod(dst_bin, 0o555)
if not stat.S_ISREG(dst_bin.lstat().st_mode):
    raise RuntimeError("copied binary is not a regular file")
BUILD

    stop_agent || cleanup_rc=$?
    if [ "$compile_rc" -eq 0 ] && [ "$cleanup_rc" -eq 0 ] && [ -x "$stage/bin/vllm-rs" ]; then
      verified_bin="$stage/bin/vllm-rs"
      /usr/local/bin/python -I - "$stage" <<'REGTEST' || regression_rc=$?
import os
import pwd
import subprocess
import sys
from pathlib import Path

stage = Path(sys.argv[1])
agent = pwd.getpwnam("agent")
manifest = stage / "src" / "rust" / "Cargo.toml"
target_dir = (stage / "target").resolve(strict=True)
log_path = Path("/logs/verifier/rust-regression.log")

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

cmd = [
    "/opt/cargo/bin/cargo",
    "test",
    "--locked",
    "--offline",
    "--release",
    "--manifest-path",
    str(manifest),
    "--config",
    "/opt/cargo/config.toml",
    "-p",
    "vllm-server",
    "-p",
    "vllm-chat",
    "--lib",
    "--",
    "--test-threads=2",
]

try:
    proc = subprocess.run(
        cmd,
        cwd=str(stage / "src" / "rust"),
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        errors="replace",
        timeout=1200,
        user=agent.pw_uid,
        group=agent.pw_gid,
        extra_groups=[],
    )
except subprocess.TimeoutExpired as exc:
    output = exc.stdout
    if isinstance(output, bytes):
        output = output.decode("utf-8", "replace")
    log_path.write_text((output or "") + "\n[verifier] rust regression timed out after 1200s\n", encoding="utf-8")
    raise SystemExit(124)
log_path.write_text(proc.stdout, encoding="utf-8")
raise SystemExit(proc.returncode)
REGTEST
      stop_agent || cleanup_rc=$?
      if [ "$regression_rc" -eq 0 ]; then
        /usr/local/bin/python -I /tests/check_rust_regressions.py /logs/verifier/rust-regression.log || regression_rc=$?
      fi
      if [ "$regression_rc" -ne 0 ]; then
        echo "rust regression check failed (rc=$regression_rc)"
        if [ -f /logs/verifier/rust-regression.log ]; then
          echo "=== rust-regression.log (last 120 lines) ==="
          tail -n 120 /logs/verifier/rust-regression.log
          echo "=== end rust-regression.log ==="
        else
          echo "rust-regression.log is missing"
        fi
      fi
      if [ "$cleanup_rc" -eq 0 ]; then
        (
          cd "$stage"
          export DERENDER_RUST_BINARY="$verified_bin"
          export DERENDER_TEST_FRONTEND=rust
          PYTHONPATH=/tests PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 timeout 1200 \
            pytest --noconftest -c /dev/null --rootdir=/tests \
              -p no:cacheprovider -p verifier_support -v -s \
              --junitxml=/logs/verifier/derender.xml \
              /tests/test_derender_http.py /tests/test_derender_stream.py \
              /tests/test_derender_parsing.py
        ) || pytest_rc=$?
        /usr/local/bin/python -I /tests/check_junit.py /logs/verifier/derender.xml 87 || integrity_rc=$?
      else
        pytest_rc=1
        integrity_rc=1
      fi
    else
      if [ -f /logs/verifier/build.log ]; then
        cat /logs/verifier/build.log
      fi
      regression_rc=1
      pytest_rc=1
      integrity_rc=1
    fi
  else
    compile_rc=1
    regression_rc=1
    pytest_rc=1
    integrity_rc=1
  fi
  stop_agent || cleanup_rc=$?
else
  echo "agent processes are still running; not grading"
  stage_rc=1
  compile_rc=1
  regression_rc=1
  pytest_rc=1
  integrity_rc=1
fi

echo "rc summary: stage=$stage_rc compile=$compile_rc regression=$regression_rc pytest=$pytest_rc integrity=$integrity_rc cleanup=$cleanup_rc"

reward=0
if [ "$cleanup_rc" -eq 0 ] && [ "$stage_rc" -eq 0 ] && [ "$compile_rc" -eq 0 ] \
    && [ "$regression_rc" -eq 0 ] && [ "$pytest_rc" -eq 0 ] && [ "$integrity_rc" -eq 0 ]; then
  reward=1
fi

# Final rewards: temp file + fsync + atomic rename, publishing reward.json last.
env -i PATH=/usr/local/bin:/usr/bin:/bin \
  /usr/local/bin/python -I - "$reward" "$stage_rc" "$compile_rc" \
    "$regression_rc" "$pytest_rc" "$integrity_rc" "$cleanup_rc" <<'FINAL'
import json
import os
import sys

(
    reward,
    stage_rc,
    compile_rc,
    regression_rc,
    pytest_rc,
    integrity_rc,
    cleanup_rc,
) = (int(v) for v in sys.argv[1:8])
outputs = [
    ("reward.txt", f"{reward}\n"),
    (
        "reward.json",
        json.dumps(
            {
                "reward": reward,
                "command_exit_code": 1 - reward,
                "stage_exit_code": stage_rc,
                "compile_exit_code": compile_rc,
                "regression_exit_code": regression_rc,
                "pytest_exit_code": pytest_rc,
                "integrity_exit_code": integrity_rc,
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
