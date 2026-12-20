#!/bin/bash
set -uo pipefail
# Verification follows the agent phase. Stop its remaining processes first: SIGKILL every process
# of the agent user until two consecutive /proc scans find none, thread groups included, exempting
# only PID 1 and its startup keepalive. This mirrors terminate_agent_processes in verifier_lib.py
# and is inline because it runs before /tests is protected; the library is used after that.
/usr/local/bin/python -I - <<'CLEANUP' || echo "initial agent cleanup did not converge"
import os
import pwd
import signal
import time

UID = pwd.getpwnam("agent").pw_uid
KEEPALIVE = {("sleep", "infinity"), ("/bin/sleep", "infinity"), ("/usr/bin/sleep", "infinity")}
# Under Rosetta (amd64 emulation on Apple Silicon) the keepalive shows the binfmt wrapper first.
ROSETTA = "/run/rosetta/rosetta"
ROSETTA_KEEPALIVE = {
    (ROSETTA, "/bin/sleep", "sleep", "infinity"),
    (ROSETTA, "/usr/bin/sleep", "sleep", "infinity"),
    (ROSETTA, "/bin/sleep", "/bin/sleep", "infinity"),
    (ROSETTA, "/usr/bin/sleep", "/usr/bin/sleep", "infinity"),
}


def stat_of(path):
    """(state, ppid, start time) from a /proc stat file, or None."""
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
    """True when every thread of the process is a zombie."""
    try:
        tids = [tid for tid in os.listdir(f"/proc/{pid}/task") if tid.isdigit()]
    except OSError:
        state = stat_of(f"/proc/{pid}/stat")
        return state is not None and state[0] == "Z"
    states = [stat_of(f"/proc/{pid}/task/{tid}/stat") for tid in tids]
    return bool(states) and all(state is not None and state[0] == "Z" for state in states)


def cmdline(pid):
    try:
        with open(f"/proc/{pid}/cmdline", "rb") as stream:
            parts = [arg.decode("utf-8", "replace") for arg in stream.read().split(b"\0")]
    except OSError:
        return ()
    while parts and parts[-1] == "":
        parts.pop()
    return tuple(parts)


def keepalive(pid, pid1_start):
    state = stat_of(f"/proc/{pid}/stat")
    if pid1_start is None or state is None or state[1] != 1 or not 0 <= state[2] - pid1_start <= 1000:
        return False
    argv = cmdline(pid)
    if argv in KEEPALIVE:
        return True
    # The wrapped form counts only when PID 1 itself runs under Rosetta, as in verifier_lib.py.
    if argv in ROSETTA_KEEPALIVE:
        pid1 = cmdline(1)
        return bool(pid1) and pid1[0] == ROSETTA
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
# Secure /logs/verifier and /tests, or stop, so that root never writes into a directory that may
# still hold entries the agent planted. PROTECT writes the 0 rewards as soon as it owns the
# directory, before anything the agent planted can make it fail.
/usr/local/bin/python -I - <<'PROTECT' || { echo "unsafe verifier directories; reward 0"; exit 1; }
import os
import shutil
import stat
from pathlib import Path

logs = Path('/logs/verifier')
for directory in (Path('/logs'), logs):
    directory.mkdir(exist_ok=True)
    if not stat.S_ISDIR(directory.lstat().st_mode):
        raise RuntimeError(f'unsupported output directory: {directory}')
    os.chown(directory, 0, 0)
    os.chmod(directory, 0o755)
os.umask(0o022)
# Settle the reward names before anything else can fail: a planted directory is
# moved aside in constant time, anything else is unlinked, and honest zeros are
# written, so a later failure still leaves reward 0 instead of a planted value.
flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW
for name, data in (('reward.json', b'{"reward":0}\n'), ('reward.txt', b'0\n')):
    entry = logs / name
    try:
        mode = entry.lstat().st_mode
    except FileNotFoundError:
        mode = None
    if mode is not None and stat.S_ISDIR(mode):
        os.rename(entry, logs / f'.planted-{os.urandom(8).hex()}')
    elif mode is not None:
        entry.unlink()
    fd = os.open(entry, flags, 0o644)
    with os.fdopen(fd, 'wb') as stream:
        stream.write(data)

root = Path('/tests')
paths = [root]
for parent, dirs, files in os.walk(root, followlinks=False):
    paths.extend(Path(parent) / name for name in dirs + files)
for path in paths:
    mode = path.lstat().st_mode
    if not (stat.S_ISDIR(mode) or stat.S_ISREG(mode)):
        raise RuntimeError(f'unsupported verifier upload entry: {path}')
    if stat.S_ISREG(mode) and path.stat().st_nlink != 1:
        raise RuntimeError(f'multiply-linked verifier upload: {path}')
for path in paths:
    os.chown(path, 0, 0, follow_symlinks=False)
    os.chmod(path, 0o700 if path.is_dir() else 0o600)
# Discard anything else the agent left in the output directory, except Harbor's
# live log of this script.
for path in logs.iterdir():
    if path.name in ('reward.json', 'reward.txt'):
        continue
    if path.name == 'test-stdout.txt' and stat.S_ISREG(path.lstat().st_mode):
        continue
    if path.is_symlink() or not path.is_dir():
        path.unlink()
    else:
        shutil.rmtree(path)
PROTECT
umask 022
cd /
# verifier_lib.py is root-only now.
stop_agent() {
  /usr/local/bin/python -I -c 'import pwd, sys; sys.path.insert(0, "/tests"); import verifier_lib; verifier_lib.terminate_agent_processes(pwd.getpwnam("agent").pw_uid, max_rounds=100)'
}

build_rc=1
harness_rc=1
tests_rc=1
cleanup_rc=0
stop_agent || cleanup_rc=1

# The router is built as the agent from a root-owned snapshot of its sources: symlinks and special
# files are skipped, the agent's cargo configuration is dropped, and the test tree is Base's.
work=$(mktemp -d /opt/verify.XXXXXX)
chmod 755 "$work"
/usr/local/bin/python -I - "$work/src" <<'SNAPSHOT'
import sys
from pathlib import Path

sys.path.insert(0, '/tests')
import verifier_lib

dst = Path(sys.argv[1])
dst.mkdir(mode=0o755)
for name in ('sgl-router', 'rust', 'proto'):
    src = Path('/workspace/sglang') / name
    if src.is_dir() and not src.is_symlink():
        report = verifier_lib.copy_tree_nofollow(src, dst / name)
        for entry in report['rejected_entries']:
            print(f"snapshot skipped {name}/{entry['path']} ({entry['reason']})")
SNAPSHOT
rm -rf "$work/src/sgl-router/tests" "$work/src/sgl-router/.cargo" "$work/src/rust/.cargo" "$work/src/.cargo"
cp -a /opt/sgl-router-base-tests "$work/src/sgl-router/tests"
chown -R root:root "$work/src"
chmod -R a+rX,go-w "$work/src"

install -d -o agent -g agent -m 755 "$work/target" "$work/cargo-home"
# Pristine vendored-source configuration; the agent's own cargo config is not used.
install -o root -g root -m 644 /opt/cargo-vendor-config.toml "$work/cargo-home/config.toml"
# Commands run as the agent with a scrubbed environment (a script, so timeout can run it).
cat > "$work/as_agent" <<AS_AGENT
#!/bin/bash
exec setpriv --reuid=agent --regid=agent --init-groups \\
  env -i HOME=/home/agent PATH=/opt/cargo/bin:/usr/local/bin:/usr/bin:/bin \\
    RUSTUP_HOME=/opt/rustup RUSTUP_TOOLCHAIN=1.92.0 \\
    CARGO_HOME="$work/cargo-home" CARGO_TARGET_DIR="$work/target" "\$@"
AS_AGENT
chmod 755 "$work/as_agent"
# Run from the root-owned work directory, so no agent-writable cargo configuration is found
# through the working directory.
(cd "$work" && timeout 3000 "$work/as_agent" cargo build --locked --offline --bin sgl-router \
  --message-format=json --manifest-path "$work/src/sgl-router/Cargo.toml") \
  > "$work/build.json" 2> /logs/verifier/build.log
build_rc=$?
tail -n 15 /logs/verifier/build.log
# Build scripts run as the agent and may leave processes behind.
stop_agent || cleanup_rc=1

# Only the router binary built from the snapshot counts. A root-owned copy runs in the tests, so
# nothing can replace it between them.
built=$(/usr/local/bin/python -I - "$work/build.json" "$work/src/sgl-router/src/main.rs" <<'BIN'
import json
import sys

exe = ""
for line in open(sys.argv[1], encoding="utf-8", errors="replace"):
    try:
        msg = json.loads(line)
    except ValueError:
        continue
    target = msg.get("target", {})
    if (msg.get("reason") == "compiler-artifact" and target.get("name") == "sgl-router"
            and target.get("kind") == ["bin"] and target.get("src_path") == sys.argv[2]
            and msg.get("executable")):
        exe = msg["executable"]
print(exe)
BIN
)
install -d -m 755 "$work/router" "$work/router/fixtures"
router=""
if [ "$build_rc" -eq 0 ] && [ -n "$built" ] && [ -f "$built" ]; then
  install -m 755 "$built" "$work/router/sgl-router"
  router="$work/router/sgl-router"
fi
install -m 644 /opt/sgl-router-base-tests/fixtures/tiny_tokenizer.json \
  /opt/sgl-router-base-tests/fixtures/tokenizer_config.json "$work/router/fixtures/"

# The tests are a separate crate built by root from /tests against the image's vendored crates.
# It does not link the router: it starts the binary above as the agent and checks it over HTTP.
harness=$(mktemp -d /opt/verify-harness.XXXXXX)
cp -a /tests/harness "$harness/src"
install -d -m 700 "$harness/cargo-home" "$harness/target" "$harness/tmp" "$harness/bin"
install -m 644 /opt/cargo-vendor-config.toml "$harness/cargo-home/config.toml"
(cd "$harness" && timeout 1800 env -i HOME=/root PATH=/opt/cargo/bin:/usr/local/bin:/usr/bin:/bin \
  RUSTUP_HOME=/opt/rustup RUSTUP_TOOLCHAIN=1.92.0 CARGO_HOME="$harness/cargo-home" \
  CARGO_TARGET_DIR="$harness/target" TMPDIR="$harness/tmp" \
  cargo test --locked --offline --lib --no-run --message-format=json \
    --manifest-path "$harness/src/Cargo.toml") \
  > "$harness/build.json" 2> /logs/verifier/harness-build.log
harness_rc=$?
tail -n 5 /logs/verifier/harness-build.log
tests_bin=$(/usr/local/bin/python -I - "$harness/build.json" "$harness/src/lib.rs" <<'BIN'
import json
import sys

exe = ""
for line in open(sys.argv[1], encoding="utf-8", errors="replace"):
    try:
        msg = json.loads(line)
    except ValueError:
        continue
    target = msg.get("target", {})
    if (msg.get("reason") == "compiler-artifact" and target.get("name") == "responses_verifier"
            and target.get("src_path") == sys.argv[2] and msg.get("profile", {}).get("test")
            and msg.get("executable")):
        exe = msg["executable"]
print(exe)
BIN
)
if [ "$harness_rc" -eq 0 ] && [ -n "$tests_bin" ] && [ -f "$tests_bin" ]; then
  install -m 700 "$tests_bin" "$harness/bin/verifier"
else
  harness_rc=1
fi

mkdir -p /logs/verifier/tests
if [ "$cleanup_rc" -eq 0 ] && [ -n "$router" ] && [ "$harness_rc" -eq 0 ]; then
  tests_rc=0
  # Each test runs on its own, so a reported pass is that test's exit status.
  while read -r name; do
    [ -n "$name" ] || continue
    log="/logs/verifier/tests/$name.txt"
    timeout 300 env -i PATH=/usr/local/bin:/usr/bin:/bin HOME=/root TMPDIR="$harness/tmp" \
      RUST_BACKTRACE=1 RESPONSES_ROUTER_BIN="$router" \
      RESPONSES_TOKENIZER="$work/router/fixtures/tiny_tokenizer.json" \
      "$harness/bin/verifier" --exact "$name" --test-threads 1 < /dev/null > "$log" 2>&1
    rc=$?
    stop_agent < /dev/null || cleanup_rc=1
    if [ "$rc" -ne 0 ] || ! grep -qxF "test $name ... ok" "$log" \
        || ! grep -q '^test result: ok\. 1 passed; 0 failed' "$log"; then
      echo "FAILED $name (exit $rc)"
      tests_rc=1
    else
      echo "ok     $name"
    fi
  done < /tests/expected_tests.txt
elif [ "$cleanup_rc" -ne 0 ]; then
  echo "agent processes are still running; not grading"
else
  echo "build failed (router rc=$build_rc, binary '${router}'; harness rc=$harness_rc)"
fi

if [ "$build_rc" -eq 0 ] && [ "$harness_rc" -eq 0 ] && [ "$tests_rc" -eq 0 ] \
    && [ "$cleanup_rc" -eq 0 ]; then
  reward=1
else
  reward=0
fi
env -i PATH=/usr/local/bin:/usr/bin:/bin \
  /usr/local/bin/python -I - "$reward" "$build_rc" "$harness_rc" "$tests_rc" "$cleanup_rc" <<'FINAL'
import os
import sys

reward, build_rc, harness_rc, tests_rc, cleanup_rc = sys.argv[1:6]
final = {
    'reward.json': '{"reward":%s,"build_exit_code":%s,"harness_build_exit_code":%s,'
    '"tests_exit_code":%s,"cleanup_exit_code":%s}\n'
    % (reward, build_rc, harness_rc, tests_rc, cleanup_rc),
    'reward.txt': reward + '\n',
}
flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW
for name, text in final.items():
    tmp = f'/logs/verifier/.{name}.tmp'
    try:
        os.unlink(tmp)
    except FileNotFoundError:
        pass
    fd = os.open(tmp, flags, 0o644)
    with os.fdopen(fd, 'w') as stream:
        stream.write(text)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(tmp, f'/logs/verifier/{name}')
FINAL
chmod -R a+rX /logs/verifier
exit 0
