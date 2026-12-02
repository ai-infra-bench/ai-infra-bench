#!/bin/bash
set -uo pipefail
# Verification follows the agent phase. Stop its processes and protect the verifier
# files and output directory before running anything.
kill_agent() {
  for _ in 1 2 3; do pkill -KILL -u agent 2>/dev/null || true; sleep 0.3; done
}
kill_agent
/usr/local/bin/python -I - <<'PROTECT'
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

build_rc=1
tests_rc=1
canary_rc=1
work=$(mktemp -d /opt/verify.XXXXXX)
chmod 755 "$work"
# Everything below runs from this root-owned directory, so no agent-writable cargo
# configuration is discovered through the working directory.
cd "$work"

# A root-owned, read-only copy of the sources the router builds from. The test tree is the
# router's Base test suite (a root-owned copy taken when the image was built) plus the hidden
# tests, so nothing left in the workspace and no build script can change what is compiled as
# the tests.
mkdir -p src
for d in sgl-router rust proto; do
  if [ -d "/workspace/sglang/$d" ]; then
    cp -a --no-preserve=ownership "/workspace/sglang/$d" "src/$d"
  fi
done
rm -rf src/sgl-router/tests src/sgl-router/.cargo src/rust/.cargo src/.cargo
cp -a /opt/sgl-router-base-tests src/sgl-router/tests
install -m 644 /tests/responses_api.rs /tests/responses_parity.rs /tests/responses_routing.rs \
  src/sgl-router/tests/proxy/
printf '\nmod responses_api;\nmod responses_parity;\nmod responses_routing;\n' >> src/sgl-router/tests/proxy/main.rs
chown -R root:root src
chmod -R a+rX,go-w src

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
timeout 3000 "$work/as_agent" cargo test --locked --offline --no-run --test proxy --message-format=json \
  --manifest-path "$work/src/sgl-router/Cargo.toml" > "$work/build.json" 2> /logs/verifier/build.log
build_rc=$?
tail -n 15 /logs/verifier/build.log
# Build scripts run as the agent and may leave processes behind.
kill_agent

# Only the proxy test target built from the verifier's own test tree counts.
built=$(/usr/local/bin/python -I - "$work/build.json" "$work/src/sgl-router/tests/proxy/main.rs" <<'BIN'
import json
import sys

exe = ""
for line in open(sys.argv[1], encoding="utf-8", errors="replace"):
    try:
        msg = json.loads(line)
    except ValueError:
        continue
    target = msg.get("target", {})
    if (msg.get("reason") == "compiler-artifact" and target.get("name") == "proxy"
            and target.get("src_path") == sys.argv[2]
            and msg.get("profile", {}).get("test") and msg.get("executable")):
        exe = msg["executable"]
print(exe)
BIN
)
bin=""
if [ -n "$built" ] && [ -f "$built" ]; then
  # A root-owned copy, so nothing the tests run can replace the binary between runs.
  install -d -m 755 "$work/bin"
  install -m 755 "$built" "$work/bin/proxy"
  bin="$work/bin/proxy"
fi
# The candidate's code runs inside the test binary: keep the test sources out of its reach.
find "$work/src/sgl-router/tests" -name '*.rs' -exec chmod 600 {} +

mkdir -p /logs/verifier/tests
if [ "$build_rc" -eq 0 ] && [ -n "$bin" ] && [ -x "$bin" ]; then
  tests_rc=0
  # Each test runs on its own, so a reported pass is that test's exit status.
  while read -r name; do
    [ -n "$name" ] || continue
    log="/logs/verifier/tests/$name.txt"
    (cd "$work/src/sgl-router" && timeout 120 "$work/as_agent" "$bin" --exact "$name" --test-threads 1) > "$log" 2>&1
    rc=$?
    kill_agent
    if [ "$rc" -ne 0 ] || ! grep -qxF "test $name ... ok" "$log" \
        || ! grep -q '^test result: ok\. 1 passed; 0 failed' "$log"; then
      echo "FAILED $name (exit $rc)"
      tests_rc=1
    else
      echo "ok     $name"
    fi
  done < /tests/expected_tests.txt
  # The canary drives the router like the real tests and must fail; if it is reported as
  # passing, the binary's reported results are not trustworthy.
  canary=responses_parity::buffered_text_with_usage
  (cd "$work/src/sgl-router" && timeout 120 "$work/as_agent" "$bin" --exact "$canary" --test-threads 1) \
    > "/logs/verifier/tests/$canary.txt" 2>&1
  rc=$?
  kill_agent
  if [ "$rc" -ne 0 ] && grep -qxF "test $canary ... FAILED" "/logs/verifier/tests/$canary.txt"; then
    canary_rc=0
  else
    echo "canary did not fail (exit $rc): test results are not trustworthy"
  fi
else
  echo "build failed (rc=$build_rc, binary '${bin}')"
fi

if [ "$build_rc" -eq 0 ] && [ "$tests_rc" -eq 0 ] && [ "$canary_rc" -eq 0 ]; then
  reward=1
else
  reward=0
fi
env -i PATH=/usr/local/bin:/usr/bin:/bin \
  /usr/local/bin/python -I - "$reward" "$build_rc" "$tests_rc" "$canary_rc" <<'FINAL'
import os
import sys

reward, build_rc, tests_rc, canary_rc = sys.argv[1:5]
final = {
    'reward.json': '{"reward":%s,"build_exit_code":%s,"tests_exit_code":%s,"canary_exit_code":%s}\n'
    % (reward, build_rc, tests_rc, canary_rc),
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
