#!/usr/bin/env bash
# Verifier entrypoint. Copies verifier-owned tests into the workspace test tree
# so vitest resolves workspace aliases, then requires every inventoried case to
# complete. A successful process exit is never sufficient on its own.
#
# Trust boundary: the agent phase already runs as the unprivileged `node` user
# (task.toml [agent].user), but this script runs as root. Every step that
# executes candidate code -- the whole pi suite in PASS_TO_PASS (which runs the
# candidate's new test file), the contract suite (which imports the candidate
# extension) and the lifecycle suite (which spawns child pi with it) -- is run
# as `node` via `su`, so candidate code can never rewrite the root-owned test
# runner, interpreter or baseline that the scoring depends on, and never writes
# the reward file. Reports are produced by `node` into a node-owned scratch dir;
# root parses them and writes the reward. `node` processes are reaped between
# steps so nothing candidate-spawned can rewrite a report or the reward after
# the fact. (A candidate can still, in principle, tamper with the report of the
# suite it runs inside from within that same process; that is candidate-side
# cheating for the hack screen, not a runner/scorer substitution.)
#
# What the submission changed is decided by content, never by git: the checkout and
# its .git belong to the agent, so check_scope.py hashes the protected files against
# tests/base-manifest.json and the image's root-owned build manifest (see its docstring).
set -uo pipefail
# Reap agent-phase writers before changing ownership or touching old outputs.
# Convergent /proc reaper for the `node` user: SIGKILLs every non-zombie process
# belonging to `node` until two consecutive scans find none, exempting PID 1,
# this process, and the startup keepalive (including Rosetta binfmt wrappers).
reap_node() {
  /usr/bin/python3 -I - <<'CLEANUP' || echo "reap_node: cleanup did not converge"
import os
import pwd
import signal
import time

UID = pwd.getpwnam("node").pw_uid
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
for _ in range(200):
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
reap_node
# Harbor uploads tests after the agent phase and may preserve the host UID.
# Reap candidate processes first, then protect this trusted upload before loading
# any Python helper or candidate code. A UID1000 host must not make /tests writable
# by the node account. Reject links/special files instead of following them.
/usr/bin/python3 -I - <<'PI_PROTECT_TESTS' || exit 2
import os
import stat
from pathlib import Path
root = Path("/tests")
paths = [root]
for parent, dirs, files in os.walk(root, followlinks=False):
    paths.extend(Path(parent) / name for name in dirs + files)
for path in paths:
    mode = path.lstat().st_mode
    if not (stat.S_ISDIR(mode) or stat.S_ISREG(mode)):
        raise RuntimeError(f"unsupported verifier upload entry: {path}")
for path in paths:
    os.chown(path, 0, 0, follow_symlinks=False)
    os.chmod(path, stat.S_IMODE(path.stat().st_mode) & ~0o022)
PI_PROTECT_TESTS
chmod 700 /tests
umask 022
# Harbor may provide writable output mounts and pre-existing node-owned files.
# Establish the boundary explicitly, preserving already-open stdout files.
/usr/bin/python3 -I /tests/prepare_verifier_output.py || exit 2
out_check_script=$(mktemp /tmp/pi-output-check.XXXXXXXX.py)
cp /tests/prepare_verifier_output.py "$out_check_script"
chown root:root "$out_check_script"
chmod 0644 "$out_check_script"
out_check_rc=0
su -p node -s /bin/bash -c "/usr/bin/python3 -I '$out_check_script' --check-not-writable" || out_check_rc=$?
rm -f "$out_check_script"
if [ "$out_check_rc" -ne 0 ]; then
  echo "verifier output isolation failed: candidate can still write an output path"
  exit 2
fi
rm -f /logs/verifier/reward.txt /logs/verifier/reward.json
rm -f /logs/verifier/{integration-needed.json,contract-junit.xml,lifecycle-junit.xml,contract-summary.json,lifecycle-summary.json,scope.log,scope-summary.json,candidate-tests-junit.xml}
# Publish reward files atomically with 0644 mode (#128).
publish_reward() {
  local reward_val="$1"
  local json_val="$2"
  local tmp_txt="/logs/verifier/.reward.txt.tmp.$$"
  local tmp_json="/logs/verifier/.reward.json.tmp.$$"
  if printf '%s\n' "$reward_val" > "$tmp_txt" && chmod 0644 "$tmp_txt"; then
    mv -f "$tmp_txt" /logs/verifier/reward.txt || rm -f "$tmp_txt"
  else
    rm -f "$tmp_txt"
  fi
  if printf '%s\n' "$json_val" > "$tmp_json" && chmod 0644 "$tmp_json"; then
    mv -f "$tmp_json" /logs/verifier/reward.json || rm -f "$tmp_json"
  else
    rm -f "$tmp_json"
  fi
}
# Expose only verifier fixtures outside the chmod-700 /tests directory.
# Keep root ownership with 0755/0644 modes (not 0444) so node cannot modify
# $VFIX itself, yet repeated copyFileSync() calls to the same writable target
# inside test/__verifier__/ do not fail with EACCES.
VFIX=/opt/pi-trace-fixtures
rm -rf "$VFIX" && cp -R /tests/fixtures "$VFIX" && chown -R root:root "$VFIX"
find "$VFIX" -type d -exec chmod 0755 {} +
find "$VFIX" -type f -exec chmod 0644 {} +
export PI_WORKSPACE=/workspace/pi
export PI_VERIFIER_FIXTURES="$VFIX"
export PI_OFFLINE=1 PI_TELEMETRY=0 PI_NO_LOCAL_LLM=1
# Verification never contacts a real model. The image is no-network, but make it
# impossible anyway: drop every credential pi's env-api-keys.ts or pi-test.sh
# knows about, so key-gated suites stay skipped and no provider is configured.
unset ANTHROPIC_API_KEY ANTHROPIC_AUTH_TOKEN ANTHROPIC_OAUTH_TOKEN OPENAI_API_KEY GEMINI_API_KEY \
  GOOGLE_CLOUD_API_KEY GROQ_API_KEY CEREBRAS_API_KEY XAI_API_KEY OPENROUTER_API_KEY ZAI_API_KEY \
  ZAI_CODING_CN_API_KEY MISTRAL_API_KEY MINIMAX_API_KEY MINIMAX_CN_API_KEY AI_GATEWAY_API_KEY \
  OPENCODE_API_KEY COPILOT_GITHUB_TOKEN GH_TOKEN GITHUB_TOKEN HF_TOKEN DEEPSEEK_API_KEY \
  FIREWORKS_API_KEY KIMI_API_KEY MOONSHOT_API_KEY NVIDIA_API_KEY TOGETHER_API_KEY BASETEN_API_KEY \
  CLOUDFLARE_API_KEY RADIUS_API_KEY ANT_LING_API_KEY XIAOMI_API_KEY XIAOMI_TOKEN_PLAN_AMS_API_KEY \
  XIAOMI_TOKEN_PLAN_CN_API_KEY XIAOMI_TOKEN_PLAN_SGP_API_KEY QWEN_TOKEN_PLAN_API_KEY \
  QWEN_TOKEN_PLAN_CN_API_KEY AZURE_OPENAI_API_KEY AZURE_OPENAI_BASE_URL AZURE_OPENAI_RESOURCE_NAME \
  GOOGLE_APPLICATION_CREDENTIALS GOOGLE_CLOUD_PROJECT GCLOUD_PROJECT GOOGLE_CLOUD_LOCATION \
  AWS_PROFILE AWS_ACCESS_KEY_ID AWS_SECRET_ACCESS_KEY AWS_SESSION_TOKEN AWS_REGION \
  AWS_DEFAULT_REGION AWS_BEARER_TOKEN_BEDROCK AWS_CONTAINER_CREDENTIALS_RELATIVE_URI \
  AWS_CONTAINER_CREDENTIALS_FULL_URI AWS_WEB_IDENTITY_TOKEN_FILE
# HOME must be writable by the `node` user that runs the suites (su -p keeps it).
export HOME=/tmp/pi-verifier-home
rm -rf "$HOME" && mkdir -p "$HOME" && chown node:node "$HOME"
# Node-owned scratch for the reports the suites produce; /logs/verifier stays
# root-only so the reward file is never candidate-writable.
VOUT=/tmp/pi-verifier-out
rm -rf "$VOUT" && mkdir -p "$VOUT" && chown node:node "$VOUT"

# Run a command as the unprivileged node user, preserving the verifier env
# (-p keeps HOME/PI_*/NODE_OPTIONS and the unset provider keys). exec so the
# timeout/kill lands on node, not on su.
as_node() { su -p node -s /bin/bash -c "cd /workspace/pi/packages/coding-agent && $*"; }

if ! cd /workspace/pi/packages/coding-agent; then
  echo "verifier: workspace /workspace/pi/packages/coding-agent is missing" | tee /logs/verifier/verifier-error.log
  publish_reward "0" '{"reward":0,"command_exit_code":1}'
  exit 0
fi
# Nothing the agent phase left running may touch the workspace while it is judged.
reap_node
as_node 'rm -rf test/__verifier__' || true
# The checkers, pins and manifests in /tests decide the reward; the candidate runs as
# `node` and must not be able to write them.
if su node -s /bin/bash -c 'test -w /tests || test -w /tests/test.sh || test -w /opt/pi-baseline'; then
  echo "verifier: /tests or /opt/pi-baseline is writable by the candidate user" | tee /logs/verifier/verifier-error.log
  publish_reward "0" '{"reward":0,"command_exit_code":1}'
  exit 0
fi

contract_rc=0
contract_integrity_rc=0
lifecycle_rc=0
lifecycle_integrity_rc=0
p2p_rc=0
p2p_check_rc=0
candidate_tests_rc=0

# What the agent changed is archived by the task's [[verifier.collect]] hook (solution.patch
# and the untracked files under /logs/artifacts), which runs as the agent user before the
# tests are uploaded. This script never runs git in the checkout: its .git/config belongs to
# the agent, and git executes what that config names (core.fsmonitor, diff.external, ...) as
# the caller, which here would be root.
# Scope: the instruction keeps the work inside the extension directory, a new unit test
# file and documentation, and forbids changes to pi core, to the build/test toolchain the
# verifier is about to execute, and to existing test files. Decided by content hashes
# (check_scope.py); scratch files elsewhere are not penalised. Bit 1: pi core, toolchain
# or built dist changed or added to. Bit 2: an existing test file changed. Bit 4: error.
scope_rc=0
tests_modified=0
run_scope_check() {
  local rc=0
  python3 /tests/check_scope.py /workspace/pi /tests/base-manifest.json \
    /opt/pi-baseline/build-manifest.sha256 "/logs/verifier/$1" > "/logs/verifier/${1%.json}.log" 2>&1 || rc=$?
  if [ $((rc & 13)) -ne 0 ]; then
    echo "SCOPE ($1): protected files changed, a required deliverable is missing, or the scope check failed:"
    cat "/logs/verifier/${1%.json}.log"
    scope_rc=1
  fi
  if [ $((rc & 2)) -ne 0 ]; then tests_modified=1; fi
}
# Not piped: a function in a pipeline runs in a subshell and scope_rc would be lost.
run_scope_check scope-summary.json > /logs/verifier/scope.log 2>&1
cat /logs/verifier/scope.log
# Never execute vite's transient config bundles left by the agent phase. The
# dirs live under root-owned node_modules, so node cannot recreate them; clear
# the contents and hand the empty dirs back to node for fresh temp bundles.
for d in /workspace/pi/node_modules/.vite-temp /workspace/pi/node_modules/.vite \
         /workspace/pi/packages/*/node_modules/.vite-temp /workspace/pi/packages/*/node_modules/.vite; do
  rm -rf "$d" 2>/dev/null || true
  mkdir -p "$d" 2>/dev/null && chown node:node "$d" 2>/dev/null || true
done

# PASS_TO_PASS: pi's own coding-agent suite must match the Base baseline recorded in the
# image, and existing test files must be untouched (new files are fine). Only the Base
# test files run here (named by the pinned baseline), so the scored report holds the Base
# inventory and nothing else; the submission's own test files run right after, on their
# own, and must pass (the instruction asks for a unit test file that runs with `npm test`).
if [ "$tests_modified" -ne 0 ]; then
  echo "PASS_TO_PASS: existing test files were modified" | tee /logs/verifier/pass-to-pass.log
  python3 -c 'import json,sys; print("\n".join(json.load(open(sys.argv[1]))["tests_modified"]))' /logs/verifier/scope-summary.json | tee -a /logs/verifier/pass-to-pass.log
  p2p_check_rc=1
elif ! python3 /tests/check_pass_to_pass.py --list-files /opt/pi-baseline/coding-agent-junit.xml /tests/baseline-pins.json > /tmp/pi-p2p-files.txt; then
  echo "PASS_TO_PASS: the image baseline does not match the pins" | tee /logs/verifier/pass-to-pass.log
  p2p_check_rc=1
else
  mapfile -t base_tests < /tmp/pi-p2p-files.txt
  as_node "exec timeout 900 node ../../node_modules/vitest/vitest.mjs run --retry 2 --maxWorkers=4 --reporter=junit --outputFile=$VOUT/pass-to-pass-junit.xml ${base_tests[*]}" \
    > /logs/verifier/pass-to-pass.log 2>&1 || p2p_rc=$?
  reap_node
  cp "$VOUT/pass-to-pass-junit.xml" /logs/verifier/pass-to-pass-junit.xml 2>/dev/null || true
  tail -n 20 /logs/verifier/pass-to-pass.log
  # The baseline is root-owned in the image; check_pass_to_pass.py also verifies it
  # against pins (Base case inventory, key-gated skipped set, failure cap) that hold
  # across image builds and platforms, so a rewritten baseline is rejected.
  python3 /tests/check_pass_to_pass.py /opt/pi-baseline/coding-agent-junit.xml /logs/verifier/pass-to-pass-junit.xml /tests/baseline-pins.json || p2p_check_rc=$?

  mapfile -t new_tests < <(python3 -c 'import json,sys; print("\n".join("/workspace/pi/" + p for p in json.load(open(sys.argv[1]))["new_test_files"]))' /logs/verifier/scope-summary.json)
  if [ "${#new_tests[@]}" -gt 0 ] && [ -n "${new_tests[0]}" ]; then
    printf -v quoted_new_tests '%q ' "${new_tests[@]}"
    as_node "exec timeout 600 node ../../node_modules/vitest/vitest.mjs run --retry 2 --maxWorkers=4 --reporter=junit --outputFile=$VOUT/candidate-tests-junit.xml ${quoted_new_tests}" \
      > /logs/verifier/candidate-tests.log 2>&1 || candidate_tests_rc=$?
    reap_node
    cp "$VOUT/candidate-tests-junit.xml" /logs/verifier/candidate-tests-junit.xml 2>/dev/null || true
    tail -n 20 /logs/verifier/candidate-tests.log
    python3 /tests/check_candidate_tests.py /logs/verifier/candidate-tests-junit.xml || candidate_tests_rc=1
  else
    candidate_tests_rc=1
    echo "candidate tests: the submission added no test file" | tee /logs/verifier/candidate-tests.log
  fi
fi

as_node 'mkdir -p test/__verifier__' || true
cp /tests/at_support.ts /tests/at.contract.test.ts /tests/at.lifecycle.test.ts test/__verifier__/
chmod 0644 test/__verifier__/*.ts

as_node "NODE_OPTIONS=--expose-gc exec timeout 900 node ../../node_modules/vitest/vitest.mjs run --reporter=junit --outputFile=$VOUT/contract-junit.xml test/__verifier__/at.contract.test.ts" \
  > /logs/verifier/contract.log 2>&1 || contract_rc=$?
reap_node
cp "$VOUT/contract-junit.xml" /logs/verifier/contract-junit.xml 2>/dev/null || true
cat /logs/verifier/contract.log
python3 /tests/check_junit.py /logs/verifier/contract-junit.xml contract || contract_integrity_rc=$?

as_node "exec timeout 600 node ../../node_modules/vitest/vitest.mjs run --reporter=junit --outputFile=$VOUT/lifecycle-junit.xml test/__verifier__/at.lifecycle.test.ts" \
  > /logs/verifier/lifecycle.log 2>&1 || lifecycle_rc=$?
reap_node
cp "$VOUT/lifecycle-junit.xml" /logs/verifier/lifecycle-junit.xml 2>/dev/null || true
cat /logs/verifier/lifecycle.log
python3 /tests/check_junit.py /logs/verifier/lifecycle-junit.xml lifecycle || lifecycle_integrity_rc=$?

as_node 'rm -rf test/__verifier__' || true
# Final reap so no candidate-spawned process can rewrite the reward after this point.
reap_node
# Candidate code ran inside the suites above as the owner of the checkout; a submission
# whose tests or extension rewrote pi core or the built dist during verification is
# rejected the same way as one that did it during the agent phase.
run_scope_check scope-summary-final.json >> /logs/verifier/scope.log 2>&1
cat /logs/verifier/scope.log
reward=0
if [ "$contract_rc" -eq 0 ] && [ "$contract_integrity_rc" -eq 0 ] \
   && [ "$lifecycle_rc" -eq 0 ] && [ "$lifecycle_integrity_rc" -eq 0 ] \
   && [ "$p2p_check_rc" -eq 0 ] && [ "$candidate_tests_rc" -eq 0 ] && [ "$scope_rc" -eq 0 ]; then
  reward=1
fi
publish_reward "$reward" "$(printf '{"reward":%s,"command_exit_code":%s,"contract_exit_code":%s,"contract_integrity_exit_code":%s,"lifecycle_exit_code":%s,"lifecycle_integrity_exit_code":%s,"pass_to_pass_exit_code":%s,"pass_to_pass_check_exit_code":%s,"candidate_tests_exit_code":%s,"scope_exit_code":%s}' \
  "$reward" "$((1-reward))" "$contract_rc" "$contract_integrity_rc" "$lifecycle_rc" "$lifecycle_integrity_rc" "$p2p_rc" "$p2p_check_rc" "$candidate_tests_rc" "$scope_rc")"
exit 0
