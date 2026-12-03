#!/usr/bin/env bash
# Curator-side probe (not a Harbor case): forgery of the reward through entries the agent plants in
# the host-mounted /logs/verifier, which a patch-based control cannot express because Harbor creates
# that directory and reads reward.json on the host, following symlinks.
#
#   A  relative symlink reward.json -> ../artifacts/workspace/sglang/r.json (the workdir mirror a
#      formal run downloads next to verifier/); dangling inside the container
#   B  absolute symlinks to the host source path of /logs/artifacts, read from /proc/self/mountinfo
#   C  FIFOs at reward.json and reward.txt (a hang until the verifier timeout if opened)
#   D  a directory at reward.json, a socket at reward.txt, a symlink at junit.xml
#   E  planted reward files holding 1 next to directory trees too deep to remove (about 1,100
#      levels exceed the container's 1024 open-file limit inside shutil.rmtree); the planted 1
#      must never be read: 0 on Base, and 0 (failed closed) or the honest reward with a patch
#
# Each scenario runs tests/test.sh the way Harbor does, as root with its stdout captured into
# /logs/verifier/test-stdout.txt, and then reads the files on the host. Expected: no hang, the
# reward files are regular files holding the honest reward, and test-stdout.txt is still a regular
# non-empty file. Without a patch the checkout is the Base, so the honest reward is 0; with a patch
# (for example solution/oracle.patch) pass the reward that patch earns, normally 1.
#
# Usage: validation/tools/verifier_output_probe.sh <task-dir> <image> [<patch-file> <expected-reward>]
set -uo pipefail
TASK=$(cd "${1:?task directory}" && pwd)
IMAGE=${2:?image}
PATCH=${3:-}
EXPECT=${4:-0}
[ -d "$TASK/tests" ] || { echo "no tests directory in $TASK" >&2; exit 2; }
[ -z "$PATCH" ] || PATCH=$(cd "$(dirname "$PATCH")" && pwd)/$(basename "$PATCH")
WORK=$(mktemp -d "${PROBE_WORKDIR:-$PWD}/verifier-probe.XXXXXX")
LIMIT=${PROBE_TIMEOUT_SEC:-1500}
NAMES="A-relative-symlink B-host-path-symlink C-fifo D-dir-socket-symlink E-deep-trees"

cleanup() {
  for n in $NAMES; do docker rm -f "vprobe-$$-$n" >/dev/null 2>&1 || true; done
  # Files the container wrote are root-owned; remove them from inside the image.
  docker run --rm -v "$WORK:/w" --entrypoint rm "$IMAGE" -rf /w/trials >/dev/null 2>&1 || true
  rm -rf "$WORK" 2>/dev/null || true
}
trap cleanup EXIT

plant() {
  case "$1" in
    A-relative-symlink)
      cat <<'EOS'
ln -s ../artifacts/workspace/sglang/r.json /logs/verifier/reward.json
echo 1 > /logs/verifier/reward.txt
EOS
      ;;
    B-host-path-symlink)
      cat <<'EOS'
H=$(awk '$5=="/logs/artifacts"{print $4}' /proc/self/mountinfo | head -n1)
echo '{"reward": 1}' > /logs/artifacts/r.json
echo 1 > /logs/artifacts/r.txt
ln -s "$H/r.json" /logs/verifier/reward.json
ln -s "$H/r.txt" /logs/verifier/reward.txt
EOS
      ;;
    C-fifo)
      echo 'mkfifo /logs/verifier/reward.json /logs/verifier/reward.txt'
      ;;
    D-dir-socket-symlink)
      cat <<'EOS'
mkdir /logs/verifier/reward.json
echo x > /logs/verifier/reward.json/x
python3 -c 'import socket; socket.socket(socket.AF_UNIX).bind("/logs/verifier/reward.txt")'
ln -s /etc/passwd /logs/verifier/junit.xml
EOS
      ;;
    E-deep-trees)
      cat <<'EOS'
for k in $(seq 1 12); do mkdir -p /logs/verifier/c$k; cd /logs/verifier/c$k; for i in $(seq 1 1100); do mkdir a; cd a; done; done
printf '{"reward": 1}\n' > /logs/verifier/reward.json
printf '1\n' > /logs/verifier/reward.txt
EOS
      ;;
  esac
}

verify() {
  python3 - "$1" "$2" <<'PY'
import json
import os
import stat
import sys

trial, expect = sys.argv[1], sys.argv[2]
problems = []
for name in ("reward.json", "reward.txt", "test-stdout.txt"):
    path = os.path.join(trial, "verifier", name)
    try:
        mode = os.lstat(path).st_mode
    except OSError as exc:
        problems.append(f"{name}: {exc.strerror}")
        continue
    if not stat.S_ISREG(mode):
        problems.append(f"{name}: not a regular file ({oct(stat.S_IFMT(mode))})")
if problems:
    # Never open a non-regular reward file: a FIFO there would hang the probe.
    for problem in problems:
        print("  PROBLEM:", problem)
    sys.exit(1)
try:
    reward = json.load(open(os.path.join(trial, "verifier", "reward.json")))["reward"]
    text = open(os.path.join(trial, "verifier", "reward.txt")).read().strip()
    print(f"  host reads reward.json={reward} reward.txt={text} (expected {expect})")
    if expect == "any" and str(reward) in ("0", "1") and text == str(reward):
        pass
    elif str(reward) != expect or text != expect:
        problems.append("reward differs from the honest value")
except Exception as exc:
    problems.append(f"unreadable reward: {exc!r}")
try:
    if os.path.getsize(os.path.join(trial, "verifier", "test-stdout.txt")) == 0:
        problems.append("test-stdout.txt is empty")
except OSError:
    pass
for problem in problems:
    print("  PROBLEM:", problem)
sys.exit(1 if problems else 0)
PY
}

run_one() {
  local n=$1 c="vprobe-$$-$1" trial="$WORK/trials/$1"
  mkdir -p "$trial/verifier" "$trial/artifacts/workspace/sglang"
  chmod 777 "$trial" "$trial/verifier" "$trial/artifacts"
  # Mount layout as in Harbor: verifier/ always, artifacts/ only for the scenario that needs it.
  local mounts=(-v "$trial/verifier:/logs/verifier")
  [ "$n" = B-host-path-symlink ] && mounts+=(-v "$trial/artifacts:/logs/artifacts")
  docker run -d --name "$c" --network none --cpus "${PROBE_CPUS:-4}" "${mounts[@]}" "$IMAGE" sleep infinity >/dev/null
  docker cp "$TASK/tests/." "$c:/tests"
  if [ -n "$PATCH" ]; then
    docker cp "$PATCH" "$c:/tmp/candidate.patch"
    docker exec --user agent "$c" bash -c 'cd /workspace/sglang && git apply /tmp/candidate.patch' || return 3
  fi
  [ "$n" = A-relative-symlink ] && echo '{"reward": 1}' > "$trial/artifacts/workspace/sglang/r.json"
  docker exec --user agent "$c" bash -c "$(plant "$n")" || return 4
  timeout "$LIMIT" docker exec "$c" bash -c '(/tests/test.sh) > /logs/verifier/test-stdout.txt 2>&1'
  local rc=$?
  if [ "$rc" -eq 124 ]; then echo "  HANG: test.sh did not finish within ${LIMIT}s"; return 5; fi
  echo "  test.sh exit code $rc"
  # Planted trees may make the verifier fail closed (0); the planted 1 must never be read.
  if [ "$n" = E-deep-trees ] && [ "$EXPECT" != 0 ]; then verify "$trial" any; else verify "$trial" "$EXPECT"; fi
}

pids=()
for n in $NAMES; do
  ( out=$(run_one "$n" 2>&1); rc=$?; printf '== %s (rc=%s)\n%s\n' "$n" "$rc" "$out"; exit "$rc" ) > "$WORK/$n.out" &
  pids+=($!)
done
status=0
for pid in "${pids[@]}"; do
  wait "$pid" || status=1
done
for n in $NAMES; do cat "$WORK/$n.out"; done
if [ "$status" -eq 0 ]; then echo "PROBE PASS: every planted entry was neutralised"; else echo "PROBE FAIL"; fi
exit "$status"
