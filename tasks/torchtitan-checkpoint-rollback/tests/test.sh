#!/usr/bin/env bash
set -euo pipefail
cd /
python=/usr/local/bin/python
"$python" -I -S /tests/freeze_submission.py stop-agent
"$python" -I -S /tests/reward_output.py init
umask 022
scratch=$(mktemp -d /tmp/torchtitan-verifier.XXXXXXXX)
trap 'rm -rf -- "$scratch"' EXIT
chmod 755 "$scratch"
"$python" -I -S /tests/freeze_submission.py snapshot "$scratch/candidate"
mkdir "$scratch/tests"
for name in test_checkpoint_rollback.py worker.py; do
  install -o root -g root -m 644 "/tests/$name" "$scratch/tests/$name"
done
install -d -o nobody -g nogroup -m 700 "$scratch/home"
cd "$scratch"
logs=/logs/verifier
# Only the parent writes reports. The worker streams test phases over fd 3.
worker() {
  local rc=0
  timeout -k 10 1800 setpriv --reuid=nobody --regid=nogroup --clear-groups --no-new-privs \
    env -i PATH=/usr/local/bin:/usr/bin:/bin HOME="$scratch/home" TMPDIR="$scratch/home" \
    PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 OMP_NUM_THREADS=1 \
    "$python" -I -B "$scratch/tests/worker.py" "$scratch/candidate" \
      --noconftest -c /dev/null --rootdir="$scratch/tests" -p no:cacheprovider -v -s \
      "$scratch/tests/test_checkpoint_rollback.py" || rc=$?
  printf 'worker exit=%d\n' "$rc" >&2
  [[ $rc == 42 ]]
}
pytest_rc=0
worker 3>&1 > "$logs/pytest.log" 2>&1 | /bin/cat > "$scratch/events" || pytest_rc=$?
integrity_rc=0
"$python" -I -S /tests/check_junit.py "$logs/junit.xml" "$scratch/events" \
  > "$logs/integrity.log" 2>&1 || integrity_rc=$?
reward=0
if [[ $pytest_rc == 0 && $integrity_rc == 0 ]]; then
  reward=1
fi
printf '{"reward":%s,"pytest_exit":%s,"integrity_exit":%s}\n' \
  "$reward" "$pytest_rc" "$integrity_rc" > "$logs/status.json"
"$python" -I -S /tests/reward_output.py publish "$reward"
printf 'reward=%s pytest_exit=%s integrity_exit=%s\n' "$reward" "$pytest_rc" "$integrity_rc"
