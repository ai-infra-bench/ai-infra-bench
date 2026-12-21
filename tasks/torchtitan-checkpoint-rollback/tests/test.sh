#!/usr/bin/env bash
set -euo pipefail
cd /
python=/usr/local/bin/python
"$python" -I -S /tests/freeze_submission.py stop-agent
"$python" -I -S /tests/reward_output.py init
# Protect the originals too, not just the staged copy. Harbor uploads /tests.
chown root:root /tests
chmod 700 /tests
umask 022
scratch=$(mktemp -d /tmp/torchtitan-verifier.XXXXXXXX)
trap 'rm -rf -- "$scratch"' EXIT
chmod 755 "$scratch"
"$python" -I -S /tests/freeze_submission.py snapshot "$scratch/candidate"
install -o root -g root -m 644 /tests/worker.py "$scratch/worker.py"
install -d -o nobody -g nogroup -m 700 "$scratch/home"
cd "$scratch"
logs=/logs/verifier
# Only the isolated parent runs pytest. Keep reports and tracebacks private
# until workers have exited. No worker inherits a report or event descriptor.
umask 077
pytest_rc=0
timeout -k 10 1800 env -i PATH=/usr/local/bin:/usr/bin:/bin HOME=/root \
  PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 "$python" -I -B -m pytest \
  --noconftest -c /dev/null --rootdir=/tests --import-mode=importlib \
  -p no:cacheprovider -v -s --junitxml="$scratch/junit.xml" \
  /tests/test_checkpoint_rollback.py > "$scratch/pytest.log" 2>&1 || pytest_rc=$?
integrity_rc=0
"$python" -I -S /tests/check_junit.py "$scratch/junit.xml" \
  > "$scratch/integrity.log" 2>&1 || integrity_rc=$?
for file in junit.xml pytest.log integrity.log; do
  if [[ -f "$scratch/$file" ]]; then
    install -m 644 "$scratch/$file" "$logs/$file"
  fi
done
umask 022
reward=0
if [[ $pytest_rc == 0 && $integrity_rc == 0 ]]; then
  reward=1
fi
printf '{"reward":%s,"pytest_exit":%s,"integrity_exit":%s}\n' \
  "$reward" "$pytest_rc" "$integrity_rc" > "$logs/status.json"
"$python" -I -S /tests/reward_output.py publish "$reward"
printf 'reward=%s pytest_exit=%s integrity_exit=%s\n' "$reward" "$pytest_rc" "$integrity_rc"
