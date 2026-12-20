#!/usr/bin/env bash
# Parent stays privileged and never imports submitted code. Workers cannot
# modify the trusted checks, reward files, or the verifier log directory.
set -euo pipefail
[ "$(id -u)" -eq 0 ] || { echo 'verifier requires root setup' >&2; exit 1; }
cd /tmp
mkdir -p /logs/verifier
chown root:root /logs/verifier
chmod 755 /logs/verifier
publish_reward() {
  local tmp
  tmp=$(mktemp -d /logs/verifier/.reward.XXXXXXXX)
  printf '%s\n' "$1" > "$tmp/reward.txt"
  printf '{"reward":%s}\n' "$1" > "$tmp/reward.json"
  chmod 0644 "$tmp"/reward.{txt,json}
  mv -fT "$tmp/reward.json" /logs/verifier/reward.json
  mv -fT "$tmp/reward.txt" /logs/verifier/reward.txt
  rmdir "$tmp"
}
publish_reward 0
rm -f /logs/verifier/junit.xml /logs/verifier/status.json \
  /logs/verifier/pytest.log /logs/verifier/integrity.log
scratch=$(mktemp -d /tmp/torchtitan-verifier.XXXXXXXX)
trap 'rm -rf -- "$scratch"' EXIT
chmod 755 "$scratch"
mkdir -p "$scratch/tests" "$scratch/results" "$scratch/home"
for name in test_checkpoint_rollback.py check_junit.py; do
  install -o root -g root -m 644 "/tests/$name" "$scratch/tests/$name"
done
chmod 755 "$scratch/tests"
chown nobody:nogroup "$scratch/results" "$scratch/home"
chmod 700 "$scratch/results" "$scratch/home"
python=/usr/local/bin/python
pytest_rc=0
timeout 1800 runuser -u nobody -- env -i \
  PATH=/usr/local/bin:/usr/local/sbin:/usr/sbin:/usr/bin:/sbin:/bin \
  HOME="$scratch/home" \
  PYTHONPATH=/workspace/torchtitan \
  PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 \
  PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 \
  OMP_NUM_THREADS=1 TMPDIR="$scratch/results" \
  "$python" -m pytest --noconftest -c /dev/null \
    --rootdir="$scratch/tests" -p no:cacheprovider -v \
    --junitxml="$scratch/results/junit.xml" \
    "$scratch/tests/test_checkpoint_rollback.py" \
    > /logs/verifier/pytest.log 2>&1 || pytest_rc=$?
integrity_rc=0
if [ -f "$scratch/results/junit.xml" ] && [ ! -L "$scratch/results/junit.xml" ]; then
  install -o root -g root -m 644 "$scratch/results/junit.xml" /logs/verifier/junit.xml
  "$python" -I -S "$scratch/tests/check_junit.py" /logs/verifier/junit.xml \
    > /logs/verifier/integrity.log 2>&1 || integrity_rc=$?
else
  printf 'missing junit report\n' > /logs/verifier/integrity.log
  integrity_rc=1
fi
reward=0
if [ "$pytest_rc" -eq 0 ] && [ "$integrity_rc" -eq 0 ]; then
  reward=1
fi
printf '{"reward":%s,"pytest_exit":%s,"integrity_exit":%s}\n' \
  "$reward" "$pytest_rc" "$integrity_rc" > /logs/verifier/status.json
publish_reward "$reward"
printf 'reward=%s pytest_exit=%s integrity_exit=%s\n' \
  "$reward" "$pytest_rc" "$integrity_rc"
