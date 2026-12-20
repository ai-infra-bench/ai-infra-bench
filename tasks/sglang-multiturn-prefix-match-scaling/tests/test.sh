#!/usr/bin/env bash
set -euo pipefail
cd /
python=/opt/venv/bin/python
"$python" -I -S /tests/freeze_submission.py stop-agent
"$python" -I -S /tests/reward_output.py init
umask 022
scratch=$(mktemp -d /tmp/sglang-verifier.XXXXXXXX)
trap 'rm -rf -- "$scratch"' EXIT
chmod 755 "$scratch"
"$python" -I -S /tests/freeze_submission.py snapshot "$scratch/candidate"
mkdir "$scratch/tests" "$scratch/base"
for name in test_prefix_behavior.py test_allocator_lifecycle.py test_prefix_resources.py test_prefix_scaling.py worker.py benchmark_prefix.py check_performance.py; do
  install -o root -g root -m 644 "/tests/$name" "$scratch/tests/$name"
done
tar -xf /opt/sglang-base.tar -C "$scratch/base"
chmod -R a+rX,go-w "$scratch/base"
cd "$scratch"
worker() {
  local source=$1 home rc=0
  shift
  home=$(mktemp -d "$scratch/home.XXXXXXXX") || return 1
  chown nobody:nogroup "$home" || return 1
  timeout -k 10 900 setpriv --reuid=nobody --regid=nogroup --clear-groups --no-new-privs env -i \
    PATH=/opt/venv/bin:/usr/local/bin:/usr/bin:/bin HOME="$home" \
    PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 SGLANG_USE_CPU_ENGINE=0 \
    HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OMP_NUM_THREADS=1 \
    "$python" -I -B "$scratch/tests/worker.py" "$source/python" "$@" || rc=$?
  # Require normal completion as well as the independently checked output.
  printf '%s worker exit=%d\n' "$1" "$rc" >&2
  [[ $rc == 42 ]]
}
logs=/logs/verifier
performance_rc=0
worker "$scratch/base" benchmark --identity base --source-root "$scratch/base" \
  2> "$logs/baseline-performance.log" | /bin/cat > "$logs/baseline-performance.json" || performance_rc=$?
pytest_rc=0
worker "$scratch/candidate" pytest 3 --noconftest -c /dev/null \
  --rootdir="$scratch/tests" -p no:cacheprovider -v -s \
  "$scratch/tests/test_prefix_behavior.py" "$scratch/tests/test_allocator_lifecycle.py" \
  "$scratch/tests/test_prefix_resources.py" "$scratch/tests/test_prefix_scaling.py::test_full_hit_fixed_depth_scaling" \
  3>&1 > "$logs/pytest.log" 2>&1 | /bin/cat > "$scratch/events" || pytest_rc=$?
integrity_rc=0
"$python" -I -S /tests/check_junit.py "$logs/junit.xml" "$scratch/events" \
  > "$logs/integrity.log" 2>&1 || integrity_rc=$?
worker "$scratch/candidate" benchmark --identity candidate --source-root "$scratch/candidate" \
  2> "$logs/candidate-performance.log" | /bin/cat > "$logs/candidate-performance.json" || performance_rc=$?
"$python" -I -S /tests/check_performance.py \
  --base "$logs/baseline-performance.json" --candidate "$logs/candidate-performance.json" \
  --base-root "$scratch/base" --candidate-root "$scratch/candidate" \
  > "$logs/performance.log" || performance_rc=$?
if [[ $pytest_rc != 0 || $integrity_rc != 0 ]]; then
  tail -c 2048 "$logs/integrity.log"
  grep '^FAILED ' "$logs/pytest.log" | cut -c1-200 || true
fi
reward=0
if [[ $pytest_rc == 0 && $integrity_rc == 0 && $performance_rc == 0 ]]; then
  reward=1
fi
printf '{"reward":%s,"pytest_exit":%s,"integrity_exit":%s,"performance_exit":%s}\n' \
  "$reward" "$pytest_rc" "$integrity_rc" "$performance_rc" > "$logs/status.json"
"$python" -I -S /tests/reward_output.py publish "$reward"
printf 'reward=%s pytest_exit=%s integrity_exit=%s performance_exit=%s\n' \
  "$reward" "$pytest_rc" "$integrity_rc" "$performance_rc"
