#!/usr/bin/env bash
# Parent stays privileged and never imports submitted code. Workers cannot
# modify the trusted checks, baseline source, dependencies or reward files.
set -euo pipefail
[ "$(id -u)" -eq 0 ] || { echo 'verifier requires root setup' >&2; exit 1; }
cd /tmp
mkdir -p /logs/verifier
chown root:root /logs/verifier
chmod 755 /logs/verifier
rm -f /logs/verifier/reward.txt /logs/verifier/reward.json /logs/verifier/junit.xml
printf '0\n' > /logs/verifier/reward.txt
scratch=$(mktemp -d /tmp/sglang-verifier.XXXXXXXX)
trap 'rm -rf -- "$scratch"' EXIT
chmod 755 "$scratch"
mkdir "$scratch/tests" "$scratch/results" "$scratch/base"
for name in test_prefix_behavior.py test_allocator_lifecycle.py test_prefix_resources.py test_prefix_scaling.py check_junit.py benchmark_prefix.py check_performance.py; do
  install -o root -g root -m 644 "/tests/$name" "$scratch/tests/$name"
done
chmod 755 "$scratch/tests" "$scratch/base"
# Built from the frozen Base, never reconstructed from candidate-controlled Git.
tar -xf /opt/sglang-base.tar -C "$scratch/base"
chmod -R a+rX,go-w "$scratch/base"
chown nobody:nogroup "$scratch/results"
chmod 700 "$scratch/results"
python=/opt/venv/bin/python
worker() {
  local source=$1
  local worker_home
  shift
  worker_home=$(mktemp -d "$scratch/home.XXXXXXXX")
  chown nobody:nogroup "$worker_home"
  chmod 700 "$worker_home"
  timeout 900 runuser -u nobody -- env -i \
    PATH=/opt/venv/bin:/usr/local/bin:/usr/bin:/bin HOME="$worker_home" \
    PYTHONPATH="$source/python" PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 \
    PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 SGLANG_USE_CPU_ENGINE=0 \
    HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OMP_NUM_THREADS=1 \
    "$python" "$@"
}
# Measure immutable code before any submitted Python executes in this phase.
performance_rc=0
worker "$scratch/base" "$scratch/tests/benchmark_prefix.py" \
  --identity base --source-root "$scratch/base" \
  > /logs/verifier/baseline-performance.json 2> /logs/verifier/baseline-performance.log || performance_rc=$?
pytest_rc=0
worker /workspace/sglang -m pytest --noconftest -c /dev/null \
  --rootdir="$scratch/tests" -p no:cacheprovider -v -s \
  --junitxml="$scratch/results/junit.xml" \
  "$scratch/tests/test_prefix_behavior.py" "$scratch/tests/test_allocator_lifecycle.py" \
  "$scratch/tests/test_prefix_resources.py" "$scratch/tests/test_prefix_scaling.py::test_full_hit_fixed_depth_scaling" \
  > /logs/verifier/pytest.log 2>&1 || pytest_rc=$?
integrity_rc=0
if [ -f "$scratch/results/junit.xml" ] && [ ! -L "$scratch/results/junit.xml" ]; then
  install -o root -g root -m 644 "$scratch/results/junit.xml" /logs/verifier/junit.xml
fi
"$python" -I -S "$scratch/tests/check_junit.py" /logs/verifier/junit.xml \
  > /logs/verifier/integrity.log 2>&1 || integrity_rc=$?
# Separate processes keep baseline imports independent of candidate changes.
worker /workspace/sglang "$scratch/tests/benchmark_prefix.py" \
  --identity candidate --source-root /workspace/sglang \
  > /logs/verifier/candidate-performance.json 2> /logs/verifier/candidate-performance.log || performance_rc=$?
"$python" -I -S "$scratch/tests/check_performance.py" \
  --base /logs/verifier/baseline-performance.json \
  --candidate /logs/verifier/candidate-performance.json \
  --base-root "$scratch/base" --candidate-root /workspace/sglang \
  > /logs/verifier/performance.log 2>&1 || performance_rc=$?
reward=0
if [ "$pytest_rc" -eq 0 ] && [ "$integrity_rc" -eq 0 ] && [ "$performance_rc" -eq 0 ]; then
  reward=1
fi
printf '%s\n' "$reward" > /logs/verifier/reward.txt
printf '{"reward":%s,"pytest_exit":%s,"integrity_exit":%s,"performance_exit":%s}\n' \
  "$reward" "$pytest_rc" "$integrity_rc" "$performance_rc" > /logs/verifier/status.json
printf '{"reward":%s}\n' "$reward" > /logs/verifier/reward.json
printf 'reward=%s pytest_exit=%s integrity_exit=%s performance_exit=%s\n' \
  "$reward" "$pytest_rc" "$integrity_rc" "$performance_rc"
