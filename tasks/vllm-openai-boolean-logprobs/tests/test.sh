#!/usr/bin/env bash
set -uo pipefail
mkdir -p /logs/verifier
printf '0\n' > /logs/verifier/reward.txt
cd /workspace/vllm
export PYTEST_DISABLE_PLUGIN_AUTOLOAD=1
test_rc=0
timeout 300 python -m pytest --noconftest -c /dev/null --rootdir=/workspace/vllm -p no:cacheprovider -q --junitxml=/logs/verifier/junit.xml /tests/test_logprob_inputs.py || test_rc=$?
if [ "$test_rc" -eq 0 ] && python /tests/check_junit.py /logs/verifier/junit.xml; then
  printf '1\n' > /logs/verifier/reward.txt
fi
exit 0
