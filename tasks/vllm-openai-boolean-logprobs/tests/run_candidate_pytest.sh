#!/usr/bin/env bash
set -eu

# This worker is always launched as the unprivileged agent user. It owns only
# the temporary report directory; the root verifier validates and publishes
# the report and reward files afterward.
: "${1:?report directory}"
report_dir=$1
test "$(id -un)" = agent
test -d "$report_dir" && test -w "$report_dir"
cd /workspace/vllm
env -u PYTEST_ADDOPTS -u PYTEST_PLUGINS \
  PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 PYTHONDONTWRITEBYTECODE=1 \
  timeout 300 python -I -m pytest --noconftest -c /dev/null \
    --rootdir=/workspace/vllm -p no:cacheprovider -p pytest_asyncio.plugin -q \
    --junitxml="$report_dir/junit.xml" \
    /tests/test_logprob_inputs.py /tests/test_streamed_echo_logprobs.py
