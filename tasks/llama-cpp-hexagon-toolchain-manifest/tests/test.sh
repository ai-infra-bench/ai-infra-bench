#!/bin/sh
set -u
mkdir -p /logs/verifier
rm -f /logs/verifier/reward.txt /logs/verifier/reward.json
printf '0\n' > /logs/verifier/reward.txt

# The Base case is expected to fail the feature checks and must score zero cleanly.
if [ ! -f /workspace/llama.cpp/ggml/src/ggml-hexagon/toolchain.py ]; then
  printf '{"reward":0,"case":"base"}\n' > /logs/verifier/reward.json
  exit 0
fi

if python3 /tests/test_verify.py > /logs/verifier/test.log 2>&1; then
  printf '1\n' > /logs/verifier/reward.txt
  printf '{"reward":1,"case":"patched"}\n' > /logs/verifier/reward.json
else
  printf '{"reward":0,"case":"patched"}\n' > /logs/verifier/reward.json
fi
cat /logs/verifier/test.log 2>/dev/null || true
exit 0
