#!/bin/sh
set -u
mkdir -p /logs/verifier
rm -f /logs/verifier/reward.txt /logs/verifier/reward.json
printf '0\n' > /logs/verifier/reward.txt

if python3 /tests/test_verify.py > /logs/verifier/test.log 2>&1; then
  printf '1\n' > /logs/verifier/reward.txt
fi
cat /logs/verifier/test.log 2>/dev/null || true
exit 0
