#!/bin/bash
set -euo pipefail
umask 022
mkdir -p /logs/verifier
chown root:root /logs/verifier /tests /tests/*.py
chmod 0755 /logs/verifier /tests
chmod 0400 /tests/check_forward.py
chmod 0444 /tests/worker.py /tests/inputs.py
rm -f /logs/verifier/reward.txt
echo 0 > /logs/verifier/reward.txt
scratch=$(mktemp -d /tmp/fa4-results.XXXXXXXX)
trap 'rm -rf -- "$scratch"' EXIT
chown agent:agent "$scratch"
cd /
env -u PYTHONPATH python -IB /tests/check_forward.py "$scratch" | tee /logs/verifier/checks.log
echo 1 > /logs/verifier/reward.txt
