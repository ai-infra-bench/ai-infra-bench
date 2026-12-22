#!/usr/bin/env bash
set -euo pipefail

# #134: Terminate any lingering agent-user processes before grading.
pkill -KILL -u agent || true
sleep 1
pkill -KILL -u agent || true

# Lock down /tests against non-root access before running the root verifier.
if [ -d /tests ]; then
  chmod 700 /tests
fi

exec /usr/bin/python3 /tests/run_verifier.py
