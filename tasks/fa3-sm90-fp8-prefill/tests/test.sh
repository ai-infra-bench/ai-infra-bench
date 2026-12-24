#!/bin/bash
set -euo pipefail
cd /
chmod 0755 /tests
chmod 0400 /tests/{grade,verifier_lib}.py
chmod 0444 /tests/worker.py
exec python -IBu /tests/grade.py
