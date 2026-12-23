#!/usr/bin/env bash
set -euo pipefail
chmod 700 /tests
exec /usr/bin/python3 /tests/run_verifier.py
