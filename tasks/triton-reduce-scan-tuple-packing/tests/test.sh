#!/usr/bin/env bash
set -uo pipefail

chmod 700 /tests
exec /usr/bin/python3.12 -I -B -S /tests/judge.py
