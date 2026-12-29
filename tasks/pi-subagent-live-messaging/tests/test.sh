#!/bin/bash
set -euo pipefail
chmod 700 /tests
exec /usr/bin/python3 -I /tests/grade.py
