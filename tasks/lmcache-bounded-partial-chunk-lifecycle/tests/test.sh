#!/bin/bash
set -euo pipefail
chmod 700 /tests
cd /
exec /usr/bin/env -i PATH=/usr/local/bin:/usr/bin:/bin /usr/local/bin/python3 -I /tests/grade.py
