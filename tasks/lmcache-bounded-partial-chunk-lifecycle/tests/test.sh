#!/bin/bash
set -euo pipefail
chmod 700 /tests
chmod 600 /tests/*.py
chmod 700 /tests/test.sh
cd /
grade_rc=0
/usr/bin/env -i PATH=/usr/local/bin:/usr/bin:/bin /usr/local/bin/python3 -I /tests/grade.py || grade_rc=$?
if [ "$grade_rc" -ne 0 ]; then
  /usr/bin/env -i PATH=/usr/local/bin:/usr/bin:/bin /usr/local/bin/python3 -I - <<'FAILCLOSED'
import sys
from pathlib import Path

sys.path.insert(0, "/tests")
import float_reward

float_reward.write_float_reward_atomic(
    Path("/logs/verifier/reward.txt"), 0.0, also_write_json=True, rubric=None
)
FAILCLOSED
fi
chmod -R a+rX /logs/verifier
exit 0
