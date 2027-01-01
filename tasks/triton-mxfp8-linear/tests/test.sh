#!/bin/bash
set -euo pipefail
cd /
python3 -IB - <<'PYTHON'
import pwd
import sys
sys.path.insert(0, "/tests")
from verifier_lib import terminate_agent_processes
terminate_agent_processes(pwd.getpwnam("agent").pw_uid, max_rounds=200)
PYTHON
chmod 700 /tests
chmod 0400 /tests/{grade,device_memory,verifier_lib,float_reward}.py
chmod 0400 /tests/worker.py
exec python -IBu /tests/grade.py
