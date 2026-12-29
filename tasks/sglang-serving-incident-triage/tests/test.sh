#!/usr/bin/env bash
set -euo pipefail

export PATH="/opt/conda/bin:/usr/local/bin:/usr/bin:/bin"
PYTHON_BIN="/opt/conda/bin/python3"

# 1. Reap any leftover or timed-out non-exempt agent processes before touching /tests or /logs/verifier (#134, TM-2).
"${PYTHON_BIN}" -I -c '
import pwd, sys
sys.path.insert(0, "/tests")
import verifier_lib
try:
    agent_uid = pwd.getpwnam("agent").pw_uid
except KeyError:
    agent_uid = None
if agent_uid is not None:
    res = verifier_lib.terminate_agent_processes(agent_uid)
    print(f"[verifier] reaped agent processes: {res}", flush=True)
'

# 2. Restrict /tests to root-only access before grading.
chown -R root:root /tests
chmod 700 /tests
chmod 600 /tests/*.py

# 3. Sanitize /logs/verifier and initialize fail-closed 0.0 dual rewards at mode 0644 (TM-8, TM-9, #128).
"${PYTHON_BIN}" -I -c '
from pathlib import Path
import sys
sys.path.insert(0, "/tests")
import verifier_lib
import float_reward

log_dir = Path("/logs/verifier")
verifier_lib.sanitize_verifier_log_dir(log_dir)
float_reward.write_float_reward_atomic(log_dir / "reward.txt", 0.0, rubric=None)
'

# 4. Run the trusted root behavioral and continuous roofline verifier in isolated mode (-I).
exec "${PYTHON_BIN}" -I /tests/verify_serving.py
