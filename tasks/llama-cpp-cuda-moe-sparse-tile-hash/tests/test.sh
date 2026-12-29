#!/usr/bin/env bash
# Trusted root verifier entrypoint for llama-cpp-cuda-moe-sparse-tile-hash.
set -uo pipefail

# Convergently reap any leftover non-exempt agent processes before touching /tests (#134).
python3 -I -S /tests/trusted_python.py -c 'import pwd, sys; sys.path.insert(0, "/tests"); from verifier_lib import terminate_agent_processes; terminate_agent_processes(pwd.getpwnam("agent").pw_uid)' || true

chmod 700 /tests
chmod 600 /tests/*.py /tests/*.cu 2>/dev/null || true

exec python3 -I -S /tests/trusted_python.py /tests/verify_parent.py
