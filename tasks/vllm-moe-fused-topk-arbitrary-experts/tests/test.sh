#!/usr/bin/env bash
# Trusted root verifier entrypoint for vllm-moe-fused-topk-arbitrary-experts.
set -uo pipefail

# Convergently reap any leftover non-exempt agent processes before touching /tests (#134).
# Run strictly under `python3 -I -S /tests/trusted_python.py` so editable `.pth` hooks
# pointing at /workspace/vllm are never executed.
python3 -I -S /tests/trusted_python.py -c 'import pwd, sys; sys.path.insert(0, "/tests"); from verifier_lib import terminate_agent_processes; terminate_agent_processes(pwd.getpwnam("agent").pw_uid)' || true

chmod 700 /tests
chmod 600 /tests/*.py 2>/dev/null || true

exec python3 -I -S /tests/trusted_python.py /tests/verify_parent.py
