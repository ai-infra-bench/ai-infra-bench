#!/bin/bash
set -euo pipefail
cd /
/usr/local/bin/python -I -B -c 'import pwd, sys; sys.path.insert(0, "/tests"); from verifier_lib import terminate_agent_processes; terminate_agent_processes(pwd.getpwnam("agent").pw_uid)'
chmod 700 /tests
if [[ -d /solution ]]; then chmod 700 /solution; fi
exec /usr/local/bin/python -I -B -c 'import sys; sys.path.insert(0,"/tests"); import grade; grade.main()'
