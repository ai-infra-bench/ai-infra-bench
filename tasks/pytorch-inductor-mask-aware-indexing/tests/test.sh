#!/bin/bash
set -euo pipefail
cd /
chmod 700 /tests
if [[ -d /solution ]]; then chmod 700 /solution; fi
exec /usr/local/bin/python -I -B -c 'import sys; sys.path.insert(0,"/tests"); import grade; grade.main()'
