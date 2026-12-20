#!/bin/bash
set -euo pipefail
cd /tests
chmod 700 /tests
if [[ -d /solution && ! -L /solution ]]; then chmod 700 /solution; fi
exec /usr/bin/python3 -I -c 'import sys; sys.path.insert(0,"/tests"); import grade; grade.main()'
