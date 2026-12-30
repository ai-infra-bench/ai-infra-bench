#!/usr/bin/env bash
set -euo pipefail

# Restrict /tests immediately and ensure host-readable mode 0644 on reward files.
chmod 700 /tests
umask 022

mkdir -p /logs/verifier

# Fail closed to atomic 0.0 reward if the grader exits unexpectedly.
fail_closed() {
  local rc=$?
  if [ "$rc" -ne 0 ] && [ ! -s /logs/verifier/reward.json ]; then
    python3 -I -c '
import json, os, tempfile
from pathlib import Path
out = Path("/logs/verifier")
out.mkdir(parents=True, exist_ok=True)
(out / "rubric.json").unlink(missing_ok=True)
for name, body in (("reward.txt", "0.0\n"), ("reward.json", "{\"reward\": 0.0}\n")):
    fd, tmp = tempfile.mkstemp(prefix=".reward.", dir=out)
    with os.fdopen(fd, "w", encoding="utf-8") as fh:
        fh.write(body)
        fh.flush()
        os.fchmod(fh.fileno(), 0o644)
        os.fsync(fh.fileno())
    os.replace(tmp, out / name)
' || true
  fi
  exit "$rc"
}
trap fail_closed EXIT

python3 -I /tests/grade.py
