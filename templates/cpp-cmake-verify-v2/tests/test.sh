#!/usr/bin/env bash
set -euo pipefail

chmod 700 /tests
umask 022

mkdir -p /logs/verifier

cgroup_cpus() {
  local raw period
  if [ -r /sys/fs/cgroup/cpu.max ]; then
    read -r raw period < /sys/fs/cgroup/cpu.max || true
    if [ "${raw:-max}" != "max" ] && [ "${period:-0}" -gt 0 ]; then
      echo $(( (raw + period - 1) / period ))
      return
    fi
  fi
  nproc
}

export VERIFY_BUILD_JOBS
VERIFY_BUILD_JOBS="$(cgroup_cpus)"

# Fail closed: on ANY non-zero exit, unconditionally overwrite reward.txt and
# reward.json with 0.0 and remove any stale rubric.json.
fail_closed() {
  local rc=$?
  if [ "$rc" -ne 0 ]; then
    python3 -I -B -c '
import os, tempfile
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

python3 -I -B /tests/grade.py
