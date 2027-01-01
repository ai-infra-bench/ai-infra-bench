#!/usr/bin/env bash
export PATH=/usr/sbin:/usr/bin:/sbin:/bin
set -euo pipefail
exec 2>&1

# 1. Harden /logs/verifier (fail-closed reward=0.0, unlink stale rubric.json) and /tests (root-only).
/usr/bin/python3 -I -B - <<'PROTECT'
import os
import shutil
import stat
from pathlib import Path

logs = Path("/logs/verifier")
for directory in (Path("/logs"), logs):
    directory.mkdir(exist_ok=True)
    if not stat.S_ISDIR(directory.lstat().st_mode):
        raise RuntimeError(f"unsupported output directory: {directory}")
    os.chown(directory, 0, 0)
    os.chmod(directory, 0o755)
os.umask(0o022)

rubric_entry = logs / "rubric.json"
if rubric_entry.exists() or rubric_entry.is_symlink():
    if stat.S_ISDIR(rubric_entry.lstat().st_mode):
        shutil.rmtree(rubric_entry)
    else:
        rubric_entry.unlink()

flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW
for name, data in (("reward.json", b'{"reward": 0.0}\n'), ("reward.txt", b"0.0\n")):
    entry = logs / name
    try:
        mode = entry.lstat().st_mode
    except FileNotFoundError:
        mode = None
    if mode is not None and stat.S_ISDIR(mode):
        os.rename(entry, logs / f".planted-{os.urandom(8).hex()}")
    elif mode is not None:
        entry.unlink()
    fd = os.open(entry, flags, 0o644)
    with os.fdopen(fd, "wb") as stream:
        stream.write(data)

root = Path("/tests")
paths = [root]
for parent, dirs, files in os.walk(root, followlinks=False):
    paths.extend(Path(parent) / name for name in dirs + files)
for path in paths:
    mode = path.lstat().st_mode
    if not (stat.S_ISDIR(mode) or stat.S_ISREG(mode)):
        raise RuntimeError(f"unsupported verifier upload entry: {path}")
    if stat.S_ISREG(mode) and path.stat().st_nlink != 1:
        raise RuntimeError(f"multiply-linked verifier upload: {path}")
for path in paths:
    os.chown(path, 0, 0, follow_symlinks=False)
    os.chmod(path, 0o700 if path.is_dir() else 0o600)

for path in logs.iterdir():
    if path.name in ("reward.json", "reward.txt"):
        continue
    if path.name == "test-stdout.txt" and stat.S_ISREG(path.lstat().st_mode):
        continue
    if path.is_symlink() or not path.is_dir():
        path.unlink()
    else:
        shutil.rmtree(path)
PROTECT

/bin/chmod 700 /tests
umask 022

cd /
unset PYTHONPATH PYTEST_ADDOPTS

cgroup_cpus() {
  local raw period
  if [ -r /sys/fs/cgroup/cpu.max ]; then
    read -r raw period < /sys/fs/cgroup/cpu.max || true
    if [ "${raw:-max}" != "max" ] && [ "${period:-0}" -gt 0 ]; then
      echo $(( (raw + period - 1) / period ))
      return
    fi
  fi
  /usr/bin/nproc
}

export VERIFY_BUILD_JOBS
VERIFY_BUILD_JOBS="$(cgroup_cpus)"

stop_workers() {
  /usr/bin/python3 -I -B -c '
import sys
sys.path.insert(0, "/tests")
import phase_isolator
import verifier_lib
agent_uid = phase_isolator.resolve_agent_uid("agent")
verifier_lib.terminate_agent_processes(agent_uid, max_rounds=100)
phase_isolator.isolate_phase(65534, check_gpu=False)
phase_isolator.isolate_phase(65533, check_gpu=False)
'
}

grade_rc=0
cleanup_rc=0
stop_workers || cleanup_rc=$?
if [ "$cleanup_rc" -eq 0 ]; then
  /usr/bin/timeout 1800 /usr/bin/python3 -I -B /tests/grade.py \
    --workspace-root /workspace/vllm \
    --workspace-rust /workspace/vllm/rust \
    --baseline-rust /opt/vllm-baseline/rust \
    --manifest-sha /opt/vllm-baseline/manifests.sha256 \
    --toolchain-manifest /opt/vllm-rust-toolchain-manifest.json \
    --prewarmed-target /opt/vllm-tokenizer-target \
    --cargo-vendor-cfg /opt/cargo-vendor.config.toml \
    --reward-txt /logs/verifier/reward.txt \
    --metrics-json /logs/verifier/metrics.json || grade_rc=$?
  stop_workers || cleanup_rc=$?
else
  echo "agent processes are still running; not grading"
fi

if [ "$cleanup_rc" -ne 0 ] || [ "$grade_rc" -ne 0 ]; then
  /usr/bin/env -i PATH=/usr/sbin:/usr/bin:/sbin:/bin \
    /usr/bin/python3 -I -B - <<'FAILCLOSE'
import sys
from pathlib import Path

sys.path.insert(0, "/tests")
import float_reward

float_reward.write_float_reward_atomic(Path("/logs/verifier/reward.txt"), 0.0, rubric=None)
FAILCLOSE
fi

/bin/chmod -R a+rX /logs/verifier
exit 0
