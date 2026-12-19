#!/usr/bin/env bash
set -euo pipefail

# Shared verification runs as root after the agent phase.
# Delegates process cleanup, safe no-follow candidate snapshotting, and fail-closed
# reward initialization to the task-local verl_verifier_lib.py helper.
/usr/local/bin/python3 -I -S - <<'STAGE'
import os
import pwd
import shutil
import stat
import sys
from pathlib import Path

# 1. Validate /tests contains only regular files and directories (no symlinks/hardlinks).
tests_dir = Path("/tests")
if not tests_dir.is_dir() or tests_dir.is_symlink():
    raise RuntimeError("missing or invalid /tests directory")
fd = os.open(tests_dir, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
try:
    os.fchown(fd, 0, 0)
    os.fchmod(fd, 0o755)
finally:
    os.close(fd)
for path in tests_dir.rglob("*"):
    st = path.lstat()
    if stat.S_ISLNK(st.st_mode):
        raise RuntimeError(f"symlink forbidden in /tests: {path}")
    if not (stat.S_ISDIR(st.st_mode) or stat.S_ISREG(st.st_mode)):
        raise RuntimeError(f"unsupported file type in /tests: {path}")
    if stat.S_ISREG(st.st_mode) and st.st_nlink != 1:
        raise RuntimeError(f"multiply-linked file forbidden in /tests: {path}")

# 2. Prepare root-owned /logs/verifier and fail-closed reward=0 atomically.
sys.path.insert(0, "/tests")
import verl_verifier_lib as verifier_lib

logs = Path("/logs")
logs.mkdir(exist_ok=True)
fd = os.open(logs, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
try:
    os.fchown(fd, 0, 0)
    os.fchmod(fd, 0o755)
finally:
    os.close(fd)
log_dir = logs / "verifier"
verifier_lib.sanitize_verifier_log_dir(
    log_dir, additional_names=("verifier-summary.json", "manifest.json")
)
verifier_lib.write_reward_atomic(log_dir / "reward.txt", 0)


# 3. Convergently terminate all non-exempt agent-uid processes (two consecutive clean scans;
#    exempts only PID 1 and startup-time-verified keepalive).
try:
    agent_uid = pwd.getpwnam("agent").pw_uid
except KeyError:
    agent_uid = None
if agent_uid is not None:
    cleanup_report = verifier_lib.terminate_agent_processes(agent_uid, max_rounds=10)
    print(f"cleanup: {cleanup_report}", flush=True)

# 4. Stage verifier scripts into root-owned /trusted/staging.
trusted_root = Path("/trusted")
if trusted_root.exists():
    if trusted_root.is_symlink():
        raise RuntimeError("/trusted must not be a symlink")
    if trusted_root.stat().st_uid != 0:
        raise RuntimeError("/trusted must be root-owned")
    shutil.rmtree(trusted_root)

staging = trusted_root / "staging"
staging.mkdir(parents=True, mode=0o755)
os.chown(trusted_root, 0, 0)
os.chmod(trusted_root, 0o755)
os.chown(staging, 0, 0)
os.chmod(staging, 0o755)

for name, mode in (
    ("verl_verifier_lib.py", 0o444),
    ("verify_runner.py", 0o600),
    ("behavioral_worker.py", 0o444),
):
    src = tests_dir / name
    dst = staging / name
    if not src.is_file():
        raise RuntimeError(f"missing staged verifier file: {src}")
    shutil.copyfile(src, dst)
    os.chown(dst, 0, 0)
    os.chmod(dst, mode)

# Lock down /tests so unprivileged workers cannot inspect it.
for path in [tests_dir, *tests_dir.rglob("*")]:
    os.chown(path, 0, 0, follow_symlinks=False)
    os.chmod(path, 0o700 if path.is_dir() else 0o600)

# 5. Snapshot candidate repository into root-owned read-only /trusted/candidate_snapshot
#    using O_NOFOLLOW + O_NONBLOCK + fstat (NEVER calls chmod on /workspace/verl).
snapshot_report = verifier_lib.copy_tree_nofollow(
    Path("/workspace/verl"),
    trusted_root / "candidate_snapshot",
)
print(
    f"snapshot: files={snapshot_report['files_copied']} "
    f"dirs={snapshot_report['dirs_created']} "
    f"rejected={len(snapshot_report['rejected_entries'])}",
    flush=True,
)
STAGE

umask 022
# 6. Execute trusted root parent orchestrator (never imports candidate code).
exec /usr/local/bin/python3 -I -S /trusted/staging/verify_runner.py
