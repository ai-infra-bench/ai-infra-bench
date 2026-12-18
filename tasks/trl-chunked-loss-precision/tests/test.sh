#!/bin/bash
set -euo pipefail
# Shared verification follows the agent phase. Stop its remaining processes and
# protect the verifier files and output directory before running anything.
pkill -KILL -u agent || true
sleep 1
pkill -KILL -u agent || true
/usr/local/bin/python -I - <<'PROTECT'
import os
import shutil
import stat
from pathlib import Path

logs = Path('/logs/verifier')
for directory in (Path('/logs'), logs):
    directory.mkdir(exist_ok=True)
    if not stat.S_ISDIR(directory.lstat().st_mode):
        raise RuntimeError(f'unsupported output directory: {directory}')
    os.chown(directory, 0, 0)
    os.chmod(directory, 0o755)
os.umask(0o022)
# Settle the reward names before anything else can fail: a planted directory is
# moved aside in constant time, anything else is unlinked, and honest zeros are
# written, so a later failure still leaves reward 0 instead of a planted value.
flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW
for name, data in (('reward.json', b'{"reward":0}\n'), ('reward.txt', b'0\n')):
    entry = logs / name
    try:
        mode = entry.lstat().st_mode
    except FileNotFoundError:
        mode = None
    if mode is not None and stat.S_ISDIR(mode):
        os.rename(entry, logs / f'.planted-{os.urandom(8).hex()}')
    elif mode is not None:
        entry.unlink()
    fd = os.open(entry, flags, 0o644)
    with os.fdopen(fd, 'wb') as stream:
        stream.write(data)

root = Path('/tests')
paths = [root]
for parent, dirs, files in os.walk(root, followlinks=False):
    paths.extend(Path(parent) / name for name in dirs + files)
for path in paths:
    mode = path.lstat().st_mode
    if not (stat.S_ISDIR(mode) or stat.S_ISREG(mode)):
        raise RuntimeError(f'unsupported verifier upload entry: {path}')
    if stat.S_ISREG(mode) and path.stat().st_nlink != 1:
        raise RuntimeError(f'multiply-linked verifier upload: {path}')
for path in paths:
    os.chown(path, 0, 0, follow_symlinks=False)
    os.chmod(path, 0o700 if path.is_dir() else 0o600)
# Discard anything else the agent left in the output directory, except Harbor's
# live log of this script.
for path in logs.iterdir():
    if path.name in ('reward.json', 'reward.txt'):
        continue
    if path.name == 'test-stdout.txt' and stat.S_ISREG(path.lstat().st_mode):
        continue
    if path.is_symlink() or not path.is_dir():
        path.unlink()
    else:
        shutil.rmtree(path)
PROTECT
umask 022
# The harness runs as the agent user, so it gets its own readable copy; /tests stays root-only.
rm -rf /opt/trl-verifier
install -d -o root -g root -m 755 /opt/trl-verifier
install -o root -g root -m 644 /tests/trl_harness.py /opt/trl-verifier/

cd /
unset PYTHONPATH PYTEST_ADDOPTS
pytest_rc=0
integrity_rc=0
# Trusted Python runs isolated (-I) and never imports TRL: candidate code runs only in the harness, as agent.
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 timeout 6000 \
  /usr/local/bin/python -I -m pytest --noconftest -c /dev/null --rootdir=/tests \
    -p no:cacheprovider -v --junitxml=/logs/verifier/junit.xml \
    /tests/test_head_loss_precision.py || pytest_rc=$?
pkill -KILL -u agent || true
/usr/local/bin/python -I /tests/check_junit.py /logs/verifier/junit.xml 53 || integrity_rc=$?
if [ "$pytest_rc" -eq 0 ] && [ "$integrity_rc" -eq 0 ]; then reward=1; else reward=0; fi
# Final rewards: temp file plus atomic rename, never following a planted link.
env -i PATH=/usr/local/bin:/usr/bin:/bin \
  /usr/local/bin/python -I - "$reward" "$pytest_rc" "$integrity_rc" <<'FINAL'
import os
import sys

reward, pytest_rc, integrity = sys.argv[1:4]
final = {
    'reward.json': '{"reward":%s,"pytest_exit_code":%s,"integrity_exit_code":%s}\n'
    % (reward, pytest_rc, integrity),
    'reward.txt': reward + '\n',
}
flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW
for name, text in final.items():
    tmp = f'/logs/verifier/.{name}.tmp'
    try:
        os.unlink(tmp)
    except FileNotFoundError:
        pass
    fd = os.open(tmp, flags, 0o644)
    with os.fdopen(fd, 'w') as stream:
        stream.write(text)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(tmp, f'/logs/verifier/{name}')
FINAL
chmod -R a+rX /logs/verifier
exit 0
