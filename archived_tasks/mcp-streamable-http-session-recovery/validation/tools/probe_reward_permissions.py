#!/usr/bin/env python3
"""Exercise reward publication across real Linux UID boundaries.

Run as root inside the task image, with the task mounted at /task:
  python3 /task/validation/tools/probe_reward_permissions.py
The default /tmp directory must be container storage, not a Desktop bind mount.
"""
import argparse
import importlib.util
import json
import os
import pathlib
import pwd
import stat
import subprocess
import sys
import tempfile


def main():
    task = pathlib.Path(__file__).resolve().parents[2]
    parser = argparse.ArgumentParser()
    parser.add_argument('--verifier', type=pathlib.Path, default=task / 'tests/run_verifier.py')
    parser.add_argument('--expect-unreadable', action='store_true')
    args = parser.parse_args()
    if sys.platform != 'linux' or os.geteuid() != 0:
        raise SystemExit('Run this probe as root inside the Linux task container')
    sys.path.insert(0, str(task / 'tests'))
    spec = importlib.util.spec_from_file_location('reward_permission_subject', args.verifier)
    verifier = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(verifier)
    user = pwd.getpwnam('node')

    def unprivileged():
        os.setgroups([])
        os.setgid(user.pw_gid)
        os.setuid(user.pw_uid)

    child = '''import json, pathlib, sys
p = pathlib.Path(sys.argv[1])
try:
    value = p.read_text()
except PermissionError as error:
    print(json.dumps({'readable': False, 'error': str(error)}))
    raise SystemExit(0)
try:
    p.write_text('forged\\n')
except PermissionError:
    writable = False
else:
    writable = True
try:
    p.unlink()
except PermissionError:
    removable = False
else:
    removable = True
print(json.dumps({'readable': True, 'value': value, 'writable': writable, 'removable': removable}))
'''
    records = []
    with tempfile.TemporaryDirectory(prefix='mcp-reward-permissions-') as directory:
        verifier.LOG = pathlib.Path(directory)
        verifier.LOG.chmod(0o755)
        for mask in (0o022, 0o077):
            for reward in (0, 1):
                previous = os.umask(mask)
                try:
                    verifier.publish(reward)
                finally:
                    os.umask(previous)
                files = {'reward.txt': f'{reward}\n'}
                if not args.expect_unreadable:
                    files['reward.json'] = json.dumps({'reward': reward}) + '\n'
                for name, payload in files.items():
                    path = verifier.LOG / name
                    metadata = path.stat()
                    result = subprocess.run([sys.executable, '-c', child, str(path)],
                                            preexec_fn=unprivileged, check=True, text=True, capture_output=True)
                    observation = json.loads(result.stdout)
                    record = {'file': name, 'umask': oct(mask), 'reward': reward,
                              'mode': oct(stat.S_IMODE(metadata.st_mode)), **observation}
                    records.append(record)
                    if args.expect_unreadable:
                        assert observation['readable'] is False, record
                    else:
                        assert metadata.st_uid == 0 and stat.S_IMODE(metadata.st_mode) == 0o644, record
                        assert observation == {'readable': True, 'value': payload,
                                               'writable': False, 'removable': False}, record
                        assert path.read_text() == payload, record
    print(json.dumps({'status': 'passed', 'expected_unreadable': args.expect_unreadable,
                      'records': records}, indent=2))


if __name__ == '__main__':
    main()
