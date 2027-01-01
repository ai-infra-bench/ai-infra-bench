#!/usr/bin/env python3
"""Build with the protected Base toolchain, then run unprivileged candidates."""
import json
import os
import pathlib
import pwd
import shutil
import signal
import stat
import subprocess
import tempfile
import xml.etree.ElementTree as ET
from process_hygiene import stop_user_processes
from verifier_lib import copy_tree_nofollow, sanitize_verifier_log_dir, write_reward_atomic

LOG = pathlib.Path('/logs/verifier')
BASE = pathlib.Path('/opt/mcp-baseline')
WORK = pathlib.Path('/workspace/mcp')
TESTS = pathlib.Path('/tests')
NODE = '/usr/local/bin/node'
IDENTITY = pwd.getpwnam('node')


def publish(reward):
    write_reward_atomic(LOG / 'reward.txt', reward)


def initialize_logs():
    LOG.mkdir(parents=True, exist_ok=True)
    # Move planted directories aside without descending into them before
    # both reward names have been reset. Preserve Harbor's live stdout.
    fd = os.open(LOG, os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        for name in ('reward.json', 'reward.txt'):
            try:
                mode = os.stat(name, dir_fd=fd, follow_symlinks=False).st_mode
            except FileNotFoundError:
                continue
            if stat.S_ISDIR(mode):
                os.rename(name, '.old-' + os.urandom(16).hex(), src_dir_fd=fd, dst_dir_fd=fd)
    finally:
        os.close(fd)
    sanitize_verifier_log_dir(LOG)
    publish(0)
    stop_user_processes(IDENTITY.pw_uid)
    for path in LOG.iterdir():
        if path.name in ('reward.txt', 'reward.json', 'test-stdout.txt'):
            continue
        if stat.S_ISDIR(path.lstat().st_mode):
            shutil.rmtree(path)
        else:
            path.unlink()


def snapshot(source, destination):
    copy_tree_nofollow(source, destination, ignore_names=(), strict=True)


def identity():
    os.setgroups([])
    os.setgid(IDENTITY.pw_gid)
    os.setuid(IDENTITY.pw_uid)


def execute(command, cwd, log, timeout, private):
    with (private / log).open('w') as stream:
        child = subprocess.Popen(command, cwd=cwd, stdout=stream, stderr=subprocess.STDOUT,
                                 env={'PATH': '/usr/local/bin:/usr/bin:/bin', 'HOME': '/tmp', 'CI': '1'},
                                 preexec_fn=identity, start_new_session=True)
        try:
            return child.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            os.killpg(child.pid, signal.SIGKILL)
            child.wait()
            return 124
        finally:
            stop_user_processes(IDENTITY.pw_uid)


def cases(path):
    entries = ET.parse(path).getroot().findall('.//testcase')
    names = [(c.get('classname'), c.get('name')) for c in entries]
    if not entries or len(names) != len(set(names)):
        raise ValueError('missing or duplicate upstream test inventory')
    if any(c.find(tag) is not None for c in entries for tag in ('failure', 'error', 'skipped')):
        raise ValueError('upstream test failed or was skipped')
    return sorted(names)


def publish_log(name, content):
    with tempfile.NamedTemporaryFile(dir=LOG, delete=False) as stream:
        stream.write(content)
        os.fchmod(stream.fileno(), 0o644)
    os.replace(stream.name, LOG / name)


def main():
    initialize_logs()
    outcome = {'reward': 0, 'status': 'incomplete'}
    scratch = pathlib.Path(tempfile.mkdtemp(prefix='mcp-verifier-', dir='/tmp'))
    private = pathlib.Path(tempfile.mkdtemp(prefix='mcp-private-score-', dir='/tmp'))
    scratch.chmod(0o755)
    try:
        # Only source files are candidate input. Build configs, dependencies and
        # upstream tests always come from the protected image, not candidate Git.
        for item in BASE.iterdir():
            if item.name in ('src', 'node_modules', 'upstream.xml', 'upstream.log'):
                continue
            target = scratch / item.name
            if item.is_dir():
                shutil.copytree(item, target)
            else:
                shutil.copyfile(item, target)
        snapshot(WORK / 'src', scratch / 'src')
        (scratch / 'node_modules').symlink_to('/opt/mcp-toolchain/node_modules')
        for folder in ('dist', 'reports'):
            path = scratch / folder
            path.mkdir()
            os.chown(path, IDENTITY.pw_uid, IDENTITY.pw_gid)
        rc = execute([NODE, '/opt/mcp-toolchain/node_modules/typescript/bin/tsc', '-p', 'tsconfig.prod.json'], scratch, 'build.log', 600, private)
        if rc:
            outcome['status'] = 'candidate_build_failed'
            return
        # Never repair permissions or write through the compiler's output.
        # Rename the untrusted directory, then freeze a separate safe copy.
        compiled = scratch / 'compiled'
        (scratch / 'dist').rename(compiled)
        snapshot(compiled, scratch / 'dist')
        shutil.rmtree(compiled)
        (scratch / 'dist/esm/package.json').write_text('{"type":"module"}\n')
        rc = execute([NODE, '/opt/mcp-toolchain/node_modules/vitest/vitest.mjs', 'run',
                      'test/client/streamableHttp.test.ts', 'test/client/index.test.ts', 'test/shared/protocol.test.ts',
                      '--reporter=junit', f'--outputFile={scratch}/reports/upstream.xml'], scratch, 'upstream.log', 300, private)
        if rc:
            outcome['status'] = 'upstream_incomplete'
            return
        report = private / 'upstream.xml'
        try:
            snapshot(scratch / 'reports', scratch / 'trusted-reports')
            shutil.copyfile(scratch / 'trusted-reports/upstream.xml', report)
        except (OSError, ValueError):
            outcome['status'] = 'upstream_incomplete'
            return
        try:
            same_inventory = cases(report) == cases(BASE / 'upstream.xml')
        except (ValueError, ET.ParseError):
            same_inventory = False
        if not same_inventory:
            outcome['status'] = 'upstream_regression'
            return
        # The scoring process owns all HTTP state and assertions. Its child SDK
        # process runs as node and cannot modify reports or reward files.
        with (private / 'contract.log').open('w') as stream:
            rc = subprocess.run(['/usr/bin/python3', str(TESTS / 'verify_recovery.py'),
                                 '--sdk', str(scratch), '--node', NODE, '--user', 'node',
                                 '--fail-fast',
                                 '--output', str(private / 'contract.json')],
                                cwd=TESTS, stdout=stream, stderr=subprocess.STDOUT,
                                env={'PATH': '/usr/local/bin:/usr/bin:/bin'}, timeout=600).returncode
        result = json.loads((private / 'contract.json').read_text())['results']
        # Load only the trusted supervisor's case inventory.
        import sys
        sys.path.insert(0, str(TESTS))
        from verify_recovery import CASES
        outcome.update(passed=sum(r['passed'] is True for r in result), executed=len(result), total=len(CASES))
        if rc or [r['name'] for r in result] != list(CASES) or not all(r['passed'] is True for r in result):
            outcome['status'] = 'behavior_failed'
            return
        outcome.update(reward=1, status='passed')
    except Exception as error:
        outcome.update(status='verification_error', error=str(error))
    finally:
        # Docker Desktop bind mounts can present host-owned files as owned by
        # each container user. Never rely on chown of a bind-mounted reward.
        # Keep authoritative results in root-only overlay storage, drain every
        # candidate process (including detached descendants), then publish LAST.
        try:
            stop_user_processes(IDENTITY.pw_uid)
            for source in private.iterdir():
                publish_log(source.name, source.read_bytes())
            shutil.rmtree(scratch)
            shutil.rmtree(private)
        except Exception as error:
            outcome.update(reward=0, status='verification_error', error=str(error))
        publish_log('result.json', (json.dumps(outcome, indent=2) + '\n').encode())
        publish(outcome['reward'])
        print(json.dumps(outcome))


if __name__ == '__main__':
    main()
