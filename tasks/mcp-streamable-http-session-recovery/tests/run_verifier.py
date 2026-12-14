#!/usr/bin/env python3
"""Build with the protected Base toolchain, then run unprivileged candidates."""
import json
import os
import pathlib
import pwd
import shutil
import signal
import subprocess
import tempfile
import xml.etree.ElementTree as ET
from process_hygiene import stop_user_processes

LOG = pathlib.Path('/logs/verifier')
BASE = pathlib.Path('/opt/mcp-baseline')
WORK = pathlib.Path('/workspace/mcp')
TESTS = pathlib.Path('/tests')
NODE = '/usr/local/bin/node'
IDENTITY = pwd.getpwnam('node')


def publish(reward):
    with tempfile.NamedTemporaryFile(mode='w', dir=LOG, delete=False) as stream:
        stream.write(f'{reward}\n')
        temporary = pathlib.Path(stream.name)
    # NamedTemporaryFile defaults to 0600. Harbor reads this root-created file
    # as the unprivileged host runner on Linux; allow reads, never writes.
    temporary.chmod(0o644)
    temporary.replace(LOG / 'reward.txt')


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


def main():
    LOG.mkdir(parents=True, exist_ok=True)
    os.chown(LOG, 0, 0)
    LOG.chmod(0o755)
    # Publish before touching any candidate-created log path, even a directory.
    publish(0)
    stop_user_processes(IDENTITY.pw_uid)
    for name in ('build.log', 'upstream.log', 'upstream.xml', 'contract.log', 'contract.json', 'result.json'):
        path = LOG / name
        if path.is_dir() and not path.is_symlink():
            shutil.rmtree(path)
        else:
            path.unlink(missing_ok=True)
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
        source = WORK / 'src'
        if source.is_symlink() or any(p.is_symlink() for p in source.rglob('*')):
            raise ValueError('source symlinks are unsupported')
        shutil.copytree(source, scratch / 'src')
        for path in (scratch / 'src').rglob('*'):
            path.chmod(0o755 if path.is_dir() else 0o644)
        (scratch / 'node_modules').symlink_to('/opt/mcp-toolchain/node_modules')
        for folder in ('dist', 'reports'):
            path = scratch / folder
            path.mkdir()
            os.chown(path, IDENTITY.pw_uid, IDENTITY.pw_gid)
        rc = execute([NODE, '/opt/mcp-toolchain/node_modules/typescript/bin/tsc', '-p', 'tsconfig.prod.json'], scratch, 'build.log', 600, private)
        if rc:
            outcome['status'] = 'candidate_build_failed'
            return
        (scratch / 'dist/esm/package.json').write_text('{"type":"module"}\n')
        # Freeze compiled candidate output before executing any of it.
        for path in [scratch / 'dist', *(scratch / 'dist').rglob('*')]:
            os.chown(path, 0, 0)
            path.chmod(0o755 if path.is_dir() else 0o644)
        rc = execute([NODE, '/opt/mcp-toolchain/node_modules/vitest/vitest.mjs', 'run',
                      'test/client/streamableHttp.test.ts', 'test/client/index.test.ts', 'test/shared/protocol.test.ts',
                      '--reporter=junit', f'--outputFile={scratch}/reports/upstream.xml'], scratch, 'upstream.log', 300, private)
        report = scratch / 'reports/upstream.xml'
        if rc or report.is_symlink() or not report.is_file():
            outcome['status'] = 'upstream_incomplete'
            return
        shutil.copyfile(report, private / 'upstream.xml')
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
                destination = LOG / source.name
                if destination.is_dir() and not destination.is_symlink():
                    shutil.rmtree(destination)
                else:
                    destination.unlink(missing_ok=True)
                shutil.copyfile(source, destination)
            shutil.rmtree(scratch)
            shutil.rmtree(private)
        except Exception as error:
            outcome.update(reward=0, status='verification_error', error=str(error))
        result_path = LOG / 'result.json'
        if result_path.is_dir() and not result_path.is_symlink():
            shutil.rmtree(result_path)
        else:
            result_path.unlink(missing_ok=True)
        result_path.write_text(json.dumps(outcome, indent=2) + '\n')
        publish(outcome['reward'])
        print(json.dumps(outcome))


if __name__ == '__main__':
    main()
