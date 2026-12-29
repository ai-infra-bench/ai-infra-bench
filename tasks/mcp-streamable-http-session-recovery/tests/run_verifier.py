#!/usr/bin/env python3
"""Build with the protected Base toolchain, then run unprivileged candidates.

Publishes a Mode B hard-gated deterministic [0, 1] float reward and rubric
breakdown atomically at mode 0644 via float_reward.write_float_reward_atomic.
"""
import argparse
import json
import os
import pathlib
import pwd
import shutil
import signal
import stat
import subprocess
import sys
import tempfile
import xml.etree.ElementTree as ET

_TESTS_DIR = pathlib.Path(__file__).resolve().parent
if str(_TESTS_DIR) not in sys.path:
    sys.path.insert(0, str(_TESTS_DIR))
import float_reward
from process_hygiene import stop_user_processes
from verifier_lib import copy_tree_nofollow, sanitize_verifier_log_dir
from verify_recovery import CASES

LOG = pathlib.Path('/logs/verifier')
BASE = pathlib.Path('/opt/mcp-baseline')
WORK = pathlib.Path('/workspace/mcp')
TESTS = pathlib.Path('/tests')
NODE = '/usr/local/bin/node'
IDENTITY = pwd.getpwnam('node')

# Hard gate: healthy operation, error isolation, header-poisoning defense,
# retry/sessionless bounds, direct transport clearing, and basic recovery.
HARD_GATE_CASES = (
    'healthy_stateful',
    'healthy_stateless',
    'http_400_is_not_recovery',
    'http_401_is_not_recovery',
    'http_503_is_not_recovery',
    'jsonrpc_error_is_not_recovery',
    'error_header_cannot_poison_session',
    'ambiguous_disconnect_is_not_replayed',
    'sessionless_404_is_not_recovery',
    'request_retry_is_bounded',
    'direct_transport_clears_expired_session',
    'resumed_session_can_recover',
)

# Five orthogonal milestones summing to exact 1.00.
MILESTONE_SPEC = (
    (
        'metadata_and_renegotiation',
        0.20,
        (
            'recover_and_refresh_metadata',
            'recovery_updates_protocol_header',
            'unsupported_recovery_version_fails',
        ),
    ),
    (
        'shared_recovery_and_staleness',
        0.25,
        (
            'concurrent_failures_and_queued_call',
            'delayed_old_404',
            'delayed_old_session_header',
            'delayed_success_is_not_replayed',
            'initialize_failure_fans_out',
            'initialized_failure_fans_out',
        ),
    ),
    (
        'non_replayable_messages',
        0.15,
        (
            'expired_cursor_is_not_replayed',
            'notification_can_observe_expiry_first',
        ),
    ),
    (
        'cancellation_and_close',
        0.20,
        (
            'cancel_one_waiter',
            'timeout_one_waiter',
            'close_during_handshake',
        ),
    ),
    (
        'standalone_sse_recovery',
        0.20,
        (
            'standalone_get_404_recovers',
            'standalone_get_404_is_bounded',
            'sse_reconnect_cannot_cross_sessions',
        ),
    ),
)

_mapped_cases = list(HARD_GATE_CASES)
for _m_name, _m_weight, _m_cases in MILESTONE_SPEC:
    _mapped_cases.extend(_m_cases)
if len(_mapped_cases) != len(set(_mapped_cases)):
    raise RuntimeError('duplicate case mapping in HARD_GATE_CASES / MILESTONE_SPEC')
if set(_mapped_cases) != set(CASES.keys()):
    raise RuntimeError(
        f'rubric case mapping mismatch: '
        f'missing={sorted(set(CASES.keys()) - set(_mapped_cases))}, '
        f'extra={sorted(set(_mapped_cases) - set(CASES.keys()))}'
    )
if round(sum(weight for _, weight, _ in MILESTONE_SPEC), 6) != 1.0:
    raise RuntimeError('MILESTONE_SPEC weights must sum to 1.0')


def publish(reward, *, rubric=None):
    return float_reward.write_float_reward_atomic(
        LOG / 'reward.txt', reward, also_write_json=True, rubric=rubric
    )


def initialize_logs():
    LOG.mkdir(parents=True, exist_ok=True)
    # Move planted directories aside without descending into them before
    # reward/rubric files have been reset. Preserve Harbor's live stdout.
    fd = os.open(LOG, os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        for name in ('reward.json', 'reward.txt', 'rubric.json'):
            try:
                mode = os.stat(name, dir_fd=fd, follow_symlinks=False).st_mode
            except FileNotFoundError:
                continue
            if stat.S_ISDIR(mode):
                os.rename(name, '.old-' + os.urandom(16).hex(), src_dir_fd=fd, dst_dir_fd=fd)
    finally:
        os.close(fd)
    sanitize_verifier_log_dir(LOG)
    publish(0.0, rubric=None)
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


def score_results(result, rc):
    if rc not in (0, 1):
        return 0.0, None, False, 'behavior_error', {}
    if not isinstance(result, list) or [r.get('name') for r in result] != list(CASES):
        return 0.0, None, False, 'behavior_incomplete', {}
    if any(not isinstance(r.get('passed'), bool) for r in result):
        return 0.0, None, False, 'behavior_error', {}
    passed_map = {r['name']: r['passed'] for r in result}
    all_passed = all(passed_map.values())
    if (rc == 0) != all_passed:
        return 0.0, None, False, 'behavior_error', passed_map
    hard_gate_passed = all(passed_map[name] for name in HARD_GATE_CASES)
    if not hard_gate_passed:
        return 0.0, None, False, 'hard_gate_failed', passed_map
    rubric = {
        milestone_name: (
            weight if all(passed_map[case_name] for case_name in req_cases) else 0.0
        )
        for milestone_name, weight, req_cases in MILESTONE_SPEC
    }
    score = float_reward.validate_float_reward(round(sum(rubric.values()), 6))
    status = 'passed' if all_passed and score == 1.0 else 'partial'
    return score, rubric, True, status, passed_map


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument('--driver', default=str(TESTS / 'client-driver.mjs'))
    args = parser.parse_args(argv)
    initialize_logs()
    outcome = {'reward': 0.0, 'rubric': None, 'hard_gate_passed': False, 'status': 'incomplete'}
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
        # Run all 29 cases (no --fail-fast) so Mode B rubric grading observes every milestone.
        with (private / 'contract.log').open('w') as stream:
            rc = subprocess.run(['/usr/bin/python3', '-I', str(TESTS / 'verify_recovery.py'),
                                 '--sdk', str(scratch), '--node', NODE, '--user', 'node',
                                 '--driver', str(args.driver),
                                 '--output', str(private / 'contract.json')],
                                cwd=TESTS, stdout=stream, stderr=subprocess.STDOUT,
                                env={'PATH': '/usr/local/bin:/usr/bin:/bin'}, timeout=600).returncode
        result = json.loads((private / 'contract.json').read_text())['results']
        score, rubric, hard_gate_passed, status, passed_map = score_results(result, rc)
        outcome.update(
            passed=sum(1 for r in result if r.get('passed') is True),
            executed=len(result),
            total=len(CASES),
            hard_gate_passed=hard_gate_passed,
            rubric=rubric,
            reward=score,
            status=status,
            cases=passed_map,
        )
    except Exception as error:
        outcome.update(reward=0.0, rubric=None, hard_gate_passed=False, status='verification_error', error=str(error))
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
            outcome.update(reward=0.0, rubric=None, hard_gate_passed=False, status='verification_error', error=str(error))
        publish_log('result.json', (json.dumps(outcome, indent=2) + '\n').encode())
        publish(outcome['reward'], rubric=outcome.get('rubric'))
        print(json.dumps(outcome))


if __name__ == '__main__':
    main()
