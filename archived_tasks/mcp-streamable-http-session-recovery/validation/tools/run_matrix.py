#!/usr/bin/env python3
"""Run the declared controls sequentially through the formal Harbor entrypoint."""
import argparse
import hashlib
import json
import os
import pathlib
import subprocess
import sys


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--image', default='ai-infra-bench-mcp-session-recovery:dev')
    parser.add_argument('--harbor', default='harbor')
    parser.add_argument('--output', required=True, type=pathlib.Path)
    parser.add_argument('cases', nargs='*')
    args = parser.parse_args()
    task = pathlib.Path(__file__).resolve().parents[2]
    repo = task.parents[1]
    ci = repo / '.github/scripts/task_ci.py'
    args.output.mkdir(parents=True, exist_ok=True)
    environment = dict(os.environ)
    # On Apple silicon, the task is amd64 but Harbor's egress sidecar is native.
    # Do not force the task platform onto every compose service.
    environment.pop('DOCKER_DEFAULT_PLATFORM', None)
    inventory = json.loads(subprocess.check_output([sys.executable, str(ci), 'cases', '--task', task.name]))
    expected = {c['name']: c['expected_reward'] for c in inventory}
    names = args.cases or list(expected)
    source_hashes = {str(p.relative_to(task)): hashlib.sha256(p.read_bytes()).hexdigest()
                     for p in sorted(task.rglob('*')) if p.is_file() and '__pycache__' not in p.parts}
    results = []
    for index, name in enumerate(names):
        case = args.output / 'cases' / f'{index:02d}-{name}'
        agent = subprocess.check_output([sys.executable, str(ci), 'prepare-case', '--task', task.name,
                                        '--image', args.image, '--case', name, '--output', str(case)], text=True).strip()
        job = f'{index:02d}-{name}'
        with (args.output / f'{job}.log').open('w') as stream:
            rc = subprocess.run([args.harbor, 'run', '--path', str(case), '--agent', agent, '--env', 'docker',
                                 '--jobs-dir', str(args.output / 'jobs'), '--job-name', job,
                                 '--n-concurrent', '1', '--max-retries', '0', '--cpus', 'limit',
                                 '--memory', 'limit', '--delete', '--yes', '--quiet'],
                                env=environment, stdout=stream, stderr=subprocess.STDOUT).returncode
        trials = list((args.output / 'jobs' / job).glob('*/result.json'))
        record = {'name': name, 'expected_reward': expected[name], 'harbor_exit': rc}
        if len(trials) == 1:
            data = json.loads(trials[0].read_text())
            record['exception'] = data.get('exception_info')
            record['reward'] = (data.get('verifier_result') or {}).get('rewards', {}).get('reward')
            collected = trials[0].parent / 'artifacts/logs/artifacts/collection-status.txt'
            record['collection'] = collected.read_text().strip() if collected.exists() else 'missing'
            details = trials[0].parent / 'verifier/result.json'
            if details.exists():
                record['verifier'] = json.loads(details.read_text())
        record['matched'] = (rc == 0 and record.get('exception') is None
                             and record.get('reward') == expected[name] and record.get('collection') == 'complete'
                             and record.get('verifier', {}).get('status') != 'verification_error')
        results.append(record)
        (args.output / 'matrix.json').write_text(json.dumps({'task_files': source_hashes, 'results': results}, indent=2) + '\n')
        print(json.dumps(record), flush=True)
    unchanged = all(hashlib.sha256((task / name).read_bytes()).hexdigest() == digest for name, digest in source_hashes.items())
    if not unchanged:
        raise RuntimeError('task changed during validation; results are not for one frozen snapshot')
    return 0 if all(r['matched'] for r in results) else 1


if __name__ == '__main__':
    raise SystemExit(main())
