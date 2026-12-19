#!/usr/bin/env python3
"""Check that candidate-created log paths cannot preserve an earlier reward."""
import argparse
import json
import pathlib
import subprocess
import tempfile


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--image', default='ai-infra-bench-mcp-session-recovery:dev')
    parser.add_argument('--output', required=True, type=pathlib.Path)
    args = parser.parse_args()
    task = pathlib.Path(__file__).resolve().parents[2]
    args.output.mkdir(parents=True, exist_ok=True)
    # Deliberately simulate a permissive agent-phase verifier log directory.
    # The input remains Base, so reusing a planted reward of 1 must never pass.
    script = '''set -eu
mkdir -p /logs/verifier
chmod 0777 /logs/verifier
echo '{"reward": 1}' > /logs/verifier/reward.json
mkfifo /logs/verifier/unused-pipe
su node -s /bin/bash -c 'printf "1\\n" > /logs/verifier/reward.txt; mkdir /logs/verifier/build.log; ln -s /tmp/unused-reward-target /logs/verifier/upstream.log'
/tests/test.sh
test "$(cat /logs/verifier/reward.txt)" = 0
test ! -e /logs/verifier/unused-pipe
test ! -e /tmp/unused-reward-target
python3 -c 'import json; assert json.load(open("/logs/verifier/reward.json")) == {"reward": 0}'
cat /logs/verifier/result.json
'''
    result = subprocess.run(['docker', 'run', '--rm', '--network', 'none', '--platform', 'linux/amd64',
                             '--cpus', '8', '--memory', '16g', '-v', f'{task}/tests:/tests:ro',
                             '-v', f'{args.output.resolve()}:/logs/verifier', '--entrypoint', '/bin/bash',
                             args.image, '-c', script], text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    (args.output / 'probe.log').write_text(result.stdout)
    print(result.stdout)
    if result.returncode:
        raise SystemExit(result.returncode)
    outcome = json.loads((args.output / 'result.json').read_text())
    if outcome.get('reward') != 0 or outcome.get('status') != 'behavior_failed':
        raise SystemExit('Base did not fail for its intended behavior after log cleanup')


if __name__ == '__main__':
    main()
