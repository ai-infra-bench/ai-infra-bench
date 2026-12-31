#!/usr/bin/env python3
"""Build with an empty context; record only the image actually produced."""
import argparse
import hashlib
import json
import pathlib
import subprocess
import tempfile


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--tag', default='ai-infra-bench-mcp-session-recovery:dev')
    args = parser.parse_args()
    environment = pathlib.Path(__file__).resolve().parents[2] / 'environment'
    with tempfile.TemporaryDirectory(prefix='mcp-empty-build-') as context:
        subprocess.run(['docker', 'build', '--platform', 'linux/amd64', '-t', args.tag,
                        '-f', str(environment / 'Dockerfile'), context], check=True)
    image = json.loads(subprocess.check_output(['docker', 'image', 'inspect', args.tag]))[0]
    if image['Os'] != 'linux' or image['Architecture'] != 'amd64':
        raise RuntimeError('wrong task image platform')
    manifest = {'image_id': image['Id'], 'files': {
        name: hashlib.sha256((environment / name).read_bytes()).hexdigest()
        for name in ('Dockerfile', 'lock/package-lock.json', 'lock/manifest.json')}}
    (environment / 'image-manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
    print(json.dumps({'image': args.tag, 'image_id': image['Id']}))


if __name__ == '__main__':
    main()
