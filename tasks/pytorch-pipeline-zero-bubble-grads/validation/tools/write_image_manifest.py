#!/usr/bin/env python3
"""Record a locally built image in this task's environment/image-manifest.json.

Usage: python3 write_image_manifest.py <image tag or id>

Stores the image ID reported by `docker image inspect` and the SHA-256 of the
build inputs (Dockerfile, lock/requirements.txt, lock/manifest.json). Run it
right after `docker build` from the unchanged environment/ directory.
"""

import hashlib
import json
import subprocess
import sys
from pathlib import Path

ENV = Path(__file__).resolve().parents[2] / "environment"
image_id = subprocess.run(
    ["docker", "image", "inspect", "--format", "{{.Id}}", sys.argv[1]], check=True, text=True, capture_output=True
).stdout.strip()
files = {
    rel: hashlib.sha256((ENV / rel).read_bytes()).hexdigest()
    for rel in ("Dockerfile", "lock/requirements.txt", "lock/manifest.json")
}
(ENV / "image-manifest.json").write_text(json.dumps({"image_id": image_id, "files": files}, indent=2) + "\n")
print(image_id)
