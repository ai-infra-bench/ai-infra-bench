"""Audit every locked artifact against upstream hash and upload metadata.

Run from environment/ with Python 3.11+. This curator-side build tool is not
copied into the runtime image. It does not alter the uv-generated lock.
"""
import concurrent.futures
import datetime as dt
import hashlib
from html.parser import HTMLParser
import json
from pathlib import Path
import re
import urllib.parse
import urllib.request

ROOT = Path(__file__).resolve().parent.parent
CUTOFF = "2026-09-03T03:01:48Z"
BASE = "57c26a84e0b23f2694083adb5d1ffa536dbca84b"


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def fetch(url):
    with urllib.request.urlopen(url, timeout=120) as response:
        return response.read()


class IndexParser(HTMLParser):
    def __init__(self):
        super().__init__()
        self.files = {}

    def handle_starttag(self, tag, attrs):
        attrs = dict(attrs)
        if tag == "a" and "href" in attrs:
            url = attrs["href"]
            digest = urllib.parse.parse_qs(urllib.parse.urlsplit(url).fragment).get("sha256", [None])[0]
            if digest:
                self.files[digest] = {
                    "filename": urllib.parse.unquote(urllib.parse.urlsplit(url).path.rsplit("/", 1)[-1]),
                    "upload_time": attrs.get("data-upload-time"),
                }


def audit(entry):
    name, version, hashes = entry
    # The locks resolve across PyPI and the PyTorch CPU index, so an artifact
    # hash may come from either; every hash must be found on one of them.
    files = {}
    urls = []
    if not version.endswith("+cpu"):
        urls.append(f"https://pypi.org/pypi/{name}/{version}/json")
        metadata = json.loads(fetch(urls[-1]))
        files.update({
            f["digests"]["sha256"]: {
                "filename": f["filename"],
                "upload_time": f["upload_time_iso_8601"],
            }
            for f in metadata["urls"]
        })
    missing = [digest for digest in hashes if digest not in files]
    if missing:
        urls.append(f"https://download.pytorch.org/whl/cpu/{name}/")
        parser = IndexParser()
        parser.feed(fetch(urls[-1]).decode())
        files.update({d: f for d, f in parser.files.items() if d in missing})
    artifacts = []
    for digest in sorted(hashes):
        assert digest in files, (name, version, "unknown artifact hash", digest)
        artifact = files[digest]
        assert artifact["upload_time"], (name, version, "missing upload time")
        assert dt.datetime.fromisoformat(artifact["upload_time"]) <= dt.datetime.fromisoformat(CUTOFF), (name, version, artifact)
        artifacts.append({"sha256": digest, **artifact})
    return {"name": name, "version": version, "metadata_url": " ".join(urls), "artifacts": artifacts}


LOCKS = {"linux/amd64": "lock/requirements.txt", "linux/arm64": "lock/requirements-arm64.txt"}


def parse_lock(path):
    entries = {}
    for line in (ROOT / path).read_text().replace("\\\n", " ").splitlines():
        match = re.match(r"([a-zA-Z0-9_-]+)==([^\s]+)\s+(.*)", line)
        if match:
            hashes = re.findall(r"--hash=sha256:([a-f0-9]{64})", match[3])
            assert hashes, match[1]
            entries[match[1]] = (match[2], set(hashes))
    assert len(entries) >= 70, path
    return entries


if __name__ == "__main__":
    locks = {platform: parse_lock(path) for platform, path in LOCKS.items()}
    pins = {platform: {name: version for name, (version, _) in entries.items()} for platform, entries in locks.items()}
    assert pins["linux/amd64"] == pins["linux/arm64"], "per-architecture locks must pin the same versions"
    entries = [
        (name, version, sorted(set().union(*(locks[platform][name][1] for platform in locks))))
        for name, version in pins["linux/amd64"].items()
    ]
    with concurrent.futures.ThreadPoolExecutor(max_workers=12) as pool:
        packages = list(pool.map(audit, entries))
    manifest = {
        "repository": "sgl-project/sglang",
        "base_commit": BASE,
        "dependency_cutoff": CUTOFF,
        "platform": "linux/amd64",
        "additional_platforms": ["linux/arm64"],
        "python": "3.11.14",
        "source": {"fetch_depth": 64, "tags": False, "ref": BASE},
        "system": {
            "base_image": "python:3.11.14-slim-bookworm@sha256:65a93d69fa75478d554f4ad27c85c1e69fa184956261b4301ebaf6dbb0a3543d",
            "debian_snapshot": "20260903T000000Z",
            "build_essential": "12.9",
        },
        "resolver": {
            "name": "uv", "version": "0.9.13",
            "commands": {
                platform: (ROOT / path).read_text().splitlines()[1].removeprefix("#    ")
                for platform, path in LOCKS.items()
            },
            "artifact_audit": "Every hash in either lock is matched to upstream metadata and an upload timestamp no later than dependency_cutoff.",
            "dependency_cutoff_overrides": [],
        },
        "inputs": {p: sha(ROOT / p) for p in ("lock/requirements.in", "lock/bootstrap.txt", "lock/audit_lock.py")},
        "packages": packages,
        "output": {"path": f"environment/{LOCKS['linux/amd64']}", "sha256": sha(ROOT / LOCKS["linux/amd64"])},
        "additional_outputs": {
            "linux/arm64": {"path": f"environment/{LOCKS['linux/arm64']}", "sha256": sha(ROOT / LOCKS["linux/arm64"])},
        },
    }
    (ROOT / "lock/manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"AUDIT_OK packages={len(packages)} artifacts={sum(len(p['artifacts']) for p in packages)} cutoff={CUTOFF}")
