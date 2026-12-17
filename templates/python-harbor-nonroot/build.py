#!/usr/bin/env python3
"""Build and retain python-harbor-nonroot task images with empty context and verified manifests."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile

TEMPLATE_DIR = Path(__file__).resolve().parent
REPO_ROOT = TEMPLATE_DIR.parents[1]
if str(TEMPLATE_DIR) not in sys.path:
    sys.path.insert(0, str(TEMPLATE_DIR))
if str(REPO_ROOT / "tools") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "tools"))

from lock import load_task_metadata, load_template_config, resolve_task_dirs, sha256_file
from normalize_image_manifests import check_file_hashes, normalize_manifest


def run(*args: str, capture: bool = False) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        args,
        check=True,
        text=True,
        stdout=subprocess.PIPE if capture else None,
    )


def build_task_image(task_dir: Path, *, tag: str | None = None) -> dict:
    task_dir = task_dir.resolve()
    template_cfg = load_template_config(task_dir)
    task_cfg = load_task_metadata(task_dir)
    short_name = task_cfg["task"]["name"].rsplit("/", 1)[-1]
    base_commit = task_cfg["metadata"]["base_commit"]
    dependency_cutoff = task_cfg["metadata"]["dependency_cutoff"]
    expected_user = template_cfg.get("agent_user", "agent")
    image_tag = tag or f"ai-infra-bench/{short_name}:base-{base_commit[:12]}"

    run(sys.executable, str(TEMPLATE_DIR / "lock.py"), "--check", "--task", str(task_dir))
    run(sys.executable, str(TEMPLATE_DIR / "generate.py"), "--check", "--task", str(task_dir))

    env_dir = task_dir / "environment"
    dockerfile = env_dir / "Dockerfile"
    input_files = [
        "Dockerfile",
        "lock/requirements.txt",
        "lock/manifest.json",
        "python-template.json",
    ]
    extras_rel = template_cfg.get("extras_file")
    if extras_rel and extras_rel.startswith("environment/"):
        rel_in_env = extras_rel[len("environment/"):]
        if (env_dir / rel_in_env).is_file():
            input_files.append(rel_in_env)

    input_hashes = {rel: sha256_file(env_dir / rel) for rel in input_files}

    # Build with an empty context so task tests, Oracle patches, or curator files
    # can never enter the image.
    with tempfile.TemporaryDirectory(prefix="ai-infra-nonroot-context-") as empty_context:
        run(
            "docker",
            "buildx",
            "build",
            "--load",
            "--provenance=false",
            "--progress=plain",
            "--tag",
            image_tag,
            "--file",
            str(dockerfile),
            empty_context,
        )

    inspect = json.loads(run("docker", "image", "inspect", image_tag, capture=True).stdout)[0]
    image_id = inspect["Id"]
    config = inspect.get("Config") or {}
    labels = config.get("Labels") or {}
    if labels.get("ai.infra.bench.environment-template") != "python-harbor-nonroot":
        raise RuntimeError("built image has wrong environment-template label")
    if labels.get("ai.infra.bench.base-commit") != base_commit:
        raise RuntimeError("built image has wrong base-commit label")
    if labels.get("ai.infra.bench.dependency-cutoff") != dependency_cutoff:
        raise RuntimeError("built image has wrong dependency-cutoff label")
    if config.get("User") != expected_user:
        raise RuntimeError(f"built image User is {config.get('User')!r}, expected {expected_user!r}")

    manifest = normalize_manifest({"image_id": image_id, "files": input_hashes})
    check_file_hashes(manifest, env_dir)
    manifest_path = env_dir / "image-manifest.json"
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"RETAINED {image_tag} {image_id}")
    print(f"WROTE {manifest_path}")
    return manifest


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", action="append", type=Path, help="Task directory (repeatable)")
    parser.add_argument("task_dirs", nargs="*", type=Path, help="Task directories")
    parser.add_argument("--tag", default=None, help="Optional Docker image tag override (single task only)")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    dirs = resolve_task_dirs(args)
    if args.tag and len(dirs) > 1:
        raise SystemExit("error: --tag can only be used with a single task")
    for task_dir in dirs:
        build_task_image(task_dir, tag=args.tag)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
