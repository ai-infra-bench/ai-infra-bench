#!/usr/bin/env python3
"""Parameterized cutoff-bounded dependency lock generator for python-harbor-nonroot tasks."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import tomllib
from typing import Any

TEMPLATE_DIR = Path(__file__).resolve().parent
REPO_ROOT = TEMPLATE_DIR.parents[1]
CONFIG_SCHEMA_VERSION = "python_harbor_nonroot.v1"
LOCK_MANIFEST_SCHEMA_VERSION = "python_dependency_lock.v1"
PIN_LINE_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*==")
SHA_RE = re.compile(r"^[0-9a-f]{40}$")
CUTOFF_RE = re.compile(r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}Z$")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_template_config(task_dir: Path) -> dict[str, Any]:
    config_path = task_dir / "environment" / "python-template.json"
    if not config_path.is_file():
        raise FileNotFoundError(f"missing python-harbor-nonroot config: {config_path}")
    data = json.loads(config_path.read_text(encoding="utf-8"))
    if data.get("schema_version") != CONFIG_SCHEMA_VERSION:
        raise ValueError(
            f"{config_path}: unsupported schema_version {data.get('schema_version')!r}, "
            f"expected {CONFIG_SCHEMA_VERSION!r}"
        )
    for field in ("repository", "git_url", "workdir", "base_image", "python_version", "uv_version"):
        val = data.get(field)
        if not isinstance(val, str) or not val.strip():
            raise ValueError(f"{config_path}: {field} must be a non-empty string")
    if "@sha256:" not in data["base_image"]:
        raise ValueError(f"{config_path}: base_image must be pinned by @sha256 digest")
    index_urls = data.get("index_urls")
    if not isinstance(index_urls, list) or not index_urls or not all(
        isinstance(u, str) and u.startswith("https://") for u in index_urls
    ):
        raise ValueError(f"{config_path}: index_urls must be a non-empty list of https:// URLs")
    return data


def load_task_metadata(task_dir: Path) -> dict[str, Any]:
    task_toml = task_dir / "task.toml"
    data = tomllib.loads(task_toml.read_text(encoding="utf-8"))
    metadata = data.get("metadata") or {}
    base_commit = metadata.get("base_commit", "")
    cutoff = metadata.get("dependency_cutoff", "")
    if not isinstance(base_commit, str) or not SHA_RE.fullmatch(base_commit):
        raise ValueError(f"{task_toml}: base_commit must be a 40-char lowercase SHA")
    if not isinstance(cutoff, str) or not CUTOFF_RE.fullmatch(cutoff):
        raise ValueError(f"{task_toml}: dependency_cutoff must be UTC YYYY-MM-DDTHH:MM:SSZ")
    return data


def count_pinned_packages(requirements_text: str) -> int:
    return sum(bool(PIN_LINE_RE.match(line.strip())) for line in requirements_text.splitlines())


def build_compile_command(
    template_cfg: dict[str, Any],
    *,
    input_files: list[str],
    cutoff: str,
    output_path: Path,
) -> list[str]:
    uv_version = template_cfg["uv_version"]
    python_version = template_cfg["python_version"]
    python_platform = template_cfg.get("python_platform", "x86_64-manylinux_2_28")
    index_strategy = template_cfg.get("index_strategy", "first-index")
    torch_backend = template_cfg.get("torch_backend")
    index_urls = list(template_cfg["index_urls"])
    overrides = list(template_cfg.get("dependency_cutoff_overrides", []))
    extra_args = list(template_cfg.get("extra_compile_args", []))

    cmd = [
        "uvx",
        "--from",
        f"uv=={uv_version}",
        "uv",
        "pip",
        "compile",
        *input_files,
        "--python-version",
        python_version,
        "--python-platform",
        python_platform,
        "--exclude-newer",
        cutoff,
        "--index-strategy",
        index_strategy,
        "--index-url",
        index_urls[0],
    ]
    for extra_url in index_urls[1:]:
        if torch_backend and "download.pytorch.org/whl/" in extra_url:
            continue
        cmd.extend(["--extra-index-url", extra_url])
    if torch_backend:
        cmd.extend(["--torch-backend", torch_backend])
    for override in overrides:
        cmd.extend(["--exclude-newer-package", override])
    cmd.extend(extra_args)
    cmd.extend(["--output-file", str(output_path)])
    return cmd


def run(args: list[str], *, cwd: Path) -> None:
    subprocess.run(args, cwd=cwd, check=True)


def generate_lock(task_dir: Path) -> dict[str, Any]:
    task_dir = task_dir.resolve()
    template_cfg = load_template_config(task_dir)
    task_cfg = load_task_metadata(task_dir)
    base_commit = task_cfg["metadata"]["base_commit"]
    cutoff = task_cfg["metadata"]["dependency_cutoff"]
    lock_dir = task_dir / "environment" / "lock"
    lock_dir.mkdir(parents=True, exist_ok=True)
    output_path = lock_dir / "requirements.txt"

    source_req_files = list(template_cfg.get("source_requirement_files", []))
    extras_rel = template_cfg.get("extras_file")
    extras_path: Path | None = None
    if extras_rel:
        extras_path = task_dir / extras_rel
        if not extras_path.is_file():
            raise FileNotFoundError(f"missing extras file declared in python-template.json: {extras_path}")

    if not source_req_files and extras_path is None:
        raise ValueError("python-template.json must declare source_requirement_files and/or extras_file")

    inputs_record: dict[str, dict[str, str]] = {}
    with tempfile.TemporaryDirectory(prefix="python-nonroot-lock-") as raw_tmp:
        source_dir = Path(raw_tmp)
        compile_inputs: list[str] = []
        if source_req_files:
            run(
                ["git", "clone", "--filter=blob:none", "--no-checkout", template_cfg["git_url"], "."],
                cwd=source_dir,
            )
            run(["git", "checkout", "--detach", base_commit], cwd=source_dir)
            for rel in source_req_files:
                candidate = source_dir / rel
                if not candidate.is_file():
                    raise FileNotFoundError(f"missing upstream requirement file {rel} at {base_commit}")
                inputs_record[rel] = {"source_sha256": sha256_file(candidate)}
                compile_inputs.append(rel)
        if extras_path is not None:
            inputs_record[extras_rel] = {"sha256": sha256_file(extras_path)}
            compile_inputs.append(str(extras_path))

        cmd = build_compile_command(
            template_cfg,
            input_files=compile_inputs,
            cutoff=cutoff,
            output_path=output_path,
        )
        run(cmd, cwd=source_dir)

    raw_lines = output_path.read_text(encoding="utf-8").splitlines()
    if raw_lines and raw_lines[0].startswith("# This file was autogenerated by uv"):
        raw_lines = raw_lines[2:]
    if extras_path is not None and extras_rel:
        raw_lines = [line.replace(str(extras_path), extras_rel) for line in raw_lines]

    header = [
        f"# Generated with uv {template_cfg['uv_version']} for {template_cfg['repository']} "
        f"({template_cfg['python_version']} / {template_cfg.get('python_platform', 'x86_64-manylinux_2_28')}).",
        f"# Packages newer than {cutoff} were excluded during resolution.",
    ]
    final_text = "\n".join(header + raw_lines).rstrip() + "\n"
    output_path.write_text(final_text, encoding="utf-8")

    package_count = count_pinned_packages(final_text)
    recorded_cmd = [
        extras_rel if extras_path is not None and arg == str(extras_path) else (
            "environment/lock/requirements.txt" if arg == str(output_path) else arg
        )
        for arg in cmd
    ]
    manifest = {
        "schema_version": LOCK_MANIFEST_SCHEMA_VERSION,
        "repository": template_cfg["repository"],
        "base_commit": base_commit,
        "dependency_cutoff": cutoff,
        "dependency_cutoff_overrides": list(template_cfg.get("dependency_cutoff_overrides", [])),
        "python_version": template_cfg["python_version"],
        "python_platform": template_cfg.get("python_platform", "x86_64-manylinux_2_28"),
        "torch_backend": template_cfg.get("torch_backend"),
        "index_urls": list(template_cfg["index_urls"]),
        "index_strategy": template_cfg.get("index_strategy", "first-index"),
        "resolver": {
            "tool": "uv",
            "version": template_cfg["uv_version"],
            "command": recorded_cmd,
        },
        "inputs": inputs_record,
        "output": {
            "path": "environment/lock/requirements.txt",
            "packages": package_count,
            "sha256": sha256_file(output_path),
        },
    }
    manifest_path = lock_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"LOCKED {package_count} packages -> {output_path}")
    return manifest


def check_lock(task_dir: Path) -> None:
    task_dir = task_dir.resolve()
    template_cfg = load_template_config(task_dir)
    task_cfg = load_task_metadata(task_dir)
    lock_dir = task_dir / "environment" / "lock"
    manifest_path = lock_dir / "manifest.json"
    req_path = lock_dir / "requirements.txt"
    if not manifest_path.is_file():
        raise ValueError(f"missing lock manifest: {manifest_path}")
    if not req_path.is_file():
        raise ValueError(f"missing lock requirements: {req_path}")

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("schema_version") != LOCK_MANIFEST_SCHEMA_VERSION:
        raise ValueError(
            f"{manifest_path}: schema_version must be {LOCK_MANIFEST_SCHEMA_VERSION!r}, "
            f"got {manifest.get('schema_version')!r}"
        )
    if manifest.get("repository") != template_cfg["repository"]:
        raise ValueError(f"{manifest_path}: repository mismatch")
    if manifest.get("base_commit") != task_cfg["metadata"]["base_commit"]:
        raise ValueError(f"{manifest_path}: base_commit mismatch")
    if manifest.get("dependency_cutoff") != task_cfg["metadata"]["dependency_cutoff"]:
        raise ValueError(f"{manifest_path}: dependency_cutoff mismatch")
    if manifest.get("index_urls") != template_cfg["index_urls"]:
        raise ValueError(f"{manifest_path}: index_urls mismatch")
    resolver = manifest.get("resolver")
    if not isinstance(resolver, dict) or not resolver.get("command") or not resolver.get("version"):
        raise ValueError(f"{manifest_path}: resolver must record version and command")
    inputs = manifest.get("inputs")
    if not isinstance(inputs, dict) or not inputs:
        raise ValueError(f"{manifest_path}: inputs must record hashed requirement sources")

    extras_rel = template_cfg.get("extras_file")
    if extras_rel:
        extras_path = task_dir / extras_rel
        if not extras_path.is_file():
            raise ValueError(f"missing declared extras file: {extras_path}")
        recorded_extras = inputs.get(extras_rel, {}).get("sha256")
        actual_extras = sha256_file(extras_path)
        if recorded_extras != actual_extras:
            raise ValueError(
                f"{manifest_path}: extras file hash drift for {extras_rel} "
                f"(recorded={recorded_extras}, actual={actual_extras})"
            )

    output = manifest.get("output") or {}
    if output.get("path") != "environment/lock/requirements.txt":
        raise ValueError(f"{manifest_path}: output.path must be environment/lock/requirements.txt")
    actual_sha = sha256_file(req_path)
    if output.get("sha256") != actual_sha:
        raise ValueError(
            f"{manifest_path}: output.sha256 mismatch (recorded={output.get('sha256')}, actual={actual_sha})"
        )
    actual_packages = count_pinned_packages(req_path.read_text(encoding="utf-8"))
    if output.get("packages") != actual_packages:
        raise ValueError(
            f"{manifest_path}: output.packages mismatch (recorded={output.get('packages')}, actual={actual_packages})"
        )
    print(f"OK {actual_sha} ({actual_packages} packages) {manifest_path}")


def resolve_task_dirs(args: argparse.Namespace) -> list[Path]:
    raw_dirs: list[Path] = []
    if args.task:
        raw_dirs.extend(args.task)
    if args.task_dirs:
        raw_dirs.extend(args.task_dirs)
    if not raw_dirs:
        raise SystemExit("error: specify at least one task directory via --task or positional argument")
    return [p if p.is_absolute() else REPO_ROOT / p for p in raw_dirs]


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", action="append", type=Path, help="Task directory (repeatable)")
    parser.add_argument("task_dirs", nargs="*", type=Path, help="Task directories")
    parser.add_argument("--check", action="store_true", help="Verify lock manifest and hashes without resolving")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    failed = False
    for task_dir in resolve_task_dirs(args):
        try:
            if args.check:
                check_lock(task_dir)
            else:
                generate_lock(task_dir)
        except Exception as exc:
            print(f"ERROR {task_dir}: {exc}", file=sys.stderr)
            failed = True
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
