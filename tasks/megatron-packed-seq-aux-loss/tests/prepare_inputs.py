"""Root-only input bundler and O_NOFOLLOW read-only workspace snapshotter."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import shutil
import stat
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from fixtures import CASES, generate_run_bundles  # noqa: E402


def snapshot_tree_nofollow(src: Path, dst: Path, *, skip_names: frozenset[str] = frozenset({".git", "__pycache__"})) -> None:
    """Copy a candidate source tree into a root-owned read-only snapshot using O_NOFOLLOW."""
    if dst.exists() or dst.is_symlink():
        shutil.rmtree(dst)
    dst.mkdir(parents=True, mode=0o755)
    os.chown(dst, 0, 0)

    def _copy_dir(src_dir: Path, dst_dir: Path) -> None:
        with os.scandir(src_dir) as entries:
            for entry in sorted(entries, key=lambda e: e.name):
                if entry.name in skip_names:
                    continue
                src_entry = Path(entry.path)
                dst_entry = dst_dir / entry.name
                st = os.lstat(src_entry)
                if stat.S_ISLNK(st.st_mode):
                    resolved = src_entry.resolve(strict=False)
                    src_root = src.resolve(strict=True)
                    try:
                        resolved.relative_to(src_root)
                    except ValueError as exc:
                        raise RuntimeError(f"Symlink escapes workspace: {src_entry} -> {resolved}") from exc
                    if not resolved.exists():
                        raise RuntimeError(f"Dangling symlink in workspace: {src_entry}")
                    if resolved.is_dir():
                        dst_entry.mkdir(mode=0o755)
                        os.chown(dst_entry, 0, 0)
                        _copy_dir(resolved, dst_entry)
                    else:
                        fd = os.open(resolved, os.O_RDONLY | os.O_NOFOLLOW)
                        with os.fdopen(fd, "rb") as rf:
                            data = rf.read()
                        wfd = os.open(dst_entry, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o444)
                        with os.fdopen(wfd, "wb") as wf:
                            wf.write(data)
                        os.chown(dst_entry, 0, 0)
                    continue
                if stat.S_ISDIR(st.st_mode):
                    dst_entry.mkdir(mode=0o755)
                    os.chown(dst_entry, 0, 0)
                    _copy_dir(src_entry, dst_entry)
                elif stat.S_ISREG(st.st_mode):
                    fd = os.open(src_entry, os.O_RDONLY | os.O_NOFOLLOW)
                    with os.fdopen(fd, "rb") as rf:
                        data = rf.read()
                    wfd = os.open(dst_entry, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o444)
                    with os.fdopen(wfd, "wb") as wf:
                        wf.write(data)
                    os.chown(dst_entry, 0, 0)
                else:
                    raise RuntimeError(f"Unsupported file type in workspace: {src_entry}")

    _copy_dir(src, dst)
    for root, _dirs, _files in os.walk(dst, followlinks=False):
        os.chown(root, 0, 0)
        os.chmod(root, 0o555)


def write_private_and_worker_bundles(
    private_path: Path,
    worker_path: Path,
    cases: list[str],
    *,
    deterministic_seed: int | None = None,
) -> None:
    private_bundle, worker_bundle = generate_run_bundles(
        cases, deterministic_seed=deterministic_seed
    )
    private_bytes = json.dumps(private_bundle, allow_nan=False).encode("utf-8")
    worker_bytes = json.dumps(worker_bundle, allow_nan=False).encode("utf-8")

    pfd = os.open(private_path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC | os.O_NOFOLLOW, 0o600)
    with os.fdopen(pfd, "wb") as stream:
        stream.write(private_bytes)
    if os.geteuid() == 0:
        os.chown(private_path, 0, 0)
    os.chmod(private_path, 0o600)

    wfd = os.open(worker_path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC | os.O_NOFOLLOW, 0o444)
    with os.fdopen(wfd, "wb") as stream:
        stream.write(worker_bytes)
    if os.geteuid() == 0:
        os.chown(worker_path, 0, 0)
    os.chmod(worker_path, 0o444)


def main() -> int:
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="cmd", required=True)

    snap = sub.add_parser("snapshot")
    snap.add_argument("src", type=Path)
    snap.add_argument("dst", type=Path)

    gen = sub.add_parser("bundle")
    gen.add_argument("--private", type=Path, required=True)
    gen.add_argument("--worker", type=Path, required=True)
    gen.add_argument("cases", nargs="+", choices=sorted(CASES))

    args = parser.parse_args()
    if args.cmd == "snapshot":
        snapshot_tree_nofollow(args.src, args.dst)
    else:
        write_private_and_worker_bundles(args.private, args.worker, list(args.cases))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
