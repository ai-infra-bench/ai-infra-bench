#!/usr/bin/env python3
"""Atomic fail-closed dual reward publisher (reward.txt + reward.json)."""

from __future__ import annotations

from contextlib import ExitStack
import errno
import json
import os
from pathlib import Path
import shutil
import stat
import tempfile


def _evict_entry_nofollow(dir_fd: int, log_dir: Path, name: str) -> None:
    """Safely remove any pre-existing file, symlink, or directory at log_dir/name."""
    try:
        st = os.lstat(name, dir_fd=dir_fd)
    except FileNotFoundError:
        return
    if stat.S_ISDIR(st.st_mode):
        shutil.rmtree(log_dir / name)
        return
    try:
        os.unlink(name, dir_fd=dir_fd)
    except FileNotFoundError:
        return


def sanitize_verifier_log_dir(log_dir: Path, *, chown_root: bool | None = None) -> None:
    """Secure the verifier log directory and discard any prior reward artifacts."""
    log_dir = Path(log_dir)
    log_dir.mkdir(parents=True, exist_ok=True)
    if chown_root is None:
        chown_root = os.geteuid() == 0

    flags = os.O_RDONLY | os.O_NOFOLLOW | getattr(os, "O_DIRECTORY", 0)
    dir_fd = os.open(str(log_dir), flags)
    try:
        if chown_root:
            os.fchown(dir_fd, 0, 0)
        os.fchmod(dir_fd, 0o755)
        for name in ("reward.json", "reward.txt"):
            _evict_entry_nofollow(dir_fd, log_dir, name)
    finally:
        os.close(dir_fd)


def write_reward_atomic(
    reward_path: Path,
    value: int,
    *,
    also_write_json: bool = True,
) -> None:
    """Atomically publish binary 0/1 reward.txt (0644) and reward.json (0644)."""
    if type(value) is not int or value not in (0, 1):
        raise ValueError(f"reward must be integer 0 or 1, got {value!r}")

    target = Path(reward_path)
    json_target = target.with_name("reward.json")
    if also_write_json and target == json_target:
        raise ValueError("text reward path must differ from reward.json")

    log_dir = target.parent
    log_dir.mkdir(parents=True, exist_ok=True)
    flags = os.O_RDONLY | os.O_NOFOLLOW | getattr(os, "O_DIRECTORY", 0)
    dir_fd = os.open(str(log_dir), flags)
    try:
        if os.geteuid() == 0:
            os.fchown(dir_fd, 0, 0)
        os.fchmod(dir_fd, 0o755)

        payloads: list[tuple[Path, str]] = [(target, f"{value}\n")]
        if also_write_json:
            payloads.append((json_target, json.dumps({"reward": value}) + "\n"))

        with ExitStack() as cleanup:
            prepared: list[tuple[str, Path]] = []
            for path, payload in payloads:
                fd, tmp_name = tempfile.mkstemp(prefix=".reward.", dir=str(log_dir))
                cleanup.callback(Path(tmp_name).unlink, missing_ok=True)
                with os.fdopen(fd, "w", encoding="utf-8") as handle:
                    handle.write(payload)
                    handle.flush()
                    os.fchmod(handle.fileno(), 0o644)
                    os.fsync(handle.fileno())
                prepared.append((tmp_name, path))

            # Publish reward.txt first and reward.json last (Harbor prefers JSON).
            for tmp_name, path in prepared:
                try:
                    os.replace(tmp_name, path)
                except IsADirectoryError:
                    _evict_entry_nofollow(dir_fd, log_dir, path.name)
                    os.replace(tmp_name, path)
                except OSError as exc:
                    if exc.errno in (errno.EISDIR, errno.ENOTEMPTY):
                        _evict_entry_nofollow(dir_fd, log_dir, path.name)
                        os.replace(tmp_name, path)
                    else:
                        raise
    finally:
        os.close(dir_fd)
