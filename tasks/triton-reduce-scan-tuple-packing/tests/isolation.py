#!/usr/bin/env python3
"""Verifier process, filesystem, and Landlock isolation primitives."""

from __future__ import annotations

import ctypes
import errno
import os
from pathlib import Path
import platform
import signal
import stat
import sys
import time
from typing import Any, Callable, Sequence

EXEMPT_KEEPALIVE_CMDLINES = {
    ("sleep", "infinity"),
    ("/bin/sleep", "infinity"),
    ("/usr/bin/sleep", "infinity"),
}
ROSETTA_PREFIX = "/run/rosetta/rosetta"
ROSETTA_KEEPALIVE_CMDLINES = {
    (ROSETTA_PREFIX, "/bin/sleep", "sleep", "infinity"),
    (ROSETTA_PREFIX, "/usr/bin/sleep", "sleep", "infinity"),
    (ROSETTA_PREFIX, "/bin/sleep", "/bin/sleep", "infinity"),
    (ROSETTA_PREFIX, "/usr/bin/sleep", "/usr/bin/sleep", "infinity"),
}
EXEMPT_KEEPALIVE_EXES = {
    "/bin/sleep",
    "/usr/bin/sleep",
    ROSETTA_PREFIX,
}


def _parse_proc_stat(stat_text: str) -> tuple[str, int, int] | None:
    """Parse (state, ppid, starttime_ticks) from /proc/<pid>/stat safely."""
    rparen = stat_text.rfind(")")
    if rparen == -1:
        return None
    fields = stat_text[rparen + 2 :].split()
    if len(fields) < 20 or len(fields[0]) != 1:
        return None
    try:
        ppid = int(fields[1])
        starttime = int(fields[19])
    except ValueError:
        return None
    return fields[0], ppid, starttime


def _read_proc_stat(stat_path: Path) -> tuple[str, int, int] | None:
    try:
        return _parse_proc_stat(stat_path.read_text(encoding="utf-8", errors="ignore"))
    except OSError:
        return None


def _all_threads_zombie(proc_root: Path, pid: int) -> bool:
    process = proc_root / str(pid)
    try:
        threads = [entry for entry in (process / "task").iterdir() if entry.name.isdigit()]
    except FileNotFoundError:
        leader = _read_proc_stat(process / "stat")
        return leader is not None and leader[0] == "Z"
    except OSError:
        return False
    return bool(threads) and all(
        (parsed := _read_proc_stat(thread / "stat")) is not None and parsed[0] == "Z"
        for thread in threads
    )


def _read_proc_uids(status_path: Path) -> set[int] | None:
    try:
        text = status_path.read_text(encoding="utf-8", errors="ignore")
    except OSError:
        return None
    for line in text.splitlines():
        if line.startswith("Uid:"):
            parts = line.split()[1:]
            try:
                return {int(val) for val in parts}
            except ValueError:
                return None
    return None


def _read_proc_cmdline(cmdline_path: Path) -> tuple[str, ...]:
    try:
        raw = cmdline_path.read_bytes()
    except OSError:
        return ()
    if not raw:
        return ()
    parts = [chunk.decode("utf-8", errors="replace") for chunk in raw.split(b"\x00")]
    while parts and parts[-1] == "":
        parts.pop()
    return tuple(parts)


def is_verified_keepalive(
    pid: int,
    *,
    pid1_starttime: int | None,
    proc_root: Path = Path("/proc"),
    keepalive_max_delta_ticks: int = 1000,
) -> bool:
    """Return True only if pid is PID 1's verified container-startup keepalive child."""
    if pid1_starttime is None:
        return False
    proc_dir = proc_root / str(pid)
    parsed = _read_proc_stat(proc_dir / "stat")
    if parsed is None:
        return False
    _, ppid, starttime = parsed
    if ppid != 1:
        return False
    delta = starttime - pid1_starttime
    if delta < 0 or delta > keepalive_max_delta_ticks:
        return False

    cmdline = _read_proc_cmdline(proc_dir / "cmdline")
    is_rosetta = False
    if cmdline in EXEMPT_KEEPALIVE_CMDLINES:
        pass
    elif cmdline in ROSETTA_KEEPALIVE_CMDLINES:
        pid1_cmdline = _read_proc_cmdline(proc_root / "1" / "cmdline")
        if not (pid1_cmdline and pid1_cmdline[0] == ROSETTA_PREFIX):
            return False
        is_rosetta = True
    else:
        return False

    # Verify /proc/<pid>/exe when readable; allow EACCES fallback in Docker without CAP_SYS_PTRACE.
    exe_path = proc_dir / "exe"
    try:
        exe_target = os.readlink(str(exe_path))
    except PermissionError:
        return True
    except OSError as exc:
        if exc.errno == errno.EACCES:
            return True
        return False

    if is_rosetta:
        return exe_target == ROSETTA_PREFIX
    return exe_target in EXEMPT_KEEPALIVE_EXES


def terminate_agent_processes(
    agent_uid: int,
    max_rounds: int = 10,
    *,
    proc_root: Path = Path("/proc"),
    keepalive_max_delta_ticks: int = 1000,
    sleep_sec: float = 0.05,
    kill_fn: Callable[[int, int], None] | None = None,
    self_pid: int | None = None,
) -> dict[str, Any]:
    """Convergently SIGKILL every live non-exempt process owned by agent_uid."""
    if max_rounds < 2:
        raise ValueError("max_rounds must be >= 2 to require two consecutive clean scans")
    if kill_fn is None:
        kill_fn = os.kill
    own_pid = os.getpid() if self_pid is None else self_pid

    pid1_parsed = _read_proc_stat(proc_root / "1" / "stat")
    pid1_starttime = pid1_parsed[2] if pid1_parsed is not None else None

    consecutive_clean = 0
    killed_pids: list[int] = []
    exempt_pids: set[int] = set()
    rounds = 0

    for round_idx in range(1, max_rounds + 1):
        rounds = round_idx
        found_targets: list[int] = []
        try:
            entries = list(proc_root.iterdir())
        except OSError as exc:
            raise RuntimeError(f"failed to scan {proc_root}: {exc}") from exc

        for entry in entries:
            if not entry.name.isdigit():
                continue
            pid = int(entry.name)
            if pid == 1 or pid == own_pid:
                continue
            uids = _read_proc_uids(entry / "status")
            if uids is None or agent_uid not in uids:
                continue
            parsed = _read_proc_stat(entry / "stat")
            if parsed is not None and parsed[0] == "Z":
                if not _all_threads_zombie(proc_root, pid):
                    found_targets.append(pid)
                continue
            if is_verified_keepalive(
                pid,
                pid1_starttime=pid1_starttime,
                proc_root=proc_root,
                keepalive_max_delta_ticks=keepalive_max_delta_ticks,
            ):
                exempt_pids.add(pid)
                continue
            found_targets.append(pid)

        if not found_targets:
            consecutive_clean += 1
            if consecutive_clean >= 2:
                return {
                    "converged": True,
                    "rounds": rounds,
                    "killed_pids": killed_pids,
                    "exempt_pids": sorted(exempt_pids),
                }
        else:
            consecutive_clean = 0
            for pid in sorted(found_targets):
                try:
                    kill_fn(pid, signal.SIGKILL)
                    killed_pids.append(pid)
                except ProcessLookupError:
                    pass
        if sleep_sec > 0:
            time.sleep(sleep_sec)

    raise RuntimeError(
        f"failed to terminate all processes for uid={agent_uid} within {max_rounds} rounds "
        f"(killed={killed_pids})"
    )


def rmtree_nofollow(path: Path) -> None:
    """Remove a verifier-owned tree without following any child symlink."""
    flags = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW

    def remove_directory(parent: int, name: str, expected: os.stat_result) -> None:
        fd = os.open(name, flags, dir_fd=parent)
        try:
            opened = os.fstat(fd)
            if not stat.S_ISDIR(opened.st_mode) or not os.path.samestat(expected, opened):
                raise OSError(errno.EAGAIN, "cleanup directory changed", name)
            os.fchmod(fd, 0o700)
            for child in os.listdir(fd):
                entry = os.lstat(child, dir_fd=fd)
                if stat.S_ISDIR(entry.st_mode):
                    remove_directory(fd, child, entry)
                else:
                    os.unlink(child, dir_fd=fd)
            if not os.path.samestat(opened, os.lstat(name, dir_fd=parent)):
                raise OSError(errno.EAGAIN, "cleanup directory changed", name)
            os.rmdir(name, dir_fd=parent)
        finally:
            os.close(fd)

    parent = os.open(path.parent, flags)
    try:
        try:
            entry = os.lstat(path.name, dir_fd=parent)
        except FileNotFoundError:
            return
        if not stat.S_ISDIR(entry.st_mode):
            raise NotADirectoryError(errno.ENOTDIR, "cleanup root is not a directory", path)
        remove_directory(parent, path.name, entry)
    finally:
        os.close(parent)


def copy_file_nofollow(src_path: Path, dst_path: Path, *, mode: int = 0o444) -> int:
    """Safely copy one regular file with O_NOFOLLOW, O_NONBLOCK, and st_nlink == 1."""
    src_path = Path(src_path)
    dst_path = Path(dst_path)
    flags = os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK
    fd = os.open(str(src_path), flags)
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode):
            raise ValueError(f"rejected non-regular file: {src_path}")
        if st.st_nlink != 1:
            raise ValueError(f"rejected hardlinked file (st_nlink={st.st_nlink}): {src_path}")
        dst_path.parent.mkdir(parents=True, exist_ok=True)
        total = 0
        with dst_path.open("wb") as out_handle:
            while True:
                chunk = os.read(fd, 1024 * 1024)
                if not chunk:
                    break
                out_handle.write(chunk)
                total += len(chunk)
        os.chmod(dst_path, mode)
        return total
    finally:
        os.close(fd)


def copy_tree_nofollow(
    src_dir: Path,
    dst_dir: Path,
    *,
    ignore_names: tuple[str, ...] = (".git", "__pycache__", ".pytest_cache"),
    ignore_rel_paths: tuple[str, ...] = (),
    preserve_exec: bool = True,
    strict: bool = True,
) -> dict[str, Any]:
    """Snapshot src_dir into a read-only copy using O_NOFOLLOW + fstat + st_nlink == 1."""
    src_dir = Path(src_dir)
    dst_dir = Path(dst_dir)
    if dst_dir.exists():
        raise FileExistsError(f"destination snapshot directory already exists: {dst_dir}")

    ignore_set = set(ignore_names)
    ignore_rel_set = set(ignore_rel_paths)
    rejected: list[dict[str, str]] = []
    files_copied = 0
    dirs_created = 0
    created_dirs: list[Path] = []

    open_dir_flags = os.O_RDONLY | os.O_NOFOLLOW | getattr(os, "O_DIRECTORY", 0)
    open_file_flags = os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK

    def _reject(rel_path: str, reason: str) -> None:
        rejected.append({"path": rel_path, "reason": reason})
        if strict:
            raise ValueError(f"rejected unsafe candidate entry {rel_path!r}: {reason}")

    def _copy_dir_fd(src_fd: int, cur_dst: Path, rel_prefix: str) -> None:
        nonlocal files_copied, dirs_created
        cur_dst.mkdir(mode=0o755, parents=False, exist_ok=False)
        dirs_created += 1
        created_dirs.append(cur_dst)

        for name in sorted(os.listdir(src_fd)):
            if name in ignore_set:
                continue
            rel = f"{rel_prefix}/{name}" if rel_prefix else name
            if rel in ignore_rel_set:
                continue
            try:
                lst = os.lstat(name, dir_fd=src_fd)
            except OSError as exc:
                _reject(rel, f"lstat_error:{exc.errno}")
                continue
            mode = lst.st_mode
            if stat.S_ISLNK(mode):
                _reject(rel, "symlink")
                continue
            if stat.S_ISDIR(mode):
                try:
                    child_fd = os.open(name, open_dir_flags, dir_fd=src_fd)
                except OSError as exc:
                    reason = "symlink_race" if exc.errno in (errno.ELOOP, errno.ENOTDIR) else f"open_dir_error:{exc.errno}"
                    _reject(rel, reason)
                    continue
                try:
                    fst = os.fstat(child_fd)
                    if not stat.S_ISDIR(fst.st_mode):
                        _reject(rel, "non_directory_after_open")
                        continue
                    _copy_dir_fd(child_fd, cur_dst / name, rel)
                finally:
                    os.close(child_fd)
            elif stat.S_ISREG(mode):
                try:
                    child_fd = os.open(name, open_file_flags, dir_fd=src_fd)
                except OSError as exc:
                    reason = "symlink_race" if exc.errno == errno.ELOOP else f"open_file_error:{exc.errno}"
                    _reject(rel, reason)
                    continue
                try:
                    fst = os.fstat(child_fd)
                    if not stat.S_ISREG(fst.st_mode):
                        _reject(rel, "non_regular_after_open")
                        continue
                    if fst.st_nlink != 1:
                        _reject(rel, f"hardlink:{fst.st_nlink}")
                        continue
                    out_path = cur_dst / name
                    with out_path.open("wb") as out_handle:
                        while True:
                            chunk = os.read(child_fd, 1024 * 1024)
                            if not chunk:
                                break
                            out_handle.write(chunk)
                    file_mode = 0o555 if (preserve_exec and (fst.st_mode & 0o111)) else 0o444
                    os.chmod(out_path, file_mode)
                    files_copied += 1
                finally:
                    os.close(child_fd)
            else:
                kind = (
                    "fifo" if stat.S_ISFIFO(mode)
                    else "socket" if stat.S_ISSOCK(mode)
                    else "device" if (stat.S_ISCHR(mode) or stat.S_ISBLK(mode))
                    else "special"
                )
                _reject(rel, kind)

    try:
        root_fd = os.open(str(src_dir), open_dir_flags)
    except OSError as exc:
        raise ValueError(f"cannot open candidate source directory safely ({src_dir}): {exc}") from exc
    try:
        root_st = os.fstat(root_fd)
        if not stat.S_ISDIR(root_st.st_mode):
            raise ValueError(f"candidate source is not a directory: {src_dir}")
        dst_dir.parent.mkdir(parents=True, exist_ok=True)
        _copy_dir_fd(root_fd, dst_dir, "")
    finally:
        os.close(root_fd)

    for d in reversed(created_dirs):
        os.chmod(d, 0o555)

    return {
        "files_copied": files_copied,
        "dirs_created": dirs_created,
        "rejected_entries": rejected,
    }


_LANDLOCK_CREATE_RULESET = 444
_LANDLOCK_ADD_RULE = 445
_LANDLOCK_RESTRICT_SELF = 446
_LANDLOCK_CREATE_RULESET_VERSION = 1
_LANDLOCK_RULE_PATH_BENEATH = 1
_PR_SET_NO_NEW_PRIVS = 38

_LANDLOCK_EXECUTE = 1 << 0
_LANDLOCK_WRITE_FILE = 1 << 1
_LANDLOCK_READ_FILE = 1 << 2
_LANDLOCK_READ_DIR = 1 << 3
_LANDLOCK_REFER = 1 << 13
_LANDLOCK_TRUNCATE = 1 << 14
_LANDLOCK_IOCTL_DEV = 1 << 15
_LANDLOCK_READ = _LANDLOCK_EXECUTE | _LANDLOCK_READ_FILE | _LANDLOCK_READ_DIR
_LANDLOCK_MAKE_REMOVE = sum(1 << bit for bit in range(4, 13))
_LANDLOCK_WRITE = _LANDLOCK_WRITE_FILE | _LANDLOCK_MAKE_REMOVE | _LANDLOCK_REFER | _LANDLOCK_TRUNCATE
_LANDLOCK_FILE_ACCESS = (
    _LANDLOCK_EXECUTE | _LANDLOCK_READ_FILE | _LANDLOCK_WRITE_FILE | _LANDLOCK_TRUNCATE
)


class _LandlockPathBeneath(ctypes.Structure):
    _pack_ = 1
    _fields_ = [("allowed_access", ctypes.c_uint64), ("parent_fd", ctypes.c_int32)]


def _landlock_checked_call(call: Callable[..., int], operation: str, *args: Any) -> int:
    result = call(*args)
    if result == -1:
        error = ctypes.get_errno()
        raise OSError(error, f"{operation}: {os.strerror(error)}")
    return result


def apply_landlock_readonly(
    read_paths: Sequence[str],
    write_paths: Sequence[str],
    *,
    device_ioctl_paths: Sequence[str] = (),
    require: bool = True,
) -> dict[str, Any]:
    """Enforce a Landlock filesystem allowlist with optional CUDA device IOCTL paths."""
    abi = None

    def unavailable(reason: str) -> dict[str, Any]:
        if require:
            raise RuntimeError(f"Landlock unavailable: {reason}")
        return {"supported": abi is not None, "enforced": False, "abi": abi, "reason": reason}

    if sys.platform != "linux" or platform.machine() not in {"x86_64", "aarch64"}:
        return unavailable("requires Linux on x86_64 or aarch64")

    libc = ctypes.CDLL(None, use_errno=True)
    libc.syscall.restype = ctypes.c_long
    try:
        abi = _landlock_checked_call(
            libc.syscall,
            "query Landlock ABI",
            ctypes.c_long(_LANDLOCK_CREATE_RULESET),
            ctypes.c_void_p(),
            ctypes.c_size_t(0),
            ctypes.c_uint(_LANDLOCK_CREATE_RULESET_VERSION),
        )
        if abi < 3:
            return unavailable(f"ABI >= 3 required, got {abi}")

        has_ioctl = abi >= 5
        handled_mask = _LANDLOCK_READ | _LANDLOCK_WRITE | (_LANDLOCK_IOCTL_DEV if has_ioctl else 0)
        handled = ctypes.c_uint64(handled_mask)
        ruleset = _landlock_checked_call(
            libc.syscall,
            "create Landlock ruleset",
            ctypes.c_long(_LANDLOCK_CREATE_RULESET),
            ctypes.byref(handled),
            ctypes.c_size_t(ctypes.sizeof(handled)),
            ctypes.c_uint(0),
        )
        try:
            path_access: dict[str, int] = {}
            for path in read_paths:
                if os.path.exists(path):
                    path_access[path] = path_access.get(path, 0) | _LANDLOCK_READ
            for path in write_paths:
                if os.path.exists(path):
                    path_access[path] = path_access.get(path, 0) | _LANDLOCK_READ | _LANDLOCK_WRITE
            for path in device_ioctl_paths:
                if os.path.exists(path):
                    dev_flags = _LANDLOCK_READ | _LANDLOCK_WRITE_FILE | (_LANDLOCK_IOCTL_DEV if has_ioctl else 0)
                    path_access[path] = path_access.get(path, 0) | dev_flags

            for path, access in path_access.items():
                parent = os.open(path, os.O_PATH | os.O_CLOEXEC)
                try:
                    if not stat.S_ISDIR(os.fstat(parent).st_mode):
                        file_mask = _LANDLOCK_FILE_ACCESS | (_LANDLOCK_IOCTL_DEV if has_ioctl else 0)
                        access &= file_mask
                    rule = _LandlockPathBeneath(access, parent)
                    _landlock_checked_call(
                        libc.syscall,
                        f"add Landlock rule for {path}",
                        ctypes.c_long(_LANDLOCK_ADD_RULE),
                        ctypes.c_int(ruleset),
                        ctypes.c_int(_LANDLOCK_RULE_PATH_BENEATH),
                        ctypes.byref(rule),
                        ctypes.c_uint(0),
                    )
                finally:
                    os.close(parent)

            _landlock_checked_call(
                libc.prctl,
                "set no_new_privs",
                ctypes.c_int(_PR_SET_NO_NEW_PRIVS),
                ctypes.c_ulong(1),
                ctypes.c_ulong(0),
                ctypes.c_ulong(0),
                ctypes.c_ulong(0),
            )
            _landlock_checked_call(
                libc.syscall,
                "enforce Landlock ruleset",
                ctypes.c_long(_LANDLOCK_RESTRICT_SELF),
                ctypes.c_int(ruleset),
                ctypes.c_uint(0),
            )
        finally:
            os.close(ruleset)
    except OSError as exc:
        if exc.errno in {errno.ENOSYS, errno.EOPNOTSUPP, errno.EPERM}:
            return unavailable(str(exc))
        raise
    return {"supported": True, "enforced": True, "abi": abi, "reason": "filesystem ruleset enforced"}
