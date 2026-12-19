#!/usr/bin/env python3
"""Shared verifier security primitives for non-root Python Harbor tasks.

Defends against shared-verifier threat model attacks:
- Convergent agent-process termination with startup-time-bounded keepalive exemption
  (prevents double-forked / argv-spoofed `sleep infinity` survival).
- O_NOFOLLOW + O_NONBLOCK + fstat root-side candidate tree snapshotting into a
  root-owned read-only directory (prevents symlink/FIFO TOCTOU and avoids calling
  path-based chmod on agent-owned trees).
- Unprivileged observation-only worker execution under setpriv + env -i + python3 -I -S
  with candidate snapshot appended AFTER stdlib and root-owned site-packages
  (prevents module shadowing and keeps all grading/verdicts in the trusted root parent).
- Atomic fail-closed binary 0/1 reward writing.
"""

from __future__ import annotations

from contextlib import ExitStack
import ctypes
import errno
import json
import os
from pathlib import Path
import platform
import secrets
import select
import shutil
import signal
import stat
import subprocess
import sys
import tempfile
import time
from typing import Any, Callable, Sequence

EXEMPT_KEEPALIVE_CMDLINES = {
    ("sleep", "infinity"),
    ("/bin/sleep", "infinity"),
    ("/usr/bin/sleep", "infinity"),
}

_WORKER_BOOTSTRAP = """
import os
import runpy
import sys
import sysconfig

worker_script, snapshot_dir, input_path, output_fd = sys.argv[1:5]
os.set_inheritable(int(output_fd), False)
# Append candidate snapshot AFTER stdlib and root-owned site-packages so
# candidate files cannot shadow top-level dependencies (torch, numpy, ray, etc.).
paths = sysconfig.get_paths()
site_paths = tuple(dict.fromkeys((paths["purelib"], paths["platlib"])))
sys.path.extend((*site_paths, snapshot_dir))
# Ray starts subprocesses with -S and uses PYTHONPATH for their installed packages.
os.environ["PYTHONPATH"] = os.pathsep.join(site_paths)
os.environ["PYTHONNOUSERSITE"] = "1"
sys.argv = [worker_script, "--input", input_path, "--output-fd", output_fd]
runpy.run_path(worker_script, run_name="__main__")
""".strip()


def _parse_proc_stat(stat_text: str) -> tuple[str, int, int] | None:
    """Parse (state, ppid, starttime_ticks) from /proc/<pid>/stat safely."""
    rparen = stat_text.rfind(")")
    if rparen == -1:
        return None
    fields = stat_text[rparen + 2 :].split()
    # After '(comm) ', field index 0 is state (field 3), index 1 is ppid (field 4),
    # and index 19 is starttime (field 22).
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
    """Return True only if pid is PID 1's verified container-startup keepalive child.

    Requires:
    1. ppid == 1
    2. cmdline is exactly `sleep infinity` (or `/bin/sleep` / `/usr/bin/sleep`)
    3. Start time is within the container startup window.
    4. The process executable resolves to the system sleep binary.
    """
    if pid1_starttime is None:
        return False
    parsed = _read_proc_stat(proc_root / str(pid) / "stat")
    if parsed is None:
        return False
    _, ppid, starttime = parsed
    if ppid != 1:
        return False
    delta = starttime - pid1_starttime
    if delta < 0 or delta > keepalive_max_delta_ticks:
        return False
    cmdline = _read_proc_cmdline(proc_root / str(pid) / "cmdline")
    if cmdline not in EXEMPT_KEEPALIVE_CMDLINES:
        return False
    proc_dir = proc_root / str(pid)
    executable = proc_dir / "exe"
    try:
        sleep_executable = Path("/usr/bin/sleep").resolve(strict=True)
        try:
            return executable.resolve(strict=True) == sleep_executable
        except PermissionError:
            # Container root may lack permission to inspect another UID's exe.
            owner = proc_dir.stat()
            result = subprocess.run(
                [
                    "/usr/bin/setpriv", f"--reuid={owner.st_uid}",
                    f"--regid={owner.st_gid}", "--clear-groups", "--no-new-privs",
                    "/usr/bin/readlink", "-f", str(executable),
                ],
                capture_output=True,
                text=True,
                timeout=2,
                check=False,
            )
            return result.returncode == 0 and result.stdout.strip() == str(sleep_executable)
    except (OSError, subprocess.TimeoutExpired):
        return False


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
    """Convergently SIGKILL every live non-exempt process owned by agent_uid.

    Loops until TWO consecutive full scans observe zero non-exempt agent_uid
    processes. Raises RuntimeError if convergence is not reached within max_rounds.
    """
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


def copy_tree_nofollow(
    src_dir: Path,
    dst_dir: Path,
    *,
    ignore_names: tuple[str, ...] = (".git", "__pycache__", ".pytest_cache"),
    strict: bool = False,
) -> dict[str, Any]:
    """Safely snapshot src_dir into a read-only copy at dst_dir using O_NOFOLLOW + fstat.

    Never follows symlinks, never blocks on FIFOs (uses O_NONBLOCK), never calls
    chmod/chown on src_dir, and marks all copied files 0444 and directories 0555.
    """
    src_dir = Path(src_dir)
    dst_dir = Path(dst_dir)
    if dst_dir.exists():
        raise FileExistsError(f"destination snapshot directory already exists: {dst_dir}")

    ignore_set = set(ignore_names)
    rejected: list[dict[str, str]] = []
    files_copied = 0
    dirs_created = 0
    created_dirs: list[Path] = []

    open_dir_flags = os.O_RDONLY | os.O_NOFOLLOW | getattr(os, "O_DIRECTORY", 0)
    open_file_flags = os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK

    def _reject(rel_path: str, reason: str) -> None:
        entry = {"path": rel_path, "reason": reason}
        rejected.append(entry)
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
                    out_path = cur_dst / name
                    with out_path.open("wb") as out_handle:
                        while True:
                            chunk = os.read(child_fd, 1024 * 1024)
                            if not chunk:
                                break
                            out_handle.write(chunk)
                    os.chmod(out_path, 0o444)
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

    # Lock down snapshot directories bottom-up so read-only perms apply everywhere in dst_dir.
    for d in reversed(created_dirs):
        os.chmod(d, 0o555)

    return {
        "files_copied": files_copied,
        "dirs_created": dirs_created,
        "rejected_entries": rejected,
    }


def run_unprivileged_observation_worker(
    worker_script: Path,
    candidate_snapshot_dir: Path,
    input_payload: dict[str, Any],
    *,
    python_bin: str = sys.executable,
    timeout_sec: int = 180,
    unpriv_uid: int = 65534,
    unpriv_gid: int = 65534,
    extra_env: dict[str, str] | None = None,
    required_keys: tuple[str, ...] = (),
) -> dict[str, Any]:
    """Read bounded observations from a private pipe and validate their nonce."""
    worker_script = Path(worker_script).resolve(strict=True)
    candidate_snapshot_dir = Path(candidate_snapshot_dir).resolve(strict=True)
    run_nonce = secrets.token_hex(16)
    payload = {**input_payload, "run_nonce": run_nonce}
    with tempfile.TemporaryDirectory(prefix="verifier-worker-") as directory:
        staging = Path(directory)
        staging.chmod(0o755)
        input_path = staging / "input.json"
        input_path.write_text(json.dumps(payload), encoding="utf-8")
        input_path.chmod(0o444)
        cache_dir = staging / "cache"
        cache_dir.mkdir(mode=0o700)
        cache_dir.chmod(0o700)

        cmd = []
        if os.geteuid() == 0:
            os.chown(cache_dir, unpriv_uid, unpriv_gid)
            cmd.extend([
                "setpriv",
                f"--reuid={unpriv_uid}",
                f"--regid={unpriv_gid}",
                "--clear-groups",
                "--no-new-privs",
            ])
        clean_env = {
            "PATH": "/usr/local/bin:/usr/bin:/bin",
            "HOME": str(cache_dir),
            "TMPDIR": str(cache_dir),
            "XDG_CACHE_HOME": str(cache_dir),
            **(extra_env or {}),
        }
        cmd.extend([
            "env", "-i",
            *(f"{key}={value}" for key, value in clean_env.items()),
            python_bin, "-I", "-S", "-B", "-c", _WORKER_BOOTSTRAP,
            str(worker_script), str(candidate_snapshot_dir), str(input_path),
        ])
        read_fd, write_fd = os.pipe()
        try:
            try:
                proc = subprocess.Popen(
                    [*cmd, str(write_fd)],
                    cwd=cache_dir,
                    stdin=subprocess.DEVNULL,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                    pass_fds=(write_fd,),
                    start_new_session=True,
                )
            finally:
                os.close(write_fd)

            deadline = time.monotonic() + timeout_sec
            output = bytearray()
            try:
                while True:
                    remaining = deadline - time.monotonic()
                    if remaining <= 0 or not select.select([read_fd], [], [], remaining)[0]:
                        raise TimeoutError("worker observation timed out")
                    chunk = os.read(read_fd, 65536)
                    if not chunk:
                        break
                    output.extend(chunk)
                    if len(output) > 2 * 1024 * 1024:
                        raise RuntimeError("worker observation exceeds 2 MiB")
                returncode = proc.wait(timeout=max(0, deadline - time.monotonic()))
            finally:
                try:
                    os.killpg(proc.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                proc.wait()
                if os.geteuid() == 0:
                    terminate_agent_processes(unpriv_uid)
        finally:
            os.close(read_fd)
        if returncode != 0:
            raise RuntimeError(f"observation worker exited with status {returncode}")
        if not output:
            raise RuntimeError("missing worker observation on the result pipe")

    observations = json.loads(output)
    if not isinstance(observations, dict):
        raise RuntimeError("worker observation must be a JSON object")
    if observations.get("run_nonce") != run_nonce:
        raise RuntimeError("worker observation run_nonce mismatch")
    missing = [key for key in required_keys if key not in observations]
    if missing:
        raise RuntimeError(f"worker observation missing required keys: {missing}")
    return {"observations": observations}


def sanitize_verifier_log_dir(
    log_dir: Path, *, additional_names: tuple[str, ...] = ()
) -> None:
    """Secure the log directory and quarantine stale entries before scoring."""
    log_dir.mkdir(exist_ok=True)
    directory = os.open(log_dir, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        os.fchown(directory, 0, 0)
        os.fchmod(directory, 0o755)
        with tempfile.TemporaryDirectory(prefix=".prior-", dir=log_dir) as quarantine:
            for name in ("reward.json", "reward.txt", *additional_names):
                try:
                    os.rename(name, str(Path(quarantine) / name), src_dir_fd=directory)
                except FileNotFoundError:
                    pass
    finally:
        os.close(directory)


def write_reward_atomic(reward_path: Path, value: int, *, also_write_json: bool = True) -> None:
    """Publish a binary reward, replacing each file atomically in its directory."""
    if type(value) is not int or value not in (0, 1):
        raise ValueError(f"reward must be integer 0 or 1, got {value!r}")
    target = Path(reward_path)
    json_target = target.with_name("reward.json")
    if also_write_json and target == json_target:
        raise ValueError("text reward path must differ from reward.json")
    target.parent.mkdir(parents=True, exist_ok=True)
    payloads = [(target, f"{value}\n")]
    if also_write_json:
        payloads.append((json_target, json.dumps({"reward": value}) + "\n"))
    with ExitStack() as cleanup:
        prepared = []
        for path, payload in payloads:
            fd, tmp_name = tempfile.mkstemp(prefix=".reward.", dir=target.parent)
            cleanup.callback(Path(tmp_name).unlink, missing_ok=True)
            with os.fdopen(fd, "w", encoding="utf-8") as handle:
                handle.write(payload)
                handle.flush()
                os.fchmod(handle.fileno(), 0o644)
                os.fsync(handle.fileno())
            prepared.append((tmp_name, path))
        # Harbor prefers JSON. Publish it last, after the text file is ready.
        # replace acts on the destination entry itself, including symlinks.
        for tmp_name, path in prepared:
            os.replace(tmp_name, path)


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
_LANDLOCK_FILE_ACCESS = _LANDLOCK_EXECUTE | _LANDLOCK_READ_FILE | _LANDLOCK_WRITE_FILE | _LANDLOCK_TRUNCATE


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
    require: bool = False,
) -> dict[str, Any]:
    """Apply a filesystem allowlist from a single-threaded worker bootstrap.

    Call before importing candidate code, starting threads or opening files for
    the candidate. Read paths allow reads and execution. Write paths also allow
    file changes. The policy is inherited by descendants and cannot revoke
    access through already-open descriptors.
    """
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
            libc.syscall, "query Landlock ABI", ctypes.c_long(_LANDLOCK_CREATE_RULESET),
            ctypes.c_void_p(), ctypes.c_size_t(0), ctypes.c_uint(_LANDLOCK_CREATE_RULESET_VERSION),
        )
        if abi < 3:
            return unavailable("ABI 3 is required to restrict file truncation")

        # Newer kernels can also deny device ioctls on newly opened files.
        handled = ctypes.c_uint64(_LANDLOCK_READ | _LANDLOCK_WRITE | (_LANDLOCK_IOCTL_DEV if abi >= 5 else 0))
        ruleset = _landlock_checked_call(
            libc.syscall, "create Landlock ruleset", ctypes.c_long(_LANDLOCK_CREATE_RULESET),
            ctypes.byref(handled), ctypes.c_size_t(ctypes.sizeof(handled)), ctypes.c_uint(0),
        )
        try:
            path_access = dict.fromkeys(read_paths, _LANDLOCK_READ)
            path_access.update(dict.fromkeys(write_paths, _LANDLOCK_READ | _LANDLOCK_WRITE))
            for path, access in path_access.items():
                parent = os.open(path, os.O_PATH | os.O_CLOEXEC)
                try:
                    if not stat.S_ISDIR(os.fstat(parent).st_mode):
                        access &= _LANDLOCK_FILE_ACCESS
                    rule = _LandlockPathBeneath(access, parent)
                    _landlock_checked_call(
                        libc.syscall, "add Landlock path rule", ctypes.c_long(_LANDLOCK_ADD_RULE),
                        ctypes.c_int(ruleset), ctypes.c_int(_LANDLOCK_RULE_PATH_BENEATH),
                        ctypes.byref(rule), ctypes.c_uint(0),
                    )
                finally:
                    os.close(parent)

            _landlock_checked_call(libc.prctl, "set no_new_privs", ctypes.c_int(_PR_SET_NO_NEW_PRIVS),
                                   *(ctypes.c_ulong(value) for value in (1, 0, 0, 0)))
            _landlock_checked_call(
                libc.syscall, "enforce Landlock ruleset", ctypes.c_long(_LANDLOCK_RESTRICT_SELF),
                ctypes.c_int(ruleset), ctypes.c_uint(0),
            )
        finally:
            os.close(ruleset)
    except OSError as exc:
        if exc.errno in {errno.ENOSYS, errno.EOPNOTSUPP, errno.EPERM}:
            return unavailable(str(exc))
        raise
    return {"supported": True, "enforced": True, "abi": abi, "reason": "filesystem ruleset enforced"}
