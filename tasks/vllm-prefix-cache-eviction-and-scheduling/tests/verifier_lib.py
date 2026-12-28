#!/usr/bin/env python3
"""Shared verifier security primitives for non-root Python Harbor tasks.

Defends against shared-verifier threat model attacks:
- Convergent agent-process termination with startup-time-bounded keepalive exemption
  (prevents double-forked / argv-spoofed `sleep infinity` survival).
- O_NOFOLLOW + O_NONBLOCK + fstat root-side candidate tree snapshotting into a
  root-owned read-only directory (prevents symlink/FIFO TOCTOU and avoids calling
  path-based chmod on agent-owned trees).
- Unprivileged observation-only worker execution under setpriv + env -i + python3 -I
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
import selectors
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
ROSETTA_PREFIX = "/run/rosetta/rosetta"
ROSETTA_KEEPALIVE_CMDLINES = {
    (ROSETTA_PREFIX, "/bin/sleep", "sleep", "infinity"),
    (ROSETTA_PREFIX, "/usr/bin/sleep", "sleep", "infinity"),
    (ROSETTA_PREFIX, "/bin/sleep", "/bin/sleep", "infinity"),
    (ROSETTA_PREFIX, "/usr/bin/sleep", "/usr/bin/sleep", "infinity"),
}

_WORKER_BOOTSTRAP = """
import runpy
import sys

worker_script, snapshot_dir, input_path, output_path = sys.argv[1:5]
# Append candidate snapshot AFTER stdlib and root-owned site-packages so
# candidate files cannot shadow top-level dependencies (torch, numpy, ray, etc.).
sys.path.append(snapshot_dir)
sys.argv = [worker_script, "--input", input_path, "--output", output_path]
runpy.run_path(worker_script, run_name="__main__")
""".strip()

_INTERACTIVE_WORKER_BOOTSTRAP = """
import os
import runpy
import sys

worker_script, snapshot_dir = sys.argv[1:3]
# Duplicate real protocol pipes as CLOEXEC fds BEFORE importing candidate code,
# then redirect fd 0 to /dev/null and fd 1 to stderr (fd 2) so candidate reads
# get EOF and candidate prints/printf go to stderr without corrupting JSONL framing.
proto_in_fd = os.dup(0)
proto_out_fd = os.dup(1)
devnull_fd = os.open(os.devnull, os.O_RDONLY)
try:
    os.dup2(devnull_fd, 0)
finally:
    os.close(devnull_fd)
os.dup2(2, 1)

# Append candidate snapshot AFTER stdlib and root-owned site-packages so
# candidate files cannot shadow top-level dependencies (torch, numpy, ray, etc.).
sys.path.append(snapshot_dir)
sys.argv = [
    worker_script,
    "--proto-in-fd",
    str(proto_in_fd),
    "--proto-out-fd",
    str(proto_out_fd),
]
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
    2. cmdline is exactly `sleep infinity` (or `/bin/sleep` / `/usr/bin/sleep`),
       or the matching `/run/rosetta/rosetta` binfmt wrapper when PID 1 itself
       runs under `/run/rosetta/rosetta` (Apple Silicon amd64 emulation)
    3. `/proc/<pid>/stat` starttime is within [pid1_starttime, pid1_starttime + keepalive_max_delta_ticks]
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
    if cmdline in EXEMPT_KEEPALIVE_CMDLINES:
        return True
    if cmdline in ROSETTA_KEEPALIVE_CMDLINES:
        pid1_cmdline = _read_proc_cmdline(proc_root / "1" / "cmdline")
        return bool(pid1_cmdline) and pid1_cmdline[0] == ROSETTA_PREFIX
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
    work_dir: Path | None = None,
    python_bin: str = sys.executable,
    timeout_sec: int = 180,
    unpriv_uid: int = 65534,
    unpriv_gid: int = 65534,
    extra_env: dict[str, str] | None = None,
    use_setpriv: bool | None = None,
    required_keys: tuple[str, ...] = (),
) -> dict[str, Any]:
    """Run an observation-only worker isolated from root privileges and module shadowing.

    The root parent supplies randomized inputs (plus a per-run nonce) and reads
    back raw observations from a dedicated output file verified with O_NOFOLLOW.
    Grading/verdict computation must happen in the caller (root parent), never
    in the unprivileged worker.
    """
    worker_script = Path(worker_script).resolve()
    candidate_snapshot_dir = Path(candidate_snapshot_dir).resolve()
    if not worker_script.is_file():
        raise FileNotFoundError(f"missing worker script: {worker_script}")
    if not candidate_snapshot_dir.is_dir():
        raise FileNotFoundError(f"missing candidate snapshot dir: {candidate_snapshot_dir}")

    running_as_root = os.geteuid() == 0
    if use_setpriv is None:
        use_setpriv = running_as_root

    owned_tmp: tempfile.TemporaryDirectory[str] | None = None
    if work_dir is None:
        owned_tmp = tempfile.TemporaryDirectory(prefix="verifier-worker-")
        staging = Path(owned_tmp.name)
    else:
        staging = Path(work_dir)
        staging.mkdir(parents=True, exist_ok=True)

    try:
        os.chmod(staging, 0o755)
        in_dir = staging / "in"
        out_dir = staging / "out"
        in_dir.mkdir(exist_ok=True)
        out_dir.mkdir(exist_ok=True)
        os.chmod(in_dir, 0o555)

        run_nonce = secrets.token_hex(16)
        payload = {"run_nonce": run_nonce, **input_payload}
        os.chmod(in_dir, 0o755)
        input_path = in_dir / "input.json"
        input_path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
        os.chmod(input_path, 0o444)
        os.chmod(in_dir, 0o555)

        output_path = out_dir / "observations.json"
        if running_as_root and use_setpriv:
            os.chown(out_dir, unpriv_uid, unpriv_gid)
            os.chmod(out_dir, 0o700)
        else:
            os.chmod(out_dir, 0o700)

        clean_env = {
            "PATH": "/usr/local/bin:/usr/bin:/bin",
            "HOME": str(out_dir),
            "TMPDIR": str(out_dir),
            "PYTHONNOUSERSITE": "1",
            "PYTHONDONTWRITEBYTECODE": "1",
        }
        if extra_env:
            clean_env.update(extra_env)

        env_pairs = [f"{k}={v}" for k, v in sorted(clean_env.items())]
        cmd: list[str] = []
        if use_setpriv:
            if shutil.which("setpriv") is None:
                raise RuntimeError("setpriv is required for unprivileged worker isolation")
            cmd.extend([
                "setpriv",
                f"--reuid={unpriv_uid}",
                f"--regid={unpriv_gid}",
                "--clear-groups",
                "--no-new-privs",
            ])
        cmd.extend([
            "env",
            "-i",
            *env_pairs,
            python_bin,
            "-I",
            "-c",
            _WORKER_BOOTSTRAP,
            str(worker_script),
            str(candidate_snapshot_dir),
            str(input_path),
            str(output_path),
        ])

        proc = subprocess.run(
            cmd,
            cwd=str(out_dir),
            text=True,
            capture_output=True,
            timeout=timeout_sec,
            check=False,
        )
        if proc.returncode != 0:
            raise RuntimeError(
                f"observation worker exited with status {proc.returncode}: "
                f"stderr={proc.stderr[-1000:]!r}"
            )

        # Read worker output strictly with O_NOFOLLOW + fstat to prevent symlink tricks.
        try:
            fd = os.open(str(output_path), os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
        except OSError as exc:
            raise RuntimeError(f"missing or unsafe worker observation output: {exc}") from exc
        try:
            st = os.fstat(fd)
            if not stat.S_ISREG(st.st_mode) or st.st_size == 0:
                raise RuntimeError("worker observation output is not a non-empty regular file")
            raw_bytes = b""
            while True:
                chunk = os.read(fd, 1024 * 1024)
                if not chunk:
                    break
                raw_bytes += chunk
        finally:
            os.close(fd)

        observations = json.loads(raw_bytes.decode("utf-8"))
        if not isinstance(observations, dict):
            raise RuntimeError("worker observation output must be a JSON object")
        if "run_nonce" in observations and observations["run_nonce"] != run_nonce:
            raise RuntimeError("worker observation run_nonce mismatch")
        missing = [k for k in required_keys if k not in observations]
        if missing:
            raise RuntimeError(f"worker observation output missing required keys: {missing}")

        return {
            "returncode": proc.returncode,
            "run_nonce": run_nonce,
            "observations": observations,
            "stdout": proc.stdout,
            "stderr": proc.stderr,
        }
    finally:
        if owned_tmp is not None:
            # Restore writable perms on staging dirs before cleanup.
            for root, dirs, _files in os.walk(staging, topdown=True):
                try:
                    os.chmod(root, 0o700)
                except OSError:
                    pass
                for d in dirs:
                    try:
                        os.chmod(Path(root) / d, 0o700)
                    except OSError:
                        pass
            owned_tmp.cleanup()


class InteractiveWorkerSession:
    """Isolated unprivileged worker driven via strict step-by-step JSONL pipes.

    Holds zero input/output files containing future workload data or nonces on
    disk; candidate code never sees step t+1 arrivals until step t is received
    and validated by the trusted root parent. Any candidate stdout/printf output
    is redirected to stderr before candidate code is imported.
    """

    MAX_LINE_BYTES = 64 * 1024 * 1024

    def __init__(
        self,
        worker_script: Path,
        candidate_snapshot_dir: Path,
        *,
        work_dir: Path | None = None,
        python_bin: str = sys.executable,
        unpriv_uid: int = 65534,
        unpriv_gid: int = 65534,
        extra_env: dict[str, str] | None = None,
        use_setpriv: bool | None = None,
        default_timeout_sec: float = 120.0,
    ) -> None:
        self.worker_script = Path(worker_script).resolve()
        self.candidate_snapshot_dir = Path(candidate_snapshot_dir).resolve()
        if not self.worker_script.is_file():
            raise FileNotFoundError(f"missing worker script: {self.worker_script}")
        if not self.candidate_snapshot_dir.is_dir():
            raise FileNotFoundError(
                f"missing candidate snapshot dir: {self.candidate_snapshot_dir}"
            )
        self.python_bin = python_bin
        self.unpriv_uid = unpriv_uid
        self.unpriv_gid = unpriv_gid
        self.extra_env = dict(extra_env or {})
        running_as_root = os.geteuid() == 0
        self.use_setpriv = running_as_root if use_setpriv is None else use_setpriv
        self.default_timeout_sec = float(default_timeout_sec)
        self._work_dir = work_dir
        self._owned_tmp: tempfile.TemporaryDirectory[str] | None = None
        self._staging: Path | None = None
        self._proc: subprocess.Popen[bytes] | None = None
        self._rx_buf = bytearray()
        self._selector: selectors.BaseSelector | None = None

    def __enter__(self) -> "InteractiveWorkerSession":
        running_as_root = os.geteuid() == 0
        if self._work_dir is None:
            self._owned_tmp = tempfile.TemporaryDirectory(prefix="verifier-iworker-")
            self._staging = Path(self._owned_tmp.name)
        else:
            self._staging = Path(self._work_dir)
            self._staging.mkdir(parents=True, exist_ok=True)

        os.chmod(self._staging, 0o755)
        out_dir = self._staging / "home"
        out_dir.mkdir(exist_ok=True)
        if running_as_root and self.use_setpriv:
            os.chown(out_dir, self.unpriv_uid, self.unpriv_gid)
        os.chmod(out_dir, 0o700)

        clean_env = {
            "PATH": "/usr/local/bin:/usr/bin:/bin",
            "HOME": str(out_dir),
            "TMPDIR": str(out_dir),
            "PYTHONNOUSERSITE": "1",
            "PYTHONDONTWRITEBYTECODE": "1",
        }
        clean_env.update(self.extra_env)
        env_pairs = [f"{k}={v}" for k, v in sorted(clean_env.items())]

        cmd: list[str] = []
        if self.use_setpriv:
            if shutil.which("setpriv") is None:
                raise RuntimeError("setpriv is required for unprivileged worker isolation")
            cmd.extend([
                "setpriv",
                f"--reuid={self.unpriv_uid}",
                f"--regid={self.unpriv_gid}",
                "--clear-groups",
                "--no-new-privs",
            ])
        cmd.extend([
            "env",
            "-i",
            *env_pairs,
            self.python_bin,
            "-I",
            "-c",
            _INTERACTIVE_WORKER_BOOTSTRAP,
            str(self.worker_script),
            str(self.candidate_snapshot_dir),
        ])

        self._proc = subprocess.Popen(
            cmd,
            cwd=str(out_dir),
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            bufsize=0,
        )
        assert self._proc.stdout is not None
        os.set_blocking(self._proc.stdout.fileno(), False)
        self._selector = selectors.DefaultSelector()
        self._selector.register(self._proc.stdout, selectors.EVENT_READ)
        return self

    def send_json(self, message: dict[str, Any]) -> None:
        if self._proc is None or self._proc.stdin is None:
            raise RuntimeError("interactive worker session is not open")
        data = (json.dumps(message, ensure_ascii=False, separators=(",", ":")) + "\n").encode(
            "utf-8"
        )
        try:
            view = memoryview(data)
            written = 0
            while written < len(data):
                n = self._proc.stdin.write(view[written:])
                if n is None or n <= 0:
                    raise BrokenPipeError("worker stdin closed")
                written += n
            self._proc.stdin.flush()
        except OSError as exc:
            rc = self._proc.poll()
            raise RuntimeError(
                f"failed writing to interactive worker (rc={rc}): {exc}"
            ) from exc

    def recv_json(self, *, timeout_sec: float | None = None) -> dict[str, Any]:
        if self._proc is None or self._proc.stdout is None or self._selector is None:
            raise RuntimeError("interactive worker session is not open")
        timeout = self.default_timeout_sec if timeout_sec is None else float(timeout_sec)
        deadline = time.monotonic() + timeout

        while True:
            nl_idx = self._rx_buf.find(b"\n")
            if nl_idx != -1:
                raw_line = bytes(self._rx_buf[:nl_idx])
                del self._rx_buf[: nl_idx + 1]
                if not raw_line.strip():
                    raise RuntimeError("interactive worker emitted empty protocol line")
                try:
                    msg = json.loads(raw_line.decode("utf-8"))
                except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                    raise RuntimeError(
                        f"interactive worker emitted malformed JSONL: {exc}"
                    ) from exc
                if not isinstance(msg, dict):
                    raise RuntimeError("interactive worker JSONL message must be an object")
                return msg

            if len(self._rx_buf) > self.MAX_LINE_BYTES:
                raise RuntimeError("interactive worker exceeded max protocol line size")

            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError(
                    f"interactive worker timed out after {timeout:.1f}s waiting for response"
                )
            events = self._selector.select(timeout=remaining)
            if not events:
                continue
            try:
                chunk = os.read(self._proc.stdout.fileno(), 65536)
            except BlockingIOError:
                continue
            if not chunk:
                rc = self._proc.poll()
                if rc is None:
                    try:
                        rc = self._proc.wait(timeout=1.0)
                    except subprocess.TimeoutExpired:
                        rc = None
                stderr_tail = self._drain_stderr_tail()
                raise RuntimeError(
                    f"interactive worker closed protocol pipe unexpectedly (rc={rc}): "
                    f"stderr={stderr_tail!r}"
                )
            self._rx_buf.extend(chunk)

    def _drain_stderr_tail(self, max_bytes: int = 1000) -> str:
        if self._proc is None or self._proc.stderr is None:
            return ""
        try:
            fd = self._proc.stderr.fileno()
            os.set_blocking(fd, False)
            chunks: list[bytes] = []
            while True:
                try:
                    data = os.read(fd, 65536)
                except BlockingIOError:
                    break
                if not data:
                    break
                chunks.append(data)
            return b"".join(chunks)[-max_bytes:].decode("utf-8", errors="replace")
        except OSError:
            return ""

    def wait_exit(self, timeout_sec: float = 5.0) -> int:
        if self._proc is None:
            return 0
        if self._proc.stdin is not None and not self._proc.stdin.closed:
            try:
                self._proc.stdin.close()
            except OSError:
                pass
        return self._proc.wait(timeout=timeout_sec)

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        if self._selector is not None:
            try:
                self._selector.close()
            except OSError:
                pass
            self._selector = None
        if self._proc is not None:
            for stream in (self._proc.stdin, self._proc.stdout, self._proc.stderr):
                if stream is not None and not stream.closed:
                    try:
                        stream.close()
                    except OSError:
                        pass
            if self._proc.poll() is None:
                try:
                    self._proc.terminate()
                    self._proc.wait(timeout=2.0)
                except (OSError, subprocess.TimeoutExpired):
                    try:
                        self._proc.kill()
                        self._proc.wait(timeout=2.0)
                    except (OSError, subprocess.TimeoutExpired):
                        pass
            self._proc = None
        if self._owned_tmp is not None and self._staging is not None:
            for root, dirs, _files in os.walk(self._staging, topdown=True):
                try:
                    os.chmod(root, 0o700)
                except OSError:
                    pass
                for d in dirs:
                    try:
                        os.chmod(Path(root) / d, 0o700)
                    except OSError:
                        pass
            self._owned_tmp.cleanup()
            self._owned_tmp = None
            self._staging = None


def sanitize_verifier_log_dir(log_dir: Path) -> None:
    """Secure the Harbor log directory and discard any prior rewards."""
    log_dir.mkdir(exist_ok=True)
    directory = os.open(log_dir, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        # Secure the directory before cleaning up names in it.
        os.fchown(directory, 0, 0)
        os.fchmod(directory, 0o755)
        for name in ("reward.json", "reward.txt"):
            try:
                os.unlink(name, dir_fd=directory)
            except FileNotFoundError:
                pass
            except IsADirectoryError as exc:
                raise RuntimeError(f"unexpected directory at {log_dir / name}") from exc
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
