#!/usr/bin/env python3
"""Commit-then-reveal, O_CLOEXEC framed pipe, memfd, and closure-sealed IPC harness.

Hardened Verify v2 parent-child transport primitives:
- `create_cloexec_pipe`: creates unidirectional pipes with `O_CLOEXEC` on both
  ends so unrelated parent file descriptors never leak across `execve`.
- `send_framed_message` / `recv_framed_message`: length-prefixed (`!I` uint32
  header + UTF-8 JSON payload) framing with strict `max_bytes` caps and
  non-blocking `selectors` timeout enforcement.
- `SealedMemfdBuffer`: parent-owned `os.memfd_create(..., MFD_CLOEXEC |
  MFD_ALLOW_SEALING)` buffer supporting `F_SEAL_WRITE | F_SEAL_SHRINK |
  F_SEAL_GROW | F_SEAL_SEAL` so input tensors/blobs are cryptographically
  immutable before the worker reads them.
- `CLOSURE_SEALED_BOOTSTRAP`: worker bootstrap that captures trusted stdlib
  references and pipe FDs inside a private closure and scrubs `__main__.__dict__`
  before importing untrusted candidate code (preventing `__main__` namespace
  inspection or bootstrap variable tampering).
- `CommitThenRevealSession` & `compute_commitment_digest`: round-by-round
  parent-driven protocol where round `i+1` inputs are revealed ONLY after
  round `i` returns a matching SHA-256 commitment digest bound to `run_nonce`
  and `round_nonce`, defeating frame-lookahead and deferred-computation gaming.
"""

from __future__ import annotations

from dataclasses import dataclass
import errno
import fcntl
import hashlib
import json
import os
from pathlib import Path
import secrets
import selectors
import shutil
import signal
import stat
import struct
import subprocess
import sys
import tempfile
import time
from typing import Any

DEFAULT_MAX_FRAME_BYTES = 16 * 1024 * 1024
_HEADER_STRUCT = struct.Struct("!I")

# Linux memfd seal flags (defined explicitly for portability across Python builds).
_F_ADD_SEALS = getattr(fcntl, "F_ADD_SEALS", 1033)
_F_GET_SEALS = getattr(fcntl, "F_GET_SEALS", 1034)
_F_SEAL_SEAL = getattr(fcntl, "F_SEAL_SEAL", 0x0001)
_F_SEAL_SHRINK = getattr(fcntl, "F_SEAL_SHRINK", 0x0002)
_F_SEAL_GROW = getattr(fcntl, "F_SEAL_GROW", 0x0004)
_F_SEAL_WRITE = getattr(fcntl, "F_SEAL_WRITE", 0x0008)
_READONLY_SEALS = _F_SEAL_SHRINK | _F_SEAL_GROW | _F_SEAL_WRITE | _F_SEAL_SEAL


class IpcHarnessError(RuntimeError):
    """Raised when IPC framing, sealing, or commit-then-reveal fails closed."""


# Closure-sealed worker bootstrap: captures all trusted handles inside a closure
# and scrubs `__main__.__dict__` before candidate code can execute.
CLOSURE_SEALED_BOOTSTRAP = """
def _bootstrap_sealed():
    import os as _os
    import runpy as _runpy
    import sys as _sys

    _worker_script, _snapshot_dir, _cmd_fd_s, _obs_fd_s = _sys.argv[1:5]
    _extra_args = list(_sys.argv[5:])

    # Scrub __main__.__dict__ so untrusted candidate code cannot inspect
    # bootstrap helpers, globals, or residual arguments.
    _main_mod = _sys.modules.get("__main__")
    if _main_mod is not None:
        _keep = {"__name__", "__builtins__", "__package__", "__loader__", "__spec__"}
        for _k in list(_main_mod.__dict__.keys()):
            if _k not in _keep:
                _main_mod.__dict__.pop(_k, None)

    # Append candidate snapshot AFTER stdlib and root site-packages so candidate
    # files cannot shadow top-level dependencies.
    _sys.path.append(_snapshot_dir)
    _sys.argv = [
        _worker_script,
        "--cmd-fd",
        _cmd_fd_s,
        "--obs-fd",
        _obs_fd_s,
        *_extra_args,
    ]
    _runpy.run_path(_worker_script, run_name="__main__")

_bootstrap_sealed()
""".strip()


def create_cloexec_pipe() -> tuple[int, int]:
    """Create a unidirectional `(read_fd, write_fd)` pipe with `O_CLOEXEC` on both ends."""
    if hasattr(os, "pipe2") and hasattr(os, "O_CLOEXEC"):
        return os.pipe2(os.O_CLOEXEC)
    read_fd, write_fd = os.pipe()
    try:
        os.set_inheritable(read_fd, False)
        os.set_inheritable(write_fd, False)
    except Exception:
        os.close(read_fd)
        os.close(write_fd)
        raise
    return read_fd, write_fd


def canonical_json_bytes(payload: dict[str, Any]) -> bytes:
    """Serialize a dict deterministically to UTF-8 JSON bytes (NaN/Inf forbidden)."""
    if not isinstance(payload, dict):
        raise ValueError("framed IPC payload must be a JSON object")
    return json.dumps(
        payload,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
        ensure_ascii=False,
    ).encode("utf-8")


def compute_commitment_digest(
    observation: dict[str, Any],
    *,
    run_nonce: str,
    round_nonce: str,
) -> str:
    """Compute SHA-256 commit-then-reveal digest bound to `(run_nonce, round_nonce)`."""
    if not isinstance(run_nonce, str) or not run_nonce:
        raise ValueError("run_nonce must be a non-empty string")
    if not isinstance(round_nonce, str) or not round_nonce:
        raise ValueError("round_nonce must be a non-empty string")
    h = hashlib.sha256()
    h.update(run_nonce.encode("utf-8"))
    h.update(b"\x00")
    h.update(round_nonce.encode("utf-8"))
    h.update(b"\x00")
    h.update(canonical_json_bytes(observation))
    return h.hexdigest()


def _write_exact(fd: int, data: bytes, *, timeout_sec: float | None = None) -> None:
    view = memoryview(data)
    written = 0
    deadline = None if timeout_sec is None else time.monotonic() + timeout_sec
    sel: selectors.BaseSelector | None = None
    try:
        while written < len(data):
            try:
                n = os.write(fd, view[written:])
                if n <= 0:
                    raise IpcHarnessError("short write on framed IPC pipe")
                written += n
            except BlockingIOError:
                if deadline is not None:
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        raise TimeoutError("timed out writing framed IPC message")
                else:
                    remaining = 0.25
                if sel is None:
                    sel = selectors.DefaultSelector()
                    sel.register(fd, selectors.EVENT_WRITE)
                sel.select(timeout=min(remaining, 0.25))
            except InterruptedError:
                continue
    finally:
        if sel is not None:
            sel.close()


def _read_exact(fd: int, size: int, *, timeout_sec: float | None = None) -> bytes:
    if size == 0:
        return b""
    chunks: list[bytes] = []
    received = 0
    deadline = None if timeout_sec is None else time.monotonic() + timeout_sec
    sel: selectors.BaseSelector | None = None
    try:
        while received < size:
            try:
                chunk = os.read(fd, size - received)
                if not chunk:
                    raise EOFError(
                        f"unexpected EOF on framed IPC pipe (received {received}/{size} bytes)"
                    )
                chunks.append(chunk)
                received += len(chunk)
            except BlockingIOError:
                if deadline is not None:
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        raise TimeoutError("timed out reading framed IPC message")
                else:
                    remaining = 0.25
                if sel is None:
                    sel = selectors.DefaultSelector()
                    sel.register(fd, selectors.EVENT_READ)
                if not sel.select(timeout=min(remaining, 0.25)):
                    if deadline is not None and time.monotonic() >= deadline:
                        raise TimeoutError("timed out reading framed IPC message")
            except InterruptedError:
                continue
    finally:
        if sel is not None:
            sel.close()
    return b"".join(chunks)


def send_framed_message(
    fd: int,
    payload: dict[str, Any],
    *,
    max_bytes: int = DEFAULT_MAX_FRAME_BYTES,
    timeout_sec: float | None = None,
) -> None:
    """Write a length-prefixed UTF-8 JSON frame to `fd`."""
    if max_bytes <= 0:
        raise ValueError("max_bytes must be > 0")
    encoded = canonical_json_bytes(payload)
    if len(encoded) > max_bytes:
        raise IpcHarnessError(
            f"outgoing IPC frame size {len(encoded)} exceeds max_bytes={max_bytes}"
        )
    frame = _HEADER_STRUCT.pack(len(encoded)) + encoded
    _write_exact(fd, frame, timeout_sec=timeout_sec)


def recv_framed_message(
    fd: int,
    *,
    max_bytes: int = DEFAULT_MAX_FRAME_BYTES,
    timeout_sec: float | None = None,
) -> dict[str, Any]:
    """Read and decode one length-prefixed UTF-8 JSON frame from `fd`."""
    if max_bytes <= 0:
        raise ValueError("max_bytes must be > 0")
    header = _read_exact(fd, _HEADER_STRUCT.size, timeout_sec=timeout_sec)
    (length,) = _HEADER_STRUCT.unpack(header)
    if length == 0:
        raise IpcHarnessError("empty IPC frame rejected")
    if length > max_bytes:
        raise IpcHarnessError(
            f"incoming IPC frame size {length} exceeds max_bytes={max_bytes}"
        )
    raw = _read_exact(fd, length, timeout_sec=timeout_sec)
    try:
        decoded = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise IpcHarnessError(f"malformed JSON in IPC frame: {exc}") from exc
    if not isinstance(decoded, dict):
        raise IpcHarnessError("IPC frame payload must be a JSON object")
    return decoded


class SealedMemfdBuffer:
    """Parent-owned `memfd_create` shared buffer with optional read-only sealing.

    Uses `MFD_CLOEXEC | MFD_ALLOW_SEALING` on Linux so inputs can be sealed with
    `F_SEAL_WRITE | F_SEAL_SHRINK | F_SEAL_GROW | F_SEAL_SEAL` before sharing
    the descriptor with an unprivileged worker via `pass_fds`.
    """

    def __init__(self, name: str = "verify_v2_buf", *, allow_sealing: bool = True) -> None:
        self._name = name
        self._sealed = False
        self._is_memfd = False
        self._fd = -1

        memfd_create = getattr(os, "memfd_create", None)
        if memfd_create is not None:
            flags = getattr(os, "MFD_CLOEXEC", 0)
            if allow_sealing:
                flags |= getattr(os, "MFD_ALLOW_SEALING", 0)
            try:
                self._fd = memfd_create(name, flags)
                self._is_memfd = True
            except OSError:
                self._fd = -1

        if self._fd < 0:
            # Portable fallback for kernels without memfd_create.
            tmp = tempfile.TemporaryFile(prefix=f"{name}-")
            try:
                dup_fd = os.dup(tmp.fileno())
                os.set_inheritable(dup_fd, False)
                self._fd = dup_fd
            finally:
                tmp.close()

    @property
    def fd(self) -> int:
        if self._fd < 0:
            raise IpcHarnessError("SealedMemfdBuffer is closed")
        return self._fd

    @property
    def is_memfd(self) -> bool:
        return self._is_memfd

    @property
    def is_sealed(self) -> bool:
        return self._sealed

    def fileno(self) -> int:
        return self.fd

    def write_bytes(self, data: bytes) -> int:
        """Overwrite buffer contents from offset 0 and rewind."""
        if self._sealed:
            raise IpcHarnessError("cannot write to a sealed SealedMemfdBuffer")
        os.lseek(self.fd, 0, os.SEEK_SET)
        os.ftruncate(self.fd, 0)
        view = memoryview(data)
        written = 0
        while written < len(data):
            n = os.write(self.fd, view[written:])
            if n <= 0:
                raise IpcHarnessError("short write to SealedMemfdBuffer")
            written += n
        os.lseek(self.fd, 0, os.SEEK_SET)
        return written

    def seal_readonly(self) -> bool:
        """Seal the memfd against writes, resizes, and future seal changes."""
        if self._sealed:
            return True
        if not self._is_memfd:
            return False
        try:
            fcntl.fcntl(self.fd, _F_ADD_SEALS, _READONLY_SEALS)
            self._sealed = True
            return True
        except OSError:
            return False

    def write_and_seal_readonly(self, data: bytes, *, require_seal: bool = False) -> bool:
        """Write `data`, rewind to offset 0, and seal read-only."""
        self.write_bytes(data)
        sealed = self.seal_readonly()
        if require_seal and not sealed:
            raise IpcHarnessError("kernel refused F_ADD_SEALS on memfd buffer")
        return sealed

    def read_bytes(self) -> bytes:
        """Read entire buffer contents from offset 0 without changing content."""
        os.lseek(self.fd, 0, os.SEEK_SET)
        chunks: list[bytes] = []
        while True:
            chunk = os.read(self.fd, 1024 * 1024)
            if not chunk:
                break
            chunks.append(chunk)
        os.lseek(self.fd, 0, os.SEEK_SET)
        return b"".join(chunks)

    def close(self) -> None:
        if self._fd >= 0:
            try:
                os.close(self._fd)
            finally:
                self._fd = -1

    def __enter__(self) -> SealedMemfdBuffer:
        return self

    def __exit__(self, _exc_type: Any, _exc: Any, _tb: Any) -> None:
        self.close()


def _kill_process_group(proc: subprocess.Popen[bytes]) -> None:
    try:
        os.killpg(proc.pid, signal.SIGKILL)
    except ProcessLookupError:
        pass
    except PermissionError:
        try:
            proc.kill()
        except ProcessLookupError:
            pass
    try:
        proc.wait(timeout=5)
    except subprocess.TimeoutExpired:
        pass


def _chmod_dirs_nofollow(root_dir: Path, mode: int = 0o700) -> None:
    open_dir_flags = os.O_RDONLY | os.O_NOFOLLOW | getattr(os, "O_DIRECTORY", 0)

    def _walk_fd(dir_fd: int) -> None:
        try:
            st = os.fstat(dir_fd)
            if not stat.S_ISDIR(st.st_mode):
                return
            os.fchmod(dir_fd, mode)
        except OSError:
            return
        try:
            names = os.listdir(dir_fd)
        except OSError:
            return
        for name in names:
            try:
                lst = os.lstat(name, dir_fd=dir_fd)
            except OSError:
                continue
            if not stat.S_ISDIR(lst.st_mode):
                continue
            try:
                child_fd = os.open(name, open_dir_flags, dir_fd=dir_fd)
            except OSError:
                continue
            try:
                _walk_fd(child_fd)
            finally:
                os.close(child_fd)

    try:
        root_fd = os.open(str(root_dir), open_dir_flags)
    except OSError:
        return
    try:
        _walk_fd(root_fd)
    finally:
        os.close(root_fd)


@dataclass(frozen=True)
class RoundCommitResult:
    """Verified parent-side observation and timing for one commit-then-reveal round."""

    round_index: int
    round_nonce: str
    commit_sha256: str
    parent_elapsed_sec: float
    observation: dict[str, Any]


class CommitThenRevealSession:
    """Interactive parent-owned commit-then-reveal worker session over O_CLOEXEC pipes.

    Protocol:
    1. Parent starts an unprivileged worker with closure-sealed bootstrap and
       two dedicated inherited pipe FDs (`--cmd-fd` read-only, `--obs-fd` write-only).
    2. Parent sends `{"op": "init", "run_nonce": ..., "payload": ...}` and waits
       for `{"status": "ready", "run_nonce": ...}`.
    3. For each round, parent calls `execute_round(round_index, payload)`:
       - Parent reveals round `i` input with a fresh `round_nonce`.
       - Worker computes output and replies with `{"run_nonce", "round_nonce",
         "commit_sha256", "observation"}`.
       - Parent measures wall-clock duration and verifies `run_nonce`,
         `round_nonce`, and `commit_sha256 == compute_commitment_digest(...)`
         before round `i+1` is ever revealed!
    4. Parent calls `finish()` to send `{"op": "shutdown"}` and collect clean exit.
    """

    def __init__(
        self,
        worker_script: Path,
        candidate_snapshot_dir: Path,
        *,
        init_payload: dict[str, Any] | None = None,
        python_bin: str = sys.executable,
        timeout_sec: float = 120.0,
        unpriv_uid: int = 65534,
        unpriv_gid: int = 65534,
        extra_env: dict[str, str] | None = None,
        use_setpriv: bool | None = None,
        max_frame_bytes: int = DEFAULT_MAX_FRAME_BYTES,
        extra_pass_fds: tuple[int, ...] = (),
        extra_worker_args: tuple[str, ...] = (),
    ) -> None:
        if timeout_sec <= 0:
            raise ValueError("timeout_sec must be > 0")
        if max_frame_bytes <= 0:
            raise ValueError("max_frame_bytes must be > 0")

        self._worker_script = Path(worker_script).resolve()
        self._snapshot_dir = Path(candidate_snapshot_dir).resolve()
        if not self._worker_script.is_file():
            raise FileNotFoundError(f"missing worker script: {self._worker_script}")
        if not self._snapshot_dir.is_dir():
            raise FileNotFoundError(f"missing candidate snapshot dir: {self._snapshot_dir}")

        self._init_payload = dict(init_payload or {})
        self._python_bin = python_bin
        self._timeout_sec = timeout_sec
        self._unpriv_uid = unpriv_uid
        self._unpriv_gid = unpriv_gid
        self._extra_env = dict(extra_env or {})
        self._use_setpriv = (os.geteuid() == 0) if use_setpriv is None else use_setpriv
        self._max_frame_bytes = max_frame_bytes
        self._extra_pass_fds = tuple(extra_pass_fds)
        self._extra_worker_args = tuple(extra_worker_args)

        self.run_nonce: str = secrets.token_hex(16)
        self._tmp_dir: tempfile.TemporaryDirectory[str] | None = None
        self._proc: subprocess.Popen[bytes] | None = None
        self._cmd_w: int = -1
        self._obs_r: int = -1
        self._ready_metadata: dict[str, Any] = {}
        self._closed = False

    @property
    def pid(self) -> int | None:
        return None if self._proc is None else self._proc.pid

    @property
    def ready_metadata(self) -> dict[str, Any]:
        return dict(self._ready_metadata)

    def start(self) -> dict[str, Any]:
        """Launch the unprivileged worker and complete the init/ready handshake."""
        if self._proc is not None:
            raise IpcHarnessError("CommitThenRevealSession already started")

        self._tmp_dir = tempfile.TemporaryDirectory(prefix="verify-v2-ctr-")
        staging = Path(self._tmp_dir.name)
        os.chmod(staging, 0o755)
        scratch_dir = staging / "scratch"
        scratch_dir.mkdir(exist_ok=True)
        if os.geteuid() == 0 and self._use_setpriv:
            os.chown(scratch_dir, self._unpriv_uid, self._unpriv_gid)
        os.chmod(scratch_dir, 0o700)

        cmd_r, cmd_w = create_cloexec_pipe()
        obs_r, obs_w = create_cloexec_pipe()
        try:
            clean_env = {
                "PATH": "/usr/local/bin:/usr/bin:/bin",
                "HOME": str(scratch_dir),
                "TMPDIR": str(scratch_dir),
                "PYTHONNOUSERSITE": "1",
                "PYTHONDONTWRITEBYTECODE": "1",
            }
            clean_env.update(self._extra_env)
            env_pairs = [f"{k}={v}" for k, v in sorted(clean_env.items())]

            cmd: list[str] = []
            if self._use_setpriv:
                if shutil.which("setpriv") is None:
                    raise IpcHarnessError("setpriv is required for unprivileged worker isolation")
                cmd.extend([
                    "setpriv",
                    f"--reuid={self._unpriv_uid}",
                    f"--regid={self._unpriv_gid}",
                    "--clear-groups",
                    "--no-new-privs",
                ])
            cmd.extend([
                "env",
                "-i",
                *env_pairs,
                self._python_bin,
                "-I",
                "-c",
                CLOSURE_SEALED_BOOTSTRAP,
                str(self._worker_script),
                str(self._snapshot_dir),
                str(cmd_r),
                str(obs_w),
                *self._extra_worker_args,
            ])

            pass_fds = (cmd_r, obs_w, *self._extra_pass_fds)
            self._proc = subprocess.Popen(
                cmd,
                cwd=str(scratch_dir),
                stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                close_fds=True,
                pass_fds=pass_fds,
                start_new_session=True,
            )
        except Exception:
            os.close(cmd_r)
            os.close(cmd_w)
            os.close(obs_r)
            os.close(obs_w)
            self.close()
            raise

        # Parent closes child ends immediately so EOF propagates cleanly.
        os.close(cmd_r)
        os.close(obs_w)
        os.set_blocking(cmd_w, False)
        os.set_blocking(obs_r, False)
        self._cmd_w = cmd_w
        self._obs_r = obs_r

        try:
            send_framed_message(
                self._cmd_w,
                {
                    "op": "init",
                    "run_nonce": self.run_nonce,
                    "payload": self._init_payload,
                },
                max_bytes=self._max_frame_bytes,
                timeout_sec=self._timeout_sec,
            )
            reply = recv_framed_message(
                self._obs_r,
                max_bytes=self._max_frame_bytes,
                timeout_sec=self._timeout_sec,
            )
        except Exception as exc:
            stderr_tail = self._drain_stderr_on_error()
            self.close()
            raise IpcHarnessError(
                f"commit-then-reveal init handshake failed: {exc}; stderr={stderr_tail!r}"
            ) from exc

        if reply.get("status") != "ready" or reply.get("run_nonce") != self.run_nonce:
            self.close()
            raise IpcHarnessError(f"invalid worker ready handshake: {reply!r}")
        self._ready_metadata = dict(reply)
        return self._ready_metadata

    def execute_round(
        self,
        round_index: int,
        payload: dict[str, Any],
        *,
        round_timeout_sec: float | None = None,
    ) -> RoundCommitResult:
        """Reveal one round's payload and verify its cryptographic commitment digest."""
        if self._proc is None or self._cmd_w < 0 or self._obs_r < 0:
            raise IpcHarnessError("CommitThenRevealSession is not active")
        timeout = self._timeout_sec if round_timeout_sec is None else round_timeout_sec
        round_nonce = secrets.token_hex(16)

        t0 = time.perf_counter()
        try:
            send_framed_message(
                self._cmd_w,
                {
                    "op": "round",
                    "round_index": round_index,
                    "round_nonce": round_nonce,
                    "payload": payload,
                },
                max_bytes=self._max_frame_bytes,
                timeout_sec=timeout,
            )
            reply = recv_framed_message(
                self._obs_r,
                max_bytes=self._max_frame_bytes,
                timeout_sec=timeout,
            )
        except Exception as exc:
            stderr_tail = self._drain_stderr_on_error()
            self.close()
            raise IpcHarnessError(
                f"round {round_index} IPC failed: {exc}; stderr={stderr_tail!r}"
            ) from exc
        elapsed = max(time.perf_counter() - t0, 1e-9)

        if reply.get("run_nonce") != self.run_nonce:
            self.close()
            raise IpcHarnessError(f"round {round_index}: run_nonce mismatch")
        if reply.get("round_nonce") != round_nonce:
            self.close()
            raise IpcHarnessError(f"round {round_index}: round_nonce mismatch")
        observation = reply.get("observation")
        if not isinstance(observation, dict):
            self.close()
            raise IpcHarnessError(f"round {round_index}: observation must be a JSON object")
        commit_sha = reply.get("commit_sha256")
        if not isinstance(commit_sha, str) or len(commit_sha) != 64:
            self.close()
            raise IpcHarnessError(f"round {round_index}: missing or invalid commit_sha256")
        expected_sha = compute_commitment_digest(
            observation,
            run_nonce=self.run_nonce,
            round_nonce=round_nonce,
        )
        if not secrets.compare_digest(commit_sha, expected_sha):
            self.close()
            raise IpcHarnessError(
                f"round {round_index}: commit_sha256 verification failed "
                f"(got={commit_sha!r}, expected={expected_sha!r})"
            )

        return RoundCommitResult(
            round_index=round_index,
            round_nonce=round_nonce,
            commit_sha256=commit_sha,
            parent_elapsed_sec=elapsed,
            observation=observation,
        )

    def finish(self, *, shutdown_timeout_sec: float = 10.0) -> tuple[int, str, str]:
        """Gracefully shut down the worker and return `(returncode, stdout, stderr)`."""
        if self._proc is None:
            return 0, "", ""
        try:
            if self._cmd_w >= 0:
                try:
                    send_framed_message(
                        self._cmd_w,
                        {"op": "shutdown", "run_nonce": self.run_nonce},
                        max_bytes=self._max_frame_bytes,
                        timeout_sec=min(shutdown_timeout_sec, 5.0),
                    )
                except OSError:
                    pass
                os.close(self._cmd_w)
                self._cmd_w = -1
            if self._obs_r >= 0:
                os.close(self._obs_r)
                self._obs_r = -1
            stdout_b, stderr_b = self._proc.communicate(timeout=shutdown_timeout_sec)
            rc = int(self._proc.returncode or 0)
            return (
                rc,
                stdout_b.decode("utf-8", errors="replace"),
                stderr_b.decode("utf-8", errors="replace"),
            )
        except subprocess.TimeoutExpired:
            _kill_process_group(self._proc)
            raise IpcHarnessError("worker failed to exit cleanly on shutdown")
        finally:
            self.close()

    def _drain_stderr_on_error(self) -> str:
        if self._proc is None or self._proc.stderr is None:
            return ""
        try:
            os.set_blocking(self._proc.stderr.fileno(), False)
            data = self._proc.stderr.read(4096) or b""
            return data.decode("utf-8", errors="replace")[-1000:]
        except OSError:
            return ""

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        if self._cmd_w >= 0:
            try:
                os.close(self._cmd_w)
            except OSError:
                pass
            self._cmd_w = -1
        if self._obs_r >= 0:
            try:
                os.close(self._obs_r)
            except OSError:
                pass
            self._obs_r = -1
        if self._proc is not None:
            if self._proc.poll() is None:
                _kill_process_group(self._proc)
            for stream in (self._proc.stdout, self._proc.stderr):
                if stream is not None:
                    try:
                        stream.close()
                    except OSError:
                        pass
            self._proc = None
        if self._tmp_dir is not None:
            _chmod_dirs_nofollow(Path(self._tmp_dir.name), 0o700)
            self._tmp_dir.cleanup()
            self._tmp_dir = None

    def __enter__(self) -> CommitThenRevealSession:
        self.start()
        return self

    def __exit__(self, _exc_type: Any, _exc: Any, _tb: Any) -> None:
        self.close()


def worker_commit_then_reveal_loop(
    cmd_fd: int,
    obs_fd: int,
    handler: Any,
    *,
    init_handler: Any | None = None,
    max_frame_bytes: int = DEFAULT_MAX_FRAME_BYTES,
) -> None:
    """Worker-side helper implementing the commit-then-reveal protocol loop.

    `handler(round_index: int, payload: dict[str, Any]) -> dict[str, Any]`
    returns raw JSON-serializable observations for each revealed round.
    """
    init_msg = recv_framed_message(cmd_fd, max_bytes=max_frame_bytes)
    if init_msg.get("op") != "init":
        raise IpcHarnessError(f"expected init op, got {init_msg.get('op')!r}")
    run_nonce = init_msg["run_nonce"]
    extra_ready: dict[str, Any] = {}
    if init_handler is not None:
        res = init_handler(init_msg.get("payload", {}))
        if isinstance(res, dict):
            extra_ready = res
    send_framed_message(
        obs_fd,
        {"status": "ready", "run_nonce": run_nonce, **extra_ready},
        max_bytes=max_frame_bytes,
    )

    while True:
        try:
            msg = recv_framed_message(cmd_fd, max_bytes=max_frame_bytes)
        except EOFError:
            break
        op = msg.get("op")
        if op == "shutdown":
            break
        if op != "round":
            raise IpcHarnessError(f"unexpected op {op!r}")
        round_index = int(msg["round_index"])
        round_nonce = str(msg["round_nonce"])
        observation = handler(round_index, msg.get("payload", {}))
        if not isinstance(observation, dict):
            raise IpcHarnessError("worker round handler must return a dict")
        commit_sha = compute_commitment_digest(
            observation,
            run_nonce=run_nonce,
            round_nonce=round_nonce,
        )
        send_framed_message(
            obs_fd,
            {
                "run_nonce": run_nonce,
                "round_nonce": round_nonce,
                "commit_sha256": commit_sha,
                "observation": observation,
            },
            max_bytes=max_frame_bytes,
        )
