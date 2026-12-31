#!/usr/bin/env python3
"""Interactive O_CLOEXEC JSONL pipe session for step-by-step unprivileged workers.

Kept in its own module so tests/verifier_lib.py and tests/verifier_pipe.py stay
byte-identical to templates/python-harbor-nonroot/.
"""

from __future__ import annotations

import errno
import json
import os
from pathlib import Path
import selectors
import shutil
import signal
import subprocess
import sys
import tempfile
import time
from typing import Any

import verifier_pipe

_INTERACTIVE_WORKER_BOOTSTRAP = """
import os
import runpy
import sys

worker_script, snapshot_dir, raw_in_fd, raw_out_fd = sys.argv[1:5]
in_fd = int(raw_in_fd)
out_fd = int(raw_out_fd)
proto_in_fd = os.dup(in_fd)
proto_out_fd = os.dup(out_fd)
os.set_inheritable(proto_in_fd, False)
os.set_inheritable(proto_out_fd, False)
os.close(in_fd)
os.close(out_fd)
# Route stdout to stderr so candidate print/printf output never touches protocol framing.
os.dup2(2, 1)

# Defer adding snapshot_dir to sys.path until observe.py captures all stdlib I/O
# closures and scrubs sys.argv inside main().
sys.argv = [
    worker_script,
    "--proto-in-fd",
    str(proto_in_fd),
    "--proto-out-fd",
    str(proto_out_fd),
    "--snapshot-dir",
    snapshot_dir,
]
runpy.run_path(worker_script, run_name="__main__")
""".strip()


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


class InteractiveWorkerSession:
    """Isolated unprivileged worker driven via step-by-step O_CLOEXEC JSONL pipes.

    Holds zero input/output files containing probe parameters or nonces on disk.
    Both protocol pipes are created with O_CLOEXEC via `verifier_pipe.create_cloexec_pipe`;
    only the two worker endpoints are inherited via `pass_fds`, and the worker immediately
    re-dups them as non-inheritable descriptors before importing candidate code.
    """

    MAX_LINE_BYTES = 16 * 1024 * 1024
    MAX_STREAM_BYTES = 4 * 1024 * 1024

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
        self._parent_in_w: int = -1
        self._parent_out_r: int = -1
        self._selector: selectors.BaseSelector | None = None
        self._rx_buf = bytearray()
        self._stdout_chunks: list[bytes] = []
        self._stdout_size = 0
        self._stderr_chunks: list[bytes] = []
        self._stderr_size = 0

    def __enter__(self) -> "InteractiveWorkerSession":
        running_as_root = os.geteuid() == 0
        if self._work_dir is None:
            self._owned_tmp = tempfile.TemporaryDirectory(prefix="verifier-iworker-")
            self._staging = Path(self._owned_tmp.name)
        else:
            self._staging = Path(self._work_dir)
            self._staging.mkdir(parents=True, exist_ok=True)

        os.chmod(self._staging, 0o755)
        scratch_dir = self._staging / "scratch"
        scratch_dir.mkdir(exist_ok=True)
        if running_as_root and self.use_setpriv:
            os.chown(scratch_dir, self.unpriv_uid, self.unpriv_gid)
        os.chmod(scratch_dir, 0o700)

        child_in_r = -1
        parent_in_w = -1
        parent_out_r = -1
        child_out_w = -1
        try:
            child_in_r, parent_in_w = verifier_pipe.create_cloexec_pipe()
            parent_out_r, child_out_w = verifier_pipe.create_cloexec_pipe()

            clean_env = {
                "PATH": "/usr/local/bin:/usr/bin:/bin",
                "HOME": str(scratch_dir),
                "TMPDIR": str(scratch_dir),
                "PYTHONNOUSERSITE": "1",
                "PYTHONDONTWRITEBYTECODE": "1",
            }
            clean_env.update(self.extra_env)
            env_pairs = [f"{k}={v}" for k, v in sorted(clean_env.items())]

            cmd: list[str] = []
            if self.use_setpriv:
                if shutil.which("setpriv") is None:
                    raise RuntimeError(
                        "setpriv is required for unprivileged worker isolation"
                    )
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
                str(child_in_r),
                str(child_out_w),
            ])

            self._proc = subprocess.Popen(
                cmd,
                cwd=str(scratch_dir),
                stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                close_fds=True,
                pass_fds=(child_in_r, child_out_w),
                start_new_session=True,
            )
            os.close(child_in_r)
            child_in_r = -1
            os.close(child_out_w)
            child_out_w = -1

            self._parent_in_w = parent_in_w
            parent_in_w = -1
            self._parent_out_r = parent_out_r
            parent_out_r = -1

            assert self._proc.stdout is not None and self._proc.stderr is not None
            stdout_fd = self._proc.stdout.fileno()
            stderr_fd = self._proc.stderr.fileno()
            os.set_blocking(self._parent_out_r, False)
            os.set_blocking(stdout_fd, False)
            os.set_blocking(stderr_fd, False)

            sel = selectors.DefaultSelector()
            sel.register(self._parent_out_r, selectors.EVENT_READ, data="proto")
            sel.register(stdout_fd, selectors.EVENT_READ, data="stdout")
            sel.register(stderr_fd, selectors.EVENT_READ, data="stderr")
            self._selector = sel
            return self
        except Exception:
            for fd in (child_in_r, parent_in_w, parent_out_r, child_out_w):
                if fd >= 0:
                    try:
                        os.close(fd)
                    except OSError:
                        pass
            self.close()
            raise

    def send_json(self, message: dict[str, Any]) -> None:
        if self._proc is None or self._parent_in_w < 0:
            raise RuntimeError("interactive worker session is not open")
        data = (
            json.dumps(message, ensure_ascii=False, separators=(",", ":")) + "\n"
        ).encode("utf-8")
        view = memoryview(data)
        written = 0
        try:
            while written < len(data):
                try:
                    n = os.write(self._parent_in_w, view[written:])
                except InterruptedError:
                    continue
                if n <= 0:
                    raise BrokenPipeError("worker protocol input pipe closed")
                written += n
        except OSError as exc:
            rc = self._proc.poll()
            raise RuntimeError(
                f"failed writing to interactive worker (rc={rc}): {exc}"
            ) from exc

    def _drain_fd_once(self, fd: int, tag: str) -> bool:
        """Read available bytes from fd. Return False on EOF."""
        try:
            chunk = os.read(fd, 65536)
        except BlockingIOError:
            return True
        except OSError as exc:
            if exc.errno in (errno.EAGAIN, errno.EINTR):
                return True
            return False

        if not chunk:
            return False

        if tag == "proto":
            self._rx_buf.extend(chunk)
        elif tag == "stdout":
            if self._stdout_size < self.MAX_STREAM_BYTES:
                keep = chunk[: self.MAX_STREAM_BYTES - self._stdout_size]
                self._stdout_chunks.append(keep)
                self._stdout_size += len(keep)
        elif tag == "stderr":
            if self._stderr_size < self.MAX_STREAM_BYTES:
                keep = chunk[: self.MAX_STREAM_BYTES - self._stderr_size]
                self._stderr_chunks.append(keep)
                self._stderr_size += len(keep)
        return True

    def _stderr_tail(self, max_chars: int = 1000) -> str:
        if self._proc is not None and self._proc.stderr is not None and not self._proc.stderr.closed:
            fd = self._proc.stderr.fileno()
            for _ in range(8):
                if not self._drain_fd_once(fd, "stderr"):
                    break
        text = b"".join(self._stderr_chunks).decode("utf-8", errors="replace")
        return text[-max_chars:]

    def recv_json(self, *, timeout_sec: float | None = None) -> dict[str, Any]:
        if self._proc is None or self._parent_out_r < 0 or self._selector is None:
            raise RuntimeError("interactive worker session is not open")
        timeout = (
            self.default_timeout_sec if timeout_sec is None else float(timeout_sec)
        )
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
                    raise RuntimeError(
                        "interactive worker JSONL message must be a JSON object"
                    )
                return msg

            if len(self._rx_buf) > self.MAX_LINE_BYTES:
                _kill_process_group(self._proc)
                raise RuntimeError("interactive worker exceeded max protocol line size")

            remaining = deadline - time.monotonic()
            if remaining <= 0:
                _kill_process_group(self._proc)
                raise TimeoutError(
                    f"interactive worker timed out after {timeout:.1f}s waiting for response"
                )

            if self._parent_out_r not in self._selector.get_map():
                rc = self._proc.poll()
                if rc is None:
                    try:
                        rc = self._proc.wait(timeout=1.0)
                    except subprocess.TimeoutExpired:
                        rc = None
                raise RuntimeError(
                    f"interactive worker closed protocol pipe unexpectedly (rc={rc}): "
                    f"stderr={self._stderr_tail()!r}"
                )

            events = self._selector.select(timeout=min(remaining, 0.25))
            if not events:
                continue

            for key, _mask in events:
                fd = key.fileobj
                assert isinstance(fd, int)
                alive = self._drain_fd_once(fd, key.data)
                if not alive:
                    self._selector.unregister(fd)

    def wait_exit(self, timeout_sec: float = 10.0) -> int:
        if self._proc is None:
            return 0
        if self._parent_in_w >= 0:
            try:
                os.close(self._parent_in_w)
            except OSError:
                pass
            self._parent_in_w = -1
        try:
            return self._proc.wait(timeout=timeout_sec)
        except subprocess.TimeoutExpired:
            _kill_process_group(self._proc)
            raise

    def close(self) -> None:
        if self._selector is not None:
            try:
                self._selector.close()
            except OSError:
                pass
            self._selector = None
        if self._parent_in_w >= 0:
            try:
                os.close(self._parent_in_w)
            except OSError:
                pass
            self._parent_in_w = -1
        if self._parent_out_r >= 0:
            try:
                os.close(self._parent_out_r)
            except OSError:
                pass
            self._parent_out_r = -1
        if self._proc is not None:
            for stream in (self._proc.stdout, self._proc.stderr):
                if stream is not None and not stream.closed:
                    try:
                        stream.close()
                    except OSError:
                        pass
            if self._proc.poll() is None:
                try:
                    self._proc.wait(timeout=2.0)
                except subprocess.TimeoutExpired:
                    _kill_process_group(self._proc)
            else:
                _kill_process_group(self._proc)
            self._proc = None
        if self._owned_tmp is not None and self._staging is not None:
            verifier_pipe._chmod_dirs_nofollow(self._staging, 0o700)
            self._owned_tmp.cleanup()
            self._owned_tmp = None
            self._staging = None

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()
