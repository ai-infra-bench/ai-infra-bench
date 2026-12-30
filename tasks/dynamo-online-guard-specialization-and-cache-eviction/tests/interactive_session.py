#!/usr/bin/env python3
"""Interactive JSONL pipe session for step-by-step unprivileged worker isolation.

Kept in its own module so tests/verifier_lib.py stays byte-identical to
templates/python-harbor-nonroot/verifier_lib.py.
"""

from __future__ import annotations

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

_INTERACTIVE_WORKER_BOOTSTRAP = """
import os
import runpy
import sys

worker_script, snapshot_dir = sys.argv[1:3]
# Duplicate real protocol pipes as CLOEXEC fds BEFORE importing any code,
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

# Do NOT append snapshot_dir to sys.path so candidate files cannot shadow
# stdlib or top-level site-packages; worker.py loads allowed PyTorch submodules
# exclusively from --snapshot-dir via a scoped MetaPathFinder after capturing
# pristine stdlib and torch._C handles.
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
        default_timeout_sec: float = 180.0,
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
        cache_dir = self._staging / "inductor_cache"
        cache_dir.mkdir(exist_ok=True)
        if running_as_root and self.use_setpriv:
            os.chown(out_dir, self.unpriv_uid, self.unpriv_gid)
            os.chown(cache_dir, self.unpriv_uid, self.unpriv_gid)
        os.chmod(out_dir, 0o700)
        os.chmod(cache_dir, 0o700)

        clean_env = {
            "PATH": "/usr/local/bin:/usr/bin:/bin",
            "HOME": str(out_dir),
            "TMPDIR": str(out_dir),
            "TORCHINDUCTOR_CACHE_DIR": str(cache_dir),
            "CUDA_VISIBLE_DEVICES": "",
            "OMP_NUM_THREADS": "1",
            "MKL_NUM_THREADS": "1",
            "OPENBLAS_NUM_THREADS": "1",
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
            start_new_session=True,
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

    def _drain_stderr_tail(self, max_bytes: int = 1200) -> str:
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
            pid = self._proc.pid
            if self._proc.poll() is None:
                try:
                    self._proc.terminate()
                    self._proc.wait(timeout=2.0)
                except (OSError, subprocess.TimeoutExpired):
                    pass
            try:
                pgid = os.getpgid(pid)
                os.killpg(pgid, signal.SIGKILL)
            except (ProcessLookupError, PermissionError, OSError):
                pass
            if self._proc.poll() is None:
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
