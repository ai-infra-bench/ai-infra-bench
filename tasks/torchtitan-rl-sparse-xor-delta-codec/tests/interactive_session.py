#!/usr/bin/env python3
"""Interactive O_CLOEXEC pipe session runner for unprivileged verification workers.

Allows the trusted root parent (`grade.py`) to:
- Spawn strictly separated unprivileged worker processes (`uid=65534:65534`,
  `env -i`, `python3 -I`, `start_new_session=True`, `close_fds=True`) communicating
  exclusively over two parent-owned O_CLOEXEC pipes (request pipe + response pipe).
- Exchange length-prefixed `(json_header, raw_binary_payload)` frames without
  JSON-escaping overhead or worker-writable output files.
- Measure wall-clock durations strictly in the trusted root parent (`time.perf_counter`).
- Poll `/proc/*/status` across all `uid=65534` processes during any command to
  measure peak private RSS (`RssAnon + RssShmem`) independently of in-process hooks.
- Kill and reap the worker process group (`SIGKILL`) and purge its scratch directory
  between phases so separate `encode` and `decode` workers share zero memory or files.
"""

from __future__ import annotations

import errno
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

_INTERACTIVE_BOOTSTRAP = """
import runpy
import sys

worker_script, snapshot_dir, req_fd, resp_fd, init_path = sys.argv[1:6]
sys.path.append(snapshot_dir)
sys.argv = [
    worker_script,
    "--req-fd", req_fd,
    "--resp-fd", resp_fd,
    "--init", init_path,
]
runpy.run_path(worker_script, run_name="__main__")
""".strip()

_HDR_STRUCT = struct.Struct("!II")


def _create_cloexec_pipe() -> tuple[int, int]:
    if hasattr(os, "pipe2") and hasattr(os, "O_CLOEXEC"):
        return os.pipe2(os.O_CLOEXEC)
    rfd, wfd = os.pipe()
    try:
        os.set_inheritable(rfd, False)
        os.set_inheritable(wfd, False)
    except Exception:
        os.close(rfd)
        os.close(wfd)
        raise
    return rfd, wfd


def sum_uid_private_rss_bytes(uid: int) -> int:
    """Return total resident memory (VmRSS, covering RssAnon + RssShmem + RssFile) in bytes for all PIDs of `uid`.

    Returns -1 if `/proc` is unavailable (non-Linux host).
    """
    proc_root = Path("/proc")
    if not proc_root.is_dir():
        return -1
    total_kb = 0
    try:
        entries = os.listdir("/proc")
    except OSError:
        return -1
    for name in entries:
        if not name.isdigit():
            continue
        try:
            with open(f"/proc/{name}/status", "r", encoding="utf-8", errors="ignore") as fh:
                matched = False
                rss_anon = -1
                rss_shmem = -1
                rss_file = -1
                vm_rss = -1
                for line in fh:
                    if line.startswith("Uid:"):
                        parts = line.split()
                        if len(parts) >= 3 and (int(parts[1]) == uid or int(parts[2]) == uid):
                            matched = True
                        else:
                            break
                    elif line.startswith("RssAnon:"):
                        rss_anon = int(line.split()[1])
                    elif line.startswith("RssShmem:"):
                        rss_shmem = int(line.split()[1])
                    elif line.startswith("RssFile:"):
                        rss_file = int(line.split()[1])
                    elif line.startswith("VmRSS:"):
                        vm_rss = int(line.split()[1])
                if matched:
                    if vm_rss >= 0:
                        total_kb += vm_rss
                    elif rss_anon >= 0:
                        total_kb += rss_anon + max(0, rss_shmem) + max(0, rss_file)
        except (OSError, ValueError, IndexError):
            continue
    return total_kb * 1024


def sweep_uid_shared_tmp(uid: int, *, exempt_roots: tuple[Path, ...] = ()) -> list[str]:
    """Scan world-writable temp locations for any artifacts created by `uid`, remove them, and report."""
    exempt_strs = tuple(str(p.resolve()) for p in exempt_roots)
    found: list[str] = []
    for base in ("/tmp", "/var/tmp", "/dev/shm"):
        bp = Path(base)
        if not bp.is_dir():
            continue
        try:
            names = os.listdir(bp)
        except OSError:
            continue
        for name in names:
            ep = bp / name
            ep_str = str(ep)
            if any(ep_str == ex or ep_str.startswith(ex + "/") for ex in exempt_strs):
                continue
            try:
                st = ep.lstat()
            except OSError:
                continue
            if st.st_uid != uid:
                continue
            found.append(ep_str)
            try:
                if stat.S_ISDIR(st.st_mode) and not stat.S_ISLNK(st.st_mode):
                    shutil.rmtree(ep, ignore_errors=True)
                else:
                    os.unlink(ep)
            except OSError:
                pass
    return found


class InteractivePipeWorker:
    """Parent-side controller for a long-lived unprivileged interactive pipe worker."""

    def __init__(
        self,
        worker_script: Path,
        snapshot_dir: Path,
        init_payload: dict[str, Any],
        *,
        python_bin: str = sys.executable,
        unpriv_uid: int = 65534,
        unpriv_gid: int = 65534,
        extra_env: dict[str, str] | None = None,
        use_setpriv: bool | None = None,
        max_frame_bytes: int = 64 * 1024 * 1024,
    ) -> None:
        self._worker_script = Path(worker_script).resolve()
        self._snapshot_dir = Path(snapshot_dir).resolve()
        self._max_frame_bytes = max_frame_bytes
        self._unpriv_uid = unpriv_uid
        self._run_nonce = secrets.token_hex(16)
        self._closed = False
        self._proc: subprocess.Popen[bytes] | None = None
        self._req_wfd = -1
        self._resp_rfd = -1

        running_as_root = os.geteuid() == 0
        if use_setpriv is None:
            use_setpriv = running_as_root

        self._tmp = tempfile.TemporaryDirectory(prefix="interactive-pipe-worker-")
        self._staging = Path(self._tmp.name)
        os.chmod(self._staging, 0o755)
        in_dir = self._staging / "in"
        scratch_dir = self._staging / "scratch"
        in_dir.mkdir(exist_ok=True)
        scratch_dir.mkdir(exist_ok=True)
        os.chmod(in_dir, 0o555)
        if running_as_root and use_setpriv:
            os.chown(scratch_dir, unpriv_uid, unpriv_gid)
            os.chmod(scratch_dir, 0o700)
        else:
            os.chmod(scratch_dir, 0o700)

        payload_copy = dict(init_payload)
        payload_copy["run_nonce"] = self._run_nonce
        payload_copy["scratch_dir"] = str(scratch_dir)
        payload_copy["init_dir"] = str(in_dir)
        init_path = in_dir / "init.json"
        os.chmod(in_dir, 0o755)
        init_path.write_text(json.dumps(payload_copy, ensure_ascii=False), encoding="utf-8")
        os.chmod(init_path, 0o444)
        os.chmod(in_dir, 0o555)

        req_rfd, req_wfd = _create_cloexec_pipe()
        resp_rfd, resp_wfd = _create_cloexec_pipe()
        try:
            py_cmd = [
                python_bin,
                "-I",
                "-c",
                _INTERACTIVE_BOOTSTRAP,
                str(self._worker_script),
                str(self._snapshot_dir),
                str(req_rfd),
                str(resp_wfd),
                str(init_path),
            ]
            if use_setpriv:
                cmd = [
                    "setpriv",
                    f"--reuid={unpriv_uid}",
                    f"--regid={unpriv_gid}",
                    "--clear-groups",
                    "--no-new-privs",
                    *py_cmd,
                ]
            else:
                cmd = py_cmd

            env = {
                "PATH": "/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin",
                "HOME": str(scratch_dir),
                "TMPDIR": str(scratch_dir),
                "PYTHONNOUSERSITE": "1",
                "PYTHONDONTWRITEBYTECODE": "1",
            }
            if extra_env:
                env.update(extra_env)

            self._proc = subprocess.Popen(
                cmd,
                cwd=str(scratch_dir),
                env=env,
                stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                close_fds=True,
                pass_fds=(req_rfd, resp_wfd),
                start_new_session=True,
            )
            os.close(req_rfd)
            os.close(resp_wfd)
            req_rfd = -1
            resp_wfd = -1
            self._req_wfd = req_wfd
            self._resp_rfd = resp_rfd
            os.set_blocking(self._resp_rfd, False)
        except Exception:
            for fd in (req_rfd, req_wfd, resp_rfd, resp_wfd):
                if fd >= 0:
                    try:
                        os.close(fd)
                    except OSError:
                        pass
            self.close()
            raise

    @property
    def run_nonce(self) -> str:
        return self._run_nonce

    def _write_all(self, fd: int, data: bytes) -> None:
        view = memoryview(data)
        sent = 0
        while sent < len(view):
            n = os.write(fd, view[sent:])
            if n <= 0:
                raise OSError(errno.EIO, "short write to interactive worker")
            sent += n

    def _read_exact(
        self,
        nbytes: int,
        deadline: float,
        *,
        poll_rss_uid: int | None,
        poll_interval_s: float,
        rss_state: list[int],
    ) -> bytes:
        if nbytes == 0:
            return b""
        buf = bytearray()
        sel = selectors.DefaultSelector()
        try:
            sel.register(self._resp_rfd, selectors.EVENT_READ)
            while len(buf) < nbytes:
                if poll_rss_uid is not None:
                    cur_rss = sum_uid_private_rss_bytes(poll_rss_uid)
                    if cur_rss > rss_state[0]:
                        rss_state[0] = cur_rss
                rem = deadline - time.monotonic()
                if rem <= 0:
                    raise TimeoutError("interactive worker timed out waiting for response")
                wait = min(rem, poll_interval_s) if poll_rss_uid is not None else min(rem, 0.25)
                events = sel.select(timeout=wait)
                if not events:
                    if self._proc is not None and self._proc.poll() is not None:
                        # Drain any remaining buffered bytes once before declaring EOF
                        try:
                            chunk = os.read(self._resp_rfd, nbytes - len(buf))
                        except BlockingIOError:
                            chunk = b""
                        if chunk:
                            buf.extend(chunk)
                            continue
                        err_txt = ""
                        if self._proc.stderr is not None:
                            try:
                                err_txt = self._proc.stderr.read().decode("utf-8", errors="replace")[-600:]
                            except OSError:
                                pass
                        raise RuntimeError(
                            f"interactive worker exited prematurely (rc={self._proc.returncode}): {err_txt}"
                        )
                    continue
                try:
                    chunk = os.read(self._resp_rfd, nbytes - len(buf))
                except BlockingIOError:
                    continue
                if not chunk:
                    err_txt = ""
                    if self._proc is not None and self._proc.stderr is not None:
                        try:
                            self._proc.wait(timeout=1)
                            err_txt = self._proc.stderr.read().decode("utf-8", errors="replace")[-600:]
                        except Exception:
                            pass
                    raise RuntimeError(f"interactive worker closed pipe unexpectedly: {err_txt}")
                buf.extend(chunk)
        finally:
            sel.close()
        return bytes(buf)

    def request(
        self,
        header: dict[str, Any],
        bin_payload: bytes = b"",
        *,
        timeout_sec: float = 120.0,
        poll_rss_uid: int | None = None,
        poll_interval_s: float = 0.005,
    ) -> tuple[dict[str, Any], bytes, float, int]:
        """Send a request frame and return `(resp_header, resp_bin, elapsed_s, peak_rss_bytes)`."""
        if self._closed:
            raise RuntimeError("interactive worker is closed")
        req_msg = dict(header)
        req_msg["run_nonce"] = self._run_nonce
        hdr_bytes = json.dumps(req_msg, ensure_ascii=False).encode("utf-8")
        frame_hdr = _HDR_STRUCT.pack(len(hdr_bytes), len(bin_payload))

        rss_state = [-1]
        if poll_rss_uid is not None:
            rss_state[0] = sum_uid_private_rss_bytes(poll_rss_uid)

        deadline = time.monotonic() + timeout_sec
        t0 = time.perf_counter()
        self._write_all(self._req_wfd, frame_hdr)
        self._write_all(self._req_wfd, hdr_bytes)
        if bin_payload:
            self._write_all(self._req_wfd, bin_payload)

        raw_prefix = self._read_exact(
            _HDR_STRUCT.size,
            deadline,
            poll_rss_uid=poll_rss_uid,
            poll_interval_s=poll_interval_s,
            rss_state=rss_state,
        )
        json_len, bin_len = _HDR_STRUCT.unpack(raw_prefix)
        if json_len > self._max_frame_bytes or bin_len > self._max_frame_bytes:
            raise RuntimeError(f"interactive worker frame exceeded limit: json={json_len}, bin={bin_len}")
        resp_hdr_bytes = self._read_exact(
            json_len,
            deadline,
            poll_rss_uid=poll_rss_uid,
            poll_interval_s=poll_interval_s,
            rss_state=rss_state,
        )
        resp_bin = self._read_exact(
            bin_len,
            deadline,
            poll_rss_uid=poll_rss_uid,
            poll_interval_s=poll_interval_s,
            rss_state=rss_state,
        )
        elapsed_s = time.perf_counter() - t0

        if poll_rss_uid is not None:
            cur_rss = sum_uid_private_rss_bytes(poll_rss_uid)
            if cur_rss > rss_state[0]:
                rss_state[0] = cur_rss

        resp_obj = json.loads(resp_hdr_bytes.decode("utf-8"))
        if not isinstance(resp_obj, dict) or resp_obj.get("run_nonce") != self._run_nonce:
            raise RuntimeError("interactive worker response nonce mismatch")
        return resp_obj, resp_bin, elapsed_s, rss_state[0]

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        for attr in ("_req_wfd", "_resp_rfd"):
            fd = getattr(self, attr, -1)
            if fd >= 0:
                try:
                    os.close(fd)
                except OSError:
                    pass
                setattr(self, attr, -1)
        if self._proc is not None:
            try:
                os.killpg(self._proc.pid, signal.SIGKILL)
            except (ProcessLookupError, PermissionError):
                try:
                    self._proc.kill()
                except ProcessLookupError:
                    pass
            try:
                self._proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                pass
            for stream in (self._proc.stdout, self._proc.stderr):
                if stream is not None:
                    try:
                        stream.close()
                    except OSError:
                        pass
            self._proc = None
        # Restore directory modes so TemporaryDirectory cleanup always succeeds
        for dirpath, _dirnames, _filenames in os.walk(self._staging, topdown=True):
            try:
                os.chmod(dirpath, 0o700)
            except OSError:
                pass
        self._tmp.cleanup()
