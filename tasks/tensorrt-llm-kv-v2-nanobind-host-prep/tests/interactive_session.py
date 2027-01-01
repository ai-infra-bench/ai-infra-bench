#!/usr/bin/env python3
"""Dual-UID O_CLOEXEC interactive pipe session runner with single-core pinning and /proc auditing.

Allows the trusted root parent (`grade.py`) to:
- Spawn strictly separated unprivileged worker processes (UID 65533 baseline vs
  UID 65534 candidate) via `setpriv --reuid --regid --clear-groups --no-new-privs`,
  `env -i`, `python3 -I`, `start_new_session=True`, `close_fds=True`, pinned to a
  single CPU core (`taskset -c <pin_cpu>`).
- Deliver ALL session configuration (`run_nonce`, execution options) strictly over
  the parent-owned O_CLOEXEC request pipe (zero on-disk `init.json` files!).
- Measure wall-clock durations strictly in the trusted root parent using
  `time.perf_counter_ns()`.
- Poll `/proc/<pid>/task/*/status` across ALL threads of ALL PIDs owned by `uid`
  during timed RPCs (symmetrically on baseline and candidate) to independently
  audit process count, thread count, per-thread `Cpus_allowed_list`, and per-thread
  `Seccomp` mode.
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

worker_script, snapshot_dir, scratch_dir, req_fd, resp_fd, pin_cpu = sys.argv[1:7]
sys.argv = [
    worker_script,
    "--snapshot-dir", snapshot_dir,
    "--scratch-dir", scratch_dir,
    "--req-fd", req_fd,
    "--resp-fd", resp_fd,
    "--pin-cpu", pin_cpu,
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


def _read_pid_schedstat_ns(pid: int) -> tuple[int, int] | None:
    """Return `(sum_run_ns, sum_rq_wait_ns)` across all threads of `pid` from `/proc/<pid>/task/*/schedstat`."""
    task_dir = f"/proc/{pid}/task"
    try:
        tids = os.listdir(task_dir)
    except OSError:
        tids = []
    if tids:
        run_ns = 0
        wait_ns = 0
        read_any = False
        for tid in tids:
            if not tid.isdigit():
                continue
            try:
                with open(f"{task_dir}/{tid}/schedstat", "r", encoding="utf-8") as fh:
                    parts = fh.read().split()
                if len(parts) >= 2:
                    run_ns += int(parts[0])
                    wait_ns += int(parts[1])
                    read_any = True
            except (OSError, ValueError):
                continue
        if read_any:
            return run_ns, wait_ns
    try:
        with open(f"/proc/{pid}/schedstat", "r", encoding="utf-8") as fh:
            parts = fh.read().split()
        if len(parts) >= 2:
            return int(parts[0]), int(parts[1])
    except (OSError, ValueError):
        pass
    return None


def inspect_uid_proc_state(uid: int) -> dict[str, Any]:
    """Inspect ALL threads (`/proc/<pid>/task/*/status`) of ALL PIDs owned by `uid`."""
    proc_root = Path("/proc")
    if not proc_root.is_dir():
        return {"available": False}
    pid_count = 0
    max_threads = 0
    total_threads = 0
    cpus_allowed: set[str] = set()
    seccomp_modes: list[int] = []
    try:
        entries = os.listdir("/proc")
    except OSError:
        return {"available": False}
    for name in entries:
        if not name.isdigit():
            continue
        try:
            with open(f"/proc/{name}/status", "r", encoding="utf-8", errors="ignore") as fh:
                matched = False
                threads = 1
                leader_cpus = ""
                leader_seccomp = -1
                for line in fh:
                    if line.startswith("Uid:"):
                        parts = line.split()
                        if len(parts) >= 3 and (int(parts[1]) == uid or int(parts[2]) == uid):
                            matched = True
                        else:
                            break
                    elif line.startswith("Threads:"):
                        threads = int(line.split()[1])
                    elif line.startswith("Cpus_allowed_list:"):
                        leader_cpus = line.split(":", 1)[1].strip()
                    elif line.startswith("Seccomp:"):
                        leader_seccomp = int(line.split()[1])
                if not matched:
                    continue
                pid_count += 1
                total_threads += threads
                if threads > max_threads:
                    max_threads = threads
                if leader_cpus:
                    cpus_allowed.add(leader_cpus)
                if leader_seccomp >= 0:
                    seccomp_modes.append(leader_seccomp)

                # Inspect every thread under /proc/<pid>/task/<tid>/status
                task_dir = f"/proc/{name}/task"
                try:
                    tids = os.listdir(task_dir)
                except OSError:
                    tids = []
                for tid in tids:
                    if not tid.isdigit():
                        continue
                    try:
                        with open(f"{task_dir}/{tid}/status", "r", encoding="utf-8", errors="ignore") as tfh:
                            for tline in tfh:
                                if tline.startswith("Cpus_allowed_list:"):
                                    tcpus = tline.split(":", 1)[1].strip()
                                    if tcpus:
                                        cpus_allowed.add(tcpus)
                                elif tline.startswith("Seccomp:"):
                                    tsec = int(tline.split()[1])
                                    if tsec >= 0:
                                        seccomp_modes.append(tsec)
                    except (OSError, ValueError, IndexError):
                        continue
        except (OSError, ValueError, IndexError):
            continue
    return {
        "available": True,
        "pid_count": pid_count,
        "max_threads": max_threads,
        "total_threads": total_threads,
        "cpus_allowed": sorted(cpus_allowed),
        "min_seccomp": min(seccomp_modes) if seccomp_modes else -1,
    }


def sweep_uid_shared_tmp(uid: int, *, exempt_roots: tuple[Path, ...] = ()) -> list[str]:
    """Scan world-writable temp locations for any artifacts owned by `uid`, remove them, and report."""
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
        pin_cpu: int | None = None,
        extra_env: dict[str, str] | None = None,
        use_setpriv: bool | None = None,
        max_frame_bytes: int = 64 * 1024 * 1024,
        init_timeout_sec: float = 120.0,
    ) -> None:
        self._worker_script = Path(worker_script).resolve()
        self._snapshot_dir = Path(snapshot_dir).resolve()
        self._max_frame_bytes = max_frame_bytes
        self._unpriv_uid = unpriv_uid
        self._pin_cpu = pin_cpu
        self._run_nonce = secrets.token_hex(16)
        self._closed = False
        self._proc: subprocess.Popen[bytes] | None = None
        self._req_wfd = -1
        self._resp_rfd = -1
        self._init_resp: dict[str, Any] = {}

        running_as_root = os.geteuid() == 0
        if use_setpriv is None:
            use_setpriv = running_as_root

        self._tmp = tempfile.TemporaryDirectory(prefix=f"interactive-pipe-u{unpriv_uid}-")
        self._staging = Path(self._tmp.name)
        os.chmod(self._staging, 0o755)
        scratch_dir = self._staging / "scratch"
        scratch_dir.mkdir(exist_ok=True)
        if running_as_root and use_setpriv:
            os.chown(scratch_dir, unpriv_uid, unpriv_gid)
            os.chmod(scratch_dir, 0o700)
        else:
            os.chmod(scratch_dir, 0o700)

        req_rfd, req_wfd = _create_cloexec_pipe()
        resp_rfd, resp_wfd = _create_cloexec_pipe()
        try:
            py_cmd = [
                python_bin,
                "-I",
                "-W",
                "ignore",
                "-c",
                _INTERACTIVE_BOOTSTRAP,
                str(self._worker_script),
                str(self._snapshot_dir),
                str(scratch_dir),
                str(req_rfd),
                str(resp_wfd),
                str(-1 if pin_cpu is None else int(pin_cpu)),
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
            if pin_cpu is not None and shutil.which("taskset"):
                cmd = ["taskset", "-c", str(int(pin_cpu)), *cmd]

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

            # Deliver init configuration strictly over the private O_CLOEXEC pipe (zero on-disk init.json).
            init_msg = dict(init_payload)
            init_msg["cmd"] = "init"
            init_resp, _, _, _ = self.request(init_msg, timeout_sec=init_timeout_sec)
            self._init_resp = init_resp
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

    @property
    def init_response(self) -> dict[str, Any]:
        return self._init_resp

    @property
    def pid(self) -> int | None:
        return None if self._proc is None else self._proc.pid

    def _write_all(self, fd: int, data: bytes) -> None:
        view = memoryview(data)
        sent = 0
        while sent < len(view):
            n = os.write(fd, view[sent:])
            if n <= 0:
                raise OSError(errno.EIO, "short write to interactive worker")
            sent += n

    def _update_audit(self, audit: dict[str, Any], uid: int) -> None:
        snap = inspect_uid_proc_state(uid)
        if not snap.get("available"):
            return
        audit["samples"] = audit.get("samples", 0) + 1
        audit["max_pid_count"] = max(audit.get("max_pid_count", 0), int(snap["pid_count"]))
        audit["max_threads"] = max(audit.get("max_threads", 0), int(snap["max_threads"]))
        audit["max_total_threads"] = max(
            audit.get("max_total_threads", 0), int(snap["total_threads"])
        )
        seen_cpus = set(audit.get("cpus_allowed_seen", []))
        seen_cpus.update(snap.get("cpus_allowed", []))
        audit["cpus_allowed_seen"] = sorted(seen_cpus)
        if snap["min_seccomp"] >= 0:
            prev = audit.get("min_seccomp", 99)
            audit["min_seccomp"] = min(prev, int(snap["min_seccomp"]))

    def _read_exact(
        self,
        nbytes: int,
        deadline: float,
        *,
        audit_uid: int | None,
        audit_interval_s: float,
        audit_state: dict[str, Any],
    ) -> bytes:
        if nbytes == 0:
            return b""
        buf = bytearray()
        sel = selectors.DefaultSelector()
        try:
            sel.register(self._resp_rfd, selectors.EVENT_READ)
            while len(buf) < nbytes:
                if audit_uid is not None:
                    self._update_audit(audit_state, audit_uid)
                rem = deadline - time.monotonic()
                if rem <= 0:
                    raise TimeoutError("interactive worker timed out waiting for response")
                wait = min(rem, audit_interval_s) if audit_uid is not None else min(rem, 0.25)
                events = sel.select(timeout=wait)
                if not events:
                    if self._proc is not None and self._proc.poll() is not None:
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
                                err_txt = self._proc.stderr.read().decode("utf-8", errors="replace")[-1200:]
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
                            self._proc.wait(timeout=3)
                            err_txt = self._proc.stderr.read().decode("utf-8", errors="replace")[-1200:]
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
        audit_proc: bool = False,
        audit_interval_s: float = 0.015,
    ) -> tuple[dict[str, Any], bytes, int, dict[str, Any]]:
        """Send a request frame and return `(resp_header, resp_bin, elapsed_ns, proc_audit)`."""
        if self._closed:
            raise RuntimeError("interactive worker is closed")
        req_msg = dict(header)
        req_msg["run_nonce"] = self._run_nonce
        hdr_bytes = json.dumps(req_msg, ensure_ascii=False).encode("utf-8")
        frame_hdr = _HDR_STRUCT.pack(len(hdr_bytes), len(bin_payload))

        audit_state: dict[str, Any] = {}
        audit_uid = self._unpriv_uid if audit_proc else None
        worker_pid = self._proc.pid if self._proc is not None else None

        deadline = time.monotonic() + timeout_sec
        sched_before = _read_pid_schedstat_ns(worker_pid) if worker_pid is not None else None
        t0_ns = time.perf_counter_ns()
        self._write_all(self._req_wfd, frame_hdr)
        self._write_all(self._req_wfd, hdr_bytes)
        if bin_payload:
            self._write_all(self._req_wfd, bin_payload)

        raw_prefix = self._read_exact(
            _HDR_STRUCT.size,
            deadline,
            audit_uid=audit_uid,
            audit_interval_s=audit_interval_s,
            audit_state=audit_state,
        )
        json_len, bin_len = _HDR_STRUCT.unpack(raw_prefix)
        if json_len > self._max_frame_bytes or bin_len > self._max_frame_bytes:
            raise RuntimeError(
                f"interactive worker frame exceeded limit: json={json_len}, bin={bin_len}"
            )
        resp_hdr_bytes = self._read_exact(
            json_len,
            deadline,
            audit_uid=audit_uid,
            audit_interval_s=audit_interval_s,
            audit_state=audit_state,
        )
        resp_bin = self._read_exact(
            bin_len,
            deadline,
            audit_uid=audit_uid,
            audit_interval_s=audit_interval_s,
            audit_state=audit_state,
        )
        wall_ns = time.perf_counter_ns() - t0_ns
        sched_after = _read_pid_schedstat_ns(worker_pid) if worker_pid is not None else None

        if sched_before is not None and sched_after is not None:
            d_run = max(0, sched_after[0] - sched_before[0])
            d_wait = max(0, sched_after[1] - sched_before[1])
            # Kernel-accounted active time: >= actual CPU run_ns AND charges 100% of voluntary sleep/wait,
            # while subtracting only kernel-verified TASK_RUNNING runqueue preemption steal from busy hosts.
            elapsed_ns = max(d_run, wall_ns - d_wait)
            audit_state["wall_ns"] = wall_ns
            audit_state["run_ns"] = d_run
            audit_state["rq_wait_ns"] = d_wait
        else:
            elapsed_ns = wall_ns
            audit_state["wall_ns"] = wall_ns

        if audit_uid is not None:
            self._update_audit(audit_state, audit_uid)

        resp_obj = json.loads(resp_hdr_bytes.decode("utf-8"))
        if not isinstance(resp_obj, dict) or resp_obj.get("run_nonce") != self._run_nonce:
            raise RuntimeError("interactive worker response nonce mismatch")
        return resp_obj, resp_bin, elapsed_ns, audit_state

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
        for dirpath, _dirnames, _filenames in os.walk(self._staging, topdown=True):
            try:
                os.chmod(dirpath, 0o700)
            except OSError:
                pass
        self._tmp.cleanup()
