#!/usr/bin/env python3
"""Optional O_CLOEXEC parent-to-child pipe observation channel for non-root verifiers.

Complements `verifier_lib.py` by transporting raw worker observations back to the
trusted root parent over a dedicated parent-owned pipe descriptor instead of a
worker-writable output file:
- All pipe ends are created with O_CLOEXEC so unrelated parent descriptors never
  leak across execve into untrusted candidate code.
- Only the single observation write end is explicitly inherited via `pass_fds`.
- Separates observation transport from stdout/stderr noise (with concurrent
  non-blocking selector polling to avoid pipe-buffer deadlocks) without relying
  on a worker-writable output file. Because candidate code runs in-process
  inside the worker, callers must still keep all grading in the root parent and
  run `verifier_lib.terminate_agent_processes` afterward (e.g., to reap any
  grandchild that called `setsid()`).
- Output size (`max_output_bytes`), wall-clock timeout (`timeout_sec`, killing
  the worker's process group), and per-run nonce binding (`run_nonce`) are
  enforced fail-closed in the parent.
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
import subprocess
import sys
import tempfile
import time
from typing import Any

_PIPE_WORKER_BOOTSTRAP = """
import runpy
import sys

worker_script, snapshot_dir, input_path, output_fd = sys.argv[1:5]
# Append candidate snapshot AFTER stdlib and root-owned site-packages so
# candidate files cannot shadow top-level dependencies (torch, numpy, ray, etc.).
sys.path.append(snapshot_dir)
sys.argv = [worker_script, "--input", input_path, "--output-fd", output_fd]
runpy.run_path(worker_script, run_name="__main__")
""".strip()

DEFAULT_MAX_OUTPUT_BYTES = 16 * 1024 * 1024


def create_cloexec_pipe() -> tuple[int, int]:
    """Create a unidirectional (read_fd, write_fd) pipe with O_CLOEXEC on both ends."""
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


def write_observation_fd(output_fd: int, payload: dict[str, Any]) -> None:
    """Serialize a JSON object to the inherited observation pipe FD and close it."""
    if not isinstance(payload, dict):
        raise ValueError("observation payload must be a JSON object")
    encoded = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    view = memoryview(encoded)
    written = 0
    try:
        while written < len(encoded):
            n = os.write(output_fd, view[written:])
            if n <= 0:
                raise OSError(errno.EIO, "short write to observation pipe")
            written += n
    finally:
        os.close(output_fd)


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
    """Restore owner permissions on real directories under root_dir without following symlinks."""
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
                # Never follow symlinks or chmod non-directories.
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


def run_unprivileged_observation_worker_pipe(
    worker_script: Path,
    candidate_snapshot_dir: Path,
    input_payload: dict[str, Any],
    *,
    work_dir: Path | None = None,
    python_bin: str = sys.executable,
    timeout_sec: float = 180.0,
    unpriv_uid: int = 65534,
    unpriv_gid: int = 65534,
    extra_env: dict[str, str] | None = None,
    use_setpriv: bool | None = None,
    required_keys: tuple[str, ...] = (),
    require_nonce: bool = True,
    max_output_bytes: int = DEFAULT_MAX_OUTPUT_BYTES,
    max_stream_bytes: int = 4 * 1024 * 1024,
) -> dict[str, Any]:
    """Run an observation-only worker using an O_CLOEXEC parent-to-child result pipe.

    The worker receives `--input <readonly-json>` and `--output-fd <int>` (also
    exposed as `VERIFIER_OUTPUT_FD`). All other parent descriptors stay closed
    across execve via O_CLOEXEC / `close_fds=True`.
    """
    if timeout_sec <= 0:
        raise ValueError("timeout_sec must be > 0")
    if max_output_bytes <= 0:
        raise ValueError("max_output_bytes must be > 0")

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
        owned_tmp = tempfile.TemporaryDirectory(prefix="verifier-pipe-worker-")
        staging = Path(owned_tmp.name)
    else:
        staging = Path(work_dir)
        staging.mkdir(parents=True, exist_ok=True)

    read_fd = -1
    write_fd = -1
    try:
        os.chmod(staging, 0o755)
        in_dir = staging / "in"
        scratch_dir = staging / "scratch"
        in_dir.mkdir(exist_ok=True)
        scratch_dir.mkdir(exist_ok=True)

        run_nonce = secrets.token_hex(16)
        payload = {"run_nonce": run_nonce, **input_payload}
        _chmod_dirs_nofollow(in_dir, 0o755)
        input_path = in_dir / "input.json"
        if input_path.exists() or input_path.is_symlink():
            input_path.unlink()
        input_path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
        os.chmod(input_path, 0o444)
        _chmod_dirs_nofollow(in_dir, 0o555)

        if running_as_root and use_setpriv:
            os.chown(scratch_dir, unpriv_uid, unpriv_gid)
        os.chmod(scratch_dir, 0o700)

        read_fd, write_fd = create_cloexec_pipe()
        os.set_blocking(read_fd, False)

        clean_env = {
            "PATH": "/usr/local/bin:/usr/bin:/bin",
            "HOME": str(scratch_dir),
            "TMPDIR": str(scratch_dir),
            "PYTHONNOUSERSITE": "1",
            "PYTHONDONTWRITEBYTECODE": "1",
            "VERIFIER_OUTPUT_FD": str(write_fd),
        }
        if extra_env:
            clean_env.update(extra_env)
            clean_env["VERIFIER_OUTPUT_FD"] = str(write_fd)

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
            _PIPE_WORKER_BOOTSTRAP,
            str(worker_script),
            str(candidate_snapshot_dir),
            str(input_path),
            str(write_fd),
        ])

        proc = subprocess.Popen(
            cmd,
            cwd=str(scratch_dir),
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            close_fds=True,
            pass_fds=(write_fd,),
            start_new_session=True,
        )
        # Close parent's copy of write_fd immediately so EOF occurs on child exit.
        os.close(write_fd)
        write_fd = -1

        assert proc.stdout is not None and proc.stderr is not None
        stdout_fd = proc.stdout.fileno()
        stderr_fd = proc.stderr.fileno()
        os.set_blocking(stdout_fd, False)
        os.set_blocking(stderr_fd, False)

        obs_chunks: list[bytes] = []
        obs_size = 0
        stdout_chunks: list[bytes] = []
        stdout_size = 0
        stderr_chunks: list[bytes] = []
        stderr_size = 0
        deadline = time.monotonic() + timeout_sec

        sel = selectors.DefaultSelector()
        try:
            sel.register(read_fd, selectors.EVENT_READ, data="obs")
            sel.register(stdout_fd, selectors.EVENT_READ, data="stdout")
            sel.register(stderr_fd, selectors.EVENT_READ, data="stderr")

            while sel.get_map():
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    _kill_process_group(proc)
                    raise subprocess.TimeoutExpired(cmd, timeout_sec)
                events = sel.select(timeout=min(remaining, 0.25))
                if not events:
                    if proc.poll() is not None and time.monotonic() >= deadline:
                        _kill_process_group(proc)
                        raise subprocess.TimeoutExpired(cmd, timeout_sec)
                    continue

                for key, _mask in events:
                    tag = key.data
                    fd = key.fileobj
                    assert isinstance(fd, int)
                    try:
                        chunk = os.read(fd, 65536)
                    except BlockingIOError:
                        continue
                    except OSError as exc:
                        if exc.errno in (errno.EAGAIN, errno.EINTR):
                            continue
                        chunk = b""

                    if not chunk:
                        sel.unregister(fd)
                        continue

                    if tag == "obs":
                        obs_size += len(chunk)
                        if obs_size > max_output_bytes:
                            _kill_process_group(proc)
                            raise RuntimeError(
                                f"worker observation pipe exceeded max_output_bytes ({max_output_bytes})"
                            )
                        obs_chunks.append(chunk)
                    elif tag == "stdout":
                        if stdout_size < max_stream_bytes:
                            keep = chunk[: max_stream_bytes - stdout_size]
                            stdout_chunks.append(keep)
                            stdout_size += len(keep)
                    elif tag == "stderr":
                        if stderr_size < max_stream_bytes:
                            keep = chunk[: max_stream_bytes - stderr_size]
                            stderr_chunks.append(keep)
                            stderr_size += len(keep)

            remaining = max(0.0, deadline - time.monotonic())
            try:
                returncode = proc.wait(timeout=remaining)
            except subprocess.TimeoutExpired:
                _kill_process_group(proc)
                raise
        finally:
            sel.close()
            if proc.stdout is not None:
                proc.stdout.close()
            if proc.stderr is not None:
                proc.stderr.close()

        stdout_text = b"".join(stdout_chunks).decode("utf-8", errors="replace")
        stderr_text = b"".join(stderr_chunks).decode("utf-8", errors="replace")
        if returncode != 0:
            raise RuntimeError(
                f"observation worker exited with status {returncode}: "
                f"stderr={stderr_text[-1000:]!r}"
            )

        raw_bytes = b"".join(obs_chunks)
        if not raw_bytes:
            raise RuntimeError("worker wrote no observations to O_CLOEXEC pipe")

        observations = json.loads(raw_bytes.decode("utf-8"))
        if not isinstance(observations, dict):
            raise RuntimeError("worker observation output must be a JSON object")
        if require_nonce:
            if observations.get("run_nonce") != run_nonce:
                raise RuntimeError("worker observation run_nonce missing or mismatch")
        elif "run_nonce" in observations and observations["run_nonce"] != run_nonce:
            raise RuntimeError("worker observation run_nonce mismatch")
        missing = [k for k in required_keys if k not in observations]
        if missing:
            raise RuntimeError(f"worker observation output missing required keys: {missing}")

        return {
            "returncode": returncode,
            "run_nonce": run_nonce,
            "observations": observations,
            "stdout": stdout_text,
            "stderr": stderr_text,
        }
    finally:
        if read_fd >= 0:
            try:
                os.close(read_fd)
            except OSError:
                pass
        if write_fd >= 0:
            try:
                os.close(write_fd)
            except OSError:
                pass
        if owned_tmp is not None:
            _chmod_dirs_nofollow(staging, 0o700)
            owned_tmp.cleanup()
