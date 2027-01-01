#!/usr/bin/env python3
"""Root-side parent verifier for DeepSpeed pipelined ZIP/CRC32 checkpointing.

Threat-model defenses:
- Executes strictly as root; never imports or executes candidate code in the parent.
- Snapshots `/workspace/DeepSpeed/deepspeed` via `copy_tree_nofollow(..., strict=True)` into a
  root-owned read-only directory and overlays the image's pristine prebuilt DeepNVMe C++ ops
  (`async_io_op*.so`, `pin_memory_op*.so`, `git_version_info_installed.py`) from root-only
  `/opt/deepspeed-orig/deepspeed` so candidate cannot backdoor native I/O handles.
- Strictly separates baseline (`uid=65533`) and candidate (`uid=65534`) phases in alternating
  non-overlapping blocks (`B1 -> C1 -> B2 -> C2`) bracketed by 4-thread CPU+DRAM-bandwidth
  calibration probes: zero `uid=65534` processes are alive during any baseline block or probe
  (verified via `/proc` UID scan after reaping).
- Owns 100% of aligned write capture inside a parent-only memory buffer over `O_CLOEXEC` pipes
  (worker has zero `memfd` and zero self-reported counters), atomically seals the parent sink and
  captures the unaligned tail via `O_NOFOLLOW` FD before stopping the clock (preventing early ACK
  and path TOCTOU without process suspension), verifies `zipfile.ZipFile.testzip() is None` +
  binary local-header/data-descriptor CRC32s + independent `torch.load(..., weights_only=True)`
  bitwise parity + shared-storage aliasing, and monitors live `VmRSS + VmSwap`, `VmHWM`
  monotonicity (catching `/proc/self/clear_refs` tampering), process count (`== 1`),
  `/proc/<pid>/fd` (`memfd:` prohibition), and scratch files via a high-frequency parent sampler
  thread across all PIDs of the worker UID.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import errno
import fcntl
import glob
import io
import json
import math
import os
from pathlib import Path
import pwd
import secrets
import selectors
import shutil
import signal
import stat
import statistics
import struct
import subprocess
import sys
import tempfile
import threading
import time
from typing import Any
import zlib

import torch

TESTS_DIR = Path(__file__).resolve().parent
if str(TESTS_DIR) not in sys.path:
    sys.path.insert(0, str(TESTS_DIR))

import float_reward
import verifier_lib
import verifier_pipe
import workload_gen

WORKSPACE_DIR = Path("/workspace/DeepSpeed")
ORIG_ROOT_DIR = Path("/opt/deepspeed-orig")
ORIG_DEEPSPEED_DIR = ORIG_ROOT_DIR / "deepspeed"
LOGS_DIR = Path("/logs/verifier")
REWARD_TXT = LOGS_DIR / "reward.txt"
METRICS_JSON = LOGS_DIR / "metrics.json"

# Exact upstream symlinks shipped inside deepspeedai/DeepSpeed@85c9a83c7440638c1f2613fa1fff78a5abee09d0.
# Any other symlink or redirected target under /workspace/DeepSpeed/deepspeed is rejected fail-closed.
UPSTREAM_DEEPSPEED_SYMLINKS: dict[str, str] = {
    "accelerator": "../accelerator/",
    "ops/csrc": "../../csrc",
    "ops/op_builder": "../../op_builder",
}

TIMED_PINNED_BYTES = 64 << 20
TIMED_ALIGNMENT = 4096
SINK_CAP_BYTES = 264 << 20
F_SETPIPE_SZ = 1031

OP_WRITE = 1
OP_IDLE_WAIT = 2
IO_LANES = 4
_HDR_FMT = "<BQQ"
_HDR_SIZE = struct.calcsize(_HDR_FMT)

WARMUP_ROUNDS = 1
ALTERNATING_BLOCKS = 2
ROUNDS_PER_BLOCK = 3  # 2 blocks * 3 rounds = 6 timed rounds per arm

# Smooth C0-continuous roofline scoring parameters (calibrated on 8-vCPU container matching task.toml).
# Score is strictly 0.0 at speedup <= SPEEDUP_FLOOR and rises continuously without any step jump.
SPEEDUP_FLOOR = 1.05
SPEEDUP_CEIL = 2.85
RSS_MIN_SAVINGS_MIB = 32.0
RSS_HARD_OVERHEAD_MIB = 32.0
MAX_SCRATCH_STRAY_BYTES = 64 << 10

MAX_CPU_PROBE_DRIFT = 0.12
MAX_BASE_BLOCK_DRIFT = 0.18
MAX_BASE_INTRA_SPREAD = 1.40
MAX_PROBE_ATTEMPTS = 8
MAX_FRAME_BYTES = 8 * 1024 * 1024

BASELINE_UNPRIV_UID = 65533
BASELINE_UNPRIV_GID = 65533
CANDIDATE_UNPRIV_UID = 65534
CANDIDATE_UNPRIV_GID = 65534

_WORKER_BOOTSTRAP = """
import runpy
import sys

worker_script, snapshot_dir, mode, session_nonce, cmd_fd, obs_fd, io_w_fds, io_ack_r_fds, work_dir = sys.argv[1:10]
sys.path.append(snapshot_dir)
sys.argv = [
    worker_script,
    "--mode", mode,
    "--session-nonce", session_nonce,
    "--cmd-fd", cmd_fd,
    "--obs-fd", obs_fd,
    "--io-w-fds", io_w_fds,
    "--io-ack-r-fds", io_ack_r_fds,
    "--work-dir", work_dir,
]
runpy.run_path(worker_script, run_name="__main__")
""".strip()


def _write_metrics(data: dict[str, Any]) -> None:
    tmp_path = LOGS_DIR / f".metrics.{os.getpid()}.tmp"
    tmp_path.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.chmod(tmp_path, 0o644)
    os.replace(tmp_path, METRICS_JSON)


_PROBE_CHUNKS: list[bytearray] | None = None


def _cpu_mem_hardware_probe(repeats: int = 9) -> float:
    """4-thread warmed CRC32 CPU probe (256 MiB CRC32/sample, median of 9, immune to L3 eviction)."""
    global _PROBE_CHUNKS
    if _PROBE_CHUNKS is None:
        _PROBE_CHUNKS = [bytearray(os.urandom(1 << 16)) * 32 for _ in range(4)]
    chunks = _PROBE_CHUNKS

    def _work(idx: int) -> int:
        mv = memoryview(chunks[idx])
        crc = 0
        for _ in range(32):
            crc = zlib.crc32(mv, crc) & 0xFFFFFFFF
        return crc

    samples: list[float] = []
    with ThreadPoolExecutor(max_workers=4) as pool:
        for _ in range(3):
            list(pool.map(_work, range(4)))
        for _ in range(repeats):
            t0 = time.perf_counter()
            crcs = list(pool.map(_work, range(4)))
            t1 = time.perf_counter()
            if len(crcs) != 4:
                raise RuntimeError("hardware probe worker mismatch")
            samples.append(t1 - t0)
    return float(statistics.median(samples))


def _scan_uid_procs(target_uid: int) -> list[tuple[int, dict[str, int]]]:
    """Scan /proc for every process whose real/effective/saved UID equals target_uid."""
    found: list[tuple[int, dict[str, int]]] = []
    try:
        entries = os.listdir("/proc")
    except OSError:
        return found
    for name in entries:
        if not name.isdigit():
            continue
        pid = int(name)
        try:
            text = Path(f"/proc/{pid}/status").read_text(encoding="utf-8", errors="ignore")
        except OSError:
            continue
        uid_match = False
        stats: dict[str, int] = {}
        for line in text.splitlines():
            if line.startswith("Uid:"):
                parts = line.split()[1:]
                if any(int(p) == target_uid for p in parts[:4]):
                    uid_match = True
            elif line.startswith(("VmHWM:", "VmRSS:", "VmSwap:", "RssAnon:", "RssFile:", "RssShmem:")):
                key, rest = line.split(":", 1)
                toks = rest.strip().split()
                if toks and toks[0].isdigit():
                    stats[key] = int(toks[0])
        if uid_match:
            found.append((pid, stats))
    return found


def _assert_zero_uid_processes(uid: int) -> None:
    """Terminate all processes of `uid` and verify strictly zero remain in /proc."""
    verifier_lib.terminate_agent_processes(uid, max_rounds=60)
    remaining = _scan_uid_procs(uid)
    if remaining:
        pids = [pid for pid, _ in remaining]
        raise RuntimeError(f"phase isolation violated: uid={uid} still has live pids {pids}")


def _count_pid_fds(pid: int) -> int:
    return len(os.listdir(f"/proc/{pid}/fd"))


def _audit_worker_fds_and_scratch(uid: int, scratch_dir: Path, allowed_out_path: Path | None) -> None:
    """Reject extra child processes, memfd evasion, and large stray scratch files."""
    procs = _scan_uid_procs(uid)
    if len(procs) > 1:
        raise ValueError(f"unexpected child processes detected for uid={uid}: pids={[p for p, _ in procs]}")
    for pid, _ in procs:
        fd_dir = Path(f"/proc/{pid}/fd")
        try:
            fd_names = os.listdir(fd_dir)
        except OSError:
            continue
        for fd_name in fd_names:
            try:
                target = os.readlink(fd_dir / fd_name)
            except OSError:
                continue
            if "memfd:" in target:
                raise ValueError(f"disallowed anonymous memfd detected in worker uid={uid}: {target!r}")
    resolved_allowed = allowed_out_path.resolve() if allowed_out_path is not None else None
    for entry in scratch_dir.iterdir():
        st = entry.lstat()
        if stat.S_ISLNK(st.st_mode):
            raise ValueError(f"disallowed symlink in worker scratch directory: {entry.name!r}")
        if stat.S_ISREG(st.st_mode):
            if resolved_allowed is not None and entry.resolve() == resolved_allowed:
                continue
            if st.st_size > MAX_SCRATCH_STRAY_BYTES:
                raise ValueError(
                    f"disallowed large scratch file in worker directory: {entry.name!r} size={st.st_size}"
                )


class _UidMemorySampler:
    """High-frequency parent-side memory & process-count monitor across ALL PIDs of target_uid.

    Defeats `/proc/self/clear_refs` tampering both by sampling live `VmRSS + VmSwap` every 1 ms
    and by asserting `VmHWM` is monotonically non-decreasing for the worker PID.
    """

    def __init__(self, target_uid: int, primary_pid: int, interval_sec: float = 0.001) -> None:
        self._uid = int(target_uid)
        self._primary_pid = int(primary_pid)
        self._interval = float(interval_sec)
        self._stop_ev = threading.Event()
        self._thread: threading.Thread | None = None
        self.peak_live_rss_kib = 0
        self.peak_hwm_kib = 0
        self.max_proc_count = 0
        self.samples = 0
        self.clear_refs_tamper = False
        self._last_primary_hwm_kib = 0

    def _sample_once(self) -> None:
        procs = _scan_uid_procs(self._uid)
        if not procs:
            return
        self.samples += 1
        if len(procs) > self.max_proc_count:
            self.max_proc_count = len(procs)
        live_sum = 0
        hwm_sum = 0
        for pid, st in procs:
            live_sum += st.get("VmRSS", 0) + st.get("VmSwap", 0)
            p_hwm = st.get("VmHWM", 0)
            hwm_sum += p_hwm
            if pid == self._primary_pid:
                # Linux per-CPU rss_stat sync can jitter VmHWM by a few MiB; a >= 16 MiB drop
                # proves a /proc/self/clear_refs reset.
                if self._last_primary_hwm_kib > 0 and p_hwm + (16 << 10) < self._last_primary_hwm_kib:
                    self.clear_refs_tamper = True
                if p_hwm > self._last_primary_hwm_kib:
                    self._last_primary_hwm_kib = p_hwm
        if live_sum > self.peak_live_rss_kib:
            self.peak_live_rss_kib = live_sum
        if hwm_sum > self.peak_hwm_kib:
            self.peak_hwm_kib = hwm_sum

    def _run(self) -> None:
        while not self._stop_ev.is_set():
            self._sample_once()
            self._stop_ev.wait(self._interval)
        self._sample_once()

    def start(self) -> None:
        self._sample_once()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def stop(self) -> dict[str, Any]:
        self._stop_ev.set()
        if self._thread is not None:
            self._thread.join(timeout=5.0)
            self._thread = None
        self._sample_once()
        peak_kib = max(self.peak_live_rss_kib, self.peak_hwm_kib)
        return {
            "peak_rss_mib": peak_kib / 1024.0,
            "peak_live_rss_mib": self.peak_live_rss_kib / 1024.0,
            "peak_hwm_mib": self.peak_hwm_kib / 1024.0,
            "max_proc_count": self.max_proc_count,
            "samples": self.samples,
            "clear_refs_tamper": self.clear_refs_tamper,
        }


class _ParentIOSink:
    """Trusted root-parent 4-lane aligned I/O receiver over O_CLOEXEC pipes.

    Receives every `dnvme_handle.async_pwrite` window into a parent-only bytearray (zero worker
    memfd, zero worker-controlled counters) and tracks write_calls, aligned_end, idle_waits,
    in-flight count, and parent-armed error injection strictly inside the root parent.
    """

    def __init__(self, io_rs: list[int], ack_ws: list[int], buf: bytearray) -> None:
        self._io_rs = [int(fd) for fd in io_rs]
        self._io_r_files = [io.FileIO(fd, mode="rb", closefd=False) for fd in self._io_rs]
        self._ack_ws = [int(fd) for fd in ack_ws]
        self.buf = buf
        self._mv = memoryview(buf)
        self._lock = threading.Lock()
        self.write_calls = 0
        self.aligned_end = 0
        self.idle_waits = 0
        self.errors_injected = 0
        self._in_flight_count = 0
        self.protocol_error: str | None = None
        self._arm_error = False
        self._sealed = False
        self._threads = [
            threading.Thread(target=self._serve_lane, args=(i,), daemon=True)
            for i in range(len(self._io_rs))
        ]
        for t in self._threads:
            t.start()

    def reset_round(self) -> None:
        with self._lock:
            self.write_calls = 0
            self.aligned_end = 0
            self.idle_waits = 0
            self.errors_injected = 0
            self.protocol_error = None
            self._arm_error = False
            self._sealed = False
            self.buf[:4096] = b"\x00" * 4096

    def seal_round(self) -> dict[str, Any]:
        """Atomically seal the parent capture buffer at reply time so no post-reply write can land."""
        with self._lock:
            self._sealed = True
            return {
                "write_calls": self.write_calls,
                "aligned_end": self.aligned_end,
                "idle_waits": self.idle_waits,
                "errors_injected": self.errors_injected,
                "in_flight": self._in_flight_count > 0,
                "protocol_error": self.protocol_error,
            }

    def arm_error_injection(self) -> None:
        with self._lock:
            self._arm_error = True
            self.errors_injected = 0
            self.idle_waits = 0
            self.protocol_error = None

    def snapshot_state(self) -> dict[str, Any]:
        with self._lock:
            return {
                "write_calls": self.write_calls,
                "aligned_end": self.aligned_end,
                "idle_waits": self.idle_waits,
                "errors_injected": self.errors_injected,
                "in_flight": self._in_flight_count > 0,
                "protocol_error": self.protocol_error,
            }

    def _read_exact(self, lane: int, n: int) -> bytes | None:
        fd = self._io_rs[lane]
        chunks: list[bytes] = []
        got = 0
        while got < n:
            part = os.read(fd, min(1 << 20, n - got))
            if not part:
                if got == 0:
                    return None
                raise EOFError("truncated frame on parent I/O pipe")
            chunks.append(part)
            got += len(part)
        return chunks[0] if len(chunks) == 1 else b"".join(chunks)

    def _read_into_buf(self, lane: int, offset: int, nbytes: int, discard: bool) -> None:
        if discard:
            fd = self._io_rs[lane]
            got = 0
            while got < nbytes:
                part = os.read(fd, min(1 << 20, nbytes - got))
                if not part:
                    raise EOFError("truncated payload on parent I/O pipe")
                got += len(part)
            return
        rfile = self._io_r_files[lane]
        got = 0
        end = offset + nbytes
        while got < nbytes:
            n = rfile.readinto(self._mv[offset + got : end])
            if not n:
                raise EOFError("truncated payload on parent I/O pipe")
            got += n

    def _send_ack(self, lane: int, byte_val: bytes) -> None:
        os.write(self._ack_ws[lane], byte_val)

    def _serve_lane(self, lane: int) -> None:
        try:
            while True:
                hdr = self._read_exact(lane, _HDR_SIZE)
                if hdr is None:
                    return
                op, offset, nbytes = struct.unpack(_HDR_FMT, hdr)
                if op == OP_IDLE_WAIT:
                    with self._lock:
                        self.idle_waits += 1
                    self._send_ack(lane, b"I")
                    continue
                if op != OP_WRITE:
                    with self._lock:
                        self.protocol_error = f"invalid I/O op: {op}"
                    self._send_ack(lane, b"X")
                    return
                if (
                    nbytes == 0
                    or nbytes > TIMED_PINNED_BYTES
                    or (nbytes % TIMED_ALIGNMENT) != 0
                    or (offset % TIMED_ALIGNMENT) != 0
                    or offset + nbytes > len(self.buf)
                ):
                    with self._lock:
                        self.protocol_error = (
                            f"invalid write bounds: offset={offset} nbytes={nbytes} cap={len(self.buf)}"
                        )
                    self._send_ack(lane, b"X")
                    return
                with self._lock:
                    if self._sealed:
                        if self.protocol_error is None:
                            self.protocol_error = "post-reply write detected after round seal"
                        discard_write = True
                        inject_err = False
                    else:
                        self._in_flight_count += 1
                        inject_err = self._arm_error
                        if inject_err:
                            self._arm_error = False
                        discard_write = inject_err
                try:
                    self._read_into_buf(lane, offset, nbytes, discard=discard_write)
                finally:
                    with self._lock:
                        if not discard_write or inject_err:
                            self._in_flight_count = max(0, self._in_flight_count - 1)
                with self._lock:
                    if self._sealed:
                        if self.protocol_error is None:
                            self.protocol_error = "post-reply write completed after round seal"
                    elif inject_err:
                        self.errors_injected += 1
                    else:
                        self.write_calls += 1
                        if offset + nbytes > self.aligned_end:
                            self.aligned_end = offset + nbytes
                self._send_ack(lane, b"X" if self._sealed else (b"E" if inject_err else b"K"))
        except Exception as exc:
            with self._lock:
                if self.protocol_error is None:
                    self.protocol_error = f"I/O sink lane {lane} error: {exc}"

    def close(self) -> None:
        for f in self._io_r_files:
            try:
                f.close()
            except OSError:
                pass
        for fd in (*self._io_rs, *self._ack_ws):
            try:
                os.close(fd)
            except OSError:
                pass
        for t in self._threads:
            t.join(timeout=2.0)


def _speedup_roofline(speedup: float) -> float:
    """Strictly C0-continuous log-speedup roofline: 0.0 at <= SPEEDUP_FLOOR, 1.0 at >= SPEEDUP_CEIL."""
    if not math.isfinite(speedup) or speedup <= SPEEDUP_FLOOR:
        return 0.0
    if speedup >= SPEEDUP_CEIL:
        return 1.0
    val = math.log(speedup / SPEEDUP_FLOOR) / math.log(SPEEDUP_CEIL / SPEEDUP_FLOOR)
    return min(1.0, max(0.0, val))


def _stage_readonly_worker_files(dst_dir: Path) -> None:
    dst_dir.mkdir(parents=True, exist_ok=True)
    os.chmod(dst_dir, 0o755)
    for name in ("worker.py", "workload_gen.py"):
        src = TESTS_DIR / name
        dst = dst_dir / src.name
        shutil.copyfile(src, dst)
        os.chmod(dst, 0o444)
    os.chmod(dst_dir, 0o555)


def _snapshot_deepspeed_tree(src_ds_dir: Path, dst_ds_dir: Path) -> dict[str, int]:
    """Snapshot a DeepSpeed `deepspeed/` tree safely with strict O_NOFOLLOW semantics."""
    src_root_st = src_ds_dir.lstat()
    if not stat.S_ISDIR(src_root_st.st_mode):
        raise ValueError(f"deepspeed source is not a directory: {src_ds_dir}")

    # Pass 1: Full-tree lstat/symlink/special-file audit (followlinks=False).
    for dirpath, dirnames, filenames in os.walk(src_ds_dir, followlinks=False):
        rel_dir = Path(dirpath).relative_to(src_ds_dir)
        for name in list(dirnames) + list(filenames):
            entry = Path(dirpath) / name
            rel = (rel_dir / name).as_posix() if str(rel_dir) != "." else name
            st = entry.lstat()
            if stat.S_ISLNK(st.st_mode):
                target = os.readlink(entry)
                expected = UPSTREAM_DEEPSPEED_SYMLINKS.get(rel)
                if expected is None or target != expected:
                    raise ValueError(f"rejected unsafe symlink {rel!r} -> {target!r}")
                if name in dirnames:
                    dirnames.remove(name)
            elif not (stat.S_ISDIR(st.st_mode) or stat.S_ISREG(st.st_mode)):
                raise ValueError(f"rejected unsafe special file {rel!r}")

    # Pass 2: Copy all non-symlink subtrees/files using verifier_lib.copy_tree_nofollow(strict=True).
    dst_ds_dir.mkdir(parents=True, exist_ok=True)
    os.chmod(dst_ds_dir, 0o755)
    files_copied = 0

    def _copy_regular_file_nofollow(src_file: Path, dst_file: Path) -> None:
        nonlocal files_copied
        fd = os.open(str(src_file), os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
        try:
            st = os.fstat(fd)
            if not stat.S_ISREG(st.st_mode):
                raise ValueError(f"rejected non-regular file: {src_file}")
            out_fd = os.open(str(dst_file), os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o444)
            try:
                while True:
                    chunk = os.read(fd, 1 << 20)
                    if not chunk:
                        break
                    view = memoryview(chunk)
                    while len(view) > 0:
                        w = os.write(out_fd, view)
                        view = view[w:]
            finally:
                os.close(out_fd)
            os.chown(dst_file, 0, 0)
            os.chmod(dst_file, 0o444)
            files_copied += 1
        finally:
            os.close(fd)

    for child in sorted(src_ds_dir.iterdir(), key=lambda p: p.name):
        name = child.name
        if name == "accelerator":
            continue
        st = child.lstat()
        dst_child = dst_ds_dir / name
        if name == "ops":
            dst_child.mkdir(parents=True, exist_ok=True)
            os.chmod(dst_child, 0o755)
            for ops_child in sorted(child.iterdir(), key=lambda p: p.name):
                if ops_child.name in ("csrc", "op_builder"):
                    continue
                ops_st = ops_child.lstat()
                ops_dst = dst_child / ops_child.name
                if stat.S_ISDIR(ops_st.st_mode):
                    rep = verifier_lib.copy_tree_nofollow(ops_child, ops_dst, strict=True)
                    files_copied += int(rep["files_copied"])
                elif stat.S_ISREG(ops_st.st_mode):
                    _copy_regular_file_nofollow(ops_child, ops_dst)
                else:
                    raise ValueError(f"rejected unsafe entry under ops/: {ops_child.name!r}")
        elif stat.S_ISDIR(st.st_mode):
            rep = verifier_lib.copy_tree_nofollow(child, dst_child, strict=True)
            files_copied += int(rep["files_copied"])
        elif stat.S_ISREG(st.st_mode):
            _copy_regular_file_nofollow(child, dst_child)
        else:
            raise ValueError(f"rejected unsafe entry under deepspeed/: {name!r}")

    # Pass 3: Materialize pristine root-only upstream symlink targets (accelerator, ops/op_builder, ops/csrc).
    for orig_name, rel_dst in (
        ("accelerator", Path("accelerator")),
        ("op_builder", Path("ops/op_builder")),
        ("csrc", Path("ops/csrc")),
    ):
        rep = verifier_lib.copy_tree_nofollow(ORIG_ROOT_DIR / orig_name, dst_ds_dir / rel_dst, strict=True)
        files_copied += int(rep["files_copied"])
    os.chmod(dst_ds_dir / "ops", 0o555)
    os.chmod(dst_ds_dir, 0o555)
    return {"files_copied": files_copied}


def _overlay_trusted_prebuilt_ops(snapshot_ds_dir: Path) -> None:
    """Restore trusted prebuilt DeepNVMe C++ shared objects from root-only /opt/deepspeed-orig."""
    rel_patterns = (
        "ops/aio/async_io_op*.so",
        "ops/pin_memory/pin_memory_op*.so",
        "git_version_info_installed.py",
    )
    for pattern in rel_patterns:
        matches = sorted(glob.glob(str(ORIG_DEEPSPEED_DIR / pattern)))
        if not matches:
            raise RuntimeError(f"missing trusted prebuilt artifact matching {pattern} in {ORIG_DEEPSPEED_DIR}")
        for src_str in matches:
            src = Path(src_str)
            rel = src.relative_to(ORIG_DEEPSPEED_DIR)
            dst = snapshot_ds_dir / rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            os.chmod(dst.parent, 0o755)
            if dst.exists() or dst.is_symlink():
                os.chmod(dst, 0o600)
                dst.unlink()
            shutil.copyfile(src, dst)
            os.chown(dst, 0, 0)
            os.chmod(dst, 0o444)
            os.chmod(dst.parent, 0o555)


def _open_safe_regular_fd(path: Path, expected_parent: Path) -> tuple[int, int]:
    """Open path with O_RDONLY | O_NOFOLLOW inside expected_parent and return (fd, file_size)."""
    resolved_parent = expected_parent.resolve()
    if path.parent.resolve() != resolved_parent:
        raise ValueError(f"worker wrote outside scratch directory: {path}")
    fd = os.open(str(path), os.O_RDONLY | os.O_NOFOLLOW)
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode):
            raise ValueError(f"written checkpoint path is not a regular file: {path}")
        return fd, int(st.st_size)
    except Exception:
        os.close(fd)
        raise


class _PipeWorkerSession:
    """Parent-side controller for an unprivileged worker over O_CLOEXEC pipes + parent I/O sink."""

    def __init__(
        self,
        *,
        mode: str,
        worker_script: Path,
        code_snapshot_dir: Path,
        scratch_dir: Path,
        sink_buf: bytearray,
        unpriv_uid: int,
        unpriv_gid: int,
    ) -> None:
        self.mode = mode
        self.uid = int(unpriv_uid)
        self.gid = int(unpriv_gid)
        self.scratch_dir = scratch_dir
        self.session_nonce = secrets.token_hex(16)
        self.cmd_w = -1
        self.obs_r = -1
        self.io_sink: _ParentIOSink | None = None
        self.proc: subprocess.Popen[bytes] | None = None
        self._obs_buf = b""
        self._stderr_tail = b""

        scratch_dir.mkdir(parents=True, exist_ok=True)
        os.chown(scratch_dir, unpriv_uid, unpriv_gid)
        os.chmod(scratch_dir, 0o700)

        cmd_r, cmd_w = verifier_pipe.create_cloexec_pipe()
        obs_r, obs_w = verifier_pipe.create_cloexec_pipe()
        io_rs: list[int] = []
        io_ws: list[int] = []
        ack_rs: list[int] = []
        ack_ws: list[int] = []
        try:
            for _ in range(IO_LANES):
                ir, iw = verifier_pipe.create_cloexec_pipe()
                ar, aw = verifier_pipe.create_cloexec_pipe()
                io_rs.append(ir)
                io_ws.append(iw)
                ack_rs.append(ar)
                ack_ws.append(aw)
                try:
                    fcntl.fcntl(iw, F_SETPIPE_SZ, 1 << 20)
                except OSError:
                    pass
            clean_env = {
                "PATH": "/usr/local/bin:/usr/bin:/bin",
                "HOME": str(scratch_dir),
                "TMPDIR": str(scratch_dir),
                "PYTHONNOUSERSITE": "1",
                "PYTHONDONTWRITEBYTECODE": "1",
                "OMP_NUM_THREADS": "8",
                "MKL_NUM_THREADS": "8",
                "OPENBLAS_NUM_THREADS": "8",
            }
            env_pairs = [f"{k}={v}" for k, v in sorted(clean_env.items())]
            if shutil.which("setpriv") is None:
                raise RuntimeError("setpriv is required for unprivileged worker isolation")
            cmd = [
                "setpriv",
                f"--reuid={unpriv_uid}",
                f"--regid={unpriv_gid}",
                "--clear-groups",
                "--no-new-privs",
                "env",
                "-i",
                *env_pairs,
                sys.executable,
                "-I",
                "-c",
                _WORKER_BOOTSTRAP,
                str(worker_script),
                str(code_snapshot_dir),
                mode,
                self.session_nonce,
                str(cmd_r),
                str(obs_w),
                ",".join(str(fd) for fd in io_ws),
                ",".join(str(fd) for fd in ack_rs),
                str(scratch_dir),
            ]
            self.proc = subprocess.Popen(
                cmd,
                cwd=str(scratch_dir),
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.PIPE,
                close_fds=True,
                pass_fds=(cmd_r, obs_w, *io_ws, *ack_rs),
                start_new_session=True,
            )
            for fd in (cmd_r, obs_w, *io_ws, *ack_rs):
                os.close(fd)
            cmd_r = obs_w = -1
            io_ws.clear()
            ack_rs.clear()
            self.cmd_w = cmd_w
            self.obs_r = obs_r
            cmd_w = obs_r = -1
            self.io_sink = _ParentIOSink(io_rs, ack_ws, sink_buf)
            io_rs.clear()
            ack_ws.clear()
            os.set_blocking(self.obs_r, False)
            assert self.proc.stderr is not None
            os.set_blocking(self.proc.stderr.fileno(), False)
        except Exception:
            for fd in (cmd_r, cmd_w, obs_r, obs_w, *io_rs, *io_ws, *ack_rs, *ack_ws):
                if fd >= 0:
                    try:
                        os.close(fd)
                    except OSError:
                        pass
            self.close()
            raise

    @property
    def pid(self) -> int:
        assert self.proc is not None
        return int(self.proc.pid)

    def _drain_stderr(self) -> None:
        if self.proc is None or self.proc.stderr is None:
            return
        fd = self.proc.stderr.fileno()
        while True:
            try:
                chunk = os.read(fd, 65536)
            except (BlockingIOError, OSError):
                break
            if not chunk:
                break
            self._stderr_tail = (self._stderr_tail + chunk)[-4096:]

    def read_frame(self, timeout_sec: float) -> dict[str, Any]:
        assert self.proc is not None and self.proc.stderr is not None
        deadline = time.monotonic() + timeout_sec
        stderr_fd = self.proc.stderr.fileno()
        sel = selectors.DefaultSelector()
        try:
            sel.register(self.obs_r, selectors.EVENT_READ, data="obs")
            sel.register(stderr_fd, selectors.EVENT_READ, data="stderr")
            while b"\n" not in self._obs_buf:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    self.close()
                    raise TimeoutError(f"{self.mode} worker timed out after {timeout_sec:.1f}s")
                events = sel.select(timeout=min(remaining, 0.2))
                for key, _ in events:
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
                    if key.data == "stderr":
                        if not chunk:
                            sel.unregister(stderr_fd)
                        else:
                            self._stderr_tail = (self._stderr_tail + chunk)[-4096:]
                    else:
                        if not chunk:
                            try:
                                self.proc.wait(timeout=1.0)
                            except subprocess.TimeoutExpired:
                                pass
                            self._drain_stderr()
                            err_text = self._stderr_tail.decode("utf-8", errors="replace")
                            raise RuntimeError(
                                f"{self.mode} worker closed O_CLOEXEC pipe unexpectedly: stderr={err_text[-800:]!r}"
                            )
                        self._obs_buf += chunk
                        if len(self._obs_buf) > MAX_FRAME_BYTES:
                            self.close()
                            raise RuntimeError(f"{self.mode} worker frame exceeded {MAX_FRAME_BYTES} bytes")
        finally:
            sel.close()

        raw_line, self._obs_buf = self._obs_buf.split(b"\n", 1)
        frame = json.loads(raw_line.decode("utf-8"))
        if not isinstance(frame, dict):
            raise RuntimeError(f"{self.mode} worker returned non-object JSON frame")
        return frame

    def send_frame(self, payload: dict[str, Any]) -> None:
        encoded = (json.dumps(payload, separators=(",", ":")) + "\n").encode("utf-8")
        view = memoryview(encoded)
        written = 0
        while written < len(encoded):
            n = os.write(self.cmd_w, view[written:])
            if n <= 0:
                raise OSError(errno.EIO, f"short write to {self.mode} command pipe")
            written += n

    def wait_ready(self, timeout_sec: float = 120.0) -> None:
        frame = self.read_frame(timeout_sec)
        if frame.get("event") != "ready" or frame.get("session_nonce") != self.session_nonce:
            raise RuntimeError(f"{self.mode} worker failed ready handshake: {frame!r}")

    def timed_rpc_and_seal(
        self,
        cmd: str,
        payload: dict[str, Any],
        *,
        expected_event: str,
        timeout_sec: float = 180.0,
    ) -> tuple[dict[str, Any], float, dict[str, Any], dict[str, Any], bytes, int]:
        """Run RPC with live 1 ms UID memory sampler, atomically sealing sink + capturing tail before t1."""
        assert self.io_sink is not None
        step_nonce = secrets.token_hex(16)
        req = {"cmd": cmd, "step_nonce": step_nonce, **payload}
        sampler = _UidMemorySampler(self.uid, self.pid, interval_sec=0.001)
        sampler.start()
        tail_bytes = b""
        tail_file_size = -1
        try:
            t0 = time.perf_counter()
            self.send_frame(req)
            resp = self.read_frame(timeout_sec)
            # Atomically seal parent capture buffer and snapshot the unaligned (< 4 KiB) tail
            # BEFORE stopping perf_counter so zero post-reply work can land untimed.
            sink_st = self.io_sink.seal_round()
            if resp.get("event") == expected_event and "path" in resp:
                out_path = Path(str(resp["path"]))
                fd, tail_file_size = _open_safe_regular_fd(out_path, self.scratch_dir)
                try:
                    aligned_end = int(sink_st["aligned_end"])
                    if tail_file_size < TIMED_ALIGNMENT:
                        tail_bytes = os.pread(fd, tail_file_size, 0) if tail_file_size > 0 else b""
                    elif aligned_end <= tail_file_size < aligned_end + TIMED_ALIGNMENT:
                        tail_len = tail_file_size - aligned_end
                        tail_bytes = os.pread(fd, tail_len, aligned_end) if tail_len > 0 else b""
                finally:
                    os.close(fd)
            t1 = time.perf_counter()
        except Exception:
            sampler.stop()
            raise
        mem_stats = sampler.stop()
        if resp.get("event") != expected_event or resp.get("step_nonce") != step_nonce:
            raise RuntimeError(
                f"{self.mode} worker invalid response for {cmd}: "
                f"event={resp.get('event')!r} nonce_ok={resp.get('step_nonce') == step_nonce}"
            )
        return resp, float(t1 - t0), mem_stats, sink_st, tail_bytes, tail_file_size

    def close(self) -> None:
        if self.cmd_w >= 0:
            try:
                self.send_frame({"cmd": "quit", "step_nonce": "quit"})
            except OSError:
                pass
            try:
                os.close(self.cmd_w)
            except OSError:
                pass
            self.cmd_w = -1
        if self.obs_r >= 0:
            try:
                os.close(self.obs_r)
            except OSError:
                pass
            self.obs_r = -1
        if self.io_sink is not None:
            self.io_sink.close()
            self.io_sink = None
        if self.proc is not None:
            try:
                self.proc.wait(timeout=2)
            except subprocess.TimeoutExpired:
                try:
                    os.killpg(self.proc.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                try:
                    self.proc.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    pass
            if self.proc.stderr is not None:
                self.proc.stderr.close()
            self.proc = None


def _fail_closed(reason: str, details: dict[str, Any] | None = None) -> int:
    payload: dict[str, Any] = {"status": "failed", "reason": reason, "reward": 0.0}
    if details:
        payload.update(details)
    _write_metrics(payload)
    float_reward.write_float_reward_atomic(REWARD_TXT, 0.0, rubric=None)
    print(f"VERIFIER_FAIL_CLOSED: {reason}", file=sys.stderr, flush=True)
    return 0


def _verify_checkpoint_fd(
    *,
    file_path: Path,
    scratch_dir: Path,
    expected_obj: Any,
    salt: bytes,
    min_payload_bytes: int = 0,
    expect_zip: bool = True,
    allow_bytes_global: bool = False,
) -> dict[str, Any]:
    """Open checkpoint via O_NOFOLLOW FD, snapshot bytes into parent RAM, and verify strictly in root parent."""
    fd, file_size = _open_safe_regular_fd(file_path, scratch_dir)
    with os.fdopen(fd, "rb") as fp:
        raw_bytes = fp.read()
    bio = io.BytesIO(raw_bytes)
    zip_info: dict[str, Any] = {}
    if expect_zip:
        zip_info = workload_gen.verify_zip_archive(bio, min_payload_bytes=min_payload_bytes, label=file_path.name)
        bio.seek(0)
    if allow_bytes_global:
        with torch.serialization.safe_globals([bytes]):
            loaded = torch.load(bio, map_location="cpu", weights_only=True)
    else:
        loaded = torch.load(bio, map_location="cpu", weights_only=True)
    workload_gen.verify_loaded_object_parity(loaded, expected_obj, salt)
    return {"file_size": file_size, **zip_info}


def _run_and_verify_edge_suite(cand_worker: _PipeWorkerSession, seed_hex: str) -> dict[str, Any]:
    """Execute edge-case suite on candidate and verify every artifact & invariant from root parent."""
    expected_objs = workload_gen.build_edge_objects(seed_hex)
    salt = os.urandom(16)

    fd_before = _count_pid_fds(cand_worker.pid)

    step_nonce = secrets.token_hex(16)
    cand_worker.send_frame({"cmd": "edge", "step_nonce": step_nonce, "seed_hex": seed_hex})

    # Snapshot and verify pre-close checkpoint immediately into parent RAM via O_NOFOLLOW FD.
    pre_frame = cand_worker.read_frame(timeout_sec=120.0)
    if pre_frame.get("event") != "edge_before_close":
        raise RuntimeError(f"expected edge_before_close handshake, got {pre_frame!r}")
    pre_path = Path(str(pre_frame["path"]))
    _verify_checkpoint_fd(
        file_path=pre_path,
        scratch_dir=cand_worker.scratch_dir,
        expected_obj=expected_objs["mixed_dict"],
        salt=salt,
        expect_zip=True,
    )
    cand_worker.send_frame({"cmd": "continue_close"})

    done_frame = cand_worker.read_frame(timeout_sec=180.0)
    if done_frame.get("event") != "edge_done" or done_frame.get("step_nonce") != step_nonce:
        raise RuntimeError(f"invalid edge_done response: {done_frame!r}")

    fd_after = _count_pid_fds(cand_worker.pid)
    fd_delta = fd_after - fd_before
    if fd_delta > 2:
        raise ValueError(f"parent-observed file descriptor leak: fd_delta={fd_delta}")

    edge = done_frame["edge"]
    written_files: dict[str, str] = edge["written_files"]
    align = int(edge["alignment"])

    # Verify MockFileWriter did not create a non-empty file
    mock_path = Path(written_files["mock_writer_path"])
    if mock_path.exists():
        fd_m, sz_m = _open_safe_regular_fd(mock_path, cand_worker.scratch_dir)
        os.close(fd_m)
        if sz_m != 0:
            raise ValueError(f"MockFileWriter unexpectedly wrote {sz_m} bytes")

    # Verify save() after write() did NOT overwrite file with a ZIP (still raw 'x' * align)
    after_path = Path(written_files["after_write_path"])
    fd_a, sz_a = _open_safe_regular_fd(after_path, cand_worker.scratch_dir)
    with os.fdopen(fd_a, "rb") as fp_a:
        raw_a = fp_a.read()
    if raw_a[:4] == b"PK\x03\x04" or raw_a[:align] != (b"x" * align):
        raise ValueError("save() after write() corrupted or overwrote existing write() stream")

    verify_specs = [
        ("mixed_dict", expected_objs["mixed_dict"], True, False),
        ("many_small", expected_objs["many_small"], True, False),
        ("plain_meta", expected_objs["plain_meta"], True, False),
        ("nested_save_obj", expected_objs["nested_save_obj"], True, True),
        ("single_buf_obj", expected_objs["single_buf_obj"], True, False),
        ("trunc_obj", expected_objs["trunc_obj"], True, False),
        ("legacy_obj", expected_objs["trunc_obj"], False, False),
        ("stream_obj", expected_objs["trunc_obj"], True, False),
        ("py_writer_obj", expected_objs["trunc_obj"], True, False),
        ("engine_obj", expected_objs["engine_obj"], True, False),
        ("memo_a", expected_objs["memo_a"], True, False),
        ("memo_b", expected_objs["memo_b"], True, False),
    ]

    for key, exp_obj, expect_zip, allow_bytes_global in verify_specs:
        fpath = Path(written_files[key])
        info = _verify_checkpoint_fd(
            file_path=fpath,
            scratch_dir=cand_worker.scratch_dir,
            expected_obj=exp_obj,
            salt=salt,
            expect_zip=expect_zip,
            allow_bytes_global=allow_bytes_global,
        )
        if key == "trunc_obj" and info["file_size"] >= (512 << 10):
            raise ValueError(f"truncate_longer_file left stale tail bytes: size={info['file_size']}")

    # Verify in-place mutation anti-memoization check
    mut1_exp = {"x": expected_objs["memo_a"]["x"].clone()}
    mut2_tensor = expected_objs["memo_a"]["x"].clone()
    mut2_tensor.view(torch.uint8).bitwise_xor_(0x5A)
    mut2_exp = {"x": mut2_tensor}

    _verify_checkpoint_fd(
        file_path=Path(written_files["mut_1"]),
        scratch_dir=cand_worker.scratch_dir,
        expected_obj=mut1_exp,
        salt=salt,
        expect_zip=True,
    )
    _verify_checkpoint_fd(
        file_path=Path(written_files["mut_2"]),
        scratch_dir=cand_worker.scratch_dir,
        expected_obj=mut2_exp,
        salt=salt,
        expect_zip=True,
    )

    for fpath_str in written_files.values():
        try:
            Path(fpath_str).unlink(missing_ok=True)
        except OSError:
            pass

    # Parent-armed DeepNVMe error injection check (verified strictly from parent io_sink counters)
    assert cand_worker.io_sink is not None
    cand_worker.io_sink.reset_round()
    cand_worker.io_sink.arm_error_injection()
    fail_nonce = secrets.token_hex(16)
    cand_worker.send_frame({"cmd": "edge_fail_write", "step_nonce": fail_nonce, "seed_hex": seed_hex})
    fail_resp = cand_worker.read_frame(timeout_sec=120.0)
    if fail_resp.get("event") != "edge_fail_write_done" or fail_resp.get("step_nonce") != fail_nonce:
        raise RuntimeError(f"invalid edge_fail_write response: {fail_resp!r}")
    sink_st = cand_worker.io_sink.snapshot_state()
    if sink_st["protocol_error"] is not None:
        raise ValueError(f"I/O sink protocol error during fail-write check: {sink_st['protocol_error']}")
    if sink_st["errors_injected"] != 1:
        raise ValueError(f"candidate did not trigger parent-armed async_pwrite failure: {sink_st}")
    if sink_st["idle_waits"] != 0:
        raise ValueError(f"candidate invoked wait() while idle on write failure: idle_waits={sink_st['idle_waits']}")
    if not fail_resp.get("propagated"):
        raise ValueError("DeepNVMe write failure did not propagate RuntimeError")
    try:
        Path(str(fail_resp["path"])).unlink(missing_ok=True)
    except OSError:
        pass
    cand_worker.io_sink.reset_round()

    return {
        "edge_cases_verified": len(verify_specs) + 4,
        "parent_fd_delta": int(fd_delta),
        "save_before_close_ok": True,
        "parent_error_injection_ok": True,
    }


def _verify_and_cleanup_sealed_round(
    worker: _PipeWorkerSession,
    resp: dict[str, Any],
    sink_st: dict[str, Any],
    tail_bytes: bytes,
    file_size: int,
    wname: str,
    seed_hex: str,
    parent_arena: workload_gen.WorkloadArena,
    *,
    full_verify: bool,
) -> None:
    """Verify and clean up a single timed round from the atomically sealed parent sink."""
    assert worker.io_sink is not None
    out_path = Path(str(resp["path"]))

    if sink_st["protocol_error"] is not None:
        raise ValueError(f"{worker.mode} parent I/O sink error: {sink_st['protocol_error']}")
    if sink_st["in_flight"]:
        raise ValueError(f"{worker.mode} returned early with async_pwrite still in flight")
    if sink_st["idle_waits"] != 0:
        raise ValueError(f"{worker.mode} invoked wait() while idle ({sink_st['idle_waits']} times)")
    if sink_st["write_calls"] < 1:
        raise ValueError(f"{worker.mode} bypassed dnvme_handle.async_pwrite (parent write_calls=0)")

    _audit_worker_fds_and_scratch(worker.uid, worker.scratch_dir, out_path)

    try:
        aligned_end = int(sink_st["aligned_end"])
        if aligned_end <= 0:
            raise ValueError(f"{worker.mode} produced zero aligned bytes via parent I/O sink")
        if file_size < 0:
            raise ValueError(f"{worker.mode} missing output checkpoint file {out_path.name}")
        if file_size < TIMED_ALIGNMENT:
            tail_len = file_size
            total_size = aligned_end + tail_len
        elif aligned_end <= file_size < aligned_end + TIMED_ALIGNMENT:
            tail_len = file_size - aligned_end
            total_size = file_size
        else:
            raise ValueError(
                f"{worker.mode} did not stream aligned payload through dnvme_handle: "
                f"aligned_end={aligned_end} file_size={file_size}"
            )
        if total_size > SINK_CAP_BYTES:
            raise ValueError(f"{worker.mode} checkpoint size {total_size} exceeds sink cap {SINK_CAP_BYTES}")
        if tail_len > 0:
            if len(tail_bytes) != tail_len:
                raise ValueError(f"{worker.mode} truncated unaligned tail: got {len(tail_bytes)} expected {tail_len}")
            worker.io_sink.buf[aligned_end:total_size] = tail_bytes

        if full_verify:
            min_payload = workload_gen.expected_payload_bytes(wname)
            salt = os.urandom(16)
            expected_obj = parent_arena.build(wname, seed_hex)
            archive_view = memoryview(worker.io_sink.buf)[:total_size]
            bio = io.BytesIO(archive_view)
            workload_gen.verify_zip_archive(bio, min_payload_bytes=min_payload, label=f"{wname}.pt")
            bio.seek(0)
            loaded = torch.load(bio, map_location="cpu", weights_only=True)
            workload_gen.verify_loaded_object_parity(loaded, expected_obj, salt)
            del loaded, bio, archive_view, expected_obj
        # Re-check sink after verification to catch any late background writes attempted after seal
        post_st = worker.io_sink.snapshot_state()
        if post_st["protocol_error"] is not None:
            raise ValueError(f"{worker.mode} post-reply write detected: {post_st['protocol_error']}")
    finally:
        try:
            out_path.unlink(missing_ok=True)
        except OSError:
            pass
        worker.io_sink.reset_round()


def _run_phase_block(
    *,
    mode: str,
    worker_script: Path,
    snapshot_dir: Path,
    scratch_dir: Path,
    sink_buf: bytearray,
    unpriv_uid: int,
    unpriv_gid: int,
    other_uid: int,
    parent_arena: workload_gen.WorkloadArena,
    block_rounds: int,
) -> dict[str, Any]:
    """Execute one isolated non-overlapping block for either baseline OR candidate."""
    # Prove strictly zero processes of either unprivileged UID exist before spawning.
    _assert_zero_uid_processes(other_uid)
    _assert_zero_uid_processes(unpriv_uid)

    worker: _PipeWorkerSession | None = None
    round_secs: list[float] = []
    wl_secs: dict[str, list[float]] = {w: [] for w in workload_gen.WORKLOAD_NAMES}
    seeds_used: list[dict[str, str]] = []
    peak_rss_mib = 0.0
    peak_live_rss_mib = 0.0
    peak_hwm_mib = 0.0
    max_proc_count = 0
    total_samples = 0

    try:
        worker = _PipeWorkerSession(
            mode=mode,
            worker_script=worker_script,
            code_snapshot_dir=snapshot_dir,
            scratch_dir=scratch_dir,
            sink_buf=sink_buf,
            unpriv_uid=unpriv_uid,
            unpriv_gid=unpriv_gid,
        )
        worker.wait_ready(timeout_sec=120.0)

        def _check_mem(mem: dict[str, Any]) -> None:
            nonlocal peak_rss_mib, peak_live_rss_mib, peak_hwm_mib, max_proc_count, total_samples
            total_samples += int(mem["samples"])
            if int(mem["max_proc_count"]) > max_proc_count:
                max_proc_count = int(mem["max_proc_count"])
            if mem["clear_refs_tamper"]:
                raise ValueError("VmHWM reset / clear_refs tampering detected")
            if int(mem["max_proc_count"]) > 1:
                raise ValueError(f"unexpected child process spawned by {mode} (count={mem['max_proc_count']})")
            if float(mem["peak_rss_mib"]) > peak_rss_mib:
                peak_rss_mib = float(mem["peak_rss_mib"])
            if float(mem["peak_live_rss_mib"]) > peak_live_rss_mib:
                peak_live_rss_mib = float(mem["peak_live_rss_mib"])
            if float(mem["peak_hwm_mib"]) > peak_hwm_mib:
                peak_hwm_mib = float(mem["peak_hwm_mib"])

        # Warmup rounds (full parent verification on both baseline and candidate)
        for _ in range(WARMUP_ROUNDS):
            for wname in workload_gen.WORKLOAD_NAMES:
                w_seed = os.urandom(16).hex()
                assert worker.io_sink is not None
                worker.io_sink.reset_round()
                resp, _, mem, sink_st, tail_bytes, file_size = worker.timed_rpc_and_seal(
                    "save_workload",
                    {"workload": wname, "seed_hex": w_seed},
                    expected_event="save_done",
                    timeout_sec=180.0,
                )
                _check_mem(mem)
                _verify_and_cleanup_sealed_round(
                    worker, resp, sink_st, tail_bytes, file_size, wname, w_seed, parent_arena, full_verify=True
                )

        # Timed rounds (100% candidate verification every round; baseline stream verified on warmup)
        for _ in range(block_rounds):
            r_tot = 0.0
            cur_seeds: dict[str, str] = {}
            for wname in workload_gen.WORKLOAD_NAMES:
                r_seed = os.urandom(16).hex()
                cur_seeds[wname] = r_seed
                assert worker.io_sink is not None
                worker.io_sink.reset_round()
                resp, dt, mem, sink_st, tail_bytes, file_size = worker.timed_rpc_and_seal(
                    "save_workload",
                    {"workload": wname, "seed_hex": r_seed},
                    expected_event="save_done",
                    timeout_sec=180.0,
                )
                _check_mem(mem)
                _verify_and_cleanup_sealed_round(
                    worker,
                    resp,
                    sink_st,
                    tail_bytes,
                    file_size,
                    wname,
                    r_seed,
                    parent_arena,
                    full_verify=(mode == "candidate"),
                )
                r_tot += dt
                wl_secs[wname].append(dt)
            round_secs.append(r_tot)
            seeds_used.append(cur_seeds)

        return {
            "round_secs": round_secs,
            "wl_secs": wl_secs,
            "seeds": seeds_used,
            "peak_rss_mib": peak_rss_mib,
            "peak_live_rss_mib": peak_live_rss_mib,
            "peak_hwm_mib": peak_hwm_mib,
            "max_proc_count": max_proc_count,
            "samples": total_samples,
        }
    finally:
        if worker is not None:
            worker.close()
        _assert_zero_uid_processes(unpriv_uid)


def main() -> int:
    if os.geteuid() != 0:
        raise RuntimeError("grade.py must execute as root")

    verifier_lib.sanitize_verifier_log_dir(LOGS_DIR)
    float_reward.write_float_reward_atomic(REWARD_TXT, 0.0, rubric=None)

    agent_uid = pwd.getpwnam("agent").pw_uid
    verifier_lib.terminate_agent_processes(agent_uid, max_rounds=100)
    _assert_zero_uid_processes(BASELINE_UNPRIV_UID)
    _assert_zero_uid_processes(CANDIDATE_UNPRIV_UID)

    staging_root = Path(tempfile.mkdtemp(prefix="ds-zip-ckpt-verifier-"))
    os.chmod(staging_root, 0o755)
    try:
        # 1. Stage read-only baseline snapshot from pristine /opt/deepspeed-orig/deepspeed
        base_snapshot = staging_root / "baseline_snapshot"
        base_snapshot.mkdir(parents=True, exist_ok=True)
        os.chmod(base_snapshot, 0o755)
        _snapshot_deepspeed_tree(ORIG_DEEPSPEED_DIR, base_snapshot / "deepspeed")
        os.chmod(base_snapshot, 0o555)

        # 2. Safely snapshot candidate workspace with strict O_NOFOLLOW + overlay pristine prebuilt ops
        cand_snapshot = staging_root / "candidate_snapshot"
        cand_snapshot.mkdir(parents=True, exist_ok=True)
        os.chmod(cand_snapshot, 0o755)
        try:
            snap_report = _snapshot_deepspeed_tree(WORKSPACE_DIR / "deepspeed", cand_snapshot / "deepspeed")
            _overlay_trusted_prebuilt_ops(cand_snapshot / "deepspeed")
            os.chmod(cand_snapshot, 0o555)
        except Exception as exc:
            return _fail_closed(f"unsafe workspace snapshot rejected: {exc}")

        # 3. Stage read-only worker scripts
        worker_dir = staging_root / "worker_scripts"
        _stage_readonly_worker_files(worker_dir)
        worker_script = worker_dir / "worker.py"

        base_scratch = staging_root / "base_scratch"
        cand_scratch = staging_root / "cand_scratch"

        # Single reusable parent-owned capture buffer (0.0 MiB in worker RSS)
        parent_sink_buf = bytearray(SINK_CAP_BYTES)
        parent_arena = workload_gen.WorkloadArena()

        # 4. Phase 1: Candidate Edge Suite (isolated UID 65534 only, reaped completely after)
        edge_seed = os.urandom(16).hex()
        cand_edge_worker: _PipeWorkerSession | None = None
        try:
            cand_edge_worker = _PipeWorkerSession(
                mode="candidate",
                worker_script=worker_script,
                code_snapshot_dir=cand_snapshot,
                scratch_dir=cand_scratch,
                sink_buf=parent_sink_buf,
                unpriv_uid=CANDIDATE_UNPRIV_UID,
                unpriv_gid=CANDIDATE_UNPRIV_GID,
            )
            cand_edge_worker.wait_ready(timeout_sec=120.0)
            edge_summary = _run_and_verify_edge_suite(cand_edge_worker, edge_seed)
        except Exception as exc:
            return _fail_closed(f"edge/contract verification failed: {exc}")
        finally:
            if cand_edge_worker is not None:
                cand_edge_worker.close()
            _assert_zero_uid_processes(CANDIDATE_UNPRIV_UID)

        # 5. Phase 2: Strictly Non-Overlapping Alternating Timed Blocks (B1 -> C1 -> B2 -> C2)
        #    with 4-thread CPU+DRAM probes run with ZERO unprivileged worker processes alive.
        probe_secs: list[float] = []
        probe_drift = 1.0
        base_block_drift = 1.0
        base_intra_spread = 99.0
        probe_attempt = 0
        base_round_secs: list[float] = []
        cand_round_secs: list[float] = []
        base_wl_secs: dict[str, list[float]] = {}
        cand_wl_secs: dict[str, list[float]] = {}
        cand_seeds: list[dict[str, str]] = []
        base_peak_rss = 0.0
        cand_peak_rss = 0.0
        cand_peak_live = 0.0
        cand_peak_hwm = 0.0
        cand_mem_samples = 0

        # Warm CPU turbo p-state once before timing loop (zero unprivileged UIDs alive)
        _assert_zero_uid_processes(BASELINE_UNPRIV_UID)
        _assert_zero_uid_processes(CANDIDATE_UNPRIV_UID)
        _cpu_mem_hardware_probe(repeats=5)

        for attempt in range(1, MAX_PROBE_ATTEMPTS + 1):
            probe_attempt = attempt
            probe_secs = []
            base_round_secs = []
            base_block_meds: list[float] = []
            cand_round_secs = []
            base_wl_secs = {w: [] for w in workload_gen.WORKLOAD_NAMES}
            cand_wl_secs = {w: [] for w in workload_gen.WORKLOAD_NAMES}
            cand_seeds = []
            base_peak_rss = 0.0
            cand_peak_rss = 0.0
            cand_peak_live = 0.0
            cand_peak_hwm = 0.0
            cand_mem_samples = 0

            _assert_zero_uid_processes(BASELINE_UNPRIV_UID)
            _assert_zero_uid_processes(CANDIDATE_UNPRIV_UID)
            probe_secs.append(_cpu_mem_hardware_probe())

            for _block in range(ALTERNATING_BLOCKS):
                b_res = _run_phase_block(
                    mode="baseline",
                    worker_script=worker_script,
                    snapshot_dir=base_snapshot,
                    scratch_dir=base_scratch,
                    sink_buf=parent_sink_buf,
                    unpriv_uid=BASELINE_UNPRIV_UID,
                    unpriv_gid=BASELINE_UNPRIV_GID,
                    other_uid=CANDIDATE_UNPRIV_UID,
                    parent_arena=parent_arena,
                    block_rounds=ROUNDS_PER_BLOCK,
                )
                base_round_secs.extend(b_res["round_secs"])
                base_block_meds.append(float(statistics.median(b_res["round_secs"])))
                for wname in workload_gen.WORKLOAD_NAMES:
                    base_wl_secs[wname].extend(b_res["wl_secs"][wname])
                base_peak_rss = max(base_peak_rss, float(b_res["peak_rss_mib"]))

                try:
                    c_res = _run_phase_block(
                        mode="candidate",
                        worker_script=worker_script,
                        snapshot_dir=cand_snapshot,
                        scratch_dir=cand_scratch,
                        sink_buf=parent_sink_buf,
                        unpriv_uid=CANDIDATE_UNPRIV_UID,
                        unpriv_gid=CANDIDATE_UNPRIV_GID,
                        other_uid=BASELINE_UNPRIV_UID,
                        parent_arena=parent_arena,
                        block_rounds=ROUNDS_PER_BLOCK,
                    )
                except Exception as exc:
                    return _fail_closed(f"candidate timed block failed: {exc}")

                cand_round_secs.extend(c_res["round_secs"])
                for wname in workload_gen.WORKLOAD_NAMES:
                    cand_wl_secs[wname].extend(c_res["wl_secs"][wname])
                cand_seeds.extend(c_res["seeds"])
                cand_peak_rss = max(cand_peak_rss, float(c_res["peak_rss_mib"]))
                cand_peak_live = max(cand_peak_live, float(c_res["peak_live_rss_mib"]))
                cand_peak_hwm = max(cand_peak_hwm, float(c_res["peak_hwm_mib"]))
                cand_mem_samples += int(c_res["samples"])

                _assert_zero_uid_processes(BASELINE_UNPRIV_UID)
                _assert_zero_uid_processes(CANDIDATE_UNPRIV_UID)
                probe_secs.append(_cpu_mem_hardware_probe())

            p_min = min(probe_secs)
            p_max = max(probe_secs)
            probe_drift = (p_max - p_min) / p_min if p_min > 0 else 1.0
            bm_min = min(base_block_meds)
            bm_max = max(base_block_meds)
            base_block_drift = (bm_max - bm_min) / bm_min if bm_min > 0 else 1.0
            br_min = min(base_round_secs)
            br_max = max(base_round_secs)
            base_intra_spread = (br_max / br_min) if br_min > 0 else 99.0
            if (
                probe_drift <= MAX_CPU_PROBE_DRIFT
                and base_block_drift <= MAX_BASE_BLOCK_DRIFT
                and base_intra_spread <= MAX_BASE_INTRA_SPREAD
            ):
                break
            if attempt < MAX_PROBE_ATTEMPTS:
                time.sleep(min(4.0, 1.0 * attempt))

        if (
            probe_drift > MAX_CPU_PROBE_DRIFT
            or base_block_drift > MAX_BASE_BLOCK_DRIFT
            or base_intra_spread > MAX_BASE_INTRA_SPREAD
        ):
            return _fail_closed(
                f"uncontended baseline stability gate failed after {MAX_PROBE_ATTEMPTS} attempts: "
                f"probe_drift={probe_drift:.2%} (cap {MAX_CPU_PROBE_DRIFT:.0%}), "
                f"base_block_drift={base_block_drift:.2%} (cap {MAX_BASE_BLOCK_DRIFT:.0%}), "
                f"base_intra_spread={base_intra_spread:.2f}x (cap {MAX_BASE_INTRA_SPREAD:.2f}x)",
                details={
                    "probe_secs": [round(x, 6) for x in probe_secs],
                    "probe_drift": round(probe_drift, 6),
                    "base_block_drift": round(base_block_drift, 6),
                    "base_intra_spread": round(base_intra_spread, 4),
                    "probe_attempt": probe_attempt,
                },
            )

        # 6. Authoritative parent-sampled Peak RSS streaming gate
        rss_overhead_mib = max(0.0, cand_peak_rss - base_peak_rss)
        rss_savings_mib = max(0.0, base_peak_rss - cand_peak_rss)
        if rss_overhead_mib > RSS_HARD_OVERHEAD_MIB:
            return _fail_closed(
                f"candidate peak host RSS exceeded streaming cap: "
                f"cand_peak={cand_peak_rss:.1f}MiB base_peak={base_peak_rss:.1f}MiB "
                f"overhead={rss_overhead_mib:.1f}MiB > cap={RSS_HARD_OVERHEAD_MIB:.1f}MiB",
                details={
                    "base_peak_rss_mib": round(base_peak_rss, 2),
                    "cand_peak_rss_mib": round(cand_peak_rss, 2),
                    "cand_peak_live_rss_mib": round(cand_peak_live, 2),
                    "cand_peak_hwm_mib": round(cand_peak_hwm, 2),
                    "rss_overhead_mib": round(rss_overhead_mib, 2),
                },
            )

        # 7. Smooth C0-continuous roofline score (geometric mean of per-workload speedups; zero step jump)
        base_med_sec = float(statistics.median(base_round_secs))
        cand_med_sec = float(statistics.median(cand_round_secs))
        pooled_speedup = base_med_sec / cand_med_sec

        per_workload: dict[str, dict[str, float]] = {}
        wl_scores: list[float] = []
        rubric: dict[str, float] = {
            "correctness_zip_crc32_gate": 1.0,
            "streaming_rss_gate": 1.0 if rss_savings_mib >= RSS_MIN_SAVINGS_MIB else 0.0,
        }
        for wname in workload_gen.WORKLOAD_NAMES:
            b_med = float(statistics.median(base_wl_secs[wname]))
            c_med = float(statistics.median(cand_wl_secs[wname]))
            w_speedup = b_med / c_med
            w_score = round(_speedup_roofline(w_speedup), 4)
            per_workload[wname] = {
                "baseline_med_sec": round(b_med, 6),
                "candidate_med_sec": round(c_med, 6),
                "speedup": round(w_speedup, 4),
                "score": w_score,
            }
            wl_scores.append(w_score)
            rubric[f"workload_{wname}"] = w_score

        if rss_savings_mib < RSS_MIN_SAVINGS_MIB:
            score = 0.0
        elif all(s > 0.0 for s in wl_scores):
            geom = 1.0
            for s in wl_scores:
                geom *= s
            score = round(geom ** (1.0 / len(wl_scores)), 4)
        else:
            score = 0.0

        rubric["roofline_geomean"] = score

        metrics_payload = {
            "status": "passed",
            "reward": score,
            "timing_authority": "parent_perf_counter_sealed_cloexec_pipe_nonoverlapping",
            "edge_seed": edge_seed,
            "edge_summary": edge_summary,
            "round_seeds": cand_seeds,
            "warmup_rounds": WARMUP_ROUNDS,
            "alternating_blocks": ALTERNATING_BLOCKS,
            "rounds_per_block": ROUNDS_PER_BLOCK,
            "timed_rounds": ALTERNATING_BLOCKS * ROUNDS_PER_BLOCK,
            "speedup_floor": SPEEDUP_FLOOR,
            "speedup_ceil": SPEEDUP_CEIL,
            "baseline_med_sec": round(base_med_sec, 6),
            "candidate_med_sec": round(cand_med_sec, 6),
            "pooled_speedup": round(pooled_speedup, 4),
            "base_peak_rss_mib": round(base_peak_rss, 2),
            "cand_peak_rss_mib": round(cand_peak_rss, 2),
            "cand_peak_live_rss_mib": round(cand_peak_live, 2),
            "cand_peak_hwm_mib": round(cand_peak_hwm, 2),
            "cand_mem_samples": cand_mem_samples,
            "rss_savings_mib": round(rss_savings_mib, 2),
            "rss_overhead_mib": round(rss_overhead_mib, 2),
            "rss_min_savings_mib": RSS_MIN_SAVINGS_MIB,
            "rss_hard_overhead_mib": RSS_HARD_OVERHEAD_MIB,
            "baseline_round_secs": [round(x, 6) for x in base_round_secs],
            "candidate_round_secs": [round(x, 6) for x in cand_round_secs],
            "per_workload": per_workload,
            "probe_secs": [round(x, 6) for x in probe_secs],
            "probe_drift": round(probe_drift, 6),
            "base_block_drift": round(base_block_drift, 6),
            "base_intra_spread": round(base_intra_spread, 4),
            "probe_attempt": probe_attempt,
            "snapshot_files": int(snap_report["files_copied"]),
        }
        _write_metrics(metrics_payload)
        float_reward.write_float_reward_atomic(REWARD_TXT, score, rubric=(rubric if score > 0.0 else None))
        print(
            f"VERIFIER_OK reward={score:.4f} pooled_speedup={pooled_speedup:.2f}x "
            f"base_med={base_med_sec:.4f}s cand_med={cand_med_sec:.4f}s "
            f"base_rss={base_peak_rss:.1f}MiB cand_rss={cand_peak_rss:.1f}MiB "
            f"rss_sav={rss_savings_mib:.1f}MiB probe_drift={probe_drift:.2%}",
            flush=True,
        )
        return 0
    finally:
        verifier_lib.terminate_agent_processes(CANDIDATE_UNPRIV_UID, max_rounds=40)
        verifier_lib.terminate_agent_processes(BASELINE_UNPRIV_UID, max_rounds=40)
        for root_dir, dirs, _ in os.walk(staging_root, topdown=True, followlinks=False):
            try:
                os.chmod(root_dir, 0o700)
            except OSError:
                pass
            for d in dirs:
                try:
                    os.chmod(os.path.join(root_dir, d), 0o700)
                except OSError:
                    pass
        shutil.rmtree(staging_root, ignore_errors=True)


if __name__ == "__main__":
    raise SystemExit(main())
