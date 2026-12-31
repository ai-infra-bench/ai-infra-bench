#!/usr/bin/env python3
"""Root-only non-overlapping verifier and parent-owned CUDA timer for moe_permute.

Security & timing invariants:
  * Runs strictly as root without ever importing torch, numpy, or candidate code.
  * Captures a pre-import NVML v2 baseline of GPU compute PIDs via libnvidia-ml.so.1
    before starting any unprivileged worker.
  * Reaps all UID 65534 (and build-user) processes fail-closed using SIGKILL only
    (zero SIGSTOP anywhere) and enforces zero foreign GPU compute PIDs between phases.
  * Executes correctness and performance in separate, non-overlapping UID 65534 worker
    processes over O_CLOEXEC pipes authenticated by per-run / per-step nonces.
  * All performance latencies are measured strictly in the trusted root parent using
    time.monotonic_ns(); the worker reports zero timing numbers.
  * Post-timing output digests and bounded verify-sync checks prevent async deferral
    or no-op short-circuiting.
  * Atomically publishes both reward.txt and reward.json at mode 0644 (fail-closed 0).
"""

from __future__ import annotations

import argparse
import ctypes
import hashlib
import json
import os
from pathlib import Path
import pwd
import secrets
import select
import shutil
import signal
import stat
import statistics
import subprocess
import sys
import tempfile
import time

sys.path.insert(0, str(Path(__file__).resolve().parent))
import trusted_expected  # noqa: E402
from trusted_performance import PROBE_KEYS, TIMED_KEYS, validate_performance  # noqa: E402
import trusted_timing  # noqa: E402

WORKER_UID = 65534
WORKER_GID = 65534
WORKER_TMP = Path("/tmp/moe-worker")
BATCH_SIZES = (1, 32, 128, 512, 1024, 2048, 4096)
PROBE_SIZES = (63, 3000)
ALL_TIMED_BATCHES = BATCH_SIZES + PROBE_SIZES
MAX_PIPE_BYTES = 2 * 1024 * 1024
CORRECTNESS_TIMEOUT_SEC = 300
PERF_STEP_TIMEOUT_SEC = 120
VERIFY_SYNC_MAX_MS = 250.0  # Rejects unsynchronized async kernel deferral hidden into verify.


# ---------------------------------------------------------------------------
# Atomic dual reward publication (reward.txt + reward.json, mode 0644)
# ---------------------------------------------------------------------------
def write_binary_reward_atomic(verifier_dir: Path, value: int) -> None:
    numeric = 1 if int(value) else 0
    verifier_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=verifier_dir) as tmp:
        tmp_dir = Path(tmp)
        txt = tmp_dir / "reward.txt"
        txt.write_text(f"{numeric}\n", encoding="ascii")
        txt.chmod(0o644)
        js = tmp_dir / "reward.json"
        js.write_text(json.dumps({"reward": numeric}, sort_keys=True) + "\n", encoding="ascii")
        js.chmod(0o644)
        js.replace(verifier_dir / "reward.json")
        txt.replace(verifier_dir / "reward.txt")


# ---------------------------------------------------------------------------
# Fail-closed convergent process reaping (SIGKILL only, ZERO SIGSTOP)
# ---------------------------------------------------------------------------
_KEEPALIVE_CMDLINES = {
    ("sleep", "infinity"),
    ("/bin/sleep", "infinity"),
    ("/usr/bin/sleep", "infinity"),
}


def _read_proc_stat(pid: int, proc_root: Path = Path("/proc")) -> tuple[str, int, int] | None:
    try:
        raw = (proc_root / str(pid) / "stat").read_bytes().decode("utf-8", "replace")
        rparen = raw.rfind(")")
        if rparen == -1:
            return None
        fields = raw[rparen + 2 :].split()
        return fields[0], int(fields[1]), int(fields[19])
    except (OSError, IndexError, ValueError):
        return None


def _read_proc_uids(pid: int, proc_root: Path = Path("/proc")) -> set[int] | None:
    """Return all UID fields from /proc/<pid>/status, or None if vanished/unreadable."""
    try:
        text = (proc_root / str(pid) / "status").read_bytes().decode("utf-8", "replace")
        for line in text.splitlines():
            if line.startswith("Uid:"):
                return {int(tok) for tok in line.split()[1:]}
    except (OSError, ValueError):
        return None
    return None


def _read_proc_cmdline(pid: int, proc_root: Path = Path("/proc")) -> tuple[str, ...]:
    try:
        parts = [
            p.decode("utf-8", "replace")
            for p in (proc_root / str(pid) / "cmdline").read_bytes().split(b"\0")
        ]
    except OSError:
        return ()
    while parts and parts[-1] == "":
        parts.pop()
    return tuple(parts)


def _all_threads_zombie(pid: int, proc_root: Path = Path("/proc")) -> bool | None:
    """Return True if all threads are zombies, False if live, None if vanished mid-scan."""
    try:
        tids = [int(e) for e in os.listdir(proc_root / str(pid) / "task") if e.isdigit()]
    except OSError:
        st = _read_proc_stat(pid, proc_root=proc_root)
        if st is None:
            return None
        return st[0] == "Z"
    if not tids:
        return None
    for tid in tids:
        try:
            raw = (proc_root / str(pid) / "task" / str(tid) / "stat").read_bytes().decode(
                "utf-8", "replace"
            )
            rparen = raw.rfind(")")
            if rparen == -1:
                return None
            fields = raw[rparen + 2 :].split()
            if fields[0] != "Z":
                return False
        except (OSError, IndexError):
            return None
    return True


def reap_uid_fail_closed(
    target_uid: int,
    *,
    exempt_keepalive: bool = False,
    max_rounds: int = 100,
    proc_root: Path = Path("/proc"),
    kill_fn=os.kill,
    sleep_fn=time.sleep,
) -> None:
    """SIGKILL every process owned by target_uid until two consecutive clean /proc scans.

    Any /proc/<pid> entry that disappears or cannot be read mid-scan marks the
    round dirty so fork-hopping processes cannot slip past two clean scans.
    """
    pid1_start = (_read_proc_stat(1, proc_root=proc_root) or (None, None, None))[2]
    self_pid = os.getpid()
    clean = 0
    for _ in range(max_rounds):
        targets: list[int] = []
        dirty = False
        for entry in os.listdir(proc_root):
            if not entry.isdigit():
                continue
            pid = int(entry)
            if pid in (1, self_pid):
                continue
            uids = _read_proc_uids(pid, proc_root=proc_root)
            if uids is None:
                dirty = True
                continue
            if target_uid not in uids:
                continue
            zombie = _all_threads_zombie(pid, proc_root=proc_root)
            if zombie is None:
                dirty = True
                continue
            if zombie:
                continue
            if exempt_keepalive:
                st = _read_proc_stat(pid, proc_root=proc_root)
                if st is None:
                    dirty = True
                    continue
                if (
                    pid1_start is not None
                    and st[1] == 1
                    and 0 <= st[2] - pid1_start <= 1000
                    and _read_proc_cmdline(pid, proc_root=proc_root) in _KEEPALIVE_CMDLINES
                ):
                    continue
            targets.append(pid)
        if not targets and not dirty:
            clean += 1
            if clean == 2:
                return
        else:
            clean = 0
            for pid in targets:
                try:
                    kill_fn(pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
        sleep_fn(0.05)
    raise RuntimeError(f"fail-closed reap did not converge for uid={target_uid}")


# ---------------------------------------------------------------------------
# Pre-import NVML v2 GPU compute PID monitor (via libnvidia-ml.so.1)
# ---------------------------------------------------------------------------
class _NvmlProcessInfoV2(ctypes.Structure):
    _fields_ = [
        ("pid", ctypes.c_uint),
        ("usedGpuMemory", ctypes.c_ulonglong),
        ("gpuInstanceId", ctypes.c_uint),
        ("computeInstanceId", ctypes.c_uint),
    ]


class _NvmlProcessInfoV1(ctypes.Structure):
    _fields_ = [
        ("pid", ctypes.c_uint),
        ("usedGpuMemory", ctypes.c_ulonglong),
    ]


class NvmlMonitor:
    """Thin ctypes wrapper for NVML v2 compute-process queries."""

    NVML_SUCCESS = 0
    NVML_ERROR_INSUFFICIENT_SIZE = 7

    def __init__(self, cuda_visible: str | None = None) -> None:
        self._lib = None
        for soname in ("libnvidia-ml.so.1", "libnvidia-ml.so"):
            try:
                self._lib = ctypes.CDLL(soname)
                break
            except OSError:
                continue
        if self._lib is None:
            raise RuntimeError("libnvidia-ml.so.1 not available for NVML v2 GPU monitor")

        rc = self._lib.nvmlInit_v2()
        if rc != self.NVML_SUCCESS:
            raise RuntimeError(f"nvmlInit_v2 failed with rc={rc}")

        self._handle = ctypes.c_void_p()
        selector = (cuda_visible or os.environ.get("CUDA_VISIBLE_DEVICES") or "0").split(",")[0].strip()
        if selector.startswith("GPU-") or selector.startswith("MIG-"):
            get_by_uuid = self._lib.nvmlDeviceGetHandleByUUID
            get_by_uuid.argtypes = [ctypes.c_char_p, ctypes.POINTER(ctypes.c_void_p)]
            get_by_uuid.restype = ctypes.c_int
            rc = get_by_uuid(selector.encode("ascii"), ctypes.byref(self._handle))
        else:
            idx = int(selector) if selector.isdigit() else 0
            get_by_idx = self._lib.nvmlDeviceGetHandleByIndex_v2
            get_by_idx.argtypes = [ctypes.c_uint, ctypes.POINTER(ctypes.c_void_p)]
            get_by_idx.restype = ctypes.c_int
            rc = get_by_idx(ctypes.c_uint(idx), ctypes.byref(self._handle))
        if rc != self.NVML_SUCCESS:
            self.close()
            raise RuntimeError(f"nvmlDeviceGetHandle failed for {selector!r}: rc={rc}")

    def compute_pids(self) -> frozenset[int]:
        if hasattr(self._lib, "nvmlDeviceGetComputeRunningProcesses_v3"):
            fn = self._lib.nvmlDeviceGetComputeRunningProcesses_v3
            info_cls = _NvmlProcessInfoV2
        elif hasattr(self._lib, "nvmlDeviceGetComputeRunningProcesses_v2"):
            fn = self._lib.nvmlDeviceGetComputeRunningProcesses_v2
            info_cls = _NvmlProcessInfoV1
        else:
            fn = self._lib.nvmlDeviceGetComputeRunningProcesses
            info_cls = _NvmlProcessInfoV1

        count = ctypes.c_uint(0)
        rc = fn(self._handle, ctypes.byref(count), None)
        if rc == self.NVML_SUCCESS and count.value == 0:
            return frozenset()
        if rc not in (self.NVML_SUCCESS, self.NVML_ERROR_INSUFFICIENT_SIZE):
            raise RuntimeError(f"nvmlDeviceGetComputeRunningProcesses probe failed: rc={rc}")

        capacity = max(count.value + 8, 16)
        for _ in range(4):
            buf = (info_cls * capacity)()
            c_val = ctypes.c_uint(capacity)
            rc = fn(self._handle, ctypes.byref(c_val), buf)
            if rc == self.NVML_SUCCESS:
                return frozenset(int(buf[i].pid) for i in range(c_val.value))
            if rc == self.NVML_ERROR_INSUFFICIENT_SIZE:
                capacity = max(c_val.value + 8, capacity * 2)
                continue
            raise RuntimeError(f"nvmlDeviceGetComputeRunningProcesses query failed: rc={rc}")
        raise RuntimeError("nvmlDeviceGetComputeRunningProcesses did not stabilize")

    def assert_quiescent(self, baseline_pids: frozenset[int], *, allowed_extra: int = 0, wait_sec: float = 2.0) -> list[int]:
        deadline = time.monotonic() + wait_sec
        while True:
            extra = sorted(self.compute_pids() - baseline_pids)
            if len(extra) <= allowed_extra:
                return extra
            if time.monotonic() >= deadline:
                raise RuntimeError(
                    f"foreign GPU compute PIDs detected (extra={extra}, allowed={allowed_extra}, "
                    f"baseline={sorted(baseline_pids)})"
                )
            time.sleep(0.1)

    def close(self) -> None:
        if self._lib is not None:
            try:
                self._lib.nvmlShutdown()
            except Exception:
                pass
            self._lib = None


# ---------------------------------------------------------------------------
# Worker environment & bounded O_CLOEXEC pipe helpers
# ---------------------------------------------------------------------------
def _make_worker_cache(stage: str) -> Path:
    WORKER_TMP.mkdir(parents=True, exist_ok=True)
    os.chown(WORKER_TMP, 0, 0)
    os.chmod(WORKER_TMP, 0o755)
    d = WORKER_TMP / f"{stage}-{os.getpid()}-{secrets.token_hex(4)}"
    for sub in ("triton", "inductor", "xdg"):
        (d / sub).mkdir(parents=True, exist_ok=True)
    for root, dirs, files in os.walk(d):
        os.chown(root, WORKER_UID, WORKER_GID)
        os.chmod(root, 0o700)
        for name in files:
            p = Path(root) / name
            os.chown(p, WORKER_UID, WORKER_GID)
            os.chmod(p, 0o600)
    return d


def _worker_env(cache: Path, staged_path: str, staged_sha: str, nonce: str) -> dict[str, str]:
    return {
        "PATH": "/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin",
        "MOE_STAGED_NATIVE": staged_path,
        "MOE_STAGED_SHA256": staged_sha,
        "MOE_EXPECT_UID": str(WORKER_UID),
        "MOE_RUN_NONCE": nonce,
        "HOME": str(cache),
        "TMPDIR": str(cache),
        "TRITON_HOME": str(cache),
        "TRITON_CACHE_DIR": str(cache / "triton"),
        "TORCHINDUCTOR_CACHE_DIR": str(cache / "inductor"),
        "XDG_CACHE_HOME": str(cache / "xdg"),
        "CUDA_VISIBLE_DEVICES": os.environ.get("CUDA_VISIBLE_DEVICES", "0"),
        "PYTHONDONTWRITEBYTECODE": "1",
    }


def _read_all_pipe(fd: int, timeout_sec: float) -> bytes:
    chunks: list[bytes] = []
    total = 0
    deadline = time.monotonic() + timeout_sec
    while True:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise TimeoutError("timed out reading worker result pipe")
        ready, _, _ = select.select([fd], [], [], remaining)
        if not ready:
            continue
        data = os.read(fd, 65536)
        if not data:
            break
        total += len(data)
        if total > MAX_PIPE_BYTES:
            raise ValueError("worker result pipe exceeded max size")
        chunks.append(data)
    return b"".join(chunks)


class _LinePipeReader:
    def __init__(self, fd: int) -> None:
        self._fd = fd
        self._buf = bytearray()

    def readline(self, timeout_sec: float) -> str:
        deadline = time.monotonic() + timeout_sec
        while True:
            nl = self._buf.find(b"\n")
            if nl != -1:
                line = bytes(self._buf[:nl]).decode("utf-8")
                del self._buf[: nl + 1]
                return line
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError("timed out waiting for worker ack line")
            ready, _, _ = select.select([self._fd], [], [], remaining)
            if not ready:
                continue
            chunk = os.read(self._fd, 4096)
            if not chunk:
                raise EOFError("worker closed ack pipe unexpectedly")
            if len(self._buf) + len(chunk) > MAX_PIPE_BYTES:
                raise ValueError("worker ack line exceeded max buffer")
            self._buf.extend(chunk)


def _write_line(fd: int, obj: dict) -> None:
    raw = (json.dumps(obj, separators=(",", ":"), allow_nan=False) + "\n").encode("utf-8")
    view = memoryview(raw)
    written = 0
    while written < len(view):
        n = os.write(fd, view[written:])
        if n <= 0:
            raise OSError("short write to worker command pipe")
        written += n


# ---------------------------------------------------------------------------
# Phase 2: Correctness (non-overlapping, UID 65534, O_CLOEXEC result pipe)
# ---------------------------------------------------------------------------
def run_correctness_phase(
    staging_dir: Path,
    staged_path: str,
    staged_sha: str,
    log_path: Path,
    nvml: NvmlMonitor,
    baseline_pids: frozenset[int],
) -> dict:
    reap_uid_fail_closed(WORKER_UID)
    nvml.assert_quiescent(baseline_pids, allowed_extra=0)

    nonce = secrets.token_hex(16)
    cache = _make_worker_cache("correctness")
    r_fd, w_fd = os.pipe()
    os.set_inheritable(r_fd, False)  # O_CLOEXEC in parent
    os.set_inheritable(w_fd, True)

    cmd = [
        "setpriv",
        f"--reuid={WORKER_UID}",
        f"--regid={WORKER_GID}",
        "--clear-groups",
        "--no-new-privs",
        "--",
        sys.executable,
        "-I",
        "-S",
        str(staging_dir / "trusted_python.py"),
        str(staging_dir / "verify_moe_permute.py"),
        "--stage",
        "correctness",
        "--result-fd",
        str(w_fd),
    ]
    env = _worker_env(cache, staged_path, staged_sha, nonce)
    rc = -1
    raw_payload = b""
    try:
        with open(log_path, "wb") as log_f:
            proc = subprocess.Popen(
                cmd,
                stdout=log_f,
                stderr=subprocess.STDOUT,
                env=env,
                pass_fds=(w_fd,),
                start_new_session=True,
                cwd="/",
            )
            os.close(w_fd)
            w_fd = -1
            try:
                raw_payload = _read_all_pipe(r_fd, CORRECTNESS_TIMEOUT_SEC)
                rc = proc.wait(timeout=30)
            except Exception:
                try:
                    os.killpg(proc.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                proc.wait()
                raise
    finally:
        if r_fd >= 0:
            os.close(r_fd)
        if w_fd >= 0:
            os.close(w_fd)
        reap_uid_fail_closed(WORKER_UID)
        shutil.rmtree(cache, ignore_errors=True)

    nvml.assert_quiescent(baseline_pids, allowed_extra=0)

    expected_digests = trusted_expected.expected_digests()
    rec: dict = {
        "exit_code": int(rc),
        "payload_found": False,
        "nonce_ok": False,
        "uid_ok": False,
        "sha_ok": False,
        "counts_ok": False,
        "digests_ok": False,
        "satisfied": False,
    }
    if not raw_payload:
        return rec
    payload = json.loads(raw_payload.decode("utf-8"))
    rec["payload_found"] = isinstance(payload, dict)
    if not rec["payload_found"]:
        return rec
    rec["nonce_ok"] = payload.get("nonce") == nonce
    rec["actual_uid"] = payload.get("actual_uid")
    rec["uid_ok"] = payload.get("actual_uid") == WORKER_UID and payload.get("actual_uid") != 0
    rec["sha_ok"] = payload.get("native_sha256") == staged_sha
    counts = payload.get("call_counts") or {}
    rec["counts_ok"] = counts.get("check_case") == len(expected_digests)
    digests = payload.get("case_digests") or {}
    mismatched = [k for k, want_d in expected_digests.items() if digests.get(k) != want_d]
    rec["digest_mismatched_cases"] = mismatched[:5]
    rec["digests_ok"] = sorted(digests) == sorted(expected_digests) and not mismatched
    rec["satisfied"] = bool(
        rc == 0
        and rec["nonce_ok"]
        and rec["uid_ok"]
        and rec["sha_ok"]
        and rec["counts_ok"]
        and rec["digests_ok"]
    )
    return rec


# ---------------------------------------------------------------------------
# Phase 3: Root-Parent-Timed Performance (non-overlapping, O_CLOEXEC pipes)
# ---------------------------------------------------------------------------
def run_performance_phase(
    staging_dir: Path,
    staged_path: str,
    staged_sha: str,
    log_path: Path,
    nvml: NvmlMonitor,
    baseline_pids: frozenset[int],
) -> dict:
    reap_uid_fail_closed(WORKER_UID)
    nvml.assert_quiescent(baseline_pids, allowed_extra=0)

    proto = trusted_timing.protocol()
    warmup_iters = int(proto["warmup_iters"])
    timed_iters = int(proto["timed_iters"])
    repeats = int(proto["repeats"])

    session_nonce = secrets.token_hex(16)
    cache = _make_worker_cache("performance")
    cmd_r, cmd_w = os.pipe()
    ack_r, ack_w = os.pipe()
    os.set_inheritable(cmd_w, False)  # O_CLOEXEC in parent
    os.set_inheritable(ack_r, False)  # O_CLOEXEC in parent
    os.set_inheritable(cmd_r, True)
    os.set_inheritable(ack_w, True)

    cmd = [
        "setpriv",
        f"--reuid={WORKER_UID}",
        f"--regid={WORKER_GID}",
        "--clear-groups",
        "--no-new-privs",
        "--",
        sys.executable,
        "-I",
        "-S",
        str(staging_dir / "trusted_python.py"),
        str(staging_dir / "verify_moe_permute.py"),
        "--stage",
        "perf-server",
        "--cmd-fd",
        str(cmd_r),
        "--ack-fd",
        str(ack_w),
    ]
    env = _worker_env(cache, staged_path, staged_sha, session_nonce)

    timing_records: dict[str, dict] = {}
    verify_ms_by_batch: dict[str, float] = {}
    batch_accumulators: dict[str, str] = {}
    errors: list[str] = []
    ready_msg: dict = {}
    rc = -1

    try:
        with open(log_path, "wb") as log_f:
            proc = subprocess.Popen(
                cmd,
                stdout=log_f,
                stderr=subprocess.STDOUT,
                env=env,
                pass_fds=(cmd_r, ack_w),
                start_new_session=True,
                cwd="/",
            )
            os.close(cmd_r)
            os.close(ack_w)
            cmd_r = -1
            ack_w = -1
            reader = _LinePipeReader(ack_r)
            try:
                ready_msg = json.loads(reader.readline(PERF_STEP_TIMEOUT_SEC))
                if (
                    ready_msg.get("event") != "ready"
                    or ready_msg.get("nonce") != session_nonce
                    or ready_msg.get("actual_uid") != WORKER_UID
                    or ready_msg.get("native_sha256") != staged_sha
                ):
                    raise RuntimeError(f"invalid perf-server ready handshake: {ready_msg}")

                nvml.assert_quiescent(baseline_pids, allowed_extra=1, wait_sec=0.5)

                for batch in ALL_TIMED_BATCHES:
                    key = str(batch)
                    prep_nonce = secrets.token_hex(8)
                    payload_seed = secrets.randbits(31) or 1
                    _write_line(
                        cmd_w,
                        {
                            "cmd": "prepare",
                            "n_token": batch,
                            "warmup": warmup_iters,
                            "payload_seed": payload_seed,
                            "n_slots": timed_iters,
                            "nonce": prep_nonce,
                        },
                    )
                    prep_ack = json.loads(reader.readline(PERF_STEP_TIMEOUT_SEC))
                    if prep_ack != {"event": "prepared", "nonce": prep_nonce}:
                        raise RuntimeError(f"invalid prepare ack for batch={batch}: {prep_ack}")

                    samples_us: list[float] = []
                    rep_verify_ms: list[float] = []
                    batch_acc = hashlib.sha256(
                        f"{session_nonce}:{batch}".encode("ascii")
                    ).hexdigest()

                    for rep_idx in range(repeats):
                        slot_specs = [
                            {
                                "route_shift": (
                                    (rep_idx * 19 + slot_idx * 13 + secrets.randbelow(trusted_expected.N_EXPERT))
                                    % trusted_expected.N_EXPERT
                                ),
                                "probe_token": secrets.randbelow(batch),
                                "probe_k": secrets.randbelow(trusted_expected.TOPK),
                                "stamp_hex": secrets.token_hex(trusted_expected.STAMP_BYTES),
                            }
                            for slot_idx in range(timed_iters)
                        ]

                        # Arm distinct routing tables, fresh CSPRNG stamps, and poisoned outputs BEFORE timing.
                        arm_nonce = secrets.token_hex(8)
                        _write_line(
                            cmd_w,
                            {
                                "cmd": "arm",
                                "n_token": batch,
                                "slots": slot_specs,
                                "nonce": arm_nonce,
                            },
                        )
                        arm_ack = json.loads(reader.readline(PERF_STEP_TIMEOUT_SEC))
                        if arm_ack != {"event": "armed", "nonce": arm_nonce}:
                            raise RuntimeError(
                                f"invalid arm ack for batch={batch} rep={rep_idx}: {arm_ack}"
                            )

                        rep_nonce = secrets.token_hex(8)
                        t0 = time.monotonic_ns()
                        _write_line(
                            cmd_w,
                            {
                                "cmd": "run",
                                "n_token": batch,
                                "iters": timed_iters,
                                "nonce": rep_nonce,
                            },
                        )
                        done_ack = json.loads(reader.readline(PERF_STEP_TIMEOUT_SEC))
                        t1 = time.monotonic_ns()
                        # Strict schema: worker must NOT report any timing fields.
                        if done_ack != {"event": "done", "nonce": rep_nonce}:
                            raise RuntimeError(f"invalid run ack for batch={batch}: {done_ack}")
                        sample_us = (t1 - t0) / 1000.0 / timed_iters
                        samples_us.append(sample_us)

                        # Fold EVERY timed slot's outputs from this repeat into the parent-verified accumulator.
                        ver_nonce = secrets.token_hex(8)
                        verify_specs = [
                            {
                                "route_shift": spec["route_shift"],
                                "probe_token": spec["probe_token"],
                                "probe_k": spec["probe_k"],
                            }
                            for spec in slot_specs
                        ]
                        tv0 = time.monotonic_ns()
                        _write_line(
                            cmd_w,
                            {
                                "cmd": "verify_repeat",
                                "n_token": batch,
                                "repeat_idx": rep_idx,
                                "prev_acc": batch_acc,
                                "slots": verify_specs,
                                "nonce": ver_nonce,
                            },
                        )
                        ver_ack = json.loads(reader.readline(PERF_STEP_TIMEOUT_SEC))
                        tv1 = time.monotonic_ns()
                        verify_ms = (tv1 - tv0) / 1e6
                        rep_verify_ms.append(verify_ms)

                        expected_acc = trusted_expected.compute_expected_repeat_accumulator(
                            batch_acc,
                            n_token=batch,
                            repeat_idx=rep_idx,
                            slot_specs=slot_specs,
                        )
                        if ver_ack != {
                            "event": "verified",
                            "nonce": ver_nonce,
                            "acc": expected_acc,
                        }:
                            raise RuntimeError(
                                f"post-timing accumulator mismatch for batch={batch} rep={rep_idx}: "
                                f"got={ver_ack.get('acc')} want={expected_acc}"
                            )
                        if verify_ms > VERIFY_SYNC_MAX_MS:
                            raise RuntimeError(
                                f"post-timing verify sync stalled ({verify_ms:.2f} ms > {VERIFY_SYNC_MAX_MS} ms) "
                                f"for batch={batch} rep={rep_idx}"
                            )
                        batch_acc = expected_acc

                    verify_ms_by_batch[key] = round(max(rep_verify_ms), 3)
                    batch_accumulators[key] = batch_acc

                    nvml.assert_quiescent(baseline_pids, allowed_extra=1, wait_sec=0.2)

                    timing_records[key] = {
                        "samples_us": samples_us,
                        "warmup_iters": warmup_iters,
                        "timed_iters": timed_iters,
                        "repeats": repeats,
                        "statistic": proto["statistic"],
                        "timing_authority": proto["timing_authority"],
                    }

                quit_nonce = secrets.token_hex(8)
                _write_line(cmd_w, {"cmd": "quit", "nonce": quit_nonce})
                rc = proc.wait(timeout=30)
            except Exception as exc:
                errors.append(str(exc))
                try:
                    os.killpg(proc.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                proc.wait()
    finally:
        for fd in (cmd_r, cmd_w, ack_r, ack_w):
            if fd >= 0:
                try:
                    os.close(fd)
                except OSError:
                    pass
        reap_uid_fail_closed(WORKER_UID)
        shutil.rmtree(cache, ignore_errors=True)

    nvml.assert_quiescent(baseline_pids, allowed_extra=0)

    medians = {k: statistics.median(v["samples_us"]) for k, v in timing_records.items()}
    timings_median = {k: medians[k] for k in TIMED_KEYS if k in medians}
    probe_median = {k: medians[k] for k in PROBE_KEYS if k in medians}
    ratio = (
        medians["4096"] / medians["512"]
        if "4096" in medians and "512" in medians and medians["512"] > 0
        else None
    )

    parent_payload = {
        "timing_protocol": proto,
        "timing_records": timing_records,
        "timings_median_us": timings_median,
        "probe_median_us": probe_median,
        "large_batch_ratio_4096_over_512": ratio,
    }
    measurement = validate_performance(parent_payload) if not errors else {
        "valid": False,
        "errors": errors,
        "recomputed_medians_us": medians,
        "recomputed_ratio_4096_over_512": ratio,
    }
    satisfied = bool(
        rc == 0
        and not errors
        and ready_msg.get("actual_uid") == WORKER_UID
        and ready_msg.get("native_sha256") == staged_sha
        and len(timing_records) == len(ALL_TIMED_BATCHES)
        and measurement["valid"]
    )
    return {
        "exit_code": int(rc),
        "actual_uid": ready_msg.get("actual_uid"),
        "gpu": ready_msg.get("gpu"),
        "compute_capability": ready_msg.get("compute_capability"),
        "timing_authority": proto["timing_authority"],
        "verify_sync_ms": verify_ms_by_batch,
        "repeat_accumulators": batch_accumulators,
        "measurement_validation": measurement,
        "errors": errors,
        "satisfied": satisfied,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--staging-dir", type=Path, required=True)
    parser.add_argument("--stage-manifest", type=Path, required=True)
    parser.add_argument("--score-manifest", type=Path, required=True)
    parser.add_argument("--verifier-dir", type=Path, default=Path("/logs/verifier"))
    parser.add_argument("--build-status", type=int, required=True)
    args = parser.parse_args()

    required_stages = ("build", "native_staging", "correctness", "performance")
    manifest: dict = {
        "schema": "moe-permute-scoring-manifest/2",
        "verdict": "FAIL",
        "reason": "scoring_did_not_complete",
        "required_stages": list(required_stages),
        "stages": {},
    }
    args.score_manifest.write_text(json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8")
    write_binary_reward_atomic(args.verifier_dir, 0)

    problems: list[str] = []
    manifest["stages"]["build"] = {
        "exit_code": int(args.build_status),
        "satisfied": int(args.build_status) == 0,
    }
    if int(args.build_status) != 0:
        problems.append(f"build:exit={args.build_status}")

    # Reap any lingering agent / worker processes BEFORE taking the NVML baseline.
    try:
        agent_uid = pwd.getpwnam("agent").pw_uid
        reap_uid_fail_closed(agent_uid, exempt_keepalive=True)
        reap_uid_fail_closed(WORKER_UID)
    except Exception as exc:
        problems.append(f"initial_reap_failed:{exc}")

    # Verify frozen native artifact via O_NOFOLLOW + SHA-256.
    staged_path = ""
    staged_sha = ""
    try:
        stg_fd = os.open(args.stage_manifest, os.O_RDONLY | os.O_NOFOLLOW)
        with os.fdopen(stg_fd, "rb") as f:
            stg = json.loads(f.read().decode("utf-8"))
        staged_path = str(stg.get("staged_path") or "")
        staged_sha = str(stg.get("sha256") or "")
        art_fd = os.open(staged_path, os.O_RDONLY | os.O_NOFOLLOW)
        with os.fdopen(art_fd, "rb") as f:
            st = os.fstat(f.fileno())
            if not stat.S_ISREG(st.st_mode):
                raise RuntimeError("staged artifact is not a regular file")
            actual_sha = hashlib.sha256(f.read()).hexdigest()
        staging_ok = stg.get("staging") == "OK" and bool(staged_sha) and actual_sha == staged_sha
        manifest["stages"]["native_staging"] = {
            "staging": stg.get("staging"),
            "sha256": staged_sha,
            "staged_path": staged_path,
            "satisfied": staging_ok,
        }
        if not staging_ok:
            problems.append("native_staging:mismatch")
    except Exception as exc:
        manifest["stages"]["native_staging"] = {"satisfied": False, "error": str(exc)}
        problems.append(f"native_staging:{exc}")

    nvml = None
    try:
        nvml = NvmlMonitor()
        baseline_pids = nvml.compute_pids()
        manifest["nvml_baseline_gpu_pids"] = sorted(baseline_pids)

        if not problems:
            corr = run_correctness_phase(
                args.staging_dir,
                staged_path,
                staged_sha,
                args.verifier_dir / "correctness.log",
                nvml,
                baseline_pids,
            )
            manifest["stages"]["correctness"] = corr
            if not corr["satisfied"]:
                problems.append(f"correctness:failed:{corr}")

            if corr["satisfied"]:
                perf = run_performance_phase(
                    args.staging_dir,
                    staged_path,
                    staged_sha,
                    args.verifier_dir / "performance.log",
                    nvml,
                    baseline_pids,
                )
                manifest["stages"]["performance"] = perf
                if not perf["satisfied"]:
                    problems.append(f"performance:failed:{perf.get('measurement_validation', {}).get('errors') or perf.get('errors')}")
            else:
                manifest["stages"]["performance"] = {"exit_code": 125, "satisfied": False, "skipped": True}
                problems.append("performance:skipped_after_correctness_fail")
    except Exception as exc:
        problems.append(f"orchestrator_error:{exc}")
    finally:
        if nvml is not None:
            nvml.close()
        try:
            reap_uid_fail_closed(WORKER_UID)
        except Exception as exc:
            problems.append(f"final_reap_failed:{exc}")

    satisfied = sorted(k for k, v in manifest["stages"].items() if v.get("satisfied"))
    if satisfied != sorted(required_stages):
        problems.append("stage_set_mismatch")
    manifest["satisfied_stages"] = satisfied
    manifest["unsatisfied_stages"] = sorted(set(required_stages) - set(satisfied))

    if problems:
        manifest["verdict"] = "FAIL"
        manifest["reason"] = "; ".join(problems)
        args.score_manifest.write_text(json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8")
        write_binary_reward_atomic(args.verifier_dir, 0)
        print("scoring_refused=" + manifest["reason"])
        return 1

    manifest["verdict"] = "PASS"
    manifest["reason"] = "all_required_stages_satisfied"
    args.score_manifest.write_text(json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8")
    write_binary_reward_atomic(args.verifier_dir, 1)
    print("SCORING_MANIFEST=COMPLETE stages=" + ",".join(sorted(required_stages)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
