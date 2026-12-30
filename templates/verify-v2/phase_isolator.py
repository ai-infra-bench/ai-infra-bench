#!/usr/bin/env python3
"""Non-overlapping phase isolator for Verify v2 benchmark verifiers.

Enforces strict process and accelerator isolation between the agent phase and
each verification round:
- Fail-closed convergent termination of all non-exempt processes owned by the
  unprivileged agent/worker UID (default 65534 / nobody, or resolved `agent`).
- Independent post-cleanup zero-process assertion across `/proc` (including
  multi-threaded non-zombie tasks).
- Zero foreign GPU compute PID verification via NVML (`libnvidia-ml.so.1`) or
  `nvidia-smi` fallback.
- Explicit ban on `SIGSTOP` / `SIGTSTP` process suspension inside verifiers:
  stopping processes leaves resident memory, file locks, and GPU contexts
  pinned; verifiers must always terminate cleanly with `SIGKILL`.
"""

from __future__ import annotations

import ctypes
from dataclasses import dataclass, field
import os
from pathlib import Path
import pwd
import signal
import subprocess
import time
from typing import Any, Callable, Collection

DEFAULT_UNPRIV_UID = 65534

BANNED_SIGNALS: frozenset[int] = frozenset(
    sig
    for name in ("SIGSTOP", "SIGTSTP")
    if (sig := getattr(signal, name, None)) is not None
)

EXEMPT_KEEPALIVE_CMDLINES: frozenset[tuple[str, ...]] = frozenset({
    ("sleep", "infinity"),
    ("/bin/sleep", "infinity"),
    ("/usr/bin/sleep", "infinity"),
})
ROSETTA_PREFIX = "/run/rosetta/rosetta"
ROSETTA_KEEPALIVE_CMDLINES: frozenset[tuple[str, ...]] = frozenset({
    (ROSETTA_PREFIX, "/bin/sleep", "sleep", "infinity"),
    (ROSETTA_PREFIX, "/usr/bin/sleep", "sleep", "infinity"),
    (ROSETTA_PREFIX, "/bin/sleep", "/bin/sleep", "infinity"),
    (ROSETTA_PREFIX, "/usr/bin/sleep", "/usr/bin/sleep", "infinity"),
})


class PhaseIsolationError(RuntimeError):
    """Raised when phase isolation fails closed (lingering CPU or GPU PIDs)."""


class BannedSignalError(ValueError):
    """Raised when a verifier attempts to use a banned process-suspension signal."""


@dataclass(frozen=True)
class GpuComputeProcess:
    """Observed GPU compute process entry."""

    pid: int
    device_index: int
    used_memory_bytes: int = 0


@dataclass(frozen=True)
class PhaseIsolationReport:
    """Structured audit report produced by `isolate_phase`."""

    agent_uid: int
    rounds: int
    killed_pids: tuple[int, ...] = field(default_factory=tuple)
    exempt_pids: tuple[int, ...] = field(default_factory=tuple)
    gpu_checked: bool = False
    gpu_probe_backend: str = "skipped"
    foreign_gpu_pids: tuple[int, ...] = field(default_factory=tuple)


def assert_signal_allowed(sig: int) -> None:
    """Reject banned process-suspension signals (`SIGSTOP`, `SIGTSTP`)."""
    sig_int = int(sig)
    if sig_int in BANNED_SIGNALS:
        sig_name = signal.Signals(sig_int).name
        raise BannedSignalError(
            f"signal {sig_name} ({sig_int}) is banned in Verify v2 verifiers; "
            "terminate non-overlapping phases with SIGKILL instead"
        )


def resolve_agent_uid(user: str | int = DEFAULT_UNPRIV_UID) -> int:
    """Resolve a numeric UID or username (falling back to 65534 if requested)."""
    if isinstance(user, bool):
        raise ValueError("agent user must be an integer UID or username, not bool")
    if isinstance(user, int):
        if user <= 0:
            raise ValueError(f"refusing to target privileged UID {user}")
        return user
    try:
        uid = pwd.getpwnam(user).pw_uid
    except KeyError as exc:
        raise PhaseIsolationError(f"unknown unprivileged user {user!r}") from exc
    if uid <= 0:
        raise ValueError(f"refusing to target privileged user {user!r} (uid={uid})")
    return uid


def _parse_proc_stat(stat_text: str) -> tuple[str, int, int] | None:
    """Parse `(state, ppid, starttime_ticks)` from `/proc/<pid>/stat` safely."""
    rparen = stat_text.rfind(")")
    if rparen == -1:
        return None
    fields = stat_text[rparen + 2 :].split()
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
    """Return True only for PID 1's verified startup keepalive child."""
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


def scan_live_agent_pids(
    agent_uid: int = DEFAULT_UNPRIV_UID,
    *,
    proc_root: Path = Path("/proc"),
    keepalive_max_delta_ticks: int = 1000,
    self_pid: int | None = None,
) -> tuple[list[int], list[int]]:
    """Return `(live_non_exempt_pids, exempt_keepalive_pids)` for `agent_uid`."""
    if agent_uid <= 0:
        raise ValueError(f"agent_uid must be a positive unprivileged UID, got {agent_uid}")
    own_pid = os.getpid() if self_pid is None else self_pid
    pid1_parsed = _read_proc_stat(proc_root / "1" / "stat")
    pid1_starttime = pid1_parsed[2] if pid1_parsed is not None else None

    try:
        entries = list(proc_root.iterdir())
    except OSError as exc:
        raise PhaseIsolationError(f"failed to scan {proc_root}: {exc}") from exc

    live_targets: list[int] = []
    exempt_pids: list[int] = []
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
                live_targets.append(pid)
            continue
        if is_verified_keepalive(
            pid,
            pid1_starttime=pid1_starttime,
            proc_root=proc_root,
            keepalive_max_delta_ticks=keepalive_max_delta_ticks,
        ):
            exempt_pids.append(pid)
            continue
        live_targets.append(pid)

    return sorted(live_targets), sorted(exempt_pids)


def terminate_agent_processes_strict(
    agent_uid: int = DEFAULT_UNPRIV_UID,
    *,
    max_rounds: int = 10,
    proc_root: Path = Path("/proc"),
    keepalive_max_delta_ticks: int = 1000,
    sleep_sec: float = 0.05,
    kill_fn: Callable[[int, int], None] | None = None,
    kill_signal: int = signal.SIGKILL,
    self_pid: int | None = None,
) -> dict[str, Any]:
    """Convergently SIGKILL every live non-exempt process owned by `agent_uid`.

    Explicitly forbids `SIGSTOP`/`SIGTSTP` and requires TWO consecutive clean
    scans of `/proc` before returning. Raises `PhaseIsolationError` on failure.
    """
    assert_signal_allowed(kill_signal)
    if kill_signal != signal.SIGKILL:
        raise BannedSignalError(
            f"phase termination requires SIGKILL, got signal {kill_signal}"
        )
    if max_rounds < 2:
        raise ValueError("max_rounds must be >= 2 to require two consecutive clean scans")
    if kill_fn is None:
        kill_fn = os.kill

    consecutive_clean = 0
    killed_pids: list[int] = []
    exempt_seen: set[int] = set()
    rounds = 0

    for round_idx in range(1, max_rounds + 1):
        rounds = round_idx
        targets, exempt = scan_live_agent_pids(
            agent_uid,
            proc_root=proc_root,
            keepalive_max_delta_ticks=keepalive_max_delta_ticks,
            self_pid=self_pid,
        )
        exempt_seen.update(exempt)
        if not targets:
            consecutive_clean += 1
            if consecutive_clean >= 2:
                return {
                    "converged": True,
                    "rounds": rounds,
                    "killed_pids": killed_pids,
                    "exempt_pids": sorted(exempt_seen),
                }
        else:
            consecutive_clean = 0
            for pid in targets:
                try:
                    kill_fn(pid, signal.SIGKILL)
                    killed_pids.append(pid)
                except ProcessLookupError:
                    pass
        if sleep_sec > 0:
            time.sleep(sleep_sec)

    raise PhaseIsolationError(
        f"failed to terminate all processes for uid={agent_uid} within {max_rounds} rounds "
        f"(killed={killed_pids})"
    )


def assert_zero_agent_processes(
    agent_uid: int = DEFAULT_UNPRIV_UID,
    *,
    proc_root: Path = Path("/proc"),
    keepalive_max_delta_ticks: int = 1000,
    self_pid: int | None = None,
) -> None:
    """Fail closed if any live non-exempt process owned by `agent_uid` exists."""
    live_targets, _ = scan_live_agent_pids(
        agent_uid,
        proc_root=proc_root,
        keepalive_max_delta_ticks=keepalive_max_delta_ticks,
        self_pid=self_pid,
    )
    if live_targets:
        raise PhaseIsolationError(
            f"zero-process assertion failed for uid={agent_uid}: "
            f"live non-exempt PIDs remain: {live_targets}"
        )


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


def _query_gpu_compute_pids_nvml() -> tuple[list[GpuComputeProcess], str] | None:
    """Query active GPU compute processes directly via libnvidia-ml.so.1."""
    lib = None
    for soname in ("libnvidia-ml.so.1", "libnvidia-ml.so"):
        try:
            lib = ctypes.CDLL(soname)
            break
        except OSError:
            continue
    if lib is None:
        return None

    init_fn = getattr(lib, "nvmlInit_v2", None) or getattr(lib, "nvmlInit", None)
    shutdown_fn = getattr(lib, "nvmlShutdown", None)
    count_fn = getattr(lib, "nvmlDeviceGetCount_v2", None) or getattr(lib, "nvmlDeviceGetCount", None)
    handle_fn = getattr(lib, "nvmlDeviceGetHandleByIndex_v2", None) or getattr(
        lib, "nvmlDeviceGetHandleByIndex", None
    )
    if not all((init_fn, shutdown_fn, count_fn, handle_fn)):
        return None

    if init_fn() != 0:
        return None
    try:
        dev_count = ctypes.c_uint(0)
        if count_fn(ctypes.byref(dev_count)) != 0:
            return None

        proc_fn = getattr(lib, "nvmlDeviceGetComputeRunningProcesses_v3", None)
        struct_cls: type[ctypes.Structure] = _NvmlProcessInfoV2
        if proc_fn is None:
            proc_fn = getattr(lib, "nvmlDeviceGetComputeRunningProcesses_v2", None)
        if proc_fn is None:
            proc_fn = getattr(lib, "nvmlDeviceGetComputeRunningProcesses", None)
            struct_cls = _NvmlProcessInfoV1
        if proc_fn is None:
            return None

        results: list[GpuComputeProcess] = []
        NVML_ERROR_INSUFFICIENT_SIZE = 7
        for idx in range(dev_count.value):
            handle = ctypes.c_void_p()
            if handle_fn(ctypes.c_uint(idx), ctypes.byref(handle)) != 0:
                continue
            info_count = ctypes.c_uint(0)
            rc = proc_fn(handle, ctypes.byref(info_count), None)
            if rc == 0 and info_count.value == 0:
                continue
            if rc != NVML_ERROR_INSUFFICIENT_SIZE and rc != 0:
                continue
            buf_size = max(info_count.value, 16)
            buf = (struct_cls * buf_size)()
            info_count = ctypes.c_uint(buf_size)
            rc = proc_fn(handle, ctypes.byref(info_count), buf)
            if rc != 0:
                continue
            for item_idx in range(info_count.value):
                item = buf[item_idx]
                used = int(item.usedGpuMemory)
                # NVML_VALUE_NOT_AVAILABLE is UINT64_MAX; clamp to 0 if unset.
                if used >= (1 << 62):
                    used = 0
                results.append(
                    GpuComputeProcess(
                        pid=int(item.pid),
                        device_index=idx,
                        used_memory_bytes=used,
                    )
                )
        return results, "nvml_v2"
    finally:
        shutdown_fn()


def _query_gpu_compute_pids_nvidia_smi() -> tuple[list[GpuComputeProcess], str] | None:
    """Fallback GPU compute PID query via `nvidia-smi`."""
    try:
        proc = subprocess.run(
            [
                "nvidia-smi",
                "--query-compute-apps=pid,used_memory",
                "--format=csv,noheader,nounits",
            ],
            check=False,
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            timeout=10,
        )
    except (OSError, subprocess.TimeoutExpired):
        return None
    if proc.returncode != 0:
        return None
    results: list[GpuComputeProcess] = []
    for line in proc.stdout.splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        parts = [p.strip() for p in stripped.split(",")]
        if not parts or not parts[0].isdigit():
            continue
        pid = int(parts[0])
        used_bytes = 0
        if len(parts) >= 2 and parts[1].isdigit():
            used_bytes = int(parts[1]) * 1024 * 1024
        results.append(GpuComputeProcess(pid=pid, device_index=0, used_memory_bytes=used_bytes))
    return results, "nvidia_smi"


def query_gpu_compute_processes() -> tuple[list[GpuComputeProcess], str]:
    """Query active GPU compute processes using NVML v2 with `nvidia-smi` fallback."""
    nvml_res = _query_gpu_compute_pids_nvml()
    if nvml_res is not None:
        return nvml_res
    smi_res = _query_gpu_compute_pids_nvidia_smi()
    if smi_res is not None:
        return smi_res
    raise PhaseIsolationError(
        "GPU compute process probe unavailable (neither libnvidia-ml.so.1 nor nvidia-smi succeeded)"
    )


def assert_zero_foreign_gpu_compute_pids(
    *,
    allowed_pids: Collection[int] | None = None,
    query_fn: Callable[[], tuple[list[GpuComputeProcess], str]] | None = None,
    require_gpu_probe: bool = True,
) -> tuple[str, tuple[int, ...]]:
    """Fail closed if any foreign GPU compute process is resident on any visible GPU.

    Returns `(probe_backend, foreign_pids)` when passing (`foreign_pids == ()`).
    """
    allowed = {os.getpid()} if allowed_pids is None else set(allowed_pids)
    probe = query_gpu_compute_processes if query_fn is None else query_fn
    try:
        procs, backend = probe()
    except PhaseIsolationError:
        if require_gpu_probe:
            raise
        return "unavailable", ()

    foreign = sorted({p.pid for p in procs if p.pid not in allowed})
    if foreign:
        details = ", ".join(
            f"pid={p.pid}(dev={p.device_index},mem={p.used_memory_bytes})"
            for p in procs
            if p.pid not in allowed
        )
        raise PhaseIsolationError(
            f"foreign GPU compute PID(s) detected via {backend}: {details}"
        )
    return backend, ()


def isolate_phase(
    agent_uid: int | str = DEFAULT_UNPRIV_UID,
    *,
    check_gpu: bool = False,
    allowed_gpu_pids: Collection[int] | None = None,
    max_rounds: int = 10,
    proc_root: Path = Path("/proc"),
    keepalive_max_delta_ticks: int = 1000,
    sleep_sec: float = 0.05,
    kill_fn: Callable[[int, int], None] | None = None,
    gpu_query_fn: Callable[[], tuple[list[GpuComputeProcess], str]] | None = None,
    require_gpu_probe: bool = True,
    self_pid: int | None = None,
) -> PhaseIsolationReport:
    """Execute a full non-overlapping phase isolation barrier.

    1. Convergently SIGKILLs every live non-exempt process owned by `agent_uid`.
    2. Independently asserts zero remaining `agent_uid` processes in `/proc`.
    3. If `check_gpu=True`, asserts zero foreign GPU compute PIDs.
    """
    uid = resolve_agent_uid(agent_uid)
    term = terminate_agent_processes_strict(
        uid,
        max_rounds=max_rounds,
        proc_root=proc_root,
        keepalive_max_delta_ticks=keepalive_max_delta_ticks,
        sleep_sec=sleep_sec,
        kill_fn=kill_fn,
        self_pid=self_pid,
    )
    assert_zero_agent_processes(
        uid,
        proc_root=proc_root,
        keepalive_max_delta_ticks=keepalive_max_delta_ticks,
        self_pid=self_pid,
    )
    gpu_backend = "skipped"
    foreign_gpu_pids: tuple[int, ...] = ()
    if check_gpu:
        gpu_backend, foreign_gpu_pids = assert_zero_foreign_gpu_compute_pids(
            allowed_pids=allowed_gpu_pids,
            query_fn=gpu_query_fn,
            require_gpu_probe=require_gpu_probe,
        )
    return PhaseIsolationReport(
        agent_uid=uid,
        rounds=int(term["rounds"]),
        killed_pids=tuple(term["killed_pids"]),
        exempt_pids=tuple(term["exempt_pids"]),
        gpu_checked=check_gpu,
        gpu_probe_backend=gpu_backend,
        foreign_gpu_pids=foreign_gpu_pids,
    )
