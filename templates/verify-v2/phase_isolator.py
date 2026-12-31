#!/usr/bin/env python3
"""Non-overlapping phase isolator for Verify v2 benchmark verifiers.

Enforces fail-closed process and accelerator isolation between the agent phase
and each verification round:
- Convergent `SIGKILL` cleanup of all non-exempt processes owned by the
  unprivileged agent/worker UID (default 65534 / nobody, or resolved `agent`),
  treating any `/proc/<pid>` entry that vanishes mid-scan as a dirty scan so
  fork-hopping processes cannot slip past two clean scans.
- Optional atomic `cgroup.kill` or root-forked `setresuid(uid) + kill(-1, SIGKILL)`
  sweep when no verified keepalive shares `agent_uid`.
- Independent post-cleanup zero-process assertion across `/proc` (including
  multi-threaded non-zombie tasks and mid-scan vanish detection).
- Zero foreign GPU compute PID verification via NVML (`libnvidia-ml.so.1`) or
  `nvidia-smi` fallback that fails closed on any per-device query error or
  malformed output row.
- Explicit ban on `SIGSTOP` / `SIGTSTP` process suspension inside verifiers.
"""

from __future__ import annotations

import ctypes
from dataclasses import dataclass, field
import errno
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
EXEMPT_KEEPALIVE_EXE_NAMES: frozenset[str] = frozenset({
    "sleep",
    "coreutils",
    "busybox",
    "rosetta",
})


class PhaseIsolationError(RuntimeError):
    """Raised when phase isolation fails closed (lingering CPU/GPU PIDs or probe errors)."""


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
    atomic_sweep_used: bool = False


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
    """Resolve a numeric UID or username fail-closed (never silently falling back)."""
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


def _read_proc_uids(status_path: Path) -> tuple[set[int] | None, bool]:
    """Return `(uids, vanished)` where `vanished=True` if the PID exited mid-read."""
    try:
        text = status_path.read_text(encoding="utf-8", errors="ignore")
    except FileNotFoundError:
        return None, True
    except ProcessLookupError:
        return None, True
    except OSError as exc:
        if exc.errno in (errno.ENOENT, errno.ESRCH):
            return None, True
        return None, False
    for line in text.splitlines():
        if line.startswith("Uid:"):
            parts = line.split()[1:]
            try:
                return {int(val) for val in parts}, False
            except ValueError:
                return None, False
    return None, False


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


def _verify_keepalive_exe(proc_root: Path, pid: int) -> bool:
    """If `/proc/<pid>/exe` is readable, require an expected keepalive binary name."""
    exe_link = proc_root / str(pid) / "exe"
    if not exe_link.is_symlink():
        return True
    try:
        target = os.readlink(exe_link)
    except OSError:
        return False
    base = os.path.basename(target.removesuffix(" (deleted)"))
    return base in EXEMPT_KEEPALIVE_EXE_NAMES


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
        return _verify_keepalive_exe(proc_root, pid)
    if cmdline in ROSETTA_KEEPALIVE_CMDLINES:
        pid1_cmdline = _read_proc_cmdline(proc_root / "1" / "cmdline")
        return (
            bool(pid1_cmdline)
            and pid1_cmdline[0] == ROSETTA_PREFIX
            and _verify_keepalive_exe(proc_root, pid)
        )
    return False


def scan_live_agent_pids_detailed(
    agent_uid: int = DEFAULT_UNPRIV_UID,
    *,
    proc_root: Path = Path("/proc"),
    keepalive_max_delta_ticks: int = 1000,
    self_pid: int | None = None,
) -> tuple[list[int], list[int], list[int]]:
    """Return `(live_non_exempt_pids, exempt_keepalive_pids, vanished_pids)` for `agent_uid`.

    Any numeric PID entry that vanishes between directory listing and `/status`
    or `/stat` read is recorded in `vanished_pids` so callers treat the scan as
    dirty and defeat fork-hopping races.
    """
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
    vanished_pids: list[int] = []
    for entry in entries:
        if not entry.name.isdigit():
            continue
        pid = int(entry.name)
        if pid == 1 or pid == own_pid:
            continue
        # Fast-path filter on /proc/<pid> owner when scanning real /proc:
        # an unprivileged agent_uid process can only appear under st_uid == agent_uid
        # or st_uid == 0 (e.g. PR_SET_DUMPABLE=0). Keep checking all entries on mock proc_root.
        if proc_root == Path("/proc"):
            try:
                dir_st = os.lstat(entry)
            except FileNotFoundError:
                vanished_pids.append(pid)
                continue
            except OSError as exc:
                if exc.errno in (errno.ENOENT, errno.ESRCH):
                    vanished_pids.append(pid)
                continue
            if dir_st.st_uid != agent_uid and dir_st.st_uid != 0:
                continue
        uids, vanished = _read_proc_uids(entry / "status")
        if vanished:
            vanished_pids.append(pid)
            continue
        if uids is None or agent_uid not in uids:
            continue
        parsed = _read_proc_stat(entry / "stat")
        if parsed is None:
            vanished_pids.append(pid)
            continue
        if parsed[0] == "Z":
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

    return sorted(live_targets), sorted(exempt_pids), sorted(vanished_pids)


def scan_live_agent_pids(
    agent_uid: int = DEFAULT_UNPRIV_UID,
    *,
    proc_root: Path = Path("/proc"),
    keepalive_max_delta_ticks: int = 1000,
    self_pid: int | None = None,
) -> tuple[list[int], list[int]]:
    """Return `(live_non_exempt_pids, exempt_keepalive_pids)` for `agent_uid`."""
    live, exempt, _vanished = scan_live_agent_pids_detailed(
        agent_uid,
        proc_root=proc_root,
        keepalive_max_delta_ticks=keepalive_max_delta_ticks,
        self_pid=self_pid,
    )
    return live, exempt


def _atomic_uid_kill_all(agent_uid: int) -> bool:
    """Atomically SIGKILL every process owned by `agent_uid` via forked `kill(-1, SIGKILL)`.

    Requires root (`euid == 0`). Because `kill(-1, SIGKILL)` executes inside a
    single kernel tasklist lock while running as `agent_uid`, a fork-hopping
    process cannot evade termination.
    """
    if os.geteuid() != 0 or agent_uid <= 0:
        return False
    pid = os.fork()
    if pid == 0:
        try:
            os.setgroups([])
            os.setresgid(agent_uid, agent_uid, agent_uid)
            os.setresuid(agent_uid, agent_uid, agent_uid)
            os.kill(-1, signal.SIGKILL)
        except ProcessLookupError:
            os._exit(0)
        except BaseException:
            os._exit(1)
        os._exit(0)
    _, status = os.waitpid(pid, 0)
    if os.WIFSIGNALED(status) and os.WTERMSIG(status) == signal.SIGKILL:
        # The helper killed itself along with all sibling processes of agent_uid.
        return True
    return os.WIFEXITED(status) and os.WEXITSTATUS(status) == 0


def _try_cgroup_kill(cgroup_kill_path: Path | None) -> bool:
    if cgroup_kill_path is None:
        return False
    try:
        cgroup_kill_path.write_text("1\n", encoding="utf-8")
        return True
    except OSError as exc:
        raise PhaseIsolationError(
            f"failed to trigger atomic cgroup.kill at {cgroup_kill_path}: {exc}"
        ) from exc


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
    cgroup_kill_path: Path | None = None,
) -> dict[str, Any]:
    """Convergently SIGKILL every live non-exempt process owned by `agent_uid`.

    - Explicitly forbids `SIGSTOP` / `SIGTSTP`.
    - Uses atomic `cgroup.kill` (when supplied) or root `setresuid + kill(-1, SIGKILL)`
      when no verified keepalive belongs to `agent_uid`.
    - Requires TWO consecutive clean `/proc` scans with ZERO live targets AND
      ZERO mid-scan vanished PIDs (defeating fork-hopping races).
    - Raises `PhaseIsolationError` if convergence is not reached within `max_rounds`.
    """
    assert_signal_allowed(kill_signal)
    if kill_signal != signal.SIGKILL:
        raise BannedSignalError(
            f"phase termination requires SIGKILL, got signal {kill_signal}"
        )
    if max_rounds < 2:
        raise ValueError("max_rounds must be >= 2 to require two consecutive clean scans")
    use_default_kill = kill_fn is None
    if kill_fn is None:
        kill_fn = os.kill

    atomic_used = False
    if cgroup_kill_path is not None:
        atomic_used = _try_cgroup_kill(cgroup_kill_path)

    consecutive_clean = 0
    killed_pids: list[int] = []
    exempt_seen: set[int] = set()
    vanished_total = 0
    rounds = 0

    for round_idx in range(1, max_rounds + 1):
        rounds = round_idx
        targets, exempt, vanished = scan_live_agent_pids_detailed(
            agent_uid,
            proc_root=proc_root,
            keepalive_max_delta_ticks=keepalive_max_delta_ticks,
            self_pid=self_pid,
        )
        exempt_seen.update(exempt)
        vanished_total += len(vanished)

        if not targets and not vanished:
            consecutive_clean += 1
            if consecutive_clean >= 2:
                return {
                    "converged": True,
                    "rounds": rounds,
                    "killed_pids": killed_pids,
                    "exempt_pids": sorted(exempt_seen),
                    "vanished_count": vanished_total,
                    "atomic_sweep_used": atomic_used,
                }
        else:
            consecutive_clean = 0
            # When root on real /proc with no keepalive sharing agent_uid, perform an
            # atomic kill(-1, SIGKILL) as agent_uid to defeat fork-hopping processes.
            if (
                use_default_kill
                and proc_root == Path("/proc")
                and os.geteuid() == 0
                and not exempt_seen
            ):
                if _atomic_uid_kill_all(agent_uid):
                    atomic_used = True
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
        f"(killed={killed_pids}, vanished_during_scans={vanished_total})"
    )


def assert_zero_agent_processes(
    agent_uid: int = DEFAULT_UNPRIV_UID,
    *,
    proc_root: Path = Path("/proc"),
    keepalive_max_delta_ticks: int = 1000,
    self_pid: int | None = None,
) -> None:
    """Fail closed if any live non-exempt process owned by `agent_uid` or scan instability exists."""
    live_targets, _, vanished = scan_live_agent_pids_detailed(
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
    if vanished:
        raise PhaseIsolationError(
            f"zero-process assertion failed for uid={agent_uid}: "
            f"process(es) vanished mid-scan (possible fork-hopping): {vanished}"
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
    """Query active GPU compute processes directly via libnvidia-ml.so.1.

    Returns `None` ONLY if `libnvidia-ml.so` is not installed. Once loaded, any
    non-zero NVML return code raises `PhaseIsolationError` fail-closed.
    """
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
        raise PhaseIsolationError("libnvidia-ml.so loaded but missing required NVML v2 symbols")

    rc = init_fn()
    if rc != 0:
        raise PhaseIsolationError(f"nvmlInit_v2 failed with NVML rc={rc}")
    try:
        dev_count = ctypes.c_uint(0)
        rc = count_fn(ctypes.byref(dev_count))
        if rc != 0:
            raise PhaseIsolationError(f"nvmlDeviceGetCount_v2 failed with NVML rc={rc}")

        proc_fn = getattr(lib, "nvmlDeviceGetComputeRunningProcesses_v3", None)
        struct_cls: type[ctypes.Structure] = _NvmlProcessInfoV2
        if proc_fn is None:
            proc_fn = getattr(lib, "nvmlDeviceGetComputeRunningProcesses_v2", None)
        if proc_fn is None:
            proc_fn = getattr(lib, "nvmlDeviceGetComputeRunningProcesses", None)
            struct_cls = _NvmlProcessInfoV1
        if proc_fn is None:
            raise PhaseIsolationError(
                "libnvidia-ml.so missing nvmlDeviceGetComputeRunningProcesses symbol"
            )

        results: list[GpuComputeProcess] = []
        NVML_ERROR_INSUFFICIENT_SIZE = 7
        for idx in range(dev_count.value):
            handle = ctypes.c_void_p()
            rc = handle_fn(ctypes.c_uint(idx), ctypes.byref(handle))
            if rc != 0:
                raise PhaseIsolationError(
                    f"nvmlDeviceGetHandleByIndex_v2(dev={idx}) failed with NVML rc={rc}"
                )
            info_count = ctypes.c_uint(0)
            rc = proc_fn(handle, ctypes.byref(info_count), None)
            if rc == 0 and info_count.value == 0:
                continue
            if rc != NVML_ERROR_INSUFFICIENT_SIZE and rc != 0:
                raise PhaseIsolationError(
                    f"nvmlDeviceGetComputeRunningProcesses(dev={idx}) size query failed with rc={rc}"
                )

            buf_size = max(info_count.value, 16)
            queried = False
            for _attempt in range(4):
                buf = (struct_cls * buf_size)()
                info_count = ctypes.c_uint(buf_size)
                rc = proc_fn(handle, ctypes.byref(info_count), buf)
                if rc == 0:
                    queried = True
                    break
                if rc == NVML_ERROR_INSUFFICIENT_SIZE:
                    buf_size = max(info_count.value, buf_size * 2)
                    continue
                raise PhaseIsolationError(
                    f"nvmlDeviceGetComputeRunningProcesses(dev={idx}) failed with rc={rc}"
                )
            if not queried:
                raise PhaseIsolationError(
                    f"nvmlDeviceGetComputeRunningProcesses(dev={idx}) exceeded resize retries"
                )
            for item_idx in range(info_count.value):
                item = buf[item_idx]
                used = int(item.usedGpuMemory)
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


def _parse_nvidia_smi_compute_apps(
    apps_stdout: str,
    uuid_to_index: dict[str, int] | None = None,
) -> list[GpuComputeProcess]:
    """Parse `nvidia-smi --query-compute-apps=pid,gpu_uuid,used_memory` fail-closed."""
    results: list[GpuComputeProcess] = []
    uuid_map = uuid_to_index or {}
    for lineno, line in enumerate(apps_stdout.splitlines(), start=1):
        stripped = line.strip()
        if not stripped:
            continue
        parts = [p.strip() for p in stripped.split(",")]
        if not parts or not parts[0].isdigit():
            raise PhaseIsolationError(
                f"malformed nvidia-smi compute-apps row {lineno}: {stripped!r}"
            )
        pid = int(parts[0])
        dev_idx = 0
        used_bytes = 0
        if len(parts) >= 3:
            dev_idx = uuid_map.get(parts[1], 0)
            mem_raw = parts[2]
            if mem_raw.isdigit():
                used_bytes = int(mem_raw) * 1024 * 1024
            elif mem_raw not in {"[N/A]", "N/A", "[Not Supported]"}:
                raise PhaseIsolationError(
                    f"malformed nvidia-smi memory value on row {lineno}: {mem_raw!r}"
                )
        elif len(parts) == 2:
            if parts[1].isdigit():
                used_bytes = int(parts[1]) * 1024 * 1024
            elif parts[1] not in {"[N/A]", "N/A", "[Not Supported]"}:
                raise PhaseIsolationError(
                    f"malformed nvidia-smi memory value on row {lineno}: {parts[1]!r}"
                )
        results.append(GpuComputeProcess(pid=pid, device_index=dev_idx, used_memory_bytes=used_bytes))
    return results


def _query_gpu_compute_pids_nvidia_smi() -> tuple[list[GpuComputeProcess], str] | None:
    """Fallback GPU compute PID query via `nvidia-smi` (fail-closed on parse errors)."""
    try:
        gpu_proc = subprocess.run(
            ["nvidia-smi", "--query-gpu=index,uuid", "--format=csv,noheader,nounits"],
            check=False,
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            timeout=10,
        )
    except FileNotFoundError:
        return None
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise PhaseIsolationError(f"nvidia-smi device query failed: {exc}") from exc
    if gpu_proc.returncode != 0:
        raise PhaseIsolationError(
            f"nvidia-smi --query-gpu exited with code {gpu_proc.returncode}: {gpu_proc.stderr.strip()!r}"
        )
    uuid_map: dict[str, int] = {}
    for line in gpu_proc.stdout.splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) >= 2 and parts[0].isdigit():
            uuid_map[parts[1]] = int(parts[0])

    try:
        proc = subprocess.run(
            [
                "nvidia-smi",
                "--query-compute-apps=pid,gpu_uuid,used_memory",
                "--format=csv,noheader,nounits",
            ],
            check=False,
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            timeout=10,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise PhaseIsolationError(f"nvidia-smi compute-apps query failed: {exc}") from exc
    if proc.returncode != 0:
        raise PhaseIsolationError(
            f"nvidia-smi --query-compute-apps exited with code {proc.returncode}: {proc.stderr.strip()!r}"
        )
    return _parse_nvidia_smi_compute_apps(proc.stdout, uuid_map), "nvidia_smi"


def query_gpu_compute_processes() -> tuple[list[GpuComputeProcess], str]:
    """Query active GPU compute processes using NVML v2 with `nvidia-smi` fallback."""
    nvml_res = _query_gpu_compute_pids_nvml()
    if nvml_res is not None:
        return nvml_res
    smi_res = _query_gpu_compute_pids_nvidia_smi()
    if smi_res is not None:
        return smi_res
    raise PhaseIsolationError(
        "GPU compute process probe unavailable (neither libnvidia-ml.so.1 nor nvidia-smi found)"
    )


def assert_zero_foreign_gpu_compute_pids(
    *,
    allowed_pids: Collection[int] | None = None,
    query_fn: Callable[[], tuple[list[GpuComputeProcess], str]] | None = None,
    require_gpu_probe: bool = True,
) -> tuple[str, tuple[int, ...]]:
    """Fail closed if any foreign GPU compute process is resident on any visible GPU."""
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
    cgroup_kill_path: Path | None = None,
) -> PhaseIsolationReport:
    """Execute a full fail-closed non-overlapping phase isolation barrier."""
    uid = resolve_agent_uid(agent_uid)
    term = terminate_agent_processes_strict(
        uid,
        max_rounds=max_rounds,
        proc_root=proc_root,
        keepalive_max_delta_ticks=keepalive_max_delta_ticks,
        sleep_sec=sleep_sec,
        kill_fn=kill_fn,
        self_pid=self_pid,
        cgroup_kill_path=cgroup_kill_path,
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
        atomic_sweep_used=bool(term.get("atomic_sweep_used", False)),
    )
