#!/usr/bin/env python3
"""Parent-owned timing, dual-sided drift gating, and pre-import NVML v2 profiler.

All measurement lives strictly in the trusted root parent process:
- `ParentNvmlProfiler`: captures a pre-import baseline GPU VRAM reading before
  candidate code loads, polls GPU memory and active compute PIDs across the
  full execution window via NVML v2 (`libnvidia-ml.so.1`) with `nvidia-smi`
  fallback, and enforces foreign-PID isolation.
- `measure_with_drift_gate`: brackets candidate execution with a deterministic
  parent-owned hardware baseline probe (`t_pre` and `t_post`) and fails closed
  if symmetric dual-sided drift `|t_post - t_pre| / min(t_pre, t_post)` exceeds
  `max_drift` (detecting both throttling/contention slowdowns and pre-run
  interference speedups).
- `run_timed_rounds` & `compute_timing_stats`: enforces `rounds >= 5` and
  `warmup_rounds >= 1`, reporting median, mean, stdev, coefficient of variation
  (CV), IQR, and p90 from parent monotonic `time.perf_counter()`.
"""

from __future__ import annotations

from contextlib import contextmanager
import ctypes
from dataclasses import dataclass, field
import hashlib
import math
import os
import statistics
import subprocess
import threading
import time
from typing import Any, Callable, Collection, Iterator, Sequence, TypeVar

T = TypeVar("T")

MIN_TIMING_ROUNDS = 5
DEFAULT_WARMUP_ROUNDS = 3
DEFAULT_MAX_DRIFT = 0.15


class ProfilerError(RuntimeError):
    """Raised when parent profiling fails closed."""


class DriftGateError(ProfilerError):
    """Raised when pre/post hardware baseline drift exceeds tolerance."""


@dataclass(frozen=True)
class GpuMemorySnapshot:
    """Single NVML v2 memory and compute-PID sample across visible devices."""

    timestamp_sec: float
    total_used_bytes: int
    per_device_used_bytes: tuple[int, ...]
    compute_pids: tuple[int, ...] = field(default_factory=tuple)
    backend: str = "nvml_v2"


@dataclass(frozen=True)
class NvmlWindowReport:
    """Summary of pre-import baseline and full-window parent NVML v2 polling."""

    baseline_vram_bytes: int
    peak_vram_bytes: int
    delta_peak_vram_bytes: int
    per_device_baseline_bytes: tuple[int, ...]
    per_device_peak_bytes: tuple[int, ...]
    sample_count: int
    observed_pids: tuple[int, ...]
    foreign_pids: tuple[int, ...]
    backend: str


@dataclass(frozen=True)
class TimingStats:
    """Multi-round statistical timing summary."""

    rounds: int
    warmup_rounds: int
    samples_sec: tuple[float, ...]
    median_sec: float
    mean_sec: float
    stdev_sec: float
    cv: float
    min_sec: float
    max_sec: float
    p90_sec: float
    iqr_sec: float


@dataclass(frozen=True)
class DriftProbeReport:
    """Dual-sided pre/post baseline hardware drift verification report."""

    pre_sec: float
    post_sec: float
    drift_ratio: float
    max_over_min: float
    signed_change: float
    max_drift: float
    attempts: int
    attempt_drifts: tuple[float, ...]


class _NvmlMemoryV1(ctypes.Structure):
    _fields_ = [
        ("total", ctypes.c_ulonglong),
        ("free", ctypes.c_ulonglong),
        ("used", ctypes.c_ulonglong),
    ]


class _NvmlMemoryV2(ctypes.Structure):
    _fields_ = [
        ("version", ctypes.c_uint),
        ("total", ctypes.c_ulonglong),
        ("reserved", ctypes.c_ulonglong),
        ("free", ctypes.c_ulonglong),
        ("used", ctypes.c_ulonglong),
    ]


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


def _make_nvml_v2_struct_version(struct_size: int, version: int = 2) -> int:
    return struct_size | (version << 24)


def _sample_nvml_v2_once() -> GpuMemorySnapshot | None:
    """Take a single NVML v2 memory + compute-PID snapshot via ctypes."""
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
    mem_v2_fn = getattr(lib, "nvmlDeviceGetMemoryInfo_v2", None)
    mem_v1_fn = getattr(lib, "nvmlDeviceGetMemoryInfo", None)
    if not all((init_fn, shutdown_fn, count_fn, handle_fn)) or (mem_v2_fn is None and mem_v1_fn is None):
        return None

    if init_fn() != 0:
        return None
    try:
        dev_count = ctypes.c_uint(0)
        if count_fn(ctypes.byref(dev_count)) != 0 or dev_count.value == 0:
            return None

        proc_fn = getattr(lib, "nvmlDeviceGetComputeRunningProcesses_v3", None)
        proc_cls: type[ctypes.Structure] = _NvmlProcessInfoV2
        if proc_fn is None:
            proc_fn = getattr(lib, "nvmlDeviceGetComputeRunningProcesses_v2", None)
        if proc_fn is None:
            proc_fn = getattr(lib, "nvmlDeviceGetComputeRunningProcesses", None)
            proc_cls = _NvmlProcessInfoV1

        per_dev: list[int] = []
        pids: set[int] = set()
        NVML_ERROR_INSUFFICIENT_SIZE = 7
        for idx in range(dev_count.value):
            handle = ctypes.c_void_p()
            if handle_fn(ctypes.c_uint(idx), ctypes.byref(handle)) != 0:
                continue
            used_bytes: int | None = None
            if mem_v2_fn is not None:
                info2 = _NvmlMemoryV2()
                info2.version = _make_nvml_v2_struct_version(ctypes.sizeof(_NvmlMemoryV2), 2)
                if mem_v2_fn(handle, ctypes.byref(info2)) == 0:
                    used_bytes = int(info2.used)
            if used_bytes is None and mem_v1_fn is not None:
                info1 = _NvmlMemoryV1()
                if mem_v1_fn(handle, ctypes.byref(info1)) == 0:
                    used_bytes = int(info1.used)
            if used_bytes is None:
                return None
            per_dev.append(used_bytes)

            if proc_fn is not None:
                info_count = ctypes.c_uint(0)
                rc = proc_fn(handle, ctypes.byref(info_count), None)
                if rc == NVML_ERROR_INSUFFICIENT_SIZE or (rc == 0 and info_count.value > 0):
                    buf_len = max(info_count.value, 16)
                    buf = (proc_cls * buf_len)()
                    info_count = ctypes.c_uint(buf_len)
                    if proc_fn(handle, ctypes.byref(info_count), buf) == 0:
                        for i in range(info_count.value):
                            pids.add(int(buf[i].pid))

        return GpuMemorySnapshot(
            timestamp_sec=time.perf_counter(),
            total_used_bytes=sum(per_dev),
            per_device_used_bytes=tuple(per_dev),
            compute_pids=tuple(sorted(pids)),
            backend="nvml_v2",
        )
    finally:
        shutdown_fn()


def _sample_nvidia_smi_once() -> GpuMemorySnapshot | None:
    """Fallback single GPU memory + PID snapshot via `nvidia-smi`."""
    try:
        mem_proc = subprocess.run(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
            check=False,
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            timeout=10,
        )
        if mem_proc.returncode != 0:
            return None
        per_dev = [
            int(line.strip()) * 1024 * 1024
            for line in mem_proc.stdout.splitlines()
            if line.strip().isdigit()
        ]
        if not per_dev:
            return None

        pid_proc = subprocess.run(
            ["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader,nounits"],
            check=False,
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            timeout=10,
        )
        pids: set[int] = set()
        if pid_proc.returncode == 0:
            for line in pid_proc.stdout.splitlines():
                stripped = line.strip()
                if stripped.isdigit():
                    pids.add(int(stripped))
        return GpuMemorySnapshot(
            timestamp_sec=time.perf_counter(),
            total_used_bytes=sum(per_dev),
            per_device_used_bytes=tuple(per_dev),
            compute_pids=tuple(sorted(pids)),
            backend="nvidia_smi",
        )
    except (OSError, subprocess.TimeoutExpired):
        return None


def sample_gpu_memory_v2() -> GpuMemorySnapshot:
    """Take one GPU memory snapshot via NVML v2 with `nvidia-smi` fallback."""
    snap = _sample_nvml_v2_once()
    if snap is not None:
        return snap
    snap = _sample_nvidia_smi_once()
    if snap is not None:
        return snap
    raise ProfilerError(
        "NVML v2 GPU profiler unavailable (libnvidia-ml.so.1 and nvidia-smi both failed)"
    )


class ParentNvmlProfiler:
    """Parent-owned pre-import baseline + full-window NVML v2 VRAM profiler.

    Usage:
        profiler = ParentNvmlProfiler(poll_interval_sec=0.02)
        baseline = profiler.capture_pre_import_baseline()
        with profiler.window(allowed_pids={os.getpid(), worker_pid}) as active:
            ...  # execute candidate workload
        report = active.report
    """

    def __init__(
        self,
        *,
        poll_interval_sec: float = 0.02,
        sampler: Callable[[], GpuMemorySnapshot] | None = None,
        enforce_no_foreign_pids: bool = True,
    ) -> None:
        if poll_interval_sec <= 0:
            raise ValueError("poll_interval_sec must be > 0")
        self._poll_interval_sec = poll_interval_sec
        self._sampler = sample_gpu_memory_v2 if sampler is None else sampler
        self._enforce_no_foreign_pids = enforce_no_foreign_pids
        self._baseline: GpuMemorySnapshot | None = None
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None
        self._samples: list[GpuMemorySnapshot] = []
        self._errors: list[BaseException] = []
        self._lock = threading.Lock()
        self._allowed_pids: set[int] = {os.getpid()}
        self._last_report: NvmlWindowReport | None = None

    @property
    def baseline(self) -> GpuMemorySnapshot | None:
        return self._baseline

    @property
    def report(self) -> NvmlWindowReport | None:
        return self._last_report

    def capture_pre_import_baseline(self) -> GpuMemorySnapshot:
        """Capture baseline VRAM strictly before candidate import or worker launch."""
        snap = self._sampler()
        self._baseline = snap
        return snap

    def add_allowed_pid(self, pid: int) -> None:
        """Register an active verifier-owned worker PID as allowed during polling."""
        with self._lock:
            self._allowed_pids.add(int(pid))

    def _poll_loop(self) -> None:
        while not self._stop_event.is_set():
            try:
                snap = self._sampler()
                with self._lock:
                    self._samples.append(snap)
            except BaseException as exc:  # pragma: no cover - surfaced in stop()
                with self._lock:
                    self._errors.append(exc)
                return
            self._stop_event.wait(self._poll_interval_sec)

    def start(self, *, allowed_pids: Collection[int] | None = None) -> None:
        if self._baseline is None:
            raise ProfilerError(
                "capture_pre_import_baseline() must be called before starting NVML polling"
            )
        if self._thread is not None and self._thread.is_alive():
            raise ProfilerError("ParentNvmlProfiler polling window is already active")
        with self._lock:
            self._samples = [self._sampler()]
            self._errors = []
            self._allowed_pids = {os.getpid()} if allowed_pids is None else set(allowed_pids)
        self._stop_event.clear()
        self._thread = threading.Thread(target=self._poll_loop, daemon=True, name="nvml-v2-poll")
        self._thread.start()

    def stop(self) -> NvmlWindowReport:
        if self._baseline is None:
            raise ProfilerError("ParentNvmlProfiler has no pre-import baseline")
        self._stop_event.set()
        if self._thread is not None:
            self._thread.join(timeout=5.0)
            self._thread = None
        # Capture one final synchronous sample at window end.
        try:
            final_snap = self._sampler()
            with self._lock:
                self._samples.append(final_snap)
        except BaseException as exc:
            with self._lock:
                self._errors.append(exc)

        with self._lock:
            errors = list(self._errors)
            samples = list(self._samples)
            allowed = set(self._allowed_pids)

        if errors:
            raise ProfilerError(f"NVML v2 polling failed during window: {errors[0]}") from errors[0]
        if not samples:
            raise ProfilerError("NVML v2 polling recorded zero samples")

        base = self._baseline
        peak_total = max([base.total_used_bytes, *(s.total_used_bytes for s in samples)])
        num_devs = len(base.per_device_used_bytes)
        per_dev_peak = []
        for idx in range(num_devs):
            vals = [base.per_device_used_bytes[idx]]
            for s in samples:
                if idx < len(s.per_device_used_bytes):
                    vals.append(s.per_device_used_bytes[idx])
            per_dev_peak.append(max(vals))

        observed_pids = sorted({pid for s in samples for pid in s.compute_pids})
        foreign_pids = sorted(pid for pid in observed_pids if pid not in allowed)

        report = NvmlWindowReport(
            baseline_vram_bytes=base.total_used_bytes,
            peak_vram_bytes=peak_total,
            delta_peak_vram_bytes=max(0, peak_total - base.total_used_bytes),
            per_device_baseline_bytes=base.per_device_used_bytes,
            per_device_peak_bytes=tuple(per_dev_peak),
            sample_count=len(samples),
            observed_pids=tuple(observed_pids),
            foreign_pids=tuple(foreign_pids),
            backend=samples[-1].backend,
        )
        self._last_report = report

        if self._enforce_no_foreign_pids and foreign_pids:
            raise ProfilerError(
                f"foreign GPU compute PID(s) observed during NVML v2 profiling window: {foreign_pids}"
            )
        return report

    @contextmanager
    def window(self, *, allowed_pids: Collection[int] | None = None) -> Iterator[ParentNvmlProfiler]:
        """Poll NVML v2 continuously across the wrapped execution block."""
        self.start(allowed_pids=allowed_pids)
        try:
            yield self
        finally:
            self.stop()


def default_cpu_baseline_probe(iterations: int = 25000) -> float:
    """Deterministic parent-owned CPU micro-probe returning elapsed seconds."""
    if iterations <= 0:
        raise ValueError("iterations must be > 0")
    payload = b"verify-v2-drift-probe-seed-0001"
    t0 = time.perf_counter()
    digest = payload
    for _ in range(iterations):
        digest = hashlib.sha256(digest).digest()
    elapsed = time.perf_counter() - t0
    if len(digest) != 32:  # pragma: no cover - prevents dead-code elimination
        raise AssertionError("unexpected digest length")
    return max(elapsed, 1e-9)


def compute_dual_sided_drift(pre_sec: float, post_sec: float) -> tuple[float, float, float]:
    """Compute symmetric dual-sided drift `(drift_ratio, max_over_min, signed_change)`.

    Both throttling (`post >> pre`) and pre-run interference (`post << pre`)
    produce a positive `drift_ratio = |post - pre| / min(pre, post)`.
    """
    if not (math.isfinite(pre_sec) and math.isfinite(post_sec)):
        raise ValueError("probe timings must be finite")
    if pre_sec <= 0.0 or post_sec <= 0.0:
        raise ValueError("probe timings must be strictly positive")
    lo = min(pre_sec, post_sec)
    hi = max(pre_sec, post_sec)
    drift_ratio = (hi - lo) / lo
    max_over_min = hi / lo
    signed_change = (post_sec - pre_sec) / pre_sec
    return drift_ratio, max_over_min, signed_change


def measure_with_drift_gate(
    workload_fn: Callable[[], T],
    *,
    probe_fn: Callable[[], float] | None = None,
    max_drift: float = DEFAULT_MAX_DRIFT,
    max_retries: int = 2,
    retry_cooldown_sec: float = 0.1,
) -> tuple[T, DriftProbeReport]:
    """Run `workload_fn` bracketed by a dual-sided pre/post hardware drift gate.

    Fails closed with `DriftGateError` if neither initial attempt nor retries
    achieve `|t_post - t_pre| / min(t_pre, t_post) <= max_drift`.
    """
    if not math.isfinite(max_drift) or max_drift <= 0.0:
        raise ValueError(f"max_drift must be finite and > 0, got {max_drift!r}")
    if max_retries < 0:
        raise ValueError("max_retries must be >= 0")

    probe = default_cpu_baseline_probe if probe_fn is None else probe_fn
    attempt_drifts: list[float] = []
    last_pre = 0.0
    last_post = 0.0

    total_attempts = 1 + max_retries
    for attempt in range(1, total_attempts + 1):
        t_pre = float(probe())
        result = workload_fn()
        t_post = float(probe())
        drift_ratio, max_over_min, signed_change = compute_dual_sided_drift(t_pre, t_post)
        attempt_drifts.append(drift_ratio)
        last_pre, last_post = t_pre, t_post
        if drift_ratio <= max_drift:
            return result, DriftProbeReport(
                pre_sec=t_pre,
                post_sec=t_post,
                drift_ratio=drift_ratio,
                max_over_min=max_over_min,
                signed_change=signed_change,
                max_drift=max_drift,
                attempts=attempt,
                attempt_drifts=tuple(attempt_drifts),
            )
        if attempt < total_attempts and retry_cooldown_sec > 0:
            time.sleep(retry_cooldown_sec)

    raise DriftGateError(
        f"dual-sided pre/post drift gate failed after {total_attempts} attempt(s): "
        f"pre={last_pre:.6f}s post={last_post:.6f}s drift={attempt_drifts[-1]:.2%} "
        f"> max_drift={max_drift:.2%} (drifts={[round(d, 4) for d in attempt_drifts]})"
    )


def _percentile(sorted_vals: Sequence[float], pct: float) -> float:
    if not sorted_vals:
        raise ValueError("samples must be non-empty")
    if len(sorted_vals) == 1:
        return float(sorted_vals[0])
    pos = (pct / 100.0) * (len(sorted_vals) - 1)
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    if lo == hi:
        return float(sorted_vals[lo])
    frac = pos - lo
    return float(sorted_vals[lo] * (1.0 - frac) + sorted_vals[hi] * frac)


def compute_timing_stats(
    samples_sec: Sequence[float],
    *,
    warmup_rounds: int = DEFAULT_WARMUP_ROUNDS,
    min_rounds: int = MIN_TIMING_ROUNDS,
    max_cv: float | None = None,
) -> TimingStats:
    """Compute multi-round median, mean, stdev, CV, p90, and IQR with fail-closed checks."""
    if min_rounds < MIN_TIMING_ROUNDS:
        raise ValueError(f"min_rounds must be >= {MIN_TIMING_ROUNDS}")
    if len(samples_sec) < min_rounds:
        raise ValueError(
            f"timing requires at least {min_rounds} rounds, got {len(samples_sec)}"
        )
    vals = [float(x) for x in samples_sec]
    if not all(math.isfinite(x) and x > 0.0 for x in vals):
        raise ValueError("all timing samples must be finite and strictly positive")

    ordered = sorted(vals)
    median_sec = float(statistics.median(ordered))
    mean_sec = float(statistics.fmean(ordered))
    stdev_sec = float(statistics.stdev(ordered)) if len(ordered) >= 2 else 0.0
    cv = stdev_sec / mean_sec if mean_sec > 0.0 else 0.0
    q25 = _percentile(ordered, 25.0)
    q75 = _percentile(ordered, 75.0)
    p90 = _percentile(ordered, 90.0)

    stats = TimingStats(
        rounds=len(vals),
        warmup_rounds=warmup_rounds,
        samples_sec=tuple(vals),
        median_sec=median_sec,
        mean_sec=mean_sec,
        stdev_sec=stdev_sec,
        cv=cv,
        min_sec=ordered[0],
        max_sec=ordered[-1],
        p90_sec=p90,
        iqr_sec=q75 - q25,
    )
    if max_cv is not None and cv > max_cv:
        raise ProfilerError(
            f"timing CV {cv:.4f} exceeded max_cv={max_cv:.4f} across {len(vals)} rounds "
            f"(median={median_sec:.6f}s, stdev={stdev_sec:.6f}s)"
        )
    return stats


def run_timed_rounds(
    fn: Callable[[int], Any],
    *,
    rounds: int = 9,
    warmup_rounds: int = DEFAULT_WARMUP_ROUNDS,
    max_cv: float | None = None,
    sync_fn: Callable[[], None] | None = None,
) -> tuple[list[Any], TimingStats]:
    """Run `warmup_rounds` followed by `rounds` (>= 5) parent-timed rounds."""
    if rounds < MIN_TIMING_ROUNDS:
        raise ValueError(f"rounds must be >= {MIN_TIMING_ROUNDS}, got {rounds}")
    if warmup_rounds < 1:
        raise ValueError(f"warmup_rounds must be >= 1, got {warmup_rounds}")

    for w in range(warmup_rounds):
        fn(-(w + 1))
        if sync_fn is not None:
            sync_fn()

    outputs: list[Any] = []
    samples: list[float] = []
    for r in range(rounds):
        if sync_fn is not None:
            sync_fn()
        t0 = time.perf_counter()
        out = fn(r)
        if sync_fn is not None:
            sync_fn()
        elapsed = max(time.perf_counter() - t0, 1e-9)
        outputs.append(out)
        samples.append(elapsed)

    stats = compute_timing_stats(
        samples,
        warmup_rounds=warmup_rounds,
        min_rounds=MIN_TIMING_ROUNDS,
        max_cv=max_cv,
    )
    return outputs, stats
