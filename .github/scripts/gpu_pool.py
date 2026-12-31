#!/usr/bin/env python3
"""Cooperative GPU leases shared by this host's trusted CI runners."""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import re
import signal
import subprocess
import sys
import time
from contextlib import contextmanager
from typing import Any, Callable

POOL_LABEL = "io.ai-infra-bench.pool"
GPU_LABEL = "io.ai-infra-bench.gpu."

# Stage 2 GPU hygiene gate (G2-06) constants
INFRA_ERROR_EXIT_CODE = 75
GPU_HYGIENE_MAX_MEMORY_MIB = 512
GPU_HYGIENE_MAX_TEMP_C = 80
GPU_HYGIENE_DEFAULT_RETRIES = 3
GPU_HYGIENE_DEFAULT_COOLDOWN_SEC = 15.0

NVIDIA_SMI_GPU_FIELDS = (
    "uuid",
    "memory.used",
    "temperature.gpu",
    "clocks_event_reasons.hw_thermal_slowdown",
    "ecc.errors.uncorrected.volatile.total",
    "compute_cap",
    "driver_version",
)


class Cancelled(Exception):
    pass


class GpuHygieneError(RuntimeError):
    """Raised when a leased GPU fails pre/post-lease thermal, VRAM, ECC, or process hygiene."""

    def __init__(
        self,
        message: str,
        *,
        violations: list[str] | None = None,
        telemetry: dict[str, Any] | None = None,
    ):
        super().__init__(message)
        self.violations = list(violations or [])
        self.telemetry = telemetry


@dataclass(frozen=True)
class GpuTelemetry:
    gpu_id: str
    uuid: str
    memory_used_mib: float
    temperature_c: float
    hw_thermal_slowdown: str
    uncorrected_ecc_total: int
    compute_cap: str
    driver_version: str
    compute_apps: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["compute_apps"] = list(self.compute_apps)
        return data


def _parse_ecc_count(raw: str) -> int:
    cleaned = raw.strip()
    if cleaned in ("", "[N/A]", "N/A", "[Not Supported]"):
        return 0
    if not re.fullmatch(r"\d+", cleaned):
        raise ValueError(f"unparseable ECC counter value: {raw!r}")
    return int(cleaned)


def parse_nvidia_smi_hygiene(
    gpu_id: str | int,
    gpu_csv: str,
    apps_csv: str,
) -> GpuTelemetry:
    """Parse `nvidia-smi --query-gpu=...` and `--query-compute-apps=...` CSV lines."""
    gpu_lines = [line.strip() for line in gpu_csv.splitlines() if line.strip()]
    if len(gpu_lines) != 1:
        raise ValueError(
            f"expected exactly 1 GPU telemetry line for GPU {gpu_id!r}, got {len(gpu_lines)}"
        )
    parts = [part.strip() for part in gpu_lines[0].split(",")]
    if len(parts) != len(NVIDIA_SMI_GPU_FIELDS):
        raise ValueError(
            f"expected {len(NVIDIA_SMI_GPU_FIELDS)} telemetry fields, got {len(parts)}: {gpu_lines[0]!r}"
        )
    uuid, mem_raw, temp_raw, thermal_raw, ecc_raw, compute_cap, driver_version = parts
    try:
        memory_used_mib = float(mem_raw)
        temperature_c = float(temp_raw)
    except ValueError as exc:
        raise ValueError(f"invalid numeric telemetry for GPU {gpu_id!r}: {exc}") from exc
    if not math.isfinite(memory_used_mib) or memory_used_mib < 0:
        raise ValueError(f"non-finite or negative memory.used for GPU {gpu_id!r}: {mem_raw!r}")
    if not math.isfinite(temperature_c) or temperature_c < 0:
        raise ValueError(f"non-finite or negative temperature.gpu for GPU {gpu_id!r}: {temp_raw!r}")
    uncorrected_ecc_total = _parse_ecc_count(ecc_raw)
    compute_apps = tuple(line.strip() for line in apps_csv.splitlines() if line.strip())
    return GpuTelemetry(
        gpu_id=str(gpu_id),
        uuid=uuid,
        memory_used_mib=memory_used_mib,
        temperature_c=temperature_c,
        hw_thermal_slowdown=thermal_raw,
        uncorrected_ecc_total=uncorrected_ecc_total,
        compute_cap=compute_cap,
        driver_version=driver_version,
        compute_apps=compute_apps,
    )


def evaluate_gpu_hygiene(
    telemetry: GpuTelemetry,
    *,
    max_memory_mib: float = GPU_HYGIENE_MAX_MEMORY_MIB,
    max_temp_c: float = GPU_HYGIENE_MAX_TEMP_C,
) -> list[str]:
    """Return human-readable hygiene violation strings (empty means healthy)."""
    violations: list[str] = []
    if telemetry.compute_apps:
        violations.append(
            f"residual compute apps present ({len(telemetry.compute_apps)}): "
            + "; ".join(telemetry.compute_apps)
        )
    if not math.isfinite(telemetry.memory_used_mib) or telemetry.memory_used_mib < 0:
        violations.append(f"memory.used={telemetry.memory_used_mib!r} is non-finite or negative")
    elif telemetry.memory_used_mib >= max_memory_mib:
        violations.append(
            f"memory.used={telemetry.memory_used_mib:.1f} MiB >= {max_memory_mib:.1f} MiB limit"
        )
    if not math.isfinite(telemetry.temperature_c) or telemetry.temperature_c < 0:
        violations.append(f"temperature.gpu={telemetry.temperature_c!r} is non-finite or negative")
    elif telemetry.temperature_c >= max_temp_c:
        violations.append(
            f"temperature.gpu={telemetry.temperature_c:.1f} C >= {max_temp_c:.1f} C limit"
        )
    thermal_status = telemetry.hw_thermal_slowdown.strip()
    if thermal_status not in ("Not Active", "[N/A]", "N/A", "[Not Supported]"):
        violations.append(
            f"hw_thermal_slowdown={telemetry.hw_thermal_slowdown!r} (expected 'Not Active' or unsupported)"
        )
    if telemetry.uncorrected_ecc_total != 0:
        violations.append(
            f"ecc.errors.uncorrected.volatile.total={telemetry.uncorrected_ecc_total} (expected 0)"
        )
    return violations


def query_nvidia_smi_hygiene(gpu_id: str | int, *, timeout: float = 30.0) -> GpuTelemetry:
    """Query `nvidia-smi` for a specific GPU index or UUID."""
    gpu_proc = subprocess.run(
        [
            "nvidia-smi",
            "-i",
            str(gpu_id),
            f"--query-gpu={','.join(NVIDIA_SMI_GPU_FIELDS)}",
            "--format=csv,noheader,nounits",
        ],
        check=True,
        capture_output=True,
        text=True,
        timeout=timeout,
    )
    apps_proc = subprocess.run(
        [
            "nvidia-smi",
            "-i",
            str(gpu_id),
            "--query-compute-apps=pid,process_name,used_memory",
            "--format=csv,noheader,nounits",
        ],
        check=True,
        capture_output=True,
        text=True,
        timeout=timeout,
    )
    return parse_nvidia_smi_hygiene(gpu_id, gpu_proc.stdout, apps_proc.stdout)


def check_gpu_hygiene(
    gpu_index: str | int,
    *,
    max_memory_mib: float = GPU_HYGIENE_MAX_MEMORY_MIB,
    max_temp_c: float = GPU_HYGIENE_MAX_TEMP_C,
    retries: int = GPU_HYGIENE_DEFAULT_RETRIES,
    cooldown_sec: float = GPU_HYGIENE_DEFAULT_COOLDOWN_SEC,
    query_fn: Callable[[str | int], GpuTelemetry] | None = None,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> dict[str, Any]:
    """Run bounded-retry GPU hygiene check (G2-06), raising GpuHygieneError on persistent failure."""
    if retries < 1:
        raise ValueError("retries must be >= 1")
    if cooldown_sec < 0:
        raise ValueError("cooldown_sec must be >= 0")
    poller = query_fn or query_nvidia_smi_hygiene
    last_telemetry: GpuTelemetry | None = None
    last_violations: list[str] = []

    for attempt in range(1, retries + 1):
        try:
            last_telemetry = poller(gpu_index)
        except (subprocess.SubprocessError, OSError, ValueError) as exc:
            last_violations = [f"nvidia-smi query failed: {exc}"]
        else:
            last_violations = evaluate_gpu_hygiene(
                last_telemetry,
                max_memory_mib=max_memory_mib,
                max_temp_c=max_temp_c,
            )
            if not last_violations:
                return {
                    "ok": True,
                    "gpu_id": str(gpu_index),
                    "attempts": attempt,
                    "telemetry": last_telemetry.to_dict(),
                    "violations": [],
                }
        if attempt < retries and cooldown_sec > 0:
            sleep_fn(cooldown_sec)

    raise GpuHygieneError(
        f"GPU {gpu_index} failed hygiene check after {retries} attempt(s): "
        + "; ".join(last_violations),
        violations=last_violations,
        telemetry=last_telemetry.to_dict() if last_telemetry is not None else None,
    )


class Pool:
    def __init__(self, config_path: Path):
        config = json.loads(config_path.read_text())
        self.devices = config["gpu_uuids"]
        if (
            not isinstance(self.devices, list)
            or not self.devices
            or any(not isinstance(d, str) or not re.fullmatch(r"GPU-[0-9a-f-]{36}", d) for d in self.devices)
            or len(set(self.devices)) != len(self.devices)
        ):
            raise ValueError("gpu_uuids must be a nonempty list of unique GPU UUIDs")
        self.state = Path(config["state_dir"])
        if not self.state.is_absolute():
            raise ValueError("state_dir must be absolute and shared by all runners")
        self.state.mkdir(parents=True, exist_ok=True)
        self.identity = hashlib.sha256(",".join(self.devices).encode()).hexdigest()[:16]

    @staticmethod
    def _try_lock(path):
        handle = path.open("a+")
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            handle.close()
            return None
        return handle

    @contextmanager
    def acquire(self, count, timeout=7200):
        if count not in (1, 2, 4) or count > len(self.devices):
            raise ValueError(f"unsupported GPU request: {count}; pool size: {len(self.devices)}")
        deadline = time.monotonic() + timeout
        admission = None
        selected = []
        try:
            # The waiter holding admission prevents later small requests from
            # taking free devices while its larger request is draining the pool.
            while admission is None:
                if time.monotonic() >= deadline:
                    raise TimeoutError("timed out waiting to enter GPU pool")
                admission = self._try_lock(self.state / "admission.lock")
                if admission is None:
                    time.sleep(0.1)
            while True:
                if time.monotonic() >= deadline:
                    raise TimeoutError("timed out waiting for enough GPUs")
                for index in range(len(self.devices)):
                    handle = self._try_lock(self.state / f"gpu-{index}.lock")
                    if handle is not None:
                        selected.append((index, handle))
                    if len(selected) == count:
                        break
                if len(selected) == count:
                    break
                for _, handle in selected:
                    handle.close()
                selected.clear()
                time.sleep(0.1)
            admission.close()
            admission = None
            yield selected
        finally:
            if admission is not None:
                admission.close()
            for _, handle in selected:
                handle.close()

    def cleanup(self, selected):
        """Only remove containers carrying our pool and leased-slot labels."""
        containers = set()
        for index, _ in selected:
            result = subprocess.run(
                ["docker", "ps", "-aq", "--filter", f"label={POOL_LABEL}={self.identity}",
                 "--filter", f"label={GPU_LABEL}{index}=true"],
                check=True, capture_output=True, text=True, timeout=30,
            )
            containers.update(result.stdout.split())
        if containers:
            subprocess.run(["docker", "rm", "-f", *sorted(containers)], check=True, timeout=120)

    def run(self, count, command, timeout=7200, *, check_hygiene: bool = False):
        with self.acquire(count, timeout) as selected:
            # A previous runner might have died after starting a container.
            # No process still holding these GPU leases can be alive here.
            self.cleanup(selected)
            devices = [self.devices[index] for index, _ in selected]
            if check_hygiene:
                for dev in devices:
                    report = check_gpu_hygiene(dev)
                    print(json.dumps({"event": "gpu_hygiene_ok", "phase": "pre_lease", **report}), flush=True)
            labels = {POOL_LABEL: self.identity}
            labels.update({f"{GPU_LABEL}{index}": "true" for index, _ in selected})
            env = os.environ.copy()
            env.update(
                AI_INFRA_GPU_UUIDS=",".join(devices),
                AI_INFRA_GPU_LABELS=json.dumps(labels),
                CUDA_VISIBLE_DEVICES=",".join(devices),
            )
            print(json.dumps({"event": "gpu_acquired", "gpu_uuids": devices}), flush=True)
            child = None
            child_rc: int | None = None
            pending_exc = False
            try:
                # Harbor itself inherits the locks. If this supervisor is killed,
                # the lease stays held until Harbor can no longer create containers.
                child = subprocess.Popen(
                    command, env=env, start_new_session=True,
                    pass_fds=tuple(handle.fileno() for _, handle in selected),
                )
                child_rc = child.wait()
                return child_rc
            except BaseException:
                pending_exc = True
                raise
            finally:
                # Finish cleanup even if GitHub sends repeated cancellation signals.
                old_handlers = {s: signal.signal(s, signal.SIG_IGN) for s in (signal.SIGINT, signal.SIGTERM)}
                post_hygiene_error: GpuHygieneError | None = None
                try:
                    if child is not None:
                        try:
                            os.killpg(child.pid, signal.SIGTERM)
                        except ProcessLookupError:
                            pass
                        try:
                            child.wait(timeout=20)
                        except subprocess.TimeoutExpired:
                            os.killpg(child.pid, signal.SIGKILL)
                            child.wait()
                        # The parent can exit before a child such as Compose.
                        # Stop remaining descendants before removing containers.
                        try:
                            os.killpg(child.pid, signal.SIGKILL)
                        except ProcessLookupError:
                            pass
                    self.cleanup(selected)
                    if check_hygiene:
                        for dev in devices:
                            try:
                                report = check_gpu_hygiene(dev)
                                print(json.dumps({"event": "gpu_hygiene_ok", "phase": "post_lease", **report}), flush=True)
                            except GpuHygieneError as err:
                                post_hygiene_error = err
                                print(
                                    json.dumps({
                                        "event": "gpu_hygiene_failed",
                                        "phase": "post_lease",
                                        "gpu_uuid": dev,
                                        "violations": err.violations,
                                    }),
                                    file=sys.stderr,
                                    flush=True,
                                )
                    print(json.dumps({"event": "gpu_released", "gpu_uuids": devices}), flush=True)
                finally:
                    for signum, handler in old_handlers.items():
                        signal.signal(signum, handler)
                if post_hygiene_error is not None and not pending_exc and child_rc == 0:
                    raise post_hygiene_error


def _main_health_check(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(
        prog="gpu_pool.py health-check",
        description="Verify GPU VRAM, temperature, thermal slowdown, ECC, and compute-apps hygiene (G2-06).",
    )
    parser.add_argument("--gpu", required=True, help="GPU index or UUID to check")
    parser.add_argument("--max-memory-mib", type=float, default=GPU_HYGIENE_MAX_MEMORY_MIB)
    parser.add_argument("--max-temp-c", type=float, default=GPU_HYGIENE_MAX_TEMP_C)
    parser.add_argument("--retries", type=int, default=GPU_HYGIENE_DEFAULT_RETRIES)
    parser.add_argument("--cooldown-sec", type=float, default=GPU_HYGIENE_DEFAULT_COOLDOWN_SEC)
    parser.add_argument("--json", action="store_true", help="Emit JSON report")
    args = parser.parse_args(argv)
    try:
        report = check_gpu_hygiene(
            args.gpu,
            max_memory_mib=args.max_memory_mib,
            max_temp_c=args.max_temp_c,
            retries=args.retries,
            cooldown_sec=args.cooldown_sec,
        )
    except GpuHygieneError as error:
        payload = {
            "ok": False,
            "gpu_id": str(args.gpu),
            "violations": error.violations,
            "telemetry": error.telemetry,
            "exit_code": INFRA_ERROR_EXIT_CODE,
        }
        if args.json:
            print(json.dumps(payload, indent=2))
        else:
            print(f"GPU infra hygiene error: {error}", file=sys.stderr)
        return INFRA_ERROR_EXIT_CODE
    except ValueError as error:
        print(f"GPU health-check argument error: {error}", file=sys.stderr)
        return 2

    if args.json:
        print(json.dumps(report, indent=2))
    else:
        t = report["telemetry"]
        print(
            f"OK: GPU {t['uuid']} healthy "
            f"(mem={t['memory_used_mib']:.1f}MiB, temp={t['temperature_c']:.1f}C, "
            f"cc={t['compute_cap']}, driver={t['driver_version']})"
        )
    return 0


def main(argv: list[str] | None = None):
    raw_argv = list(sys.argv[1:] if argv is None else argv)
    if raw_argv[:1] == ["health-check"]:
        return _main_health_check(raw_argv[1:])

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=os.environ.get("AI_INFRA_GPU_POOL_CONFIG"))
    parser.add_argument("--count", type=int, required=True)
    parser.add_argument("--timeout", type=float, default=7200)
    parser.add_argument(
        "--check-hygiene",
        action="store_true",
        default=os.environ.get("AI_INFRA_GPU_HYGIENE_CHECK") == "1",
        help="Run pre/post-lease GPU hygiene checks (G2-06)",
    )
    parser.add_argument("command", nargs=argparse.REMAINDER)
    args = parser.parse_args(raw_argv)
    command = args.command[1:] if args.command[:1] == ["--"] else args.command
    if args.config is None or not command:
        parser.error("a host-managed --config and command are required")
    def cancel(signum, frame):
        raise Cancelled(signum)
    for signum in (signal.SIGINT, signal.SIGTERM):
        signal.signal(signum, cancel)
    try:
        return Pool(args.config).run(args.count, command, args.timeout, check_hygiene=args.check_hygiene)
    except Cancelled as error:
        return 128 + error.args[0]
    except GpuHygieneError as error:
        print(f"GPU infra hygiene error: {error}", file=sys.stderr)
        return INFRA_ERROR_EXIT_CODE
    except (ValueError, TimeoutError, OSError, subprocess.SubprocessError) as error:
        print(f"GPU pool error: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
