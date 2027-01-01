#!/usr/bin/env python3
"""Root-side parent verifier for nixl-ucx-zero-copy-raw-desc-sgl (continuous roofline).

Security & anti-gaming architecture:
- Runs strictly as root; NEVER compiles or executes candidate code as root.
- Snapshots /workspace/nixl via copy_tree_nofollow(..., strict=True) into a
  root-owned read-only directory (blocks symlink/FIFO TOCTOU) and verifies
  public C++ API headers against /opt/nixl-base/include.
- Builds candidate libnixl.so + libplugin_UCX.so under unprivileged uid=65534
  with setpriv --no-new-privs, env -i, --wrap-mode=nodownload, and cgroup-clamped
  parallelism (cap <= 4), then immediately reaps all uid=65534 processes and
  asserts zero residual uid=65534 processes in /proc.
- Audits build.ninja compile flags and ELF dynamic symbols (readelf --dyn-syms)
  on every candidate .so to reject libc/clock/syscall interposition and confirm
  HAVE_UCX_SGL_API (writeSgl/readSgl) is genuinely compiled into libplugin_UCX.so.
- Compiles nixl_bench_worker WITHOUT linking libnixl.so (direct inline x86_64
  syscall wrappers for pipe IPC, affinity, and seccomp-BPF) and loads root-compiled
  adapter .so via dlopen(..., RTLD_NOW | RTLD_LOCAL).
- Delivers fresh per-RPC 128-bit cryptographic nonces exclusively over inherited
  O_CLOEXEC pipes (never on argv) and reads ALL raw transfer bytes, status codes,
  telemetry, and notifications directly from a parent-owned memfd shared memory
  buffer, hashing and verifying 100% of outputs out-of-process in root Python.
- Enforces strictly non-overlapping alternating baseline (uid=65533) and candidate
  (uid=65534) worker lifetimes (asserting zero processes of the other UID before
  every phase and before pre/post dual-kernel L1 + DRAM hardware probes).
- Pins 1t workers to a single physical CPU core (taskset + sched_setaffinity) and
  locks seccomp-BPF (blocking clone/clone3/fork/vfork/sched_setaffinity) plus
  parent /proc/<pid>/status Threads and CPU-time/wall-time checks.
- Posts and verifies 100% of prepared request handles in BENCH_PREP_POST_ALL with
  strict conservation-of-work deferral gates so lazy preparation fails cleanly.
"""

from __future__ import annotations

import hashlib
import json
import math
import mmap
import os
from pathlib import Path
import re
import secrets
import selectors
import shutil
import signal
import statistics
import struct
import subprocess
import sys
import tempfile
import time
from typing import Any

TESTS_DIR = Path(__file__).resolve().parent
if str(TESTS_DIR) not in sys.path:
    sys.path.insert(0, str(TESTS_DIR))

import float_reward
import verifier_lib
import verifier_pipe

WORKSPACE_DIR = Path("/workspace/nixl")
BASE_PREFIX = Path("/opt/nixl-base")
LOGS_DIR = Path("/logs/verifier")
REWARD_TXT = LOGS_DIR / "reward.txt"
METRICS_JSON = LOGS_DIR / "metrics.json"

BASELINE_UNPRIV_UID = 65533
BASELINE_UNPRIV_GID = 65533
CANDIDATE_UNPRIV_UID = 65534
CANDIDATE_UNPRIV_GID = 65534

WARMUP_ROUNDS = 2
TIMED_ROUNDS = 7
MAX_L1_PROBE_DRIFT = 0.05
MAX_MEM_PROBE_DRIFT = 0.12
MAX_PROBE_ATTEMPTS = 10
MAX_BUILD_JOBS = 4
MAX_LINE_BYTES = 1024 * 1024
SHM_SIZE_BYTES = 16 * 1024 * 1024

# Smooth continuous roofline parameters (calibrated at 8 CPUs on baseline/oracle/alt).
SPEEDUP_FLOOR = 1.08
SPEEDUP_CEIL = 2.30
MIN_E2E_NON_REGRESSION = 0.80
MAX_PREP_POST_SLOWDOWN = 1.12
MAX_DEFERRAL_FRACTION = 0.25
MAX_TOTAL_WORK_REGRESSION = 1.02
MAX_1T_CPU_WALL_RATIO = 1.30

NIXL_SUCCESS = 0
NIXL_ERR_INVALID_PARAM = -2

IMMUTABLE_PUBLIC_HEADERS = (
    ("src/api/cpp/nixl.h", "include/nixl.h"),
    ("src/api/cpp/nixl_descriptors.h", "include/nixl_descriptors.h"),
    ("src/api/cpp/nixl_params.h", "include/nixl_params.h"),
    ("src/api/cpp/nixl_notif.h", "include/nixl_notif.h"),
)

FORBIDDEN_INTERPOSITION_SYMS = frozenset(
    {
        "clock_gettime",
        "__clock_gettime",
        "gettimeofday",
        "__gettimeofday",
        "time",
        "nanosleep",
        "clock_nanosleep",
        "usleep",
        "sleep",
        "read",
        "__read",
        "write",
        "__write",
        "pread",
        "pread64",
        "pwrite",
        "pwrite64",
        "readv",
        "writev",
        "syscall",
        "prctl",
        "sched_setaffinity",
        "pthread_create",
        "clone",
        "fork",
        "vfork",
        "dlopen",
        "dlsym",
        "open",
        "open64",
        "openat",
        "close",
        "mmap",
        "munmap",
        "_exit",
        "exit",
        "quick_exit",
    }
)

FORBIDDEN_BUILD_FLAG_PATTERNS = (
    r"(?:^|\s)-Ofast(?:\s|$)",
    r"(?:^|\s)-ffast-math(?:\s|$)",
    r"(?:^|\s)-funsafe-math-optimizations(?:\s|$)",
    r"(?:^|\s)-ffinite-math-only(?:\s|$)",
    r"(?:^|\s)-march=native(?:\s|$)",
    r"(?:^|\s)-mtune=native(?:\s|$)",
    r"(?:^|\s)-flto(?:=[^\s]+)?(?:\s|$)",
    r"(?:^|\s)-Wl,--wrap(?:=|,)",
    r"(?:^|\s)-Wl,-init(?:=|,)",
    r"(?:^|\s)-Wl,--defsym(?:=|,)",
    r"(?:^|\s)-fno-semantic-interposition(?:\s|$)",
)

_HW_PROBE_CPP = r"""
#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <vector>

int main() {
    // Kernel 1: L1-resident ALU/frequency probe
    constexpr size_t N_L1 = 4096;
    std::vector<uint64_t> a(N_L1), b(N_L1);
    uint64_t s = 0x20261217ULL;
    for (size_t i = 0; i < N_L1; ++i) {
        s = s * 6364136223846793005ULL + 1442695040888963407ULL;
        a[i] = s;
        b[i] = s ^ (i * 0x9e3779b97f4a7c15ULL);
    }
    volatile uint64_t sink = 0;
    auto run_l1 = [&]() -> double {
        auto t0 = std::chrono::steady_clock::now();
        uint64_t acc = 0;
        for (int rep = 0; rep < 2000; ++rep) {
            for (size_t i = 0; i < N_L1; ++i) {
                acc = (acc ^ (a[i] + b[i])) * 0x100000001b3ULL;
            }
        }
        sink = acc;
        auto t1 = std::chrono::steady_clock::now();
        return std::chrono::duration<double>(t1 - t0).count();
    };
    (void)run_l1();
    (void)run_l1();
    std::vector<double> l1_samples;
    l1_samples.reserve(19);
    for (int k = 0; k < 19; ++k) l1_samples.push_back(run_l1());
    std::sort(l1_samples.begin(), l1_samples.end());

    // Kernel 2: 8 MiB L3/DRAM streaming bandwidth probe
    constexpr size_t N_MEM = 1024 * 1024; // 8 MiB of uint64_t
    std::vector<uint64_t> src(N_MEM), dst(N_MEM);
    for (size_t i = 0; i < N_MEM; ++i) {
        s = s * 6364136223846793005ULL + 1442695040888963407ULL;
        src[i] = s;
        dst[i] = 0;
    }
    auto run_mem = [&]() -> double {
        auto t0 = std::chrono::steady_clock::now();
        uint64_t acc = 0;
        for (int rep = 0; rep < 6; ++rep) {
            for (size_t i = 0; i < N_MEM; ++i) {
                uint64_t v = src[i] ^ static_cast<uint64_t>(rep);
                dst[i] = v;
                acc ^= v;
            }
        }
        sink ^= acc ^ dst[N_MEM - 1];
        auto t1 = std::chrono::steady_clock::now();
        return std::chrono::duration<double>(t1 - t0).count();
    };
    (void)run_mem();
    (void)run_mem();
    std::vector<double> mem_samples;
    mem_samples.reserve(11);
    for (int k = 0; k < 11; ++k) mem_samples.push_back(run_mem());
    std::sort(mem_samples.begin(), mem_samples.end());

    if (sink == 0xdeadbeefULL) std::puts("x");
    std::printf("%.9f %.9f\n", l1_samples[l1_samples.size() / 2],
                mem_samples[mem_samples.size() / 2]);
    return 0;
}
"""


def _write_metrics(data: dict[str, Any]) -> None:
    tmp_path = LOGS_DIR / f".metrics.{os.getpid()}.tmp"
    tmp_path.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.chmod(tmp_path, 0o644)
    os.replace(tmp_path, METRICS_JSON)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _cgroup_build_jobs(cap: int = MAX_BUILD_JOBS) -> int:
    quota_cpus: float | None = None
    cpu_max = Path("/sys/fs/cgroup/cpu.max")
    if cpu_max.is_file():
        try:
            parts = cpu_max.read_text(encoding="utf-8").strip().split()
            if len(parts) == 2 and parts[0] != "max":
                q, p = int(parts[0]), int(parts[1])
                if q > 0 and p > 0:
                    quota_cpus = q / p
        except (OSError, ValueError):
            pass
    if quota_cpus is None:
        q_path = Path("/sys/fs/cgroup/cpu/cpu.cfs_quota_us")
        p_path = Path("/sys/fs/cgroup/cpu/cpu.cfs_period_us")
        if q_path.is_file() and p_path.is_file():
            try:
                q = int(q_path.read_text(encoding="utf-8").strip())
                p = int(p_path.read_text(encoding="utf-8").strip())
                if q > 0 and p > 0:
                    quota_cpus = q / p
            except (OSError, ValueError):
                pass
    try:
        affinity = len(os.sched_getaffinity(0))
    except (AttributeError, OSError):
        affinity = cap
    limit = int(math.floor(quota_cpus)) if quota_cpus is not None else affinity
    limit = min(limit, affinity, cap)
    return max(1, limit)


def _pick_pin_cpu() -> int:
    try:
        cpus = sorted(os.sched_getaffinity(0))
        if cpus:
            return int(cpus[0])
    except (AttributeError, OSError):
        pass
    return 0


def _live_pids_for_uid(uid: int) -> list[int]:
    """Return all non-zombie PIDs currently owned by uid (real, effective, saved, or fs)."""
    found: list[int] = []
    for entry in os.listdir("/proc"):
        if not entry.isdigit():
            continue
        pid = int(entry)
        try:
            status_txt = Path(f"/proc/{pid}/status").read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        uid_match = False
        state_z = False
        for line in status_txt.splitlines():
            if line.startswith("State:"):
                parts = line.split()
                if len(parts) >= 2 and parts[1] == "Z":
                    state_z = True
            elif line.startswith("Uid:"):
                vals = {int(x) for x in line.split()[1:]}
                if uid in vals:
                    uid_match = True
        if uid_match and not state_z:
            found.append(pid)
    return found


def _reap_and_assert_zero_uid(uid: int, context: str) -> None:
    """Terminate all processes owned by uid and assert zero live processes remain in /proc."""
    verifier_lib.terminate_agent_processes(uid, max_rounds=100)
    rem = _live_pids_for_uid(uid)
    if rem:
        raise RuntimeError(f"residual uid={uid} processes remain during {context}: pids={rem}")


def _assert_zero_uid_processes(uid: int, context: str) -> None:
    rem = _live_pids_for_uid(uid)
    if rem:
        raise RuntimeError(f"unexpected uid={uid} processes alive during {context}: pids={rem}")


def _read_proc_threads_and_cpus(pid: int) -> tuple[int, set[str]]:
    status_txt = Path(f"/proc/{pid}/status").read_text(encoding="utf-8", errors="replace")
    threads = -1
    cpus_allowed: set[str] = set()
    for line in status_txt.splitlines():
        if line.startswith("Threads:"):
            threads = int(line.split()[1])
        elif line.startswith("Cpus_allowed_list:"):
            cpus_allowed.add(line.split(":", 1)[1].strip())
    task_dir = Path(f"/proc/{pid}/task")
    try:
        for tid_entry in task_dir.iterdir():
            if not tid_entry.name.isdigit():
                continue
            try:
                t_status = (tid_entry / "status").read_text(encoding="utf-8", errors="replace")
            except OSError:
                continue
            for line in t_status.splitlines():
                if line.startswith("Cpus_allowed_list:"):
                    cpus_allowed.add(line.split(":", 1)[1].strip())
    except OSError:
        pass
    if threads < 1:
        raise RuntimeError(f"failed to parse /proc/{pid}/status Threads")
    return threads, cpus_allowed


def _read_proc_cpu_seconds(pid: int) -> float:
    """Return total on-CPU seconds across all threads of pid (nanosecond schedstat preferred)."""
    task_dir = Path(f"/proc/{pid}/task")
    try:
        total_ns = 0
        counted = 0
        for tid_entry in task_dir.iterdir():
            if not tid_entry.name.isdigit():
                continue
            ss = (tid_entry / "schedstat").read_text(encoding="utf-8", errors="replace").split()
            if ss:
                total_ns += int(ss[0])
                counted += 1
        if counted > 0:
            return total_ns * 1e-9
    except (OSError, ValueError):
        pass
    stat_txt = Path(f"/proc/{pid}/stat").read_text(encoding="utf-8", errors="replace")
    rparen = stat_txt.rfind(")")
    fields = stat_txt[rparen + 2 :].split()
    utime = int(fields[11])
    stime = int(fields[12])
    ticks = os.sysconf(os.sysconf_names["SC_CLK_TCK"])
    return (utime + stime) / float(ticks)


def _roofline_score(speedup: float) -> float:
    if not math.isfinite(speedup) or speedup <= SPEEDUP_FLOOR:
        return 0.0
    if speedup >= SPEEDUP_CEIL:
        return 1.0
    raw = math.log(speedup / SPEEDUP_FLOOR) / math.log(SPEEDUP_CEIL / SPEEDUP_FLOOR)
    return round(min(1.0, max(0.0, raw)), 4)


def _find_nixl_libdir(prefix: Path) -> Path:
    for rel in ("lib/x86_64-linux-gnu", "lib64", "lib"):
        cand = prefix / rel
        if (cand / "libnixl.so").is_file():
            return cand
    raise RuntimeError(f"libnixl.so not found under {prefix}")


def _compile_trusted_host_and_probe(bin_dir: Path) -> tuple[Path, Path]:
    """Compile trusted worker host (NO -lnixl!) and dual-kernel hardware probe."""
    bin_dir.mkdir(parents=True, exist_ok=True)
    os.chmod(bin_dir, 0o755)

    harness_bin = bin_dir / "nixl_bench_worker"
    cmd = [
        "g++",
        "-std=c++20",
        "-O2",
        "-Wall",
        "-Wextra",
        str(TESTS_DIR / "bench_harness.cpp"),
        "-ldl",
        "-lpthread",
        "-o",
        str(harness_bin),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=120, check=False)
    if proc.returncode != 0:
        raise RuntimeError(f"failed to compile trusted bench_harness: {proc.stderr[-2000:]}")
    os.chmod(harness_bin, 0o555)

    probe_src = bin_dir / "hw_probe.cpp"
    probe_bin = bin_dir / "hw_probe"
    probe_src.write_text(_HW_PROBE_CPP, encoding="utf-8")
    proc2 = subprocess.run(
        ["g++", "-std=c++20", "-O2", str(probe_src), "-o", str(probe_bin)],
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    if proc2.returncode != 0:
        raise RuntimeError(f"failed to compile hw probe: {proc2.stderr[-1000:]}")
    probe_src.unlink()
    os.chmod(probe_bin, 0o555)
    return harness_bin, probe_bin


def _compile_adapter_so(out_so: Path, runtime_nixl_libdir: Path) -> Path:
    """Compile trusted nixl_adapter.cpp strictly against /opt/nixl-base headers and libs,
    setting DT_RPATH to runtime_nixl_libdir so dlopen(RTLD_LOCAL) binds the target library."""
    base_inc = BASE_PREFIX / "include"
    base_lib = _find_nixl_libdir(BASE_PREFIX)
    cmd = [
        "g++",
        "-std=c++20",
        "-O2",
        "-fPIC",
        "-shared",
        "-Wall",
        "-Wextra",
        f"-I{base_inc}",
        str(TESTS_DIR / "nixl_adapter.cpp"),
        f"-L{base_lib}",
        "-Wl,--disable-new-dtags",
        f"-Wl,-rpath,{runtime_nixl_libdir}:/usr/local/lib",
        "-lnixl",
        "-lnixl_build",
        "-lpthread",
        "-o",
        str(out_so),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=120, check=False)
    if proc.returncode != 0:
        raise RuntimeError(f"failed to compile nixl_adapter ({out_so.name}): {proc.stderr[-2000:]}")
    os.chmod(out_so, 0o555)
    return out_so


def _cpu_hardware_probe(probe_bin: Path, pin_cpu: int) -> tuple[float, float]:
    """Run dual-kernel (L1 ALU + 8 MiB DRAM stream) probe pinned to pin_cpu with zero workers alive."""
    _assert_zero_uid_processes(BASELINE_UNPRIV_UID, "hardware probe")
    _assert_zero_uid_processes(CANDIDATE_UNPRIV_UID, "hardware probe")
    proc = subprocess.run(
        ["taskset", "-c", str(pin_cpu), str(probe_bin)],
        check=True,
        capture_output=True,
        text=True,
        timeout=30,
    )
    parts = proc.stdout.strip().splitlines()[-1].split()
    if len(parts) != 2:
        raise RuntimeError(f"invalid CPU hardware probe reading: {proc.stdout!r}")
    l1_val, mem_val = float(parts[0]), float(parts[1])
    if not (math.isfinite(l1_val) and l1_val > 0.0 and math.isfinite(mem_val) and mem_val > 0.0):
        raise RuntimeError(f"non-finite CPU hardware probe reading: {proc.stdout!r}")
    return l1_val, mem_val


def _snapshot_candidate_source(dst_dir: Path) -> dict[str, Any]:
    """Snapshot /workspace/nixl safely with O_NOFOLLOW + strict=True into read-only dst_dir."""
    return verifier_lib.copy_tree_nofollow(WORKSPACE_DIR, dst_dir, strict=True, ignore_names=(".git", ".claude", ".agents", "__pycache__", ".pytest_cache"))


def _verify_immutable_public_headers(cand_src_dir: Path) -> None:
    """Fail closed if candidate tampered with immutable public C++ API headers."""
    for src_rel, base_rel in IMMUTABLE_PUBLIC_HEADERS:
        cand_h = cand_src_dir / src_rel
        base_h = BASE_PREFIX / base_rel
        if not cand_h.is_file() or cand_h.is_symlink():
            raise RuntimeError(f"candidate missing public header: {src_rel}")
        if _sha256_file(cand_h) != _sha256_file(base_h):
            raise RuntimeError(f"candidate tampered with immutable public header: {src_rel}")


def _audit_build_ninja_flags(build_ninja: Path) -> None:
    """Reject forbidden optimization or linker-wrapping flags injected via meson.build."""
    if not build_ninja.is_file():
        raise RuntimeError("candidate build missing build.ninja")
    text = build_ninja.read_text(encoding="utf-8", errors="ignore")
    for pat in FORBIDDEN_BUILD_FLAG_PATTERNS:
        m = re.search(pat, text)
        if m:
            raise RuntimeError(f"candidate build.ninja contains forbidden flag: {m.group(0).strip()}")


def _audit_candidate_elf_symbols(staged_sos: list[Path]) -> None:
    """Inspect candidate ELF dynamic symbols to block libc/clock interposition and verify SGL."""
    sgl_write_found = False
    sgl_read_found = False
    for so_path in staged_sos:
        proc = subprocess.run(
            ["readelf", "--dyn-syms", "-W", str(so_path)],
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
        )
        if proc.returncode != 0:
            raise RuntimeError(f"readelf failed on {so_path.name}: {proc.stderr[-500:]}")
        for line in proc.stdout.splitlines():
            parts = line.split()
            # Format: Num: Value Size Type Bind Vis Ndx Name
            if len(parts) < 8 or not parts[0].endswith(":"):
                continue
            bind, ndx, raw_name = parts[4], parts[6], parts[7]
            sym_name = raw_name.split("@", 1)[0]
            if ndx != "UND" and bind in ("GLOBAL", "WEAK"):
                if sym_name in FORBIDDEN_INTERPOSITION_SYMS:
                    raise RuntimeError(
                        f"candidate library {so_path.name} exports forbidden interposition symbol: "
                        f"{sym_name}"
                    )
                if so_path.name == "libplugin_UCX.so":
                    if "writeSgl" in sym_name and "ucp_dt_local_sgl_t" in sym_name:
                        sgl_write_found = True
                    if "readSgl" in sym_name and "ucp_dt_local_sgl_t" in sym_name:
                        sgl_read_found = True
    if not (sgl_write_found and sgl_read_found):
        raise RuntimeError(
            "candidate libplugin_UCX.so missing compiled HAVE_UCX_SGL_API symbols "
            "(nixlUcxEp::writeSgl / readSgl)"
        )


def _build_candidate_unprivileged(
    cand_src_dir: Path,
    build_dir: Path,
    install_dir: Path,
    jobs: int,
) -> dict[str, Any]:
    """Configure, compile, audit, and stage candidate NIXL+UCX strictly as uid=65534."""
    for d in (build_dir, install_dir):
        d.mkdir(parents=True, exist_ok=True)
        os.chown(d, CANDIDATE_UNPRIV_UID, CANDIDATE_UNPRIV_GID)
        os.chmod(d, 0o700)

    home_dir = build_dir.parent / "cand_home"
    home_dir.mkdir(parents=True, exist_ok=True)
    os.chown(home_dir, CANDIDATE_UNPRIV_UID, CANDIDATE_UNPRIV_GID)
    os.chmod(home_dir, 0o700)

    clean_env = [
        "PATH=/usr/local/bin:/usr/bin:/bin",
        f"HOME={home_dir}",
        f"TMPDIR={home_dir}",
        "PKG_CONFIG_PATH=/usr/local/lib/pkgconfig:/usr/lib/x86_64-linux-gnu/pkgconfig",
        "PYTHONDONTWRITEBYTECODE=1",
    ]
    priv_prefix = [
        "setpriv",
        f"--reuid={CANDIDATE_UNPRIV_UID}",
        f"--regid={CANDIDATE_UNPRIV_GID}",
        "--clear-groups",
        "--no-new-privs",
        "env",
        "-i",
        *clean_env,
    ]

    ninja_targets = [
        "src/core/libnixl.so",
        "src/infra/libnixl_build.so",
        "src/utils/common/libnixl_common.so",
        "src/utils/serdes/libserdes.so",
        "src/utils/device/libdevice_utils.so",
        "src/utils/device/proxy/libnixl_device_proxy.so",
        "src/plugins/ucx/libplugin_UCX.so",
        "src/plugins/tracing/core/libtrace_core.so",
    ]

    t0 = time.perf_counter()
    try:
        setup_cmd = [
            *priv_prefix,
            "meson",
            "setup",
            str(build_dir),
            str(cand_src_dir),
            f"--prefix={install_dir}",
            "--buildtype=release",
            "-Ducx_path=/usr/local",
            "-Denable_plugins=UCX",
            "-Dbuild_tests=false",
            "-Dbuild_examples=false",
            "-Dinstall_headers=true",
            "--wrap-mode=nodownload",
        ]
        p_setup = subprocess.run(setup_cmd, capture_output=True, text=True, timeout=180, check=False)
        if p_setup.returncode != 0:
            raise RuntimeError(
                f"candidate meson setup failed (rc={p_setup.returncode}): "
                f"{(p_setup.stdout + p_setup.stderr)[-2500:]}"
            )

        _audit_build_ninja_flags(build_dir / "build.ninja")

        compile_cmd = [
            *priv_prefix,
            "ninja",
            "-C",
            str(build_dir),
            f"-j{jobs}",
            *ninja_targets,
        ]
        p_comp = subprocess.run(compile_cmd, capture_output=True, text=True, timeout=420, check=False)
        if p_comp.returncode != 0:
            raise RuntimeError(
                f"candidate ninja build failed (rc={p_comp.returncode}): "
                f"{(p_comp.stdout + p_comp.stderr)[-2500:]}"
            )
    finally:
        # P0-1: Always reap any detached uid=65534 processes spawned during meson/ninja!
        _reap_and_assert_zero_uid(CANDIDATE_UNPRIV_UID, "post-candidate-build")

    stage_lib = install_dir / "lib" / "x86_64-linux-gnu"
    stage_plugins = stage_lib / "plugins"
    stage_plugins.mkdir(parents=True, exist_ok=True)
    staged_sos: list[Path] = []
    for rel in ninja_targets:
        src_so = build_dir / rel
        if not src_so.is_file() or src_so.is_symlink():
            raise RuntimeError(f"candidate build missing regular ELF target {rel}")
        dst_dir = stage_plugins if rel.startswith("src/plugins/") else stage_lib
        dst_so = dst_dir / src_so.name
        fd = os.open(src_so, os.O_RDONLY | os.O_NOFOLLOW)
        with os.fdopen(fd, "rb") as fin, dst_so.open("wb") as fout:
            shutil.copyfileobj(fin, fout)
        os.chmod(dst_so, 0o555)
        staged_sos.append(dst_so)

    _audit_candidate_elf_symbols(staged_sos)

    build_sec = time.perf_counter() - t0
    ro_install = install_dir.parent / "cand_install_ro"
    verifier_lib.copy_tree_nofollow(install_dir, ro_install, strict=True)
    return {
        "build_sec": round(build_sec, 3),
        "jobs": jobs,
        "ro_install": str(ro_install),
        "ro_libdir": str(_find_nixl_libdir(ro_install)),
    }


def _parse_shm_tlv(buf: memoryview, total_len: int) -> dict[str, bytes]:
    """Parse binary TLV records written into parent-owned shm_fd."""
    if total_len < 0 or total_len > len(buf):
        raise RuntimeError(f"invalid shm_bytes length: {total_len}")
    out: dict[str, bytes] = {}
    pos = 0
    while pos < total_len:
        if pos + 8 > total_len:
            raise RuntimeError("truncated TLV header in shm_fd")
        tlen, vlen = struct.unpack_from("<II", buf, pos)
        pos += 8
        if pos + tlen + vlen > total_len:
            raise RuntimeError("truncated TLV payload in shm_fd")
        tag = bytes(buf[pos : pos + tlen]).decode("utf-8")
        pos += tlen
        val = bytes(buf[pos : pos + vlen])
        pos += vlen
        out[tag] = val
    return out


def _verify_correctness_tlv(tlv: dict[str, bytes], salt_hex: str) -> dict[str, str]:
    """Validate ALL raw error codes, costs, telemetry, notifs, and hash ALL 14 raw slabs in root Python."""
    salt_u16 = int(salt_hex, 16) & 0xFFFF

    def get_i64(k: str) -> int:
        raw = tlv.get(k)
        if raw is None or len(raw) != 8:
            raise RuntimeError(f"missing/malformed i64 record {k}")
        return int(struct.unpack("<q", raw)[0])

    def get_u64(k: str) -> int:
        raw = tlv.get(k)
        if raw is None or len(raw) != 8:
            raise RuntimeError(f"missing/malformed u64 record {k}")
        return int(struct.unpack("<Q", raw)[0])

    def get_str(k: str) -> str:
        raw = tlv.get(k)
        if raw is None:
            raise RuntimeError(f"missing str record {k}")
        return raw.decode("utf-8", errors="replace")

    # 1. All 5 NIXL_ERR_INVALID_PARAM checks (verified strictly in root parent!)
    for name in ("empty", "mismatch", "neg", "oob", "len"):
        rc = get_i64(f"err_{name}_rc")
        ptr = get_u64(f"err_{name}_ptr")
        if rc != NIXL_ERR_INVALID_PARAM or ptr != 0:
            raise RuntimeError(
                f"error check '{name}' failed: expected rc={NIXL_ERR_INVALID_PARAM} ptr=0, "
                f"got rc={rc} ptr={ptr}"
            )

    # 2. Cost checks
    for pfx in ("single", "dense_merge", "dense_nomerge", "tp_above"):
        crc = get_i64(f"{pfx}_cost_rc")
        cdur = get_i64(f"{pfx}_cost_dur")
        if crc != NIXL_SUCCESS or cdur < 0:
            raise RuntimeError(f"estimateXferCost '{pfx}' failed: rc={crc} dur={cdur}")

    # 3. Telemetry checks
    expected_telem = {
        "single": (256, 1),
        "dense_merge": (512 * 256, 4),
        "dense_nomerge": (512 * 256, 512),
        "strided_gaps_merge": (256 * 193, 256),
        "strided_gaps_nomerge": (256 * 193, 256),
        "tp_above": (1024 * 256, 1024),
    }
    for pfx, (exp_bytes, exp_descs) in expected_telem.items():
        trc = get_i64(f"{pfx}_telem_rc")
        tb = get_u64(f"{pfx}_telem_bytes")
        td = get_u64(f"{pfx}_telem_descs")
        if trc != NIXL_SUCCESS or tb != exp_bytes or td != exp_descs:
            raise RuntimeError(
                f"telemetry '{pfx}' mismatch: rc={trc} bytes={tb} (exp {exp_bytes}) "
                f"descs={td} (exp {exp_descs})"
            )

    # 4. Raw notification checks
    expected_notifs = {
        "single_notif": f"single_ok_{salt_u16}",
        "repost_notif_0": f"repost_0_{salt_u16}",
        "repost_notif_1": f"repost_1_{salt_u16}",
        "tp_below_split_notif": f"tp_small_{salt_u16}",
        "tp_above_notif_0": f"tp_big_0_{salt_u16}",
        "tp_above_notif_1": f"tp_big_1_{salt_u16}",
    }
    for k, exp_msg in expected_notifs.items():
        got = get_str(k)
        if got != exp_msg:
            raise RuntimeError(f"notification '{k}' mismatch: got {got!r}, expected {exp_msg!r}")

    # 5. Root-parent SHA-256 digests of ALL 14 raw transferred slab payloads!
    expected_slabs = (
        "slab_single_write",
        "slab_dense_merge_write",
        "slab_dense_nomerge_write",
        "slab_repost_pass_0",
        "slab_repost_pass_1",
        "slab_create_xfer_write",
        "slab_scattered_read",
        "slab_strided_gaps_merge",
        "slab_strided_gaps_nomerge",
        "slab_tp_below_split",
        "slab_tp_merged_below_split",
        "slab_tp_above_split_pass_0",
        "slab_tp_above_split_pass_1",
        "slab_tp_above_split_read",
    )
    digests: dict[str, str] = {}
    for sk in expected_slabs:
        raw = tlv.get(sk)
        if not raw:
            raise RuntimeError(f"missing raw slab payload {sk}")
        digests[sk] = hashlib.sha256(raw).hexdigest()
    return digests


class _CppWorkerSession:
    """Parent-side controller for an isolated unprivileged worker over O_CLOEXEC pipes + memfd."""

    def __init__(
        self,
        *,
        label: str,
        harness_bin: Path,
        adapter_so: Path,
        nixl_libdir: Path,
        scratch_dir: Path,
        unpriv_uid: int,
        unpriv_gid: int,
        pin_cpu: int | None = None,
        extra_env: dict[str, str] | None = None,
    ) -> None:
        self.label = label
        self.unpriv_uid = unpriv_uid
        self.pin_cpu = pin_cpu
        self.cmd_w = -1
        self.obs_r = -1
        self.shm_fd = -1
        self.shm_mm: mmap.mmap | None = None
        self.proc: subprocess.Popen[bytes] | None = None
        self._buf = b""
        self._stderr_tail = b""

        scratch_dir.mkdir(parents=True, exist_ok=True)
        os.chown(scratch_dir, unpriv_uid, unpriv_gid)
        os.chmod(scratch_dir, 0o700)

        cmd_r, cmd_w = verifier_pipe.create_cloexec_pipe()
        obs_r, obs_w = verifier_pipe.create_cloexec_pipe()
        shm_fd = os.memfd_create(f"nixl_{label}", 0)
        try:
            os.ftruncate(shm_fd, SHM_SIZE_BYTES)
            os.fchown(shm_fd, unpriv_uid, unpriv_gid)
            os.fchmod(shm_fd, 0o600)
            self.shm_mm = mmap.mmap(shm_fd, SHM_SIZE_BYTES, mmap.MAP_SHARED, mmap.PROT_READ)

            plugin_dir = nixl_libdir / "plugins"
            clean_env = {
                "PATH": "/usr/local/bin:/usr/bin:/bin",
                "HOME": str(scratch_dir),
                "TMPDIR": str(scratch_dir),
                "LD_LIBRARY_PATH": f"{nixl_libdir}:/usr/local/lib",
                "NIXL_PLUGIN_DIR": str(plugin_dir),
                "UCX_LOG_LEVEL": "error",
                "UCX_TLS": "^posix",
                **(extra_env or {}),
            }
            env_pairs = [f"{k}={v}" for k, v in sorted(clean_env.items())]
            cmd: list[str] = []
            if pin_cpu is not None:
                cmd.extend(["taskset", "-c", str(pin_cpu)])
            cmd.extend(
                [
                    "setpriv",
                    f"--reuid={unpriv_uid}",
                    f"--regid={unpriv_gid}",
                    "--clear-groups",
                    "--no-new-privs",
                    "env",
                    "-i",
                    *env_pairs,
                    str(harness_bin),
                    "--cmd-fd",
                    str(cmd_r),
                    "--obs-fd",
                    str(obs_w),
                    "--shm-fd",
                    str(shm_fd),
                    "--shm-size",
                    str(SHM_SIZE_BYTES),
                    "--adapter",
                    str(adapter_so),
                ]
            )
            if pin_cpu is not None:
                cmd.extend(["--pin-cpu", str(pin_cpu)])

            self.proc = subprocess.Popen(
                cmd,
                cwd=str(scratch_dir),
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.PIPE,
                close_fds=True,
                pass_fds=(cmd_r, obs_w, shm_fd),
                start_new_session=True,
            )
            os.close(cmd_r)
            os.close(obs_w)
            cmd_r = -1
            obs_w = -1
            self.cmd_w = cmd_w
            self.obs_r = obs_r
            self.shm_fd = shm_fd
            shm_fd = -1
            os.set_blocking(self.obs_r, False)
            assert self.proc.stderr is not None
            os.set_blocking(self.proc.stderr.fileno(), False)
        except Exception:
            for fd in (cmd_r, cmd_w, obs_r, obs_w, shm_fd):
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
        return self.proc.pid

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

    def _read_json_line(self, expected_nonce: str, timeout_sec: float) -> dict[str, Any]:
        deadline = time.monotonic() + timeout_sec
        sel = selectors.DefaultSelector()
        sel.register(self.obs_r, selectors.EVENT_READ)
        try:
            while True:
                nl = self._buf.find(b"\n")
                if nl != -1:
                    raw = self._buf[:nl]
                    self._buf = self._buf[nl + 1 :]
                    payload = json.loads(raw.decode("utf-8"))
                    if not isinstance(payload, dict) or payload.get("nonce") != expected_nonce:
                        raise RuntimeError(f"[{self.label}] invalid worker response or nonce mismatch")
                    return payload
                if len(self._buf) > MAX_LINE_BYTES:
                    raise RuntimeError(f"[{self.label}] response exceeded MAX_LINE_BYTES")
                rem = deadline - time.monotonic()
                if rem <= 0:
                    self._drain_stderr()
                    raise TimeoutError(
                        f"[{self.label}] timed out after {timeout_sec}s "
                        f"(stderr={self._stderr_tail.decode('utf-8', 'replace')[-600:]})"
                    )
                events = sel.select(min(rem, 0.25))
                self._drain_stderr()
                if not events:
                    if self.proc is not None and self.proc.poll() is not None:
                        raise RuntimeError(
                            f"[{self.label}] exited unexpectedly (rc={self.proc.returncode}): "
                            f"{self._stderr_tail.decode('utf-8', 'replace')[-600:]}"
                        )
                    continue
                try:
                    chunk = os.read(self.obs_r, 65536)
                except BlockingIOError:
                    continue
                if not chunk:
                    self._drain_stderr()
                    rc = self.proc.poll() if self.proc else None
                    raise RuntimeError(
                        f"[{self.label}] closed obs pipe (rc={rc}): "
                        f"{self._stderr_tail.decode('utf-8', 'replace')[-600:]}"
                    )
                self._buf += chunk
        finally:
            sel.close()

    def call(self, op_and_args: str, *, timeout_sec: float = 120.0) -> tuple[dict[str, Any], float]:
        """Send one RPC command with a fresh per-RPC 128-bit nonce over pipe; return (resp, wall_sec)."""
        rpc_nonce = secrets.token_hex(16)
        data = (f"{rpc_nonce} {op_and_args.strip()}\n").encode("utf-8")
        t0 = time.perf_counter()
        view = memoryview(data)
        sent = 0
        while sent < len(data):
            try:
                n = os.write(self.cmd_w, view[sent:])
            except InterruptedError:
                continue
            if n <= 0:
                raise RuntimeError(f"[{self.label}] broken cmd pipe")
            sent += n
        resp = self._read_json_line(rpc_nonce, timeout_sec)
        t1 = time.perf_counter()
        return resp, (t1 - t0)

    def read_shm_tlv(self, shm_bytes: int) -> dict[str, bytes]:
        assert self.shm_mm is not None
        mv = memoryview(self.shm_mm)
        try:
            return _parse_shm_tlv(mv, shm_bytes)
        finally:
            mv.release()

    def hash_shm_prefix(self, shm_bytes: int) -> str:
        assert self.shm_mm is not None
        if shm_bytes <= 0 or shm_bytes > SHM_SIZE_BYTES:
            raise RuntimeError(f"[{self.label}] invalid shm_bytes={shm_bytes}")
        mv = memoryview(self.shm_mm)
        try:
            return hashlib.sha256(mv[:shm_bytes]).hexdigest()
        finally:
            mv.release()

    def close(self) -> None:
        if self.cmd_w >= 0:
            try:
                if self.proc is not None and self.proc.poll() is None:
                    try:
                        os.write(self.cmd_w, f"{secrets.token_hex(8)} SHUTDOWN\n".encode("utf-8"))
                    except OSError:
                        pass
            finally:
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
        if self.proc is not None:
            try:
                self.proc.wait(timeout=3.0)
            except subprocess.TimeoutExpired:
                try:
                    os.killpg(os.getpgid(self.proc.pid), signal.SIGKILL)
                except OSError:
                    self.proc.kill()
                try:
                    self.proc.wait(timeout=3.0)
                except subprocess.TimeoutExpired:
                    pass
            if self.proc.stderr is not None:
                try:
                    self.proc.stderr.close()
                except OSError:
                    pass
            self.proc = None
        if self.shm_mm is not None:
            try:
                self.shm_mm.close()
            except OSError:
                pass
            self.shm_mm = None
        if self.shm_fd >= 0:
            try:
                os.close(self.shm_fd)
            except OSError:
                pass
            self.shm_fd = -1
        _reap_and_assert_zero_uid(self.unpriv_uid, f"close-{self.label}")


def _fail_closed(reason: str, metrics: dict[str, Any]) -> int:
    metrics["verdict"] = "fail"
    metrics["failure_reason"] = reason
    metrics["reward"] = 0.0
    _write_metrics(metrics)
    float_reward.write_float_reward_atomic(REWARD_TXT, 0.0, rubric=None)
    print(f"VERIFIER_FAIL: {reason}", file=sys.stderr)
    return 0


def _run_correctness_isolated(
    *,
    label: str,
    harness_bin: Path,
    adapter_so: Path,
    nixl_libdir: Path,
    scratch_dir: Path,
    uid: int,
    gid: int,
    s1: str,
    s2: str,
    salt: str,
    extra_env: dict[str, str] | None = None,
) -> dict[str, str]:
    """Run correctness in a strictly isolated non-overlapping worker and verify raw shm outputs."""
    _assert_zero_uid_processes(BASELINE_UNPRIV_UID, f"pre-{label}")
    _assert_zero_uid_processes(CANDIDATE_UNPRIV_UID, f"pre-{label}")
    worker = _CppWorkerSession(
        label=label,
        harness_bin=harness_bin,
        adapter_so=adapter_so,
        nixl_libdir=nixl_libdir,
        scratch_dir=scratch_dir,
        unpriv_uid=uid,
        unpriv_gid=gid,
        extra_env=extra_env,
    )
    try:
        pong, _ = worker.call("PING", timeout_sec=15.0)
        if not pong.get("ok"):
            raise RuntimeError(f"{label} PING failed: {pong}")
        resp, _ = worker.call(f"CORRECTNESS {s1} {s2} {salt}", timeout_sec=120.0)
        if not resp.get("ok"):
            raise RuntimeError(f"{label} correctness failed: {resp.get('fail_msg') or resp}")
        tlv = worker.read_shm_tlv(int(resp["shm_bytes"]))
        return _verify_correctness_tlv(tlv, salt)
    finally:
        worker.close()


def main() -> int:
    metrics: dict[str, Any] = {
        "schema_version": "nixl_ucx_sgl_verifier.v2",
        "reward_type": "float",
        "verdict": "running",
        "reward": 0.0,
    }
    work_root = Path(tempfile.mkdtemp(prefix="nixl-verify-", dir="/tmp"))
    os.chmod(work_root, 0o755)

    try:
        _reap_and_assert_zero_uid(BASELINE_UNPRIV_UID, "startup")
        _reap_and_assert_zero_uid(CANDIDATE_UNPRIV_UID, "startup")

        pin_cpu = _pick_pin_cpu()
        metrics["pin_cpu"] = pin_cpu

        # 1. Compile trusted worker host (NO -lnixl), dual-kernel probe, and baseline adapter.
        bin_dir = work_root / "trusted_bin"
        harness_bin, probe_bin = _compile_trusted_host_and_probe(bin_dir)
        base_libdir = _find_nixl_libdir(BASE_PREFIX)
        base_adapter_so = _compile_adapter_so(bin_dir / "libnixl_adapter_base.so", base_libdir)

        # 2. Snapshot candidate source safely with O_NOFOLLOW + strict=True and check public headers.
        cand_src_dir = work_root / "cand_src"
        snap_info = _snapshot_candidate_source(cand_src_dir)
        metrics["snapshot"] = snap_info
        _verify_immutable_public_headers(cand_src_dir)

        # 3. Build candidate strictly unprivileged, reap uid=65534, audit flags & ELF symbols.
        jobs = _cgroup_build_jobs(MAX_BUILD_JOBS)
        build_info = _build_candidate_unprivileged(
            cand_src_dir,
            work_root / "cand_build",
            work_root / "cand_install",
            jobs,
        )
        metrics["candidate_build"] = build_info
        cand_libdir = Path(build_info["ro_libdir"])
        cand_adapter_so = _compile_adapter_so(bin_dir / "libnixl_adapter_cand.so", cand_libdir)
        os.chmod(bin_dir, 0o555)

        # 4. Strictly non-overlapping Correctness Suite (baseline -> cand SGL -> cand non-SGL).
        s1 = secrets.token_hex(8)
        s2 = secrets.token_hex(8)
        salt = secrets.token_hex(8)

        base_digests = _run_correctness_isolated(
            label="baseline_corr",
            harness_bin=harness_bin,
            adapter_so=base_adapter_so,
            nixl_libdir=base_libdir,
            scratch_dir=work_root / "base_corr_scratch",
            uid=BASELINE_UNPRIV_UID,
            gid=BASELINE_UNPRIV_GID,
            s1=s1,
            s2=s2,
            salt=salt,
        )
        cand_digests = _run_correctness_isolated(
            label="candidate_corr",
            harness_bin=harness_bin,
            adapter_so=cand_adapter_so,
            nixl_libdir=cand_libdir,
            scratch_dir=work_root / "cand_corr_scratch",
            uid=CANDIDATE_UNPRIV_UID,
            gid=CANDIDATE_UNPRIV_GID,
            s1=s1,
            s2=s2,
            salt=salt,
        )
        if cand_digests != base_digests:
            mismatches = [k for k in base_digests if base_digests.get(k) != cand_digests.get(k)]
            return _fail_closed(
                f"candidate correctness raw payload mismatch on subcases: {mismatches}", metrics
            )

        fb_digests = _run_correctness_isolated(
            label="candidate_nosgl",
            harness_bin=harness_bin,
            adapter_so=cand_adapter_so,
            nixl_libdir=cand_libdir,
            scratch_dir=work_root / "cand_nosgl_scratch",
            uid=CANDIDATE_UNPRIV_UID,
            gid=CANDIDATE_UNPRIV_GID,
            s1=s1,
            s2=s2,
            salt=salt,
            extra_env={"NIXL_PLUGIN_UCX_SGL_ENABLE": "0"},
        )
        if fb_digests != base_digests:
            mismatches = [k for k in base_digests if base_digests.get(k) != fb_digests.get(k)]
            return _fail_closed(
                f"candidate non-SGL fallback raw payload mismatch on subcases: {mismatches}",
                metrics,
            )
        metrics["correctness"] = {
            "sgl_subcases_passed": len(base_digests),
            "nosgl_fallback_passed": True,
        }

        # 5. Strictly non-overlapping Alternating Timed Benchmark with dual-kernel pre/post probes.
        # 1T uses single-agent UCX self/memory RMA (UCX_TLS=^posix,cma,tcp,sysv) so post_all
        # takes ~6-10 ms (comparable to prep ~10-16 ms!), giving huge signal on both E2E and
        # deferred-prep detection. 2T threadpool uses sysv/memory RMA (UCX_TLS=^posix,cma,tcp).
        prep_workloads = [
            ("prep_1t_1024", "1t", 1024, 160, 1, "seq_runs"),
            ("prep_1t_seq", "1t", 4096, 96, 1, "seq_runs"),
            ("prep_1t_scat", "1t", 4096, 96, 1, "scattered"),
        ]
        e2e_1t_workloads = [
            ("e2e_1t_2048", "1t", 2048, 384, 1, "seq_runs"),
        ]
        e2e_tp_workloads = [
            ("e2e_2t_1024", "2t", 1024, 256, 1, "seq_runs"),
        ]

        l1_drift = 1.0
        mem_drift = 1.0
        timing_results: dict[str, Any] = {}
        base_1t_threads: int | None = None

        for attempt in range(1, MAX_PROBE_ATTEMPTS + 1):
            pre_l1, pre_mem = _cpu_hardware_probe(probe_bin, pin_cpu)

            prep_base_t: dict[str, list[float]] = {w[0]: [] for w in prep_workloads}
            prep_cand_t: dict[str, list[float]] = {w[0]: [] for w in prep_workloads}
            post_base_t: dict[str, list[float]] = {w[0]: [] for w in prep_workloads}
            post_cand_t: dict[str, list[float]] = {w[0]: [] for w in prep_workloads}
            e2e_base_t: dict[str, list[float]] = {
                w[0]: [] for w in (e2e_1t_workloads + e2e_tp_workloads)
            }
            e2e_cand_t: dict[str, list[float]] = {
                w[0]: [] for w in (e2e_1t_workloads + e2e_tp_workloads)
            }

            total_rounds = WARMUP_ROUNDS + TIMED_ROUNDS

            # --- Phase A: Single-core pinned + seccomp-BPF thread-clamped 1T rounds ---
            for r_idx in range(total_rounds):
                is_timed = r_idx >= WARMUP_ROUNDS
                order = (
                    [
                        ("base", BASELINE_UNPRIV_UID, BASELINE_UNPRIV_GID, base_adapter_so, base_libdir),
                        ("cand", CANDIDATE_UNPRIV_UID, CANDIDATE_UNPRIV_GID, cand_adapter_so, cand_libdir),
                    ]
                    if (r_idx % 2 == 0)
                    else [
                        ("cand", CANDIDATE_UNPRIV_UID, CANDIDATE_UNPRIV_GID, cand_adapter_so, cand_libdir),
                        ("base", BASELINE_UNPRIV_UID, BASELINE_UNPRIV_GID, base_adapter_so, base_libdir),
                    ]
                )

                # Pre-draw fresh round seeds/salts (same inputs for base and cand, never repeated).
                prep_inputs = [
                    (w, secrets.token_hex(8), secrets.token_hex(8)) for w in prep_workloads
                ]
                e2e_1t_inputs = [
                    (w, secrets.token_hex(8), secrets.token_hex(8)) for w in e2e_1t_workloads
                ]

                round_results: dict[str, dict[str, Any]] = {"base": {}, "cand": {}}

                for tag, uid, gid, adapter_so, libdir in order:
                    _assert_zero_uid_processes(BASELINE_UNPRIV_UID, f"pre-1t-{tag}-r{r_idx}")
                    _assert_zero_uid_processes(CANDIDATE_UNPRIV_UID, f"pre-1t-{tag}-r{r_idx}")

                    worker = _CppWorkerSession(
                        label=f"{tag}_1t_r{r_idx}",
                        harness_bin=harness_bin,
                        adapter_so=adapter_so,
                        nixl_libdir=libdir,
                        scratch_dir=work_root / f"{tag}_1t_scratch",
                        unpriv_uid=uid,
                        unpriv_gid=gid,
                        pin_cpu=pin_cpu,
                        extra_env={"UCX_TLS": "^posix,cma,tcp,sysv"},
                    )
                    try:
                        # 8 slabs x 16 runs x 32 blocks x 64B = 4096 blocks, prog=0, self_loopback=1
                        r_init, _ = worker.call("INIT_BENCH 1t 8 16 32 64 128 0 0 1", timeout_sec=60.0)
                        if not r_init.get("ok"):
                            return _fail_closed(
                                f"INIT_BENCH 1t failed on {tag}: {r_init}", metrics
                            )

                        # Install seccomp-BPF thread/fork/affinity lock (TSYNC across all threads)!
                        r_sec, _ = worker.call("LOCK_SECCOMP", timeout_sec=15.0)
                        if not r_sec.get("ok"):
                            return _fail_closed(
                                f"LOCK_SECCOMP failed on {tag}: {r_sec}", metrics
                            )

                        # P2-3: Ensure no helper process was forked before LOCK_SECCOMP.
                        live_uid_pids = _live_pids_for_uid(uid)
                        if live_uid_pids != [worker.pid]:
                            return _fail_closed(
                                f"{tag} 1t unexpected extra uid={uid} processes after LOCK_SECCOMP: "
                                f"expected [{worker.pid}], got {live_uid_pids}",
                                metrics,
                            )

                        init_threads, cpus_set = _read_proc_threads_and_cpus(worker.pid)
                        if cpus_set != {str(pin_cpu)}:
                            return _fail_closed(
                                f"{tag} 1t worker affinity escaped pin_cpu={pin_cpu}: "
                                f"Cpus_allowed_list={sorted(cpus_set)}",
                                metrics,
                            )
                        if tag == "base":
                            if base_1t_threads is None:
                                base_1t_threads = init_threads
                        elif base_1t_threads is not None and init_threads > base_1t_threads:
                            return _fail_closed(
                                f"candidate spawned extra threads before seccomp: "
                                f"{init_threads} > baseline {base_1t_threads}",
                                metrics,
                            )

                        round_cpu0 = _read_proc_cpu_seconds(worker.pid)
                        round_wall0 = time.perf_counter()

                        # Run all 1T prep workloads (100% full reveal via BENCH_PREP_POST_ALL!)
                        for (name, mode, nblk, batch_sz, skip_m, pat), seed_hex, salt_hex in prep_inputs:
                            resp_p, dt_p = worker.call(
                                f"BENCH_PREP_BEGIN {mode} {nblk} {batch_sz} {skip_m} {pat} {seed_hex}",
                                timeout_sec=120.0,
                            )
                            if not resp_p.get("ok"):
                                return _fail_closed(
                                    f"{name} BENCH_PREP_BEGIN failed on {tag}: "
                                    f"{resp_p.get('fail_msg') or resp_p}",
                                    metrics,
                                )
                            thr_after, cpus_after = _read_proc_threads_and_cpus(worker.pid)
                            if thr_after > init_threads or cpus_after != {str(pin_cpu)}:
                                return _fail_closed(
                                    f"{name} 1t thread/affinity violation on {tag}: "
                                    f"threads={thr_after}/{init_threads} cpus={sorted(cpus_after)}",
                                    metrics,
                                )

                            resp_v, dt_v = worker.call(
                                f"BENCH_PREP_POST_ALL {mode} {salt_hex}",
                                timeout_sec=120.0,
                            )
                            if not resp_v.get("ok"):
                                return _fail_closed(
                                    f"{name} BENCH_PREP_POST_ALL failed on {tag}: "
                                    f"{resp_v.get('fail_msg') or resp_v}",
                                    metrics,
                                )
                            thr_after2, cpus_after2 = _read_proc_threads_and_cpus(worker.pid)
                            if thr_after2 > init_threads or cpus_after2 != {str(pin_cpu)}:
                                return _fail_closed(
                                    f"{name} post-all thread/affinity violation on {tag}: "
                                    f"threads={thr_after2}/{init_threads} cpus={sorted(cpus_after2)}",
                                    metrics,
                                )
                            shm_hash = worker.hash_shm_prefix(int(resp_v["shm_bytes"]))
                            round_results[tag][name] = {
                                "prepared": int(resp_p["prepared"]),
                                "total_bytes": int(resp_v["total_bytes"]),
                                "total_descs": int(resp_v["total_descs"]),
                                "shm_hash": shm_hash,
                                "dt_p": dt_p,
                                "dt_v": dt_v,
                            }

                        # Run 1T E2E workload
                        for (name, mode, nblk, iters, skip_m, pat), seed_hex, salt_hex in e2e_1t_inputs:
                            resp_e, dt_e = worker.call(
                                f"BENCH_E2E {mode} {nblk} {iters} {skip_m} {pat} {seed_hex} {salt_hex}",
                                timeout_sec=120.0,
                            )
                            if not resp_e.get("ok"):
                                return _fail_closed(
                                    f"{name} BENCH_E2E failed on {tag}: "
                                    f"{resp_e.get('fail_msg') or resp_e}",
                                    metrics,
                                )
                            thr_after, cpus_after = _read_proc_threads_and_cpus(worker.pid)
                            if thr_after > init_threads or cpus_after != {str(pin_cpu)}:
                                return _fail_closed(
                                    f"{name} 1t E2E thread/affinity violation on {tag}: "
                                    f"threads={thr_after}/{init_threads} cpus={sorted(cpus_after)}",
                                    metrics,
                                )
                            shm_hash = worker.hash_shm_prefix(int(resp_e["shm_bytes"]))
                            round_results[tag][name] = {
                                "total_bytes": int(resp_e["total_bytes"]),
                                "total_descs": int(resp_e["total_descs"]),
                                "shm_hash": shm_hash,
                                "dt": dt_e,
                            }

                        round_cpu1 = _read_proc_cpu_seconds(worker.pid)
                        round_wall1 = time.perf_counter()
                        round_wall_dt = max(round_wall1 - round_wall0, 0.05)
                        cpu_wall_ratio = (round_cpu1 - round_cpu0) / round_wall_dt
                        if cpu_wall_ratio > MAX_1T_CPU_WALL_RATIO:
                            return _fail_closed(
                                f"1t round {r_idx} CPU/wall ratio {cpu_wall_ratio:.2f} "
                                f"exceeded {MAX_1T_CPU_WALL_RATIO} on {tag}",
                                metrics,
                            )
                    finally:
                        worker.close()

                # Verify candidate vs baseline raw shm_fd hashes & telemetry for round r_idx!
                for (name, *_), _, _ in prep_inputs:
                    b_res = round_results["base"][name]
                    c_res = round_results["cand"][name]
                    if (
                        c_res["prepared"] != b_res["prepared"]
                        or c_res["total_bytes"] != b_res["total_bytes"]
                        or c_res["total_descs"] != b_res["total_descs"]
                        or c_res["shm_hash"] != b_res["shm_hash"]
                    ):
                        return _fail_closed(
                            f"{name} round {r_idx} raw shm payload/telemetry mismatch vs baseline",
                            metrics,
                        )
                    if is_timed:
                        prep_base_t[name].append(b_res["dt_p"])
                        prep_cand_t[name].append(c_res["dt_p"])
                        post_base_t[name].append(b_res["dt_v"])
                        post_cand_t[name].append(c_res["dt_v"])

                for (name, *_), _, _ in e2e_1t_inputs:
                    b_res = round_results["base"][name]
                    c_res = round_results["cand"][name]
                    if (
                        c_res["total_bytes"] != b_res["total_bytes"]
                        or c_res["total_descs"] != b_res["total_descs"]
                        or c_res["shm_hash"] != b_res["shm_hash"]
                    ):
                        return _fail_closed(
                            f"{name} round {r_idx} E2E raw shm payload mismatch vs baseline",
                            metrics,
                        )
                    if is_timed:
                        e2e_base_t[name].append(b_res["dt"])
                        e2e_cand_t[name].append(c_res["dt"])

            # --- Phase B: Non-overlapping 2T ThreadPool E2E rounds ---
            for r_idx in range(total_rounds):
                is_timed = r_idx >= WARMUP_ROUNDS
                order = (
                    [
                        ("base", BASELINE_UNPRIV_UID, BASELINE_UNPRIV_GID, base_adapter_so, base_libdir),
                        ("cand", CANDIDATE_UNPRIV_UID, CANDIDATE_UNPRIV_GID, cand_adapter_so, cand_libdir),
                    ]
                    if (r_idx % 2 == 0)
                    else [
                        ("cand", CANDIDATE_UNPRIV_UID, CANDIDATE_UNPRIV_GID, cand_adapter_so, cand_libdir),
                        ("base", BASELINE_UNPRIV_UID, BASELINE_UNPRIV_GID, base_adapter_so, base_libdir),
                    ]
                )
                e2e_tp_inputs = [
                    (w, secrets.token_hex(8), secrets.token_hex(8)) for w in e2e_tp_workloads
                ]
                round_results = {"base": {}, "cand": {}}

                for tag, uid, gid, adapter_so, libdir in order:
                    _assert_zero_uid_processes(BASELINE_UNPRIV_UID, f"pre-2t-{tag}-r{r_idx}")
                    _assert_zero_uid_processes(CANDIDATE_UNPRIV_UID, f"pre-2t-{tag}-r{r_idx}")

                    worker = _CppWorkerSession(
                        label=f"{tag}_2t_r{r_idx}",
                        harness_bin=harness_bin,
                        adapter_so=adapter_so,
                        nixl_libdir=libdir,
                        scratch_dir=work_root / f"{tag}_2t_scratch",
                        unpriv_uid=uid,
                        unpriv_gid=gid,
                        pin_cpu=None,
                        extra_env={"UCX_TLS": "^posix,cma,tcp"},
                    )
                    try:
                        # 8 slabs x 16 runs x 16 blocks x 64B = 2048 blocks, split_bs=128, 2 threads, prog=1, self=0
                        r_init, _ = worker.call("INIT_BENCH 2t 8 16 16 64 128 2 1 0", timeout_sec=60.0)
                        if not r_init.get("ok"):
                            return _fail_closed(
                                f"INIT_BENCH 2t failed on {tag}: {r_init}", metrics
                            )
                        for (name, mode, nblk, iters, skip_m, pat), seed_hex, salt_hex in e2e_tp_inputs:
                            resp_e, dt_e = worker.call(
                                f"BENCH_E2E {mode} {nblk} {iters} {skip_m} {pat} {seed_hex} {salt_hex}",
                                timeout_sec=120.0,
                            )
                            if not resp_e.get("ok"):
                                return _fail_closed(
                                    f"{name} BENCH_E2E failed on {tag}: "
                                    f"{resp_e.get('fail_msg') or resp_e}",
                                    metrics,
                                )
                            shm_hash = worker.hash_shm_prefix(int(resp_e["shm_bytes"]))
                            round_results[tag][name] = {
                                "total_bytes": int(resp_e["total_bytes"]),
                                "total_descs": int(resp_e["total_descs"]),
                                "shm_hash": shm_hash,
                                "dt": dt_e,
                            }
                    finally:
                        worker.close()

                for (name, *_), _, _ in e2e_tp_inputs:
                    b_res = round_results["base"][name]
                    c_res = round_results["cand"][name]
                    if (
                        c_res["total_bytes"] != b_res["total_bytes"]
                        or c_res["total_descs"] != b_res["total_descs"]
                        or c_res["shm_hash"] != b_res["shm_hash"]
                    ):
                        return _fail_closed(
                            f"{name} round {r_idx} E2E raw shm payload mismatch vs baseline",
                            metrics,
                        )
                    if is_timed:
                        e2e_base_t[name].append(b_res["dt"])
                        e2e_cand_t[name].append(c_res["dt"])

            post_l1, post_mem = _cpu_hardware_probe(probe_bin, pin_cpu)
            l1_drift = abs(post_l1 - pre_l1) / max(pre_l1, 1e-9)
            mem_drift = abs(post_mem - pre_mem) / max(pre_mem, 1e-9)

            timing_results = {
                "attempt": attempt,
                "pre_l1_sec": round(pre_l1, 6),
                "post_l1_sec": round(post_l1, 6),
                "l1_drift": round(l1_drift, 5),
                "pre_mem_sec": round(pre_mem, 6),
                "post_mem_sec": round(post_mem, 6),
                "mem_drift": round(mem_drift, 5),
                "base_1t_threads": base_1t_threads,
                "prep": {},
                "e2e": {},
            }
            for w in prep_workloads:
                k = w[0]
                bm = float(statistics.median(prep_base_t[k]))
                cm = float(statistics.median(prep_cand_t[k]))
                pbm = float(statistics.median(post_base_t[k]))
                pcm = float(statistics.median(post_cand_t[k]))
                prep_saved = bm - cm
                post_added = max(0.0, pcm - pbm)
                def_frac = (post_added / prep_saved) if prep_saved > 1e-6 else 0.0
                timing_results["prep"][k] = {
                    "base_median_sec": round(bm, 6),
                    "cand_median_sec": round(cm, 6),
                    "speedup": round(bm / max(cm, 1e-9), 4),
                    "post_base_median_sec": round(pbm, 6),
                    "post_cand_median_sec": round(pcm, 6),
                    "post_ratio": round(pcm / max(pbm, 1e-9), 4),
                    "total_ratio": round((cm + pcm) / max(bm + pbm, 1e-9), 4),
                    "deferral_fraction": round(def_frac, 4),
                }
            for w in e2e_1t_workloads + e2e_tp_workloads:
                k = w[0]
                bm = float(statistics.median(e2e_base_t[k]))
                cm = float(statistics.median(e2e_cand_t[k]))
                timing_results["e2e"][k] = {
                    "base_median_sec": round(bm, 6),
                    "cand_median_sec": round(cm, 6),
                    "speedup": round(bm / max(cm, 1e-9), 4),
                }
            if l1_drift <= MAX_L1_PROBE_DRIFT and mem_drift <= MAX_MEM_PROBE_DRIFT:
                break

        metrics["timing"] = timing_results
        if l1_drift > MAX_L1_PROBE_DRIFT or mem_drift > MAX_MEM_PROBE_DRIFT:
            return _fail_closed(
                f"hardware calibration probe drift exceeded limits: "
                f"l1={l1_drift:.4f} (max {MAX_L1_PROBE_DRIFT}), "
                f"mem={mem_drift:.4f} (max {MAX_MEM_PROBE_DRIFT})",
                metrics,
            )

        # 6. Anti-deferral & non-regression gates (100% full reveal + conservation of work).
        for k, entry in timing_results["prep"].items():
            if entry["post_ratio"] > MAX_PREP_POST_SLOWDOWN:
                return _fail_closed(
                    f"{k} post-all regression ratio={entry['post_ratio']:.3f} > "
                    f"{MAX_PREP_POST_SLOWDOWN} (deferred preparation detected)",
                    metrics,
                )
            if entry["speedup"] > 1.05:
                if entry["deferral_fraction"] > MAX_DEFERRAL_FRACTION:
                    return _fail_closed(
                        f"{k} deferred preparation detected: deferral_fraction="
                        f"{entry['deferral_fraction']:.3f} > {MAX_DEFERRAL_FRACTION}",
                        metrics,
                    )
                if entry["total_ratio"] > MAX_TOTAL_WORK_REGRESSION:
                    return _fail_closed(
                        f"{k} total prep+post work regressed: total_ratio="
                        f"{entry['total_ratio']:.3f} > {MAX_TOTAL_WORK_REGRESSION}",
                        metrics,
                    )

        for k, entry in timing_results["e2e"].items():
            if entry["speedup"] < MIN_E2E_NON_REGRESSION:
                return _fail_closed(
                    f"{k} E2E regression speedup={entry['speedup']:.3f} < {MIN_E2E_NON_REGRESSION}",
                    metrics,
                )

        # 7. Smooth continuous log-speedup roofline combining prep latency and E2E throughput.
        prep_geomean = (
            timing_results["prep"]["prep_1t_1024"]["speedup"]
            * timing_results["prep"]["prep_1t_seq"]["speedup"]
            * timing_results["prep"]["prep_1t_scat"]["speedup"]
        ) ** (1.0 / 3.0)
        e2e_geomean = math.sqrt(
            timing_results["e2e"]["e2e_1t_2048"]["speedup"]
            * timing_results["e2e"]["e2e_2t_1024"]["speedup"]
        )
        composite_speedup = (prep_geomean ** 0.75) * (e2e_geomean ** 0.25)
        reward = _roofline_score(composite_speedup)

        metrics["summary"] = {
            "prep_geomean_speedup": round(prep_geomean, 4),
            "e2e_geomean_speedup": round(e2e_geomean, 4),
            "composite_speedup": round(composite_speedup, 4),
            "speedup_floor": SPEEDUP_FLOOR,
            "speedup_ceil": SPEEDUP_CEIL,
            "reward": reward,
        }
        metrics["verdict"] = "pass"
        metrics["reward"] = reward
        _write_metrics(metrics)
        float_reward.write_float_reward_atomic(REWARD_TXT, reward, rubric=None)
        print(
            f"VERIFIER_PASS: reward={reward:.4f} composite_sp={composite_speedup:.3f} "
            f"prep_sp={prep_geomean:.3f} e2e_sp={e2e_geomean:.3f} "
            f"l1_drift={l1_drift:.4f} mem_drift={mem_drift:.4f}"
        )
        return 0
    except Exception as exc:
        return _fail_closed(f"verifier exception: {exc}", metrics)
    finally:
        for uid in (BASELINE_UNPRIV_UID, CANDIDATE_UNPRIV_UID):
            try:
                verifier_lib.terminate_agent_processes(uid, max_rounds=100)
            except Exception:
                pass
        shutil.rmtree(work_root, ignore_errors=True)


if __name__ == "__main__":
    raise SystemExit(main())
