#!/usr/bin/env python3
"""Root-side parent verifier for nixl-ucx-zero-copy-raw-desc-sgl (continuous roofline).

Security & anti-gaming architecture:
- Runs strictly as root; NEVER compiles or executes candidate code as root.
- Snapshots /workspace/nixl via copy_tree_nofollow(..., strict=True) into a
  root-owned read-only directory (blocks symlink/FIFO TOCTOU).
- Builds candidate libnixl.so + libplugin_UCX.so under unprivileged uid=65534
  with setpriv --no-new-privs, env -i, --wrap-mode=nodownload, and cgroup-clamped
  parallelism (cap <= 4) into a clean writable /tmp build directory.
- Compiles the trusted C++20 worker harness strictly against the root-owned
  read-only /opt/nixl-base/include headers (blocking public header macro/inline
  tampering) and loads baseline (/opt/nixl-base) vs candidate (<cand_install>)
  shared libraries dynamically in separate persistent unprivileged workers
  (uid=65533 baseline, uid=65534 candidate) connected solely via parent-owned
  O_CLOEXEC pipes.
- Owns 100% of scored timing strictly inside the trusted root parent using
  time.perf_counter() with fresh os.urandom seeds/salts on every warmup and
  timed round, interleaved execution order, same-process salted SHA-256 payload
  verification, live commit-then-reveal verification of prepared request batches,
  non-SGL fallback verification, and pre/post CPU hardware calibration probe.
"""

from __future__ import annotations

import errno
import json
import math
import os
from pathlib import Path
import secrets
import selectors
import shutil
import signal
import statistics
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
MAX_CPU_PROBE_DRIFT = 0.05
MAX_PROBE_ATTEMPTS = 6
MAX_BUILD_JOBS = 4
MAX_LINE_BYTES = 4 * 1024 * 1024

# Smooth continuous roofline parameters (calibrated on baseline/oracle/alt).
SPEEDUP_FLOOR = 1.08
SPEEDUP_CEIL = 2.30
MIN_E2E_NON_REGRESSION = 0.78
MAX_PREP_VERIFY_SLOWDOWN = 1.35

_HW_PROBE_CPP = r"""
#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <vector>

int main() {
    constexpr size_t N = 4096;
    std::vector<uint64_t> a(N), b(N);
    uint64_t s = 0x20261217ULL;
    for (size_t i = 0; i < N; ++i) {
        s = s * 6364136223846793005ULL + 1442695040888963407ULL;
        a[i] = s;
        b[i] = s ^ (i * 0x9e3779b97f4a7c15ULL);
    }
    volatile uint64_t sink = 0;
    auto run_once = [&]() -> double {
        auto t0 = std::chrono::steady_clock::now();
        uint64_t acc = 0;
        for (int rep = 0; rep < 2500; ++rep) {
            for (size_t i = 0; i < N; ++i) {
                acc = (acc ^ (a[i] + b[i])) * 0x100000001b3ULL;
            }
        }
        sink = acc;
        auto t1 = std::chrono::steady_clock::now();
        return std::chrono::duration<double>(t1 - t0).count();
    };
    // Warmup
    (void)run_once();
    (void)run_once();
    std::vector<double> samples;
    samples.reserve(25);
    for (int k = 0; k < 25; ++k) {
        samples.push_back(run_once());
    }
    std::sort(samples.begin(), samples.end());
    if (sink == 0xdeadbeefULL) std::puts("x");
    std::printf("%.9f\n", samples[samples.size() / 2]);
    return 0;
}
"""


def _write_metrics(data: dict[str, Any]) -> None:
    tmp_path = LOGS_DIR / f".metrics.{os.getpid()}.tmp"
    tmp_path.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.chmod(tmp_path, 0o644)
    os.replace(tmp_path, METRICS_JSON)


def _cgroup_build_jobs(cap: int = MAX_BUILD_JOBS) -> int:
    """Return cgroup-quota-aware parallel build job count clamped to [1, cap]."""
    quota_cpus: float | None = None
    # cgroup v2: /sys/fs/cgroup/cpu.max -> "<quota> <period>" or "max <period>"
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
    # cgroup v1 fallback: cpu.cfs_quota_us / cpu.cfs_period_us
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


def _roofline_score(speedup: float) -> float:
    if not math.isfinite(speedup) or speedup <= SPEEDUP_FLOOR:
        return 0.0
    if speedup >= SPEEDUP_CEIL:
        return 1.0
    raw = math.log(speedup / SPEEDUP_FLOOR) / math.log(SPEEDUP_CEIL / SPEEDUP_FLOOR)
    return round(min(1.0, max(0.0, raw)), 4)


def _compile_trusted_binaries(bin_dir: Path) -> tuple[Path, Path]:
    """Compile trusted bench_harness.cpp and CPU probe strictly against read-only /opt/nixl-base."""
    bin_dir.mkdir(parents=True, exist_ok=True)
    os.chmod(bin_dir, 0o755)

    harness_bin = bin_dir / "nixl_bench_worker"
    base_inc = BASE_PREFIX / "include"
    base_lib = _find_nixl_libdir(BASE_PREFIX)
    cmd = [
        "g++",
        "-std=c++20",
        "-O2",
        "-Wall",
        "-Wextra",
        f"-I{base_inc}",
        str(TESTS_DIR / "bench_harness.cpp"),
        f"-L{base_lib}",
        "-lnixl",
        "-lnixl_build",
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
    os.chmod(bin_dir, 0o555)
    return harness_bin, probe_bin


def _find_nixl_libdir(prefix: Path) -> Path:
    for rel in ("lib/x86_64-linux-gnu", "lib64", "lib"):
        cand = prefix / rel
        if (cand / "libnixl.so").is_file():
            return cand
    raise RuntimeError(f"libnixl.so not found under {prefix}")


def _cpu_hardware_probe(probe_bin: Path) -> float:
    """Measure deterministic L1-resident CPU probe median wall-clock seconds (no fork/exec jitter)."""
    proc = subprocess.run(
        [str(probe_bin)],
        check=True,
        capture_output=True,
        text=True,
        timeout=30,
    )
    val = float(proc.stdout.strip().splitlines()[-1])
    if not math.isfinite(val) or val <= 0.0:
        raise RuntimeError(f"invalid CPU hardware probe reading: {proc.stdout!r}")
    return val


def _snapshot_candidate_source(dst_dir: Path) -> dict[str, Any]:
    """Snapshot /workspace/nixl safely with O_NOFOLLOW + strict=True into read-only dst_dir."""
    return verifier_lib.copy_tree_nofollow(
        WORKSPACE_DIR,
        dst_dir,
        strict=True,
        ignore_names=(".git", ".claude", ".agents", "__pycache__", ".pytest_cache"),
    )


def _build_candidate_unprivileged(
    cand_src_dir: Path,
    build_dir: Path,
    install_dir: Path,
    jobs: int,
) -> dict[str, Any]:
    """Configure, compile, and install candidate NIXL+UCX strictly as uid=65534."""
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

    t0 = time.perf_counter()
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

    # Verify HAVE_UCX_SGL_API is actually enabled in the candidate build graph.
    build_ninja = build_dir / "build.ninja"
    if not build_ninja.is_file() or "HAVE_UCX_SGL_API" not in build_ninja.read_text(
        encoding="utf-8", errors="ignore"
    ):
        raise RuntimeError("candidate build disabled or lost HAVE_UCX_SGL_API")

    # Compile C++ core + UCX plugin + runtime deps (skips slow pybind11 wheel extension).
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

    # Stage compiled shared libraries into a root-owned read-only directory via O_NOFOLLOW.
    stage_lib = install_dir / "lib" / "x86_64-linux-gnu"
    stage_plugins = stage_lib / "plugins"
    stage_plugins.mkdir(parents=True, exist_ok=True)
    for rel in ninja_targets:
        src_so = build_dir / rel
        if not src_so.is_file() or src_so.is_symlink():
            raise RuntimeError(f"candidate build missing regular ELF target {rel}")
        dst_dir = stage_plugins if rel.startswith("src/plugins/") else stage_lib
        dst_so = dst_dir / src_so.name
        fd = os.open(src_so, os.O_RDONLY | os.O_NOFOLLOW)
        try:
            with os.fdopen(fd, "rb") as fin, dst_so.open("wb") as fout:
                shutil.copyfileobj(fin, fout)
        except Exception:
            raise
        os.chmod(dst_so, 0o555)

    build_sec = time.perf_counter() - t0
    ro_install = install_dir.parent / "cand_install_ro"
    verifier_lib.copy_tree_nofollow(install_dir, ro_install, strict=True)
    return {
        "build_sec": round(build_sec, 3),
        "jobs": jobs,
        "ro_install": str(ro_install),
        "ro_libdir": str(_find_nixl_libdir(ro_install)),
    }


class _CppWorkerSession:
    """Parent-side controller for a persistent unprivileged C++ worker over O_CLOEXEC pipes."""

    def __init__(
        self,
        *,
        label: str,
        harness_bin: Path,
        nixl_libdir: Path,
        scratch_dir: Path,
        unpriv_uid: int,
        unpriv_gid: int,
        extra_env: dict[str, str] | None = None,
    ) -> None:
        self.label = label
        self.nonce = secrets.token_hex(16)
        self.cmd_w = -1
        self.obs_r = -1
        self.proc: subprocess.Popen[bytes] | None = None
        self._buf = b""
        self._stderr_tail = b""

        scratch_dir.mkdir(parents=True, exist_ok=True)
        os.chown(scratch_dir, unpriv_uid, unpriv_gid)
        os.chmod(scratch_dir, 0o700)

        cmd_r, cmd_w = verifier_pipe.create_cloexec_pipe()
        obs_r, obs_w = verifier_pipe.create_cloexec_pipe()
        try:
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
            cmd = [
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
                "--nonce",
                self.nonce,
            ]
            self.proc = subprocess.Popen(
                cmd,
                cwd=str(scratch_dir),
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.PIPE,
                close_fds=True,
                pass_fds=(cmd_r, obs_w),
                start_new_session=True,
            )
            os.close(cmd_r)
            os.close(obs_w)
            cmd_r = -1
            obs_w = -1
            self.cmd_w = cmd_w
            self.obs_r = obs_r
            os.set_blocking(self.obs_r, False)
            assert self.proc.stderr is not None
            os.set_blocking(self.proc.stderr.fileno(), False)
        except Exception:
            for fd in (cmd_r, cmd_w, obs_r, obs_w):
                if fd >= 0:
                    try:
                        os.close(fd)
                    except OSError:
                        pass
            self.close()
            raise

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

    def _read_json_line(self, timeout_sec: float) -> dict[str, Any]:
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
                    if not isinstance(payload, dict) or payload.get("nonce") != self.nonce:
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

    def call(self, cmd_line: str, *, timeout_sec: float = 120.0) -> tuple[dict[str, Any], float]:
        """Send one RPC command and return (response_dict, parent_wall_sec)."""
        data = (cmd_line.strip() + "\n").encode("utf-8")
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
        resp = self._read_json_line(timeout_sec)
        t1 = time.perf_counter()
        return resp, (t1 - t0)

    def close(self) -> None:
        if self.cmd_w >= 0:
            try:
                if self.proc is not None and self.proc.poll() is None:
                    try:
                        os.write(self.cmd_w, b"SHUTDOWN\n")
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


def _fail_closed(reason: str, metrics: dict[str, Any]) -> int:
    metrics["verdict"] = "fail"
    metrics["failure_reason"] = reason
    metrics["reward"] = 0.0
    _write_metrics(metrics)
    float_reward.write_float_reward_atomic(REWARD_TXT, 0.0, rubric=None)
    print(f"VERIFIER_FAIL: {reason}", file=sys.stderr)
    return 0


def main() -> int:
    metrics: dict[str, Any] = {
        "schema_version": "nixl_ucx_sgl_verifier.v1",
        "reward_type": "float",
        "verdict": "running",
        "reward": 0.0,
    }
    work_root = Path(tempfile.mkdtemp(prefix="nixl-verify-", dir="/tmp"))
    os.chmod(work_root, 0o755)

    base_worker: _CppWorkerSession | None = None
    cand_worker: _CppWorkerSession | None = None
    fallback_worker: _CppWorkerSession | None = None

    try:
        # 1. Compile trusted verifier binaries against read-only /opt/nixl-base.
        harness_bin, probe_bin = _compile_trusted_binaries(work_root / "trusted_bin")
        base_libdir = _find_nixl_libdir(BASE_PREFIX)

        # 2. Snapshot candidate source safely with O_NOFOLLOW + strict=True.
        cand_src_dir = work_root / "cand_src"
        snap_info = _snapshot_candidate_source(cand_src_dir)
        metrics["snapshot"] = snap_info

        # 3. Build candidate unprivileged with cgroup-clamped parallelism (<= 4).
        jobs = _cgroup_build_jobs(MAX_BUILD_JOBS)
        build_info = _build_candidate_unprivileged(
            cand_src_dir,
            work_root / "cand_build",
            work_root / "cand_install",
            jobs,
        )
        metrics["candidate_build"] = build_info
        cand_libdir = Path(build_info["ro_libdir"])

        # 4. Launch persistent unprivileged baseline (uid=65533) and candidate (uid=65534) workers.
        base_worker = _CppWorkerSession(
            label="baseline",
            harness_bin=harness_bin,
            nixl_libdir=base_libdir,
            scratch_dir=work_root / "base_scratch",
            unpriv_uid=BASELINE_UNPRIV_UID,
            unpriv_gid=BASELINE_UNPRIV_GID,
        )
        cand_worker = _CppWorkerSession(
            label="candidate",
            harness_bin=harness_bin,
            nixl_libdir=cand_libdir,
            scratch_dir=work_root / "cand_scratch",
            unpriv_uid=CANDIDATE_UNPRIV_UID,
            unpriv_gid=CANDIDATE_UNPRIV_GID,
        )
        for w in (base_worker, cand_worker):
            pong, _ = w.call("PING", timeout_sec=15.0)
            if not pong.get("ok"):
                return _fail_closed(f"{w.label} worker PING failed: {pong}", metrics)

        # 5. Correctness & edge-case suite (SGL enabled), fresh os.urandom seeds & salt.
        s1 = secrets.token_hex(8)
        s2 = secrets.token_hex(8)
        salt = secrets.token_hex(8)
        base_corr, _ = base_worker.call(f"CORRECTNESS {s1} {s2} {salt}", timeout_sec=120.0)
        cand_corr, _ = cand_worker.call(f"CORRECTNESS {s1} {s2} {salt}", timeout_sec=120.0)
        if not base_corr.get("ok"):
            raise RuntimeError(f"baseline correctness harness failed: {base_corr}")
        if not cand_corr.get("ok"):
            return _fail_closed(
                f"candidate correctness failed: {cand_corr.get('fail_msg') or cand_corr}", metrics
            )
        if cand_corr.get("digests") != base_corr.get("digests"):
            mismatches = [
                k for k in base_corr.get("digests", {})
                if base_corr["digests"].get(k) != cand_corr.get("digests", {}).get(k)
            ]
            return _fail_closed(
                f"candidate correctness payload digest mismatch on subcases: {mismatches}", metrics
            )

        # 6. Non-SGL fallback verification (NIXL_PLUGIN_UCX_SGL_ENABLE=0 -> PREP_RAW_DESCS off).
        fallback_worker = _CppWorkerSession(
            label="candidate_nosgl",
            harness_bin=harness_bin,
            nixl_libdir=cand_libdir,
            scratch_dir=work_root / "cand_nosgl_scratch",
            unpriv_uid=CANDIDATE_UNPRIV_UID,
            unpriv_gid=CANDIDATE_UNPRIV_GID,
            extra_env={"NIXL_PLUGIN_UCX_SGL_ENABLE": "0"},
        )
        fb_corr, _ = fallback_worker.call(f"CORRECTNESS {s1} {s2} {salt}", timeout_sec=120.0)
        fallback_worker.close()
        fallback_worker = None
        if not fb_corr.get("ok") or fb_corr.get("digests") != base_corr.get("digests"):
            return _fail_closed(
                f"candidate non-SGL fallback path failed or mismatched: {fb_corr.get('fail_msg')}",
                metrics,
            )
        metrics["correctness"] = {
            "sgl_subcases_passed": len(base_corr.get("digests", {})),
            "nosgl_fallback_passed": True,
        }

        # 7. Timed benchmark workloads with pre/post CPU hardware calibration probe.
        # Close idle agents between phases so zero background UCX threads contend with the probe
        # or with single-threaded / 2-threadpool timing inside the 4-CPU cgroup.
        probe_drift = 1.0
        timing_results: dict[str, Any] = {}
        prep_workloads = [
            ("prep_1t_1024", "1t", 1024, 160, 1, "seq_runs"),
            ("prep_1t_seq", "1t", 4096, 128, 1, "seq_runs"),
            ("prep_1t_scat", "1t", 4096, 128, 1, "scattered"),
        ]
        e2e_1t_workloads = [
            ("e2e_1t_512", "1t", 512, 96, 1, "seq_runs"),
        ]
        e2e_tp_workloads = [
            ("e2e_2t_512", "2t", 512, 96, 1, "seq_runs"),
        ]

        for attempt in range(1, MAX_PROBE_ATTEMPTS + 1):
            pre_probe = _cpu_hardware_probe(probe_bin)

            # Initialize 1T agents: 8 slabs x 16 runs/slab x 32 blocks/run = 4096 blocks (128 runs).
            for w in (base_worker, cand_worker):
                r1, _ = w.call("INIT_BENCH 1t 8 16 32 256 128 0", timeout_sec=60.0)
                if not r1.get("ok"):
                    return _fail_closed(f"INIT_BENCH 1t failed on {w.label}: {r1}", metrics)

            prep_base_t: dict[str, list[float]] = {w[0]: [] for w in prep_workloads}
            prep_cand_t: dict[str, list[float]] = {w[0]: [] for w in prep_workloads}
            verify_base_t: dict[str, list[float]] = {w[0]: [] for w in prep_workloads}
            verify_cand_t: dict[str, list[float]] = {w[0]: [] for w in prep_workloads}
            e2e_base_t: dict[str, list[float]] = {
                w[0]: [] for w in (e2e_1t_workloads + e2e_tp_workloads)
            }
            e2e_cand_t: dict[str, list[float]] = {
                w[0]: [] for w in (e2e_1t_workloads + e2e_tp_workloads)
            }

            total_rounds = WARMUP_ROUNDS + TIMED_ROUNDS
            for r_idx in range(total_rounds):
                is_timed = r_idx >= WARMUP_ROUNDS
                order = (
                    [("base", base_worker), ("cand", cand_worker)]
                    if (r_idx % 2 == 0)
                    else [("cand", cand_worker), ("base", base_worker)]
                )

                # Phase A: Commit-then-reveal 1T prep batches (seq_runs & scattered).
                for name, mode, nblk, batch_sz, skip_m, pat in prep_workloads:
                    seed_hex = secrets.token_hex(8)
                    salt_hex = secrets.token_hex(8)
                    picks = sorted({secrets.randbelow(batch_sz) for _ in range(8)})[:4]
                    while len(picks) < 4:
                        cand_pick = secrets.randbelow(batch_sz)
                        if cand_pick not in picks:
                            picks.append(cand_pick)
                    picks_csv = ",".join(str(x) for x in picks)

                    round_out: dict[str, dict[str, Any]] = {}
                    for tag, worker in order:
                        resp_p, dt_p = worker.call(
                            f"BENCH_PREP_BEGIN {mode} {nblk} {batch_sz} {skip_m} {pat} {seed_hex}",
                            timeout_sec=120.0,
                        )
                        if not resp_p.get("ok"):
                            return _fail_closed(
                                f"{name} BENCH_PREP_BEGIN failed on {tag}: {resp_p}", metrics
                            )
                        resp_v, dt_v = worker.call(
                            f"BENCH_PREP_VERIFY {mode} {picks_csv} {salt_hex}",
                            timeout_sec=120.0,
                        )
                        if not resp_v.get("ok"):
                            return _fail_closed(
                                f"{name} BENCH_PREP_VERIFY failed on {tag}: {resp_v}", metrics
                            )
                        round_out[tag] = {
                            "prep": resp_p,
                            "verify": resp_v,
                            "dt_p": dt_p,
                            "dt_v": dt_v,
                        }

                    if (
                        round_out["cand"]["prep"]["prepared"]
                        != round_out["base"]["prep"]["prepared"]
                        or round_out["cand"]["verify"]["total_bytes"]
                        != round_out["base"]["verify"]["total_bytes"]
                        or round_out["cand"]["verify"]["total_descs"]
                        != round_out["base"]["verify"]["total_descs"]
                        or round_out["cand"]["verify"]["digest"]
                        != round_out["base"]["verify"]["digest"]
                    ):
                        return _fail_closed(
                            f"{name} round {r_idx} digest/telemetry mismatch against baseline",
                            metrics,
                        )
                    if is_timed:
                        prep_base_t[name].append(round_out["base"]["dt_p"])
                        prep_cand_t[name].append(round_out["cand"]["dt_p"])
                        verify_base_t[name].append(round_out["base"]["dt_v"])
                        verify_cand_t[name].append(round_out["cand"]["dt_v"])

                # Phase B1: Full E2E 1T loopback transfers.
                for name, mode, nblk, iters, skip_m, pat in e2e_1t_workloads:
                    seed_hex = secrets.token_hex(8)
                    salt_hex = secrets.token_hex(8)
                    round_out = {}
                    for tag, worker in order:
                        resp_e, dt_e = worker.call(
                            f"BENCH_E2E {mode} {nblk} {iters} {skip_m} {pat} {seed_hex} {salt_hex}",
                            timeout_sec=120.0,
                        )
                        if not resp_e.get("ok"):
                            return _fail_closed(
                                f"{name} BENCH_E2E failed on {tag}: {resp_e}", metrics
                            )
                        round_out[tag] = {"resp": resp_e, "dt": dt_e}

                    if (
                        round_out["cand"]["resp"]["digest"] != round_out["base"]["resp"]["digest"]
                        or round_out["cand"]["resp"]["total_bytes"]
                        != round_out["base"]["resp"]["total_bytes"]
                        or round_out["cand"]["resp"]["total_descs"]
                        != round_out["base"]["resp"]["total_descs"]
                    ):
                        return _fail_closed(
                            f"{name} round {r_idx} E2E payload digest mismatch against baseline",
                            metrics,
                        )
                    if is_timed:
                        e2e_base_t[name].append(round_out["base"]["dt"])
                        e2e_cand_t[name].append(round_out["cand"]["dt"])

            # Close 1T agents before initializing 2T threadpool agents (split_batch_size=128 < 512 non-merged blocks).
            for w in (base_worker, cand_worker):
                w.call("CLOSE_BENCH 1t", timeout_sec=30.0)
                r2, _ = w.call("INIT_BENCH 2t 8 8 16 64 128 2", timeout_sec=60.0)
                if not r2.get("ok"):
                    return _fail_closed(f"INIT_BENCH 2t failed on {w.label}: {r2}", metrics)

            for r_idx in range(total_rounds):
                is_timed = r_idx >= WARMUP_ROUNDS
                order = (
                    [("base", base_worker), ("cand", cand_worker)]
                    if (r_idx % 2 == 0)
                    else [("cand", cand_worker), ("base", base_worker)]
                )
                for name, mode, nblk, iters, skip_m, pat in e2e_tp_workloads:
                    seed_hex = secrets.token_hex(8)
                    salt_hex = secrets.token_hex(8)
                    round_out = {}
                    for tag, worker in order:
                        resp_e, dt_e = worker.call(
                            f"BENCH_E2E {mode} {nblk} {iters} {skip_m} {pat} {seed_hex} {salt_hex}",
                            timeout_sec=120.0,
                        )
                        if not resp_e.get("ok"):
                            return _fail_closed(
                                f"{name} BENCH_E2E failed on {tag}: {resp_e}", metrics
                            )
                        round_out[tag] = {"resp": resp_e, "dt": dt_e}

                    if (
                        round_out["cand"]["resp"]["digest"] != round_out["base"]["resp"]["digest"]
                        or round_out["cand"]["resp"]["total_bytes"]
                        != round_out["base"]["resp"]["total_bytes"]
                        or round_out["cand"]["resp"]["total_descs"]
                        != round_out["base"]["resp"]["total_descs"]
                    ):
                        return _fail_closed(
                            f"{name} round {r_idx} E2E payload digest mismatch against baseline",
                            metrics,
                        )
                    if is_timed:
                        e2e_base_t[name].append(round_out["base"]["dt"])
                        e2e_cand_t[name].append(round_out["cand"]["dt"])

            for w in (base_worker, cand_worker):
                w.call("CLOSE_BENCH 2t", timeout_sec=30.0)

            post_probe = _cpu_hardware_probe(probe_bin)
            probe_drift = abs(post_probe - pre_probe) / max(pre_probe, 1e-9)
            timing_results = {
                "attempt": attempt,
                "pre_probe_sec": round(pre_probe, 6),
                "post_probe_sec": round(post_probe, 6),
                "probe_drift": round(probe_drift, 5),
                "prep": {},
                "e2e": {},
            }
            for w in prep_workloads:
                k = w[0]
                bm = float(statistics.median(prep_base_t[k]))
                cm = float(statistics.median(prep_cand_t[k]))
                vbm = float(statistics.median(verify_base_t[k]))
                vcm = float(statistics.median(verify_cand_t[k]))
                timing_results["prep"][k] = {
                    "base_median_sec": round(bm, 6),
                    "cand_median_sec": round(cm, 6),
                    "speedup": round(bm / max(cm, 1e-9), 4),
                    "verify_base_median_sec": round(vbm, 6),
                    "verify_cand_median_sec": round(vcm, 6),
                    "verify_ratio": round(vcm / max(vbm, 1e-9), 4),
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
            if probe_drift <= MAX_CPU_PROBE_DRIFT:
                break

        metrics["timing"] = timing_results
        if probe_drift > MAX_CPU_PROBE_DRIFT:
            return _fail_closed(
                f"CPU hardware calibration probe drift {probe_drift:.4f} > {MAX_CPU_PROBE_DRIFT}",
                metrics,
            )

        # Anti-deferral & non-regression gates:
        for k, entry in timing_results["prep"].items():
            if entry["verify_ratio"] > MAX_PREP_VERIFY_SLOWDOWN:
                return _fail_closed(
                    f"{k} post-verify regression {entry['verify_ratio']:.3f} > {MAX_PREP_VERIFY_SLOWDOWN} "
                    "(possible deferred prep work)",
                    metrics,
                )
        for k, entry in timing_results["e2e"].items():
            if entry["speedup"] < MIN_E2E_NON_REGRESSION:
                return _fail_closed(
                    f"{k} E2E regression speedup={entry['speedup']:.3f} < {MIN_E2E_NON_REGRESSION}",
                    metrics,
                )

        # Geometric mean speedup combining 1T prep latency (1024 + 4096 seq + 4096 scattered)
        # and non-merged E2E loopback (1T + 2T threadpool).
        prep_geomean = (
            timing_results["prep"]["prep_1t_1024"]["speedup"]
            * timing_results["prep"]["prep_1t_seq"]["speedup"]
            * timing_results["prep"]["prep_1t_scat"]["speedup"]
        ) ** (1.0 / 3.0)
        e2e_geomean = math.sqrt(
            timing_results["e2e"]["e2e_1t_512"]["speedup"]
            * timing_results["e2e"]["e2e_2t_512"]["speedup"]
        )
        composite_speedup = (prep_geomean ** 0.85) * (e2e_geomean ** 0.15)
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
            f"prep_sp={prep_geomean:.3f} e2e_sp={e2e_geomean:.3f} drift={probe_drift:.4f}"
        )
        return 0
    except Exception as exc:
        return _fail_closed(f"verifier exception: {exc}", metrics)
    finally:
        for w in (fallback_worker, cand_worker, base_worker):
            if w is not None:
                try:
                    w.close()
                except Exception:
                    pass
        shutil.rmtree(work_root, ignore_errors=True)


if __name__ == "__main__":
    raise SystemExit(main())
