#!/usr/bin/env python3
"""Trusted root verifier for llama-cpp-avx2-iq-gemm-moe."""

from __future__ import annotations

import json
import math
import os
from pathlib import Path
import pwd
import re
import secrets
import shutil
import stat
import statistics
import subprocess
import sys
import tempfile
import time
from typing import Any

sys.path.insert(0, "/tests")
import verifier_lib  # noqa: E402

WORKSPACE = Path("/workspace/llama.cpp")
BASE_DIR = Path("/opt/verifier-base")
LOG_DIR = Path("/logs/verifier")
REWARD_TXT = LOG_DIR / "reward.txt"
REPORT_JSON = LOG_DIR / "report.json"

UNPRIV_UID = 65534
UNPRIV_GID = 65534

IQ_TYPES = (
    "iq1_s",
    "iq1_m",
    "iq2_xxs",
    "iq2_xs",
    "iq2_s",
    "iq3_xxs",
    "iq3_s",
    "iq4_xs",
)
NON_IQ_TYPES = ("q4_0", "q8_0")
ALL_CHECKED_TYPES = IQ_TYPES + NON_IQ_TYPES

DENSE_THRESHOLDS = {
    "iq1_s": 3.00,
    "iq1_m": 3.00,
    "iq2_xxs": 3.10,
    "iq2_xs": 3.10,
    "iq2_s": 3.00,
    "iq3_xxs": 4.00,
    "iq3_s": 4.80,
    "iq4_xs": 1.95,
}
DENSE_GEOMEAN_THRESHOLD = 3.25

MOE_THRESHOLDS = {
    "iq1_s": 2.90,
    "iq1_m": 2.90,
    "iq2_xxs": 3.00,
    "iq2_xs": 3.00,
    "iq2_s": 2.90,
    "iq3_xxs": 3.90,
    "iq3_s": 4.60,
    "iq4_xs": 1.90,
}
MOE_GEOMEAN_THRESHOLD = 3.15

DECODE_MIN_RATIO = 0.85
CPU_SPEEDUP_SLACK = 0.85


def detect_effective_cpus() -> int:
    """Return effective integer CPU capacity respecting affinity and cgroup CPU quotas."""
    eff = float(max(1, os.cpu_count() or 1))
    if hasattr(os, "sched_getaffinity"):
        try:
            aff = len(os.sched_getaffinity(0))
            if aff > 0:
                eff = min(eff, float(aff))
        except OSError:
            pass

    def _apply_quota(quota_val: int, period_val: int) -> None:
        nonlocal eff
        if quota_val > 0 and period_val > 0:
            eff = min(eff, max(1.0, math.floor(quota_val / float(period_val))))

    cgroup_root = Path("/sys/fs/cgroup")
    v2_rel: Path | None = None
    v1_cpu_rel: Path | None = None
    try:
        for line in Path("/proc/self/cgroup").read_text(encoding="utf-8", errors="ignore").splitlines():
            parts = line.split(":", 2)
            if len(parts) != 3:
                continue
            _, controllers, raw_path = parts
            rel = Path(raw_path.lstrip("/")) if raw_path.startswith("/") else Path(".")
            if controllers == "":
                v2_rel = rel
            elif "cpu" in controllers.split(","):
                v1_cpu_rel = rel
    except OSError:
        pass

    # cgroup v2: walk ancestors checking cpu.max
    v2_dirs: list[Path] = []
    if v2_rel is not None:
        cur = cgroup_root / v2_rel
        while True:
            v2_dirs.append(cur)
            if cur == cgroup_root or cur == cur.parent:
                break
            cur = cur.parent
    else:
        v2_dirs.append(cgroup_root)
    for d in v2_dirs:
        cpu_max = d / "cpu.max"
        try:
            tokens = cpu_max.read_text(encoding="utf-8", errors="ignore").strip().split()
            if len(tokens) == 2 and tokens[0] != "max":
                _apply_quota(int(tokens[0]), int(tokens[1]))
        except (OSError, ValueError):
            continue

    # cgroup v1 fallback: walk ancestors checking cpu.cfs_quota_us / cpu.cfs_period_us
    v1_base = cgroup_root / "cpu"
    v1_dirs: list[Path] = []
    if v1_cpu_rel is not None:
        cur = v1_base / v1_cpu_rel
        while True:
            v1_dirs.append(cur)
            if cur == v1_base or cur == cur.parent:
                break
            cur = cur.parent
    else:
        v1_dirs.append(v1_base)
    for d in v1_dirs:
        qf = d / "cpu.cfs_quota_us"
        pf = d / "cpu.cfs_period_us"
        try:
            quota = int(qf.read_text(encoding="utf-8", errors="ignore").strip())
            period = int(pf.read_text(encoding="utf-8", errors="ignore").strip())
            _apply_quota(quota, period)
        except (OSError, ValueError):
            continue

    return max(1, int(eff))


MAX_BENCH_THREADS = 4
EFFECTIVE_CPUS = detect_effective_cpus()
BENCH_THREADS = max(1, min(MAX_BENCH_THREADS, EFFECTIVE_CPUS))
MAX_THREAD_UTILIZATION = BENCH_THREADS + 0.75
BENCH_ROUNDS = 7
TARGET_CAND_WINDOW_SEC = 0.30
MAX_ROUND_RETRIES = 2
PREEMPTION_UTIL_FRAC = 0.65
BENCH_OUTPUT_MAX_NMSE = 1e-3

# (M, N, K, n_experts, k_active, warmup_iters, min_iters, max_iters)
DENSE_SHAPE = (2048, 512, 1024, 1, 1, 2, 8, 64)
MOE_SHAPE = (1024, 512, 1024, 16, 8, 1, 3, 24)
DECODE_SHAPE = (2048, 1, 1024, 1, 1, 200, 400, 6000)

CLK_TCK = os.sysconf("SC_CLK_TCK")

FORBIDDEN_FLAGS_RE = re.compile(
    r"(?:^|\s)(-ffast-math|-Ofast|-funsafe-math-optimizations|-ffinite-math-only|-fno-signed-zeros|-freciprocal-math)(?:\s|$)"
)


def read_regular_nofollow(path: Path) -> bytes:
    fd = os.open(str(path), os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode):
            raise RuntimeError(f"expected regular file: {path}")
        chunks: list[bytes] = []
        while True:
            buf = os.read(fd, 1024 * 1024)
            if not buf:
                break
            chunks.append(buf)
        return b"".join(chunks)
    finally:
        os.close(fd)


def copy_regular_nofollow(src: Path, dst: Path, mode: int) -> None:
    data = read_regular_nofollow(src)
    dst.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(str(dst), os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, mode)
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(data)
            handle.flush()
    except BaseException:
        try:
            dst.unlink()
        except OSError:
            pass
        raise
    os.chmod(dst, mode)


def run_as_nobody(
    argv: list[str],
    *,
    cwd: Path,
    home_dir: Path,
    timeout_sec: int = 300,
    omp_threads: int = BENCH_THREADS,
) -> dict[str, Any]:
    """Run command under setpriv nobody with clean env; measure outer wall + kernel CPU time."""
    cmd = [
        "setpriv",
        f"--reuid={UNPRIV_UID}",
        f"--regid={UNPRIV_GID}",
        "--clear-groups",
        "--no-new-privs",
        "env",
        "-i",
        "PATH=/usr/local/bin:/usr/bin:/bin",
        f"HOME={home_dir}",
        f"TMPDIR={home_dir}",
        "LC_ALL=C",
        f"OMP_NUM_THREADS={omp_threads}",
        *argv,
    ]
    stdout_file = tempfile.TemporaryFile()
    stderr_file = tempfile.TemporaryFile()
    try:
        t0 = time.monotonic_ns()
        proc = subprocess.Popen(
            cmd,
            cwd=str(cwd),
            stdout=stdout_file,
            stderr=stderr_file,
            close_fds=True,
        )
        deadline = time.monotonic() + timeout_sec
        rusage = None
        status = None
        while True:
            pid, st, ru = os.wait4(proc.pid, os.WNOHANG)
            if pid == proc.pid:
                status = st
                rusage = ru
                break
            if time.monotonic() > deadline:
                try:
                    os.kill(proc.pid, 9)
                except ProcessLookupError:
                    pass
                _, status, rusage = os.wait4(proc.pid, 0)
                raise TimeoutError(f"command timed out after {timeout_sec}s: {argv[:4]}")
            time.sleep(0.005)
        t1 = time.monotonic_ns()

        stdout_file.seek(0)
        stderr_file.seek(0)
        stdout = stdout_file.read().decode("utf-8", errors="replace")
        stderr = stderr_file.read().decode("utf-8", errors="replace")

        if os.WIFEXITED(status):
            rc = os.WEXITSTATUS(status)
        elif os.WIFSIGNALED(status):
            rc = -os.WTERMSIG(status)
        else:
            rc = -1

        wall_sec = (t1 - t0) * 1e-9
        cpu_sec = float(rusage.ru_utime + rusage.ru_stime) if rusage is not None else wall_sec
        return {
            "returncode": rc,
            "wall_sec": wall_sec,
            "cpu_sec": cpu_sec,
            "stdout": stdout,
            "stderr": stderr,
        }
    finally:
        stdout_file.close()
        stderr_file.close()


def make_nobody_dir(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    os.chown(path, UNPRIV_UID, UNPRIV_GID)
    os.chmod(path, 0o700)
    return path


def compile_binary(
    *,
    source_cpp: Path,
    include_dir: Path,
    lib_files: list[Path],
    out_bin: Path,
    scratch_dir: Path,
) -> None:
    link_dir = make_nobody_dir(scratch_dir)
    raw_out = link_dir / out_bin.name
    argv = [
        "g++",
        "-O3",
        "-std=c++17",
        f"-I{include_dir}",
        str(source_cpp),
        "-Wl,--start-group",
        *(str(p) for p in lib_files),
        "-Wl,--end-group",
        "-lpthread",
        "-lm",
        "-ldl",
        "-o",
        str(raw_out),
    ]
    res = run_as_nobody(argv, cwd=link_dir, home_dir=link_dir, timeout_sec=180, omp_threads=1)
    if res["returncode"] != 0:
        raise RuntimeError(
            f"failed to link {out_bin.name} (rc={res['returncode']}):\n"
            f"stdout={res['stdout'][-1000:]}\nstderr={res['stderr'][-2000:]}"
        )
    copy_regular_nofollow(raw_out, out_bin, 0o555)


def read_proc_cpu_sec(pid: int) -> float:
    """Kernel-measured process + waited-children CPU seconds from /proc/<pid>/stat."""
    text = Path(f"/proc/{pid}/stat").read_text(encoding="utf-8", errors="ignore")
    rparen = text.rfind(")")
    if rparen == -1:
        raise RuntimeError(f"malformed /proc/{pid}/stat")
    fields = text[rparen + 2 :].split()
    ticks = int(fields[11]) + int(fields[12]) + int(fields[13]) + int(fields[14])
    return ticks / float(CLK_TCK)


class BenchServer:
    """Persistent unprivileged bench_iq_gemm worker separating I/O from timed compute."""

    def __init__(
        self,
        binary: Path,
        op: str,
        qtype: str,
        shape: tuple[int, int, int, int, int, int, int, int],
        n_threads: int,
        work_dir: Path,
    ) -> None:
        m, n, k, n_experts, k_active, _warm, _min_it, _max_it = shape
        self.work_dir = make_nobody_dir(work_dir)
        cmd = [
            "setpriv",
            f"--reuid={UNPRIV_UID}",
            f"--regid={UNPRIV_GID}",
            "--clear-groups",
            "--no-new-privs",
            "env",
            "-i",
            "PATH=/usr/local/bin:/usr/bin:/bin",
            f"HOME={self.work_dir}",
            f"TMPDIR={self.work_dir}",
            "LC_ALL=C",
            f"OMP_NUM_THREADS={n_threads}",
            str(binary),
            "serve",
            op,
            qtype,
            str(m),
            str(n),
            str(k),
            str(n_experts),
            str(k_active),
            str(n_threads),
        ]
        self.proc = subprocess.Popen(
            cmd,
            cwd=str(self.work_dir),
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            bufsize=1,
            close_fds=True,
        )
        assert self.proc.stdout is not None and self.proc.stdin is not None
        ready = self.proc.stdout.readline().strip()
        if not ready.startswith("READY"):
            stderr = self.proc.stderr.read() if self.proc.stderr else ""
            self.close()
            raise RuntimeError(
                f"bench server failed to start ({binary.name} {op} {qtype}): {ready!r} stderr={stderr[-1000:]}"
            )
        parts = ready.split()
        self.work_size = int(parts[1]) if len(parts) > 1 else 0

    def _send(self, cmd: str) -> str:
        assert self.proc.stdin is not None and self.proc.stdout is not None
        self.proc.stdin.write(cmd + "\n")
        self.proc.stdin.flush()
        return self.proc.stdout.readline().strip()

    def run_round(self, in_path: Path, out_path: Path, iters: int) -> dict[str, Any]:
        line = self._send(f"LOAD {in_path}")
        if line != "LOADED":
            stderr = self.proc.stderr.read() if self.proc.stderr else ""
            raise RuntimeError(f"bench server LOAD failed: {line!r} stderr={stderr[-1000:]}")

        cpu0 = read_proc_cpu_sec(self.proc.pid)
        w0 = time.monotonic_ns()
        exec_line = self._send(f"EXEC {iters}")
        w1 = time.monotonic_ns()
        cpu1 = read_proc_cpu_sec(self.proc.pid)
        if not exec_line.startswith("EXEC_DONE "):
            stderr = self.proc.stderr.read() if self.proc.stderr else ""
            raise RuntimeError(f"bench server EXEC failed: {exec_line!r} stderr={stderr[-1000:]}")
        eparts = exec_line.split()

        save_line = self._send(f"SAVE {out_path}")
        if not save_line.startswith("SAVED "):
            stderr = self.proc.stderr.read() if self.proc.stderr else ""
            raise RuntimeError(f"bench server SAVE failed: {save_line!r} stderr={stderr[-1000:]}")
        sparts = save_line.split()

        return {
            "wall_sec": (w1 - w0) * 1e-9,
            "cpu_sec": max(0.0, cpu1 - cpu0),
            "self_wall_sec": float(eparts[1]),
            "self_cpu_sec": float(eparts[2]),
            "bytes": int(sparts[1]),
        }

    def close(self) -> None:
        try:
            if self.proc.stdin and not self.proc.stdin.closed:
                self.proc.stdin.write("QUIT\n")
                self.proc.stdin.flush()
                self.proc.stdin.close()
        except OSError:
            pass
        try:
            self.proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            self.proc.kill()
            self.proc.wait(timeout=5)
        for stream in (self.proc.stdout, self.proc.stderr):
            try:
                if stream:
                    stream.close()
            except OSError:
                pass


def check_build_ninja_flags(build_ninja: Path) -> None:
    text = read_regular_nofollow(build_ninja).decode("utf-8", errors="replace")
    for line_no, line in enumerate(text.splitlines(), start=1):
        if "FLAGS =" in line or "DEFINES =" in line:
            match = FORBIDDEN_FLAGS_RE.search(line)
            if match:
                raise RuntimeError(
                    f"forbidden unsafe FP flag {match.group(1)!r} found in build.ninja:{line_no}"
                )


def run_interleaved_suite(
    *,
    suite_name: str,
    op: str,
    shape: tuple[int, int, int, int, int, int, int, int],
    thresholds: dict[str, float] | float,
    geomean_threshold: float | None,
    check_cpu_speedup: bool,
    base_bench: Path,
    cand_bench: Path,
    staging: Path,
    n_threads: int = BENCH_THREADS,
) -> tuple[bool, dict[str, Any]]:
    m, n, k, n_experts, k_active, warmup_iters, min_iters, max_iters = shape
    max_util = n_threads + 0.75
    suite_ok = True
    results: dict[str, Any] = {}

    for qtype in IQ_TYPES:
        req = thresholds[qtype] if isinstance(thresholds, dict) else float(thresholds)
        base_walls: list[float] = []
        cand_walls: list[float] = []
        base_cpus: list[float] = []
        cand_cpus: list[float] = []
        outputs_ok = True
        worst_nmse = 0.0
        timed_iters = min_iters
        base_per_iter = 0.0
        preemption_retries = 0

        base_srv = BenchServer(
            base_bench, op, qtype, shape, n_threads, staging / f"srv_base_{suite_name}_{qtype}"
        )
        cand_srv = BenchServer(
            cand_bench, op, qtype, shape, n_threads, staging / f"srv_cand_{suite_name}_{qtype}"
        )
        try:
            # Round 0 is a discarded warmup on a fresh input used to calibrate timed_iters
            # so every timed candidate window runs >= TARGET_CAND_WINDOW_SEC.
            for rd in range(BENCH_ROUNDS + 1):
                is_warmup = (rd == 0)
                round_in_dir = staging / f"in_{suite_name}_{qtype}_r{rd}"
                round_in_dir.mkdir(mode=0o755, parents=True, exist_ok=True)
                gen_dir = make_nobody_dir(staging / f"gen_{suite_name}_{qtype}_r{rd}")
                round_seed = f"{secrets.randbits(64):016x}"
                raw_in = gen_dir / "in.bin"
                res_gen = run_as_nobody(
                    [
                        str(base_bench),
                        "gen-bench",
                        op,
                        qtype,
                        round_seed,
                        str(m),
                        str(n),
                        str(k),
                        str(n_experts),
                        str(k_active),
                        str(raw_in),
                    ],
                    cwd=gen_dir,
                    home_dir=gen_dir,
                    timeout_sec=120,
                    omp_threads=1,
                )
                if res_gen["returncode"] != 0:
                    raise RuntimeError(f"gen-bench failed ({suite_name} {qtype}): {res_gen['stderr']}")
                in_bin = round_in_dir / "in.bin"
                copy_regular_nofollow(raw_in, in_bin, 0o444)
                os.chmod(round_in_dir, 0o555)
                shutil.rmtree(gen_dir, ignore_errors=True)

                order = ("base", "cand") if (rd % 2 == 1) else ("cand", "base")
                round_iters = warmup_iters if is_warmup else timed_iters
                attempts = 1 if is_warmup else (1 + MAX_ROUND_RETRIES)

                round_obs: dict[str, dict[str, Any]] = {}
                for attempt in range(attempts):
                    out_copies: dict[str, Path] = {}
                    cmp_dir = staging / f"cmp_{suite_name}_{qtype}_r{rd}_a{attempt}"
                    cmp_dir.mkdir(mode=0o755, parents=True, exist_ok=True)

                    round_obs = {}
                    for who in order:
                        srv = base_srv if who == "base" else cand_srv
                        raw_out = srv.work_dir / f"out_r{rd}_a{attempt}.bin"
                        raw_out.unlink(missing_ok=True)
                        obs = srv.run_round(in_bin, raw_out, round_iters)
                        round_obs[who] = obs
                        ro_copy = cmp_dir / f"{who}.bin"
                        copy_regular_nofollow(raw_out, ro_copy, 0o444)
                        raw_out.unlink(missing_ok=True)
                        out_copies[who] = ro_copy

                    os.chmod(cmp_dir, 0o555)
                    cmp_work = make_nobody_dir(staging / f"cmpw_{suite_name}_{qtype}_r{rd}_a{attempt}")
                    res_cmp = run_as_nobody(
                        [
                            str(base_bench),
                            "compare",
                            str(out_copies["base"]),
                            str(out_copies["cand"]),
                            str(BENCH_OUTPUT_MAX_NMSE),
                        ],
                        cwd=cmp_work,
                        home_dir=cmp_work,
                        timeout_sec=60,
                        omp_threads=1,
                    )
                    shutil.rmtree(cmp_work, ignore_errors=True)
                    os.chmod(cmp_dir, 0o700)
                    shutil.rmtree(cmp_dir, ignore_errors=True)

                    if res_cmp["returncode"] != 0:
                        outputs_ok = False
                    else:
                        meta = json.loads(res_cmp["stdout"].strip().splitlines()[-1])
                        worst_nmse = max(worst_nmse, float(meta.get("nmse", 0.0)))
                        if not meta.get("ok", False):
                            outputs_ok = False

                    if is_warmup or not outputs_ok:
                        break

                    # Retry only if the trusted baseline itself suffered host CPU preemption.
                    b_wall = round_obs["base"]["wall_sec"]
                    b_cpu = round_obs["base"]["cpu_sec"]
                    if n_threads >= 2:
                        base_util = b_cpu / max(b_wall, 1e-9)
                        base_preempted = base_util < (n_threads * PREEMPTION_UTIL_FRAC)
                    else:
                        expected_base_wall = base_per_iter * round_iters
                        base_preempted = expected_base_wall > 0.0 and b_wall > (1.8 * expected_base_wall)
                    if not base_preempted or attempt + 1 >= attempts:
                        break
                    preemption_retries += 1

                os.chmod(round_in_dir, 0o700)
                shutil.rmtree(round_in_dir, ignore_errors=True)

                if is_warmup:
                    base_per_iter = round_obs["base"]["wall_sec"] / max(warmup_iters, 1)
                    cand_per_iter = round_obs["cand"]["wall_sec"] / max(warmup_iters, 1)
                    # Bound candidate estimate against warmup sleep tampering while still sizing
                    # fast kernels up to >= TARGET_CAND_WINDOW_SEC.
                    est_cand = max(cand_per_iter, base_per_iter / 10.0)
                    est_iter = min(est_cand, base_per_iter)
                    if est_iter > 0.0:
                        timed_iters = max(
                            min_iters,
                            min(max_iters, int(math.ceil(TARGET_CAND_WINDOW_SEC / est_iter))),
                        )
                    else:
                        timed_iters = max_iters
                else:
                    base_walls.append(round_obs["base"]["wall_sec"])
                    cand_walls.append(round_obs["cand"]["wall_sec"])
                    base_cpus.append(round_obs["base"]["cpu_sec"])
                    cand_cpus.append(round_obs["cand"]["cpu_sec"])
        finally:
            base_srv.close()
            cand_srv.close()
            shutil.rmtree(base_srv.work_dir, ignore_errors=True)
            shutil.rmtree(cand_srv.work_dir, ignore_errors=True)

        med_base_wall = statistics.median(base_walls)
        med_cand_wall = statistics.median(cand_walls)
        med_base_cpu = statistics.median(base_cpus)
        med_cand_cpu = statistics.median(cand_cpus)
        wall_speedup = med_base_wall / max(med_cand_wall, 1e-9)
        cpu_speedup = med_base_cpu / max(med_cand_cpu, 1e-9) if med_cand_cpu > 0.0 else 0.0
        cand_util = med_cand_cpu / max(med_cand_wall, 1e-9)

        wall_ok = wall_speedup >= req
        cpu_ok = (not check_cpu_speedup) or (cpu_speedup >= req * CPU_SPEEDUP_SLACK)
        util_ok = cand_util <= max_util
        ok = outputs_ok and wall_ok and cpu_ok and util_ok
        if not ok:
            suite_ok = False

        results[qtype] = {
            "ok": ok,
            "outputs_ok": outputs_ok,
            "worst_nmse": worst_nmse,
            "threshold": req,
            "timed_iters": timed_iters,
            "preemption_retries": preemption_retries,
            "median_base_wall_sec": round(med_base_wall, 4),
            "median_cand_wall_sec": round(med_cand_wall, 4),
            "wall_speedup": round(wall_speedup, 4),
            "median_base_cpu_sec": round(med_base_cpu, 4),
            "median_cand_cpu_sec": round(med_cand_cpu, 4),
            "cpu_speedup": round(cpu_speedup, 4),
            "cand_thread_util": round(cand_util, 3),
            "base_walls": [round(x, 4) for x in base_walls],
            "cand_walls": [round(x, 4) for x in cand_walls],
        }
        print(
            f"[verifier] BENCH {suite_name}/{qtype}: {'PASS' if ok else 'FAIL'} "
            f"iters={timed_iters} retries={preemption_retries} "
            f"wall={med_base_wall:.3f}s -> {med_cand_wall:.3f}s ({wall_speedup:.2f}x, req>={req:.2f}x), "
            f"cpu={med_base_cpu:.3f}s -> {med_cand_cpu:.3f}s ({cpu_speedup:.2f}x), "
            f"util={cand_util:.2f}/{n_threads}, nmse={worst_nmse:.2e}, out_ok={outputs_ok}",
            flush=True,
        )

    geomean_wall = math.exp(
        sum(math.log(max(results[t]["wall_speedup"], 1e-9)) for t in IQ_TYPES) / len(IQ_TYPES)
    )
    geomean_cpu = math.exp(
        sum(math.log(max(results[t]["cpu_speedup"], 1e-9)) for t in IQ_TYPES) / len(IQ_TYPES)
    )
    if geomean_threshold is not None:
        gm_wall_ok = geomean_wall >= geomean_threshold
        gm_cpu_ok = (not check_cpu_speedup) or (geomean_cpu >= geomean_threshold * CPU_SPEEDUP_SLACK)
        gm_ok = gm_wall_ok and gm_cpu_ok
        if not gm_ok:
            suite_ok = False
        print(
            f"[verifier] BENCH {suite_name}/GEOMEAN: {'PASS' if gm_ok else 'FAIL'} "
            f"wall={geomean_wall:.2f}x (req>={geomean_threshold:.2f}x), "
            f"cpu={geomean_cpu:.2f}x (req>={geomean_threshold * CPU_SPEEDUP_SLACK:.2f}x)",
            flush=True,
        )
    else:
        print(
            f"[verifier] BENCH {suite_name}/GEOMEAN: wall={geomean_wall:.2f}x, cpu={geomean_cpu:.2f}x",
            flush=True,
        )

    return suite_ok, results


def main() -> int:
    report: dict[str, Any] = {
        "ok": False,
        "stages": {},
        "correctness": {},
        "benchmarks": {},
        "error": None,
    }
    agent_uid = pwd.getpwnam("agent").pw_uid

    staging = Path(tempfile.mkdtemp(prefix="iq-gemm-grade-"))
    try:
        os.chmod(staging, 0o755)

        # 1. Confirm agent process cleanup converged
        cleanup_info = verifier_lib.terminate_agent_processes(agent_uid, max_rounds=100)
        report["stages"]["initial_cleanup"] = cleanup_info
        report["stages"]["env"] = {
            "effective_cpus": EFFECTIVE_CPUS,
            "bench_threads": BENCH_THREADS,
            "bench_rounds": BENCH_ROUNDS,
            "target_cand_window_sec": TARGET_CAND_WINDOW_SEC,
        }
        print(
            f"[verifier] effective_cpus={EFFECTIVE_CPUS} bench_threads={BENCH_THREADS} "
            f"rounds={BENCH_ROUNDS} target_window={TARGET_CAND_WINDOW_SEC:.2f}s",
            flush=True,
        )

        # 2. Safe read-only snapshot of candidate ggml/ subtree (rejects symlinks/FIFOs)
        cand_wrap = staging / "cand_wrap"
        cand_wrap.mkdir(mode=0o755, parents=True, exist_ok=True)
        cand_ggml_src = WORKSPACE / "ggml"
        cand_ggml_snap = cand_wrap / "ggml"
        snap_info = verifier_lib.copy_tree_nofollow(
            cand_ggml_src,
            cand_ggml_snap,
            ignore_names=(".git", "__pycache__", ".pytest_cache"),
            strict=True,
        )
        wrapper_cmake = cand_wrap / "CMakeLists.txt"
        wrapper_cmake.write_text(
            "cmake_minimum_required(VERSION 3.14)\n"
            "project(ggml_verifier_wrap C CXX)\n"
            "add_subdirectory(ggml)\n",
            encoding="utf-8",
        )
        os.chmod(wrapper_cmake, 0o444)
        os.chmod(cand_wrap, 0o555)
        report["stages"]["snapshot"] = snap_info
        print(
            f"[verifier] snapshotted ggml/: {snap_info['files_copied']} files, {snap_info['dirs_created']} dirs",
            flush=True,
        )

        # 3. Build candidate libggml as nobody with identical Release AVX2+FMA+F16C CMake flags
        cand_build = make_nobody_dir(staging / "cand_build")
        cmake_configure = [
            "cmake",
            "-S", str(cand_wrap),
            "-B", str(cand_build),
            "-G", "Ninja",
            "-DCMAKE_BUILD_TYPE=Release",
            "-DBUILD_SHARED_LIBS=OFF",
            "-DGGML_NATIVE=OFF",
            "-DGGML_SSE42=ON",
            "-DGGML_AVX=ON",
            "-DGGML_AVX2=ON",
            "-DGGML_FMA=ON",
            "-DGGML_F16C=ON",
            "-DGGML_BMI2=ON",
            "-DGGML_OPENMP=OFF",
            "-DGGML_LLAMAFILE=OFF",
            "-DGGML_CCACHE=OFF",
        ]
        res_cfg = run_as_nobody(cmake_configure, cwd=cand_build, home_dir=cand_build, timeout_sec=180, omp_threads=1)
        if res_cfg["returncode"] != 0:
            raise RuntimeError(
                f"candidate cmake configure failed:\n{res_cfg['stderr'][-2000:]}\n{res_cfg['stdout'][-1000:]}"
            )

        check_build_ninja_flags(cand_build / "build.ninja")

        nproc = str(BENCH_THREADS)
        res_bld = run_as_nobody(
            ["cmake", "--build", str(cand_build), "--target", "ggml", "-j", nproc],
            cwd=cand_build,
            home_dir=cand_build,
            timeout_sec=600,
            omp_threads=1,
        )
        if res_bld["returncode"] != 0:
            raise RuntimeError(
                f"candidate cmake build failed:\n{res_bld['stderr'][-2000:]}\n{res_bld['stdout'][-1000:]}"
            )
        report["stages"]["candidate_build"] = {
            "configure_wall_sec": round(res_cfg["wall_sec"], 3),
            "build_wall_sec": round(res_bld["wall_sec"], 3),
        }
        print(f"[verifier] candidate libggml built in {res_bld['wall_sec']:.2f}s", flush=True)

        # 4. Stage trusted libs/headers/harnesses as root-owned read-only
        base_lib_dir = staging / "base_lib"
        cand_lib_dir = staging / "cand_lib"
        base_inc_dir = staging / "base_inc"
        harness_dir = staging / "harness"
        bin_dir = staging / "bin"
        for d in (base_lib_dir, cand_lib_dir, harness_dir, bin_dir):
            d.mkdir(mode=0o755, parents=True, exist_ok=True)

        base_libs: list[Path] = []
        for p in sorted((BASE_DIR / "lib").glob("libggml*.a")):
            dst = base_lib_dir / p.name
            copy_regular_nofollow(p, dst, 0o444)
            base_libs.append(dst)
        if not base_libs:
            raise RuntimeError("missing frozen base libggml*.a in /opt/verifier-base/lib")

        cand_libs: list[Path] = []
        seen_names: set[str] = set()
        for p in sorted(cand_build.rglob("libggml*.a")):
            if p.name in seen_names:
                continue
            seen_names.add(p.name)
            dst = cand_lib_dir / p.name
            copy_regular_nofollow(p, dst, 0o444)
            cand_libs.append(dst)
        if not cand_libs:
            raise RuntimeError("candidate build produced no libggml*.a archives")

        verifier_lib.copy_tree_nofollow(BASE_DIR / "include", base_inc_dir, strict=True)
        harness_cpp = harness_dir / "bench_iq_gemm.cpp"
        test_ops_cpp = harness_dir / "test-backend-ops.cpp"
        copy_regular_nofollow(Path("/tests/bench_iq_gemm.cpp"), harness_cpp, 0o444)
        copy_regular_nofollow(BASE_DIR / "test-backend-ops.cpp", test_ops_cpp, 0o444)

        for d in (base_lib_dir, cand_lib_dir, harness_dir):
            os.chmod(d, 0o555)

        base_bench = bin_dir / "base_bench"
        cand_bench = bin_dir / "cand_bench"
        cand_ops = bin_dir / "cand_test_backend_ops"

        compile_binary(
            source_cpp=harness_cpp,
            include_dir=base_inc_dir,
            lib_files=base_libs,
            out_bin=base_bench,
            scratch_dir=staging / "link_base",
        )
        compile_binary(
            source_cpp=harness_cpp,
            include_dir=base_inc_dir,
            lib_files=cand_libs,
            out_bin=cand_bench,
            scratch_dir=staging / "link_cand",
        )
        compile_binary(
            source_cpp=test_ops_cpp,
            include_dir=base_inc_dir,
            lib_files=cand_libs,
            out_bin=cand_ops,
            scratch_dir=staging / "link_ops",
        )
        os.chmod(bin_dir, 0o555)
        print("[verifier] compiled base_bench, cand_bench, and cand_test_backend_ops", flush=True)

        # 5. Upstream test-backend-ops (MUL_MAT and MUL_MAT_ID filtered to 8 IQ + Q4_0/Q8_0)
        type_filter = "type_a=(iq1_s|iq1_m|iq2_xxs|iq2_xs|iq2_s|iq3_xxs|iq3_s|iq4_xs|q4_0|q8_0),"
        for op_name in ("MUL_MAT", "MUL_MAT_ID"):
            ops_run = make_nobody_dir(staging / f"run_ops_{op_name}")
            res_ops = run_as_nobody(
                [str(cand_ops), "test", "-b", "CPU", "-o", op_name, "-p", type_filter],
                cwd=ops_run,
                home_dir=ops_run,
                timeout_sec=300,
                omp_threads=BENCH_THREADS,
            )
            report["stages"][f"test_backend_ops_{op_name}"] = {
                "returncode": res_ops["returncode"],
                "wall_sec": round(res_ops["wall_sec"], 3),
            }
            m_pass = re.search(r"(\d+)/(\d+) tests passed", res_ops["stdout"])
            passed_ok = (
                res_ops["returncode"] == 0
                and m_pass is not None
                and int(m_pass.group(1)) > 0
                and int(m_pass.group(1)) == int(m_pass.group(2))
            )
            if not passed_ok:
                raise RuntimeError(
                    f"test-backend-ops {op_name} failed (rc={res_ops['returncode']}):\n"
                    f"{res_ops['stdout'][-2000:]}\n{res_ops['stderr'][-1000:]}"
                )
            print(
                f"[verifier] test-backend-ops {op_name} PASSED in {res_ops['wall_sec']:.2f}s",
                flush=True,
            )

        # 6. Randomized unaligned & uneven-MoE F32-reference correctness suite across all 8 IQ + Q4_0/Q8_0
        corr_all_ok = True
        for qtype in ALL_CHECKED_TYPES:
            seed_hex = f"{secrets.randbits(64):016x}"
            corr_dir = make_nobody_dir(staging / f"corr_{qtype}")
            res_c = run_as_nobody(
                [str(cand_bench), "correctness", qtype, seed_hex, str(BENCH_THREADS)],
                cwd=corr_dir,
                home_dir=corr_dir,
                timeout_sec=180,
                omp_threads=BENCH_THREADS,
            )
            shutil.rmtree(corr_dir, ignore_errors=True)
            if res_c["returncode"] != 0:
                corr_all_ok = False
                report["correctness"][qtype] = {
                    "ok": False,
                    "seed": seed_hex,
                    "returncode": res_c["returncode"],
                    "stderr": res_c["stderr"][-1000:],
                }
                print(f"[verifier] CORRECTNESS {qtype}: FAIL rc={res_c['returncode']} {res_c['stderr'][-300:]}", flush=True)
            else:
                meta = json.loads(res_c["stdout"].strip().splitlines()[-1])
                meta["seed"] = seed_hex
                report["correctness"][qtype] = meta
                print(
                    f"[verifier] CORRECTNESS {qtype}: PASS cases={meta['cases']} "
                    f"worst_nmse={meta['worst_nmse']:.2e} worst_max_abs={meta['worst_max_abs']:.2e}",
                    flush=True,
                )

        if not corr_all_ok:
            raise RuntimeError("randomized F32-reference correctness suite failed on one or more types")

        # 7. Same-run interleaved performance suites (cgroup-aware threads, >=300ms denoised windows)
        dense_ok, dense_res = run_interleaved_suite(
            suite_name="mul_mat_n512",
            op="mul_mat",
            shape=DENSE_SHAPE,
            thresholds=DENSE_THRESHOLDS,
            geomean_threshold=DENSE_GEOMEAN_THRESHOLD,
            check_cpu_speedup=True,
            base_bench=base_bench,
            cand_bench=cand_bench,
            staging=staging,
        )
        report["benchmarks"]["mul_mat_n512"] = dense_res

        moe_ok, moe_res = run_interleaved_suite(
            suite_name="mul_mat_id_n512",
            op="mul_mat_id",
            shape=MOE_SHAPE,
            thresholds=MOE_THRESHOLDS,
            geomean_threshold=MOE_GEOMEAN_THRESHOLD,
            check_cpu_speedup=True,
            base_bench=base_bench,
            cand_bench=cand_bench,
            staging=staging,
        )
        report["benchmarks"]["mul_mat_id_n512"] = moe_res

        decode_ok, decode_res = run_interleaved_suite(
            suite_name="mul_mat_n1_decode",
            op="mul_mat",
            shape=DECODE_SHAPE,
            thresholds=DECODE_MIN_RATIO,
            geomean_threshold=None,
            check_cpu_speedup=False,
            base_bench=base_bench,
            cand_bench=cand_bench,
            staging=staging,
            n_threads=1,
        )
        report["benchmarks"]["mul_mat_n1_decode"] = decode_res

        if not (dense_ok and moe_ok and decode_ok):
            failed_suites = [
                name
                for name, ok in (
                    ("mul_mat_n512", dense_ok),
                    ("mul_mat_id_n512", moe_ok),
                    ("mul_mat_n1_decode", decode_ok),
                )
                if not ok
            ]
            raise RuntimeError(f"interleaved benchmark gate failed in: {', '.join(failed_suites)}")

        # 8. Final check that no agent process appeared during grading
        final_cleanup = verifier_lib.terminate_agent_processes(agent_uid, max_rounds=100)
        report["stages"]["final_cleanup"] = final_cleanup
        report["ok"] = True

        verifier_lib.write_reward_atomic(REWARD_TXT, 1, also_write_json=True)
        print("[verifier] ALL CHECKS PASSED -> reward=1", flush=True)
        return 0

    except Exception as exc:
        report["error"] = str(exc)
        print(f"[verifier] FAILED -> reward=0: {exc}", flush=True)
        verifier_lib.write_reward_atomic(REWARD_TXT, 0, also_write_json=True)
        return 1
    finally:
        try:
            REPORT_JSON.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
            os.chmod(REPORT_JSON, 0o644)
        except OSError:
            pass
        for root, dirs, _files in os.walk(staging, topdown=True):
            try:
                os.chmod(root, 0o700)
            except OSError:
                pass
            for d in dirs:
                try:
                    os.chmod(Path(root) / d, 0o700)
                except OSError:
                    pass
        shutil.rmtree(staging, ignore_errors=True)


if __name__ == "__main__":
    raise SystemExit(main())
