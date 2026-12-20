#!/usr/bin/env python3
"""Trusted root verifier for llama-cpp-iq2-bitexact-quant-speedup."""

from __future__ import annotations

import hashlib
import json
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

VARIANTS = (
    "iq2_xs",
    "iq2_s_imatrix",
    "iq2_s_no_imatrix",
    "iq2_xxs",
)

SPEEDUP_THRESHOLDS = {
    "iq2_xs": 2.2,
    "iq2_s_imatrix": 1.65,
    "iq2_s_no_imatrix": 1.65,
    "iq2_xxs": 1.6,
}

BENCH_NROWS = 2048
BENCH_NCOLS = 4096
BENCH_ROUNDS = 5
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
        "OMP_NUM_THREADS=1",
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


def compile_harness_binary(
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
    res = run_as_nobody(argv, cwd=link_dir, home_dir=link_dir, timeout_sec=120)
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
    # After '(comm) ': utime=fields[11], stime=fields[12], cutime=fields[13], cstime=fields[14]
    ticks = int(fields[11]) + int(fields[12]) + int(fields[13]) + int(fields[14])
    return ticks / float(CLK_TCK)


class BenchServer:
    """Persistent unprivileged bench_harness worker so ggml_quantize_init runs once."""

    def __init__(self, binary: Path, variant: str, work_dir: Path) -> None:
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
            "OMP_NUM_THREADS=1",
            str(binary),
            "serve",
            variant,
            str(BENCH_NROWS),
            str(BENCH_NCOLS),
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
            raise RuntimeError(f"bench server failed to initialize ({binary.name} {variant}): {ready!r} stderr={stderr[-1000:]}")
        parts = ready.split()
        self.init_sec = float(parts[1]) if len(parts) > 1 else 0.0

    def run_round(self, in_path: Path, out_path: Path) -> dict[str, Any]:
        assert self.proc.stdin is not None and self.proc.stdout is not None
        cpu0 = read_proc_cpu_sec(self.proc.pid)
        w0 = time.monotonic_ns()
        self.proc.stdin.write(f"RUN {in_path} {out_path}\n")
        self.proc.stdin.flush()
        line = self.proc.stdout.readline().strip()
        w1 = time.monotonic_ns()
        cpu1 = read_proc_cpu_sec(self.proc.pid)
        if not line.startswith("DONE "):
            stderr = self.proc.stderr.read() if self.proc.stderr else ""
            raise RuntimeError(f"bench server round failed: {line!r} stderr={stderr[-1000:]}")
        parts = line.split()
        return {
            "wall_sec": (w1 - w0) * 1e-9,
            "cpu_sec": max(0.0, cpu1 - cpu0),
            "self_wall_sec": float(parts[1]),
            "self_cpu_sec": float(parts[2]),
            "bytes": int(parts[3]),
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


def main() -> int:
    report: dict[str, Any] = {
        "ok": False,
        "stages": {},
        "exactness": {},
        "benchmarks": {},
        "error": None,
    }
    agent_uid = pwd.getpwnam("agent").pw_uid

    staging = Path(tempfile.mkdtemp(prefix="iq2-grade-"))
    try:
        os.chmod(staging, 0o755)

        # 1. Confirm agent process cleanup converged
        cleanup_info = verifier_lib.terminate_agent_processes(agent_uid, max_rounds=100)
        report["stages"]["initial_cleanup"] = cleanup_info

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
        print(f"[verifier] snapshotted ggml/: {snap_info['files_copied']} files, {snap_info['dirs_created']} dirs", flush=True)

        # 3. Build candidate libggml as nobody with identical Release CMake flags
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
        res_cfg = run_as_nobody(cmake_configure, cwd=cand_build, home_dir=cand_build, timeout_sec=180)
        if res_cfg["returncode"] != 0:
            raise RuntimeError(f"candidate cmake configure failed:\n{res_cfg['stderr'][-2000:]}\n{res_cfg['stdout'][-1000:]}")

        check_build_ninja_flags(cand_build / "build.ninja")

        nproc = str(max(1, min(os.cpu_count() or 2, 4)))
        res_bld = run_as_nobody(
            ["cmake", "--build", str(cand_build), "--target", "ggml", "-j", nproc],
            cwd=cand_build,
            home_dir=cand_build,
            timeout_sec=600,
        )
        if res_bld["returncode"] != 0:
            raise RuntimeError(f"candidate cmake build failed:\n{res_bld['stderr'][-2000:]}\n{res_bld['stdout'][-1000:]}")
        report["stages"]["candidate_build"] = {
            "configure_wall_sec": round(res_cfg["wall_sec"], 3),
            "build_wall_sec": round(res_bld["wall_sec"], 3),
        }
        print(f"[verifier] candidate libggml built in {res_bld['wall_sec']:.2f}s", flush=True)

        # 4. Stage trusted libs/headers/harness as root-owned read-only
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
        harness_cpp = harness_dir / "bench_harness.cpp"
        test_q_cpp = harness_dir / "test-quantize-fns.cpp"
        copy_regular_nofollow(Path("/tests/bench_harness.cpp"), harness_cpp, 0o444)
        copy_regular_nofollow(BASE_DIR / "test-quantize-fns.cpp", test_q_cpp, 0o444)

        for d in (base_lib_dir, cand_lib_dir, harness_dir):
            os.chmod(d, 0o555)

        base_bench = bin_dir / "base_bench"
        cand_bench = bin_dir / "cand_bench"
        cand_qtest = bin_dir / "cand_test_quantize_fns"

        compile_harness_binary(
            source_cpp=harness_cpp,
            include_dir=base_inc_dir,
            lib_files=base_libs,
            out_bin=base_bench,
            scratch_dir=staging / "link_base",
        )
        compile_harness_binary(
            source_cpp=harness_cpp,
            include_dir=base_inc_dir,
            lib_files=cand_libs,
            out_bin=cand_bench,
            scratch_dir=staging / "link_cand",
        )
        compile_harness_binary(
            source_cpp=test_q_cpp,
            include_dir=base_inc_dir,
            lib_files=cand_libs,
            out_bin=cand_qtest,
            scratch_dir=staging / "link_qtest",
        )
        os.chmod(bin_dir, 0o555)
        print("[verifier] compiled base_bench, cand_bench, and cand_test_quantize_fns", flush=True)

        # 5. Regression check: test-quantize-fns on candidate
        qtest_run = make_nobody_dir(staging / "run_qtest")
        res_qt = run_as_nobody([str(cand_qtest)], cwd=qtest_run, home_dir=qtest_run, timeout_sec=300)
        report["stages"]["test_quantize_fns"] = {
            "returncode": res_qt["returncode"],
            "wall_sec": round(res_qt["wall_sec"], 3),
        }
        if res_qt["returncode"] != 0:
            raise RuntimeError(
                f"test-quantize-fns failed (rc={res_qt['returncode']}):\n"
                f"{res_qt['stdout'][-2000:]}\n{res_qt['stderr'][-1000:]}"
            )
        print(f"[verifier] test-quantize-fns PASSED in {res_qt['wall_sec']:.2f}s", flush=True)

        # 6. Bit-exactness suite (memcmp == 0) across all 4 variants with fresh random seeds
        exact_all_ok = True
        for variant in VARIANTS:
            seed_hex = f"{secrets.randbits(64):016x}"
            base_dir_v = make_nobody_dir(staging / f"exact_base_{variant}")
            cand_dir_v = make_nobody_dir(staging / f"exact_cand_{variant}")
            base_out = base_dir_v / "out.bin"
            cand_out = cand_dir_v / "out.bin"

            res_b = run_as_nobody(
                [str(base_bench), "exact", variant, seed_hex, str(base_out)],
                cwd=base_dir_v,
                home_dir=base_dir_v,
                timeout_sec=300,
            )
            if res_b["returncode"] != 0:
                raise RuntimeError(f"base_bench exact {variant} failed: {res_b['stderr']}")
            res_c = run_as_nobody(
                [str(cand_bench), "exact", variant, seed_hex, str(cand_out)],
                cwd=cand_dir_v,
                home_dir=cand_dir_v,
                timeout_sec=300,
            )
            if res_c["returncode"] != 0:
                raise RuntimeError(f"cand_bench exact {variant} failed: {res_c['stderr']}")

            base_bytes = read_regular_nofollow(base_out)
            cand_bytes = read_regular_nofollow(cand_out)
            base_meta = json.loads(res_b["stdout"].strip().splitlines()[-1])

            if len(base_bytes) == 0 or len(base_bytes) != len(cand_bytes):
                exact_all_ok = False
                report["exactness"][variant] = {
                    "ok": False,
                    "seed": seed_hex,
                    "base_bytes": len(base_bytes),
                    "cand_bytes": len(cand_bytes),
                    "reason": "length_mismatch",
                }
                print(f"[verifier] EXACT {variant}: FAIL length mismatch ({len(base_bytes)} vs {len(cand_bytes)})", flush=True)
                continue

            if base_bytes != cand_bytes:
                exact_all_ok = False
                first_diff = next(i for i, (a, b) in enumerate(zip(base_bytes, cand_bytes)) if a != b)
                num_diff = sum(1 for a, b in zip(base_bytes, cand_bytes) if a != b)
                report["exactness"][variant] = {
                    "ok": False,
                    "seed": seed_hex,
                    "bytes": len(base_bytes),
                    "adversarial_blocks": base_meta.get("adversarial_blocks"),
                    "first_diff_byte": first_diff,
                    "differing_bytes": num_diff,
                }
                print(
                    f"[verifier] EXACT {variant}: FAIL {num_diff}/{len(base_bytes)} bytes differ "
                    f"(first diff at byte {first_diff})",
                    flush=True,
                )
            else:
                digest = hashlib.sha256(base_bytes).hexdigest()
                report["exactness"][variant] = {
                    "ok": True,
                    "seed": seed_hex,
                    "bytes": len(base_bytes),
                    "adversarial_blocks": base_meta.get("adversarial_blocks"),
                    "sha256": digest,
                }
                print(
                    f"[verifier] EXACT {variant}: PASS ({len(base_bytes)} bytes bit-identical, "
                    f"adversarial_blocks={base_meta.get('adversarial_blocks')})",
                    flush=True,
                )

        if not exact_all_ok:
            raise RuntimeError("bit-exactness verification failed on one or more IQ2 variants")

        # 7. Interleaved speedup benchmark ([base, cand] x 5 alternating rounds, fresh input per round)
        # Persistent workers call ggml_quantize_init once; root measures outer wall + /proc CPU ticks.
        speedup_all_ok = True
        for variant in VARIANTS:
            base_walls: list[float] = []
            cand_walls: list[float] = []
            base_cpus: list[float] = []
            cand_cpus: list[float] = []
            base_self_walls: list[float] = []
            cand_self_walls: list[float] = []
            bench_exact_ok = True

            base_srv = BenchServer(base_bench, variant, staging / f"srv_base_{variant}")
            cand_srv = BenchServer(cand_bench, variant, staging / f"srv_cand_{variant}")
            try:
                base_init_sec = base_srv.init_sec
                cand_init_sec = cand_srv.init_sec
                for rd in range(BENCH_ROUNDS):
                    # Generate a brand-new unseen 2048x4096 random matrix for every round
                    round_in_dir = staging / f"bench_in_{variant}_r{rd}"
                    round_in_dir.mkdir(mode=0o755, parents=True, exist_ok=True)
                    gen_dir = make_nobody_dir(staging / f"gen_{variant}_r{rd}")
                    round_seed = f"{secrets.randbits(64):016x}"
                    raw_in = gen_dir / "in.bin"
                    res_gen = run_as_nobody(
                        [str(base_bench), "gen-bench", round_seed, str(BENCH_NROWS), str(BENCH_NCOLS), str(raw_in)],
                        cwd=gen_dir,
                        home_dir=gen_dir,
                        timeout_sec=120,
                    )
                    if res_gen["returncode"] != 0:
                        raise RuntimeError(f"gen-bench failed: {res_gen['stderr']}")
                    in_bin = round_in_dir / "in.bin"
                    copy_regular_nofollow(raw_in, in_bin, 0o444)
                    os.chmod(round_in_dir, 0o555)
                    shutil.rmtree(gen_dir, ignore_errors=True)

                    order = ("base", "cand") if (rd % 2 == 0) else ("cand", "base")
                    round_outputs: dict[str, bytes] = {}
                    for who in order:
                        srv = base_srv if who == "base" else cand_srv
                        out_bin = srv.work_dir / f"out_r{rd}.bin"
                        if out_bin.exists():
                            out_bin.unlink()
                        obs = srv.run_round(in_bin, out_bin)
                        raw_out = read_regular_nofollow(out_bin)
                        out_bin.unlink(missing_ok=True)
                        round_outputs[who] = raw_out

                        if who == "base":
                            base_walls.append(obs["wall_sec"])
                            base_cpus.append(obs["cpu_sec"])
                            base_self_walls.append(obs["self_wall_sec"])
                        else:
                            cand_walls.append(obs["wall_sec"])
                            cand_cpus.append(obs["cpu_sec"])
                            cand_self_walls.append(obs["self_wall_sec"])

                    if round_outputs["base"] != round_outputs["cand"] or len(round_outputs["base"]) == 0:
                        bench_exact_ok = False

                    os.chmod(round_in_dir, 0o700)
                    shutil.rmtree(round_in_dir, ignore_errors=True)
            finally:
                base_srv.close()
                cand_srv.close()
                shutil.rmtree(base_srv.work_dir, ignore_errors=True)
                shutil.rmtree(cand_srv.work_dir, ignore_errors=True)

            med_base_wall = statistics.median(base_walls)
            med_cand_wall = statistics.median(cand_walls)
            med_base_cpu = statistics.median(base_cpus)
            med_cand_cpu = statistics.median(cand_cpus)
            wall_speedup = med_base_wall / med_cand_wall
            cpu_speedup = med_base_cpu / med_cand_cpu
            threshold = SPEEDUP_THRESHOLDS[variant]
            variant_ok = bench_exact_ok and (wall_speedup >= threshold) and (cpu_speedup >= threshold)
            if not variant_ok:
                speedup_all_ok = False

            report["benchmarks"][variant] = {
                "ok": variant_ok,
                "bench_exact_ok": bench_exact_ok,
                "threshold": threshold,
                "median_base_wall_sec": round(med_base_wall, 4),
                "median_cand_wall_sec": round(med_cand_wall, 4),
                "wall_speedup": round(wall_speedup, 4),
                "median_base_cpu_sec": round(med_base_cpu, 4),
                "median_cand_cpu_sec": round(med_cand_cpu, 4),
                "cpu_speedup": round(cpu_speedup, 4),
                "base_init_sec": round(base_init_sec, 4),
                "cand_init_sec": round(cand_init_sec, 4),
                "median_base_self_wall_sec": round(statistics.median(base_self_walls), 4),
                "median_cand_self_wall_sec": round(statistics.median(cand_self_walls), 4),
                "base_walls": [round(x, 4) for x in base_walls],
                "cand_walls": [round(x, 4) for x in cand_walls],
                "base_cpus": [round(x, 4) for x in base_cpus],
                "cand_cpus": [round(x, 4) for x in cand_cpus],
            }
            print(
                f"[verifier] BENCH {variant}: {'PASS' if variant_ok else 'FAIL'} "
                f"wall={med_base_wall:.3f}s -> {med_cand_wall:.3f}s ({wall_speedup:.2f}x), "
                f"cpu={med_base_cpu:.3f}s -> {med_cand_cpu:.3f}s ({cpu_speedup:.2f}x), "
                f"req>={threshold:.2f}x, exact={bench_exact_ok}",
                flush=True,
            )

        if not speedup_all_ok:
            raise RuntimeError("speedup or benchmark bit-exactness check failed on one or more IQ2 variants")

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
        # Restore perms on staging dirs before cleanup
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
