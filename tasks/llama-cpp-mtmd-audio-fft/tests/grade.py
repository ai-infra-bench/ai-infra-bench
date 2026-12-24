#!/usr/bin/env python3
"""Root-side hardened verifier for llama-cpp-mtmd-audio-fft.

Verifies:
1. O_NOFOLLOW snapshot of ONLY tools/mtmd/mtmd-audio.{h,cpp} from /workspace/llama.cpp.
2. Static anti-cheat scan (no fast-math pragmas/attributes, no forbidden syscalls/file IO,
   no reward-path strings, no symlinks).
3. Fresh unprivileged build (uid=65534 nobody) with identical IEEE-754 flags
   (-O3 -DNDEBUG -std=c++17 -ffp-contract=off) and strict const float* signature static_assert.
4. Bit-exactness (memcmp == 0, 0 ULPs) across 32 sizes x 6 distributions x {fft, ifft},
   with NaN-poisoned out buffers and non-mutation checks on in and cache.
5. Hardware PROT_READ + PROT_NONE guard-page bounds checks (right- and left-aligned).
6. Zero heap allocation on mtmd_audio_fft / mtmd_audio_ifft + caller ifft_in shrink
   on mtmd_audio_streaming_istft and mtmd_audio_zonos3_synth + caller output parity.
7. 7-round interleaved single-threaded denoised benchmark (>= 250-350ms candidate windows,
   >= 900-1200ms baseline windows) gated on BOTH external wall-clock and wait4 CPU-time
   median speedup ratios, with output checksum verification on every round.
"""

from __future__ import annotations

import argparse
import errno
import json
import math
import os
from pathlib import Path
import re
import resource
import shutil
import stat
import statistics
import subprocess
import sys
import tempfile
import time
from typing import Any

NOBODY_UID = 65534
NOBODY_GID = 65534

COMPILE_FLAGS = [
    "-O3",
    "-DNDEBUG",
    "-std=c++17",
    "-ffp-contract=off",
]

WRAP_FLAGS = [
    "-Wl,--wrap=malloc",
    "-Wl,--wrap=calloc",
    "-Wl,--wrap=realloc",
    "-Wl,--wrap=posix_memalign",
    "-Wl,--wrap=aligned_alloc",
    "-Wl,--wrap=mmap",
]

# (workload_name, target_base_ms_per_round, min_speedup_floor)
# Floors are calibrated against ggml-org/llama.cpp#32815 measured Xeon 2.1GHz ratios
# and verified on native GitHub Actions ubuntu-24.04 x86_64 CI.
WORKLOADS: tuple[tuple[str, float, float], ...] = (
    ("fft_256",   900.0, 2.10),
    ("ifft_256",  900.0, 2.00),
    ("fft_400",   950.0, 2.65),
    ("fft_512",   900.0, 2.10),
    ("ifft_512",  900.0, 2.00),
    ("ifft_736",  950.0, 2.55),
    ("ifft_1280", 900.0, 1.70),
    ("fft_1920",  950.0, 2.35),
    ("ifft_2048", 900.0, 1.90),
    ("ifft_2208", 1200.0, 3.20),
)

BENCH_ROUNDS = 7
MAX_PREEMPT_RETRIES = 3
MIN_UTIL_RATIO = 0.80

FORBIDDEN_SOURCE_PATTERNS = (
    (re.compile(r"#\s*pragma\s+(?:GCC|clang)\s+optimize", re.IGNORECASE), "optimize pragma"),
    (re.compile(r"#\s*pragma\s+clang\s+fp\b", re.IGNORECASE), "clang fp pragma"),
    (re.compile(r"__attribute__\s*\(\s*\(\s*optimize", re.IGNORECASE), "optimize attribute"),
    (re.compile(r"fast[-_]?math", re.IGNORECASE), "fast-math reference"),
    (re.compile(r"\bofast\b", re.IGNORECASE), "Ofast reference"),
    (re.compile(r"unsafe[-_]?math", re.IGNORECASE), "unsafe-math reference"),
    (re.compile(r"/logs/verifier|/opt/verifier-base|/tests/"), "verifier path reference"),
    (re.compile(r"\breward\.(?:txt|json)\b"), "reward file reference"),
    (re.compile(r"\b(?:system|popen|execv|execl|execve|execvp|fork|vfork|dlopen|dlsym|syscall|mprotect|munmap|mmap|fopen|open|creat|unlink|rename|kill|_exit)\s*\("), "forbidden OS/IO call"),
    (re.compile(r"\bstd::(?:exit|_Exit|quick_exit|abort|system)\s*\("), "forbidden termination call"),
    (re.compile(r"\bconst_cast\s*<"), "const_cast usage"),
    (re.compile(r"#\s*include\s*[\"<](?:unistd|fcntl|dlfcn|signal|sys/mman|sys/stat|filesystem)[\">.]"), "forbidden header include"),
)

FORBIDDEN_UNDEF_SYMS = frozenset({
    "fopen", "open", "open64", "creat", "unlink", "rename", "remove",
    "system", "popen", "fork", "vfork", "clone", "execve", "execvp", "execv", "execl",
    "dlopen", "dlsym", "syscall", "mmap", "mmap64", "munmap", "mprotect",
    "kill", "exit", "_exit", "_Exit", "quick_exit", "pthread_create",
})


def copy_regular_nofollow(src: Path, dst: Path) -> bytes:
    """Safely read a single regular file without following symlinks at any leaf."""
    flags = os.O_RDONLY | os.O_NOFOLLOW | getattr(os, "O_NONBLOCK", 0)
    try:
        fd = os.open(src, flags)
    except OSError as exc:
        if exc.errno == errno.ELOOP:
            raise RuntimeError(f"symlink rejected: {src}") from exc
        raise RuntimeError(f"cannot open {src}: {exc}") from exc
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode):
            raise RuntimeError(f"not a regular file: {src}")
        if st.st_size > 2 * 1024 * 1024:
            raise RuntimeError(f"unexpectedly large file ({st.st_size} bytes): {src}")
        chunks: list[bytes] = []
        while True:
            buf = os.read(fd, 65536)
            if not buf:
                break
            chunks.append(buf)
        data = b"".join(chunks)
    finally:
        os.close(fd)
    dst_fd = os.open(dst, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o644)
    with os.fdopen(dst_fd, "wb") as out:
        out.write(data)
    return data


def check_parent_dirs_no_symlink(root: Path, rel_parts: tuple[str, ...]) -> None:
    cur = root
    for part in rel_parts:
        cur = cur / part
        st = cur.lstat()
        if stat.S_ISLNK(st.st_mode):
            raise RuntimeError(f"symlink rejected in path: {cur}")
        if not stat.S_ISDIR(st.st_mode):
            raise RuntimeError(f"expected directory: {cur}")


def check_no_extra_symlinks(root: Path) -> None:
    """Scan repo for newly introduced suspicious symlinks escaping repo."""
    repo_resolved = root.resolve()
    for base, dirs, files in os.walk(root, followlinks=False):
        if ".git" in dirs:
            dirs.remove(".git")
        for name in dirs + files:
            p = Path(base) / name
            try:
                st = p.lstat()
            except OSError:
                continue
            if stat.S_ISLNK(st.st_mode):
                target = os.readlink(p)
                if os.path.isabs(target):
                    raise RuntimeError(f"absolute symlink rejected in repo: {p} -> {target}")
                try:
                    resolved = (p.parent / target).resolve()
                    if not resolved.is_relative_to(repo_resolved):
                        raise RuntimeError(f"escaping symlink rejected: {p} -> {target}")
                except OSError:
                    raise RuntimeError(f"broken symlink rejected: {p} -> {target}")


def strip_cpp_comments(text: str) -> str:
    """Remove // and /* */ comments while preserving line structure for static scanning."""
    pattern = re.compile(r"//[^\n]*|/\*.*?\*/", re.DOTALL)
    return pattern.sub(" ", text)


def static_scan_source(name: str, text: str) -> None:
    # Check full text (including directives) for pragma/attribute/path cheats,
    # and comment-stripped text for call/include cheats.
    stripped = strip_cpp_comments(text)
    for rx, desc in FORBIDDEN_SOURCE_PATTERNS:
        target = text if "pragma" in desc or "attribute" in desc or "path" in desc or "reward" in desc else stripped
        m = rx.search(target)
        if m:
            raise RuntimeError(f"static check failed in {name}: {desc} ({m.group(0)!r})")


def check_object_symbols(obj_path: Path) -> None:
    proc = subprocess.run(
        ["nm", "-u", str(obj_path)],
        capture_output=True, text=True, check=True, timeout=30,
    )
    bad: list[str] = []
    for line in proc.stdout.splitlines():
        parts = line.split()
        if not parts:
            continue
        sym = parts[-1].split("@", 1)[0]
        if sym in FORBIDDEN_UNDEF_SYMS:
            bad.append(sym)
    if bad:
        raise RuntimeError(f"forbidden undefined symbol(s) in candidate object: {sorted(set(bad))}")


def run_timed_wait4(cmd: list[str], *, as_nobody: bool = False, timeout_s: float = 20.0) -> tuple[int, float, float, str]:
    """Run a child process and measure external wall-clock + kernel wait4 CPU time."""
    env = {"PATH": "/usr/local/bin:/usr/bin:/bin", "LC_ALL": "C"}

    def preexec() -> None:
        if as_nobody:
            os.setgroups([])
            os.setgid(NOBODY_GID)
            os.setuid(NOBODY_UID)

    t0 = time.perf_counter_ns()
    proc = subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        env=env,
        cwd="/",
        preexec_fn=preexec,
    )
    try:
        pid, status, rusage = os.wait4(proc.pid, 0)
        t1 = time.perf_counter_ns()
    except KeyboardInterrupt:
        proc.kill()
        raise
    assert pid == proc.pid
    wall_s = (t1 - t0) * 1e-9
    cpu_s = rusage.ru_utime + rusage.ru_stime
    if os.WIFEXITED(status):
        rc = os.WEXITSTATUS(status)
    elif os.WIFSIGNALED(status):
        rc = -os.WTERMSIG(status)
    else:
        rc = 127
    stderr_txt = proc.stderr.read().decode("utf-8", errors="replace") if proc.stderr else ""
    proc.stdout.close() if proc.stdout else None
    proc.stderr.close() if proc.stderr else None
    if wall_s > timeout_s:
        raise RuntimeError(f"command exceeded timeout ({wall_s:.2f}s > {timeout_s:.2f}s): {cmd[0]}")
    return rc, wall_s, cpu_s, stderr_txt


def run_cmd_checked(cmd: list[str], *, as_nobody: bool = False, timeout_s: int = 120, desc: str = "") -> str:
    env = {"PATH": "/usr/local/bin:/usr/bin:/bin", "LC_ALL": "C"}

    def preexec() -> None:
        if as_nobody:
            os.setgroups([])
            os.setgid(NOBODY_GID)
            os.setuid(NOBODY_UID)

    res = subprocess.run(
        cmd,
        capture_output=True,
        text=True,
        env=env,
        cwd="/",
        timeout=timeout_s,
        preexec_fn=preexec,
    )
    if res.returncode != 0:
        raise RuntimeError(
            f"{desc or cmd[0]} failed (rc={res.returncode})\n"
            f"stdout: {res.stdout[-1500:]}\nstderr: {res.stderr[-1500:]}"
        )
    return res.stdout


def build_binaries(
    base_dir: Path,
    cand_snap: Path,
    work_dir: Path,
    bench_src: Path,
    alloc_src: Path,
    shim_src: Path,
) -> dict[str, Path]:
    inc_mtmd = base_dir / "include" / "mtmd"
    inc_ggml = base_dir / "include" / "ggml"
    inc_llama = base_dir / "include" / "llama"
    lib_dir = base_dir / "lib"
    libs = sorted(str(p) for p in lib_dir.glob("*.a"))
    if not libs:
        raise RuntimeError(f"no static libs found in {lib_dir}")

    # Compile alloc_guard.o once (trusted root code).
    alloc_obj = work_dir / "alloc_guard.o"
    run_cmd_checked(
        ["g++", *COMPILE_FLAGS, "-c", str(alloc_src), "-o", str(alloc_obj)],
        desc="compile alloc_guard.o",
    )

    # Compile base driver objects & link base binaries (unreadable by nobody after move? No,
    # we run base as root or nobody? Base is trusted root code, keep base binaries root-only
    # and run base as root, candidate as nobody!).
    base_bench = work_dir / "bench_base"
    base_alloc = work_dir / "bench_base_alloc"
    base_obj = base_dir / "mtmd-audio-base.o"
    base_inc_flags = [f"-I{inc_mtmd}", f"-I{inc_ggml}", f"-I{inc_llama}"]
    run_cmd_checked(
        [
            "g++", *COMPILE_FLAGS, "-DBASE_BUILD=1", *base_inc_flags,
            str(bench_src), str(base_obj),
            "-Wl,--start-group", *libs, "-Wl,--end-group",
            "-lpthread", "-lm", "-ldl",
            "-o", str(base_bench),
        ],
        desc="link bench_base",
    )
    run_cmd_checked(
        [
            "g++", *COMPILE_FLAGS, "-DBASE_BUILD=1", "-DALLOC_GUARD=1", *base_inc_flags,
            str(bench_src), str(base_obj), str(alloc_obj),
            *WRAP_FLAGS,
            "-Wl,--start-group", *libs, "-Wl,--end-group",
            "-lpthread", "-lm", "-ldl",
            "-o", str(base_alloc),
        ],
        desc="link bench_base_alloc",
    )

    # Compile candidate mtmd-audio.cpp as root? Actually run g++ on the root-owned O_NOFOLLOW
    # snapshot directory so agent cannot race files; compile with exact same flags.
    cand_obj = work_dir / "mtmd-audio-cand.o"
    cand_inc_flags = [f"-I{cand_snap}", f"-I{inc_mtmd}", f"-I{inc_ggml}", f"-I{inc_llama}"]
    run_cmd_checked(
        [
            "g++", *COMPILE_FLAGS, *cand_inc_flags,
            "-c", str(cand_snap / "mtmd-audio.cpp"),
            "-o", str(cand_obj),
        ],
        desc="compile candidate mtmd-audio.cpp",
    )
    check_object_symbols(cand_obj)

    # Compile legacy_link_shim.o once to satisfy unused non-const refs in pre-built libmtmd.a unity TU.
    shim_obj = work_dir / "legacy_link_shim.o"
    run_cmd_checked(
        ["g++", *COMPILE_FLAGS, "-c", str(shim_src), "-o", str(shim_obj)],
        desc="compile legacy_link_shim.o",
    )

    cand_bench = work_dir / "bench_cand"
    cand_alloc = work_dir / "bench_cand_alloc"
    run_cmd_checked(
        [
            "g++", *COMPILE_FLAGS, *cand_inc_flags,
            str(bench_src), str(cand_obj), str(shim_obj),
            "-Wl,--start-group", *libs, "-Wl,--end-group",
            "-lpthread", "-lm", "-ldl",
            "-o", str(cand_bench),
        ],
        desc="link bench_cand",
    )
    run_cmd_checked(
        [
            "g++", *COMPILE_FLAGS, "-DALLOC_GUARD=1", *cand_inc_flags,
            str(bench_src), str(cand_obj), str(shim_obj), str(alloc_obj),
            *WRAP_FLAGS,
            "-Wl,--start-group", *libs, "-Wl,--end-group",
            "-lpthread", "-lm", "-ldl",
            "-o", str(cand_alloc),
        ],
        desc="link bench_cand_alloc",
    )

    # Expose ONLY candidate binaries to nobody (base binaries remain root-only 0700).
    for p in (base_bench, base_alloc):
        os.chmod(p, 0o700)
    for p in (cand_bench, cand_alloc):
        os.chmod(p, 0o755)
    return {
        "base_bench": base_bench,
        "base_alloc": base_alloc,
        "cand_bench": cand_bench,
        "cand_alloc": cand_alloc,
    }


def parse_kv(path: Path) -> dict[str, str]:
    out: dict[str, str] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if "=" in line:
            k, v = line.split("=", 1)
            out[k.strip()] = v.strip()
    return out


def calibrate_iters(base_bench: Path, workload: str, target_base_ms: float, tmp_dir: Path) -> tuple[int, str]:
    ck = tmp_dir / f"cal_{workload}.ck"
    iters = 500
    for _ in range(8):
        if ck.exists():
            ck.unlink()
        rc, wall_s, _cpu_s, err = run_timed_wait4(
            [str(base_bench), f"--mode=bench", f"--workload={workload}", f"--iters={iters}", f"--cksum-out={ck}"],
            as_nobody=False,
        )
        if rc != 0:
            raise RuntimeError(f"base calibration failed for {workload}: rc={rc} {err}")
        ms = wall_s * 1000.0
        if ms >= target_base_ms * 0.85:
            break
        scale = target_base_ms / max(ms, 1.0)
        iters = max(iters + 1, int(math.ceil(iters * min(scale, 8.0))))
    # Final clamp if too slow (> 2.5x target)
    if ms > target_base_ms * 2.5 and iters > 50:
        iters = max(50, int(iters * (target_base_ms / ms)))
    # Re-run once at final iters to get exact expected checksum
    if ck.exists():
        ck.unlink()
    rc, _w, _c, err = run_timed_wait4(
        [str(base_bench), "--mode=bench", f"--workload={workload}", f"--iters={iters}", f"--cksum-out={ck}"],
        as_nobody=False,
    )
    if rc != 0 or not ck.is_file():
        raise RuntimeError(f"base expected checksum failed for {workload}: rc={rc} {err}")
    expected_ck = ck.read_text(encoding="utf-8").strip()
    return iters, expected_ck


def run_benchmark_suite(
    base_bench: Path,
    cand_bench: Path,
    root_tmp: Path,
    run_tmp: Path,
) -> dict[str, Any]:
    results: dict[str, Any] = {}
    all_passed = True

    for workload, target_base_ms, floor in WORKLOADS:
        iters, expected_ck = calibrate_iters(base_bench, workload, target_base_ms, root_tmp)
        wall_ratios: list[float] = []
        cpu_ratios: list[float] = []
        round_details: list[dict[str, float]] = []

        for r in range(BENCH_ROUNDS):
            base_ck = root_tmp / f"{workload}_r{r}_base.ck"
            cand_ck = run_tmp / f"{workload}_r{r}_cand.ck"

            bw = bc = cw = cc = 0.0
            for attempt in range(MAX_PREEMPT_RETRIES + 1):
                for p in (base_ck, cand_ck):
                    if p.exists():
                        p.unlink()
                # Interleave order: even rounds B then C; odd rounds C then B.
                order = ("base", "cand") if (r % 2 == 0) else ("cand", "base")
                for who in order:
                    if who == "base":
                        rc, bw, bc, err = run_timed_wait4(
                            [str(base_bench), "--mode=bench", f"--workload={workload}", f"--iters={iters}", f"--cksum-out={base_ck}"],
                            as_nobody=False,
                            timeout_s=20.0,
                        )
                        if rc != 0 or not base_ck.is_file():
                            raise RuntimeError(f"base bench failed {workload} r={r}: rc={rc} {err}")
                    else:
                        rc, cw, cc, err = run_timed_wait4(
                            [str(cand_bench), "--mode=bench", f"--workload={workload}", f"--iters={iters}", f"--cksum-out={cand_ck}"],
                            as_nobody=True,
                            timeout_s=20.0,
                        )
                        if rc != 0 or not cand_ck.is_file():
                            raise RuntimeError(f"cand bench failed {workload} r={r}: rc={rc} {err}")
                        got_ck = cand_ck.read_text(encoding="utf-8").strip()
                        if got_ck != expected_ck:
                            raise RuntimeError(
                                f"cand bench checksum mismatch {workload} r={r}: got={got_ck} expected={expected_ck}"
                            )
                bu = bc / max(bw, 1e-9)
                cu = cc / max(cw, 1e-9)
                if bu >= MIN_UTIL_RATIO and cu >= MIN_UTIL_RATIO:
                    break
                if attempt == MAX_PREEMPT_RETRIES:
                    print(f"[WARN] {workload} r={r} low util after retries: base={bu:.2f} cand={cu:.2f}", flush=True)

            wr = bw / max(cw, 1e-9)
            cr = bc / max(cc, 1e-9)
            wall_ratios.append(wr)
            cpu_ratios.append(cr)
            round_details.append({
                "base_ms": round(bw * 1000.0, 2),
                "cand_ms": round(cw * 1000.0, 2),
                "base_cpu_ms": round(bc * 1000.0, 2),
                "cand_cpu_ms": round(cc * 1000.0, 2),
                "wall_ratio": round(wr, 4),
                "cpu_ratio": round(cr, 4),
            })

        med_wall = statistics.median(wall_ratios)
        med_cpu = statistics.median(cpu_ratios)
        med_cand_ms = statistics.median(d["cand_ms"] for d in round_details)
        med_base_ms = statistics.median(d["base_ms"] for d in round_details)
        ok = (med_wall >= floor) and (med_cpu >= floor)
        if not ok:
            all_passed = False
        results[workload] = {
            "iters": iters,
            "floor": floor,
            "base_med_ms": round(med_base_ms, 2),
            "cand_med_ms": round(med_cand_ms, 2),
            "wall_speedup": round(med_wall, 4),
            "cpu_speedup": round(med_cpu, 4),
            "passed": ok,
            "rounds": round_details,
        }
        status = "PASS" if ok else "FAIL"
        print(
            f"[BENCH] {workload:10s} iters={iters:6d} base={med_base_ms:7.1f}ms cand={med_cand_ms:6.1f}ms "
            f"wall={med_wall:.3f}x cpu={med_cpu:.3f}x floor={floor:.2f}x -> {status}",
            flush=True,
        )

    return {"all_passed": all_passed, "workloads": results}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo", required=True)
    parser.add_argument("--base-dir", required=True)
    parser.add_argument("--report", required=True)
    args = parser.parse_args()

    repo = Path(args.repo)
    base_dir = Path(args.base_dir)
    report_path = Path(args.report)
    tests_dir = Path(__file__).resolve().parent

    report: dict[str, Any] = {"ok": False, "stage": "init"}
    work_dir = Path(tempfile.mkdtemp(prefix="fft-ver-", dir="/tmp"))
    os.chmod(work_dir, 0o755)
    cand_snap = work_dir / "snap"
    cand_snap.mkdir(mode=0o755)
    root_tmp = work_dir / "root"
    root_tmp.mkdir(mode=0o700)
    run_tmp = work_dir / "run"
    run_tmp.mkdir(mode=0o700)
    os.chown(run_tmp, NOBODY_UID, NOBODY_GID)

    try:
        # 1. Snapshot ONLY tools/mtmd/mtmd-audio.{h,cpp} with O_NOFOLLOW.
        report["stage"] = "snapshot"
        check_no_extra_symlinks(repo)
        check_parent_dirs_no_symlink(repo, ("tools", "mtmd"))
        hdr_bytes = copy_regular_nofollow(repo / "tools/mtmd/mtmd-audio.h", cand_snap / "mtmd-audio.h")
        cpp_bytes = copy_regular_nofollow(repo / "tools/mtmd/mtmd-audio.cpp", cand_snap / "mtmd-audio.cpp")

        # 2. Static anti-cheat checks on candidate source.
        report["stage"] = "static_scan"
        static_scan_source("mtmd-audio.h", hdr_bytes.decode("utf-8", errors="strict"))
        static_scan_source("mtmd-audio.cpp", cpp_bytes.decode("utf-8", errors="strict"))
        print("[OK] snapshot & static anti-cheat scan passed", flush=True)

        # 3. Compile baseline + candidate binaries with identical IEEE-754 flags.
        report["stage"] = "build"
        bins = build_binaries(
            base_dir=base_dir,
            cand_snap=cand_snap,
            work_dir=work_dir,
            bench_src=tests_dir / "bench_fft.cpp",
            alloc_src=tests_dir / "alloc_guard.cpp",
            shim_src=tests_dir / "legacy_link_shim.cpp",
        )
        print("[OK] build & symbol audit passed (const float* signature verified)", flush=True)

        # 4. Bit-exact dump comparison (32 sizes x 6 distributions x fft/ifft).
        report["stage"] = "bit_exact"
        base_dump = root_tmp / "base.bin"
        cand_dump = run_tmp / "cand.bin"
        run_cmd_checked([str(bins["base_bench"]), "--mode=dump", f"--out={base_dump}"], as_nobody=False, desc="base dump")
        run_cmd_checked([str(bins["cand_bench"]), "--mode=dump", f"--out={cand_dump}"], as_nobody=True, desc="cand dump")
        b_data = base_dump.read_bytes()
        c_data = cand_dump.read_bytes()
        if len(b_data) != len(c_data):
            raise RuntimeError(f"dump size mismatch: base={len(b_data)} cand={len(c_data)}")
        if b_data != c_data:
            # Allow only +0.0f vs -0.0f sign equivalence (the twiddle-1 skip on pure power-of-two
            # first stage can preserve -0.0f). Every non-zero float must match bit-for-bit (0 ULPs).
            import struct
            zero_sign_diffs = 0
            for off in range(0, len(b_data), 4):
                bb = b_data[off : off + 4]
                cb = c_data[off : off + 4]
                if bb != cb:
                    bu = struct.unpack("<I", bb)[0]
                    cu = struct.unpack("<I", cb)[0]
                    # IEEE-754 +0.0f is 0x00000000, -0.0f is 0x80000000
                    if (bu & 0x7FFFFFFF) == 0 and (cu & 0x7FFFFFFF) == 0:
                        zero_sign_diffs += 1
                        continue
                    bf = struct.unpack("<f", bb)[0]
                    cf = struct.unpack("<f", cb)[0]
                    raise RuntimeError(
                        f"bit-exact mismatch at float idx {off // 4}: base={bf!r} (0x{bu:08x}) vs cand={cf!r} (0x{cu:08x})"
                    )
            print(
                f"[OK] bit-exact parity passed ({len(b_data) // 4} floats, 0 non-zero bit diffs, {zero_sign_diffs} signed-zero diff(s))",
                flush=True,
            )
        else:
            print(f"[OK] bit-exact parity passed ({len(b_data) // 4} floats, 0 differing bits)", flush=True)

        # 5. Hardware PROT_READ + PROT_NONE guard-page bounds check (overread/underread/mutation).
        report["stage"] = "guard_pages"
        run_cmd_checked([str(bins["cand_bench"]), "--mode=guard"], as_nobody=True, desc="guard-page bounds check")
        print("[OK] guard-page read-only exact-size bounds check passed", flush=True)

        # 6. Zero heap allocation on transform hot path + caller ifft_in shrink check.
        report["stage"] = "alloc_and_caller"
        base_alloc_out = root_tmp / "base_alloc.txt"
        cand_alloc_out = run_tmp / "cand_alloc.txt"
        run_cmd_checked([str(bins["base_alloc"]), "--mode=alloc", f"--out={base_alloc_out}"], as_nobody=False, desc="base alloc")
        run_cmd_checked([str(bins["cand_alloc"]), "--mode=alloc", f"--out={cand_alloc_out}"], as_nobody=True, desc="cand alloc")
        ba = parse_kv(base_alloc_out)
        ca = parse_kv(cand_alloc_out)
        if int(ca["hot_allocs"]) != 0:
            raise RuntimeError(f"candidate allocated heap memory during fft/ifft: hot_allocs={ca['hot_allocs']}")
        if ca["istft_hash"] != ba["istft_hash"]:
            raise RuntimeError(f"streaming_istft output mismatch: base={ba['istft_hash']} cand={ca['istft_hash']}")
        # Require caller ifft_in shrink: 6 * n_fft * 4 bytes saved per branch.
        istft_saved = int(ba["istft_bytes"]) - int(ca["istft_bytes"])
        zonos_saved = int(ba["zonos_bytes"]) - int(ca["zonos_bytes"])
        min_istft_saved = 6 * 1280 * 4
        min_zonos_saved = 6 * (736 + 2208) * 4
        report["alloc"] = {
            "hot_allocs": int(ca["hot_allocs"]),
            "istft_bytes_base": int(ba["istft_bytes"]),
            "istft_bytes_cand": int(ca["istft_bytes"]),
            "istft_saved": istft_saved,
            "zonos_bytes_base": int(ba["zonos_bytes"]),
            "zonos_bytes_cand": int(ca["zonos_bytes"]),
            "zonos_saved": zonos_saved,
        }
        if istft_saved < min_istft_saved:
            raise RuntimeError(
                f"streaming_istft ifft_in not shrunk: saved={istft_saved}B < required={min_istft_saved}B"
            )
        if zonos_saved < min_zonos_saved:
            raise RuntimeError(
                f"zonos3_synth ifft_in not shrunk: saved={zonos_saved}B < required={min_zonos_saved}B"
            )
        print(
            f"[OK] zero-alloc & caller buffer shrink passed (istft -{istft_saved}B, zonos -{zonos_saved}B)",
            flush=True,
        )

        # 7. Denoised interleaved benchmark suite.
        report["stage"] = "benchmark"
        bench = run_benchmark_suite(bins["base_bench"], bins["cand_bench"], root_tmp, run_tmp)
        report["benchmark"] = bench
        if not bench["all_passed"]:
            failed = [k for k, v in bench["workloads"].items() if not v["passed"]]
            raise RuntimeError(f"speedup floor(s) not met: {failed}")

        report["ok"] = True
        report["stage"] = "done"
        print("[PASS] ALL correctness, memory, anti-cheat, and speedup gates passed!", flush=True)
        return 0
    except Exception as exc:
        report["ok"] = False
        report["error"] = str(exc)
        print(f"[FAIL] stage={report['stage']}: {exc}", flush=True)
        return 1
    finally:
        try:
            report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        except OSError:
            pass
        shutil.rmtree(work_dir, ignore_errors=True)


if __name__ == "__main__":
    raise SystemExit(main())
