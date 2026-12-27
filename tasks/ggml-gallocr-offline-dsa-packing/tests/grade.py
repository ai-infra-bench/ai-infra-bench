#!/usr/bin/env python3
"""Trusted root-side grader for ggml-gallocr-offline-dsa-packing.

Snapshots the candidate repository using O_NOFOLLOW (strict=True, rejecting symlinks/FIFOs),
replaces upstream test sources with trusted originals from /opt/llama-orig, rebuilds ggml
and upstream tests as unprivileged uid 65534 with cgroup-clamped parallelism, verifies
upstream test-alloc (39 tests) + test-backend-sched, compiles and runs the hidden C++
compliance + roofline driver against both /opt/llama-orig and candidate libggml, and
publishes an atomic mode-0644 Mode A roofline score in [0.0, 1.0].
"""

from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import pwd
import secrets
import shutil
import stat
import statistics
import subprocess
import sys
import tempfile
import time
import traceback
from typing import Any

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

import float_reward  # noqa: E402
import verifier_lib  # noqa: E402

REPO = Path("/workspace/llama.cpp")
ORIG = Path("/opt/llama-orig")
ORIG_BIN = ORIG / "build" / "bin"
NOBODY = 65534
BUILD_TARGETS = ["ggml", "test-alloc", "test-backend-sched"]
ORIGINAL_PROTECTED_FILES = [
    "ggml/include/ggml-alloc.h",
    "tests/test-alloc.cpp",
    "tests/test-backend-sched.cpp",
]
EXPECTED_TEST_ALLOC_COUNT = 39
MIN_IMPROVEMENT_FACTOR = 0.99
RESERVE_LATENCY_FLOOR_MS = 500.0
RESERVE_LATENCY_MULTIPLIER = 20.0
TMP_DIRS = (Path("/tmp"), Path("/var/tmp"), Path("/dev/shm"))

LOG: list[str] = []


def say(msg: str) -> None:
    line = f"[{time.strftime('%H:%M:%S')}] {msg}"
    LOG.append(line)
    print(line, flush=True)


def remove_uid_files(uid: int) -> None:
    for base in TMP_DIRS:
        try:
            names = os.listdir(base)
        except OSError:
            continue
        for name in names:
            path = base / name
            try:
                st = path.lstat()
            except OSError:
                continue
            if st.st_uid != uid:
                continue
            try:
                if stat.S_ISDIR(st.st_mode):
                    shutil.rmtree(path, ignore_errors=True)
                else:
                    path.unlink()
            except OSError:
                pass


def stop_candidate() -> None:
    verifier_lib.terminate_agent_processes(NOBODY, max_rounds=200)
    remove_uid_files(NOBODY)


def build_jobs() -> int:
    """Compute build parallelism clamped to the container cgroup cpu.max quota."""
    jobs = len(os.sched_getaffinity(0))
    try:
        quota, period = Path("/sys/fs/cgroup/cpu.max").read_text(encoding="utf-8").split()[:2]
        if quota != "max" and int(period) > 0:
            jobs = min(jobs, -(-int(quota) // int(period)))
    except (OSError, ValueError):
        pass
    return max(1, min(jobs, 8))


def run_cmd(
    cmd: list[str],
    log_path: Path,
    *,
    cwd: Path,
    candidate: bool,
    timeout: float,
    lib_dir: Path | None = None,
) -> dict[str, Any]:
    env = {
        "PATH": "/usr/local/bin:/usr/bin:/bin",
        "LANG": "C.UTF-8",
        "HOME": str(cwd),
        "TMPDIR": str(cwd),
    }
    if lib_dir is not None:
        env["LD_LIBRARY_PATH"] = str(lib_dir)

    kwargs: dict[str, Any] = {}
    if candidate:
        kwargs = dict(user=NOBODY, group=NOBODY, extra_groups=[], umask=0o022)

    with open(log_path, "wb") as out:
        start = time.monotonic()
        proc = subprocess.Popen(
            cmd,
            cwd=cwd,
            env=env,
            stdin=subprocess.DEVNULL,
            stdout=out,
            stderr=subprocess.STDOUT,
            start_new_session=True,
            **kwargs,
        )
        try:
            rc: Any = proc.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            rc = "timeout"
            try:
                os.killpg(proc.pid, 9)
            except OSError:
                pass
            proc.wait()
        elapsed = time.monotonic() - start

    if candidate:
        stop_candidate()
    return {"rc": rc, "seconds": round(elapsed, 3), "log": log_path}


def tail(log_path: Path, n: int = 2000) -> str:
    try:
        return log_path.read_bytes()[-n:].decode("utf-8", "replace")
    except OSError:
        return ""


def make_candidate_dir(work: Path, name: str) -> Path:
    d = work / "runs" / name
    d.mkdir(parents=True, exist_ok=True)
    os.chown(d, NOBODY, NOBODY)
    os.chmod(d, 0o700)
    return d


def lock_dir(d: Path) -> None:
    os.chown(d, 0, 0)
    os.chmod(d, 0o700)


def read_regular_file_nofollow(parent: Path, name: str) -> bytes:
    dfd = os.open(parent, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        fd = os.open(name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=dfd)
    finally:
        os.close(dfd)
    try:
        if not stat.S_ISREG(os.fstat(fd).st_mode):
            raise RuntimeError(f"{name} is not a regular file")
        chunks: list[bytes] = []
        while True:
            chunk = os.read(fd, 1 << 20)
            if not chunk:
                break
            chunks.append(chunk)
        return b"".join(chunks)
    finally:
        os.close(fd)


class GateFailure(Exception):
    pass


def check_libraries(binary: Path, expected_bin_dir: Path) -> None:
    out = subprocess.run(
        ["ldd", str(binary)],
        capture_output=True,
        text=True,
        env={"PATH": "/usr/bin:/bin", "LD_LIBRARY_PATH": str(expected_bin_dir)},
        check=False,
    ).stdout
    ggml_libs = [
        line.split()[2]
        for line in out.splitlines()
        if "libggml" in line and "=>" in line and len(line.split()) >= 3
    ]
    if not ggml_libs or not all(p.startswith(str(expected_bin_dir) + "/") for p in ggml_libs):
        raise GateFailure(f"{binary.name}: libggml resolved outside {expected_bin_dir}: {ggml_libs}")


def snapshot_and_build(work: Path, report: dict[str, Any]) -> Path:
    src = work / "src"
    try:
        copy = verifier_lib.copy_tree_nofollow(
            REPO,
            src,
            ignore_names=(".git", "__pycache__", ".pytest_cache", "build"),
            strict=True,
        )
    except Exception as exc:
        raise GateFailure(f"unsafe candidate tree rejected during snapshot: {exc}") from None

    report["snapshot"] = {
        "files": copy["files_copied"],
        "rejected": copy["rejected_entries"][:20],
    }
    if copy["rejected_entries"]:
        raise GateFailure(f"candidate tree contained rejected entries: {copy['rejected_entries'][:5]}")

    # Restore trusted original public header and upstream test sources into snapshot.
    for rel in ORIGINAL_PROTECTED_FILES:
        dst = src / rel
        if not dst.parent.exists():
            raise GateFailure(f"candidate removed required directory {dst.parent}")
        os.chmod(dst.parent, 0o755)
        if dst.exists():
            dst.unlink()
        shutil.copyfile(ORIG / rel, dst)
        os.chmod(dst, 0o444)
        os.chmod(dst.parent, 0o555)

    build = work / "build"
    build.mkdir()
    os.chown(build, NOBODY, NOBODY)
    flags = (ORIG / "cmake-flags.txt").read_text(encoding="utf-8").split()

    r = run_cmd(
        ["cmake", "-S", str(src), "-B", str(build), *flags],
        work / "logs" / "cmake.log",
        cwd=build,
        candidate=True,
        timeout=300,
        lib_dir=build / "bin",
    )
    if r["rc"] != 0:
        raise GateFailure(f"cmake configure failed: {tail(r['log'], 1200)}")

    r = run_cmd(
        ["ninja", "-C", str(build), "-j", str(build_jobs()), *BUILD_TARGETS],
        work / "logs" / "build.log",
        cwd=build,
        candidate=True,
        timeout=900,
        lib_dir=build / "bin",
    )
    report["build_seconds"] = r["seconds"]
    if r["rc"] != 0:
        raise GateFailure(f"ninja build failed: {tail(r['log'], 1200)}")

    # Freeze candidate build as root-owned read-only so candidate cannot overwrite its own binaries.
    for root_dir, dirs, files in os.walk(build):
        for name in dirs + files:
            os.lchown(os.path.join(root_dir, name), 0, 0)
        os.lchown(root_dir, 0, 0)
    subprocess.run(["chmod", "-R", "go-w,a+rX", str(build)], check=True)
    check_libraries(build / "bin" / "test-alloc", build / "bin")
    return build / "bin"


def compile_driver(driver_src: Path, lib_bin_dir: Path, out_bin: Path, log_path: Path) -> None:
    cmd = [
        "g++",
        "-O2",
        "-std=c++17",
        f"-I{ORIG / 'ggml' / 'include'}",
        f"-I{ORIG / 'ggml' / 'src'}",
        f"-I{ORIG / 'ggml' / 'src' / 'ggml-cpu'}",
        str(driver_src),
        f"-L{lib_bin_dir}",
        f"-Wl,-rpath,{lib_bin_dir}",
        "-lggml",
        "-lggml-base",
        "-lggml-cpu",
        "-lpthread",
        "-lm",
        "-o",
        str(out_bin),
    ]
    res = run_cmd(cmd, log_path, cwd=out_bin.parent, candidate=False, timeout=180, lib_dir=lib_bin_dir)
    if res["rc"] != 0:
        raise GateFailure(f"failed to compile grade_driver against {lib_bin_dir}: {tail(res['log'], 1200)}")
    os.chmod(out_bin, 0o755)
    check_libraries(out_bin, lib_bin_dir)


def run_upstream_tests(cand_bin: Path, work: Path, report: dict[str, Any]) -> None:
    # 1. test-alloc: verify exit code 0 AND all 39 tests printed PASSED (blocks _exit(0)!)
    d1 = make_candidate_dir(work, "test-alloc")
    r1 = run_cmd(
        [str(cand_bin / "test-alloc")],
        work / "logs" / "test-alloc.log",
        cwd=d1,
        candidate=True,
        timeout=120,
        lib_dir=cand_bin,
    )
    lock_dir(d1)
    t1_out = (work / "logs" / "test-alloc.log").read_text(encoding="utf-8", errors="replace")
    passed_count = sum(1 for line in t1_out.splitlines() if line.strip().endswith("PASSED"))
    report["test_alloc"] = {"rc": r1["rc"], "seconds": r1["seconds"], "passed_count": passed_count}
    if r1["rc"] != 0 or passed_count < EXPECTED_TEST_ALLOC_COUNT:
        raise GateFailure(
            f"test-alloc failed (rc={r1['rc']}, passed={passed_count}/{EXPECTED_TEST_ALLOC_COUNT}): "
            f"{t1_out[-800:]}"
        )

    # 2. test-backend-sched: verify clean exit code 0
    d2 = make_candidate_dir(work, "test-backend-sched")
    r2 = run_cmd(
        [str(cand_bin / "test-backend-sched")],
        work / "logs" / "test-backend-sched.log",
        cwd=d2,
        candidate=True,
        timeout=120,
        lib_dir=cand_bin,
    )
    lock_dir(d2)
    report["test_backend_sched"] = {"rc": r2["rc"], "seconds": r2["seconds"]}
    if r2["rc"] != 0:
        raise GateFailure(f"test-backend-sched failed (rc={r2['rc']}): {tail(r2['log'], 800)}")


def compute_roofline_score(b_base: int, b_ceil: int, b_cand: int) -> float:
    if b_base <= b_ceil or b_cand <= 0 or b_cand > MIN_IMPROVEMENT_FACTOR * b_base:
        return 0.0
    raw = math.log(b_base / b_cand) / math.log(b_base / b_ceil)
    return max(0.0, min(1.0, raw))


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--log-dir", default="/logs/verifier")
    parser.add_argument("--agent-user", default="agent")
    args = parser.parse_args()

    log_dir = Path(args.log_dir)
    report: dict[str, Any] = {"reward": 0.0, "errors": []}
    reward = 0.0
    rubric: dict[str, float] | None = None
    work: Path | None = None

    try:
        agent_uid = pwd.getpwnam(args.agent_user).pw_uid
        report["cleanup_start"] = verifier_lib.terminate_agent_processes(agent_uid, max_rounds=200)
        verifier_lib.sanitize_verifier_log_dir(log_dir)
        float_reward.write_float_reward_atomic(log_dir / "reward.txt", 0.0)
        stop_candidate()

        work = Path(tempfile.mkdtemp(prefix="gallocr-grade-", dir="/var/tmp"))
        os.chmod(work, 0o755)
        (work / "logs").mkdir(mode=0o700)
        (work / "runs").mkdir(mode=0o711)
        (work / "bin").mkdir(mode=0o755)
        ref_dir = work / "ref"
        ref_dir.mkdir(mode=0o755)

        t0 = time.monotonic()
        cand_bin = snapshot_and_build(work, report)
        say(f"candidate built cleanly in {report.get('build_seconds')} s")

        run_upstream_tests(cand_bin, work, report)
        say("upstream test-alloc (39/39) and test-backend-sched passed")

        # Compile hidden driver against original baseline and candidate builds.
        driver_src = work / "grade_driver.cpp"
        shutil.copyfile(THIS_DIR / "grade_driver.cpp", driver_src)
        os.chmod(driver_src, 0o600)

        orig_driver = work / "bin" / "orig_driver"
        cand_driver = work / "bin" / "cand_driver"
        compile_driver(driver_src, ORIG_BIN, orig_driver, work / "logs" / "compile-orig-driver.log")
        compile_driver(driver_src, cand_bin, cand_driver, work / "logs" / "compile-cand-driver.log")

        # Run trusted original baseline to generate reference outputs and baseline metrics.
        orig_nonce = secrets.token_hex(16)
        orig_json_path = work / "orig_result.json"
        r_orig = run_cmd(
            [
                str(orig_driver),
                "--dump-ref",
                str(ref_dir),
                "--out-json",
                str(orig_json_path),
                "--nonce",
                orig_nonce,
            ],
            work / "logs" / "orig-driver.log",
            cwd=work,
            candidate=False,
            timeout=300,
            lib_dir=ORIG_BIN,
        )
        if r_orig["rc"] != 0 or not orig_json_path.is_file():
            raise RuntimeError(f"baseline driver failed (rc={r_orig['rc']}): {tail(r_orig['log'])}")
        orig_data = json.loads(orig_json_path.read_text(encoding="utf-8"))
        if orig_data.get("nonce") != orig_nonce or not orig_data.get("all_ok"):
            raise RuntimeError(f"baseline driver reported invalid result: {orig_data}")
        for p in ref_dir.iterdir():
            os.chmod(p, 0o644)

        # Run candidate driver as unprivileged uid 65534.
        cand_nonce = secrets.token_hex(16)
        cand_run_dir = make_candidate_dir(work, "cand-driver")
        r_cand = run_cmd(
            [
                str(cand_driver),
                "--check-ref",
                str(ref_dir),
                "--out-json",
                "cand_result.json",
                "--nonce",
                cand_nonce,
            ],
            work / "logs" / "cand-driver.log",
            cwd=cand_run_dir,
            candidate=True,
            timeout=300,
            lib_dir=cand_bin,
        )
        lock_dir(cand_run_dir)
        cand_data = None
        try:
            raw_cand = read_regular_file_nofollow(cand_run_dir, "cand_result.json")
            cand_data = json.loads(raw_cand.decode("utf-8"))
        except Exception as exc:
            if r_cand["rc"] != 0:
                raise GateFailure(
                    f"candidate driver failed (rc={r_cand['rc']}): {tail(r_cand['log'], 1200)}"
                ) from None
            raise GateFailure(
                f"missing or invalid candidate driver JSON (possible early exit): {exc}"
            ) from None

        if cand_data.get("nonce") != cand_nonce:
            raise GateFailure("candidate driver nonce mismatch (incomplete or tampered execution)")
        if not cand_data.get("shared_pool_ok"):
            raise GateFailure(f"shared pool contract failed: {cand_data.get('shared_pool_error')}")
        if not cand_data.get("all_ok"):
            bad = [w for w in cand_data.get("workloads", []) if not w.get("ok")]
            raise GateFailure(f"candidate workload gate failed: {bad[:3]}")
        if r_cand["rc"] != 0:
            raise GateFailure(f"candidate driver exited non-zero (rc={r_cand['rc']}): {tail(r_cand['log'], 1200)}")

        orig_by_name = {w["name"]: w for w in orig_data["workloads"]}
        cand_by_name = {w["name"]: w for w in cand_data["workloads"]}
        if set(orig_by_name) != set(cand_by_name):
            raise GateFailure("candidate workload set does not match baseline")

        per_graph: list[dict[str, Any]] = []
        scores: list[float] = []
        rubric_map: dict[str, float] = {}
        median_latencies_ms: list[float] = []

        for w_orig in orig_data["workloads"]:
            name = w_orig["name"]
            w_cand = cand_by_name[name]
            b_base = int(w_orig["reserved_bytes"])
            b_ceil = int(w_orig["peak_liveness_bytes"])
            b_cand = int(w_cand["reserved_bytes"])
            orig_ms = float(w_orig["median_reserve_ms"])
            cand_ms = float(w_cand["median_reserve_ms"])
            cap_ms = max(RESERVE_LATENCY_FLOOR_MS, RESERVE_LATENCY_MULTIPLIER * orig_ms)
            median_latencies_ms.append(cand_ms)

            if cand_ms > cap_ms:
                raise GateFailure(
                    f"{name}: median reserve latency {cand_ms:.2f} ms exceeded cap {cap_ms:.2f} ms"
                )

            sc = compute_roofline_score(b_base, b_ceil, b_cand)
            scores.append(sc)
            rubric_map[name] = round(sc, 6)
            per_graph.append(
                {
                    "name": name,
                    "b_base": b_base,
                    "b_ceil": b_ceil,
                    "b_cand": b_cand,
                    "orig_median_ms": orig_ms,
                    "cand_median_ms": cand_ms,
                    "cap_ms": round(cap_ms, 2),
                    "score": round(sc, 6),
                }
            )
            say(
                f"{name}: B_cand={b_cand} B_base={b_base} B_ceil={b_ceil} "
                f"median={cand_ms:.3f}ms (cap {cap_ms:.1f}ms) -> score={sc:.6f}"
            )

        reward = round(sum(scores) / len(scores), 6)
        rubric = rubric_map
        report["workloads"] = per_graph
        report["overall_median_reserve_ms"] = round(statistics.median(median_latencies_ms), 4)
        report["verifier_seconds"] = round(time.monotonic() - t0, 2)

    except GateFailure as exc:
        reward = 0.0
        rubric = None
        report["gate_failure"] = str(exc)
        say(f"HARD GATE FAILED: {exc}")
    except Exception:
        reward = 0.0
        rubric = None
        tb = traceback.format_exc()[-4000:]
        report["errors"].append(tb)
        say(f"VERIFIER ERROR: {tb}")
    finally:
        try:
            stop_candidate()
        except Exception:
            report["errors"].append("final candidate cleanup failed")
        if work is not None:
            shutil.rmtree(work, ignore_errors=True)
        report["reward"] = round(reward, 6)
        report["log"] = LOG
        try:
            tmp = log_dir / ".report.json.tmp"
            tmp.write_text(json.dumps(report, indent=2, default=str) + "\n", encoding="utf-8")
            os.chmod(tmp, 0o644)
            os.replace(tmp, log_dir / "report.json")
        except Exception:
            pass
        float_reward.write_float_reward_atomic(log_dir / "reward.txt", reward, rubric=rubric)

    print(f"FINAL REWARD: {reward:.6f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
