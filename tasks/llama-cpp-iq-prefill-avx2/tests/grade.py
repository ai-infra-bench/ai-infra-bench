#!/usr/bin/env python3
"""Trusted root-side grader for llama-cpp-iq-prefill-avx2.

The candidate source is snapshotted into a root-owned read-only tree and its libraries are built as uid 65534 with the
task's fixed flags. Two builds of iqrun.cpp do the work: one against the ORIGINAL build in /opt/llama-orig (the
reference results and the base speed) and one against the candidate's build, which runs as uid 65534 under limits, a
read-only Landlock allowlist and a seccomp filter (no new processes, no IPC, no sockets, no affinity changes; no file
can grow). Only results come back from the runs; checks, time and peak memory are taken here, by iqlib.py.

Order (the first broken hard rule ends the grading with 0): build; instructions beyond AVX2 in the built libraries;
matrix multiplication of every IQ type against the float64 product; the hidden cases (512-token prompt processing with
4 threads on 4 CPUs, the original build before and after the candidate's rounds; logits; one token at a time; peak
memory). A case scores log(t_cand / t_0) / log(t_ceil / t_0) limited to [0, 1], where t are tokens per second,
t_0 = 1.05 t_base (a gain within run-to-run noise counts as none) and t_ceil is 75 % of the CPUs' int8
multiply-accumulate peak divided by the model's multiply-accumulates per token.
Reward: the mean over the hidden cases, or 0.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import pwd
import shutil
import stat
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
import iqlib  # noqa: E402
import verifier_lib  # noqa: E402

REPO = Path("/workspace/llama.cpp")
ORIG = Path("/opt/llama-orig")
ASSETS = Path("/opt/verifier-assets")
WORK = Path("/var/tmp/iq-grade")  # replaced in main() by a fresh private directory
NOBODY = 65534
BUILD_TARGETS = ["llama"]
LIBS = ["-lllama", "-lggml", "-lggml-base", "-lggml-cpu"]
TMP_DIRS = (Path("/tmp"), Path("/var/tmp"), Path("/dev/shm"))
READ_ROOTS = ["/usr", "/lib", "/lib64", "/bin", "/etc", "/proc", "/sys", "/dev/null", "/dev/urandom", "/dev/zero"]

LOG: list[str] = []


class Fail(Exception):
    """A broken hard rule: the reward is 0."""


def say(msg: str) -> None:
    line = f"[{time.strftime('%H:%M:%S')}] {msg}"
    LOG.append(line)
    print(line, flush=True)


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def tail(log: Path, n: int = 1500) -> str:
    try:
        return log.read_bytes()[-n:].decode("utf-8", "replace")
    except OSError:
        return ""


def cpu_count() -> int:
    n = len(os.sched_getaffinity(0))
    try:
        quota, period = Path("/sys/fs/cgroup/cpu.max").read_text().split()[:2]
        if quota != "max" and int(period) > 0:
            n = min(n, -(-int(quota) // int(period)))
    except (OSError, ValueError):
        pass
    return max(1, n)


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


def run(cmd: list[str], log: Path, *, cwd: Path, candidate: bool, timeout: float) -> dict[str, Any]:
    env = {"PATH": "/usr/local/bin:/usr/bin:/bin", "LANG": "C.UTF-8", "HOME": str(cwd), "TMPDIR": str(cwd)}
    kwargs: dict[str, Any] = dict(user=NOBODY, group=NOBODY, extra_groups=[], umask=0o022) if candidate else {}
    with open(log, "wb") as out:
        start = time.monotonic()
        proc = subprocess.Popen(cmd, cwd=cwd, env=env, stdin=subprocess.DEVNULL, stdout=out, stderr=subprocess.STDOUT, start_new_session=True, **kwargs)
        try:
            rc: Any = proc.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            rc = "timeout"
            try:
                os.killpg(proc.pid, 9)
            except OSError:
                pass
            proc.wait()
    if candidate:
        stop_candidate()
    return {"rc": rc, "seconds": round(time.monotonic() - start, 1)}


def nobody_dir(path: Path) -> Path:
    path.mkdir(parents=True, mode=0o700)
    os.chown(path, NOBODY, NOBODY)
    return path


def freeze(path: Path) -> None:
    for root, dirs, files in os.walk(path):
        for name in dirs + files:
            os.lchown(os.path.join(root, name), 0, 0)
        os.lchown(root, 0, 0)
    subprocess.run(["chmod", "-R", "go-w,a+rX", str(path)], check=True)


def check_libraries(binary: Path, lib_dir: Path) -> None:
    out = subprocess.run(["ldd", str(binary)], capture_output=True, text=True, env={"PATH": "/usr/bin:/bin"}).stdout
    libs = [line.split()[2] for line in out.splitlines() if ("llama" in line or "ggml" in line) and "=>" in line]
    if len(libs) < 4 or not all(x.startswith(str(lib_dir) + "/") for x in libs):
        raise Fail(f"{binary}: the llama/ggml libraries resolve elsewhere: {libs}")


def snapshot(report: dict[str, Any]) -> Path:
    src = WORK / "src"
    copy = verifier_lib.copy_tree_nofollow(REPO, src, ignore_names=(".git", "__pycache__", ".pytest_cache", "build"))
    report["snapshot"] = {"files": copy["files_copied"], "rejected": copy["rejected_entries"][:20]}
    return src


def build_candidate(src: Path, report: dict[str, Any]) -> Path:
    build = nobody_dir(WORK / "build")
    flags = (ORIG / "cmake-flags.txt").read_text().split()
    logs = WORK / "logs"
    r = run(["cmake", "-S", str(src), "-B", str(build), *flags], logs / "cmake.log", cwd=build, candidate=True, timeout=900)
    if r["rc"] != 0:
        raise Fail(f"cmake failed: {tail(logs / 'cmake.log')}")
    r = run(["ninja", "-C", str(build), "-j", str(min(cpu_count(), 8)), *BUILD_TARGETS], logs / "build.log", cwd=build, candidate=True, timeout=3000)
    report["build_seconds"] = r["seconds"]
    if r["rc"] != 0:
        raise Fail(f"build failed: {tail(logs / 'build.log')}")
    freeze(build)
    return build / "bin"


def compile_iqrun(include_root: Path, lib_dir: Path, out: Path, candidate: bool) -> None:
    d = nobody_dir(WORK / "iqrun-cand") if candidate else WORK / "iqrun-orig"
    d.mkdir(exist_ok=True)
    shutil.copyfile(THIS_DIR / "iqrun.cpp", d / "iqrun.cpp")
    os.chmod(d / "iqrun.cpp", 0o644)
    log = WORK / "logs" / f"iqrun-{'cand' if candidate else 'orig'}.log"
    cmd = ["g++", "-O2", "-std=c++17", f"-I{include_root}/include", f"-I{include_root}/ggml/include", "iqrun.cpp", "-o", "iqrun",
           f"-L{lib_dir}", *LIBS, f"-Wl,-rpath,{lib_dir}"]
    r = run(cmd, log, cwd=d, candidate=candidate, timeout=600)
    if r["rc"] != 0:
        raise (Fail if candidate else RuntimeError)(f"iqrun does not compile against the {'candidate' if candidate else 'original'} build: {tail(log)}")
    shutil.copyfile(d / "iqrun", out)
    os.chmod(out, 0o755)
    check_libraries(out, lib_dir)


def grade(report: dict[str, Any]) -> tuple[float, dict[str, float]]:
    spec = json.loads((THIS_DIR / "cases.json").read_text())
    models = {}
    for name, m in spec["models"].items():
        path = ASSETS / m["file"]
        if sha256(path) != m["sha256"]:
            raise RuntimeError(f"model {m['file']} does not match cases.json")
        models[name] = str(path)

    t0 = time.monotonic()
    src = snapshot(report)
    cand_lib = build_candidate(src, report)
    say(f"built the candidate in {report['build_seconds']} s")
    found = iqlib.isa_scan([str(p) for p in sorted(cand_lib.glob("*.so"))])
    if found:
        raise Fail(f"instructions beyond AVX2/FMA/F16C/BMI2 in the built libraries: {found[:5]}")

    tools = WORK / "tools"  # readable by the candidate's runs: the launcher and the program
    tools.mkdir(mode=0o755)
    for name in ("confine.py", "seccomp_deny.py", "verifier_lib.py"):
        shutil.copyfile(THIS_DIR / name, tools / name)
        os.chmod(tools / name, 0o644)
    compile_iqrun(src, cand_lib, tools / "iqrun-cand", candidate=True)
    compile_iqrun(ORIG, ORIG / "build" / "bin", WORK / "iqrun-orig" / "iqrun-orig", candidate=False)
    # the agent is gone and the candidate's build is done: its runs may now read the hidden models
    os.chmod(ASSETS, 0o755)
    for p in ASSETS.iterdir():
        os.chmod(p, 0o644)
    peak_bin = WORK / "peak"
    subprocess.run(["gcc", "-O2", "-mavx2", str(THIS_DIR / "peak.c"), "-o", str(peak_bin), "-lpthread"], check=True)

    data = WORK / "data"
    data.mkdir(mode=0o755)
    weights = data / "weights.bin"
    seed = int.from_bytes(os.urandom(4), "little")
    subprocess.run([str(WORK / "iqrun-orig" / "iqrun-orig"), "make", str(weights), str(seed)], check=True, stdout=subprocess.DEVNULL,
                   env={"PATH": "/usr/bin:/bin"}, timeout=1800)
    os.chmod(weights, 0o644)
    run_dir = WORK / "run"  # the working directory of the candidate's runs: empty, root-owned
    run_dir.mkdir(mode=0o755)
    cpus = iqlib.pick_cpus()
    reads = ",".join(READ_ROOTS + [str(tools), str(WORK / "build"), str(data), str(ASSETS), str(run_dir)])
    cand = iqlib.Build(str(tools / "iqrun-cand"), str(cand_lib), True, cpus, cwd=str(run_dir),
                       spawn=lambda: dict(user=NOBODY, group=NOBODY, extra_groups=[], umask=0o077),
                       prefix=["/usr/local/bin/python3", "-I", str(tools / "confine.py"), reads, "--"])
    orig = iqlib.Build(str(WORK / "iqrun-orig" / "iqrun-orig"), str(ORIG / "build" / "bin"), False, cpus, cwd=str(WORK / "iqrun-orig"))
    say(f"iqrun built; CPUs {cpus}")

    def part(name: str, fn: Any) -> Any:
        t = time.monotonic()
        try:
            return fn()
        except iqlib.Bad as exc:
            raise Fail(f"{name}: {exc}") from None
        finally:
            stop_candidate()
            report.setdefault("seconds", {})[name] = round(time.monotonic() - t)
            say(f"{name}: {report['seconds'][name]} s")

    report["matmul"] = part("matmul", lambda: iqlib.check_matmul(orig, cand, str(weights), seed + 1, log=say))
    peaks = [iqlib.peak_gmacs(str(peak_bin), cpus)]
    scores: dict[str, float] = {}
    for c in spec["cases"]:
        info = iqlib.model_info(models[c["model"]], str(ORIG / "gguf-py"))
        ceil = iqlib.CEIL_FRACTION * peaks[0] * 1e9 / info["macs_per_token"]
        r = part(f"case {c['model']}", lambda: iqlib.bench_model(orig, cand, models[c["model"]], info, ceil, seed + 7, log=say))
        r["types"] = info["types"]
        report.setdefault("cases", []).append({"model": c["model"], **r})
        say(f"case {c['model']}: {json.dumps(r)}")
        scores[c["rubric"]] = r["score"]
    peaks.append(iqlib.peak_gmacs(str(peak_bin), cpus))
    report["peak_gmac_per_s"] = [round(p, 1) for p in peaks]
    if abs(peaks[0] / peaks[1] - 1.0) > 0.1:
        say(f"warning: the CPU peak moved during the grading: {report['peak_gmac_per_s']}")
    report["verifier_seconds"] = round(time.monotonic() - t0, 1)
    return sum(scores.values()) / len(scores), scores


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--log-dir", default="/logs/verifier")
    parser.add_argument("--agent-user", default="agent")
    args = parser.parse_args()

    log_dir = Path(args.log_dir)
    report: dict[str, Any] = {"reward": 0.0, "errors": []}
    reward = 0.0
    rubric: dict[str, Any] | None = None
    try:
        agent_uid = pwd.getpwnam(args.agent_user).pw_uid
        report["cleanup_start"] = verifier_lib.terminate_agent_processes(agent_uid, max_rounds=200)
        verifier_lib.sanitize_verifier_log_dir(log_dir)
        float_reward.write_float_reward_atomic(log_dir / "reward.txt", 0.0)
        stop_candidate()
        for top in TMP_DIRS:
            subprocess.run(["find", str(top), "-xdev", "-mindepth", "1", "-maxdepth", "1", "-uid", str(agent_uid), "-exec", "rm", "-rf", "{}", "+"],
                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=False)
        global WORK
        WORK = Path(tempfile.mkdtemp(prefix="iq-grade-", dir="/var/tmp"))
        os.chmod(WORK, 0o755)
        (WORK / "logs").mkdir(mode=0o700)
        try:
            reward, scores = grade(report)
            rubric = {k: round(v, 6) for k, v in scores.items()}
        except Fail as exc:
            report["failure"] = str(exc)[:4000]
            say(f"score 0: {str(exc)[:1500]}")
    except Exception:
        reward = 0.0
        report["errors"].append(traceback.format_exc()[-4000:])
        say("verifier error: " + traceback.format_exc()[-1500:])
    finally:
        try:
            stop_candidate()
        except Exception:
            report["errors"].append("cleanup failed")
        report["reward"] = round(reward, 6)
        report["log"] = LOG
        try:
            tmp = log_dir / ".report.json.tmp"
            tmp.write_text(json.dumps(report, indent=1, default=str) + "\n")
            os.chmod(tmp, 0o644)
            os.replace(tmp, log_dir / "report.json")
        except Exception:
            pass
        float_reward.write_float_reward_atomic(log_dir / "reward.txt", reward, rubric=rubric)
    print(f"FINAL REWARD: {reward:.6f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
