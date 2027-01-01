#!/usr/bin/env python3
"""Trusted root-side grader for llama-cpp-target-size-quant-quality.

The candidate source is snapshotted into a root-owned read-only tree, built and run as uid 65534 with
nothing kept between runs except the files the grader hands over. Everything that decides the reward
(sizes, tensor layout, the loss with the ORIGINAL llama-perplexity, timing and memory) is measured here.

Reward: 0 if any hard-gate rule fails, otherwise the mean of the hidden case scores. A case scores
log(kl_now / loss) / log(kl_now / kl_full), limited to [0, 1], and 0 if the loss is not at least 1 % below
kl_now or if it breaks a limit (size, layout, loading, time, memory). The time limit is scaled by a short run of
the original tools, and a CPU probe before and after each model's candidate runs measures the baseline drift:
if the machine got slower in between, the limit grows by as much.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import pwd
import random
import re
import shutil
import stat
import subprocess
import sys
import tempfile
import threading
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
ASSETS = Path("/opt/verifier-assets")
PUBLIC_MODEL = Path("/models/qwen3-0.6b.gguf")
CALIB = Path("/bench/calib.txt")
WORK = Path("/var/tmp/quant-grade")  # replaced in main() by a fresh private directory
NOBODY = 65534
THREADS = "8"
HEADER_ROOM = 16384
GATE_TIMEOUT = 2400
PROBE_ROUNDS, PROBE_ITERS = 9, 200_000  # CPU probe before and after each model's candidate runs
BUILD_TARGETS = ["llama-imatrix", "llama-quantize", "test-quantize-fns", "test-quantize-target"]
TEST_TARGETS = ["test-quantize-fns", "test-quantize-target"]
TMP_DIRS = (Path("/tmp"), Path("/var/tmp"), Path("/dev/shm"))

LOG: list[str] = []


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


# ----------------------------------------------------------------------------------------------
# process control
# ----------------------------------------------------------------------------------------------

def uid_rss_mb(uid: int) -> int:
    """Private resident memory (RssAnon + RssShmem) of all processes of uid, in MB."""
    total = 0
    for entry in os.scandir("/proc"):
        if not entry.name.isdigit():
            continue
        try:
            text = open(f"/proc/{entry.name}/status").read()
        except OSError:
            continue
        m = re.search(r"^Uid:\s+(\d+)", text, re.M)
        if not m or int(m[1]) != uid:
            continue
        total += sum(int(x) for x in re.findall(r"^Rss(?:Anon|Shmem):\s+(\d+)", text, re.M))
    return total // 1024


def remove_uid_files(uid: int) -> None:
    """Delete top-level entries owned by uid in the shared temporary directories (no symlink following)."""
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


def run(cmd: list[str], log: Path, *, cwd: Path, candidate: bool, timeout: float, lib: Path) -> dict[str, Any]:
    """Run a command; candidate commands run as uid 65534. Returns rc, wall seconds and peak private MB."""
    env = {"PATH": "/usr/local/bin:/usr/bin:/bin", "LANG": "C.UTF-8", "LD_LIBRARY_PATH": str(lib),
           "HOME": str(cwd), "TMPDIR": str(cwd)}
    kwargs: dict[str, Any] = {}
    if candidate:
        kwargs = dict(user=NOBODY, group=NOBODY, extra_groups=[], umask=0o022)
    peak = [0]
    done = threading.Event()
    with open(log, "wb") as out:
        start = time.monotonic()
        proc = subprocess.Popen(cmd, cwd=cwd, env=env, stdin=subprocess.DEVNULL, stdout=out,
                                stderr=subprocess.STDOUT, start_new_session=True, **kwargs)

        def watch() -> None:
            while not done.is_set():
                if candidate:
                    peak[0] = max(peak[0], uid_rss_mb(NOBODY))
                done.wait(0.1)

        watcher = threading.Thread(target=watch, daemon=True)
        watcher.start()
        try:
            rc: Any = proc.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            rc = "timeout"
            try:
                os.killpg(proc.pid, 9)
            except OSError:
                pass
            proc.wait()
        seconds = time.monotonic() - start
        done.set()
        watcher.join()
    if candidate:
        stop_candidate()
    return {"rc": rc, "seconds": round(seconds, 2), "peak_mb": peak[0]}


def cpu_probe() -> float:
    """Median seconds of a fixed single-thread integer loop, run as root while no candidate process is alive."""
    times = []
    x = 1
    for _ in range(PROBE_ROUNDS):
        t0 = time.perf_counter()
        for i in range(PROBE_ITERS):
            x = (x * 1103515245 + i) & 0xFFFFFFFF
        times.append(time.perf_counter() - t0)
    if x == 0:
        raise RuntimeError("cpu probe sanity check failed")
    return sorted(times)[len(times) // 2]


def tail(log: Path, n: int = 1500) -> str:
    try:
        return log.read_bytes()[-n:].decode("utf-8", "replace")
    except OSError:
        return ""


def candidate_dir(name: str) -> Path:
    d = WORK / "runs" / name
    d.mkdir(parents=True)
    os.chown(d, NOBODY, NOBODY)
    os.chmod(d, 0o700)
    return d


def lock_dir(d: Path) -> None:
    """After a candidate run: hand its directory to root so later runs cannot read or reuse it."""
    os.chown(d, 0, 0)
    os.chmod(d, 0o700)


def build_jobs() -> int:
    """Compile jobs for this container: its CPU set, clamped to the cgroup cpu.max quota and to 8."""
    jobs = len(os.sched_getaffinity(0))
    try:
        quota, period = Path("/sys/fs/cgroup/cpu.max").read_text().split()[:2]
        if quota != "max" and int(period) > 0:
            jobs = min(jobs, -(-int(quota) // int(period)))
    except (OSError, ValueError):
        pass
    return max(1, min(jobs, 8))


def take(d: Path, name: str, dst: Path) -> Path:
    """Copy a regular file written by the candidate (no symlinks, no FIFOs) into a root-owned file."""
    dfd = os.open(d, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        fd = os.open(name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=dfd)
    finally:
        os.close(dfd)
    try:
        if not stat.S_ISREG(os.fstat(fd).st_mode):
            raise RuntimeError(f"{name} is not a regular file")
        with open(dst, "wb") as out:
            while True:
                chunk = os.read(fd, 1 << 22)
                if not chunk:
                    break
                out.write(chunk)
    finally:
        os.close(fd)
    os.chmod(dst, 0o644)
    return dst


# ----------------------------------------------------------------------------------------------
# tools
# ----------------------------------------------------------------------------------------------

class Tools:
    def __init__(self, bin_dir: Path, candidate: bool):
        self.bin = bin_dir
        self.candidate = candidate
        self.n = 0

    def __call__(self, name: str, args: list[Any], tag: str, timeout: float = GATE_TIMEOUT) -> tuple[dict[str, Any], Path]:
        self.n += 1
        label = f"{'cand' if self.candidate else 'orig'}-{self.n:03d}-{tag}"
        if self.candidate:
            cwd = candidate_dir(label)
        else:
            cwd = WORK / "orig" / label
            cwd.mkdir(parents=True)
        log = WORK / "logs" / f"{label}.log"
        res = run([str(self.bin / name), *map(str, args)], log, cwd=cwd, candidate=self.candidate,
                  timeout=timeout, lib=self.bin)
        res["log"] = log
        if self.candidate:
            lock_dir(cwd)
        return res, cwd


def check_libraries(bin_dir: Path) -> None:
    """Each tool must load the llama/ggml libraries of its own build."""
    for tool in ("llama-quantize", "llama-imatrix"):
        out = subprocess.run(["ldd", str(bin_dir / tool)], capture_output=True, text=True,
                             env={"PATH": "/usr/bin:/bin", "LD_LIBRARY_PATH": str(bin_dir)}).stdout
        libs = [line.split()[2] for line in out.splitlines() if ("llama" in line or "ggml" in line) and "=>" in line]
        if len(libs) < 3 or not all(x.startswith(str(bin_dir) + "/") for x in libs):
            raise RuntimeError(f"{bin_dir}/{tool}: libraries resolve elsewhere: {libs}")


def gguf_layout(path: Path) -> tuple[dict[str, tuple[int, ...]], dict[str, Any]]:
    """Tensor shapes and metadata (except quantisation bookkeeping), read with the ORIGINAL gguf-py."""
    if str(ORIG / "gguf-py") not in sys.path:
        sys.path.insert(0, str(ORIG / "gguf-py"))
    import numpy as np
    from gguf import GGUFReader

    reader = GGUFReader(str(path))
    # shapes without padding dimensions of size 1 (the writer may store 2 or 4 dimensions)
    tensors = {t.name: tuple(int(x) for x in t.shape if int(x) > 1) for t in reader.tensors}
    fields = {}
    for key, field in reader.fields.items():
        if key.startswith(("quantize.", "GGUF.", "general.file_type", "general.quantization")):
            continue
        parts = b"".join(np.asarray(p).tobytes() for p in field.parts)
        fields[key] = (tuple(field.types), hashlib.sha256(parts).hexdigest())
    return tensors, fields


def same_layout(full: Path, out: Path) -> str | None:
    a, b = gguf_layout(full), gguf_layout(out)
    if a[0] != b[0]:
        diff = sorted(set(a[0].items()) ^ set(b[0].items()))[:6]
        return f"tensors or shapes differ: {diff}"
    missing = [k for k in a[1] if a[1][k] != b[1].get(k)]
    if missing:
        return f"metadata changed: {missing[:6]}"
    return None


# ----------------------------------------------------------------------------------------------
# hard gate
# ----------------------------------------------------------------------------------------------

def hard_gate(cand: Tools, orig: Tools, report: dict[str, Any]) -> bool:
    rng = random.SystemRandom()
    inputs = WORK / "inputs"
    inputs.mkdir(mode=0o755)
    smol = ASSETS / "smollm2-135m.gguf"  # rows of 576: no multiple of 256
    mini = inputs / "mini.gguf"          # four layers of the public model: all rows multiples of 256
    res, _ = orig("llama-quantize", ["--prune-layers", ",".join(str(i) for i in range(4, 28)), PUBLIC_MODEL, mini, "COPY", THREADS], "mini")
    if res["rc"] != 0:
        raise RuntimeError(f"could not build the check model: {tail(res['log'])}")
    os.chmod(mini, 0o644)
    models = {"smol": smol, "mini": mini}
    size = {k: v.stat().st_size for k, v in models.items()}
    checks: dict[str, Any] = {}
    report["gate"] = checks

    def stats(tools: Tools, model: str, threads: str, tag: str, name: str | None = None) -> Path:
        r, d = tools("llama-imatrix", ["-m", models[model], "-f", CALIB, "-c", 512, "--chunks", 6, "-t", threads, "-o", "stats.gguf"], tag)
        if r["rc"] != 0:
            raise GateFailure(f"llama-imatrix on the {model} check model failed: {tail(r['log'], 600)}")
        dst = inputs / (name or f"{tag}.gguf")
        if dst.exists():
            dst.unlink()
        if tools.candidate:
            take_checked(d, "stats.gguf", dst, tag)
        else:
            shutil.copyfile(d / "stats.gguf", dst)
            os.chmod(dst, 0o644)
        return dst

    def quantize(tools: Tools, model: str, im: Path | None, qtype: str, target: int | None, threads: str, tag: str) -> Path:
        args: list[Any] = []
        if im is not None:
            args += ["--imatrix", im]
        if target is not None:
            args += ["--target-size", target]
        r, d = tools("llama-quantize", [*args, models[model], "out.gguf", qtype, threads], tag)
        if r["rc"] != 0:
            raise GateFailure(f"llama-quantize {tag} failed: {tail(r['log'], 600)}")
        dst = WORK / "outputs" / f"{tools.n:03d}-{tag}.gguf"
        if tools.candidate:
            take_checked(d, "out.gguf", dst, tag)
        else:
            shutil.copyfile(d / "out.gguf", dst)
        return dst

    class GateFailure(Exception):
        pass

    def take_checked(d: Path, name: str, dst: Path, tag: str) -> Path:
        try:
            return take(d, name, dst)
        except (OSError, RuntimeError) as exc:
            raise GateFailure(f"{tag}: {name} is not a plain file the candidate wrote: {exc}") from None

    def gate(name: str, fn) -> bool:
        t = time.monotonic()
        try:
            fn()
            checks[name] = True
        except GateFailure as exc:
            checks[name] = f"FAILED {exc}"[:1500]
        say(f"gate '{name}': {checks[name]} ({time.monotonic() - t:.0f} s)")
        return checks[name] is True

    (WORK / "outputs").mkdir(mode=0o700)
    old = {m: stats(orig, m, THREADS, f"{m}-old") for m in models}
    new: dict[str, Path] = {}

    def g_stats() -> None:
        for m in models:
            new[m] = stats(cand, m, THREADS, f"{m}-new", f"{m}.stats.gguf")

    def g_identical() -> None:
        bad = []
        for m, qtype, with_old in (("smol", "Q4_K_M", False), ("mini", "Q8_0", False), ("mini", "Q4_K_M", False),
                                   ("smol", "Q4_K_M", True), ("mini", "Q4_K_M", True), ("mini", "Q2_K", True),
                                   ("mini", "IQ3_XXS", True), ("mini", "Q5_0", True)):
            im = old[m] if with_old else None
            a = quantize(orig, m, im, qtype, None, THREADS, f"fixed-{m}-{qtype}")
            b = quantize(cand, m, im, qtype, None, THREADS, f"fixed-{m}-{qtype}")
            if sha256(a) != sha256(b):
                bad.append((m, qtype, "old statistics" if with_old else "no statistics"))
            a.unlink()
            b.unlink()
        if bad:
            raise GateFailure(f"output differs from the original: {bad}")

    def sized(m: str, im: Path, frac: float, threads: str, tag: str) -> Path:
        n = int(size[m] * frac)
        out = quantize(cand, m, im, "Q4_K_M", n, threads, tag)
        if out.stat().st_size > n + HEADER_ROOM:
            raise GateFailure(f"{tag}: {out.stat().st_size} bytes for a target of {n}")
        problem = same_layout(models[m], out)
        if problem:
            raise GateFailure(f"{tag}: {problem}")
        return out

    def g_old() -> None:
        for m in models:
            sized(m, old[m], 0.27 + rng.uniform(0, 0.005), THREADS, f"old-{m}").unlink()

    det: dict[str, tuple[float, str]] = {}

    def g_layout() -> None:
        for m, frac in (("mini", 0.29), ("smol", 0.255), ("mini", 0.16)):
            frac += rng.uniform(0, 0.005)
            out = sized(m, new[m], frac, THREADS, f"layout-{m}-{frac:.4f}")
            if m not in det:
                det[m] = (frac, sha256(out))
            out.unlink()

    def g_repeat() -> None:
        bad = []
        for m in models:
            frac, digest = det[m]
            # same path as the first statistics file: llama-quantize records the path in the metadata
            new3 = stats(cand, m, "3", f"{m}-new3", f"{m}.stats.gguf")
            out = sized(m, new3, frac, "3", f"repeat-{m}")
            if sha256(out) != digest:
                bad.append(m)
            out.unlink()
        if bad:
            raise GateFailure(f"another run with 3 threads wrote a different file for {bad}")

    def g_merge() -> None:
        r, d = cand("llama-imatrix", ["-m", smol, "--in-file", f"{new['smol']},{new['smol']}", "-o", "merged.gguf"], "merge")
        if r["rc"] != 0:
            raise GateFailure(f"merging statistics failed: {tail(r['log'], 600)}")
        merged = take_checked(d, "merged.gguf", inputs / "merged.gguf", "merge")
        r, _ = cand("llama-imatrix", ["-m", smol, "--show-statistics", "--in-file", new["smol"]], "show")
        if r["rc"] != 0:
            raise GateFailure(f"--show-statistics failed: {tail(r['log'], 600)}")
        sized("smol", merged, 0.26, THREADS, "merged").unlink()

    def g_tests() -> None:
        bad = []
        for t in ("test-quantize-fns", "test-quantize-target"):
            r, _ = cand(t, [], t)
            if r["rc"] != 0:
                bad.append((t, tail(r["log"], 400)))
        if bad:
            raise GateFailure(f"existing tests fail: {bad}")

    ok = gate("statistics are written", g_stats)
    ok = ok and gate("fixed types with old statistics or none give the original bytes", g_identical)
    ok = ok and gate("old statistics files and odd row lengths work with a target size", g_old)
    ok = ok and gate("same tensors, shapes and metadata within the size", g_layout)
    ok = ok and gate("the same file again, also with another number of threads", g_repeat)
    ok = ok and gate("statistics files can still be merged and shown", g_merge)
    ok = ok and gate("existing tests", g_tests)
    return ok


# ----------------------------------------------------------------------------------------------
# scored cases
# ----------------------------------------------------------------------------------------------

def mean_kld(log: Path) -> float | None:
    m = re.search(r"Mean\s+KLD:\s+([-+0-9.eE]+)", tail(log, 20000))
    return float(m[1]) if m else None


def score_cases(cand: Tools, orig: Tools, cases: dict[str, Any], eval_text: Path, report: dict[str, Any]) -> list[float]:
    results: list[dict[str, Any]] = []
    report["cases"] = results
    kld_dir = WORK / "kld"
    kld_dir.mkdir(mode=0o700)
    by_model: dict[str, list[dict[str, Any]]] = {}
    for case in cases["cases"]:
        by_model.setdefault(case["model"], []).append(case)
    kl_chunks = ["--chunks", str(cases["kl_chunks"])] if cases.get("kl_chunks") else []
    scores: list[float] = []
    drift: dict[str, Any] = {}
    report["drift"] = drift
    for model, group in by_model.items():
        full = ASSETS / f"{model}.gguf"
        # reference logits of the full model on the hidden text
        base = kld_dir / f"{model}.kld"
        r, _ = orig("llama-perplexity", ["-m", full, "-f", eval_text, "-c", 512, "-t", THREADS, *kl_chunks, "--kl-divergence-base", base], f"logits-{model}", timeout=3600)
        if r["rc"] != 0:
            raise RuntimeError(f"reference logits failed: {tail(r['log'])}")
        # speed of this machine: the original tools on a short run
        cal = cases["calibration"]
        r1, d1 = orig("llama-imatrix", ["-m", full, "-f", CALIB, "-c", 512, "--chunks", cal["chunks"], "-t", THREADS, "-o", "cal.gguf"], f"cal-stats-{model}", timeout=3600)
        r2, _ = orig("llama-quantize", ["--imatrix", d1 / "cal.gguf", full, "cal-q.gguf", "Q4_K_M", THREADS], f"cal-quant-{model}", timeout=3600)
        if r1["rc"] != 0 or r2["rc"] != 0:
            raise RuntimeError("calibration run of the original tools failed")
        factor = (r1["seconds"] + r2["seconds"]) / cal["seconds"][model]
        say(f"{model}: calibration {r1['seconds'] + r2['seconds']:.1f} s, factor {factor:.3f}")
        # candidate statistics, once per model; a CPU probe brackets the candidate's runs of this model
        limit_max = max(c["seconds"] for c in group) * factor
        probe_pre = cpu_probe()
        rs, ds = cand("llama-imatrix", ["-m", full, "-f", CALIB, "-c", 512, "--chunks", cases["chunks"], "-t", THREADS, "-o", "stats.gguf"], f"stats-{model}", timeout=limit_max * 1.5 + 120)
        stats_file = None
        if rs["rc"] == 0:
            try:
                stats_file = take(ds, "stats.gguf", WORK / "inputs" / f"{model}.stats.gguf")
            except (OSError, RuntimeError):
                stats_file = None
        pending = []
        for case in group:
            limit = case["seconds"] * factor
            res: dict[str, Any] = {"name": case["name"], "factor": round(factor, 4),
                                   "statistics": {k: rs[k] for k in ("rc", "seconds", "peak_mb")}, "problems": []}
            results.append(res)
            kl = None
            if stats_file is None:
                res["problems"].append("statistics failed")
            else:
                rq, dq = cand("llama-quantize", ["--imatrix", stats_file, "--target-size", case["bytes"], full, "out.gguf", "Q4_K_M", THREADS], f"quant-{case['name']}", timeout=max(60.0, limit - rs["seconds"]) + 120)
                res["quantize"] = {k: rq[k] for k in ("rc", "seconds", "peak_mb")}
                out = WORK / "outputs" / f"{case['name']}.gguf"
                if rq["rc"] != 0:
                    res["problems"].append(f"llama-quantize failed: {tail(rq['log'], 400)}")
                else:
                    try:
                        take(dq, "out.gguf", out)
                    except (OSError, RuntimeError) as exc:
                        res["problems"].append(f"no output: {exc}")
                if out.exists():
                    if out.stat().st_size > case["bytes"] + HEADER_ROOM:
                        res["problems"].append(f"size {out.stat().st_size} for {case['bytes']}")
                    problem = same_layout(full, out)
                    if problem:
                        res["problems"].append(problem)
                    rk, _ = orig("llama-perplexity", ["-m", out, "-c", 512, "-t", THREADS, *kl_chunks, "--kl-divergence", "--kl-divergence-base", base], f"kl-{case['name']}", timeout=3600)
                    kl = mean_kld(rk["log"]) if rk["rc"] == 0 else None
                    if kl is None:
                        res["problems"].append("does not load or run in the original llama.cpp")
                    out.unlink()
                seconds = rs["seconds"] + res.get("quantize", {}).get("seconds", 0)
                peak = max(rs["peak_mb"], res.get("quantize", {}).get("peak_mb", 0))
                res["seconds"] = round(seconds, 1)
                res["peak_mb"] = peak
                if peak > cases["memory_mb"]:
                    res["problems"].append(f"too much memory: {peak} MB")
            res["loss"] = kl
            pending.append((case, res, kl))
        base.unlink()
        # if the machine got slower during the candidate's runs, the limits grow by as much (never shrink)
        probe_post = cpu_probe()
        baseline_drift = abs(probe_pre / probe_post - 1.0)
        slowdown = max(1.0, probe_post / probe_pre)
        drift[model] = {"probe_pre_s": round(probe_pre, 5), "probe_post_s": round(probe_post, 5), "baseline_drift": round(baseline_drift, 4)}
        say(f"{model}: cpu probe {probe_pre * 1e3:.1f} ms before the candidate's runs, {probe_post * 1e3:.1f} ms after (drift {baseline_drift:.3f})")
        for case, res, kl in pending:
            limit = case["seconds"] * factor * slowdown
            res["limit_seconds"] = round(limit, 1)
            if "seconds" in res and res["seconds"] > limit:
                res["problems"].append(f"too slow: {res['seconds']:.0f} s for a limit of {limit:.0f} s")
            value = 0.0
            if not res["problems"] and kl is not None and kl > 0 and kl < 0.99 * case["kl_now"]:
                value = math.log(case["kl_now"] / kl) / math.log(case["kl_now"] / case["kl_full"])
                value = max(0.0, min(1.0, value))
            res["score"] = round(value, 6)
            scores.append(value)
            say(f"case {case['name']}: loss {kl} (now {case['kl_now']}, full {case['kl_full']}) "
                f"time {res.get('seconds')} s of {limit:.0f} s, memory {res.get('peak_mb')} MB -> {value:.4f} {res['problems']}")
    return scores


# ----------------------------------------------------------------------------------------------
# build
# ----------------------------------------------------------------------------------------------

def remove_snapshot_entry(path: Path) -> None:
    """Delete a file or directory of the read-only snapshot."""
    if path.is_dir() and not path.is_symlink():
        for root, _, _ in os.walk(path):
            os.chmod(root, 0o755)
        shutil.rmtree(path)
    elif os.path.lexists(path):
        path.unlink()


def ninja_query(build: Path, target: str, logs: Path) -> list[str]:
    """Explicit inputs of the build edge that makes `target`, read from the candidate's build.ninja."""
    log = logs / f"query-{target.replace('/', '_')}.log"
    r = run(["ninja", "-C", str(build), "-t", "query", target], log, cwd=build, candidate=True, timeout=120, lib=build)
    if r["rc"] != 0:
        raise BuildFailure(f"no build rule for {target}: {tail(log, 400)}")
    inputs, in_edge = [], False
    for line in log.read_text(errors="replace").splitlines():
        if line.startswith("  input:"):
            in_edge = True
        elif line.startswith("  outputs:"):
            in_edge = False
        elif in_edge and line.startswith("    ") and not line.strip().startswith("|"):
            inputs.append(line.strip())
    return inputs


def ninja_command(build: Path, target: str, logs: Path) -> str:
    log = logs / f"command-{target.replace('/', '_')}.log"
    r = run(["ninja", "-C", str(build), "-t", "commands", target], log, cwd=build, candidate=True, timeout=120, lib=build)
    lines = log.read_text(errors="replace").splitlines()
    if r["rc"] != 0 or not lines:
        raise BuildFailure(f"no build command for {target}: {tail(log, 400)}")
    return lines[-1]


def check_test_targets(build: Path, src: Path) -> None:
    """The two existing tests must be the original programs: each is linked from one object, compiled
    by the plain compiler from the original source. Only the libraries they load come from the candidate."""
    logs = WORK / "logs"
    for t in TEST_TARGETS:
        obj = f"tests/CMakeFiles/{t}.dir/{t}.cpp.o"
        source = str(src / "tests" / f"{t}.cpp")
        compile_cmd = ninja_command(build, obj, logs).split()
        link_cmd = ninja_command(build, f"bin/{t}", logs)
        problems = []
        if ninja_query(build, f"bin/{t}", logs) != [obj]:
            problems.append("linked from other objects")
        if ninja_query(build, obj, logs) != [source]:
            problems.append("compiled from another source")
        if compile_cmd[:1] != ["/usr/bin/c++"] or compile_cmd[-2:] != ["-c", source] \
                or any(x in ("-include", "-imacros") or x.startswith(("-include", "-imacros")) for x in compile_cmd):
            problems.append("compiled with another command")
        if not link_cmd.startswith(": && /usr/bin/c++ "):
            problems.append("linked with another command")
        if problems:
            raise BuildFailure(f"{t} is not the original test: {', '.join(problems)}")


def tree_digest(root: Path) -> str:
    """SHA-256 over the relative path and content of every file of a snapshot."""
    h = hashlib.sha256()
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames.sort()
        for name in sorted(filenames):
            path = Path(dirpath) / name
            h.update(str(path.relative_to(root)).encode() + b"\0" + bytes.fromhex(sha256(path)) + b"\n")
    return h.hexdigest()


def snapshot(report: dict[str, Any]) -> Path:
    src = WORK / "src"
    # the agent's own build output is not part of the submission
    copy = verifier_lib.copy_tree_nofollow(REPO, src, ignore_names=(".git", "__pycache__", ".pytest_cache", "build"))
    report["snapshot"] = {"files": copy["files_copied"], "rejected": copy["rejected_entries"][:20]}
    # the existing tests, with their build rules and helpers, are the original ones
    os.chmod(src, 0o755)
    remove_snapshot_entry(src / "tests")
    verifier_lib.copy_tree_nofollow(ORIG / "tests", src / "tests", strict=True)
    os.chmod(src, 0o555)
    return src


def build_candidate(src: Path, report: dict[str, Any]) -> Path:
    build = WORK / "build"
    build.mkdir()
    os.chown(build, NOBODY, NOBODY)
    flags = (ORIG / "cmake-flags.txt").read_text().split()
    log = WORK / "logs" / "build.log"
    cmake_log = WORK / "logs" / "cmake.log"
    env_lib = build / "bin"
    r = run(["cmake", "-S", str(src), "-B", str(build), *flags], cmake_log, cwd=build, candidate=True, timeout=900, lib=env_lib)
    if r["rc"] != 0:
        raise BuildFailure(f"cmake failed: {tail(cmake_log)}")
    r = run(["ninja", "-C", str(build), "-j", str(build_jobs()), *BUILD_TARGETS], log, cwd=build, candidate=True, timeout=3000, lib=env_lib)
    report["build_seconds"] = r["seconds"]
    if r["rc"] != 0:
        raise BuildFailure(f"build failed: {tail(log)}")
    check_test_targets(build, src)
    # freeze the build: later runs cannot change their own binaries
    for root, dirs, files in os.walk(build):
        for name in dirs + files:
            os.lchown(os.path.join(root, name), 0, 0)
        os.lchown(root, 0, 0)
    subprocess.run(["chmod", "-R", "go-w,a+rX", str(build)], check=True)
    check_libraries(build / "bin")
    return build / "bin"


class BuildFailure(Exception):
    pass


# ----------------------------------------------------------------------------------------------

def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--log-dir", default="/logs/verifier")
    parser.add_argument("--agent-user", default="agent")
    parser.add_argument("--cases", default=str(THIS_DIR / "cases.json"))
    parser.add_argument("--eval-text", default=str(THIS_DIR / "eval.txt"))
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

        cases = json.loads(Path(args.cases).read_text())
        if sha256(CALIB) != cases["calib_sha256"]:
            raise RuntimeError("calibration text changed")
        global WORK
        WORK = Path(tempfile.mkdtemp(prefix="quant-grade-", dir="/var/tmp"))
        os.chmod(WORK, 0o755)
        eval_text = WORK / "eval.txt"
        (WORK / "logs").mkdir(mode=0o700)
        (WORK / "orig").mkdir(mode=0o700)
        (WORK / "runs").mkdir(mode=0o711)
        shutil.copyfile(args.eval_text, eval_text)
        os.chmod(eval_text, 0o600)
        # the agent is gone: the candidate (uid 65534) may now read the check models
        os.chmod(ASSETS, 0o755)
        for p in ASSETS.iterdir():
            os.chmod(p, 0o644)
        check_libraries(ORIG_BIN)

        t0 = time.monotonic()
        src = snapshot(report)
        report["source_sha256"] = tree_digest(src)
        if report["source_sha256"] == cases["base_source_sha256"]:
            # the pinned upstream source, unchanged: it reaches kl_now on every case, inside the dead zone
            say("the source is the unchanged upstream source: every case scores 0")
            rubric = {f"case{i + 1}": 0.0 for i in range(len(cases["cases"]))}
            raise SystemExit(0)
        try:
            cand_bin = build_candidate(src, report)
        except BuildFailure as exc:
            report["gate"] = {"build": f"FAILED {exc}"[:3000]}
            say(f"build failed: {str(exc)[-800:]}")
            raise SystemExit(0)
        say(f"built the candidate in {report.get('build_seconds')} s")
        cand = Tools(cand_bin, candidate=True)
        orig = Tools(ORIG_BIN, candidate=False)
        if hard_gate(cand, orig, report):
            scores = score_cases(cand, orig, cases, eval_text, report)
            reward = sum(scores) / len(scores)
            rubric = {f"case{i + 1}": round(s, 6) for i, s in enumerate(scores)}
        report["verifier_seconds"] = round(time.monotonic() - t0, 1)
    except SystemExit:
        pass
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
