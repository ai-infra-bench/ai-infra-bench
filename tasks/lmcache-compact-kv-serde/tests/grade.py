#!/usr/bin/env python3
"""Trusted root-side grader for lmcache-compact-kv-serde.

The candidate's `lmcache/` package (Python and data files only) is put into a root-owned copy of the original tree,
with the original native extensions and the original tests. Candidate code runs only as uid 65534, in worker processes
(cand.py) that get one object or payload per request over a pipe and answer with bytes; between steps every process and
file of that uid is removed, and no worker can read the model, the original caches or the payloads. Everything that
decides the reward is computed here: the behaviour checks compare what the workers return (contract.py), the times are
taken from outside around each request of the scored runs, and the original caches, the errors and the continuations
come from the model (kv_ref.py), never from candidate code.

Reward: 0 if a behaviour check, the existing tests, storing or loading fails, otherwise
  log(ratio / excess / YARD_RATIO) / log(CEIL / YARD_RATIO), limited to [0, 1],
where ratio = raw bytes / payload bytes over the hidden documents and excess = max(1, distance / yardstick); it is
0 if excess > 1.5, a token's relative RMS error > 0.7, the added files > 8 MiB, or the mean store or load time per
object of the scored runs exceeds its limit scaled by this machine's speed. The speed is measured before the timed
runs (t_ref_pre) and again after each of them (t_ref_mid, t_ref_post), with no candidate process alive; the limits use the
slowest of these runs, so a baseline drift during grading can only loosen them, and the drift is reported.
"""

from __future__ import annotations

import argparse
import contextlib
import fcntl
import json
import math
import os
from pathlib import Path
import random
import shutil
import stat
import struct
import subprocess
import sys
import tempfile
import threading
import time
import traceback
from typing import Any
import zlib

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

import contract  # noqa: E402
import float_reward  # noqa: E402
import verifier_lib  # noqa: E402

REPO = Path("/workspace/lmcache")
ORIG = Path("/opt/lmcache-orig")
MODEL_DIR = Path("/model")
NOBODY = 65534
PY = "/usr/local/bin/python3"
CHUNK = 256
CEIL, YARD_RATIO = 80.0, 2.723  # full mark: 80 times smaller; turboquant_4bit_nc: 2.723 times
YARD_GPU, GPU = 0.03562, 1.07  # turboquant's mean distance on the hidden documents, measured in BF16 on a GPU, and the GPU/CPU factor
MAX_EXCESS, MAX_ERR, MAX_ADDED = 1.5, 0.7, 8 * 2**20
MAX_STORE, MAX_LOAD = 0.6, 0.2  # seconds per object with 8 threads, one object at a time, on the reference machine
CAL_SECONDS = 0.088  # median of calib.py on the reference machine: 8 hardware threads (4 performance cores) of an Intel Core i5-13600K
WARMUP = 2  # the first requests of each worker are left out of its times (imports, compilation)
MAX_ANSWER = 1 << 29
TEST_PATHS = ["tests/v1/distributed/serde", "tests/v1/distributed/l2_adapters/fs", "tests/v1/distributed/l2_adapters/test_fs_integrity.py",
              "tests/v1/distributed/l2_adapters/test_serde_wrapper.py", "tests/v1/distributed/l2_adapters/mock"]
CLEAN_TOPS = ("/", "/tmp", "/var/tmp", "/dev/shm", "/run", "/run/lock")
WORK = Path("/var/tmp")  # replaced in main() by a fresh private directory
LOG: list[str] = []


def say(msg: str) -> None:
    line = f"[{time.strftime('%H:%M:%S')}] {msg}"
    LOG.append(line)
    print(line, flush=True)


# ----------------------------------------------------------------------------------------------
# process control
# ----------------------------------------------------------------------------------------------

def purge(uid: int) -> None:
    """Stop every process of uid and delete everything it owns: files anywhere and System V IPC objects."""
    verifier_lib.terminate_agent_processes(uid, max_rounds=200)
    for top in CLEAN_TOPS:
        subprocess.run(["find", top, "-xdev", "-depth", "-uid", str(uid), "-delete"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=False)
    for kind, flag in (("shm", "-m"), ("sem", "-s"), ("msg", "-q")):
        try:
            rows = Path(f"/proc/sysvipc/{kind}").read_text().splitlines()[1:]
        except OSError:
            continue
        for row in rows:
            f = row.split()
            # key id perms ... uid is the 8th field for shm and msg, the 5th for sem
            uid_field = f[4] if kind == "sem" else f[7]
            if uid_field == str(uid):
                subprocess.run(["ipcrm", flag, f[1]], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=False)


def uid_rss_mb(uid: int) -> int:
    total = 0
    for entry in os.scandir("/proc"):
        if not entry.name.isdigit():
            continue
        try:
            text = open(f"/proc/{entry.name}/status").read()
        except OSError:
            continue
        uid_line = next((x for x in text.splitlines() if x.startswith("Uid:")), "")
        if not uid_line or uid_line.split()[1] != str(uid):
            continue
        for x in text.splitlines():
            if x.startswith(("RssAnon:", "RssShmem:")):
                total += int(x.split()[1])
    return total // 1024


def environment(cwd: Path, extra_env: dict[str, str] | None = None) -> dict[str, str]:
    return {"PATH": "/usr/local/bin:/usr/bin:/bin", "LANG": "C.UTF-8", "HOME": str(cwd), "TMPDIR": str(cwd),
            "PYTHONDONTWRITEBYTECODE": "1", "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1", "NO_GPU_EXT": "1",
            "NUMBA_CACHE_DIR": str(cwd / "numba-cache"), **(extra_env or {})}


AS_NOBODY: dict[str, Any] = dict(user=NOBODY, group=NOBODY, extra_groups=[], umask=0o022)


def run(cmd: list[str], log: Path, *, cwd: Path, candidate: bool, timeout: float, extra_env: dict[str, str] | None = None) -> dict[str, Any]:
    env = environment(cwd, extra_env)
    kwargs: dict[str, Any] = AS_NOBODY if candidate else {}
    peak, done = [0], threading.Event()
    with open(log, "wb") as out:
        start = time.monotonic()
        proc = subprocess.Popen(cmd, cwd=cwd, env=env, stdin=subprocess.DEVNULL, stdout=out, stderr=subprocess.STDOUT, start_new_session=True, **kwargs)

        def watch() -> None:
            while not done.is_set():
                if candidate:
                    peak[0] = max(peak[0], uid_rss_mb(NOBODY))
                done.wait(0.2)

        w = threading.Thread(target=watch, daemon=True)
        w.start()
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
        w.join()
    if candidate:
        verifier_lib.terminate_agent_processes(NOBODY, max_rounds=200)
    return {"rc": rc, "seconds": round(seconds, 3), "peak_mb": peak[0]}


class WorkerDied(Exception):
    pass


class Worker:
    """cand.py serve as nobody in a fresh directory: one request at a time over a pipe, each timed from here."""

    def __init__(self, name: str, tree: Path, bindir: Path, logs: Path) -> None:
        self.name, self.log, self.dir = name, logs / f"{name}.log", run_dir(name)
        self.requests, self.killed, self.closed = 0, False, False
        self.out = open(self.log, "wb")
        self.start = time.monotonic()
        self.proc = subprocess.Popen([PY, "-I", str(bindir / "cand.py"), str(tree), "serve"], cwd=self.dir, env=environment(self.dir),
                                     stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=self.out, start_new_session=True, **AS_NOBODY)
        for f in (self.proc.stdin, self.proc.stdout):
            try:
                fcntl.fcntl(f.fileno(), 1031, 1 << 22)  # F_SETPIPE_SZ: fewer, larger copies
            except OSError:
                pass
        self.peak, self.done = 0, threading.Event()
        self.watcher = threading.Thread(target=self._watch, daemon=True)
        self.watcher.start()

    def _watch(self) -> None:
        while not self.done.is_set():
            self.peak = max(self.peak, uid_rss_mb(NOBODY))
            self.done.wait(0.2)

    def kill(self) -> None:
        self.killed = True
        try:
            os.killpg(self.proc.pid, 9)
        except OSError:
            pass
        verifier_lib.terminate_agent_processes(NOBODY, max_rounds=200)  # also whatever left its process group

    def _read(self, n: int) -> bytes:
        b = self.proc.stdout.read(n)
        if b is None or len(b) != n:
            raise EOFError("the worker closed its channel")
        return b

    def request(self, header: dict[str, Any], body: bytes = b"", timeout: float = 600.0) -> tuple[dict[str, Any], bytes, float]:
        """Send one request and wait for its answer; returns the answer's header and body and the seconds in between."""
        data = json.dumps(dict(header, body=len(body))).encode()
        timer = threading.Timer(timeout, self.kill)
        timer.start()
        t0 = time.monotonic()
        try:
            self.proc.stdin.write(struct.pack("<I", len(data)) + data)
            self.proc.stdin.write(body)
            self.proc.stdin.flush()
            (n,) = struct.unpack("<I", self._read(4))
            if n > 1 << 20:
                raise ValueError(f"answer header of {n} bytes")
            h = json.loads(self._read(n))
            m = h.get("body") if isinstance(h, dict) else None
            if not isinstance(m, int) or not 0 <= m <= MAX_ANSWER:
                raise ValueError("bad answer header")
            b = self._read(m)
        except (OSError, ValueError, EOFError, struct.error) as exc:
            seconds = time.monotonic() - t0
            timer.cancel()
            self.kill()
            why = f"no answer within {timeout:.0f} s" if self.killed and seconds >= timeout - 1 else repr(exc)[:200]
            raise WorkerDied(f"{self.name}: request {self.requests} ({header.get('op')}): {why}; {tail(self.log, 800)}") from None
        seconds = time.monotonic() - t0
        timer.cancel()
        self.requests += 1
        return h, b, seconds

    def close(self) -> None:
        """End the worker, stop every process of nobody and give the directory to root (its files stay until purge)."""
        if self.closed:
            return
        self.closed = True
        try:
            data = json.dumps({"op": "end", "body": 0}).encode()
            self.proc.stdin.write(struct.pack("<I", len(data)) + data)
            self.proc.stdin.close()
        except OSError:
            pass
        try:
            self.proc.wait(timeout=60)
        except subprocess.TimeoutExpired:
            pass
        self.kill()
        self.proc.wait()
        with contextlib.suppress(OSError):
            self.proc.stdout.close()
        self.done.set()
        self.watcher.join()
        verifier_lib.terminate_agent_processes(NOBODY, max_rounds=200)
        self.out.close()
        os.chown(self.dir, 0, 0)
        os.chmod(self.dir, 0o700)
        say(f"{self.name}: {self.requests} requests in {time.monotonic() - self.start:.1f} s, rc {self.proc.returncode}, peak {self.peak} MB")


def grab(d: Path, limit: int = 1 << 30) -> tuple[list[str], dict[str, bytes]]:
    """The directories and regular files under d, read as root without following links; links and other entries are left out."""
    dirs: list[str] = []
    files: dict[str, bytes] = {}
    total = 0
    for top, dnames, fnames in os.walk(d, followlinks=False):
        rel = os.path.relpath(top, d)
        for n in dnames:
            if not os.path.islink(os.path.join(top, n)):
                dirs.append(os.path.normpath(os.path.join(rel, n)))
        for n in fnames:
            try:
                fd = os.open(os.path.join(top, n), os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
            except OSError:
                continue
            try:
                st = os.fstat(fd)
                if not stat.S_ISREG(st.st_mode):
                    continue
                total += st.st_size
                if total > limit:
                    raise Fail(f"more than {limit} bytes of files under {d}")
                chunks = []
                while chunk := os.read(fd, 1 << 22):
                    chunks.append(chunk)
                files[os.path.normpath(os.path.join(rel, n))] = b"".join(chunks)
            finally:
                os.close(fd)
    return dirs, files


def plant(d: Path, tree: tuple[list[str], dict[str, bytes]]) -> None:
    """Write directories and files (from grab) under d, owned by nobody."""
    dirs, files = tree
    for rel in dirs:
        (d / rel).mkdir(parents=True, exist_ok=True)
    for rel, data in files.items():
        (d / rel).parent.mkdir(parents=True, exist_ok=True)
        (d / rel).write_bytes(data)
    subprocess.run(["chown", "-R", "-h", f"{NOBODY}:{NOBODY}", str(d)], check=True)


def junit_outcomes(path: Path) -> dict[str, str]:
    """Outcome of every test case in a JUnit XML report: passed, skipped, failure or error (the worst one if repeated)."""
    import xml.etree.ElementTree as ET

    text = path.read_bytes()
    if len(text) > 32 << 20 or b"<!DOCTYPE" in text or b"<!ENTITY" in text:
        raise ValueError("unexpected JUnit report")
    rank = {"passed": 0, "skipped": 1, "failure": 2, "error": 3}
    out: dict[str, str] = {}
    for tc in ET.fromstring(text).iter("testcase"):
        tags = {c.tag for c in tc}
        o = next((t for t in ("error", "failure", "skipped") if t in tags), "passed")
        tid = f"{tc.get('classname')}::{tc.get('name')}"
        if rank[o] >= rank[out.get(tid, "passed")]:
            out[tid] = o
    return out


def tail(log: Path, n: int = 1500) -> str:
    try:
        return log.read_bytes()[-n:].decode("utf-8", "replace")
    except OSError:
        return ""


def run_dir(name: str) -> Path:
    d = WORK / "runs" / name
    d.mkdir(parents=True)
    os.chown(d, NOBODY, NOBODY)
    os.chmod(d, 0o700)
    return d


def take(d: Path, name: str, dst: Path, size: int | None = None) -> int:
    """Copy a regular file written by the candidate into a root-owned file without following links; returns its size."""
    dfd = os.open(d, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        fd = os.open(name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=dfd)
    finally:
        os.close(dfd)
    n = 0
    try:
        if not stat.S_ISREG(os.fstat(fd).st_mode):
            raise RuntimeError(f"{name} is not a regular file")
        with open(dst, "wb") as out:
            while chunk := os.read(fd, 1 << 22):
                out.write(chunk)
                n += len(chunk)
    finally:
        os.close(fd)
    if size is not None and n != size:
        raise RuntimeError(f"{name}: {n} bytes, expected {size}")
    os.chmod(dst, 0o644)
    return n


# ----------------------------------------------------------------------------------------------
# candidate tree
# ----------------------------------------------------------------------------------------------

def package_bytes(root: Path) -> int:
    return sum(p.stat().st_size for p in root.rglob("*") if p.is_file() and not p.is_symlink()
               and not p.name.endswith((".so", ".pyc")) and "__pycache__" not in p.parts)


def snapshot(report: dict[str, Any]) -> Path:
    """Original tree (tests, native extensions, everything outside lmcache/) + the candidate's lmcache/ without compiled code."""
    tree = WORK / "tree"
    shutil.copytree(ORIG, tree, symlinks=True)
    shutil.rmtree(tree / "lmcache")
    stage = WORK / "stage"
    info = verifier_lib.copy_tree_nofollow(REPO / "lmcache", stage)
    dropped = [r["path"] for r in info.get("rejected", [])]
    for p in sorted(stage.rglob("*"), reverse=True):
        if p.is_file():
            os.chmod(p.parent, 0o755)
            with open(p, "rb") as f:
                head = f.read(4)
            if p.suffix in (".so", ".pyc") or head == b"\x7fELF":
                p.unlink()
                dropped.append(str(p.relative_to(stage)))
    shutil.copytree(stage, tree / "lmcache")
    for so in (ORIG / "lmcache").glob("*.so"):
        shutil.copy2(so, tree / "lmcache" / so.name)
    for root, dirs, files in os.walk(tree):
        for n in dirs:
            os.chmod(os.path.join(root, n), 0o755)
        for n in files:
            path = os.path.join(root, n)
            if not os.path.islink(path):
                os.chmod(path, 0o755 if os.access(path, os.X_OK) else 0o644)
    subprocess.run(["chown", "-R", "-h", "root:root", str(tree)], check=True)
    os.chmod(tree, 0o755)
    report["dropped_files"] = dropped[:50]
    report["added_bytes"] = package_bytes(tree / "lmcache") - package_bytes(ORIG / "lmcache")
    say(f"snapshot: {report['added_bytes']} bytes added under lmcache/, dropped {len(dropped)} entries {dropped[:5]}")
    return tree


# ----------------------------------------------------------------------------------------------
# grading
# ----------------------------------------------------------------------------------------------

class Fail(Exception):
    pass


def token_error(orig: Path, loaded: Path, tokens: int) -> float:
    """Largest relative RMS error of a token's keys or values (as kv_ref.py computes it)."""
    import numpy as np

    def f32(p: Path) -> Any:
        return (np.fromfile(p, dtype=np.uint16).astype(np.uint32) << 16).view(np.float32).reshape(2, 28, tokens, 256).astype(np.float64)

    x, y = f32(orig), f32(loaded)
    with np.errstate(all="ignore"):
        e = np.sqrt(((y - x) ** 2).sum((1, 3)) / (x**2).sum((1, 3)))
    return float(np.nan_to_num(e, nan=9e9, posinf=9e9).max())


def grade(report: dict[str, Any], docs_path: Path, docs: list[dict[str, Any]]) -> float:
    import numpy as np

    bindir = WORK / "bin"
    bindir.mkdir(mode=0o755)
    for name in ("cand.py", "kv_ref.py", "calib.py"):
        shutil.copy2(THIS_DIR / name, bindir / name)
        os.chmod(bindir / name, 0o644)
    logs = WORK / "logs"
    logs.mkdir(mode=0o700)
    tree = snapshot(report)
    if report["added_bytes"] > MAX_ADDED:
        raise Fail(f"the files added under lmcache/ take {report['added_bytes']} bytes, more than 8 MiB")
    objdir = WORK / "objects"  # original caches: root only, never readable by a worker
    objdir.mkdir(mode=0o700)

    @contextlib.contextmanager
    def worker(name: str) -> Any:
        w = Worker(name, tree, bindir, logs)
        try:
            yield w
        except WorkerDied as exc:
            raise Fail(str(exc)) from None
        finally:
            w.close()
            purge(NOBODY)

    def fresh(name: str) -> Path:
        d = WORK / name
        if d.exists():
            shutil.rmtree(d)
        d.mkdir(mode=0o700)
        os.chown(d, NOBODY, NOBODY)
        return d

    def ref(name: str, args: list[str], timeout: float) -> None:
        r = run([PY, "-I", str(bindir / "kv_ref.py"), *args], logs / f"{name}.log", cwd=WORK, candidate=False, timeout=timeout)
        say(f"{name}: rc {r['rc']} in {r['seconds']:.1f} s")
        if r["rc"] != 0:
            raise RuntimeError(f"{name} failed: {tail(logs / f'{name}.log')}")

    def doc_key(i: int, c: int) -> dict[str, Any]:
        return {"hash": (zlib.crc32(f"hidden/{i}/{c}".encode()).to_bytes(4, "big") * 8).hex(), "model": contract.MODEL, "rank": 0}

    def scored(name: str, ids: list[int]) -> tuple[Path, int, list[float], list[float]]:
        """Store every chunk of the documents in one worker and load them in a fresh one that gets only the payloads, one
        object per request; returns the loaded caches, the payload bytes and the seconds of each request after the warm-up."""
        pdir = WORK / f"payloads-{name}"
        pdir.mkdir(mode=0o700)
        payload, st, ld = 0, [], []
        with worker(f"store-{name}") as w:
            for i in ids:
                T = docs[i]["prefix"]
                x = np.fromfile(objdir / f"{i}.bin", dtype=np.uint16).reshape(2, 28, T, 256)
                for c in range((T + CHUNK - 1) // CHUNK):
                    part = np.ascontiguousarray(x[:, :, c * CHUNK : (c + 1) * CHUNK])
                    h, b, sec = w.request({"op": "store", "key": doc_key(i, c), "shape": list(part.shape), "dtype": "bfloat16"}, part.tobytes())
                    if h.get("status") != "ok" or not b:
                        raise Fail(f"storing chunk {c} of a document failed: {h.get('status')} {str(h.get('error', ''))[:300]}; {tail(w.log, 600)}")
                    (pdir / f"{i}_{c}.bin").write_bytes(b)
                    payload += len(b)
                    st.append(sec)
        raw = sum(2 * 28 * docs[i]["prefix"] * 256 * 2 for i in ids)
        if raw / payload <= YARD_RATIO:
            raise Fail(f"the payloads are only {raw / payload:.3f} times smaller than the objects, not more than turboquant's {YARD_RATIO}")
        loaded = WORK / f"loaded-{name}"
        loaded.mkdir(mode=0o700)
        with worker(f"load-{name}") as w:
            for i in ids:
                T = docs[i]["prefix"]
                y = np.empty((2, 28, T, 256), dtype=np.uint16)
                order = list(range((T + CHUNK - 1) // CHUNK))
                random.Random(i).shuffle(order)
                for c in order:
                    t = min(CHUNK, T - c * CHUNK)
                    h, b, sec = w.request({"op": "load", "key": doc_key(i, c), "shape": [2, 28, t, 256], "dtype": "bfloat16"}, (pdir / f"{i}_{c}.bin").read_bytes())
                    if h.get("status") != "ok" or len(b) != 2 * 28 * t * 256 * 2:
                        raise Fail(f"loading in a fresh process failed: {h.get('status')} {str(h.get('error', ''))[:300]}, {len(b)} bytes; {tail(w.log, 600)}")
                    y[:, :, c * CHUNK : c * CHUNK + t] = np.frombuffer(b, dtype=np.uint16).reshape(2, 28, t, 256)
                    ld.append(sec)
                y.tofile(loaded / f"{i}.bin")
        errs = {i: token_error(objdir / f"{i}.bin", loaded / f"{i}.bin", docs[i]["prefix"]) for i in ids}
        worst = max(errs, key=errs.get)
        say(f"{name}: ratio {raw / payload:.2f}, largest token error {errs[worst]:.3f}")
        if errs[worst] > MAX_ERR:
            raise Fail(f"a token comes back with a relative RMS error of {errs[worst]:.3f} after storing and loading in separate processes")
        return loaded, payload, st[WARMUP:], ld[WARMUP:]

    def calib(tag: str) -> float:
        """Seconds of calib.py (root, fixed work), the reference machine's value if it fails."""
        cr = run([PY, "-I", str(bindir / "calib.py")], logs / f"calib-{tag}.log", cwd=WORK, candidate=False, timeout=900)
        sec = json.loads(tail(logs / f"calib-{tag}.log", 300).strip().splitlines()[-1])["seconds"] if cr["rc"] == 0 else CAL_SECONDS
        say(f"calibration {tag}: {sec:.4f} s")
        return sec

    def times(name: str, st: list[float], ld: list[float], factor: float) -> dict[str, Any]:
        t = {"store_s": round(sum(st) / len(st), 4), "load_s": round(sum(ld) / len(ld), 4), "objects": len(st),
             "store_max_s": round(max(st), 4), "load_max_s": round(max(ld), 4), "factor": round(factor, 3),
             "store_limit_s": round(MAX_STORE * factor, 4), "load_limit_s": round(MAX_LOAD * factor, 4)}
        say(f"{name} times: store {t['store_s'] * 1e3:.0f} ms, load {t['load_s'] * 1e3:.0f} ms per object over {len(st)} objects; machine factor {factor:.3f}")
        return t

    os.chmod(MODEL_DIR, 0o700)  # candidate code never sees the model
    # 1. a compact serde exists at all
    d = run_dir("smoke")
    r = run([PY, "-I", str(bindir / "cand.py"), str(tree), "smoke"], logs / "smoke.log", cwd=d, candidate=True, timeout=600)
    purge(NOBODY)
    say(f"smoke: rc {r['rc']} in {r['seconds']:.1f} s, peak {r['peak_mb']} MB")
    if r["rc"] != 0:
        raise Fail(f"no working compact serde: {tail(logs / 'smoke.log', 600)}")
    # this machine's speed, for the time limits
    t_ref_pre = calib("pre")
    # 2. behaviour checks on one hidden document of each kind, driven and decided here
    kinds: dict[str, int] = {}
    for i, doc in enumerate(docs):
        if doc["prefix"] == 2048 and doc["kind"] not in kinds:
            kinds[doc["kind"]] = i
    check_docs = sorted(kinds.values())
    ref("caches-check", ["caches", str(docs_path), str(objdir), *map(str, check_docs)], 3600)
    import torch

    ctx = argparse.Namespace(worker=worker, fresh=fresh, grab=grab, plant=plant,
                             X=[torch.frombuffer(bytearray((objdir / f"{i}.bin").read_bytes()), dtype=torch.bfloat16).view(2, 28, docs[i]["prefix"], 256) for i in check_docs])
    checks = contract.run(ctx)
    del ctx
    report["checks"] = checks
    bad = {k: v for k, v in checks.items() if v is not True}
    if bad:
        raise Fail(f"behaviour checks failed: {json.dumps(bad)[:1500]}")
    say("behaviour checks: all pass")
    # 3. the payload alone is enough, and fast enough: store and load these documents in separate processes, every
    #    request timed from here (early exit; the limits are applied again to all documents in 6)
    _, _, st, ld = scored("check", check_docs)
    t_ref_mid = calib("mid")  # the workers are gone
    factor = max(t_ref_pre, t_ref_mid) / CAL_SECONDS
    factor = max(factor, 1.0)  # never stricter than on the reference machine
    report["time_check"] = times("check", st, ld, factor)
    if report["time_check"]["store_s"] > MAX_STORE * factor or report["time_check"]["load_s"] > MAX_LOAD * factor:
        raise Fail(f"too slow: {json.dumps(report['time_check'])}")
    # 4. existing tests with the original test sources; every test that passes on the original tree must pass, as the
    #    JUnit report shows (an exit code of 0 alone is not enough)
    d = run_dir("pytest")
    r = run([PY, "-B", "-s", "-m", "pytest", "-p", "no:cacheprovider", "-q", "-x", "--junitxml", str(d / "junit.xml"), "-o", "junit_family=xunit2",
             "--rootdir", str(tree), "-c", str(tree / "pytest.ini"), *(str(tree / t) for t in TEST_PATHS)],
            logs / "pytest.log", cwd=d, candidate=True, timeout=2400, extra_env={"PYTHONPATH": str(tree)})
    try:
        take(d, "junit.xml", logs / "junit.xml")
        outcomes = junit_outcomes(logs / "junit.xml")
    except (OSError, RuntimeError, ValueError) as exc:
        outcomes, why = {}, f"no usable JUnit report: {exc}"
    else:
        why = ""
    finally:
        purge(NOBODY)
    expected = json.loads((THIS_DIR / "pytest-expected.json").read_text())
    missing = [t for t in expected if outcomes.get(t) != "passed"]
    failed = sorted(t for t, o in outcomes.items() if o in ("failure", "error"))
    report["tests"] = {"rc": r["rc"], "passed": sum(o == "passed" for o in outcomes.values()), "expected": len(expected), "missing": missing[:20], "failed": failed[:20]}
    say(f"existing tests: rc {r['rc']} in {r['seconds']:.0f} s, {report['tests']['passed']} passed, {len(missing)} of {len(expected)} expected missing, {len(failed)} failed")
    if r["rc"] != 0 or why or missing or failed:
        raise Fail(f"existing tests fail: {why} {json.dumps(report['tests'])[:800]} {tail(logs / 'pytest.log', 1000)}")
    # 5. every hidden document: original caches, store, load in a fresh process
    rest = [i for i in range(len(docs)) if i not in check_docs]
    ref("caches", ["caches", str(docs_path), str(objdir), *map(str, rest)], 7200)
    loaded, payload, st, ld = scored("all", list(range(len(docs))))
    raw = sum(2 * 28 * doc["prefix"] * 256 * 2 for doc in docs)
    t_ref_post = calib("post")  # the workers are gone
    baseline_drift = abs(t_ref_pre / t_ref_post - 1.0)
    factor = max(t_ref_pre, t_ref_mid, t_ref_post) / CAL_SECONDS
    factor = max(factor, 1.0)
    report["calibration"] = {"t_ref_pre": t_ref_pre, "t_ref_mid": t_ref_mid, "t_ref_post": t_ref_post, "baseline_drift": round(baseline_drift, 4)}
    say(f"baseline drift {baseline_drift:.3f} between the calibration runs before and after the timed runs")
    report["time"] = times("all", st, ld, factor)
    stime, ltime = report["time"]["store_s"], report["time"]["load_s"]
    # 6. errors and distances, computed here with the model
    os.chmod(MODEL_DIR, 0o755)
    ref("distance", ["distance", str(docs_path), str(objdir), str(loaded), str(WORK / "dist.json"), *map(str, range(len(docs)))], 7200)
    dist = json.loads((WORK / "dist.json").read_text())
    tv = sum(v["tv"] for v in dist.values()) / len(dist)
    err = max(v["err"] for v in dist.values())
    yard = YARD_GPU / GPU
    ratio = raw / payload
    excess = max(1.0, tv / yard)
    s = min(1.0, max(0.0, math.log(ratio / excess / YARD_RATIO) / math.log(CEIL / YARD_RATIO)))
    limits = {"accuracy": excess <= MAX_EXCESS, "token_error": err <= MAX_ERR, "added_files": report["added_bytes"] <= MAX_ADDED,
              "store_time": stime <= MAX_STORE * factor, "load_time": ltime <= MAX_LOAD * factor}
    report.update(raw_bytes=raw, payload_bytes=payload, ratio=round(ratio, 3), distance=round(tv, 5), yard_distance=round(yard, 5),
                  token_error=round(err, 3), score_without_limits=round(s, 4), limits=limits,
                  by_kind={k: round(sum(dist[str(i)]["tv"] for i, doc in enumerate(docs) if doc["kind"] == k) / sum(1 for doc in docs if doc["kind"] == k), 4)
                           for k in sorted({doc["kind"] for doc in docs})})
    say(f"ratio {ratio:.2f}, distance {tv:.5f} (yardstick {yard:.5f}), token error {err:.3f}, limits {limits}")
    return s if all(limits.values()) else 0.0


def main() -> int:
    global WORK
    ap = argparse.ArgumentParser()
    ap.add_argument("--log-dir", type=Path, default=Path("/logs/verifier"))
    ap.add_argument("--agent-user", default="agent")
    a = ap.parse_args()
    import pwd

    agent_uid = pwd.getpwnam(a.agent_user).pw_uid
    verifier_lib.terminate_agent_processes(agent_uid, max_rounds=200)
    verifier_lib.sanitize_verifier_log_dir(a.log_dir)
    reward_path = a.log_dir / "reward.txt"
    float_reward.write_float_reward_atomic(reward_path, 0.0, rubric={"score": 0.0})
    report: dict[str, Any] = {"started": time.strftime("%Y-%m-%dT%H:%M:%S%z")}
    t0 = time.monotonic()
    reward = 0.0
    model_mode = MODEL_DIR.stat().st_mode
    try:
        # nothing the agent left behind is readable by the candidate's processes
        for top in ("/tmp", "/var/tmp", "/dev/shm", "/run/lock"):
            subprocess.run(["find", top, "-xdev", "-mindepth", "1", "-maxdepth", "1", "-uid", str(agent_uid), "-exec", "rm", "-rf", "{}", "+"],
                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=False)
        for home in (REPO, Path(pwd.getpwnam(a.agent_user).pw_dir)):
            if home.is_dir() and not home.is_symlink():
                os.chmod(home, 0o700)
        purge(NOBODY)
        WORK = Path(tempfile.mkdtemp(prefix="kvc-grade-", dir="/var/tmp"))
        os.chmod(WORK, 0o755)
        docs_path = WORK / "hidden.json"
        shutil.copy2(THIS_DIR / "hidden.json", docs_path)
        os.chmod(docs_path, 0o600)
        docs = json.loads(docs_path.read_text())
        reward = grade(report, docs_path, docs)
    except Fail as exc:
        report["failure"] = str(exc)[:4000]
        say(f"score 0: {str(exc)[:600]}")
    except Exception:  # noqa: BLE001
        report["verifier_error"] = traceback.format_exc()[-4000:]
        say("verifier error: " + traceback.format_exc()[-2000:])
    finally:
        try:
            os.chmod(MODEL_DIR, stat.S_IMODE(model_mode))
        except OSError:
            pass
        purge(NOBODY)
    report["reward"] = round(reward, 6)
    report["verifier_seconds"] = round(time.monotonic() - t0, 1)
    report["log"] = LOG
    (a.log_dir / "report.json").write_text(json.dumps(report, indent=1))
    float_reward.write_float_reward_atomic(reward_path, reward, rubric={"score": round(reward, 6)})
    say(f"FINAL REWARD: {reward:.6f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
