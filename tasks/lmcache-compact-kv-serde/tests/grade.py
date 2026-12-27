#!/usr/bin/env python3
"""Trusted root-side grader for lmcache-compact-kv-serde.

The candidate's `lmcache/` package (Python and data files only) is put into a root-owned copy of the original tree,
with the original native extensions and the original tests. Candidate code runs only as uid 65534, in separate
processes for storing and for loading, with everything else it wrote and every process it started removed in
between and without access to the model. The original KV caches, the errors and the continuations that decide the
reward are computed here with the model (kv_ref.py), never by candidate code.

Reward: 0 if a behaviour check, the existing tests, storing or loading fails, otherwise
  log(ratio / excess / YARD_RATIO) / log(CEIL / YARD_RATIO), limited to [0, 1],
where ratio = raw bytes / payload bytes over the hidden documents and excess = max(1, distance / yardstick); it is
0 if excess > 1.5, a token's relative RMS error > 0.7, the added files > 8 MiB, or the median store or load time
per object exceeds its limit scaled by this machine's speed.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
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
SHORT, LONG = 8, 40  # objects per timing run; the time per object is the difference over LONG - SHORT objects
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


def run(cmd: list[str], log: Path, *, cwd: Path, candidate: bool, timeout: float, extra_env: dict[str, str] | None = None) -> dict[str, Any]:
    env = {"PATH": "/usr/local/bin:/usr/bin:/bin", "LANG": "C.UTF-8", "HOME": str(cwd), "TMPDIR": str(cwd),
           "PYTHONDONTWRITEBYTECODE": "1", "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1", "NO_GPU_EXT": "1",
           "NUMBA_CACHE_DIR": str(cwd / "numba-cache"), **(extra_env or {})}
    kwargs: dict[str, Any] = dict(user=NOBODY, group=NOBODY, extra_groups=[], umask=0o022) if candidate else {}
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


def lock(path: Path, open_: bool) -> None:
    os.chmod(path, 0o755 if open_ else 0o700)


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
    bindir = WORK / "bin"
    bindir.mkdir(mode=0o755)
    for name in ("cand.py", "contract.py", "kv_ref.py", "calib.py"):
        shutil.copy2(THIS_DIR / name, bindir / name)
        os.chmod(bindir / name, 0o644)
    logs = WORK / "logs"
    logs.mkdir(mode=0o700)
    tree = snapshot(report)
    if report["added_bytes"] > MAX_ADDED:
        raise Fail(f"the files added under lmcache/ take {report['added_bytes']} bytes, more than 8 MiB")
    objdir = WORK / "objects"
    objdir.mkdir(mode=0o755)

    def cand(name: str, args: list[str], timeout: float) -> tuple[dict[str, Any], Path]:
        d = run_dir(name)
        r = run([PY, "-I", str(bindir / args[0]), str(tree), *args[1:]], logs / f"{name}.log", cwd=d, candidate=True, timeout=timeout)
        os.chown(d, 0, 0)
        os.chmod(d, 0o700)
        say(f"{name}: rc {r['rc']} in {r['seconds']:.1f} s, peak {r['peak_mb']} MB")
        return r, d

    def ref(name: str, args: list[str], timeout: float) -> None:
        r = run([PY, "-I", str(bindir / "kv_ref.py"), *args], logs / f"{name}.log", cwd=WORK, candidate=False, timeout=timeout)
        say(f"{name}: rc {r['rc']} in {r['seconds']:.1f} s")
        if r["rc"] != 0:
            raise RuntimeError(f"{name} failed: {tail(logs / f'{name}.log')}")

    def jobs_file(name: str, jobs: list[list[int]]) -> Path:
        f = WORK / f"jobs-{name}.json"
        f.write_text(json.dumps(jobs))
        os.chmod(f, 0o644)
        return f

    def store_load(name: str, ids: list[int]) -> tuple[Path, Path, int]:
        """Store the documents in one process and load them in a fresh one that has only the payloads."""
        jobs = jobs_file(name, [[i, docs[i]["prefix"]] for i in ids])
        lock(objdir, True)
        r, d = cand(f"store-{name}", ["cand.py", "store", str(objdir), ".", str(jobs)], 3600)
        if r["rc"] != 0:
            raise Fail(f"storing failed: {tail(logs / f'store-{name}.log', 1000)}")
        pdir = WORK / f"payloads-{name}"
        pdir.mkdir(mode=0o755)
        payload = 0
        try:
            for i in ids:
                for c in range((docs[i]["prefix"] + CHUNK - 1) // CHUNK):
                    payload += take(d, f"{i}_{c}.bin", pdir / f"{i}_{c}.bin")
        except (OSError, RuntimeError) as exc:
            raise Fail(f"a payload is missing: {exc}") from None
        purge(NOBODY)
        raw = sum(2 * 28 * docs[i]["prefix"] * 256 * 2 for i in ids)
        if name == "all" and raw / payload <= YARD_RATIO:
            raise Fail(f"the payloads are only {raw / payload:.3f} times smaller than the objects, not more than turboquant's {YARD_RATIO}")
        lock(objdir, False)
        r, d = cand(f"load-{name}", ["cand.py", "load", str(pdir), ".", str(jobs)], 3600)
        lock(objdir, True)
        if r["rc"] != 0:
            raise Fail(f"loading in a fresh process failed: {tail(logs / f'load-{name}.log', 1000)}")
        loaded = WORK / f"loaded-{name}"
        loaded.mkdir(mode=0o700)
        try:
            for i in ids:
                take(d, f"{i}.bin", loaded / f"{i}.bin", size=2 * 28 * docs[i]["prefix"] * 256 * 2)
        except (OSError, RuntimeError) as exc:
            raise Fail(f"a loaded cache is missing or has the wrong size: {exc}") from None
        purge(NOBODY)
        errs = {i: token_error(objdir / f"{i}.bin", loaded / f"{i}.bin", docs[i]["prefix"]) for i in ids}
        worst = max(errs, key=errs.get)
        say(f"{name}: ratio {raw / payload:.2f}, largest token error {errs[worst]:.3f}")
        if errs[worst] > MAX_ERR:
            raise Fail(f"a token comes back with a relative RMS error of {errs[worst]:.3f} after storing and loading in separate processes")
        return pdir, loaded, payload

    os.chmod(MODEL_DIR, 0o700)  # candidate code never sees the model
    # 1. a compact serde exists at all
    r, _ = cand("smoke", ["cand.py", "smoke"], 600)
    purge(NOBODY)
    if r["rc"] != 0:
        raise Fail(f"no working compact serde: {tail(logs / 'smoke.log', 600)}")
    # 2. behaviour checks on one hidden document of each kind
    kinds: dict[str, int] = {}
    for i, d in enumerate(docs):
        if d["prefix"] == 2048 and d["kind"] not in kinds:
            kinds[d["kind"]] = i
    check_docs = sorted(kinds.values())
    ref("caches-check", ["caches", str(docs_path), str(objdir), *map(str, check_docs)], 3600)
    jobs = jobs_file("check", [[i, docs[i]["prefix"]] for i in check_docs])
    r, d = cand("contract", ["contract.py", str(objdir), str(jobs), "contract.json"], 2400)
    try:
        take(d, "contract.json", logs / "contract.json")
        checks = json.loads((logs / "contract.json").read_text())
    except (OSError, RuntimeError, ValueError) as exc:
        raise Fail(f"behaviour checks did not finish (rc {r['rc']}): {exc}; {tail(logs / 'contract.log', 800)}") from None
    finally:
        purge(NOBODY)
    report["checks"] = checks
    bad = {k: v for k, v in checks.items() if v is not True}
    if r["rc"] != 0 or bad or len(checks) < 7:
        raise Fail(f"behaviour checks failed: {json.dumps(bad)[:1500]}")
    say("behaviour checks: all pass")
    # 3. the payload alone is enough: store and load these documents in separate processes
    pcheck, _, _ = store_load("check", check_docs)
    # 4. times, one object at a time with 8 threads, measured from outside: wall time with LONG objects minus wall time with
    #    SHORT objects (same set-up, same first objects), per extra object; the faster of two tries; then this machine's speed
    objs = [[i, c, docs[i]["prefix"]] for c in range(8) for i in check_docs][:LONG]
    wall: dict[str, float] = {}
    for mode, src in (("warm-store", objdir), ("warm-load", pcheck)):
        for count in (SHORT, LONG):
            jf = jobs_file(f"{mode}-{count}", objs[:count])
            best = math.inf
            for attempt in range(2):
                name = f"{mode}-{count}-{attempt}"
                r, d = cand(name, ["cand.py", mode, str(src), ".", str(jf)], 900)
                made = sum(1 for k in range(count) if (d / f"t_{k}.bin").is_file() and not (d / f"t_{k}.bin").is_symlink())
                purge(NOBODY)
                if r["rc"] != 0 or made != count:
                    raise Fail(f"{mode} with {count} objects failed (rc {r['rc']}, {made} outputs): {tail(logs / f'{name}.log', 600)}")
                best = min(best, r["seconds"])
            wall[f"{mode}-{count}"] = best
    st = max(0.0, (wall[f"warm-store-{LONG}"] - wall[f"warm-store-{SHORT}"]) / (LONG - SHORT))
    ld = max(0.0, (wall[f"warm-load-{LONG}"] - wall[f"warm-load-{SHORT}"]) / (LONG - SHORT))
    cr = run([PY, "-I", str(bindir / "calib.py")], logs / "calib.log", cwd=WORK, candidate=False, timeout=900)
    factor = json.loads(tail(logs / "calib.log", 300).strip().splitlines()[-1])["seconds"] / CAL_SECONDS if cr["rc"] == 0 else 1.0
    factor = max(factor, 1.0)  # never stricter than on the reference machine
    report["time"] = {"store_s": round(st, 4), "load_s": round(ld, 4), "factor": round(factor, 3),
                      "store_limit_s": round(MAX_STORE * factor, 4), "load_limit_s": round(MAX_LOAD * factor, 4)}
    say(f"times: store {st * 1e3:.0f} ms, load {ld * 1e3:.0f} ms per object; machine factor {factor:.3f}")
    if st > MAX_STORE * factor or ld > MAX_LOAD * factor:
        raise Fail(f"too slow: {json.dumps(report['time'])}")
    # 5. existing tests with the original test sources
    d = run_dir("pytest")
    r = run([PY, "-B", "-s", "-m", "pytest", "-p", "no:cacheprovider", "-q", "-x", "--rootdir", str(tree), "-c", str(tree / "pytest.ini"),
             *(str(tree / t) for t in TEST_PATHS)], logs / "pytest.log", cwd=d, candidate=True, timeout=2400, extra_env={"PYTHONPATH": str(tree)})
    purge(NOBODY)
    say(f"existing tests: rc {r['rc']} in {r['seconds']:.0f} s: {tail(logs / 'pytest.log', 300).strip().splitlines()[-1:]}")
    if r["rc"] != 0:
        raise Fail(f"existing tests fail: {tail(logs / 'pytest.log', 1500)}")
    # 6. every hidden document: original caches, store, load in a fresh process
    rest = [i for i in range(len(docs)) if i not in check_docs]
    ref("caches", ["caches", str(docs_path), str(objdir), *map(str, rest)], 7200)
    _, loaded, payload = store_load("all", list(range(len(docs))))
    raw = sum(2 * 28 * d["prefix"] * 256 * 2 for d in docs)
    # 7. errors and distances, computed here with the model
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
              "store_time": st <= MAX_STORE * factor, "load_time": ld <= MAX_LOAD * factor}
    report.update(raw_bytes=raw, payload_bytes=payload, ratio=round(ratio, 3), distance=round(tv, 5), yard_distance=round(yard, 5),
                  token_error=round(err, 3), score_without_limits=round(s, 4), limits=limits,
                  by_kind={k: round(sum(dist[str(i)]["tv"] for i, d in enumerate(docs) if d["kind"] == k) / sum(1 for d in docs if d["kind"] == k), 4)
                           for k in sorted({d["kind"] for d in docs})})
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
