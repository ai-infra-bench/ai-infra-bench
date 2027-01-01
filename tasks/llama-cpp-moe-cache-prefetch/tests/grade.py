#!/usr/bin/env python3
"""Trusted root-side grader for llama-cpp-moe-cache-prefetch.

Only the candidate's src/llama-moe-cache.cpp and src/llama-moe-cache.h are taken (regular files, no links); every other
file comes from the pristine tree. As uid 65534 they are compiled into the static worker harness (harness.cpp) and into
the real library, where the upstream test-moe-cache-ops must still pass. Each hidden routing trace is used in exactly
one case and replayed once through a worker process: each worker runs as uid 65534 in its own empty chroot that holds
only its own copy of the harness, under Landlock and a seccomp filter that denies IPC, sockets, signals and new
processes (seccomp_deny.py), and every process of uid 65534 is killed between phases, so workers cannot pass anything to
each other or leave anything behind for later ones; it gets one decode step at a time and answers with slots. plan() is
checked on copies of the first trace of each model whose expert numbers are shuffled per layer at random. The root parent (moesim.py) keeps the authoritative cache
state, rejects any invalid reply and runs the time model. Base and bound times come from tests/cases.json, computed with
the upstream policy and Belady's MIN.

Reward: 0 if the build, the upstream test, any reply, determinism or the per-step time caps fail; otherwise the mean over
the cases of clamp(log(T_base / T) / log(T_base / T_bound), 0, 1), where T sums the case's traces. The caps are checked
on times bracketed by a CPU probe; a too-slow verdict under a baseline drift of more than MAX_DRIFT is measured again.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import multiprocessing as mp
import os
import random
from pathlib import Path
import resource
import shutil
import signal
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
import moesim  # noqa: E402
import numpy as np  # noqa: E402
import seccomp_deny  # noqa: E402
import verifier_lib  # noqa: E402

REPO = Path("/workspace/llama.cpp")
ORIG = Path("/opt/llama-orig")      # pristine tree: include paths of the harness
VERIFY = Path("/opt/llama-verify")  # pristine tree with a prebuilt library and test-moe-cache-ops, used only here
FILES = ("src/llama-moe-cache.cpp", "src/llama-moe-cache.h")
MAX_FILE = 4 << 20
NOBODY = 65534
CAP_CPU_US, CAP_WALL_US = 500.0, 1000.0  # mean per decode step (one layer of one token) over all sessions
PROBE_ROUNDS, PROBE_ITERS = 9, 200_000  # CPU probe: about 0.02 s per round
MAX_DRIFT = 0.25  # change of the CPU probe across the timed sessions above which a too-slow verdict is measured again
ATTEMPTS = 2
SESSION_US = 5000.0  # a session that takes longer than this per step (plus a minute) is stopped
AS_LIMIT = 2 << 30
CLEAN_TOPS = ("/", "/tmp", "/var/tmp", "/dev/shm", "/run", "/run/lock")
READ_ROOTS = ("/usr", "/lib", "/lib64", "/bin", "/etc", "/opt", "/dev/null", "/dev/urandom", "/proc")
WORK = Path("/var/tmp")
LOG: list[str] = []


class Fail(Exception):
    pass


class TooSlow(Fail):
    """A per-step time cap is exceeded."""


def cpu_probe() -> float:
    """Median seconds of a fixed single-thread integer loop, run as root while no candidate process is alive."""
    times = []
    for _ in range(PROBE_ROUNDS):
        t0 = time.perf_counter()
        x = 1
        for i in range(PROBE_ITERS):
            x = (x * 1103515245 + i) & 0xFFFFFFFF
        times.append(time.perf_counter() - t0)
    if x == 0:
        raise RuntimeError("cpu probe sanity check failed")
    return sorted(times)[len(times) // 2]


def say(msg: str) -> None:
    line = f"[{time.strftime('%H:%M:%S')}] {msg}"
    LOG.append(line)
    print(line, flush=True)


def tail(path: Path, n: int = 1500) -> str:
    try:
        return path.read_bytes()[-n:].decode("utf-8", "replace")
    except OSError:
        return ""


def cpu_count() -> int:
    n = len(os.sched_getaffinity(0))
    try:
        quota, period = Path("/sys/fs/cgroup/cpu.max").read_text().split()
        if quota != "max":
            n = min(n, max(1, math.ceil(int(quota) / int(period))))
    except (OSError, ValueError):
        pass
    return max(1, n)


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
            if (f[4] if kind == "sem" else f[7]) == str(uid):
                subprocess.run(["ipcrm", flag, f[1]], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=False)


def confine(read_paths: tuple[str, ...], write_paths: tuple[str, ...], fsize: int, nproc: int) -> Any:
    """preexec_fn of a candidate process (after the switch to uid 65534): limits, then a Landlock allowlist (where the kernel has it)."""

    def apply() -> None:
        resource.setrlimit(resource.RLIMIT_AS, (AS_LIMIT, AS_LIMIT))
        resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
        resource.setrlimit(resource.RLIMIT_FSIZE, (fsize, fsize))
        resource.setrlimit(resource.RLIMIT_NPROC, (nproc, nproc))
        verifier_lib.apply_landlock_readonly([p for p in READ_ROOTS + read_paths if os.path.exists(p)], list(write_paths))

    return apply


def env_for(home: str) -> dict[str, str]:
    return {"PATH": "/usr/local/bin:/usr/bin:/bin", "LANG": "C.UTF-8", "HOME": home, "TMPDIR": home}


def run_nobody(cmd: list[str], log: Path, cwd: Path, timeout: float, read: tuple[str, ...], write: tuple[str, ...]) -> dict[str, Any]:
    t0 = time.monotonic()
    with open(log, "wb") as out:
        p = subprocess.Popen(cmd, cwd=cwd, env=env_for(str(cwd)), stdin=subprocess.DEVNULL, stdout=out, stderr=subprocess.STDOUT,
                             start_new_session=True, user=NOBODY, group=NOBODY, extra_groups=[], umask=0o022,
                             preexec_fn=confine(read, write, 1 << 30, 512))
        try:
            rc: Any = p.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            os.killpg(p.pid, 9)
            p.wait()
            rc = "timeout"
    verifier_lib.terminate_agent_processes(NOBODY, max_rounds=200)
    return {"rc": rc, "seconds": round(time.monotonic() - t0, 1)}


def nobody_dir(path: Path) -> Path:
    path.mkdir(parents=True, mode=0o700)
    os.chown(path, NOBODY, NOBODY)
    return path


def take(src: Path, dst: Path, limit: int = MAX_FILE) -> bytes:
    """A regular file of the candidate, read without following links."""
    try:
        fd = os.open(src, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    except OSError as exc:
        raise Fail(f"{src} cannot be read as a regular file: {exc.strerror}") from None
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode) or st.st_size > limit:
            raise Fail(f"{src} is not a regular file of at most {limit} bytes")
        data = b""
        while chunk := os.read(fd, 1 << 20):
            data += chunk
            if len(data) > limit:
                raise Fail(f"{src} is larger than {limit} bytes")
    finally:
        os.close(fd)
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_bytes(data)
    os.chmod(dst, 0o644)
    return data


# ----------------------------------------------------------------------------------------------
# sessions (in pool processes: no threads, so preexec_fn is safe)
# ----------------------------------------------------------------------------------------------

_TRACES: dict[str, Any] = {}


class Overtime(Exception):
    pass


def _overtime(signum: int, frame: Any) -> None:
    raise Overtime()


def can_chroot(jail: Path) -> bool:
    """Whether this container lets root chroot (CAP_SYS_CHROOT, granted by Docker by default)."""
    pid = os.fork()
    if pid == 0:
        try:
            os.chroot(jail)
            os._exit(0)
        except BaseException:  # noqa: BLE001
            os._exit(1)
    return os.waitpid(pid, 0)[1] == 0


def jailed(jail: str, use_chroot: bool) -> Any:
    """preexec_fn of a policy worker (runs as root in the child): chroot into the jail, become uid 65534, set limits,
    then Landlock (read only, where the kernel has it) and the seccomp filter. Without chroot, Landlock alone keeps
    the worker to the jail directory."""

    def apply() -> None:
        if use_chroot:
            os.chroot(jail)
        os.chdir("/" if use_chroot else jail)
        os.setgroups([])
        os.setgid(NOBODY)
        os.setuid(NOBODY)
        resource.setrlimit(resource.RLIMIT_AS, (AS_LIMIT, AS_LIMIT))
        resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
        resource.setrlimit(resource.RLIMIT_FSIZE, (0, 0))
        resource.setrlimit(resource.RLIMIT_NPROC, (256, 256))
        resource.setrlimit(resource.RLIMIT_MSGQUEUE, (0, 0))
        # without chroot, Landlock is the only thing that keeps the worker to its jail: then it must be there
        verifier_lib.apply_landlock_readonly(["/" if use_chroot else jail], [], require=not use_chroot)
        seccomp_deny.install()

    return apply


def session(job: tuple[str, bool, str, int, float, float]) -> dict[str, Any]:
    jail, use_chroot, path, n_slots, read, other = job
    if path not in _TRACES:
        _TRACES[path] = moesim.load_trace(path)
    tr = _TRACES[path]
    limit = 60 + int(tr["T"] * tr["L"] * SESSION_US / 1e6)
    kw = dict(env={"PATH": "/"}, stderr=subprocess.DEVNULL, umask=0o077, start_new_session=True, preexec_fn=jailed(jail, use_chroot))
    t0 = time.monotonic()
    signal.signal(signal.SIGALRM, _overtime)
    signal.alarm(limit)
    try:
        r = moesim.run(["/harness" if use_chroot else os.path.join(jail, "harness")], tr, n_slots, read, other, popen_kw=kw)
        r["ok"] = True
    except moesim.PolicyError as exc:
        r = {"ok": False, "error": str(exc)[:400]}
    except Overtime:
        r = {"ok": False, "error": f"the policy took more than {limit} s for {tr['T'] * tr['L']} steps"}
    except Exception as exc:  # noqa: BLE001
        r = {"ok": False, "error": f"session error: {exc!r}"[:400]}
    finally:
        signal.alarm(0)
    r["seconds"] = round(time.monotonic() - t0, 2)
    return r


def session_at(job: tuple[int, tuple[str, bool, str, int, float, float]]) -> tuple[int, dict[str, Any]]:
    return job[0], session(job[1])


def shuffled(tr: dict[str, Any]) -> dict[str, Any]:
    """A copy of a trace for the plan() check: each layer's expert numbers mapped through a fresh random permutation, so
    the worker learns nothing about the scored trace (plan() ignores the hints, which are left out)."""
    rng = random.SystemRandom()
    act = tr["act"].copy()
    for il in range(tr["L"]):
        perm = list(range(tr["E"]))
        rng.shuffle(perm)
        act[:, il, :] = np.asarray(perm, dtype=act.dtype)[act[:, il, :]]
    return {"T": tr["T"], "L": tr["L"], "E": tr["E"], "K": tr["K"], "act": act}


def plan_session(job: tuple[str, bool, str, int, int, float, float]) -> dict[str, Any]:
    """plan() alone on prefill-like batches of a shuffled copy of a trace (moesim.plan_check), in its own jail."""
    jail, use_chroot, path, n_slots, seed, read, other = job
    tr = shuffled(moesim.load_trace(path))
    kw = dict(env={"PATH": "/"}, stderr=subprocess.DEVNULL, umask=0o077, start_new_session=True, preexec_fn=jailed(jail, use_chroot))
    signal.signal(signal.SIGALRM, _overtime)
    signal.alarm(300)
    try:
        r = moesim.plan_check(["/harness" if use_chroot else os.path.join(jail, "harness")], tr, n_slots, seed, read, other, popen_kw=kw)
        r["ok"] = True
    except moesim.PolicyError as exc:
        r = {"ok": False, "error": str(exc)[:400]}
    except Overtime:
        r = {"ok": False, "error": "plan() took more than 300 s"}
    except Exception as exc:  # noqa: BLE001
        r = {"ok": False, "error": f"session error: {exc!r}"[:400]}
    finally:
        signal.alarm(0)
    return r


# ----------------------------------------------------------------------------------------------
# grading
# ----------------------------------------------------------------------------------------------

def grade(report: dict[str, Any]) -> float:
    spec = json.loads((THIS_DIR / "cases.json").read_text())
    traces = WORK / "traces"  # root only
    traces.mkdir(mode=0o700)
    for model in spec["models"].values():
        for t in model["traces"]:
            data = (THIS_DIR / "traces" / t["file"]).read_bytes()
            if hashlib.sha256(data).hexdigest() != t["sha256"]:
                raise RuntimeError(f"trace {t['file']} does not match cases.json")
            (traces / t["file"]).write_bytes(data)
    logs = WORK / "logs"
    logs.mkdir(mode=0o700)

    # 1. the candidate's two files, as regular files
    cand = WORK / "cand"
    cand.mkdir(mode=0o755)
    changed = {}
    for rel in FILES:
        data = take(REPO / rel, cand / Path(rel).name)
        changed[rel] = data != (ORIG / rel).read_bytes()
    report["changed"] = changed
    say(f"candidate files: {changed}")

    # 2. the worker harness, compiled as nobody against the pristine headers
    build = nobody_dir(WORK / "build")
    shutil.copy2(THIS_DIR / "harness.cpp", build / "harness.cpp")
    os.chmod(build / "harness.cpp", 0o644)
    r = run_nobody(["g++", "-std=c++17", "-O2", "-static", "-Wno-subobject-linkage", "-ffunction-sections", "-fdata-sections", f"-I{cand}",
                    f"-I{ORIG}/src", f"-I{ORIG}/include", f"-I{ORIG}/ggml/include", "harness.cpp", "-Wl,--gc-sections", "-o", "harness"],
                   logs / "harness-build.log", build, 900, (str(cand),), (str(build),))
    say(f"harness build: rc {r['rc']} in {r['seconds']} s")
    if r["rc"] != 0:
        raise Fail(f"the policy does not build: {tail(logs / 'harness-build.log', 1500)}")
    master = WORK / "harness"  # root only: every worker gets its own copy in its own jail, so no file is shared
    take(build / "harness", master, 256 << 20)
    jails = WORK / "jails"
    jails.mkdir(mode=0o755)
    n_jails = [0]

    def new_jail() -> str:
        """A new root-owned jail directory that holds only a copy of the static harness."""
        j = jails / str(n_jails[0])
        n_jails[0] += 1
        j.mkdir(mode=0o755)
        shutil.copyfile(master, j / "harness")
        os.chmod(j / "harness", 0o755)
        return str(j)

    use_chroot = can_chroot(Path(new_jail()))
    report["chroot"] = use_chroot
    purge(NOBODY)

    # 3. the real library with the candidate's files, and the upstream test of the MoE cache
    for rel in FILES:
        if changed[rel]:
            shutil.copyfile(cand / Path(rel).name, VERIFY / rel)  # a new mtime, newer than the prebuilt objects
            os.chmod(VERIFY / rel, 0o644)
    subprocess.run(["chown", "-R", "-h", f"{NOBODY}:{NOBODY}", str(VERIFY / "build")], check=True)
    r = run_nobody(["ninja", "-C", str(VERIFY / "build"), "-j", str(cpu_count()), "test-moe-cache-ops"], logs / "library-build.log",
                   VERIFY / "build", 3600, (), (str(VERIFY / "build"),))
    say(f"library build: rc {r['rc']} in {r['seconds']} s")
    if r["rc"] != 0:
        raise Fail(f"llama.cpp does not build with the policy: {tail(logs / 'library-build.log', 1500)}")
    r = run_nobody([str(VERIFY / "build" / "bin" / "test-moe-cache-ops")], logs / "upstream-test.log", VERIFY / "build", 1800, (), ())
    say(f"test-moe-cache-ops: rc {r['rc']} in {r['seconds']} s")
    if r["rc"] != 0:
        raise Fail(f"test-moe-cache-ops fails: {tail(logs / 'upstream-test.log', 1500)}")
    purge(NOBODY)

    def timed_sessions() -> tuple[list[Any], list[tuple[int, str]]]:
        # 4. the first trace of each model twice at once (determinism), then every other trace, one worker each (every
        #    trace is in one case only); the first invalid reply, or a trace too slow, stops the rest
        other = float(spec["other"])
        jobs, where = [], []
        for ci, c in enumerate(spec["cases"]):
            m = spec["models"][c["model"]]
            n_slots = int(round(c["slot_frac"] * m["n_layer"] * m["n_expert"]))
            for f in c["traces"]:
                jobs.append((new_jail(), use_chroot, str(traces / f), n_slots, float(c["read"]), other))
                where.append((ci, f))
        first: dict[str, int] = {}  # each model: the job of its first trace in its first case
        for i, (ci, _) in enumerate(where):
            first.setdefault(spec["cases"][ci]["model"], i)
        again = list(first.values())
        n = cpu_count()
        t0 = time.monotonic()
        res: list[Any] = [None] * len(jobs)

        def check(i: int, r: dict[str, Any]) -> None:
            if not r["ok"] and r["error"].startswith("session error"):
                raise RuntimeError(f"trace {where[i][1]}: {r['error']}")  # the verifier's own failure, not the policy's
            if not r["ok"]:
                raise Fail(f"invalid reply: case {where[i][0]}, trace {where[i][1]}: {r['error']}")
            if r["cpu_us"] > 2 * CAP_CPU_US or r["wall_us"] > 2 * CAP_WALL_US:
                raise TooSlow(f"too slow per step on trace {where[i][1]}: {r['cpu_us']:.0f} us of CPU, {r['wall_us']:.0f} us in all")

        pool = mp.get_context("fork").Pool(n, maxtasksperchild=8)
        try:
            # plan() on prefill-like batches (several tokens, zero slots, experts on the CPU): shuffled copies of the first
            # trace of each model, with 16 slots (large batches must be refused) and with the slots of the model's first
            # case, and that case's costs
            pjobs = []
            for k, i in enumerate(again):
                pjobs.append((new_jail(), use_chroot, jobs[i][2], 16, 11 + k, jobs[i][4], jobs[i][5]))
                pjobs.append((new_jail(), use_chroot, jobs[i][2], jobs[i][3], 21 + k, jobs[i][4], jobs[i][5]))
            for pj, r in zip(pjobs, pool.map(plan_session, pjobs, chunksize=1)):
                if not r["ok"] and r["error"].startswith("session error"):
                    raise RuntimeError(f"plan check of {Path(pj[2]).name}: {r['error']}")
                if not r["ok"]:
                    raise Fail(f"plan() breaks its rules on prefill batches of {Path(pj[2]).name} with {pj[3]} slots: {r['error']}")
            say(f"plan() on prefill batches: {len(pjobs)} checks passed")
            verifier_lib.terminate_agent_processes(NOBODY, max_rounds=200)
            twice = pool.map(session, [(new_jail(),) + jobs[i][1:] for i in again for _ in range(2)], chunksize=1)
            for k, i in enumerate(again):
                r1, r2 = twice[2 * k], twice[2 * k + 1]
                check(i, r1)
                check(i, r2)
                if r1["digest"] != r2["digest"]:
                    raise Fail(f"not deterministic: two runs of trace {where[i][1]} (case {where[i][0]}) gave different replies")
                res[i] = r1
            verifier_lib.terminate_agent_processes(NOBODY, max_rounds=200)
            rest = [i for i in range(len(jobs)) if res[i] is None]
            for k, r in pool.imap_unordered(session_at, [(i, jobs[i]) for i in rest], chunksize=1):
                check(k, r)
                res[k] = r
            pool.close()
        finally:
            pool.terminate()
            pool.join()
            purge(NOBODY)
        say(f"{len(jobs) + len(again)} sessions in {time.monotonic() - t0:.1f} s on {n} processes")
        steps = sum(r["steps"] for r in res)
        cpu_us = sum(r["cpu_us"] * r["steps"] for r in res) / steps
        wall_us = sum(r["wall_us"] * r["steps"] for r in res) / steps
        report["per_step"] = {"cpu_us": round(cpu_us, 1), "wall_us": round(wall_us, 1), "cap_cpu_us": CAP_CPU_US, "cap_wall_us": CAP_WALL_US, "steps": steps}
        say(f"per step: cpu {cpu_us:.1f} us, wall {wall_us:.1f} us over {steps} steps")
        if not (cpu_us <= CAP_CPU_US and wall_us <= CAP_WALL_US):
            raise TooSlow(f"too slow per step: {json.dumps(report['per_step'])}")
        return res, where

    # the per-step caps are checked on times that a CPU probe brackets: probe_pre right before the sessions,
    # probe_post right after them. If a cap fails while the probe moved by more than MAX_DRIFT, the speed of the
    # machine changed under the run, and all sessions are measured once more with new jails. Scores do not depend on
    # time, so a run within the caps stands whatever the drift.
    report["drift"] = []
    for attempt in range(1, ATTEMPTS + 1):
        purge(NOBODY)
        probe_pre = cpu_probe()
        slow = None
        try:
            res, where = timed_sessions()
        except TooSlow as exc:
            slow = exc
        purge(NOBODY)
        probe_post = cpu_probe()
        baseline_drift = abs(probe_pre / probe_post - 1.0)
        report["drift"].append({"probe_pre_s": round(probe_pre, 5), "probe_post_s": round(probe_post, 5), "baseline_drift": round(baseline_drift, 4)})
        say(f"cpu probe {probe_pre * 1e3:.1f} ms before the sessions, {probe_post * 1e3:.1f} ms after (drift {baseline_drift:.3f})")
        if slow is None:
            break
        if baseline_drift <= MAX_DRIFT or attempt == ATTEMPTS:
            raise slow
        say(f"too slow while the machine's speed changed by {baseline_drift:.0%}; measuring again")

    # 5. score
    scores = []
    cases_out = []
    for ci, c in enumerate(spec["cases"]):
        t = sum(r["time"] for (cj, _), r in zip(where, res) if cj == ci)
        loads = sum(r["loads"] for (cj, _), r in zip(where, res) if cj == ci)
        pf = sum(r["pf_loads"] for (cj, _), r in zip(where, res) if cj == ci)
        tokens = sum(r["tokens"] for (cj, _), r in zip(where, res) if cj == ci)
        s = min(1.0, max(0.0, math.log(c["base"] / t) / math.log(c["base"] / c["bound"])))
        scores.append(s)
        cases_out.append({"model": c["model"], "slot_frac": c["slot_frac"], "read": c["read"], "score": round(s, 4),
                          "time_over_base": round(t / c["base"], 4), "loads_per_token": round(loads / tokens, 2), "ahead_per_token": round(pf / tokens, 2)})
        say(f"case {c['model']} slots {c['slot_frac']} read {c['read']}: score {s:.4f} (time {t / c['base']:.4f} of base, bound {c['bound'] / c['base']:.4f})")
    report["cases"] = cases_out
    return sum(scores) / len(scores)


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
    try:
        # nothing the agent left behind is readable by the candidate's processes
        for top in ("/tmp", "/var/tmp", "/dev/shm", "/run/lock"):
            subprocess.run(["find", top, "-xdev", "-mindepth", "1", "-maxdepth", "1", "-uid", str(agent_uid), "-exec", "rm", "-rf", "{}", "+"],
                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=False)
        for home in (REPO, Path(pwd.getpwnam(a.agent_user).pw_dir)):
            if home.is_dir() and not home.is_symlink():
                os.chmod(home, 0o700)
        purge(NOBODY)
        WORK = Path(tempfile.mkdtemp(prefix="moe-grade-", dir="/var/tmp"))
        os.chmod(WORK, 0o755)
        reward = grade(report)
    except Fail as exc:
        report["failure"] = str(exc)[:4000]
        say(f"score 0: {str(exc)[:800]}")
    except Exception:  # noqa: BLE001
        report["verifier_error"] = traceback.format_exc()[-4000:]
        say("verifier error: " + traceback.format_exc()[-2000:])
    finally:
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
