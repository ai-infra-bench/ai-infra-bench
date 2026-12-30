#!/usr/bin/env python3
"""Score the MoE cache policy of a llama.cpp tree on the public OLMoE traces, the way the grader scores the hidden ones.

  python3 /bench/score.py [--tree /workspace/llama.cpp] [--tokens N] [--jobs J]

It compiles <tree>/src/llama-moe-cache.cpp into /bench/harness.cpp (a static binary, with the tree's headers), replays
every trace of every case in /bench/cases.json through it with /bench/moesim.py, and prints each case's score
clamp(log(T_base / T) / log(T_base / T_bound), 0, 1) and their mean. --tokens N replays only the first N tokens of each
trace (faster; base and bound are then recomputed, which takes longer the first time).
"""

import argparse
import json
import math
import multiprocessing as mp
import os
import subprocess
import sys
import tempfile
import time

BENCH = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, BENCH)
import moesim  # noqa: E402

_TR = {}


def trace(path, tokens):
    if path not in _TR:
        t = moesim.load_trace(path)
        if tokens:
            for k in ("act", "hint_i", "hint_p"):
                t[k] = t[k][:tokens]
            t["T"] = min(t["T"], tokens)
        _TR[path] = t
    return _TR[path]


def job(a):
    kind, harness, path, n_slots, read, other, tokens = a
    t = trace(path, tokens)
    if kind == "bound":
        return {"time": moesim.bound_time(t["act"], n_slots, read, other)}
    try:
        return moesim.run([harness], t, n_slots, read, other)
    except moesim.PolicyError as e:
        return {"error": str(e)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tree", default="/workspace/llama.cpp")
    ap.add_argument("--tokens", type=int, default=0)
    ap.add_argument("--jobs", type=int, default=os.cpu_count() or 4)
    a = ap.parse_args()
    spec = json.load(open(os.path.join(BENCH, "cases.json")))
    work = tempfile.mkdtemp(prefix="moe-score-")
    harness = os.path.join(work, "harness")
    t0 = time.time()
    r = subprocess.run(["g++", "-std=c++17", "-O2", "-static", "-Wno-subobject-linkage", "-ffunction-sections", "-fdata-sections",
                        f"-I{a.tree}/src", f"-I{a.tree}/include", f"-I{a.tree}/ggml/include", os.path.join(BENCH, "harness.cpp"),
                        "-Wl,--gc-sections", "-o", harness], capture_output=True, text=True)
    if r.returncode != 0:
        print(r.stderr[-4000:])
        sys.exit("the policy does not build")
    base = None
    if a.tokens:
        # the upstream policy of the pristine tree, for base times of shortened traces
        base = os.path.join(work, "harness-base")
        r = subprocess.run(["g++", "-std=c++17", "-O2", "-static", "-Wno-subobject-linkage", "-ffunction-sections", "-fdata-sections",
                            "-I/opt/llama-orig/src", "-I/opt/llama-orig/include", "-I/opt/llama-orig/ggml/include",
                            os.path.join(BENCH, "harness.cpp"), "-Wl,--gc-sections", "-o", base], capture_output=True, text=True)
        if r.returncode != 0:
            sys.exit(r.stderr[-2000:])
    print(f"built in {time.time() - t0:.1f} s", flush=True)
    # plan() alone on prefill-like batches of the first trace, as the grader checks it on the hidden traces
    m0 = next(iter(spec["models"].values()))
    t0_path = os.path.join(BENCH, "traces", m0["traces"][0]["file"])
    for n_slots in (16, int(round(spec["cases"][0]["slot_frac"] * m0["n_layer"] * m0["n_expert"]))):
        try:
            moesim.plan_check([harness], moesim.load_trace(t0_path), n_slots, 3, float(spec["cases"][0]["read"]), float(spec["other"]))
        except moesim.PolicyError as e:
            sys.exit(f"plan() breaks its rules on prefill batches with {n_slots} slots (the grader scores this 0): {e}")
    print("plan() on prefill batches: OK", flush=True)
    other = spec["other"]
    jobs, where = [], []
    for ci, c in enumerate(spec["cases"]):
        m = spec["models"][c["model"]]
        n_slots = int(round(c["slot_frac"] * m["n_layer"] * m["n_expert"]))
        for t in m["traces"]:
            p = os.path.join(BENCH, "traces", t["file"])
            kinds = ["policy"] + (["base", "bound"] if a.tokens else [])
            for k in kinds:
                jobs.append((k if k != "base" else "policy", harness if k != "base" else base, p, n_slots, c["read"], other, a.tokens))
                where.append((ci, k))
    jobs.append(jobs[0])  # the first trace once more: the grader also runs a trace twice and compares the replies
    where.append((-1, "again"))
    with mp.get_context("fork").Pool(a.jobs) as pool:
        res = pool.map(job, jobs, chunksize=1)
    errors = [r["error"] for r in res if "error" in r]
    if errors:
        sys.exit(f"invalid reply (the grader scores this 0): {errors[0]}")
    if res[-1]["digest"] != res[0]["digest"]:
        sys.exit("not deterministic: two runs of the first trace gave different replies (the grader scores this 0)")
    print("two runs of the first trace: same replies", flush=True)
    scores = []
    for ci, c in enumerate(spec["cases"]):
        t = sum(r["time"] for (cj, k), r in zip(where, res) if cj == ci and k == "policy")
        tb = c["base"] if not a.tokens else sum(r["time"] for (cj, k), r in zip(where, res) if cj == ci and k == "base")
        tl = c["bound"] if not a.tokens else sum(r["time"] for (cj, k), r in zip(where, res) if cj == ci and k == "bound")
        s = min(1.0, max(0.0, math.log(tb / t) / math.log(tb / tl)))
        scores.append(s)
        loads = sum(r["loads"] for (cj, k), r in zip(where, res) if cj == ci and k == "policy")
        toks = sum(r["tokens"] for (cj, k), r in zip(where, res) if cj == ci and k == "policy")
        print(f"slots {c['slot_frac']:.3f} of all experts, read {c['read']}: score {s:.4f}  time/base {t / tb:.4f}  bound/base {tl / tb:.4f}  "
              f"reads per token {loads / toks:.1f}", flush=True)
    steps = sum(r["steps"] for (cj, k), r in zip(where, res) if k == "policy")
    cpu = sum(r["cpu_us"] * r["steps"] for (cj, k), r in zip(where, res) if k == "policy") / steps
    print(f"per step: {cpu:.1f} us of CPU (limit 500)")
    print(f"score {sum(scores) / len(scores):.4f}  ({time.time() - t0:.0f} s)")


if __name__ == "__main__":
    main()
