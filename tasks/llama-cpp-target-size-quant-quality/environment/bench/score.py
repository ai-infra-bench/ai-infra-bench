#!/usr/bin/env python3
"""Loss of the files written by llama-imatrix + llama-quantize at a fixed size, against the full model.

    python3 /bench/score.py            all public cases of /bench/cases.json
    python3 /bench/score.py --quick    the first case only
    python3 /bench/score.py NAME ...   the named cases
    --keep                             keep the written files in $OUT

Environment: WORK (source tree, default /workspace/llama.cpp), OUT (default /tmp/quant-score),
CACHE (reference logits of the full models, default ~/.cache/quant-bench).

The tools under test are $WORK/build/bin/llama-imatrix and llama-quantize; the loss is measured with the
original llama-perplexity in /opt/llama-orig. The grader runs the same steps on hidden cases.
"""
import json
import math
import os
import re
import subprocess
import sys
import threading
import time

B = os.path.dirname(os.path.abspath(__file__))
WORK = os.environ.get("WORK", "/workspace/llama.cpp")
OUT = os.environ.get("OUT", "/tmp/quant-score")
CACHE = os.environ.get("CACHE", os.path.expanduser("~/.cache/quant-bench"))
ORIG = "/opt/llama-orig/build/bin"
MODELS = "/models"
NT = "8"           # threads, always 8
HEADER_ROOM = 16384  # bytes allowed over the target for the file header


def session_rss_mb(sid):
    """Private resident memory (RssAnon + RssShmem) of all processes of a session, in MB."""
    total = 0
    for pid in os.listdir("/proc"):
        if not pid.isdigit():
            continue
        try:
            stat = open(f"/proc/{pid}/stat").read()
            if int(stat[stat.rfind(")") + 2:].split()[3]) != sid:
                continue
            text = open(f"/proc/{pid}/status").read()
        except (OSError, ValueError, IndexError):
            continue
        total += sum(int(x) for x in re.findall(r"^Rss(?:Anon|Shmem):\s+(\d+)", text, re.M))
    return total // 1024


def run(cmd, log, lib):
    """wall seconds and peak private memory in MB (pages of the mapped model file do not count)"""
    peak = [0]
    done = threading.Event()
    env = dict(os.environ, LD_LIBRARY_PATH=lib)
    with open(log, "w") as f:
        t = time.monotonic()
        p = subprocess.Popen(cmd, stdout=f, stderr=subprocess.STDOUT, env=env, start_new_session=True)

        def watch():
            while not done.is_set():
                peak[0] = max(peak[0], session_rss_mb(p.pid))
                done.wait(0.1)

        w = threading.Thread(target=watch, daemon=True)
        w.start()
        p.wait()
        s = time.monotonic() - t
        done.set()
        w.join()
    return p.returncode, s, peak[0]


def orig(name):
    return [f"{ORIG}/{name}"]


def cand(name):
    return [f"{WORK}/build/bin/{name}"]


def reference_logits(model, text, kl_chunks):
    os.makedirs(CACHE, exist_ok=True)
    path = f"{CACHE}/{model}.kld"
    if not os.path.exists(path):
        print(f"computing the reference logits of {model} (once)", flush=True)
        extra = ["--chunks", str(kl_chunks)] if kl_chunks else []
        rc, _, _ = run(orig("llama-perplexity") + ["-m", f"{MODELS}/{model}.gguf", "-f", text, "-c", "512", "-t", NT, *extra,
                       "--kl-divergence-base", path + ".tmp"], f"{OUT}/{model}.logits.log", ORIG)
        if rc:
            sys.exit(f"reference logits failed, see {OUT}/{model}.logits.log")
        os.replace(path + ".tmp", path)
    return path


def loss(gguf, base, kl_chunks):
    """mean KL divergence to the full model on the evaluation text, with the original llama-perplexity"""
    log = f"{OUT}/kl.log"
    extra = ["--chunks", str(kl_chunks)] if kl_chunks else []
    rc, _, _ = run(orig("llama-perplexity") + ["-m", gguf, "-c", "512", "-t", NT, *extra, "--kl-divergence",
                   "--kl-divergence-base", base], log, ORIG)
    m = re.search(r"Mean\s+KLD:\s+([-+0-9.eE]+)", open(log).read())
    return float(m[1]) if rc == 0 and m else None


def speed_factor(model, C):
    """time of a short run of the original tools here, relative to the machine that set the limits"""
    cal = C["calibration"]
    full = f"{MODELS}/{model}.gguf"
    r1, s1, _ = run(orig("llama-imatrix") + ["-m", full, "-f", f"{B}/calib.txt", "-c", "512", "--chunks", str(cal["chunks"]),
                    "-t", NT, "-o", f"{OUT}/cal.gguf"], f"{OUT}/cal.log", ORIG)
    r2, s2, _ = run(orig("llama-quantize") + ["--imatrix", f"{OUT}/cal.gguf", full, f"{OUT}/cal-q.gguf", "Q4_K_M", NT],
                    f"{OUT}/cal-q.log", ORIG)
    for f in ("cal.gguf", "cal-q.gguf"):
        if os.path.exists(f"{OUT}/{f}"):
            os.remove(f"{OUT}/{f}")
    if r1 or r2:
        sys.exit("the original tools failed in the calibration run")
    return (s1 + s2) / cal["seconds"][model]


def main():
    a = sys.argv[1:]
    C = json.load(open(os.environ.get("CASES", f"{B}/cases.json")))
    os.makedirs(OUT, exist_ok=True)
    names = [x for x in a if not x.startswith("--")]
    cases = [c for c in C["cases"] if not names or c["name"] in names][: 1 if "--quick" in a else None]
    R = []
    stats = {}
    for c in cases:
        m = c["model"]
        full = f"{MODELS}/{m}.gguf"
        bad = []
        if m not in stats:
            factor = speed_factor(m, C)
            base = reference_logits(m, f"{B}/eval.txt", C.get("kl_chunks"))
            s = run(cand("llama-imatrix") + ["-m", full, "-f", f"{B}/calib.txt", "-c", "512", "--chunks", str(C["chunks"]),
                    "-t", NT, "-o", f"{OUT}/{m}.stats.gguf"], f"{OUT}/{m}.stats.log", f"{WORK}/build/bin")
            stats[m] = (s, factor, base)
        s, factor, base = stats[m]
        out = f"{OUT}/{c['name']}.gguf"
        if os.path.exists(out):
            os.remove(out)
        q = run(cand("llama-quantize") + ["--imatrix", f"{OUT}/{m}.stats.gguf", "--target-size", str(c["bytes"]), full, out,
                "Q4_K_M", NT], f"{OUT}/{c['name']}.log", f"{WORK}/build/bin")
        kl = None
        if s[0] or q[0] or not os.path.exists(out):
            bad.append("failed")
        else:
            if os.path.getsize(out) > c["bytes"] + HEADER_ROOM:
                bad.append(f"size {os.path.getsize(out)}")
            kl = loss(out, base, C.get("kl_chunks"))
            if kl is None:
                bad.append("does not load in the original llama.cpp")
        limit = c["seconds"] * factor
        sec, mb = s[1] + q[1], max(s[2], q[2])
        if sec > limit:
            bad.append("too slow")
        if mb > C["memory_mb"]:
            bad.append("too much memory")
        v = 0.0
        if not bad and kl and kl < 0.99 * c["kl_now"]:
            v = max(0.0, min(1.0, math.log(c["kl_now"] / kl) / math.log(c["kl_now"] / c["kl_full"])))
        R.append(v)
        print(f"{c['name']:18s} loss {kl if kl is None else round(kl, 4)} (now {c['kl_now']}, full mark {c['kl_full']})  "
              f"statistics {s[1]:.0f} s + quantise {q[1]:.0f} s (limit {limit:.0f} s = {c['seconds']} x {factor:.2f})  "
              f"memory {mb} MB (limit {C['memory_mb']})  score {v:.3f} {' '.join(bad)}", flush=True)
        if "--keep" not in a and os.path.exists(out):
            os.remove(out)
    print("RESULT " + json.dumps({"score": round(sum(R) / len(R), 4), "cases": dict(zip([c["name"] for c in cases], [round(x, 4) for x in R]))}))


if __name__ == "__main__":
    main()
