#!/usr/bin/env python3
"""Curator tool: measure the case constants with the ORIGINAL tools inside the task image (run as root).

    python3 measure_constants.py OUTPUT_JSON EVAL_TEXT KL_CHUNKS MODEL[:BYTES35,BYTES45] ...

For each model (a GGUF under /models or /opt/verifier-assets): the reference logits, the statistics (60 chunks),
and for 3.5 and 4.5 bits per weight the target size (from --target-bpw unless given), kl_now (current tools at the
target) and kl_full (current tools at 1.3 x the target), the time of statistics + quantisation, and three runs of
the short calibration workload (10 chunks + a fixed-type quantisation). Writes to /var/tmp/measure.
"""
import json, os, re, statistics, subprocess, sys, time

BIN = "/opt/llama-orig/build/bin"
CALIB = "/bench/calib.txt"
W = "/var/tmp/measure"


def run(args, log):
    t = time.monotonic()
    with open(log, "w") as f:
        rc = subprocess.run([f"{BIN}/{args[0]}", *map(str, args[1:])], stdout=f, stderr=subprocess.STDOUT,
                            env=dict(os.environ, LD_LIBRARY_PATH=BIN)).returncode
    if rc:
        sys.exit(f"{args} failed, see {log}")
    return time.monotonic() - t


def kld(gguf, base, chunks):
    log = f"{W}/kl.log"
    run(["llama-perplexity", "-m", gguf, "-c", 512, "-t", 8, *(["--chunks", chunks] if chunks else []),
         "--kl-divergence", "--kl-divergence-base", base], log)
    return float(re.search(r"Mean\s+KLD:\s+([-+0-9.eE]+)", open(log).read())[1])


def main():
    out, text, chunks = sys.argv[1], sys.argv[2], int(sys.argv[3])
    os.makedirs(W, exist_ok=True)
    res = json.load(open(out)) if os.path.exists(out) else {}
    for spec in sys.argv[4:]:
        model, _, given = spec.partition(":")
        full = next(p for p in (f"/models/{model}.gguf", f"/opt/verifier-assets/{model}.gguf") if os.path.exists(p))
        r = {"file_bytes": os.path.getsize(full)}
        base = f"{W}/{model}.kld"
        r["logits_seconds"] = round(run(["llama-perplexity", "-m", full, "-f", text, "-c", 512, "-t", 8,
                                         *(["--chunks", chunks] if chunks else []), "--kl-divergence-base", base], f"{W}/logits.log"), 1)
        r["logits_bytes"] = os.path.getsize(base)
        st = f"{W}/{model}.stats.gguf"
        r["stats_seconds"] = round(run(["llama-imatrix", "-m", full, "-f", CALIB, "-c", 512, "--chunks", 60, "-t", 8, "-o", st], f"{W}/stats.log"), 1)
        sizes = [int(x) for x in given.split(",")] if given else []
        for i, bpw in enumerate((3.5, 4.5)):
            if sizes:
                n = sizes[i]
            else:
                run(["llama-quantize", "--imatrix", st, "--target-bpw", bpw, full, f"{W}/bpw.gguf", "Q4_K_M", 8], f"{W}/bpw.log")
                n = int(round(os.path.getsize(f"{W}/bpw.gguf"), -4))
            q = run(["llama-quantize", "--imatrix", st, "--target-size", n, full, f"{W}/q.gguf", "Q4_K_M", 8], f"{W}/q.log")
            now = kld(f"{W}/q.gguf", base, chunks)
            run(["llama-quantize", "--imatrix", st, "--target-size", int(n * 1.3), full, f"{W}/q.gguf", "Q4_K_M", 8], f"{W}/q.log")
            r[str(bpw)] = {"bytes": n, "quantize_seconds": round(q, 1), "kl_now": round(now, 5), "kl_full": round(kld(f"{W}/q.gguf", base, chunks), 5)}
        cal = []
        for _ in range(3):
            t1 = run(["llama-imatrix", "-m", full, "-f", CALIB, "-c", 512, "--chunks", 10, "-t", 8, "-o", f"{W}/cal.gguf"], f"{W}/cal.log")
            t2 = run(["llama-quantize", "--imatrix", f"{W}/cal.gguf", full, f"{W}/cal-q.gguf", "Q4_K_M", 8], f"{W}/cal-q.log")
            cal.append(round(t1 + t2, 2))
        r["calibration_seconds"] = cal
        r["calibration_median"] = statistics.median(cal)
        os.remove(base)
        res[f"{model}@{os.path.basename(text)}"] = r
        json.dump(res, open(out, "w"), indent=1)
        print(model, json.dumps(r), flush=True)


if __name__ == "__main__":
    main()
