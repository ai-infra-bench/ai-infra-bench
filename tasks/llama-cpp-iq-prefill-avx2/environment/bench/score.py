#!/usr/bin/env python3
"""Public score of IQ prompt processing, measured as the verifier measures it.
Usage: python3 /bench/score.py [--quick]
Compiles /bench/iqrun.cpp against the original build in /opt/llama-orig and against yours in /workspace/llama.cpp/build
(build it first: cmake -B build $(cat /opt/llama-orig/cmake-flags.txt) && ninja -C build llama), then
  1. checks every IQ type's matrix multiplication against the float64 product of the decoded weights (plain matrices
     and experts, widths 1 to 512, plain and extra buffers): each result must be as close as the original build's;
  2. for each public model: 512-token prompts with 4 threads on the first 4 CPUs (the original build before and after
     yours), the logits, one token at a time, peak memory, and the score of the case;
  --quick: fewer widths in 1, and one model in 2.
The verifier does the same with other models and IQ types."""
import json
import os
import subprocess
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import iqlib  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
REPO, ORIG, WORK = "/workspace/llama.cpp", "/opt/llama-orig", "/tmp/iqbench"
MODELS = [f"/models/qwen3-0.6b-{t}.gguf" for t in ("IQ2_XXS", "IQ3_S", "IQ4_XS")]
LIBS = ["-lllama", "-lggml", "-lggml-base", "-lggml-cpu"]


def compile_iqrun(root: str, out: str) -> None:
    lib = f"{root}/build/bin"
    subprocess.run(["g++", "-O2", "-std=c++17", f"-I{root}/include", f"-I{root}/ggml/include", os.path.join(HERE, "iqrun.cpp"), "-o", out, f"-L{lib}", *LIBS,
                    f"-Wl,-rpath,{lib}"], check=True)


def main() -> None:
    quick = "--quick" in sys.argv
    os.makedirs(WORK, exist_ok=True)
    compile_iqrun(ORIG, f"{WORK}/iqrun-orig")
    compile_iqrun(REPO, f"{WORK}/iqrun-cand")
    subprocess.run(["gcc", "-O2", "-mavx2", os.path.join(HERE, "peak.c"), "-o", f"{WORK}/peak", "-lpthread"], check=True)
    cpus = iqlib.pick_cpus()
    orig = iqlib.Build(f"{WORK}/iqrun-orig", f"{ORIG}/build/bin", False, cpus, cwd=WORK)
    cand = iqlib.Build(f"{WORK}/iqrun-cand", f"{REPO}/build/bin", True, cpus, cwd=WORK)
    found = iqlib.isa_scan([os.path.join(f"{REPO}/build/bin", f) for f in sorted(os.listdir(f"{REPO}/build/bin")) if f.endswith(".so")])
    if found:
        print(json.dumps({"instructions_beyond_avx2": found[:5]}), flush=True)
    weights = f"{WORK}/weights.bin"
    subprocess.run([f"{WORK}/iqrun-orig", "make", weights, "1"], check=True, stdout=subprocess.DEVNULL, env={"LD_LIBRARY_PATH": f"{ORIG}/build/bin"})
    try:
        print(json.dumps({"matmul": iqlib.check_matmul(orig, cand, weights, 2, quick=quick)}), flush=True)
    except iqlib.Bad as e:
        print(json.dumps({"matmul": f"FAIL: {e}"}), flush=True)
    peak = iqlib.peak_gmacs(f"{WORK}/peak", cpus)
    print(json.dumps({"cpus": cpus, "peak_gmac_per_s": round(peak, 1)}), flush=True)
    scores = []
    for m in MODELS[:1] if quick else MODELS:
        info = iqlib.model_info(m, f"{ORIG}/gguf-py")
        ceil = iqlib.CEIL_FRACTION * peak * 1e9 / info["macs_per_token"]
        try:
            r = iqlib.bench_model(orig, cand, m, info, ceil, 3)
        except iqlib.Bad as e:
            r = {"score": 0.0, "fail": str(e)}
        scores.append(r["score"])
        print(json.dumps({"model": os.path.basename(m), **r}), flush=True)
    print(json.dumps({"mean_score": round(sum(scores) / len(scores), 4)}), flush=True)


if __name__ == "__main__":
    main()
