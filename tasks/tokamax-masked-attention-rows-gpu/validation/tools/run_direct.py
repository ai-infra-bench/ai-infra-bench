"""Runs this task's verifier cases directly, without Docker, Harbor, root or the agent user.

For a GPU box without Docker. It uses the verifier's own case generators, float64 reference and
harness from ../../tests: the 24 float32 cases run on JAX's CPU backend and the split-K Pallas
Mosaic GPU cases on CUDA, each platform in its own subprocess, exactly as the verifier does. There
is no privilege separation here, so this checks behaviour only; the anti-cheat controls
(neg-spoof-reward-and-exit, neg-planted-sitecustomize) are only meaningful under Harbor.

Usage (from the repository root, inside the venv that has the locked packages):

    python tasks/tokamax-masked-attention-rows-gpu/validation/tools/run_direct.py \
        --tokamax /path/to/tokamax-at-base [--patch PATCH] [--seed N]

``--patch`` is applied to a scratch copy of the tokamax checkout (for example
solution/oracle.patch or validation/patches/<case>.patch); the checkout itself is not modified.
Exit status 0 means every case passed (reward 1), 1 means at least one failed (reward 0).
"""

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
TESTS = os.path.normpath(os.path.join(HERE, "..", "..", "tests"))
sys.path.insert(0, TESTS)

sys.stdout.reconfigure(line_buffering=True)

import numpy as np  # noqa: E402
import test_masked_rows as t  # noqa: E402


def run_platform(cases, platform, src, work):
    spec_path = os.path.join(work, f"spec-{platform}.json")
    result_path = os.path.join(work, f"result-{platform}.json")
    spec = {"cases": [
        {"id": name, **{k: c[k] for k in c if k not in ("arrays", "platform", "tol")},
         "arrays": {n: t._encode(x) for n, x in c["arrays"].items()}}
        for name, c in cases.items()
    ]}
    with open(spec_path, "w") as stream:
        json.dump(spec, stream)
    env = dict(os.environ, PYTHONPATH=src, JAX_PLATFORMS=platform, PYTHONDONTWRITEBYTECODE="1")
    if platform == "cuda":
        env["XLA_PYTHON_CLIENT_PREALLOCATE"] = "false"
    proc = subprocess.run([sys.executable, os.path.join(TESTS, "attention_harness.py"), spec_path, result_path],
                          cwd=src, env=env)
    if proc.returncode != 0 or not os.path.exists(result_path):
        raise SystemExit(f"harness failed on {platform} (exit code {proc.returncode})")
    with open(result_path) as stream:
        return json.load(stream)


def check(case, got):
    if "error" in got:
        return got["error"][:200]
    for key, want in t._reference(case).items():
        if key not in got:
            return f"missing {key}"
        have = t._decode(got[key])
        if have.shape != want.shape:
            return f"{key} shape {have.shape} != {want.shape}"
        if not np.all(np.isfinite(have)):
            return f"{key}: {int(np.sum(~np.isfinite(have)))} non-finite values"
        tol = case.get("tol")
        bound = (t.ATOL + t.RTOL * np.abs(want)) if tol is None else (tol + tol * np.abs(want))
        err = np.abs(have - want)
        if (err > bound).any():
            return f"{key}: {int((err > bound).sum())} elements out of tolerance (max abs error {float(err.max()):.3g})"
    return None


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--tokamax", required=True, help="tokamax checkout at the task's base commit")
    parser.add_argument("--patch", help="patch to apply to a scratch copy first")
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--cpu-only", action="store_true", help="skip the CUDA cases")
    args = parser.parse_args()

    seed = args.seed if args.seed is not None else int.from_bytes(os.urandom(8), "little")
    print(f"seed: {seed}")
    rng = np.random.default_rng(seed)
    cpu_cases = {f"{e}-{s}": t._make_case(e, s, rng) for e in t.ENTRIES for s in t.SCENARIOS}
    gpu_cases = {} if args.cpu_only else {f"{t.GPU_ENTRY}-{s}": t._make_gpu_case(s, rng) for s in t.GPU_SCENARIOS}

    with tempfile.TemporaryDirectory() as work:
        src = os.path.join(work, "tokamax")
        shutil.copytree(args.tokamax, src, symlinks=True)
        if args.patch:
            subprocess.run(["git", "apply", os.path.abspath(args.patch)], cwd=src, check=True)
        results = run_platform(cpu_cases, "cpu", src, work)
        if gpu_cases:
            results.update(run_platform(gpu_cases, "cuda", src, work))

    failures = 0
    for name, case in {**cpu_cases, **gpu_cases}.items():
        problem = check(case, results.get(name, {"error": "missing result"}))
        failures += problem is not None
        print(f"{'FAIL' if problem else 'PASS'}  {name}" + (f"  -- {problem}" if problem else ""))
    total = len(cpu_cases) + len(gpu_cases)
    print(f"\n{total - failures}/{total} cases passed; reward {int(failures == 0)}")
    return 0 if failures == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
