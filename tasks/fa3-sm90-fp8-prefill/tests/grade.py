"""Trusted parent. Never load the submitted extension in this process."""
import contextlib
import hashlib
import json
import math
import os
from pathlib import Path
import pwd
import secrets
import statistics
import subprocess
import sys
import tempfile
import time

sys.path.insert(0, "/tests")
import verifier_lib as guard
from device_memory import DeviceMemory
from float_reward import write_float_reward_atomic
from worker import inputs
import torch

AGENT = pwd.getpwnam("agent")
RNG = secrets.SystemRandom()
ROOT = Path("/workspace/flash-attention")


def isolated(home):
    env = {k: os.environ[k] for k in ("PATH", "LD_LIBRARY_PATH", "CUDA_VISIBLE_DEVICES",
                                     "CUDA_HOME", "CUDA_PATH") if k in os.environ}
    env.update(HOME=str(home), TMPDIR=str(home), OMP_NUM_THREADS="1")
    return dict(cwd=home, env=env, user=AGENT.pw_uid, group=AGENT.pw_gid, extra_groups=[])


def digest(path):
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


@contextlib.contextmanager
def worker(directory, home):
    memory = DeviceMemory()
    process = subprocess.Popen(
        [sys.executable, "-IB", str(home.parent / "worker.py"), str(directory)],
        stdin=subprocess.PIPE, stdout=subprocess.PIPE, **isolated(home))
    try:
        memory.attach(process)
        process.memory = memory
        yield process
        process.stdin.close()
        if process.wait(timeout=30) or process.stdout.read(1):
            raise RuntimeError("worker did not finish cleanly")
    finally:
        if process.poll() is None:
            process.kill()
            process.wait()


def segments(shape):
    b, nq, nk, _, _, _, *ragged = shape
    return ragged[0] if ragged else [(nq, nk)] * b


def reference(seed, shape, scale, indices, head):
    _, _, _, h, hk, kind = shape[:6]
    q, k, v, scales, *_ = inputs(seed, *shape)
    j = head // (h // hk)
    target = torch.empty((len(indices), 257), device="cuda")
    qs = ks = 0
    for i, (nq, nk) in enumerate(segments(shape)):
        # Reconstruct sequence boundaries from the challenge, independently of cu_seqlens.
        where = [r for r, idx in enumerate(indices) if qs <= idx < qs + nq]
        rows = torch.tensor([indices[r] for r in where], device="cuda", dtype=torch.long)
        query = q[:, head].float()[rows]
        key = k[ks:ks + nk, j].float()
        value = v[ks:ks + nk, j].float()
        if kind != "bf16":
            query *= scales[0][i, j]
            key *= scales[1][i, j]
            value *= scales[2][i, j]
        score = (query @ key.T) * scale
        score.masked_fill_(torch.arange(nk, device="cuda") > (rows - qs)[:, None] + nk - nq,
                           -torch.inf)
        target[where, :256] = score.softmax(-1) @ value
        target[where, 256] = score.logsumexp(-1)
        qs += nq
        ks += nk
    return target.cpu()


def send(p, data):
    p.stdin.write(json.dumps(data).encode() + b"\n")
    p.stdin.flush()


def trial(p, shape, count, scale, *, timed=False):
    b, nq, nk, h, hk, kind = shape[:6]
    seeds = [secrets.randbits(51) for _ in range(count)]
    measure_memory = kind != "bf16" and not timed
    send(p, [seeds, shape, scale, measure_memory])
    if p.stdout.read(1) != b"R":
        raise RuntimeError("worker failed before input preparation")
    # Select observations after input preparation. Include late queries in every batch.
    probes = []
    for n in range(count):
        rows = []
        offset = 0
        for length, _ in segments(shape):
            rows.extend([offset, offset + length - 1])
            rows.extend(offset + RNG.randrange(length) for _ in range(2 if timed else 20))
            offset += length
        probes.append((rows, RNG.randrange(h)))
    size = count * len(rows) * 257 * 4
    packet = json.dumps(probes).encode() + b"\n"
    start = time.perf_counter_ns()
    # Send no probe coordinates until the worker has finished the full batch.
    p.stdin.write(b"go\n")
    p.stdin.flush()
    if measure_memory:
        count_q = sum(nq for nq, _ in segments(shape))
        limit = count_q * h * (256 * 2 + 4) + 8 * 1024**2
        for _ in seeds:
            p.memory.check(limit)
    if p.stdout.read(1) != b"D":
        raise RuntimeError("incomplete forward batch")
    p.stdin.write(packet)
    p.stdin.flush()
    buf = p.stdout.read(size)
    elapsed = (time.perf_counter_ns() - start) / 1000 / count
    if len(buf) != size:
        raise RuntimeError("missing output from worker")
    got = torch.frombuffer(bytearray(buf), dtype=torch.float32).reshape(count, -1, 257)
    if not got.isfinite().all():
        raise ValueError("nonfinite output")
    worst = 0.
    for n, (idx, head) in enumerate(probes):
        expected = reference(seeds[n], shape, scale, idx, head)
        rel = ((got[n, :, :-1] - expected[:, :-1]).norm(dim=1)
               / expected[:, :-1].norm(dim=1).clamp_min(1e-3)).max().item()
        lse = (got[n, :, -1] - expected[:, -1]).abs().max().item()
        worst = max(worst, rel)
        limit = 0.02 if kind in ("uniform", "drift", "bf16", "plateau") else 0.065
        if rel > limit or lse > 0.04:
            raise ValueError(f"{shape} relative L2 {rel:.6f} LSE error {lse:.6f}")
    if not timed:
        print(f"checked {shape} relative L2 {worst:.6f}")
    return elapsed


def grade(original, candidate):
    for kind in ("bf16", "random"):
        for h, hk in [(8, 8), (16, 2)]:
            n = RNG.randrange(173, 713)
            trial(candidate, [2, n, n, h, hk, kind], 2, RNG.uniform(.043, .071))
            lengths = [(1, 137), (n, n), (37, n + 379), (129, n + 7)]
            RNG.shuffle(lengths)
            trial(candidate, [4, n, n + 379, h, hk, kind, lengths], 2, RNG.uniform(.043, .071))
    # With max_seqlen_q == 1, FA3 dispatches causal suffixes through
    # its noncausal specialization. A single short row in a ragged batch
    # cannot exercise that dispatch when another sequence is longer.
    for kind in ("bf16", "uniform", "drift", "random"):
        trial(candidate, [1, 1, 8193, 8, 8, kind], 1, 1/16)
        trial(candidate, [1, 1, 131072, 16, 2, kind], 1, 1/16)
    # Check probability normalization on both dispatch paths and head layouts.
    for h, hk in [(16, 2), (8, 8)]:
        trial(candidate, [1, 128, 32768, h, hk, "plateau"], 1, 1/16)
        trial(candidate, [1, 1, 16397, h, hk, "plateau"], 1, 1/16)
    for nq, nk in [(8192, 8192), (16384, 16384), (128, 131072)]:
        for kind in ("uniform", "drift", "random"):
            trial(candidate, [1, nq, nk, 16, 2, kind], 1, 1/16)
    return measure_with_drift_gate(lambda: performance(original, candidate))


def performance(original, candidate):
    ratios = []
    for b, n in [(4, 2048), (2, 4096), (1, 8192), (1, 16384)]:
        shape = [b, n, n, 16, 2, "random"]
        workloads = {original: shape[:-1] + ["bf16"], candidate: shape}
        samples = {original: [], candidate: []}
        for p in samples:
            trial(p, workloads[p], 4, 1/16)
        for _ in range(7):
            for p in RNG.sample(list(samples), 2):
                samples[p].append(trial(p, workloads[p], 6, 1/16, timed=True))
        base, new = [statistics.median(s) for s in samples.values()]
        ratios.append(base / new)
        print(f"B={b} S={n} baseline={base:.2f}us candidate={new:.2f}us ratio={base/new:.3f}")
    gm = statistics.geometric_mean(ratios)
    print(f"geometric mean {gm:.4f}")
    device = torch.cuda.get_device_name().upper()
    if "H20" in device:
        bounds = (1.25, 2.10)
    elif "H100" in device:
        bounds = (1.00, 1.40)
    else:
        raise RuntimeError(f"unsupported GPU {device}")
    return roofline(ratios, *bounds)


def roofline(ratios, floor, ceiling):
    if len(ratios) != 4 or any(not math.isfinite(r) or r <= 0 for r in ratios):
        raise ValueError("invalid prefill timings")
    width = math.log(ceiling / floor)
    scores = [min(1.0, max(0.0, math.log(r / floor) / width)) for r in ratios]
    print("shape scores", scores)
    return statistics.mean(scores)


def gpu_baseline_ms():
    """Time a fixed BF16 GEMM in the trusted parent on the leased GPU."""
    rng = torch.Generator(device="cuda").manual_seed(0)
    a, b = [torch.randn((4096, 4096), device="cuda", dtype=torch.bfloat16,
                        generator=rng) for _ in range(2)]
    out = torch.empty_like(a)
    start = torch.cuda.Event(enable_timing=True)
    stop = torch.cuda.Event(enable_timing=True)
    # Warm up the library and clocks equally on both sides of the benchmark.
    for _ in range(64):
        torch.mm(a, b, out=out)
    samples = []
    for _ in range(7):
        start.record()
        for _ in range(16):
            torch.mm(a, b, out=out)
        stop.record()
        stop.synchronize()
        samples.append(start.elapsed_time(stop))
    return statistics.median(samples)


def measure_with_drift_gate(benchmark):
    """Discard unstable timing rounds. Never retry correctness failures."""
    for attempt in range(1, 4):
        before = gpu_baseline_ms()
        score = benchmark()
        after = gpu_baseline_ms()
        if not all(math.isfinite(t) and t > 0 for t in (before, after)):
            raise ValueError("invalid GPU baseline timing")
        drift_ratio = abs(after - before) / min(before, after)
        print(f"GPU baseline attempt={attempt} pre={before:.4f}ms "
              f"post={after:.4f}ms drift={drift_ratio:.2%}")
        if drift_ratio <= 0.15:
            return score
        # Each call rebuilds the complete timing sample with fresh inputs.
        if attempt < 3:
            time.sleep(0.1)
    raise RuntimeError("GPU baseline drift exceeded 15% on all three attempts")


def main():
    log = Path("/logs/verifier")
    guard.sanitize_verifier_log_dir(log)
    reward = log / "reward.txt"
    write_float_reward_atomic(reward, 0.0)
    # CUDA compiler and driver teardown can outlast the default half-second
    # window after an agent timeout. Still require two clean process scans.
    guard.terminate_agent_processes(AGENT.pw_uid, max_rounds=200)
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    print(torch.cuda.get_device_name(), torch.__version__)
    with tempfile.TemporaryDirectory(dir="/tmp") as tmp:
        work = Path(tmp)
        work.chmod(0o711)
        # Expose only the observation script in a root-owned directory.
        script = work / "worker.py"
        # verifier-allow: source-scan (Stage the trusted worker for the agent while /tests stays private.)
        script.write_bytes(Path("/tests/worker.py").read_bytes())
        script.chmod(0o444)
        src = work / "src"
        print(guard.copy_tree_nofollow(ROOT, src, strict=True, ignore_names=(".git", "__pycache__", "build"))["files_copied"],
              "files in source snapshot")
        home = work / "home"
        home.mkdir()
        os.chown(home, AGENT.pw_uid, AGENT.pw_gid)
        build = home / "build"
        subprocess.run([sys.executable, "-IB", "/opt/fa3/build.py", str(src), str(build)],
                       check=True, timeout=3600, **isolated(home))
        guard.terminate_agent_processes(AGENT.pw_uid)
        frozen = work / "compiled"
        guard.copy_tree_nofollow(build, frozen, strict=True)
        print("extension", digest(frozen / "flash_attn_3_cuda.so"))
        with worker("/opt/fa3/original", home) as original, worker(frozen, home) as candidate:
            score = grade(original, candidate)
        guard.terminate_agent_processes(AGENT.pw_uid)
    write_float_reward_atomic(reward, score)


if __name__ == "__main__":
    main()
