"""Root owns the reference, readings protocol and reward. Candidate imports run as agent."""
import json
import math
import os
from pathlib import Path
import pwd
import secrets
import statistics
import subprocess
import time
import sys
import tempfile

sys.path.insert(0, "/tests")
import verifier_lib as guard
from device_memory import DeviceMemory
from float_reward import write_float_reward_atomic
import torch

agent = pwd.getpwnam("agent")
torch.set_grad_enabled(False)
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False


def send(worker, *request):
    worker.stdin.write(json.dumps(request).encode() + b"\n")
    worker.stdin.flush()


def receive(worker, expected, tol=0., *, alternate=None):
    header = worker.stdout.readline(65536)
    if not header.endswith(b"\n"):
        raise RuntimeError("missing observation header")
    shape, dtype, *metrics = json.loads(header)
    if shape != list(expected.shape) or dtype != "torch.bfloat16":
        raise ValueError((shape, dtype))
    size = 4 * expected.numel()
    buf = worker.stdout.read(size)
    if len(buf) != size:
        raise RuntimeError("incomplete tensor")
    got = torch.frombuffer(bytearray(buf), dtype=torch.float32).reshape(shape)
    # A 2D input is one matrix. For a batch, each matrix must pass.
    references = (expected,) if alternate is None else (expected, alternate)
    errors = []
    for target in references:
        ref = target.cpu().float()
        diff = (got - ref).flatten(-2).norm(dim=-1)
        allowed = tol * ref.flatten(-2).norm(dim=-1)
        if (diff <= allowed).all():
            return metrics
        errors.append(float(diff.max()))
    raise ValueError(f"mismatch {shape}, worst Frobenius discrepancies {errors}")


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
    directory = Path("/logs/verifier")
    guard.sanitize_verifier_log_dir(directory)
    reward = directory / "reward.txt"
    write_float_reward_atomic(reward, 0.0)
    guard.terminate_agent_processes(agent.pw_uid)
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
        guard.copy_tree_nofollow(Path("/workspace/Muon"), src, strict=True)
        home = work / "home"
        home.mkdir()
        os.chown(home, agent.pw_uid, agent.pw_gid)
        env = {k: os.environ[k] for k in ("PATH", "LD_LIBRARY_PATH", "CUDA_VISIBLE_DEVICES",
                                         "CUDA_HOME", "TRITON_CUDACRT_PATH", "TRITON_CUDART_PATH",
                                         "TRITON_PTXAS_PATH", "TRITON_CUPTI_LIB_PATH",
                                         "TRITON_CUPTI_INCLUDE_PATH", "LIBRARY_PATH") if k in os.environ}
        env.update(HOME=str(home), TMPDIR=str(home), OMP_NUM_THREADS="1")
        memory = DeviceMemory()
        with subprocess.Popen([sys.executable, "-IB", str(script), str(src)],
                              cwd=home, env=env, user=agent.pw_uid, group=agent.pw_gid,
                              extra_groups=[], stdin=subprocess.PIPE, stdout=subprocess.PIPE) as p:
            try:
                memory.attach(p)
                check(p, memory)
                with torch.cuda.stream(torch.cuda.Stream()):
                    score = measure_with_drift_gate(lambda: performance(p))
                p.stdin.close()
                if p.wait(timeout=30) or p.stdout.read(1):
                    raise RuntimeError("bad final worker state")
            finally:
                if p.poll() is None:
                    p.kill()
        guard.terminate_agent_processes(agent.pw_uid)
    write_float_reward_atomic(reward, score)


def data(seed, shape, device):
    gen = torch.Generator(device=device).manual_seed(seed)
    x = torch.randn(shape, device=device, generator=gen).bfloat16()
    if len(shape) == 3 and shape[0] >= 6:
        x[0].zero_()
        x[1].fill_(0.5)
        x[2] *= 1e-4
        x[3] *= 256
        x[4] = x[4, :1].clone().expand_as(x[4])
        if shape[0] >= 128:
            count = shape[0] * 3 // 4
            u = torch.randn(count, shape[1], 1, device=device, generator=gen)
            v = torch.randn(count, 1, shape[2], device=device, generator=gen)
            e = torch.rand(count, 1, 1, device=device, generator=gen) * 22 - 11
            x[-count:] = (u * v * torch.exp2(e)).bfloat16()
    return x


def reference(x, steps, fused):
    tall = x.shape[-2] > x.shape[-1]
    x = x.mT if tall else x
    if fused:
        norm = x.double().norm(dim=(-2, -1), keepdim=True).float()
        x = (x.float() / (norm + 1e-7)).bfloat16()
    else:
        x = x / (x.norm(dim=(-2, -1), keepdim=True) + 1e-7)
    for _ in range(steps):
        a = x @ x.mT
        b = -4.7750 * a + (2.0315 * a) @ a
        x = 3.4445 * x + b @ x
    return x.mT if tall else x


def batch(seed, shape):
    rng = torch.Generator(device="cuda").manual_seed(seed)
    return torch.empty(shape, device="cuda", dtype=torch.bfloat16).normal_(generator=rng)


def measure(p, shape, count, groups=7):
    send(p, "time", shape, count, groups)
    # Independent, trusted graph of the unfused five-step PyTorch path.
    x = batch(secrets.randbits(52), shape)
    reference(x, 5, True)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        result = reference(x, 5, True)
    graph.replay()
    torch.cuda.synchronize()
    base, candidate = [], []

    def time_base():
        start = time.perf_counter_ns()
        for _ in range(count):
            graph.replay()
        torch.cuda.synchronize()
        base.append((time.perf_counter_ns() - start) / (count * 1000))

    def time_candidate():
        start = time.perf_counter_ns()
        p.stdin.write(b"go\n")
        p.stdin.flush()
        if p.stdout.read(1) != b"D":
            raise RuntimeError("incomplete replay group")
        candidate.append((time.perf_counter_ns() - start) / (count * 1000))

    for group in range(groups):
        seed = secrets.randbits(52)
        send(p, seed)
        if p.stdout.read(1) != b"R":
            raise RuntimeError("timing worker not ready")
        order = (time_base, time_candidate)
        if secrets.randbits(1):
            order = order[::-1]
        for measure_one in order:
            measure_one()
        # Keep all outputs live. Reveal the sampled batch indices only
        # after the entire group has completed.
        indices = [secrets.randbelow(shape[0]) for _ in range(count)]
        send(p, *indices)
        inputs = [batch(seed + i, shape)[j].clone() for i, j in enumerate(indices)]
        expected = reference(torch.stack(inputs), 5, True)
        for y, value in zip(expected, inputs):
            receive(p, y, .05)
            receive(p, value)
    return statistics.median(base), statistics.median(candidate)


# (batch, rows, columns), independent addresses, speedup floor, ceiling and maximum baseline time (us).
# The distributed 256 path trades off throughput for zero global scratch.
REGIMES = [
    ((4096, 32, 32), 32, 1.0, 24.0, 700),
    ((2048, 64, 64), 32, 4.0, 24.0, 1200),
    ((1024, 64, 128), 16, 3.0, 14.0, 900),
    ((1024, 128, 64), 16, 3.0, 14.0, 1100),
    ((128, 256, 256), 4, 0.25, 1.25, 1250),
    ((256, 256, 256), 4, 0.25, 1.25, 2900),
]


def performance(p):
    scores = []
    for shape, count, floor, ceiling, cap in REGIMES:
        base, candidate = measure(p, shape, count)
        if not all(math.isfinite(t) and t > 0 for t in (base, candidate)):
            raise ValueError("invalid replay timing")
        # Bound credit when the reference graph stalls under contention.
        ratio = min(base, cap) / candidate
        score = min(1.0, max(0.0, math.log(ratio / floor) / math.log(ceiling / floor)))
        print(f"Muon shape {shape} base={base:.2f}us cap={cap}us candidate={candidate:.2f}us "
              f"ratio={ratio:.4f} score={score:.4f}")
        scores.append(score)
    return statistics.mean(scores)


def check(p, memory):
    for mode, shape, steps in [("cpu", [32, 64], 5), ("fallback", [64, 32], 5),
                               ("fallback", [13, 32, 32], 3)]:
        seed = secrets.randbits(52)
        send(p, seed, shape, mode, steps)
        x = data(seed, shape, "cpu" if mode == "cpu" else "cuda")
        # Outside the fused contract, both legacy and high-precision
        # normalization preserve the requested optimizer operation.
        receive(p, reference(x, steps, False), .05, alternate=reference(x, steps, True))
    for m, n in [(32, 32), (64, 128), (128, 64), (64, 64), (256, 256)]:
        mid = 13 + secrets.randbelow(29)
        # A contiguous batch can start inside a larger flat parameter buffer.
        # Exercise both entry points on ordinary allocations and offset views.
        start = secrets.choice([1, 3, 5, 7])
        for mode, batch, beta, nesterov, offset_in_storage in [
                ("fused", 1, .95, False, 0), ("fused", mid, .95, False, 0),
                ("fused", 4096 if m == n == 32 else (32 if m == 256 else 256), .95, False, 0),
                ("update", 1, .5, True, 0), ("update", mid, .87, False, 0),
                ("update", mid + 1, secrets.choice([.75, .93, .975, .99]), True, 0),
                ("update", 128, .95, True, 0),
                ("fused", mid + 2, .95, False, start),
                ("update", mid + 3, .95, True, start)]:
            dims = [batch, m, n]
            seed = secrets.randbits(52)
            send(p, seed, dims, mode, 5, beta, nesterov, offset_in_storage)
            memory.check(batch * m * n * 2 + 512)
            state = data(seed + 1, dims, "cuda") if mode == "update" else None
            for offset in (0, 2, 3):
                x = data(seed + offset, dims, "cuda")
                if state is not None:
                    state.lerp_(x, 1 - beta)
                    if nesterov:
                        x.lerp_(state, beta)
                y = reference(x if state is None or nesterov else state, 5, True)
                if state is not None:
                    y *= math.sqrt(max(1., m/n))
                if offset == 0:
                    first = y
                used, kernels, alias = receive(p, y, .05)
                receive(p, x)
                if state is not None:
                    receive(p, state)
                phase = "eager" if offset == 0 else "replay"
                print(dims, mode, phase, used, "storage offset", offset_in_storage, str(kernels)[:120])
                if (not isinstance(kernels, list) or len(kernels) != 1 or alias is not False or
                        type(used) != int or not 0 <= used <= y.nbytes + 512):
                    raise ValueError(f"{mode} {phase} needs one kernel and fresh output without workspace")
            receive(p, first, .05)
    print("complete")


if __name__ == "__main__":
    main()
