"""Root owns the reference, readings protocol and reward. Candidate imports run as agent."""
import json
import math
import select
import statistics
import time
import os
from pathlib import Path
import pwd
import secrets
import subprocess
import sys
import tempfile

sys.path.insert(0, "/tests")
import verifier_lib as guard
from device_memory import DeviceMemory
from float_reward import write_float_reward_atomic
import torch
import triton
import triton.language as tl

agent = pwd.getpwnam("agent")
torch.set_num_threads(1)
torch.set_grad_enabled(False)
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False


def send(worker, *request):
    worker.stdin.write(json.dumps(request).encode() + b"\n")
    worker.stdin.flush()


def receive(worker, expected, tol=0.):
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
    ref = expected.cpu().float()
    diff = (got - ref).flatten(1).norm(dim=1)
    allowed = tol * ref.flatten(1).norm(dim=1)
    if tol:
        allowed.clamp_min_(1e-6)
    if not (diff <= allowed).all():
        raise ValueError(f"mismatch {shape}, worst L2 discrepancy {float(diff.max())}")
    return metrics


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
        guard.copy_tree_nofollow(Path("/workspace/ao"), src, strict=True)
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
                score = check(p, memory)
                p.stdin.close()
                if p.wait(timeout=30) or p.stdout.read(1):
                    raise RuntimeError("bad final worker state")
            finally:
                if p.poll() is None:
                    p.kill()
        guard.terminate_agent_processes(agent.pw_uid)
    write_float_reward_atomic(reward, score)


def reference(seed, m, n, k, bias, scale_seed=None, *, operands=False):
    rng = torch.Generator(device="cuda").manual_seed(seed)
    def operand(rows):
        x = torch.randn(rows, k, device="cuda", generator=rng) * 48
        x[:, 0] = 448
        if rows > 1:
            x[0].zero_()
        s = torch.randint(115, 140, (rows, k//32), device="cuda",
                          dtype=torch.uint8, generator=rng)
        return x.clamp(-448, 448).to(torch.float8_e4m3fn).float(), s
    a, sa = operand(m)
    b, sb = operand(n)
    if operands:
        return a.to(torch.float8_e4m3fn), sa, b.to(torch.float8_e4m3fn), sb
    if scale_seed is not None and scale_seed != seed:
        rng.manual_seed(scale_seed)
        _, sa = operand(m)
        _, sb = operand(n)
    def decode(x, scale):
        return torch.ldexp(x.view(len(x), -1, 32), scale.int().unsqueeze(-1)-127).view_as(x)
    y = decode(a, sa) @ decode(b, sb).T
    return y + (torch.arange(n, device="cuda") % 13 - 6) if bias else y


@triton.jit
def _block_mm(A, SA, B, SB, C, M: tl.constexpr, N: tl.constexpr,
              K: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr):
    i = tl.program_id(0) * BM + tl.arange(0, BM)
    j = tl.program_id(1) * BN + tl.arange(0, BN)
    acc = tl.full((BM, BN), 0., tl.float32)
    for block in range(K // 32):
        ix = block * 32 + tl.arange(0, 32)
        a = tl.load(A + i[:, None] * K + ix[None, :])
        b = tl.load(B + j[:, None] * K + ix[None, :])
        sa = tl.load(SA + i * (K // 32) + block)
        sb = tl.load(SB + j * (K // 32) + block)
        x = (sa.to(tl.int32) << 23).to(tl.float32, bitcast=True)
        w = (sb.to(tl.int32) << 23).to(tl.float32, bitcast=True)
        part = tl.dot(a, tl.trans(b), max_num_imprecise_acc=32)
        acc += part * x[:, None] * w[None, :]
    tl.store(C + i[:, None] * N + j[None, :], acc)


def block_mm(a, sa, b, sb):
    m, k = a.shape
    n = b.size(0)
    bm, bn = min(64, m), 64
    y = torch.empty((m, n), device=a.device, dtype=torch.bfloat16)
    _block_mm[(m // bm, n // bn)](a, sa, b, sb, y, m, n, k, bm, bn,
                                  num_warps=4, num_stages=3)
    return y


def measure(p, m, n, k):
    # Both paths start with compressed operands. Keep reference code,
    # compilation and time measurements in the parent process.
    count = 32
    seeds = [secrets.randbits(52) for _ in range(count)]
    pairs = [reference(seed, m, n, k, False, operands=True) for seed in seeds]
    for _ in range(3):
        for pair in pairs:
            block_mm(*pair)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        outputs = [block_mm(*pair) for pair in pairs]
    for _ in range(3):
        graph.replay()
    torch.cuda.synchronize()
    expected = reference(seeds[0], m, n, k, False)
    err = (outputs[0].float() - expected).norm(dim=1)
    if not (err <= (.005 * expected.norm(dim=1)).clamp_min(1e-6)).all():
        raise ValueError("block reference mismatch")
    send(p, "graph", m, n, k, seeds)
    timings = {"direct": [], "mx": []}
    for _ in range(9):
        index = secrets.randbelow(count)
        seeds[index] = secrets.randbits(52)
        order = secrets.SystemRandom().sample(list(timings), 2)
        for kind in order:
            # Make each process's CUDA context current before its timed replay.
            # Both paths overwrite the outputs and synchronize outside the timer.
            if kind == "direct":
                for out in outputs:
                    out.fill_(float("nan"))
                torch.cuda.synchronize()
            else:
                send(p, index, seeds[index])
                if p.stdout.read(1) != b"R":
                    raise RuntimeError("candidate graph was not prepared")
            start = time.perf_counter_ns()
            if kind == "direct":
                graph.replay()
                torch.cuda.synchronize()
            else:
                p.stdin.write(b"run\n")
                p.stdin.flush()
                # Poll only during the timed handshake to limit scheduler jitter.
                deadline = time.monotonic() + 0.05
                while time.monotonic() < deadline and not select.select([p.stdout], [], [], 0)[0]:
                    pass
                if p.stdout.read(1) != b"D":
                    raise RuntimeError("incomplete graph replay")
            timings[kind].append((time.perf_counter_ns() - start) / (count * 1000))
        probes = [index, (index + 1 + secrets.randbelow(count - 1)) % count]
        send(p, *probes)
        for probe in probes:
            receive(p, reference(seeds[probe], m, n, k, False), .005)
    direct, mx = (statistics.median(v) for v in timings.values())
    print(f"M={m} N={n} K={k} direct={direct:.2f}us mx={mx:.2f}us ratio={direct/mx:.3f}")
    return direct / mx


PROJECTIONS = [(16, 11008, 4096), (32, 11008, 4096), (64, 11008, 4096),
               (64, 16384, 4096), (128, 11008, 4096),
               (16, 4096, 11008), (32, 4096, 11008), (64, 4096, 11008)]


def performance(p):
    with torch.cuda.stream(torch.cuda.Stream()):
        ratios = [measure(p, *shape) for shape in PROJECTIONS]
    if len(ratios) != len(PROJECTIONS) or any(not math.isfinite(r) or r <= 0 for r in ratios):
        raise ValueError("invalid projection timings")
    floor, ceiling = 1.25, 4.0
    width = math.log(ceiling / floor)
    scores = [min(1.0, max(0.0, math.log(r / floor) / width)) for r in ratios]
    print(f"geometric mean {statistics.geometric_mean(ratios):.4f}")
    print("shape scores", scores)
    return statistics.mean(scores)


def check(p, memory):
    cases = [(7, 64, 256, True), (8, 32, 512, False), (17, 4096, 4096, True),
             (1, 4096, 11008, False), (128, 16384, 4096, False),
             (128, 16384, 11008, False)]
    cases.extend((*shape, False) for shape in PROJECTIONS)
    cases.extend([(33, 4097, 11008, False), (65, 8192, 11008, False)])
    for k in (4096, 11008):
        cases.append((17 + secrets.randbelow(110), 8201 + secrets.randbelow(42), k, False))

    # Scale and payload allocations can have independent alignment even
    # when the dimensions are multiples of the kernel's tile sizes.
    probes = [(case, [secrets.choice([1, 3, 5, 7]) for _ in range(4)]
               if case[1] % 16 else [0] * 4) for case in cases]
    probes.extend([
        ((32, 11008, 4096, False), [0, 1, 0, 3]),
        ((64, 8192, 11008, False), [5, 0, 0, 0]),
        ((64, 8193, 11008, False), [0, 0, 7, 0]),
    ])
    for (m, n, k, bias), offsets in probes:
        seed = secrets.randbits(52)
        send(p, m, n, k, seed, bias, offsets)
        if not bias and k >= 4096:
            memory.check(2 * 1024**2 + m * n * 2)
        expected = reference(seed, m, n, k, bias)
        used, changed = receive(p, expected, .005)
        if changed != 0:
            raise ValueError("operands changed")
        print(m, n, k, "allocated", used)
        if bias or k < 4096:
            continue
        budget = 2*1024**2 + m*n*2
        if type(used) != int or not 0 <= used <= budget:
            raise ValueError("temporary memory budget exceeded")
        for payload in (seed, seed + 2):
            fresh = reference(payload, m, n, k, False, scale_seed=seed + 1)
            captured, changed = receive(p, fresh, .005)
            if type(captured) != int or not 0 <= captured <= budget:
                raise ValueError(f"graph temporary memory budget exceeded: {captured} > {budget}")
            if changed != 0:
                raise ValueError("operands changed on replay")
        receive(p, expected, .005)
    return measure_with_drift_gate(lambda: performance(p))


if __name__ == "__main__":
    main()
