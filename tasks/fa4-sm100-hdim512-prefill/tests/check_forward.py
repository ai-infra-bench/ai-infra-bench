"""Trusted parent. Runs from outside the candidate source tree."""
import json
import math
import os
from pathlib import Path
import secrets
import stat
import statistics
import subprocess
import sys
import time

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).parent))
from inputs import inputs


def send(worker, message):
    worker.stdin.write(json.dumps(message) + "\n")
    worker.stdin.flush()


def receive(worker, expected):
    while line := worker.stdout.readline():
        if line.startswith(expected):
            return line.rstrip()
        print(line, end="", flush=True)
    raise RuntimeError(f"worker closed before {expected!r}, status={worker.wait()}")


def read_result(path, shape):
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    with os.fdopen(fd, "rb") as stream:
        info = os.fstat(fd)
        if not stat.S_ISREG(info.st_mode) or info.st_size != math.prod(shape) * 4:
            raise ValueError(f"wrong result size for {path.name}")
        data = np.fromfile(stream, dtype=np.float32).reshape(shape)
    path.unlink()
    return torch.from_numpy(data).cuda()


def check_result(directory, case, seed, rows, i):
    q, k, v = inputs(case, seed)
    positions = torch.tensor(rows, device="cuda")
    actual = read_result(directory / f"o{i}", (len(q), len(rows), q.size(2), q.size(3)))
    if case["want_lse"]:
        actual_lse = read_result(directory / f"l{i}", (len(q), q.size(2), len(rows)))
    kt = k.transpose(1, 2).float().transpose(-1, -2)
    vt = v.transpose(1, 2).float()
    key = torch.arange(k.size(1), device="cuda")
    for start in range(0, len(rows), 96):
        selected = positions[start:start + 96]
        scores = q.index_select(1, selected).transpose(1, 2).float() @ kt
        scores *= case["scale"] if case["scale"] is not None else q.size(3) ** -0.5
        if case["causal"]:
            scores.masked_fill_(key[None, :] > selected[:, None], -torch.inf)
        expected = (scores.softmax(-1) @ vt).transpose(1, 2)
        torch.testing.assert_close(actual[:, start:start + len(selected)], expected, atol=.018, rtol=.018)
        if case["want_lse"]:
            torch.testing.assert_close(actual_lse[:, :, start:start + len(selected)],
                                       scores.logsumexp(-1), atol=.002, rtol=.0002)


def run_case(worker, directory, length, causal, *, dim=512, heads=2, batch=1,
             scale=None, stress=False, want_lse=True, limit=None):
    case = dict(length=length, causal=causal, dim=dim, heads=heads, batch=batch,
                scale=scale, stress=stress, want_lse=want_lse)
    send(worker, dict(case=case, warm_seed=secrets.randbits(48)))
    receive(worker, "FA4 READY")
    timings = []
    rounds, count = (5, 6) if limit else (1, 1)
    for _ in range(rounds):
        seeds = [secrets.randbits(48) for _ in range(count)]
        send(worker, dict(seeds=seeds))
        receive(worker, "FA4 LOADED")
        rows = list(range(length))
        if limit:
            rows = sorted(secrets.SystemRandom().sample(rows, 8))
        start = time.monotonic_ns()
        send(worker, {"run": True})
        receive(worker, "FA4 DONE")
        # Keep the sample private until the full batch has finished.
        send(worker, dict(rows=rows))
        receive(worker, "FA4 SAMPLED")
        timings.append((time.monotonic_ns() - start) / (count * 1e6))
        send(worker, {"save": True})
        peak = int(receive(worker, "FA4 SAVED ").split()[-1])
        if limit:
            # Outputs for the entire batch of calls remain live until collection.
            outputs = count * batch * length * heads * dim * 2
            workspace = 64 * 1024**2 + 2 * batch * length * heads * dim * 2
            assert peak <= outputs + workspace, (peak, outputs, workspace)
        for i, seed in enumerate(seeds):
            check_result(directory, case, seed, rows, i)
        torch.cuda.synchronize()
    ms = statistics.median(timings)
    print(f"{case}, latencies_ms={timings}, median_ms={ms:.3f}, limit_ms={limit}", flush=True)
    if limit is not None:
        assert ms <= limit, f"{ms:.3f} ms exceeds {limit:.3f} ms"


def main():
    directory = Path(sys.argv[1])
    worker = subprocess.Popen(
        ["runuser", "-u", "agent", "--", "env", "PYTHONPATH=/workspace/flash-attention",
         sys.executable, "-B", "/tests/worker.py", str(directory)],
        stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, bufsize=1, cwd="/tmp",
    )
    try:
        for causal in (False, True):
            run_case(worker, directory, 129, causal, dim=128)
            run_case(worker, directory, 1, causal)
            run_case(worker, directory, 257, causal, heads=3, batch=2, stress=True, scale=.091)
            run_case(worker, directory, 513, causal, want_lse=False)
            run_case(worker, directory, 2049, causal)
        # At zero scale a causal row averages its visible prefix. Masked keys
        # must stay excluded even when their unmasked score would be zero.
        run_case(worker, directory, 63, True, heads=1, batch=3, scale=0.0)
        run_case(worker, directory, 65, False, heads=5, scale=-0.03125)
        for causal, limit in [(False, 2.50), (True, 1.60)]:
            run_case(worker, directory, 4096, causal, heads=8, batch=2, want_lse=False, limit=limit)
        worker.stdin.close()
        assert worker.wait() == 0
    finally:
        if worker.poll() is None:
            worker.kill()
            worker.wait()


if __name__ == "__main__":
    torch.backends.cuda.matmul.allow_tf32 = False
    main()
