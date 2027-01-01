"""Speed of this machine for serde-like work (runs as root, no candidate code): prints the median seconds of a fixed
mix of dense float work in PyTorch and integer loops in Numba on 8 threads, the two kinds of work a CPU codec does."""

import json
import statistics
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch
from numba import njit


@njit(nogil=True, cache=False)
def _loop(a, s0, s1):
    x = np.int64(65536)
    for i in range(s0, s1):
        f = np.int64(a[i]) + 1
        x = ((x // f) << 4) + x % f + (x >> 20)
        a[i] = np.uint16(x & 0xFFFF)
    return x


def main():
    torch.set_num_threads(8)
    g = torch.Generator().manual_seed(0)
    A = torch.randn(1024, 14336, generator=g)
    B = torch.randn(14336, 600, generator=g)
    C = torch.randn(224, 256, 256, generator=g)
    a = np.arange(1 << 24, dtype=np.uint16)
    pool = ThreadPoolExecutor(8)
    cuts = [len(a) * i // 8 for i in range(9)]

    def once():
        t = time.perf_counter()
        y = A @ B
        z = torch.bmm(C, C)
        w = (A * 0.37).round().clamp(-127, 127).to(torch.int8)
        list(pool.map(lambda i: _loop(a, cuts[i], cuts[i + 1]), range(8)))
        float(y[0, 0]) + float(z[0, 0, 0]) + int(w[0, 0])
        return time.perf_counter() - t

    for _ in range(5):
        once()
    print(json.dumps({"seconds": statistics.median(once() for _ in range(41))}))


if __name__ == "__main__":
    sys.exit(main())
