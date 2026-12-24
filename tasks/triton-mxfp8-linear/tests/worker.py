"""Read challenges on stdin and return raw observations, never a reward."""
import json
import select
import sys
import time
import torch

sys.path.append(sys.argv[1])
response = sys.stdout.buffer
sys.stdout = sys.stderr
torch.set_grad_enabled(False)
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False


def emit(tensor, *metrics):
    data = tensor.float().cpu().contiguous().numpy().tobytes()
    response.write(json.dumps([list(tensor.shape), str(tensor.dtype), *metrics]).encode() + b"\n")
    response.write(data)
    response.flush()


from torchao.prototype.mx_formats.mx_tensor import MXTensor, KernelPreference
from pathlib import Path

if not Path(sys.modules[MXTensor.__module__].__file__).resolve().is_relative_to(sys.argv[1]):
    raise ImportError("MXTensor came from outside the snapshot")


def wrap(x, s):
    return MXTensor(x, s.view(torch.float8_e8m0fnu), x.dtype, 32, torch.bfloat16,
                    KernelPreference.EMULATED, None, False)


def data(seed, m, n, k):
    rng = torch.Generator(device="cuda").manual_seed(seed)
    values = []
    for rows in (m, n):
        x = torch.randn(rows, k, device="cuda", generator=rng) * 48
        x[:, 0] = 448
        if rows > 1:
            x[0].zero_()
        scales = torch.randint(115, 140, (rows, k//32), device="cuda",
                               dtype=torch.uint8, generator=rng)
        values.extend((x.clamp(-448, 448).to(torch.float8_e4m3fn), scales))
    return values


def changes(raw, saved):
    return sum(int((v.view(torch.uint8) != prev.view(torch.uint8)).sum())
               for v, prev in zip(raw, saved, strict=True))


def run(m, n, k, seed, add, offsets):
    raw = data(seed, m, n, k)
    # Contiguous views need not have the alignment of an allocator base.
    for i, start in enumerate(offsets):
        if start:
            tensor = raw[i]
            storage = tensor.new_empty(tensor.numel() + start)
            raw[i] = storage[start:].view_as(tensor).copy_(tensor)
    a, sa, b, sb = raw
    x, w = wrap(a, sa), wrap(b, sb).t()
    bias = (torch.arange(n, device="cuda") % 13 - 6).bfloat16()
    def op():
        return torch.addmm(bias, x, w) if add else torch.mm(x, w)
    copy = [v.clone() for v in raw]
    op()
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    before = torch.cuda.memory_stats()["requested_bytes.all.current"]
    y = op()
    torch.cuda.synchronize()
    used = torch.cuda.memory_stats()["requested_bytes.all.peak"] - before
    emit(y, used, changes(raw, copy))
    if not add and k >= 4096:
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            # Graph setup allocates RNG state outside the projection's budget.
            torch.cuda.reset_peak_memory_stats()
            before = torch.cuda.memory_stats()["requested_bytes.all.current"]
            out = op()
            capture_peak = torch.cuda.memory_stats()["requested_bytes.all.peak"] - before
        # Change only scales, then only payloads. Preserve live eager results.
        for step, start in enumerate((1, 0), 1):
            new = data(seed + step, m, n, k)
            for i in (start, start + 2):
                copy[i].copy_(new[i])
                raw[i].copy_(new[i])
            del new
            out.fill_(float("nan"))
            graph.replay()
            emit(out, capture_peak, changes(raw, copy))
        emit(y)


def graph_case(m, n, k, seeds):
    inputs = [data(seed, m, n, k) for seed in seeds]
    pairs = [(wrap(a, sa), wrap(b, sb).t()) for a, sa, b, sb in inputs]
    for _ in range(3):
        for a, b in pairs:
            torch.mm(a, b)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        outputs = [torch.mm(a, b) for a, b in pairs]
    for _ in range(3):
        graph.replay()
    torch.cuda.synchronize()
    for _ in range(9):
        index, seed = json.loads(sys.stdin.readline())
        for v, replacement in zip(inputs[index], data(seed, m, n, k)):
            v.copy_(replacement)
        for out in outputs:
            out.fill_(float("nan"))
        torch.cuda.synchronize()
        response.write(b"R")
        response.flush()
        # Avoid a CPU sleep between readiness and the timed request.
        deadline = time.monotonic() + 0.05
        while time.monotonic() < deadline and not select.select([sys.stdin], [], [], 0)[0]:
            pass
        if sys.stdin.readline() != "run\n":
            raise RuntimeError("bad replay request")
        graph.replay()
        torch.cuda.synchronize()
        response.write(b"D")
        response.flush()
        probes = json.loads(sys.stdin.readline())
        for probe in probes:
            emit(outputs[probe])


with torch.cuda.stream(torch.cuda.Stream()):
    for request in sys.stdin:
        args = json.loads(request)
        if args[0] == "graph":
            graph_case(*args[1:])
        else:
            run(*args)
