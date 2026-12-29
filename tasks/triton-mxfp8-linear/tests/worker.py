"""Read challenges on stdin and return raw observations, never a reward."""


def main():
    import fcntl
    import json
    import os
    import struct
    import sys

    # Move both ends of the protocol away from native stdin/stdout before
    # loading any CUDA library. Neither descriptor survives exec.
    rx = fcntl.fcntl(0, fcntl.F_DUPFD_CLOEXEC, 3)
    tx = fcntl.fcntl(1, fcntl.F_DUPFD_CLOEXEC, 3)
    os.dup2(2, 1)
    with open(os.devnull, "rb") as empty:
        os.dup2(empty.fileno(), 0)
    read, write = os.read, os.write
    loads, dumps = json.loads, json.dumps
    pack = struct.pack
    buffer = bytearray()

    def line():
        while b"\n" not in buffer:
            chunk = read(rx, 8192)
            if not chunk:
                if buffer:
                    raise EOFError("short request")
                return b""
            buffer.extend(chunk)
        stop = buffer.index(10) + 1
        message = bytes(buffer[:stop])
        del buffer[:stop]
        return message

    def send(data):
        view = memoryview(data)
        while view:
            n = write(tx, view)
            if n <= 0:
                raise OSError("short observation write")
            view = view[n:]

    import torch

    Tensor = torch.Tensor
    synchronize = torch.cuda.synchronize
    stats = torch.cuda.memory_stats
    reset_peak = torch.cuda.reset_peak_memory_stats

    def measured(call):
        synchronize()
        reset_peak()
        before = stats()
        send(b"M")
        if line() != b"measure\n":
            raise RuntimeError("missing measurement request")
        result = call()
        synchronize()
        after = stats()
        requested = after["requested_bytes.all.peak"] - before["requested_bytes.all.current"]
        growth = after["reserved_bytes.all.peak"] - before["reserved_bytes.all.current"]
        send(pack("<QQ", requested, growth))
        if line() != b"resume\n":
            raise RuntimeError("missing measurement acknowledgement")
        return result, requested

    torch.empty(1, device="cuda")
    send(b"I")
    if line() != b"ready\n":
        raise RuntimeError("missing parent acknowledgement")

    Graph = torch.cuda.CUDAGraph
    replay = Graph.replay
    to_float = torch._C._TensorBase.float

    def checked(out):
        if type(out) is not Tensor:
            raise TypeError("expected a plain torch.Tensor")
        return out

    sys.path.append(sys.argv[1])
    torch.set_grad_enabled(False)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False

    def emit(tensor, *metrics):
        data = to_float(checked(tensor)).cpu().contiguous().numpy().tobytes()
        send(dumps([list(tensor.shape), str(tensor.dtype), *metrics]).encode() + b"\n")
        send(data)

    from pathlib import Path
    import select
    import time

    poll = select.select
    clock = time.monotonic
    capture = torch.cuda.graph
    from torchao.prototype.mx_formats.mx_tensor import MXTensor, KernelPreference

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
            return checked(torch.addmm(bias, x, w) if add else torch.mm(x, w))
        copy = [v.clone() for v in raw]
        op()
        if not add and k >= 4096:
            y, used = measured(op)
        else:
            y, used = op(), 0
        emit(y, used, changes(raw, copy))
        if not add and k >= 4096:
            graph = Graph()
            with capture(graph):
                # Graph setup allocates RNG state outside the projection's budget.
                reset_peak()
                before = stats()["requested_bytes.all.current"]
                out = op()
                capture_peak = stats()["requested_bytes.all.peak"] - before
            # Change only scales, then only payloads. Preserve live eager results.
            for step, start in enumerate((1, 0), 1):
                new = data(seed + step, m, n, k)
                for i in (start, start + 2):
                    copy[i].copy_(new[i])
                    raw[i].copy_(new[i])
                del new
                out.fill_(float("nan"))
                replay(graph)
                emit(out, capture_peak, changes(raw, copy))
            emit(y)

    def graph_case(m, n, k, seeds):
        inputs = [data(seed, m, n, k) for seed in seeds]
        pairs = [(wrap(a, sa), wrap(b, sb).t()) for a, sa, b, sb in inputs]
        for _ in range(3):
            for a, b in pairs:
                checked(torch.mm(a, b))
        graph = Graph()
        with capture(graph):
            outputs = [checked(torch.mm(a, b)) for a, b in pairs]
        for _ in range(3):
            replay(graph)
        synchronize()
        for _ in range(9):
            index, seed = loads(line())
            for v, replacement in zip(inputs[index], data(seed, m, n, k)):
                v.copy_(replacement)
            for out in outputs:
                out.fill_(float("nan"))
            synchronize()
            send(b"R")
            # Avoid a CPU sleep between readiness and the timed request.
            deadline = clock() + 0.05
            while clock() < deadline and not poll([rx], [], [], 0)[0]:
                pass
            if line() != b"run\n":
                raise RuntimeError("bad replay request")
            replay(graph)
            synchronize()
            send(b"D")
            probes = loads(line())
            for probe in probes:
                emit(outputs[probe])

    with torch.cuda.stream(torch.cuda.Stream()):
        while request := line():
            args = loads(request)
            if args[0] == "graph":
                graph_case(*args[1:])
            else:
                run(*args)


if __name__ == "__main__":
    main()
