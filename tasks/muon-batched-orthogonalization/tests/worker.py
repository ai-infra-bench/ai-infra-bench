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

    getitem = torch._C._TensorBase.__getitem__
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

    profiler = torch.profiler.profile
    activities = (torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA)
    cuda_device = torch.autograd.DeviceType.CUDA
    capture = torch.cuda.graph
    pool_handle = torch.cuda.graph_pool_handle
    import muon

    def data(seed, shape, device):
        rng = torch.Generator(device=device).manual_seed(seed)
        x = torch.randn(shape, device=device, generator=rng).bfloat16()
        if len(shape) == 3 and shape[0] >= 6:
            x[0].zero_()
            x[1].fill_(0.5)
            x[2] *= 1e-4
            x[3] *= 256
            x[4] = x[4, :1].clone().expand_as(x[4])
            if shape[0] >= 128:
                count = shape[0] * 3 // 4
                u = torch.randn(count, shape[1], 1, device=device, generator=rng)
                v = torch.randn(count, 1, shape[2], device=device, generator=rng)
                e = torch.rand(count, 1, 1, device=device, generator=rng) * 22 - 11
                x[-count:] = (u * v * torch.exp2(e)).bfloat16()
        return x

    def profile(call):
        with profiler(activities=activities) as prof:
            result = call()
            synchronize()
        events = [e.name[:90] for e in prof.events() if e.device_type == cuda_device]
        return result, events

    def run(seed, shape, mode, steps, beta=0.95, nesterov=True, start=0):
        device = "cpu" if mode == "cpu" else "cuda"
        x = data(seed, shape, device)
        if mode not in ("fused", "update"):
            emit(checked(muon.zeropower_via_newtonschulz5(x, steps)))
            return
        state = data(seed + 1, shape, device) if mode == "update" else None
        if start:
            def view(tensor, offset):
                storage = tensor.new_empty(tensor.numel() + offset)
                return storage[offset:].view_as(tensor).copy_(tensor)

            x = view(x, start)
            if state is not None:
                state = view(state, start + 2)

        def op():
            if state is not None:
                return checked(muon.muon_update(x, state, beta=beta, ns_steps=steps, nesterov=nesterov))
            return checked(muon.zeropower_via_newtonschulz5(x, steps))

        def report(out, peak, events):
            inputs = [x] if state is None else [x, state]
            if out.device != x.device:
                raise ValueError("result device changed")
            alias = any(out.untyped_storage().data_ptr() == v.untyped_storage().data_ptr()
                        for v in inputs)
            emit(out, peak, events, alias)
            for v in inputs:
                emit(v)

        op()
        x.copy_(data(seed, shape, device))
        if state is not None:
            state.copy_(data(seed + 1, shape, device))
        (y, peak), eager_events = profile(lambda: measured(op))
        report(y, peak, eager_events)

        graph = Graph()
        with capture(graph):
            # Entering capture itself allocates RNG state, unrelated to the submission.
            reset_peak()
            before = stats()["requested_bytes.all.current"]
            z = op()
            peak = stats()["requested_bytes.all.peak"] - before
        for offset in (2, 3):
            x.copy_(data(seed + offset, shape, device))
            z.fill_(float("nan"))
            synchronize()
            _, events = profile(lambda: replay(graph))
            report(z, peak, events)
        emit(y)

    def run_timed(shape, count, groups):
        # Capture only one public call per graph. Keep multiple independent
        # addresses live and refresh all inputs before each timed group.
        xs = [torch.empty(shape, device="cuda", dtype=torch.bfloat16) for _ in range(count)]
        for x in xs:
            x.normal_()
        op = muon.zeropower_via_newtonschulz5
        checked(op(xs[0], 5))
        synchronize()
        graphs, outputs = [], []
        pool = pool_handle()
        for x in xs:
            graph = Graph()
            with capture(graph, pool=pool):
                reset_peak()
                before = stats()["requested_bytes.all.current"]
                out = checked(op(x, 5))
                used = stats()["requested_bytes.all.peak"] - before
            if used > x.nbytes + 512 or out.shape != x.shape or out.dtype != x.dtype:
                raise ValueError("invalid captured allocation or output")
            graphs.append(graph)
            outputs.append(out)
        for graph in graphs:
            replay(graph)
        _, events = profile(lambda: replay(graphs[0]))
        addresses = {t.untyped_storage().data_ptr() for t in xs + outputs}
        if len(events) != 1 or len(addresses) != 2 * count:
            raise ValueError("expected one kernel and independent outputs")
        for _ in range(groups):
            seed, = loads(line())
            for i, (x, y) in enumerate(zip(xs, outputs)):
                x.normal_(generator=torch.Generator(device="cuda").manual_seed(seed + i))
                y.fill_(float("nan"))
            synchronize()
            send(b"R")
            if line() != b"go\n":
                raise RuntimeError("missing start")
            for graph in graphs:
                replay(graph)
            synchronize()
            send(b"D")
            for i, index in enumerate(loads(line())):
                emit(getitem(outputs[i], index))
                emit(getitem(xs[i], index))

    with torch.cuda.stream(torch.cuda.Stream()):
        while request := line():
            args = loads(request)
            if args[0] == "time":
                run_timed(*args[1:])
            else:
                run(*args)


if __name__ == "__main__":
    main()
