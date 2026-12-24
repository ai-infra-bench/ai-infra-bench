"""Read challenges on stdin and return raw observations, never a reward."""
import json
import sys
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
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,
                                           torch.profiler.ProfilerActivity.CUDA]) as prof:
        result = call()
        torch.cuda.synchronize()
    events = [e.name[:90] for e in prof.events() if e.device_type == torch.autograd.DeviceType.CUDA]
    return result, events


def run(seed, shape, mode, steps, beta=0.95, nesterov=True, start=0):
    device = "cpu" if mode == "cpu" else "cuda"
    x = data(seed, shape, device)
    if mode not in ("fused", "update"):
        emit(muon.zeropower_via_newtonschulz5(x, steps))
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
            return muon.muon_update(x, state, beta=beta, ns_steps=steps, nesterov=nesterov)
        return muon.zeropower_via_newtonschulz5(x, steps)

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
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    before = torch.cuda.memory_stats()["requested_bytes.all.current"]
    y, eager_events = profile(op)
    report(y, torch.cuda.memory_stats()["requested_bytes.all.peak"] - before, eager_events)

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        # Entering capture itself allocates RNG state, unrelated to the submission.
        torch.cuda.reset_peak_memory_stats()
        before = torch.cuda.memory_stats()["requested_bytes.all.current"]
        z = op()
        peak = torch.cuda.memory_stats()["requested_bytes.all.peak"] - before
    for offset in (2, 3):
        x.copy_(data(seed + offset, shape, device))
        z.fill_(float("nan"))
        torch.cuda.synchronize()
        _, events = profile(graph.replay)
        report(z, peak, events)
    emit(y)


with torch.cuda.stream(torch.cuda.Stream()):
    for request in sys.stdin:
        run(*json.loads(request))
