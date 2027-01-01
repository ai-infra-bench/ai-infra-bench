"""Unprivileged FA3 execution. Only binary observations go to the parent."""


def inputs(seed, b, qlen, klen, h, hk, kind, lengths=None):
    import torch

    rng = torch.Generator(device="cuda").manual_seed(seed)
    dtype = torch.bfloat16 if kind == "bf16" else torch.float8_e4m3fn

    def draw(n, heads):
        x = torch.randn((b, n, heads, 256), device="cuda", generator=rng)
        return (x if kind == "bf16" else x * 16).to(dtype)

    q, k, v = draw(qlen, h), draw(klen, hk), draw(klen, hk)
    if kind == "uniform":
        q.zero_()
        v = (v.float() * 0.125 + 16).to(dtype)
    if kind == "drift":
        q = torch.full_like(q.float(), 16).to(dtype)
        ramp = torch.linspace(-1, 1, klen, device="cuda").view(1, klen, 1, 1)
        k = (k.float() * 0.1 + 8 * ramp).to(dtype)
        v = (v.float() * 0.1 + 16 + 6 * ramp).to(dtype)
    scales = [torch.empty((b, hk), device="cuda").uniform_(0.045, 0.08, generator=rng)
              for _ in range(3)]
    if kind == "plateau":
        # Almost flat attention with a small, repeated key bias. A mixture
        # of two common scores can make FP8 probability rounding systematic.
        q = torch.full_like(q.float(), 16).to(dtype)
        k = torch.zeros_like(k, dtype=torch.float32)
        k[:, ::32, :, :16] = .5
        k = k.to(dtype)
        v = (v.float() * .125 + 16).to(dtype)
        scales = [torch.full_like(s, 1/16) for s in scales]
    def pack(x, sizes):
        if lengths is None:
            return x.flatten(0, 1)
        return torch.cat([a[:n] for a, n in zip(x, sizes, strict=True)])

    def offsets(sizes):
        return torch.tensor([0, *sizes], device="cuda", dtype=torch.int32).cumsum(0, dtype=torch.int32)

    qs, ks = zip(*(lengths or [(qlen, klen)] * b))
    return (pack(q, qs), pack(k, ks), pack(v, ks), scales,
            offsets(qs), offsets(ks), qlen, klen)


def serve():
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

    from importlib.machinery import ExtensionFileLoader
    from importlib.util import module_from_spec, spec_from_loader
    from pathlib import Path

    make_inputs = inputs
    getitem = torch._C._TensorBase.__getitem__
    torch.set_grad_enabled(False)

    def forward(ext, data, scale):
        q, k, v, scales, cuq, cuk, nq, nk = data
        if q.dtype == torch.bfloat16:
            scales = [None] * 3
        out, lse, *_ = ext.fwd(
            q, k, v,
            None, None, None, None, cuq, cuk, None, None, None, nq, nk,
            None, None, None, None, None, None, *scales, scale, True, -1, -1, 0., True,
            None, 1, None, 0, None, 1, 0, None)
        if type(out) is not Tensor or type(lse) is not Tensor:
            raise TypeError("expected plain output and LSE tensors")
        if (out.shape != q.shape or out.dtype != torch.bfloat16
                or lse.dtype != torch.float32 or lse.shape != (out.size(1), out.size(0))
                or not out.is_cuda or not lse.is_cuda):
            raise ValueError("invalid output metadata")
        return out, lse

    name = "flash_attn_3_cuda"
    loader = ExtensionFileLoader(name, str(Path(sys.argv[1]) / (name + ".so")))
    ext = module_from_spec(spec_from_loader(name, loader))
    loader.exec_module(ext)
    while request := line():
        seeds, shape, scale, measure_memory = loads(request)
        batch = [make_inputs(seed, *shape) for seed in seeds]
        synchronize()
        send(b"R")
        if line() != b"go\n":
            raise RuntimeError("missing forward request")
        if measure_memory:
            # Use the actual untimed outputs for both peak and accuracy checks.
            # Reset between calls while earlier outputs are still live.
            result = []
            # Warm the specialization before sampling device-memory growth.
            forward(ext, batch[0], scale)
            for data in batch:
                pair, _ = measured(lambda: forward(ext, data, scale))
                result.append(pair)
            del data, pair
        else:
            result = [forward(ext, data, scale) for data in batch]
        synchronize()
        send(b"D")
        indices = loads(line())
        # Gather a bounded sample. No disk access or candidate-reported timings.
        sample = []
        for (out, lse), (positions, head) in zip(result, indices, strict=True):
            rows = torch.tensor(positions, device="cuda")
            sample.append(torch.cat((getitem(out, (rows, head)).float(), getitem(lse, (head, rows, None))), dim=1))
        send(torch.cat(sample).cpu().numpy().tobytes())
        del batch, result


if __name__ == "__main__":
    serve()
