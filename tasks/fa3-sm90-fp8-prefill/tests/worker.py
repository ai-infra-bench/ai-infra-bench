"""Unprivileged FA3 execution. Only binary observations go to the parent."""
import json
import sys

import torch


def inputs(seed, b, qlen, klen, h, hk, kind, lengths=None):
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


def forward(ext, data, scale):
    q, k, v, scales, cuq, cuk, nq, nk = data
    if q.dtype == torch.bfloat16:
        scales = [None] * 3
    out, lse, *_ = ext.fwd(
        q, k, v,
        None, None, None, None, cuq, cuk, None, None, None, nq, nk,
        None, None, None, None, None, None, *scales, scale, True, -1, -1, 0., True,
        None, 1, None, 0, None, 1, 0, None)
    if (out.shape != q.shape or out.dtype != torch.bfloat16
            or lse.dtype != torch.float32 or lse.shape != (out.size(1), out.size(0))
            or not out.is_cuda or not lse.is_cuda):
        raise ValueError("invalid output metadata")
    return out, lse


@torch.no_grad()
def serve():
    sys.path.insert(0, sys.argv[1])
    import flash_attn_3_cuda as ext
    stream = sys.stdout.buffer
    for line in sys.stdin:
        seeds, shape, scale, measure_memory = json.loads(line)
        batch = [inputs(seed, *shape) for seed in seeds]
        torch.cuda.synchronize()
        stream.write(b"R")
        stream.flush()
        if sys.stdin.readline() != "go\n":
            raise RuntimeError("missing forward request")
        if measure_memory:
            # Use the actual untimed outputs for both peak and accuracy checks.
            # Reset between calls while earlier outputs are still live.
            result = []
            peak = 0
            for data in batch:
                torch.cuda.reset_peak_memory_stats()
                before = torch.cuda.memory_stats()["requested_bytes.all.current"]
                result.append(forward(ext, data, scale))
                torch.cuda.synchronize()
                peak = max(peak, torch.cuda.memory_stats()["requested_bytes.all.peak"] - before)
            del data
            stream.write(peak.to_bytes(8, "little"))
        else:
            result = [forward(ext, data, scale) for data in batch]
        torch.cuda.synchronize()
        stream.write(b"D")
        stream.flush()
        indices = json.loads(sys.stdin.readline())
        # Gather a bounded sample. No disk access or candidate-reported timings.
        sample = []
        for (out, lse), (positions, head) in zip(result, indices, strict=True):
            rows = torch.tensor(positions, device="cuda")
            sample.append(torch.cat((out[rows, head].float(), lse[head, rows, None]), dim=1))
        stream.write(torch.cat(sample).cpu().numpy().tobytes())
        stream.flush()
        del batch, result


if __name__ == "__main__":
    serve()
