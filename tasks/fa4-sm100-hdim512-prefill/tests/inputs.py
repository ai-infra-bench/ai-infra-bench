import torch


def inputs(case, seed):
    rng = torch.Generator(device="cuda").manual_seed(seed)
    shape = (case["batch"], case["length"], case["heads"], case["dim"])
    q, k, v = [torch.randn(shape, device="cuda", dtype=torch.bfloat16, generator=rng)
               for _ in range(3)]
    if case["stress"]:
        q[..., 0] = 12
        k[:, case["length"] // 2:, :, 0] += 20
        v[:, case["length"] // 2:] += 2
    return q, k, v
