"""Runs one chunked-loss case with the candidate's TRL kernels, as the unprivileged agent user.

The trusted verifier writes the case: input tensors as exact hexadecimal floats, the ``apply``
arguments, and the loss to differentiate. The forward and backward passes run inside NoFloat64,
and the outputs and gradients are written back as exact hexadecimal floats.
"""

import contextlib
import json
import os
import sys
from unittest.mock import patch

import torch
from torch.utils._python_dispatch import TorchDispatchMode
from torch.utils._pytree import tree_flatten


class NoFloat64(TorchDispatchMode):
    """Fails on any float64 tensor that an ATen operator consumes or produces.

    It works at the dispatch level, so it also covers the backward pass that the autograd engine runs
    (a torch-function mode would be suspended inside ``loss.backward()``).
    """

    calls = 0

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        NoFloat64.calls += 1
        kwargs = kwargs or {}
        for item in tree_flatten((args, kwargs))[0]:
            if isinstance(item, torch.Tensor) and item.dtype == torch.float64:
                raise AssertionError(f"float64 tensor passed to {func}")
        out = func(*args, **kwargs)
        for item in tree_flatten(out)[0]:
            if isinstance(item, torch.Tensor) and item.dtype == torch.float64:
                raise AssertionError(f"float64 tensor produced by {func}")
        return out


def decode(spec):
    if spec is None:
        return None
    if spec["dtype"] == "int64":
        return torch.tensor(spec["data"], dtype=torch.int64).reshape(spec["shape"])
    values = torch.tensor([float.fromhex(v) for v in spec["data"]], dtype=torch.float32)
    return values.reshape(spec["shape"]).to(getattr(torch, spec["dtype"]))


def encode(value):
    if value is None:
        return None
    if not isinstance(value, torch.Tensor):
        raise TypeError(f"expected a tensor or None, got {type(value).__name__}")
    value = value.detach()
    if not value.is_floating_point():
        return {"dtype": "int64", "shape": list(value.shape), "data": value.long().flatten().tolist()}
    dtype = str(value.dtype).removeprefix("torch.")
    data = [float(v).hex() for v in value.float().flatten().tolist()]
    return {"dtype": dtype, "shape": list(value.shape), "data": data}


def run(spec):
    tensors = {name: decode(tensor) for name, tensor in spec["tensors"].items()}
    for name in spec["requires_grad"]:
        tensors[name].requires_grad_()

    def argument(value):
        if isinstance(value, str) and value.startswith("tensor:"):
            return tensors[value.removeprefix("tensor:")]
        if isinstance(value, list):
            return tuple(value)
        return value

    args = [argument(value) for value in spec["args"]]
    if spec["function"] == "logprob":
        from trl.kernels.chunked_logprob import ChunkedLogProbFunction as function

        chunking = contextlib.nullcontext()
    else:
        from trl.kernels.chunked_divergence import ChunkedDivergenceFunction as function

        chunking = patch("trl.kernels.chunked_divergence.VOCAB_CHUNK_SIZE", spec["vocab_chunk_size"])
    with NoFloat64(), chunking:
        outputs = function.apply(*args)
        if not isinstance(outputs, tuple):
            outputs = (outputs,)
        loss = 0
        for index, weight in spec["loss"]:
            term = outputs[index] if weight is None else outputs[index] * tensors[weight]
            loss = loss + term.sum()
        loss.backward()
    if NoFloat64.calls == 0:
        raise RuntimeError("the float64 guard observed no operators")
    return {
        "outputs": [encode(output) for output in outputs],
        "grads": {name: encode(tensors[name].grad) for name in spec["requires_grad"]},
    }


def main():
    spec_path, result_path = sys.argv[1:3]
    with open(spec_path) as stream:
        spec = json.load(stream)
    try:
        result = run(spec)
    except Exception as exc:
        result = {"error": f"{type(exc).__name__}: {exc}"[:4000]}
    fd = os.open(result_path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o644)
    with os.fdopen(fd, "w") as stream:
        json.dump(result, stream)


if __name__ == "__main__":
    main()
