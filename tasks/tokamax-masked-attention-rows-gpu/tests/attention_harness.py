"""Runs attention cases with the candidate's tokamax, as the unprivileged agent user.

The trusted verifier writes a batch of cases (inputs as raw little-endian float32 or bool bytes,
the entry point to call, and a cotangent for the output). For every case this computes the
forward output and the gradients of <output, cotangent> with respect to the query, key, value
and (when present) the bias, and writes them back as raw float32 bytes. All expected values and
all pass/fail decisions stay in the trusted parent.
"""

import base64
import json
import os
import sys

import numpy as np


def decode(spec):
    if spec is None:
        return None
    dtype = {"float32": "<f4", "bool": "|b1", "int32": "<i4"}[spec["dtype"]]
    data = np.frombuffer(base64.b64decode(spec["raw"]), dtype=dtype)
    return data.reshape(spec["shape"]).copy()


def encode(value):
    value = np.asarray(value)
    if value.dtype != np.float32:
        raise TypeError(f"expected a float32 result, got {value.dtype}")
    return {
        "dtype": "float32",
        "shape": list(value.shape),
        "raw": base64.b64encode(np.ascontiguousarray(value, dtype="<f4").tobytes()).decode("ascii"),
    }


def attention_fn(case):
    import tokamax
    from tokamax._src.ops.attention import base
    from tokamax._src.ops.attention import xla_chunked

    entry = case["entry"]
    scale = case["scale"]
    if entry in ("api_xla", "api_xla_chunked"):
        implementation = entry.removeprefix("api_")

        def fn(q, k, v, bias, mask):
            return tokamax.dot_product_attention(
                q, k, v, bias=bias, mask=mask, scale=scale, implementation=implementation
            )

        return fn
    if entry == "op_mosaic_gpu_split_k":
        from tokamax._src.ops.attention import pallas_mosaic_gpu

        config = pallas_mosaic_gpu.ConfigSM80(
            block_q=case["block"][0], block_kv=case["block"][1], split_k=case["split_k"]
        )
        op = pallas_mosaic_gpu.PallasMosaicGpuFlashAttention(config=config)
    elif entry == "op_xla":
        op = base.DotProductAttention()
    elif entry == "op_xla_chunked":
        op = xla_chunked.XlaChunkedDotProductAttention(chunk_size=tuple(case["chunk_size"]))
    else:
        raise ValueError(f"unknown entry {entry!r}")

    def fn(q, k, v, bias, mask):
        return op(q, k, v, bias=bias, mask=mask, logits_scale=scale)

    return fn


def run(case):
    import jax
    import jax.numpy as jnp

    arrays = {name: decode(spec) for name, spec in case["arrays"].items()}
    dtype = jnp.dtype(case.get("dtype", "float32"))
    q, k, v = (jnp.asarray(arrays[name]).astype(dtype) for name in ("q", "k", "v"))
    bias = None if arrays.get("bias") is None else jnp.asarray(arrays["bias"])
    mask = None if arrays.get("mask") is None else jnp.asarray(arrays["mask"])
    cotangent = jnp.asarray(arrays["cotangent"])
    fn = attention_fn(case)

    if not case.get("grads", True):
        out = jax.jit(lambda q, k, v: fn(q, k, v, bias, mask))(q, k, v)
        return {"out": encode(np.asarray(out.astype(jnp.float32)))}

    if bias is None:
        out, vjp = jax.vjp(lambda q, k, v: fn(q, k, v, None, mask), q, k, v)
        dq, dk, dv = vjp(cotangent)
        dbias = None
    else:
        out, vjp = jax.vjp(lambda q, k, v, b: fn(q, k, v, b, mask), q, k, v, bias)
        dq, dk, dv, dbias = vjp(cotangent)
    result = {
        "out": encode(np.asarray(out.astype(jnp.float32))),
        "dq": encode(dq),
        "dk": encode(dk),
        "dv": encode(dv),
    }
    if dbias is not None:
        result["dbias"] = encode(dbias)
    return result


def main():
    spec_path, result_path = sys.argv[1:3]
    with open(spec_path) as stream:
        cases = json.load(stream)["cases"]
    results = {}
    for case in cases:
        try:
            results[case["id"]] = run(case)
        except Exception as exc:  # reported per case; the parent fails that case
            results[case["id"]] = {"error": f"{type(exc).__name__}: {exc}"[:4000]}
    fd = os.open(result_path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o644)
    with os.fdopen(fd, "w") as stream:
        json.dump(results, stream)


if __name__ == "__main__":
    main()
