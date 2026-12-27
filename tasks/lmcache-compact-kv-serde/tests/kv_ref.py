"""Trusted model work for the grader (runs as root, never imports candidate code).

  kv_ref.py caches <docs.json> <out dir> <doc ids...>
      original KV cache of every document's prefix, BF16 [2, layers, prefix, kv_hidden], raw bytes in <out>/<doc>.bin
  kv_ref.py distance <docs.json> <object dir> <loaded dir> <out.json> <doc ids...>
      per document: the largest relative RMS error of a token, and the mean total variation distance between the
      next-token distributions of the 128-token continuation on the original and on the loaded cache
"""

import json
import os
import sys

import torch
from transformers import AutoModelForCausalLM, DynamicCache

MODEL_DIR = "/model"
CONT = 128


def model():
    torch.set_num_threads(int(os.environ.get("REF_THREADS", "8")))
    return AutoModelForCausalLM.from_pretrained(MODEL_DIR, dtype=torch.float32, attn_implementation="sdpa").eval()


def shape(m, n):
    c = m.config
    return (2, c.num_hidden_layers, n, c.num_key_value_heads * (c.hidden_size // c.num_attention_heads))


def read_kv(path, shp):
    raw = open(path, "rb").read()
    want = 2 * shp[0] * shp[1] * shp[2] * shp[3]
    if len(raw) != want:
        raise ValueError(f"{path}: {len(raw)} bytes, expected {want}")
    return torch.frombuffer(bytearray(raw), dtype=torch.bfloat16).view(shp)


@torch.no_grad()
def caches(m, docs, out, ids):
    for i in ids:
        d = docs[i]
        n = d["prefix"]
        t = torch.tensor(d["ids"][:n])[None]
        pc = m.model(t, use_cache=True).past_key_values
        kv = torch.stack([torch.stack([(layer.keys, layer.values)[a][0].transpose(0, 1).flatten(1) for layer in pc.layers]) for a in (0, 1)])
        kv = kv.to(torch.bfloat16).contiguous()
        assert tuple(kv.shape) == shape(m, n), (kv.shape, shape(m, n))
        tmp = f"{out}/.{i}.tmp"
        kv.view(torch.uint8).numpy().tofile(tmp)
        os.chmod(tmp, 0o644)
        os.replace(tmp, f"{out}/{i}.bin")
        print(f"cache {i} {n} tokens", flush=True)


@torch.no_grad()
def cont(m, kv, ids):
    heads = m.config.num_key_value_heads
    c = DynamicCache()
    for layer in range(kv.shape[1]):
        c.update(*(kv[a, layer][None].unflatten(-1, (heads, -1)).transpose(1, 2).float() for a in (0, 1)), layer)
    return m(ids[None], past_key_values=c, use_cache=True).logits[0].log_softmax(-1)


def distances(m, docs, objdir, loaded, out, ids):
    res = {}
    for i in ids:
        d = docs[i]
        n = d["prefix"]
        shp = shape(m, n)
        x = read_kv(f"{objdir}/{i}.bin", shp)
        y = read_kv(f"{loaded}/{i}.bin", shp)
        xf, yf = x.double(), y.double()
        err = ((yf - xf).square().sum((1, 3)) / xf.square().sum((1, 3))).sqrt().nan_to_num(9e9).max().item()
        nxt = torch.tensor(d["ids"][n : n + CONT])
        a = cont(m, x, nxt)
        b = cont(m, y, nxt) if torch.isfinite(y.float()).all() else None
        tv = 1.0 if b is None else (a.exp() - b.exp()).abs().sum(-1).mean().item() / 2
        res[str(i)] = {"err": err, "tv": tv}
        print(f"distance {i} err {err:.3f} tv {tv:.4f}", flush=True)
    with open(out, "w") as f:
        json.dump(res, f)


def main(argv):
    mode, docs_path = argv[0], argv[1]
    docs = json.load(open(docs_path))
    m = model()
    if mode == "caches":
        caches(m, docs, argv[2], [int(a) for a in argv[3:]])
    elif mode == "distance":
        distances(m, docs, argv[2], argv[3], argv[4], [int(a) for a in argv[5:]])
    else:
        raise SystemExit(f"unknown mode {mode}")


if __name__ == "__main__":
    main(sys.argv[1:])
