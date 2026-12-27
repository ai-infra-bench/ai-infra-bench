"""Candidate-side worker (runs as nobody with the candidate tree on sys.path; only raw bytes cross the boundary).

  cand.py <tree> smoke
  cand.py <tree> store  <object dir> <out dir> <jobs.json>   jobs: [[doc, tokens], ...] -> <out>/<doc>_<chunk>.bin payloads
  cand.py <tree> load   <payload dir> <out dir> <jobs.json>  -> <out>/<doc>.bin, the loaded BF16 cache of each document
  cand.py <tree> warm-store <object dir> <out dir> <jobs.json>  jobs: [[doc, chunk, tokens], ...]: every object
                                                                 stored once -> <out>/t_<k>.bin
  cand.py <tree> warm-load <payload dir> <out dir> <jobs.json>   the same for loads -> <out>/t_<k>.bin
The grader times these from outside the process, with few and with many objects, and takes the difference per object.
"""

import json
import os
import random
import sys
import time
import zlib

sys.path.insert(0, sys.argv[1])  # the tree's top level is the original one; only lmcache/ comes from the candidate

import torch  # noqa: E402

MODEL = "Qwen/Qwen2.5-1.5B-Instruct"
CHUNK = 256
LAYERS, KVH = 28, 256


def api():
    from lmcache.v1.distributed.api import MemoryLayoutDesc, ObjectKey
    from lmcache.v1.distributed.serde import SerdeConfig, create_serde_processor
    from lmcache.v1.memory_management import MemoryFormat, MemoryObjMetadata, TensorMemoryObj

    return MemoryLayoutDesc, ObjectKey, SerdeConfig, create_serde_processor, MemoryFormat, MemoryObjMetadata, TensorMemoryObj


def main(argv):
    MemoryLayoutDesc, ObjectKey, SerdeConfig, create_serde_processor, MemoryFormat, MemoryObjMetadata, TensorMemoryObj = api()

    def obj(t):
        raw = t.contiguous().view(torch.uint8).flatten()
        return TensorMemoryObj(raw, MemoryObjMetadata(t.shape, t.dtype, 0, raw.numel(), 1, 0, MemoryFormat.UNDEFINED, shapes=[t.shape], dtypes=[t.dtype]), None)

    def key(doc, c):
        return ObjectKey(chunk_hash=zlib.crc32(f"hidden/{doc}/{c}".encode()).to_bytes(4, "big") * 8, model_name=MODEL, kv_rank=0)

    def wait(q, tid, limit=600.0):
        end = time.monotonic() + limit
        while (r := q(tid)) is None:
            if time.monotonic() > end:
                raise TimeoutError("serde task did not finish")
            time.sleep(1e-3)
        return r

    def store(p, x, k):
        n = p.estimate_serialized_size(MemoryLayoutDesc([x.shape], [x.dtype]))
        d = obj(torch.empty(n, dtype=torch.uint8))
        if not wait(p.query_serialize_result, p.submit_serialize([obj(x)], [d], [k])):
            raise RuntimeError("serialize failed")
        size = d.get_size()
        if not 0 < size <= n:
            raise RuntimeError(f"payload size {size} outside 1..{n}")
        return d.raw_data[:size].clone()

    def load(p, b, shape, dtype, k):  # the buffer is as long as the estimate; the bytes after the payload are garbage
        n = p.estimate_serialized_size(MemoryLayoutDesc([shape], [dtype]))
        if len(b) > n:
            raise RuntimeError("payload longer than the estimate")
        s = torch.randint(0, 256, (n,), dtype=torch.uint8)
        s[: len(b)] = b
        y = torch.empty(shape, dtype=dtype)
        if not wait(p.query_deserialize_result, p.submit_deserialize([obj(s)], [obj(y)], [k])):
            raise RuntimeError("deserialize failed")
        return y

    def read_obj(objdir, doc, tokens):
        raw = open(f"{objdir}/{doc}.bin", "rb").read()
        return torch.frombuffer(bytearray(raw), dtype=torch.bfloat16).view(2, LAYERS, tokens, KVH)

    mode = argv[0]
    torch.set_num_threads(8)
    if mode == "smoke":
        p = create_serde_processor(SerdeConfig("compact", {}))
        p.close()
        print("compact serde created")
        return
    jobs = json.load(open(argv[3]))
    p = create_serde_processor(SerdeConfig("compact", {}))
    if mode == "store":
        objdir, out = argv[1], argv[2]
        for doc, tokens in jobs:
            kv = read_obj(objdir, doc, tokens)
            for c, x in enumerate(kv.split(CHUNK, 2)):
                b = store(p, x.contiguous(), key(doc, c))
                b.numpy().tofile(f"{out}/{doc}_{c}.bin")
            print(f"stored {doc}", flush=True)
    elif mode == "load":
        pdir, out = argv[1], argv[2]
        for doc, tokens in jobs:
            n = (tokens + CHUNK - 1) // CHUNK
            order = list(range(n))
            random.Random(doc).shuffle(order)
            ys = {}
            for c in order:
                t = min(CHUNK, tokens - c * CHUNK)
                b = torch.frombuffer(bytearray(open(f"{pdir}/{doc}_{c}.bin", "rb").read()), dtype=torch.uint8)
                ys[c] = load(p, b, torch.Size((2, LAYERS, t, KVH)), torch.bfloat16, key(doc, c))
            torch.cat([ys[c] for c in range(n)], 2).contiguous().view(torch.uint8).numpy().tofile(f"{out}/{doc}.bin")
            print(f"loaded {doc}", flush=True)
    elif mode in ("warm-store", "warm-load"):
        src, out = argv[1], argv[2]
        objs = {}
        for doc, c, tokens in jobs:
            if mode == "warm-store":
                if doc not in objs:
                    objs[doc] = read_obj(src, doc, tokens)
                x = objs[doc][:, :, c * CHUNK : (c + 1) * CHUNK].contiguous()
            else:
                x = torch.frombuffer(bytearray(open(f"{src}/{doc}_{c}.bin", "rb").read()), dtype=torch.uint8)
            objs[(doc, c)] = x
        for k, (doc, c, tokens) in enumerate(jobs):
            x = objs[(doc, c)]
            if mode == "warm-store":
                y = store(p, x, key(doc, c))
            else:
                y = load(p, x, torch.Size((2, LAYERS, min(CHUNK, tokens - c * CHUNK), KVH)), torch.bfloat16, key(doc, c)).view(torch.uint8).flatten()
            y.numpy().tofile(f"{out}/t_{k}.bin")
    else:
        raise SystemExit(f"unknown mode {mode}")
    p.close()


if __name__ == "__main__":
    main(sys.argv[2:])
