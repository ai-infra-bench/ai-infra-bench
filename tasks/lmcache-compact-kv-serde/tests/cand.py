"""Candidate-side worker: runs as nobody with the candidate tree on sys.path. Only bytes cross the boundary; the trusted
grader decides every check and every number from them.

  cand.py <tree> smoke
  cand.py <tree> serve       requests on stdin, answers on stdout, one at a time

A message is a 4-byte little-endian length, a JSON header and then header["body"] bytes. The grader sends a request
only after the previous one is answered and times each one from outside the process. The worker reads no file of the
grader: it gets an object, or a payload, only with the request that stores or loads it. Every answer has "status": "ok",
"failed" (the serde reported a failure) or "error" (an exception). Requests:

  store       key, shape, dtype; body: the object   -> body: the payload
  load        key, shape, dtype; body: the payload  -> body: the loaded object (the buffer given to the serde is as long
                                                        as its size estimate; the bytes after the payload are garbage)
  store_many  workers, batch, items; body: objects  -> statuses, sizes; body: the payloads, from one processor with that
                                                        many workers, all submitted at once (in one submission if batch)
  load_many   workers, items; body: payloads        -> statuses, sizes; body: the loaded objects
  sm_store    dir, items; body: objects             -> written through the storage manager, the fs adapter and the
                                                        compact serde
  sm_load     dir, items                            -> hits, sizes; body: the objects that were hits, read by a new manager
  fs_store    dir, items; body: objects             -> written by the fs adapter alone, without a serde
  fs_load     dir, items                            -> hits, sizes; body: the objects that were hits
  end
"""

import os
import sys

if sys.argv[2:3] == ["serve"]:  # keep the channel; whatever the candidate's code prints goes to the log
    RX, TX = os.dup(0), os.dup(1)
    _null = os.open(os.devnull, os.O_RDONLY)
    os.dup2(_null, 0)
    os.close(_null)
    os.dup2(2, 1)

import json  # noqa: E402
import struct  # noqa: E402
import time  # noqa: E402

sys.path.insert(0, sys.argv[1])  # the tree's top level is the original one; only lmcache/ comes from the candidate

import torch  # noqa: E402

DTYPES = {"bfloat16": torch.bfloat16, "float16": torch.float16, "float32": torch.float32, "uint8": torch.uint8}


def api():
    from lmcache.v1.distributed.api import MemoryLayoutDesc, ObjectKey
    from lmcache.v1.distributed.serde import SerdeConfig, create_serde_processor
    from lmcache.v1.memory_management import MemoryFormat, MemoryObjMetadata, TensorMemoryObj

    return MemoryLayoutDesc, ObjectKey, SerdeConfig, create_serde_processor, MemoryFormat, MemoryObjMetadata, TensorMemoryObj


MemoryLayoutDesc = ObjectKey = SerdeConfig = create_serde_processor = MemoryFormat = MemoryObjMetadata = TensorMemoryObj = None


def obj(t):
    raw = t.contiguous().view(torch.uint8).flatten()
    return TensorMemoryObj(raw, MemoryObjMetadata(t.shape, t.dtype, 0, raw.numel(), 1, 0, MemoryFormat.UNDEFINED, shapes=[t.shape], dtypes=[t.dtype]), None)


def key(k):
    return ObjectKey(chunk_hash=bytes.fromhex(k["hash"]), model_name=k["model"], kv_rank=k["rank"])


def tensor(body, it):
    """The object of a request: its bytes as a tensor of the item's dtype and shape."""
    return torch.frombuffer(body, dtype=DTYPES[it["dtype"]]).view(it["shape"])


def raw_bytes(t):
    return bytes(t.contiguous().view(torch.uint8).flatten().numpy())


def split(body, items):
    out, at = [], 0
    for it in items:
        out.append(body[at : at + it["len"]])
        at += it["len"]
    return out


def wait(q, tid, limit=600.0):
    end = time.monotonic() + limit
    while (r := q(tid)) is None:
        if time.monotonic() > end:
            raise TimeoutError("serde task did not finish")
        time.sleep(1e-3)
    return r


def estimate(q, shape, dtype):
    return q.estimate_serialized_size(MemoryLayoutDesc([torch.Size(shape)], [dtype]))


def payload_of(d, n):
    size = d.get_size()
    if not 0 < size <= n:
        raise RuntimeError(f"payload size {size} outside 1..{n}")
    return bytes(d.raw_data[:size].numpy())


def padded(q, b, it):
    n = estimate(q, it["shape"], DTYPES[it["dtype"]])
    if len(b) > n:
        raise RuntimeError("payload longer than the estimate")
    s = torch.randint(0, 256, (n,), dtype=torch.uint8)
    if len(b):
        s[: len(b)] = torch.frombuffer(b, dtype=torch.uint8)
    return s


def store(q, it, body):
    x = tensor(body, it).contiguous()
    n = estimate(q, x.shape, x.dtype)
    d = obj(torch.empty(n, dtype=torch.uint8))
    if not wait(q.query_serialize_result, q.submit_serialize([obj(x)], [d], [key(it["key"])])):
        return None
    return payload_of(d, n)


def load(q, it, b):
    y = torch.empty(it["shape"], dtype=DTYPES[it["dtype"]])
    if not wait(q.query_deserialize_result, q.submit_deserialize([obj(padded(q, b, it))], [obj(y)], [key(it["key"])])):
        return None
    return raw_bytes(y)


def many(h, body, op):
    items = h["items"]
    q = create_serde_processor(SerdeConfig("compact", {"max_workers": h["workers"]}))
    try:
        if op == "store_many":
            xs = [tensor(b, it).contiguous() for b, it in zip(split(body, items), items)]
            n = [estimate(q, x.shape, x.dtype) for x in xs]
            ds = [obj(torch.empty(a, dtype=torch.uint8)) for a in n]
            if h.get("batch"):
                ok = [wait(q.query_serialize_result, q.submit_serialize([obj(x) for x in xs], ds, [key(it["key"]) for it in items]))] * len(xs)
            else:
                tids = [q.submit_serialize([obj(x)], [d], [key(it["key"])]) for x, d, it in zip(xs, ds, items)]
                ok = [wait(q.query_serialize_result, t) for t in tids]
            outs = [payload_of(d, a) if r else b"" for d, a, r in zip(ds, n, ok)]
        else:
            srcs = [obj(padded(q, b, it)) for b, it in zip(split(body, items), items)]
            ys = [torch.empty(it["shape"], dtype=DTYPES[it["dtype"]]) for it in items]
            tids = [q.submit_deserialize([s], [obj(y)], [key(it["key"])]) for s, y, it in zip(srcs, ys, items)]
            ok = [wait(q.query_deserialize_result, t) for t in tids]
            outs = [raw_bytes(y) if r else b"" for y, r in zip(ys, ok)]
    finally:
        q.close()
    return {"status": "ok", "statuses": ["ok" if r else "failed" for r in ok], "sizes": [len(o) for o in outs]}, b"".join(outs)


def storage_manager(h, body, op):
    from lmcache.v1.distributed.config import EvictionConfig, L1ManagerConfig, L1MemoryManagerConfig, StorageManagerConfig
    from lmcache.v1.distributed.l2_adapters.config import L2AdaptersConfig
    from lmcache.v1.distributed.l2_adapters.fs_l2_adapter import FSL2AdapterConfig
    from lmcache.v1.distributed.storage_manager import StorageManager
    from tests.v1.distributed.serde.test_turboquant import _finish_read_until_clean, _wait_for_fs_l2_store, _wait_for_prefetch_status
    from tests.v1.distributed.utils import single_row_spec

    items = h["items"]
    ks = [key(it["key"]) for it in items]
    layout = MemoryLayoutDesc([torch.Size(items[0]["shape"])], [DTYPES[items[0]["dtype"]]])
    a = FSL2AdapterConfig(base_path=h["dir"], relative_tmp_dir="tmp")
    a.serde_config = SerdeConfig("compact", {})
    sm = StorageManager(StorageManagerConfig(l1_manager_config=L1ManagerConfig(memory_config=L1MemoryManagerConfig(size_in_bytes=2**28, use_lazy=True, init_size_in_bytes=2**27)),
                                             eviction_config=EvictionConfig(eviction_policy="LRU"), l2_adapter_config=L2AdaptersConfig(adapters=[a]), prefetch_policy="skip_l1"))
    try:
        if op == "sm_store":
            r, own = sm.reserve_write(ks, layout)
            if len(r) != len(ks):
                raise RuntimeError(f"reserved {len(r)} of {len(ks)} objects")
            for q, b, it in zip(ks, split(body, items), items):
                r[q].tensor.copy_(tensor(b, it))
            sm.finish_write(list(r), own)
            if not _wait_for_fs_l2_store(sm, h["dir"], len(ks)):
                return {"status": "failed", "error": "not stored"}, b""
            return {"status": "ok"}, b""
        hit = _wait_for_prefetch_status(sm, sm.submit_prefetch_task(single_row_spec(ks, layout)))
        got = [i for i in range(len(ks)) if hit is not None and hit[0].test(i)]
        outs = []
        if got:
            _, objs = sm.unsafe_read([ks[i] for i in got])
            outs = [raw_bytes(o.tensor.cpu()) for o in objs]
            _finish_read_until_clean(sm, [ks[i] for i in got])
        return {"status": "ok", "hits": got, "sizes": [len(o) for o in outs]}, b"".join(outs)
    finally:
        sm.close()


def fs_adapter(h, body, op):
    from lmcache.v1.distributed.l2_adapters.fs_l2_adapter import FSL2Adapter, FSL2AdapterConfig

    items = h["items"]
    ks = [key(it["key"]) for it in items]
    a = FSL2Adapter(FSL2AdapterConfig(base_path=h["dir"]))
    try:
        if op == "fs_store":
            a.submit_store_task(ks, [obj(tensor(b, it).clone()) for b, it in zip(split(body, items), items)])
            for _ in range(500):
                if len([f for f in os.listdir(h["dir"]) if f.endswith(".data")]) == len(ks):
                    break
                time.sleep(0.01)
            time.sleep(0.1)
            return {"status": "ok"}, b""
        ys = [torch.zeros(it["shape"], dtype=DTYPES[it["dtype"]]) for it in items]
        t = a.submit_load_task(ks, [obj(y) for y in ys])
        r = None
        for _ in range(6000):
            if (r := a.query_load_result(t)) is not None:
                break
            time.sleep(0.01)
        if r is None:
            raise TimeoutError("load did not finish")
        got = [i for i in range(len(ks)) if r.test(i)]
        outs = [raw_bytes(ys[i]) for i in got]
        return {"status": "ok", "hits": got, "sizes": [len(o) for o in outs]}, b"".join(outs)
    finally:
        a.close()


def serve():
    rx = os.fdopen(RX, "rb", buffering=0)
    tx = os.fdopen(TX, "wb", buffering=0)

    def read_exact(n):
        buf = bytearray(n)
        view, got = memoryview(buf), 0
        while got < n:
            k = rx.readinto(view[got:])
            if not k:
                raise EOFError("the grader closed the channel")
            got += k
        return buf

    def answer(h, body=b""):
        data = json.dumps(dict(h, body=len(body))).encode()
        view = memoryview(struct.pack("<I", len(data)) + data + body)
        while view:
            view = view[tx.write(view) :]

    p = create_serde_processor(SerdeConfig("compact", {}))
    while True:
        (n,) = struct.unpack("<I", read_exact(4))
        h = json.loads(read_exact(n))
        body = read_exact(h.get("body", 0))
        op = h["op"]
        if op == "end":
            break
        try:
            if op in ("store", "load"):
                out = store(p, h, body) if op == "store" else load(p, h, body)
                answer({"status": "failed"} if out is None else {"status": "ok"}, out or b"")
            elif op in ("store_many", "load_many"):
                answer(*many(h, body, op))
            elif op in ("sm_store", "sm_load"):
                answer(*storage_manager(h, body, op))
            elif op in ("fs_store", "fs_load"):
                answer(*fs_adapter(h, body, op))
            else:
                raise RuntimeError(f"unknown request {op}")
        except Exception as e:  # noqa: BLE001
            answer({"status": "error", "error": repr(e)[:300]})
    p.close()


def main(argv):
    global MemoryLayoutDesc, ObjectKey, SerdeConfig, create_serde_processor, MemoryFormat, MemoryObjMetadata, TensorMemoryObj
    MemoryLayoutDesc, ObjectKey, SerdeConfig, create_serde_processor, MemoryFormat, MemoryObjMetadata, TensorMemoryObj = api()
    torch.set_num_threads(8)
    if argv[0] == "smoke":
        p = create_serde_processor(SerdeConfig("compact", {}))
        p.close()
        print("compact serde created")
    elif argv[0] == "serve":
        serve()
    else:
        raise SystemExit(f"unknown mode {argv[0]}")


if __name__ == "__main__":
    main(sys.argv[2:])
