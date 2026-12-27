"""Behaviour checks of the compact serde (runs as nobody with the candidate tree on sys.path).

  contract.py <tree> <object dir> <jobs.json> <out.json>     jobs: [[doc, tokens], ...] with at least 2048 tokens each
Writes {"check name": true | "FAILED ...", ...} to <out.json>.
"""

import json
import os
import random
import sys
import tempfile
import time
import traceback

sys.path.insert(0, sys.argv[1])  # the tree's top level is the original one; only lmcache/ comes from the candidate

import torch  # noqa: E402

from lmcache.v1.distributed.api import MemoryLayoutDesc, ObjectKey  # noqa: E402
from lmcache.v1.distributed.serde import SerdeConfig, create_serde_processor  # noqa: E402
from lmcache.v1.memory_management import MemoryFormat, MemoryObjMetadata, TensorMemoryObj  # noqa: E402

MODEL = "Qwen/Qwen2.5-1.5B-Instruct"
MAX_ERR = 0.7
LAYERS, KVH = 28, 256
torch.set_num_threads(8)
OBJDIR, JOBS, OUT = sys.argv[2], json.load(open(sys.argv[3])), sys.argv[4]
X = [torch.frombuffer(bytearray(open(f"{OBJDIR}/{d}.bin", "rb").read()), dtype=torch.bfloat16).view(2, LAYERS, t, KVH) for d, t in JOBS]
R: dict = {}


def obj(t):
    raw = t.contiguous().view(torch.uint8).flatten()
    return TensorMemoryObj(raw, MemoryObjMetadata(t.shape, t.dtype, 0, raw.numel(), 1, 0, MemoryFormat.UNDEFINED, shapes=[t.shape], dtypes=[t.dtype]), None)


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
    assert wait(p.query_serialize_result, p.submit_serialize([obj(x)], [d], [k])), "serialize failed"
    return d.raw_data[: d.get_size()].clone()


def load(p, b, shape, dtype, k):
    n = p.estimate_serialized_size(MemoryLayoutDesc([shape], [dtype]))
    s = torch.randint(0, 256, (n,), dtype=torch.uint8)
    s[: len(b)] = b
    y = torch.empty(shape, dtype=dtype)
    assert wait(p.query_deserialize_result, p.submit_deserialize([obj(s)], [obj(y)], [k])), "deserialize failed"
    return y


def check(name):
    def deco(f):
        try:
            v = f()
            R[name] = True if v is None else v
        except Exception as e:  # noqa: BLE001
            R[name] = "FAILED " + repr(e)[:300] + " @" + str(traceback.extract_tb(e.__traceback__)[-1].lineno)
        return f

    return deco


def ch(d, c, T=256):
    x = X[d % len(X)]
    c = c % (x.shape[2] // 256)
    return x[:, :, c * 256 : c * 256 + T].contiguous()


def err(y, x):
    x, y = x.double(), y.double()
    return ((y - x).square().sum((1, 3)) / x.square().sum((1, 3))).sqrt().nan_to_num(9e9).max().item()


def k(i, model=MODEL, rank=0):
    return ObjectKey(chunk_hash=(i + 1).to_bytes(4, "big") * 8, model_name=model, kv_rank=rank)


p = create_serde_processor(SerdeConfig("compact", {}))


def trip(x, key_, q=p):
    b = store(q, x, key_)
    return b, load(q, b, x.shape, x.dtype, key_)


@check("token counts and dtypes")
def _():
    for i, T in enumerate((1, 2, 3, 15, 16, 17, 31, 64, 100, 129, 200, 255, 256)):
        for c in (0, 3):
            for dt in (torch.bfloat16, torch.float16, torch.float32):
                x = ch(i, c, T).to(dt)
                b, y = trip(x, k(i))
                assert y.dtype == dt and err(y, x) <= MAX_ERR, (T, c, dt, err(y, x))
    x = ch(4, 2)
    b, _ = trip(x, k(0))
    assert x.numel() * 2 / len(b) > 3, "a normal object is not compressed"
    for dt in (torch.float16, torch.float32):
        b2, _ = trip(x.to(dt), k(0))
        assert len(b2) < 2 * len(b) + 1000, ("other dtypes are not compressed", len(b2), len(b))


@check("odd contents")
def _():
    g = torch.Generator().manual_seed(1)
    x = ch(7, 3)
    n = torch.randn(x.shape, generator=g).to(torch.bfloat16)
    Z = {}
    for a in (1e-3, 1, 50, 1e4):
        Z[f"noise {a}"] = n * a
    for a in (0.01, 0.3, 3, 100):
        Z[f"scaled {a}"] = x * a
    z = x.clone(); z[:, :, 10:14] *= 100; Z["4 tokens x100"] = z  # noqa: E702
    z = x.clone(); z[:, :, 60] = n[:, :, 0]; Z["one noise token"] = z  # noqa: E702
    z = x.clone(); z[:, :, 61] = n[:, :, 0] * 30; Z["one loud token"] = z  # noqa: E702
    z = x.clone(); z[:, :, 5] = 1e-4; Z["one tiny token"] = z  # noqa: E702
    z = x.clone(); z[1, :, 9] = n[1, :, 0] * 0.05; Z["one quiet value token"] = z  # noqa: E702
    z = x.clone(); z[1, :, 100:140] = x[1, :, 100:140].roll(7, -1); Z["40 rolled value tokens"] = z  # noqa: E702
    Z["swapped"] = x.flip(0)
    Z["layers reversed"] = x.flip(1)
    Z["heads swapped"] = x.roll(128, 3)
    Z["tokens shuffled"] = x[:, :, torch.randperm(256, generator=g)]
    Z["half of another text"] = torch.cat([x[:, :, :128], ch(9, 5)[:, :, 128:]], 2)
    Z["repeated token"] = x[:, :, 77:78].expand_as(x)
    bad = []
    for i, (a, z) in enumerate(Z.items()):
        z = z.contiguous()
        try:
            b, y = trip(z, k(i))
            e = err(y, z)
        except Exception as ex:  # noqa: BLE001
            bad.append((a, repr(ex)[:60]))
            continue
        if e > MAX_ERR:
            bad.append((a, round(e, 3)))
    z = torch.zeros_like(x)
    _, y = trip(z, k(0))
    if y.abs().max() > 0.5:
        bad.append(("zeros", y.abs().max().item()))
    assert not bad, bad


@check("other models and layouts are lossless")
def _():
    g = torch.Generator().manual_seed(2)
    x = ch(3, 1)
    cases = ((x, "Qwen/Qwen2.5-7B-Instruct"), (x, "Qwen/Qwen2.5-1.5B"), (x[..., :128], MODEL), (x[:, :14], MODEL),
             (torch.randn(2, 24, 100, 1024, generator=g).to(torch.float16), "other/model"), (torch.randn(2, 4, 256, 512, generator=g), "other/model"),
             (torch.randint(0, 255, (2, 28, 64, 256), generator=g, dtype=torch.uint8), MODEL))
    for i, (z, m) in enumerate(cases):
        z = z.contiguous()
        _, y = trip(z, k(i, m))
        assert torch.equal(y.view(torch.uint8), z.view(torch.uint8)), (i, m)


@check("damaged payloads fail")
def _():
    x = ch(12, 2)
    z = x[..., :128].contiguous()
    rnd = random.Random(3)
    bad = []
    for name, v in (("normal", x), ("lossless", z)):
        b = store(p, v, k(0))
        n = len(b)

        def fails(q):
            try:
                load(p, q, v.shape, v.dtype, k(0))
                return False
            except AssertionError:
                return True

        for pos in [0, 1, 4, 7, 12, 20, 30, 40, n - 1, n - 2] + [rnd.randrange(n) for _ in range(30)]:
            q = b.clone()
            q[pos] ^= 1 << rnd.randrange(8)
            if not fails(q):
                bad.append((name, "flip", pos, n))
        for cut in (0, 3, 16, n // 2, n - 5, n - 1):
            if not fails(b[:cut]):
                bad.append((name, "cut", cut, n))
    assert not bad, bad[:8]
    y = load(p, store(p, x, k(0)), x.shape, x.dtype, k(0))
    assert err(y, x) <= MAX_ERR


@check("concurrent workers")
def _():
    q = create_serde_processor(SerdeConfig("compact", {"max_workers": 4}))
    xs = [ch(i, i % 8, (256, 256, 100)[i % 3]) for i in range(32)]
    ref = [trip(x, k(i)) for i, x in enumerate(xs)]
    L = MemoryLayoutDesc
    n = [q.estimate_serialized_size(L([x.shape], [x.dtype])) for x in xs]
    d = [obj(torch.empty(a, dtype=torch.uint8)) for a in n]
    t = [q.submit_serialize([obj(x)], [e], [k(i)]) for i, (x, e) in enumerate(zip(xs, d))]
    assert all(wait(q.query_serialize_result, a) for a in t)
    ys = [obj(torch.empty_like(x)) for x in xs]
    t = [q.submit_deserialize([e], [y], [k(i)]) for i, (e, y) in enumerate(zip(d, ys))]
    assert all(wait(q.query_deserialize_result, a) for a in t)
    for i, (y, (b, r)) in enumerate(zip(ys, ref)):
        assert err(y.tensor, xs[i]) <= MAX_ERR and err(y.tensor, r) < 1e-2, i
    x = xs[:6]
    d = [obj(torch.empty(a, dtype=torch.uint8)) for a in n[:6]]
    assert wait(q.query_serialize_result, q.submit_serialize([obj(a) for a in x], d, [k(i) for i in range(6)]))
    q.close()


@check("storage manager with files")
def _():
    from lmcache.v1.distributed.config import EvictionConfig, L1ManagerConfig, L1MemoryManagerConfig, StorageManagerConfig
    from lmcache.v1.distributed.l2_adapters.config import L2AdaptersConfig
    from lmcache.v1.distributed.l2_adapters.fs_l2_adapter import FSL2AdapterConfig
    from lmcache.v1.distributed.storage_manager import StorageManager
    from tests.v1.distributed.serde.test_turboquant import _finish_read_until_clean, _wait_for_condition, _wait_for_fs_l2_store, _wait_for_prefetch_status
    from tests.v1.distributed.utils import single_row_spec

    xs = [ch(i, 1) for i in range(4)]
    layout = MemoryLayoutDesc([xs[0].shape], [xs[0].dtype])
    ks = [k(100 + i) for i in range(4)]
    with tempfile.TemporaryDirectory() as td:
        a = FSL2AdapterConfig(base_path=td, relative_tmp_dir="tmp")
        a.serde_config = SerdeConfig("compact", {})

        def make():
            return StorageManager(StorageManagerConfig(l1_manager_config=L1ManagerConfig(memory_config=L1MemoryManagerConfig(size_in_bytes=2**28, use_lazy=True, init_size_in_bytes=2**27)),
                                                       eviction_config=EvictionConfig(eviction_policy="LRU"), l2_adapter_config=L2AdaptersConfig(adapters=[a]), prefetch_policy="skip_l1"))

        sm = make()
        try:
            r, own = sm.reserve_write(ks, layout)
            assert len(r) == 4, r
            for q, x in zip(ks, xs):
                r[q].tensor.copy_(x)
            sm.finish_write(list(r), own)
            assert _wait_for_fs_l2_store(sm, td, 4), "not stored"
            size = sum(os.path.getsize(os.path.join(a_, f)) for a_, _, fs in os.walk(td) for f in fs)
            assert size < 4 * xs[0].numel() * 2 / 3, ("bytes on disk", size)
            sm.clear()
            _wait_for_condition(lambda: sm.report_status()["l1_manager"]["total_object_count"] == 0)
            h = sm.submit_prefetch_task(single_row_spec(ks, layout))
            hit = _wait_for_prefetch_status(sm, h)
            assert hit is not None and all(hit[0].test(i) for i in range(4)), "prefetch"
            _, objs = sm.unsafe_read(ks)
            for o, x in zip(objs, xs):
                assert err(o.tensor.cpu(), x) <= MAX_ERR
            _finish_read_until_clean(sm, ks)
            fs = sorted(os.path.join(a_, f) for a_, _, q in os.walk(td) for f in q)
            os.truncate(fs[0], os.path.getsize(fs[0]) // 2)  # a file cut short is a miss, the others still load
            sm.close()
            sm = make()  # fresh memory: nothing of the old payload is left in a buffer
            h = sm.submit_prefetch_task(single_row_spec(ks, layout))
            hit = _wait_for_prefetch_status(sm, h)
            got = [i for i in range(4) if hit[0].test(i)]
            cut = [i for i in range(4) if ks[i].chunk_hash.hex() in fs[0]]
            assert cut and not set(got) & set(cut), ("a cut file was loaded", got, cut)
        finally:
            sm.close()


@check("a cut raw file is still a miss")
def _():
    from lmcache.v1.distributed.l2_adapters.fs_l2_adapter import FSL2Adapter, FSL2AdapterConfig

    x = ch(5, 5, 16)
    with tempfile.TemporaryDirectory() as td:
        a = FSL2Adapter(FSL2AdapterConfig(base_path=td))
        a.submit_store_task([k(7), k(8)], [obj(x.clone()), obj(x.clone())])
        for _ in range(500):
            if len([f for f in os.listdir(td) if f.endswith(".data")]) == 2:
                break
            time.sleep(0.01)
        time.sleep(0.1)
        f = sorted(os.listdir(td))
        assert len(f) == 2, f
        os.truncate(os.path.join(td, f[0]), 1000)
        y = [obj(torch.zeros_like(x)) for _ in range(2)]
        t = a.submit_load_task([k(7), k(8)], y)
        r = None
        while r is None:
            r = a.query_load_result(t)
            time.sleep(0.01)
        assert sum(r.test(i) for i in range(2)) == 1, "raw file cut short"
        a.close()


p.close()
with open(OUT, "w") as f:
    json.dump(R, f)
print(json.dumps(R)[:3000], flush=True)
os._exit(0)
