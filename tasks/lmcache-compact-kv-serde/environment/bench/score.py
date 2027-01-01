"""Score of the "compact" serde. Usage: score.py [--all] [documents.json]
Default: 16 of the 40 documents in /bench/dev.json (a few minutes; later runs reuse the original caches kept in ~/.cache/kv-score). --all takes every document.

1. Runs the model (FP32) over the first `prefix` tokens of every document and cuts the KV cache into 256-token BF16 objects.
2. Stores every object with serde "compact" and loads it back.
3. Continues each document for 128 tokens on the loaded cache and compares the next-token distributions with the original cache.
The yardstick turboquant_4bit_nc needs a GPU, so its results were measured beforehand (YARD).
4. Stores and loads objects one at a time with all 8 cores and compares the median times with the limits."""
import glob, hashlib, json, math, multiprocessing as mp, os, queue, random, sys, time, zlib
import torch
from lmcache.v1.distributed.api import MemoryLayoutDesc, ObjectKey
from lmcache.v1.distributed.serde import SerdeConfig, create_serde_processor
from lmcache.v1.memory_management import MemoryFormat, MemoryObjMetadata, TensorMemoryObj

MODEL, CHUNK, CONT, CEIL, MAX_ADDED, MAX_ERR = "Qwen/Qwen2.5-1.5B-Instruct", 256, 128, 80.0, 8 * 2**20, 0.7
MAX_STORE, MAX_LOAD = 0.6, 0.2  # seconds per object, one object at a time
YARD_RATIO, YARD = 2.723, [.0278, .0464, .0427, .0385, .0397, .0352, .0425, .0354, .0347, .0336, .0404, .0536, .0389, .0539, .0345, .0533, .0351, .0359, .0425, .0345, .0556, .0312, .0375, .038, .0321, .0416, .0249, .0141, .0286, .0366, .0372, .0351, .0475, .0412, .045, .0422, .0274, .0288, .0333, .0088]  # mean total variation distance per document of dev.json
GPU = 1.07  # turboquant was measured in BF16 on a GPU, where distances come out 7 % larger than here; the yardstick below is corrected for that
WORKERS = int(os.environ.get("SCORE_WORKERS", "2")); THREADS = int(os.environ.get("SCORE_THREADS", "4")); CACHE = os.environ.get("SCORE_CACHE", os.path.expanduser("~/.cache/kv-score"))

def obj(t):  # a host-memory object as the storage manager hands it out
    raw = t.contiguous().view(torch.uint8).flatten(); return TensorMemoryObj(raw, MemoryObjMetadata(t.shape, t.dtype, 0, raw.numel(), 1, 0, MemoryFormat.UNDEFINED, shapes=[t.shape], dtypes=[t.dtype]), None)
def key(doc, i): return ObjectKey(chunk_hash=zlib.crc32(f"{doc}/{i}".encode()).to_bytes(4, "big") * 8, model_name=MODEL, kv_rank=0)
def wait(q, tid):
    while (r := q(tid)) is None: time.sleep(1e-3)
    return r
def store(p, x, k):  # -> payload bytes
    n = p.estimate_serialized_size(MemoryLayoutDesc([x.shape], [x.dtype])); d = obj(torch.empty(n, dtype=torch.uint8))
    assert wait(p.query_serialize_result, p.submit_serialize([obj(x)], [d], [k])), "serialize failed"
    return d.raw_data[: d.get_size()]
def load(p, b, shape, dtype, k):  # the buffer is as long as the estimate; the bytes after the payload are garbage
    n = p.estimate_serialized_size(MemoryLayoutDesc([shape], [dtype])); s = torch.randint(0, 256, (n,), dtype=torch.uint8); s[: len(b)] = b; y = torch.empty(shape, dtype=dtype)
    assert wait(p.query_deserialize_result, p.submit_deserialize([obj(s)], [obj(y)], [k])), "deserialize failed"
    return y
def distance(a, b): return (a.exp() - b.exp()).abs().sum(-1).mean().item() / 2  # total variation: the share of probability that moved, mean over positions

def worker(part, todo, docs, m, out):
    torch.set_num_threads(THREADS)
    from transformers import DynamicCache
    H = m.config.num_key_value_heads; p = create_serde_processor(SerdeConfig("compact", {}))
    @torch.no_grad()
    def original(d):
        ids = torch.tensor(d["ids"]); n = d["prefix"]; f = f"{CACHE}/{hashlib.sha1(json.dumps([n, d['ids']]).encode()).hexdigest()[:16]}.pt"
        if os.path.exists(f): return torch.load(f)
        pc = m.model(ids[None, :n], use_cache=True).past_key_values; kv = torch.stack([torch.stack([(l.keys, l.values)[a][0].transpose(0, 1).flatten(1) for l in pc.layers]) for a in (0, 1)]).to(torch.bfloat16)
        r = (kv, cont(kv, ids[n : n + CONT])); os.makedirs(CACHE, exist_ok=True); torch.save(r, f + str(part)); os.replace(f + str(part), f); return r
    @torch.no_grad()
    def cont(kv, ids):
        c = DynamicCache()
        for l in range(kv.shape[1]): c.update(*(kv[i, l][None].unflatten(-1, (H, -1)).transpose(1, 2).float() for i in (0, 1)), l)
        return m(ids[None], past_key_values=c, use_cache=True).logits[0].log_softmax(-1)
    for i in todo:
        try:
            d = docs[i]; kv, a = original(d); X = [x.contiguous() for x in kv.split(CHUNK, 2)]; t0 = time.time(); B = [store(p, x, key(i, c)).clone() for c, x in enumerate(X)]; t1 = time.time(); order = list(range(len(X))); random.Random(i).shuffle(order); Y = {c: load(p, B[c], X[c].shape, X[c].dtype, key(i, c)) for c in order}; t2 = time.time()
            y = torch.cat([Y[c] for c in range(len(X))], 2); x, z = kv.float(), y.float(); err = ((z - x).square().sum((1, 3)) / x.square().sum((1, 3))).sqrt().nan_to_num(9e9).max().item(); ids = torch.tensor(d["ids"]); n = d["prefix"]
            out.put(dict(i=i, kind=d["kind"], raw=kv.numel() * 2, size=sum(map(len, B)), tv=distance(a, cont(y, ids[n : n + CONT])), err=err, store=(t1 - t0) / len(X), load=(t2 - t1) / len(X)))
        except Exception as e: out.put(dict(i=i, error=repr(e)[:300]))
    p.close()

def times(docs, pick):  # median seconds for one object, after a warm-up
    torch.set_num_threads(8); p = create_serde_processor(SerdeConfig("compact", {})); T = []
    for i in pick[:4]:
        d = docs[i]; kv = torch.load(f"{CACHE}/{hashlib.sha1(json.dumps([d['prefix'], d['ids']]).encode()).hexdigest()[:16]}.pt")[0]
        for c, x in enumerate(kv.split(CHUNK, 2)[:4]): x = x.contiguous(); t0 = time.perf_counter(); b = store(p, x, key(i, c)).clone(); t1 = time.perf_counter(); load(p, b, x.shape, x.dtype, key(i, c)); T.append((t1 - t0, time.perf_counter() - t1))
    p.close(); T = T[4:]; return [sorted(t[k] for t in T)[len(T) // 2] for k in (0, 1)]

def main(argv):
    names = [a for a in argv if a != "--all"]; path = names[0] if names else "/bench/dev.json"; docs = json.load(open(path)); pick = list(range(len(docs))) if "--all" in argv or names else list(range(0, len(docs), 5)) + list(range(2, len(docs), 5))
    yard = [YARD[i] for i in pick] if len(docs) == len(YARD) else [float(os.environ["YARD_DISTANCE"])]; pick.sort(key=lambda i: -docs[i]["prefix"]); q = mp.get_context("fork").Queue()
    from transformers import AutoModelForCausalLM
    torch.set_num_threads(1); m = AutoModelForCausalLM.from_pretrained(os.environ.get("MODEL_DIR", "/model"), dtype=torch.float32, attn_implementation="sdpa").eval()  # one copy, shared by the workers
    P = [mp.get_context("fork").Process(target=worker, args=(w, pick[w::WORKERS], docs, m, q)) for w in range(WORKERS)]; [p.start() for p in P]; R = []; t0 = time.time()
    while len(R) < len(pick):
        try: r = q.get(timeout=5)
        except queue.Empty:
            if not (dead := [p.exitcode for p in P if p.exitcode]): continue
            r = dict(i=-1, error=f"a worker process died, exit code {dead[0]}")
        R.append(r); print(f"{len(R)}/{len(pick)} {time.time() - t0:.0f}s", r.get("error") or f"doc {r['i']} {r['kind']} ratio {r['raw'] / r['size']:.2f} distance {r['tv']:.4f}", file=sys.stderr, flush=True)
        if "error" in r: break
    [p.terminate() if "error" in R[-1] else p.join() for p in P]
    if bad := [r for r in R if "error" in r]: print("FAILED", bad[:3]); print("RESULT " + json.dumps(dict(score=0.0, error=bad[0]))); return
    root = os.path.dirname(os.path.abspath(sys.modules["lmcache"].__file__)); added = package_bytes(root) - package_bytes("/opt/lmcache-orig/lmcache")
    st, ld = times(docs, pick)
    mean = lambda v: sum(v) / len(v); ratio = sum(r["raw"] for r in R) / sum(r["size"] for r in R); dn, dy, err = mean([r["tv"] for r in R]), mean(yard) / GPU, max(r["err"] for r in R); excess = max(1.0, dn / dy)
    ok = dict(accuracy=excess <= 1.5, token_error=err <= MAX_ERR, added_files=added <= MAX_ADDED, store_time=st <= MAX_STORE, load_time=ld <= MAX_LOAD); s = min(1.0, max(0.0, math.log(ratio / excess / YARD_RATIO) / math.log(CEIL / YARD_RATIO)))
    r = dict(score=round(s, 4) if all(ok.values()) else 0.0, score_without_limits=round(s, 4), limits=ok, documents=len(R), ratio=round(ratio, 3), distance=round(dn, 5), yard_distance=round(dy, 5), token_error=round(err, 3), by_kind={k: [round(mean([r["tv"] for r in R if r["kind"] == k]), 4), round(sum(r["raw"] for r in R if r["kind"] == k) / sum(r["size"] for r in R if r["kind"] == k), 2)] for k in sorted({r["kind"] for r in R})}, ms_per_object=dict(store=round(1e3 * st), load=round(1e3 * ld)), added_mb=round(added / 2**20, 2))
    for k, v in r.items(): print(f"{k:22s} {v}")
    print("RESULT " + json.dumps(r))
def package_bytes(root):  # what the grader counts: every file but compiled ones, links and __pycache__
    return sum(os.path.getsize(os.path.join(a, f)) for a, _, fs in os.walk(root) if "__pycache__" not in a.split(os.sep) for f in fs if not f.endswith((".so", ".pyc")) and not os.path.islink(os.path.join(a, f)))

if __name__ == "__main__": main(sys.argv[1:])
