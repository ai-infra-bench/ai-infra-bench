import io, json, sys, threading, tempfile, traceback, gc, weakref
from pathlib import Path
from unittest.mock import patch

import torch
import torch.distributed as dist
from fsspec.asyn import AsyncFileSystem
from fsspec.implementations.local import LocalFileSystem
from fsspec.implementations.cached import SimpleCacheFileSystem

dist.__path__.insert(0, sys.path[-1])
import torch.distributed.checkpoint as dcp
from torch.distributed.checkpoint.fsspec_filesystem import FsspecReader
from torch.distributed.checkpoint.filesystem import _StorageInfo
from torch.distributed.checkpoint._extension import StreamTransformExtension
from torch.distributed.checkpoint.metadata import MetadataIndex
from torch.distributed.checkpoint.planner import (
    ReadItem,
    LoadPlan,
    LoadItemType as Kind,
)

payload = json.loads(Path(sys.argv[2]).read_text())
x = payload["x"]
n = len(x)
main = threading.get_ident()
output = {
    "run_nonce": payload["run_nonce"],
    "source": str(Path(dcp.__file__).resolve()),
}
original_load = torch.load
original_copy = torch.Tensor.copy_


class Reverse(StreamTransformExtension):
    registry_name = staticmethod(lambda: "reverse")
    from_descriptor = staticmethod(lambda version: Reverse())

    def get_descriptor(self):
        return "reverse/1"

    def transform_to(self, stream):
        raise NotImplementedError

    def transform_from(self, stream):
        class Pipe(io.BytesIO):
            def seekable(self):
                return False

        return Pipe(stream.read()[::-1])


class Store(AsyncFileSystem):
    cachable = False

    def __init__(self, files):
        super().__init__()
        self.files = files
        self.calls = []
        self.opens = []
        self.change = lambda batch, data: data

    def open(self, path, mode="rb", **kw):
        self.opens.append(str(path))
        return io.BytesIO(self.files[str(path)])

    async def _cat_ranges(self, paths, starts, ends, max_gap=None, batch_size=None,
                          on_error="return", **kw):
        # The fixture's blocking gates must not stall fsspec's shared event loop.
        import asyncio

        return await asyncio.to_thread(
            self.cat_ranges, paths, starts, ends, on_error=on_error, **kw
        )

    def cat_ranges(self, paths, starts, ends, on_error="return", **kw):
        if isinstance(starts, int):
            starts = [starts] * len(paths)
        if isinstance(ends, int):
            ends = [ends] * len(paths)
        spans = list(zip(map(str, paths), starts, ends, strict=True))
        self.calls.append([spans, on_error])
        return self.change(spans, [self.files[p][i:j] for p, i, j in spans])


def model(count, byte=-1, reverse=-1, extra=None, **opts):
    storage = {}
    files = {}
    items = []
    dest = {}
    spans = []
    for i in range(count):
        key = str(i)
        name = "a" if i < 5 else "z"
        path = "/bucket/" + name
        buf = io.BytesIO()
        width = 4 + (extra or {}).get(i, 0)
        torch.save(x[i] if i == byte else torch.arange(width) + x[i], buf)
        data = buf.getvalue()
        if i == reverse:
            data = data[::-1]
        start = len(files.get(path, b"")) + 7
        files[path] = files.get(path, b"") + b"padding" + data
        spans.append((path, start, start + len(data)))
        idx = MetadataIndex(key, None if i == byte else [0])
        storage[idx] = _StorageInfo(
            name, start, len(data), ["reverse/1"] if i == reverse else None
        )
        items.append(
            ReadItem(
                Kind.BYTE_IO if i == byte else Kind.TENSOR,
                idx,
                torch.Size([1]),
                idx,
                torch.Size([1]),
                torch.Size([2]),
            )
        )
        dest[key] = torch.full((4,), -1, dtype=torch.long)
    budget = opts.get("max_inflight_bytes")
    if callable(budget):
        opts["max_inflight_bytes"] = budget(spans)
    reader = FsspecReader("/bucket", **opts)
    reader.transforms.extension_registry.register(Reverse)
    reader.storage_data.update(storage)
    reader.fs.fs = Store(files)
    return reader, LoadPlan(items[::-1]), dest, spans


def read(reader, plan, planner):
    future = reader.read_data(plan, planner)
    return [future.done(), future.wait()]


def planner_for(dest):
    p = dcp.DefaultLoadPlanner(flatten_state_dict=False)
    p.set_up_planner(dest)
    return p


def overlap():
    r, plan, d, spans = model(n, max_batch_size=2, io_workers=2, cpu_workers=2)
    two_reads = threading.Barrier(2, timeout=4)
    meet = threading.Barrier(3, timeout=4)
    lock = threading.Lock()
    committed = []
    snapshots = []
    loads = []
    live = []
    active = [0, 0]
    peaks = [0, 0]
    retained = []

    def start(i):
        active[i] += 1
        peaks[i] = max(peaks[i], active[i])

    def fetch(batch, data):
        with lock:
            start(0)
            snapshots.append([spans.index(batch[0]), len(committed)])
        try:
            if batch[0] in spans[:3]:
                two_reads.wait()
            if batch[0] == spans[2]:
                meet.wait()
            return data
        finally:
            with lock:
                active[0] -= 1

    def decode(*a, **kw):
        with lock:
            start(1)
            location = kw.get("map_location", a[1] if len(a) > 1 else None)
            loads.append([str(location), kw.get("weights_only", True)])
            number = len(loads)
        try:
            if number <= 2:
                meet.wait()
            t = original_load(*a, **kw)
            live.append(weakref.ref(t))
            return t
        finally:
            with lock:
                active[1] -= 1

    class Logging(dcp.DefaultLoadPlanner):
        def commit_tensor(self, req, t):
            committed.append(req.dest_index.fqn)
            retained.append(sum(ref() is not None for ref in live))

    p = Logging(flatten_state_dict=False)
    p.set_up_planner(d)
    r.fs.fs.change = fetch
    # Cover aliases imported at module scope as well as torch.load itself.
    from contextlib import ExitStack

    with ExitStack() as stack:
        for name, module in list(sys.modules.items()):
            if name.startswith("torch.distributed.checkpoint.") and module is not None:
                for attr, value in list(vars(module).items()):
                    if value is original_load:
                        stack.enter_context(patch.object(module, attr, decode, create=True))
        stack.enter_context(patch.object(torch, "load", decode, create=True))
        stack.enter_context(patch.object(torch.serialization, "load", decode, create=True))
        result = read(r, plan, p)
    gc.collect()
    return dict(
        peaks=peaks,
        active=active,
        retained=retained,
        loads=loads,
        scheduled=snapshots,
        committed=committed,
        values=[t.tolist() for t in d.values()],
        result=result,
        live=sum(ref() is not None for ref in live),
    )


def custom():
    r, plan, d, spans = model(
        8, byte=3, reverse=6, max_batch_size=3, io_workers=1, cpu_workers=3
    )
    plan.items.insert(0, plan.items[-1])
    events = []
    scratch = torch.zeros(2, dtype=torch.long)

    class Scratch(dcp.DefaultLoadPlanner):
        def log(self, req, *data):
            events.append([threading.get_ident() == main, req.dest_index.fqn, *data])

        def resolve_tensor(self, req):
            self.log(req, "resolve")
            return scratch

        def commit_tensor(self, req, t):
            self.log(req, "commit", t.tolist())
            t.fill_(-100)

        def load_bytes(self, req, b):
            self.log(req, "bytes", b.tell(), original_load(b, weights_only=True))

    result = read(r, plan, Scratch())
    return dict(
        events=events,
        spans=spans,
        calls=r.fs.fs.calls,
        opens=r.fs.fs.opens,
        result=result,
        plan=[req.dest_index.fqn for req in plan.items],
    )


def copies(mode):
    r, plan, d, _ = model(6, io_workers=1, cpu_workers=2)
    base = torch.full((32,), -1, dtype=torch.long)
    if mode == "alias":
        d = {str(i): base[i : i + 4] for i in range(6)}
    if mode == "strided":
        d = {str(i): base[i : i + 24 : 6] for i in range(6)}
    pointers = {t[1:].data_ptr() for t in d.values()}
    active = 0
    peak = 0
    calls = 0
    lock = threading.Lock()
    gate = threading.Barrier(2, timeout=4)

    def copy(dst, src, *a, **kw):
        nonlocal active, peak, calls
        if dst.data_ptr() not in pointers:
            return original_copy(dst, src, *a, **kw)
        with lock:
            active += 1
            calls += 1
            peak = max(active, peak)
            number = calls
        try:
            if mode == "parallel" and number <= 2:
                gate.wait()
            if mode == "alias" and number == 1:
                try:
                    gate.wait(timeout=0.25)
                except threading.BrokenBarrierError:
                    pass
            return original_copy(dst, src, *a, **kw)
        finally:
            with lock:
                active -= 1

    with patch.object(torch.Tensor, "copy_", copy, create=True):
        read(r, plan, planner_for(d))
    return dict(peak=peak, values=[t.tolist() for t in d.values()], base=base.tolist())


def parallel_copies():
    # Exercise the same restore path before sampling, with fresh targets each time.
    warmup = copies("parallel")
    return {"warmup": warmup, "samples": [copies("parallel") for _ in range(5)]}


def fault(kind):
    r, plan, d, _ = model(3)
    fs = r.fs.fs

    def mutate(batch, data):
        if kind == "raised":
            raise PermissionError("remote")
        if kind == "inline":
            data[-1] = PermissionError("remote")
        if kind == "few":
            data.pop()
        if kind == "many":
            data.append(data[-1])
        if kind == "short":
            data[-1] = data[-1][:-1]
        if kind == "long":
            data[-1] += b"!"
        if kind == "bad":
            data[-1] = bytes(len(data[-1]))
        return data

    fs.change = mutate
    if kind == "shape":
        d["1"] = torch.ones(4, 2)
    try:
        read(r, plan, planner_for(d))
        error = None
    except BaseException as e:
        error = [type(e).__name__, str(e)[:80]]
    return [error, len(fs.calls), fs.opens, d["0"].tolist()]


def coupled_failure(kind):
    # The middle batch spans two shards: tensor, byte record, then a bad tensor.
    r, plan, d, spans = model(9, byte=4, reverse=1, max_batch_size=3, io_workers=3)
    fs = r.fs.fs
    later_ready = threading.Event()
    events = []
    responses = []

    def fetch(batch, data):
        start = spans.index(batch[0])
        if start == 3:
            if not later_ready.wait(timeout=10):
                raise TimeoutError("later range read did not overlap stalled read")
            if kind == "corrupt":
                data[-1] = bytes(len(data[-1]))
            else:
                data[-1] = PermissionError("middle")
        responses.append(start)
        if start == 6:
            later_ready.set()
            if kind == "multiple":
                raise FileNotFoundError("later")
        return data

    class Recording(dcp.DefaultLoadPlanner):
        def load_bytes(self, req, value):
            events.append(["bytes", req.dest_index.fqn])

        def resolve_tensor(self, req):
            events.append(["resolve", req.dest_index.fqn])
            return super().resolve_tensor(req)

        def commit_tensor(self, req, tensor):
            events.append(["commit", req.dest_index.fqn])

    fs.change = fetch
    p = Recording(flatten_state_dict=False)
    p.set_up_planner(d)
    try:
        read(r, plan, p)
        error = None
    except Exception as exc:
        error = [type(exc).__name__, str(exc)[:80]]
    return dict(
        error=error,
        events=events,
        responses=responses,
        opens=fs.opens,
        values=[v.tolist() for v in d.values()],
    )


def pressure():
    # Two exact-fit reads, a blocked successor, an oversized two-record
    # batch, then three small reads that can overlap after it drains.
    def budget(spans):
        return sum(spans[i][2] - spans[i][1] for i in (0, 0, 1, 2))

    r, plan, d, spans = model(
        13, extra={1: 512, 5: 2048}, max_batch_size=2, io_workers=3,
        max_inflight_bytes=budget,
    )
    plan.items.insert(0, plan.items[-1])
    first = threading.Barrier(2, timeout=10)
    buffered = threading.Event()
    tail = threading.Barrier(3, timeout=10)
    trace = []
    lock = threading.Lock()

    def fetch(batch, data):
        i = spans.index(batch[0])
        with lock:
            trace.append(["start", i])
        if i in (0, 1):
            first.wait()
        if i == 0 and not buffered.wait(timeout=10):
            raise TimeoutError("second batch did not finish during first read")
        if i in (7, 9, 11):
            tail.wait()
        with lock:
            trace.append(["ready", i])
        if i == 1:
            buffered.set()
        return data

    class Recorder(dcp.DefaultLoadPlanner):
        def commit_tensor(self, req, tensor):
            with lock:
                trace.append(["commit", int(req.dest_index.fqn)])

    p = Recorder(flatten_state_dict=False)
    p.set_up_planner(d)
    r.fs.fs.change = fetch
    result = read(r, plan, p)
    return dict(trace=trace, spans=spans, calls=r.fs.fs.calls, opens=r.fs.fs.opens,
                values=[v.tolist() for v in d.values()], result=result)


def retry():
    r, plan, _, spans = model(6, max_batch_size=2, io_workers=3, max_inflight_bytes=65536)
    fs = r.fs.fs
    later = threading.Event()

    def fetch(batch, data):
        if batch[0] == spans[4]:
            later.set()
        if batch[0] == spans[2]:
            if not later.wait(timeout=10):
                raise TimeoutError("no overlapping later read")
            raise PermissionError("transient")
        return data

    def destinations():
        base = torch.full((9,), -1, dtype=torch.long)
        return base, planner_for({str(i): base[i:i + 4] for i in range(6)})

    old, planner = destinations()
    fs.change = fetch
    error = None
    try:
        read(r, plan, planner)
    except Exception as exc:
        error = [type(exc).__name__, str(exc)[:80]]
    prefix = old.tolist()
    split = len(fs.calls)
    fs.change = lambda batch, data: data
    fresh, planner = destinations()
    result = read(r, plan, planner)
    return dict(error=error, prefix=prefix, old=old.tolist(), fresh=fresh.tolist(),
                spans=spans, calls=fs.calls[split:], opens=fs.opens, result=result)


def shared(mode):
    # Hold one load inside a bulk read or its last callback. Its next
    # record is oversized. Another caller must use the remaining capacity.
    from concurrent.futures import ThreadPoolExecutor

    def budget(spans):
        return sum(end - start for _, start, end in spans[:4 if mode == 'failure' else 2])

    r, plan, dest, spans = model(
        9, extra={0: 512, 8: 2048}, reverse=2, max_batch_size=1,
        io_workers=3 if mode == 'failure' else 2,
        max_inflight_bytes=None if mode == 'io' else budget,
    )
    fs = r.fs.fs
    held, release, later = threading.Event(), threading.Event(), threading.Event()
    trace = []
    lock = threading.Lock()
    transient = mode == 'failure'

    def record(event, i):
        with lock:
            trace.append([event, i])

    def hold():
        record('hold', 0)
        held.set()
        if not release.wait(30):
            raise TimeoutError('stalled peer never released')

    def fetch(batch, data):
        i = spans.index(batch[0])
        record('start', i)
        try:
            if i == 8:
                # If an oversized read started during the held callback,
                # preserve that violation in the trace and unblock cleanup.
                release.set()
            if i == 0 and mode == 'io':
                hold()
            if mode == 'io' and i:
                # Give contending workers a real blocking point without a
                # latency assertion: hand the response through a separate thread.
                with ThreadPoolExecutor(1) as transport:
                    data = transport.submit(list, data).result()
            if transient and i == 2:
                if not later.wait(10):
                    raise TimeoutError('third read could not overlap the second')
                raise PermissionError('middle')
            if transient and i == 3:
                later.set()
                raise FileNotFoundError('later')
            return data
        finally:
            record('ready', i)

    def restore(indices):
        caller = threading.get_ident()
        events = []
        state = {str(i): torch.full_like(dest[str(i)], -1) for i in indices}
        items = [req for req in plan.items if int(req.dest_index.fqn) in indices]

        class Planner(dcp.DefaultLoadPlanner):
            def resolve_tensor(self, req):
                events.append(['resolve', req.dest_index.fqn, threading.get_ident() == caller])
                return super().resolve_tensor(req)

            def commit_tensor(self, req, tensor):
                i = int(req.dest_index.fqn)
                events.append(['commit', str(i), threading.get_ident() == caller])
                if i == 0 and mode != 'io':
                    hold()
                record('commit', i)

        planner = Planner(flatten_state_dict=False)
        planner.set_up_planner(state)
        try:
            result = read(r, LoadPlan(items), planner)
        except Exception as exc:
            result = [type(exc).__name__, str(exc)[:100]]
        record('return', indices[0])
        return [result, events, [t.tolist() for t in state.values()]]

    fs.change = fetch
    peer = [0] if mode == 'io' else [0, 8]
    other = list(range(1, 4 if transient else 8))
    results = []
    with ThreadPoolExecutor(2) as callers:
        first = callers.submit(restore, peer)
        try:
            first.add_done_callback(lambda _: held.set())
            if not held.wait(10) or first.done():
                raise RuntimeError('first restore bypassed its bulk read or planner gate')
            results.append(callers.submit(restore, other).result(timeout=15))
            if transient:
                transient = False
                results.append(callers.submit(restore, other).result(timeout=10))
        finally:
            record('release', 0)
            release.set()
        results.append(first.result(timeout=10))
    return dict(trace=trace, calls=fs.calls, spans=spans, opens=fs.opens, results=results)


def fallback(kind):
    r, plan, d, _ = model(2, batched=kind != "disabled")
    fs = r.fs.fs
    if kind == "sync":
        fs.async_impl = False
    if kind == "wrapped":
        fs.fs = LocalFileSystem()
    if kind == "cached":
        fs.fs = SimpleCacheFileSystem(fs=fs.__class__({}))
    read(r, plan, planner_for(d))
    return [len(fs.calls), fs.opens, [t.tolist() for t in d.values()]]


def limits():
    errors = []
    for option in (
        "max_batch_size", "max_batch_bytes", "io_workers", "cpu_workers", "max_inflight_bytes"
    ):
        try:
            FsspecReader("/bucket", **{option: 0})
        except ValueError:
            errors.append(option)
    r, plan, d, _ = model(0)
    empty = read(r, plan, planner_for(d))
    batches = []
    for limit in (1, 3500):
        r, plan, d, spans = model(6, max_batch_bytes=limit, io_workers=1)
        read(r, plan, planner_for(d))
        batches.append([spans, r.fs.fs.calls])
    return [errors, empty, batches]


def roundtrip():
    with tempfile.TemporaryDirectory() as root:
        dcp.save({"a": torch.tensor(x), "b": "book"}, checkpoint_id=root)
        reader = FsspecReader(root)
        fs = Store({str(p): p.read_bytes() for p in Path(root).iterdir()})
        reader.fs.fs = fs
        state = {"a": torch.zeros(n, dtype=torch.long), "b": "wrong"}
        dcp.load(state, storage_reader=reader)
        return [state["a"].tolist(), state["b"], len(fs.calls)]


for fn, args in [
    (roundtrip, [""]),
    (limits, [""]),
    (custom, [""]),
    (overlap, [""]),
    (pressure, [""]),
    (retry, [""]),
    (shared, ["bytes", "io", "failure"]),
    (parallel_copies, [""]),
    (copies, ["alias", "strided"]),
    (fallback, ["disabled", "sync", "wrapped", "cached"]),
    (coupled_failure, ["corrupt", "multiple"]),
    (fault, ["raised", "inline", "few", "many", "short", "long", "bad", "shape"]),
]:
    for arg in args:
        try:
            output[fn.__name__ + arg] = fn(arg) if arg else fn()
        except BaseException:
            output[fn.__name__ + arg] = {"exception": traceback.format_exc()[-800:]}
Path(sys.argv[4]).write_text(json.dumps(output))
