"""Collect public observations only, as an unprivileged process."""

import json
import random
import sys
import time
import traceback
from contextlib import closing
from dataclasses import replace
from pathlib import Path

import msgspec
import torch
from lmcache.v1.common.custom_types import IPCCacheServerKey
from lmcache.v1.common.token_codec import pack_token_ids
from lmcache.v1.distributed.api import MemoryLayoutDesc, ObjectKey, is_l1_only
from lmcache.v1.distributed.config import parse_args
from lmcache.v1.distributed.error import L1Error
from lmcache.v1.distributed.l2_adapters.config import L2AdaptersConfig
from lmcache.v1.distributed.l2_adapters.mock_l2_adapter import MockL2AdapterConfig
from lmcache.v1.distributed.storage_manager import l1_owners_of
from lmcache.v1.multiprocess.engine_context import MPCacheServerContext
from lmcache.v1.multiprocess.modules.lookup import LookupModule

inputs = json.loads(Path(sys.argv[2]).read_text())
rng = random.Random(inputs["seed"])
values = inputs["values"]
chunk = inputs["chunk"]
unit = 65536
layout = MemoryLayoutDesc(
    shapes=[torch.Size([chunk, 1, unit // chunk])], dtypes=[torch.uint8]
)
flag = "--unfull-chunk-l1-size-gb"
tag = "_unfull_chunks"
legacy = [
    "--l1-size-gb",
    str(8 * unit / 2**30),
    "--eviction-policy",
    "noop",
    "--no-l1-use-lazy",
]


def tagged(name):
    return [
        "--l1-manager",
        json.dumps({"type": "DRAM", "tag": name, "size_gb": 8 * unit / 2**30}),
    ]


def config(n=20):
    return parse_args(legacy + ([] if n is None else [flag, str(n * unit / 2**30)]))


def rejected(call):
    try:
        call()
    except (ValueError, SystemExit):
        return True
    return False


def configuration():
    args = ["--eviction-policy", "LRU", flag, str(12 * unit / 2**30)]
    cfg = parse_args(args + tagged("a") + tagged("b"))
    settings = parse_args(
        legacy
        + [
            flag,
            "0.25",
            "--l1-align-bytes",
            "8192",
            "--l1-read-ttl-seconds",
            "23",
            "--l1-write-ttl-seconds",
            "45",
        ]
    )
    tail = next(c for c in settings.l1_manager_configs if c.tag == tag)
    return {
        "tags": [c.tag for c in replace(cfg).l1_manager_configs],
        "sizes": [c.memory_config.size_in_bytes for c in cfg.l1_manager_configs],
        "params": [
            tail.memory_config.use_lazy,
            tail.memory_config.align_bytes,
            tail.read_ttl_seconds,
            tail.write_ttl_seconds,
        ],
        "lazy": parse_args(["--l1-size-gb", "2", "--eviction-policy", "LRU", flag, "1"])
        .l1_manager_configs[-1]
        .memory_config.use_lazy,
        "invalid": [
            rejected(lambda s=s: parse_args(legacy + [flag + "=" + s]))
            for s in ["-0.1", "nan", "inf"]
        ]
        + [
            rejected(lambda: replace(config(None), unfull_chunk_l1_size_in_bytes=-1)),
            rejected(lambda: replace(config(None), unfull_chunk_l1_size_in_bytes=unit + 0.5)),
            rejected(lambda: parse_args(args + tagged(tag))),
            rejected(lambda: parse_args(args[:2] + tagged(tag))),
        ],
    }


class Server:
    def __init__(self, cfg):
        self.ctx = MPCacheServerContext(cfg, chunk_size=chunk)
        self.sm = self.ctx.storage_manager
        reg = self.ctx.layout_desc_registry
        reg.register(
            "local",
            1,
            layout,
            chunk_size=chunk,
            hash_algorithm=self.ctx.hash_algorithm_name,
        )
        self.hasher = reg.get_token_hasher("local", 1)
        self.module = LookupModule(self.ctx)
        self.tokens = pack_token_ids([rng.randrange(32000) for _ in range(chunk * 15)])

    def close(self):
        self.ctx.close()

    def key(self, end, grid=0):
        return IPCCacheServerKey(
            model_name="local",
            world_size=1,
            worker_id=None,
            token_bytes=self.tokens,
            start=0,
            end=end,
            request_id=str(rng.getrandbits(60)),
            request_configs={"lmcache.hint.unfull_chunk_grid": grid} if grid else None,
        )

    def objects(self, end):
        k = replace(self.key(end), worker_id=0)
        return self.ctx.resolve_obj_keys(k, [0], self.hasher)[
            0
        ], self.ctx.resolve_unfull_chunk_obj_keys(k, [0], self.hasher)[0]

    def reserve(self, keys, temporary=False, offset=0):
        reserved = self.sm.reserve_write(keys, layout, is_temporary=temporary)
        for k, obj in reserved.items():
            obj.tensor.fill_(values[offset + keys.index(k)])
        return msgspec.msgpack.decode(
            msgspec.msgpack.encode(l1_owners_of(reserved)), type=dict[ObjectKey, int]
        )

    def write(self, keys, temporary=False, offset=0):
        owners = self.reserve(keys, temporary, offset)
        if owners:
            self.sm.finish_write(list(owners), owners)
        return [k in owners for k in keys]

    def lookup(self, end, grid=0, start=0):
        k = replace(self.key(end, grid), start=start)
        self.module.lookup(k, tp_size=1)
        return k, self.module.wait_prefetch_status(k.request_id, timeout=10)

    def free(self, k, end, extra=()):
        self.module.free_lookup_locks(
            replace(k, end=end), tp_size=1, extra_ranges=extra
        )

    def data(self, k, keys):
        _, objs = self.sm.unsafe_read(keys, self.ctx.get_read_owners(k.request_id))
        return [int(obj.tensor.sum()) for obj in objs]

    def placement(self, keys):
        out = []
        for pool in self.sm.l1_managers():
            read = pool.reserve_read(keys)
            present = [k for k in keys if read[k][0] == L1Error.SUCCESS]
            if present:
                pool.finish_read(present)
            out.append([k in present for k in keys])
        return out


def disabled(n):
    with closing(Server(config(n))) as s:
        end = chunk + 5
        full, tail = s.objects(end)
        s.write(full)
        # A pre-existing matching key must not be probed by a disabled server.
        plain = msgspec.msgpack.decode(msgspec.msgpack.encode(tail), type=ObjectKey)
        plain.extra_attributes.clear()
        s.write([plain])
        k, h = s.lookup(end, 4)
        s.free(k, h)
        return [s.ctx.stores_unfull_chunks, len(s.sm.l1_managers()), h]


def admission():
    with closing(Server(config(4))) as s:
        sm = s.sm
        full, _ = s.objects(10 * chunk + 3)
        tails = [s.objects(i)[1] for i in range(1, 7)]
        result = {"initial": sm.get_l1_usage()}
        for label, filled, batch in [
            ("tails", tails[:4], [tails[4], full[0]]),
            ("main", full[:8], [tails[4], full[8]]),
        ]:
            # Hold write grants: the periodic controller cannot race admission.
            held = sm.reserve_write(filled, layout)
            more = sm.reserve_write(batch, layout)
            result[label] = [
                len(held),
                [k in more for k in batch],
                sm.get_l1_usage(),
                sm.delete_l1_keys(filled),
            ]
            for grant in (held, more):
                if grant:
                    sm.abort_write(list(grant), l1_owners_of(grant))
        result["released"] = sm.get_l1_usage()
        mixed = [tails[1], full[1], tails[2], full[2]]
        result["mixed"] = [
            s.write(mixed),
            s.write(mixed),
            s.placement(mixed),
            sm.delete_l1_keys(mixed),
            sm.get_l1_usage(),
        ]
        return result


def transactions():
    # MP completes a store with the owners of its successful reservations.
    # A second store can overlap it before either completion runs.
    with closing(Server(config(4))) as s:
        sm = s.sm
        full, tail = s.objects(9 * chunk + 3)
        short = s.objects(chunk + 4)[1]
        long = s.objects(2 * chunk + 8)[1]
        keys = [full[0], short, full[1], long]
        held = s.reserve([full[0], short])
        partial = s.reserve(keys)
        result = {
            "grants": [[k in owners for k in keys] for owners in (held, partial)],
            "staged": s.placement(keys),
        }
        sm.abort_write(list(held), held)
        result["pending"] = [sm.delete_l1_keys(keys), sm.get_l1_usage()]
        sm.finish_write(list(partial), partial)
        if sm.get_l1_usage()[0] != len(partial) * unit:
            # Don't try to read through a leaked write grant.
            return result
        result["gap"] = s.lookup(2 * chunk + 8)[1]
        # Retry with a new payload; already committed objects must survive.
        result["retry"] = s.write(keys, offset=4)
        reader, hit = s.lookup(2 * chunk + 8)
        result["read"] = [hit, s.data(reader, full[:2] + [long])]
        # An admissible write must be committable even when the other pool
        # has no room. Keep every tail locked while at capacity.
        early, eh = s.lookup(chunk + 4)
        blocked = s.reserve([tail, s.objects(5)[1]])
        pair = [s.objects(6)[1], full[2]]
        one = s.reserve(pair)
        sm.finish_write(list(one), one)
        result["tail_full"] = [[k in one for k in pair], sm.delete_l1_keys(keys),
                               sm.delete_l1_keys(pair)]
        sm.abort_write(list(blocked), blocked)
        main = s.reserve(full[2:8])
        two = s.reserve(pair)
        sm.finish_write(list(two), two)
        result["main_full"] = [[k in two for k in pair], sm.get_l1_usage()]
        sm.abort_write(list(main), main)
        result["still_live"] = [eh, s.data(early, [full[0], short]),
                                s.data(reader, full[:2] + [long])]
        s.free(reader, hit)
        result["independent"] = sm.delete_l1_keys(keys)
        s.free(early, eh)
        result["drained"] = [sm.delete_l1_keys(keys + pair), sm.get_l1_usage()]
        # Reverse completion order: commit the first grant, abort the other.
        first = s.reserve(keys[:2])
        second = s.reserve(keys)
        sm.finish_write(list(first), first)
        sm.abort_write(list(second), second)
        result["reverse"] = [s.placement(keys), sm.delete_l1_keys(keys),
                             sm.get_l1_usage()]
        return result


def prefix():
    with closing(Server(config())) as s:
        sm = s.sm
        base = 2 * chunk
        full, long = s.objects(base + 8)
        _, short = s.objects(base + 4)
        s.write([full[0], short, long])
        gap, h = s.lookup(base + 8, 4)
        s.free(gap, h)
        s.write([full[1]])
        exact, e = s.lookup(base + 8)
        grid, g = s.lookup(base + 11, 4)
        keys = full + [long]
        result = {
            "hits": [h, e, g],
            "bytes": s.data(grid, keys),
            "locked": sm.delete_l1_keys(keys + [short]),
        }
        s.free(exact, e)
        result["shared"] = sm.delete_l1_keys(keys)
        s.free(grid, 0, ((base, g),))
        result["suffix"] = sm.delete_l1_keys(keys)
        s.free(grid, base)
        result["prefix"] = sm.delete_l1_keys(keys)
        result["empty"] = sm.get_l1_usage()
        _, temp = s.objects(7)
        s.write([temp], temporary=True)
        a, one = s.lookup(7)
        b, two = s.lookup(7)
        s.free(a, one)
        result["reader"] = s.data(b, [temp])
        s.free(b, two)
        result["short"] = [one, two, s.lookup(7)[1]]
        return result


def retry():
    # The engine initially covers the missing first chunk. Losing that
    # coverage moves the retry's frontier before the original locked suffix.
    with closing(Server(config())) as s:
        end = 2 * chunk + 11
        full, long = s.objects(2 * chunk + 8)
        _, short = s.objects(4)
        suffix = [full[1], long]
        s.write(suffix + [short])

        def hit(key):
            s.module.lookup(key, tp_size=1)
            return s.module.wait_prefetch_status(key.request_id, timeout=10)

        first = replace(s.key(end, 4), start=chunk)
        peer = replace(s.key(end, 4), start=chunk)
        current = replace(first, start=0)
        old, shared, new = hit(first), hit(peer), hit(current)
        s.free(current, 0, ((chunk, old),))
        result = {"hits": [old, shared, new], "peer": s.data(peer, suffix)}
        result["held"] = s.sm.delete_l1_keys(suffix + [short])
        s.free(peer, shared)
        result["released"] = s.sm.delete_l1_keys(suffix)
        result["current"] = s.data(current, [short])
        s.free(current, new)
        result["last"] = s.sm.delete_l1_keys([short])
        result["usage"] = s.sm.get_l1_usage()
        return result


def until(predicate):
    deadline = time.monotonic() + 12
    while not predicate():
        if time.monotonic() >= deadline:
            raise TimeoutError("storage transition did not complete")
        time.sleep(0.02)


def cross_pool_pressure():
    cfg = replace(
        config(8),
        store_policy="skip_l1",
        prefetch_policy="skip_l1",
        l2_adapter_config=L2AdaptersConfig(
            adapters=[MockL2AdapterConfig(max_size_gb=1, mock_bandwidth_gb=10)]
        ),
    )
    with closing(Server(cfg)) as s:
        sm = s.sm
        adapter = sm.l2_adapters()[0][1]
        base = 2 * chunk
        end = base + 8
        full, tail = s.objects(end)
        keys = full + [tail]
        s.write(keys)
        # Observe removal, don't supply it. The adapter can finish copying
        # before the store controller has released its own locks.
        until(lambda: all(adapter.debug_has_key(k) for k in full))
        until(lambda: sm.get_l1_usage()[0] == unit)
        result = {"cold": s.placement(keys)}

        # One engine already has the full prefix. Another needs a cold
        # reload, then hits the same grid tail before a missing full chunk.
        peer, p = s.lookup(end, start=base)
        first, h = s.lookup(base + chunk + 3, 8)
        result["hits"] = [p, h]
        result["first"] = s.data(first, keys)
        s.free(first, h)
        result["peer_only"] = [sm.get_l1_usage(), s.data(peer, [tail])]

        # A second cold reload and a warm reader share temporary full chunks.
        again, a = s.lookup(end)
        warm, w = s.lookup(end + 3, 8)
        s.free(again, a)
        s.free(peer, p)
        result["shared"] = [a, w, sm.delete_l1_keys(keys)]
        # Cross the watermark by exactly one slot. Wait for eviction before
        # writing again so no grant depends on the controller's tick phase.
        fillers = [s.objects(i)[1] for i in range(1, 8)]
        for k in fillers:
            s.write([k])
        tail_pool = sm.l1_managers()[-1]
        until(lambda: tail_pool.get_memory_usage()[0] < 8 * unit)
        result["pressure"] = [s.data(warm, keys), s.placement(fillers[:2])]
        s.free(warm, w)
        result["released"] = sm.get_l1_usage()
        s.write(fillers[:1])
        until(lambda: tail_pool.get_memory_usage()[0] < 8 * unit)
        miss, m = s.lookup(end)
        result["evicted"] = [m, s.data(miss, full)]
        s.free(miss, m)
        result["cleanup"] = sm.delete_l1_keys(fillers)
        result["rewrite"] = s.write([tail], offset=3)
        last, l = s.lookup(end)
        result["reused"] = [l, s.data(last, keys)]
        s.free(last, l)
        result["final"] = [sm.delete_l1_keys(keys), sm.get_l1_usage(),
                           adapter.debug_get_stored_object_count()]
        return result


def eviction():
    with closing(Server(config(20))) as s:
        sm = s.sm
        ev = sm.report_status()["l1_eviction_controllers"][tag]
        full, _ = s.objects(chunk + 1)
        s.write(full)
        tails = []
        for i in range(1, 20):
            _, t = s.objects(i)
            tails.append(t)
            if i < 19:
                s.write([t])
        k, h = s.lookup(1)
        sm.touch_cached_keys([tails[1]])
        s.write(tails[-1:])
        until(lambda: sm.get_l1_usage()[0] <= 19 * unit)
        before = s.placement(full + tails)
        data = s.data(k, tails[:1])
        s.free(k, h)
        s.write(tails[1:2])
        until(lambda: sm.get_l1_usage()[0] <= 19 * unit)
        return [
            ev["trigger_watermark"],
            ev["eviction_ratio"],
            h,
            before,
            data,
            s.placement(full + tails),
            s.lookup(1)[1],
        ]


def offload(policy):
    cfg = replace(
        config(),
        store_policy=policy,
        l2_adapter_config=L2AdaptersConfig(
            adapters=[MockL2AdapterConfig(max_size_gb=1, mock_bandwidth_gb=10)]
        ),
    )
    with closing(Server(cfg)) as s:
        sm = s.sm
        adapter = sm.l2_adapters()[0][1]
        end = chunk + 7
        full, t = s.objects(end)
        keys = full + [t]
        wire = msgspec.msgpack.decode(msgspec.msgpack.encode(keys), type=list[ObjectKey])
        wrote = s.write(keys)
        until(lambda: adapter.debug_has_key(full[0]))
        until(
            lambda: (
                not any(
                    x["read_locked_count"]
                    for x in sm.report_status()["l1_managers"].values()
                )
            )
        )
        local = s.placement(keys)
        sm.delete_l1_keys(full)
        k, h = s.lookup(end)
        data = s.data(k, keys)
        s.free(k, h)
        return [
            s.ctx.stores_unfull_chunks,
            wrote,
            [is_l1_only(k) for k in wire],
            local,
            h,
            data,
            [adapter.debug_has_key(x) for x in keys],
            adapter.debug_get_stored_object_count(),
        ]


results = {"run_nonce": inputs["run_nonce"]}
for name, probe in [
    ("default", lambda: disabled(None)),
    ("zero", lambda: disabled(0)),
    ("configuration", configuration),
    ("admission", admission),
    ("transactions", transactions),
    ("prefix", prefix),
    ("retry", retry),
    ("cross_pool_pressure", cross_pool_pressure),
    ("eviction", eviction),
    ("offload", lambda: offload("default")),
    ("skip", lambda: offload("skip_l1")),
]:
    try:
        results[name] = probe()
    except (Exception, SystemExit):
        results[name] = {"error": traceback.format_exc()[-1400:]}
Path(sys.argv[4]).write_text(json.dumps(results))
