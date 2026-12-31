"""Collect public observations step-by-step over O_CLOEXEC pipes as an unprivileged worker.

Security invariants:
- No candidate `lmcache` imports at module top level.
- Zero mutable `__main__` globals.
- Captures all stdlib I/O and serialization primitives inside local closures in `main()`
  and scrubs `sys.argv` BEFORE appending the candidate snapshot to `sys.path` or
  importing any candidate module.
- Never reads input files or writes output files; receives one probe's randomized
  parameters at a time over dedicated non-inheritable O_CLOEXEC pipe descriptors.
"""

from contextlib import closing
from dataclasses import replace
import errno
import json
import os
import random
import sys
import time
import traceback

import msgspec
import torch


def main() -> int:
    # 1. Parse protocol descriptors and snapshot path strictly from argv, then scrub argv.
    raw_args = list(sys.argv[1:])
    sys.argv[:] = [sys.argv[0]]
    parsed: dict[str, str] = {}
    idx = 0
    while idx < len(raw_args):
        flag = raw_args[idx]
        if flag in ("--proto-in-fd", "--proto-out-fd", "--snapshot-dir") and idx + 1 < len(raw_args):
            parsed[flag] = raw_args[idx + 1]
            idx += 2
        else:
            raise SystemExit(f"unexpected worker argument: {flag!r}")
    if len(parsed) != 3:
        raise SystemExit("missing required worker protocol arguments")

    raw_in_fd = int(parsed["--proto-in-fd"])
    raw_out_fd = int(parsed["--proto-out-fd"])
    snapshot_dir = parsed["--snapshot-dir"]

    # 2. Re-dup protocol descriptors to fresh O_CLOEXEC fds and close passed numbers.
    in_fd = os.dup(raw_in_fd)
    out_fd = os.dup(raw_out_fd)
    os.set_inheritable(in_fd, False)
    os.set_inheritable(out_fd, False)
    os.close(raw_in_fd)
    os.close(raw_out_fd)

    # 3. Capture stdlib I/O, timing, serialization, and torch primitives locally
    #    BEFORE importing any candidate code.
    _os_read = os.read
    _os_write = os.write
    _os_close = os.close
    _json_loads = json.loads
    _json_dumps = json.dumps
    _format_exc = traceback.format_exc
    _monotonic = time.monotonic
    _sleep = time.sleep
    _EAGAIN = errno.EAGAIN
    _EINTR = errno.EINTR
    _Random = random.Random
    _closing = closing
    _replace = replace
    _msgpack_encode = msgspec.msgpack.encode
    _msgpack_decode = msgspec.msgpack.decode
    _torch_Size = torch.Size
    _torch_uint8 = torch.uint8
    _memoryview = memoryview
    _bytes = bytes
    _bytearray = bytearray
    _rx_buf = _bytearray()

    def _send_msg(payload: dict) -> None:
        encoded = (_json_dumps(payload, ensure_ascii=False, separators=(",", ":")) + "\n").encode("utf-8")
        view = _memoryview(encoded)
        written = 0
        while written < len(encoded):
            try:
                n = _os_write(out_fd, view[written:])
            except OSError as exc:
                if exc.errno == _EINTR:
                    continue
                raise
            if n <= 0:
                raise BrokenPipeError("protocol output pipe closed")
            written += n

    def _recv_msg() -> dict | None:
        while True:
            nl = _rx_buf.find(b"\n")
            if nl != -1:
                line = _bytes(_rx_buf[:nl])
                del _rx_buf[: nl + 1]
                return _json_loads(line.decode("utf-8"))
            try:
                chunk_bytes = _os_read(in_fd, 65536)
            except OSError as exc:
                if exc.errno in (_EINTR, _EAGAIN):
                    continue
                raise
            if not chunk_bytes:
                if _rx_buf:
                    raise RuntimeError("truncated protocol frame on stdin EOF")
                return None
            _rx_buf.extend(chunk_bytes)

    try:
        # 4. Only now expose the read-only candidate snapshot on sys.path and import lmcache.
        sys.path.append(snapshot_dir)
        try:
            from lmcache.v1.common.custom_types import IPCCacheServerKey
            from lmcache.v1.common.token_codec import pack_token_ids
            from lmcache.v1.distributed.api import (
                MemoryLayoutDesc,
                ObjectKey,
                is_l1_only,
            )
            from lmcache.v1.distributed.config import parse_args
            from lmcache.v1.distributed.error import L1Error
            from lmcache.v1.distributed.l2_adapters.config import L2AdaptersConfig
            from lmcache.v1.distributed.l2_adapters.mock_l2_adapter import (
                MockL2AdapterConfig,
            )
            from lmcache.v1.distributed.storage_manager import l1_owners_of
            from lmcache.v1.multiprocess.engine_context import MPCacheServerContext
            from lmcache.v1.multiprocess.modules.lookup import LookupModule
        except (Exception, SystemExit):
            _send_msg({"event": "import_error", "error": _format_exc()[-1400:]})
            return 1

        unit = 65536
        flag = "--unfull-chunk-l1-size-gb"
        tag = "_unfull_chunks"
        legacy = [
            "--l1-size-gb",
            str(8 * unit / 2**30),
            "--eviction-policy",
            "noop",
            "--no-l1-use-lazy",
        ]

        def tagged(name: str) -> list[str]:
            return [
                "--l1-manager",
                _json_dumps({"type": "DRAM", "tag": name, "size_gb": 8 * unit / 2**30}),
            ]

        def config(n=20):
            return parse_args(
                legacy + ([] if n is None else [flag, str(n * unit / 2**30)])
            )

        def rejected(call) -> bool:
            try:
                call()
            except (ValueError, SystemExit):
                return True
            return False

        def until(predicate) -> None:
            deadline = _monotonic() + 12
            while not predicate():
                if _monotonic() >= deadline:
                    raise TimeoutError("storage transition did not complete")
                _sleep(0.02)

        def run_probe(probe_name: str, seed: int, chunk: int, values: list[int]):
            rng = _Random(seed)
            layout = MemoryLayoutDesc(
                shapes=[_torch_Size([chunk, 1, unit // chunk])],
                dtypes=[_torch_uint8],
            )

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
                    self.tokens = pack_token_ids(
                        [rng.randrange(32000) for _ in range(chunk * 15)]
                    )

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
                        request_configs=(
                            {"lmcache.hint.unfull_chunk_grid": grid} if grid else None
                        ),
                    )

                def objects(self, end):
                    k = _replace(self.key(end), worker_id=0)
                    return self.ctx.resolve_obj_keys(k, [0], self.hasher)[
                        0
                    ], self.ctx.resolve_unfull_chunk_obj_keys(k, [0], self.hasher)[0]

                def reserve(self, keys, temporary=False, offset=0):
                    reserved = self.sm.reserve_write(
                        keys, layout, is_temporary=temporary
                    )
                    for k, obj in reserved.items():
                        obj.tensor.fill_(values[offset + keys.index(k)])
                    return _msgpack_decode(
                        _msgpack_encode(l1_owners_of(reserved)),
                        type=dict[ObjectKey, int],
                    )

                def write(self, keys, temporary=False, offset=0):
                    owners = self.reserve(keys, temporary, offset)
                    if owners:
                        self.sm.finish_write(list(owners), owners)
                    return [k in owners for k in keys]

                def lookup(self, end, grid=0, start=0):
                    k = _replace(self.key(end, grid), start=start)
                    self.module.lookup(k, tp_size=1)
                    return k, self.module.wait_prefetch_status(
                        k.request_id, timeout=10
                    )

                def free(self, k, end, extra=()):
                    self.module.free_lookup_locks(
                        _replace(k, end=end), tp_size=1, extra_ranges=extra
                    )

                def data(self, k, keys):
                    _, objs = self.sm.unsafe_read(
                        keys, self.ctx.get_read_owners(k.request_id)
                    )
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
                with _closing(Server(config(n))) as s:
                    end = chunk + 5
                    full, tail = s.objects(end)
                    s.write(full)
                    # A pre-existing matching key must not be probed by a disabled server.
                    plain = _msgpack_decode(_msgpack_encode(tail), type=ObjectKey)
                    plain.extra_attributes.clear()
                    s.write([plain])
                    k, h = s.lookup(end, 4)
                    s.free(k, h)
                    return [s.ctx.stores_unfull_chunks, len(s.sm.l1_managers()), h]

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
                    "tags": [c.tag for c in _replace(cfg).l1_manager_configs],
                    "sizes": [
                        c.memory_config.size_in_bytes for c in cfg.l1_manager_configs
                    ],
                    "params": [
                        tail.memory_config.use_lazy,
                        tail.memory_config.align_bytes,
                        tail.read_ttl_seconds,
                        tail.write_ttl_seconds,
                    ],
                    "lazy": parse_args(
                        ["--l1-size-gb", "2", "--eviction-policy", "LRU", flag, "1"]
                    )
                    .l1_manager_configs[-1]
                    .memory_config.use_lazy,
                    "invalid": [
                        rejected(lambda s=s: parse_args(legacy + [flag + "=" + s]))
                        for s in ["-0.1", "nan", "inf"]
                    ]
                    + [
                        rejected(
                            lambda: _replace(
                                config(None), unfull_chunk_l1_size_in_bytes=-1
                            )
                        ),
                        rejected(
                            lambda: _replace(
                                config(None), unfull_chunk_l1_size_in_bytes=unit + 0.5
                            )
                        ),
                        rejected(lambda: parse_args(args + tagged(tag))),
                        rejected(lambda: parse_args(args[:2] + tagged(tag))),
                    ],
                }

            def admission():
                with _closing(Server(config(4))) as s:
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
                with _closing(Server(config(4))) as s:
                    sm = s.sm
                    full, tail = s.objects(9 * chunk + 3)
                    short = s.objects(chunk + 4)[1]
                    long = s.objects(2 * chunk + 8)[1]
                    keys = [full[0], short, full[1], long]
                    held = s.reserve([full[0], short])
                    partial = s.reserve(keys)
                    result = {
                        "grants": [
                            [k in owners for k in keys] for owners in (held, partial)
                        ],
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
                    result["tail_full"] = [
                        [k in one for k in pair],
                        sm.delete_l1_keys(keys),
                        sm.delete_l1_keys(pair),
                    ]
                    sm.abort_write(list(blocked), blocked)
                    main_grant = s.reserve(full[2:8])
                    two = s.reserve(pair)
                    sm.finish_write(list(two), two)
                    result["main_full"] = [[k in two for k in pair], sm.get_l1_usage()]
                    sm.abort_write(list(main_grant), main_grant)
                    result["still_live"] = [
                        eh,
                        s.data(early, [full[0], short]),
                        s.data(reader, full[:2] + [long]),
                    ]
                    s.free(reader, hit)
                    result["independent"] = sm.delete_l1_keys(keys)
                    s.free(early, eh)
                    result["drained"] = [
                        sm.delete_l1_keys(keys + pair),
                        sm.get_l1_usage(),
                    ]
                    # Reverse completion order: commit the first grant, abort the other.
                    first = s.reserve(keys[:2])
                    second = s.reserve(keys)
                    sm.finish_write(list(first), first)
                    sm.abort_write(list(second), second)
                    result["reverse"] = [
                        s.placement(keys),
                        sm.delete_l1_keys(keys),
                        sm.get_l1_usage(),
                    ]
                    return result

            def prefix():
                with _closing(Server(config())) as s:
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
                with _closing(Server(config())) as s:
                    end = 2 * chunk + 11
                    full, long = s.objects(2 * chunk + 8)
                    _, short = s.objects(4)
                    suffix = [full[1], long]
                    s.write(suffix + [short])

                    def hit(key):
                        s.module.lookup(key, tp_size=1)
                        return s.module.wait_prefetch_status(
                            key.request_id, timeout=10
                        )

                    first = _replace(s.key(end, 4), start=chunk)
                    peer = _replace(s.key(end, 4), start=chunk)
                    current = _replace(first, start=0)
                    old, shared, new = hit(first), hit(peer), hit(current)
                    s.free(current, 0, ((chunk, old),))
                    result = {
                        "hits": [old, shared, new],
                        "peer": s.data(peer, suffix),
                    }
                    result["held"] = s.sm.delete_l1_keys(suffix + [short])
                    s.free(peer, shared)
                    result["released"] = s.sm.delete_l1_keys(suffix)
                    result["current"] = s.data(current, [short])
                    s.free(current, new)
                    result["last"] = s.sm.delete_l1_keys([short])
                    result["usage"] = s.sm.get_l1_usage()
                    return result

            def cross_pool_pressure():
                cfg = _replace(
                    config(8),
                    store_policy="skip_l1",
                    prefetch_policy="skip_l1",
                    l2_adapter_config=L2AdaptersConfig(
                        adapters=[
                            MockL2AdapterConfig(max_size_gb=1, mock_bandwidth_gb=10)
                        ]
                    ),
                )
                with _closing(Server(cfg)) as s:
                    sm = s.sm
                    adapter = sm.l2_adapters()[0][1]
                    base = 2 * chunk
                    end = base + 8
                    full, tail = s.objects(end)
                    keys = full + [tail]
                    s.write(keys)
                    until(lambda: all(adapter.debug_has_key(k) for k in full))
                    until(lambda: sm.get_l1_usage()[0] == unit)
                    result = {"cold": s.placement(keys)}

                    peer, p = s.lookup(end, start=base)
                    first, h = s.lookup(base + chunk + 3, 8)
                    result["hits"] = [p, h]
                    result["first"] = s.data(first, keys)
                    s.free(first, h)
                    result["peer_only"] = [sm.get_l1_usage(), s.data(peer, [tail])]

                    again, a = s.lookup(end)
                    warm, w = s.lookup(end + 3, 8)
                    s.free(again, a)
                    s.free(peer, p)
                    result["shared"] = [a, w, sm.delete_l1_keys(keys)]
                    fillers = [s.objects(i)[1] for i in range(1, 8)]
                    for k in fillers:
                        s.write([k])
                    tail_pool = sm.l1_managers()[-1]
                    until(lambda: tail_pool.get_memory_usage()[0] < 8 * unit)
                    result["pressure"] = [
                        s.data(warm, keys),
                        s.placement(fillers[:2]),
                    ]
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
                    result["final"] = [
                        sm.delete_l1_keys(keys),
                        sm.get_l1_usage(),
                        adapter.debug_get_stored_object_count(),
                    ]
                    return result

            def eviction():
                with _closing(Server(config(20))) as s:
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

            def offload(policy: str):
                cfg = _replace(
                    config(),
                    store_policy=policy,
                    l2_adapter_config=L2AdaptersConfig(
                        adapters=[
                            MockL2AdapterConfig(max_size_gb=1, mock_bandwidth_gb=10)
                        ]
                    ),
                )
                with _closing(Server(cfg)) as s:
                    sm = s.sm
                    adapter = sm.l2_adapters()[0][1]
                    end = chunk + 7
                    full, t = s.objects(end)
                    keys = full + [t]
                    wire = _msgpack_decode(
                        _msgpack_encode(keys), type=list[ObjectKey]
                    )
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

            probes = {
                "default": lambda: disabled(None),
                "zero": lambda: disabled(0),
                "configuration": configuration,
                "admission": admission,
                "transactions": transactions,
                "prefix": prefix,
                "retry": retry,
                "cross_pool_pressure": cross_pool_pressure,
                "eviction": eviction,
                "offload": lambda: offload("default"),
                "skip": lambda: offload("skip_l1"),
            }
            if probe_name not in probes:
                raise ValueError(f"unknown probe: {probe_name!r}")
            return probes[probe_name]()

        # 5. Announce readiness only after candidate imports succeed.
        _send_msg({"event": "ready"})

        # 6. Execute one probe per step as instructed by the trusted root parent.
        while True:
            msg = _recv_msg()
            if msg is None:
                break
            op = msg.get("op")
            step_nonce = msg.get("step_nonce")
            if op == "shutdown":
                _send_msg({"event": "bye", "step_nonce": step_nonce})
                break
            if op != "run_probe":
                _send_msg(
                    {
                        "event": "protocol_error",
                        "step_nonce": step_nonce,
                        "error": f"unknown op: {op!r}",
                    }
                )
                return 1

            probe_name = str(msg["probe"])
            try:
                obs = run_probe(
                    probe_name,
                    int(msg["seed"]),
                    int(msg["chunk"]),
                    [int(v) for v in msg["values"]],
                )
            except (Exception, SystemExit):
                obs = {"error": _format_exc()[-1400:]}
            _send_msg(
                {
                    "event": "probe_result",
                    "probe": probe_name,
                    "step_nonce": step_nonce,
                    "result": obs,
                }
            )
        return 0
    finally:
        for fd in (in_fd, out_fd):
            try:
                _os_close(fd)
            except OSError:
                pass


if __name__ == "__main__":
    raise SystemExit(main())
