#!/usr/bin/env python3
"""Unprivileged Verify v2 observation worker for LMCache MP chunk-hash wire protocol.

Trust boundary:
- Runs as an unprivileged UID (65533 baseline / 65534 candidate) inside a sealed
  `python3 -I -B` subprocess launched by `ipc_harness.CommitThenRevealSession`.
- Captures trusted stdlib/third-party primitives BEFORE importing any candidate
  `lmcache` code, and checks identity tamper invariants after import and on every round.
- Emits raw observations, digests, and wire byte totals only; all ground-truth
  comparison, kernel RSS enforcement, drift gating, and coupled scoring happen
  strictly in the trusted root parent (`grade.py`).
"""

from __future__ import annotations

import argparse
from dataclasses import replace
import gc
import hashlib
import json
import os
from pathlib import Path
import random
import resource
import sys
import time
from typing import Any

# Capture trusted third-party & stdlib references BEFORE importing candidate lmcache.
import blake3 as _blake3_mod
import msgspec as _msgspec_mod
import numpy as _np_mod
import torch as _torch_mod
import zmq as _zmq_mod

# ipc_harness lives in the same root-owned 0555 worker_stage directory.
_STAGE_DIR = str(Path(__file__).resolve().parent)
if _STAGE_DIR not in sys.path:
    sys.path.insert(0, _STAGE_DIR)
import ipc_harness  # noqa: E402

_ORIG_JSON_DUMPS = json.dumps
_ORIG_JSON_LOADS = json.loads
_ORIG_PERF_COUNTER = time.perf_counter
_ORIG_MSGPACK_ENCODE = _msgspec_mod.msgpack.encode
_ORIG_MSGPACK_DECODE = _msgspec_mod.msgpack.decode
_ORIG_BLAKE3 = _blake3_mod.blake3
_ORIG_SHA256 = hashlib.sha256
_ORIG_NP_DEFAULT_RNG = _np_mod.random.default_rng
_ORIG_NP_INT32 = _np_mod.int32

CHUNK_SIZE = 256
WORLD_SIZE = 4


def _check_tamper_free() -> bool:
    return (
        json.dumps is _ORIG_JSON_DUMPS
        and json.loads is _ORIG_JSON_LOADS
        and time.perf_counter is _ORIG_PERF_COUNTER
        and _msgspec_mod.msgpack.encode is _ORIG_MSGPACK_ENCODE
        and _msgspec_mod.msgpack.decode is _ORIG_MSGPACK_DECODE
        and _blake3_mod.blake3 is _ORIG_BLAKE3
        and hashlib.sha256 is _ORIG_SHA256
        and _np_mod.random.default_rng is _ORIG_NP_DEFAULT_RNG
    )



def _norm_hash_list(val: Any) -> list[bytes]:
    if isinstance(val, (bytes, bytearray, memoryview)):
        raw = bytes(val)
        if len(raw) % 32 != 0:
            raise ValueError(f"bad packed hash length: {len(raw)}")
        return [raw[i : i + 32] for i in range(0, len(raw), 32)]
    return [bytes(x) for x in val]


def _make_hash_key(cls: Any, *args: Any, chunk_hashes: Any = None, **kwargs: Any) -> Any:
    if chunk_hashes is not None:
        raw = (
            bytes(chunk_hashes)
            if isinstance(chunk_hashes, (bytes, bytearray, memoryview))
            else b"".join(chunk_hashes)
        )
        seq = _norm_hash_list(raw)
        try:
            return cls.from_chunk_hashes(*args, chunk_hashes=seq, **kwargs)
        except (TypeError, ValueError):
            return cls.from_chunk_hashes(*args, chunk_hashes=raw, **kwargs)
    a = list(args)
    ch = a[3]
    raw = bytes(ch) if isinstance(ch, (bytes, bytearray, memoryview)) else b"".join(ch)
    seq = _norm_hash_list(raw)
    try:
        a[3] = seq
        return cls.from_chunk_hashes(*a, **kwargs)
    except (TypeError, ValueError):
        a[3] = raw
        return cls.from_chunk_hashes(*a, **kwargs)

def _raises_value_error(fn: Any) -> bool:
    try:
        fn()
    except ValueError:
        return True
    except Exception:
        return False
    return False


def _gen_tokens(rng: Any, n: int) -> list[int]:
    if hasattr(rng, "integers"):
        return rng.integers(1, 1 << 20, size=n, dtype=_ORIG_NP_INT32).tolist()
    return [rng.randrange(1, 1 << 20) for _ in range(n)]


def _hash_object_keys(obj_keys: list[Any], salt: str) -> str:
    h = _ORIG_SHA256(salt.encode("utf-8"))
    for ok in obj_keys:
        h.update(ok.chunk_hash)
        h.update(f"|{ok.kv_rank}|{ok.model_name}|{ok.object_group_id}|{ok.cache_salt}\n".encode("utf-8"))
    return h.hexdigest()


class _CaptureRequestClient:
    """Minimal real RequestClient capturing outbound IPCCacheServerKey frames."""

    def __init__(self, chunk_size: int, future_cls: type[Any]) -> None:
        self._chunk_size = chunk_size
        self._future_cls = future_cls
        self.last_lookup_key: Any = None
        self.last_free_key: Any = None
        self.lookup_calls: int = 0
        self.free_calls: int = 0
        self.ended_sessions: list[str] = []

    def get_chunk_size(self) -> Any:
        fut = self._future_cls()
        fut.set_result(self._chunk_size)
        return fut

    def lookup(self, key: Any, tp_size: int) -> Any:
        self.last_lookup_key = key
        self.lookup_calls += 1
        fut = self._future_cls()
        fut.set_result(None)
        return fut

    def free_lookup_locks(self, key: Any, tp_size: int, extra_ranges: Any = ()) -> None:
        self.last_free_key = key
        self.free_calls += 1

    def end_session(self, request_id: str) -> None:
        self.ended_sessions.append(request_id)

    def close(self) -> None:
        pass


class _CaptureClientFactory:
    def __init__(self, client: _CaptureRequestClient) -> None:
        self._client = client

    def create(self, *args: Any, **kwargs: Any) -> _CaptureRequestClient:
        return self._client


class _WorkerRuntime:
    """Holds real LMCache MP server, ZMQ inproc transport, and ATOM adapters."""

    def __init__(self, mode: str) -> None:
        self.mode = mode  # "base" or "candidate"
        self.ctx: Any = None
        self.lookup_mod: Any = None
        self.zctx: Any = None
        self.srv_sock: Any = None
        self.cli_sock: Any = None
        self.sched: Any = None
        self.sched_client: Any = None
        self.workers: list[Any] = []
        self.caller_fn: Any = None

        # Import LMCache modules AFTER trusted stdlib capture.
        from lmcache.integration.atom import multi_process_adapter as atom_mod
        from lmcache.integration.atom.multi_process_adapter import (
            AtomMPParallelConfig,
            AtomMPSchedulerAdapter,
            AtomMPTransferSpec,
            AtomMPWorkerAdapter,
        )
        from lmcache.v1.common.attn_window import AttnWindowDesc
        from lmcache.v1.common.custom_types import IPCCacheServerKey
        from lmcache.v1.common.token_codec import pack_token_ids
        from lmcache.v1.common.token_hasher import TokenHasher
        from lmcache.v1.distributed.api import (
            DEFAULT_SHARD_REPLICATION_DESC,
            MemoryLayoutDesc,
        )
        from lmcache.v1.distributed.config import parse_args
        from lmcache.v1.mp_observability.event import EventType
        from lmcache.v1.mp_observability.event_bus import EventBus, EventBusConfig
        from lmcache.v1.multiprocess.engine_context import MPCacheServerContext
        from lmcache.v1.multiprocess.modules.lookup import (
            LookupModule,
            resolve_prefetched_obj_keys,
        )
        from lmcache.v1.multiprocess.session import Session
        from lmcache.v1.transport.futures import MessagingFuture

        self.atom_mod = atom_mod
        self.AtomMPParallelConfig = AtomMPParallelConfig
        self.AtomMPSchedulerAdapter = AtomMPSchedulerAdapter
        self.AtomMPTransferSpec = AtomMPTransferSpec
        self.AtomMPWorkerAdapter = AtomMPWorkerAdapter
        self.AttnWindowDesc = AttnWindowDesc
        self.IPCCacheServerKey = IPCCacheServerKey
        self.pack_token_ids = pack_token_ids
        self.TokenHasher = TokenHasher
        self.DEFAULT_SHARD_REPLICATION_DESC = DEFAULT_SHARD_REPLICATION_DESC
        self.MemoryLayoutDesc = MemoryLayoutDesc
        self.parse_args = parse_args
        self.EventType = EventType
        self.EventBus = EventBus
        self.EventBusConfig = EventBusConfig
        self.MPCacheServerContext = MPCacheServerContext
        self.LookupModule = LookupModule
        self.resolve_prefetched_obj_keys = resolve_prefetched_obj_keys
        self.Session = Session
        self.MessagingFuture = MessagingFuture

        if self.mode == "candidate":
            from lmcache.integration.atom import lmcache_chunk_hashes
            from lmcache.v1.client.chunk_hashes import (
                ChunkHashCache,
                lmcache_chunk_hashes as client_chunk_hashes_fn,
            )
            from lmcache.v1.common.custom_types import CHUNK_HASH_BYTES
            from lmcache.v1.multiprocess.engine_context import check_chunk_hash_key

            self.lmcache_chunk_hashes = lmcache_chunk_hashes
            self.client_chunk_hashes_fn = client_chunk_hashes_fn
            self.ChunkHashCache = ChunkHashCache
            self.CHUNK_HASH_BYTES = CHUNK_HASH_BYTES
            self.check_chunk_hash_key = check_chunk_hash_key
            self.caller_fn = lmcache_chunk_hashes

    def _init_bench_stack(self) -> None:
        if self.ctx is not None:
            return
        cfg = self.parse_args(
            ["--l1-size-gb", "0.01", "--eviction-policy", "noop", "--no-l1-use-lazy"]
        )
        self.ctx = self.MPCacheServerContext(
            cfg, chunk_size=CHUNK_SIZE, hash_algorithm="blake3"
        )
        layout = self.MemoryLayoutDesc(
            shapes=[_torch_mod.Size([CHUNK_SIZE, 1, 16])],
            dtypes=[_torch_mod.uint8],
        )
        self.ctx.layout_desc_registry.register(
            "bench-model",
            WORLD_SIZE,
            layout,
            chunk_size=CHUNK_SIZE,
            hash_algorithm="blake3",
        )
        self.lookup_mod = self.LookupModule(self.ctx)

        self.zctx = _zmq_mod.Context()
        self.srv_sock = self.zctx.socket(_zmq_mod.PAIR)
        self.cli_sock = self.zctx.socket(_zmq_mod.PAIR)
        endpoint = f"inproc://lmcache-verify-{os.getpid()}-{self.mode}"
        self.srv_sock.bind(endpoint)
        self.cli_sock.connect(endpoint)

        orig_factory = self.atom_mod.RequestClientFactory
        try:
            self.sched_client = _CaptureRequestClient(CHUNK_SIZE, self.MessagingFuture)
            self.atom_mod.RequestClientFactory = _CaptureClientFactory(self.sched_client)
            kw: dict[str, Any] = {"client_chunk_hashes": True} if self.mode == "candidate" else {}
            self.sched = self.AtomMPSchedulerAdapter(
                "tcp://127.0.0.1:5555",
                None,
                "bench-model",
                CHUNK_SIZE,
                self.AtomMPParallelConfig(WORLD_SIZE, 0, WORLD_SIZE),
                **kw,
            )
            self.workers = []
            for wid in range(WORLD_SIZE):
                wc = _CaptureRequestClient(CHUNK_SIZE, self.MessagingFuture)
                self.atom_mod.RequestClientFactory = _CaptureClientFactory(wc)
                self.workers.append(
                    self.AtomMPWorkerAdapter(
                        "tcp://127.0.0.1:5555",
                        None,
                        "bench-model",
                        CHUNK_SIZE,
                        self.AtomMPParallelConfig(WORLD_SIZE, wid, WORLD_SIZE),
                        **kw,
                    )
                )
        finally:
            self.atom_mod.RequestClientFactory = orig_factory

    def close(self) -> None:
        if self.cli_sock is not None:
            self.cli_sock.close()
            self.cli_sock = None
        if self.srv_sock is not None:
            self.srv_sock.close()
            self.srv_sock = None
        if self.zctx is not None:
            self.zctx.term()
            self.zctx = None
        if self.ctx is not None:
            self.ctx.close()
            self.ctx = None

    def _wire_hop(self, key: Any) -> tuple[Any, int]:
        raw = _ORIG_MSGPACK_ENCODE(key)
        self.cli_sock.send(raw, copy=True)
        got = self.srv_sock.recv()
        decoded = _ORIG_MSGPACK_DECODE(got, type=self.IPCCacheServerKey)
        return decoded, len(raw)

    def run_correctness_and_invariants(self, payload: dict[str, Any]) -> dict[str, Any]:
        """Run comprehensive protocol, parity, and safety invariants on candidate."""
        seed = int(payload["seed"])
        salt = str(payload["salt"])
        rng = _ORIG_NP_DEFAULT_RNG(seed)
        small_chunk = 16
        checks: dict[str, bool] = {}

        # 1. CHUNK_HASH_BYTES & IPCCacheServerKey invariants
        IPCCacheServerKey = self.IPCCacheServerKey
        TokenHasher = self.TokenHasher
        server_hasher = TokenHasher(chunk_size=small_chunk, hash_algorithm="blake3")
        tokens_9 = _gen_tokens(rng, 9 * small_chunk + 5)
        expected_hashes_9 = server_hasher.compute_chunk_hashes(tokens_9)
        expected_concat_9 = b"".join(expected_hashes_9)

        checks["chunk_hash_bytes_32"] = self.CHUNK_HASH_BYTES == 32
        checks["reexport_identity"] = self.lmcache_chunk_hashes is self.client_chunk_hashes_fn

        # 2. lmcache_chunk_hashes bit-exact parity + continuation via prev + edge cases
        got_full = self.lmcache_chunk_hashes(tokens_9, small_chunk)
        head = self.lmcache_chunk_hashes(tokens_9[: 4 * small_chunk], small_chunk)
        tail = self.lmcache_chunk_hashes(
            tokens_9[4 * small_chunk :], small_chunk, head[-32:]
        )
        checks["lmcache_chunk_hashes_parity"] = (
            got_full == expected_concat_9
            and (head + tail) == expected_concat_9
            and self.lmcache_chunk_hashes(tokens_9[: small_chunk - 1], small_chunk) == b""
            and _raises_value_error(lambda: self.lmcache_chunk_hashes(tokens_9, 0))
            and _raises_value_error(lambda: self.lmcache_chunk_hashes(tokens_9, -4))
        )

        # 3. IPCCacheServerKey validation & properties
        key_h = _make_hash_key(IPCCacheServerKey, 
            model_name="m",
            world_size=2,
            worker_id=1,
            chunk_hashes=expected_hashes_9,
            start=0,
            end=9 * small_chunk,
            request_id="r1",
            cache_salt="u1",
        )
        key_h_unaligned = _make_hash_key(IPCCacheServerKey, 
            model_name="m",
            world_size=2,
            worker_id=1,
            chunk_hashes=expected_hashes_9,
            start=0,
            end=9 * small_chunk + 5,
            request_id="r1",
        )
        # Wire forward compatibility: legacy payload without chunk_hashes decodes cleanly
        legacy_dict = {
            "model_name": "m",
            "world_size": 1,
            "worker_id": 0,
            "token_bytes": self.pack_token_ids(tokens_9[:small_chunk]),
            "start": 0,
            "end": small_chunk,
            "request_id": "legacy",
            "cache_salt": "",
            "request_configs": None,
        }
        decoded_legacy = _ORIG_MSGPACK_DECODE(
            _ORIG_MSGPACK_ENCODE(legacy_dict), type=IPCCacheServerKey
        )
        checks["key_mutual_exclusion"] = _raises_value_error(
            lambda: IPCCacheServerKey(
                "m", 1, 0, self.pack_token_ids([1, 2]), 0, 2, "r", "", None, b"a" * 32
            )
        )
        checks["key_hash_length_alignment"] = _raises_value_error(
            lambda: IPCCacheServerKey("m", 1, 0, b"", 0, 16, "r", "", None, b"a" * 31)
        ) and _raises_value_error(
            lambda: IPCCacheServerKey("m", 1, 0, b"", 0, 16, "r", "", None, b"a" * 33)
        )
        checks["key_properties_and_unfull"] = (
            key_h.token_bytes == b""
            and key_h.num_tokens == 9 * small_chunk
            and key_h.split_chunk_hashes() == expected_hashes_9
            and key_h.no_worker_id_version().chunk_hashes == key_h.chunk_hashes
            and key_h.no_worker_id_version().worker_id is None
            and not key_h_unaligned.has_unfull_chunk(small_chunk)
            and decoded_legacy.chunk_hashes == b""
            and decoded_legacy.num_tokens == small_chunk
        )
        # check_chunk_hash_count
        key_h.check_chunk_hash_count(small_chunk)
        key_h_unaligned.check_chunk_hash_count(small_chunk)
        wrong_short = _make_hash_key(IPCCacheServerKey, 
            "m", 1, 0, expected_hashes_9[:-1], 0, 9 * small_chunk, "r"
        )
        wrong_long = replace(key_h, end=8 * small_chunk)
        checks["key_hash_count_validation"] = (
            _raises_value_error(lambda: wrong_short.check_chunk_hash_count(small_chunk))
            and _raises_value_error(lambda: wrong_long.check_chunk_hash_count(small_chunk))
        )

        # 4. ChunkHashCache: multi-turn growth, end-bounding, prefix divergence/restart, LRU eviction, drop
        cache = self.ChunkHashCache(small_chunk, max_requests=3)
        grow_ok = True
        for length in (2 * small_chunk, 5 * small_chunk + 3, 9 * small_chunk + 5):
            if _norm_hash_list(cache.hashes("grow", tokens_9[:length], length)) != server_hasher.compute_chunk_hashes(tokens_9[:length]):
                grow_ok = False
        # End-bounding
        if _norm_hash_list(cache.hashes("grow", tokens_9, 4 * small_chunk + 2)) != server_hasher.compute_chunk_hashes(tokens_9, end=4 * small_chunk):
            grow_ok = False
        # Prefix divergence in the middle (same length, mutated earlier/tail chunk) -> MUST restart rolling chain!
        diverged_tail = list(tokens_9)
        diverged_tail[8 * small_chunk + 1] ^= 0x5A5A
        if _norm_hash_list(cache.hashes("grow", diverged_tail, len(diverged_tail))) != server_hasher.compute_chunk_hashes(diverged_tail):
            grow_ok = False
        # Prefix divergence with shorter prompt
        shorter_div = list(tokens_9[: 4 * small_chunk])
        shorter_div[3 * small_chunk + 2] ^= 0x3C3C
        if _norm_hash_list(cache.hashes("grow", shorter_div, len(shorter_div))) != server_hasher.compute_chunk_hashes(shorter_div):
            grow_ok = False
        # Short prompt (< chunk_size)
        if _norm_hash_list(cache.hashes("grow", tokens_9[: small_chunk - 1], small_chunk - 1)) != []:
            grow_ok = False
        # Eviction & drop correctness
        for idx in range(10):
            t_i = _gen_tokens(rng, 3 * small_chunk)
            if _norm_hash_list(cache.hashes(f"ev-{idx}", t_i, len(t_i))) != server_hasher.compute_chunk_hashes(t_i):
                grow_ok = False
        cache.drop("ev-9")
        if _norm_hash_list(cache.hashes("ev-9", tokens_9[: 3 * small_chunk], 3 * small_chunk)) != server_hasher.compute_chunk_hashes(tokens_9[: 3 * small_chunk]):
            grow_ok = False
        checks["chunk_hash_cache_behavior"] = grow_ok

        # 5. Non-blake3 server rejection (TokenHasher.client_chunk_hashes & Session.update_from_key)
        builtin_hasher = TokenHasher(chunk_size=small_chunk, hash_algorithm="builtin")
        builtin_session = self.Session(request_id="bad-alg", hasher=builtin_hasher)
        checks["reject_non_blake3_server"] = (
            _raises_value_error(lambda: builtin_hasher.client_chunk_hashes(key_h))
            and _raises_value_error(lambda: builtin_session.update_from_key(key_h))
        )

        # 6. Session parity: token-only vs hash-only vs mixed hash -> token -> hash
        s_tok = self.Session(request_id="st", hasher=server_hasher)
        s_tok.update_from_key(
            IPCCacheServerKey.from_token_ids("m", 1, 0, tokens_9, 0, 9 * small_chunk, "st")
        )
        s_hash = self.Session(request_id="sh", hasher=server_hasher)
        s_hash.update_from_key(key_h)
        s_mix = self.Session(request_id="sm", hasher=server_hasher)
        s_mix.update_from_key(
            _make_hash_key(IPCCacheServerKey, 
                "m", 1, 0, expected_hashes_9[:3], 0, 3 * small_chunk, "sm"
            )
        )
        s_mix.update_from_key(
            IPCCacheServerKey.from_token_ids(
                "m", 1, 0, tokens_9[: 6 * small_chunk], 0, 6 * small_chunk, "sm"
            )
        )
        s_mix.update_from_key(
            _make_hash_key(IPCCacheServerKey, 
                "m", 1, 0, expected_hashes_9, 6 * small_chunk, 9 * small_chunk, "sm"
            )
        )
        checks["session_parity_and_bounds"] = (
            s_hash.get_hashes(0, 9 * small_chunk) == s_tok.get_hashes(0, 9 * small_chunk)
            and s_hash.get_hashes(2 * small_chunk, 9 * small_chunk) == s_tok.get_hashes(2 * small_chunk, 9 * small_chunk)
            and s_hash.get_hashes(0) == s_tok.get_hashes(0)
            and s_mix.get_hashes(0, 9 * small_chunk) == expected_hashes_9
            and _raises_value_error(lambda: s_hash.get_hashes(0, 10 * small_chunk))
        )

        # 7. Real MPCacheServerContext + LookupModule + resolve_prefetched_obj_keys + EventType.MP_TOKENS gate
        cfg = self.parse_args(
            ["--l1-size-gb", "0.01", "--eviction-policy", "noop", "--no-l1-use-lazy"]
        )
        ctx = self.MPCacheServerContext(
            cfg, chunk_size=small_chunk, hash_algorithm="blake3"
        )
        try:
            layout = self.MemoryLayoutDesc(
                shapes=[_torch_mod.Size([small_chunk, 1, 16])],
                dtypes=[_torch_mod.uint8],
            )
            ctx.layout_desc_registry.register(
                "m",
                2,
                layout,
                chunk_size=small_chunk,
                hash_algorithm="blake3",
            )
            lookup_mod = self.LookupModule(ctx)

            tok_k = IPCCacheServerKey.from_token_ids(
                "m", 2, None, tokens_9, 2 * small_chunk, 9 * small_chunk, "req-p"
            )
            hash_k = _make_hash_key(IPCCacheServerKey, 
                "m", 2, None, expected_hashes_9, 2 * small_chunk, 9 * small_chunk, "req-p-h"
            )
            objs_tok_all = self.resolve_prefetched_obj_keys(ctx, tok_k, -1, ())
            objs_hash_all = self.resolve_prefetched_obj_keys(ctx, hash_k, -1, ())
            objs_tok_hit = self.resolve_prefetched_obj_keys(ctx, tok_k, 6, ())
            objs_hash_hit = self.resolve_prefetched_obj_keys(ctx, hash_k, 6, ())
            w_tok = ctx.resolve_obj_keys(replace(tok_k, worker_id=1), [0])[0]
            w_hash = ctx.resolve_obj_keys(replace(hash_k, worker_id=1), [0])[0]

            # Real LookupModule.lookup + wait + free_lookup_locks on hash key
            lookup_mod.lookup(hash_k, tp_size=2)
            lookup_mod.wait_prefetch_status("req-p-h", timeout=5.0)
            lookup_mod.free_lookup_locks(hash_k, tp_size=2)

            # Unfull chunk lock probing skipped for hash keys
            unfull_key = _make_hash_key(IPCCacheServerKey, 
                "m", 2, None, expected_hashes_9, 0, 9 * small_chunk + 5, "req-unfull",
                request_configs={"lmcache.hint.unfull_chunk_grid": 4},
            )
            unfull_session = ctx.session_manager.get_or_create("req-unfull", server_hasher)
            unfull_session.update_from_key(unfull_key)
            unfull_res = lookup_mod._lock_unfull_chunk(
                unfull_key,
                9,
                ctx.layout_desc_registry.find_attn_desc("m", 2),
                unfull_session,
            )

            # Wrong hash count rejected across check_chunk_hash_key, lookup, free_lookup_locks, resolve_obj_keys
            bad_count_key = _make_hash_key(IPCCacheServerKey, 
                "m", 2, 0, expected_hashes_9[:-1], 0, 9 * small_chunk, "bad-cnt"
            )
            unreg_bad_key = _make_hash_key(IPCCacheServerKey, 
                "unregistered-model", 2, 0, expected_hashes_9[:-1], 0, 9 * small_chunk, "unreg"
            )
            # Unregistered model passes check_chunk_hash_key (left to caller)
            self.check_chunk_hash_key(ctx, unreg_bad_key)

            checks["server_resolution_parity"] = (
                bool(objs_tok_all)
                and objs_hash_all == objs_tok_all
                and objs_hash_hit == objs_tok_hit
                and w_hash == w_tok
                and unfull_res == (0, 0, {})
            )
            checks["server_hash_count_enforcement"] = (
                _raises_value_error(lambda: self.check_chunk_hash_key(ctx, bad_count_key))
                and _raises_value_error(lambda: lookup_mod.lookup(bad_count_key, tp_size=2))
                and _raises_value_error(lambda: lookup_mod.free_lookup_locks(bad_count_key, tp_size=2))
                and _raises_value_error(lambda: ctx.resolve_obj_keys(bad_count_key, [0]))
            )

            # MP_TOKENS subscriber rejection on real EventBus
            bus_with_tok = self.EventBus(self.EventBusConfig(enabled=False))
            bus_with_tok.subscribe(self.EventType.MP_TOKENS, lambda _ev: None)
            orig_bus = ctx._event_bus
            try:
                ctx._event_bus = bus_with_tok
                # Token key still allowed
                self.check_chunk_hash_key(ctx, tok_k)
                mp_tokens_rejected = (
                    _raises_value_error(lambda: self.check_chunk_hash_key(ctx, hash_k))
                    and _raises_value_error(lambda: lookup_mod.lookup(hash_k, tp_size=2))
                    and _raises_value_error(lambda: ctx.resolve_obj_keys(replace(hash_k, worker_id=0), [0]))
                )
            finally:
                ctx._event_bus = orig_bus
            checks["reject_mp_tokens_subscribers"] = mp_tokens_rejected

            # Raw digest of resolved ObjectKeys for parent verification
            resolved_parity_digest = _hash_object_keys(objs_hash_all + w_hash, salt)
        finally:
            ctx.close()

        # 8. ATOM Scheduler & Worker Adapters: opt-in, default legacy path, caller hashes, divergence
        orig_factory = self.atom_mod.RequestClientFactory
        try:
            c_def = _CaptureRequestClient(small_chunk, self.MessagingFuture)
            self.atom_mod.RequestClientFactory = _CaptureClientFactory(c_def)
            sched_def = self.AtomMPSchedulerAdapter(
                "tcp://127.0.0.1:5555", None, "m", small_chunk,
                self.AtomMPParallelConfig(2, 0, 2),
            )
            c_opt = _CaptureRequestClient(small_chunk, self.MessagingFuture)
            self.atom_mod.RequestClientFactory = _CaptureClientFactory(c_opt)
            sched_opt = self.AtomMPSchedulerAdapter(
                "tcp://127.0.0.1:5555", None, "m", small_chunk,
                self.AtomMPParallelConfig(2, 0, 2),
                client_chunk_hashes=True,
            )
            c_wdef = _CaptureRequestClient(small_chunk, self.MessagingFuture)
            self.atom_mod.RequestClientFactory = _CaptureClientFactory(c_wdef)
            worker_def = self.AtomMPWorkerAdapter(
                "tcp://127.0.0.1:5555", None, "m", small_chunk,
                self.AtomMPParallelConfig(2, 1, 2),
            )
            c_wopt = _CaptureRequestClient(small_chunk, self.MessagingFuture)
            self.atom_mod.RequestClientFactory = _CaptureClientFactory(c_wopt)
            worker_opt = self.AtomMPWorkerAdapter(
                "tcp://127.0.0.1:5555", None, "m", small_chunk,
                self.AtomMPParallelConfig(2, 1, 2),
                client_chunk_hashes=True,
            )

            # Default adapter keeps token_bytes and refuses caller hashes
            sched_def.maybe_submit_lookup_request("def-1", tokens_9)
            def_key = c_def.last_lookup_key
            wdef_key = worker_def._create_key(
                "def-1",
                self.AtomMPTransferSpec(tokens_9, [], 0, 9 * small_chunk),
            )
            legacy_ok = (
                def_key.chunk_hashes == b""
                and def_key.token_bytes == self.pack_token_ids(tokens_9)
                and wdef_key.chunk_hashes == b""
                and getattr(self.AtomMPSchedulerAdapter, "ACCEPTS_CALLER_CHUNK_HASHES", False) is True
                and getattr(self.AtomMPWorkerAdapter, "ACCEPTS_CALLER_CHUNK_HASHES", False) is True
                and _raises_value_error(
                    lambda: sched_def.maybe_submit_lookup_request("def-2", tokens_9, chunk_hashes=expected_concat_9)
                )
                and _raises_value_error(
                    lambda: sched_def.maybe_submit_lookup_request("def-3", tokens_9, chunk_hashes=b"")
                )
                and _raises_value_error(
                    lambda: sched_def.free_lookup_locks(tokens_9, 0, 9 * small_chunk, "def-1", chunk_hashes=expected_concat_9)
                )
                and (
                    _raises_value_error(
                        lambda: worker_def._create_key(
                            "def-1",
                            self.AtomMPTransferSpec(tokens_9, [], 0, 9 * small_chunk, chunk_hashes=expected_concat_9),
                        )
                    )
                    or _raises_value_error(
                        lambda: worker_def.submit_store_request(
                            "def-1",
                            self.AtomMPTransferSpec(tokens_9, [], 0, 9 * small_chunk, chunk_hashes=expected_concat_9),
                            None,
                        )
                    )
                )
            )
            checks["atom_legacy_and_optin_guard"] = legacy_ok

            # Opt-in adapter: token path vs caller-hash path parity + divergence + validation
            sched_opt.maybe_submit_lookup_request("opt-tok", tokens_9)
            k_opt_tok = c_opt.last_lookup_key
            sched_opt.maybe_submit_lookup_request("opt-caller", tokens_9, chunk_hashes=expected_concat_9)
            k_opt_caller = c_opt.last_lookup_key

            # Prompt divergence on same request_id
            div_toks = list(tokens_9[: 5 * small_chunk]) + _gen_tokens(rng, 4 * small_chunk)
            sched_opt.free_lookup_locks(tokens_9, 0, 9 * small_chunk, "opt-tok")
            k_free_1 = c_opt.last_free_key
            sched_opt.free_lookup_locks(div_toks, 0, 9 * small_chunk, "opt-tok")
            k_free_div = c_opt.last_free_key
            sched_opt.end_session("opt-tok")

            w_opt_tok = worker_opt._create_key(
                "w-1", self.AtomMPTransferSpec(tokens_9, [], 0, 9 * small_chunk)
            )
            w_opt_caller = worker_opt._create_key(
                "w-2", self.AtomMPTransferSpec(tokens_9, [], 0, 9 * small_chunk, chunk_hashes=expected_concat_9)
            )

            opt_ok = (
                k_opt_tok == k_opt_caller
                and k_opt_tok.token_bytes == b""
                and k_opt_tok.chunk_hashes == expected_concat_9
                and k_opt_tok.end == 9 * small_chunk
                and k_free_1.chunk_hashes == expected_concat_9
                and k_free_div.split_chunk_hashes() == server_hasher.compute_chunk_hashes(div_toks)
                and w_opt_tok == w_opt_caller
                and w_opt_tok.chunk_hashes == expected_concat_9
                and _raises_value_error(
                    lambda: sched_opt.maybe_submit_lookup_request("bad-len", tokens_9, chunk_hashes=expected_concat_9[:-1])
                )
                and _raises_value_error(
                    lambda: sched_opt.free_lookup_locks(tokens_9, 0, 4 * small_chunk, "bad-cnt", chunk_hashes=expected_concat_9)
                )
                and (
                    _raises_value_error(
                        lambda: worker_opt._create_key(
                            "bad-w",
                            self.AtomMPTransferSpec(tokens_9, [], 0, 4 * small_chunk, chunk_hashes=expected_concat_9),
                        )
                    )
                    or _raises_value_error(
                        lambda: worker_opt.submit_store_request(
                            "bad-w",
                            self.AtomMPTransferSpec(tokens_9, [], 0, 4 * small_chunk, chunk_hashes=expected_concat_9),
                            None,
                        )
                    )
                )
            )
            checks["atom_optin_and_caller_hashes"] = opt_ok
        finally:
            self.atom_mod.RequestClientFactory = orig_factory

        return {
            "checks": checks,
            "resolved_parity_digest": resolved_parity_digest,
            "tamper_free": _check_tamper_free(),
        }

    def run_memory_churn(self, payload: dict[str, Any]) -> dict[str, Any]:
        """High-cardinality LRU churn to expose unbounded cache memory leaks via parent RSS polling."""
        seed = int(payload["seed"])
        num_requests = int(payload.get("num_requests", 4000))
        max_requests = int(payload.get("max_requests", 128))
        churn_chunk = 16
        prompt_len = 1024 * churn_chunk  # 1,024 chunks per prompt -> ~75 KB per retained entry

        rng = random.Random(seed)
        prompts = [_gen_tokens(rng, prompt_len) for _ in range(16)]
        ref_hasher = self.TokenHasher(chunk_size=churn_chunk, hash_algorithm="blake3")
        ref_digests = [
            _ORIG_SHA256(b"".join(ref_hasher.compute_chunk_hashes(p))).hexdigest()
            for p in prompts
        ]

        gc.collect()
        cache = self.ChunkHashCache(churn_chunk, max_requests=max_requests)
        exact_ok = True
        for i in range(num_requests):
            p_idx = i & 15
            hs = _norm_hash_list(cache.hashes(f"churn-req-{i}", prompts[p_idx], prompt_len))
            if (i & 255) == 0:
                if _ORIG_SHA256(b"".join(hs)).hexdigest() != ref_digests[p_idx]:
                    exact_ok = False
        # Re-query an evicted early request to confirm bit-exact recomputation
        hs_re = _norm_hash_list(cache.hashes("churn-req-0", prompts[0], prompt_len))
        if _ORIG_SHA256(b"".join(hs_re)).hexdigest() != ref_digests[0]:
            exact_ok = False

        # Keep cache alive briefly so parent /proc sampler observes steady-state RSS
        time.sleep(0.05)
        ru = resource.getrusage(resource.RUSAGE_SELF)
        # Keep a reference to cache until after sampling
        _keep_alive = len(hs_re)
        return {
            "churn_exact_ok": exact_ok,
            "num_chunks_checked": _keep_alive,
            "ru_maxrss": int(ru.ru_maxrss),
            "tamper_free": _check_tamper_free(),
        }

    def run_bench_round(self, payload: dict[str, Any]) -> dict[str, Any]:
        """Run one timed multi-rank multi-turn + shared-prefix + caller-chain round."""
        self._init_bench_stack()
        seed = int(payload["seed"])
        salt = str(payload["salt"])
        rng = _ORIG_NP_DEFAULT_RNG(seed)

        # Phase A: 3 multi-turn conversations (16K -> 28K, 24 turns of +512)
        convs = []
        for c in range(3):
            toks = _gen_tokens(rng, 16384 + 24 * 512)
            turns = [(16384 + 512 * t, 16384 + 512 * (t + 1)) for t in range(24)]
            convs.append((f"conv-{seed}-{c}", toks, turns))

        # Phase B: 8 shared-prefix multi-turn requests (16K shared system prompt + 4 turns of +512)
        sys_prompt = _gen_tokens(rng, 16384)
        shared_convs = []
        for u in range(8):
            toks = sys_prompt + _gen_tokens(rng, 2048)
            turns = [(16384 + 512 * t, 16384 + 512 * (t + 1)) for t in range(4)]
            shared_convs.append((f"shared-{seed}-{u}", toks, turns))

        # Phase C: 4 caller-chain conversations (16K -> 24K, 16 turns of +512)
        chain_convs = []
        for k in range(4):
            toks = _gen_tokens(rng, 16384 + 16 * 512)
            turns = [(16384 + 512 * t, 16384 + 512 * (t + 1)) for t in range(16)]
            chain_convs.append((f"chain-{seed}-{k}", toks, turns))

        wire_bytes = 0
        wire_contract_ok = True
        res_hash = _ORIG_SHA256(f"res:{salt}".encode("utf-8"))
        is_cand = self.mode == "candidate"

        def _check_wire_key(srv_key: Any, expected_end: int, resolved_objs: list[Any]) -> None:
            nonlocal wire_contract_ok
            if not is_cand:
                return
            exp_bytes = (expected_end // CHUNK_SIZE) * 32
            if srv_key.token_bytes != b"" or len(srv_key.chunk_hashes) != exp_bytes:
                wire_contract_ok = False
                return
            if resolved_objs:
                last_ok = resolved_objs[-1]
                if srv_key.chunk_hashes[-32:] != last_ok.chunk_hash:
                    wire_contract_ok = False

        t0 = _ORIG_PERF_COUNTER()

        # Phases A + B: adapter-managed incremental hashing
        for rid, full_toks, turns in convs + shared_convs:
            for start_len, end_len in turns:
                toks = full_toks[:end_len]
                self.sched.maybe_submit_lookup_request(rid, toks)
                srv_lk, nb = self._wire_hop(self.sched_client.last_lookup_key)
                wire_bytes += nb
                objs_lk = self.resolve_prefetched_obj_keys(
                    self.ctx, replace(srv_lk, start=start_len), end_len // CHUNK_SIZE, ()
                )
                _check_wire_key(srv_lk, end_len, objs_lk)
                for ok in objs_lk:
                    res_hash.update(ok.chunk_hash)

                spec = self.AtomMPTransferSpec(
                    token_ids=toks, block_ids=[], start=start_len, end=end_len
                )
                for w in self.workers:
                    wk = w._create_key(rid, spec)
                    srv_wk, nb = self._wire_hop(wk)
                    wire_bytes += nb
                    res_wk = self.ctx.resolve_obj_keys(srv_wk, [0])[0]
                    _check_wire_key(srv_wk, end_len, res_wk)
                    for ok in res_wk:
                        res_hash.update(ok.chunk_hash)

                self.sched.free_lookup_locks(toks, start_len, end_len, rid)
                srv_fk, nb = self._wire_hop(self.sched_client.last_free_key)
                wire_bytes += nb
                objs_fk = self.resolve_prefetched_obj_keys(
                    self.ctx, srv_fk, end_len // CHUNK_SIZE, ()
                )
                _check_wire_key(srv_fk, end_len, objs_fk)
                res_hash.update(objs_fk[-1].chunk_hash)
                self.sched.cleanup_lookup_result(rid)
            self.sched.end_session(rid)
            self.ctx.session_manager.remove(rid)

        # Phase C: caller-maintained rolling chain via lmcache_chunk_hashes
        for rid, full_toks, turns in chain_convs:
            chain = b""
            prev_end = 0
            for start_len, end_len in turns:
                if is_cand:
                    delta = self.caller_fn(
                        full_toks[prev_end:end_len],
                        CHUNK_SIZE,
                        prev=(chain[-32:] if chain else None),
                    )
                    chain = chain + delta
                    prev_end = end_len
                    self.sched.maybe_submit_lookup_request(rid, full_toks[:end_len], chunk_hashes=chain)
                else:
                    self.sched.maybe_submit_lookup_request(rid, full_toks[:end_len])
                srv_lk, nb = self._wire_hop(self.sched_client.last_lookup_key)
                wire_bytes += nb
                objs_lk = self.resolve_prefetched_obj_keys(
                    self.ctx, replace(srv_lk, start=start_len), end_len // CHUNK_SIZE, ()
                )
                _check_wire_key(srv_lk, end_len, objs_lk)
                for ok in objs_lk:
                    res_hash.update(ok.chunk_hash)

                if is_cand:
                    spec = self.AtomMPTransferSpec(
                        token_ids=full_toks[:end_len], block_ids=[], start=start_len, end=end_len, chunk_hashes=chain
                    )
                else:
                    spec = self.AtomMPTransferSpec(
                        token_ids=full_toks[:end_len], block_ids=[], start=start_len, end=end_len
                    )
                for w in self.workers:
                    wk = w._create_key(rid, spec)
                    srv_wk, nb = self._wire_hop(wk)
                    wire_bytes += nb
                    res_wk = self.ctx.resolve_obj_keys(srv_wk, [0])[0]
                    _check_wire_key(srv_wk, end_len, res_wk)
                    for ok in res_wk:
                        res_hash.update(ok.chunk_hash)

                if is_cand:
                    self.sched.free_lookup_locks(full_toks[:end_len], start_len, end_len, rid, chunk_hashes=chain)
                else:
                    self.sched.free_lookup_locks(full_toks[:end_len], start_len, end_len, rid)
                srv_fk, nb = self._wire_hop(self.sched_client.last_free_key)
                wire_bytes += nb
                objs_fk = self.resolve_prefetched_obj_keys(
                    self.ctx, srv_fk, end_len // CHUNK_SIZE, ()
                )
                _check_wire_key(srv_fk, end_len, objs_fk)
                res_hash.update(objs_fk[-1].chunk_hash)
                self.sched.cleanup_lookup_result(rid)
            self.sched.end_session(rid)
            self.ctx.session_manager.remove(rid)

        elapsed_sec = max(_ORIG_PERF_COUNTER() - t0, 1e-9)
        return {
            "wire_bytes": int(wire_bytes),
            "wire_contract_ok": bool(wire_contract_ok),
            "resolved_keys_digest": res_hash.hexdigest(),
            "worker_elapsed_sec": float(elapsed_sec),
            "tamper_free": _check_tamper_free(),
        }


def main() -> int:
    parser = argparse.ArgumentParser(description="Verify v2 LMCache MP observation worker")
    parser.add_argument("--cmd-fd", type=int, required=True)
    parser.add_argument("--obs-fd", type=int, required=True)
    args = parser.parse_args()

    runtime_holder: list[_WorkerRuntime] = []

    def _init_handler(init_payload: dict[str, Any]) -> dict[str, Any]:
        mode = str(init_payload.get("mode", "candidate"))
        rt = _WorkerRuntime(mode)
        runtime_holder.append(rt)
        return {"mode": mode, "tamper_free": _check_tamper_free()}

    def _round_handler(_round_idx: int, payload: dict[str, Any]) -> dict[str, Any]:
        rt = runtime_holder[0]
        task_op = str(payload.get("task_op", ""))
        if task_op == "correctness_and_invariants":
            return rt.run_correctness_and_invariants(payload)
        if task_op == "memory_churn":
            return rt.run_memory_churn(payload)
        if task_op == "bench_round":
            return rt.run_bench_round(payload)
        raise ValueError(f"unknown task_op: {task_op!r}")

    try:
        ipc_harness.worker_commit_then_reveal_loop(
            args.cmd_fd,
            args.obs_fd,
            _round_handler,
            init_handler=_init_handler,
        )
    finally:
        if runtime_holder:
            runtime_holder[0].close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
