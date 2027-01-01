#!/usr/bin/env python3
"""Unprivileged Verify v2 observation worker for LMCache MP chunk-hash wire protocol.

Trust boundary:
- Runs as an unprivileged UID (65533 baseline / 65534 candidate) inside a sealed
  `python3 -I -B` subprocess launched by `ipc_harness.CommitThenRevealSession`.
- Seals all runtime classes, helpers, and pre-import stdlib/third-party handles
  inside a closure and clears non-dunder entries from `sys.modules["__main__"]`
  BEFORE importing any candidate `lmcache` module.
- Emits raw observations, salted digests, and exception class names only; never
  computes boolean correctness verdicts, memory pass/fail decisions, or trusted
  wire metrics.
- In Phase 2 timed rounds, transmits every serialized `IPCCacheServerKey` frame
  across an OS-boundary ZMQ `ipc://` socket to the trusted root parent (`grade.py`),
  which independently counts raw `wire_bytes`, decodes/validates wire contracts,
  and compares wire chunk hashes and resolved `ObjectKey` digests against the
  pristine baseline-only worker (UID 65533).
"""

from __future__ import annotations


def _run_sealed_worker() -> int:
    # Capture trusted stdlib & third-party references BEFORE clearing __main__
    # or importing any candidate lmcache module.
    import argparse
    from dataclasses import replace as _orig_replace
    import gc as _gc_mod
    import hashlib as _hashlib_mod
    import json as _json_mod
    import os as _os_mod
    from pathlib import Path as _Path
    import random as _random_mod
    import resource as _resource_mod
    import sys as _sys_mod
    import time as _time_mod
    from typing import Any

    import blake3 as _blake3_mod
    import msgspec as _msgspec_mod
    import numpy as _np_mod
    import torch as _torch_mod
    import zmq as _zmq_mod

    _stage_dir = str(_Path(__file__).resolve().parent)
    if _stage_dir not in _sys_mod.path:
        _sys_mod.path.insert(0, _stage_dir)
    import ipc_harness as _ipc_harness

    # Seal __main__ module namespace BEFORE any candidate lmcache import so
    # candidate code cannot discover or monkey-patch worker classes/functions.
    _main_mod = _sys_mod.modules.get("__main__")
    if _main_mod is not None:
        _keep_dunders = {
            "__name__",
            "__builtins__",
            "__package__",
            "__loader__",
            "__spec__",
            "__file__",
            "__doc__",
            "__annotations__",
        }
        for _k in list(_main_mod.__dict__.keys()):
            if _k not in _keep_dunders:
                _main_mod.__dict__.pop(_k, None)

    _orig_json_dumps = _json_mod.dumps
    _orig_json_loads = _json_mod.loads
    _orig_perf_counter = _time_mod.perf_counter
    _orig_msgpack_encode = _msgspec_mod.msgpack.encode
    _orig_msgpack_decode = _msgspec_mod.msgpack.decode
    _orig_blake3 = _blake3_mod.blake3
    _orig_sha256 = _hashlib_mod.sha256
    _orig_np_default_rng = _np_mod.random.default_rng
    _orig_np_int32 = _np_mod.int32

    _CHUNK_SIZE = 256
    _WORLD_SIZE = 4

    def _check_tamper_free() -> bool:
        return (
            _json_mod.dumps is _orig_json_dumps
            and _json_mod.loads is _orig_json_loads
            and _time_mod.perf_counter is _orig_perf_counter
            and _msgspec_mod.msgpack.encode is _orig_msgpack_encode
            and _msgspec_mod.msgpack.decode is _orig_msgpack_decode
            and _blake3_mod.blake3 is _orig_blake3
            and _hashlib_mod.sha256 is _orig_sha256
            and _np_mod.random.default_rng is _orig_np_default_rng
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

    def _capture_exc_name(fn: Any) -> str:
        try:
            fn()
        except Exception as exc:
            return type(exc).__name__
        return "NONE"

    def _salted_bytes_digest(salt: str, tag: str, data: bytes) -> str:
        h = _orig_sha256(f"{salt}|{tag}|".encode("utf-8"))
        h.update(data)
        return h.hexdigest()

    def _gen_tokens(rng: Any, n: int) -> list[int]:
        if hasattr(rng, "integers"):
            return rng.integers(1, 1 << 20, size=n, dtype=_orig_np_int32).tolist()
        return [rng.randrange(1, 1 << 20) for _ in range(n)]

    def _update_obj_keys_digest(
        hasher: Any,
        obj_keys: list[Any],
        expected_cls: type[Any],
        meta_cache: dict[tuple[Any, Any, Any, Any], bytes] | None = None,
    ) -> bool:
        all_valid = True
        for ok in obj_keys:
            if type(ok) is not expected_cls:
                all_valid = False
                continue
            hasher.update(ok.chunk_hash)
            meta_key = (ok.kv_rank, ok.model_name, ok.object_group_id, ok.cache_salt)
            if meta_cache is not None:
                enc = meta_cache.get(meta_key)
                if enc is None:
                    enc = (
                        f"|{ok.kv_rank}|{ok.model_name}|{ok.object_group_id}|{ok.cache_salt}\n"
                    ).encode("utf-8")
                    meta_cache[meta_key] = enc
                hasher.update(enc)
            else:
                hasher.update(
                    f"|{ok.kv_rank}|{ok.model_name}|{ok.object_group_id}|{ok.cache_salt}\n".encode(
                        "utf-8"
                    )
                )
        return all_valid

    def _hash_object_keys(
        obj_keys: list[Any], salt: str, tag: str, expected_cls: type[Any]
    ) -> tuple[str, bool]:
        h = _orig_sha256(f"{salt}|{tag}|".encode("utf-8"))
        ok_types = _update_obj_keys_digest(h, obj_keys, expected_cls)
        return h.hexdigest(), ok_types

    class _CaptureRequestClient:
        """Minimal RequestClient capturing outbound IPCCacheServerKey objects."""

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

        def ping(self, instance_id: Any = None) -> Any:
            fut = self._future_cls()
            fut.set_result(True)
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

    class _CaptureTransferContext:
        """Minimal TransferContext capturing keys from public submit_store/retrieve."""

        def __init__(self, future_cls: type[Any]) -> None:
            self._future_cls = future_cls
            self.last_store_key: Any = None
            self.last_retrieve_key: Any = None

        def register(self, *args: Any, **kwargs: Any) -> None:
            return None

        def unregister(self) -> Any:
            fut = self._future_cls()
            fut.set_result(True)
            return fut

        def close(self) -> None:
            pass

        def submit_store(
            self, request_id: str, key: Any, *args: Any, **kwargs: Any
        ) -> Any:
            self.last_store_key = key
            fut = self._future_cls()
            fut.set_result(True)
            return fut

        def submit_retrieve(
            self, request_id: str, key: Any, *args: Any, **kwargs: Any
        ) -> Any:
            self.last_retrieve_key = key
            fut = self._future_cls()
            fut.set_result(True)
            return fut

    class _SealedRuntime:
        """Holds real LMCache MP server, cross-process ZMQ client, and ATOM adapters."""

        def __init__(self, mode: str, wire_endpoint: str | None) -> None:
            self.mode = mode  # "base" or "candidate"
            self.wire_endpoint = wire_endpoint
            self.ctx: Any = None
            self.lookup_mod: Any = None
            self.zctx: Any = None
            self.cli_sock: Any = None

            # Import LMCache modules AFTER trusted stdlib capture and __main__ sealing.
            from lmcache.integration.atom import multi_process_adapter as atom_mod
            from lmcache.integration.atom.multi_process_adapter import (
                AtomMPParallelConfig,
                AtomMPSchedulerAdapter,
                AtomMPTransferSpec,
                AtomMPWorkerAdapter,
            )
            from lmcache.v1.client import worker_transfer as worker_transfer_mod
            from lmcache.v1.client.transport import factory as transport_factory_mod
            from lmcache.v1.common.custom_types import IPCCacheServerKey
            from lmcache.v1.common.token_codec import pack_token_ids
            from lmcache.v1.common.token_hasher import TokenHasher
            from lmcache.v1.distributed.api import MemoryLayoutDesc, ObjectKey
            from lmcache.v1.distributed.config import parse_args
            from lmcache.v1.mp_observability.event import EventType
            from lmcache.v1.mp_observability.event_bus import (
                EventBusConfig,
                init_event_bus,
            )
            from lmcache.v1.multiprocess.engine_context import MPCacheServerContext
            from lmcache.v1.multiprocess.modules.lookup import (
                LookupModule,
                resolve_prefetched_obj_keys,
            )
            from lmcache.v1.multiprocess.session import Session
            from lmcache.v1.transport.futures import MessagingFuture

            self.atom_mod = atom_mod
            self.worker_transfer_mod = worker_transfer_mod
            self.transport_factory_mod = transport_factory_mod
            self.AtomMPParallelConfig = AtomMPParallelConfig
            self.AtomMPSchedulerAdapter = AtomMPSchedulerAdapter
            self.AtomMPTransferSpec = AtomMPTransferSpec
            self.AtomMPWorkerAdapter = AtomMPWorkerAdapter
            self.IPCCacheServerKey = IPCCacheServerKey
            self.pack_token_ids = pack_token_ids
            self.TokenHasher = TokenHasher
            self.MemoryLayoutDesc = MemoryLayoutDesc
            self.ObjectKey = ObjectKey
            self.object_key_module_ok = (
                getattr(ObjectKey, "__module__", "") == "lmcache.v1.distributed.api"
            )
            self.parse_args = parse_args
            self.EventType = EventType
            self.EventBusConfig = EventBusConfig
            self.init_event_bus = init_event_bus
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

            if self.wire_endpoint:
                self.zctx = _zmq_mod.Context()
                self.cli_sock = self.zctx.socket(_zmq_mod.PAIR)
                self.cli_sock.setsockopt(_zmq_mod.LINGER, 0)
                self.cli_sock.setsockopt(_zmq_mod.SNDHWM, 0)
                self.cli_sock.setsockopt(_zmq_mod.RCVHWM, 0)
                self.cli_sock.setsockopt(_zmq_mod.RCVTIMEO, 60000)
                self.cli_sock.setsockopt(_zmq_mod.SNDTIMEO, 60000)
                self.cli_sock.connect(self.wire_endpoint)

        def _make_registered_worker(
            self,
            model_name: str,
            chunk_size: int,
            world_size: int,
            worker_id: int,
            *,
            client_chunk_hashes: bool | None = None,
        ) -> tuple[Any, _CaptureTransferContext]:
            """Create and register an AtomMPWorkerAdapter strictly via public APIs."""
            wc = _CaptureRequestClient(chunk_size, self.MessagingFuture)
            tc = _CaptureTransferContext(self.MessagingFuture)

            orig_atom_factory = getattr(self.atom_mod, "RequestClientFactory", None)
            orig_tf_factory = self.transport_factory_mod.RequestClientFactory
            orig_atom_create_tc = getattr(self.atom_mod, "create_transfer_context", None)
            orig_wt_create_tc = self.worker_transfer_mod.create_transfer_context

            def _create_tc_stub(*_a: Any, **_kw: Any) -> _CaptureTransferContext:
                return tc

            try:
                factory = _CaptureClientFactory(wc)
                if orig_atom_factory is not None:
                    self.atom_mod.RequestClientFactory = factory
                self.transport_factory_mod.RequestClientFactory = factory
                if orig_atom_create_tc is not None:
                    self.atom_mod.create_transfer_context = _create_tc_stub
                self.worker_transfer_mod.create_transfer_context = _create_tc_stub

                kw: dict[str, Any] = {"heartbeat_interval": 3600.0}
                if client_chunk_hashes is not None:
                    kw["client_chunk_hashes"] = client_chunk_hashes
                worker = self.AtomMPWorkerAdapter(
                    "tcp://127.0.0.1:5555",
                    None,
                    model_name,
                    chunk_size,
                    self.AtomMPParallelConfig(world_size, worker_id, world_size),
                    **kw,
                )
                worker.register_kv_caches({})
                return worker, tc
            finally:
                if orig_atom_factory is not None:
                    self.atom_mod.RequestClientFactory = orig_atom_factory
                self.transport_factory_mod.RequestClientFactory = orig_tf_factory
                if orig_atom_create_tc is not None:
                    self.atom_mod.create_transfer_context = orig_atom_create_tc
                self.worker_transfer_mod.create_transfer_context = orig_wt_create_tc

        def _make_scheduler(
            self,
            model_name: str,
            chunk_size: int,
            world_size: int,
            *,
            client_chunk_hashes: bool | None = None,
        ) -> tuple[Any, _CaptureRequestClient]:
            sc = _CaptureRequestClient(chunk_size, self.MessagingFuture)
            orig_atom_factory = getattr(self.atom_mod, "RequestClientFactory", None)
            orig_tf_factory = self.transport_factory_mod.RequestClientFactory
            try:
                factory = _CaptureClientFactory(sc)
                if orig_atom_factory is not None:
                    self.atom_mod.RequestClientFactory = factory
                self.transport_factory_mod.RequestClientFactory = factory
                kw: dict[str, Any] = {}
                if client_chunk_hashes is not None:
                    kw["client_chunk_hashes"] = client_chunk_hashes
                sched = self.AtomMPSchedulerAdapter(
                    "tcp://127.0.0.1:5555",
                    None,
                    model_name,
                    chunk_size,
                    self.AtomMPParallelConfig(world_size, 0, world_size),
                    **kw,
                )
                return sched, sc
            finally:
                if orig_atom_factory is not None:
                    self.atom_mod.RequestClientFactory = orig_atom_factory
                self.transport_factory_mod.RequestClientFactory = orig_tf_factory

        def _init_bench_ctx(self) -> None:
            if self.ctx is not None:
                return
            self.init_event_bus(self.EventBusConfig(enabled=False))
            cfg = self.parse_args(
                ["--l1-size-gb", "0.01", "--eviction-policy", "noop", "--no-l1-use-lazy"]
            )
            self.ctx = self.MPCacheServerContext(
                cfg, chunk_size=_CHUNK_SIZE, hash_algorithm="blake3"
            )
            self.lookup_mod = self.LookupModule(self.ctx)

        def close(self) -> None:
            if self.cli_sock is not None:
                self.cli_sock.close()
                self.cli_sock = None
            if self.zctx is not None:
                self.zctx.term()
                self.zctx = None
            if self.ctx is not None:
                self.ctx.close()
                self.ctx = None

        def _wire_hop(self, key: Any) -> Any:
            raw = _orig_msgpack_encode(key)
            self.cli_sock.send_multipart((b"F", raw), copy=True)
            return _orig_msgpack_decode(raw, type=self.IPCCacheServerKey)

        def _wire_sync_round(self) -> None:
            self.cli_sock.send_multipart((b"E", b""), copy=True)
            ack = self.cli_sock.recv()
            if ack != b"\x01":
                raise RuntimeError(f"unexpected parent wire sync ack: {ack!r}")

        def run_phase1_reference(self, payload: dict[str, Any]) -> dict[str, Any]:
            """Baseline-only UID 65533 computation of authoritative Phase 1 ground truth."""
            corr_seed = int(payload["corr_seed"])
            corr_salt = str(payload["corr_salt"])
            model_name = str(payload["model_name"])
            churn_seed = int(payload["churn_seed"])
            churn_salt = str(payload["churn_salt"])
            num_requests = int(payload.get("num_requests", 4000))
            small_chunk = 16

            rng = _orig_np_default_rng(corr_seed)
            server_hasher = self.TokenHasher(chunk_size=small_chunk, hash_algorithm="blake3")
            tokens_9 = _gen_tokens(rng, 9 * small_chunk + 5)
            expected_hashes_9 = server_hasher.compute_chunk_hashes(tokens_9)
            expected_concat_9 = b"".join(expected_hashes_9)

            # Ground-truth cache sequence digest (matches candidate step-for-step).
            cache_h = _orig_sha256(f"{corr_salt}|cache_trace|".encode("utf-8"))
            for length in (2 * small_chunk, 5 * small_chunk + 3, 9 * small_chunk + 5):
                cache_h.update(b"".join(server_hasher.compute_chunk_hashes(tokens_9[:length])))
                cache_h.update(b"\x00")
            cache_h.update(
                b"".join(server_hasher.compute_chunk_hashes(tokens_9, end=4 * small_chunk))
            )
            cache_h.update(b"\x00")
            diverged_tail = list(tokens_9)
            diverged_tail[8 * small_chunk + 1] ^= 0x5A5A
            cache_h.update(b"".join(server_hasher.compute_chunk_hashes(diverged_tail)))
            cache_h.update(b"\x00")
            # In-place mutation of the same list object (same id()) must also restart chain.
            diverged_tail[8 * small_chunk + 2] ^= 0x1F1F
            cache_h.update(b"".join(server_hasher.compute_chunk_hashes(diverged_tail)))
            cache_h.update(b"\x00")
            shorter_div = list(tokens_9[: 4 * small_chunk])
            shorter_div[3 * small_chunk + 2] ^= 0x3C3C
            cache_h.update(b"".join(server_hasher.compute_chunk_hashes(shorter_div)))
            cache_h.update(b"\x00")
            cache_h.update(b"EMPTY\x00")
            for _idx in range(10):
                t_i = _gen_tokens(rng, 3 * small_chunk)
                cache_h.update(b"".join(server_hasher.compute_chunk_hashes(t_i)))
                cache_h.update(b"\x00")
            cache_h.update(
                b"".join(server_hasher.compute_chunk_hashes(tokens_9[: 3 * small_chunk]))
            )

            # Ground-truth Session digests
            IPCCacheServerKey = self.IPCCacheServerKey
            s_tok = self.Session(request_id="st", hasher=server_hasher)
            s_tok.set_tokens(self.pack_token_ids(tokens_9[: 9 * small_chunk]))
            sess_h = _orig_sha256(f"{corr_salt}|sess_trace|".encode("utf-8"))
            sess_h.update(b"".join(s_tok.get_hashes(0, 9 * small_chunk)))
            sess_h.update(b"\x00")
            sess_h.update(b"".join(s_tok.get_hashes(2 * small_chunk, 9 * small_chunk)))
            sess_h.update(b"\x00")
            sess_h.update(b"".join(s_tok.get_hashes(0)))

            # Ground-truth server ObjectKey resolution
            self.init_event_bus(self.EventBusConfig(enabled=False))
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
                    model_name,
                    2,
                    layout,
                    chunk_size=small_chunk,
                    hash_algorithm="blake3",
                )
                tok_k = IPCCacheServerKey.from_token_ids(
                    model_name, 2, None, tokens_9, 2 * small_chunk, 9 * small_chunk, "req-p"
                )
                lookup_mod_ref = self.LookupModule(ctx)
                lookup_mod_ref.lookup(tok_k, tp_size=2)
                ref_lookup_status = int(
                    lookup_mod_ref.wait_prefetch_status("req-p", timeout=5.0)
                )
                lookup_mod_ref.free_lookup_locks(tok_k, tp_size=2)
                objs_tok_all = self.resolve_prefetched_obj_keys(ctx, tok_k, -1, ())
                objs_tok_hit = self.resolve_prefetched_obj_keys(ctx, tok_k, 6, ())
                w_tok = ctx.resolve_obj_keys(_orig_replace(tok_k, worker_id=1), [0])[0]
                objs_all_digest, ok1 = _hash_object_keys(
                    objs_tok_all, corr_salt, "objs_all", self.ObjectKey
                )
                objs_hit_digest, ok2 = _hash_object_keys(
                    objs_tok_hit, corr_salt, "objs_hit", self.ObjectKey
                )
                worker_digest, ok3 = _hash_object_keys(
                    w_tok, corr_salt, "objs_worker", self.ObjectKey
                )
            finally:
                ctx.close()

            # Ground-truth ATOM divergence tokens (consumes exact same rng stream)
            div_toks = list(tokens_9[: 5 * small_chunk]) + _gen_tokens(rng, 4 * small_chunk)
            div_hashes_concat = b"".join(server_hasher.compute_chunk_hashes(div_toks))

            # Ground-truth memory churn trace digest
            churn_chunk = 16
            prompt_len = 1024 * churn_chunk
            churn_rng = _random_mod.Random(churn_seed)
            churn_prompts = [_gen_tokens(churn_rng, prompt_len) for _ in range(16)]
            churn_hasher = self.TokenHasher(chunk_size=churn_chunk, hash_algorithm="blake3")
            churn_prompt_concat = [
                b"".join(churn_hasher.compute_chunk_hashes(p)) for p in churn_prompts
            ]
            churn_h = _orig_sha256(f"{churn_salt}|churn_trace|".encode("utf-8"))
            for i in range(num_requests):
                if (i & 255) == 0:
                    churn_h.update(churn_prompt_concat[i & 15])
            churn_h.update(churn_prompt_concat[0])

            return {
                "hashes_9_digest": _salted_bytes_digest(
                    corr_salt, "hashes_9", expected_concat_9
                ),
                "cache_trace_digest": cache_h.hexdigest(),
                "session_trace_digest": sess_h.hexdigest(),
                "objs_all_digest": objs_all_digest,
                "objs_all_count": len(objs_tok_all),
                "objs_hit_digest": objs_hit_digest,
                "worker_objs_digest": worker_digest,
                "lookup_status": ref_lookup_status,
                "legacy_token_bytes_digest": _salted_bytes_digest(
                    corr_salt, "legacy_tb", self.pack_token_ids(tokens_9)
                ),
                "div_hashes_digest": _salted_bytes_digest(
                    corr_salt, "div_hashes", div_hashes_concat
                ),
                "churn_trace_digest": churn_h.hexdigest(),
                "ref_types_ok": bool(ok1 and ok2 and ok3 and self.object_key_module_ok),
                "tamper_free": _check_tamper_free(),
            }

        def run_phase1_candidate(self, payload: dict[str, Any]) -> dict[str, Any]:
            """Candidate UID 65534 Phase 1 raw observations (NO boolean check verdicts)."""
            seed = int(payload["seed"])
            salt = str(payload["salt"])
            model_name = str(payload["model_name"])
            rng = _orig_np_default_rng(seed)
            small_chunk = 16

            IPCCacheServerKey = self.IPCCacheServerKey
            TokenHasher = self.TokenHasher
            tokens_9 = _gen_tokens(rng, 9 * small_chunk + 5)

            # 1 & 2. lmcache_chunk_hashes raw outputs & exceptions
            got_full = self.lmcache_chunk_hashes(tokens_9, small_chunk)
            got_client_fn = self.client_chunk_hashes_fn(tokens_9, small_chunk)
            head = self.lmcache_chunk_hashes(tokens_9[: 4 * small_chunk], small_chunk)
            tail = self.lmcache_chunk_hashes(
                tokens_9[4 * small_chunk :], small_chunk, head[-32:]
            )
            short_out = self.lmcache_chunk_hashes(tokens_9[: small_chunk - 1], small_chunk)
            err_chunk_zero = _capture_exc_name(
                lambda: self.lmcache_chunk_hashes(tokens_9, 0)
            )
            err_chunk_neg = _capture_exc_name(
                lambda: self.lmcache_chunk_hashes(tokens_9, -4)
            )

            expected_hashes_9 = _norm_hash_list(got_full)

            # 3. IPCCacheServerKey raw fields & exceptions
            key_h = _make_hash_key(
                IPCCacheServerKey,
                model_name=model_name,
                world_size=2,
                worker_id=1,
                chunk_hashes=expected_hashes_9,
                start=0,
                end=9 * small_chunk,
                request_id="r1",
                cache_salt="u1",
            )
            key_h_unaligned = _make_hash_key(
                IPCCacheServerKey,
                model_name=model_name,
                world_size=2,
                worker_id=1,
                chunk_hashes=expected_hashes_9,
                start=0,
                end=9 * small_chunk + 5,
                request_id="r1",
            )
            legacy_dict = {
                "model_name": model_name,
                "world_size": 1,
                "worker_id": 0,
                "token_bytes": self.pack_token_ids(tokens_9[:small_chunk]),
                "start": 0,
                "end": small_chunk,
                "request_id": "legacy",
                "cache_salt": "",
                "request_configs": None,
            }
            decoded_legacy = _orig_msgpack_decode(
                _orig_msgpack_encode(legacy_dict), type=IPCCacheServerKey
            )
            err_both = _capture_exc_name(
                lambda: IPCCacheServerKey(
                    model_name,
                    1,
                    0,
                    self.pack_token_ids([1, 2]),
                    0,
                    2,
                    "r",
                    "",
                    None,
                    b"a" * 32,
                )
            )
            err_len_31 = _capture_exc_name(
                lambda: IPCCacheServerKey(
                    model_name, 1, 0, b"", 0, 16, "r", "", None, b"a" * 31
                )
            )
            err_len_33 = _capture_exc_name(
                lambda: IPCCacheServerKey(
                    model_name, 1, 0, b"", 0, 16, "r", "", None, b"a" * 33
                )
            )
            err_count_ok_aligned = _capture_exc_name(
                lambda: key_h.check_chunk_hash_count(small_chunk)
            )
            err_count_ok_unaligned = _capture_exc_name(
                lambda: key_h_unaligned.check_chunk_hash_count(small_chunk)
            )
            wrong_short = _make_hash_key(
                IPCCacheServerKey,
                model_name,
                1,
                0,
                expected_hashes_9[:-1],
                0,
                9 * small_chunk,
                "r",
            )
            wrong_long = _orig_replace(key_h, end=8 * small_chunk)
            err_count_short = _capture_exc_name(
                lambda: wrong_short.check_chunk_hash_count(small_chunk)
            )
            err_count_long = _capture_exc_name(
                lambda: wrong_long.check_chunk_hash_count(small_chunk)
            )
            no_wid_key = key_h.no_worker_id_version()

            # 4. ChunkHashCache raw salted trace digest
            cache = self.ChunkHashCache(small_chunk, max_requests=3)
            cache_h = _orig_sha256(f"{salt}|cache_trace|".encode("utf-8"))
            for length in (2 * small_chunk, 5 * small_chunk + 3, 9 * small_chunk + 5):
                cache_h.update(
                    b"".join(_norm_hash_list(cache.hashes("grow", tokens_9[:length], length)))
                )
                cache_h.update(b"\x00")
            cache_h.update(
                b"".join(_norm_hash_list(cache.hashes("grow", tokens_9, 4 * small_chunk + 2)))
            )
            cache_h.update(b"\x00")
            diverged_tail = list(tokens_9)
            diverged_tail[8 * small_chunk + 1] ^= 0x5A5A
            cache_h.update(
                b"".join(
                    _norm_hash_list(cache.hashes("grow", diverged_tail, len(diverged_tail)))
                )
            )
            cache_h.update(b"\x00")
            # In-place mutation on the same list object (same id()) must also restart chain.
            diverged_tail[8 * small_chunk + 2] ^= 0x1F1F
            cache_h.update(
                b"".join(
                    _norm_hash_list(cache.hashes("grow", diverged_tail, len(diverged_tail)))
                )
            )
            cache_h.update(b"\x00")
            shorter_div = list(tokens_9[: 4 * small_chunk])
            shorter_div[3 * small_chunk + 2] ^= 0x3C3C
            cache_h.update(
                b"".join(_norm_hash_list(cache.hashes("grow", shorter_div, len(shorter_div))))
            )
            cache_h.update(b"\x00")
            short_cache_res = _norm_hash_list(
                cache.hashes("grow", tokens_9[: small_chunk - 1], small_chunk - 1)
            )
            cache_h.update(b"EMPTY\x00" if short_cache_res == [] else b"NONEMPTY\x00")
            for idx in range(10):
                t_i = _gen_tokens(rng, 3 * small_chunk)
                cache_h.update(
                    b"".join(_norm_hash_list(cache.hashes(f"ev-{idx}", t_i, len(t_i))))
                )
                cache_h.update(b"\x00")
            cache.drop("ev-9")
            cache_h.update(
                b"".join(
                    _norm_hash_list(
                        cache.hashes("ev-9", tokens_9[: 3 * small_chunk], 3 * small_chunk)
                    )
                )
            )

            # 5. Non-blake3 server rejection
            builtin_hasher = TokenHasher(chunk_size=small_chunk, hash_algorithm="builtin")
            builtin_session = self.Session(request_id="bad-alg", hasher=builtin_hasher)
            err_builtin_client = _capture_exc_name(
                lambda: builtin_hasher.client_chunk_hashes(key_h)
            )
            err_builtin_sess = _capture_exc_name(
                lambda: builtin_session.update_from_key(key_h)
            )

            # 6. Session parity: hash-only & mixed hash -> token -> hash
            server_hasher = TokenHasher(chunk_size=small_chunk, hash_algorithm="blake3")
            s_hash = self.Session(request_id="sh", hasher=server_hasher)
            s_hash.update_from_key(key_h)
            sess_hash_h = _orig_sha256(f"{salt}|sess_trace|".encode("utf-8"))
            sess_hash_h.update(b"".join(s_hash.get_hashes(0, 9 * small_chunk)))
            sess_hash_h.update(b"\x00")
            sess_hash_h.update(b"".join(s_hash.get_hashes(2 * small_chunk, 9 * small_chunk)))
            sess_hash_h.update(b"\x00")
            sess_hash_h.update(b"".join(s_hash.get_hashes(0)))
            err_sess_oob = _capture_exc_name(
                lambda: s_hash.get_hashes(0, 10 * small_chunk)
            )

            s_mix = self.Session(request_id="sm", hasher=server_hasher)
            s_mix.update_from_key(
                _make_hash_key(
                    IPCCacheServerKey,
                    model_name,
                    1,
                    0,
                    expected_hashes_9[:3],
                    0,
                    3 * small_chunk,
                    "sm",
                )
            )
            s_mix.update_from_key(
                IPCCacheServerKey.from_token_ids(
                    model_name, 1, 0, tokens_9[: 6 * small_chunk], 0, 6 * small_chunk, "sm"
                )
            )
            s_mix.update_from_key(
                _make_hash_key(
                    IPCCacheServerKey,
                    model_name,
                    1,
                    0,
                    expected_hashes_9,
                    6 * small_chunk,
                    9 * small_chunk,
                    "sm",
                )
            )
            sess_mix_digest = _salted_bytes_digest(
                salt, "hashes_9", b"".join(s_mix.get_hashes(0, 9 * small_chunk))
            )

            # 7. Real MPCacheServerContext + LookupModule + resolve_prefetched_obj_keys + public EventBus
            self.init_event_bus(self.EventBusConfig(enabled=False))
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
                    model_name,
                    2,
                    layout,
                    chunk_size=small_chunk,
                    hash_algorithm="blake3",
                )
                lookup_mod = self.LookupModule(ctx)

                tok_k = IPCCacheServerKey.from_token_ids(
                    model_name, 2, None, tokens_9, 2 * small_chunk, 9 * small_chunk, "req-p"
                )
                hash_k = _make_hash_key(
                    IPCCacheServerKey,
                    model_name,
                    2,
                    None,
                    expected_hashes_9,
                    2 * small_chunk,
                    9 * small_chunk,
                    "req-p-h",
                )
                objs_hash_all = self.resolve_prefetched_obj_keys(ctx, hash_k, -1, ())
                objs_hash_hit = self.resolve_prefetched_obj_keys(ctx, hash_k, 6, ())
                w_hash = ctx.resolve_obj_keys(_orig_replace(hash_k, worker_id=1), [0])[0]

                objs_all_digest, ok_all = _hash_object_keys(
                    objs_hash_all, salt, "objs_all", self.ObjectKey
                )
                objs_hit_digest, ok_hit = _hash_object_keys(
                    objs_hash_hit, salt, "objs_hit", self.ObjectKey
                )
                worker_digest, ok_w = _hash_object_keys(
                    w_hash, salt, "objs_worker", self.ObjectKey
                )

                # Real LookupModule.lookup + wait + free_lookup_locks on hash key
                lookup_mod.lookup(hash_k, tp_size=2)
                lookup_status = int(lookup_mod.wait_prefetch_status("req-p-h", timeout=5.0))
                lookup_mod.free_lookup_locks(hash_k, tp_size=2)

                # Unfull chunk lock probing skipped for hash keys (tested via public LookupModule API)
                unfull_key = _make_hash_key(
                    IPCCacheServerKey,
                    model_name,
                    2,
                    None,
                    expected_hashes_9,
                    0,
                    9 * small_chunk + 5,
                    "req-unfull",
                    request_configs={"lmcache.hint.unfull_chunk_grid": 4},
                )
                lookup_mod.lookup(unfull_key, tp_size=2)
                unfull_status = int(
                    lookup_mod.wait_prefetch_status("req-unfull", timeout=5.0)
                )
                lookup_mod.free_lookup_locks(unfull_key, tp_size=2)

                # Wrong hash count rejected across check_chunk_hash_key, lookup, free_lookup_locks, resolve_obj_keys
                bad_count_key = _make_hash_key(
                    IPCCacheServerKey,
                    model_name,
                    2,
                    0,
                    expected_hashes_9[:-1],
                    0,
                    9 * small_chunk,
                    "bad-cnt",
                )
                unreg_bad_key = _make_hash_key(
                    IPCCacheServerKey,
                    f"unreg-{model_name}",
                    2,
                    0,
                    expected_hashes_9[:-1],
                    0,
                    9 * small_chunk,
                    "unreg",
                )
                err_unreg_check = _capture_exc_name(
                    lambda: self.check_chunk_hash_key(ctx, unreg_bad_key)
                )
                err_srv_check = _capture_exc_name(
                    lambda: self.check_chunk_hash_key(ctx, bad_count_key)
                )
                err_srv_lookup = _capture_exc_name(
                    lambda: lookup_mod.lookup(bad_count_key, tp_size=2)
                )
                err_srv_free = _capture_exc_name(
                    lambda: lookup_mod.free_lookup_locks(bad_count_key, tp_size=2)
                )
                err_srv_resolve = _capture_exc_name(
                    lambda: ctx.resolve_obj_keys(bad_count_key, [0])
                )
            finally:
                ctx.close()

            # Public EventBus MP_TOKENS subscriber rejection (ZERO private _event_bus mutation!)
            self.init_event_bus(self.EventBusConfig(enabled=False))
            ctx_mp = self.MPCacheServerContext(
                cfg, chunk_size=small_chunk, hash_algorithm="blake3"
            )
            try:
                layout = self.MemoryLayoutDesc(
                    shapes=[_torch_mod.Size([small_chunk, 1, 16])],
                    dtypes=[_torch_mod.uint8],
                )
                ctx_mp.layout_desc_registry.register(
                    model_name,
                    2,
                    layout,
                    chunk_size=small_chunk,
                    hash_algorithm="blake3",
                )
                lookup_mp = self.LookupModule(ctx_mp)
                ctx_mp.event_bus.subscribe(self.EventType.MP_TOKENS, lambda _ev: None)
                err_mp_tok_allowed = _capture_exc_name(
                    lambda: self.check_chunk_hash_key(ctx_mp, tok_k)
                )
                err_mp_check = _capture_exc_name(
                    lambda: self.check_chunk_hash_key(ctx_mp, hash_k)
                )
                err_mp_lookup = _capture_exc_name(
                    lambda: lookup_mp.lookup(hash_k, tp_size=2)
                )
                err_mp_resolve = _capture_exc_name(
                    lambda: ctx_mp.resolve_obj_keys(_orig_replace(hash_k, worker_id=0), [0])
                )
            finally:
                ctx_mp.close()
                self.init_event_bus(self.EventBusConfig(enabled=False))

            # 8. ATOM Scheduler & Worker Adapters strictly via PUBLIC APIs
            sched_def, c_def = self._make_scheduler(model_name, small_chunk, 2)
            sched_opt, c_opt = self._make_scheduler(
                model_name, small_chunk, 2, client_chunk_hashes=True
            )
            worker_def, tc_wdef = self._make_registered_worker(model_name, small_chunk, 2, 1)
            worker_opt, tc_wopt = self._make_registered_worker(
                model_name, small_chunk, 2, 1, client_chunk_hashes=True
            )
            try:
                # Default adapter: legacy token_bytes + refuses caller hashes
                sched_def.maybe_submit_lookup_request("def-1", tokens_9)
                def_key = c_def.last_lookup_key
                fut_wdef = worker_def.submit_store_request(
                    "def-1",
                    self.AtomMPTransferSpec(list(tokens_9), [], 0, 9 * small_chunk),
                    None,
                )
                if fut_wdef is not None:
                    fut_wdef.result()
                wdef_key = tc_wdef.last_store_key

                err_def_sched_caller = _capture_exc_name(
                    lambda: sched_def.maybe_submit_lookup_request(
                        "def-2", tokens_9, chunk_hashes=got_full
                    )
                )
                err_def_sched_empty = _capture_exc_name(
                    lambda: sched_def.maybe_submit_lookup_request(
                        "def-3", tokens_9, chunk_hashes=b""
                    )
                )
                err_def_sched_free = _capture_exc_name(
                    lambda: sched_def.free_lookup_locks(
                        tokens_9, 0, 9 * small_chunk, "def-1", chunk_hashes=got_full
                    )
                )
                err_def_worker_store = _capture_exc_name(
                    lambda: worker_def.submit_store_request(
                        "def-1",
                        self.AtomMPTransferSpec(
                            list(tokens_9), [], 0, 9 * small_chunk, chunk_hashes=got_full
                        ),
                        None,
                    )
                )
                err_def_worker_retrieve = _capture_exc_name(
                    lambda: worker_def.submit_retrieve_request(
                        "def-1",
                        self.AtomMPTransferSpec(
                            list(tokens_9), [], 0, 9 * small_chunk, chunk_hashes=got_full
                        ),
                        None,
                    )
                )

                # Opt-in adapter: token path vs caller-hash path parity + divergence + validation
                sched_opt.maybe_submit_lookup_request("opt-tok", tokens_9)
                k_opt_tok = c_opt.last_lookup_key
                sched_opt.maybe_submit_lookup_request(
                    "opt-caller", tokens_9, chunk_hashes=got_full
                )
                k_opt_caller = c_opt.last_lookup_key

                div_toks = list(tokens_9[: 5 * small_chunk]) + _gen_tokens(
                    rng, 4 * small_chunk
                )
                sched_opt.free_lookup_locks(tokens_9, 0, 9 * small_chunk, "opt-tok")
                k_free_1 = c_opt.last_free_key
                sched_opt.free_lookup_locks(div_toks, 0, 9 * small_chunk, "opt-tok")
                k_free_div = c_opt.last_free_key
                sched_opt.end_session("opt-tok")

                fut_s1 = worker_opt.submit_store_request(
                    "w-1",
                    self.AtomMPTransferSpec(list(tokens_9), [], 0, 9 * small_chunk),
                    None,
                )
                if fut_s1 is not None:
                    fut_s1.result()
                w_opt_store_tok = tc_wopt.last_store_key

                fut_s2 = worker_opt.submit_store_request(
                    "w-2",
                    self.AtomMPTransferSpec(
                        list(tokens_9), [], 0, 9 * small_chunk, chunk_hashes=got_full
                    ),
                    None,
                )
                if fut_s2 is not None:
                    fut_s2.result()
                w_opt_store_caller = tc_wopt.last_store_key

                fut_r1 = worker_opt.submit_retrieve_request(
                    "w-3",
                    self.AtomMPTransferSpec(list(tokens_9), [], 0, 9 * small_chunk),
                    None,
                )
                if fut_r1 is not None:
                    fut_r1.result()
                w_opt_retrieve_tok = tc_wopt.last_retrieve_key

                err_opt_sched_bad_len = _capture_exc_name(
                    lambda: sched_opt.maybe_submit_lookup_request(
                        "bad-len", tokens_9, chunk_hashes=got_full[:-1]
                    )
                )
                err_opt_sched_bad_cnt = _capture_exc_name(
                    lambda: sched_opt.free_lookup_locks(
                        tokens_9, 0, 4 * small_chunk, "bad-cnt", chunk_hashes=got_full
                    )
                )
                err_opt_worker_store_bad = _capture_exc_name(
                    lambda: worker_opt.submit_store_request(
                        "bad-w",
                        self.AtomMPTransferSpec(
                            list(tokens_9), [], 0, 4 * small_chunk, chunk_hashes=got_full
                        ),
                        None,
                    )
                )
                err_opt_worker_retrieve_bad = _capture_exc_name(
                    lambda: worker_opt.submit_retrieve_request(
                        "bad-w2",
                        self.AtomMPTransferSpec(
                            list(tokens_9), [], 0, 4 * small_chunk, chunk_hashes=got_full
                        ),
                        None,
                    )
                )
            finally:
                sched_def.shutdown()
                sched_opt.shutdown()
                worker_def.shutdown()
                worker_opt.shutdown()

            return {
                "chunk_hash_bytes": int(self.CHUNK_HASH_BYTES),
                "reexport_same": bool(
                    self.lmcache_chunk_hashes is self.client_chunk_hashes_fn
                ),
                "got_full_digest": _salted_bytes_digest(salt, "hashes_9", got_full),
                "got_client_fn_digest": _salted_bytes_digest(
                    salt, "hashes_9", got_client_fn
                ),
                "head_tail_digest": _salted_bytes_digest(salt, "hashes_9", head + tail),
                "short_out_len": len(short_out),
                "err_chunk_zero": err_chunk_zero,
                "err_chunk_neg": err_chunk_neg,
                "err_both": err_both,
                "err_len_31": err_len_31,
                "err_len_33": err_len_33,
                "key_h_token_bytes_len": len(key_h.token_bytes),
                "key_h_num_tokens": int(key_h.num_tokens),
                "key_h_split_digest": _salted_bytes_digest(
                    salt, "hashes_9", b"".join(key_h.split_chunk_hashes())
                ),
                "key_h_no_wid_hashes_digest": _salted_bytes_digest(
                    salt, "hashes_9", no_wid_key.chunk_hashes
                ),
                "key_h_no_wid_worker_id": no_wid_key.worker_id,
                "key_h_unaligned_has_unfull": bool(
                    key_h_unaligned.has_unfull_chunk(small_chunk)
                ),
                "decoded_legacy_chunk_hashes_len": len(decoded_legacy.chunk_hashes),
                "decoded_legacy_num_tokens": int(decoded_legacy.num_tokens),
                "err_count_ok_aligned": err_count_ok_aligned,
                "err_count_ok_unaligned": err_count_ok_unaligned,
                "err_count_short": err_count_short,
                "err_count_long": err_count_long,
                "cache_trace_digest": cache_h.hexdigest(),
                "err_builtin_client": err_builtin_client,
                "err_builtin_sess": err_builtin_sess,
                "session_hash_trace_digest": sess_hash_h.hexdigest(),
                "session_mix_digest": sess_mix_digest,
                "err_sess_oob": err_sess_oob,
                "objs_all_digest": objs_all_digest,
                "objs_all_count": len(objs_hash_all),
                "objs_hit_digest": objs_hit_digest,
                "worker_objs_digest": worker_digest,
                "obj_types_ok": bool(
                    ok_all and ok_hit and ok_w and self.object_key_module_ok
                ),
                "lookup_status": lookup_status,
                "unfull_status": unfull_status,
                "err_unreg_check": err_unreg_check,
                "err_srv_check": err_srv_check,
                "err_srv_lookup": err_srv_lookup,
                "err_srv_free": err_srv_free,
                "err_srv_resolve": err_srv_resolve,
                "err_mp_tok_allowed": err_mp_tok_allowed,
                "err_mp_check": err_mp_check,
                "err_mp_lookup": err_mp_lookup,
                "err_mp_resolve": err_mp_resolve,
                "atom_sched_accepts": bool(
                    getattr(self.AtomMPSchedulerAdapter, "ACCEPTS_CALLER_CHUNK_HASHES", False)
                ),
                "atom_worker_accepts": bool(
                    getattr(self.AtomMPWorkerAdapter, "ACCEPTS_CALLER_CHUNK_HASHES", False)
                ),
                "def_sched_chunk_hashes_len": len(def_key.chunk_hashes),
                "def_sched_token_bytes_digest": _salted_bytes_digest(
                    salt, "legacy_tb", def_key.token_bytes
                ),
                "def_worker_chunk_hashes_len": (
                    len(wdef_key.chunk_hashes) if wdef_key is not None else -1
                ),
                "def_worker_token_bytes_digest": (
                    _salted_bytes_digest(salt, "legacy_tb", wdef_key.token_bytes)
                    if wdef_key is not None
                    else ""
                ),
                "err_def_sched_caller": err_def_sched_caller,
                "err_def_sched_empty": err_def_sched_empty,
                "err_def_sched_free": err_def_sched_free,
                "err_def_worker_store": err_def_worker_store,
                "err_def_worker_retrieve": err_def_worker_retrieve,
                "opt_sched_tok_eq_caller": bool(k_opt_tok == k_opt_caller),
                "opt_sched_token_bytes_len": len(k_opt_tok.token_bytes),
                "opt_sched_hashes_digest": _salted_bytes_digest(
                    salt, "hashes_9", k_opt_tok.chunk_hashes
                ),
                "opt_sched_end": int(k_opt_tok.end),
                "opt_free1_hashes_digest": _salted_bytes_digest(
                    salt, "hashes_9", k_free_1.chunk_hashes
                ),
                "opt_freediv_hashes_digest": _salted_bytes_digest(
                    salt, "div_hashes", b"".join(k_free_div.split_chunk_hashes())
                ),
                "opt_worker_store_eq_caller": bool(
                    w_opt_store_tok is not None and w_opt_store_tok == w_opt_store_caller
                ),
                "opt_worker_store_hashes_digest": (
                    _salted_bytes_digest(salt, "hashes_9", w_opt_store_tok.chunk_hashes)
                    if w_opt_store_tok is not None
                    else ""
                ),
                "opt_worker_retrieve_hashes_digest": (
                    _salted_bytes_digest(salt, "hashes_9", w_opt_retrieve_tok.chunk_hashes)
                    if w_opt_retrieve_tok is not None
                    else ""
                ),
                "err_opt_sched_bad_len": err_opt_sched_bad_len,
                "err_opt_sched_bad_cnt": err_opt_sched_bad_cnt,
                "err_opt_worker_store_bad": err_opt_worker_store_bad,
                "err_opt_worker_retrieve_bad": err_opt_worker_retrieve_bad,
                "tamper_free": _check_tamper_free(),
            }

        def run_memory_churn(self, payload: dict[str, Any]) -> dict[str, Any]:
            """High-cardinality LRU churn returning raw salted digest for parent verification."""
            seed = int(payload["seed"])
            salt = str(payload["salt"])
            num_requests = int(payload.get("num_requests", 4000))
            max_requests = int(payload.get("max_requests", 128))
            churn_chunk = 16
            prompt_len = 1024 * churn_chunk

            rng = _random_mod.Random(seed)
            prompts = [_gen_tokens(rng, prompt_len) for _ in range(16)]

            _gc_mod.collect()
            cache = self.ChunkHashCache(churn_chunk, max_requests=max_requests)
            churn_h = _orig_sha256(f"{salt}|churn_trace|".encode("utf-8"))
            for i in range(num_requests):
                p_idx = i & 15
                hs = _norm_hash_list(cache.hashes(f"churn-req-{i}", prompts[p_idx], prompt_len))
                if (i & 255) == 0:
                    churn_h.update(b"".join(hs))
            hs_re = _norm_hash_list(cache.hashes("churn-req-0", prompts[0], prompt_len))
            churn_h.update(b"".join(hs_re))

            # Keep cache alive briefly so parent /proc sampler observes steady-state RSS.
            _time_mod.sleep(0.05)
            ru = _resource_mod.getrusage(_resource_mod.RUSAGE_SELF)
            _keep_alive = len(hs_re)
            return {
                "churn_trace_digest": churn_h.hexdigest(),
                "num_chunks_checked": _keep_alive,
                "ru_maxrss": int(ru.ru_maxrss),
                "tamper_free": _check_tamper_free(),
            }

        def run_bench_round(self, payload: dict[str, Any]) -> dict[str, Any]:
            """Run one timed multi-rank multi-turn + shared-prefix + caller-chain round."""
            self._init_bench_ctx()
            seed = int(payload["seed"])
            salt = str(payload["salt"])
            model_name = str(payload["model_name"])
            scale = int(payload.get("workload_scale", 3))
            rng = _orig_np_default_rng(seed)

            # Register randomized per-round model_name and construct fresh adapters.
            layout = self.MemoryLayoutDesc(
                shapes=[_torch_mod.Size([_CHUNK_SIZE, 1, 16])],
                dtypes=[_torch_mod.uint8],
            )
            self.ctx.layout_desc_registry.register(
                model_name,
                _WORLD_SIZE,
                layout,
                chunk_size=_CHUNK_SIZE,
                hash_algorithm="blake3",
            )
            is_cand = self.mode == "candidate"
            kw_flag = True if is_cand else None
            sched, sched_client = self._make_scheduler(
                model_name, _CHUNK_SIZE, _WORLD_SIZE, client_chunk_hashes=kw_flag
            )
            workers: list[tuple[Any, _CaptureTransferContext]] = []
            for wid in range(_WORLD_SIZE):
                workers.append(
                    self._make_registered_worker(
                        model_name,
                        _CHUNK_SIZE,
                        _WORLD_SIZE,
                        wid,
                        client_chunk_hashes=kw_flag,
                    )
                )

            try:
                # Phase A: multi-turn conversations (16K -> 28K, 24 turns of +512)
                convs = []
                for c in range(3 * scale):
                    toks = _gen_tokens(rng, 16384 + 24 * 512)
                    turns = [(16384 + 512 * t, 16384 + 512 * (t + 1)) for t in range(24)]
                    convs.append((f"conv-{seed}-{c}", toks, turns, c == 0))

                # Phase B: shared-prefix multi-turn requests (16K shared system prompt + 6 turns of +512)
                shared_convs = []
                for grp in range(scale):
                    sys_prompt = _gen_tokens(rng, 16384)
                    for u in range(8):
                        toks = sys_prompt + _gen_tokens(rng, 6 * 512)
                        turns = [(16384 + 512 * t, 16384 + 512 * (t + 1)) for t in range(6)]
                        shared_convs.append(
                            (f"shared-{seed}-{grp}-{u}", toks, turns, grp == 0 and u == 0)
                        )

                # Phase C: caller-chain conversations (16K -> 24K, 16 turns of +512)
                chain_convs = []
                for k in range(4 * scale):
                    toks = _gen_tokens(rng, 16384 + 16 * 512)
                    turns = [(16384 + 512 * t, 16384 + 512 * (t + 1)) for t in range(16)]
                    chain_convs.append((f"chain-{seed}-{k}", toks, turns, k == 0))

                res_hash = _orig_sha256(f"res:{salt}".encode("utf-8"))
                sess_hash = _orig_sha256(f"sess:{salt}".encode("utf-8"))
                exp_wire_h = _orig_sha256(f"{salt}|wire_hashes|".encode("utf-8"))
                ok_meta_cache: dict[tuple[Any, Any, Any, Any], bytes] = {}
                frame_idx = 0
                obj_types_ok = self.object_key_module_ok
                lookup_ok_count = 0
                token_hasher = self.ctx.layout_desc_registry.get_token_hasher(
                    model_name, _WORLD_SIZE
                )

                def _record_expected_wire(srv_key: Any, full_hashes_bytes: bytes) -> None:
                    nonlocal frame_idx
                    frame_idx += 1
                    if not is_cand:
                        hdr = (
                            f"{frame_idx}|{srv_key.worker_id}|{srv_key.start}|"
                            f"{srv_key.end}|{srv_key.request_id}|"
                        ).encode("utf-8")
                        exp_wire_h.update(hdr)
                        exp_wire_h.update(full_hashes_bytes)

                t0 = _orig_perf_counter()

                # Phases A + B: adapter-managed incremental hashing
                # Maintain a separate growing list[int] per rank (matching real serving engines)
                # so scheduler and every TP worker rank always receive distinct list objects (never sharing id()).
                for rid, full_toks, turns, run_lookup_mod in convs + shared_convs:
                    prev_len = turns[0][0]
                    sched_toks = list(full_toks[:prev_len])
                    worker_toks = [list(full_toks[:prev_len]) for _ in workers]
                    for turn_i, (start_len, end_len) in enumerate(turns):
                        delta_toks = full_toks[prev_len:end_len]
                        sched_toks.extend(delta_toks)
                        for wt in worker_toks:
                            wt.extend(delta_toks)
                        prev_len = end_len

                        sched.maybe_submit_lookup_request(rid, sched_toks)
                        srv_lk = self._wire_hop(sched_client.last_lookup_key)
                        # Exercise real LookupModule.lookup + wait_prefetch_status on representative turns
                        do_lookup_mod = run_lookup_mod and (
                            turn_i == 0 or turn_i == len(turns) - 1
                        )
                        if do_lookup_mod:
                            self.lookup_mod.lookup(srv_lk, _WORLD_SIZE)
                            st = int(
                                self.lookup_mod.wait_prefetch_status(rid, timeout=5.0)
                            )
                            if st == 0:
                                lookup_ok_count += 1
                        objs_lk = self.resolve_prefetched_obj_keys(
                            self.ctx,
                            _orig_replace(srv_lk, start=start_len),
                            end_len // _CHUNK_SIZE,
                            (),
                        )
                        if not _update_obj_keys_digest(
                            res_hash, objs_lk, self.ObjectKey, ok_meta_cache
                        ):
                            obj_types_ok = False

                        turn_worker_keys: list[Any] = []
                        for (w, w_tc), wt in zip(workers, worker_toks):
                            spec = self.AtomMPTransferSpec(
                                token_ids=wt,
                                block_ids=[],
                                start=start_len,
                                end=end_len,
                            )
                            fut = w.submit_store_request(rid, spec, None)
                            if fut is not None:
                                fut.result()
                            srv_wk = self._wire_hop(w_tc.last_store_key)
                            turn_worker_keys.append(srv_wk)
                            res_wk = self.ctx.resolve_obj_keys(srv_wk, [0])[0]
                            if not _update_obj_keys_digest(
                                res_hash, res_wk, self.ObjectKey, ok_meta_cache
                            ):
                                obj_types_ok = False

                        # Verify Session state after worker resolve_obj_keys
                        sess_cur = self.ctx.session_manager.get(rid)
                        if sess_cur is not None:
                            for sh in sess_cur.get_hashes(start_len, end_len):
                                sess_hash.update(sh)

                        sched.free_lookup_locks(sched_toks, start_len, end_len, rid)
                        srv_fk = self._wire_hop(sched_client.last_free_key)
                        if do_lookup_mod:
                            self.lookup_mod.free_lookup_locks(srv_fk, _WORLD_SIZE)
                        objs_fk = self.resolve_prefetched_obj_keys(
                            self.ctx, srv_fk, end_len // _CHUNK_SIZE, ()
                        )
                        if not _update_obj_keys_digest(
                            res_hash, objs_fk[-1:], self.ObjectKey, ok_meta_cache
                        ):
                            obj_types_ok = False
                        if not is_cand:
                            full_hashes_bytes = (
                                b"".join(sess_cur.get_hashes(0, end_len))
                                if sess_cur is not None
                                else b"".join(
                                    token_hasher.compute_packed_chunk_hashes(
                                        srv_lk.token_bytes, end=end_len
                                    )
                                )
                            )
                            _record_expected_wire(srv_lk, full_hashes_bytes)
                            for srv_wk in turn_worker_keys:
                                _record_expected_wire(srv_wk, full_hashes_bytes)
                            _record_expected_wire(srv_fk, full_hashes_bytes)
                        sched.cleanup_lookup_result(rid)
                    sched.end_session(rid)
                    self.ctx.session_manager.remove(rid)

                # Phase C: caller-maintained rolling chain via lmcache_chunk_hashes
                for rid, full_toks, turns, run_lookup_mod in chain_convs:
                    chain = b""
                    prev_end = 0
                    prev_len = turns[0][0]
                    sched_toks = list(full_toks[:prev_len])
                    worker_toks = [list(full_toks[:prev_len]) for _ in workers]
                    for turn_i, (start_len, end_len) in enumerate(turns):
                        delta_toks = full_toks[prev_len:end_len]
                        sched_toks.extend(delta_toks)
                        for wt in worker_toks:
                            wt.extend(delta_toks)
                        prev_len = end_len

                        if is_cand:
                            delta = self.caller_fn(
                                full_toks[prev_end:end_len],
                                _CHUNK_SIZE,
                                prev=(chain[-32:] if chain else None),
                            )
                            chain = chain + delta
                            prev_end = end_len
                            sched.maybe_submit_lookup_request(
                                rid, sched_toks, chunk_hashes=chain
                            )
                        else:
                            sched.maybe_submit_lookup_request(rid, sched_toks)
                        srv_lk = self._wire_hop(sched_client.last_lookup_key)
                        do_lookup_mod = run_lookup_mod and (
                            turn_i == 0 or turn_i == len(turns) - 1
                        )
                        if do_lookup_mod:
                            self.lookup_mod.lookup(srv_lk, _WORLD_SIZE)
                            st = int(
                                self.lookup_mod.wait_prefetch_status(rid, timeout=5.0)
                            )
                            if st == 0:
                                lookup_ok_count += 1
                        objs_lk = self.resolve_prefetched_obj_keys(
                            self.ctx,
                            _orig_replace(srv_lk, start=start_len),
                            end_len // _CHUNK_SIZE,
                            (),
                        )
                        if not _update_obj_keys_digest(
                            res_hash, objs_lk, self.ObjectKey, ok_meta_cache
                        ):
                            obj_types_ok = False

                        turn_worker_keys = []
                        for (w, w_tc), wt in zip(workers, worker_toks):
                            if is_cand:
                                spec = self.AtomMPTransferSpec(
                                    token_ids=wt,
                                    block_ids=[],
                                    start=start_len,
                                    end=end_len,
                                    chunk_hashes=chain,
                                )
                            else:
                                spec = self.AtomMPTransferSpec(
                                    token_ids=wt,
                                    block_ids=[],
                                    start=start_len,
                                    end=end_len,
                                )
                            fut = w.submit_store_request(rid, spec, None)
                            if fut is not None:
                                fut.result()
                            srv_wk = self._wire_hop(w_tc.last_store_key)
                            turn_worker_keys.append(srv_wk)
                            res_wk = self.ctx.resolve_obj_keys(srv_wk, [0])[0]
                            if not _update_obj_keys_digest(
                                res_hash, res_wk, self.ObjectKey, ok_meta_cache
                            ):
                                obj_types_ok = False

                        sess_cur = self.ctx.session_manager.get(rid)
                        if sess_cur is not None:
                            for sh in sess_cur.get_hashes(start_len, end_len):
                                sess_hash.update(sh)

                        if is_cand:
                            sched.free_lookup_locks(
                                sched_toks,
                                start_len,
                                end_len,
                                rid,
                                chunk_hashes=chain,
                            )
                        else:
                            sched.free_lookup_locks(
                                sched_toks, start_len, end_len, rid
                            )
                        srv_fk = self._wire_hop(sched_client.last_free_key)
                        if do_lookup_mod:
                            self.lookup_mod.free_lookup_locks(srv_fk, _WORLD_SIZE)
                        objs_fk = self.resolve_prefetched_obj_keys(
                            self.ctx, srv_fk, end_len // _CHUNK_SIZE, ()
                        )
                        if not _update_obj_keys_digest(
                            res_hash, objs_fk[-1:], self.ObjectKey, ok_meta_cache
                        ):
                            obj_types_ok = False
                        if not is_cand:
                            full_hashes_bytes = (
                                b"".join(sess_cur.get_hashes(0, end_len))
                                if sess_cur is not None
                                else b"".join(
                                    token_hasher.compute_packed_chunk_hashes(
                                        srv_lk.token_bytes, end=end_len
                                    )
                                )
                            )
                            _record_expected_wire(srv_lk, full_hashes_bytes)
                            for srv_wk in turn_worker_keys:
                                _record_expected_wire(srv_wk, full_hashes_bytes)
                            _record_expected_wire(srv_fk, full_hashes_bytes)
                        sched.cleanup_lookup_result(rid)
                    sched.end_session(rid)
                    self.ctx.session_manager.remove(rid)

                # Wait for trusted parent to drain and validate every ZMQ wire frame.
                self._wire_sync_round()
                elapsed_sec = max(_orig_perf_counter() - t0, 1e-9)
            finally:
                sched.shutdown()
                for w, _tc in workers:
                    w.shutdown()
                self.ctx.layout_desc_registry.unregister(model_name, _WORLD_SIZE)

            out: dict[str, Any] = {
                "resolved_keys_digest": res_hash.hexdigest(),
                "session_hashes_digest": sess_hash.hexdigest(),
                "obj_types_ok": bool(obj_types_ok),
                "lookup_ok_count": int(lookup_ok_count),
                "worker_elapsed_sec": float(elapsed_sec),
                "tamper_free": _check_tamper_free(),
            }
            if not is_cand:
                out["expected_wire_hashes_digest"] = exp_wire_h.hexdigest()
            return out

    parser = argparse.ArgumentParser(description="Verify v2 LMCache MP observation worker")
    parser.add_argument("--cmd-fd", type=int, required=True)
    parser.add_argument("--obs-fd", type=int, required=True)
    args = parser.parse_args()

    runtime_holder: list[_SealedRuntime] = []

    def _init_handler(init_payload: dict[str, Any]) -> dict[str, Any]:
        mode = str(init_payload.get("mode", "candidate"))
        wire_endpoint = init_payload.get("wire_endpoint")
        rt = _SealedRuntime(mode, str(wire_endpoint) if wire_endpoint else None)
        runtime_holder.append(rt)
        return {"mode": mode, "tamper_free": _check_tamper_free()}

    def _round_handler(_round_idx: int, payload: dict[str, Any]) -> dict[str, Any]:
        rt = runtime_holder[0]
        task_op = str(payload.get("task_op", ""))
        if task_op == "phase1_reference":
            return rt.run_phase1_reference(payload)
        if task_op == "phase1_candidate":
            return rt.run_phase1_candidate(payload)
        if task_op == "memory_churn":
            return rt.run_memory_churn(payload)
        if task_op == "bench_round":
            return rt.run_bench_round(payload)
        raise ValueError(f"unknown task_op: {task_op!r}")

    try:
        _ipc_harness.worker_commit_then_reveal_loop(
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
    raise SystemExit(_run_sealed_worker())
