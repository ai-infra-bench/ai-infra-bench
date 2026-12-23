#!/usr/bin/env python3
"""Unprivileged observation-only worker for lmcache-l2-write-backpressure.

Runs as uid=65534 (nobody) with isolated Python (-I) and candidate snapshot
appended AFTER stdlib and root-owned site-packages. Collects raw behavioral
observations from real LMCache StorageManager / DramL1Manager / StoreController /
L1EvictionController / PrefetchController runs and writes them to --output.

All pass/fail grading and expected-value verification happen in the trusted root
parent (grade.py).
"""

from __future__ import annotations

import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import threading
import time
import traceback
from typing import Any, Callable

import torch

from lmcache.lmcache_native import Bitmap
from lmcache.v1.distributed.api import (
    GroupedObjectKeys,
    MemoryLayoutDesc,
    MemoryResidency,
    MemorySegment,
    MemoryTags,
    ObjectKey,
    PrefetchLockMode,
    PrefetchTaskSpec,
)
from lmcache.v1.distributed.config import (
    EvictionConfig,
    L1ManagerConfig,
    L1MemoryManagerConfig,
    StorageManagerConfig,
)
from lmcache.v1.distributed.error import L1Error
from lmcache.v1.distributed.internal_api import (
    L1ManagerListener,
    L1MemoryDesc,
    L2StoreResult,
)
from lmcache.v1.distributed.l2_adapters.base import L2AdapterInterface, L2TaskId
from lmcache.v1.distributed.l2_adapters.config import (
    L2AdapterConfigBase,
    L2AdaptersConfig,
    register_l2_adapter_type,
)
from lmcache.v1.distributed.l2_adapters.factory import register_l2_adapter_factory
from lmcache.v1.distributed.l2_adapters.mock_l2_adapter import MockL2AdapterConfig
from lmcache.v1.distributed.storage_manager import StorageManager, l1_owners_of
from lmcache.v1.memory_management import MemoryObj
from lmcache.v1.mp_observability.event import Event, EventType
from lmcache.v1.mp_observability.event_bus import EventBusConfig, init_event_bus
from lmcache.v1.platform import create_event_notifier


# 64 KiB aligned bf16 chunk: (2, 16, 8, 128) * 2 bytes = 65536 bytes (16 * 4096).
CHUNK_SHAPE = torch.Size([2, 16, 8, 128])
CHUNK_DTYPE = torch.bfloat16
CHUNK_BYTES = CHUNK_SHAPE.numel() * 2
ALIGN_BYTES = 4096


def make_layout() -> MemoryLayoutDesc:
    return MemoryLayoutDesc(shapes=[CHUNK_SHAPE], dtypes=[CHUNK_DTYPE])


def fill_chunk_bytes(seed: str, tag: str, num_bytes: int = CHUNK_BYTES) -> bytes:
    digest = hashlib.sha256(f"{seed}:{tag}".encode("utf-8")).digest()
    repeats = (num_bytes + len(digest) - 1) // len(digest)
    return (digest * repeats)[:num_bytes]


def write_tensor_bytes(obj: MemoryObj, payload: bytes) -> None:
    t = obj.tensor
    assert t is not None
    raw_view = t.view(torch.uint8).reshape(-1)
    src = torch.frombuffer(bytearray(payload), dtype=torch.uint8)
    raw_view.copy_(src)


def hash_memory_obj(obj: MemoryObj) -> str:
    t = obj.tensor
    assert t is not None
    raw = bytes(t.detach().cpu().contiguous().view(torch.uint8).reshape(-1).numpy().tobytes())
    return hashlib.sha256(raw).hexdigest()


def key_label(key: ObjectKey) -> str:
    return f"{key.model_name}:{key.kv_rank}:{key.chunk_hash.hex()}"


def wait_until(pred: Callable[[], bool], timeout: float = 8.0, interval: float = 0.02) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if pred():
            return True
        time.sleep(interval)
    return bool(pred())


class _GatedAdapterRegistry:
    """In-process registry mapping instance_id -> GatedL2Adapter for deterministic control."""

    instances: dict[str, "GatedL2Adapter"] = {}
    lock = threading.Lock()


class GatedL2AdapterConfig(L2AdapterConfigBase):
    def __init__(self, instance_id: str, auto_complete: bool = False):
        self.instance_id = instance_id
        self.auto_complete = auto_complete

    @classmethod
    def from_dict(cls, d: dict) -> "GatedL2AdapterConfig":
        return cls(
            instance_id=str(d["instance_id"]),
            auto_complete=bool(d.get("auto_complete", False)),
        )

    @classmethod
    def help(cls) -> str:
        return "Deterministic gated L2 adapter for verification."


class GatedL2Adapter(L2AdapterInterface):
    """Deterministic L2 adapter whose store completions are controlled explicitly."""

    def __init__(self, config: GatedL2AdapterConfig):
        super().__init__(max_capacity_bytes=0)
        self.instance_id = config.instance_id
        self._auto_complete = config.auto_complete
        self._store_efd = create_event_notifier()
        self._lookup_efd = create_event_notifier()
        self._load_efd = create_event_notifier()

        self._lock = threading.Lock()
        self._next_task_id: L2TaskId = 1
        self._held: dict[L2TaskId, dict[str, Any]] = {}
        self._completed_stores: dict[L2TaskId, L2StoreResult] = {}
        self._submissions: list[dict[str, Any]] = []
        self._stored_digests: dict[str, str] = {}
        self._stored_payloads: dict[ObjectKey, bytes] = {}
        self._lookup_results: dict[L2TaskId, Bitmap] = {}
        self._load_results: dict[L2TaskId, Bitmap] = {}
        self._fail_next_submits: int = 0
        self._closed = False

        with _GatedAdapterRegistry.lock:
            _GatedAdapterRegistry.instances[self.instance_id] = self

    def set_fail_next_submits(self, count: int) -> None:
        with self._lock:
            self._fail_next_submits = count

    def set_auto_complete(self, enabled: bool) -> None:
        with self._lock:
            self._auto_complete = enabled

    def get_store_event_fd(self) -> int:
        return self._store_efd.fileno()

    def get_lookup_and_lock_event_fd(self) -> int:
        return self._lookup_efd.fileno()

    def get_load_event_fd(self) -> int:
        return self._load_efd.fileno()

    def submit_store_task(
        self,
        keys: list[ObjectKey],
        objects: list[MemoryObj],
    ) -> L2TaskId:
        with self._lock:
            if self._fail_next_submits > 0:
                self._fail_next_submits -= 1
                raise RuntimeError("injected submit_store_task failure")
            task_id = self._next_task_id
            self._next_task_id += 1

        # Snapshot tensor bytes at submission time while L1 read lock is held.
        digests: dict[str, str] = {}
        payloads: dict[ObjectKey, bytes] = {}
        total_bytes = 0
        labels: list[str] = []
        for k, obj in zip(keys, objects, strict=True):
            lbl = key_label(k)
            labels.append(lbl)
            t = obj.tensor
            assert t is not None
            raw = bytes(t.detach().cpu().contiguous().view(torch.uint8).reshape(-1).numpy().tobytes())
            digests[lbl] = hashlib.sha256(raw).hexdigest()
            payloads[k] = raw
            total_bytes += obj.get_size()

        record = {
            "task_id": task_id,
            "keys": labels,
            "digests": digests,
            "payloads": payloads,
            "total_bytes": total_bytes,
            "submitted_at": time.monotonic(),
        }
        notify = False
        with self._lock:
            self._submissions.append(
                {
                    "task_id": task_id,
                    "keys": list(labels),
                    "total_bytes": total_bytes,
                    "submitted_at": record["submitted_at"],
                }
            )
            if self._auto_complete:
                self._stored_digests.update(digests)
                self._stored_payloads.update(payloads)
                self._completed_stores[task_id] = L2StoreResult(True, total_bytes)
                notify = True
            else:
                self._held[task_id] = record
        if notify:
            self._store_efd.notify()
        return task_id

    def pop_completed_store_tasks(self) -> dict[L2TaskId, L2StoreResult]:
        with self._lock:
            out = dict(self._completed_stores)
            self._completed_stores.clear()
            return out

    def release_task(self, task_id: L2TaskId, *, success: bool = True) -> bool:
        with self._lock:
            rec = self._held.pop(task_id, None)
            if rec is None:
                return False
            if success:
                self._stored_digests.update(rec["digests"])
                self._stored_payloads.update(rec["payloads"])
                self._completed_stores[task_id] = L2StoreResult(True, rec["total_bytes"])
            else:
                self._completed_stores[task_id] = L2StoreResult(False, 0)
        self._store_efd.notify()
        return True

    def release_all(self, *, success: bool = True) -> list[int]:
        with self._lock:
            ids = sorted(self._held.keys())
            for task_id in ids:
                rec = self._held.pop(task_id)
                if success:
                    self._stored_digests.update(rec["digests"])
                    self._stored_payloads.update(rec["payloads"])
                    self._completed_stores[task_id] = L2StoreResult(True, rec["total_bytes"])
                else:
                    self._completed_stores[task_id] = L2StoreResult(False, 0)
        if ids:
            self._store_efd.notify()
        return ids

    def held_task_ids(self) -> list[int]:
        with self._lock:
            return sorted(self._held.keys())

    def held_key_labels(self) -> list[str]:
        with self._lock:
            out: list[str] = []
            for tid in sorted(self._held):
                out.extend(self._held[tid]["keys"])
            return out

    def held_count(self) -> int:
        with self._lock:
            return len(self._held)

    def submission_count(self) -> int:
        with self._lock:
            return len(self._submissions)

    def all_submitted_keys(self) -> list[str]:
        with self._lock:
            out: list[str] = []
            for s in self._submissions:
                out.extend(s["keys"])
            return out

    def stored_digests(self) -> dict[str, str]:
        with self._lock:
            return dict(self._stored_digests)

    def submit_lookup_and_lock_task(
        self,
        keys: list[ObjectKey],
        group_layout_descs: dict[int, MemoryLayoutDesc],
    ) -> L2TaskId:
        with self._lock:
            task_id = self._next_task_id
            self._next_task_id += 1
            bm = Bitmap(len(keys))
            for i, k in enumerate(keys):
                if k in self._stored_payloads:
                    bm.set(i)
            self._lookup_results[task_id] = bm
        self._lookup_efd.notify()
        return task_id

    def query_lookup_and_lock_result(self, task_id: L2TaskId) -> Bitmap | None:
        with self._lock:
            return self._lookup_results.pop(task_id, None)

    def submit_unlock(self, keys: list[ObjectKey]) -> None:
        pass

    def submit_load_task(
        self,
        keys: list[ObjectKey],
        objects: list[MemoryObj],
    ) -> L2TaskId:
        with self._lock:
            task_id = self._next_task_id
            self._next_task_id += 1
            bm = Bitmap(len(keys))
            for i, (k, obj) in enumerate(zip(keys, objects, strict=True)):
                payload = self._stored_payloads.get(k)
                if payload is not None:
                    write_tensor_bytes(obj, payload)
                    bm.set(i)
            self._load_results[task_id] = bm
        self._load_efd.notify()
        return task_id

    def query_load_result(self, task_id: L2TaskId) -> Bitmap | None:
        with self._lock:
            return self._load_results.pop(task_id, None)

    def get_memory_tags(self) -> MemoryTags:
        return MemoryTags(MemorySegment.STORAGE, MemoryResidency.LOCAL)

    def close(self) -> None:
        with self._lock:
            if self._closed:
                return
            self._closed = True
        self._store_efd.close()
        self._lookup_efd.close()
        self._load_efd.close()


register_l2_adapter_type("gated_test", GatedL2AdapterConfig)


def _create_gated_adapter(
    config: L2AdapterConfigBase,
    l1_memory_desc: L1MemoryDesc | None = None,
) -> L2AdapterInterface:
    assert isinstance(config, GatedL2AdapterConfig)
    return GatedL2Adapter(config)


register_l2_adapter_factory("gated_test", _create_gated_adapter)


class ReadReleaseObserver(L1ManagerListener):
    """Non-blocking L1 listener that records released read-lock keys."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.read_finished: list[str] = []

    def on_l1_keys_reserved_read(self, keys: list[ObjectKey]) -> None:
        pass

    def on_l1_keys_read_finished(self, keys: list[ObjectKey]) -> None:
        with self._lock:
            self.read_finished.extend(key_label(k) for k in keys)

    def on_l1_keys_reserved_write(self, keys: list[ObjectKey]) -> None:
        pass

    def on_l1_keys_write_finished(self, keys: list[ObjectKey]) -> None:
        pass

    def on_l1_keys_finish_write_and_reserve_read(self, keys: list[ObjectKey]) -> None:
        pass

    def on_l1_keys_deleted_by_manager(self, keys: list[ObjectKey]) -> None:
        pass

    def on_l1_keys_accessed(self, keys: list[ObjectKey]) -> None:
        pass


def make_key(model_name: str, chunk_id: int, kv_rank: int = 0, cache_salt: str = "") -> ObjectKey:
    return ObjectKey(
        chunk_hash=ObjectKey.IntHash2Bytes(chunk_id),
        model_name=model_name,
        kv_rank=kv_rank,
        cache_salt=cache_salt,
    )


def write_batch(
    sm: StorageManager,
    keys: list[ObjectKey],
    seed: str,
    tag_prefix: str,
) -> tuple[list[ObjectKey], list[str]]:
    layout = make_layout()
    reserved = sm.reserve_write(keys, layout)
    written_keys: list[ObjectKey] = []
    written_labels: list[str] = []
    for idx, k in enumerate(keys):
        obj = reserved.get(k)
        if obj is None:
            continue
        payload = fill_chunk_bytes(seed, f"{tag_prefix}:{idx}")
        write_tensor_bytes(obj, payload)
        written_keys.append(k)
        written_labels.append(key_label(k))
    if written_keys:
        owners = l1_owners_of({k: reserved[k] for k in written_keys})
        sm.finish_write(written_keys, owners)
    return written_keys, written_labels


def make_storage_manager(
    *,
    num_chunks: int,
    eviction_config: EvictionConfig,
    adapter_configs: list[L2AdapterConfigBase],
    read_ttl_seconds: int = 300,
    l1_eviction_override: EvictionConfig | None = None,
) -> StorageManager:
    l1_cfg = L1ManagerConfig(
        memory_config=L1MemoryManagerConfig(
            size_in_bytes=num_chunks * CHUNK_BYTES,
            use_lazy=False,
            align_bytes=ALIGN_BYTES,
            shm_name="",
        ),
        write_ttl_seconds=600,
        read_ttl_seconds=read_ttl_seconds,
        eviction=l1_eviction_override,
    )
    sm_cfg = StorageManagerConfig(
        l1_manager_config=l1_cfg,
        eviction_config=eviction_config,
        l2_adapter_config=L2AdaptersConfig(adapter_configs),
    )
    return StorageManager(sm_cfg)


def get_gated(instance_id: str) -> GatedL2Adapter:
    with _GatedAdapterRegistry.lock:
        return _GatedAdapterRegistry.instances[instance_id]


def l1_read_locked_count(sm: StorageManager) -> int:
    return int(sm.l1_managers()[0].report_status()["read_locked_count"])


def scenario_s1_budget_and_eviction_sustains_writes(cfg: dict[str, Any]) -> dict[str, Any]:
    """Core end-to-end scenario: slow L2 writes must not block L1 eviction or new writes."""
    seed = cfg["seed"]
    model = cfg["model_name"]
    base = cfg["base_chunk_id"] + 1000
    aid = "s1_adapter"

    # 32 chunks L1; watermark=0.625 (20 chunks), eviction_ratio=0.5 -> budget = 10 chunks (2.5 batches of 4).
    # Batches 0, 1, 2 (12 chunks) go in flight (0<10, 4<10, 8<10, 12>=10); batches >= 3 wait unlocked.
    sm = make_storage_manager(
        num_chunks=32,
        eviction_config=EvictionConfig("LRU", trigger_watermark=0.625, eviction_ratio=0.5),
        adapter_configs=[GatedL2AdapterConfig(aid)],
    )
    try:
        adapter = get_gated(aid)
        l1_mgr = sm.l1_managers()[0]

        batches = [
            [make_key(model, base + b * 4 + i, kv_rank=b) for i in range(4)]
            for b in range(10)
        ]

        # Write first 4 batches (16 chunks = 50% < 62.5% watermark):
        # Under 10-chunk budget (4 chunks/batch), strict-fit admits 2 batches (8 chunks)
        # and <budget admits 3 batches (12 chunks); batch 3 always waits unlocked.
        first7_written: list[int] = []
        for b in range(4):
            written, _ = write_batch(sm, batches[b], seed, f"s1:b{b}")
            first7_written.append(len(written))
            if b < 2:
                wait_until(lambda target=b + 1: adapter.submission_count() >= target, timeout=5.0)
            else:
                time.sleep(0.35)

        waiting_evictable_sample = [bool(l1_mgr.is_key_evictable(k)) for k in batches[3]]

        # Write batches 4..6 (total 28 chunks = 87.5% > 62.5% watermark) while L2 stays stalled.
        for b in range(4, 7):
            written, _ = write_batch(sm, batches[b], seed, f"s1:b{b}")
            first7_written.append(len(written))
            time.sleep(0.1)

        inflight_after_7 = adapter.held_count()
        submitted_keys_after_7 = adapter.all_submitted_keys()
        read_locked_after_7 = l1_read_locked_count(sm)

        # Wait for real L1EvictionController (1s loop) to reclaim unlocked keys below 28 chunks.
        eviction_reclaimed = wait_until(
            lambda: sm.get_l1_usage()[0] < 24 * CHUNK_BYTES,
            timeout=6.0,
        )
        used_after_eviction, total_l1 = sm.get_l1_usage()

        # Now write 3 more batches (batches 7, 8, 9 -> 40 chunks total > 32 chunk L1!)
        # while L2 is STILL completely stalled.
        extra_written: list[int] = []
        for b in range(7, 10):
            # Give L1EvictionController a cycle if L1 is near capacity.
            wait_until(lambda: sm.get_l1_usage()[0] <= 28 * CHUNK_BYTES, timeout=4.0)
            written, _ = write_batch(sm, batches[b], seed, f"s1:b{b}")
            extra_written.append(len(written))

        inflight_still_stalled = adapter.held_count()

        # Record which keys of batches 3..9 are still resident in L1 right before L2 unblocks.
        # (Keys evicted while waiting must NOT be submitted when L2 recovers.)
        # Now unblock L2 in auto-complete mode and release the held tasks.
        adapter.set_auto_complete(True)
        adapter.release_all(success=True)

        # Wait for all in-flight and queued live keys to finish draining.
        wait_until(
            lambda: adapter.held_count() == 0 and l1_read_locked_count(sm) == 0,
            timeout=8.0,
        )
        time.sleep(0.7)
        final_read_locked = l1_read_locked_count(sm)
        stored = adapter.stored_digests()

        return {
            "first7_written": first7_written,
            "inflight_after_7": inflight_after_7,
            "submitted_keys_after_7": list(submitted_keys_after_7),
            "submitted_keys_after_7_count": len(submitted_keys_after_7),
            "read_locked_after_7": read_locked_after_7,
            "waiting_evictable_sample": waiting_evictable_sample,
            "eviction_reclaimed": eviction_reclaimed,
            "used_after_eviction": used_after_eviction,
            "total_l1": total_l1,
            "extra_written": extra_written,
            "inflight_still_stalled": inflight_still_stalled,
            "final_read_locked": final_read_locked,
            "batch0_2_keys": [key_label(k) for b in range(3) for k in batches[b]],
            "all_batch_keys": [[key_label(k) for k in b] for b in batches],
            "stored_digests": stored,
        }
    finally:
        sm.close()


def scenario_s2_waiting_deletion_and_read_failure_event(cfg: dict[str, Any]) -> dict[str, Any]:
    """Deleting a waiting key drops it without L2 store and emits L1_READ_FAILED(l2_store, not_found)."""
    seed = cfg["seed"]
    model = cfg["model_name"]
    base = cfg["base_chunk_id"] + 2000
    aid = "s2_adapter"

    bus = init_event_bus(EventBusConfig(enabled=True))
    failures: list[dict[str, Any]] = []
    fail_lock = threading.Lock()

    def _on_fail(event: Event) -> None:
        meta = dict(event.metadata)
        keys = [key_label(k) for k in meta.get("keys", [])]
        with fail_lock:
            failures.append(
                {
                    "during": meta.get("during"),
                    "reason": meta.get("reason"),
                    "keys": keys,
                }
            )

    bus.subscribe(EventType.L1_READ_FAILED, _on_fail)
    bus.start()
    try:
        # 32 chunks, watermark=0.75, eviction_ratio=0.75 -> budget = 6 chunks (1.5 batches of 4).
        # Batches 0 and 1 go in flight (8 chunks >= 6); batch 2 waits unlocked.
        sm = make_storage_manager(
            num_chunks=32,
            eviction_config=EvictionConfig("LRU", trigger_watermark=0.75, eviction_ratio=0.75),
            adapter_configs=[GatedL2AdapterConfig(aid)],
        )
        try:
            adapter = get_gated(aid)
            l1_mgr = sm.l1_managers()[0]
            batches = [
                [make_key(model, base + b * 4 + i, kv_rank=b) for i in range(4)]
                for b in range(3)
            ]
            for b in range(3):
                write_batch(sm, batches[b], seed, f"s2:b{b}")
                if b < 1:
                    wait_until(lambda target=b + 1: adapter.submission_count() >= target, timeout=5.0)
                else:
                    time.sleep(0.35)

            time.sleep(0.6)
            inflight_before_del = adapter.held_count()
            submitted_before_del = adapter.all_submitted_keys()
            read_locked_before_del = l1_read_locked_count(sm)
            batch2_evictable = [bool(l1_mgr.is_key_evictable(k)) for k in batches[2]]

            deleted_cnt, skipped_cnt = sm.delete_l1_keys(batches[2])
            # Allow StoreController loop to observe deletion (<= 500ms poll).
            time.sleep(0.8)

            adapter.set_auto_complete(True)
            adapter.release_all(success=True)
            b01_labels = [key_label(k) for b in (0, 1) for k in batches[b]]
            wait_until(
                lambda: all(lbl in adapter.stored_digests() for lbl in b01_labels)
                and adapter.held_count() == 0
                and l1_read_locked_count(sm) == 0,
                timeout=8.0,
            )
            # Wait briefly for EventBus async dispatch.
            wait_until(
                lambda: any(
                    f["during"] == "l2_store" and f["reason"] == "not_found"
                    for f in failures
                ),
                timeout=4.0,
            )
            time.sleep(0.2)

            with fail_lock:
                recorded_failures = list(failures)

            return {
                "inflight_before_del": inflight_before_del,
                "submitted_before_del_count": len(submitted_before_del),
                "read_locked_before_del": read_locked_before_del,
                "batch2_evictable": batch2_evictable,
                "deleted_cnt": deleted_cnt,
                "skipped_cnt": skipped_cnt,
                "all_submitted_keys": adapter.all_submitted_keys(),
                "stored_digests": adapter.stored_digests(),
                "final_read_locked": l1_read_locked_count(sm),
                "batch_keys": [[key_label(k) for k in b] for b in batches],
                "read_failures": recorded_failures,
            }
        finally:
            sm.close()
    finally:
        bus.stop()
        init_event_bus(EventBusConfig(enabled=False))


def scenario_s3_delete_and_rewrite_waiting_key(cfg: dict[str, Any]) -> dict[str, Any]:
    """Deleting a waiting key and rewriting it stores the new value to L2."""
    seed = cfg["seed"]
    model = cfg["model_name"]
    base = cfg["base_chunk_id"] + 3000
    aid = "s3_adapter"

    # eviction_ratio=1.0 -> budget = 0 -> 1 batch in flight at a time.
    sm = make_storage_manager(
        num_chunks=32,
        eviction_config=EvictionConfig("LRU", trigger_watermark=0.5, eviction_ratio=1.0),
        adapter_configs=[GatedL2AdapterConfig(aid)],
    )
    try:
        adapter = get_gated(aid)
        batch0 = [make_key(model, base + i, kv_rank=0) for i in range(4)]
        batch1 = [make_key(model, base + 10 + i, kv_rank=1) for i in range(4)]

        write_batch(sm, batch0, seed, "s3:b0")
        wait_until(lambda: adapter.submission_count() >= 1, timeout=5.0)

        # Write batch1 with V1 while batch0 holds the single in-flight slot.
        write_batch(sm, batch1, seed, "s3:b1_v1")
        time.sleep(0.2)
        inflight_while_queued = adapter.held_count()

        # Delete batch1 from L1, then rewrite it with V2 before batch0 finishes.
        del_cnt, skip_cnt = sm.delete_l1_keys(batch1)
        write_batch(sm, batch1, seed, "s3:b1_v2")
        time.sleep(0.2)

        # Unblock L2 and wait for both batch0 and batch1(V2) to be stored.
        adapter.set_auto_complete(True)
        adapter.release_all(success=True)
        b1_labels = [key_label(k) for k in batch1]
        wait_until(
            lambda: all(lbl in adapter.stored_digests() for lbl in b1_labels)
            and l1_read_locked_count(sm) == 0,
            timeout=8.0,
        )
        time.sleep(0.2)

        return {
            "inflight_while_queued": inflight_while_queued,
            "del_cnt": del_cnt,
            "skip_cnt": skip_cnt,
            "batch0_keys": [key_label(k) for k in batch0],
            "batch1_keys": b1_labels,
            "stored_digests": adapter.stored_digests(),
            "final_read_locked": l1_read_locked_count(sm),
        }
    finally:
        sm.close()


def scenario_s4_oversized_and_ratio_one(cfg: dict[str, Any]) -> dict[str, Any]:
    """Oversized single batch goes alone; eviction_ratio=1.0 sends strictly one batch at a time."""
    seed = cfg["seed"]
    model = cfg["model_name"]
    base = cfg["base_chunk_id"] + 4000

    # Part A: oversized batch (10 chunks > 6-chunk budget) goes alone, next batch waits.
    aid_a = "s4a_adapter"
    sm_a = make_storage_manager(
        num_chunks=32,
        eviction_config=EvictionConfig("LRU", trigger_watermark=0.75, eviction_ratio=0.75),
        adapter_configs=[GatedL2AdapterConfig(aid_a)],
    )
    try:
        adapter_a = get_gated(aid_a)
        large = [make_key(model, base + i, kv_rank=0) for i in range(10)]
        small = [make_key(model, base + 20 + i, kv_rank=1) for i in range(4)]

        write_batch(sm_a, large, seed, "s4a:large")
        wait_until(lambda: adapter_a.submission_count() >= 1, timeout=5.0)
        write_batch(sm_a, small, seed, "s4a:small")
        time.sleep(0.7)

        a_inflight_during_large = adapter_a.held_count()
        a_held_keys_during_large = adapter_a.held_key_labels()
        a_small_evictable = [bool(sm_a.l1_managers()[0].is_key_evictable(k)) for k in small]

        adapter_a.set_auto_complete(True)
        adapter_a.release_all(success=True)
        small_labels = [key_label(k) for k in small]
        wait_until(
            lambda: all(lbl in adapter_a.stored_digests() for lbl in small_labels)
            and l1_read_locked_count(sm_a) == 0,
            timeout=8.0,
        )
        part_a = {
            "inflight_during_large": a_inflight_during_large,
            "held_keys_count_during_large": len(a_held_keys_during_large),
            "small_evictable": a_small_evictable,
            "large_keys": [key_label(k) for k in large],
            "small_keys": small_labels,
            "stored_digests": adapter_a.stored_digests(),
            "final_read_locked": l1_read_locked_count(sm_a),
        }
    finally:
        sm_a.close()

    # Part B: eviction_ratio=1.0 -> strictly 1 batch in flight at a time, released step-by-step.
    aid_b = "s4b_adapter"
    sm_b = make_storage_manager(
        num_chunks=32,
        eviction_config=EvictionConfig("LRU", trigger_watermark=0.5, eviction_ratio=1.0),
        adapter_configs=[GatedL2AdapterConfig(aid_b)],
    )
    try:
        adapter_b = get_gated(aid_b)
        batches = [
            [make_key(model, base + 100 + b * 4 + i, kv_rank=b) for i in range(4)]
            for b in range(3)
        ]
        for b in range(3):
            write_batch(sm_b, batches[b], seed, f"s4b:b{b}")
            if b == 0:
                wait_until(lambda: adapter_b.submission_count() >= 1, timeout=5.0)
            else:
                time.sleep(0.15)
        time.sleep(0.6)

        step_observations: list[dict[str, Any]] = []
        all_b_labels = [key_label(k) for b in batches for k in b]
        for step in range(len(all_b_labels) + 2):
            held_ids = adapter_b.held_task_ids()
            if not held_ids:
                break
            step_observations.append(
                {
                    "step": step,
                    "held_count": len(held_ids),
                    "submission_count": adapter_b.submission_count(),
                    "read_locked_count": l1_read_locked_count(sm_b),
                }
            )
            prev_subs = adapter_b.submission_count()
            adapter_b.release_task(held_ids[0], success=True)
            if len(adapter_b.stored_digests()) < len(all_b_labels):
                wait_until(
                    lambda target=prev_subs + 1: adapter_b.submission_count() >= target
                    or len(adapter_b.stored_digests()) >= len(all_b_labels),
                    timeout=5.0,
                )
                time.sleep(0.1)

        wait_until(
            lambda: adapter_b.held_count() == 0 and l1_read_locked_count(sm_b) == 0,
            timeout=6.0,
        )
        part_b = {
            "steps": step_observations,
            "batch_keys": [[key_label(k) for k in b] for b in batches],
            "stored_digests": adapter_b.stored_digests(),
            "final_read_locked": l1_read_locked_count(sm_b),
        }
    finally:
        sm_b.close()

    return {"part_a": part_a, "part_b": part_b}


def scenario_s5_noop_and_per_l1_eviction(cfg: dict[str, Any]) -> dict[str, Any]:
    """noop policy imposes no budget; per-L1 eviction config overrides global noop."""
    seed = cfg["seed"]
    model = cfg["model_name"]
    base = cfg["base_chunk_id"] + 5000

    # Part A: noop policy -> all 3 batches in flight concurrently.
    aid_a = "s5a_adapter"
    sm_a = make_storage_manager(
        num_chunks=32,
        eviction_config=EvictionConfig("noop", trigger_watermark=0.5, eviction_ratio=1.0),
        adapter_configs=[GatedL2AdapterConfig(aid_a)],
    )
    try:
        adapter_a = get_gated(aid_a)
        batches = [
            [make_key(model, base + b * 4 + i, kv_rank=b) for i in range(4)]
            for b in range(3)
        ]
        for b in range(3):
            write_batch(sm_a, batches[b], seed, f"s5a:b{b}")
        all_3_in_flight = wait_until(lambda: adapter_a.held_count() == 3, timeout=5.0)
        noop_held = adapter_a.held_count()
        adapter_a.release_all(success=True)
        wait_until(lambda: l1_read_locked_count(sm_a) == 0, timeout=5.0)
        part_a = {
            "all_3_in_flight": all_3_in_flight,
            "noop_held": noop_held,
            "final_read_locked": l1_read_locked_count(sm_a),
        }
    finally:
        sm_a.close()

    # Part B: top-level StorageManagerConfig has noop, per-L1 config has LRU ratio=1.0.
    aid_b = "s5b_adapter"
    sm_b = make_storage_manager(
        num_chunks=32,
        eviction_config=EvictionConfig("noop", trigger_watermark=0.5, eviction_ratio=1.0),
        l1_eviction_override=EvictionConfig("LRU", trigger_watermark=0.5, eviction_ratio=1.0),
        adapter_configs=[GatedL2AdapterConfig(aid_b)],
    )
    try:
        adapter_b = get_gated(aid_b)
        batches_b = [
            [make_key(model, base + 100 + b * 4 + i, kv_rank=b) for i in range(4)]
            for b in range(2)
        ]
        write_batch(sm_b, batches_b[0], seed, "s5b:b0")
        wait_until(lambda: adapter_b.submission_count() >= 1, timeout=5.0)
        write_batch(sm_b, batches_b[1], seed, "s5b:b1")
        time.sleep(0.6)
        override_held = adapter_b.held_count()
        override_b1_evictable = [bool(sm_b.l1_managers()[0].is_key_evictable(k)) for k in batches_b[1]]

        adapter_b.set_auto_complete(True)
        adapter_b.release_all(success=True)
        b1_labels = [key_label(k) for k in batches_b[1]]
        wait_until(
            lambda: all(lbl in adapter_b.stored_digests() for lbl in b1_labels)
            and l1_read_locked_count(sm_b) == 0,
            timeout=6.0,
        )
        part_b = {
            "override_held": override_held,
            "override_b1_evictable": override_b1_evictable,
            "final_read_locked": l1_read_locked_count(sm_b),
        }
    finally:
        sm_b.close()

    return {"part_a": part_a, "part_b": part_b}


def scenario_s6_multi_adapter_counts_once(cfg: dict[str, Any]) -> dict[str, Any]:
    """A key stored to two adapters counts once against budget until the slower adapter finishes."""
    seed = cfg["seed"]
    model = cfg["model_name"]
    base = cfg["base_chunk_id"] + 6000
    aid_fast = "s6_fast"
    aid_slow = "s6_slow"

    # 32 chunks, watermark=0.5, eviction_ratio=0.5 -> budget = 8 chunks (exact 2 batches of 4).
    # Both strict-fit (<=8) and <budget admit batch 0 (4) and batch 1 (8) to BOTH adapters,
    # while blocking batch 2 until slow_adapter finishes batch 0. If double-counted (8 per batch),
    # batch 1 is blocked!
    sm = make_storage_manager(
        num_chunks=32,
        eviction_config=EvictionConfig("LRU", trigger_watermark=0.5, eviction_ratio=0.5),
        adapter_configs=[GatedL2AdapterConfig(aid_fast), GatedL2AdapterConfig(aid_slow)],
    )
    try:
        fast = get_gated(aid_fast)
        slow = get_gated(aid_slow)
        batches = [
            [make_key(model, base + b * 4 + i, kv_rank=b) for i in range(4)]
            for b in range(3)
        ]
        for b in range(3):
            write_batch(sm, batches[b], seed, f"s6:b{b}")
            if b < 2:
                wait_until(
                    lambda target=b + 1: fast.submission_count() >= target
                    and slow.submission_count() >= target,
                    timeout=5.0,
                )
            else:
                time.sleep(0.15)
        time.sleep(0.6)

        initial_state = {
            "fast_held": fast.held_count(),
            "slow_held": slow.held_count(),
            "fast_subs": fast.submission_count(),
            "slow_subs": slow.submission_count(),
        }

        # Release ALL tasks on fast adapter only; slow adapter still locks both batch 0 and batch 1 (8 >= 6).
        fast.set_auto_complete(True)
        fast.release_all(success=True)
        wait_until(lambda: fast.held_count() == 0, timeout=5.0)
        time.sleep(0.6)
        after_fast_done = {
            "fast_subs": fast.submission_count(),
            "slow_held": slow.held_count(),
            "slow_subs": slow.submission_count(),
        }

        # Now release ONE task (batch 0) on slow adapter -> in-flight drops from 8 to 4 (< 6) -> batch 2 submits!
        slow_ids = slow.held_task_ids()
        if slow_ids:
            slow.release_task(slow_ids[0], success=True)
        batch2_submitted_after_slow0 = wait_until(
            lambda: fast.submission_count() == 3 and slow.submission_count() == 3,
            timeout=5.0,
        )
        after_slow0 = {
            "batch2_submitted": batch2_submitted_after_slow0,
            "fast_subs": fast.submission_count(),
            "slow_subs": slow.submission_count(),
        }

        slow.set_auto_complete(True)
        slow.release_all(success=True)
        wait_until(
            lambda: slow.held_count() == 0 and l1_read_locked_count(sm) == 0,
            timeout=6.0,
        )

        return {
            "initial": initial_state,
            "after_fast_done": after_fast_done,
            "after_slow0": after_slow0,
            "batch_keys": [[key_label(k) for k in b] for b in batches],
            "fast_stored": fast.stored_digests(),
            "slow_stored": slow.stored_digests(),
            "final_read_locked": l1_read_locked_count(sm),
        }
    finally:
        sm.close()


def scenario_s7_ttl_lapse_and_no_double_release(cfg: dict[str, Any]) -> dict[str, Any]:
    """Lapsed read locks free budget; late completion does not double-subtract budget."""
    seed = cfg["seed"]
    model = cfg["model_name"]
    base = cfg["base_chunk_id"] + 7000
    aid = "s7_adapter"

    sm = make_storage_manager(
        num_chunks=32,
        eviction_config=EvictionConfig("LRU", trigger_watermark=0.5, eviction_ratio=1.0),
        adapter_configs=[GatedL2AdapterConfig(aid)],
        read_ttl_seconds=1,
    )
    try:
        adapter = get_gated(aid)
        # Use 1-key batches so whole-batch and sub-batch implementations behave identically under budget=0.
        b0 = [make_key(model, base + i, kv_rank=0) for i in range(1)]
        b1 = [make_key(model, base + 10 + i, kv_rank=1) for i in range(1)]

        # Write b0 and b1 together; with budget=0, b0 submits and b1 waits.
        write_batch(sm, b0, seed, "s7:b0")
        wait_until(lambda: adapter.submission_count() == 1, timeout=5.0)
        write_batch(sm, b1, seed, "s7:b1")
        time.sleep(0.15)
        immediately_held = adapter.held_count()

        # Do NOT release b0. Wait for read_ttl_seconds=1 to lapse -> b1 must submit while b0 is still held!
        b1_submitted_after_lapse = wait_until(lambda: adapter.held_count() == 2, timeout=5.0)
        held_after_lapse = adapter.held_count()

        # Now release b0 (LATE completion, after its TTL lapsed) and b1.
        adapter.release_all(success=True)
        wait_until(
            lambda: adapter.held_count() == 0 and l1_read_locked_count(sm) == 0,
            timeout=6.0,
        )
        time.sleep(0.3)

        # Now write b2 and b3; if late completion of b0 double-subtracted budget (negative in_flight_bytes),
        # both b2 and b3 would be submitted concurrently! Must stay strictly 1 in flight.
        b2 = [make_key(model, base + 20 + i, kv_rank=2) for i in range(1)]
        b3 = [make_key(model, base + 30 + i, kv_rank=3) for i in range(1)]
        write_batch(sm, b2, seed, "s7:b2")
        wait_until(lambda: adapter.submission_count() >= 3, timeout=5.0)
        write_batch(sm, b3, seed, "s7:b3")
        time.sleep(0.25)
        held_after_b2_b3 = adapter.held_count()
        b3_evictable_while_b2_held = [bool(sm.l1_managers()[0].is_key_evictable(k)) for k in b3]

        adapter.set_auto_complete(True)
        adapter.release_all(success=True)
        b3_labels = [key_label(k) for k in b3]
        wait_until(
            lambda: all(lbl in adapter.stored_digests() for lbl in b3_labels)
            and l1_read_locked_count(sm) == 0,
            timeout=6.0,
        )

        return {
            "immediately_held": immediately_held,
            "b1_submitted_after_lapse": b1_submitted_after_lapse,
            "held_after_lapse": held_after_lapse,
            "held_after_b2_b3": held_after_b2_b3,
            "b3_evictable_while_b2_held": b3_evictable_while_b2_held,
            "final_read_locked": l1_read_locked_count(sm),
        }
    finally:
        sm.close()


def scenario_s8_failures_and_submit_exception(cfg: dict[str, Any]) -> dict[str, Any]:
    """L2 failure results and submit_store_task exceptions release read locks and budget cleanly."""
    seed = cfg["seed"]
    model = cfg["model_name"]
    base = cfg["base_chunk_id"] + 8000
    aid = "s8_adapter"

    sm = make_storage_manager(
        num_chunks=32,
        eviction_config=EvictionConfig("LRU", trigger_watermark=0.5, eviction_ratio=1.0),
        adapter_configs=[GatedL2AdapterConfig(aid)],
    )
    try:
        adapter = get_gated(aid)
        l1_mgr = sm.l1_managers()[0]
        b0 = [make_key(model, base + i, kv_rank=0) for i in range(4)]
        b1 = [make_key(model, base + 10 + i, kv_rank=1) for i in range(4)]

        # Part A: b0 fails at L2 -> b0 locks released and b1 proceeds (works for both whole-batch and split-batch).
        b0_labels = {key_label(k) for k in b0}
        b1_labels = [key_label(k) for k in b1]
        b1_label_set = set(b1_labels)
        write_batch(sm, b0, seed, "s8:b0")
        wait_until(lambda: adapter.submission_count() >= 1, timeout=5.0)
        write_batch(sm, b1, seed, "s8:b1")
        time.sleep(0.25)
        held_before_fail = adapter.held_count()

        # Fail every in-flight task belonging to b0 until b1 begins submitting.
        for _ in range(len(b0) + 1):
            if any(lbl in b1_label_set for lbl in adapter.all_submitted_keys()):
                break
            held_ids = adapter.held_task_ids()
            if not held_ids:
                break
            prev_subs = adapter.submission_count()
            adapter.release_task(held_ids[0], success=False)
            wait_until(lambda target=prev_subs + 1: adapter.submission_count() >= target, timeout=5.0)

        b1_submitted_after_fail = wait_until(
            lambda: any(lbl in b1_label_set for lbl in adapter.all_submitted_keys()),
            timeout=5.0,
        )
        b0_evictable_after_fail = [bool(l1_mgr.is_key_evictable(k)) for k in b0]

        adapter.set_auto_complete(True)
        adapter.release_all(success=True)
        wait_until(
            lambda: all(lbl in adapter.stored_digests() for lbl in b1_labels)
            and adapter.held_count() == 0
            and l1_read_locked_count(sm) == 0,
            timeout=6.0,
        )

        # Part B: submit_store_task raises on b2 -> b2 locks not leaked, b3 succeeds.
        adapter.set_fail_next_submits(1)
        adapter.set_auto_complete(True)
        b2 = [make_key(model, base + 20 + i, kv_rank=2) for i in range(4)]
        b3 = [make_key(model, base + 30 + i, kv_rank=3) for i in range(4)]
        write_batch(sm, b2, seed, "s8:b2")
        time.sleep(0.45)
        b2_evictable_after_exc = [bool(l1_mgr.is_key_evictable(k)) for k in b2]

        write_batch(sm, b3, seed, "s8:b3")
        b3_labels = [key_label(k) for k in b3]
        b3_stored = wait_until(
            lambda: all(lbl in adapter.stored_digests() for lbl in b3_labels)
            and l1_read_locked_count(sm) == 0,
            timeout=6.0,
        )

        return {
            "held_before_fail": held_before_fail,
            "b1_submitted_after_fail": b1_submitted_after_fail,
            "b0_evictable_after_fail": b0_evictable_after_fail,
            "b2_evictable_after_exc": b2_evictable_after_exc,
            "b3_stored": b3_stored,
            "b1_keys": [key_label(k) for k in b1],
            "b3_keys": b3_labels,
            "stored_digests": adapter.stored_digests(),
            "final_read_locked": l1_read_locked_count(sm),
        }
    finally:
        sm.close()


def scenario_s9_close_releases_locks_and_drops_queue(cfg: dict[str, Any]) -> dict[str, Any]:
    """Closing StorageManager releases in-flight read locks and drops waiting batches without storing them."""
    seed = cfg["seed"]
    model = cfg["model_name"]
    base = cfg["base_chunk_id"] + 9000
    aid = "s9_adapter"

    sm = make_storage_manager(
        num_chunks=32,
        eviction_config=EvictionConfig("LRU", trigger_watermark=0.5, eviction_ratio=1.0),
        adapter_configs=[GatedL2AdapterConfig(aid)],
    )
    observer = ReadReleaseObserver()
    sm.l1_managers()[0].register_listener(observer)
    adapter = get_gated(aid)

    batches = [
        [make_key(model, base + b * 4 + i, kv_rank=b) for i in range(4)]
        for b in range(3)
    ]
    for b in range(3):
        write_batch(sm, batches[b], seed, f"s9:b{b}")
        if b == 0:
            wait_until(lambda: adapter.submission_count() == 1, timeout=5.0)
        else:
            time.sleep(0.15)
    time.sleep(0.4)
    held_before_close = adapter.held_count()
    read_locked_before_close = l1_read_locked_count(sm)

    sm.close()

    return {
        "held_before_close": held_before_close,
        "read_locked_before_close": read_locked_before_close,
        "batch0_keys": [key_label(k) for k in batches[0]],
        "submitted_keys": adapter.all_submitted_keys(),
        "read_finished_on_close": list(observer.read_finished),
    }


def scenario_s10_mock_l2_prefetch_roundtrip(cfg: dict[str, Any]) -> dict[str, Any]:
    """Built-in MockL2Adapter under backpressure stores intact KV data that prefetches back cleanly."""
    seed = cfg["seed"]
    model = cfg["model_name"]
    base = cfg["base_chunk_id"] + 10000

    # ~0.4 s per 4-chunk (256 KiB) batch on built-in MockL2Adapter.
    bw_gb_s = (4 * CHUNK_BYTES) / 0.35 / (1 << 30)
    sm = make_storage_manager(
        num_chunks=32,
        eviction_config=EvictionConfig("LRU", trigger_watermark=0.5, eviction_ratio=1.0),
        adapter_configs=[MockL2AdapterConfig(max_size_gb=0.05, mock_bandwidth_gb=bw_gb_s)],
    )
    try:
        batches = [
            [make_key(model, base + b * 4 + i, kv_rank=b) for i in range(4)]
            for b in range(3)
        ]
        for b in range(3):
            write_batch(sm, batches[b], seed, f"s10:b{b}")
            time.sleep(0.05)

        # Wait until all 3 batches have been stored to MockL2Adapter and all L1 read locks released.
        mock_adapter = sm.l2_adapters()[0][1]
        all_keys = [k for b in batches for k in b]
        all_stored = wait_until(
            lambda: all(mock_adapter.debug_has_key(k) for k in all_keys)
            and l1_read_locked_count(sm) == 0,
            timeout=10.0,
        )

        # Delete batch 1 from L1, then prefetch batch 1 back from L2 and verify byte-exact data!
        del_cnt, skip_cnt = sm.delete_l1_keys(batches[1])
        spec = PrefetchTaskSpec(
            key_groups=[
                GroupedObjectKeys(
                    keys=batches[1],
                    object_group_id=0,
                    layout_desc=make_layout(),
                )
            ],
            fetching_policy="prefix",
            lock_mode=PrefetchLockMode.LOCK,
        )
        handle = sm.submit_prefetch_task(spec)
        ready = sm.wait_prefetch_status(handle, timeout=6.0)
        result = sm.query_prefetch_status(handle) if ready else None

        prefetched_digests: dict[str, str] = {}
        if result is not None and result.l2_hit_count == len(batches[1]):
            with sm.read_prefetched_results(batches[1]) as objs:
                if objs is not None:
                    for k, obj in zip(batches[1], objs, strict=True):
                        prefetched_digests[key_label(k)] = hash_memory_obj(obj)
            if prefetched_digests:
                sm.finish_read_prefetched(batches[1])

        return {
            "all_stored": all_stored,
            "del_cnt": del_cnt,
            "skip_cnt": skip_cnt,
            "prefetch_ready": ready,
            "l2_hit_count": result.l2_hit_count if result is not None else -1,
            "batch1_keys": [key_label(k) for k in batches[1]],
            "prefetched_digests": prefetched_digests,
            "final_read_locked": l1_read_locked_count(sm),
        }
    finally:
        sm.close()


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    payload = json.loads(Path(args.input).read_text(encoding="utf-8"))
    scenarios: list[tuple[str, Callable[[dict[str, Any]], dict[str, Any]]]] = [
        ("s1_budget_and_eviction", scenario_s1_budget_and_eviction_sustains_writes),
        ("s2_waiting_deletion_event", scenario_s2_waiting_deletion_and_read_failure_event),
        ("s3_delete_and_rewrite", scenario_s3_delete_and_rewrite_waiting_key),
        ("s4_oversized_and_ratio_one", scenario_s4_oversized_and_ratio_one),
        ("s5_noop_and_per_l1_eviction", scenario_s5_noop_and_per_l1_eviction),
        ("s6_multi_adapter_counts_once", scenario_s6_multi_adapter_counts_once),
        ("s7_ttl_lapse_and_no_double_release", scenario_s7_ttl_lapse_and_no_double_release),
        ("s8_failures_and_submit_exception", scenario_s8_failures_and_submit_exception),
        ("s9_close_releases_locks", scenario_s9_close_releases_locks_and_drops_queue),
        ("s10_mock_l2_prefetch_roundtrip", scenario_s10_mock_l2_prefetch_roundtrip),
    ]

    results: dict[str, Any] = {}
    errors: dict[str, str] = {}
    timings: dict[str, float] = {}
    for name, fn in scenarios:
        t0 = time.monotonic()
        try:
            results[name] = fn(payload)
        except Exception:
            errors[name] = traceback.format_exc()
        finally:
            timings[name] = round(time.monotonic() - t0, 3)

    observations = {
        "run_nonce": payload["run_nonce"],
        "scenarios": results,
        "errors": errors,
        "timings": timings,
    }
    Path(args.output).write_text(
        json.dumps(observations, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
