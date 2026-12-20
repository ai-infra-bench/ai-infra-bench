#!/usr/bin/env python3
"""Unprivileged observation-only worker for lmcache-p2p-peer-circuit-breaker.

Runs as uid=65534 (nobody) with isolated Python (-I) and candidate snapshot
appended AFTER stdlib and root-owned site-packages. Exercises real LMCache
P2PClient, PeerL2AdapterBase, P2PL2Adapter, BorrowingPeerL2AdapterBase,
P2PController, StorageManager, and loopback gRPC servers (127.0.0.1), writing
raw behavioral observations and KV tensor SHA-256 digests to --output.

All pass/fail grading and expected-value verification happen in the trusted
root parent (grade.py).
"""

from __future__ import annotations

import argparse
from concurrent import futures
import ctypes
import hashlib
import json
import os
from pathlib import Path
import select
import socket
import threading
import time
import traceback
from typing import Any, Callable

import grpc
import torch

from lmcache.v1.common.transfer_channel.api import (
    TransferChannelAddress,
    TransferChannelTransferResult,
)
from lmcache.v1.distributed.api import (
    GroupedObjectKeys,
    MemoryLayoutDesc,
    MemoryResidency,
    MemorySegment,
    MemoryTags,
    ObjectKey,
    PrefetchTaskSpec,
)
from lmcache.v1.distributed.config import (
    EvictionConfig,
    L1ManagerConfig,
    L1MemoryManagerConfig,
    StorageManagerConfig,
)
from lmcache.v1.distributed.internal_api import L1MemoryDesc
from lmcache.v1.distributed.l2_adapters.p2p_l2_adapter import (
    BorrowingPeerL2AdapterBase,
    P2PL2Adapter,
    P2PL2AdapterConfig,
    PeerL2AdapterConfigBase,
)
from lmcache.v1.distributed.p2p import P2PClient
from lmcache.v1.distributed.storage_manager import StorageManager, l1_owners_of
from lmcache.v1.distributed.transfer_channel import (
    delete_transfer_channel_context,
    initialize_transfer_channel_context,
)
from lmcache.v1.distributed.transfer_channel.abstract import (
    TransferChannelClient,
    TransferChannelContext,
    TransferChannelServer,
)
from lmcache.v1.distributed.transfer_channel.factory import (
    register_transfer_channel_factory,
)
from lmcache.v1.memory_management import BorrowedMemoryObj, Lease, MemoryObj
from lmcache.v1.mp_observability.event_bus import EventBusConfig, init_event_bus
from lmcache.v1.multiprocess.config import (
    CoordinatorConfig,
    MPServerConfig,
    P2PConfig,
)
from lmcache.v1.multiprocess.modules.p2p_controller import P2PController
from lmcache.v1.multiprocess.request_handler import HandlerType, request_handler
from lmcache.v1.multiprocess.transport.grpc_impl.server_builder import (
    build_grpc_request_server,
)
from lmcache.v1.transport.errors import (
    MPRequestError,
    MPServerUnavailableError,
)
from lmcache.v1.transport.grpc._proto_gen import (
    p2p_service_pb2 as pb,
    p2p_service_pb2_grpc as pb_grpc,
)


CHUNK_SHAPE = torch.Size([2, 8, 8, 128])
CHUNK_DTYPE = torch.bfloat16
CHUNK_BYTES = CHUNK_SHAPE.numel() * 2  # 32768 bytes (8 * 4096)
ALIGN_BYTES = 4096
LOCAL_DRAM_TAGS = MemoryTags(MemorySegment.DRAM, MemoryResidency.LOCAL)


def make_layout() -> MemoryLayoutDesc:
    return MemoryLayoutDesc(shapes=[CHUNK_SHAPE], dtypes=[CHUNK_DTYPE])


def make_key(model_name: str, chunk_id: int) -> ObjectKey:
    return ObjectKey(
        chunk_hash=ObjectKey.IntHash2Bytes(chunk_id),
        model_name=model_name,
        kv_rank=0,
    )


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
    raw = bytes(
        t.detach().cpu().contiguous().view(torch.uint8).reshape(-1).numpy().tobytes()
    )
    return hashlib.sha256(raw).hexdigest()


def reserve_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def wait_port_closed(port: int, timeout: float = 5.0) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            s.settimeout(0.1)
            if s.connect_ex(("127.0.0.1", port)) != 0:
                return True
        time.sleep(0.02)
    return False


def fd_ready(fd: int, timeout_s: float = 0.0) -> bool:
    return bool(select.select([fd], [], [], timeout_s)[0])


def drain_fd(fd: int) -> None:
    while fd_ready(fd, 0.0):
        try:
            os.read(fd, 4096)
        except BlockingIOError:
            break


def wait_until(
    pred: Callable[[], bool], timeout: float = 8.0, interval: float = 0.02
) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if pred():
            return True
        time.sleep(interval)
    return bool(pred())


def poll_lookup(adapter: Any, task_id: int, timeout: float = 10.0) -> Any:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        res = adapter.query_lookup_and_lock_result(task_id)
        if res is not None:
            return res
        time.sleep(0.01)
    return adapter.query_lookup_and_lock_result(task_id)


# ---------------------------------------------------------------------------
# In-process loopback CPU TransferChannel for real P2PL2Adapter byte copies
# ---------------------------------------------------------------------------


_PEER_REGIONS: dict[str, L1MemoryDesc] = {}
_PEER_REGIONS_LOCK = threading.Lock()


class _LoopbackServer(TransferChannelServer):
    def __init__(
        self,
        listen_url: str,
        advertise_url: str,
        l1_memory_desc: L1MemoryDesc,
    ) -> None:
        self._advertise_url = advertise_url
        with _PEER_REGIONS_LOCK:
            _PEER_REGIONS[advertise_url] = l1_memory_desc

    def close(self) -> None:
        with _PEER_REGIONS_LOCK:
            _PEER_REGIONS.pop(self._advertise_url, None)


class _LoopbackClient(TransferChannelClient):
    def __init__(
        self,
        transfer_channel_server_url: str,
        local_desc: L1MemoryDesc,
    ) -> None:
        self._peer_url = transfer_channel_server_url
        self._local_desc = local_desc
        self._next_id = 1
        self._results: dict[int, TransferChannelTransferResult] = {}
        self._lock = threading.Lock()

    def submit_read(
        self,
        local_addresses: list[TransferChannelAddress],
        remote_addresses: list[TransferChannelAddress],
        local_region: int | None = None,
    ) -> int:
        with _PEER_REGIONS_LOCK:
            remote_desc = _PEER_REGIONS.get(self._peer_url)
        mask: list[bool] = []
        for l_addr, r_addr in zip(local_addresses, remote_addresses, strict=True):
            if (
                remote_desc is None
                or not l_addr.is_valid()
                or not r_addr.is_valid()
                or l_addr.size != r_addr.size
                or l_addr.offset + l_addr.size > self._local_desc.size
                or r_addr.offset + r_addr.size > remote_desc.size
            ):
                mask.append(False)
                continue
            ctypes.memmove(
                self._local_desc.ptr + l_addr.offset,
                remote_desc.ptr + r_addr.offset,
                l_addr.size,
            )
            mask.append(True)
        with self._lock:
            tid = self._next_id
            self._next_id += 1
            self._results[tid] = TransferChannelTransferResult(
                finished=True, succeeded_mask=mask
            )
            return tid

    def submit_write(
        self,
        local_addresses: list[TransferChannelAddress],
        remote_addresses: list[TransferChannelAddress],
    ) -> int:
        with _PEER_REGIONS_LOCK:
            remote_desc = _PEER_REGIONS.get(self._peer_url)
        mask: list[bool] = []
        for l_addr, r_addr in zip(local_addresses, remote_addresses, strict=True):
            if (
                remote_desc is None
                or not l_addr.is_valid()
                or not r_addr.is_valid()
                or l_addr.size != r_addr.size
                or l_addr.offset + l_addr.size > self._local_desc.size
                or r_addr.offset + r_addr.size > remote_desc.size
            ):
                mask.append(False)
                continue
            ctypes.memmove(
                remote_desc.ptr + r_addr.offset,
                self._local_desc.ptr + l_addr.offset,
                l_addr.size,
            )
            mask.append(True)
        with self._lock:
            tid = self._next_id
            self._next_id += 1
            self._results[tid] = TransferChannelTransferResult(
                finished=True, succeeded_mask=mask
            )
            return tid

    def query_status(self, task_id: int) -> TransferChannelTransferResult:
        with self._lock:
            return self._results.pop(task_id)

    def close(self) -> None:
        with self._lock:
            self._results.clear()


class _LoopbackContext(TransferChannelContext):
    def __init__(
        self,
        l1_memory_desc: L1MemoryDesc,
        listen_url: str,
        advertise_url: str,
    ) -> None:
        self._l1_desc = l1_memory_desc
        self._server = _LoopbackServer(listen_url, advertise_url, l1_memory_desc)
        self._clients: dict[str, _LoopbackClient] = {}
        self._lock = threading.Lock()

    def get_transfer_channel_server(self) -> TransferChannelServer:
        return self._server

    def get_transfer_channel_client(
        self, peer_advertise_url: str
    ) -> TransferChannelClient:
        with self._lock:
            client = self._clients.get(peer_advertise_url)
            if client is None:
                client = _LoopbackClient(peer_advertise_url, self._l1_desc)
                self._clients[peer_advertise_url] = client
            return client

    def remove_transfer_channel_client(self, peer_advertise_url: str) -> None:
        with self._lock:
            client = self._clients.pop(peer_advertise_url, None)
        if client is not None:
            client.close()

    def get_transfer_channel_address(
        self,
        lmcache_addresses: list[tuple[int, int]],
        region: int | None = None,
    ) -> list[TransferChannelAddress]:
        return [
            TransferChannelAddress(offset=offset, size=size)
            for offset, size in lmcache_addresses
        ]

    def get_num_connected_clients(self) -> int:
        with self._lock:
            return len(self._clients)

    def close(self) -> None:
        with self._lock:
            clients = list(self._clients.values())
            self._clients.clear()
        for c in clients:
            c.close()
        self._server.close()


register_transfer_channel_factory("loopback_cpu", _LoopbackContext)


def make_storage_manager(num_chunks: int = 16) -> StorageManager:
    mem_cfg = L1MemoryManagerConfig(
        size_in_bytes=num_chunks * CHUNK_BYTES,
        use_lazy=False,
        align_bytes=ALIGN_BYTES,
        shm_name="",
    )
    l1_cfg = L1ManagerConfig(
        memory_config=mem_cfg,
        write_ttl_seconds=600,
        read_ttl_seconds=300,
    )
    sm_cfg = StorageManagerConfig(
        l1_manager_config=l1_cfg,
        eviction_config=EvictionConfig(eviction_policy="LRU"),
    )
    return StorageManager(sm_cfg)


class _PeerContext:
    def __init__(self, sm: StorageManager) -> None:
        self.storage_manager = sm


class _CountingP2PController(P2PController):
    """Real P2PController that counts incoming empty vs key-bearing lookups."""

    def __init__(self, sm: StorageManager, instance_id: str) -> None:
        super().__init__(
            _PeerContext(sm),  # type: ignore[arg-type]
            P2PConfig(),
            CoordinatorConfig(),
            instance_id=instance_id,
        )
        self._count_lock = threading.Lock()
        self.non_empty_lookups = 0
        self.empty_probes = 0
        self.unlock_calls = 0

    def reset_counts(self) -> None:
        with self._count_lock:
            self.non_empty_lookups = 0
            self.empty_probes = 0
            self.unlock_calls = 0

    def snapshot_counts(self) -> dict[str, int]:
        with self._count_lock:
            return {
                "non_empty_lookups": self.non_empty_lookups,
                "empty_probes": self.empty_probes,
                "unlock_calls": self.unlock_calls,
            }

    @request_handler(HandlerType.BLOCKING)
    def p2p_lookup_and_lock(
        self,
        keys: list[ObjectKey],
        group_layout_descs: dict[int, MemoryLayoutDesc],
    ) -> int:
        with self._count_lock:
            if len(keys) == 0:
                self.empty_probes += 1
            else:
                self.non_empty_lookups += 1
        return super().p2p_lookup_and_lock(keys, group_layout_descs)

    @request_handler(HandlerType.BLOCKING)
    def p2p_unlock_objects(self, keys: list[ObjectKey]) -> None:
        with self._count_lock:
            self.unlock_calls += 1
        return super().p2p_unlock_objects(keys)


class _ControllablePeerServicer(pb_grpc.P2PServiceServicer):
    """Real gRPC P2PService servicer with deterministic freeze/abort controls."""

    def __init__(
        self,
        *,
        hit_offset: int = 4096,
        hit_size: int = CHUNK_BYTES,
    ) -> None:
        self.hit_offset = hit_offset
        self.hit_size = hit_size
        self.allow_lookups = threading.Event()
        self.allow_lookups.set()
        self._lock = threading.Lock()
        self._next_task_id = 100
        self._task_key_counts: dict[int, int] = {}
        self.non_empty_lookups = 0
        self.empty_probes = 0
        self.active_probes = 0
        self.max_concurrent_probes = 0
        self.completed_or_cancelled_probes = 0
        self.probe_seen_event = threading.Event()
        self.probe_ended_event = threading.Event()
        self.abort_codes: list[grpc.StatusCode] = []

    def reset_counts(self) -> None:
        with self._lock:
            self.non_empty_lookups = 0
            self.empty_probes = 0
            self.max_concurrent_probes = self.active_probes
            self.completed_or_cancelled_probes = 0
            self.probe_seen_event.clear()
            self.probe_ended_event.clear()

    def snapshot(self) -> dict[str, int]:
        with self._lock:
            return {
                "non_empty_lookups": self.non_empty_lookups,
                "empty_probes": self.empty_probes,
                "active_probes": self.active_probes,
                "max_concurrent_probes": self.max_concurrent_probes,
                "completed_or_cancelled_probes": self.completed_or_cancelled_probes,
            }

    def P2PLookupAndLock(self, request: Any, context: Any) -> Any:
        nkeys = len(request.keys)
        is_probe = nkeys == 0
        abort_code: grpc.StatusCode | None = None
        with self._lock:
            if is_probe:
                self.empty_probes += 1
                self.active_probes += 1
                if self.active_probes > self.max_concurrent_probes:
                    self.max_concurrent_probes = self.active_probes
                self.probe_seen_event.set()
            else:
                self.non_empty_lookups += 1
                if self.abort_codes:
                    abort_code = self.abort_codes.pop(0)

        try:
            if abort_code is not None:
                context.abort(abort_code, "injected server error")
            # Wait while frozen, exiting promptly if the client deadline expires.
            while not self.allow_lookups.is_set():
                if not context.is_active():
                    return pb.P2pLookupAndLockResponse(task_id=0)
                self.allow_lookups.wait(timeout=0.05)
            with self._lock:
                tid = self._next_task_id
                self._next_task_id += 1
                self._task_key_counts[tid] = nkeys
            return pb.P2pLookupAndLockResponse(task_id=tid)
        finally:
            if is_probe:
                with self._lock:
                    self.active_probes -= 1
                    self.completed_or_cancelled_probes += 1
                    self.probe_ended_event.set()

    def P2PQueryLookupResults(self, request: Any, context: Any) -> Any:
        with self._lock:
            nkeys = self._task_key_counts.pop(int(request.task_id), 1)
        addrs = [
            pb.TransferChannelAddress(offset=self.hit_offset, size=self.hit_size)
            for _ in range(nkeys)
        ]
        return pb.P2pQueryLookupResultsResponse(
            addresses=pb.TransferChannelAddressList(addresses=addrs)
        )

    def P2PUnlockObjects(self, request: Any, context: Any) -> Any:
        return pb.P2pUnlockObjectsResponse()


def start_raw_grpc_peer(
    port: int, servicer: _ControllablePeerServicer
) -> grpc.Server:
    server = grpc.server(futures.ThreadPoolExecutor(max_workers=8))
    pb_grpc.add_P2PServiceServicer_to_server(servicer, server)
    bound = server.add_insecure_port(f"127.0.0.1:{port}")
    if bound == 0:
        raise RuntimeError(f"failed to bind loopback port {port}")
    server.start()
    return server


# ---------------------------------------------------------------------------
# Scenario S1: P2PClient lookup fail-fast + deadline vs query wait_for_ready
# ---------------------------------------------------------------------------


def scenario_s1_rpc_semantics(
    seed: str, model_name: str, base_chunk_id: int
) -> dict[str, Any]:
    obs: dict[str, Any] = {}
    layout = make_layout()
    keys = [make_key(model_name, base_chunk_id)]
    hit_offset = 4096 * (1 + (base_chunk_id % 13))

    # S1a: Down peer -> lookup fails fast with MPServerUnavailableError and does
    # NOT queue for later delivery when the peer starts up.
    port_down = reserve_free_port()
    client_down = P2PClient(f"grpc://127.0.0.1:{port_down}")
    servicer_down = _ControllablePeerServicer(hit_offset=hit_offset)
    srv_down: grpc.Server | None = None
    try:
        t0 = time.monotonic()
        try:
            client_down.p2p_lookup_and_lock(keys, {0: layout}).result(timeout=5.0)
            obs["down_lookup_exc_type"] = None
            obs["down_lookup_exc_code"] = None
        except Exception as exc:
            obs["down_lookup_exc_type"] = type(exc).__name__
            obs["down_lookup_exc_code"] = getattr(exc, "code", None)
            obs["down_lookup_is_unavailable"] = isinstance(
                exc, MPServerUnavailableError
            )
        obs["down_lookup_elapsed_s"] = round(time.monotonic() - t0, 4)

        srv_down = start_raw_grpc_peer(port_down, servicer_down)
        time.sleep(0.35)
        obs["queued_lookups_after_restart"] = servicer_down.snapshot()[
            "non_empty_lookups"
        ]
    finally:
        client_down.close()
        if srv_down is not None:
            srv_down.stop(grace=0)

    # S1b: Query keeps wait_for_ready=True across transient disconnect.
    port_query = reserve_free_port()
    client_q = P2PClient(f"grpc://127.0.0.1:{port_query}")
    servicer_q = _ControllablePeerServicer(hit_offset=hit_offset, hit_size=CHUNK_BYTES)
    srv_q: grpc.Server | None = None
    try:
        # Force channel to observe UNAVAILABLE first.
        try:
            client_q.p2p_lookup_and_lock(keys, {0: layout}).result(timeout=5.0)
        except Exception:
            pass

        q_fut = client_q.p2p_query_lookup_results(777)
        obs["query_finished_while_down"] = bool(q_fut.wait(0.6))
        srv_q = start_raw_grpc_peer(port_query, servicer_q)
        try:
            addrs = q_fut.result(timeout=5.0)
            obs["query_recovered_ok"] = True
            obs["query_recovered_addrs"] = [
                [a.offset, a.size] for a in (addrs or [])
            ]
        except Exception as exc:
            obs["query_recovered_ok"] = False
            obs["query_recovered_exc"] = f"{type(exc).__name__}: {exc}"
    finally:
        client_q.close()
        if srv_q is not None:
            srv_q.stop(grace=0)

    # S1c: Frozen peer -> lookup fails at ~3 s RPC deadline with DEADLINE_EXCEEDED.
    port_frozen = reserve_free_port()
    servicer_frozen = _ControllablePeerServicer()
    servicer_frozen.allow_lookups.clear()
    srv_frozen = start_raw_grpc_peer(port_frozen, servicer_frozen)
    client_frozen = P2PClient(f"grpc://127.0.0.1:{port_frozen}")
    try:
        t0 = time.monotonic()
        try:
            client_frozen.p2p_lookup_and_lock(keys, {0: layout}).result(timeout=8.0)
            obs["frozen_lookup_exc_type"] = None
            obs["frozen_lookup_exc_code"] = None
        except Exception as exc:
            obs["frozen_lookup_exc_type"] = type(exc).__name__
            obs["frozen_lookup_exc_code"] = getattr(exc, "code", None)
            obs["frozen_lookup_is_request_err"] = isinstance(exc, MPRequestError)
        obs["frozen_lookup_elapsed_s"] = round(time.monotonic() - t0, 4)
    finally:
        servicer_frozen.allow_lookups.set()
        client_frozen.close()
        srv_frozen.stop(grace=0)

    obs["expected_hit_offset"] = hit_offset
    return obs


# ---------------------------------------------------------------------------
# Scenario S2: Real P2PL2Adapter + Real P2PController down -> skip -> recovery
# ---------------------------------------------------------------------------


def scenario_s2_down_peer_and_recovery(
    seed: str, model_name: str, base_chunk_id: int
) -> dict[str, Any]:
    obs: dict[str, Any] = {}
    layout = make_layout()
    k0 = make_key(model_name, base_chunk_id + 10)
    k1 = make_key(model_name, base_chunk_id + 11)

    peer_sm = make_storage_manager(num_chunks=8)
    req_sm = make_storage_manager(num_chunks=8)
    peer_port = reserve_free_port()
    peer_url = f"grpc://127.0.0.1:{peer_port}"
    peer_tc_url = f"loopback-peer-s2:{peer_port}"
    req_tc_url = f"loopback-req-s2:{peer_port}"

    peer_srv = None
    peer_srv2 = None
    adapter = None
    peer_ctrl = None
    peer_ctrl2 = None
    try:
        peer_l1 = peer_sm.get_l1_manager_by_tags(LOCAL_DRAM_TAGS)
        req_l1 = req_sm.get_l1_manager_by_tags(LOCAL_DRAM_TAGS)
        peer_desc = peer_l1.get_l1_memory_desc()
        req_desc = req_l1.get_l1_memory_desc()
        assert peer_desc is not None and req_desc is not None

        # Populate peer L1 with deterministic seeded payloads for k0 and k1.
        reserved = peer_sm.reserve_write([k0, k1], layout)
        write_tensor_bytes(reserved[k0], fill_chunk_bytes(seed, "s2:k0"))
        write_tensor_bytes(reserved[k1], fill_chunk_bytes(seed, "s2:k1"))
        peer_sm.finish_write([k0, k1], l1_owners_of(reserved))

        with _PEER_REGIONS_LOCK:
            _PEER_REGIONS[peer_tc_url] = peer_desc
        initialize_transfer_channel_context(
            "loopback_cpu", req_desc, req_tc_url, req_tc_url
        )

        peer_ctrl = _CountingP2PController(peer_sm, instance_id="peer-s2-a")
        peer_srv = build_grpc_request_server(
            [peer_ctrl],
            MPServerConfig(host="127.0.0.1", port=peer_port),
            rpc_client=P2PClient,
        )
        peer_srv.start()

        adapter = P2PL2Adapter(
            P2PL2AdapterConfig(
                peer_mq_server_url=peer_url,
                peer_transfer_channel_server_url=peer_tc_url,
                lookup_timeout_s=20.0,
                load_timeout_s=10.0,
            )
        )
        obs["initial_healthy"] = adapter.report_status()["is_healthy"]

        # Healthy lookup + real KV transfer + unlock.
        t_ok = adapter.submit_lookup_and_lock_task([k0], {0: layout})
        bm_ok = poll_lookup(adapter, t_ok, timeout=5.0)
        obs["initial_hit_count"] = bm_ok.popcount() if bm_ok is not None else -1

        dst_res = req_sm.reserve_write([k0], layout)
        load_id = adapter.submit_load_task([k0], [dst_res[k0]])
        load_bm = None
        deadline = time.monotonic() + 5.0
        while time.monotonic() < deadline and load_bm is None:
            load_bm = adapter.query_load_result(load_id)
            if load_bm is None:
                time.sleep(0.01)
        obs["initial_load_hits"] = load_bm.popcount() if load_bm is not None else -1
        obs["initial_k0_digest"] = hash_memory_obj(dst_res[k0])
        req_sm.finish_write([k0], l1_owners_of(dst_res))
        adapter.submit_unlock([k0])
        wait_until(lambda: peer_l1.report_status()["read_locked_count"] == 0, timeout=3.0)
        obs["initial_peer_read_locked"] = peer_l1.report_status()["read_locked_count"]

        # Shut down the peer server (peer down).
        peer_srv.close(wait=True)
        peer_srv = None
        peer_ctrl.close()
        peer_ctrl = None
        wait_port_closed(peer_port, timeout=5.0)

        # Trigger outage detection.
        t0 = time.monotonic()
        t_fail = adapter.submit_lookup_and_lock_task([k0], {0: layout})
        bm_fail = poll_lookup(adapter, t_fail, timeout=5.0)
        obs["trip_elapsed_s"] = round(time.monotonic() - t0, 4)
        obs["trip_popcount"] = bm_fail.popcount() if bm_fail is not None else -1
        wait_until(
            lambda: adapter.report_status()["is_healthy"] is False, timeout=2.0
        )
        obs["unhealthy_after_down"] = adapter.report_status()["is_healthy"]

        # While down, 10 lookups must skip immediately and signal lookup_fd immediately.
        lookup_fd = adapter.get_lookup_and_lock_event_fd()
        immediate_fd_signals = 0
        skipped_popcounts: list[int] = []
        t_skip0 = time.monotonic()
        for _ in range(10):
            drain_fd(lookup_fd)
            tid = adapter.submit_lookup_and_lock_task([k0, k1], {0: layout})
            if fd_ready(lookup_fd, 0.0):
                immediate_fd_signals += 1
            bm = adapter.query_lookup_and_lock_result(tid)
            skipped_popcounts.append(bm.popcount() if bm is not None else -1)
        obs["skip_batch_elapsed_s"] = round(time.monotonic() - t_skip0, 4)
        obs["skip_immediate_fd_signals"] = immediate_fd_signals
        obs["skip_popcounts"] = skipped_popcounts
        obs["unhealthy_after_skips"] = adapter.report_status()["is_healthy"]

        # Restart a real P2PController server on the SAME port.
        time.sleep(0.2)
        peer_ctrl2 = _CountingP2PController(peer_sm, instance_id="peer-s2-b")
        peer_srv2 = build_grpc_request_server(
            [peer_ctrl2],
            MPServerConfig(host="127.0.0.1", port=peer_port),
            rpc_client=P2PClient,
        )
        peer_srv2.start()

        # Wait for background probe (or next triggered probe) to restore health.
        t_rec0 = time.monotonic()
        recovered = False
        while time.monotonic() - t_rec0 < 8.0:
            if adapter.report_status()["is_healthy"] is True:
                recovered = True
                break
            # Submit a skipped lookup periodically in case the earlier probe
            # already timed out right before restart.
            tid = adapter.submit_lookup_and_lock_task([k0], {0: layout})
            adapter.query_lookup_and_lock_result(tid)
            if wait_until(
                lambda: adapter.report_status()["is_healthy"] is True,
                timeout=0.25,
                interval=0.02,
            ):
                recovered = True
                break
        obs["recovered"] = recovered
        obs["recovery_elapsed_s"] = round(time.monotonic() - t_rec0, 4)
        obs["healthy_after_recovery"] = adapter.report_status()["is_healthy"]
        obs["peer_counts_at_recovery"] = peer_ctrl2.snapshot_counts()
        obs["peer_read_locked_at_recovery"] = peer_l1.report_status()[
            "read_locked_count"
        ]

        # Post-recovery real lookup + load of both k0 and k1.
        t_post = adapter.submit_lookup_and_lock_task([k0, k1], {0: layout})
        bm_post = poll_lookup(adapter, t_post, timeout=5.0)
        obs["post_recovery_hit_count"] = (
            bm_post.popcount() if bm_post is not None else -1
        )
        if bm_post is not None and bm_post.popcount() == 2:
            # Reserve fresh destination key slot k1 (k0 already in req_sm).
            k1_res = req_sm.reserve_write([k1], layout)
            lid = adapter.submit_load_task([k1], [k1_res[k1]])
            lbm = None
            dl = time.monotonic() + 5.0
            while time.monotonic() < dl and lbm is None:
                lbm = adapter.query_load_result(lid)
                if lbm is None:
                    time.sleep(0.01)
            obs["post_recovery_k1_digest"] = hash_memory_obj(k1_res[k1])
            req_sm.finish_write([k1], l1_owners_of(k1_res))
            adapter.submit_unlock([k0, k1])
            wait_until(
                lambda: peer_l1.report_status()["read_locked_count"] == 0,
                timeout=3.0,
            )
            obs["post_recovery_peer_read_locked"] = peer_l1.report_status()[
                "read_locked_count"
            ]
    finally:
        if adapter is not None:
            adapter.close()
        if peer_srv is not None:
            peer_srv.close(wait=True)
        if peer_ctrl is not None:
            peer_ctrl.close()
        if peer_srv2 is not None:
            peer_srv2.close(wait=True)
        if peer_ctrl2 is not None:
            peer_ctrl2.close()
        delete_transfer_channel_context()
        with _PEER_REGIONS_LOCK:
            _PEER_REGIONS.pop(peer_tc_url, None)
        req_sm.close()
        peer_sm.close()
    return obs


# ---------------------------------------------------------------------------
# Scenario S3: Frozen peer -> deadline trip, single-flight probe, re-probe, thaw
# ---------------------------------------------------------------------------


def scenario_s3_frozen_singleflight_and_reprobe(
    seed: str, model_name: str, base_chunk_id: int
) -> dict[str, Any]:
    obs: dict[str, Any] = {}
    layout = make_layout()
    k0 = make_key(model_name, base_chunk_id + 20)

    req_sm = make_storage_manager(num_chunks=4)
    port = reserve_free_port()
    servicer = _ControllablePeerServicer()
    srv = start_raw_grpc_peer(port, servicer)
    adapter = None
    try:
        req_l1 = req_sm.get_l1_manager_by_tags(LOCAL_DRAM_TAGS)
        req_desc = req_l1.get_l1_memory_desc()
        assert req_desc is not None
        tc_url = f"loopback-req-s3:{port}"
        initialize_transfer_channel_context("loopback_cpu", req_desc, tc_url, tc_url)

        adapter = P2PL2Adapter(
            P2PL2AdapterConfig(
                peer_mq_server_url=f"grpc://127.0.0.1:{port}",
                peer_transfer_channel_server_url=f"loopback-peer-s3:{port}",
                lookup_timeout_s=25.0,
                load_timeout_s=10.0,
            )
        )

        # Verify healthy baseline.
        tid0 = adapter.submit_lookup_and_lock_task([k0], {0: layout})
        bm0 = poll_lookup(adapter, tid0, timeout=5.0)
        obs["baseline_hit"] = bm0.popcount() if bm0 is not None else -1
        obs["baseline_healthy"] = adapter.report_status()["is_healthy"]

        # Freeze the peer.
        servicer.allow_lookups.clear()
        t_trip0 = time.monotonic()
        tid_trip = adapter.submit_lookup_and_lock_task([k0], {0: layout})
        bm_trip = poll_lookup(adapter, tid_trip, timeout=8.0)
        obs["freeze_trip_elapsed_s"] = round(time.monotonic() - t_trip0, 4)
        obs["freeze_trip_popcount"] = bm_trip.popcount() if bm_trip is not None else -1
        # Wait briefly in case query_lookup_and_lock_result saw ack_deadline a
        # few ms before the gRPC DEADLINE_EXCEEDED callback fired.
        wait_until(
            lambda: adapter.report_status()["is_healthy"] is False, timeout=2.0
        )
        obs["unhealthy_after_freeze"] = adapter.report_status()["is_healthy"]

        # Phase 1: Burst of 12 skipped lookups while peer is still frozen.
        servicer.reset_counts()
        lookup_fd = adapter.get_lookup_and_lock_event_fd()
        phase1_fd_ready = 0
        phase1_popcounts: list[int] = []
        t_p1_start = time.monotonic()
        for i in range(12):
            drain_fd(lookup_fd)
            tid = adapter.submit_lookup_and_lock_task([k0], {0: layout})
            if fd_ready(lookup_fd, 0.0):
                phase1_fd_ready += 1
            bm = adapter.query_lookup_and_lock_result(tid)
            phase1_popcounts.append(bm.popcount() if bm is not None else -1)
            if i < 6:
                time.sleep(0.12)
        obs["phase1_elapsed_s"] = round(time.monotonic() - t_p1_start, 4)
        # Allow in-flight probe RPC to reach loopback servicer.
        servicer.probe_seen_event.wait(timeout=1.0)
        time.sleep(0.1)
        obs["phase1_fd_ready"] = phase1_fd_ready
        obs["phase1_popcounts"] = phase1_popcounts
        obs["phase1_counts"] = servicer.snapshot()
        obs["phase1_healthy"] = adapter.report_status()["is_healthy"]

        # Phase 2: Wait for Probe #1 to expire at its ~3 s deadline.
        probe1_ended = servicer.probe_ended_event.wait(timeout=5.0)
        # Give client callback a moment to process DEADLINE_EXCEEDED.
        time.sleep(0.2)
        obs["probe1_ended"] = probe1_ended
        obs["healthy_after_failed_probe1"] = adapter.report_status()["is_healthy"]

        # Trigger Probe #2 while peer is still frozen, then burst 3 more lookups.
        servicer.probe_seen_event.clear()
        for _ in range(4):
            tid = adapter.submit_lookup_and_lock_task([k0], {0: layout})
            adapter.query_lookup_and_lock_result(tid)
        probe2_seen = servicer.probe_seen_event.wait(timeout=1.5)
        time.sleep(0.1)
        obs["probe2_seen"] = probe2_seen
        obs["phase2_counts"] = servicer.snapshot()
        obs["phase2_healthy"] = adapter.report_status()["is_healthy"]

        # Phase 3: Thaw peer and verify recovery + resumed hits.
        servicer.allow_lookups.set()
        t_thaw = time.monotonic()
        thaw_recovered = False
        while time.monotonic() - t_thaw < 6.0:
            if adapter.report_status()["is_healthy"] is True:
                thaw_recovered = True
                break
            tid = adapter.submit_lookup_and_lock_task([k0], {0: layout})
            adapter.query_lookup_and_lock_result(tid)
            if wait_until(
                lambda: adapter.report_status()["is_healthy"] is True,
                timeout=0.25,
                interval=0.02,
            ):
                thaw_recovered = True
                break
        obs["thaw_recovered"] = thaw_recovered
        obs["healthy_after_thaw"] = adapter.report_status()["is_healthy"]

        tid_post = adapter.submit_lookup_and_lock_task([k0], {0: layout})
        bm_post = poll_lookup(adapter, tid_post, timeout=5.0)
        obs["post_thaw_hit"] = bm_post.popcount() if bm_post is not None else -1
    finally:
        servicer.allow_lookups.set()
        if adapter is not None:
            adapter.close()
        srv.stop(grace=0)
        delete_transfer_channel_context()
        req_sm.close()
    return obs


# ---------------------------------------------------------------------------
# Scenario S4: Server INTERNAL ack error does NOT trip; close() does NOT trip
# ---------------------------------------------------------------------------


def scenario_s4_non_unreachable_and_close(
    seed: str, model_name: str, base_chunk_id: int
) -> dict[str, Any]:
    obs: dict[str, Any] = {}
    layout = make_layout()
    k0 = make_key(model_name, base_chunk_id + 30)
    k1 = make_key(model_name, base_chunk_id + 31)

    req_sm = make_storage_manager(num_chunks=4)
    port = reserve_free_port()
    servicer = _ControllablePeerServicer()
    srv = start_raw_grpc_peer(port, servicer)
    adapter1 = None
    adapter2 = None
    try:
        req_l1 = req_sm.get_l1_manager_by_tags(LOCAL_DRAM_TAGS)
        req_desc = req_l1.get_l1_memory_desc()
        assert req_desc is not None
        tc_url = f"loopback-req-s4:{port}"
        initialize_transfer_channel_context("loopback_cpu", req_desc, tc_url, tc_url)

        # S4a: Server returns INTERNAL on 1st lookup, succeeds on 2nd.
        servicer.abort_codes.append(grpc.StatusCode.INTERNAL)
        adapter1 = P2PL2Adapter(
            P2PL2AdapterConfig(
                peer_mq_server_url=f"grpc://127.0.0.1:{port}",
                peer_transfer_channel_server_url=f"loopback-peer-s4a:{port}",
                lookup_timeout_s=10.0,
            )
        )
        t1 = adapter1.submit_lookup_and_lock_task([k0], {0: layout})
        bm1 = poll_lookup(adapter1, t1, timeout=5.0)
        time.sleep(0.1)
        obs["internal_err_popcount"] = bm1.popcount() if bm1 is not None else -1
        obs["healthy_after_internal_err"] = adapter1.report_status()["is_healthy"]

        t2 = adapter1.submit_lookup_and_lock_task([k1], {0: layout})
        bm2 = poll_lookup(adapter1, t2, timeout=5.0)
        obs["after_internal_next_hit"] = bm2.popcount() if bm2 is not None else -1
        obs["s4a_counts"] = servicer.snapshot()
        adapter1.close()
        adapter1 = None

        # S4b: Closing adapter with an in-flight lookup must NOT mark unhealthy.
        servicer.allow_lookups.clear()
        adapter2 = P2PL2Adapter(
            P2PL2AdapterConfig(
                peer_mq_server_url=f"grpc://127.0.0.1:{port}",
                peer_transfer_channel_server_url=f"loopback-peer-s4b:{port}",
                lookup_timeout_s=20.0,
            )
        )
        adapter2.submit_lookup_and_lock_task([k0], {0: layout})
        time.sleep(0.15)
        adapter2.close()
        time.sleep(0.25)
        obs["healthy_after_close_inflight"] = adapter2.report_status()["is_healthy"]
        adapter2 = None
    finally:
        servicer.allow_lookups.set()
        if adapter1 is not None:
            adapter1.close()
        if adapter2 is not None:
            adapter2.close()
        srv.stop(grace=0)
        delete_transfer_channel_context()
        req_sm.close()
    return obs


# ---------------------------------------------------------------------------
# Scenario S5: Multi-peer StorageManager + PrefetchController isolation & KV
# ---------------------------------------------------------------------------


def scenario_s5_multi_peer_isolation(
    seed: str, model_name: str, base_chunk_id: int
) -> dict[str, Any]:
    obs: dict[str, Any] = {}
    layout = make_layout()
    keys = [make_key(model_name, base_chunk_id + 40 + i) for i in range(4)]

    healthy_sm = make_storage_manager(num_chunks=8)
    main_sm = make_storage_manager(num_chunks=8)
    bad_port = reserve_free_port()
    good_port = reserve_free_port()
    bad_tc_url = f"loopback-bad-s5:{bad_port}"
    good_tc_url = f"loopback-good-s5:{good_port}"
    main_tc_url = f"loopback-main-s5:{good_port}"

    bad_servicer = _ControllablePeerServicer()
    bad_servicer.allow_lookups.clear()
    bad_srv = start_raw_grpc_peer(bad_port, bad_servicer)
    good_ctrl = None
    good_srv = None
    bad_adapter_id = None
    good_adapter_id = None
    try:
        good_l1 = healthy_sm.get_l1_manager_by_tags(LOCAL_DRAM_TAGS)
        main_l1 = main_sm.get_l1_manager_by_tags(LOCAL_DRAM_TAGS)
        good_desc = good_l1.get_l1_memory_desc()
        main_desc = main_l1.get_l1_memory_desc()
        assert good_desc is not None and main_desc is not None

        reserved = healthy_sm.reserve_write(keys, layout)
        for i, key in enumerate(keys):
            write_tensor_bytes(reserved[key], fill_chunk_bytes(seed, f"s5:k{i}"))
        healthy_sm.finish_write(keys, l1_owners_of(reserved))

        with _PEER_REGIONS_LOCK:
            _PEER_REGIONS[good_tc_url] = good_desc
        initialize_transfer_channel_context(
            "loopback_cpu", main_desc, main_tc_url, main_tc_url
        )

        good_ctrl = _CountingP2PController(healthy_sm, instance_id="peer-s5-good")
        good_srv = build_grpc_request_server(
            [good_ctrl],
            MPServerConfig(host="127.0.0.1", port=good_port),
            rpc_client=P2PClient,
        )
        good_srv.start()

        bad_adapter_id = main_sm.add_l2_adapter(
            P2PL2AdapterConfig(
                peer_mq_server_url=f"grpc://127.0.0.1:{bad_port}",
                peer_transfer_channel_server_url=bad_tc_url,
                lookup_timeout_s=20.0,
                load_timeout_s=10.0,
            )
        )
        good_adapter_id = main_sm.add_l2_adapter(
            P2PL2AdapterConfig(
                peer_mq_server_url=f"grpc://127.0.0.1:{good_port}",
                peer_transfer_channel_server_url=good_tc_url,
                lookup_timeout_s=20.0,
                load_timeout_s=10.0,
            )
        )

        def prefetch_one(key: ObjectKey) -> tuple[float, int, str | None]:
            spec = PrefetchTaskSpec(
                key_groups=[
                    GroupedObjectKeys(
                        keys=[key], object_group_id=0, layout_desc=layout
                    )
                ],
                fetching_policy="full",
            )
            t0 = time.monotonic()
            handle = main_sm.submit_prefetch_task(spec)
            done = main_sm.wait_prefetch_status(handle, timeout=10.0)
            elapsed = round(time.monotonic() - t0, 4)
            if not done:
                return elapsed, -1, None
            res = main_sm.query_prefetch_status(handle)
            hits = res.hit_cells[0].popcount() if res is not None else -1
            digest = None
            if hits == 1:
                with main_sm.read_prefetched_results([key]) as objs:
                    if objs is not None and len(objs) == 1:
                        digest = hash_memory_obj(objs[0])
                main_sm.finish_read_prefetched([key])
            return elapsed, hits, digest

        # First prefetch trips the frozen bad peer (~3 s) while serving from good peer.
        e0, h0, d0 = prefetch_one(keys[0])
        obs["first_prefetch_elapsed_s"] = e0
        obs["first_prefetch_hits"] = h0
        obs["digests"] = {"k0": d0}

        # Wait briefly for bad adapter's health status to settle after trip.
        adapters_by_url = {
            a.report_status()["peer_mq_server_url"]: a
            for _desc, a in main_sm.l2_adapters()
        }
        bad_adapter = adapters_by_url[f"grpc://127.0.0.1:{bad_port}"]
        good_adapter = adapters_by_url[f"grpc://127.0.0.1:{good_port}"]
        wait_until(
            lambda: bad_adapter.report_status()["is_healthy"] is False,
            timeout=2.0,
        )
        obs["bad_healthy_after_first"] = bad_adapter.report_status()["is_healthy"]
        obs["good_healthy_after_first"] = good_adapter.report_status()["is_healthy"]

        # Reset bad peer counters and run 3 consecutive prefetches.
        bad_servicer.reset_counts()
        subsequent_elapsed: list[float] = []
        subsequent_hits: list[int] = []
        for idx in (1, 2, 3):
            ei, hi, di = prefetch_one(keys[idx])
            subsequent_elapsed.append(ei)
            subsequent_hits.append(hi)
            obs["digests"][f"k{idx}"] = di

        obs["subsequent_elapsed_s"] = subsequent_elapsed
        obs["subsequent_hits"] = subsequent_hits
        obs["bad_non_empty_during_subsequent"] = bad_servicer.snapshot()[
            "non_empty_lookups"
        ]
        obs["bad_healthy_final"] = bad_adapter.report_status()["is_healthy"]
        obs["good_healthy_final"] = good_adapter.report_status()["is_healthy"]
        wait_until(
            lambda: good_l1.report_status()["read_locked_count"] == 0,
            timeout=3.0,
        )
        obs["good_peer_read_locked_final"] = good_l1.report_status()[
            "read_locked_count"
        ]
    finally:
        bad_servicer.allow_lookups.set()
        if bad_adapter_id is not None:
            main_sm.delete_l2_adapter(bad_adapter_id)
        if good_adapter_id is not None:
            main_sm.delete_l2_adapter(good_adapter_id)
        main_sm.close()
        if good_srv is not None:
            good_srv.close(wait=True)
        if good_ctrl is not None:
            good_ctrl.close()
        bad_srv.stop(grace=0)
        delete_transfer_channel_context()
        with _PEER_REGIONS_LOCK:
            _PEER_REGIONS.pop(good_tc_url, None)
        healthy_sm.close()
    return obs


# ---------------------------------------------------------------------------
# Scenario S6: BorrowingPeerL2AdapterBase inherits circuit breaker from base
# ---------------------------------------------------------------------------


class _TestBorrowingConfig(PeerL2AdapterConfigBase):
    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "_TestBorrowingConfig":
        return cls(
            peer_mq_server_url=str(d["peer_mq_server_url"]),
            lookup_timeout_s=float(d.get("lookup_timeout_s", 20.0)),
        )

    @classmethod
    def help(cls) -> str:
        return "Concrete config for BorrowingPeerL2AdapterBase verification."


class _TestBorrowingAdapter(BorrowingPeerL2AdapterBase):
    def get_memory_tags(self) -> MemoryTags:
        return MemoryTags(MemorySegment.DRAM, MemoryResidency.REMOTE)

    def _register_peer_region(self) -> None:
        pass

    def _unregister_peer_region(self) -> None:
        pass

    def _bind_borrowed_object(
        self, obj: BorrowedMemoryObj, address: TransferChannelAddress, lease: Lease
    ) -> None:
        pass


def scenario_s6_borrowing_adapter_inherits(
    seed: str, model_name: str, base_chunk_id: int
) -> dict[str, Any]:
    obs: dict[str, Any] = {}
    layout = make_layout()
    k0 = make_key(model_name, base_chunk_id + 50)
    port = reserve_free_port()
    cfg = _TestBorrowingConfig(
        peer_mq_server_url=f"grpc://127.0.0.1:{port}",
        lookup_timeout_s=20.0,
    )
    adapter = _TestBorrowingAdapter(
        cfg, read_window_s=1.0, owner_read_ttl_s=300.0
    )
    servicer = _ControllablePeerServicer()
    srv: grpc.Server | None = None
    try:
        obs["initial_healthy"] = adapter.report_status()["is_healthy"]
        # Peer is down -> trip unhealthy.
        t_trip = adapter.submit_lookup_and_lock_task([k0], {0: layout})
        bm_trip = poll_lookup(adapter, t_trip, timeout=5.0)
        obs["trip_popcount"] = bm_trip.popcount() if bm_trip is not None else -1
        wait_until(
            lambda: adapter.report_status()["is_healthy"] is False, timeout=2.0
        )
        obs["unhealthy_after_down"] = adapter.report_status()["is_healthy"]

        # Skipped lookup signals lookup_fd immediately.
        lfd = adapter.get_lookup_and_lock_event_fd()
        drain_fd(lfd)
        t_skip = adapter.submit_lookup_and_lock_task([k0], {0: layout})
        obs["skip_fd_ready"] = fd_ready(lfd, 0.0)
        bm_skip = adapter.query_lookup_and_lock_result(t_skip)
        obs["skip_popcount"] = bm_skip.popcount() if bm_skip is not None else -1

        # Start server -> probe recovers health -> next lookup hits!
        srv = start_raw_grpc_peer(port, servicer)
        t_rec = time.monotonic()
        recovered = False
        while time.monotonic() - t_rec < 6.0:
            if adapter.report_status()["is_healthy"] is True:
                recovered = True
                break
            tid = adapter.submit_lookup_and_lock_task([k0], {0: layout})
            adapter.query_lookup_and_lock_result(tid)
            if wait_until(
                lambda: adapter.report_status()["is_healthy"] is True,
                timeout=0.25,
                interval=0.02,
            ):
                recovered = True
                break
        obs["recovered"] = recovered
        obs["healthy_after_recovery"] = adapter.report_status()["is_healthy"]
        obs["counts_at_recovery"] = servicer.snapshot()

        t_hit = adapter.submit_lookup_and_lock_task([k0], {0: layout})
        bm_hit = poll_lookup(adapter, t_hit, timeout=5.0)
        obs["post_recovery_hit"] = bm_hit.popcount() if bm_hit is not None else -1
    finally:
        adapter.close()
        if srv is not None:
            srv.stop(grace=0)
    return obs


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    payload = json.loads(Path(args.input).read_text(encoding="utf-8"))
    run_nonce = payload["run_nonce"]
    seed = payload["seed"]
    model_name = payload["model_name"]
    base_chunk_id = int(payload["base_chunk_id"])

    init_event_bus(EventBusConfig())

    scenarios_fn: dict[str, Callable[[str, str, int], dict[str, Any]]] = {
        "s1_rpc_semantics": scenario_s1_rpc_semantics,
        "s2_down_peer_and_recovery": scenario_s2_down_peer_and_recovery,
        "s3_frozen_singleflight_and_reprobe": scenario_s3_frozen_singleflight_and_reprobe,
        "s4_non_unreachable_and_close": scenario_s4_non_unreachable_and_close,
        "s5_multi_peer_isolation": scenario_s5_multi_peer_isolation,
        "s6_borrowing_adapter_inherits": scenario_s6_borrowing_adapter_inherits,
    }

    scenarios_out: dict[str, Any] = {}
    errors_out: dict[str, str] = {}
    timings_out: dict[str, float] = {}

    for name, fn in scenarios_fn.items():
        t0 = time.monotonic()
        try:
            scenarios_out[name] = fn(seed, model_name, base_chunk_id)
        except Exception:
            errors_out[name] = traceback.format_exc()
        finally:
            timings_out[name] = round(time.monotonic() - t0, 3)

    result = {
        "run_nonce": run_nonce,
        "scenarios": scenarios_out,
        "errors": errors_out,
        "timings": timings_out,
    }
    Path(args.output).write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
