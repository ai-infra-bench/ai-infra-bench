#!/usr/bin/env python3
"""Unprivileged observation-only worker for vllm-mooncake-eagle-mamba-partial-tail.

Executes candidate vLLM code strictly through Base-commit public APIs under
uid=65534 with an isolated Python environment and read-only candidate snapshot.
Never imports or inspects #60695-only/private symbols, never computes expected
values or pass/fail verdicts, and emits raw observations JSON only.
"""

from __future__ import annotations

import argparse
import copy
import ctypes
import json
import os
from pathlib import Path
import re
import sys
import threading
import traceback
import types
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock, patch

import torch


_KEY_RE = re.compile(r"@group:(\d+)@([0-9a-fA-F]+)$")


def _parse_key(key: str) -> dict[str, Any]:
    m = _KEY_RE.search(key)
    if m is None:
        return {"key": key, "group_id": None, "hash_hex": None}
    return {"key": key, "group_id": int(m.group(1)), "hash_hex": m.group(2).lower()}


class _DictStore:
    """In-memory MooncakeDistributedStore stand-in that copies real bytes."""

    def __init__(self) -> None:
        self._data: dict[str, bytes] = {}
        self.exists_calls: list[list[str]] = []
        self.put_calls: list[list[str]] = []
        self.get_calls: list[list[str]] = []
        self.put_payloads: dict[str, list[str]] = {}

    def reset_call_log(self) -> None:
        self.exists_calls.clear()
        self.put_calls.clear()
        self.get_calls.clear()

    def setup(self, *_args: Any, **_kwargs: Any) -> int:
        return 0

    def register_buffer(self, _addr: int, _length: int) -> int:
        return 0

    def batch_is_exist(self, keys: list[str]) -> list[int]:
        self.exists_calls.append(list(keys))
        return [1 if k in self._data else 0 for k in keys]

    def batch_put_from_multi_buffers(
        self,
        keys: list[str],
        addrs: list[list[int]],
        sizes: list[list[int]],
        *_args: Any,
        **_kwargs: Any,
    ) -> list[int]:
        self.put_calls.append(list(keys))
        out: list[int] = []
        for k, seg_addrs, seg_sizes in zip(keys, addrs, sizes, strict=True):
            chunks = [ctypes.string_at(int(a), int(s)) for a, s in zip(seg_addrs, seg_sizes, strict=True)]
            blob = b"".join(chunks)
            self._data[k] = blob
            self.put_payloads[k] = [c.hex() for c in chunks]
            out.append(len(blob))
        return out

    def batch_get_into_multi_buffers(
        self,
        keys: list[str],
        addrs: list[list[int]],
        sizes: list[list[int]],
        *_args: Any,
        **_kwargs: Any,
    ) -> list[int]:
        self.get_calls.append(list(keys))
        out: list[int] = []
        for k, seg_addrs, seg_sizes in zip(keys, addrs, sizes, strict=True):
            blob = self._data.get(k)
            if blob is None:
                out.append(-1)
                continue
            offset = 0
            for a, s in zip(seg_addrs, seg_sizes, strict=True):
                sz = int(s)
                chunk = blob[offset : offset + sz]
                if len(chunk) != sz:
                    out.append(-1)
                    break
                ctypes.memmove(int(a), chunk, sz)
                offset += sz
            else:
                out.append(offset)
        return out


class _NoopReplicateConfig:
    def __init__(self) -> None:
        self.group_ids = None


def _make_vllm_config(
    *,
    model_name: str,
    cache_block_size: int,
    prefix_match_unit: int | None,
    use_eagle: bool = False,
    kv_role: str = "kv_both",
    save_decode_cache: bool = False,
    tp_size: int = 1,
    tp_rank: int = 0,
    dcp_size: int = 1,
    world_size: int | None = None,
    num_gpu_blocks: int = 64,
) -> Any:
    cfg = MagicMock()
    cfg.cache_config.block_size = cache_block_size
    cfg.cache_config.num_gpu_blocks = num_gpu_blocks
    cfg.cache_config.hash_block_size = None
    cfg.cache_config.prefix_match_unit = prefix_match_unit
    cfg.cache_config.enable_prefix_caching = True
    cfg.cache_config.kv_cache_layout = None
    cfg.parallel_config.prefill_context_parallel_size = 1
    cfg.parallel_config.decode_context_parallel_size = dcp_size
    cfg.parallel_config.pipeline_parallel_size = 1
    cfg.parallel_config.tensor_parallel_size = tp_size
    cfg.parallel_config.world_size = tp_size if world_size is None else world_size
    cfg.parallel_config.rank = tp_rank
    cfg.parallel_config.data_parallel_rank_local = 0
    cfg.parallel_config.data_parallel_size_local = 1
    cfg.kv_transfer_config.kv_role = kv_role
    cfg.kv_transfer_config.kv_connector_extra_config = {
        "save_decode_cache": save_decode_cache,
        "load_async": True,
        "lookup_async": False,
        "enable_lookup": True,
    }
    cfg.kv_events_config = None
    cfg.model_config.model = f"/tmp/{model_name}"
    cfg.model_config.use_mla = False
    cfg.model_config.get_num_layers.return_value = 2
    cfg.model_config.get_total_num_kv_heads.return_value = 8
    cfg.model_config.max_model_len = 4096
    cfg.scheduler_config.max_num_batched_tokens = 8192
    cfg.scheduler_config.enable_chunked_prefill = True
    if use_eagle:
        spec_cfg = MagicMock()
        spec_cfg.use_eagle_block_drop.return_value = True
        cfg.speculative_config = spec_cfg
    else:
        cfg.speculative_config = None
    return cfg


def _make_kv_cache_config(
    groups: list[Any],
    *,
    num_blocks: int = 64,
    hash_block_size: int | None = None,
    cache_hit_alignment_tokens: int | None = None,
) -> Any:
    from vllm.v1.kv_cache_interface import KVCacheConfig, KVCacheTensor

    tensors = []
    for g in groups:
        spec = g.kv_cache_spec
        page = spec.page_size_bytes
        tensors.append(
            KVCacheTensor(
                size=num_blocks * page,
                layers=list(g.layer_names),
                layer_stride=num_blocks * page,
                block_stride=page,
            )
        )
    return KVCacheConfig(
        num_blocks=num_blocks,
        kv_cache_tensors=tensors,
        kv_cache_groups=groups,
        hash_block_size=hash_block_size,
        cache_hit_alignment_tokens=cache_hit_alignment_tokens,
    )


def _build_worker_with_store(
    vllm_config: Any,
    kv_cache_config: Any,
    store: _DictStore,
    *,
    tp_rank: int = 0,
    tp_size: int = 1,
    dcp_size: int = 1,
) -> Any:
    from vllm.distributed.kv_transfer.kv_connector.v1.mooncake.store import (
        worker as mooncake_store_worker,
    )

    fake_mooncake_store = types.ModuleType("mooncake.store")
    fake_mooncake_store.MooncakeDistributedStore = lambda: store  # type: ignore[attr-defined]
    fake_mooncake_store.ReplicateConfig = _NoopReplicateConfig  # type: ignore[attr-defined]

    with (
        patch.dict(sys.modules, {"mooncake.store": fake_mooncake_store}),
        patch.object(mooncake_store_worker, "MooncakeStoreConfig") as mcfg,
        patch.object(mooncake_store_worker, "LookupKeyServer"),
    ):
        sc = mcfg.load_from_config.return_value
        sc.metadata_server = ""
        sc.global_segment_size = 1 << 20
        sc.local_buffer_size = 1 << 20
        sc.protocol = "tcp"
        sc.device_name = ""
        sc.master_server_address = ""
        sc.mode = "embedded"
        sc.enable_offload = False
        with (
            patch(
                "vllm.distributed.kv_transfer.kv_connector.v1.mooncake.store.worker."
                "get_tensor_model_parallel_rank",
                return_value=tp_rank,
            ),
            patch(
                "vllm.distributed.kv_transfer.kv_connector.v1.mooncake.store.worker."
                "get_tensor_model_parallel_world_size",
                return_value=tp_size,
            ),
            patch(
                "vllm.distributed.kv_transfer.kv_connector.v1.mooncake.store.worker."
                "get_pcp_group"
            ) as mock_pcp,
            patch(
                "vllm.distributed.kv_transfer.kv_connector.v1.mooncake.store.worker."
                "get_dcp_group"
            ) as mock_dcp,
            patch(
                "vllm.distributed.kv_transfer.kv_connector.v1.mooncake.store.worker.get_ip",
                return_value="127.0.0.1",
            ),
        ):
            mock_pcp.return_value.world_size = 1
            mock_dcp.return_value.world_size = dcp_size
            worker = mooncake_store_worker.MooncakeStoreWorker(
                vllm_config, kv_cache_config=kv_cache_config
            )
    worker.store = store
    return worker


def _build_scheduler(
    vllm_config: Any,
    kv_cache_config: Any,
    *,
    block_pool: Any = None,
    lookup_client: Any = None,
) -> Any:
    from vllm.distributed.kv_transfer.kv_connector.v1.mooncake.store import (
        scheduler as mooncake_store_scheduler,
    )

    with patch.object(mooncake_store_scheduler, "LookupKeyClient") as mock_client_cls:
        if lookup_client is not None:
            mock_client_cls.return_value = lookup_client
        sched = mooncake_store_scheduler.MooncakeStoreScheduler(
            vllm_config, kv_cache_config
        )
    if block_pool is not None:
        sched.bind_gpu_block_pool(block_pool)
    return sched


def _make_send_thread(
    worker: Any,
    store: _DictStore,
    *,
    group_put_steps: list[int] | None = None,
    tp_rank: int | None = None,
) -> Any:
    from vllm.distributed.kv_transfer.kv_connector.v1.mooncake.store.worker import (
        KVCacheStoreSendingThread,
    )

    put_steps = (
        list(group_put_steps)
        if group_put_steps is not None
        else list(worker.group_tp_replication_factors)
    )
    return KVCacheStoreSendingThread(
        store=store,
        coord=worker.coord,
        token_databases=worker.token_dbs,
        block_size=worker.block_size,
        tp_rank=worker.tp_rank if tp_rank is None else tp_rank,
        group_put_steps=put_steps,
        kv_role=worker.kv_role,
        ready_event=threading.Event(),
        enable_kv_event=False,
        replicate_config=_NoopReplicateConfig(),
        group_participates=[True] * len(worker.token_dbs),
    )


def _make_recv_thread(worker: Any, store: _DictStore) -> Any:
    from vllm.distributed.kv_transfer.kv_connector.v1.mooncake.store.worker import (
        KVCacheStoreRecvingThread,
    )

    return KVCacheStoreRecvingThread(
        store=store,
        coord=worker.coord,
        token_databases=worker.token_dbs,
        block_size=worker.block_size,
        tp_rank=worker.tp_rank,
        ready_event=threading.Event(),
        group_participates=[True] * len(worker.token_dbs),
    )


def _attach_buffers(
    token_dbs: list[Any],
    buffers: list[torch.Tensor],
    block_bytes: int,
) -> None:
    for db, buf in zip(token_dbs, buffers, strict=True):
        db.set_kv_caches_base_addr([buf.data_ptr()])
        db.set_block_len([block_bytes])


def _fill_buffer_from_hex(buf: torch.Tensor, blocks_hex: dict[str, str]) -> None:
    buf.zero_()
    for idx_s, h in blocks_hex.items():
        idx = int(idx_s)
        raw = bytes.fromhex(h)
        buf[idx, : len(raw)].copy_(torch.frombuffer(bytearray(raw), dtype=torch.uint8))


def _hashes_from_hex(hex_list: list[str]) -> list[Any]:
    from vllm.v1.core.kv_cache_utils import BlockHash

    return [BlockHash(bytes.fromhex(h)) for h in hex_list]


def _make_block_state(
    block_ids_map: dict[str, tuple[list[int], ...]],
    offloads: dict[str, list[tuple[int, int, int]]] | None = None,
) -> Any:
    return SimpleNamespace(
        boundary_state_offloads=offloads or {},
        get_block_ids=lambda rid: block_ids_map.get(rid),
    )


def _make_new_req_output(
    req_id: str,
    prompt_token_ids: list[int],
    block_ids: tuple[list[int], ...],
    num_computed_tokens: int,
    num_scheduled_tokens: int,
    *,
    prefill_token_ids: list[int] | None = None,
    block_state: Any = None,
    finished_req_ids: set[str] | None = None,
) -> Any:
    new_req = SimpleNamespace(
        req_id=req_id,
        num_computed_tokens=num_computed_tokens,
        prompt_token_ids=prompt_token_ids,
        prefill_token_ids=prefill_token_ids,
        block_ids=block_ids,
    )
    return SimpleNamespace(
        finished_req_ids=finished_req_ids or set(),
        preempted_req_ids=set(),
        scheduled_new_reqs=[new_req],
        scheduled_cached_reqs=SimpleNamespace(
            req_ids=[],
            new_block_ids=[],
            num_computed_tokens=[],
            resumed_req_ids=set(),
        ),
        num_scheduled_tokens={req_id: num_scheduled_tokens},
        scheduled_spec_decode_tokens={},
        kv_connector_block_state=block_state,
    )


def _make_cached_req_output(
    req_id: str,
    num_computed_tokens: int,
    num_scheduled_tokens: int,
    *,
    new_block_ids: tuple[list[int], ...] = (),
    resumed_req_ids: set[str] | None = None,
    block_state: Any = None,
    finished_req_ids: set[str] | None = None,
) -> Any:
    return SimpleNamespace(
        finished_req_ids=finished_req_ids or set(),
        preempted_req_ids=set(),
        scheduled_new_reqs=[],
        scheduled_cached_reqs=SimpleNamespace(
            req_ids=[req_id],
            new_block_ids=[new_block_ids],
            num_computed_tokens=[num_computed_tokens],
            resumed_req_ids=resumed_req_ids or set(),
        ),
        num_scheduled_tokens={req_id: num_scheduled_tokens},
        scheduled_spec_decode_tokens={},
        kv_connector_block_state=block_state,
    )


def _make_finished_output(finished_req_ids: set[str]) -> Any:
    return SimpleNamespace(
        finished_req_ids=finished_req_ids,
        preempted_req_ids=set(),
        scheduled_new_reqs=[],
        scheduled_cached_reqs=SimpleNamespace(
            req_ids=[],
            new_block_ids=[],
            num_computed_tokens=[],
            resumed_req_ids=set(),
        ),
        num_scheduled_tokens={},
        scheduled_spec_decode_tokens={},
        kv_connector_block_state=None,
    )


def _make_request_obj(
    req_id: str,
    all_token_ids: list[int],
    block_hashes: list[Any],
    *,
    num_prompt_tokens: int,
    num_computed_tokens: int = 0,
) -> Any:
    return SimpleNamespace(
        request_id=req_id,
        all_token_ids=all_token_ids,
        block_hashes=block_hashes,
        num_prompt_tokens=num_prompt_tokens,
        num_tokens=len(all_token_ids),
        num_computed_tokens=num_computed_tokens,
        num_output_placeholders=0,
    )


def _drain_send(send_thread: Any, meta: Any) -> list[int]:
    job_ids: list[int] = []
    for req_meta in meta.requests:
        if req_meta.can_save:
            send_thread.add_request(req_meta)
            queued = send_thread.request_queue.get()
            send_thread._handle_request(queued)
            if req_meta.store_job_id is not None:
                job_ids.append(req_meta.store_job_id)
    return job_ids


def _ack_jobs(scheduler: Any, completed: dict[int, int]) -> None:
    from vllm.distributed.kv_transfer.kv_connector.v1.mooncake.store.data import (
        MooncakeStoreWorkerMetadata,
    )
    from vllm.v1.outputs import KVConnectorOutput

    scheduler.update_connector_output(
        KVConnectorOutput(
            kv_connector_worker_meta=MooncakeStoreWorkerMetadata(
                completed_saves=dict(completed)
            )
        )
    )


def _make_blocks_wrapper(block_ids: tuple[list[int], ...]) -> Any:
    return SimpleNamespace(
        get_block_ids=lambda group_ids=None: (
            block_ids
            if group_ids is None
            else tuple(block_ids[g] for g in group_ids)
        )
    )


def _make_hybrid_groups(
    full_bs: int,
    mamba_bs: int,
    *,
    full_eagle: bool = False,
    mamba_eagle: bool = False,
) -> list[Any]:
    from vllm.v1.kv_cache_interface import (
        FullAttentionSpec,
        KVCacheGroupSpec,
        MambaSpec,
    )

    full = FullAttentionSpec(
        block_size=full_bs, num_kv_heads=8, head_size=64, dtype=None
    )
    mamba = MambaSpec(
        block_size=mamba_bs,
        shapes=((1, 1),),
        dtypes=(torch.float32,),
        mamba_cache_mode="align",
    )
    return [
        KVCacheGroupSpec(["L0"], full, is_eagle_group=full_eagle),
        KVCacheGroupSpec(["L1"], mamba, is_eagle_group=mamba_eagle),
    ]


def _run_roundtrip_subcase(cfg: dict[str, Any]) -> dict[str, Any]:
    from vllm.v1.core.block_pool import BlockPool

    full_bs = cfg["full_bs"]
    mamba_bs = cfg["mamba_bs"]
    hash_bs = cfg["hash_bs"]
    prompt_tokens = cfg["prompt_tokens"]
    use_eagle = cfg["use_eagle"]
    block_bytes = cfg["block_bytes"]
    cow_blk = cfg["cow_blk"]
    boundary = cfg["boundary"]
    num_blocks = cfg["num_blocks"]
    prod_fa_ids = cfg["prod_fa_ids"]
    prod_mamba_ids = cfg["prod_mamba_ids"]
    recv_fa_ids = cfg["recv_fa_ids"]
    recv_mamba_ids = cfg["recv_mamba_ids"]
    hs = _hashes_from_hex(cfg["hashes"])

    groups = _make_hybrid_groups(full_bs, mamba_bs, full_eagle=use_eagle)
    vllm_cfg = _make_vllm_config(
        model_name=cfg["model_name"],
        cache_block_size=16,
        prefix_match_unit=hash_bs,
        use_eagle=use_eagle,
        num_gpu_blocks=num_blocks,
    )
    kv_cfg = _make_kv_cache_config(
        groups,
        num_blocks=num_blocks,
        hash_block_size=hash_bs,
        cache_hit_alignment_tokens=hash_bs,
    )

    store = _DictStore()
    worker = _build_worker_with_store(vllm_cfg, kv_cfg, store)

    prod_fa_buf = torch.zeros((num_blocks, block_bytes), dtype=torch.uint8)
    prod_mamba_buf = torch.zeros((num_blocks, block_bytes), dtype=torch.uint8)
    _fill_buffer_from_hex(prod_fa_buf, cfg["fa_blocks_hex"])
    _fill_buffer_from_hex(prod_mamba_buf, cfg["mamba_blocks_hex"])
    _attach_buffers(worker.token_dbs, [prod_fa_buf, prod_mamba_buf], block_bytes)

    pool = BlockPool(num_gpu_blocks=num_blocks, enable_caching=True, hash_block_size=hash_bs)
    sched = _build_scheduler(vllm_cfg, kv_cfg, block_pool=pool)

    req_id = cfg["req_id"]
    req_obj = _make_request_obj(
        req_id, list(range(prompt_tokens)), hs, num_prompt_tokens=prompt_tokens
    )
    block_ids = (list(prod_fa_ids), list(prod_mamba_ids))
    owned = sorted({b for grp in block_ids for b in grp if b != 0} | ({cow_blk} if cow_blk else set()))
    pool.touch([pool.blocks[i] for i in owned])

    sched.update_state_after_alloc(req_obj, _make_blocks_wrapper(block_ids), 0)
    offloads = {req_id: [(1, cow_blk, boundary)]} if boundary is not None and cow_blk is not None else {}
    meta = sched.build_connector_meta(
        _make_new_req_output(
            req_id,
            list(range(prompt_tokens)),
            block_ids,
            0,
            prompt_tokens,
            block_state=_make_block_state({req_id: block_ids}, offloads),
        )
    )

    send = _make_send_thread(worker, store)
    job_ids = _drain_send(send, meta)
    stored_keys = [_parse_key(k) for k in sorted(store._data.keys())]

    # Clear local KV tensors completely before lookup and load.
    prod_fa_buf.zero_()
    prod_mamba_buf.zero_()

    lookup_res = worker.lookup(num_tokens=prompt_tokens, block_hashes=hs)
    hit_length = lookup_res.hit_length
    tail_bounds = [
        {"group_id": tb.group_id, "num_tokens": tb.num_tokens}
        for tb in lookup_res.tail_key_boundaries
    ]

    # Also restore into completely separate consumer buffers via RecvingThread.
    recv_fa_buf = torch.zeros((num_blocks, block_bytes), dtype=torch.uint8)
    recv_mamba_buf = torch.zeros((num_blocks, block_bytes), dtype=torch.uint8)
    _attach_buffers(worker.token_dbs, [recv_fa_buf, recv_mamba_buf], block_bytes)

    restored_fa: dict[str, str] = {}
    restored_mamba: dict[str, str] = {}
    if hit_length > 0:
        consumer_cfg = _make_vllm_config(
            model_name=cfg["model_name"],
            cache_block_size=16,
            prefix_match_unit=hash_bs,
            use_eagle=use_eagle,
            kv_role="kv_consumer",
            num_gpu_blocks=num_blocks,
        )
        stub_client = MagicMock()
        stub_client.lookup.return_value = lookup_res
        consumer_sched = _build_scheduler(
            consumer_cfg, kv_cfg, block_pool=pool, lookup_client=stub_client
        )
        recv_req_id = f"{req_id}-recv"
        recv_req = _make_request_obj(
            recv_req_id, list(range(prompt_tokens)), hs, num_prompt_tokens=prompt_tokens
        )
        matched, _ = consumer_sched.get_num_new_matched_tokens(recv_req, 0)
        recv_block_ids = (list(recv_fa_ids), list(recv_mamba_ids))
        consumer_sched.update_state_after_alloc(
            recv_req, _make_blocks_wrapper(recv_block_ids), matched or 0
        )
        recv_meta = consumer_sched.build_connector_meta(
            _make_new_req_output(
                recv_req_id,
                list(range(prompt_tokens)),
                recv_block_ids,
                0,
                max(1, prompt_tokens - (matched or 0)),
            )
        )
        recv_thread = _make_recv_thread(worker, store)
        for rm in recv_meta.requests:
            if rm.load_spec is not None and rm.load_spec.can_load:
                rm.load_spec.token_len = rm.load_spec.kvpool_cached_tokens
                recv_thread.request_queue.put(rm)
                recv_thread._handle_request(recv_thread.request_queue.get())
        for idx, bid in enumerate(recv_fa_ids):
            restored_fa[str(idx)] = bytes(recv_fa_buf[bid].tolist()).hex()
        for idx, bid in enumerate(recv_mamba_ids):
            restored_mamba[str(idx)] = bytes(recv_mamba_buf[bid].tolist()).hex()

    return {
        "job_count": len(job_ids),
        "stored_keys": stored_keys,
        "lookup_hit_length": hit_length,
        "tail_key_boundaries": tail_bounds,
        "restored_fa": restored_fa,
        "restored_mamba": restored_mamba,
    }


def case_e2e_eagle_mamba_partial_tail_roundtrip(p: dict[str, Any]) -> dict[str, Any]:
    from vllm.distributed.kv_transfer.kv_connector.v1.mooncake.store.coordinator import (
        ExternalCachedBlockPool,
    )

    out: dict[str, Any] = {}
    for sub in ("full4", "full16"):
        out[sub] = _run_roundtrip_subcase(p[sub])

    # Verify EAGLE proof peek bound when max_length == len(hashes) * hash_bs - 1
    peek_cfg = p["peek"]
    hash_bs = peek_cfg["hash_bs"]
    groups = _make_hybrid_groups(
        peek_cfg["full_bs"], peek_cfg["mamba_bs"], full_eagle=True
    )
    vllm_cfg = _make_vllm_config(
        model_name=peek_cfg["model_name"],
        cache_block_size=16,
        prefix_match_unit=hash_bs,
        use_eagle=True,
        num_gpu_blocks=64,
    )
    kv_cfg = _make_kv_cache_config(
        groups,
        num_blocks=64,
        hash_block_size=hash_bs,
        cache_hit_alignment_tokens=hash_bs,
    )
    worker = _build_worker_with_store(vllm_cfg, kv_cfg, _DictStore())
    hs = _hashes_from_hex(peek_cfg["hashes"])
    exists = {(g, bytes(h)) for g in range(2) for h in hs}
    ext_pool = ExternalCachedBlockPool(hash_block_size=hash_bs, exists=exists)
    _, peek_hit = worker.coord.find_longest_cache_hit(
        hs, peek_cfg["max_length"], ext_pool
    )
    out["peek_hit_length"] = peek_hit
    return out


def case_sub_block_short_prompt_eagle_mamba(p: dict[str, Any]) -> dict[str, Any]:
    return {
        "eagle": _run_roundtrip_subcase(p["eagle"]),
        "non_eagle": _run_roundtrip_subcase(p["non_eagle"]),
    }


def case_chunked_prefill_delayed_eagle_proof(p: dict[str, Any]) -> dict[str, Any]:
    from vllm.v1.core.block_pool import BlockPool

    hash_bs = p["hash_bs"]
    block_bytes = p["block_bytes"]
    num_blocks = p["num_blocks"]
    cow_blk = p["cow_blk"]
    req_id = p["req_id"]
    hs = _hashes_from_hex(p["hashes"])
    groups = _make_hybrid_groups(4, 16, full_eagle=True)
    vllm_cfg = _make_vllm_config(
        model_name=p["model_name"],
        cache_block_size=16,
        prefix_match_unit=hash_bs,
        use_eagle=True,
        num_gpu_blocks=num_blocks,
    )
    kv_cfg = _make_kv_cache_config(
        groups,
        num_blocks=num_blocks,
        hash_block_size=hash_bs,
        cache_hit_alignment_tokens=hash_bs,
    )
    store = _DictStore()
    worker = _build_worker_with_store(vllm_cfg, kv_cfg, store)
    fa_buf = torch.zeros((num_blocks, block_bytes), dtype=torch.uint8)
    mamba_buf = torch.zeros((num_blocks, block_bytes), dtype=torch.uint8)
    _fill_buffer_from_hex(fa_buf, p["fa_blocks_hex"])
    _fill_buffer_from_hex(mamba_buf, p["mamba_blocks_hex"])
    _attach_buffers(worker.token_dbs, [fa_buf, mamba_buf], block_bytes)

    pool = BlockPool(num_gpu_blocks=num_blocks, enable_caching=True, hash_block_size=hash_bs)
    sched = _build_scheduler(vllm_cfg, kv_cfg, block_pool=pool)
    block_ids = (list(p["fa_ids"]), list(p["mamba_ids"]))
    owned = sorted({b for grp in block_ids for b in grp if b != 0} | {cow_blk})
    pool.touch([pool.blocks[i] for i in owned])

    req_obj = _make_request_obj(req_id, list(range(13)), hs, num_prompt_tokens=13)
    sched.update_state_after_alloc(req_obj, _make_blocks_wrapper(block_ids), 0)

    # Step 1: computes tokens [0, 8) and hands off Mamba checkpoint at 8.
    meta1 = sched.build_connector_meta(
        _make_new_req_output(
            req_id,
            list(range(13)),
            block_ids,
            0,
            8,
            block_state=_make_block_state({req_id: block_ids}, {req_id: [(1, cow_blk, 8)]}),
        )
    )
    send = _make_send_thread(worker, store)
    store.reset_call_log()
    _drain_send(send, meta1)
    step1_put_keys = [_parse_key(k) for batch in store.put_calls for k in batch]
    step1_store_keys = [_parse_key(k) for k in sorted(store._data.keys())]
    lookup_after_step1 = worker.lookup(num_tokens=13, block_hashes=hs).hit_length

    # Step 2: completes tokens [8, 13) with NO second Mamba handoff.
    req_obj.num_computed_tokens = 8
    meta2 = sched.build_connector_meta(
        _make_cached_req_output(
            req_id,
            8,
            5,
            block_state=_make_block_state({req_id: block_ids}, {}),
        )
    )
    store.reset_call_log()
    _drain_send(send, meta2)
    step2_put_keys = [_parse_key(k) for batch in store.put_calls for k in batch]
    step2_exists_keys = [_parse_key(k) for batch in store.exists_calls for k in batch]
    lookup_after_step2 = worker.lookup(num_tokens=13, block_hashes=hs).hit_length
    proof_payloads = {
        k: v for k, v in store.put_payloads.items()
    }

    return {
        "step1_put_keys": step1_put_keys,
        "step1_store_keys": step1_store_keys,
        "lookup_after_step1": lookup_after_step1,
        "step2_put_keys": step2_put_keys,
        "step2_exists_keys": step2_exists_keys,
        "lookup_after_step2": lookup_after_step2,
        "put_payloads": proof_payloads,
    }


def case_exact_once_tail_across_decode_saves(p: dict[str, Any]) -> dict[str, Any]:
    from vllm.v1.core.block_pool import BlockPool

    hash_bs = p["hash_bs"]
    block_bytes = p["block_bytes"]
    num_blocks = p["num_blocks"]
    req_id = p["req_id"]
    hs = _hashes_from_hex(p["hashes"])
    groups = _make_hybrid_groups(16, 16, full_eagle=False)
    vllm_cfg = _make_vllm_config(
        model_name=p["model_name"],
        cache_block_size=16,
        prefix_match_unit=hash_bs,
        use_eagle=False,
        save_decode_cache=True,
        num_gpu_blocks=num_blocks,
    )
    kv_cfg = _make_kv_cache_config(
        groups,
        num_blocks=num_blocks,
        hash_block_size=hash_bs,
        cache_hit_alignment_tokens=hash_bs,
    )
    store = _DictStore()
    worker = _build_worker_with_store(vllm_cfg, kv_cfg, store)
    fa_buf = torch.zeros((num_blocks, block_bytes), dtype=torch.uint8)
    mamba_buf = torch.zeros((num_blocks, block_bytes), dtype=torch.uint8)
    _fill_buffer_from_hex(fa_buf, p["fa_blocks_hex"])
    _attach_buffers(worker.token_dbs, [fa_buf, mamba_buf], block_bytes)

    pool = BlockPool(num_gpu_blocks=num_blocks, enable_caching=True, hash_block_size=hash_bs)
    sched = _build_scheduler(vllm_cfg, kv_cfg, block_pool=pool)
    block_ids = (list(p["fa_ids"]), list(p["mamba_ids"]))
    owned = sorted({b for grp in block_ids for b in grp if b != 0})
    pool.touch([pool.blocks[i] for i in owned])

    req_obj = _make_request_obj(req_id, list(range(48)), hs, num_prompt_tokens=45)
    sched.update_state_after_alloc(req_obj, _make_blocks_wrapper(block_ids), 0)
    send = _make_send_thread(worker, store)

    # Step 1: 0 -> 44 (not yet completing 45-token prompt).
    meta1 = sched.build_connector_meta(
        _make_new_req_output(
            req_id,
            list(range(45)),
            block_ids,
            0,
            44,
            block_state=_make_block_state({req_id: block_ids}, {}),
        )
    )
    store.reset_call_log()
    _drain_send(send, meta1)
    step1_put_keys = [_parse_key(k) for batch in store.put_calls for k in batch]

    # Step 2: 44 -> 45 (completes prompt; tail at 44 may emit in step 1 or step 2, once total).
    req_obj.num_computed_tokens = 44
    meta2 = sched.build_connector_meta(
        _make_cached_req_output(
            req_id,
            44,
            1,
            block_state=_make_block_state({req_id: block_ids}, {}),
        )
    )
    store.reset_call_log()
    _drain_send(send, meta2)
    step2_put_keys = [_parse_key(k) for batch in store.put_calls for k in batch]
    step2_exists_keys = [_parse_key(k) for batch in store.exists_calls for k in batch]

    # Step 3: 45 -> 48 (decode crossing normal save boundary 48 -> must NOT re-emit 44).
    req_obj.num_computed_tokens = 45
    meta3 = sched.build_connector_meta(
        _make_cached_req_output(
            req_id,
            45,
            3,
            block_state=_make_block_state({req_id: block_ids}, {}),
        )
    )
    store.reset_call_log()
    _drain_send(send, meta3)
    step3_put_keys = [_parse_key(k) for batch in store.put_calls for k in batch]
    step3_exists_keys = [_parse_key(k) for batch in store.exists_calls for k in batch]

    return {
        "step1_put_keys": step1_put_keys,
        "step2_put_keys": step2_put_keys,
        "step2_exists_keys": step2_exists_keys,
        "step3_put_keys": step3_put_keys,
        "step3_exists_keys": step3_exists_keys,
    }


def case_async_block_pool_pinning_finished_tail(p: dict[str, Any]) -> dict[str, Any]:
    from vllm.v1.core.block_pool import BlockPool

    results: list[dict[str, Any]] = []
    for sub in p["subcases"]:
        attn_bs = sub["attention_block_size"]
        use_eagle = sub["use_eagle"]
        num_workers = sub["num_workers"]
        prompt_tokens = sub["prompt_tokens"]
        cow_blk = sub["cow_blk"]
        boundary = sub["boundary"]
        req_id = sub["req_id"]
        num_blocks = 64
        block_bytes = sub["block_bytes"]
        hs = _hashes_from_hex(sub["hashes"])
        attention_ids = list(sub["attention_ids"])
        mamba_ids = [cow_blk]
        block_ids = (attention_ids, mamba_ids)
        owned_ids = attention_ids + [cow_blk]

        groups = _make_hybrid_groups(attn_bs, 16, full_eagle=use_eagle)
        vllm_cfg = _make_vllm_config(
            model_name=sub["model_name"],
            cache_block_size=16,
            prefix_match_unit=4,
            use_eagle=use_eagle,
            world_size=num_workers,
            num_gpu_blocks=num_blocks,
        )
        kv_cfg = _make_kv_cache_config(
            groups,
            num_blocks=num_blocks,
            hash_block_size=4,
            cache_hit_alignment_tokens=4,
        )
        store = _DictStore()
        worker = _build_worker_with_store(vllm_cfg, kv_cfg, store)
        fa_buf = torch.zeros((num_blocks, block_bytes), dtype=torch.uint8)
        mamba_buf = torch.zeros((num_blocks, block_bytes), dtype=torch.uint8)
        _attach_buffers(worker.token_dbs, [fa_buf, mamba_buf], block_bytes)

        pool = BlockPool(num_gpu_blocks=num_blocks, enable_caching=True, hash_block_size=4)
        sched = _build_scheduler(vllm_cfg, kv_cfg, block_pool=pool)

        req_obj = _make_request_obj(
            req_id, list(range(prompt_tokens)), hs, num_prompt_tokens=prompt_tokens
        )
        pool.touch([pool.blocks[i] for i in owned_ids])
        sched.update_state_after_alloc(req_obj, _make_blocks_wrapper(block_ids), 0)

        # Register tracker with a chunk strictly below boundary (and proof/prompt_tokens)
        # so partial tail is not prematurely marked sent before register_finished_partial_tail runs.
        pre_chunk = max(1, (boundary // 16) * 16)
        meta1 = sched.build_connector_meta(
            _make_new_req_output(
                req_id,
                list(range(prompt_tokens)),
                block_ids,
                0,
                pre_chunk,
                block_state=_make_block_state({req_id: block_ids}, {}),
            )
        )
        for rm in meta1.requests:
            if rm.can_save and rm.store_job_id is not None:
                _ack_jobs(sched, {rm.store_job_id: num_workers})

        req_obj.num_computed_tokens = prompt_tokens
        delay_free = sched.register_finished_partial_tail(
            req_obj, block_ids, [(1, cow_blk, boundary)]
        )
        pool.free_blocks([pool.blocks[i] for i in owned_ids])
        refs_after_free = {str(i): pool.blocks[i].ref_cnt for i in owned_ids}
        null_ref_after_free = pool.blocks[0].ref_cnt
        pending_after_free = sched.has_pending_push_work()

        meta2 = sched.build_connector_meta(_make_finished_output({req_id}))
        send = _make_send_thread(worker, store)
        store.reset_call_log()
        job_ids = _drain_send(send, meta2)
        emitted_keys = [_parse_key(k) for batch in store.put_calls for k in batch]

        refs_after_acks: list[dict[str, Any]] = []
        for ack_idx in range(num_workers):
            _ack_jobs(sched, {job_ids[0]: 1})
            refs_after_acks.append(
                {
                    "ack_num": ack_idx + 1,
                    "refs": {str(i): pool.blocks[i].ref_cnt for i in owned_ids},
                    "has_pending": sched.has_pending_push_work(),
                }
            )

        results.append(
            {
                "label": sub["label"],
                "delay_free": delay_free,
                "refs_after_free": refs_after_free,
                "null_ref_after_free": null_ref_after_free,
                "pending_after_free": pending_after_free,
                "emitted_keys": emitted_keys,
                "job_count": len(job_ids),
                "refs_after_acks": refs_after_acks,
            }
        )
    return {"subcases": results}


def case_async_block_pool_pinning_normal_save(p: dict[str, Any]) -> dict[str, Any]:
    from vllm.v1.core.block_pool import BlockPool

    num_workers = p["num_workers"]
    num_blocks = 64
    block_bytes = p["block_bytes"]
    req_id = p["req_id"]
    hs = _hashes_from_hex(p["hashes"])
    fa_ids = list(p["fa_ids"])  # includes 0 (NULL_BLOCK_ID)
    mamba_ids = list(p["mamba_ids"])  # includes 0 (NULL_BLOCK_ID) and cow_blk
    cow_blk = p["cow_blk"]
    block_ids = (fa_ids, mamba_ids)
    owned_ids = sorted({b for grp in block_ids for b in grp if b != 0})

    groups = _make_hybrid_groups(16, 16, full_eagle=False)
    vllm_cfg = _make_vllm_config(
        model_name=p["model_name"],
        cache_block_size=16,
        prefix_match_unit=4,
        use_eagle=False,
        world_size=num_workers,
        num_gpu_blocks=num_blocks,
    )
    kv_cfg = _make_kv_cache_config(
        groups,
        num_blocks=num_blocks,
        hash_block_size=4,
        cache_hit_alignment_tokens=4,
    )
    store = _DictStore()
    worker = _build_worker_with_store(vllm_cfg, kv_cfg, store)
    fa_buf = torch.zeros((num_blocks, block_bytes), dtype=torch.uint8)
    mamba_buf = torch.zeros((num_blocks, block_bytes), dtype=torch.uint8)
    _fill_buffer_from_hex(fa_buf, p["fa_blocks_hex"])
    _fill_buffer_from_hex(mamba_buf, p["mamba_blocks_hex"])
    _attach_buffers(worker.token_dbs, [fa_buf, mamba_buf], block_bytes)

    pool = BlockPool(num_gpu_blocks=num_blocks, enable_caching=True, hash_block_size=4)
    null_ref_before = pool.blocks[0].ref_cnt
    sched = _build_scheduler(vllm_cfg, kv_cfg, block_pool=pool)

    pool.touch([pool.blocks[i] for i in owned_ids])
    req_obj = _make_request_obj(req_id, list(range(48)), hs, num_prompt_tokens=48)
    sched.update_state_after_alloc(req_obj, _make_blocks_wrapper(block_ids), 0)
    meta = sched.build_connector_meta(
        _make_new_req_output(
            req_id,
            list(range(48)),
            block_ids,
            0,
            48,
            block_state=_make_block_state({req_id: block_ids}, {req_id: [(1, cow_blk, 32)]}),
        )
    )
    pool.free_blocks([pool.blocks[i] for i in owned_ids])
    refs_after_free = {str(i): pool.blocks[i].ref_cnt for i in owned_ids}
    null_ref_after_free = pool.blocks[0].ref_cnt
    pending_after_free = sched.has_pending_push_work()

    send = _make_send_thread(worker, store)
    store.reset_call_log()
    job_ids = _drain_send(send, meta)

    refs_after_acks: list[dict[str, Any]] = []
    for ack_idx in range(num_workers):
        _ack_jobs(sched, {job_ids[0]: 1})
        refs_after_acks.append(
            {
                "ack_num": ack_idx + 1,
                "refs": {str(i): pool.blocks[i].ref_cnt for i in owned_ids},
                "has_pending": sched.has_pending_push_work(),
            }
        )

    return {
        "null_ref_before": null_ref_before,
        "null_ref_after_free": null_ref_after_free,
        "refs_after_free": refs_after_free,
        "pending_after_free": pending_after_free,
        "job_count": len(job_ids),
        "put_payloads": store.put_payloads,
        "stored_keys": [_parse_key(k) for k in sorted(store._data.keys())],
        "refs_after_acks": refs_after_acks,
    }


def case_shared_prefix_junction_isolation(p: dict[str, Any]) -> dict[str, Any]:
    from vllm.v1.core.block_pool import BlockPool

    num_blocks = p["num_blocks"]
    block_bytes = p["block_bytes"]
    req_id = p["req_id"]
    hs = _hashes_from_hex(p["hashes"])
    fa_ids = list(p["fa_ids"])
    mamba_ids = list(p["mamba_ids"])
    cow_junction = p["cow_junction"]
    cow_tail = p["cow_tail"]
    block_ids = (fa_ids, mamba_ids)

    groups = _make_hybrid_groups(4, 16, full_eagle=True)
    vllm_cfg = _make_vllm_config(
        model_name=p["model_name"],
        cache_block_size=16,
        prefix_match_unit=4,
        use_eagle=True,
        num_gpu_blocks=num_blocks,
    )
    kv_cfg = _make_kv_cache_config(
        groups,
        num_blocks=num_blocks,
        hash_block_size=4,
        cache_hit_alignment_tokens=4,
    )
    store = _DictStore()
    worker = _build_worker_with_store(vllm_cfg, kv_cfg, store)
    fa_buf = torch.zeros((num_blocks, block_bytes), dtype=torch.uint8)
    mamba_buf = torch.zeros((num_blocks, block_bytes), dtype=torch.uint8)
    _fill_buffer_from_hex(fa_buf, p["fa_blocks_hex"])
    _fill_buffer_from_hex(mamba_buf, p["mamba_blocks_hex"])
    _attach_buffers(worker.token_dbs, [fa_buf, mamba_buf], block_bytes)

    pool = BlockPool(num_gpu_blocks=num_blocks, enable_caching=True, hash_block_size=4)
    sched = _build_scheduler(vllm_cfg, kv_cfg, block_pool=pool)
    owned = sorted({b for grp in block_ids for b in grp if b != 0} | {cow_junction, cow_tail})
    pool.touch([pool.blocks[i] for i in owned])

    req_obj = _make_request_obj(req_id, list(range(75)), hs, num_prompt_tokens=75)
    sched.update_state_after_alloc(req_obj, _make_blocks_wrapper(block_ids), 0)
    send = _make_send_thread(worker, store)

    # Step 1: normal prefill chunk [0, 40) (saves LCM [0, 32)) without junction offload.
    meta1 = sched.build_connector_meta(
        _make_new_req_output(
            req_id,
            list(range(75)),
            block_ids,
            0,
            40,
            block_state=_make_block_state({req_id: block_ids}, {}),
        )
    )
    store.reset_call_log()
    _drain_send(send, meta1)

    # Step 2: offload-only shared-prefix junction handoff at token 40 (!= checkpoint 68).
    req_obj.num_computed_tokens = 40
    meta2 = sched.build_connector_meta(
        _make_cached_req_output(
            req_id,
            40,
            0,
            block_state=_make_block_state(
                {req_id: block_ids}, {req_id: [(1, cow_junction, 40)]}
            ),
        )
    )
    store.reset_call_log()
    _drain_send(send, meta2)
    junction_put_keys = [_parse_key(k) for batch in store.put_calls for k in batch]
    junction_exists_keys = [_parse_key(k) for batch in store.exists_calls for k in batch]
    junction_payloads = dict(store.put_payloads)

    # Step 3: complete remaining prefill [40, 75) with prompt checkpoint handoff at 68.
    meta3 = sched.build_connector_meta(
        _make_cached_req_output(
            req_id,
            40,
            35,
            block_state=_make_block_state(
                {req_id: block_ids}, {req_id: [(1, cow_tail, 68)]}
            ),
        )
    )
    store.reset_call_log()
    _drain_send(send, meta3)
    final_put_keys = [_parse_key(k) for batch in store.put_calls for k in batch]
    final_payloads = dict(store.put_payloads)
    lookup_final = worker.lookup(num_tokens=75, block_hashes=hs).hit_length

    return {
        "junction_put_keys": junction_put_keys,
        "junction_exists_keys": junction_exists_keys,
        "junction_payloads": junction_payloads,
        "final_put_keys": final_put_keys,
        "final_payloads": final_payloads,
        "lookup_final": lookup_final,
    }


def case_preemption_resume_prompt_vs_prefill_end(p: dict[str, Any]) -> dict[str, Any]:
    from vllm.v1.core.block_pool import BlockPool

    num_blocks = p["num_blocks"]
    block_bytes = p["block_bytes"]
    req_id = p["req_id"]
    prompt_tokens = p["prompt_tokens"]  # 13 -> boundary 12 (non-EAGLE)
    prefill_end_tokens = p["prefill_end_tokens"]  # 37
    hs = _hashes_from_hex(p["hashes"])
    fa_ids = list(p["fa_ids"])
    mamba_ids = list(p["mamba_ids"])
    cow16, cow32, cow48 = p["cow16"], p["cow32"], p["cow48"]
    block_ids = (fa_ids, mamba_ids)

    groups = _make_hybrid_groups(16, 16, full_eagle=False)
    vllm_cfg = _make_vllm_config(
        model_name=p["model_name"],
        cache_block_size=16,
        prefix_match_unit=4,
        use_eagle=False,
        num_gpu_blocks=num_blocks,
    )
    kv_cfg = _make_kv_cache_config(
        groups,
        num_blocks=num_blocks,
        hash_block_size=4,
        cache_hit_alignment_tokens=4,
    )
    store = _DictStore()
    worker = _build_worker_with_store(vllm_cfg, kv_cfg, store)
    fa_buf = torch.zeros((num_blocks, block_bytes), dtype=torch.uint8)
    mamba_buf = torch.zeros((num_blocks, block_bytes), dtype=torch.uint8)
    _fill_buffer_from_hex(fa_buf, p["fa_blocks_hex"])
    _fill_buffer_from_hex(mamba_buf, p["mamba_blocks_hex"])
    _attach_buffers(worker.token_dbs, [fa_buf, mamba_buf], block_bytes)

    pool = BlockPool(num_gpu_blocks=num_blocks, enable_caching=True, hash_block_size=4)
    sched = _build_scheduler(vllm_cfg, kv_cfg, block_pool=pool)
    owned = sorted({b for grp in block_ids for b in grp if b != 0} | {cow16, cow32, cow48})
    pool.touch([pool.blocks[i] for i in owned])

    # Resumed request: original prompt length 13, resumed prefill_token_ids length 37.
    req_obj = _make_request_obj(
        req_id,
        list(range(prefill_end_tokens)),
        hs,
        num_prompt_tokens=prompt_tokens,
    )
    sched.update_state_after_alloc(req_obj, _make_blocks_wrapper(block_ids), 0)
    offloads = {req_id: [(1, cow16, 16), (1, cow32, 32), (1, cow48, 48)]}
    meta = sched.build_connector_meta(
        _make_new_req_output(
            req_id,
            list(range(prompt_tokens)),
            block_ids,
            0,
            prefill_end_tokens,
            prefill_token_ids=list(range(prefill_end_tokens)),
            block_state=_make_block_state({req_id: block_ids}, offloads),
        )
    )
    send = _make_send_thread(worker, store)
    store.reset_call_log()
    _drain_send(send, meta)

    return {
        "stored_keys": [_parse_key(k) for k in sorted(store._data.keys())],
        "put_payloads": dict(store.put_payloads),
    }


def case_multi_rank_tp_cdiv_and_dcp2_smaller_mamba(p: dict[str, Any]) -> dict[str, Any]:
    from vllm.v1.core.block_pool import BlockPool

    def run_tp_cdiv(sub: dict[str, Any]) -> dict[str, Any]:
        num_blocks = sub["num_blocks"]
        block_bytes = sub["block_bytes"]
        hs = _hashes_from_hex(sub["hashes"])
        fa_ids = list(sub["fa_ids"])
        mamba_ids = list(sub["mamba_ids"])
        cow_blk = sub["cow_blk"]
        boundary = sub["boundary"]
        prompt_tokens = sub["prompt_tokens"]
        block_ids = (fa_ids, mamba_ids)
        by_rank: dict[str, Any] = {}

        for tp_rank in (0, 1):
            groups = _make_hybrid_groups(sub["full_bs"], sub["mamba_bs"], full_eagle=False)
            vllm_cfg = _make_vllm_config(
                model_name=sub["model_name"],
                cache_block_size=16,
                prefix_match_unit=4,
                use_eagle=False,
                tp_size=2,
                tp_rank=tp_rank,
                world_size=2,
                num_gpu_blocks=num_blocks,
            )
            kv_cfg = _make_kv_cache_config(
                groups,
                num_blocks=num_blocks,
                hash_block_size=4,
                cache_hit_alignment_tokens=4,
            )
            store = _DictStore()
            worker = _build_worker_with_store(
                vllm_cfg, kv_cfg, store, tp_rank=tp_rank, tp_size=2
            )
            fa_buf = torch.zeros((num_blocks, block_bytes), dtype=torch.uint8)
            mamba_buf = torch.zeros((num_blocks, block_bytes), dtype=torch.uint8)
            _fill_buffer_from_hex(fa_buf, sub["fa_blocks_hex"])
            _fill_buffer_from_hex(mamba_buf, sub["mamba_blocks_hex"])
            _attach_buffers(worker.token_dbs, [fa_buf, mamba_buf], block_bytes)

            pool = BlockPool(num_gpu_blocks=num_blocks, enable_caching=True, hash_block_size=4)
            sched = _build_scheduler(vllm_cfg, kv_cfg, block_pool=pool)
            owned = sorted({b for grp in block_ids for b in grp if b != 0} | {cow_blk})
            pool.touch([pool.blocks[i] for i in owned])

            req_id = f"{sub['req_id']}-r{tp_rank}"
            req_obj = _make_request_obj(
                req_id, list(range(prompt_tokens)), hs, num_prompt_tokens=prompt_tokens
            )
            sched.update_state_after_alloc(req_obj, _make_blocks_wrapper(block_ids), 0)
            # Pre-step strictly below boundary (and proof/prompt_tokens) so
            # register_finished_partial_tail emits an offload-only ReqMeta
            # (token_len_chunk == 0), isolating boundary sharding.
            pre_chunk = max(1, (boundary // 16) * 16)
            meta1 = sched.build_connector_meta(
                _make_new_req_output(
                    req_id,
                    list(range(prompt_tokens)),
                    block_ids,
                    0,
                    pre_chunk,
                    block_state=_make_block_state({req_id: block_ids}, {}),
                )
            )
            for rm in meta1.requests:
                if rm.can_save and rm.store_job_id is not None:
                    _ack_jobs(sched, {rm.store_job_id: 2})

            req_obj.num_computed_tokens = prompt_tokens
            sched.register_finished_partial_tail(
                req_obj, block_ids, [(1, cow_blk, boundary)]
            )
            meta2 = sched.build_connector_meta(_make_finished_output({req_id}))
            send = _make_send_thread(
                worker, store, group_put_steps=[1, 2], tp_rank=tp_rank
            )
            store.reset_call_log()
            _drain_send(send, meta2)
            by_rank[str(tp_rank)] = {
                "put_keys": [_parse_key(k) for batch in store.put_calls for k in batch],
                "put_payloads": dict(store.put_payloads),
            }
        return by_rank

    # Sub-case C: lagging _saved_offset (0 vs 32) must still emit only LCM gap [32, proof_end).
    lag = p["lag"]
    lag_out: dict[str, Any] = {}
    for saved_offset in (0, 32):
        num_blocks = lag["num_blocks"]
        block_bytes = lag["block_bytes"]
        hs = _hashes_from_hex(lag["hashes"])
        fa_ids = list(lag["fa_ids"])
        cow_tail = lag["cow_tail"]
        block_ids = (fa_ids, [cow_tail])
        groups = _make_hybrid_groups(4, 16, full_eagle=True)
        vllm_cfg = _make_vllm_config(
            model_name=lag["model_name"],
            cache_block_size=16,
            prefix_match_unit=4,
            use_eagle=True,
            num_gpu_blocks=num_blocks,
        )
        kv_cfg = _make_kv_cache_config(
            groups,
            num_blocks=num_blocks,
            hash_block_size=4,
            cache_hit_alignment_tokens=4,
        )
        store = _DictStore()
        worker = _build_worker_with_store(vllm_cfg, kv_cfg, store)
        fa_buf = torch.zeros((num_blocks, block_bytes), dtype=torch.uint8)
        mamba_buf = torch.zeros((num_blocks, block_bytes), dtype=torch.uint8)
        _fill_buffer_from_hex(fa_buf, lag["fa_blocks_hex"])
        _fill_buffer_from_hex(mamba_buf, lag["mamba_blocks_hex"])
        _attach_buffers(worker.token_dbs, [fa_buf, mamba_buf], block_bytes)

        pool = BlockPool(num_gpu_blocks=num_blocks, enable_caching=True, hash_block_size=4)
        sched = _build_scheduler(vllm_cfg, kv_cfg, block_pool=pool)
        owned = sorted({b for grp in block_ids for b in grp if b != 0})
        pool.touch([pool.blocks[i] for i in owned])

        req_id = f"{lag['req_id']}-s{saved_offset}"
        req_obj = _make_request_obj(req_id, list(range(49)), hs, num_prompt_tokens=49)
        sched.update_state_after_alloc(req_obj, _make_blocks_wrapper(block_ids), 0)
        meta1 = sched.build_connector_meta(
            _make_new_req_output(
                req_id,
                list(range(49)),
                block_ids,
                0,
                32,
                block_state=_make_block_state({req_id: block_ids}, {}),
            )
        )
        for rm in meta1.requests:
            if rm.can_save and rm.store_job_id is not None:
                _ack_jobs(sched, {rm.store_job_id: 1})

        req_obj.num_computed_tokens = 49
        sched.register_finished_partial_tail(req_obj, block_ids, [(1, cow_tail, 44)])
        meta2 = sched.build_connector_meta(_make_finished_output({req_id}))
        send = _make_send_thread(worker, store)
        send._saved_offset[req_id] = saved_offset
        store.reset_call_log()
        _drain_send(send, meta2)
        lag_out[str(saved_offset)] = {
            "put_keys": [_parse_key(k) for batch in store.put_calls for k in batch],
        }

    return {
        "dcp2_boundary_44_mamba_8": run_tp_cdiv(p["non_multiple"]),
        "boundary_lt_block_size": run_tp_cdiv(p["lt_block"]),
        "lagging_saved_offset": lag_out,
    }


def case_core_alignment_propagation_and_scheduler_parity(p: dict[str, Any]) -> dict[str, Any]:
    from vllm.v1.engine import core as engine_core_mod
    from vllm.v1.kv_cache_interface import KVCacheConfig, KVCacheTensor

    groups = _make_hybrid_groups(16, 16, full_eagle=False)
    worker_cfg = _make_kv_cache_config(
        groups,
        num_blocks=64,
        hash_block_size=None,
        cache_hit_alignment_tokens=None,
    )
    vllm_cfg = _make_vllm_config(
        model_name=p["model_name"],
        cache_block_size=16,
        prefix_match_unit=4,
        use_eagle=False,
        num_gpu_blocks=64,
    )
    vllm_cfg.compilation_config.compilation_time = 0.0
    vllm_cfg.compilation_config.encoder_compilation_time = 0.0
    vllm_cfg.validate_block_size = MagicMock()

    fake_core = object.__new__(engine_core_mod.EngineCore)
    fake_executor = MagicMock()
    fake_executor.get_kv_cache_specs.return_value = [
        {"L0": groups[0].kv_cache_spec, "L1": groups[1].kv_cache_spec}
    ]
    fake_executor.get_supported_kv_cache_layouts.return_value = []
    fake_executor.determine_available_memory.return_value = [1 << 30]
    fake_core.model_executor = fake_executor

    kv_cache_configs_out: list[Any] = [worker_cfg]
    fake_layout = SimpleNamespace(name="NHD")

    with (
        patch.object(engine_core_mod, "register_all_kvcache_specs"),
        patch.object(engine_core_mod, "update_kv_cache_capacity"),
        patch.object(engine_core_mod, "resolve_kv_cache_layout", return_value=fake_layout),
        patch.object(
            engine_core_mod, "get_kv_cache_configs", return_value=kv_cache_configs_out
        ),
        patch.object(
            engine_core_mod,
            "generate_scheduler_kv_cache_config",
            side_effect=lambda cfgs: copy.deepcopy(cfgs[0]),
        ),
        patch.object(engine_core_mod.envs, "VLLM_ELASTIC_EP_SCALE_UP_LAUNCH", False),
    ):
        sched_kv_cfg = fake_core._initialize_kv_caches(vllm_cfg)

    core_propagation = {
        "distinct_objects": sched_kv_cfg is not kv_cache_configs_out[0],
        "worker_hash_block_size": kv_cache_configs_out[0].hash_block_size,
        "scheduler_hash_block_size": sched_kv_cfg.hash_block_size,
        "worker_cache_hit_alignment_tokens": kv_cache_configs_out[0].cache_hit_alignment_tokens,
        "scheduler_cache_hit_alignment_tokens": sched_kv_cfg.cache_hit_alignment_tokens,
    }

    # Scheduler parity across cache_hit_alignment_tokens in {8, 32, None}
    parity_groups = _make_hybrid_groups(32, 32, full_eagle=False)
    parity_results: dict[str, Any] = {}
    for alignment in (8, 32, None):
        cfg = _make_vllm_config(
            model_name=p["model_name"],
            cache_block_size=32,
            prefix_match_unit=8,
            use_eagle=False,
            num_gpu_blocks=128,
        )
        kv_cfg = KVCacheConfig(
            num_blocks=128,
            kv_cache_tensors=[
                KVCacheTensor(
                    size=128 * g.kv_cache_spec.page_size_bytes,
                    layers=list(g.layer_names),
                    layer_stride=128 * g.kv_cache_spec.page_size_bytes,
                    block_stride=g.kv_cache_spec.page_size_bytes,
                )
                for g in parity_groups
            ],
            kv_cache_groups=parity_groups,
            cache_hit_alignment_tokens=alignment,
        )
        sched = _build_scheduler(cfg, kv_cfg)
        worker = _build_worker_with_store(cfg, kv_cfg, _DictStore())
        key = "None" if alignment is None else str(alignment)
        parity_results[key] = {
            "scheduler_enable_partial_hash_hits": bool(sched.enable_partial_hash_hits),
            "worker_enable_partial_hash_hits": bool(worker.coord.enable_partial_hash_hits),
        }

    return {
        "core_propagation": core_propagation,
        "scheduler_parity": parity_results,
    }


def case_non_regression_suite(p: dict[str, Any]) -> dict[str, Any]:
    from vllm.v1.core.block_pool import BlockPool
    from vllm.v1.kv_cache_interface import (
        CircularBufferSpec,
        FullAttentionSpec,
        KVCacheGroupSpec,
        MambaSpec,
        SlidingWindowSpec,
    )

    out: dict[str, Any] = {}

    # (a) Non-EAGLE hybrid Full+Mamba partial-tail roundtrip (full=4, mamba=16, prompt=12 -> 8)
    out["non_eagle_hybrid"] = _run_roundtrip_subcase(p["non_eagle_hybrid"])

    # (b) Pure Full-Attention save -> lookup -> load
    fa_cfg = p["pure_full"]
    num_blocks = fa_cfg["num_blocks"]
    block_bytes = fa_cfg["block_bytes"]
    hs_fa = _hashes_from_hex(fa_cfg["hashes"])
    full_spec = FullAttentionSpec(block_size=16, num_kv_heads=8, head_size=64, dtype=None)
    fa_groups = [KVCacheGroupSpec(["L0"], full_spec)]
    vllm_fa = _make_vllm_config(
        model_name=fa_cfg["model_name"],
        cache_block_size=16,
        prefix_match_unit=None,
        num_gpu_blocks=num_blocks,
    )
    kv_fa = _make_kv_cache_config(
        fa_groups, num_blocks=num_blocks, hash_block_size=16, cache_hit_alignment_tokens=16
    )
    store_fa = _DictStore()
    worker_fa = _build_worker_with_store(vllm_fa, kv_fa, store_fa)
    buf_fa = torch.zeros((num_blocks, block_bytes), dtype=torch.uint8)
    _fill_buffer_from_hex(buf_fa, fa_cfg["fa_blocks_hex"])
    _attach_buffers(worker_fa.token_dbs, [buf_fa], block_bytes)
    pool_fa = BlockPool(num_gpu_blocks=num_blocks, enable_caching=True, hash_block_size=16)
    sched_fa = _build_scheduler(vllm_fa, kv_fa, block_pool=pool_fa)
    fa_ids = list(fa_cfg["fa_ids"])
    pool_fa.touch([pool_fa.blocks[i] for i in fa_ids])
    req_fa = _make_request_obj(fa_cfg["req_id"], list(range(64)), hs_fa, num_prompt_tokens=64)
    sched_fa.update_state_after_alloc(req_fa, _make_blocks_wrapper((fa_ids,)), 0)
    meta_fa = sched_fa.build_connector_meta(
        _make_new_req_output(
            fa_cfg["req_id"],
            list(range(64)),
            (fa_ids,),
            0,
            64,
            block_state=_make_block_state({fa_cfg["req_id"]: (fa_ids,)}, {}),
        )
    )
    _drain_send(_make_send_thread(worker_fa, store_fa), meta_fa)
    buf_fa.zero_()
    res_fa_65 = worker_fa.lookup(num_tokens=65, block_hashes=hs_fa)
    res_fa_64 = worker_fa.lookup(num_tokens=64, block_hashes=hs_fa)
    recv_buf_fa = torch.zeros((num_blocks, block_bytes), dtype=torch.uint8)
    _attach_buffers(worker_fa.token_dbs, [recv_buf_fa], block_bytes)
    recv_fa_ids = list(fa_cfg["recv_fa_ids"])
    stub_fa = MagicMock()
    stub_fa.lookup.return_value = res_fa_65
    vllm_fa_c = _make_vllm_config(
        model_name=fa_cfg["model_name"],
        cache_block_size=16,
        prefix_match_unit=None,
        kv_role="kv_consumer",
        num_gpu_blocks=num_blocks,
    )
    sched_fa_c = _build_scheduler(vllm_fa_c, kv_fa, block_pool=pool_fa, lookup_client=stub_fa)
    req_fa_c = _make_request_obj(f"{fa_cfg['req_id']}-c", list(range(65)), hs_fa, num_prompt_tokens=65)
    m_fa, _ = sched_fa_c.get_num_new_matched_tokens(req_fa_c, 0)
    sched_fa_c.update_state_after_alloc(req_fa_c, _make_blocks_wrapper((recv_fa_ids,)), m_fa or 0)
    rm_fa = sched_fa_c.build_connector_meta(
        _make_new_req_output(f"{fa_cfg['req_id']}-c", list(range(65)), (recv_fa_ids,), 0, 1)
    )
    recv_t_fa = _make_recv_thread(worker_fa, store_fa)
    for rm in rm_fa.requests:
        if rm.load_spec is not None and rm.load_spec.can_load:
            rm.load_spec.token_len = rm.load_spec.kvpool_cached_tokens
            recv_t_fa.request_queue.put(rm)
            recv_t_fa._handle_request(recv_t_fa.request_queue.get())
    out["pure_full"] = {
        "hit_65": res_fa_65.hit_length,
        "hit_64": res_fa_64.hit_length,
        "restored_fa": {str(i): bytes(recv_buf_fa[b].tolist()).hex() for i, b in enumerate(recv_fa_ids)},
    }

    # (c) SWA + Full HMA save -> evict pre-window SWA blocks -> lookup
    swa_cfg = p["swa_full"]
    hs_swa = _hashes_from_hex(swa_cfg["hashes"])
    full_s = FullAttentionSpec(block_size=16, num_kv_heads=8, head_size=64, dtype=None)
    swa_s = SlidingWindowSpec(
        block_size=16, num_kv_heads=8, head_size=64, dtype=None, sliding_window=32
    )
    swa_groups = [KVCacheGroupSpec(["L0"], full_s), KVCacheGroupSpec(["L1"], swa_s)]
    vllm_swa = _make_vllm_config(
        model_name=swa_cfg["model_name"],
        cache_block_size=16,
        prefix_match_unit=None,
        num_gpu_blocks=16,
    )
    kv_swa = _make_kv_cache_config(
        swa_groups, num_blocks=16, hash_block_size=16, cache_hit_alignment_tokens=16
    )
    store_swa = _DictStore()
    worker_swa = _build_worker_with_store(vllm_swa, kv_swa, store_swa)
    buf_s0 = torch.zeros((16, swa_cfg["block_bytes"]), dtype=torch.uint8)
    buf_s1 = torch.zeros((16, swa_cfg["block_bytes"]), dtype=torch.uint8)
    _attach_buffers(worker_swa.token_dbs, [buf_s0, buf_s1], swa_cfg["block_bytes"])
    pool_swa = BlockPool(num_gpu_blocks=16, enable_caching=True, hash_block_size=16)
    sched_swa = _build_scheduler(vllm_swa, kv_swa, block_pool=pool_swa)
    s_ids = ([1, 2, 3, 4], [1, 2, 3, 4])
    pool_swa.touch([pool_swa.blocks[i] for i in [1, 2, 3, 4]])
    req_swa = _make_request_obj(swa_cfg["req_id"], list(range(64)), hs_swa, num_prompt_tokens=64)
    sched_swa.update_state_after_alloc(req_swa, _make_blocks_wrapper(s_ids), 0)
    meta_swa = sched_swa.build_connector_meta(
        _make_new_req_output(
            swa_cfg["req_id"],
            list(range(64)),
            s_ids,
            0,
            64,
            block_state=_make_block_state({swa_cfg["req_id"]: s_ids}, {}),
        )
    )
    _drain_send(_make_send_thread(worker_swa, store_swa), meta_swa)
    hit_65_before = worker_swa.lookup(num_tokens=65, block_hashes=hs_swa).hit_length
    hit_64_before = worker_swa.lookup(num_tokens=64, block_hashes=hs_swa).hit_length
    for k in list(store_swa._data.keys()):
        if "@group:1@" in k and (
            k.endswith("@" + swa_cfg["hashes"][0].lower())
            or k.endswith("@" + swa_cfg["hashes"][1].lower())
        ):
            del store_swa._data[k]
    hit_65_after = worker_swa.lookup(num_tokens=65, block_hashes=hs_swa).hit_length
    hit_64_after = worker_swa.lookup(num_tokens=64, block_hashes=hs_swa).hit_length
    out["swa_full"] = {
        "hit_65_before": hit_65_before,
        "hit_64_before": hit_64_before,
        "hit_65_after": hit_65_after,
        "hit_64_after": hit_64_after,
    }

    # (d) Non-shareable scratch group (prefix_cacheable=False) with finer block size
    sc_cfg = p["scratch"]
    hs_sc = _hashes_from_hex(sc_cfg["hashes"])
    full_sc = FullAttentionSpec(block_size=16, num_kv_heads=8, head_size=64, dtype=None)
    mamba_sc = MambaSpec(
        block_size=16,
        shapes=((1, 1),),
        dtypes=(torch.float32,),
        mamba_cache_mode="align",
    )
    scratch_spec = CircularBufferSpec(
        block_size=4,
        num_kv_heads=2,
        head_size=64,
        head_size_v=0,
        dtype=torch.bfloat16,
    )
    sc_groups = [
        KVCacheGroupSpec(["L0"], full_sc),
        KVCacheGroupSpec(["L1"], mamba_sc),
        KVCacheGroupSpec(["L2"], scratch_spec),
    ]
    vllm_sc = _make_vllm_config(
        model_name=sc_cfg["model_name"],
        cache_block_size=16,
        prefix_match_unit=8,
        num_gpu_blocks=16,
    )
    kv_sc = _make_kv_cache_config(
        sc_groups, num_blocks=16, hash_block_size=8, cache_hit_alignment_tokens=8
    )
    store_sc = _DictStore()
    worker_sc = _build_worker_with_store(vllm_sc, kv_sc, store_sc)
    buf_sc0 = torch.zeros((16, sc_cfg["block_bytes"]), dtype=torch.uint8)
    buf_sc1 = torch.zeros((16, sc_cfg["block_bytes"]), dtype=torch.uint8)
    _attach_buffers(worker_sc.token_dbs, [buf_sc0, buf_sc1], sc_cfg["block_bytes"])
    pool_sc = BlockPool(num_gpu_blocks=16, enable_caching=True, hash_block_size=8)
    sched_sc = _build_scheduler(vllm_sc, kv_sc, block_pool=pool_sc)
    sc_ids = ([1], [2], [3, 4, 5])
    pool_sc.touch([pool_sc.blocks[i] for i in [1, 2, 7]])
    req_sc = _make_request_obj(sc_cfg["req_id"], list(range(12)), hs_sc, num_prompt_tokens=12)
    sched_sc.update_state_after_alloc(req_sc, _make_blocks_wrapper(sc_ids), 0)
    meta_sc = sched_sc.build_connector_meta(
        _make_new_req_output(
            sc_cfg["req_id"],
            list(range(12)),
            sc_ids,
            0,
            12,
            block_state=_make_block_state({sc_cfg["req_id"]: sc_ids}, {sc_cfg["req_id"]: [(1, 7, 8)]}),
        )
    )
    _drain_send(_make_send_thread(worker_sc, store_sc), meta_sc)
    out["scratch"] = {
        "num_token_dbs": len(worker_sc.token_dbs),
        "enable_partial_hash_hits": bool(worker_sc.coord.enable_partial_hash_hits),
        "hit_13": worker_sc.lookup(num_tokens=13, block_hashes=hs_sc).hit_length,
        "has_group2_key": any("@group:2@" in k for k in store_sc._data),
    }

    # (e) EAGLE flag set ONLY on the Mamba group
    em_cfg = p["eagle_mamba_only"]
    hs_em = _hashes_from_hex(em_cfg["hashes"])
    em_groups = _make_hybrid_groups(16, 16, full_eagle=False, mamba_eagle=True)
    vllm_em = _make_vllm_config(
        model_name=em_cfg["model_name"],
        cache_block_size=16,
        prefix_match_unit=4,
        use_eagle=True,
        num_gpu_blocks=64,
    )
    kv_em = _make_kv_cache_config(
        em_groups, num_blocks=64, hash_block_size=4, cache_hit_alignment_tokens=4
    )
    store_em = _DictStore()
    worker_em = _build_worker_with_store(vllm_em, kv_em, store_em)
    buf_em0 = torch.zeros((64, em_cfg["block_bytes"]), dtype=torch.uint8)
    buf_em1 = torch.zeros((64, em_cfg["block_bytes"]), dtype=torch.uint8)
    _fill_buffer_from_hex(buf_em0, em_cfg["fa_blocks_hex"])
    _fill_buffer_from_hex(buf_em1, em_cfg["mamba_blocks_hex"])
    _attach_buffers(worker_em.token_dbs, [buf_em0, buf_em1], em_cfg["block_bytes"])
    pool_em = BlockPool(num_gpu_blocks=64, enable_caching=True, hash_block_size=4)
    sched_em = _build_scheduler(vllm_em, kv_em, block_pool=pool_em)
    em_ids = (list(em_cfg["fa_ids"]), list(em_cfg["mamba_ids"]))
    cow_em = em_cfg["cow_blk"]
    pool_em.touch([pool_em.blocks[i] for i in sorted({*em_ids[0], *em_ids[1], cow_em})])
    req_em = _make_request_obj(em_cfg["req_id"], list(range(49)), hs_em, num_prompt_tokens=49)
    sched_em.update_state_after_alloc(req_em, _make_blocks_wrapper(em_ids), 0)
    meta_em1 = sched_em.build_connector_meta(
        _make_new_req_output(
            em_cfg["req_id"],
            list(range(49)),
            em_ids,
            0,
            32,
            block_state=_make_block_state({em_cfg["req_id"]: em_ids}, {}),
        )
    )
    send_em = _make_send_thread(worker_em, store_em)
    _drain_send(send_em, meta_em1)
    for rm in meta_em1.requests:
        if rm.can_save and rm.store_job_id is not None:
            _ack_jobs(sched_em, {rm.store_job_id: 1})
    req_em.num_computed_tokens = 49
    sched_em.register_finished_partial_tail(req_em, em_ids, [(1, cow_em, 44)])
    meta_em2 = sched_em.build_connector_meta(_make_finished_output({em_cfg["req_id"]}))
    store_em.reset_call_log()
    _drain_send(send_em, meta_em2)
    tail_keys_em = [_parse_key(k) for batch in store_em.put_calls for k in batch]
    buf_em0.zero_()
    buf_em1.zero_()
    out["eagle_mamba_only"] = {
        "tail_put_keys": tail_keys_em,
        "lookup_hit_49": worker_em.lookup(num_tokens=49, block_hashes=hs_em).hit_length,
    }

    return out


CASE_RUNNERS = {
    "e2e_eagle_mamba_partial_tail_roundtrip": case_e2e_eagle_mamba_partial_tail_roundtrip,
    "sub_block_short_prompt_eagle_mamba": case_sub_block_short_prompt_eagle_mamba,
    "chunked_prefill_delayed_eagle_proof": case_chunked_prefill_delayed_eagle_proof,
    "exact_once_tail_across_decode_saves": case_exact_once_tail_across_decode_saves,
    "async_block_pool_pinning_finished_tail": case_async_block_pool_pinning_finished_tail,
    "async_block_pool_pinning_normal_save": case_async_block_pool_pinning_normal_save,
    "shared_prefix_junction_isolation": case_shared_prefix_junction_isolation,
    "preemption_resume_prompt_vs_prefill_end": case_preemption_resume_prompt_vs_prefill_end,
    "multi_rank_tp_cdiv_and_dcp2_smaller_mamba": case_multi_rank_tp_cdiv_and_dcp2_smaller_mamba,
    "core_alignment_propagation_and_scheduler_parity": case_core_alignment_propagation_and_scheduler_parity,
    "non_regression_suite": case_non_regression_suite,
}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()

    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
    os.environ.setdefault("VLLM_TARGET_DEVICE", "cpu")

    payload = json.loads(args.input.read_text(encoding="utf-8"))
    run_nonce = payload["run_nonce"]
    params = payload["params"]

    cases_out: dict[str, dict[str, Any]] = {}
    for name, fn in CASE_RUNNERS.items():
        try:
            data = fn(params[name])
            cases_out[name] = {"ok": True, "data": data}
        except Exception as exc:
            cases_out[name] = {
                "ok": False,
                "error": f"{type(exc).__name__}: {exc}",
                "traceback": traceback.format_exc(),
            }

    out = {"run_nonce": run_nonce, "cases": cases_out}
    args.output.write_text(json.dumps(out), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
