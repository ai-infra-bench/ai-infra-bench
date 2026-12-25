#!/usr/bin/env python3
"""Unprivileged (uid=65534) observation-only worker for
vllm-kv-connector-forward-anchored-send.

Executes candidate vLLM code strictly through public base-commit APIs under a
read-only root snapshot of /workspace/vllm/vllm, completely offline, without
importing /workspace/vllm/tests or relying on PR-private internal names.
"""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import copy
import json
import logging
import os
from pathlib import Path
import queue
import tempfile
import threading
import time
import traceback
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import msgspec
import torch
import zmq.asyncio

from vllm.config import (
    AttentionConfig,
    CacheConfig,
    CUDAGraphMode,
    DeviceConfig,
    KVTransferConfig,
    ModelConfig,
    SchedulerConfig,
    VllmConfig,
    set_current_vllm_config,
)
from vllm.distributed.kv_transfer.kv_connector.v1.base import (
    KVConnectorBase_V1,
    KVConnectorMetadata,
    KVConnectorRole,
)
from vllm.distributed.kv_transfer.kv_connector.v1.mooncake import (
    mooncake_connector,
    transfer_engine_registry,
)
from vllm.distributed.kv_transfer.kv_connector.v1.mooncake.mooncake_connector import (
    MooncakeConnector,
    MooncakeConnectorMetadata,
    MooncakeXferMetadata,
    MooncakeXferResponse,
    TransferRegion,
)
from vllm.distributed.kv_transfer.kv_connector.v1.multi_connector import (
    MultiConnector,
)
from vllm.distributed.kv_transfer.kv_connector.v1.nixl import (
    NixlPushConnector,
    base_scheduler as nixl_base_scheduler,
    base_worker as nixl_base_worker,
    push_scheduler as nixl_push_scheduler,
    push_worker as nixl_push_worker,
)
from vllm.distributed.kv_transfer.kv_connector.v1.nixl.metadata import (
    PUSH_REG_NOTIF_PREFIX,
    NixlConnectorMetadata,
)
from vllm.sampling_params import SamplingParams
from vllm.utils.hashing import sha256
from vllm.v1.core.kv_cache_planning import get_kv_cache_config_from_groups
from vllm.v1.core.kv_cache_utils import (
    get_request_block_hasher,
    init_none_hash,
)
from vllm.v1.core.sched.async_scheduler import AsyncScheduler
from vllm.v1.core.sched.scheduler import Scheduler
from vllm.v1.core.single_type_kv_cache_manager import (
    FullAttentionManager,
    MambaManager,
    SlidingWindowManager,
)
from vllm.v1.kv_cache_interface import (
    AttentionSpec,
    KVCacheConfig,
    KVCacheGroup,
    KVCacheLayerConfig,
    KVCacheLayout,
    KVCacheMemory,
    KVCacheSpec,
    KVCacheStage,
    KVCacheViews,
    MambaSpec,
    MLAAttentionSpec,
)
from vllm.v1.outputs import KVConnectorOutput, ModelRunnerOutput
from vllm.v1.request import Request, RequestStatus
from vllm.v1.structured_output import StructuredOutputManager
from vllm.v1.worker.utils import allocate_kv_cache


# ---------------------------------------------------------------------------
# Standalone offline fixtures (no reliance on /workspace/vllm/tests)
# ---------------------------------------------------------------------------

_DUMMY_MODEL_DIR: Path | None = None
_NONE_HASH_INIT = False


def _ensure_dummy_model_dir(tmp_dir: Path) -> str:
    global _DUMMY_MODEL_DIR
    if _DUMMY_MODEL_DIR is None:
        mdir = tmp_dir / "dummy_opt_model"
        mdir.mkdir(parents=True, exist_ok=True)
        (mdir / "config.json").write_text(
            json.dumps(
                {
                    "architectures": ["OPTForCausalLM"],
                    "model_type": "opt",
                    "hidden_size": 64,
                    "num_hidden_layers": 2,
                    "num_attention_heads": 4,
                    "ffn_dim": 128,
                    "vocab_size": 1000,
                    "max_position_embeddings": 4096,
                    "word_embed_proj_dim": 64,
                }
            ),
            encoding="utf-8",
        )
        _DUMMY_MODEL_DIR = mdir
    return str(_DUMMY_MODEL_DIR)


def _make_vllm_config(
    tmp_dir: Path,
    *,
    kv_connector: str = "MooncakeConnector",
    kv_role: str = "kv_producer",
    async_scheduling: bool = False,
    max_num_batched_tokens: int = 64,
    block_size: int = 16,
    kv_connector_extra_config: dict[str, Any] | None = None,
    enable_kv_checksum: bool = False,
    pcp_size: int = 1,
    dcp_size: int = 1,
) -> VllmConfig:
    model_dir = _ensure_dummy_model_dir(tmp_dir)
    model_config = ModelConfig(
        model=model_dir,
        dtype="float16",
        seed=42,
        skip_tokenizer_init=True,
    )
    scheduler_config = SchedulerConfig(
        max_num_seqs=16,
        max_num_batched_tokens=max_num_batched_tokens,
        max_model_len=4096,
        enable_chunked_prefill=True,
        is_encoder_decoder=model_config.is_encoder_decoder,
        async_scheduling=async_scheduling,
    )
    cache_config = CacheConfig(
        block_size=block_size,
        gpu_memory_utilization=0.9,
        cache_dtype="auto",
        enable_prefix_caching=True,
    )
    cache_config.kv_cache_layout = "LBNHC"
    kv_transfer_config = KVTransferConfig(
        kv_connector=kv_connector,
        kv_role=kv_role,
        kv_connector_extra_config=kv_connector_extra_config or {},
        enable_kv_checksum=enable_kv_checksum,
    )
    with patch("vllm.triton_utils.HAS_TRITON", True):
        cfg = VllmConfig(
            scheduler_config=scheduler_config,
            model_config=model_config,
            cache_config=cache_config,
            kv_transfer_config=kv_transfer_config,
            device_config=DeviceConfig("cpu"),
            attention_config=AttentionConfig(),
        )
    cfg.parallel_config.prefill_context_parallel_size = pcp_size
    cfg.parallel_config.decode_context_parallel_size = dcp_size
    return cfg


def _make_group(
    layer_names: list[str],
    spec: KVCacheSpec,
    manager_cls: type | None = None,
    manager_config: Any = None,
) -> KVCacheGroup:
    if manager_cls is None:
        if isinstance(spec, MambaSpec):
            manager_cls = MambaManager
        else:
            manager_cls = FullAttentionManager
    if manager_config is None:
        manager_config = manager_cls.config()
    cfg = KVCacheLayerConfig(manager_config, spec)
    return KVCacheGroup.from_layers({name: cfg for name in layer_names})


def _as_single_stage(kv_cache_config: KVCacheConfig) -> KVCacheConfig:
    if kv_cache_config.pipeline_stages:
        return kv_cache_config
    groups = kv_cache_config.kv_cache_groups
    tensors = [t for t in kv_cache_config.kv_cache_tensors if not t.host_resident]
    kv_cache_config.global_kv_cache_groups = tuple(groups)
    kv_cache_config.pipeline_stages = (
        KVCacheStage(
            bytes_per_block=(
                tensors[0].size // kv_cache_config.num_blocks
                if tensors and kv_cache_config.num_blocks
                else sum(group.page_size_bytes for group in groups)
            ),
            layers=frozenset(name for g in groups for name in g.layer_names),
        ),
    )
    return kv_cache_config


def _create_scheduler(
    vllm_config: VllmConfig,
    *,
    num_blocks: int = 10000,
    kv_cache_config: KVCacheConfig | None = None,
    hash_block_size: int | None = None,
) -> Scheduler | AsyncScheduler:
    block_size = vllm_config.cache_config.block_size
    if kv_cache_config is None:
        kv_cache_config = KVCacheConfig(
            num_blocks=num_blocks,
            kv_cache_tensors=[],
            kv_cache_groups=[
                _make_group(
                    ["layer"],
                    AttentionSpec(
                        block_size=block_size,
                        num_kv_heads=1,
                        head_size=64,
                        dtype=torch.float16,
                    ),
                )
            ],
        )
    vllm_config.cache_config.num_gpu_blocks = num_blocks
    cls = AsyncScheduler if vllm_config.scheduler_config.async_scheduling else Scheduler
    return cls(
        vllm_config=vllm_config,
        kv_cache_config=_as_single_stage(kv_cache_config),
        collect_stats=True,
        structured_output_manager=StructuredOutputManager(vllm_config),
        block_size=block_size,
        hash_block_size=hash_block_size,
    )


def _create_request(
    req_num: int,
    num_tokens: int,
    *,
    max_tokens: int = 1,
    do_remote_decode: bool = True,
    transfer_id: str | None = None,
    resumable: bool = False,
    block_size: int = 16,
    seed: int = 0,
) -> Request:
    global _NONE_HASH_INIT
    if not _NONE_HASH_INIT:
        init_none_hash(sha256)
        _NONE_HASH_INIT = True
    params: dict[str, Any] | None = None
    if do_remote_decode:
        params = {
            "do_remote_prefill": False,
            "do_remote_decode": True,
            "transfer_id": transfer_id or f"xfer-{seed}-{req_num}",
        }
    sp = SamplingParams(max_tokens=max_tokens)
    sp.update_from_generation_config({}, 2)
    prompt_token_ids = [(seed + req_num * 37 + i) % 900 + 5 for i in range(num_tokens)]
    req = Request(
        request_id=f"id-{seed}-{req_num}",
        prompt_token_ids=prompt_token_ids,
        sampling_params=sp,
        pooling_params=None,
        mm_features=None,
        block_hasher=get_request_block_hasher(block_size, sha256),
    )
    req.kv_transfer_params = params
    if resumable:
        req.resumable = True
    return req


def _runner_output(
    reqs: list[Request],
    *,
    finished_sending: set[str] | None = None,
) -> ModelRunnerOutput:
    req_ids = [r.request_id for r in reqs]
    kv_out = (
        KVConnectorOutput(finished_sending=finished_sending)
        if finished_sending is not None
        else None
    )
    return ModelRunnerOutput(
        req_ids=req_ids,
        sampled_token_ids=[[7] for _ in req_ids],
        logprobs=None,
        prompt_logprobs_dict={},
        pooler_output=None,
        kv_connector_output=kv_out,
    )


def _fake_cuda_platform() -> MagicMock:
    plat = MagicMock()
    plat.is_cuda_alike.return_value = True
    plat.device_type = "cuda"
    plat.get_nixl_memory_type.return_value = "VRAM"
    plat.set_device = MagicMock()
    return plat


@contextlib.contextmanager
def _cuda_platform_ctx(cuda_plat: MagicMock | None = None):
    import vllm.platforms as _vllm_platforms

    plat = cuda_plat or _fake_cuda_platform()
    real_plat = _vllm_platforms.current_platform
    with contextlib.ExitStack() as stack:
        stack.enter_context(
            patch.object(real_plat, "is_cuda_alike", side_effect=plat.is_cuda_alike)
        )
        stack.enter_context(
            patch.object(real_plat, "set_device", side_effect=plat.set_device)
        )
        stack.enter_context(patch.object(mooncake_connector, "current_platform", plat))
        stack.enter_context(patch.object(nixl_base_scheduler, "current_platform", plat))
        stack.enter_context(patch.object(nixl_base_worker, "current_platform", plat))
        if hasattr(nixl_push_scheduler, "current_platform"):
            stack.enter_context(
                patch.object(nixl_push_scheduler, "current_platform", plat)
            )
        if hasattr(nixl_push_worker, "current_platform"):
            stack.enter_context(
                patch.object(nixl_push_worker, "current_platform", plat)
            )
        yield plat


@contextlib.contextmanager
def _patch_cuda_event(
    *,
    return_value: Any = None,
    factory: Any = None,
    calls: list[tuple[tuple[Any, ...], dict[str, Any]]] | None = None,
):
    """Patch torch.cuda.Event and optional module-local Event bindings."""

    def _ctor(*args: Any, **kwargs: Any) -> Any:
        if calls is not None:
            calls.append((args, kwargs))
        if factory is not None:
            return factory(*args, **kwargs)
        return return_value

    with contextlib.ExitStack() as stack:
        stack.enter_context(patch("torch.cuda.Event", side_effect=_ctor))
        if hasattr(mooncake_connector, "Event"):
            stack.enter_context(
                patch.object(mooncake_connector, "Event", side_effect=_ctor)
            )
        if hasattr(nixl_push_worker, "Event"):
            stack.enter_context(
                patch.object(nixl_push_worker, "Event", side_effect=_ctor)
            )
        yield calls


def _event_called_with_blocking(
    calls: list[tuple[tuple[Any, ...], dict[str, Any]]],
) -> bool:
    return bool(calls) and all(
        kwargs.get("blocking") is True or (len(args) >= 2 and args[1] is True)
        for args, kwargs in calls
    )


@contextlib.contextmanager
def _capture_logger_errors(*loggers: Any):
    """Capture ERROR/exception log records from worker background threads."""
    records: list[str] = []
    rec_lock = threading.Lock()

    class _BufHandler(logging.Handler):
        def emit(self, record: logging.LogRecord) -> None:
            try:
                msg = self.format(record)
            except Exception:
                msg = record.getMessage()
            with rec_lock:
                records.append(msg)

    handler = _BufHandler(level=logging.ERROR)
    handler.setFormatter(logging.Formatter("%(levelname)s %(name)s: %(message)s"))
    saved: list[tuple[logging.Logger, int]] = []
    seen: set[int] = set()
    for lg in loggers:
        if isinstance(lg, logging.Logger) and id(lg) not in seen:
            seen.add(id(lg))
            saved.append((lg, lg.level))
            if lg.level > logging.ERROR or lg.level == logging.NOTSET:
                lg.setLevel(logging.ERROR)
            lg.addHandler(handler)
    try:
        yield records
    finally:
        for lg, prev_level in saved:
            lg.removeHandler(handler)
            lg.setLevel(prev_level)


# ---------------------------------------------------------------------------
# Mooncake Worker harness (real __init__, zero PR-private assumptions)
# ---------------------------------------------------------------------------


class _FakeMooncakeWrapper:
    def __init__(self, *args: Any, **kwargs: Any) -> None:
        self._inner = object()

    def initialize(self, *_args: Any, **_kwargs: Any) -> int:
        return 0

    def get_rpc_port(self) -> int:
        return 12345

    def get_engine(self) -> Any:
        return self._inner

    def batch_transfer_sync_write(self, *_args: Any, **_kwargs: Any) -> int:
        return 0

    def batch_register_memory(self, *_args: Any, **_kwargs: Any) -> int:
        return 0

    def batch_unregister_memory(self, *_args: Any, **_kwargs: Any) -> int:
        return 0


def _live_peer_monitor() -> AsyncMock:
    mon = AsyncMock()
    mon.poll = AsyncMock(return_value=0)
    mon.close = MagicMock()
    return mon


def _build_mooncake_connector_worker(
    tmp_dir: Path,
    *,
    kv_role: str = "kv_producer",
    tp_size: int = 1,
    tp_rank: int = 0,
    num_blocks: int = 32,
) -> tuple[MooncakeConnector, Any, list[TransferRegion]]:
    spec = AttentionSpec(
        block_size=16,
        num_kv_heads=max(1, 4 // tp_size),
        head_size=128,
        dtype=torch.bfloat16,
    )
    group = _make_group(["model.layers.0.self_attn"], spec)
    vllm_config = _make_vllm_config(
        tmp_dir,
        kv_connector="MooncakeConnector",
        kv_role=kv_role,
        kv_connector_extra_config={"transfer_mode": "request"},
    )
    vllm_config.cache_config.kv_cache_layout = KVCacheLayout.LBHNC.name
    kv_cache_config = get_kv_cache_config_from_groups(
        vllm_config, [group], num_blocks
    )
    kv_caches = allocate_kv_cache(
        kv_cache_config, torch.device("cpu"), KVCacheLayout.LBHNC, None, None
    )
    cmod = "vllm.distributed.kv_transfer.kv_connector.v1.mooncake.mooncake_connector"
    mock_pp = MagicMock()
    mock_pp.rank_in_group = 0
    mock_sock = AsyncMock()
    mock_sock.setsockopt = MagicMock()
    mock_sock.get_monitor_socket = MagicMock(return_value=_live_peer_monitor())
    mock_sock.disable_monitor = MagicMock()
    mock_sock_ctx = MagicMock()
    mock_sock_ctx.__enter__.return_value = mock_sock

    cuda_plat = _fake_cuda_platform()
    with (
        set_current_vllm_config(vllm_config),
        patch.dict(os.environ, {}, clear=False),
        patch("torch.accelerator.current_device_index", return_value=0),
        patch(f"{cmod}.current_platform", cuda_plat),
        patch(f"{cmod}.get_current_attn_backends", return_value=[]),
        patch(f"{cmod}._load_transfer_engine", return_value=_FakeMooncakeWrapper),
        patch(f"{cmod}.get_ip", return_value="127.0.0.1"),
        patch(f"{cmod}.get_tensor_model_parallel_rank", return_value=tp_rank),
        patch(f"{cmod}.get_tensor_model_parallel_world_size", return_value=tp_size),
        patch("vllm.v1.hisparse.runtime.get_tensor_model_parallel_rank", return_value=tp_rank),
        patch(f"{cmod}.get_pp_group", return_value=mock_pp),
        patch(f"{cmod}.should_launch_bootstrap_server", return_value=False),
        patch(f"{cmod}.make_zmq_socket", return_value=mock_sock_ctx),
        patch.object(mooncake_connector.httpx, "AsyncClient", return_value=AsyncMock()),
        patch(f"{cmod}.threading.Event"),
        patch(f"{cmod}.threading.Thread") as mock_thread,
        patch.object(
            asyncio,
            "run_coroutine_threadsafe",
            side_effect=lambda coro, loop: coro.close(),
        ),
    ):
        os.environ.pop("MC_USE_TENT", None)
        os.environ.pop("MC_USE_TEV1", None)
        connector = MooncakeConnector(
            vllm_config, KVConnectorRole.WORKER, kv_cache_config
        )
        worker = connector.connector_worker
        assert worker is not None
        mock_thread.return_value.is_alive.return_value = False
        worker.register_kv_caches(kv_caches)
    return connector, worker, list(worker.registered_regions)


@contextlib.contextmanager
def _mooncake_worker_harness(tmp_dir: Path, *, remote_tp_size: int = 1):
    transfer_engine_registry._SHARED = None
    cuda = _fake_cuda_platform()
    conn_p, w, _ = _build_mooncake_connector_worker(
        tmp_dir, kv_role="kv_producer", tp_size=1, tp_rank=0, num_blocks=32
    )
    _, dec_w, dec_regs = _build_mooncake_connector_worker(
        tmp_dir, kv_role="kv_consumer", tp_size=remote_tp_size, tp_rank=0, num_blocks=32
    )
    dec_w.shutdown()
    reg = dec_regs[0]
    orig_loop = w.sender_loop
    w.sender_loop = asyncio.get_running_loop()
    sock = AsyncMock(spec=zmq.asyncio.Socket, send_multipart=AsyncMock())

    def make_pull(
        transfer_id: str,
        rid: str = "d-req-1",
        rank: int = 0,
        port: int = 54321,
        blocks: list[int] | None = None,
        pp_size: int = 1,
        pp_rank: int = 0,
        pcp_size: int = 1,
        pcp_rank: int = 0,
    ) -> MooncakeXferMetadata:
        return MooncakeXferMetadata(
            remote_hostname="consumer-host",
            remote_port=port,
            remote_tp_size=remote_tp_size,
            remote_tp_rank=rank,
            remote_pp_size=pp_size,
            remote_pp_rank=pp_rank,
            remote_pcp_size=pcp_size,
            remote_pcp_rank=pcp_rank,
            physical_blocks_per_group=[1],
            req_blocks={rid: (transfer_id, [blocks or [20, 21]])},
            regions=[reg],
        )

    def last_resp() -> MooncakeXferResponse:
        assert sock.send_multipart.call_args is not None
        return w._xfer_resp_decoder.decode(sock.send_multipart.call_args.args[0][1])

    def drive_step(meta: MooncakeConnectorMetadata) -> None:
        with _cuda_platform_ctx(cuda):
            conn_p.bind_connector_metadata(meta)
            try:
                conn_p.start_load_kv(None)  # type: ignore[arg-type]
                conn_p.wait_for_save()
            finally:
                conn_p.clear_connector_metadata()

    try:
        yield SimpleNamespace(
            conn=conn_p,
            w=w,
            sock=sock,
            pull=make_pull,
            resp=last_resp,
            drive_step=drive_step,
            cuda=cuda,
        )
    finally:
        for sm in list(w.reqs_need_send.values()):
            try:
                sm.aborted.set()
                sm.ready.set()
            except Exception:
                pass
        w.sender_loop = orig_loop
        w.shutdown()
        transfer_engine_registry._SHARED = None


async def _flush_loop(ticks: int = 8) -> None:
    for _ in range(ticks):
        await asyncio.sleep(0.01)


async def _wait_until(
    predicate: Any,
    timeout: float = 3.0,
    interval: float = 0.02,
) -> bool:
    deadline = time.monotonic() + timeout
    while True:
        if predicate():
            return True
        if time.monotonic() >= deadline:
            return False
        await asyncio.sleep(interval)


async def _poll_finished_sending(conn: Any, timeout: float = 3.0) -> set[str]:
    acc: set[str] = set()

    def _step() -> bool:
        fin, _ = conn.get_finished(set())
        if fin:
            acc.update(fin)
        return bool(acc)

    await _wait_until(_step, timeout=timeout, interval=0.02)
    return acc


# ---------------------------------------------------------------------------
# Suite 1: Mooncake E2E arm, CUDA event ordering, per-peer dedup, commit
# ---------------------------------------------------------------------------


async def _suite_mooncake_e2e(seed: int, tmp_dir: Path) -> dict[str, Any]:
    out: dict[str, Any] = {"details": {}}
    cuda = _fake_cuda_platform()
    cfg = _make_vllm_config(
        tmp_dir, kv_connector="MooncakeConnector", kv_role="kv_producer"
    )
    with _cuda_platform_ctx(cuda):
        sched = _create_scheduler(cfg, num_blocks=10000)

    # Chunk 1 of 3 on a probe request: unarmed -> prefix-cache reset MUST succeed!
    r_probe = _create_request(
        99, 150, max_tokens=1, do_remote_decode=True, transfer_id=f"xfer-probe-{seed}", seed=seed
    )
    sched.add_request(r_probe)
    s0 = sched.schedule()
    assert r_probe.request_id in s0.num_scheduled_tokens
    out["unarmed_chunk1_reset_ok"] = bool(
        sched.reset_prefix_cache(reset_running_requests=True)
    )
    sched.finish_requests(r_probe.request_id, RequestStatus.FINISHED_ABORTED)

    tid = f"xfer-mc-{seed}"
    req = _create_request(
        1, 150, max_tokens=1, do_remote_decode=True, transfer_id=tid, seed=seed
    )
    sched.add_request(req)

    # Now run chunks 1, 2, 3 end-to-end into a real MooncakeConnector worker!
    with _mooncake_worker_harness(tmp_dir, remote_tp_size=2) as h:
        # Chunk 1 & 2: must NOT arm early send
        m1 = sched.schedule().kv_connector_metadata
        m2 = sched.schedule().kv_connector_metadata
        assert isinstance(m1, MooncakeConnectorMetadata)
        assert isinstance(m2, MooncakeConnectorMetadata)

        pull_r0 = h.pull(tid, "d-r0", rank=0, blocks=list(range(10)))
        pull_r1 = h.pull(tid, "d-r1", rank=1, blocks=list(range(10)))

        order: list[str] = []
        ev_calls_mc: list[tuple[tuple[Any, ...], dict[str, Any]]] = []
        started = threading.Event()
        release = threading.Event()

        ev = SimpleNamespace(
            record=lambda *_a, **_k: order.append("record"),
            synchronize=lambda: order.append("sync"),
        )

        def send_and_block(*_args: Any, **_kwargs: Any) -> None:
            order.append("send")
            started.set()
            assert release.wait(5.0)

        with (
            _patch_cuda_event(return_value=ev, calls=ev_calls_mc),
            patch.object(h.w, "_send_blocks", side_effect=send_and_block),
        ):
            h.drive_step(m1)
            await _flush_loop()
            pull_task = asyncio.create_task(
                h.w.send_kv_to_decode(b"r0", h.sock, pull_r0)
            )
            await _flush_loop(5)
            out["chunk1_not_armed_early"] = (not pull_task.done()) and (
                not started.is_set()
            )

            h.drive_step(m2)
            await _flush_loop(5)
            out["chunk2_not_armed_early"] = (not pull_task.done()) and (
                not started.is_set()
            )

            # Chunk 3 (final prefill chunk): MUST arm and veto reset_prefix_cache!
            s3 = sched.schedule()
            m3 = s3.kv_connector_metadata
            assert isinstance(m3, MooncakeConnectorMetadata)
            try:
                sched.reset_prefix_cache(reset_running_requests=True)
                out["armed_chunk3_blocks_reset"] = False
            except RuntimeError:
                out["armed_chunk3_blocks_reset"] = True
            out["armed_chunk3_running_preserved"] = (
                req in sched.running and req.status == RequestStatus.RUNNING
            )

            # Drive chunk 3 into worker: MUST record -> sync -> send BEFORE request_finished()!
            h.drive_step(m3)
            got_started = await asyncio.to_thread(started.wait, 5.0)
            out["details"]["started_on_chunk3"] = got_started
            if not got_started:
                pull_task.cancel()
                with contextlib.suppress(asyncio.CancelledError):
                    await pull_task
                return out

            # While rank 0 is in-flight, duplicate from rank 0 MUST be rejected
            await asyncio.wait_for(
                h.w.send_kv_to_decode(b"r0-dup-inflight", h.sock, pull_r0),
                timeout=5.0,
            )
            resp_dup_in = h.resp()
            out["inflight_dup_rejected"] = (
                resp_dup_in.err_reqs == ["d-r0"] and not resp_dup_in.ok_reqs
            )

            release.set()
            await asyncio.wait_for(pull_task, timeout=5.0)
            out["causal_order_record_sync_send"] = order == ["record", "sync", "send"]
            out["event_blocking_true"] = _event_called_with_blocking(ev_calls_mc)
            out["details"]["order"] = list(order)
            out["details"]["mc_ev_calls"] = [
                (len(a), repr(a), sorted(k.items())) for a, k in ev_calls_mc
            ]
            fin_after_r0, _ = h.conn.get_finished(set())
            out["rank0_done_held_before_commit"] = not fin_after_r0

        # Post-completion duplicate from rank 0 must be rejected without _send_blocks
        with patch.object(h.w, "_send_blocks") as mock_send:
            await asyncio.wait_for(
                h.w.send_kv_to_decode(b"r0-dup-after", h.sock, pull_r0),
                timeout=5.0,
            )
            resp_dup_post = h.resp()
            out["post_complete_dup_rejected_without_send"] = (
                resp_dup_post.err_reqs == ["d-r0"]
                and not resp_dup_post.ok_reqs
                and mock_send.call_count == 0
            )

        # Rank 1 fails RDMA -> releases claim -> retry succeeds!
        with patch.object(h.w, "_send_blocks", return_value="rdma error"):
            await asyncio.wait_for(
                h.w.send_kv_to_decode(b"r1-fail", h.sock, pull_r1),
                timeout=5.0,
            )
            resp_fail = h.resp()
            out["rank1_fail_releases_claim"] = resp_fail.err_reqs == ["d-r1"]

        with patch.object(h.w, "_send_blocks", return_value=None):
            await asyncio.wait_for(
                h.w.send_kv_to_decode(b"r1-retry", h.sock, pull_r1),
                timeout=5.0,
            )
            resp_ok = h.resp()
            out["rank1_retry_ok"] = resp_ok.ok_reqs == ["d-r1"]

            # Excess peer after both TP ranks satisfied must be rejected
            extra = h.pull(tid, "d-extra", rank=1, port=54322, blocks=list(range(10)))
            await asyncio.wait_for(
                h.w.send_kv_to_decode(b"extra", h.sock, extra),
                timeout=5.0,
            )
            resp_extra = h.resp()
            out["excess_peer_rejected"] = (
                resp_extra.err_reqs == ["d-extra"] and not resp_extra.ok_reqs
            )

        # Still held before request_finished() commit!
        fin_before_commit, _ = h.conn.get_finished(set())
        out["both_done_still_held_before_commit"] = not fin_before_commit

        # Now commit via update_from_output + next schedule()
        sched.update_from_output(s3, _runner_output([req]))
        out["req_retained_until_finished_sending"] = req.request_id in sched.requests
        m_commit = sched.schedule().kv_connector_metadata
        assert isinstance(m_commit, MooncakeConnectorMetadata)
        h.drive_step(m_commit)
        fin_after_commit = await _poll_finished_sending(h.conn)
        out["commit_releases_finished_sending"] = (
            fin_after_commit == {req.request_id}
        )
        out["details"]["fin_after_commit"] = sorted(fin_after_commit or ())

    # Distinct remote_pp_rank / remote_pcp_rank peers sharing host/port/tp_rank
    # must NOT be deduplicated against each other; exact repeat MUST be rejected.
    with _mooncake_worker_harness(tmp_dir, remote_tp_size=1) as h_pp:
        with _cuda_platform_ctx(cuda):
            sched_pp = _create_scheduler(cfg, num_blocks=10000)
        tid_pp = f"xfer-pp-pcp-{seed}"
        r_pp = _create_request(
            2, 20, max_tokens=1, do_remote_decode=True, transfer_id=tid_pp, seed=seed
        )
        sched_pp.add_request(r_pp)
        m_pp = sched_pp.schedule().kv_connector_metadata
        assert isinstance(m_pp, MooncakeConnectorMetadata)
        ev_pp = SimpleNamespace(record=lambda *_a, **_k: None, synchronize=lambda: None)
        with (
            _patch_cuda_event(return_value=ev_pp),
            patch.object(h_pp.w, "_send_blocks", return_value=None),
        ):
            h_pp.drive_step(m_pp)
            await _wait_until(
                lambda: (
                    (s_ := h_pp.w.reqs_need_send.get(tid_pp)) is not None
                    and s_.ready.is_set()
                )
            )
            results_pp: list[bool] = []
            for idx, (ppr, pcpr) in enumerate([(0, 0), (0, 1)]):
                rid_p = f"d-pp-{idx}"
                await asyncio.wait_for(
                    h_pp.w.send_kv_to_decode(
                        rid_p.encode(),
                        h_pp.sock,
                        h_pp.pull(
                            tid_pp,
                            rid_p,
                            rank=0,
                            port=54321,
                            pp_size=2,
                            pp_rank=ppr,
                            pcp_size=2,
                            pcp_rank=pcpr,
                        ),
                    ),
                    timeout=5.0,
                )
                results_pp.append(h_pp.resp().ok_reqs == [rid_p])
            # Exact repeat of (pp=0, pcp=1) while need_send=4 is not yet satisfied
            await asyncio.wait_for(
                h_pp.w.send_kv_to_decode(
                    b"d-pp-dup",
                    h_pp.sock,
                    h_pp.pull(
                        tid_pp,
                        "d-pp-dup",
                        rank=0,
                        port=54321,
                        pp_size=2,
                        pp_rank=0,
                        pcp_size=2,
                        pcp_rank=1,
                    ),
                ),
                timeout=5.0,
            )
            dup_rejected = h_pp.resp().err_reqs == ["d-pp-dup"]
            for idx, (ppr, pcpr) in enumerate([(1, 0), (1, 1)], start=2):
                rid_p = f"d-pp-{idx}"
                await asyncio.wait_for(
                    h_pp.w.send_kv_to_decode(
                        rid_p.encode(),
                        h_pp.sock,
                        h_pp.pull(
                            tid_pp,
                            rid_p,
                            rank=0,
                            port=54321,
                            pp_size=2,
                            pp_rank=ppr,
                            pcp_size=2,
                            pcp_rank=pcpr,
                        ),
                    ),
                    timeout=5.0,
                )
                results_pp.append(h_pp.resp().ok_reqs == [rid_p])
            out["distinct_pp_pcp_peers_not_deduped"] = (
                len(results_pp) == 4 and all(results_pp) and dup_rejected
            )
            out["details"]["pp_pcp_results"] = results_pp
            out["details"]["pp_pcp_dup_rejected"] = dup_rejected

    return out


# ---------------------------------------------------------------------------
# Suite 2: Mooncake cancel/abort, lease deferral, transfer_id reuse, sync err
# ---------------------------------------------------------------------------


async def _suite_mooncake_cancel_and_error(seed: int, tmp_dir: Path) -> dict[str, Any]:
    out: dict[str, Any] = {"details": {}}
    cuda = _fake_cuda_platform()

    def _new_sched():
        cfg = _make_vllm_config(
            tmp_dir, kv_connector="MooncakeConnector", kv_role="kv_producer"
        )
        with _cuda_platform_ctx(cuda):
            return _create_scheduler(cfg, num_blocks=10000)

    # 2A: Commit before forward sync completes defers lease expiry until sync finishes
    with _mooncake_worker_harness(tmp_dir) as h:
        sched = _new_sched()
        tid = f"xfer-2a-{seed}"
        r = _create_request(10, 20, transfer_id=tid, seed=seed)
        sched.add_request(r)
        s = sched.schedule()
        m_arm = s.kv_connector_metadata
        assert isinstance(m_arm, MooncakeConnectorMetadata)

        sync_started, sync_release = threading.Event(), threading.Event()

        def block_sync() -> None:
            sync_started.set()
            assert sync_release.wait(5.0)

        ev = SimpleNamespace(record=lambda *_a, **_k: None, synchronize=block_sync)
        with _patch_cuda_event(return_value=ev):
            h.drive_step(m_arm)
            assert await asyncio.to_thread(sync_started.wait, 5.0)

            sched.update_from_output(s, _runner_output([r]))
            m_commit = sched.schedule().kv_connector_metadata
            assert isinstance(m_commit, MooncakeConnectorMetadata)
            h.drive_step(m_commit)
            await _flush_loop(8)
            sm = h.w.reqs_need_send.get(tid)
            out["commit_before_sync_defers_lease"] = (
                sm is not None and sm.expire_time == float("inf")
            )
            sync_release.set()
            await _wait_until(
                lambda: (
                    (s_ := h.w.reqs_need_send.get(tid)) is not None
                    and s_.expire_time < float("inf")
                ),
                timeout=3.0,
                interval=0.02,
            )
            sm_after = h.w.reqs_need_send.get(tid)
            out["lease_set_after_sync_completes"] = (
                sm_after is not None and sm_after.expire_time < float("inf")
            )

    # 2B: Cancel before forward sync wakes waiting D, skips _send_blocks, releases p_req,
    # and isolates a fresh request reusing the same transfer_id
    with _mooncake_worker_harness(tmp_dir) as h:
        sched = _new_sched()
        tid = f"xfer-2b-{seed}"
        r = _create_request(11, 20, transfer_id=tid, seed=seed)
        sched.add_request(r)
        s = sched.schedule()
        m_arm = s.kv_connector_metadata
        assert isinstance(m_arm, MooncakeConnectorMetadata)

        sync_started, sync_release = threading.Event(), threading.Event()

        def block_sync_b() -> None:
            sync_started.set()
            assert sync_release.wait(5.0)

        ev = SimpleNamespace(record=lambda *_a, **_k: None, synchronize=block_sync_b)
        with (
            _patch_cuda_event(return_value=ev),
            patch.object(h.w, "_send_blocks") as mock_send,
        ):
            pull = asyncio.create_task(
                h.w.send_kv_to_decode(b"d", h.sock, h.pull(tid, "d-2b"))
            )
            await _flush_loop(4)
            h.drive_step(m_arm)
            assert await asyncio.to_thread(sync_started.wait, 5.0)

            # Abort on scheduler -> generate cancel metadata
            sched.finish_requests(r.request_id, RequestStatus.FINISHED_ABORTED)
            m_cancel = sched.schedule().kv_connector_metadata
            assert isinstance(m_cancel, MooncakeConnectorMetadata)
            h.drive_step(m_cancel)
            await _wait_until(
                lambda: pull.done() or tid not in h.w.reqs_need_send
            )

            # Re-use same transfer_id for a fresh armed request while old sync is blocked
            sched2 = _new_sched()
            r_retry = _create_request(12, 20, transfer_id=tid, seed=seed)
            sched2.add_request(r_retry)
            m_retry_arm = sched2.schedule().kv_connector_metadata
            assert isinstance(m_retry_arm, MooncakeConnectorMetadata)

            retry_started, retry_release = threading.Event(), threading.Event()

            def block_retry_sync() -> None:
                retry_started.set()
                assert retry_release.wait(5.0)

            ev_retry = SimpleNamespace(
                record=lambda *_a, **_k: None, synchronize=block_retry_sync
            )
            with _patch_cuda_event(return_value=ev_retry):
                h.drive_step(m_retry_arm)
                assert await asyncio.to_thread(retry_started.wait, 5.0)

                await asyncio.wait_for(pull, timeout=5.0)
                sync_release.set()
                fin_b = await _poll_finished_sending(h.conn)
                await _flush_loop(4)

                retry_meta = h.w.reqs_need_send.get(tid)
                out["cancel_before_sync_wakes_decoder_with_err"] = (
                    h.resp().err_reqs == ["d-2b"]
                )
                out["cancel_before_sync_skips_send_blocks"] = mock_send.call_count == 0
                out["cancel_before_sync_releases_p_req"] = fin_b == {r.request_id}
                out["cancel_before_sync_isolates_reuse"] = (
                    retry_meta is not None
                    and retry_meta.p_req_id == r_retry.request_id
                    and not retry_meta.ready.is_set()
                )
                retry_release.set()
                await _flush_loop(5)

    # 2C: Cancel while RDMA _send_blocks is in-flight holds release until exit & isolates reuse
    with _mooncake_worker_harness(tmp_dir) as h:
        sched = _new_sched()
        tid = f"xfer-2c-{seed}"
        r = _create_request(13, 20, transfer_id=tid, seed=seed)
        sched.add_request(r)
        m_arm = sched.schedule().kv_connector_metadata
        assert isinstance(m_arm, MooncakeConnectorMetadata)

        send_started, send_release = threading.Event(), threading.Event()

        def block_send_c(*_a: Any, **_k: Any) -> None:
            send_started.set()
            assert send_release.wait(5.0)

        ev_ok = SimpleNamespace(record=lambda *_a, **_k: None, synchronize=lambda: None)
        with (
            _patch_cuda_event(return_value=ev_ok),
            patch.object(h.w, "_send_blocks", side_effect=block_send_c),
        ):
            h.drive_step(m_arm)
            await _wait_until(
                lambda: (
                    (s_ := h.w.reqs_need_send.get(tid)) is not None
                    and s_.ready.is_set()
                )
            )
            pull = asyncio.create_task(
                h.w.send_kv_to_decode(b"d", h.sock, h.pull(tid, "d-2c"))
            )
            assert await asyncio.to_thread(send_started.wait, 5.0)

            sched.finish_requests(r.request_id, RequestStatus.FINISHED_ABORTED)
            m_cancel = sched.schedule().kv_connector_metadata
            assert isinstance(m_cancel, MooncakeConnectorMetadata)
            h.drive_step(m_cancel)
            await _flush_loop(6)

            fin_mid, _ = h.conn.get_finished(set())
            out["cancel_inflight_holds_until_send_exits"] = not fin_mid

            # Reuse transfer_id while old in-flight send is still draining
            sched2 = _new_sched()
            r_retry = _create_request(14, 20, transfer_id=tid, seed=seed)
            sched2.add_request(r_retry)
            m_retry = sched2.schedule().kv_connector_metadata
            assert isinstance(m_retry, MooncakeConnectorMetadata)
            h.drive_step(m_retry)
            await _wait_until(
                lambda: (
                    (s_ := h.w.reqs_need_send.get(tid)) is not None
                    and s_.p_req_id == r_retry.request_id
                )
            )
            retry_meta = h.w.reqs_need_send.get(tid)

            send_release.set()
            await asyncio.wait_for(pull, timeout=5.0)
            fin_after = await _poll_finished_sending(h.conn)
            out["cancel_inflight_releases_after_send_exits"] = fin_after == {
                r.request_id
            }
            out["cancel_inflight_isolates_reuse"] = (
                retry_meta is not None
                and h.w.reqs_need_send.get(tid) is retry_meta
                and retry_meta.p_req_id == r_retry.request_id
                and not getattr(retry_meta, "cancelled", False)
            )

    # 2D: Forward sync error wakes waiting D & releases on commit
    with _mooncake_worker_harness(tmp_dir) as h:
        sched = _new_sched()
        tid = f"xfer-2d-{seed}"
        r = _create_request(15, 20, transfer_id=tid, seed=seed)
        sched.add_request(r)
        s = sched.schedule()
        m_arm = s.kv_connector_metadata
        assert isinstance(m_arm, MooncakeConnectorMetadata)

        ev_err = SimpleNamespace(
            record=lambda *_a, **_k: None,
            synchronize=MagicMock(side_effect=RuntimeError("cuda sync failed")),
        )
        with (
            _patch_cuda_event(return_value=ev_err),
            patch.object(h.w, "_send_blocks", wraps=h.w._send_blocks) as spy_send,
        ):
            pull = asyncio.create_task(
                h.w.send_kv_to_decode(b"d", h.sock, h.pull(tid, "d-2d"))
            )
            await _flush_loop(4)
            h.drive_step(m_arm)
            await asyncio.wait_for(pull, timeout=5.0)
            out["sync_error_wakes_decoder_with_err"] = h.resp().err_reqs == ["d-2d"]
            out["sync_error_skips_send_blocks"] = spy_send.call_count == 0

            sched.update_from_output(s, _runner_output([r]))
            m_commit = sched.schedule().kv_connector_metadata
            assert isinstance(m_commit, MooncakeConnectorMetadata)
            h.drive_step(m_commit)
            fin_d = await _poll_finished_sending(h.conn)
            out["sync_error_releases_on_commit"] = fin_d == {r.request_id}

    return out


# ---------------------------------------------------------------------------
# Suite 3: Eligibility, preemption scoping, SW clipping, negative guards
# ---------------------------------------------------------------------------


async def _suite_mooncake_eligibility(seed: int, tmp_dir: Path) -> dict[str, Any]:
    out: dict[str, Any] = {"details": {}}
    cuda = _fake_cuda_platform()

    # 3a. Async scheduling: defer_block_free stays False; decode resettable; armed survives KV pressure
    cfg_async = _make_vllm_config(
        tmp_dir,
        kv_connector="MooncakeConnector",
        kv_role="kv_producer",
        async_scheduling=True,
    )
    with _cuda_platform_ctx(cuda):
        fenced = _create_scheduler(cfg_async, num_blocks=5)
    out["async_defer_block_free_unchanged"] = not fenced.defer_block_free
    r_dec = _create_request(20, 16, max_tokens=8, do_remote_decode=False, seed=seed)
    fenced.add_request(r_dec)
    assert r_dec.request_id in fenced.schedule().num_scheduled_tokens
    out["async_decode_reset_ok"] = bool(
        fenced.reset_prefix_cache(reset_running_requests=True)
    )

    pf = _create_request(21, 48, max_tokens=1, do_remote_decode=True, seed=seed)
    fenced.add_request(pf)
    fenced.schedule()
    try:
        fenced.reset_prefix_cache(reset_running_requests=True)
        out["async_armed_blocks_reset"] = False
    except RuntimeError:
        out["async_armed_blocks_reset"] = True
    # Next schedule under tight 5-block pressure must not preempt armed pf
    s_next = fenced.schedule()
    out["async_armed_survives_kv_pressure"] = (
        not s_next.num_scheduled_tokens and pf.status == RequestStatus.RUNNING
    )

    # 3b. MooncakePullConnector disables FAR
    cfg_pull = _make_vllm_config(
        tmp_dir, kv_connector="MooncakePullConnector", kv_role="kv_producer"
    )
    with _cuda_platform_ctx(cuda):
        pull_sched = _create_scheduler(cfg_pull, num_blocks=10000)
    r_pull = _create_request(22, 20, max_tokens=1, do_remote_decode=True, seed=seed)
    pull_sched.add_request(r_pull)
    pull_sched.schedule()
    out["pull_connector_not_armed"] = bool(
        pull_sched.reset_prefix_cache(reset_running_requests=True)
    )

    # 3b2. Mooncake layerwise (_layerwise=True) disables early arming
    cfg_lw = _make_vllm_config(
        tmp_dir,
        kv_connector="MooncakeConnector",
        kv_role="kv_producer",
        kv_connector_extra_config={"transfer_mode": "layerwise"},
    )
    cfg_lw.compilation_config.cudagraph_mode = CUDAGraphMode.NONE
    with _cuda_platform_ctx(cuda):
        lw_sched = _create_scheduler(cfg_lw, num_blocks=10000)
    r_lw = _create_request(221, 20, max_tokens=1, do_remote_decode=True, seed=seed)
    lw_sched.add_request(r_lw)
    lw_sched.schedule()
    out["layerwise_not_armed"] = bool(
        lw_sched.reset_prefix_cache(reset_running_requests=True)
    )

    # 3b3. NIXL Push kv_buffer_device='cpu' disables early arming
    cfg_nx_cpu = _make_vllm_config(
        tmp_dir,
        kv_connector="NixlPushConnector",
        kv_role="kv_producer",
    )
    cfg_nx_cpu.kv_transfer_config.kv_buffer_device = "cpu"
    with _cuda_platform_ctx(cuda):
        nx_cpu_sched = _create_scheduler(cfg_nx_cpu, num_blocks=10000)
    r_nx_cpu = _create_request(222, 20, max_tokens=1, do_remote_decode=True, seed=seed)
    nx_cpu_sched.add_request(r_nx_cpu)
    nx_cpu_sched.schedule()
    out["nixl_cpu_buffer_not_armed"] = bool(
        nx_cpu_sched.reset_prefix_cache(reset_running_requests=True)
    )

    # 3b4. Non-CUDA platform (is_cuda_alike() == False) disables early arming
    non_cuda = _fake_cuda_platform()
    non_cuda.is_cuda_alike.return_value = False
    non_cuda.device_type = "cpu"
    non_cuda.get_nixl_memory_type.return_value = "DRAM"
    cfg_nc_mc = _make_vllm_config(
        tmp_dir, kv_connector="MooncakeConnector", kv_role="kv_producer"
    )
    with _cuda_platform_ctx(non_cuda):
        nc_mc_sched = _create_scheduler(cfg_nc_mc, num_blocks=10000)
    r_nc_mc = _create_request(223, 20, max_tokens=1, do_remote_decode=True, seed=seed)
    nc_mc_sched.add_request(r_nc_mc)
    nc_mc_sched.schedule()
    mc_nc_ok = bool(nc_mc_sched.reset_prefix_cache(reset_running_requests=True))

    cfg_nc_nx = _make_vllm_config(
        tmp_dir, kv_connector="NixlPushConnector", kv_role="kv_producer"
    )
    cfg_nc_nx.kv_transfer_config.kv_buffer_device = "cuda"
    with _cuda_platform_ctx(non_cuda):
        nc_nx_sched = _create_scheduler(cfg_nc_nx, num_blocks=10000)
    r_nc_nx = _create_request(224, 20, max_tokens=1, do_remote_decode=True, seed=seed)
    nc_nx_sched.add_request(r_nc_nx)
    nc_nx_sched.schedule()
    nx_nc_ok = bool(nc_nx_sched.reset_prefix_cache(reset_running_requests=True))
    out["non_cuda_not_armed"] = mc_nc_ok and nx_nc_ok
    out["details"]["non_cuda"] = {"mooncake": mc_nc_ok, "nixl": nx_nc_ok}

    # 3c. Hybrid MLA + Mamba disables FAR and falls back to request_finished
    cfg_hyb = _make_vllm_config(
        tmp_dir, kv_connector="MooncakeConnector", kv_role="kv_producer"
    )
    bs = cfg_hyb.cache_config.block_size
    hyb_kv_cfg = KVCacheConfig(
        num_blocks=10000,
        kv_cache_tensors=[],
        kv_cache_groups=[
            _make_group(
                ["mla.0"],
                MLAAttentionSpec(
                    block_size=bs, num_kv_heads=1, head_size=64, dtype=torch.float16
                ),
            ),
            _make_group(
                ["kda.0"],
                MambaSpec(
                    shapes=((4, 3), (2, 8, 8)),
                    dtypes=(torch.float16, torch.float32),
                    block_size=bs,
                ),
                manager_cls=MambaManager,
                manager_config=MambaManager.config(enable_prefix_caching=True),
            ),
        ],
        hash_block_size=bs,
    )
    with _cuda_platform_ctx(cuda):
        hyb_sched = _create_scheduler(
            cfg_hyb, num_blocks=10000, kv_cache_config=hyb_kv_cfg, hash_block_size=bs
        )
    r_hyb = _create_request(23, 150, max_tokens=1, do_remote_decode=True, seed=seed)
    hyb_sched.add_request(r_hyb)
    while True:
        s_h = hyb_sched.schedule()
        if r_hyb.num_computed_tokens >= r_hyb.num_prompt_tokens:
            break
    # Final prefill step completed -> must NOT be armed (reset_prefix_cache succeeds if tested,
    # and after update_from_output, blocks are sent via reqs_to_send)
    expected_blocks = [
        list(b) for b in hyb_sched.kv_cache_manager.get_block_ids(r_hyb.request_id)
    ]
    # Check non-armed without resetting before update_from_output using a second probe or checking
    # that post-finish metadata populates reqs_to_send with non-empty blocks
    hyb_sched.update_from_output(s_h, _runner_output([r_hyb]))
    m_hyb_post = hyb_sched.schedule().kv_connector_metadata
    assert isinstance(m_hyb_post, MooncakeConnectorMetadata)
    tid_hyb = r_hyb.kv_transfer_params["transfer_id"]
    out["hybrid_mamba_fallback_sends_after_finish"] = (
        m_hyb_post.reqs_to_send.get(r_hyb.request_id) == (tid_hyb, expected_blocks)
    )
    # Also verify a fresh hybrid request is resettable right after its final prefill step
    with _cuda_platform_ctx(cuda):
        hyb_sched2 = _create_scheduler(
            cfg_hyb, num_blocks=10000, kv_cache_config=hyb_kv_cfg, hash_block_size=bs
        )
    r_hyb2 = _create_request(24, 20, max_tokens=1, do_remote_decode=True, seed=seed)
    hyb_sched2.add_request(r_hyb2)
    hyb_sched2.schedule()
    out["hybrid_mamba_not_armed"] = bool(
        hyb_sched2.reset_prefix_cache(reset_running_requests=True)
    )

    # 3d. In-flight synchronous KV load prevents early arming
    cfg_sync = _make_vllm_config(
        tmp_dir, kv_connector="MooncakeConnector", kv_role="kv_producer"
    )
    with _cuda_platform_ctx(cuda):
        sync_sched = _create_scheduler(cfg_sync, num_blocks=10000)
    r_sync = _create_request(25, 32, max_tokens=1, do_remote_decode=True, seed=seed)
    sync_sched.add_request(r_sync)
    # Simulate an unverified sync KV load currently tracked by the scheduler
    sync_sched._sync_kv_load_blocks["fake-sync-req"] = ([1],)
    sync_sched.schedule()
    out["sync_kv_load_blocks_arming"] = bool(
        sync_sched.reset_prefix_cache(reset_running_requests=True)
    )

    # 3e. Sliding-window skipped blocks clipped with 0-padding parity
    cfg_sw = _make_vllm_config(
        tmp_dir,
        kv_connector="MooncakeConnector",
        kv_role="kv_producer",
        max_num_batched_tokens=256,
    )
    sw_kv_cfg = KVCacheConfig(
        num_blocks=10000,
        kv_cache_tensors=[],
        kv_cache_groups=[
            _make_group(
                ["model.layers.0.self_attn"],
                AttentionSpec(
                    block_size=16,
                    num_kv_heads=4,
                    head_size=128,
                    dtype=torch.bfloat16,
                ),
                manager_cls=SlidingWindowManager,
                manager_config=SlidingWindowManager.config(sliding_window=48),
            )
        ],
    )
    with _cuda_platform_ctx(cuda):
        sw_sched = _create_scheduler(cfg_sw, num_blocks=10000, kv_cache_config=sw_kv_cfg)
    tid_sw = f"xfer-sw-{seed}"
    r_sw = _create_request(
        26, 128, max_tokens=1, do_remote_decode=True, transfer_id=tid_sw, seed=seed
    )
    sw_sched.add_request(r_sw)
    m_sw = sw_sched.schedule().kv_connector_metadata
    assert isinstance(m_sw, MooncakeConnectorMetadata)
    with _mooncake_worker_harness(tmp_dir) as h:
        send_calls: list[int] = []

        def cap_send(_remote_session: Any, src_ptrs: Any, *_a: Any, **_k: Any) -> None:
            send_calls.append(len(src_ptrs))

        ev_sw = SimpleNamespace(record=lambda *_a, **_k: None, synchronize=lambda: None)
        grp0: list[int] = []
        with (
            _patch_cuda_event(return_value=ev_sw),
            patch.object(h.w, "_send_blocks", side_effect=cap_send),
        ):
            h.drive_step(m_sw)
            await _wait_until(
                lambda: (
                    (s_ := h.w.reqs_need_send.get(tid_sw)) is not None
                    and bool(s_.local_block_ids)
                )
            )
            sm_sw = h.w.reqs_need_send.get(tid_sw)
            if sm_sw is not None and sm_sw.local_block_ids:
                grp0 = list(sm_sw.local_block_ids[0])
                try:
                    await asyncio.wait_for(
                        h.w.send_kv_to_decode(
                            b"d-sw",
                            h.sock,
                            h.pull(tid_sw, "d-sw", blocks=list(range(len(grp0)))),
                        ),
                        timeout=5.0,
                    )
                except asyncio.TimeoutError:
                    pass
    # 128 tokens, sliding_window=48, block_size=16 -> only trailing <=4 active blocks
    # (either SW-clipped to 4 blocks with leading 0, or 8 blocks with >=4 leading 0s),
    # and real worker send_kv_to_decode transfers cleanly.
    nonzero = [b for b in grp0 if b != 0]
    sw_ok = (
        len(grp0) in (4, 8)
        and grp0[0] == 0
        and grp0[-1] != 0
        and 1 <= len(nonzero) <= 4
        and len(send_calls) == 1
    )
    out["details"]["sw_blocks"] = grp0
    out["details"]["sw_send_calls"] = send_calls
    out["sw_clipped_blocks_zero_padded"] = sw_ok

    # 3f. Negative eligibility guards: max_tokens>1, resumable, enable_kv_checksum, kv_both, hisparse
    def _is_not_armed(
        *,
        max_tokens: int = 1,
        resumable: bool = False,
        enable_kv_checksum: bool = False,
        kv_role: str = "kv_producer",
        hisparse_blocks: int | None = None,
        idx: int = 30,
    ) -> bool:
        c = _make_vllm_config(
            tmp_dir,
            kv_connector="MooncakeConnector",
            kv_role=kv_role,
            enable_kv_checksum=False,
        )
        if enable_kv_checksum:
            c.kv_transfer_config.enable_kv_checksum = True
        kv_c = KVCacheConfig(
            num_blocks=10000,
            kv_cache_tensors=[],
            kv_cache_groups=[
                _make_group(
                    ["layer"],
                    AttentionSpec(
                        block_size=16, num_kv_heads=1, head_size=64, dtype=torch.float16
                    ),
                )
            ],
        )
        if hisparse_blocks is not None:
            kv_c.hisparse_host_num_blocks = hisparse_blocks
        with _cuda_platform_ctx(cuda):
            sc = _create_scheduler(c, num_blocks=10000, kv_cache_config=kv_c)
        rq = _create_request(
            idx,
            20,
            max_tokens=max_tokens,
            do_remote_decode=True,
            resumable=resumable,
            seed=seed,
        )
        sc.add_request(rq)
        sc.schedule()
        try:
            return bool(sc.reset_prefix_cache(reset_running_requests=True))
        except RuntimeError:
            return False

    out["max_tokens_gt1_not_armed"] = _is_not_armed(max_tokens=4, idx=31)
    out["resumable_not_armed"] = _is_not_armed(resumable=True, idx=32)
    out["kv_checksum_not_armed"] = _is_not_armed(enable_kv_checksum=True, idx=33)
    out["kv_both_not_armed"] = _is_not_armed(kv_role="kv_both", idx=34)
    out["hisparse_not_armed"] = _is_not_armed(hisparse_blocks=16, idx=35)
    return out


# ---------------------------------------------------------------------------
# Suite 4: MultiConnector atomic reset_prefix_cache & preemption veto
# ---------------------------------------------------------------------------


async def _suite_multi_connector(seed: int, tmp_dir: Path) -> dict[str, Any]:
    out: dict[str, Any] = {"details": {}}
    cuda = _fake_cuda_platform()
    cfg = _make_vllm_config(
        tmp_dir,
        kv_connector="MultiConnector",
        kv_role="kv_producer",
        kv_connector_extra_config={
            "connectors": [
                {"kv_connector": "MooncakePullConnector", "kv_role": "kv_producer"},
                {"kv_connector": "MooncakeConnector", "kv_role": "kv_producer"},
            ]
        },
    )
    with _cuda_platform_ctx(cuda):
        sched = _create_scheduler(cfg, num_blocks=10000)

    assert isinstance(sched.connector, MultiConnector)
    r_ord = _create_request(40, 20, max_tokens=8, do_remote_decode=False, seed=seed)
    r_arm = _create_request(41, 20, max_tokens=1, do_remote_decode=True, seed=seed)
    sched.add_request(r_ord)
    sched.add_request(r_arm)
    s1 = sched.schedule()
    assert r_ord in sched.running and r_arm in sched.running

    # Forced prefix-cache reset MUST raise RuntimeError BEFORE preempting r_ord!
    try:
        sched.reset_prefix_cache(reset_running_requests=True)
        out["armed_vetoes_reset"] = False
    except RuntimeError:
        out["armed_vetoes_reset"] = True

    out["ordinary_req_not_partially_preempted"] = (
        r_ord in sched.running and r_ord.status == RequestStatus.RUNNING
    )
    out["armed_req_still_running"] = (
        r_arm in sched.running and r_arm.status == RequestStatus.RUNNING
    )

    # Once r_arm finishes/commits and releases its KV transfer blocks, forced reset MUST succeed!
    sched.update_from_output(s1, _runner_output([r_ord, r_arm]))
    s2 = sched.schedule()
    sched.update_from_output(
        s2, _runner_output([r_ord], finished_sending={r_arm.request_id})
    )
    out["after_commit_reset_succeeds"] = bool(
        sched.reset_prefix_cache(reset_running_requests=True)
    )
    return out


# ---------------------------------------------------------------------------
# Suite 5: NixlPushConnector E2E Scheduler + Real Worker __init__ Lifecycle
# ---------------------------------------------------------------------------


class _FakeNixlWrapper:
    def __init__(self, agent_name: str, config: Any = None) -> None:
        self.agent_name = agent_name
        self.check_xfer_state = MagicMock(return_value="DONE")
        self.release_xfer_handle = MagicMock()
        self.get_new_notifs = MagicMock(return_value={})
        self.send_notif = MagicMock()
        self.get_agent_metadata = MagicMock(return_value=b"meta")
        self.register_memory = MagicMock(return_value=object())
        self.deregister_memory = MagicMock()
        self.get_reg_descs = MagicMock(return_value=object())
        self.prep_xfer_dlist = MagicMock(return_value=object())
        self.release_dlist_handle = MagicMock()


def _build_nixl_push_connector_worker(
    tmp_dir: Path,
    *,
    pcp_size: int = 1,
    pcp_rank: int = 0,
) -> tuple[NixlPushConnector, Any, MagicMock]:
    cfg = _make_vllm_config(
        tmp_dir,
        kv_connector="NixlPushConnector",
        kv_role="kv_producer",
        pcp_size=pcp_size,
        dcp_size=1,
    )
    cfg.kv_transfer_config.kv_buffer_device = "cuda"
    kv_cfg = _as_single_stage(
        KVCacheConfig(
            num_blocks=64,
            kv_cache_tensors=[],
            kv_cache_groups=[
                _make_group(
                    ["layer"],
                    AttentionSpec(
                        block_size=16, num_kv_heads=1, head_size=64, dtype=torch.float16
                    ),
                )
            ],
        )
    )
    cuda = _fake_cuda_platform()
    mock_pp = MagicMock(rank_in_group=0, world_size=1)
    mock_pcp = MagicMock(rank_in_group=pcp_rank, world_size=pcp_size)
    with (
        set_current_vllm_config(cfg),
        patch.object(nixl_base_worker, "NixlWrapper", _FakeNixlWrapper),
        patch.object(nixl_base_worker, "check_nixl_version", lambda *a, **k: None),
        patch.object(nixl_base_worker, "nixl_agent_config", None),
        _cuda_platform_ctx(cuda),
        patch.object(nixl_base_worker, "get_tensor_model_parallel_rank", return_value=0),
        patch.object(
            nixl_base_worker, "get_tensor_model_parallel_world_size", return_value=1
        ),
        patch.object(nixl_base_worker, "get_pcp_group", return_value=mock_pcp),
        patch.object(nixl_base_worker, "get_pp_group", return_value=mock_pp, create=True),
        patch.object(nixl_base_worker, "get_ip", return_value="127.0.0.1", create=True),
        patch.object(
            nixl_base_worker,
            "get_current_attn_backends",
            return_value=[
                MagicMock(
                    get_name=MagicMock(return_value="FLASH_ATTN"),
                    get_supported_kernel_block_sizes=MagicMock(return_value=[16]),
                )
            ],
            create=True,
        ),
        patch("torch.accelerator.current_device_index", return_value=0),
    ):
        conn = NixlPushConnector(cfg, KVConnectorRole.WORKER, kv_cfg)
    w = conn.connector_worker
    assert w is not None
    w.device_id = 2
    w.transfer_topo = MagicMock()
    w._send_heartbeats = MagicMock()
    return conn, w, cuda


def _reg_notif_bytes(req_id: str, transfer_id: str) -> bytes:
    payload = {
        "request_id": req_id,
        "decode_engine_id": "decode-engine",
        "decode_host": "10.0.0.2",
        "decode_port": 5602,
        "decode_tp_size": 1,
        "local_block_ids": ([100, 101],),
        "remote_engine_id": "prefill-engine",
        "remote_host": "10.0.0.1",
        "remote_port": 5601,
        "remote_tp_size": 1,
        "transfer_id": transfer_id,
    }
    return PUSH_REG_NOTIF_PREFIX + msgspec.msgpack.encode(payload)


def _suite_nixl_push(seed: int, tmp_dir: Path) -> dict[str, Any]:
    out: dict[str, Any] = {"details": {}}
    cuda = _fake_cuda_platform()
    cfg = _make_vllm_config(
        tmp_dir,
        kv_connector="NixlPushConnector",
        kv_role="kv_producer",
        async_scheduling=True,
    )
    cfg.kv_transfer_config.kv_buffer_device = "cuda"
    with _cuda_platform_ctx(cuda):
        sched = _create_scheduler(cfg, num_blocks=10000)

    out["async_defer_block_free_unchanged"] = not sched.defer_block_free
    r1 = _create_request(51, 150, max_tokens=1, do_remote_decode=True, seed=seed)
    r2 = _create_request(52, 20, max_tokens=1, do_remote_decode=True, seed=seed)
    r3 = _create_request(53, 20, max_tokens=1, do_remote_decode=True, seed=seed)
    r_unarmed = _create_request(54, 150, max_tokens=1, do_remote_decode=True, seed=seed)

    # Chunk 1 and 2 of r1 must NOT arm
    sched.add_request(r1)
    sched.schedule()
    c1_reset = bool(sched.reset_prefix_cache(reset_running_requests=True))
    m1 = sched.schedule().kv_connector_metadata
    m2 = sched.schedule().kv_connector_metadata
    c2_reset = bool(sched.reset_prefix_cache(reset_running_requests=True))
    out["chunk1_2_not_armed"] = c1_reset and c2_reset

    # Re-run r1 through all 3 chunks so chunk 3 arms r1
    for _ in range(3):
        s_r1 = sched.schedule()
    try:
        sched.reset_prefix_cache(reset_running_requests=True)
        out["chunk3_armed_blocks_reset"] = False
    except RuntimeError:
        out["chunk3_armed_blocks_reset"] = True

    # Add r2 (will commit) and r3 (will abort) + r_unarmed (chunk 1 only, not armed)
    sched.add_request(r2)
    sched.add_request(r3)
    s_arm_23 = sched.schedule()
    arm_meta = s_arm_23.kv_connector_metadata
    assert isinstance(arm_meta, NixlConnectorMetadata)

    # Abort r3, complete r2
    sched.finish_requests(r3.request_id, RequestStatus.FINISHED_ABORTED)
    sched.update_from_output(s_arm_23, _runner_output([r2]))

    # r1 is still armed -> reset_prefix_cache still raises
    try:
        sched.reset_prefix_cache(reset_running_requests=True)
        out["settle_keeps_chunk3_protected"] = False
    except RuntimeError:
        out["settle_keeps_chunk3_protected"] = True

    settle_meta = sched.schedule().kv_connector_metadata
    assert isinstance(settle_meta, NixlConnectorMetadata)
    out["settle_commits_ok_without_dup_push"] = (
        r2.request_id in settle_meta.reqs_to_send
        and r2.request_id not in settle_meta.push_finished_blocks
    )
    out["settle_cancels_aborted_and_holds_blocks"] = (
        r3.request_id in settle_meta.reqs_not_processed
        and r3.request_id in sched.requests
    )

    # Now drive a REAL NixlPushConnector worker (via real __init__)!
    # Part A: Event gate causal order (record -> sync -> write) + device binding + thread checks
    conn_w, w, w_cuda = _build_nixl_push_connector_worker(tmp_dir)
    try:
        main_tid = threading.get_ident()
        seq_lock = threading.Lock()
        seq_counter = {"n": 0}
        order: list[str] = []
        sync_events: list[tuple[int, int]] = []
        write_events: list[tuple[int, int]] = []
        bind_events: list[tuple[int, int, Any, str]] = []
        ev_calls_nixl: list[tuple[tuple[Any, ...], dict[str, Any]]] = []
        write_done = threading.Event()

        def _rec_bind(src: str, *args: Any, **kwargs: Any) -> None:
            dev = args[0] if args else kwargs.get("device")
            tid = threading.get_ident()
            with seq_lock:
                seq_counter["n"] += 1
                bind_events.append((seq_counter["n"], tid, dev, src))

        def _on_record(*_a: Any, **_k: Any) -> None:
            with seq_lock:
                seq_counter["n"] += 1
                order.append("record")

        def _on_sync() -> None:
            tid = threading.get_ident()
            with seq_lock:
                seq_counter["n"] += 1
                order.append("sync")
                sync_events.append((seq_counter["n"], tid))

        ev = SimpleNamespace(record=_on_record, synchronize=_on_sync)

        def fake_xfer(**kw: Any) -> None:
            tid = threading.get_ident()
            with seq_lock:
                seq_counter["n"] += 1
                order.append("write")
                write_events.append((seq_counter["n"], tid))
            write_done.set()

        # Pre-seed decoder registration notif for r2 so writer immediately fires on arm_meta
        tid2 = r2.kv_transfer_params["transfer_id"]
        call_idx = {"n": 0}

        def get_notifs():
            call_idx["n"] += 1
            if call_idx["n"] == 1:
                return {"decode-engine": [_reg_notif_bytes(r2.request_id, tid2)]}
            return {}

        w.nixl_wrapper.get_new_notifs = get_notifs
        w_cuda.set_device.side_effect = lambda *a, **k: _rec_bind("platform", *a, **k)

        with (
            _capture_logger_errors(
                getattr(nixl_push_worker, "logger", None),
                getattr(nixl_base_worker, "logger", None),
            ) as writer_logs,
            _cuda_platform_ctx(w_cuda),
            patch(
                "torch.cuda.set_device",
                side_effect=lambda *a, **k: _rec_bind("torch", *a, **k),
            ),
            _patch_cuda_event(factory=lambda *a, **k: ev, calls=ev_calls_nixl),
            patch.object(w, "_ensure_handshake", lambda *a, **k: None),
            patch.object(w, "_logical_to_kernel_block_ids", lambda x, r: x),
            patch.object(w, "_xfer_blocks_for_req", side_effect=fake_xfer),
        ):
            with seq_lock:
                bind_events.clear()
                sync_events.clear()
                write_events.clear()
                order.clear()
                ev_calls_nixl.clear()
                seq_counter["n"] = 0

            # Start real writer thread
            w._push_writer_thread = threading.Thread(
                target=w._push_writer_loop, daemon=True, name="test-nixl-writer"
            )
            w._push_writer_thread.start()

            conn_w.bind_connector_metadata(arm_meta)
            try:
                conn_w.start_load_kv(None)  # type: ignore[arg-type]
                conn_w.wait_for_save()
            finally:
                conn_w.clear_connector_metadata()

            if not write_done.wait(5.0):
                diag = {
                    "writer_alive": (
                        w._push_writer_thread.is_alive()
                        if w._push_writer_thread is not None
                        else None
                    ),
                    "writer_logs": list(writer_logs),
                    "get_notifs_calls": call_idx["n"],
                    "r2_req_id": r2.request_id,
                    "tid2": tid2,
                    "arm_reqs_in_batch": sorted(
                        getattr(arm_meta, "reqs_in_batch", ()) or ()
                    ),
                    "arm_push_armed_blocks": sorted(
                        (getattr(arm_meta, "push_armed_blocks", None) or {}).keys()
                    ),
                    "reqs_to_process": sorted(
                        getattr(w, "_reqs_to_process", ()) or ()
                    ),
                    "reqs_to_send": sorted(
                        (getattr(w, "_reqs_to_send", None) or {}).keys()
                    ),
                    "pending_d_regs": sorted(
                        (getattr(w, "_pending_d_registrations", None) or {}).keys()
                    ),
                    "push_finished_blocks": sorted(
                        (getattr(w, "_push_finished_blocks", None) or {}).keys()
                    ),
                    "finished_inbox_qsize": (
                        w._finished_blocks_inbox.qsize()
                        if hasattr(w, "_finished_blocks_inbox")
                        else None
                    ),
                    "kv_ready_events": sorted(
                        (getattr(w, "_kv_ready_events", None) or {}).keys()
                    ),
                    "armed_pushes": dict(getattr(w, "_armed_pushes", None) or {}),
                    "order": list(order),
                    "bind_events": list(bind_events),
                    "sync_events": list(sync_events),
                    "write_events": list(write_events),
                    "ev_calls": [
                        (len(a), repr(a), sorted(k.items())) for a, k in ev_calls_nixl
                    ],
                }
                raise AssertionError(
                    f"writer thread did not execute armed write: {diag!r}"
                )
            rec_idxs = [i for i, op in enumerate(order) if op == "record"]
            sync_idx = order.index("sync") if "sync" in order else -1
            write_idx = order.index("write") if "write" in order else -1
            out["worker_event_causal_order_record_sync_write"] = (
                bool(rec_idxs)
                and sync_idx != -1
                and write_idx != -1
                and rec_idxs[-1] < sync_idx < write_idx
            )
            first_sync_seq, sync_tid = sync_events[0] if sync_events else (-1, -1)
            _, write_tid = write_events[0] if write_events else (-1, -1)
            out["worker_binds_device_before_sync"] = bool(
                sync_events
                and any(
                    dev == w.device_id and tid != main_tid and seq < first_sync_seq
                    for seq, tid, dev, _src in bind_events
                )
            )
            out["worker_sync_and_write_on_writer_thread"] = bool(
                sync_events
                and write_events
                and sync_tid != main_tid
                and sync_tid == write_tid
            )
            out["worker_event_blocking_true"] = _event_called_with_blocking(
                ev_calls_nixl
            )
            out["details"]["nixl_order"] = list(order)
            out["details"]["nixl_bind_events"] = [
                {"seq": s, "tid": t, "dev": repr(d), "src": src}
                for s, t, d, src in bind_events
            ]
            out["details"]["nixl_main_tid"] = main_tid
            out["details"]["nixl_sync_tid"] = sync_tid
            out["details"]["nixl_write_tid"] = write_tid
            out["details"]["nixl_ev_calls"] = [
                (len(a), repr(a), sorted(k.items())) for a, k in ev_calls_nixl
            ]
    finally:
        w.shutdown()

    # Part B: Stop-during-sync aborts cleanly without calling _xfer_blocks_for_req
    conn_b, wb, wb_cuda = _build_nixl_push_connector_worker(tmp_dir)
    try:
        main_tid_b = threading.get_ident()
        sync_tids_b: list[int] = []
        writes_b: list[Any] = []
        sync_hit = threading.Event()

        def stop_on_sync() -> None:
            sync_tids_b.append(threading.get_ident())
            wb._push_writer_stop.set()
            sync_hit.set()

        ev_stop = SimpleNamespace(
            record=lambda *_a, **_k: None, synchronize=stop_on_sync
        )
        tid2 = r2.kv_transfer_params["transfer_id"]
        notifs_sent = {"done": False}

        def get_notifs_b():
            if not notifs_sent["done"]:
                notifs_sent["done"] = True
                return {"decode-engine": [_reg_notif_bytes(r2.request_id, tid2)]}
            return {}

        wb.nixl_wrapper.get_new_notifs = get_notifs_b
        with (
            _capture_logger_errors(
                getattr(nixl_push_worker, "logger", None),
                getattr(nixl_base_worker, "logger", None),
            ) as writer_logs_b,
            _cuda_platform_ctx(wb_cuda),
            _patch_cuda_event(factory=lambda *a, **k: ev_stop),
            patch.object(wb, "_ensure_handshake", lambda *a, **k: None),
            patch.object(wb, "_logical_to_kernel_block_ids", lambda x, r: x),
            patch.object(wb, "_xfer_blocks_for_req", side_effect=lambda **k: writes_b.append(k)),
        ):
            wb._push_writer_thread = threading.Thread(
                target=wb._push_writer_loop, daemon=True, name="test-nixl-writer-stop"
            )
            wb._push_writer_thread.start()
            conn_b.bind_connector_metadata(arm_meta)
            try:
                conn_b.start_load_kv(None)  # type: ignore[arg-type]
                conn_b.wait_for_save()
            finally:
                conn_b.clear_connector_metadata()

            if not sync_hit.wait(5.0):
                raise AssertionError(
                    "stop-during-sync event never synchronized: "
                    f"writer_alive={wb._push_writer_thread.is_alive()} "
                    f"writer_logs={list(writer_logs_b)!r}"
                )
            wb._push_writer_thread.join(timeout=3.0)
            out["worker_stop_during_sync_skips_write"] = len(writes_b) == 0
            out["worker_stop_sync_on_writer_thread"] = bool(
                sync_tids_b and all(t != main_tid_b for t in sync_tids_b)
            )
    finally:
        wb.shutdown()

    # Part C: Early completion hold until commit + cancel waits for in-flight write
    conn_c, wc, wc_cuda = _build_nixl_push_connector_worker(tmp_dir)
    try:
        ev_c = SimpleNamespace(record=lambda *_a, **_k: None, synchronize=lambda: None)
        with (
            _cuda_platform_ctx(wc_cuda),
            _patch_cuda_event(factory=lambda *a, **k: ev_c),
        ):
            conn_c.bind_connector_metadata(arm_meta)
            try:
                conn_c.start_load_kv(None)  # type: ignore[arg-type]
                conn_c.wait_for_save()
            finally:
                conn_c.clear_connector_metadata()

            # Simulate in-flight NIXL WRITE handles: r2 is DONE, r3 is still PROC
            with wc._sending_transfers_lock:
                wc._sending_transfers[r2.request_id] = [101]
                wc._inflight_pushes[r2.request_id] = "decode-engine"
                wc._sending_transfers[r3.request_id] = [102]
                wc._inflight_pushes[r3.request_id] = "decode-engine"
            wc.nixl_wrapper.check_xfer_state.side_effect = {101: "DONE", 102: "PROC"}.get

            fin_early, _ = conn_c.get_finished(set())
            out["worker_early_done_held_before_commit"] = not fin_early

            # Now deliver settle_meta (commits r2, cancels r3)
            conn_c.bind_connector_metadata(settle_meta)
            try:
                conn_c.start_load_kv(None)  # type: ignore[arg-type]
            finally:
                conn_c.clear_connector_metadata()

            fin_commit, _ = conn_c.get_finished(set())
            out["worker_commit_releases_done_only"] = fin_commit == {r2.request_id}

            # Now r3's in-flight WRITE terminates (ERR/DONE) -> r3 must now be released!
            wc.nixl_wrapper.check_xfer_state.side_effect = lambda h: "ERR"
            fin_cancel, _ = conn_c.get_finished(set())
            out["worker_cancel_waits_for_inflight_write_then_releases"] = (
                fin_cancel == {r3.request_id}
            )
    finally:
        wc.shutdown()

    # Part D: Replicated PCP non-primary rank (pcp_rank=1, pcp_dcp_sharded=False)
    conn_pcp, wp, wp_cuda = _build_nixl_push_connector_worker(
        tmp_dir, pcp_size=2, pcp_rank=1
    )
    try:
        with _cuda_platform_ctx(wp_cuda):
            conn_pcp.bind_connector_metadata(arm_meta)
            try:
                conn_pcp.start_load_kv(None)  # type: ignore[arg-type]
                conn_pcp.wait_for_save()
            finally:
                conn_pcp.clear_connector_metadata()

            fin_pcp_early, _ = conn_pcp.get_finished(set())
            # Add an unarmed request ID to reqs_not_processed on a copy of settle_meta
            settle_pcp = copy.deepcopy(settle_meta)
            settle_pcp.reqs_not_processed = set(settle_meta.reqs_not_processed) | {
                r_unarmed.request_id
            }
            conn_pcp.bind_connector_metadata(settle_pcp)
            try:
                conn_pcp.start_load_kv(None)  # type: ignore[arg-type]
            finally:
                conn_pcp.clear_connector_metadata()

            fin_pcp, _ = conn_pcp.get_finished(set())
            out["replicated_pcp_settles_committed_and_cancelled_only"] = (
                not fin_pcp_early and fin_pcp == {r2.request_id, r3.request_id}
            )
            out["details"]["fin_pcp"] = sorted(fin_pcp or ())
    finally:
        wp.shutdown()

    return out


# ---------------------------------------------------------------------------
# Entrypoint
# ---------------------------------------------------------------------------


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()

    payload = json.loads(args.input.read_text(encoding="utf-8"))
    run_nonce = payload["run_nonce"]
    seed = int(payload["params"]["seed"])

    observations: dict[str, Any] = {}
    with tempfile.TemporaryDirectory(prefix="vllm-far-ver-") as tmp:
        tmp_dir = Path(tmp)
        suites = [
            (
                "mooncake_e2e_arm_event_dedup_commit",
                lambda: asyncio.run(_suite_mooncake_e2e(seed, tmp_dir)),
            ),
            (
                "mooncake_cancel_reuse_and_sync_error",
                lambda: asyncio.run(_suite_mooncake_cancel_and_error(seed, tmp_dir)),
            ),
            (
                "mooncake_eligibility_and_scheduler_guards",
                lambda: asyncio.run(_suite_mooncake_eligibility(seed, tmp_dir)),
            ),
            (
                "multi_connector_atomic_preemption_and_reset",
                lambda: asyncio.run(_suite_multi_connector(seed, tmp_dir)),
            ),
            (
                "nixl_push_e2e_arm_event_settle_and_pcp",
                lambda: _suite_nixl_push(seed, tmp_dir),
            ),
        ]
        for name, fn in suites:
            try:
                observations[name] = fn()
            except Exception as exc:
                observations[name] = {
                    "_error": f"{type(exc).__name__}: {exc}",
                    "_traceback": traceback.format_exc(),
                }

    args.output.write_text(
        json.dumps(
            {"run_nonce": run_nonce, "observations": observations},
            indent=2,
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
