#!/usr/bin/env python3
"""Unprivileged (uid=65534) observation-only worker for
vllm-kv-offload-store-on-preemption.

Executes candidate vLLM code strictly through public base-commit APIs under a
read-only root snapshot of /workspace/vllm/vllm, completely offline, without
importing /workspace/vllm/tests or relying on PR-private internal names.
"""

from __future__ import annotations

import argparse
from collections.abc import Callable
import inspect
import json
import os
from pathlib import Path
import random
import tempfile
import traceback
from typing import Any
from unittest.mock import patch

import torch

from vllm.config import (
    AttentionConfig,
    CacheConfig,
    DeviceConfig,
    KVEventsConfig,
    KVTransferConfig,
    ModelConfig,
    SchedulerConfig,
    SpeculativeConfig,
    VllmConfig,
)
from vllm.distributed.kv_transfer.kv_connector.v1.offloading.common import (
    OffloadingConnectorMetadata,
    OffloadingWorkerMetadata,
)
from vllm.distributed.kv_transfer.kv_connector.v1.offloading_connector import (
    OffloadingConnector,
)
from vllm.sampling_params import SamplingParams
from vllm.utils.hashing import sha256
from vllm.v1.core.kv_cache_utils import (
    get_request_block_hasher,
    init_none_hash,
    resolve_kv_cache_block_sizes,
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
    KVCacheSpec,
    KVCacheStage,
    KVCacheTensor,
    MambaSpec,
)
from vllm.v1.kv_offload.base import GPULoadStoreSpec, StoreTrigger
from vllm.v1.kv_offload.config import (
    OffloadingCacheConfig,
    OffloadingConfig,
    OffloadingGroupConfig,
    OffloadingModelConfig,
    OffloadingParallelConfig,
)
from vllm.v1.kv_offload.cpu.spec import CPUOffloadingSpec
from vllm.v1.kv_offload.fs.spec import FSOffloadingSpec
from vllm.v1.kv_offload.tiering.spec import TieringOffloadingSpec
from vllm.v1.outputs import KVConnectorOutput, ModelRunnerOutput
from vllm.v1.request import Request, RequestStatus
from vllm.v1.structured_output import StructuredOutputManager


# ---------------------------------------------------------------------------
# Standalone offline fixtures (no reliance on /workspace/vllm/tests)
# ---------------------------------------------------------------------------

EOS_TOKEN_ID = 999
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


def _make_offloading_config(
    *,
    spec_name: str = "CPUOffloadingSpec",
    cpu_bytes_to_use: int | None = 1 << 20,
    extra_config: dict[str, Any] | None = None,
    blocks_per_chunk: int = 1,
    tokens_per_hash: int = 16,
    worker_kv_bytes_per_block: int = 8,
) -> OffloadingConfig:
    normalized = dict(extra_config or {})
    normalized["spec_name"] = spec_name
    if cpu_bytes_to_use is not None:
        normalized["cpu_bytes_to_use"] = cpu_bytes_to_use
    return OffloadingConfig(
        groups=(OffloadingGroupConfig(16, ("layer",), 0),),
        worker_kv_bytes_per_block=worker_kv_bytes_per_block,
        enable_kv_cache_events=False,
        extra_config=normalized,
        engine_id="test-engine",
        model=OffloadingModelConfig(
            name="test-model", dtype="float16", max_model_len=4096
        ),
        cache=OffloadingCacheConfig(
            tokens_per_hash=tokens_per_hash,
            blocks_per_chunk=blocks_per_chunk,
        ),
        parallel=OffloadingParallelConfig(
            rank=0,
            world_size=1,
            local_world_size=1,
            tp_size=1,
            pp_size=1,
            pcp_size=1,
            dcp_size=1,
            data_parallel_index=0,
            data_parallel_size=1,
            data_parallel_rank_local=0,
            is_parallelism_agnostic=False,
        ),
        replicated_layout=False,
        canonical_layout=False,
        default_num_blocks=None,
    )


def _make_group(
    layer_names: list[str],
    layer: KVCacheSpec | KVCacheLayerConfig,
) -> KVCacheGroup:
    if isinstance(layer, KVCacheLayerConfig):
        return KVCacheGroup.from_layers(dict.fromkeys(layer_names, layer))
    manager_cls = (
        MambaManager if isinstance(layer, MambaSpec) else FullAttentionManager
    )
    cfg = KVCacheLayerConfig(manager_cls.config(), layer)
    return KVCacheGroup.from_layers(dict.fromkeys(layer_names, cfg))


def _sliding_window_layer(*, sliding_window: int, **spec_kwargs) -> KVCacheLayerConfig:
    return SlidingWindowManager.layer_config(
        AttentionSpec(**spec_kwargs),
        sliding_window=sliding_window,
    )


def _mamba_layer(
    *, enable_prefix_caching: bool = False, **spec_kwargs
) -> KVCacheLayerConfig:
    return MambaManager.layer_config(
        MambaSpec(**spec_kwargs),
        enable_prefix_caching=enable_prefix_caching,
    )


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


def _make_mro(
    reqs: list[Request],
    *,
    token_id: int = 0,
    finished_recving: set[str] | None = None,
    worker_meta: OffloadingWorkerMetadata | None = None,
) -> ModelRunnerOutput:
    kv_out = None
    if finished_recving or worker_meta is not None:
        kv_out = KVConnectorOutput(
            finished_sending=set(),
            finished_recving=set(finished_recving) if finished_recving else set(),
            kv_connector_worker_meta=worker_meta,
        )
    return ModelRunnerOutput(
        req_ids=[r.request_id for r in reqs],
        sampled_token_ids=[[token_id] for _ in reqs],
        pooler_output=None,
        kv_connector_output=kv_out,
    )


class RealOffloadHarness:
    """Drives real vLLM Scheduler/AsyncScheduler + OffloadingConnector +
    CPUOffloadingSpec + CPUOffloadingManager strictly through public APIs."""

    def __init__(
        self,
        tmp_dir: Path,
        *,
        block_size: int = 4,
        num_gpu_blocks: int = 100,
        blocks_per_chunk: int = 1,
        num_cpu_chunks: int = 32,
        async_scheduling: bool = False,
        kv_cache_groups: list[KVCacheGroup] | None = None,
        extra_config: dict[str, Any] | None = None,
        speculative_config: SpeculativeConfig | None = None,
    ) -> None:
        global _NONE_HASH_INIT
        self.block_size = block_size
        self.blocks_per_chunk = blocks_per_chunk
        self.async_scheduling = async_scheduling
        self._req_counter = 0

        if kv_cache_groups is None:
            kv_cache_groups = [
                _make_group(
                    ["layer"],
                    AttentionSpec(
                        block_size=block_size,
                        num_kv_heads=1,
                        head_size=1,
                        dtype=torch.float32,
                    ),
                )
            ]

        block_stride = max(group.page_size_bytes for group in kv_cache_groups)
        kv_cache_tensors = []
        for group in kv_cache_groups:
            first_spec = next(iter(group.kv_cache_specs.values()))
            kv_cache_tensors.append(
                KVCacheTensor(
                    size=block_stride * num_gpu_blocks,
                    layers=list(group.layer_names),
                    layer_stride=first_spec.page_size_bytes * num_gpu_blocks,
                    block_stride=first_spec.page_size_bytes,
                )
            )
        kv_cache_config = _as_single_stage(
            KVCacheConfig(
                num_blocks=num_gpu_blocks,
                kv_cache_tensors=kv_cache_tensors,
                kv_cache_groups=kv_cache_groups,
            )
        )

        # Compute exact cpu_bytes_to_use so CPUOffloadingSpec allocates num_cpu_chunks.
        align = CPUOffloadingSpec.BLOCK_SIZE_ALIGNMENT
        raw_chunk_bytes = kv_cache_config.max_stage_bytes_per_block * blocks_per_chunk
        aligned_chunk_bytes = max(align, ((raw_chunk_bytes + align - 1) // align) * align)
        cpu_bytes_to_use = num_cpu_chunks * aligned_chunk_bytes

        conn_extra: dict[str, Any] = {
            "spec_name": "CPUOffloadingSpec",
            "cpu_bytes_to_use": cpu_bytes_to_use,
        }
        if blocks_per_chunk > 1:
            conn_extra["blocks_per_chunk"] = blocks_per_chunk
        if extra_config:
            conn_extra.update(extra_config)

        model_dir = _ensure_dummy_model_dir(tmp_dir)
        model_config = ModelConfig(
            model=model_dir,
            dtype="float16",
            seed=42,
            skip_tokenizer_init=True,
        )
        scheduler_config = SchedulerConfig(
            max_num_seqs=16,
            max_num_batched_tokens=1000,
            max_model_len=4096,
            enable_chunked_prefill=True,
            is_encoder_decoder=model_config.is_encoder_decoder,
            async_scheduling=async_scheduling,
            disable_hybrid_kv_cache_manager=False,
        )
        cache_config = CacheConfig(
            block_size=block_size,
            gpu_memory_utilization=0.9,
            cache_dtype="auto",
            enable_prefix_caching=True,
        )
        cache_config.kv_cache_layout = "LBNHC"
        kv_transfer_config = KVTransferConfig(
            kv_connector="OffloadingConnector",
            kv_role="kv_both",
            kv_connector_extra_config=conn_extra,
        )

        with patch("vllm.triton_utils.HAS_TRITON", True):
            vllm_config = VllmConfig(
                scheduler_config=scheduler_config,
                model_config=model_config,
                cache_config=cache_config,
                kv_transfer_config=kv_transfer_config,
                device_config=DeviceConfig("cpu"),
                attention_config=AttentionConfig(),
                speculative_config=speculative_config,
            )
        vllm_config.num_hash_lookahead_tokens = (
            vllm_config._resolve_num_hash_lookahead_tokens()
        )
        vllm_config.kv_events_config = KVEventsConfig(
            enable_kv_cache_events=True,
            publisher="null",
        )
        vllm_config.cache_config.num_gpu_blocks = num_gpu_blocks

        sched_block_size, hash_block_size = resolve_kv_cache_block_sizes(
            kv_cache_config, vllm_config
        )
        scheduler_cls = AsyncScheduler if async_scheduling else Scheduler
        self.scheduler: Scheduler = scheduler_cls(
            vllm_config=vllm_config,
            kv_cache_config=kv_cache_config,
            collect_stats=True,
            structured_output_manager=StructuredOutputManager(vllm_config),
            block_size=sched_block_size,
            hash_block_size=hash_block_size,
        )
        self.num_kv_groups = len(kv_cache_groups)

        assert isinstance(self.scheduler.connector, OffloadingConnector)
        self.connector: OffloadingConnector = self.scheduler.connector

        # Observe trigger argument passed to public OffloadingManager.prepare_store.
        self.seen_store_triggers: list[StoreTrigger] = []
        self.seen_store_keys: set[Any] = set()
        manager = self.connector.scheduler.manager
        orig_prepare_store = manager.prepare_store
        prepare_store_sig = inspect.signature(orig_prepare_store)

        def _wrapped_prepare_store(*args, **kwargs):
            bound = prepare_store_sig.bind_partial(*args, **kwargs)
            bound.apply_defaults()
            trig = bound.arguments.get("trigger")
            if trig is not None:
                self.seen_store_triggers.append(trig)
            offered = bound.arguments.get("keys")
            if offered is not None:
                self.seen_store_keys.update(offered)
            return orig_prepare_store(*args, **kwargs)

        manager.prepare_store = _wrapped_prepare_store  # type: ignore[method-assign]

        if not _NONE_HASH_INIT:
            init_none_hash(sha256)
            _NONE_HASH_INIT = True
        self._block_hasher = get_request_block_hasher(
            hash_block_size or block_size,
            sha256,
            self.scheduler.num_hash_lookahead_tokens,
        )

    def add_request(
        self,
        token_ids: list[int],
        *,
        req_id: str | None = None,
        kv_transfer_params: dict[str, Any] | None = None,
    ) -> Request:
        if req_id is None:
            self._req_counter += 1
            req_id = f"req-{self._req_counter}"
        sp = SamplingParams(max_tokens=1000)
        sp.update_from_generation_config({}, EOS_TOKEN_ID)
        req = Request(
            request_id=req_id,
            prompt_token_ids=list(token_ids),
            sampling_params=sp,
            pooling_params=None,
            block_hasher=self._block_hasher,
        )
        if kv_transfer_params is not None:
            req.kv_transfer_params = dict(kv_transfer_params)
        self.scheduler.add_request(req)
        return req

    def _snapshot_req_blocks(self) -> dict[str, tuple[list[int], ...]]:
        snap: dict[str, tuple[list[int], ...]] = {}
        for req_id in list(self.scheduler.requests.keys()):
            try:
                groups = self.scheduler.kv_cache_manager.get_block_ids(req_id)
                snap[req_id] = tuple(list(g) for g in groups)
            except Exception:
                pass
        return snap

    @staticmethod
    def _resolve_offsets(
        gpu_spec: GPULoadStoreSpec,
        req_blocks: tuple[list[int], ...],
    ) -> list[tuple[int, int]]:
        """Map a GPULoadStoreSpec's physical block_ids to (group_idx, offset)."""
        group_sizes = gpu_spec.group_sizes or [len(gpu_spec.block_ids)]
        offsets: list[tuple[int, int]] = []
        cursor = 0
        for group_idx, size in enumerate(group_sizes):
            g_blocks = req_blocks[group_idx] if group_idx < len(req_blocks) else []
            bid_to_idx = {bid: idx for idx, bid in enumerate(g_blocks) if bid != 0}
            for bid in gpu_spec.block_ids[cursor : cursor + size]:
                b = int(bid)
                if b == 0:
                    continue
                if b in bid_to_idx:
                    offsets.append((group_idx, bid_to_idx[b]))
            cursor += size
        return offsets

    @staticmethod
    def _aggregate_gpu_spec_groups(
        jobs: list[tuple[int, Any]],
        spec_attr: str,
        num_groups: int,
    ) -> tuple[list[int], list[list[int]], list[int | None]] | None:
        """Aggregate GPULoadStoreSpec block IDs, group sizes, and starting
        block indices per KV cache group across all jobs for a request."""
        per_group_ids: list[list[int]] = [[] for _ in range(num_groups)]
        per_group_min_idx: list[int | None] = [None] * num_groups
        for _, job in jobs:
            spec = getattr(job, spec_attr)
            if not isinstance(spec, GPULoadStoreSpec):
                return None
            gsizes = list(spec.group_sizes or [len(spec.block_ids)])
            if len(gsizes) != num_groups or sum(gsizes) != len(spec.block_ids):
                return None
            b_indices = (
                list(spec.block_indices)
                if spec.block_indices is not None
                else [0] * num_groups
            )
            if len(b_indices) != num_groups:
                return None
            cursor = 0
            for g_idx, g_size in enumerate(gsizes):
                chunk_bids = [
                    int(x) for x in spec.block_ids[cursor : cursor + g_size]
                ]
                per_group_ids[g_idx].extend(chunk_bids)
                if g_size > 0:
                    prev = per_group_min_idx[g_idx]
                    cur = int(b_indices[g_idx])
                    per_group_min_idx[g_idx] = cur if prev is None else min(prev, cur)
                cursor += g_size
        return [len(g) for g in per_group_ids], per_group_ids, per_group_min_idx

    def run_single_req(
        self,
        decoded_tokens: list[int],
        *,
        post_step_fn: Callable[[], None] | None = None,
        max_steps: int = 80,
    ) -> dict[str, Any]:
        """Step scheduler until decoded_tokens are exhausted (and if EOS was
        generated, until the request drains). Returns recorded store/load/flush
        offsets."""
        stored_offsets: set[tuple[int, int]] = set()
        flushed_offsets: set[tuple[int, int]] = set()
        loaded_offsets: set[tuple[int, int]] = set()
        store_job_count = 0
        load_job_count = 0
        all_stores_flushed = True
        preempted_ids: set[str] = set()

        tokens_iter = iter(decoded_tokens)
        token_id = next(tokens_iter, None)
        prev_out = None
        prev_mro = None

        for _ in range(max_steps):
            if (
                not self.scheduler.requests
                and not self.scheduler.finished_req_ids
                and not self.connector.has_pending_push_work()
                and prev_mro is None
            ):
                break

            pre_blocks = self._snapshot_req_blocks()
            out = self.scheduler.schedule()
            post_blocks = self._snapshot_req_blocks()
            preempted_ids.update(out.preempted_req_ids or ())

            meta = out.kv_connector_metadata
            assert isinstance(meta, OffloadingConnectorMetadata)
            jobs_to_flush = set(meta.jobs_to_flush or ())

            completed_jobs: dict[int, int] = {}
            finished_recving: set[str] = set()

            for job_id, job in meta.store_jobs.items():
                store_job_count += 1
                assert isinstance(job.src_spec, GPULoadStoreSpec)
                is_preempted = job.req_id in (out.preempted_req_ids or ())
                ref_blocks = (
                    pre_blocks.get(job.req_id)
                    if is_preempted
                    else (post_blocks.get(job.req_id) or pre_blocks.get(job.req_id))
                )
                offs = (
                    self._resolve_offsets(job.src_spec, ref_blocks)
                    if ref_blocks is not None
                    else []
                )
                assert len(offs) == len(set(offs)), (
                    f"duplicate block offsets in store job {job_id}: {offs}"
                )
                non_zero_bids = [int(b) for b in job.src_spec.block_ids if int(b) != 0]
                assert len(non_zero_bids) == len(set(non_zero_bids)), (
                    f"duplicate non-zero block IDs in store job {job_id}: "
                    f"{non_zero_bids}"
                )
                stored_offsets.update(offs)
                if job_id in jobs_to_flush:
                    flushed_offsets.update(offs)
                else:
                    all_stores_flushed = False
                completed_jobs[job_id] = 1

            for job_id, job in meta.load_jobs.items():
                load_job_count += 1
                assert isinstance(job.dst_spec, GPULoadStoreSpec)
                ref_blocks = post_blocks.get(job.req_id) or pre_blocks.get(job.req_id)
                offs = (
                    self._resolve_offsets(job.dst_spec, ref_blocks)
                    if ref_blocks is not None
                    else []
                )
                assert len(offs) == len(set(offs)), (
                    f"duplicate block offsets in load job {job_id}: {offs}"
                )
                non_zero_bids = [int(b) for b in job.dst_spec.block_ids if int(b) != 0]
                assert len(non_zero_bids) == len(set(non_zero_bids)), (
                    f"duplicate non-zero block IDs in load job {job_id}: "
                    f"{non_zero_bids}"
                )
                loaded_offsets.update(offs)
                completed_jobs[job_id] = 1
                if not job.sync:
                    finished_recving.add(job.req_id)

            worker_meta = (
                OffloadingWorkerMetadata(completed_jobs=completed_jobs)
                if completed_jobs
                else None
            )
            mro = _make_mro(
                self.scheduler.running,
                token_id=token_id if token_id is not None else 0,
                finished_recving=finished_recving,
                worker_meta=worker_meta,
            )

            prev_token_id = token_id
            if self.scheduler.running and token_id is not None:
                token_id = next(tokens_iter, None)

            if self.async_scheduling:
                if prev_mro is not None:
                    assert prev_out is not None
                    self.scheduler.update_from_output(prev_out, prev_mro)
                prev_out = out
                prev_mro = mro
            else:
                self.scheduler.update_from_output(out, mro)

            if post_step_fn is not None:
                post_step_fn()

            if prev_token_id == EOS_TOKEN_ID and prev_token_id != token_id:
                continue

            if token_id is None:
                if self.async_scheduling and prev_mro is not None:
                    assert prev_out is not None
                    self.scheduler.update_from_output(prev_out, prev_mro)
                    prev_out = None
                    prev_mro = None
                if self.scheduler.requests:
                    # Wait if still loading remote KV with no tokens left? Only break
                    # when no request is waiting for remote KV or decoded_tokens == [].
                    if not decoded_tokens:
                        break
                    if not any(
                        r.status == RequestStatus.WAITING_FOR_REMOTE_KVS
                        for r in self.scheduler.requests.values()
                    ):
                        break
                elif (
                    not self.scheduler.finished_req_ids
                    and not self.connector.has_pending_push_work()
                ):
                    break

        return {
            "stored_offsets": sorted(stored_offsets),
            "flushed_offsets": sorted(flushed_offsets),
            "loaded_offsets": sorted(loaded_offsets),
            "store_job_count": store_job_count,
            "load_job_count": load_job_count,
            "all_stores_flushed": all_stores_flushed,
            "preempted_ids": sorted(preempted_ids),
        }


# ---------------------------------------------------------------------------
# Suite 1: Config & Spec validation (public OffloadingSpec + Mamba rejection)
# ---------------------------------------------------------------------------


def _run_config_and_spec_validation(tmp_dir: Path) -> dict[str, Any]:
    details: dict[str, Any] = {}

    enum_ok = (
        hasattr(StoreTrigger, "ON_COMPUTE")
        and hasattr(StoreTrigger, "ON_HANDOFF")
        and hasattr(StoreTrigger, "ON_PREEMPTION")
        and StoreTrigger.ON_COMPUTE.value == "on_compute"
        and StoreTrigger.ON_HANDOFF.value == "on_handoff"
        and StoreTrigger.ON_PREEMPTION.value == "on_preemption"
    )
    details["enum_values"] = {
        k: getattr(StoreTrigger, k).value
        for k in ("ON_COMPUTE", "ON_HANDOFF", "ON_PREEMPTION")
        if hasattr(StoreTrigger, k)
    }

    spec_default = CPUOffloadingSpec(_make_offloading_config())
    cpu_default_ok = spec_default.offload_prompt_only is True

    spec_compute_false = CPUOffloadingSpec(
        _make_offloading_config(
            extra_config={"store_trigger": "on_compute", "offload_prompt_only": False}
        )
    )
    cpu_on_compute_prompt_only_false_ok = (
        spec_compute_false.offload_prompt_only is False
    )

    spec_preempt = CPUOffloadingSpec(
        _make_offloading_config(extra_config={"store_trigger": "on_preemption"})
    )
    cpu_on_preemption_ok = spec_preempt.offload_prompt_only is False

    def _raises_value_error(fn: Callable[[], Any]) -> bool:
        try:
            fn()
            return False
        except ValueError:
            return True

    prompt_only_true_rej = _raises_value_error(
        lambda: CPUOffloadingSpec(
            _make_offloading_config(
                extra_config={
                    "store_trigger": "on_preemption",
                    "offload_prompt_only": True,
                }
            )
        )
    )
    prompt_only_false_rej = _raises_value_error(
        lambda: CPUOffloadingSpec(
            _make_offloading_config(
                extra_config={
                    "store_trigger": "on_preemption",
                    "offload_prompt_only": False,
                }
            )
        )
    )

    tiering_preempt_rej = _raises_value_error(
        lambda: TieringOffloadingSpec(
            _make_offloading_config(
                spec_name="TieringOffloadingSpec",
                extra_config={"store_trigger": "on_preemption"},
            )
        )
    )
    TieringOffloadingSpec(
        _make_offloading_config(
            spec_name="TieringOffloadingSpec",
            extra_config={"store_trigger": "on_compute"},
        )
    )
    tiering_on_compute_ok = True

    fs_dir = tmp_dir / "fs_offload_root"
    fs_dir.mkdir(parents=True, exist_ok=True)
    fs_preempt_rej = _raises_value_error(
        lambda: FSOffloadingSpec(
            _make_offloading_config(
                spec_name="FSOffloadingSpec",
                cpu_bytes_to_use=None,
                extra_config={
                    "root_dir": str(fs_dir),
                    "store_trigger": "on_preemption",
                },
            )
        )
    )
    FSOffloadingSpec(
        _make_offloading_config(
            spec_name="FSOffloadingSpec",
            cpu_bytes_to_use=None,
            extra_config={
                "root_dir": str(fs_dir),
                "store_trigger": "on_compute",
            },
        )
    )
    fs_on_compute_ok = True

    bad_values = [
        " ON_PREEMPTION ",
        "ON_PREEMPTION",
        "on_handoff",
        "on_overwrite",
        "unknown",
        123,
        None,
        StoreTrigger.ON_HANDOFF,
    ]
    bad_results: dict[str, bool] = {}
    for bad in bad_values:
        bad_results[repr(bad)] = _raises_value_error(
            lambda b=bad: CPUOffloadingSpec(
                _make_offloading_config(extra_config={"store_trigger": b})
            )
        )
    invalid_triggers_all_rejected = all(bad_results.values())
    details["bad_trigger_rejections"] = bad_results

    # Mamba prefix-caching KV cache group rejection
    mamba_groups = [
        _make_group(
            ["full_layer"],
            AttentionSpec(
                block_size=4, num_kv_heads=1, head_size=1, dtype=torch.float32
            ),
        ),
        _make_group(
            ["mamba_layer"],
            _mamba_layer(
                enable_prefix_caching=True,
                shapes=((2, 2),),
                dtypes=(torch.float32,),
                block_size=4,
            ),
        ),
    ]
    mamba_preempt_rej = _raises_value_error(
        lambda: RealOffloadHarness(
            tmp_dir,
            block_size=4,
            num_gpu_blocks=32,
            kv_cache_groups=mamba_groups,
            extra_config={"store_trigger": "on_preemption"},
        )
    )
    # Control: on_compute with Mamba prefix-caching must still succeed.
    RealOffloadHarness(
        tmp_dir,
        block_size=4,
        num_gpu_blocks=32,
        kv_cache_groups=mamba_groups,
        extra_config={"store_trigger": "on_compute"},
    )
    mamba_compute_ok = True

    return {
        "store_trigger_enum_values_ok": enum_ok,
        "cpu_default_ok": cpu_default_ok,
        "cpu_on_compute_prompt_only_false_ok": cpu_on_compute_prompt_only_false_ok,
        "cpu_on_preemption_ok": cpu_on_preemption_ok,
        "cpu_on_preemption_explicit_prompt_only_true_rejected": prompt_only_true_rej,
        "cpu_on_preemption_explicit_prompt_only_false_rejected": prompt_only_false_rej,
        "tiering_on_preemption_rejected": tiering_preempt_rej,
        "tiering_on_compute_ok": tiering_on_compute_ok,
        "fs_on_preemption_rejected": fs_preempt_rej,
        "fs_on_compute_ok": fs_on_compute_ok,
        "invalid_triggers_all_rejected": invalid_triggers_all_rejected,
        "mamba_prefix_caching_on_preemption_rejected": mamba_preempt_rej,
        "mamba_prefix_caching_on_compute_ok": mamba_compute_ok,
        "details": details,
    }


# ---------------------------------------------------------------------------
# Suite 2 & 3: End-to-end preemption spill, reload & prefix reuse (sync/async)
# ---------------------------------------------------------------------------


def _run_spill_reload_prefix_reuse(
    tmp_dir: Path, rng: random.Random, *, async_scheduling: bool
) -> dict[str, Any]:
    block_size = 4
    blocks_per_chunk = 2
    tokens_per_chunk = block_size * blocks_per_chunk  # 8

    h = RealOffloadHarness(
        tmp_dir,
        block_size=block_size,
        num_gpu_blocks=100,
        blocks_per_chunk=blocks_per_chunk,
        num_cpu_chunks=16,
        async_scheduling=async_scheduling,
        extra_config={"store_trigger": "on_preemption"},
    )
    free_q = h.scheduler.kv_cache_manager.block_pool.free_block_queue
    saved_free = free_q.num_free_blocks

    base_tok = rng.randint(10, 400)
    prefix = [base_tok + i for i in range(tokens_per_chunk * 2)]  # 16 prompt tokens
    decode_toks = [base_tok + 100 + i for i in range(tokens_per_chunk + 1)]  # 9 decode

    h.add_request(prefix, req_id="r1")
    step1 = h.run_single_req(decode_toks)
    zero_stores_prefill_decode = (
        step1["store_job_count"] == 0 and len(h.seen_store_triggers) == 0
    )

    # Step 2: force OOM preemption -> spills all 3 chunks (offsets 0..5) and flushes.
    free_q.num_free_blocks = 0
    step2 = h.run_single_req([])
    expected_all = [(0, i) for i in range(6)]
    preemption_spills = step2["stored_offsets"] == expected_all
    preemption_flushed = (
        step2["flushed_offsets"] == expected_all and step2["all_stores_flushed"]
    )
    trigger_ok = bool(h.seen_store_triggers) and all(
        t is StoreTrigger.ON_PREEMPTION for t in h.seen_store_triggers
    )

    # Step 3: restore GPU blocks & clear GPU prefix cache -> reload all 3 chunks.
    free_q.num_free_blocks = saved_free
    reset1_ok = h.scheduler.reset_prefix_cache()
    step3 = h.run_single_req([EOS_TOKEN_ID])
    resumed_reloads = (
        reset1_ok
        and step3["loaded_offsets"] == expected_all
        and step3["store_job_count"] == 0
    )

    # Step 4: clear GPU prefix cache again -> fresh peer reuses matching 2-chunk prefix.
    reset2_ok = h.scheduler.reset_prefix_cache()
    h.add_request(prefix + [base_tok + 250], req_id="peer")
    step4 = h.run_single_req([EOS_TOKEN_ID])
    expected_prefix = [(0, i) for i in range(4)]
    peer_reuses = (
        reset2_ok
        and step4["loaded_offsets"] == expected_prefix
        and step4["store_job_count"] == 0
    )

    res: dict[str, Any] = {
        "zero_stores_during_prefill_and_decode": zero_stores_prefill_decode,
        "preemption_spills_prompt_and_decode": preemption_spills,
        "preemption_store_flushed": preemption_flushed,
        "preemption_trigger_is_on_preemption": trigger_ok,
        "resumed_reloads_all_spilled_chunks": resumed_reloads,
        "fresh_peer_reuses_spilled_prefix": peer_reuses,
        "details": {
            "step1": step1,
            "step2": step2,
            "step3": step3,
            "step4": step4,
            "seen_triggers": [str(t) for t in h.seen_store_triggers],
        },
    }

    if not async_scheduling:
        # Normal non-preempted request finishes on EOS with zero stores.
        h.add_request([base_tok + 300 + i for i in range(16)], req_id="normal")
        step5 = h.run_single_req([base_tok + 350, EOS_TOKEN_ID])
        res["normal_completion_without_preemption_stores_nothing"] = (
            step5["store_job_count"] == 0
        )
        res["details"]["step5"] = step5

    return res


# ---------------------------------------------------------------------------
# Suite 4: Double preemption (delta-only) + partial CPU capacity
# ---------------------------------------------------------------------------


def _run_double_preemption_and_partial_capacity(
    tmp_dir: Path, rng: random.Random
) -> dict[str, Any]:
    block_size = 4
    blocks_per_chunk = 2
    tokens_per_chunk = block_size * blocks_per_chunk  # 8

    # Part A: Double preemption -> second preemption spills only delta chunk (6, 7).
    h1 = RealOffloadHarness(
        tmp_dir,
        block_size=block_size,
        num_gpu_blocks=100,
        blocks_per_chunk=blocks_per_chunk,
        num_cpu_chunks=16,
        async_scheduling=False,
        extra_config={"store_trigger": "on_preemption"},
    )
    free_q1 = h1.scheduler.kv_cache_manager.block_pool.free_block_queue
    saved1 = free_q1.num_free_blocks

    tok0 = rng.randint(10, 300)
    h1.add_request([tok0] * (tokens_per_chunk * 2), req_id="dbl")
    h1.run_single_req([tok0 + 1] * (tokens_per_chunk + 1))

    free_q1.num_free_blocks = 0
    p1 = h1.run_single_req([])
    exp_3chunks = [(0, i) for i in range(6)]
    first_preempt_ok = (
        p1["stored_offsets"] == exp_3chunks and p1["flushed_offsets"] == exp_3chunks
    )

    free_q1.num_free_blocks = saved1
    assert h1.scheduler.reset_prefix_cache()
    r1 = h1.run_single_req([tok0 + 2] * tokens_per_chunk)
    first_resume_ok = (
        r1["loaded_offsets"] == exp_3chunks and r1["store_job_count"] == 0
    )

    free_q1.num_free_blocks = 0
    p2 = h1.run_single_req([])
    exp_delta = [(0, 6), (0, 7)]
    second_preempt_delta_ok = (
        p2["stored_offsets"] == exp_delta and p2["flushed_offsets"] == exp_delta
    )

    free_q1.num_free_blocks = saved1
    assert h1.scheduler.reset_prefix_cache()
    r2 = h1.run_single_req([EOS_TOKEN_ID])
    exp_4chunks = [(0, i) for i in range(8)]
    second_resume_ok = (
        r2["loaded_offsets"] == exp_4chunks and r2["store_job_count"] == 0
    )

    # Part B: Partial CPU capacity (only 2 CPU chunks available vs 3 computed).
    h2 = RealOffloadHarness(
        tmp_dir,
        block_size=block_size,
        num_gpu_blocks=100,
        blocks_per_chunk=blocks_per_chunk,
        num_cpu_chunks=2,
        async_scheduling=False,
        extra_config={"store_trigger": "on_preemption"},
    )
    free_q2 = h2.scheduler.kv_cache_manager.block_pool.free_block_queue
    saved2 = free_q2.num_free_blocks

    h2.add_request([tok0 + 5] * (tokens_per_chunk * 2), req_id="cap")
    h2.run_single_req([tok0 + 6] * (tokens_per_chunk + 1))

    free_q2.num_free_blocks = 0
    pc = h2.run_single_req([])
    exp_2chunks = [(0, i) for i in range(4)]
    partial_spill_ok = (
        pc["stored_offsets"] == exp_2chunks and pc["flushed_offsets"] == exp_2chunks
    )

    free_q2.num_free_blocks = saved2
    assert h2.scheduler.reset_prefix_cache()
    rc = h2.run_single_req([EOS_TOKEN_ID])
    partial_resume_ok = (
        rc["loaded_offsets"] == exp_2chunks and rc["store_job_count"] == 0
    )

    return {
        "first_preemption_spills_and_flushes_3_chunks": first_preempt_ok,
        "first_resume_reloads_3_chunks": first_resume_ok,
        "second_preemption_spills_and_flushes_delta_only": second_preempt_delta_ok,
        "second_resume_reloads_all_4_chunks": second_resume_ok,
        "partial_capacity_spills_and_flushes_earliest_prefix": partial_spill_ok,
        "partial_capacity_resume_reloads_earliest_prefix": partial_resume_ok,
        "details": {"p1": p1, "r1": r1, "p2": p2, "r2": r2, "pc": pc, "rc": rc},
    }


# ---------------------------------------------------------------------------
# Suite 5: Rejected speculative draft committed-horizon cap
# ---------------------------------------------------------------------------


def _run_speculative_committed_cap(tmp_dir: Path, rng: random.Random) -> dict[str, Any]:
    h = RealOffloadHarness(
        tmp_dir,
        block_size=4,
        num_gpu_blocks=3,  # null block + 2 usable blocks
        blocks_per_chunk=1,
        num_cpu_chunks=16,
        async_scheduling=False,
        speculative_config=SpeculativeConfig(model="ngram", num_speculative_tokens=1),
        extra_config={"store_trigger": "on_preemption"},
    )
    tok = rng.randint(10, 200)
    req = h.add_request([tok] * 6, req_id="spec-req")
    h.run_single_req([tok + 1])

    # Offer 1 draft token, reject it by returning only 1 sampled token -> (8, 7).
    req.spec_token_ids = [tok + 10]
    h.run_single_req([tok + 2])
    tokens_before_preempt = (req.num_tokens, req.num_computed_tokens)

    # Next step needs a 3rd block -> forces preemption.
    req.spec_token_ids = [tok + 11]
    out = h.scheduler.schedule()
    preempted = out.preempted_req_ids == {req.request_id}
    meta = out.kv_connector_metadata
    assert isinstance(meta, OffloadingConnectorMetadata)
    target_store_jobs = [
        (jid, job) for jid, job in meta.store_jobs.items() if job.req_id == req.request_id
    ]
    jobs_to_flush = meta.jobs_to_flush or set()
    store_flushed = bool(target_store_jobs) and all(
        jid in jobs_to_flush for jid, _ in target_store_jobs
    )
    only_one_block = False
    stored_len = None
    agg = RealOffloadHarness._aggregate_gpu_spec_groups(
        target_store_jobs, "src_spec", 1
    )
    if target_store_jobs and agg is not None:
        _, per_group_ids, _ = agg
        stored_block_ids = per_group_ids[0]
        non_zero_bids = [b for b in stored_block_ids if b != 0]
        stored_len = len(stored_block_ids)
        only_one_block = stored_len == 1 and len(non_zero_bids) == len(
            set(non_zero_bids)
        )

    return {
        "preempted_after_rejected_draft": preempted
        and tokens_before_preempt == (8, 7),
        "store_job_flushed": store_flushed,
        "stores_only_committed_block": only_one_block,
        "details": {
            "tokens_before_preempt": tokens_before_preempt,
            "num_store_jobs": len(meta.store_jobs),
            "num_target_store_jobs": len(target_store_jobs),
            "stored_len": stored_len,
            "jobs_to_flush": sorted(jobs_to_flush),
        },
    }


# ---------------------------------------------------------------------------
# Suite 6: Hybrid SWA + Full Attention same-step block reuse
# ---------------------------------------------------------------------------


def _run_hybrid_swa_same_step_reuse(
    tmp_dir: Path, rng: random.Random
) -> dict[str, Any]:
    block_size = 4
    kv_cache_groups = [
        _make_group(
            ["swa_layer"],
            _sliding_window_layer(
                sliding_window=8,
                block_size=block_size,
                num_kv_heads=1,
                head_size=1,
                dtype=torch.float32,
            ),
        ),
        _make_group(
            ["full_layer"],
            AttentionSpec(
                block_size=block_size,
                num_kv_heads=1,
                head_size=1,
                dtype=torch.float32,
            ),
        ),
    ]
    h = RealOffloadHarness(
        tmp_dir,
        block_size=block_size,
        num_gpu_blocks=25,
        blocks_per_chunk=1,
        num_cpu_chunks=32,
        async_scheduling=False,
        kv_cache_groups=kv_cache_groups,
        extra_config={"store_trigger": "on_preemption"},
    )

    base = rng.randint(20, 200)
    h.add_request([base] * 16, req_id="req0")
    h.add_request([base + 1] * 16, req_id="req1")
    h.add_request([base + 2] * 16, req_id="req2")

    # Steps 1..5: prefill 16t + decode 4t each -> 20t committed, 0 free blocks.
    eager_stores = 0
    for step_idx in range(5):
        out = h.scheduler.schedule()
        assert not out.preempted_req_ids
        assert set(out.num_scheduled_tokens) == {"req0", "req1", "req2"}
        meta = out.kv_connector_metadata
        assert isinstance(meta, OffloadingConnectorMetadata)
        eager_stores += len(meta.store_jobs)
        h.scheduler.update_from_output(
            out,
            _make_mro(
                h.scheduler.running,
                token_id=base + 10 + step_idx,
                worker_meta=OffloadingWorkerMetadata(),
            ),
        )
    no_eager_stores = eager_stores == 0 and len(h.seen_store_triggers) == 0

    # Snapshot req2's active SWA window blocks (indices 3..4) via public API.
    swa_blocks, _ = h.scheduler.kv_cache_manager.get_block_ids("req2")
    req2_swa_window = list(swa_blocks[3:5])
    assert len(req2_swa_window) == 2 and 0 not in req2_swa_window

    # Step 6: req0+req1 allocate 4 new blocks -> preempts req2 and reallocates
    # at least one active SWA window block of req2 in the same step.
    out6 = h.scheduler.schedule()
    reallocated_same_step = {
        bid
        for req_blocks in out6.scheduled_cached_reqs.new_block_ids
        for group_blocks in req_blocks
        for bid in group_blocks
        if bid != 0
    }
    same_step_reused = (
        out6.preempted_req_ids == {"req2"}
        and set(out6.num_scheduled_tokens) == {"req0", "req1"}
        and not reallocated_same_step.isdisjoint(req2_swa_window)
    )

    meta6 = out6.kv_connector_metadata
    assert isinstance(meta6, OffloadingConnectorMetadata)
    target_store_jobs = [
        (jid, job) for jid, job in meta6.store_jobs.items() if job.req_id == "req2"
    ]
    jobs_to_flush6 = meta6.jobs_to_flush or set()
    store_flushed = False
    swa_preserved = False
    resume_reloads_both = False
    resume_group_sizes = None
    store_group_sizes = None
    store_swa_ids = None

    if target_store_jobs:
        store_flushed = all(jid in jobs_to_flush6 for jid, _ in target_store_jobs)
        store_agg = RealOffloadHarness._aggregate_gpu_spec_groups(
            target_store_jobs, "src_spec", 2
        )
        if store_agg is not None:
            store_group_sizes, store_per_group_ids, _ = store_agg
            store_swa_ids = store_per_group_ids[0]
            all_nz = [
                b for g_bids in store_per_group_ids for b in g_bids if b != 0
            ]
            swa_preserved = (
                store_group_sizes[1] == 5
                and store_group_sizes[0] >= len(req2_swa_window)
                and store_swa_ids[-len(req2_swa_window) :] == req2_swa_window
                and len(all_nz) == len(set(all_nz))
            )

        # Complete store(s), abort req0/req1, reset GPU cache, resume req2.
        h.scheduler.update_from_output(
            out6,
            _make_mro(
                h.scheduler.running,
                token_id=base + 20,
                worker_meta=OffloadingWorkerMetadata(
                    completed_jobs={jid: 1 for jid, _ in target_store_jobs}
                ),
            ),
        )
        h.scheduler.finish_requests(["req0", "req1"], RequestStatus.FINISHED_ABORTED)
        assert h.scheduler.reset_prefix_cache()
        resume_out = h.scheduler.schedule()
        resume_meta = resume_out.kv_connector_metadata
        assert isinstance(resume_meta, OffloadingConnectorMetadata)
        target_load_jobs = [
            (jid, job)
            for jid, job in resume_meta.load_jobs.items()
            if job.req_id == "req2"
        ]
        if target_load_jobs:
            load_agg = RealOffloadHarness._aggregate_gpu_spec_groups(
                target_load_jobs, "dst_spec", 2
            )
            if load_agg is not None:
                resume_group_sizes, load_per_group_ids, _ = load_agg
                load_nz = [
                    b for g_bids in load_per_group_ids for b in g_bids if b != 0
                ]
                resume_reloads_both = resume_group_sizes == [2, 5] and len(
                    load_nz
                ) == len(set(load_nz))

    return {
        "no_eager_stores_before_preemption": no_eager_stores,
        "same_step_reallocated_active_swa_block": same_step_reused,
        "store_job_flushed": store_flushed,
        "swa_window_blocks_preserved_in_store": swa_preserved,
        "resumed_reloads_both_swa_and_full": resume_reloads_both,
        "details": {
            "req2_swa_window": req2_swa_window,
            "reallocated_same_step": sorted(reallocated_same_step),
            "store_group_sizes": store_group_sizes,
            "store_swa_ids": store_swa_ids,
            "resume_group_sizes": resume_group_sizes,
        },
    }


# ---------------------------------------------------------------------------
# Suite 7: SWA null-block filtering against reachable load window (3 cases)
# ---------------------------------------------------------------------------


def _run_swa_null_block_filtering(
    tmp_dir: Path, rng: random.Random
) -> dict[str, Any]:
    spec_kwargs = dict(block_size=4, num_kv_heads=1, head_size=1, dtype=torch.float32)
    base = rng.randint(50, 300)

    def _run_case(num_gpu_blocks: int, decode_steps: int, expect_hit: bool) -> tuple[bool, bool, dict[str, Any]]:
        h = RealOffloadHarness(
            tmp_dir,
            block_size=4,
            num_gpu_blocks=num_gpu_blocks,
            blocks_per_chunk=3,
            num_cpu_chunks=16,
            async_scheduling=False,
            kv_cache_groups=[
                _make_group(["full"], AttentionSpec(**spec_kwargs)),
                _make_group(
                    ["swa"], _sliding_window_layer(**spec_kwargs, sliding_window=8)
                ),
            ],
            extra_config={"store_trigger": "on_preemption"},
        )
        prefix = [base + decode_steps] * 12
        h.add_request(
            prefix,
            req_id="victim",
            kv_transfer_params={"max_offload_tokens": len(prefix)},
        )
        h.run_single_req([base + 100])
        full, swa = h.scheduler.kv_cache_manager.get_block_ids("victim")
        full = list(full)
        swa = list(swa)

        h.run_single_req([base + 100] * decode_steps)
        out = h.scheduler.schedule()
        preempted = out.preempted_req_ids == {"victim"}
        meta = out.kv_connector_metadata
        assert isinstance(meta, OffloadingConnectorMetadata)

        store_ok = False
        peer_ok = False
        target_store_jobs = [
            (jid, job)
            for jid, job in meta.store_jobs.items()
            if job.req_id == "victim"
        ]
        jobs_to_flush = meta.jobs_to_flush or set()
        info: dict[str, Any] = {
            "preempted": preempted,
            "num_store_jobs": len(meta.store_jobs),
            "num_target_store_jobs": len(target_store_jobs),
        }
        if preempted and target_store_jobs:
            flushed = all(jid in jobs_to_flush for jid, _ in target_store_jobs)
            fencing_ok = True
            if expect_hit:
                # fenced_block_ids / deferred_fence_block_ids live on base
                # TransferJobStatus inside scheduler._job_statuses, not TransferJob.
                job_statuses = h.connector.scheduler._job_statuses
                fencing_ok = all(
                    jid in job_statuses
                    and 0 not in (job_statuses[jid].fenced_block_ids or ())
                    and 0 not in (job_statuses[jid].deferred_fence_block_ids or ())
                    for jid, _ in target_store_jobs
                )
                info["zero_not_fenced"] = fencing_ok
            store_agg = RealOffloadHarness._aggregate_gpu_spec_groups(
                target_store_jobs, "src_spec", 2
            )
            if store_agg is not None:
                expected_group_sizes = [3, 3 if expect_hit else 0]
                expected_swa = [0, *swa[1:]] if expect_hit else []
                actual_group_sizes, store_per_group_ids, _ = store_agg
                actual_blocks = store_per_group_ids[0] + store_per_group_ids[1]
                all_nz = [b for b in actual_blocks if b != 0]
                store_ok = (
                    flushed
                    and fencing_ok
                    and actual_group_sizes == expected_group_sizes
                    and store_per_group_ids == [full, expected_swa]
                    and len(all_nz) == len(set(all_nz))
                )
                info["actual_group_sizes"] = actual_group_sizes
                info["expected_group_sizes"] = expected_group_sizes
                info["actual_blocks"] = actual_blocks
                info["expected_blocks"] = full + expected_swa
                info["flushed"] = flushed

            h.scheduler.update_from_output(
                out,
                _make_mro(
                    h.scheduler.running,
                    token_id=0,
                    worker_meta=OffloadingWorkerMetadata(
                        completed_jobs={jid: 1 for jid, _ in target_store_jobs}
                    ),
                ),
            )
            h.scheduler.finish_requests(["victim"], RequestStatus.FINISHED_ABORTED)
            assert h.scheduler.reset_prefix_cache()
            h.add_request(prefix + [base + 200], req_id="peer")
            peer_out = h.scheduler.schedule()
            peer_meta = peer_out.kv_connector_metadata
            assert isinstance(peer_meta, OffloadingConnectorMetadata)
            target_load_jobs = [
                (jid, job)
                for jid, job in peer_meta.load_jobs.items()
                if job.req_id == "peer"
            ]
            if expect_hit:
                if target_load_jobs:
                    load_agg = RealOffloadHarness._aggregate_gpu_spec_groups(
                        target_load_jobs, "dst_spec", 2
                    )
                    if load_agg is not None:
                        load_group_sizes, load_per_group_ids, load_block_indices = (
                            load_agg
                        )
                        load_nz = [
                            b for g_bids in load_per_group_ids for b in g_bids if b != 0
                        ]
                        peer_ok = (
                            load_group_sizes == [3, 2]
                            and load_block_indices == [0, 1]
                            and len(load_nz) == len(set(load_nz))
                        )
                        info["peer_load_group_sizes"] = load_group_sizes
                        info["peer_load_block_indices"] = load_block_indices
            else:
                peer_ok = (
                    len(target_load_jobs) == 0
                    and peer_out.num_scheduled_tokens == {"peer": len(prefix) + 1}
                )
                info["peer_load_count"] = len(target_load_jobs)
                info["peer_scheduled"] = dict(peer_out.num_scheduled_tokens)
        return store_ok, peer_ok, info

    s_a, p_a, d_a = _run_case(8, 4, True)
    s_b, p_b, d_b = _run_case(9, 8, False)
    s_c, p_c, d_c = _run_case(10, 12, False)

    return {
        "case_out_of_window_null_stores_with_placeholder": s_a,
        "case_out_of_window_null_peer_hits": p_a,
        "case_in_window_null_skips_swa_chunk": s_b,
        "case_in_window_null_peer_misses": p_b,
        "case_all_null_skips_swa_chunk": s_c,
        "case_all_null_peer_misses": p_c,
        "details": {"case_a": d_a, "case_b": d_b, "case_c": d_c},
    }


# ---------------------------------------------------------------------------
# Suite 8: reset_prefix_cache(reset_running_requests=True) + on_compute regression
# ---------------------------------------------------------------------------


def _run_reset_readmit_and_on_compute_regression(
    tmp_dir: Path, rng: random.Random
) -> dict[str, Any]:
    # Part A: reset_running_requests=True -> no spill on reset step, tracks
    # recomputed tokens, spills 2 chunks on next-step preemption.
    h = RealOffloadHarness(
        tmp_dir,
        block_size=4,
        num_gpu_blocks=100,
        blocks_per_chunk=2,
        num_cpu_chunks=16,
        async_scheduling=False,
        extra_config={"store_trigger": "on_preemption"},
    )
    free_q = h.scheduler.kv_cache_manager.block_pool.free_block_queue
    saved_free = free_q.num_free_blocks
    tok = rng.randint(15, 250)

    h.add_request([tok] * 19, req_id="rst")
    h.run_single_req([tok + 1])
    assert h.scheduler.reset_prefix_cache(reset_running_requests=True)

    running_counts: list[int] = []
    readmit = h.run_single_req(
        [tok + 2],
        post_step_fn=lambda: running_counts.append(len(h.scheduler.running)),
    )
    zero_stores_on_reset = (
        readmit["store_job_count"] == 0 and len(h.seen_store_triggers) == 0
    )
    recomputed_20 = (
        running_counts == [1]
        and len(h.scheduler.running) == 1
        and h.scheduler.running[0].num_computed_tokens == 20
    )

    free_q.num_free_blocks = 0
    post_preempt = h.run_single_req([])
    exp_2chunks = [(0, 0), (0, 1), (0, 2), (0, 3)]
    post_spill_ok = (
        post_preempt["stored_offsets"] == exp_2chunks
        and post_preempt["flushed_offsets"] == exp_2chunks
        and bool(h.seen_store_triggers)
        and all(t is StoreTrigger.ON_PREEMPTION for t in h.seen_store_triggers)
    )

    free_q.num_free_blocks = saved_free
    assert h.scheduler.reset_prefix_cache()
    post_resume = h.run_single_req([EOS_TOKEN_ID])
    post_resume_ok = (
        post_resume["loaded_offsets"] == exp_2chunks
        and post_resume["store_job_count"] == 0
    )

    # Part B1: default on_compute (offload_prompt_only=True by default) eagerly
    # stores prompt chunks (0..3) only, skipping decode chunk (4..5).
    h_def = RealOffloadHarness(
        tmp_dir,
        block_size=4,
        num_gpu_blocks=100,
        blocks_per_chunk=2,
        num_cpu_chunks=16,
        async_scheduling=False,
        extra_config={},
    )
    h_def.add_request([tok + 20] * 16, req_id="comp-def")
    comp_def = h_def.run_single_req([tok + 21] * 9 + [EOS_TOKEN_ID])
    on_compute_default_ok = (
        comp_def["stored_offsets"] == exp_2chunks
        and len(h_def.seen_store_triggers) >= 1
        and all(t is StoreTrigger.ON_COMPUTE for t in h_def.seen_store_triggers)
    )

    # Part B2: explicit store_trigger="on_compute", offload_prompt_only=False
    # eagerly stores both prompt and decode chunks (0..5).
    h_all = RealOffloadHarness(
        tmp_dir,
        block_size=4,
        num_gpu_blocks=100,
        blocks_per_chunk=2,
        num_cpu_chunks=16,
        async_scheduling=False,
        extra_config={"store_trigger": "on_compute", "offload_prompt_only": False},
    )
    h_all.add_request([tok + 40] * 16, req_id="comp-all")
    comp_all = h_all.run_single_req([tok + 41] * 9 + [EOS_TOKEN_ID])
    exp_3chunks = [(0, i) for i in range(6)]
    on_compute_all_ok = (
        comp_all["stored_offsets"] == exp_3chunks
        and len(h_all.seen_store_triggers) >= 1
        and all(t is StoreTrigger.ON_COMPUTE for t in h_all.seen_store_triggers)
    )

    return {
        "reset_readmit_zero_stores_on_reset_step": zero_stores_on_reset,
        "reset_readmit_recomputed_all_20_tokens": recomputed_20,
        "post_reset_preemption_spills_and_flushes_2_chunks": post_spill_ok,
        "post_reset_resume_reloads_2_chunks": post_resume_ok,
        "on_compute_default_stores_prompt_only_eagerly": on_compute_default_ok,
        "on_compute_prompt_only_false_stores_prompt_and_decode_eagerly": on_compute_all_ok,
        "details": {
            "readmit": readmit,
            "running_counts": running_counts,
            "post_preempt": post_preempt,
            "post_resume": post_resume,
            "comp_def": comp_def,
            "comp_all": comp_all,
        },
    }


# ---------------------------------------------------------------------------
# Suite 9: In-flight transfer job conflict guard
# ---------------------------------------------------------------------------


def _run_inflight_transfer_job_conflict(
    tmp_dir: Path, rng: random.Random
) -> dict[str, Any]:
    block_size = 4
    blocks_per_chunk = 2
    tokens_per_chunk = block_size * blocks_per_chunk  # 8

    h = RealOffloadHarness(
        tmp_dir,
        block_size=block_size,
        num_gpu_blocks=100,
        blocks_per_chunk=blocks_per_chunk,
        num_cpu_chunks=16,
        async_scheduling=False,
        extra_config={
            "store_trigger": "on_preemption",
            "sync_load_budget_bytes": 1 << 20,
        },
    )
    free_q = h.scheduler.kv_cache_manager.block_pool.free_block_queue
    saved_free = free_q.num_free_blocks

    base = rng.randint(20, 300)
    prefix = [base + i for i in range(tokens_per_chunk * 2)]  # 16 prompt tokens
    decode_toks = [base + 100 + i for i in range(tokens_per_chunk + 1)]  # 9 decode

    req = h.add_request(prefix, req_id="inflight")
    h.run_single_req(decode_toks)

    # First preemption spills and completes 3 chunks (24 tokens).
    free_q.num_free_blocks = 0
    p1 = h.run_single_req([])
    exp_3chunks = [(0, i) for i in range(6)]
    setup_ok = p1["stored_offsets"] == exp_3chunks and p1["all_stores_flushed"]

    # Resume with a sync load, intentionally omitting it from completed_jobs.
    free_q.num_free_blocks = saved_free
    assert h.scheduler.reset_prefix_cache()
    h.seen_store_triggers.clear()

    load_out = h.scheduler.schedule()
    load_meta = load_out.kv_connector_metadata
    assert isinstance(load_meta, OffloadingConnectorMetadata)
    target_loads = [
        (jid, job)
        for jid, job in load_meta.load_jobs.items()
        if job.req_id == "inflight"
    ]
    sync_load_ids = [jid for jid, job in target_loads if job.sync]
    sync_load_scheduled = bool(target_loads) and len(sync_load_ids) == len(target_loads)
    h.scheduler.update_from_output(
        load_out,
        _make_mro(
            h.scheduler.running,
            token_id=base + 200,
            worker_meta=None,  # omit sync load job from completed_jobs
        ),
    )

    # Advance past the 3 cached chunks to reach a 4th uncached chunk (32 tokens)
    # while the prior sync load job remains incomplete.
    for step_i in range(12):
        if req.num_computed_tokens >= tokens_per_chunk * 4:
            break
        step_out = h.scheduler.schedule()
        assert "inflight" in step_out.num_scheduled_tokens
        assert not step_out.preempted_req_ids
        step_meta = step_out.kv_connector_metadata
        assert isinstance(step_meta, OffloadingConnectorMetadata)
        assert not step_meta.store_jobs
        h.scheduler.update_from_output(
            step_out,
            _make_mro(
                h.scheduler.running,
                token_id=base + 201 + step_i,
                worker_meta=None,  # keep sync load job incomplete
            ),
        )

    tokens_before_conflict = (req.num_tokens, req.num_computed_tokens)
    reached_4th_chunk = req.num_computed_tokens >= tokens_per_chunk * 4

    # Force preemption while the prior sync load job is still in flight.
    h.seen_store_triggers.clear()
    free_q.num_free_blocks = 0
    conflict_out = h.scheduler.schedule()
    conflict_meta = conflict_out.kv_connector_metadata
    assert isinstance(conflict_meta, OffloadingConnectorMetadata)
    preempted_ok = (
        conflict_out.preempted_req_ids == {"inflight"} and reached_4th_chunk
    )
    target_conflict_stores = [
        (jid, job)
        for jid, job in conflict_meta.store_jobs.items()
        if job.req_id == "inflight"
    ]
    no_store_while_inflight = (
        len(target_conflict_stores) == 0 and len(h.seen_store_triggers) == 0
    )

    return {
        "setup_preempt_spilled_3_chunks": setup_ok,
        "sync_load_scheduled_for_inflight": sync_load_scheduled,
        "preempted_while_load_inflight": preempted_ok,
        "no_store_while_inflight_load_pending": no_store_while_inflight,
        "details": {
            "p1": p1,
            "sync_load_ids": sync_load_ids,
            "tokens_before_conflict": tokens_before_conflict,
            "conflict_preempted": sorted(conflict_out.preempted_req_ids or ()),
            "conflict_store_job_count": len(target_conflict_stores),
            "seen_triggers": [str(t) for t in h.seen_store_triggers],
            "jobs_to_flush": sorted(conflict_meta.jobs_to_flush or ()),
        },
    }


# ---------------------------------------------------------------------------
# Suite 10: req_id reuse lifecycle cleanup
# ---------------------------------------------------------------------------


def _run_req_id_reuse_lifecycle_cleanup(
    tmp_dir: Path, rng: random.Random
) -> dict[str, Any]:
    block_size = 4
    blocks_per_chunk = 2
    tokens_per_chunk = block_size * blocks_per_chunk  # 8

    h = RealOffloadHarness(
        tmp_dir,
        block_size=block_size,
        num_gpu_blocks=100,
        blocks_per_chunk=blocks_per_chunk,
        num_cpu_chunks=16,
        async_scheduling=False,
        extra_config={"store_trigger": "on_preemption"},
    )
    free_q = h.scheduler.kv_cache_manager.block_pool.free_block_queue
    saved_free = free_q.num_free_blocks

    tok1 = rng.randint(10, 200)
    tok2 = tok1 + 500  # disjoint from tok1 range

    # First request with >1 chunk computed (16 prompt + 9 decode -> 3 chunks).
    h.add_request([tok1 + i for i in range(tokens_per_chunk * 2)], req_id="reuse-id")
    h.run_single_req([tok1 + 100 + i for i in range(tokens_per_chunk + 1)])

    h.scheduler.finish_requests(["reuse-id"], RequestStatus.FINISHED_ABORTED)
    drain = h.run_single_req([])
    aborted_ok = (
        drain["store_job_count"] == 0
        and "reuse-id" not in h.scheduler.requests
        and len(h.seen_store_triggers) == 0
    )

    # Reuse the exact same req_id with a shorter 1-chunk prompt.
    h.seen_store_triggers.clear()
    h.seen_store_keys.clear()
    h.add_request([tok2 + i for i in range(tokens_per_chunk)], req_id="reuse-id")
    prefill2 = h.run_single_req([tok2 + 50])
    assert prefill2["store_job_count"] == 0

    free_q.num_free_blocks = 0
    preempt2 = h.run_single_req([])
    exp_1chunk = [(0, 0), (0, 1)]
    reused_preempt_ok = (
        preempt2["preempted_ids"] == ["reuse-id"]
        and preempt2["stored_offsets"] == exp_1chunk
        and preempt2["flushed_offsets"] == exp_1chunk
        and preempt2["all_stores_flushed"]
        and len(h.seen_store_keys) == 1
        and bool(h.seen_store_triggers)
        and all(t is StoreTrigger.ON_PREEMPTION for t in h.seen_store_triggers)
    )

    free_q.num_free_blocks = saved_free
    assert h.scheduler.reset_prefix_cache()
    resume2 = h.run_single_req([EOS_TOKEN_ID])
    reused_resume_ok = (
        resume2["loaded_offsets"] == exp_1chunk and resume2["store_job_count"] == 0
    )

    return {
        "aborted_request_stores_nothing": aborted_ok,
        "reused_req_id_preempt_stores_only_new_chunk": reused_preempt_ok,
        "reused_req_id_resume_reloads_only_new_chunk": reused_resume_ok,
        "details": {
            "drain": drain,
            "prefill2": prefill2,
            "preempt2": preempt2,
            "resume2": resume2,
            "offered_unique_key_count": len(h.seen_store_keys),
            "seen_triggers": [str(t) for t in h.seen_store_triggers],
        },
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    payload = json.loads(Path(args.input).read_text(encoding="utf-8"))
    run_nonce = payload["run_nonce"]
    seed = int(payload.get("params", {}).get("seed", 42))
    rng = random.Random(seed)

    observations: dict[str, Any] = {}
    with tempfile.TemporaryDirectory(prefix="vllm-offload-obs-") as tmp:
        tmp_dir = Path(tmp)
        suites: list[tuple[str, Callable[[], dict[str, Any]]]] = [
            (
                "config_and_spec_validation",
                lambda: _run_config_and_spec_validation(tmp_dir),
            ),
            (
                "preemption_spill_reload_prefix_reuse_sync",
                lambda: _run_spill_reload_prefix_reuse(
                    tmp_dir, rng, async_scheduling=False
                ),
            ),
            (
                "preemption_spill_reload_prefix_reuse_async",
                lambda: _run_spill_reload_prefix_reuse(
                    tmp_dir, rng, async_scheduling=True
                ),
            ),
            (
                "double_preemption_and_partial_capacity",
                lambda: _run_double_preemption_and_partial_capacity(tmp_dir, rng),
            ),
            (
                "speculative_rejected_draft_committed_cap",
                lambda: _run_speculative_committed_cap(tmp_dir, rng),
            ),
            (
                "hybrid_swa_same_step_reuse",
                lambda: _run_hybrid_swa_same_step_reuse(tmp_dir, rng),
            ),
            (
                "swa_null_block_filtering",
                lambda: _run_swa_null_block_filtering(tmp_dir, rng),
            ),
            (
                "reset_running_readmit_and_on_compute_regression",
                lambda: _run_reset_readmit_and_on_compute_regression(tmp_dir, rng),
            ),
            (
                "inflight_transfer_job_conflict",
                lambda: _run_inflight_transfer_job_conflict(tmp_dir, rng),
            ),
            (
                "req_id_reuse_lifecycle_cleanup",
                lambda: _run_req_id_reuse_lifecycle_cleanup(tmp_dir, rng),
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

    out_path = Path(args.output)
    out_path.write_text(
        json.dumps(
            {
                "run_nonce": run_nonce,
                "observations": observations,
            },
            indent=2,
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
