#!/usr/bin/env python3
"""Unprivileged (uid=65534) observation-only worker for vllm-async-kv-admission-reservation.

Runs completely offline against a read-only root snapshot of /workspace/vllm/vllm
(never imports /workspace/vllm/tests). Records raw behavioral observations into
--output JSON; all pass/fail grading happens in the trusted root grade.py.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from dataclasses import dataclass, replace
import json
from pathlib import Path
import tempfile
from typing import Any
from unittest.mock import patch

import torch

from vllm.config import (
    AttentionConfig,
    CacheConfig,
    DeviceConfig,
    KVTransferConfig,
    ModelConfig,
    ParallelConfig,
    SchedulerConfig,
    SpeculativeConfig,
    VllmConfig,
)
from vllm.distributed.kv_transfer.kv_connector.factory import KVConnectorFactory
from vllm.distributed.kv_transfer.kv_connector.v1.base import (
    KVConnectorBase_V1,
    KVConnectorMetadata,
    KVConnectorRole,
    SupportsHMA,
)
from vllm.distributed.kv_transfer.kv_connector.v1.hisparse.connector import (
    HiSparseConnector,
)
from vllm.model_executor.models.registry import ModelRegistry
from vllm.sampling_params import SamplingParams
from vllm.utils.hashing import sha256
from vllm.v1.core.kv_cache_manager import KVCacheBlocks, KVCacheManager
from vllm.v1.core.kv_cache_utils import get_request_block_hasher, init_none_hash
from vllm.v1.core.sched.scheduler import Scheduler
from vllm.v1.core.single_type_kv_cache_manager import (
    FullAttentionManager,
    HiSparseDeviceManager,
    HiSparseHostManager,
    HiSparseHotManager,
    SingleTypeKVCacheManager,
    SlidingWindowManager,
)
from vllm.v1.kv_cache_interface import (
    AttentionSpec,
    HiSparsePageSpec,
    KVCacheConfig,
    KVCacheGroup,
    KVCacheGroupRole,
    KVCacheLayerConfig,
    KVCacheStage,
    ManagerConfig,
)
from vllm.v1.outputs import (
    EMPTY_MODEL_RUNNER_OUTPUT,
    DraftTokenIds,
    KVConnectorOutput,
    ModelRunnerOutput,
)
from vllm.v1.request import Request, RequestStatus
from vllm.v1.structured_output import StructuredOutputManager

EOS_TOKEN_ID = 50256
HISPARSE_BLOCK_SIZE = 16


class _EmptyConnectorMetadata(KVConnectorMetadata):
    def __init__(self) -> None:
        self.requests: list[Any] = []


class _VerifierMockKVConnector(KVConnectorBase_V1, SupportsHMA):
    """Minimal HMA-capable KV connector for offline CPU scheduler tests."""

    def __init__(
        self,
        vllm_config: VllmConfig,
        role: KVConnectorRole,
        kv_cache_config: KVCacheConfig,
    ) -> None:
        super().__init__(vllm_config, role, kv_cache_config)
        extra = self._kv_transfer_config.kv_connector_extra_config
        self.matched_tokens: int = int(extra.get("matched_tokens", 0))
        self.is_async: bool = bool(extra.get("is_async", False))
        self._num_defers: int = int(extra.get("num_defers_before_matching", 0))
        self._defers_left: defaultdict[str, int] = defaultdict(lambda: self._num_defers)

    def get_num_new_matched_tokens(
        self,
        request: Request,
        num_computed_tokens: int,
    ) -> tuple[int | None, bool]:
        if self._defers_left[request.request_id] > 0:
            self._defers_left[request.request_id] -= 1
            return (None, False)
        if not (request.kv_transfer_params or {}).get("do_remote_prefill", True):
            return (0, False)
        return (self.matched_tokens, self.is_async)

    def update_state_after_alloc(
        self,
        request: Request,
        blocks: KVCacheBlocks,
        num_external_tokens: int,
    ) -> None:
        pass

    def build_connector_meta(
        self, scheduler_output: Any
    ) -> KVConnectorMetadata:
        return _EmptyConnectorMetadata()

    def start_load_kv(self, forward_context: Any, **kwargs: Any) -> None:
        pass

    def wait_for_layer_load(self, layer_name: str) -> None:
        pass

    def save_kv_layer(
        self,
        layer_name: str,
        kv_layer: torch.Tensor,
        attn_metadata: Any,
        **kwargs: Any,
    ) -> None:
        pass

    def wait_for_save(self) -> None:
        pass

    def request_finished_all_groups(
        self,
        request: Request,
        block_ids: tuple[list[int], ...],
    ) -> tuple[bool, dict[str, Any] | None]:
        return False, None


KVConnectorFactory._registry["VerifierMockKVConnector"] = (
    lambda: _VerifierMockKVConnector
)


class _DummyOPTForCausalLM(torch.nn.Module):
    """Minimal in-process VllmModelForTextGeneration so ModelRegistry inspects
    OPTForCausalLM without spawning a subprocess or touching VLLM_CACHE_ROOT."""

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "") -> None:
        super().__init__()

    def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
        return input_ids

    def forward(
        self, input_ids: torch.Tensor, positions: torch.Tensor
    ) -> torch.Tensor:
        return input_ids

    def compute_logits(self, hidden_states: torch.Tensor) -> torch.Tensor | None:
        return hidden_states


ModelRegistry.register_model("OPTForCausalLM", _DummyOPTForCausalLM)


def _make_offline_model_dir(root: Path) -> str:
    mdir = root / "opt_cfg"
    mdir.mkdir(parents=True, exist_ok=True)
    (mdir / "config.json").write_text(
        '{"architectures": ["OPTForCausalLM"], "model_type": "opt", "max_position_embeddings": 16384}',
        encoding="utf-8",
    )
    return str(mdir)


def _as_single_stage(kv_cache_config: KVCacheConfig) -> KVCacheConfig:
    if kv_cache_config.pipeline_stages:
        return kv_cache_config
    groups = kv_cache_config.kv_cache_groups
    tensors = [t for t in kv_cache_config.kv_cache_tensors if not t.host_resident]
    kv_cache_config.global_kv_cache_groups = tuple(groups)
    kv_cache_config.pipeline_stages = (
        KVCacheStage(
            bytes_per_block=tensors[0].size // kv_cache_config.num_blocks
            if tensors and kv_cache_config.num_blocks
            else sum(group.page_size_bytes for group in groups),
            layers=frozenset(name for g in groups for name in g.layer_names),
        ),
    )
    return kv_cache_config


def _make_group(
    layer_names: list[str],
    spec: Any,
    manager_cls: type[SingleTypeKVCacheManager] = FullAttentionManager,
    manager_config: ManagerConfig | None = None,
    **kwargs: Any,
) -> KVCacheGroup:
    mcfg = manager_config if manager_config is not None else manager_cls.config()
    lcfg = KVCacheLayerConfig(mcfg, spec)
    return KVCacheGroup.from_layers({name: lcfg for name in layer_names}, **kwargs)


def _make_kv_cache_config(
    block_size: int,
    *,
    num_blocks: int,
    swa_enabled: bool = False,
    sw_size: int = 128,
) -> KVCacheConfig:
    groups = [
        _make_group(
            ["layer0", "layer2"],
            AttentionSpec(
                block_size=block_size,
                num_kv_heads=4,
                head_size=16,
                dtype=torch.float16,
            ),
        )
    ]
    if swa_enabled:
        groups.append(
            _make_group(
                ["layer1", "layer3"],
                AttentionSpec(
                    block_size=block_size,
                    num_kv_heads=4,
                    head_size=16,
                    dtype=torch.float16,
                ),
                SlidingWindowManager,
                SlidingWindowManager.config(sliding_window=sw_size),
            )
        )
    return _as_single_stage(
        KVCacheConfig(
            num_blocks=num_blocks,
            kv_cache_tensors=[],
            kv_cache_groups=groups,
        )
    )


def _make_vllm_config(
    model_dir: str,
    *,
    block_size: int = 16,
    max_num_seqs: int = 16,
    max_num_batched_tokens: int = 64,
    max_model_len: int = 10000,
    enable_prefix_caching: bool = True,
    num_speculative_tokens: int | None = None,
    use_connector: bool = True,
    matched_tokens: int = 0,
    is_async: bool = True,
) -> VllmConfig:
    model_config = ModelConfig(
        model=model_dir,
        dtype="float16",
        seed=42,
        skip_tokenizer_init=True,
        max_model_len=max_model_len,
    )
    scheduler_config = SchedulerConfig(
        max_num_seqs=max_num_seqs,
        max_num_batched_tokens=max_num_batched_tokens,
        max_model_len=max_model_len,
        enable_chunked_prefill=True,
        is_encoder_decoder=model_config.is_encoder_decoder,
        watermark=0.0,
    )
    cache_config = CacheConfig(
        block_size=block_size,
        gpu_memory_utilization=0.9,
        cache_dtype="auto",
        enable_prefix_caching=enable_prefix_caching,
    )
    cache_config.kv_cache_layout = "LBNHC"
    kv_transfer_config = (
        KVTransferConfig(
            kv_connector="VerifierMockKVConnector",
            kv_role="kv_consumer",
            kv_connector_extra_config={
                "matched_tokens": matched_tokens,
                "is_async": is_async,
            },
        )
        if use_connector
        else None
    )
    spec_config = (
        SpeculativeConfig(model="ngram", num_speculative_tokens=num_speculative_tokens)
        if num_speculative_tokens is not None
        else None
    )
    return VllmConfig(
        scheduler_config=scheduler_config,
        model_config=model_config,
        cache_config=cache_config,
        kv_transfer_config=kv_transfer_config,
        device_config=DeviceConfig("cpu"),
        attention_config=AttentionConfig(),
        parallel_config=ParallelConfig(),
        speculative_config=spec_config,
    )


def _make_scheduler(
    vllm_config: VllmConfig,
    *,
    num_blocks: int,
    kv_cache_config: KVCacheConfig | None = None,
) -> Scheduler:
    block_size = vllm_config.cache_config.block_size
    if kv_cache_config is None:
        kv_cache_config = _make_kv_cache_config(block_size, num_blocks=num_blocks)
    vllm_config.cache_config.num_gpu_blocks = num_blocks
    return Scheduler(
        vllm_config=vllm_config,
        kv_cache_config=_as_single_stage(kv_cache_config),
        collect_stats=True,
        structured_output_manager=StructuredOutputManager(vllm_config),
        block_size=block_size,
    )


def _make_request(
    req_id: str,
    prompt_token_ids: list[int],
    block_size: int,
    *,
    max_tokens: int = 1,
    do_remote_prefill: bool = False,
) -> Request:
    init_none_hash(sha256)
    kv_params = (
        {"do_remote_prefill": True}
        if do_remote_prefill
        else {"do_remote_prefill": False}
    )
    sampling_params = SamplingParams(max_tokens=max_tokens)
    sampling_params.update_from_generation_config({}, EOS_TOKEN_ID)
    req = Request(
        request_id=req_id,
        prompt_token_ids=prompt_token_ids,
        sampling_params=sampling_params,
        pooling_params=None,
        mm_features=None,
        block_hasher=get_request_block_hasher(block_size, sha256),
    )
    req.kv_transfer_params = kv_params
    return req


def _scheduler_clean(scheduler: Scheduler) -> dict[str, Any]:
    pool = scheduler.kv_cache_manager.block_pool
    free_blocks = pool.free_block_queue.num_free_blocks
    expected_free = pool.num_gpu_blocks - 1
    nonzero_refs = sum(1 for b in pool.blocks if b.ref_cnt != 0)
    return {
        "requests_len": len(scheduler.requests),
        "waiting_len": len(scheduler.waiting),
        "running_len": len(scheduler.running),
        "free_blocks_ok": free_blocks == expected_free,
        "nonzero_refs": nonzero_refs,
    }


def _run_until_finished(
    scheduler: Scheduler,
    reqs: list[Request],
    *,
    max_steps: int,
) -> tuple[int, bool]:
    loaded: set[str] = set()

    def started_loads() -> set[str]:
        started = {
            req.request_id
            for req in reqs
            if req.status == RequestStatus.WAITING_FOR_REMOTE_KVS
        }
        started -= loaded
        loaded.update(started)
        return started

    stalled_steps = 0
    loading = started_loads()
    for _ in range(max_steps):
        if all(req.is_finished() for req in reqs):
            break
        out = scheduler.schedule()
        req_ids = list(out.num_scheduled_tokens)
        started = started_loads()
        if not req_ids and not loading and not started:
            stalled_steps += 1
        sampled = [
            [EOS_TOKEN_ID]
            if scheduler.requests[rid].num_computed_tokens
            >= scheduler.requests[rid].num_tokens
            else []
            for rid in req_ids
        ]
        mro = ModelRunnerOutput(
            req_ids=req_ids,
            sampled_token_ids=sampled,
            kv_connector_output=(
                KVConnectorOutput(finished_recving=loading) if loading else None
            ),
        )
        loading = started
        scheduler.update_from_output(out, mro)
    all_finished = all(req.is_finished() for req in reqs)
    return stalled_steps, all_finished


def _run_spec_async_case(
    model_dir: str,
    prefix: str,
    tok_base: int,
    *,
    num_tokens: int,
    num_hit_tokens: int,
    max_model_len: int,
    num_blocks: int,
    num_spec: int,
) -> dict[str, Any]:
    bs = 16
    vcfg = _make_vllm_config(
        model_dir,
        block_size=bs,
        max_model_len=max_model_len,
        num_speculative_tokens=num_spec,
        matched_tokens=num_hit_tokens,
        is_async=True,
    )
    sched = _make_scheduler(vcfg, num_blocks=num_blocks)
    req = _make_request(
        f"{prefix}-r1",
        [tok_base + i for i in range(num_tokens)],
        bs,
        max_tokens=1,
        do_remote_prefill=True,
    )
    sched.add_request(req)
    sched.schedule()
    status_after_admit = req.status.name
    if req.status != RequestStatus.WAITING_FOR_REMOTE_KVS:
        return {
            "status_after_admit": status_after_admit,
            "scheduled_after_recv": 0,
            "finished": False,
            "clean": _scheduler_clean(sched),
        }
    sched.update_from_output(
        sched.schedule(),
        ModelRunnerOutput(
            req_ids=[],
            sampled_token_ids=[],
            kv_connector_output=KVConnectorOutput(finished_recving={req.request_id}),
        ),
    )
    out = sched.schedule()
    scheduled_after_recv = int(out.num_scheduled_tokens.get(req.request_id, 0))
    sched.update_from_output(
        out,
        ModelRunnerOutput(
            req_ids=[req.request_id] if scheduled_after_recv > 0 else [],
            sampled_token_ids=[[EOS_TOKEN_ID]] if scheduled_after_recv > 0 else [],
        ),
    )
    sched.update_from_output(sched.schedule(), EMPTY_MODEL_RUNNER_OUTPUT)
    return {
        "status_after_admit": status_after_admit,
        "scheduled_after_recv": scheduled_after_recv,
        "finished": req.is_finished(),
        "clean": _scheduler_clean(sched),
    }


def _run_swa_inflight_no_stall(model_dir: str, prefix: str, tok_base: int) -> dict[str, Any]:
    bs = 16
    vcfg = _make_vllm_config(
        model_dir,
        block_size=bs,
        max_num_batched_tokens=bs * 16,
        matched_tokens=bs * 64,
        is_async=True,
    )
    kv_cfg = _make_kv_cache_config(bs, num_blocks=160, swa_enabled=True, sw_size=bs * 2)
    sched = _make_scheduler(vcfg, num_blocks=160, kv_cache_config=kv_cfg)
    reqs = [
        _make_request(
            f"{prefix}-swa-{i}",
            [tok_base + i * 5000 + j for j in range(bs * 80)],
            bs,
            max_tokens=1,
            do_remote_prefill=True,
        )
        for i in range(3)
    ]
    for r in reqs:
        sched.add_request(r)
    out = sched.schedule()
    initial_statuses = [r.status.name for r in reqs]
    sched.update_from_output(out, EMPTY_MODEL_RUNNER_OUTPUT)
    stalled_steps, all_finished = _run_until_finished(sched, reqs, max_steps=40)
    sched.update_from_output(sched.schedule(), EMPTY_MODEL_RUNNER_OUTPUT)
    return {
        "initial_statuses": initial_statuses,
        "stalled_steps": stalled_steps,
        "all_finished": all_finished,
        "clean": _scheduler_clean(sched),
    }


def _run_swa_shared_recyclable_sweep(
    model_dir: str, prefix: str, tok_base: int
) -> dict[str, Any]:
    """Pure behavioral test of BOTH shared recyclable-block admission gating
    and parked-reservation refresh across tight pool sizes (zero private attrs)."""
    bs = 16
    prefix_len = bs * 2  # 32 tokens (2 blocks)
    remote_tokens = prefix_len + bs  # 48 tokens (3 blocks)
    shared_tokens = [tok_base + i for i in range(prefix_len)]
    results_by_pool: dict[str, Any] = {}

    for num_blocks in range(31, 42):
        vcfg = _make_vllm_config(
            model_dir,
            block_size=bs,
            max_num_batched_tokens=bs * 4,
            enable_prefix_caching=True,
            matched_tokens=0,
            is_async=True,
        )
        kv_cfg = _make_kv_cache_config(
            bs, num_blocks=num_blocks, swa_enabled=True, sw_size=bs * 2
        )
        sched = _make_scheduler(vcfg, num_blocks=num_blocks, kv_cache_config=kv_cfg)

        # Warmup caches shared prefix blocks (ref_cnt=0 after completion).
        warmup = _make_request(
            f"{prefix}-p{num_blocks}-warm",
            list(shared_tokens),
            bs,
            max_tokens=1,
            do_remote_prefill=False,
        )
        sched.add_request(warmup)
        w_out = sched.schedule()
        sched.update_from_output(
            w_out,
            ModelRunnerOutput(
                req_ids=[warmup.request_id],
                sampled_token_ids=[[EOS_TOKEN_ID]],
            ),
        )
        assert warmup.is_finished()

        def matched(request: Request, num_computed_tokens: int, *_a: Any, **_kw: Any):
            if not (request.kv_transfer_params or {}).get("do_remote_prefill"):
                return (0, False)
            if request.request_id.endswith("-c"):
                # Distinct prompt: remote hit of 2 blocks (32 tokens).
                ext = bs * 2 - num_computed_tokens
                return (ext, True) if ext > 0 else (0, False)
            ext = remote_tokens - num_computed_tokens
            return (ext, True) if ext > 0 else (0, False)

        req_a = _make_request(
            f"{prefix}-p{num_blocks}-a",
            shared_tokens + [tok_base + 10000 + i for i in range(bs * 17)],
            bs,
            max_tokens=1,
            do_remote_prefill=True,
        )
        req_b = _make_request(
            f"{prefix}-p{num_blocks}-b",
            shared_tokens + [tok_base + 20000 + i for i in range(bs)],
            bs,
            max_tokens=1,
            do_remote_prefill=True,
        )
        # req_c needs 3 full-attn + 3 SWA = 6 blocks total (2 remote + 1 remaining per group).
        req_c = _make_request(
            f"{prefix}-p{num_blocks}-c",
            [tok_base + 30000 + i for i in range(bs * 3)],
            bs,
            max_tokens=1,
            do_remote_prefill=True,
        )

        with patch.object(
            sched.connector, "get_num_new_matched_tokens", side_effect=matched
        ):
            sched.add_request(req_a)
            out1 = sched.schedule()
            a_status_step1 = req_a.status.name
            sched.update_from_output(out1, EMPTY_MODEL_RUNNER_OUTPUT)

            sched.add_request(req_b)
            out2 = sched.schedule()
            b_status_step2 = req_b.status.name
            sched.update_from_output(out2, EMPTY_MODEL_RUNNER_OUTPUT)

            sched.add_request(req_c)
            out3 = sched.schedule()
            c_status_step3 = req_c.status.name
            sched.update_from_output(out3, EMPTY_MODEL_RUNNER_OUTPUT)

            # Now finish all three requests without deadlocking:
            # First let any parked loads complete one step at a time while
            # respecting real pool capacity.
            reqs = [req_a, req_b, req_c]
            stalled_steps, all_finished = _run_until_finished(
                sched, reqs, max_steps=60
            )
            sched.update_from_output(sched.schedule(), EMPTY_MODEL_RUNNER_OUTPUT)

        results_by_pool[str(num_blocks)] = {
            "a_step1": a_status_step1,
            "b_step2": b_status_step2,
            "c_step3": c_status_step3,
            "stalled_steps": stalled_steps,
            "all_finished": all_finished,
            "clean": _scheduler_clean(sched),
        }
    return results_by_pool


def _run_full_seq_first_decode_no_preemption(
    model_dir: str, prefix: str, tok_base: int
) -> dict[str, Any]:
    bs = 16
    vcfg = _make_vllm_config(
        model_dir,
        block_size=bs,
        max_num_batched_tokens=64,
        max_model_len=96,
        enable_prefix_caching=False,
        num_speculative_tokens=3,
        use_connector=False,
    )
    sched = _make_scheduler(vcfg, num_blocks=7)

    def step() -> None:
        out = sched.schedule()
        rids = list(out.num_scheduled_tokens)
        sampled = [
            sched.requests[rid].num_computed_tokens >= sched.requests[rid].num_tokens
            for rid in rids
        ]
        sched.update_from_output(
            out,
            ModelRunnerOutput(
                req_ids=rids,
                sampled_token_ids=[[7] if s else [] for s in sampled],
            ),
        )
        sched.update_draft_token_ids(
            DraftTokenIds(rids, [[7, 7, 7] if s else [] for s in sampled])
        )

    for idx in range(2):
        r = _make_request(
            f"{prefix}-d{idx}",
            [tok_base + idx * 100 + j for j in range(17)],
            bs,
            max_tokens=12,
        )
        sched.add_request(r)
    while any(
        r.num_computed_tokens < r.num_prompt_tokens for r in sched.requests.values()
    ):
        step()

    victim = _make_request(
        f"{prefix}-v",
        [tok_base + 500 + j for j in range(30)],
        bs,
        max_tokens=4,
    )
    sched.add_request(victim)
    for _ in range(120):
        if not sched.requests:
            break
        step()
    return {
        "empty": len(sched.requests) == 0,
        "victim_finished": victim.is_finished(),
        "victim_num_preemptions": int(victim.num_preemptions),
    }


def _run_full_seq_reserved_blocks_direct(prefix: str, tok_base: int) -> dict[str, Any]:
    bs = 16
    init_none_hash(sha256)
    cfg = _as_single_stage(
        KVCacheConfig(
            num_blocks=11,  # 10 usable blocks after null block
            kv_cache_tensors=[],
            kv_cache_groups=[
                _make_group(
                    ["layer"],
                    AttentionSpec(
                        block_size=bs,
                        num_kv_heads=1,
                        head_size=1,
                        dtype=torch.float32,
                    ),
                )
            ],
        )
    )
    outcomes: dict[str, bool] = {}
    for reserved in (2, 3, 10):
        mgr = KVCacheManager(
            kv_cache_config=cfg,
            max_model_len=128,
            scheduler_block_size=bs,
            hash_block_size=bs,
            enable_caching=True,
            collect_stats=False,
            enable_kv_cache_events=False,
        )
        req = _make_request(
            f"{prefix}-res-{reserved}",
            [tok_base + i for i in range(128)],
            bs,
        )
        blocks = mgr.allocate_slots(
            req,
            bs,
            full_sequence_must_fit=True,
            reserved_blocks=reserved,
        )
        outcomes[str(reserved)] = blocks is not None
    return outcomes


def _make_hisparse_scheduler(
    model_dir: str,
    *,
    host_num_blocks: int,
    matched_tokens: int,
    num_gpu_blocks: int = 32,
    num_speculative_tokens: int | None = None,
) -> tuple[Scheduler, KVCacheManager]:
    vcfg = _make_vllm_config(
        model_dir,
        block_size=HISPARSE_BLOCK_SIZE,
        max_model_len=128,
        max_num_batched_tokens=128,
        enable_prefix_caching=False,
        num_speculative_tokens=num_speculative_tokens,
        use_connector=True,
        matched_tokens=matched_tokens,
        is_async=True,
    )
    source_spec = AttentionSpec(
        block_size=HISPARSE_BLOCK_SIZE,
        num_kv_heads=1,
        head_size=1,
        dtype=torch.float32,
    )
    groups = [
        _make_group(
            ["source"],
            source_spec,
            HiSparseHostManager,
            HiSparseHostManager.config(),
            host_resident=True,
        ),
        _make_group(
            ["indexer"],
            source_spec,
            FullAttentionManager,
            FullAttentionManager.config(),
            enable_kv_transfer=False,
            role=KVCacheGroupRole.HISPARSE_INDEXER,
        ),
        _make_group(
            ["device"],
            HiSparsePageSpec(
                block_size=HISPARSE_BLOCK_SIZE,
                page_size=HISPARSE_BLOCK_SIZE * 4,
            ),
            HiSparseDeviceManager,
            HiSparseDeviceManager.config(),
            enable_kv_transfer=False,
        ),
        _make_group(
            ["hot"],
            HiSparsePageSpec(
                block_size=HISPARSE_BLOCK_SIZE,
                page_size=HISPARSE_BLOCK_SIZE * 4,
            ),
            HiSparseHotManager,
            HiSparseHotManager.config(blocks_per_request=2),
            enable_kv_transfer=False,
        ),
    ]
    kv_cfg = _as_single_stage(
        KVCacheConfig(
            num_blocks=num_gpu_blocks,
            hisparse_host_num_blocks=host_num_blocks,
            kv_cache_tensors=[],
            kv_cache_groups=groups,
        )
    )
    sched = _make_scheduler(vcfg, num_blocks=num_gpu_blocks, kv_cache_config=kv_cfg)
    mgr = KVCacheManager(
        kv_cache_config=kv_cfg,
        max_model_len=128,
        scheduler_block_size=HISPARSE_BLOCK_SIZE,
        hash_block_size=HISPARSE_BLOCK_SIZE,
        max_in_flight_tokens=vcfg.max_in_flight_tokens,
        enable_caching=False,
        collect_stats=False,
        enable_kv_cache_events=False,
    )
    HiSparseConnector(
        vcfg, KVConnectorRole.SCHEDULER, kv_cfg
    ).bind_kv_cache_manager(mgr)
    sched.kv_cache_manager = mgr
    sched.kv_cache_config = mgr.kv_cache_config
    return sched, mgr


def _run_hisparse_cases(model_dir: str, prefix: str, tok_base: int) -> dict[str, Any]:
    out: dict[str, Any] = {}
    # 1. Decode step counted once within max_model_len (40 tok in 4 pages; 124 tok in 9 pages).
    for label, host_blocks, num_tokens in (
        ("room_in_last_page", 4, 40),
        ("capped_at_max_model_len", 9, 124),
    ):
        matched = num_tokens - (num_tokens % HISPARSE_BLOCK_SIZE)
        sched, _ = _make_hisparse_scheduler(
            model_dir,
            host_num_blocks=host_blocks,
            matched_tokens=matched,
            num_speculative_tokens=4,
        )
        req = _make_request(
            f"{prefix}-hs-{label}",
            [tok_base + i for i in range(num_tokens)],
            HISPARSE_BLOCK_SIZE,
            do_remote_prefill=True,
        )
        sched.add_request(req)
        sched.schedule()
        out[label] = req.status.name

    # 2. Local admission is NOT gated by parked HiSparse import reservations.
    sched, _ = _make_hisparse_scheduler(
        model_dir,
        host_num_blocks=8,
        matched_tokens=HISPARSE_BLOCK_SIZE,
    )
    imp = _make_request(
        f"{prefix}-hs-imp",
        [tok_base + i for i in range(6 * HISPARSE_BLOCK_SIZE)],
        HISPARSE_BLOCK_SIZE,
        do_remote_prefill=True,
    )
    sched.add_request(imp)
    sched.schedule()
    loc = _make_request(
        f"{prefix}-hs-loc",
        [tok_base + 5000 + i for i in range(2 * HISPARSE_BLOCK_SIZE)],
        HISPARSE_BLOCK_SIZE,
        do_remote_prefill=False,
    )
    sched.add_request(loc)
    loc_out = sched.schedule()
    out["local_ungated"] = {
        "imp_status": imp.status.name,
        "loc_scheduled_tokens": int(loc_out.num_scheduled_tokens.get(loc.request_id, 0)),
    }

    # 3. Oversized second HiSparse import waits while first is in flight.
    sched2, _ = _make_hisparse_scheduler(
        model_dir,
        host_num_blocks=7,
        matched_tokens=3 * HISPARSE_BLOCK_SIZE - 1,
        num_speculative_tokens=4,
    )
    r1 = _make_request(
        f"{prefix}-hs-ov1",
        [tok_base + i for i in range(3 * HISPARSE_BLOCK_SIZE)],
        HISPARSE_BLOCK_SIZE,
        do_remote_prefill=True,
    )
    r2 = _make_request(
        f"{prefix}-hs-ov2",
        [tok_base + 9000 + i for i in range(3 * HISPARSE_BLOCK_SIZE)],
        HISPARSE_BLOCK_SIZE,
        do_remote_prefill=True,
    )
    sched2.add_request(r1)
    sched2.schedule()
    sched2.add_request(r2)
    sched2.schedule()
    out["oversized_second_waits"] = {
        "r1_status": r1.status.name,
        "r2_status": r2.status.name,
    }
    return out


def _run_async_full_seq_and_local_ungated(
    model_dir: str, prefix: str, tok_base: int
) -> dict[str, Any]:
    bs = 16
    # With scheduler_reserve_full_isl=False (default), async loads MUST still
    # check full sequence against (free - parked reservations).
    vcfg = _make_vllm_config(
        model_dir,
        block_size=bs,
        max_num_batched_tokens=bs,  # 1-block chunks
        max_model_len=256,
        matched_tokens=bs,
        is_async=True,
    )
    sched = _make_scheduler(vcfg, num_blocks=8)  # 7 usable blocks
    sched.scheduler_reserve_full_isl = False
    req_a = _make_request(
        f"{prefix}-af-a",
        [tok_base + i for i in range(bs * 4)],
        bs,
        max_tokens=1,
        do_remote_prefill=True,
    )
    req_b = _make_request(
        f"{prefix}-af-b",
        [tok_base + 1000 + i for i in range(bs * 4)],
        bs,
        max_tokens=1,
        do_remote_prefill=True,
    )
    sched.add_request(req_a)
    sched.add_request(req_b)
    out = sched.schedule()
    statuses_step1 = [req_a.status.name, req_b.status.name]
    sched.update_from_output(out, EMPTY_MODEL_RUNNER_OUTPUT)
    stalled_steps, all_finished = _run_until_finished(
        sched, [req_a, req_b], max_steps=30
    )
    sched.update_from_output(sched.schedule(), EMPTY_MODEL_RUNNER_OUTPUT)

    # Local admission must remain ungated by parked GPU async-load reservation.
    sched2 = _make_scheduler(vcfg, num_blocks=8)
    imp = _make_request(
        f"{prefix}-loc-imp",
        [tok_base + 2000 + i for i in range(bs * 6)],
        bs,
        max_tokens=1,
        do_remote_prefill=True,
    )
    sched2.add_request(imp)
    sched2.schedule()
    loc = _make_request(
        f"{prefix}-loc-req",
        [tok_base + 3000 + i for i in range(bs * 2)],
        bs,
        max_tokens=1,
        do_remote_prefill=False,
    )
    sched2.add_request(loc)
    loc_out = sched2.schedule()
    return {
        "reserve_full_isl_default": bool(sched.scheduler_reserve_full_isl),
        "statuses_step1": statuses_step1,
        "stalled_steps": stalled_steps,
        "all_finished": all_finished,
        "clean": _scheduler_clean(sched),
        "gpu_local_ungated": {
            "imp_status": imp.status.name,
            "loc_scheduled_tokens": int(
                loc_out.num_scheduled_tokens.get(loc.request_id, 0)
            ),
        },
    }


def main() -> int:
    import traceback

    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()

    payload = json.loads(args.input.read_text(encoding="utf-8"))
    run_nonce = payload["run_nonce"]
    params = payload["params"]
    prefix = str(params["prefix"])
    tok_base = int(params["tok_base"])

    observations: dict[str, Any] = {}
    with tempfile.TemporaryDirectory(prefix="vllm-adm-") as tmp:
        model_dir = _make_offline_model_dir(Path(tmp))
        runners = {
            "spec_async_room_in_last_block": lambda: _run_spec_async_case(
                model_dir,
                prefix,
                tok_base + 100,
                num_tokens=40,
                num_hit_tokens=40,
                max_model_len=2048,
                num_blocks=4,
                num_spec=3,
            ),
            "spec_async_full_hit_at_limit": lambda: _run_spec_async_case(
                model_dir,
                prefix,
                tok_base + 200,
                num_tokens=2047,
                num_hit_tokens=2047,
                max_model_len=2048,
                num_blocks=129,
                num_spec=3,
            ),
            "spec_async_partial_hit_at_limit": lambda: _run_spec_async_case(
                model_dir,
                prefix,
                tok_base + 300,
                num_tokens=232,
                num_hit_tokens=224,
                max_model_len=240,
                num_blocks=16,
                num_spec=16,
            ),
            "swa_inflight_no_stall": lambda: _run_swa_inflight_no_stall(
                model_dir, prefix, tok_base + 1000
            ),
            "swa_shared_recyclable_sweep": lambda: _run_swa_shared_recyclable_sweep(
                model_dir, prefix, tok_base + 2000
            ),
            "full_seq_first_decode_no_preemption": lambda: _run_full_seq_first_decode_no_preemption(
                model_dir, prefix, tok_base + 3000
            ),
            "full_seq_reserved_blocks_direct": lambda: _run_full_seq_reserved_blocks_direct(
                prefix, tok_base + 4000
            ),
            "hisparse_cases": lambda: _run_hisparse_cases(
                model_dir, prefix, tok_base + 5000
            ),
            "async_full_seq_and_local_ungated": lambda: _run_async_full_seq_and_local_ungated(
                model_dir, prefix, tok_base + 6000
            ),
        }
        for name, fn in runners.items():
            try:
                observations[name] = fn()
            except Exception as exc:
                observations[name] = {
                    "_error": f"{type(exc).__name__}: {exc}",
                    "_traceback": traceback.format_exc(),
                }

    args.output.write_text(
        json.dumps({"run_nonce": run_nonce, "observations": observations}, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
