#!/usr/bin/env python3
"""Unprivileged (uid=65534) observation-only worker for
vllm-kv-offload-mamba-decode-state.

Executes candidate vLLM code strictly through public base-commit APIs under a
read-only root snapshot of /workspace/vllm/vllm, completely offline, without
importing /workspace/vllm/tests or relying on PR-private internal names.
"""

from __future__ import annotations

import argparse
from itertools import chain
import json
import mmap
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
    KVTransferConfig,
    ModelConfig,
    ParallelConfig,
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
from vllm.v1.kv_offload.base import (
    GPULoadStoreSpec,
    LookupResult,
    ReqContext,
    make_offload_key,
)
from vllm.v1.kv_offload.cpu.manager import CPUOffloadingManager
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
        mdir = tmp_dir / "dummy_llama_model"
        mdir.mkdir(parents=True, exist_ok=True)
        (mdir / "config.json").write_text(
            json.dumps(
                {
                    "architectures": ["LlamaForCausalLM"],
                    "model_type": "llama",
                    "hidden_size": 64,
                    "intermediate_size": 128,
                    "num_hidden_layers": 2,
                    "num_attention_heads": 4,
                    "num_key_value_heads": 1,
                    "vocab_size": 1000,
                    "max_position_embeddings": 4096,
                }
            ),
            encoding="utf-8",
        )
        _DUMMY_MODEL_DIR = mdir
    return str(_DUMMY_MODEL_DIR)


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


def _mamba_layer(
    *, enable_prefix_caching: bool = True, **spec_kwargs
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
    token_id: int | None = None,
    use_eos: bool = False,
    finished_recving: set[str] | None = None,
    completed_stores: dict[int, int] | None = None,
) -> ModelRunnerOutput:
    kv_out = None
    if finished_recving or completed_stores is not None:
        kv_out = KVConnectorOutput(
            finished_sending=set(),
            finished_recving=set(finished_recving) if finished_recving else set(),
            kv_connector_worker_meta=(
                OffloadingWorkerMetadata(completed_jobs=dict(completed_stores))
                if completed_stores is not None
                else None
            ),
        )
    sampled: list[list[int]] = []
    for req in reqs:
        if req.num_computed_tokens < req.num_tokens:
            sampled.append([])
        elif use_eos:
            sampled.append([EOS_TOKEN_ID])
        elif token_id is not None:
            sampled.append([token_id])
        else:
            sampled.append([10 + (req.num_tokens % 800)])
    return ModelRunnerOutput(
        req_ids=[r.request_id for r in reqs],
        sampled_token_ids=sampled,
        pooler_output=None,
        kv_connector_output=kv_out,
    )


class MambaOffloadHarness:
    """Drives real vLLM Scheduler/AsyncScheduler + OffloadingConnector +
    CPUOffloadingSpec + CPUOffloadingManager on hybrid Attention+Mamba caches
    strictly through public base-commit APIs."""

    def __init__(
        self,
        tmp_dir: Path,
        *,
        attn_block_size: int = 16,
        mamba_block_size: int = 16,
        dcp: int = 1,
        num_gpu_blocks: int = 100,
        max_num_batched_tokens: int = 160,
        offload_prompt_only: bool = False,
        async_scheduling: bool = False,
        retention_interval: int | None = 0,
        speculative_config: SpeculativeConfig | None = None,
        enable_prefix_caching: bool = True,
        mamba_prefix_caching: bool | None = None,
        cpu_bytes_to_use: int = 1 << 20,
    ) -> None:
        global _NONE_HASH_INIT
        self.attn_block_size = attn_block_size
        self.mamba_block_size = mamba_block_size
        self.dcp = dcp
        self.world_size = max(dcp, 1)
        self.async_scheduling = async_scheduling

        kv_cache_groups = [
            _make_group(
                ["full_layer"],
                AttentionSpec(
                    block_size=attn_block_size,
                    num_kv_heads=1,
                    head_size=1,
                    dtype=torch.float32,
                ),
            ),
            _make_group(
                ["mamba_layer"],
                _mamba_layer(
                    enable_prefix_caching=(
                        enable_prefix_caching
                        if mamba_prefix_caching is None
                        else mamba_prefix_caching
                    ),
                    shapes=((1, 1),),
                    dtypes=(torch.float32,),
                    block_size=mamba_block_size,
                ),
            ),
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
                prefix_cache_retention_interval=retention_interval,
            )
        )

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
            disable_hybrid_kv_cache_manager=False,
        )
        scheduler_config.scheduler_reserve_full_isl = False

        cache_config = CacheConfig(
            block_size=attn_block_size,
            gpu_memory_utilization=0.9,
            cache_dtype="auto",
            enable_prefix_caching=enable_prefix_caching,
        )
        cache_config.prefix_cache_retention_interval = retention_interval
        cache_config.kv_cache_layout = "LBNHC"

        parallel_config = ParallelConfig(
            tensor_parallel_size=self.world_size,
            decode_context_parallel_size=dcp,
        )
        kv_transfer_config = KVTransferConfig(
            kv_connector="OffloadingConnector",
            kv_role="kv_both",
            kv_connector_extra_config={
                "cpu_bytes_to_use": cpu_bytes_to_use,
                "offload_prompt_only": offload_prompt_only,
            },
        )

        with patch("vllm.triton_utils.HAS_TRITON", True):
            vllm_config = VllmConfig(
                scheduler_config=scheduler_config,
                model_config=model_config,
                cache_config=cache_config,
                parallel_config=parallel_config,
                kv_transfer_config=kv_transfer_config,
                device_config=DeviceConfig("cpu"),
                attention_config=AttentionConfig(),
                speculative_config=speculative_config,
            )
        vllm_config.num_hash_lookahead_tokens = (
            vllm_config._resolve_num_hash_lookahead_tokens()
        )
        vllm_config.cache_config.num_gpu_blocks = num_gpu_blocks

        sched_block_size, hash_block_size = resolve_kv_cache_block_sizes(
            kv_cache_config, vllm_config
        )
        self.sched_block_size = sched_block_size
        self.hash_block_size = hash_block_size
        kv_cache_config.hash_block_size = hash_block_size
        kv_cache_config.cache_hit_alignment_tokens = sched_block_size

        if not _NONE_HASH_INIT:
            init_none_hash(sha256)
            _NONE_HASH_INIT = True

        scheduler_cls = AsyncScheduler if async_scheduling else Scheduler
        self.scheduler: Scheduler = scheduler_cls(
            vllm_config=vllm_config,
            kv_cache_config=kv_cache_config,
            collect_stats=True,
            structured_output_manager=StructuredOutputManager(vllm_config),
            block_size=sched_block_size,
            hash_block_size=hash_block_size,
        )
        assert isinstance(self.scheduler.connector, OffloadingConnector)
        self.connector: OffloadingConnector = self.scheduler.connector
        manager = self.connector.scheduler.manager
        assert isinstance(manager, CPUOffloadingManager)
        self.manager: CPUOffloadingManager = manager

        self._block_hasher = get_request_block_hasher(
            hash_block_size,
            sha256,
            self.scheduler.num_hash_lookahead_tokens,
        )

    def make_request(
        self,
        req_id: str,
        prompt_token_ids: list[int],
        *,
        max_tokens: int = 56,
        max_offload_tokens: int | None = None,
        resumable: bool = False,
    ) -> Request:
        extra_args = (
            {"kv_transfer_params": {"max_offload_tokens": max_offload_tokens}}
            if max_offload_tokens is not None
            else None
        )
        sp = SamplingParams(max_tokens=max_tokens, extra_args=extra_args)
        sp.update_from_generation_config({}, EOS_TOKEN_ID)
        return Request(
            request_id=req_id,
            prompt_token_ids=list(prompt_token_ids),
            sampling_params=sp,
            pooling_params=None,
            block_hasher=self._block_hasher,
            resumable=resumable,
        )

    def cpu_lookup(self, req: Request, group_idx: int, boundary: int) -> LookupResult:
        hash_idx = boundary // self.hash_block_size - 1
        key = make_offload_key(req.block_hashes[hash_idx], group_idx)
        return self.manager.lookup(key, ReqContext(req_id="probe"))

    def cpu_hit(self, req: Request, group_idx: int, boundary: int) -> bool:
        return self.cpu_lookup(req, group_idx, boundary) is LookupResult.HIT

    def report_jobs(self, output, job_ids: set[int]) -> None:
        self.scheduler.update_from_output(
            output,
            _make_mro(
                [],
                completed_stores=dict.fromkeys(job_ids, self.world_size),
            ),
        )

    def drain_idle_stores(self, max_steps: int = 8) -> int:
        drained_store_jobs = 0
        for _ in range(max_steps):
            if not self.scheduler.has_requests():
                break
            out = self.scheduler.schedule()
            meta = out.kv_connector_metadata
            assert isinstance(meta, OffloadingConnectorMetadata)
            drained_store_jobs += len(meta.store_jobs)
            self.report_jobs(out, set(meta.store_jobs))
        return drained_store_jobs

    def finish_producer(
        self,
        req: Request,
        *,
        max_steps: int = 120,
        stop_with_eos_at_computed: int | None = None,
        tok_base: int = 50,
    ) -> dict[str, Any]:
        self.scheduler.add_request(req)
        if req.resumable and req.streaming_queue is not None:
            req.streaming_queue.append(None)
        steps = 0
        for _ in range(max_steps):
            steps += 1
            out = self.scheduler.schedule()
            meta = out.kv_connector_metadata
            assert isinstance(meta, OffloadingConnectorMetadata)
            use_eos = (
                stop_with_eos_at_computed is not None
                and req.num_computed_tokens >= stop_with_eos_at_computed
            )
            tok = 10 + ((tok_base + req.num_tokens) % 800)
            self.scheduler.update_from_output(
                out,
                _make_mro(
                    [req],
                    token_id=tok,
                    use_eos=use_eos,
                    completed_stores=dict.fromkeys(meta.store_jobs, self.world_size),
                ),
            )
            if req.is_finished():
                return {
                    "finished": True,
                    "steps": steps,
                    "num_computed_tokens": req.num_computed_tokens,
                    "status": req.status.name,
                }
        return {
            "finished": False,
            "steps": steps,
            "num_computed_tokens": req.num_computed_tokens,
            "status": req.status.name,
        }

    def shutdown(self) -> None:
        self.scheduler.shutdown()


# ---------------------------------------------------------------------------
# Suite 1: Decode checkpoint roundtrip modes (past, exact, prompt_only, cap)
# ---------------------------------------------------------------------------


def _run_decode_checkpoint_roundtrip_modes(
    tmp_dir: Path, rng: random.Random
) -> dict[str, Any]:
    cases = [
        ("full_past_boundary", False, None, 56, 107, 96, 96),
        ("exact_on_boundary", False, None, 45, 96, 96, 96),
        ("prompt_only_true", True, None, 56, 107, 48, 48),
        ("max_offload_tokens_cap", False, 80, 56, 107, 80, 48),
    ]
    results: dict[str, Any] = {}
    details: dict[str, Any] = {}

    for (
        label,
        prompt_only,
        write_limit,
        max_tokens,
        exp_computed,
        exp_attn_tokens,
        exp_ext_tokens,
    ) in cases:
        h = MambaOffloadHarness(
            tmp_dir,
            attn_block_size=16,
            mamba_block_size=16,
            offload_prompt_only=prompt_only,
        )
        try:
            base_tok = rng.randint(10, 300)
            prompt = [base_tok + i for i in range(52)]
            producer = h.make_request(
                f"prod-{label}",
                prompt,
                max_tokens=max_tokens,
                max_offload_tokens=write_limit,
            )
            fin = h.finish_producer(producer, tok_base=base_tok + 100)
            h.drain_idle_stores()
            drained_cleanly = not h.scheduler.has_requests()

            # Check CPU state before GPU reset and follow-up
            mamba_hit_48 = h.cpu_hit(producer, 1, 48)
            mamba_hit_64 = h.cpu_hit(producer, 1, 64)
            mamba_hit_80 = h.cpu_hit(producer, 1, 80)
            mamba_hit_96 = h.cpu_hit(producer, 1, 96)
            attn_hit_expected = h.cpu_hit(producer, 0, exp_attn_tokens)
            attn_past_expected_absent = not any(
                h.cpu_hit(producer, 0, t)
                for t in range(exp_attn_tokens + 16, 97, 16)
            )

            # Follow-up request: verify Core GPU hit is 96 before reset, then reset GPU only.
            followup = h.make_request(
                f"follow-{label}",
                [*producer.all_token_ids, base_tok + 400, base_tok + 401],
                max_tokens=1,
            )
            _, gpu_hit, _ = h.scheduler.kv_cache_manager.get_computed_blocks(followup)
            reset_ok = h.scheduler.reset_prefix_cache(reset_connector=False)

            h.scheduler.add_request(followup)
            out = h.scheduler.schedule()
            meta = out.kv_connector_metadata
            assert isinstance(meta, OffloadingConnectorMetadata)

            load_ok = False
            local_cached = None
            ext_cached = None
            recomputed = None
            if len(meta.load_jobs) == 1:
                [(job_id, job)] = meta.load_jobs.items()
                load_ok = job.req_id == followup.request_id and not job.sync
                if followup.prefill_stats is not None:
                    local_cached = followup.prefill_stats.num_local_cached_tokens
                    ext_cached = followup.prefill_stats.num_external_cached_tokens
                h.scheduler.update_from_output(
                    out,
                    _make_mro(
                        [],
                        finished_recving={followup.request_id},
                        completed_stores={job_id: h.world_size},
                    ),
                )
                recomp = 0
                for _ in range(6):
                    resume = h.scheduler.schedule()
                    recomp += resume.num_scheduled_tokens.get(followup.request_id, 0)
                    h.scheduler.update_from_output(
                        resume,
                        _make_mro([followup], token_id=base_tok + 450),
                    )
                    if followup.is_finished():
                        break
                recomputed = recomp

            case_ok = (
                fin["finished"]
                and fin["num_computed_tokens"] == exp_computed
                and drained_cleanly
                and mamba_hit_48
                and not mamba_hit_64
                and not mamba_hit_80
                and mamba_hit_96 == (exp_ext_tokens == 96)
                and attn_hit_expected
                and attn_past_expected_absent
                and gpu_hit == 96
                and reset_ok
                and load_ok
                and local_cached == 0
                and ext_cached == exp_ext_tokens
                and followup.is_finished()
                and recomputed == followup.num_prompt_tokens - exp_ext_tokens
            )
            results[f"{label}_ok"] = case_ok
            details[label] = {
                "fin": fin,
                "drained_cleanly": drained_cleanly,
                "mamba_hits": {
                    "48": mamba_hit_48,
                    "64": mamba_hit_64,
                    "80": mamba_hit_80,
                    "96": mamba_hit_96,
                },
                "attn_hit_expected": attn_hit_expected,
                "attn_past_expected_absent": attn_past_expected_absent,
                "gpu_hit": gpu_hit,
                "local_cached": local_cached,
                "ext_cached": ext_cached,
                "recomputed": recomputed,
                "expected_recomputed": followup.num_prompt_tokens - exp_ext_tokens,
            }
        finally:
            h.shutdown()

    results["details"] = details
    return results


# ---------------------------------------------------------------------------
# Suite 2: Common-grid alignment (mismatched attn/mamba, DCP=2, prompt-only)
# ---------------------------------------------------------------------------


def _run_common_grid_alignment(
    tmp_dir: Path, rng: random.Random
) -> dict[str, Any]:
    details: dict[str, Any] = {}

    def _run_grid_case(
        label: str, *, attn_bs: int, mamba_bs: int, dcp: int
    ) -> bool:
        h = MambaOffloadHarness(
            tmp_dir,
            attn_block_size=attn_bs,
            mamba_block_size=mamba_bs,
            dcp=dcp,
            offload_prompt_only=False,
        )
        try:
            # sched_block_size = lcm(attn_bs * dcp, mamba_bs) == 32, mamba_bs == 16.
            # Prompt=36, max_tokens=49 -> computed=84 -> round_down(84, 32)=64
            # (whereas round_down(84, 16)=80 is NOT on the common grid!).
            base_tok = rng.randint(10, 300)
            producer = h.make_request(
                f"grid-{label}",
                [base_tok + i for i in range(36)],
                max_tokens=49,
            )
            fin = h.finish_producer(producer, tok_base=base_tok + 100)
            h.drain_idle_stores()
            drained_cleanly = not h.scheduler.has_requests()

            mamba_hit_32 = h.cpu_hit(producer, 1, 32)
            mamba_hit_48 = h.cpu_hit(producer, 1, 48)
            mamba_hit_64 = h.cpu_hit(producer, 1, 64)
            mamba_hit_80 = h.cpu_hit(producer, 1, 80)

            followup = h.make_request(
                f"grid-follow-{label}",
                [*producer.all_token_ids, base_tok + 500, base_tok + 501],
                max_tokens=1,
            )
            _, gpu_hit, _ = h.scheduler.kv_cache_manager.get_computed_blocks(followup)
            reset_ok = h.scheduler.reset_prefix_cache(reset_connector=False)
            h.scheduler.add_request(followup)
            out = h.scheduler.schedule()
            ext_cached = (
                followup.prefill_stats.num_external_cached_tokens
                if followup.prefill_stats is not None
                else None
            )
            details[label] = {
                "sched_block_size": h.sched_block_size,
                "hash_block_size": h.hash_block_size,
                "fin": fin,
                "drained_cleanly": drained_cleanly,
                "gpu_hit": gpu_hit,
                "mamba_hits": {
                    "32": mamba_hit_32,
                    "48": mamba_hit_48,
                    "64": mamba_hit_64,
                    "80": mamba_hit_80,
                },
                "ext_cached": ext_cached,
            }
            return (
                h.sched_block_size == 32
                and h.hash_block_size == 16
                and fin["finished"]
                and fin["num_computed_tokens"] == 84
                and drained_cleanly
                and gpu_hit == 64
                and reset_ok
                and mamba_hit_32
                and not mamba_hit_48
                and mamba_hit_64
                and not mamba_hit_80
                and ext_cached == 64
            )
        finally:
            h.shutdown()

    mismatched_ok = _run_grid_case(
        "attn32_mamba16_dcp1", attn_bs=32, mamba_bs=16, dcp=1
    )
    dcp2_ok = _run_grid_case(
        "attn16_mamba16_dcp2", attn_bs=16, mamba_bs=16, dcp=2
    )

    # Sub-case C: last common boundary still inside prompt -> no decode checkpoint stored.
    h3 = MambaOffloadHarness(
        tmp_dir, attn_block_size=16, mamba_block_size=16, offload_prompt_only=False
    )
    try:
        base_tok = rng.randint(10, 300)
        # prompt=52, max_tokens=10 -> computed=61 -> round_down(61, 16)=48 <= 52.
        prod = h3.make_request(
            "inside-prompt", [base_tok + i for i in range(52)], max_tokens=10
        )
        fin = h3.finish_producer(prod, tok_base=base_tok + 100)
        # On the finish drain step, check that NO group-1 (Mamba) store job is emitted.
        finish_out = h3.scheduler.schedule()
        finish_meta = finish_out.kv_connector_metadata
        assert isinstance(finish_meta, OffloadingConnectorMetadata)
        mamba_finish_jobs = [
            jid
            for jid, job in finish_meta.store_jobs.items()
            if isinstance(job.src_spec, GPULoadStoreSpec)
            and job.src_spec.group_sizes
            and len(job.src_spec.group_sizes) > 1
            and job.src_spec.group_sizes[1] > 0
        ]
        h3.report_jobs(finish_out, set(finish_meta.store_jobs))
        h3.drain_idle_stores()
        boundary_inside_prompt_ok = (
            fin["finished"]
            and fin["num_computed_tokens"] == 61
            and len(mamba_finish_jobs) == 0
            and h3.cpu_hit(prod, 1, 48)
        )
        details["boundary_inside_prompt"] = {
            "fin": fin,
            "mamba_finish_jobs": mamba_finish_jobs,
            "mamba_hit_48": h3.cpu_hit(prod, 1, 48),
        }
    finally:
        h3.shutdown()

    return {
        "mismatched_attn32_mamba16_ok": mismatched_ok,
        "dcp2_attn16_mamba16_ok": dcp2_ok,
        "boundary_inside_prompt_skipped_ok": boundary_inside_prompt_ok,
        "details": details,
    }


# ---------------------------------------------------------------------------
# Suite 3: Deferred-fence flush on same-step & cross-step physical block reuse
# ---------------------------------------------------------------------------


def _run_deferred_fence_reuse(
    tmp_dir: Path, rng: random.Random
) -> dict[str, Any]:
    results: dict[str, Any] = {}
    details: dict[str, Any] = {}

    for reuse_in_store_step in (True, False):
        label = "same_step" if reuse_in_store_step else "cross_step"
        h = MambaOffloadHarness(
            tmp_dir,
            attn_block_size=16,
            mamba_block_size=16,
            num_gpu_blocks=12,
            offload_prompt_only=False,
        )
        try:
            base_tok = rng.randint(10, 200)
            producer = h.make_request(
                f"prod-{label}",
                [base_tok + i for i in range(52)],
                max_tokens=56,
            )
            fin = h.finish_producer(producer, tok_base=base_tok + 100)
            pool = h.scheduler.kv_cache_manager.block_pool
            free_after_finish = pool.get_num_free_blocks()
            block_hash = producer.block_hashes[5]  # boundary 96
            sources = pool.get_cached_block(block_hash, [1])
            assert sources is not None and len(sources) == 1
            source = sources[0]
            source_ref_cnt_after_finish = source.ref_cnt
            key = make_offload_key(block_hash, 1)

            checkpoint_job = None
            not_spurious_flush = True
            if not reuse_in_store_step:
                store_step = h.scheduler.schedule()
                store_meta = store_step.kv_connector_metadata
                assert isinstance(store_meta, OffloadingConnectorMetadata)
                matching = [
                    jid
                    for jid, job in store_meta.store_jobs.items()
                    if isinstance(job.src_spec, GPULoadStoreSpec)
                    and source.block_id in job.src_spec.block_ids.tolist()
                    and job.src_spec.group_sizes
                    and len(job.src_spec.group_sizes) > 1
                    and job.src_spec.group_sizes[1] > 0
                ]
                if len(matching) == 1:
                    checkpoint_job = matching[0]
                    not_spurious_flush = checkpoint_job not in (
                        store_meta.jobs_to_flush or ()
                    )
                # Leave checkpoint_job in flight (do not report completed).
                h.report_jobs(store_step, set())

            consumer = h.make_request(
                f"cons-{label}",
                [base_tok + 300 + i for i in range(161)],
                max_tokens=1,
            )
            h.scheduler.add_request(consumer)
            reuse_step = h.scheduler.schedule()
            reallocated = (
                len(reuse_step.scheduled_new_reqs) == 1
                and reuse_step.scheduled_new_reqs[0].req_id == consumer.request_id
                and source.block_id
                in chain.from_iterable(reuse_step.scheduled_new_reqs[0].block_ids)
            )
            meta = reuse_step.kv_connector_metadata
            assert isinstance(meta, OffloadingConnectorMetadata)
            if reuse_in_store_step:
                matching = [
                    jid
                    for jid, job in meta.store_jobs.items()
                    if isinstance(job.src_spec, GPULoadStoreSpec)
                    and source.block_id in job.src_spec.block_ids.tolist()
                    and job.src_spec.group_sizes
                    and len(job.src_spec.group_sizes) > 1
                    and job.src_spec.group_sizes[1] > 0
                    and job.req_id == producer.request_id
                ]
                if len(matching) == 1:
                    checkpoint_job = matching[0]

            flushed_on_reuse = (
                checkpoint_job is not None
                and checkpoint_job in (meta.jobs_to_flush or ())
            )
            pending_before_complete = (
                h.manager.lookup(key, ReqContext(req_id="probe"))
                is LookupResult.HIT_PENDING
            )
            complete_ids = set(meta.store_jobs)
            if checkpoint_job is not None:
                complete_ids.add(checkpoint_job)
            h.scheduler.update_from_output(
                reuse_step,
                _make_mro(
                    [consumer],
                    completed_stores=dict.fromkeys(complete_ids, h.world_size),
                ),
            )
            hit_after_complete = (
                h.manager.lookup(key, ReqContext(req_id="probe")) is LookupResult.HIT
            )

            results[f"{label}_reuse_fenced_ok"] = (
                fin["finished"]
                and free_after_finish == 11
                and source_ref_cnt_after_finish == 0
                and reallocated
                and not_spurious_flush
                and flushed_on_reuse
                and pending_before_complete
                and hit_after_complete
            )
            details[label] = {
                "free_after_finish": free_after_finish,
                "source_block_id": source.block_id,
                "source_ref_cnt_after_finish": source_ref_cnt_after_finish,
                "source_ref_cnt_after_reuse": source.ref_cnt,
                "reallocated": reallocated,
                "checkpoint_job": checkpoint_job,
                "not_spurious_flush": not_spurious_flush,
                "flushed_on_reuse": flushed_on_reuse,
                "pending_before_complete": pending_before_complete,
                "hit_after_complete": hit_after_complete,
                "jobs_to_flush": sorted(meta.jobs_to_flush or ()),
            }
        finally:
            h.shutdown()

    results["details"] = details
    return results


# ---------------------------------------------------------------------------
# Suite 4: Connector cache reset flushes pending decode checkpoint store
# ---------------------------------------------------------------------------


def _run_connector_reset_flushes_store(
    tmp_dir: Path, rng: random.Random
) -> dict[str, Any]:
    h = MambaOffloadHarness(
        tmp_dir, attn_block_size=16, mamba_block_size=16, offload_prompt_only=False
    )
    try:
        base_tok = rng.randint(10, 250)
        producer = h.make_request(
            "prod-reset",
            [base_tok + i for i in range(52)],
            max_tokens=56,
        )
        fin = h.finish_producer(producer, tok_base=base_tok + 100)
        block_hash = producer.block_hashes[5]
        pool = h.scheduler.kv_cache_manager.block_pool
        sources = pool.get_cached_block(block_hash, [1])
        assert sources is not None and len(sources) == 1
        source = sources[0]
        gpu_reset_ok = h.scheduler.reset_prefix_cache(reset_connector=False)

        key = make_offload_key(block_hash, 1)
        out1 = h.scheduler.schedule()
        meta1 = out1.kv_connector_metadata
        assert isinstance(meta1, OffloadingConnectorMetadata)
        matching = [
            jid
            for jid, job in meta1.store_jobs.items()
            if isinstance(job.src_spec, GPULoadStoreSpec)
            and source.block_id in job.src_spec.block_ids.tolist()
            and job.src_spec.group_sizes
            and len(job.src_spec.group_sizes) > 1
            and job.src_spec.group_sizes[1] > 0
        ]
        job_id = matching[0] if len(matching) == 1 else None
        pending_before_reset = (
            h.manager.lookup(key, ReqContext(req_id="probe"))
            is LookupResult.HIT_PENDING
        )
        other_jobs = set(meta1.store_jobs) - ({job_id} if job_id is not None else set())
        h.report_jobs(out1, other_jobs)

        conn_reset_ok = h.scheduler.reset_connector_cache()
        out2 = h.scheduler.schedule()
        meta2 = out2.kv_connector_metadata
        assert isinstance(meta2, OffloadingConnectorMetadata)
        flushed_on_reset = job_id is not None and job_id in (meta2.jobs_to_flush or ())
        if job_id is not None:
            h.report_jobs(out2, {job_id})
        miss_after_flush = (
            h.manager.lookup(key, ReqContext(req_id="probe")) is LookupResult.MISS
        )
        no_lingering_requests = not h.scheduler.has_requests()

        return {
            "reset_flushes_pending_checkpoint_ok": (
                fin["finished"]
                and gpu_reset_ok
                and job_id is not None
                and pending_before_reset
                and conn_reset_ok
                and flushed_on_reset
                and miss_after_flush
                and no_lingering_requests
            ),
            "details": {
                "job_id": job_id,
                "pending_before_reset": pending_before_reset,
                "conn_reset_ok": conn_reset_ok,
                "flushed_on_reset": flushed_on_reset,
                "miss_after_flush": miss_after_flush,
                "no_lingering_requests": no_lingering_requests,
            },
        }
    finally:
        h.shutdown()


# ---------------------------------------------------------------------------
# Suite 5: Async scheduling EOS stop with in-flight decode tokens
# ---------------------------------------------------------------------------


def _run_async_in_flight_stop(
    tmp_dir: Path, rng: random.Random
) -> dict[str, Any]:
    details: dict[str, Any] = {}

    def _run_async_case(
        label: str, *, stop_at_computed: int
    ) -> tuple[bool, dict[str, Any]]:
        h = MambaOffloadHarness(
            tmp_dir,
            attn_block_size=16,
            mamba_block_size=16,
            async_scheduling=True,
            offload_prompt_only=False,
        )
        try:
            base_tok = rng.randint(10, 250)
            producer = h.make_request(
                f"async-{label}",
                [base_tok + i for i in range(52)],
                max_tokens=64,
            )
            h.scheduler.add_request(producer)
            for _ in range(80):
                out = h.scheduler.schedule()
                meta = out.kv_connector_metadata
                assert isinstance(meta, OffloadingConnectorMetadata)
                tok = 10 + ((base_tok + 100 + producer.num_tokens) % 800)
                h.scheduler.update_from_output(
                    out,
                    _make_mro(
                        [producer],
                        token_id=tok,
                        completed_stores=dict.fromkeys(meta.store_jobs, h.world_size),
                    ),
                )
                if producer.num_computed_tokens == stop_at_computed:
                    break

            pre_state = (producer.num_computed_tokens, producer.num_in_flight_tokens)
            stop_step = h.scheduler.schedule()
            later_step = h.scheduler.schedule()
            h.scheduler.update_from_output(
                stop_step,
                _make_mro(
                    [producer],
                    use_eos=True,
                    completed_stores=dict.fromkeys(
                        stop_step.kv_connector_metadata.store_jobs, h.world_size
                    ),
                ),
            )
            post_eos_state = (
                producer.status.name,
                producer.num_computed_tokens,
                producer.num_in_flight_tokens,
                len(producer.block_hashes),
            )
            h.report_jobs(
                later_step, set(later_step.kv_connector_metadata.store_jobs)
            )
            finish_step = h.scheduler.schedule()
            h.report_jobs(
                finish_step, set(finish_step.kv_connector_metadata.store_jobs)
            )
            h.drain_idle_stores()

            hits = {
                "48": h.cpu_hit(producer, 1, 48),
                "80": h.cpu_hit(producer, 1, 80),
                "96": h.cpu_hit(producer, 1, 96) if len(producer.block_hashes) >= 6 else False,
            }
            info = {
                "pre_state": pre_state,
                "post_eos_state": post_eos_state,
                "no_requests": not h.scheduler.has_requests(),
                "hits": hits,
            }
            return True, info
        finally:
            h.shutdown()

    # Case A: stop_at_computed=107 -> stop_step=108, later_step=109, EOS ->
    # confirmed = 109 - 1 = 108 -> boundary 96 IS stored!
    _, info_a = _run_async_case("confirmed_96", stop_at_computed=107)
    confirmed_96_ok = (
        info_a["pre_state"] == (107, 0)
        and info_a["post_eos_state"][0] == "FINISHED_STOPPED"
        and info_a["post_eos_state"][2] == 1
        and info_a["no_requests"]
        and info_a["hits"]["48"]
        and info_a["hits"]["96"]
    )
    details["confirmed_96"] = info_a

    # Case B: stop_at_computed=94 -> stop_step=95, later_step=96, EOS ->
    # num_computed=96, in_flight=1, confirmed=95 -> boundary 80 IS stored, 96 MUST NOT be stored!
    _, info_b = _run_async_case("unconfirmed_96", stop_at_computed=94)
    unconfirmed_96_not_stored_ok = (
        info_b["pre_state"] == (94, 0)
        and info_b["post_eos_state"][0] == "FINISHED_STOPPED"
        and info_b["post_eos_state"][1] == 96
        and info_b["post_eos_state"][2] == 1
        and info_b["post_eos_state"][3] == 6
        and info_b["no_requests"]
        and info_b["hits"]["48"]
        and info_b["hits"]["80"]
        and not info_b["hits"]["96"]
    )
    details["unconfirmed_96"] = info_b

    return {
        "confirmed_boundary_stored_with_inflight_ok": confirmed_96_ok,
        "unconfirmed_boundary_not_stored_with_inflight_ok": unconfirmed_96_not_stored_ok,
        "details": details,
    }


# ---------------------------------------------------------------------------
# Suite 6: Eligibility & guardrail filters (aborted, preempted, resumable,
#          non-zero/None retention, speculative decoding, EOS normal finish)
# ---------------------------------------------------------------------------


def _run_eligibility_and_guardrails(
    tmp_dir: Path, rng: random.Random
) -> dict[str, Any]:
    details: dict[str, Any] = {}
    base_tok = rng.randint(10, 200)

    # A. Aborted request must NOT store decode checkpoint at 96.
    h_abort = MambaOffloadHarness(tmp_dir, offload_prompt_only=False)
    try:
        prod = h_abort.make_request(
            "prod-abort", [base_tok + i for i in range(52)], max_tokens=64
        )
        h_abort.scheduler.add_request(prod)
        for _ in range(70):
            out = h_abort.scheduler.schedule()
            meta = out.kv_connector_metadata
            assert isinstance(meta, OffloadingConnectorMetadata)
            h_abort.scheduler.update_from_output(
                out,
                _make_mro(
                    [prod],
                    token_id=10 + ((base_tok + 100 + prod.num_tokens) % 800),
                    completed_stores=dict.fromkeys(meta.store_jobs, h_abort.world_size),
                ),
            )
            if prod.num_computed_tokens == 107:
                break
        h_abort.scheduler.finish_requests([prod.request_id], RequestStatus.FINISHED_ABORTED)
        h_abort.drain_idle_stores()
        aborted_not_stored = (
            prod.status == RequestStatus.FINISHED_ABORTED
            and h_abort.cpu_hit(prod, 1, 48)
            and not h_abort.cpu_hit(prod, 1, 96)
        )
        details["aborted"] = {
            "status": prod.status.name,
            "computed": prod.num_computed_tokens,
            "hit_48": h_abort.cpu_hit(prod, 1, 48),
            "hit_96": h_abort.cpu_hit(prod, 1, 96),
        }
    finally:
        h_abort.shutdown()

    # B. Preempted-then-finished request (num_preemptions > 0) must NOT store decode checkpoint.
    h_pre = MambaOffloadHarness(tmp_dir, offload_prompt_only=False)
    try:
        prod = h_pre.make_request(
            "prod-preempt", [base_tok + 10 + i for i in range(52)], max_tokens=56
        )
        h_pre.scheduler.add_request(prod)
        free_q = h_pre.scheduler.kv_cache_manager.block_pool.free_block_queue
        preempted_once = False
        for _ in range(120):
            if not preempted_once and prod.num_computed_tokens == 80:
                saved_free = free_q.num_free_blocks
                free_q.num_free_blocks = 0
                out = h_pre.scheduler.schedule()
                meta = out.kv_connector_metadata
                assert isinstance(meta, OffloadingConnectorMetadata)
                running_list = (
                    [prod] if prod.request_id in out.num_scheduled_tokens else []
                )
                h_pre.scheduler.update_from_output(
                    out,
                    _make_mro(
                        running_list,
                        token_id=10 + ((base_tok + 150 + prod.num_tokens) % 800),
                        completed_stores=dict.fromkeys(
                            meta.store_jobs, h_pre.world_size
                        ),
                    ),
                )
                free_q.num_free_blocks = saved_free
                preempted_once = prod.num_preemptions > 0
                continue
            out = h_pre.scheduler.schedule()
            meta = out.kv_connector_metadata
            assert isinstance(meta, OffloadingConnectorMetadata)
            running_list = [prod] if prod.request_id in out.num_scheduled_tokens else []
            done_jobs = dict.fromkeys(
                (*meta.store_jobs, *meta.load_jobs), h_pre.world_size
            )
            fin_recv = {
                job.req_id for job in meta.load_jobs.values() if not job.sync
            }
            h_pre.scheduler.update_from_output(
                out,
                _make_mro(
                    running_list,
                    token_id=10 + ((base_tok + 150 + prod.num_tokens) % 800),
                    finished_recving=fin_recv or None,
                    completed_stores=done_jobs,
                ),
            )
            if prod.is_finished():
                break
        h_pre.drain_idle_stores()
        preempted_not_stored = (
            prod.is_finished()
            and prod.num_preemptions >= 1
            and prod.num_computed_tokens == 107
            and not h_pre.cpu_hit(prod, 1, 96)
        )
        details["preempted"] = {
            "finished": prod.is_finished(),
            "num_preemptions": prod.num_preemptions,
            "computed": prod.num_computed_tokens,
            "hit_96": h_pre.cpu_hit(prod, 1, 96),
        }
    finally:
        h_pre.shutdown()

    # C. Resumable request must NOT store finish-time decode checkpoint.
    h_res = MambaOffloadHarness(tmp_dir, offload_prompt_only=False)
    try:
        prod = h_res.make_request(
            "prod-resumable",
            [base_tok + 20 + i for i in range(52)],
            max_tokens=56,
            resumable=True,
        )
        fin = h_res.finish_producer(prod, tok_base=base_tok + 200)
        h_res.drain_idle_stores()
        resumable_not_stored = (
            fin["finished"]
            and prod.resumable
            and prod.num_computed_tokens == 107
            and not h_res.cpu_hit(prod, 1, 96)
        )
        details["resumable"] = {
            "fin": fin,
            "resumable": prod.resumable,
            "hit_96": h_res.cpu_hit(prod, 1, 96),
        }
    finally:
        h_res.shutdown()

    # D. Speculative decoding enabled -> finish-time decode checkpoint disabled.
    h_spec = MambaOffloadHarness(
        tmp_dir,
        offload_prompt_only=False,
        speculative_config=SpeculativeConfig(model="ngram", num_speculative_tokens=1),
    )
    try:
        prod = h_spec.make_request(
            "prod-spec", [base_tok + 30 + i for i in range(52)], max_tokens=56
        )
        fin = h_spec.finish_producer(prod, tok_base=base_tok + 250)
        h_spec.drain_idle_stores()
        spec_not_stored = (
            fin["finished"]
            and prod.num_computed_tokens == 107
            and not h_spec.cpu_hit(prod, 1, 96)
        )
        details["speculative"] = {
            "fin": fin,
            "hit_96": h_spec.cpu_hit(prod, 1, 96),
        }
    finally:
        h_spec.shutdown()

    # E. Normal EOS stop (FINISHED_STOPPED) in sync mode stores decode checkpoint at 96.
    h_eos = MambaOffloadHarness(tmp_dir, offload_prompt_only=False)
    try:
        prod = h_eos.make_request(
            "prod-eos", [base_tok + 40 + i for i in range(52)], max_tokens=80
        )
        fin = h_eos.finish_producer(
            prod, stop_with_eos_at_computed=107, tok_base=base_tok + 300
        )
        h_eos.drain_idle_stores()
        eos_stored = (
            fin["finished"]
            and fin["status"] == "FINISHED_STOPPED"
            and h_eos.cpu_hit(prod, 1, 48)
            and h_eos.cpu_hit(prod, 1, 96)
        )
        details["eos_sync"] = {
            "fin": fin,
            "hit_48": h_eos.cpu_hit(prod, 1, 48),
            "hit_96": h_eos.cpu_hit(prod, 1, 96),
        }
    finally:
        h_eos.shutdown()

    # F. Retention interval None (dense retention) does not store a finish-time
    # decode checkpoint. Under retention_interval=None, MambaManager frees prior
    # decode blocks when advancing past them, so a finish past 96 already has a
    # null slot at 96. To reach the retention_interval == 0 guard, finish
    # exactly on boundary 96 (where block 5 is still non-null) after a filler
    # request (8 attn blocks) saturates all 5 CPU chunks as write-pending on
    # step s-1 (allow_partial=True fills 5/5 chunks) so the dense handoff at
    # step s is dropped, then complete the filler stores so space is evictable
    # on the finish drain step s+1.
    # Chunk size is round_up(max_stage_bytes_per_block=128, mmap.PAGESIZE).
    h_ret = MambaOffloadHarness(
        tmp_dir,
        offload_prompt_only=False,
        retention_interval=None,
        max_num_batched_tokens=256,
        cpu_bytes_to_use=5 * mmap.PAGESIZE,
    )
    try:
        prod = h_ret.make_request(
            "prod-retnone", [base_tok + 50 + i for i in range(52)], max_tokens=45
        )
        h_ret.scheduler.add_request(prod)
        for _ in range(80):
            out = h_ret.scheduler.schedule()
            meta = out.kv_connector_metadata
            assert isinstance(meta, OffloadingConnectorMetadata)
            tok = 10 + ((base_tok + 350 + prod.num_tokens) % 800)
            h_ret.scheduler.update_from_output(
                out,
                _make_mro(
                    [prod],
                    token_id=tok,
                    completed_stores=dict.fromkeys(meta.store_jobs, h_ret.world_size),
                ),
            )
            if prod.num_computed_tokens == 94:
                break

        # Step s-1: prefill filler (128 tokens -> 8 attn + 1 mamba = 9 chunks),
        # leaving all filler store jobs write-pending so step s cannot store.
        filler = h_ret.make_request(
            "filler-retnone",
            [base_tok + 500 + i for i in range(128)],
            max_tokens=10,
        )
        h_ret.scheduler.add_request(filler)
        out_fill = h_ret.scheduler.schedule()
        meta_fill = out_fill.kv_connector_metadata
        assert isinstance(meta_fill, OffloadingConnectorMetadata)
        filler_jobs = set(meta_fill.store_jobs)
        tok_fill = 10 + ((base_tok + 350 + prod.num_tokens) % 800)
        h_ret.scheduler.update_from_output(
            out_fill,
            _make_mro(
                [prod, filler],
                token_id=tok_fill,
                completed_stores={},
            ),
        )

        # Step s: prod advances 95 -> 96 and finishes exactly on boundary 96.
        # All 9 CPU chunks are write-pending, so the dense handoff for 96 is
        # dropped and block 5 remains non-null in request_finished().
        out_96 = h_ret.scheduler.schedule()
        meta_96 = out_96.kv_connector_metadata
        assert isinstance(meta_96, OffloadingConnectorMetadata)
        step_96_mamba_jobs = [
            jid
            for jid, job in meta_96.store_jobs.items()
            if job.req_id == prod.request_id
            and isinstance(job.src_spec, GPULoadStoreSpec)
            and job.src_spec.group_sizes
            and len(job.src_spec.group_sizes) > 1
            and job.src_spec.group_sizes[1] > 0
        ]
        tok_96 = 10 + ((base_tok + 350 + prod.num_tokens) % 800)
        h_ret.scheduler.update_from_output(
            out_96,
            _make_mro(
                [prod, filler],
                token_id=tok_96,
                completed_stores=dict.fromkeys(
                    filler_jobs | set(meta_96.store_jobs), h_ret.world_size
                ),
            ),
        )
        block_5_cached = (
            len(prod.block_hashes) >= 6
            and h_ret.scheduler.kv_cache_manager.block_pool.get_cached_block(
                prod.block_hashes[5], [1]
            )
            is not None
        )
        handoff_96_missed = (
            len(step_96_mamba_jobs) == 0
            and h_ret.cpu_lookup(prod, 1, 96) is LookupResult.MISS
        )
        # Abort filler now that its 9 chunks are completed and evictable; it
        # has 0 unstored attention chunks so it will not compete on step s+1.
        h_ret.scheduler.finish_requests(
            [filler.request_id], RequestStatus.FINISHED_ABORTED
        )

        # Step s+1: finish drain step. Only a buggy implementation ignoring
        # retention_interval == 0 will emit a Mamba finish-time store job here.
        finish_out = h_ret.scheduler.schedule()
        finish_meta = finish_out.kv_connector_metadata
        assert isinstance(finish_meta, OffloadingConnectorMetadata)
        mamba_finish_jobs = [
            jid
            for jid, job in finish_meta.store_jobs.items()
            if isinstance(job.src_spec, GPULoadStoreSpec)
            and job.src_spec.group_sizes
            and len(job.src_spec.group_sizes) > 1
            and job.src_spec.group_sizes[1] > 0
        ]
        h_ret.report_jobs(finish_out, set(finish_meta.store_jobs))
        h_ret.drain_idle_stores()
        hit_96_after = h_ret.cpu_hit(prod, 1, 96)
        retention_none_clean = (
            prod.is_finished()
            and prod.num_computed_tokens == 96
            and len(filler_jobs) > 0
            and block_5_cached
            and handoff_96_missed
            and len(mamba_finish_jobs) == 0
            and not hit_96_after
            and not h_ret.scheduler.has_requests()
        )
        details["retention_none"] = {
            "finished": prod.is_finished(),
            "computed": prod.num_computed_tokens,
            "filler_jobs": len(filler_jobs),
            "filler_computed": filler.num_computed_tokens,
            "block_5_cached": block_5_cached,
            "step_96_mamba_jobs": step_96_mamba_jobs,
            "handoff_96_missed": handoff_96_missed,
            "mamba_finish_jobs": mamba_finish_jobs,
            "hit_96_after": hit_96_after,
            "no_requests": not h_ret.scheduler.has_requests(),
        }
    finally:
        h_ret.shutdown()

    # G. Prefix caching disabled -> finish-time decode checkpoint disabled.
    # Keep mamba_prefix_caching=True so requires_cow_source/supports_handoff
    # remain True and finish at boundary 96 where the active block is non-null.
    h_nopc = MambaOffloadHarness(
        tmp_dir,
        offload_prompt_only=False,
        enable_prefix_caching=False,
        mamba_prefix_caching=True,
    )
    try:
        prod = h_nopc.make_request(
            "prod-nopc", [base_tok + 60 + i for i in range(52)], max_tokens=45
        )
        fin = h_nopc.finish_producer(prod, tok_base=base_tok + 400)
        finish_out = h_nopc.scheduler.schedule()
        finish_meta = finish_out.kv_connector_metadata
        assert isinstance(finish_meta, OffloadingConnectorMetadata)
        mamba_finish_jobs = [
            jid
            for jid, job in finish_meta.store_jobs.items()
            if isinstance(job.src_spec, GPULoadStoreSpec)
            and job.src_spec.group_sizes
            and len(job.src_spec.group_sizes) > 1
            and job.src_spec.group_sizes[1] > 0
        ]
        h_nopc.report_jobs(finish_out, set(finish_meta.store_jobs))
        h_nopc.drain_idle_stores()
        prefix_caching_disabled_not_stored = (
            fin["finished"]
            and fin["num_computed_tokens"] == 96
            and len(mamba_finish_jobs) == 0
            and not h_nopc.cpu_hit(prod, 1, 96)
            and not h_nopc.scheduler.has_requests()
        )
        details["prefix_caching_disabled"] = {
            "fin": fin,
            "mamba_finish_jobs": mamba_finish_jobs,
            "hit_96": h_nopc.cpu_hit(prod, 1, 96),
            "no_requests": not h_nopc.scheduler.has_requests(),
        }
    finally:
        h_nopc.shutdown()

    return {
        "aborted_not_stored_ok": aborted_not_stored,
        "preempted_not_stored_ok": preempted_not_stored,
        "resumable_not_stored_ok": resumable_not_stored,
        "speculative_not_stored_ok": spec_not_stored,
        "eos_sync_stored_ok": eos_stored,
        "retention_none_clean_ok": retention_none_clean,
        "prefix_caching_disabled_not_stored_ok": prefix_caching_disabled_not_stored,
        "details": details,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    payload = json.loads(Path(args.input).read_text(encoding="utf-8"))
    run_nonce = payload["run_nonce"]
    seed = int(payload.get("params", {}).get("seed", 12345))
    rng = random.Random(seed)

    observations: dict[str, Any] = {}
    with tempfile.TemporaryDirectory(prefix="mamba-decode-work-") as td:
        tmp_dir = Path(td)
        runners = [
            (
                "decode_checkpoint_roundtrip_modes",
                lambda: _run_decode_checkpoint_roundtrip_modes(tmp_dir, rng),
            ),
            (
                "common_grid_alignment",
                lambda: _run_common_grid_alignment(tmp_dir, rng),
            ),
            (
                "deferred_fence_reuse",
                lambda: _run_deferred_fence_reuse(tmp_dir, rng),
            ),
            (
                "connector_reset_flushes_store",
                lambda: _run_connector_reset_flushes_store(tmp_dir, rng),
            ),
            (
                "async_in_flight_stop",
                lambda: _run_async_in_flight_stop(tmp_dir, rng),
            ),
            (
                "eligibility_and_guardrails",
                lambda: _run_eligibility_and_guardrails(tmp_dir, rng),
            ),
        ]
        for name, fn in runners:
            try:
                observations[name] = fn()
            except Exception as exc:
                observations[name] = {
                    "_error": f"{type(exc).__name__}: {exc}",
                    "_traceback": traceback.format_exc(),
                }

    out = {"run_nonce": run_nonce, "observations": observations}
    Path(args.output).write_text(
        json.dumps(out, indent=2, sort_keys=True), encoding="utf-8"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
