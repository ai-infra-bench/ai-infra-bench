#!/usr/bin/env python3
"""Unprivileged observation-only worker for vllm-hybrid-mamba-prefix-boundaries.

Exercises candidate vLLM code strictly through base-commit public APIs under
uid=65534 with an isolated Python environment and read-only candidate snapshot.
Never references PR-introduced helper/field/attribute names and never computes
expected values or pass/fail verdicts; emits raw observations JSON only.
"""

from __future__ import annotations

import argparse
import copy
import json
from math import lcm
import os
from pathlib import Path
import sys
import tempfile
import traceback
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock, patch

import torch


EOS_TOKEN_ID = 3
_HASH_INITIALIZED = False


def _ensure_hash_fn() -> None:
    global _HASH_INITIALIZED
    if not _HASH_INITIALIZED:
        from vllm.utils.hashing import sha256
        from vllm.v1.core.kv_cache_utils import init_none_hash

        init_none_hash(sha256)
        _HASH_INITIALIZED = True


def _tiny_opt_model_dir(root: Path) -> str:
    model_dir = root / "tiny-opt"
    model_dir.mkdir(parents=True, exist_ok=True)
    cfg_path = model_dir / "config.json"
    if not cfg_path.exists():
        cfg_path.write_text(
            json.dumps(
                {
                    # GQA config (8 Q heads / 1 KV head) satisfies
                    # ModelConfig.verify_with_parallel_config for tp=dcp in {1,4,8}.
                    "architectures": ["LlamaForCausalLM"],
                    "model_type": "llama",
                    "hidden_size": 512,
                    "intermediate_size": 1024,
                    "num_attention_heads": 8,
                    "num_key_value_heads": 1,
                    "num_hidden_layers": 1,
                    "vocab_size": 65536,
                    "max_position_embeddings": 16384,
                    "torch_dtype": "float32",
                }
            ),
            encoding="utf-8",
        )
    return str(model_dir)


class _EagleSpecStub:
    """Minimal speculative_config stub for EAGLE block-drop scheduler paths."""

    def __init__(self, num_speculative_tokens: int = 3) -> None:
        self.method = "eagle"
        self.num_speculative_tokens = num_speculative_tokens
        self.num_speculative_tokens_per_batch_size = None
        self.disable_eagle_block_drop = False
        self.parallel_drafting = False
        self.draft_model_config = None
        self.target_model_config = None
        self.enable_adaptive_verification = False
        self.disable_padded_drafter_batch = False
        self.draft_sample_method = "probabilistic"
        self.rejection_sample_method = "standard"
        self.use_heterogeneous_vocab = False

    @property
    def max_num_new_slots_for_drafting(self) -> int:
        return 0

    def use_eagle(self) -> bool:
        return True

    def use_eagle_block_drop(self) -> bool:
        return True

    def use_dspark(self) -> bool:
        return False

    def use_dflash(self) -> bool:
        return False

    def uses_draft_model(self) -> bool:
        return False

    def uses_draft_kv_cache(self) -> bool:
        return True

    def uses_dynamic_speculative_decoding(self) -> bool:
        return False

    def uses_extract_hidden_states(self) -> bool:
        return False

    def use_ngram_gpu(self) -> bool:
        return False

    def use_ngram(self) -> bool:
        return False

    def use_gemma4_mtp(self) -> bool:
        return False

    def use_step3p5_mtp(self) -> bool:
        return False

    def use_multi_module_mtp(self) -> bool:
        return False


def _make_vllm_config(
    model_dir: str,
    *,
    block_size: int,
    num_blocks: int,
    prefix_match_unit: int | None,
    use_eagle: bool,
    mamba_cache_mode: str = "align",
    dcp_world_size: int = 1,
    max_model_len: int = 8192,
    max_num_batched_tokens: int = 8192,
    enable_prefix_caching: bool = True,
) -> Any:
    from vllm.config import (
        CacheConfig,
        ModelConfig,
        ParallelConfig,
        SchedulerConfig,
        VllmConfig,
    )

    model_config = ModelConfig(
        model=model_dir,
        dtype="float16",
        seed=42,
        skip_tokenizer_init=True,
    )
    scheduler_config = SchedulerConfig(
        max_num_seqs=16,
        max_num_batched_tokens=max_num_batched_tokens,
        max_model_len=max_model_len,
        enable_chunked_prefill=True,
        async_scheduling=False,
        is_encoder_decoder=model_config.is_encoder_decoder,
    )
    cache_config = CacheConfig(
        block_size=block_size,
        gpu_memory_utilization=0.9,
        cache_dtype="auto",
        enable_prefix_caching=enable_prefix_caching,
        mamba_cache_mode=mamba_cache_mode,
        prefix_match_unit=prefix_match_unit,
    )
    cache_config.num_gpu_blocks = num_blocks
    parallel_config = ParallelConfig(
        pipeline_parallel_size=1,
        tensor_parallel_size=max(1, dcp_world_size),
        decode_context_parallel_size=dcp_world_size,
    )
    with patch("vllm.triton_utils.HAS_TRITON", True):
        vllm_config = VllmConfig(
            scheduler_config=scheduler_config,
            model_config=model_config,
            cache_config=cache_config,
            parallel_config=parallel_config,
        )
    if use_eagle:
        vllm_config.speculative_config = _EagleSpecStub()
    return vllm_config


def _make_hybrid_groups(
    *,
    full_block_size: int,
    mamba_block_size: int,
    swa_block_size: int | None = None,
    swa_window: int | None = None,
    checkpoint_blocks: int = 0,
    checkpoint_alignment: int | None = None,
    num_speculative_blocks: int = 0,
    include_scratch: bool = False,
) -> list[Any]:
    from vllm.v1.kv_cache_interface import (
        FullAttentionSpec,
        KVCacheGroupSpec,
        KpoolTailSpec,
        MambaSpec,
        SlidingWindowSpec,
    )

    if checkpoint_blocks > 0 and checkpoint_alignment is None:
        checkpoint_alignment = 16

    groups = [
        KVCacheGroupSpec(
            ["full"],
            FullAttentionSpec(
                block_size=full_block_size,
                num_kv_heads=1,
                head_size=1,
                dtype=torch.float32,
            ),
        ),
        KVCacheGroupSpec(
            ["mamba"],
            MambaSpec(
                block_size=mamba_block_size,
                shapes=((1, 1),),
                dtypes=(torch.float32,),
                mamba_cache_mode="align",
                num_speculative_blocks=num_speculative_blocks,
                num_prefill_checkpoint_blocks=checkpoint_blocks,
                prefill_checkpoint_alignment=checkpoint_alignment,
            ),
        ),
    ]
    if swa_block_size is not None:
        win = swa_window if swa_window is not None else swa_block_size
        groups.append(
            KVCacheGroupSpec(
                ["swa"],
                SlidingWindowSpec(
                    block_size=swa_block_size,
                    num_kv_heads=1,
                    head_size=1,
                    dtype=torch.float32,
                    sliding_window=win,
                ),
            )
        )
    if include_scratch:
        groups.append(
            KVCacheGroupSpec(
                ["scratch"],
                KpoolTailSpec(
                    block_size=full_block_size,
                    num_kv_heads=1,
                    head_size=1,
                    dtype=torch.float32,
                    sliding_window=full_block_size,
                ),
            )
        )
    return groups


def _make_kv_cache_config(
    groups: list[Any],
    *,
    num_blocks: int = 128,
    retention_interval: int | None = None,
) -> Any:
    from vllm.v1.kv_cache_interface import KVCacheConfig

    return KVCacheConfig(
        num_blocks=num_blocks,
        kv_cache_tensors=[],
        kv_cache_groups=groups,
        prefix_cache_retention_interval=retention_interval,
    )


def _make_request(
    request_id: str,
    prompt_token_ids: list[int],
    hash_block_size: int,
    *,
    max_tokens: int = 1,
) -> Any:
    from vllm.sampling_params import SamplingParams
    from vllm.utils.hashing import sha256
    from vllm.v1.core.kv_cache_utils import get_request_block_hasher
    from vllm.v1.request import Request

    _ensure_hash_fn()
    sp = SamplingParams(max_tokens=max_tokens)
    sp.update_from_generation_config({}, eos_token_id=EOS_TOKEN_ID)
    return Request(
        request_id=request_id,
        prompt_token_ids=list(prompt_token_ids),
        sampling_params=sp,
        pooling_params=None,
        block_hasher=get_request_block_hasher(hash_block_size, sha256),
    )


def _make_scheduler(
    model_dir: str,
    groups: list[Any],
    *,
    cache_block_size: int,
    hash_block_size: int,
    dcp_world_size: int = 1,
    use_eagle: bool = False,
    num_blocks: int = 256,
    retention_interval: int | None = None,
    max_model_len: int = 8192,
    max_num_batched_tokens: int = 8192,
) -> tuple[Any, Any, Any]:
    from vllm.v1.core.kv_cache_utils import resolve_dcp_kv_block_size
    from vllm.v1.core.sched.scheduler import Scheduler
    from vllm.v1.structured_output import StructuredOutputManager

    _ensure_hash_fn()
    sched_bs = lcm(
        *(resolve_dcp_kv_block_size(g.kv_cache_spec, dcp_world_size) for g in groups)
    )
    kv_cfg = _make_kv_cache_config(
        groups, num_blocks=num_blocks, retention_interval=retention_interval
    )
    vllm_cfg = _make_vllm_config(
        model_dir,
        block_size=cache_block_size,
        num_blocks=num_blocks,
        prefix_match_unit=hash_block_size,
        use_eagle=use_eagle,
        dcp_world_size=dcp_world_size,
        max_model_len=max_model_len,
        max_num_batched_tokens=max_num_batched_tokens,
    )
    sched = Scheduler(
        vllm_config=vllm_cfg,
        kv_cache_config=kv_cfg,
        structured_output_manager=StructuredOutputManager(vllm_cfg),
        block_size=sched_bs,
        hash_block_size=hash_block_size,
    )
    return sched, kv_cfg, vllm_cfg


def _run_prefill_via_scheduler(sched: Any, req: Any) -> dict[str, Any]:
    from vllm.v1.outputs import ModelRunnerOutput

    sched.add_request(req)
    chunks: list[int] = []
    initial_hit: int | None = None
    safety = 0
    while safety < 64:
        safety += 1
        out = sched.schedule()
        scheduled = out.num_scheduled_tokens.get(req.request_id, 0)
        if initial_hit is None:
            for nr in out.scheduled_new_reqs:
                if nr.req_id == req.request_id:
                    initial_hit = nr.num_computed_tokens
                    break
        if scheduled <= 0:
            break
        chunks.append(scheduled)
        done = req.num_computed_tokens >= req.num_tokens
        mro = ModelRunnerOutput(
            req_ids=[req.request_id],
            req_id_to_index={req.request_id: 0},
            sampled_token_ids=[[EOS_TOKEN_ID] if done else []],
        )
        sched.update_from_output(out, mro)
        if done or req.is_finished():
            break
    if not req.is_finished():
        from vllm.v1.request import RequestStatus

        sched.finish_requests([req.request_id], finished_status=RequestStatus.FINISHED_ABORTED)
    sched.kv_cache_manager.new_step_starts()
    return {
        "initial_hit": 0 if initial_hit is None else initial_hit,
        "chunks": chunks,
    }


def _cached_positions(
    pool: Any,
    block_hashes: list[Any],
    hash_bs: int,
    group_id: int,
) -> list[int]:
    out: list[int] = []
    for idx, bh in enumerate(block_hashes):
        if pool.get_cached_block(bh, [group_id]) is not None:
            out.append((idx + 1) * hash_bs)
    return out


def case_eagle_resend_and_proof_scan(p: dict[str, Any], model_dir: str) -> dict[str, Any]:
    results: list[dict[str, Any]] = []
    for sc in p["subcases"]:
        groups = _make_hybrid_groups(
            full_block_size=sc["full_bs"],
            mamba_block_size=sc["mamba_bs"],
            checkpoint_blocks=sc["checkpoint_blocks"],
            checkpoint_alignment=sc["checkpoint_alignment"],
            num_speculative_blocks=4 if sc["use_eagle"] else 0,
        )
        sched, _kv_cfg, _vllm_cfg = _make_scheduler(
            model_dir,
            groups,
            cache_block_size=sc["mamba_bs"],
            hash_block_size=sc["hash_bs"],
            use_eagle=sc["use_eagle"],
            num_blocks=256,
        )
        tokens = sc["prompt_tokens"]
        ext = sc["extension_tokens"]
        prod_req = _make_request(sc["prod_id"], tokens, sc["hash_bs"], max_tokens=1)
        prod_res = _run_prefill_via_scheduler(sched, prod_req)

        pool = sched.kv_cache_manager.block_pool
        cached_fa_after_prod = _cached_positions(pool, prod_req.block_hashes, sc["hash_bs"], 0)
        cached_mamba_after_prod = _cached_positions(pool, prod_req.block_hashes, sc["hash_bs"], 1)

        # Resend exact prompt through real Scheduler.
        resend_req = _make_request(sc["resend_id"], tokens, sc["hash_bs"], max_tokens=1)
        _, resend_hit, _ = sched.kv_cache_manager.get_computed_blocks(resend_req)

        # Sibling extension prompt sharing the full original prompt prefix.
        ext_req = _make_request(sc["ext_id"], tokens + ext, sc["hash_bs"], max_tokens=1)
        _, ext_hit, _ = sched.kv_cache_manager.get_computed_blocks(ext_req)

        results.append(
            {
                "label": sc["label"],
                "prod_chunks": prod_res["chunks"],
                "resend_hit": resend_hit,
                "ext_hit": ext_hit,
                "cached_fa_positions": cached_fa_after_prod,
                "cached_mamba_positions": cached_mamba_after_prod,
            }
        )
    return {"subcases": results}


def case_per_group_eagle_proof_scan(p: dict[str, Any], model_dir: str) -> dict[str, Any]:
    results: list[dict[str, Any]] = []
    for sc in p["subcases"]:
        groups = _make_hybrid_groups(
            full_block_size=sc["full_bs"],
            mamba_block_size=sc["mamba_bs"],
            swa_block_size=sc.get("swa_bs"),
            swa_window=sc.get("swa_bs"),
            checkpoint_blocks=sc["checkpoint_blocks"],
            checkpoint_alignment=sc["checkpoint_alignment"],
            num_speculative_blocks=4 if sc["use_eagle"] else 0,
        )
        sched, _kv_cfg, _vllm_cfg = _make_scheduler(
            model_dir,
            groups,
            cache_block_size=sc["mamba_bs"],
            hash_block_size=sc["hash_bs"],
            use_eagle=sc["use_eagle"],
            num_blocks=256,
        )
        tokens = sc["prompt_tokens"]
        prod_req = _make_request(sc["prod_id"], tokens, sc["hash_bs"], max_tokens=1)
        _run_prefill_via_scheduler(sched, prod_req)

        replay_req = _make_request(sc["replay_id"], tokens, sc["hash_bs"], max_tokens=1)
        coord = sched.kv_cache_manager.coordinator
        _, per_group_hits = coord.find_longest_cache_hit_per_group(
            replay_req.block_hashes, len(tokens) - 1
        )
        _, joint_hit, _ = sched.kv_cache_manager.get_computed_blocks(replay_req)
        results.append(
            {
                "label": sc["label"],
                "enable_partial_hash_hits": coord.enable_partial_hash_hits,
                "per_group_hits": list(per_group_hits),
                "joint_hit": joint_hit,
            }
        )
    return {"subcases": results}


def case_swa_alignment_and_worker_checkpoint_parity(
    p: dict[str, Any], model_dir: str
) -> dict[str, Any]:
    from vllm.model_executor.layers.mamba.checkpoint import (
        MambaPrefillCheckpointBuilder,
    )
    from vllm.v1.attention.backend import CommonAttentionMetadata
    from vllm.v1.engine import core as engine_core_mod
    from vllm.v1.worker import gpu_worker as gpu_worker_mod

    def run_core_to_worker_checkpoint(
        *,
        full_bs: int,
        mamba_bs: int,
        swa_bs: int | None,
        hash_bs: int,
        use_eagle: bool,
        seq_len: int,
        query_len: int,
        skip_init: bool = False,
    ) -> dict[str, Any]:
        groups = _make_hybrid_groups(
            full_block_size=full_bs,
            mamba_block_size=mamba_bs,
            swa_block_size=swa_bs,
            swa_window=swa_bs,
            checkpoint_blocks=1,
            checkpoint_alignment=hash_bs,
        )
        worker_kv_cfg = _make_kv_cache_config(groups, num_blocks=128)
        vllm_cfg = _make_vllm_config(
            model_dir,
            block_size=mamba_bs,
            num_blocks=128,
            prefix_match_unit=hash_bs,
            use_eagle=use_eagle,
        )
        vllm_cfg.compilation_config.compilation_time = 0.0
        vllm_cfg.compilation_config.encoder_compilation_time = 0.0

        # Separate worker config copy simulating multi-process spawn before KV init.
        worker_vllm_cfg = _make_vllm_config(
            model_dir,
            block_size=mamba_bs,
            num_blocks=128,
            prefix_match_unit=hash_bs,
            use_eagle=use_eagle,
        )
        worker_kv_out = [worker_kv_cfg]

        if not skip_init:
            fake_core = object.__new__(engine_core_mod.EngineCore)
            fake_executor = MagicMock()
            specs_map: dict[str, Any] = {
                "full": groups[0].kv_cache_spec,
                "mamba": groups[1].kv_cache_spec,
            }
            if swa_bs is not None:
                specs_map["swa"] = groups[2].kv_cache_spec
            fake_executor.get_kv_cache_specs.return_value = [specs_map]
            fake_executor.get_supported_kv_cache_layouts.return_value = []
            fake_executor.determine_available_memory.return_value = [1 << 30]
            fake_core.model_executor = fake_executor
            fake_layout = SimpleNamespace(name="NHD")
            with (
                patch.object(engine_core_mod, "register_all_kvcache_specs"),
                patch.object(engine_core_mod, "update_kv_cache_capacity"),
                patch.object(
                    engine_core_mod, "resolve_kv_cache_layout", return_value=fake_layout
                ),
                patch.object(
                    engine_core_mod,
                    "get_kv_cache_configs",
                    return_value=worker_kv_out,
                ),
                patch.object(
                    engine_core_mod,
                    "generate_scheduler_kv_cache_config",
                    side_effect=lambda cfgs: copy.deepcopy(cfgs[0]),
                ),
                patch.object(
                    engine_core_mod.envs, "VLLM_ELASTIC_EP_SCALE_UP_LAUNCH", False
                ),
            ):
                sched_kv_cfg = fake_core._initialize_kv_caches(vllm_cfg)

            fake_worker = object.__new__(gpu_worker_mod.Worker)
            fake_worker.vllm_config = worker_vllm_cfg
            fake_worker.cache_config = worker_vllm_cfg.cache_config
            fake_worker.model_runner = MagicMock()
            fake_worker._maybe_get_memory_pool_context = MagicMock(
                return_value=MagicMock(
                    __enter__=lambda s: None, __exit__=lambda s, *a: False
                )
            )
            with (
                patch.object(gpu_worker_mod, "record_kv_cache_layout"),
                patch.object(gpu_worker_mod, "ensure_kv_transfer_initialized"),
                patch.object(
                    gpu_worker_mod, "has_kv_transfer_group", return_value=False
                ),
            ):
                fake_worker.initialize_from_config(worker_kv_out[0])
        else:
            sched_kv_cfg = worker_kv_cfg

        mamba_spec = groups[1].kv_cache_spec
        builder = MambaPrefillCheckpointBuilder(worker_vllm_cfg, mamba_spec)
        num_cols = max(1, (seq_len + mamba_bs - 1) // mamba_bs)
        block_table = torch.arange(1, num_cols + 1, dtype=torch.int32).unsqueeze(0)
        cam = CommonAttentionMetadata(
            query_start_loc=torch.tensor([0, query_len], dtype=torch.int32),
            query_start_loc_cpu=torch.tensor([0, query_len], dtype=torch.int32),
            seq_lens=torch.tensor([seq_len], dtype=torch.int32),
            seq_lens_cpu_upper_bound=torch.tensor([seq_len], dtype=torch.int32),
            num_reqs=1,
            num_actual_tokens=query_len,
            max_query_len=query_len,
            max_seq_len=seq_len,
            block_table_tensor=block_table,
            slot_mapping=torch.zeros(query_len, dtype=torch.int64),
        )
        ckpt_meta = builder.build(cam, request_rows=[0])
        offsets = None if ckpt_meta is None else list(ckpt_meta.offsets)

        # Also check coordinator flag and hit behavior on matching config.
        sched, _kv, _vc = _make_scheduler(
            model_dir,
            groups,
            cache_block_size=mamba_bs,
            hash_block_size=hash_bs,
            use_eagle=use_eagle,
            num_blocks=256,
        )
        return {
            "distinct_sched_worker_kv_cfg": sched_kv_cfg is not worker_kv_out[0],
            "enable_partial_hash_hits": sched.kv_cache_manager.coordinator.enable_partial_hash_hits,
            "offsets": offsets,
        }

    out_cases: list[dict[str, Any]] = []
    for sc in p["checkpoint_cases"]:
        res = run_core_to_worker_checkpoint(
            full_bs=sc["full_bs"],
            mamba_bs=sc["mamba_bs"],
            swa_bs=sc["swa_bs"],
            hash_bs=sc["hash_bs"],
            use_eagle=sc["use_eagle"],
            seq_len=sc["seq_len"],
            query_len=sc["query_len"],
            skip_init=sc.get("skip_init", False),
        )
        res["label"] = sc["label"]
        out_cases.append(res)

    # End-to-end SWA + hybrid Mamba roundtrip via Scheduler.
    swa_rt = p["swa_roundtrip"]
    swa_groups = _make_hybrid_groups(
        full_block_size=swa_rt["full_bs"],
        mamba_block_size=swa_rt["mamba_bs"],
        swa_block_size=swa_rt["swa_bs"],
        swa_window=swa_rt["swa_bs"],
        checkpoint_blocks=1,
        checkpoint_alignment=swa_rt["hash_bs"],
    )
    sched, _kv, _vc = _make_scheduler(
        model_dir,
        swa_groups,
        cache_block_size=swa_rt["mamba_bs"],
        hash_block_size=swa_rt["hash_bs"],
        use_eagle=True,
        num_blocks=256,
    )
    prod = _make_request(swa_rt["prod_id"], swa_rt["prompt_tokens"], swa_rt["hash_bs"])
    _run_prefill_via_scheduler(sched, prod)
    replay = _make_request(
        swa_rt["replay_id"], swa_rt["prompt_tokens"], swa_rt["hash_bs"]
    )
    _, swa_hit, _ = sched.kv_cache_manager.get_computed_blocks(replay)
    return {
        "checkpoint_cases": out_cases,
        "swa_roundtrip": {
            "enable_partial_hash_hits": sched.kv_cache_manager.coordinator.enable_partial_hash_hits,
            "replay_hit": swa_hit,
            "cached_mamba_positions": _cached_positions(
                sched.kv_cache_manager.block_pool,
                prod.block_hashes,
                swa_rt["hash_bs"],
                1,
            ),
        },
    }


def case_dcp_equal_block_size_and_block_pool_safety(
    p: dict[str, Any], model_dir: str
) -> dict[str, Any]:
    from vllm.v1.core.block_pool import BlockPool

    # 1. Direct BlockPool.cache_partial_block safety check when block_size == hash_block_size
    #    and when num_tokens % block_size == 0 without replace_existing_hashes.
    pool_checks: list[dict[str, Any]] = []
    for pc in p["block_pool_cases"]:
        _ensure_hash_fn()
        pool = BlockPool(
            num_gpu_blocks=16,
            enable_caching=True,
            hash_block_size=pc["hash_bs"],
        )
        req = _make_request(pc["req_id"], pc["prompt_tokens"], pc["hash_bs"])
        blk = pool.get_new_blocks(1)[0]
        err = None
        returned_non_none = False
        try:
            h = pool.cache_partial_block(
                request=req,
                block=blk,
                num_tokens=pc["num_tokens"],
                kv_cache_group_id=1,
                block_size=pc["block_size"],
                replace_existing_hashes=False,
            )
            returned_non_none = h is not None
        except Exception as exc:
            err = f"{type(exc).__name__}: {exc}"
        pool_checks.append(
            {
                "label": pc["label"],
                "error": err,
                "returned_non_none": returned_non_none,
            }
        )

    # 2. DCP hybrid Mamba round-trips (including mamba_block_size == hash_block_size).
    dcp_results: list[dict[str, Any]] = []
    for sc in p["dcp_cases"]:
        groups = _make_hybrid_groups(
            full_block_size=sc["full_bs"],
            mamba_block_size=sc["mamba_bs"],
            checkpoint_blocks=sc["checkpoint_blocks"],
            checkpoint_alignment=16 if sc["checkpoint_blocks"] > 0 else None,
            num_speculative_blocks=4 if sc["use_eagle"] else 0,
        )
        sched, _kv, _vc = _make_scheduler(
            model_dir,
            groups,
            cache_block_size=sc["mamba_bs"],
            hash_block_size=sc["hash_bs"],
            dcp_world_size=sc["dcp_world_size"],
            use_eagle=sc["use_eagle"],
            num_blocks=256,
            retention_interval=0,
            max_model_len=max(8192, len(sc["prompt_tokens"]) + 256),
            max_num_batched_tokens=8192,
        )
        kvm = sched.kv_cache_manager
        tokens = sc["prompt_tokens"]
        ext = sc["extension_tokens"]
        producer = _make_request(sc["prod_id"], tokens, sc["hash_bs"])
        err = None
        chunks: list[int] = []
        resend_hit = None
        ext_hit = None
        cached_mamba: list[int] = []
        try:
            while producer.num_computed_tokens < len(tokens):
                scheduled = sched._mamba_block_aligned_split(
                    producer, len(tokens) - producer.num_computed_tokens
                )
                chunks.append(scheduled)
                if scheduled <= 0:
                    raise RuntimeError(f"zero scheduled tokens at {producer.num_computed_tokens}")
                kvm.new_step_starts()
                assert kvm.allocate_slots(producer, scheduled) is not None
                producer.num_computed_tokens += scheduled
            kvm.free(producer)
            kvm.new_step_starts()

            replay = _make_request(sc["resend_id"], tokens, sc["hash_bs"])
            _, resend_hit, _ = kvm.get_computed_blocks(replay)
            ext_req = _make_request(sc["ext_id"], tokens + ext, sc["hash_bs"])
            _, ext_hit, _ = kvm.get_computed_blocks(ext_req)
            cached_mamba = _cached_positions(
                kvm.block_pool, producer.block_hashes, sc["hash_bs"], 1
            )
        except Exception as exc:
            err = f"{type(exc).__name__}: {exc}"

        dcp_results.append(
            {
                "label": sc["label"],
                "enable_partial_hash_hits": kvm.coordinator.enable_partial_hash_hits,
                "error": err,
                "chunks": chunks,
                "resend_hit": resend_hit,
                "ext_hit": ext_hit,
                "cached_mamba_positions": cached_mamba,
            }
        )

    return {"block_pool_cases": pool_checks, "dcp_cases": dcp_results}


def case_retention_transient_checkpoint_protection(
    p: dict[str, Any], model_dir: str
) -> dict[str, Any]:
    out: dict[str, Any] = {}

    # 5A: retention_interval=0, shared_prefix_boundary=96 overwritten by transient checkpoint at 112.
    c5a = p["poison_guard"]
    groups = _make_hybrid_groups(
        full_block_size=c5a["hash_bs"],
        mamba_block_size=c5a["mamba_bs"],
        checkpoint_blocks=1,
        checkpoint_alignment=16,
    )
    sched, _kv, _vc = _make_scheduler(
        model_dir,
        groups,
        cache_block_size=c5a["mamba_bs"],
        hash_block_size=c5a["hash_bs"],
        use_eagle=False,
        num_blocks=128,
        retention_interval=0,
    )
    kvm = sched.kv_cache_manager
    req = _make_request(c5a["prod_id"], c5a["prompt_tokens"], c5a["hash_bs"])
    req.shared_prefix_boundary = c5a["shared_boundary"]
    comp, n_comp, _ = kvm.get_computed_blocks(req)
    alloc_ok = kvm.allocate_slots(req, c5a["chunk1"], n_comp, comp) is not None
    pool = kvm.block_pool
    mamba_cached_5a = _cached_positions(pool, req.block_hashes, c5a["hash_bs"], 1)
    # Subsequent sibling sharing prefix [0..shared_boundary) must not hit poisoned slot.
    sib = _make_request(c5a["sib_id"], c5a["sibling_tokens"], c5a["hash_bs"])
    _, sib_hit, _ = kvm.get_computed_blocks(sib)
    out["poison_guard"] = {
        "alloc_ok": alloc_ok,
        "cached_mamba_positions": mamba_cached_5a,
        "sibling_hit": sib_hit,
    }

    # 5B: retention_interval=0, hash=32, mamba=32, use_eagle=True, chunk1=128 then chunk2=112.
    c5b = p["eagle_zero_retention_chunked"]
    groups_b = _make_hybrid_groups(
        full_block_size=c5b["hash_bs"],
        mamba_block_size=c5b["mamba_bs"],
        checkpoint_blocks=1,
        checkpoint_alignment=16,
    )
    sched_b, _kv, _vc = _make_scheduler(
        model_dir,
        groups_b,
        cache_block_size=c5b["mamba_bs"],
        hash_block_size=c5b["hash_bs"],
        use_eagle=True,
        num_blocks=128,
        retention_interval=0,
    )
    kvm_b = sched_b.kv_cache_manager
    req_b = _make_request(c5b["prod_id"], c5b["prompt_tokens"], c5b["hash_bs"])
    comp_b, n_comp_b, _ = kvm_b.get_computed_blocks(req_b)
    assert kvm_b.allocate_slots(req_b, c5b["chunk1"], n_comp_b, comp_b) is not None
    cached_after_c1 = _cached_positions(
        kvm_b.block_pool, req_b.block_hashes, c5b["hash_bs"], 1
    )
    sib_b = _make_request(c5b["sib_id"], c5b["prompt_tokens"][: c5b["chunk1"]], c5b["hash_bs"])
    _, sib_hit_c1, _ = kvm_b.get_computed_blocks(sib_b)

    req_b.num_computed_tokens = c5b["chunk1"]
    kvm_b.new_step_starts()
    assert kvm_b.allocate_slots(req_b, c5b["chunk2"]) is not None
    cached_after_c2 = _cached_positions(
        kvm_b.block_pool, req_b.block_hashes, c5b["hash_bs"], 1
    )
    kvm_b.free(req_b)
    kvm_b.new_step_starts()
    resend_b = _make_request(c5b["resend_id"], c5b["prompt_tokens"], c5b["hash_bs"])
    _, resend_hit_b, _ = kvm_b.get_computed_blocks(resend_b)
    out["eagle_zero_retention_chunked"] = {
        "cached_after_c1": cached_after_c1,
        "sib_hit_c1": sib_hit_c1,
        "cached_after_c2": cached_after_c2,
        "resend_hit": resend_hit_b,
    }

    # 5C: retention_interval=0, hash=32, mamba=32, use_eagle=True, prompt-end 128.
    c5c = p["eagle_zero_retention_prompt_end"]
    groups_c = _make_hybrid_groups(
        full_block_size=c5c["hash_bs"],
        mamba_block_size=c5c["mamba_bs"],
        checkpoint_blocks=1,
        checkpoint_alignment=16,
    )
    sched_c, _kv, _vc = _make_scheduler(
        model_dir,
        groups_c,
        cache_block_size=c5c["mamba_bs"],
        hash_block_size=c5c["hash_bs"],
        use_eagle=True,
        num_blocks=128,
        retention_interval=0,
    )
    kvm_c = sched_c.kv_cache_manager
    req_c = _make_request(c5c["prod_id"], c5c["prompt_tokens"], c5c["hash_bs"])
    comp_c, n_comp_c, _ = kvm_c.get_computed_blocks(req_c)
    assert kvm_c.allocate_slots(req_c, len(c5c["prompt_tokens"]), n_comp_c, comp_c) is not None
    cached_c = _cached_positions(kvm_c.block_pool, req_c.block_hashes, c5c["hash_bs"], 1)
    kvm_c.free(req_c)
    kvm_c.new_step_starts()
    resend_c = _make_request(c5c["resend_id"], c5c["prompt_tokens"], c5c["hash_bs"])
    _, resend_hit_c, _ = kvm_c.get_computed_blocks(resend_c)
    out["eagle_zero_retention_prompt_end"] = {
        "cached_mamba_positions": cached_c,
        "resend_hit": resend_hit_c,
    }

    # 5D: sparse retention_interval=64 across (hash_bs, use_eagle).
    sparse_out: list[dict[str, Any]] = []
    for sc in p["sparse_retention_cases"]:
        gs = _make_hybrid_groups(
            full_block_size=sc["hash_bs"],
            mamba_block_size=sc["mamba_bs"],
            checkpoint_blocks=1,
            checkpoint_alignment=16,
        )
        sd, _kv, _vc = _make_scheduler(
            model_dir,
            gs,
            cache_block_size=sc["mamba_bs"],
            hash_block_size=sc["hash_bs"],
            use_eagle=sc["use_eagle"],
            num_blocks=128,
            retention_interval=sc["retention_interval"],
        )
        km = sd.kv_cache_manager
        rq = _make_request(sc["prod_id"], sc["prompt_tokens"], sc["hash_bs"])
        cb, ncb, _ = km.get_computed_blocks(rq)
        assert km.allocate_slots(rq, sc["chunk1"], ncb, cb) is not None
        off1 = [pos for _, _, pos in km.take_boundary_state_offloads().get(rq.request_id, [])]
        cached1 = _cached_positions(km.block_pool, rq.block_hashes, sc["hash_bs"], 1)
        rq.num_computed_tokens = sc["chunk1"]
        km.new_step_starts()
        assert km.allocate_slots(rq, sc["chunk2"]) is not None
        off2 = [pos for _, _, pos in km.take_boundary_state_offloads().get(rq.request_id, [])]
        cached2 = _cached_positions(km.block_pool, rq.block_hashes, sc["hash_bs"], 1)
        sparse_out.append(
            {
                "label": sc["label"],
                "offloads_c1": off1,
                "cached_c1": cached1,
                "offloads_c2": off2,
                "cached_c2": cached2,
            }
        )
    out["sparse_retention_cases"] = sparse_out

    # 5E: retention_interval=0, post-prompt resumed chunk (num_tokens > num_prompt_tokens).
    c5e = p["post_prompt_zero_retention"]
    ge = _make_hybrid_groups(
        full_block_size=c5e["hash_bs"],
        mamba_block_size=c5e["mamba_bs"],
        checkpoint_blocks=1,
        checkpoint_alignment=16,
    )
    sde, _kv, _vc = _make_scheduler(
        model_dir,
        ge,
        cache_block_size=c5e["mamba_bs"],
        hash_block_size=c5e["hash_bs"],
        use_eagle=False,
        num_blocks=128,
        retention_interval=0,
    )
    kme = sde.kv_cache_manager
    rqe = _make_request(c5e["prod_id"], c5e["prompt_tokens"], c5e["hash_bs"], max_tokens=256)
    cbe, ncbe, _ = kme.get_computed_blocks(rqe)
    assert kme.allocate_slots(rqe, c5e["chunk1"], ncbe, cbe) is not None
    rqe.num_computed_tokens = c5e["chunk1"]
    rqe.append_output_token_ids(c5e["output_tokens"])
    kme.new_step_starts()
    assert kme.allocate_slots(rqe, c5e["chunk2"]) is not None
    cached_e = _cached_positions(kme.block_pool, rqe.block_hashes, c5e["hash_bs"], 1)
    out["post_prompt_zero_retention"] = {"cached_mamba_positions": cached_e}

    # 5F: retention_interval=0 with SWA disabling partial hash hits (lcm=64).
    c5f = p["swa_zero_retention"]
    gf = _make_hybrid_groups(
        full_block_size=c5f["hash_bs"],
        mamba_block_size=c5f["mamba_bs"],
        swa_block_size=c5f["swa_bs"],
        swa_window=c5f["swa_bs"],
        checkpoint_blocks=1,
        checkpoint_alignment=16,
    )
    sdf, _kv, _vc = _make_scheduler(
        model_dir,
        gf,
        cache_block_size=c5f["mamba_bs"],
        hash_block_size=c5f["hash_bs"],
        use_eagle=True,
        num_blocks=128,
        retention_interval=0,
    )
    kmf = sdf.kv_cache_manager
    rqf = _make_request(c5f["prod_id"], c5f["prompt_tokens"], c5f["hash_bs"])
    cbf, ncbf, _ = kmf.get_computed_blocks(rqf)
    assert kmf.allocate_slots(rqf, len(c5f["prompt_tokens"]), ncbf, cbf) is not None
    cached_f = _cached_positions(kmf.block_pool, rqf.block_hashes, c5f["hash_bs"], 1)
    out["swa_zero_retention"] = {
        "enable_partial_hash_hits": kmf.coordinator.enable_partial_hash_hits,
        "cached_mamba_positions": cached_f,
    }
    return out


def case_non_regression(p: dict[str, Any], model_dir: str) -> dict[str, Any]:
    from vllm.v1.kv_cache_interface import FullAttentionSpec, KVCacheGroupSpec

    # Pure Full-Attention prefix caching
    pf = p["pure_full"]
    pf_groups = [
        KVCacheGroupSpec(
            ["full"],
            FullAttentionSpec(
                block_size=pf["block_size"],
                num_kv_heads=1,
                head_size=1,
                dtype=torch.float32,
            ),
        )
    ]
    pf_sched, _kv, _vc = _make_scheduler(
        model_dir,
        pf_groups,
        cache_block_size=pf["block_size"],
        hash_block_size=pf["block_size"],
        use_eagle=False,
        num_blocks=64,
    )
    pf_prod = _make_request(pf["prod_id"], pf["prompt_tokens"], pf["block_size"])
    _run_prefill_via_scheduler(pf_sched, pf_prod)
    pf_resend = _make_request(pf["resend_id"], pf["prompt_tokens"], pf["block_size"])
    _, pf_hit, _ = pf_sched.kv_cache_manager.get_computed_blocks(pf_resend)

    # Hybrid with opted-out scratch group (KpoolTailSpec) still keeps partial hits.
    sc = p["scratch"]
    sc_groups = _make_hybrid_groups(
        full_block_size=sc["full_bs"],
        mamba_block_size=sc["mamba_bs"],
        include_scratch=True,
    )
    sc_sched, _kv, _vc = _make_scheduler(
        model_dir,
        sc_groups,
        cache_block_size=sc["mamba_bs"],
        hash_block_size=sc["hash_bs"],
        use_eagle=False,
        num_blocks=128,
    )
    sc_prod = _make_request(sc["prod_id"], sc["prompt_tokens"], sc["hash_bs"])
    _run_prefill_via_scheduler(sc_sched, sc_prod)
    sc_resend = _make_request(sc["resend_id"], sc["prompt_tokens"], sc["hash_bs"])
    _, sc_hit, _ = sc_sched.kv_cache_manager.get_computed_blocks(sc_resend)
    return {
        "pure_full_hit": pf_hit,
        "scratch_enable_partial_hash_hits": sc_sched.kv_cache_manager.coordinator.enable_partial_hash_hits,
        "scratch_hit": sc_hit,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()

    payload = json.loads(args.input.read_text(encoding="utf-8"))
    run_nonce = payload["run_nonce"]
    params = payload["params"]

    case_fns = {
        "eagle_resend_and_proof_scan": case_eagle_resend_and_proof_scan,
        "per_group_eagle_proof_scan": case_per_group_eagle_proof_scan,
        "swa_alignment_and_worker_checkpoint_parity": case_swa_alignment_and_worker_checkpoint_parity,
        "dcp_equal_block_size_and_block_pool_safety": case_dcp_equal_block_size_and_block_pool_safety,
        "retention_transient_checkpoint_protection": case_retention_transient_checkpoint_protection,
        "non_regression": case_non_regression,
    }

    cases_out: dict[str, dict[str, Any]] = {}
    with tempfile.TemporaryDirectory(prefix="vllm-opt-") as tmp:
        model_dir = _tiny_opt_model_dir(Path(tmp))
        for name, fn in case_fns.items():
            try:
                data = fn(params[name], model_dir)
                cases_out[name] = {"ok": True, "data": data}
            except Exception as exc:
                cases_out[name] = {
                    "ok": False,
                    "error": f"{type(exc).__name__}: {exc}",
                    "traceback": traceback.format_exc(),
                }

    out_payload = {"run_nonce": run_nonce, "cases": cases_out}
    args.output.write_text(json.dumps(out_payload), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
