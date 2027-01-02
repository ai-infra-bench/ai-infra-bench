#!/usr/bin/env python3
"""Unprivileged observation worker for vllm-multi-connector-piecewise-prefix-loading.

Runs strictly under UID 65534 over O_CLOEXEC framed IPC pipes (`ipc_harness`).
Drives REAL upstream `MultiConnector`, `KVConnectorBase_V1` instrumented child
doubles, `Scheduler`, and `Request` via public interfaces only, returning ONLY
raw structured observations with zero pass/fail booleans.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
import types
from pathlib import Path
from typing import Any

# Ensure staged ipc_harness is importable without altering candidate priority.
_STAGE_DIR = str(Path(__file__).resolve().parent)
if _STAGE_DIR not in sys.path:
    sys.path.insert(0, _STAGE_DIR)

import ipc_harness  # noqa: E402


_PROBE_MOD_NAME = "_m07_range_probe_transport"
_PROBE_CLS_NAME = "RangeProbeTransport"
_PROBE_CONNECTOR_KEY = "RangeProbeTransport"


def _load_vllm_symbols() -> dict[str, Any]:
    import torch
    from vllm.config import (
        AttentionConfig,
        CacheConfig,
        DeviceConfig,
        KVTransferConfig,
        ModelConfig,
        SchedulerConfig,
        VllmConfig,
    )
    from vllm.distributed.kv_transfer.kv_connector.factory import KVConnectorFactory
    from vllm.distributed.kv_transfer.kv_connector.v1.base import (
        KVConnectorBase_V1,
        KVConnectorMetadata,
        KVConnectorRole,
        KVConnectorTransferResults,
        KVLoadRange,
        SupportsHMA,
    )
    from vllm.distributed.kv_transfer.kv_connector.v1.multi_connector import (
        MultiConnector,
        MultiKVConnectorMetadata,
    )
    from vllm.sampling_params import SamplingParams
    from vllm.utils.hashing import sha256
    from vllm.v1.core.kv_cache_manager import KVCacheBlocks
    from vllm.v1.core.kv_cache_utils import get_request_block_hasher, init_none_hash
    from vllm.v1.core.sched.output import SchedulerOutput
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
        MambaSpec,
    )
    from vllm.v1.metrics.cache_hit_source import CacheHitSource
    from vllm.v1.outputs import KVConnectorOutput, ModelRunnerOutput
    from vllm.v1.request import Request, RequestStatus
    from vllm.v1.structured_output import StructuredOutputManager

    init_none_hash(sha256)

    # Register an instrumented KVConnectorBase_V1 double in a synthetic module
    # so KVConnectorFactory resolves it cleanly under `python3 -I -B`.
    if _PROBE_MOD_NAME not in sys.modules:
        mod = types.ModuleType(_PROBE_MOD_NAME)

        class RangeProbeTransport(KVConnectorBase_V1, SupportsHMA):
            def __init__(self, config, role, kv_cache_config):
                super().__init__(config, role, kv_cache_config)
                self.options = config.kv_transfer_config.kv_connector_extra_config
                self.loads: list[Any] = []
                self.lookups: list[int] = []
                self.window_queries: list[int] = []
                self.completions = KVConnectorTransferResults()

            @property
            def supports_load_range(self):
                return bool(self.options.get("range", True))

            @property
            def load_range_alignment(self):
                return self.options.get("alignment")

            def get_num_new_matched_tokens(self, request, num_computed_tokens):
                self.lookups.append(int(num_computed_tokens))
                endpoint = self.options.get("endpoint", 0)
                responses = self.options.get("lookup_responses")
                if responses:
                    endpoint = responses[(len(self.lookups) - 1) % len(responses)]
                if endpoint is None:
                    return None, bool(self.options.get("async", True))
                return max(0, int(endpoint) - int(num_computed_tokens)), bool(
                    self.options.get("async", True)
                )

            def get_loaded_kv_cache_group_ids(self, request):
                return tuple(int(g) for g in self.options.get("groups", [0]))

            def get_loadable_window_group_ids(self, request, end_token):
                self.window_queries.append(int(end_token))
                if "windows" in self.options:
                    return tuple(
                        int(g)
                        for g in self.options["windows"].get(str(int(end_token)), [])
                    )
                if int(end_token) <= int(self.options.get("endpoint", 0)):
                    return tuple(
                        int(g) for g in self.options.get("groups", [0]) if int(g) != 0
                    )
                return ()

            def get_external_cache_hit_sources(self, request, num_external_tokens):
                n = int(num_external_tokens)
                if not n:
                    return {}
                src_name = self.options.get("hit_source", "DISK")
                src = getattr(CacheHitSource, src_name, CacheHitSource.DISK)
                return {src: n}

            def update_state_after_alloc(self, request, blocks, num_external_tokens):
                self.loads.append(int(num_external_tokens))

            def update_state_after_alloc_for_range(self, request, blocks, load_range):
                self.loads.append(load_range)

            def get_transfer_results(self, finished_req_ids):
                return self.completions

            def get_block_ids_with_load_errors(self):
                return {int(b) for b in self.options.get("load_errors", [])}

            def build_connector_meta(self, scheduler_output):
                return KVConnectorMetadata()

            def start_load_kv(self, forward_context, **kwargs):
                pass

            def wait_for_layer_load(self, layer_name):
                pass

            def save_kv_layer(self, layer_name, kv_layer, attn_metadata, **kwargs):
                pass

            def wait_for_save(self):
                pass

            def request_finished_all_groups(self, request, block_ids):
                return False, None

        setattr(mod, _PROBE_CLS_NAME, RangeProbeTransport)
        sys.modules[_PROBE_MOD_NAME] = mod
        KVConnectorFactory.register_connector(
            _PROBE_CONNECTOR_KEY, _PROBE_MOD_NAME, _PROBE_CLS_NAME
        )

    return {
        "torch": torch,
        "AttentionConfig": AttentionConfig,
        "CacheConfig": CacheConfig,
        "DeviceConfig": DeviceConfig,
        "KVTransferConfig": KVTransferConfig,
        "ModelConfig": ModelConfig,
        "SchedulerConfig": SchedulerConfig,
        "VllmConfig": VllmConfig,
        "KVConnectorMetadata": KVConnectorMetadata,
        "KVConnectorRole": KVConnectorRole,
        "KVConnectorTransferResults": KVConnectorTransferResults,
        "KVLoadRange": KVLoadRange,
        "MultiConnector": MultiConnector,
        "MultiKVConnectorMetadata": MultiKVConnectorMetadata,
        "SamplingParams": SamplingParams,
        "sha256": sha256,
        "KVCacheBlocks": KVCacheBlocks,
        "get_request_block_hasher": get_request_block_hasher,
        "SchedulerOutput": SchedulerOutput,
        "Scheduler": Scheduler,
        "FullAttentionManager": FullAttentionManager,
        "MambaManager": MambaManager,
        "SlidingWindowManager": SlidingWindowManager,
        "AttentionSpec": AttentionSpec,
        "KVCacheConfig": KVCacheConfig,
        "KVCacheGroup": KVCacheGroup,
        "KVCacheLayerConfig": KVCacheLayerConfig,
        "MambaSpec": MambaSpec,
        "CacheHitSource": CacheHitSource,
        "KVConnectorOutput": KVConnectorOutput,
        "ModelRunnerOutput": ModelRunnerOutput,
        "Request": Request,
        "RequestStatus": RequestStatus,
        "StructuredOutputManager": StructuredOutputManager,
    }


def _make_tiny_model_dir(root: Path) -> str:
    mdir = root / "tiny-opt"
    mdir.mkdir(parents=True, exist_ok=True)
    cfg = mdir / "config.json"
    if not cfg.exists():
        cfg.write_text(
            json.dumps(
                {
                    "architectures": ["OPTForCausalLM"],
                    "model_type": "opt",
                    "hidden_size": 128,
                    "ffn_dim": 256,
                    "num_attention_heads": 4,
                    "num_hidden_layers": 1,
                    "vocab_size": 32000,
                    "max_position_embeddings": 2048,
                    "word_embed_proj_dim": 128,
                    "do_layer_norm_before": True,
                    "torch_dtype": "float32",
                }
            ),
            encoding="utf-8",
        )
    return str(mdir)


def _ser_load_entry(entry: Any) -> dict[str, Any]:
    if isinstance(entry, int):
        return {"kind": "int", "value": int(entry)}
    return {
        "kind": "range",
        "start_token": int(entry.start_token),
        "end_token": int(entry.end_token),
        "num_tokens": int(entry.num_tokens),
        "window_group_ids": [int(g) for g in entry.window_group_ids],
        "window_end_token": (
            None if entry.window_end_token is None else int(entry.window_end_token)
        ),
    }


def _ser_results(res: Any) -> dict[str, Any]:
    return {
        "finished_sending": sorted(str(x) for x in res.finished_sending),
        "finished_recving": sorted(str(x) for x in res.finished_recving),
        "failed_recving": sorted(str(x) for x in res.failed_recving),
    }


def _ser_hit_sources(sources: dict[Any, int]) -> dict[str, int]:
    return {str(getattr(k, "name", k)): int(v) for k, v in sources.items()}


def _make_group(S: dict[str, Any], names: list[str], layer: Any) -> Any:
    if isinstance(layer, S["KVCacheLayerConfig"]):
        return S["KVCacheGroup"].from_layers(dict.fromkeys(names, layer))
    manager_cls = (
        S["MambaManager"]
        if isinstance(layer, S["MambaSpec"])
        else S["FullAttentionManager"]
    )
    cfg = S["KVCacheLayerConfig"](manager_cls.config(), layer)
    return S["KVCacheGroup"].from_layers(dict.fromkeys(names, cfg))


def _make_cache(
    S: dict[str, Any],
    kind: str = "full",
    full_block_size: int = 16,
    swa_block_size: int = 16,
    sliding_window: int = 32,
    num_blocks: int = 1000,
) -> Any:
    torch = S["torch"]
    if kind == "mamba" or kind == "mamba_multi":
        spec = S["MambaSpec"](
            block_size=full_block_size, shapes=((1, 1),), dtypes=(torch.float32,)
        )
        names = ["mamba", "mamba2"] if kind == "mamba_multi" else ["mamba"]
        return S["KVCacheConfig"](
            num_blocks=0,
            kv_cache_tensors=[],
            kv_cache_groups=[_make_group(S, names, spec)],
        )
    full = S["AttentionSpec"](
        block_size=full_block_size, num_kv_heads=1, head_size=64, dtype=torch.float32
    )
    groups = [_make_group(S, ["full"], full)]
    if kind in ("swa", "bounded"):
        swa_spec = S["AttentionSpec"](
            block_size=swa_block_size,
            num_kv_heads=1,
            head_size=64,
            dtype=torch.float32,
        )
        layer = S["SlidingWindowManager"].layer_config(
            swa_spec, sliding_window=sliding_window, bounded_replay=(kind == "bounded")
        )
        groups.append(_make_group(S, ["swa"], layer))
    return S["KVCacheConfig"](
        num_blocks=num_blocks, kv_cache_tensors=[], kv_cache_groups=groups
    )


def _make_vllm_config(
    S: dict[str, Any],
    model_dir: str,
    options: list[dict[str, Any]],
    policy: str | None = "range_aware",
    block_size: int = 16,
    failure_policy: str = "fail",
    max_num_batched_tokens: int = 256,
    max_model_len: int = 640,
) -> Any:
    extra: dict[str, Any] = {
        "connectors": [
            {
                "kv_connector": _PROBE_CONNECTOR_KEY,
                "kv_role": "kv_both",
                "kv_connector_extra_config": dict(opt),
            }
            for opt in options
        ]
    }
    if policy is not None:
        extra["load_policy"] = policy
    mc = S["ModelConfig"](
        model=model_dir,
        dtype="float32",
        seed=42,
        skip_tokenizer_init=True,
        max_model_len=max_model_len,
    )
    sc = S["SchedulerConfig"](
        max_num_seqs=16,
        max_num_batched_tokens=max_num_batched_tokens,
        max_model_len=max_model_len,
        enable_chunked_prefill=True,
        is_encoder_decoder=False,
    )
    cc = S["CacheConfig"](
        block_size=block_size,
        gpu_memory_utilization=0.9,
        cache_dtype="auto",
        enable_prefix_caching=True,
    )
    cc.kv_cache_layout = "LBNHC"
    ktc = S["KVTransferConfig"](
        kv_connector="MultiConnector",
        kv_role="kv_both",
        kv_connector_extra_config=extra,
        kv_load_failure_policy=failure_policy,
    )
    return S["VllmConfig"](
        scheduler_config=sc,
        model_config=mc,
        cache_config=cc,
        kv_transfer_config=ktc,
        device_config=S["DeviceConfig"]("cpu"),
        attention_config=S["AttentionConfig"](),
    )


def _make_request(
    S: dict[str, Any],
    req_num: int,
    num_tokens: int,
    common_prefix_len: int = 0,
    block_size: int = 16,
    max_tokens: int = 16,
) -> Any:
    sp = S["SamplingParams"](max_tokens=max_tokens, ignore_eos=True)
    common = [1] * common_prefix_len
    suffix = [100 + ((i * req_num + req_num) % 30000) for i in range(num_tokens - common_prefix_len)]
    return S["Request"](
        request_id=f"id-{req_num}",
        prompt_token_ids=common + suffix,
        sampling_params=sp,
        pooling_params=None,
        mm_features=None,
        block_hasher=S["get_request_block_hasher"](block_size, S["sha256"]),
    )


def _make_scheduler(
    S: dict[str, Any],
    vllm_config: Any,
    kv_cache_config: Any,
    scheduler_block_size: int = 16,
    num_blocks: int = 1000,
) -> Any:
    vllm_config.cache_config.num_gpu_blocks = num_blocks
    return S["Scheduler"](
        vllm_config=vllm_config,
        kv_cache_config=kv_cache_config,
        collect_stats=True,
        structured_output_manager=S["StructuredOutputManager"](vllm_config),
        block_size=scheduler_block_size,
    )


def _make_mr_output(
    S: dict[str, Any],
    finished_recving: set[str] | None = None,
    failed_recving: set[str] | None = None,
    invalid_block_ids: set[int] | None = None,
) -> Any:
    kv_out = S["KVConnectorOutput"](
        finished_sending=None,
        finished_recving=finished_recving,
        invalid_block_ids=invalid_block_ids or set(),
        kv_connector_worker_meta=None,
        failed_recving=failed_recving or set(),
    )
    return S["ModelRunnerOutput"](
        req_ids=[],
        sampled_token_ids=[],
        logprobs=None,
        prompt_logprobs_dict={},
        pooler_output=None,
        kv_connector_output=kv_out,
    )


def _op_range_case(S: dict[str, Any], mdir: str, p: dict[str, Any]) -> dict[str, Any]:
    cache = _make_cache(
        S,
        kind=p.get("cache_kind", "full"),
        full_block_size=int(p.get("full_block_size", 16)),
        swa_block_size=int(p.get("swa_block_size", 16)),
        sliding_window=int(p.get("sliding_window", 32)),
    )
    vc = _make_vllm_config(
        S,
        mdir,
        p["options"],
        policy=p.get("policy", "range_aware"),
        block_size=int(p.get("block_size", 16)),
        max_model_len=int(p.get("max_model_len", 640)),
    )
    mc = S["MultiConnector"](vc, S["KVConnectorRole"].SCHEDULER, cache)
    req = _make_request(
        S,
        req_num=int(p.get("req_num", 1)),
        num_tokens=int(p.get("num_tokens", 160)),
        block_size=int(p.get("block_size", 16)),
    )
    local = int(p.get("local", 0))
    adopted = int(p.get("adopted", 0))
    matched, is_async = mc.get_num_new_matched_tokens(req, local)
    num_groups = len(cache.kv_cache_groups)
    blocks = S["KVCacheBlocks"](tuple([] for _ in range(num_groups)))
    loaded_before_alloc = (
        [int(g) for g in mc.get_loaded_kv_cache_group_ids(req)]
        if matched and matched > 0
        else None
    )
    prefix_groups_adopted = None
    if p.get("query_prefix_groups", False) and matched and matched > 0:
        prefix_groups_adopted = [
            int(g)
            for g in mc.get_loaded_kv_cache_group_ids_for_prefix(req, local + adopted)
        ]
    mc.update_state_after_alloc(req, blocks, adopted)
    loaded_after_alloc = (
        [int(g) for g in mc.get_loaded_kv_cache_group_ids(req)]
        if adopted > 0
        else None
    )
    hit_sources = (
        _ser_hit_sources(mc.get_external_cache_hit_sources(req, adopted))
        if adopted > 0
        else {}
    )
    meta = mc.build_connector_meta(S["SchedulerOutput"].make_empty())
    pending = (
        {k: [int(x) for x in v] for k, v in meta.pending_async_loads.items()}
        if getattr(meta, "pending_async_loads", None)
        else None
    )
    # Also test repeated zero-token alloc idempotency when requested.
    loads_after_zero = None
    if p.get("repeat_zero_alloc", False):
        mc.update_state_after_alloc(req, blocks, 0)
        loads_after_zero = [
            [_ser_load_entry(e) for e in c.loads] for c in mc.sub_connectors
        ]
    return {
        "matched": None if matched is None else int(matched),
        "is_async": bool(is_async),
        "loads": [[_ser_load_entry(e) for e in c.loads] for c in mc.sub_connectors],
        "loads_after_zero": loads_after_zero,
        "lookups": [list(c.lookups) for c in mc.sub_connectors],
        "loaded_before_alloc": loaded_before_alloc,
        "prefix_groups_adopted": prefix_groups_adopted,
        "loaded_after_alloc": loaded_after_alloc,
        "hit_sources": hit_sources,
        "pending_async_loads": pending,
        "supports_load_range_mc": bool(mc.supports_load_range),
        "window_groups_mc": [
            int(g) for g in mc.get_loadable_window_group_ids(req, local + adopted)
        ],
    }


def _op_invalid_policy_or_align(S: dict[str, Any], mdir: str, p: dict[str, Any]) -> dict[str, Any]:
    cache = _make_cache(S, kind="full")
    try:
        vc = _make_vllm_config(S, mdir, p["options"], policy=p.get("policy", "range_aware"))
        mc = S["MultiConnector"](vc, S["KVConnectorRole"].SCHEDULER, cache)
        req = _make_request(S, 1, 160)
        mc.get_num_new_matched_tokens(req, 0)
        return {"exc_type": None, "exc_msg": ""}
    except Exception as exc:
        return {"exc_type": type(exc).__name__, "exc_msg": str(exc)}


def _op_lookup_repoll(S: dict[str, Any], mdir: str, p: dict[str, Any]) -> dict[str, Any]:
    cache = _make_cache(S, kind="full")
    vc = _make_vllm_config(S, mdir, p["options"], policy="range_aware")
    mc = S["MultiConnector"](vc, S["KVConnectorRole"].SCHEDULER, cache)
    req = _make_request(S, req_num=int(p.get("req_num", 99124)), num_tokens=160)
    steps: list[dict[str, Any]] = []
    change = p.get("change")
    local = 0

    r0 = mc.get_num_new_matched_tokens(req, local)
    steps.append({"matched": None if r0[0] is None else int(r0[0]), "is_async": bool(r0[1])})

    if change == "computed":
        local = 16
    elif change == "tokens":
        req.append_output_token_ids(42)
    elif change == "finish":
        mc.request_finished_all_groups(req, ([],))
    elif change == "new":
        req = _make_request(S, req_num=int(p.get("req_num", 99124)), num_tokens=160, common_prefix_len=1)
        mc.on_new_request(req)
    elif change == "reset":
        mc.reset_cache()

    for _ in range(int(p.get("extra_polls", 2))):
        ri = mc.get_num_new_matched_tokens(req, local)
        steps.append({"matched": None if ri[0] is None else int(ri[0]), "is_async": bool(ri[1])})

    if p.get("do_alloc", False) and steps[-1]["matched"]:
        adopted = int(steps[-1]["matched"])
        mc.update_state_after_alloc(req, S["KVCacheBlocks"](([],)), adopted)

    return {
        "steps": steps,
        "lookups": [list(c.lookups) for c in mc.sub_connectors],
        "loads": [[_ser_load_entry(e) for e in c.loads] for c in mc.sub_connectors],
    }


def _op_load_errors_union(S: dict[str, Any], mdir: str, p: dict[str, Any]) -> dict[str, Any]:
    cache = _make_cache(S, kind="full")
    vc = _make_vllm_config(S, mdir, p["options"], policy="range_aware")
    mc = S["MultiConnector"](vc, S["KVConnectorRole"].SCHEDULER, cache)
    return {"block_errors": sorted(int(b) for b in mc.get_block_ids_with_load_errors())}


def _op_shortening_sequence(S: dict[str, Any], mdir: str, p: dict[str, Any]) -> dict[str, Any]:
    cache = _make_cache(S, kind=p.get("cache_kind", "swa"))
    vc = _make_vllm_config(S, mdir, p["options"], policy="range_aware")
    mc = S["MultiConnector"](vc, S["KVConnectorRole"].SCHEDULER, cache)
    req = _make_request(S, 1, 160)
    matched, is_async = mc.get_num_new_matched_tokens(req, 0)
    groups_initial = [int(g) for g in mc.get_loaded_kv_cache_group_ids(req)]
    probe_groups: dict[str, list[int]] = {}
    for end_tok in p.get("probe_endpoints", []):
        probe_groups[str(int(end_tok))] = [
            int(g) for g in mc.get_loaded_kv_cache_group_ids_for_prefix(req, int(end_tok))
        ]
    adopted = int(p["adopted"])
    blocks = S["KVCacheBlocks"](tuple([] for _ in range(len(cache.kv_cache_groups))))
    mc.update_state_after_alloc(req, blocks, adopted)
    groups_final = [int(g) for g in mc.get_loaded_kv_cache_group_ids(req)]
    hit_sources = _ser_hit_sources(mc.get_external_cache_hit_sources(req, adopted))
    return {
        "matched": None if matched is None else int(matched),
        "is_async": bool(is_async),
        "groups_initial": groups_initial,
        "probe_groups": probe_groups,
        "groups_final": groups_final,
        "loads": [[_ser_load_entry(e) for e in c.loads] for c in mc.sub_connectors],
        "hit_sources": hit_sources,
    }


def _op_async_barrier_script(S: dict[str, Any], mdir: str, p: dict[str, Any]) -> dict[str, Any]:
    cache = _make_cache(S, kind="full")
    vc = _make_vllm_config(
        S, mdir, p["options"], policy=p.get("policy", "range_aware")
    )
    worker = S["MultiConnector"](vc, S["KVConnectorRole"].WORKER, cache)
    meta_kwargs: dict[str, Any] = {
        "metadata": tuple(S["KVConnectorMetadata"]() for _ in p["options"])
    }
    if p.get("pending_async_loads") is not None:
        meta_kwargs["pending_async_loads"] = {
            str(k): tuple(int(x) for x in v)
            for k, v in p["pending_async_loads"].items()
        }
    if p.get("extra_async_saves") is not None:
        meta_kwargs["extra_async_saves"] = {
            str(k): int(v) for k, v in p["extra_async_saves"].items()
        }
    worker.bind_connector_metadata(S["MultiKVConnectorMetadata"](**meta_kwargs))
    children = worker.sub_connectors
    poll_outputs: list[dict[str, Any]] = []
    for step in p["steps"]:
        for idx_s, comp in step.get("set_completions", {}).items():
            children[int(idx_s)].completions = S["KVConnectorTransferResults"](
                finished_sending=set(comp.get("finished_sending", [])),
                finished_recving=set(comp.get("finished_recving", [])),
                failed_recving=set(comp.get("failed_recving", [])),
            )
        finished_req_ids = set(step.get("finished_req_ids", []))
        res = worker.get_transfer_results(finished_req_ids)
        poll_outputs.append(_ser_results(res))
    return {"polls": poll_outputs}


def _op_scheduler_replay(S: dict[str, Any], mdir: str, p: dict[str, Any]) -> dict[str, Any]:
    cache = _make_cache(S, kind=p.get("cache_kind", "full"))
    vc = _make_vllm_config(S, mdir, p["options"], policy=p.get("policy"))
    sched = _make_scheduler(S, vc, cache, scheduler_block_size=16, num_blocks=1000)
    req = _make_request(S, 1, 160)
    sched.add_request(req)
    out = sched.schedule()
    is_async = bool(p.get("is_async", True))
    if is_async:
        status_parked = req.status.name
        sched.update_from_output(
            out, _make_mr_output(S, finished_recving={req.request_id})
        )
        out = sched.schedule()
    else:
        status_parked = None
    new_req = next(
        (r for r in out.scheduled_new_reqs if r.req_id == req.request_id), None
    )
    loads = [
        [_ser_load_entry(e) for e in c.loads]
        for c in sched.connector.sub_connectors
    ]
    return {
        "status_parked": status_parked,
        "new_num_computed": None if new_req is None else int(new_req.num_computed_tokens),
        "new_replay_start": None if new_req is None else int(new_req.replay_start),
        "scheduled_tokens": int(out.num_scheduled_tokens.get(req.request_id, -1)),
        "loads": loads,
    }


def _op_scheduler_failed_load(S: dict[str, Any], mdir: str, p: dict[str, Any]) -> dict[str, Any]:
    cache = _make_cache(S, kind=p.get("cache_kind", "full"))
    vc = _make_vllm_config(
        S,
        mdir,
        p["options"],
        policy=p.get("policy"),
        failure_policy=p.get("failure_policy", "recompute"),
    )
    sched = _make_scheduler(S, vc, cache, scheduler_block_size=16, num_blocks=1000)
    req = _make_request(S, req_num=99123, num_tokens=160)
    sched.add_request(req)
    out = sched.schedule()
    parked_status = req.status.name
    failed_block = p.get("failed_block")
    if failed_block is not None:
        (block_ids,) = sched.kv_cache_manager.get_block_ids(req.request_id)
        sched.update_from_output(
            out, _make_mr_output(S, invalid_block_ids={block_ids[int(failed_block)]})
        )
        computed_after_invalid = int(req.num_computed_tokens)
        if p.get("failure_policy", "recompute") == "recompute":
            out = sched.schedule()
            status_after_invalid_sched = req.status.name
        else:
            status_after_invalid_sched = None
    else:
        computed_after_invalid = None
        status_after_invalid_sched = None

    sched.update_from_output(
        out,
        _make_mr_output(
            S,
            finished_recving={req.request_id},
            failed_recving={req.request_id} if failed_block is None else None,
        ),
    )
    status_after_fail = req.status.name
    still_in_requests = req.request_id in sched.requests
    if p.get("failure_policy", "recompute") == "fail":
        return {
            "parked_status": parked_status,
            "status_after_fail": status_after_fail,
            "still_in_requests": bool(still_in_requests),
        }

    out = sched.schedule()
    status_retry = req.status.name
    retry_sched_tokens = int(out.num_scheduled_tokens.get(req.request_id, -1))
    has_failed_flag = bool(getattr(req, "has_failed_kv_load", False))
    skip_ext_flag = bool(req.skip_reading_external_kv)
    lookups = [list(c.lookups) for c in sched.connector.sub_connectors]

    # Finish and reuse request_id with a distinct prompt.
    sched.finish_requests(req.request_id, S["RequestStatus"].FINISHED_ABORTED)
    req2 = _make_request(S, req_num=99123, num_tokens=160, common_prefix_len=1)
    req2_has_failed = bool(getattr(req2, "has_failed_kv_load", False))
    req2_skip_ext = bool(req2.skip_reading_external_kv)
    sched.add_request(req2)
    sched.schedule()
    req2_status = req2.status.name

    return {
        "parked_status": parked_status,
        "computed_after_invalid": computed_after_invalid,
        "status_after_invalid_sched": status_after_invalid_sched,
        "status_after_fail": status_after_fail,
        "status_retry": status_retry,
        "retry_sched_tokens": retry_sched_tokens,
        "has_failed_kv_load": has_failed_flag,
        "skip_reading_external_kv": skip_ext_flag,
        "lookups": lookups,
        "req2_has_failed_kv_load": req2_has_failed,
        "req2_skip_reading_external_kv": req2_skip_ext,
        "req2_status": req2_status,
    }


def _op_three_source_e2e(S: dict[str, Any], mdir: str, p: dict[str, Any]) -> dict[str, Any]:
    cache = _make_cache(S, kind="full")
    opts = p["options"]
    vc = _make_vllm_config(S, mdir, opts, policy="range_aware")
    sched_conn = S["MultiConnector"](vc, S["KVConnectorRole"].SCHEDULER, cache)
    req = _make_request(S, 1, 160)
    matched, is_async = sched_conn.get_num_new_matched_tokens(req, 0)
    adopted = int(p.get("adopted", matched or 0))
    sched_conn.update_state_after_alloc(req, S["KVCacheBlocks"](([],)), adopted)
    meta = sched_conn.build_connector_meta(S["SchedulerOutput"].make_empty())
    pending = (
        {k: [int(x) for x in v] for k, v in meta.pending_async_loads.items()}
        if getattr(meta, "pending_async_loads", None)
        else None
    )
    worker = S["MultiConnector"](vc, S["KVConnectorRole"].WORKER, cache)
    worker.bind_connector_metadata(meta)
    step_results: list[list[str] | None] = []
    for child in worker.sub_connectors:
        child.completions = S["KVConnectorTransferResults"](
            finished_recving={req.request_id}
        )
        _, done_recv = worker.get_finished(set())
        step_results.append(None if done_recv is None else sorted(str(x) for x in done_recv))
    _, dup_recv = worker.get_finished(set())
    step_results.append(None if dup_recv is None else sorted(str(x) for x in dup_recv))
    return {
        "matched": None if matched is None else int(matched),
        "is_async": bool(is_async),
        "pending_async_loads": pending,
        "step_finished_recving": step_results,
        "loads": [[_ser_load_entry(e) for e in c.loads] for c in sched_conn.sub_connectors],
    }


def _op_kv_load_range_api(S: dict[str, Any], _mdir: str, _p: dict[str, Any]) -> dict[str, Any]:
    r1 = S["KVLoadRange"](16, 80)
    r2 = S["KVLoadRange"](80, 80, window_group_ids=(1,), window_end_token=80)
    req = _make_request(S, 77, 160)
    return {
        "r1": _ser_load_entry(r1),
        "r2": _ser_load_entry(r2),
        "default_skip_ext": bool(req.skip_reading_external_kv),
        "default_has_failed": bool(getattr(req, "has_failed_kv_load", False)),
    }


_DISPATCH = {
    "range_case": _op_range_case,
    "invalid_policy_or_align": _op_invalid_policy_or_align,
    "lookup_repoll": _op_lookup_repoll,
    "load_errors_union": _op_load_errors_union,
    "shortening_sequence": _op_shortening_sequence,
    "async_barrier_script": _op_async_barrier_script,
    "scheduler_replay": _op_scheduler_replay,
    "scheduler_failed_load": _op_scheduler_failed_load,
    "three_source_e2e": _op_three_source_e2e,
    "kv_load_range_api": _op_kv_load_range_api,
}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cmd-fd", type=int, required=True)
    parser.add_argument("--obs-fd", type=int, required=True)
    args = parser.parse_args()

    cmd_fd = args.cmd_fd
    obs_fd = args.obs_fd

    try:
        S = _load_vllm_symbols()
    except Exception as exc:
        ipc_harness.send_framed_message(
            obs_fd, {"ok": False, "fatal": f"{type(exc).__name__}: {exc}"}
        )
        return 1

    with tempfile.TemporaryDirectory(prefix="m07-worker-") as td:
        mdir = _make_tiny_model_dir(Path(td))
        ipc_harness.send_framed_message(obs_fd, {"ok": True, "ready": True})

        while True:
            msg = ipc_harness.recv_framed_message(cmd_fd, timeout_sec=120.0)
            op = msg.get("op")
            if op == "shutdown":
                ipc_harness.send_framed_message(obs_fd, {"ok": True, "bye": True})
                return 0
            handler = _DISPATCH.get(str(op))
            if handler is None:
                ipc_harness.send_framed_message(
                    obs_fd, {"ok": False, "exc_type": "UnknownOp", "exc_msg": str(op)}
                )
                continue
            try:
                obs = handler(S, mdir, msg.get("params", {}))
                ipc_harness.send_framed_message(obs_fd, {"ok": True, "obs": obs})
            except Exception as exc:
                ipc_harness.send_framed_message(
                    obs_fd,
                    {"ok": False, "exc_type": type(exc).__name__, "exc_msg": str(exc)},
                )


if __name__ == "__main__":
    raise SystemExit(main())
