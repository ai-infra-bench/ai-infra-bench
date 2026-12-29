#!/usr/bin/env python3
"""Observation-only unprivileged worker for verl-ep-fsdp-shard-run-and-dp-rpc.

Loads real modules from the read-only candidate snapshot, runs randomized
inputs supplied by the trusted parent grader, and emits raw observations JSON.
Never computes expected verdicts, milestone scores, or rewards.
"""

from __future__ import annotations

import argparse
import asyncio
import base64
from collections import defaultdict, deque
import ctypes
from dataclasses import dataclass
import importlib.util
import json
from pathlib import Path
import sys
import types
from typing import Any

import torch


def _b64e(data: bytes) -> str:
    return base64.b64encode(data).decode("ascii")


def _b64d(text: str) -> bytes:
    return base64.b64decode(text.encode("ascii"))


def _dtype_from_name(name: str) -> torch.dtype:
    return getattr(torch, name)


def _tensor_from_raw(raw_b64: str, shape: list[int], dtype_name: str) -> torch.Tensor:
    raw = bytearray(_b64d(raw_b64))
    dt = _dtype_from_name(dtype_name)
    if not raw:
        return torch.empty(tuple(shape), dtype=dt)
    t = torch.frombuffer(raw, dtype=torch.uint8).clone().view(dt).reshape(tuple(shape))
    return t


def _tensor_to_b64(t: torch.Tensor) -> str:
    return _b64e(t.detach().contiguous().view(-1).view(torch.uint8).numpy().tobytes())


def _stub(name: str, **attrs: Any) -> types.ModuleType:
    mod = types.ModuleType(name)
    for k, v in attrs.items():
        setattr(mod, k, v)
    return mod


def _pkg(name: str, path: Path) -> types.ModuleType:
    mod = types.ModuleType(name)
    mod.__path__ = [str(path)]
    return mod


def _exec_module(module_name: str, file_path: Path) -> types.ModuleType:
    spec = importlib.util.spec_from_file_location(module_name, file_path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot create module spec for {file_path}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = mod
    spec.loader.exec_module(mod)
    return mod


def _find_snapshot_verl_dir() -> Path:
    for entry in reversed(sys.path):
        candidate = Path(entry) / "verl"
        if candidate.is_dir() and (candidate / "checkpoint_engine" / "sharded_nixl_layout.py").is_file():
            return candidate
    raise RuntimeError("candidate snapshot containing verl/ not found on sys.path")


def _install_verl_layout_env(verl_dir: Path) -> tuple[Any, Any, Any, Any]:
    """Load real spec.py, RolloutLayout (from rollout/base.py), sharded_nixl_layout.py,
    and sharded_nixl_checkpoint_engine.py without importing verl/__init__.py (which pulls Ray)."""
    root_pkg = _pkg("verl", verl_dir)
    root_pkg.DataProto = type("DataProto", (), {})
    sys.modules["verl"] = root_pkg
    sys.modules["verl.workers"] = _pkg("verl.workers", verl_dir / "workers")
    sys.modules["verl.workers.engine"] = _pkg("verl.workers.engine", verl_dir / "workers" / "engine")
    sys.modules["verl.workers.rollout"] = _pkg("verl.workers.rollout", verl_dir / "workers" / "rollout")
    sys.modules["verl.checkpoint_engine"] = _pkg("verl.checkpoint_engine", verl_dir / "checkpoint_engine")
    sys.modules["verl.utils"] = _pkg("verl.utils", verl_dir / "utils")
    sys.modules["verl.utils.misc"] = _pkg("verl.utils.misc", verl_dir / "utils" / "misc")
    sys.modules["verl.utils.misc.config"] = _stub(
        "verl.utils.misc.config", omega_conf_to_dataclass=lambda x, dataclass_type=None: x
    )
    sys.modules["verl.workers.config"] = _stub(
        "verl.workers.config",
        HFModelConfig=type("HFModelConfig", (), {}),
        RolloutConfig=type("RolloutConfig", (), {}),
    )

    spec_mod = _exec_module("verl.workers.engine.spec", verl_dir / "workers" / "engine" / "spec.py")
    rollout_base_mod = _exec_module("verl.workers.rollout.base", verl_dir / "workers" / "rollout" / "base.py")
    layout_mod = _exec_module(
        "verl.checkpoint_engine.sharded_nixl_layout",
        verl_dir / "checkpoint_engine" / "sharded_nixl_layout.py",
    )

    # Minimal CPU-only stand-ins matching verl.checkpoint_engine.base and nixl_checkpoint_engine.
    @dataclass
    class TensorMeta:
        name: str
        shape: torch.Size
        dtype: torch.dtype
        chunk_offset: int
        chunk_size: int
        offset: int

    class CheckpointEngine:
        pass

    class CheckpointEngineRegistry:
        _registry: dict[str, type] = {}

        @staticmethod
        def register(backend: str):
            def wrapper(cls: type):
                CheckpointEngineRegistry._registry[backend] = cls
                return cls

            return wrapper

        @classmethod
        def get(cls, backend: str):
            return cls._registry[backend]

    async def merge_weight_chunks(chunks, bucket_size: int):
        merge_name, merge_weight, merge_buffer, merge_offset = None, None, None, 0
        async for tensor_meta, chunk in chunks:
            assert chunk.dtype == torch.uint8
            nbytes = tensor_meta.shape.numel() * tensor_meta.dtype.itemsize
            if nbytes <= bucket_size:
                assert merge_weight is None
                yield (tensor_meta.name, chunk.view(tensor_meta.dtype).view(tensor_meta.shape))
                continue
            if merge_weight is None:
                assert tensor_meta.chunk_offset == 0
                merge_name = tensor_meta.name
                merge_weight = torch.empty(tensor_meta.shape, dtype=tensor_meta.dtype, device=chunk.device)
                merge_buffer = merge_weight.view(-1).view(torch.uint8)
                merge_offset = 0
            assert tensor_meta.name == merge_name
            assert merge_offset == tensor_meta.chunk_offset
            merge_buffer[tensor_meta.chunk_offset : tensor_meta.chunk_offset + tensor_meta.chunk_size] = chunk
            merge_offset += tensor_meta.chunk_size
            if tensor_meta.chunk_offset + tensor_meta.chunk_size == nbytes:
                yield (merge_name, merge_weight)
                merge_name, merge_weight, merge_buffer, merge_offset = None, None, None, 0

    @dataclass
    class NixlAgentMetadata:
        agent_name: str
        agent_metadata: bytes
        zmq_ip: str
        zmq_port: int

    class NixlAgent:
        pass

    sys.modules["verl.checkpoint_engine.base"] = _stub(
        "verl.checkpoint_engine.base",
        CheckpointEngine=CheckpointEngine,
        CheckpointEngineRegistry=CheckpointEngineRegistry,
        TensorMeta=TensorMeta,
        merge_weight_chunks=merge_weight_chunks,
    )
    sys.modules["verl.checkpoint_engine.nixl_checkpoint_engine"] = _stub(
        "verl.checkpoint_engine.nixl_checkpoint_engine",
        NixlAgent=NixlAgent,
        NixlAgentMetadata=NixlAgentMetadata,
    )

    ce_mod = _exec_module(
        "verl.checkpoint_engine.sharded_nixl_checkpoint_engine",
        verl_dir / "checkpoint_engine" / "sharded_nixl_checkpoint_engine.py",
    )
    return spec_mod, rollout_base_mod, layout_mod, ce_mod


def _load_vllm_async_server(verl_dir: Path) -> Any:
    """Load real verl/workers/rollout/vllm/vllm_async_server.py with lightweight stubs."""
    fake_serve = _stub("vllm.entrypoints.cli.serve", run_headless=lambda *a, **kw: None)
    fake_cli = _stub("vllm.entrypoints.cli", serve=fake_serve)
    fake_api_server = _stub(
        "vllm.entrypoints.openai.api_server",
        build_app=lambda *a, **kw: None,
        init_app_state=lambda *a, **kw: None,
    )
    fake_harmony = _stub("vllm.entrypoints.openai.parser.harmony_utils", get_encoding=lambda *a, **kw: None)
    fake_parser = _stub("vllm.entrypoints.openai.parser", harmony_utils=fake_harmony)
    fake_openai = _stub("vllm.entrypoints.openai", api_server=fake_api_server, parser=fake_parser)
    fake_entrypoints = _stub("vllm.entrypoints", cli=fake_cli, openai=fake_openai)
    fake_outputs = _stub(
        "vllm.outputs", STREAM_FINISHED=object(), RequestOutput=type("RequestOutput", (), {})
    )
    fake_vllm = _stub(
        "vllm",
        __version__="0.34.0",
        SamplingParams=type("SamplingParams", (), {}),
        entrypoints=fake_entrypoints,
        outputs=fake_outputs,
    )

    fake_ray = _stub(
        "ray",
        remote=lambda *a, **kw: (lambda cls: cls),
        get_runtime_context=lambda: types.SimpleNamespace(get_job_id=lambda: "cpu-test-job"),
        util=types.SimpleNamespace(get_node_ip_address=lambda: "127.0.0.1"),
    )
    fake_ray_actor = _stub("ray.actor", ActorHandle=type("ActorHandle", (), {}))

    noop = lambda *a, **kw: None  # noqa: E731
    stubs: dict[str, types.ModuleType] = {
        "ray": fake_ray,
        "ray.actor": fake_ray_actor,
        "vllm": fake_vllm,
        "vllm.engine": _stub("vllm.engine"),
        "vllm.engine.arg_utils": _stub("vllm.engine.arg_utils", AsyncEngineArgs=type("AsyncEngineArgs", (), {})),
        "vllm.entrypoints": fake_entrypoints,
        "vllm.entrypoints.cli": fake_cli,
        "vllm.entrypoints.cli.serve": fake_serve,
        "vllm.entrypoints.openai": fake_openai,
        "vllm.entrypoints.openai.api_server": fake_api_server,
        "vllm.entrypoints.openai.parser": fake_parser,
        "vllm.entrypoints.openai.parser.harmony_utils": fake_harmony,
        "vllm.inputs": _stub("vllm.inputs", TokensPrompt=type("TokensPrompt", (), {})),
        "vllm.lora": _stub("vllm.lora"),
        "vllm.lora.request": _stub("vllm.lora.request", LoRARequest=type("LoRARequest", (), {})),
        "vllm.outputs": fake_outputs,
        "vllm.usage": _stub("vllm.usage"),
        "vllm.usage.usage_lib": _stub("vllm.usage.usage_lib", UsageContext=type("UsageContext", (), {})),
        "vllm.utils": _stub("vllm.utils"),
        "vllm.utils.argparse_utils": _stub(
            "vllm.utils.argparse_utils", FlexibleArgumentParser=type("FlexibleArgumentParser", (), {})
        ),
        "vllm.v1": _stub("vllm.v1"),
        "vllm.v1.engine": _stub("vllm.v1.engine"),
        "vllm.v1.engine.async_llm": _stub("vllm.v1.engine.async_llm", AsyncLLM=type("AsyncLLM", (), {})),
        "vllm.v1.engine.exceptions": _stub(
            "vllm.v1.engine.exceptions", EngineDeadError=type("EngineDeadError", (Exception,), {})
        ),
        "vllm.v1.metrics": _stub("vllm.v1.metrics"),
        "vllm.v1.metrics.loggers": _stub(
            "vllm.v1.metrics.loggers", PrometheusStatLogger=type("PrometheusStatLogger", (), {})
        ),
        "verl.plugin": _stub("verl.plugin"),
        "verl.plugin.platform": _stub("verl.plugin.platform", get_platform=noop),
        "verl.utils.distributed": _stub("verl.utils.distributed"),
        "verl.utils.distributed.device": _stub(
            "verl.utils.distributed.device",
            get_resource_name=noop,
            get_visible_devices_keyword=lambda: "CUDA_VISIBLE_DEVICES",
            is_torch_npu_available=lambda: False,
        ),
        "verl.utils.distributed.net_utils": _stub(
            "verl.utils.distributed.net_utils",
            get_free_port=lambda _addr=None, with_alive_sock=False: (0, None) if with_alive_sock else 0,
            is_valid_ipv6_address=lambda _x: False,
        ),
        "verl.utils.logger": _stub("verl.utils.logger"),
        "verl.utils.logger.tracking": _stub(
            "verl.utils.logger.tracking",
            RLInsightLogger=type(
                "RLInsightLogger",
                (),
                {
                    "configure_vllm_tracing": staticmethod(noop),
                    "trace_state": staticmethod(lambda *a, **kw: type("_Ctx", (), {"__enter__": lambda s: s, "__exit__": lambda s, *x: None})()),
                    "trace_state_decorator": staticmethod(lambda *a, **kw: (lambda fn: fn)),
                },
            ),
        ),
        "verl.utils.profiler": _stub(
            "verl.utils.profiler",
            build_rollout_dist_profiler=noop,
            build_vllm_profiler_args=noop,
            relocate_rollout_traces=noop,
            rollout_profiler_global_ranks=noop,
        ),
        "verl.utils.tokenizer": _stub("verl.utils.tokenizer", normalize_token_ids=lambda x: x),
        "verl.workers.rollout.replica": _stub(
            "verl.workers.rollout.replica",
            RolloutMode=type("RolloutMode", (), {}),
            RolloutReplica=type("RolloutReplica", (), {}),
            TokenOutput=type("TokenOutput", (), {}),
            prefix_cache_salt="",
        ),
        "verl.workers.rollout.utils": _stub(
            "verl.workers.rollout.utils",
            dedup_image_tokens=noop,
            get_max_position_embeddings=lambda _cfg: 1024,
            get_node_visible_devices=noop,
            log_incomplete_topk_coverage=noop,
            run_uvicorn=noop,
            warn_topk_logprob_budget=noop,
        ),
        "verl.workers.rollout.vllm": _pkg("verl.workers.rollout.vllm", verl_dir / "workers" / "rollout" / "vllm"),
        "verl.workers.rollout.vllm.utils": _pkg(
            "verl.workers.rollout.vllm.utils", verl_dir / "workers" / "rollout" / "vllm" / "utils"
        ),
        "verl.workers.rollout.vllm.utils.logprob_utils": _stub(
            "verl.workers.rollout.vllm.utils.logprob_utils",
            extract_response_topk_logprobs_with_coverage=noop,
            extract_sampled_logprobs=noop,
            validate_topk_logprob_request=noop,
        ),
        "verl.workers.rollout.vllm.utils.vllm_utils": _stub(
            "verl.workers.rollout.vllm.utils.vllm_utils",
            VLLM_LORA_INT_ID=1,
            VLLM_LORA_NAME="lora",
            VLLM_LORA_PATH="/tmp/lora",
            SuppressSignalInThread=type("SuppressSignalInThread", (), {"__enter__": lambda s: s, "__exit__": lambda s, *a: None}),
            build_cli_args_from_config=noop,
            build_mtp_speculative_config=noop,
            extract_prompt_logprobs=noop,
            get_vision_placeholder_token_ids=noop,
            get_vllm_max_lora_rank=noop,
        ),
    }

    saved = {name: sys.modules.get(name) for name in stubs}
    try:
        sys.modules.update(stubs)
        mod = _exec_module(
            "verl.workers.rollout.vllm.vllm_async_server",
            verl_dir / "workers" / "rollout" / "vllm" / "vllm_async_server.py",
        )
        return mod
    finally:
        for name, prev in saved.items():
            if prev is None:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = prev


class _FakeNixlAgent:
    """In-memory NixlAgent double supporting real RDMA-style memmove WRITEs and SNX/ACK queues."""

    def __init__(self, name: str, metadata_cls: Any, registry: dict[str, "_FakeNixlAgent"]):
        import zmq
        import zmq.asyncio

        self.agent_name = name
        self._metadata_cls = metadata_cls
        self._registry = registry
        self._ctx = zmq.asyncio.Context()
        self.socket = self._ctx.socket(zmq.PULL)
        self.socket.bind(f"inproc://snx-ver-{name}-{id(self)}")
        self.messages: dict[str, asyncio.Queue] = defaultdict(asyncio.Queue)
        self._notifs: dict[str, deque[bytes]] = defaultdict(deque)
        registry[name] = self

    def close(self) -> None:
        self._registry.pop(self.agent_name, None)
        self.socket.close(0)
        self._ctx.term()

    def get_agent_metadata(self):
        return self._metadata_cls(self.agent_name, b"meta", "127.0.0.1", 0)

    def add_remote_agent(self, meta):
        return meta.agent_name

    def remove_remote_agent(self, name):
        return None

    def send_message(self, peer: str, msg: dict) -> None:
        self._registry[peer].messages[self.agent_name].put_nowait(msg)

    async def read_message(self, peer: str):
        return await self.messages[peer].get()

    def send_notif(self, peer: str, notif: bytes) -> None:
        self._registry[peer]._notifs[self.agent_name].append(notif)

    def get_new_notifs(self):
        out = {k: list(v) for k, v in self._notifs.items() if v}
        self._notifs.clear()
        return out

    def get_xfer_descs(self, descs, mem_type=None):
        return list(descs)

    def initialize_xfer(self, op: str, local_descs, remote_descs, peer: str, notif: bytes):
        assert op == "WRITE"
        return (local_descs, remote_descs, peer, notif)

    def transfer(self, handle):
        local_descs, remote_descs, peer, notif = handle
        for (laddr, length, _ldev), (raddr, rlen, _rdev) in zip(local_descs, remote_descs, strict=True):
            assert length == rlen
            ctypes.memmove(raddr, laddr, length)
        self._registry[peer]._notifs[self.agent_name].append(notif)
        return "DONE"

    def check_xfer_state(self, _handle):
        return "DONE"

    def release_xfer_handle(self, _handle):
        return None

    def deregister_memory(self, _rd):
        return None


def _make_cpu_engine(ce_mod: Any, name: str, registry: dict[str, _FakeNixlAgent], bucket_size: int = 1024, **kwargs):
    eng = ce_mod.ShardedNixlCheckpointEngine(
        bucket_size=bucket_size, device="cpu", notif_timeout_s=2.0, ack_timeout_s=2.0, **kwargs
    )
    eng.agent = _FakeNixlAgent(name, ce_mod.NixlAgentMetadata, registry)

    def _alloc(nbytes: int) -> None:
        for _ in range(eng.num_buffers):
            buf = torch.zeros(nbytes, dtype=torch.uint8)
            eng.bufs.append(buf)
            eng.reg_descs.append(object())
            eng.buf_descs.append((buf.data_ptr(), nbytes, 0))

    eng._alloc_buffers = _alloc
    eng.agent.deregister_memory = lambda _rd: None
    return eng


def _fake_trainer(records: list[tuple[str, torch.Tensor, Any]]):
    return types.SimpleNamespace(get_per_tensor_param_shard=lambda: (iter(records), None))


def _serialize_writes(slices: list[Any]) -> list[list[Any]]:
    return [[int(s.bucket_id), int(s.dst_offset), int(s.src_offset), int(s.length), str(s.name)] for s in slices]


def _serialize_box_writes(plan: dict[str, list[Any]]) -> dict[str, list[dict[str, Any]]]:
    out: dict[str, list[dict[str, Any]]] = {}
    for src, ws in plan.items():
        items = []
        for w in ws:
            items.append({
                "bucket_id": int(w.bucket_id),
                "dst_offset": int(w.dst_offset),
                "length": int(w.length),
                "name": str(w.name),
                "box_key": None if w.box_key is None else [[int(a), int(b)] for a, b in w.box_key],
                "segments": [
                    [int(s.src_offset), int(s.nrows), int(s.row_bytes), int(s.stride)] for s in w.segments
                ],
            })
        out[src] = items
    return out


def _serialize_slots(layout: Any) -> dict[str, list[list[int]]]:
    return {
        name: [[int(s.bucket_id), int(s.chunk_offset), int(s.chunk_size), int(s.offset)] for s in slots]
        for name, slots in layout.slots_by_name.items()
    }


def _safe_call(fn):
    try:
        return {"ok": True, "data": fn()}
    except Exception as exc:  # noqa: BLE001
        return {"ok": False, "error": f"{type(exc).__name__}: {exc}"}


def _make_vllm_server(vllm_mod: Any, engine: Any) -> Any:
    cfg = types.SimpleNamespace(
        full_determinism=False,
        seed=0,
        profiler=None,
        tensor_model_parallel_size=1,
        data_parallel_size=1,
        pipeline_model_parallel_size=1,
        max_model_len=512,
        enable_chunked_prefill=True,
        max_num_batched_tokens=512,
    )
    model_cfg = types.SimpleNamespace(hf_config=types.SimpleNamespace(max_position_embeddings=1024))
    srv = vllm_mod.vLLMHttpServer(
        config=cfg,
        model_config=model_cfg,
        rollout_mode=object(),
        workers=[],
        replica_rank=0,
        node_rank=1,
        gpus_per_node=1,
        nnodes=1,
        cuda_visible_devices="",
    )
    srv.engine = engine
    return srv


def _probe_hard_gate(spec_mod: Any, rollout_base_mod: Any, layout_mod: Any, ce_mod: Any, vllm_mod: Any, cfg: dict) -> dict:
    out: dict[str, Any] = {}
    BlockPlacement = spec_mod.BlockPlacement
    ShardSpec = spec_mod.ShardSpec

    def _check_1d_contribution():
        r_dim0 = layout_mod.contribution_range(
            ShardSpec(full_shape=(8, 4), place=BlockPlacement((2, 4), (4, 0), (8, 4)), contributes=True), 8, 2
        )
        r_int = layout_mod.contribution_range(ShardSpec(full_shape=(10,), place=3, contributes=True), 4, 4)
        r_rep = layout_mod.contribution_range(ShardSpec(full_shape=(3, 3), place=0, contributes=True), 9, 4)
        r_nc = layout_mod.contribution_range(
            ShardSpec(full_shape=(8, 4), place=BlockPlacement((2, 4), (4, 0), (8, 4)), contributes=False), 8, 2
        )
        return {
            "dim0": None if r_dim0 is None else list(r_dim0),
            "int": None if r_int is None else list(r_int),
            "rep": None if r_rep is None else list(r_rep),
            "non_contrib": None if r_nc is None else list(r_nc),
        }

    def _check_1d_plan_writes():
        t_cfg = cfg["flat_tensor"]
        full_shape = tuple(t_cfg["shape"])
        entries = layout_mod.expand_fused_moe_entry(t_cfg["name"], full_shape, _dtype_from_name(t_cfg["dtype"]))
        builder = layout_mod.LayoutBuilder(t_cfg["bucket_size"], 256)
        for e in entries:
            builder.add(e)
        layout = builder.build()
        full_t = _tensor_from_raw(t_cfg["raw_b64"], list(full_shape), t_cfg["dtype"])
        esz = full_t.element_size()
        dim0 = full_shape[0]
        half = dim0 // 2
        rank_writes = []
        for r, (s0, n0) in enumerate([(0, half), (half, dim0 - half)]):
            local = full_t[s0 : s0 + n0].contiguous()
            spec = ShardSpec(
                full_shape=full_shape,
                place=BlockPlacement(tuple(local.shape), (s0, *([0] * (len(full_shape) - 1))), full_shape),
                contributes=True,
            )
            rng = layout_mod.contribution_range(spec, local.numel(), esz)
            ws = layout_mod.plan_writes(layout, entries, rng)
            rank_writes.append(_serialize_writes(ws))
        return {
            "num_buckets": layout.num_buckets,
            "bucket_size": t_cfg["bucket_size"],
            "slots": _serialize_slots(layout),
            "rank_writes": rank_writes,
        }

    def _check_1d_rank_local():
        rl_cfg = cfg["flat_rl"]
        full_shape = tuple(rl_cfg["shape"])
        name = rl_cfg["name"]
        dt = _dtype_from_name(rl_cfg["dtype"])
        entries_by_src = {name: [layout_mod.ParamEntry(name, full_shape, dt, name, 0)]}
        tp = 2
        rows_per = full_shape[0] // tp
        slices = [{name: {"full_shape": list(full_shape), "box": [[r * rows_per, rows_per], [0, full_shape[1]]]}} for r in range(tp)]
        boxes0 = layout_mod.normalize_slices(slices[0])
        b = layout_mod.LayoutBuilder(512, 256)
        b.add(layout_mod.local_entry(entries_by_src[name][0], boxes0[name][1]))
        rl_layout = b.build()
        full_t = _tensor_from_raw(rl_cfg["raw_b64"], list(full_shape), rl_cfg["dtype"])
        esz = full_t.element_size()
        half = full_shape[0] // 2
        plans = []
        for s0, n0 in [(0, half), (half, full_shape[0] - half)]:
            f_off = s0 * full_shape[1] * esz
            nbytes = n0 * full_shape[1] * esz
            per_g = [
                _serialize_box_writes(
                    layout_mod.plan_rank_local_writes(entries_by_src, {name: (f_off, nbytes)}, rl_layout, layout_mod.normalize_slices(slices[g]))
                )
                for g in range(tp)
            ]
            plans.append(per_g)
        return {"slots": _serialize_slots(rl_layout), "bucket_size": 512, "plans": plans}

    def _check_single_dp_rpc():
        vLLMHttpServer = vllm_mod.vLLMHttpServer
        nonce = cfg["rpc_nonce"]

        class _FakeEngine:
            def __init__(self, core):
                self.engine_core = core
                self.calls = []

            async def collective_rpc(self, method, timeout=None, args=(), kwargs=None):
                self.calls.append([str(method), timeout, list(args), kwargs])
                return [{"nonce": nonce, "dp_rank": 0, "tp_rank": 0}]

        class _SingleCore:
            core_engines = [b"\x00\x00"]

        class _NoAttrCore:
            core_engines = [b"\x00\x00", b"\x01\x00"]

        results = {}
        for label, core in [("single_core", _SingleCore()), ("no_core", None), ("multi_without_method", _NoAttrCore())]:
            srv = _make_vllm_server(vllm_mod, _FakeEngine(core))
            res = asyncio.run(srv.collective_rpc("ping_ownership", timeout=3.5, args=("a",), kwargs={"k": nonce}))
            results[label] = {"res": res, "direct_calls": srv.engine.calls}
        return results

    def _check_1d_e2e_engine():
        e_cfg = cfg["flat_e2e"]
        full_shape = tuple(e_cfg["shape"])
        name = e_cfg["name"]
        full_t = _tensor_from_raw(e_cfg["raw_b64"], list(full_shape), e_cfg["dtype"])
        half = full_shape[0] // 2
        bucket_size = 1024
        reg: dict[str, _FakeNixlAgent] = {}
        t_engs = [_make_cpu_engine(ce_mod, f"t{i}", reg, bucket_size=bucket_size, is_master=(i == 0)) for i in range(2)]
        g_eng = _make_cpu_engine(ce_mod, "g0", reg, bucket_size=bucket_size)
        try:
            metas = [t.prepare() for t in t_engs] + [g_eng.prepare()]
            tkw, gkw = ce_mod.ShardedNixlCheckpointEngine.build_topology(2, 1, metas)
            for i, t in enumerate(t_engs):
                t.init_process_group(**{k: v[i] for k, v in tkw.items()})
            g_eng.init_process_group(**{k: v[0] for k, v in gkw.items()})
            trainers = []
            for s0, n0 in [(0, half), (half, full_shape[0] - half)]:
                local = full_t[s0 : s0 + n0].contiguous()
                spec = ShardSpec(
                    full_shape=full_shape,
                    place=BlockPlacement(tuple(local.shape), (s0, 0), full_shape),
                    contributes=True,
                )
                trainers.append(_fake_trainer([(name, local, spec)]))
            received: dict[str, str] = {}

            async def _recv():
                async for nm, wt in g_eng.receive_weights(1):
                    received[nm] = _tensor_to_b64(wt)

            async def _run():
                await asyncio.gather(t_engs[0].send_weights(trainers[0], 1), t_engs[1].send_weights(trainers[1], 1), _recv())

            asyncio.run(_run())
            return {"received": received}
        finally:
            for t in t_engs:
                t.agent.close()
            g_eng.agent.close()

    out["contrib_1d"] = _safe_call(_check_1d_contribution)
    out["plan_writes_1d"] = _safe_call(_check_1d_plan_writes)
    out["rank_local_1d"] = _safe_call(_check_1d_rank_local)
    out["single_dp_rpc"] = _safe_call(_check_single_dp_rpc)
    out["e2e_1d"] = _safe_call(_check_1d_e2e_engine)
    return out


def _probe_m1(spec_mod: Any, ce_mod: Any, cfg: dict) -> dict:
    BlockPlacement = spec_mod.BlockPlacement
    ShardSpec = spec_mod.ShardSpec
    cases_out = {}
    for case in cfg["cases"]:
        def _run_case(c=case):
            full_shape = tuple(c["full_shape"])
            local_shape = tuple(c["local_shape"])
            global_offset = tuple(c["global_offset"])
            dt = _dtype_from_name(c["dtype"])
            contributes = bool(c["contributes"])
            name = c["name"]
            # Build engine with a single giant bucket so WriteSlice maps 1:1 to byte runs.
            reg: dict[str, _FakeNixlAgent] = {}
            rollout_dt = dt if dt.is_floating_point else torch.bfloat16
            eng = _make_cpu_engine(ce_mod, "m1_t0", reg, bucket_size=1 << 20, rollout_dtype=rollout_dt)
            try:
                local = torch.zeros(local_shape, dtype=dt)
                spec = ShardSpec(
                    full_shape=full_shape,
                    place=BlockPlacement(local_shape, global_offset, full_shape),
                    contributes=contributes,
                )
                eng._build_layout(_fake_trainer([(name, local, spec)]))
                entry = eng._plan_cache[name]
                slices = entry[1]
                return [[int(s.dst_offset), int(s.src_offset), int(s.length)] for s in slices]
            finally:
                eng.agent.close()

        cases_out[case["id"]] = _safe_call(_run_case)
    return cases_out


def _probe_m2(spec_mod: Any, rollout_base_mod: Any, layout_mod: Any, ce_mod: Any, cfg: dict) -> dict:
    BlockPlacement = spec_mod.BlockPlacement
    ShardSpec = spec_mod.ShardSpec
    RolloutLayout = rollout_base_mod.RolloutLayout

    def _run_named_grid(grid_cfg: dict) -> dict:
        tensors_cfg = grid_cfg["tensors"]
        full_map = {t["name"]: _tensor_from_raw(t["raw_b64"], t["shape"], t["dtype"]) for t in tensors_cfg}
        bucket_size = int(grid_cfg["bucket_size"])
        ranks_cfg = grid_cfg["ranks"]

        per_rank_writes = []
        layout_slots = None
        num_buckets = None
        for idx, rk in enumerate(ranks_cfg):
            reg: dict[str, _FakeNixlAgent] = {}
            eng = _make_cpu_engine(ce_mod, f"m2_t{idx}", reg, bucket_size=bucket_size, align=min(256, bucket_size))
            try:
                records = []
                for t in tensors_cfg:
                    name = t["name"]
                    full_t = full_map[name]
                    spec_entry = rk["slices"][name]
                    lshape = tuple(spec_entry["local_shape"])
                    goff = tuple(spec_entry["global_offset"])
                    sl = tuple(slice(o, o + s) for o, s in zip(goff, lshape, strict=True))
                    local = full_t[sl].contiguous()
                    spec = ShardSpec(
                        full_shape=tuple(full_t.shape),
                        place=BlockPlacement(lshape, goff, tuple(full_t.shape)),
                        contributes=bool(rk["contributes"]),
                    )
                    records.append((name, local, spec))
                lay = eng._build_layout(_fake_trainer(records))
                if layout_slots is None:
                    layout_slots = _serialize_slots(lay)
                    num_buckets = lay.num_buckets
                rank_ws: dict[str, list[list[Any]]] = {}
                for t in tensors_cfg:
                    name = t["name"]
                    rank_ws[name] = _serialize_writes(eng._plan_cache[name][1])
                per_rank_writes.append(rank_ws)
            finally:
                eng.agent.close()
        return {
            "num_buckets": num_buckets,
            "bucket_size": bucket_size,
            "slots": layout_slots,
            "per_rank_writes": per_rank_writes,
        }

    def _run_rank_local_grid(rl_cfg: dict) -> dict:
        tensors_cfg = rl_cfg["tensors"]
        full_map = {t["name"]: _tensor_from_raw(t["raw_b64"], t["shape"], t["dtype"]) for t in tensors_cfg}
        bucket_size = int(rl_cfg["bucket_size"])
        ranks_cfg = rl_cfg["ranks"]
        gen_layouts = [RolloutLayout.from_dict(g) for g in rl_cfg["generators"]]

        per_rank_plans = []
        per_rank_merged = []
        rl_slots = None
        rl_num_buckets = None
        for idx, rk in enumerate(ranks_cfg):
            reg: dict[str, _FakeNixlAgent] = {}
            eng = _make_cpu_engine(ce_mod, f"m2rl_t{idx}", reg, bucket_size=bucket_size)
            try:
                records = []
                for t in tensors_cfg:
                    name = t["name"]
                    full_t = full_map[name]
                    spec_entry = rk["slices"][name]
                    lshape = tuple(spec_entry["local_shape"])
                    goff = tuple(spec_entry["global_offset"])
                    sl = tuple(slice(o, o + s) for o, s in zip(goff, lshape, strict=True))
                    local = full_t[sl].contiguous()
                    spec = ShardSpec(
                        full_shape=tuple(full_t.shape),
                        place=BlockPlacement(lshape, goff, tuple(full_t.shape)),
                        contributes=bool(rk["contributes"]),
                    )
                    records.append((name, local, spec))
                eng._build_layout(_fake_trainer(records))
                rl_key = layout_mod.local_shapes_key(gen_layouts[0].slices)
                rl_lay = eng._rank_local_layout(rl_key, gen_layouts[0])
                if rl_slots is None:
                    rl_slots = _serialize_slots(rl_lay)
                    rl_num_buckets = rl_lay.num_buckets
                rank_gen_plans = []
                raw_plans = []
                for g_idx, gl in enumerate(gen_layouts):
                    peer = types.SimpleNamespace(
                        plan_key=f"p{g_idx}",
                        layout=gl,
                        owns=layout_mod.owned_name_filter(gl),
                    )
                    pl = eng._rank_local_plan(rl_lay, peer)
                    raw_plans.append(pl)
                    rank_gen_plans.append(_serialize_box_writes(pl))
                merged = layout_mod.merge_box_plans(raw_plans)
                per_rank_plans.append(rank_gen_plans)
                per_rank_merged.append(_serialize_box_writes(merged))
            finally:
                eng.agent.close()
        return {
            "num_buckets": rl_num_buckets,
            "bucket_size": bucket_size,
            "slots": rl_slots,
            "per_rank_plans": per_rank_plans,
            "per_rank_merged": per_rank_merged,
        }

    return {
        "named_grids": {g["id"]: _safe_call(lambda g=g: _run_named_grid(g)) for g in cfg["named_grids"]},
        "rank_local_grids": {g["id"]: _safe_call(lambda g=g: _run_rank_local_grid(g)) for g in cfg["rank_local_grids"]},
    }


def _probe_m3(spec_mod: Any, rollout_base_mod: Any, layout_mod: Any, ce_mod: Any, cfg: dict) -> dict:
    BlockPlacement = spec_mod.BlockPlacement
    ShardSpec = spec_mod.ShardSpec
    RolloutLayout = rollout_base_mod.RolloutLayout

    def _run_multitrainer(mt_cfg: dict, wire_mode: str) -> dict:
        bucket_size = int(mt_cfg["bucket_size"])
        steps_cfg = mt_cfg["steps"]
        ranks_cfg = mt_cfg["ranks"]
        gen_cfgs = mt_cfg["generators"]
        n_t = len(ranks_cfg)
        n_g = len(gen_cfgs)

        reg: dict[str, _FakeNixlAgent] = {}
        t_engs = [_make_cpu_engine(ce_mod, f"mt_t{i}", reg, bucket_size=bucket_size, is_master=(i == 0)) for i in range(n_t)]
        g_engs = [_make_cpu_engine(ce_mod, f"mt_g{j}", reg, bucket_size=bucket_size) for j in range(n_g)]
        for j, g in enumerate(g_engs):
            g.set_rollout_layout(RolloutLayout.from_dict(gen_cfgs[j]))
        try:
            metas = [t.prepare() for t in t_engs] + [g.prepare() for g in g_engs]
            tkw, gkw = ce_mod.ShardedNixlCheckpointEngine.build_topology(n_t, n_g, metas)
            for i, t in enumerate(t_engs):
                t.init_process_group(**{k: v[i] for k, v in tkw.items()})
            for j, g in enumerate(g_engs):
                g.init_process_group(**{k: v[j] for k, v in gkw.items()})

            async def _run_all_steps():
                step_results = []
                for step_idx, step in enumerate(steps_cfg, start=1):
                    full_map = {t["name"]: _tensor_from_raw(t["raw_b64"], t["shape"], t["dtype"]) for t in step["tensors"]}
                    trainers = []
                    for rk in ranks_cfg:
                        records = []
                        for t in step["tensors"]:
                            name = t["name"]
                            full_t = full_map[name]
                            se = rk["slices"][name]
                            lshape = tuple(se["local_shape"])
                            goff = tuple(se["global_offset"])
                            sl = tuple(slice(o, o + s) for o, s in zip(goff, lshape, strict=True))
                            local = full_t[sl].contiguous()
                            spec = ShardSpec(
                                full_shape=tuple(full_t.shape),
                                place=BlockPlacement(lshape, goff, tuple(full_t.shape)),
                                contributes=bool(rk["contributes"]),
                            )
                            records.append((name, local, spec))
                        trainers.append(_fake_trainer(records))

                    gens_received: list[dict[str, str]] = [{} for _ in range(n_g)]

                    async def _recv_one(j: int):
                        async for nm, wt in g_engs[j].receive_weights(step_idx):
                            gens_received[j][nm] = _tensor_to_b64(wt)

                    await asyncio.gather(
                        *(t_engs[i].send_weights(trainers[i], step_idx) for i in range(n_t)),
                        *(_recv_one(j) for j in range(n_g)),
                    )
                    step_results.append({
                        "active_wire_format": t_engs[0].active_wire_format,
                        "t_bucket_size": int(t_engs[0].bucket_size),
                        "g_bucket_size": int(g_engs[0].bucket_size),
                        "received": gens_received,
                    })
                return step_results

            return {"wire_mode": wire_mode, "steps": asyncio.run(_run_all_steps())}
        finally:
            for t in t_engs:
                t.agent.close()
            for g in g_engs:
                g.agent.close()

    def _run_padded_staging(ps_cfg: dict) -> dict:
        bucket_size = int(ps_cfg["bucket_size"])
        reg: dict[str, _FakeNixlAgent] = {}
        t_eng = _make_cpu_engine(ce_mod, "ps_t0", reg, bucket_size=bucket_size, is_master=True)
        g_eng = _make_cpu_engine(ce_mod, "ps_g0", reg, bucket_size=bucket_size)
        try:
            metas = [t_eng.prepare(), g_eng.prepare()]
            tkw, gkw = ce_mod.ShardedNixlCheckpointEngine.build_topology(1, 1, metas)
            t_eng.init_process_group(**{k: v[0] for k, v in tkw.items()})
            g_eng.init_process_group(**{k: v[0] for k, v in gkw.items()})

            async def _run_all_ps():
                step_results = []
                for step_idx, step in enumerate(ps_cfg["steps"], start=1):
                    w0_local = _tensor_from_raw(step["w0_raw_b64"], step["w0_local_shape"], "bfloat16")
                    w1_full = _tensor_from_raw(step["w1_raw_b64"], step["w1_shape"], "bfloat16")
                    records = [
                        (
                            "model.layers.0.w0",
                            w0_local.reshape(-1),
                            ShardSpec(
                                full_shape=tuple(step["w0_full_shape"]),
                                place=BlockPlacement(
                                    tuple(step["w0_local_shape"]),
                                    (0, 0),
                                    tuple(step["w0_full_shape"]),
                                ),
                                contributes=True,
                            ),
                        ),
                        (
                            "model.layers.0.w1",
                            w1_full.reshape(-1),
                            ShardSpec(full_shape=tuple(w1_full.shape), place=0, contributes=True),
                        ),
                    ]
                    received: dict[str, torch.Tensor] = {}

                    async def _recv():
                        async for meta, buf in g_eng._receive_chunks(step_idx):
                            received[meta.name] = buf.view(meta.dtype).view(meta.shape).clone()

                    await asyncio.gather(t_eng.send_weights(_fake_trainer(records), step_idx), _recv())
                    step_results.append({
                        "active_wire_format": t_eng.active_wire_format,
                        "t_bucket_size": int(t_eng.bucket_size),
                        "g_bucket_size": int(g_eng.bucket_size),
                        "t_buf_len": int(t_eng.bufs[0].numel()),
                        "g_buf_len": int(g_eng.bufs[0].numel()),
                        "w0_col0_b64": _tensor_to_b64(received["model.layers.0.w0"][:, :1]),
                        "w1_b64": _tensor_to_b64(received["model.layers.0.w1"]),
                    })
                return step_results

            return {"steps": asyncio.run(_run_all_ps())}
        finally:
            t_eng.agent.close()
            g_eng.agent.close()

    return {
        "named_multitrainer": _safe_call(lambda: _run_multitrainer(cfg["named_multitrainer"], "named_tensors")),
        "rank_local_multitrainer": _safe_call(
            lambda: _run_multitrainer(cfg["rank_local_multitrainer"], "rank_local_named_tensors")
        ),
        "padded_staging": _safe_call(lambda: _run_padded_staging(cfg["padded_staging"])),
    }


def _probe_m4(vllm_mod: Any, cfg: dict) -> dict:
    vLLMHttpServer = vllm_mod.vLLMHttpServer
    out: dict[str, Any] = {}

    for case in cfg["cases"]:
        def _run_rpc_case(c=case):
            per_engine = c["per_engine"]
            method = c["method"]
            timeout = c["timeout"]
            args = tuple(c["args"])
            kwargs = c["kwargs"]

            class _FakeMultiDPCore:
                core_engines = [bytes([i, 0]) for i in range(len(per_engine))]

                def __init__(self):
                    self.calls = []

                async def call_utility_all_async(self, util_name, m, to, a, kw):
                    self.calls.append([util_name, str(m), to, list(a), kw])
                    return per_engine

            class _FakeEngine:
                def __init__(self, core):
                    self.engine_core = core
                    self.direct_calls = []

                async def collective_rpc(self, method, timeout=None, args=(), kwargs=None):
                    self.direct_calls.append([str(method), timeout, list(args), kwargs])
                    return per_engine[0] if per_engine else []

            dp_core = _FakeMultiDPCore()
            srv = _make_vllm_server(vllm_mod, _FakeEngine(dp_core))
            res = asyncio.run(srv.collective_rpc(method, timeout=timeout, args=args, kwargs=kwargs))
            return {
                "result": res,
                "all_calls": dp_core.calls,
                "direct_calls": srv.engine.direct_calls,
            }

        out[case["id"]] = _safe_call(_run_rpc_case)

    def _run_err_case():
        err_msg = cfg["error_message"]

        class _ErrCore:
            core_engines = [b"\x00\x00", b"\x01\x00"]

            async def call_utility_all_async(self, util_name, m, to, a, kw):
                raise RuntimeError(err_msg)

        class _FakeEngine:
            def __init__(self, core):
                self.engine_core = core

            async def collective_rpc(self, method, timeout=None, args=(), kwargs=None):
                return []

        srv = _make_vllm_server(vllm_mod, _FakeEngine(_ErrCore()))
        try:
            res = asyncio.run(srv.collective_rpc("get_weight_ownership"))
            return {"raised": False, "returned": res}
        except RuntimeError as exc:
            return {"raised": True, "type": "RuntimeError", "message": str(exc)}

    out["error_propagation"] = _safe_call(_run_err_case)
    return out


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    inp = json.loads(Path(args.input).read_text(encoding="utf-8"))
    verl_dir = _find_snapshot_verl_dir()

    observations: dict[str, Any] = {"run_nonce": inp["run_nonce"]}

    layout_env = _safe_call(lambda: _install_verl_layout_env(verl_dir))
    vllm_env = _safe_call(lambda: _load_vllm_async_server(verl_dir))

    if not layout_env["ok"]:
        observations["layout_import_error"] = layout_env["error"]
    if not vllm_env["ok"]:
        observations["vllm_import_error"] = vllm_env["error"]

    if layout_env["ok"] and vllm_env["ok"]:
        spec_mod, rollout_base_mod, layout_mod, ce_mod = layout_env["data"]
        vllm_mod = vllm_env["data"]
        observations["hard_gate"] = _probe_hard_gate(
            spec_mod, rollout_base_mod, layout_mod, ce_mod, vllm_mod, inp["hard_gate"]
        )
        observations["m1"] = _probe_m1(spec_mod, ce_mod, inp["m1"])
        observations["m2"] = _probe_m2(spec_mod, rollout_base_mod, layout_mod, ce_mod, inp["m2"])
        observations["m3"] = _probe_m3(spec_mod, rollout_base_mod, layout_mod, ce_mod, inp["m3"])
        observations["m4"] = _probe_m4(vllm_mod, inp["m4"])
    elif vllm_env["ok"]:
        # Still record M4 observations even if layout import failed (hard gate will still zero out).
        observations["m4"] = _probe_m4(vllm_env["data"], inp["m4"])

    Path(args.output).write_text(json.dumps(observations, ensure_ascii=False), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
