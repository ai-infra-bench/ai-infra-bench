#!/usr/bin/env python3
"""Unprivileged observation-only worker for verl-sharded-p2p-checkpoint-engine.

Runs under uid=65534 with read-only access to the candidate verl snapshot.
Does NOT compute expected answers or pass/fail verdicts; returns raw
observations (tensor byte digests, shapes, dtypes, metrics, exception types)
for trusted root-only grading in grade.py.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import os
import sys
import time
import traceback
from types import SimpleNamespace
from typing import Any

import torch


def _sha256_tensor(t: torch.Tensor) -> str:
    raw = t.detach().contiguous().cpu().view(-1).view(torch.uint8).numpy().tobytes()
    return hashlib.sha256(raw).hexdigest()


def _summarize_tensors(tensors: dict[str, torch.Tensor]) -> dict[str, dict[str, Any]]:
    return {
        k: {
            "shape": list(v.shape),
            "dtype": str(v.dtype),
            "sha256": _sha256_tensor(v),
        }
        for k, v in sorted(tensors.items())
    }


def _gen_tensor(seed: int, shape: list[int], dtype_str: str) -> torch.Tensor:
    g = torch.Generator(device="cpu")
    g.manual_seed(int(seed))
    dtype = getattr(torch, dtype_str.removeprefix("torch."))
    return torch.randn(shape, generator=g, dtype=torch.float32).to(dtype)


class _FakeFSDPTrainer:
    """Deterministic Shard(0) + replicated FSDP2-like exporter."""

    def __init__(
        self,
        full_tensors: dict[str, torch.Tensor],
        rank: int,
        world_size: int,
        model_type: str = "qwen3",
    ) -> None:
        self.full_tensors = full_tensors
        self.rank = rank
        self.world_size = world_size
        self.model_config = SimpleNamespace(hf_config=SimpleNamespace(model_type=model_type))

    def get_per_tensor_param_shard(self):
        from verl.workers.engine.spec import BlockPlacement, ShardSpec

        def _gen():
            for name, full in self.full_tensors.items():
                if full.ndim >= 1 and full.shape[0] % self.world_size == 0 and full.shape[0] >= self.world_size:
                    rows = full.shape[0] // self.world_size
                    start = self.rank * rows
                    local = full[start : start + rows].contiguous()
                    local_shape = (rows, *full.shape[1:])
                    global_off = (start, *([0] * (full.ndim - 1)))
                    place = BlockPlacement(
                        local_shape=local_shape,
                        global_offset=global_off,
                        full_shape=tuple(full.shape),
                    )
                    spec = ShardSpec(full_shape=tuple(full.shape), place=place, contributes=True)
                else:
                    local = full.contiguous()
                    place = BlockPlacement(
                        local_shape=tuple(full.shape),
                        global_offset=tuple([0] * full.ndim),
                        full_shape=tuple(full.shape),
                    )
                    spec = ShardSpec(full_shape=tuple(full.shape), place=place, contributes=(self.rank == 0))
                yield name, local, spec

        return _gen(), None


class _FakeMegatronTrainer:
    """Deterministic Megatron get_per_tensor_param_hf_shard exporter with interleaved blocks."""

    def __init__(
        self,
        full_tensors: dict[str, torch.Tensor],
        rank: int,
        world_size: int,
        model_type: str = "qwen3",
        block: int = 8,
    ) -> None:
        self.full_tensors = full_tensors
        self.rank = rank
        self.world_size = world_size
        self.block = block
        self.model_config = SimpleNamespace(hf_config=SimpleNamespace(model_type=model_type))

    def get_per_tensor_param_hf_shard(self, with_indices: bool = True):
        def _gen():
            for name, full in self.full_tensors.items():
                flat = full.contiguous().view(-1)
                n_blocks = flat.numel() // self.block
                idx = torch.cat(
                    [
                        torch.arange(b * self.block, (b + 1) * self.block, dtype=torch.int64)
                        for b in range(self.rank, n_blocks, self.world_size)
                    ]
                )
                vals = flat.index_select(0, idx).contiguous()
                counts = torch.tensor([vals.numel()], dtype=torch.int64)
                yield (
                    name,
                    [(name, tuple(full.shape))],
                    str(full.dtype),
                    counts,
                    idx if with_indices else None,
                    vals,
                    None,
                )

        return _gen(), None


async def _run_sync_round(
    engine_cls: Any,
    trainers: list[Any],
    trainer_models: list[object],
    generators: list[Any],
    step: int,
):
    metas = [t.prepare() for t in trainers] + [g.prepare() for g in generators]
    tkw, gkw = engine_cls.build_topology(len(trainers), len(generators), metas)
    for i, t in enumerate(trainers):
        t.init_process_group(**{k: v[i] for k, v in tkw.items()})
    for j, g in enumerate(generators):
        g.init_process_group(**{k: v[j] for k, v in gkw.items()})

    async def _recv_all(gen: Any) -> dict[str, torch.Tensor]:
        out: dict[str, torch.Tensor] = {}
        async for name, w in gen.receive_weights(global_steps=step):
            out[name] = w.clone()
        return out

    send_tasks = [
        asyncio.create_task(t.send_weights(m, global_steps=step)) for t, m in zip(trainers, trainer_models, strict=True)
    ]
    recv_tasks = [asyncio.create_task(_recv_all(g)) for g in generators]
    all_tasks = [*send_tasks, *recv_tasks]
    try:
        results = await asyncio.gather(*all_tasks)
    finally:
        for task in all_tasks:
            if not task.done():
                task.cancel()
        await asyncio.gather(*all_tasks, return_exceptions=True)
    return results[: len(trainers)], results[len(trainers) :]


def _make_engines(
    num_trainers: int,
    num_generators: int,
    bucket_size: int = 1024,
    trainer_extra: dict[str, Any] | None = None,
    gen_extra: dict[str, Any] | None = None,
):
    from verl.checkpoint_engine import CheckpointEngineRegistry

    trainers = [
        CheckpointEngineRegistry.new(
            "sharded_p2p",
            bucket_size=bucket_size,
            is_master=(r == 0),
            device="cpu",
            p2p_backend="loopback",
            **(trainer_extra or {}),
        )
        for r in range(num_trainers)
    ]
    generators = [
        CheckpointEngineRegistry.new(
            "sharded_p2p",
            bucket_size=bucket_size,
            is_master=False,
            device="cpu",
            p2p_backend="loopback",
            **(gen_extra or {}),
        )
        for _ in range(num_generators)
    ]
    return trainers, generators


def scenario_registry_and_guards(_cfg: dict[str, Any]) -> dict[str, Any]:
    from omegaconf import OmegaConf

    import verl.checkpoint_engine as ce_mod
    from verl.checkpoint_engine import CheckpointEngineRegistry

    obs: dict[str, Any] = {
        "has_sharded_p2p_in_registry": "sharded_p2p" in CheckpointEngineRegistry._registry,
        "has_sharded_nixl_in_registry": "sharded_nixl" in CheckpointEngineRegistry._registry,
        "exported_class_matches_registry": (
            getattr(ce_mod, "ShardedP2PCheckpointEngine", None) is not None
            and CheckpointEngineRegistry._registry.get("sharded_p2p")
            is getattr(ce_mod, "ShardedP2PCheckpointEngine", None)
        ),
    }

    try:
        import verl.checkpoint_engine.sharded_p2p_layout as layout_mod

        obs["layout_module_importable"] = True
        obs["layout_exports_build_bucket_layout"] = (
            hasattr(layout_mod, "build_bucket_layout")
            and "build_bucket_layout" in getattr(layout_mod, "__all__", [])
        )
    except Exception as exc:
        obs["layout_module_importable"] = False
        obs["layout_import_error"] = f"{type(exc).__name__}: {exc}"

    # Check LoRA guard in validate_config for sharded_p2p
    try:
        from verl.trainer.utils.config import validate_config

        cfg = OmegaConf.create(
            {
                "algorithm": {"adv_estimator": "gae"},
                "data": {"train_batch_size": 8, "max_prompt_length": 16, "max_response_length": 16},
                "actor_rollout_ref": {
                    "model": {"path": "dummy", "lora_rank": 8},
                    "actor": {
                        "_target_": "verl.workers.config.FSDPActorConfig",
                        "strategy": "fsdp2",
                        "rollout_n": 1,
                        "ppo_mini_batch_size": 8,
                        "ppo_micro_batch_size_per_gpu": 1,
                        "use_dynamic_bsz": True,
                        "use_kl_loss": False,
                        "kl_loss_coef": 0.0,
                        "ulysses_sequence_parallel_size": 1,
                        "policy_loss": {"loss_mode": "vanilla"},
                    },
                    "rollout": {
                        "name": "sglang",
                        "n": 1,
                        "val_kwargs": {"do_sample": False},
                        "checkpoint_engine": {"backend": "sharded_p2p"},
                    },
                },
                "critic": {"enable": False},
                "reward_model": {"enable": False},
                "trainer": {"n_gpus_per_node": 1, "nnodes": 1},
            }
        )
        try:
            validate_config(cfg, use_reference_policy=False, use_critic=False)
            obs["lora_guard_exc"] = None
        except Exception as exc:
            obs["lora_guard_exc"] = type(exc).__name__
            obs["lora_guard_msg"] = str(exc)
    except Exception as exc:
        obs["lora_guard_setup_error"] = f"{type(exc).__name__}: {exc}"

    return obs


def scenario_multi_trainer_oversized(cfg: dict[str, Any]) -> dict[str, Any]:
    from verl.checkpoint_engine import ShardedP2PCheckpointEngine

    full = {
        spec["name"]: _gen_tensor(spec["seed"], spec["shape"], spec["dtype"])
        for spec in cfg["tensors"]
    }
    trainers, gens = _make_engines(
        num_trainers=2,
        num_generators=3,
        bucket_size=int(cfg["bucket_size"]),
        trainer_extra={"align": 64},
        gen_extra={"align": 64},
    )
    models = [_FakeFSDPTrainer(full, r, 2) for r in range(2)]
    steps_obs: list[dict[str, Any]] = []
    try:
        for step in (1, 2, 3):
            t_res, g_res = asyncio.run(_run_sync_round(ShardedP2PCheckpointEngine, trainers, models, gens, step=step))
            steps_obs.append(
                {
                    "step": step,
                    "master_metrics": t_res[0],
                    "non_master_is_none": t_res[1] is None,
                    "generators": [_summarize_tensors(g_out) for g_out in g_res],
                }
            )
    finally:
        for e in [*trainers, *gens]:
            e.close()
    return {"steps": steps_obs}


def scenario_rank_local_tp2(cfg: dict[str, Any]) -> dict[str, Any]:
    from verl.checkpoint_engine import ShardedP2PCheckpointEngine
    from verl.workers.rollout.base import RolloutLayout

    full = {
        spec["name"]: _gen_tensor(spec["seed"], spec["shape"], spec["dtype"])
        for spec in cfg["tensors"]
    }
    runs: dict[str, Any] = {}
    for num_trainers in (1, 2):
        trainers, gens = _make_engines(
            num_trainers=num_trainers,
            num_generators=2,
            bucket_size=int(cfg["bucket_size"]),
            trainer_extra={"align": 64},
            gen_extra={"align": 64},
        )
        for tp_rank, g in enumerate(gens):
            slices = {
                "model.layers.0.self_attn.q_proj.weight": {
                    "full_shape": [32, 32],
                    "box": [[tp_rank * 16, 16], [0, 32]],
                },
                "model.layers.0.self_attn.o_proj.weight": {
                    "full_shape": [32, 32],
                    "box": [[0, 32], [tp_rank * 16, 16]],
                },
            }
            g.set_rollout_layout(
                RolloutLayout(
                    tp_size=2,
                    tp_rank=tp_rank,
                    wire_formats=["named_tensors", "rank_local_named_tensors"],
                    slices=slices,
                )
            )
        models = [_FakeFSDPTrainer(full, r, num_trainers) for r in range(num_trainers)]
        step_results = []
        try:
            for step in (1, 2):
                t_res, g_res = asyncio.run(
                    _run_sync_round(ShardedP2PCheckpointEngine, trainers, models, gens, step=step)
                )
                step_results.append(
                    {
                        "step": step,
                        "rank_local_metric": (t_res[0] or {}).get("checkpoint_engine/rank_local"),
                        "generators": [_summarize_tensors(g_out) for g_out in g_res],
                    }
                )
        finally:
            for e in [*trainers, *gens]:
                e.close()
        runs[f"t{num_trainers}"] = step_results
    return {"runs": runs}


def scenario_moe_and_megatron_grouped(cfg: dict[str, Any]) -> dict[str, Any]:
    from verl.checkpoint_engine import ShardedP2PCheckpointEngine
    from verl.workers.rollout.base import RolloutLayout

    # Part A: FSDP fused MoE + EP=2 ownership
    full_fsdp = {
        spec["name"]: _gen_tensor(spec["seed"], spec["shape"], spec["dtype"])
        for spec in cfg["fsdp_moe_tensors"]
    }
    trainers, gens = _make_engines(num_trainers=2, num_generators=2, bucket_size=4096)
    for ep_rank, g in enumerate(gens):
        g.set_rollout_layout(
            RolloutLayout(
                ep_size=2,
                ep_rank=ep_rank,
                local_experts={0: [ep_rank * 2, ep_rank * 2 + 1]},
            )
        )
    models = [_FakeFSDPTrainer(full_fsdp, r, 2, model_type="qwen3_moe") for r in range(2)]
    try:
        _t_res, g_res = asyncio.run(_run_sync_round(ShardedP2PCheckpointEngine, trainers, models, gens, step=1))
        fsdp_obs = [_summarize_tensors(g_out) for g_out in g_res]
    finally:
        for e in [*trainers, *gens]:
            e.close()

    # Part B: Megatron indexed HF-shard export (2D tensors, 2 steps)
    full_mt = {
        spec["name"]: _gen_tensor(spec["seed"], spec["shape"], spec["dtype"])
        for spec in cfg["megatron_2d_tensors"]
    }
    mt_trainers, mt_gens = _make_engines(num_trainers=2, num_generators=2, bucket_size=512)
    mt_models = [_FakeMegatronTrainer(full_mt, r, 2) for r in range(2)]
    mt_2d_obs = []
    try:
        for step in (1, 2):
            _t_res, g_res = asyncio.run(_run_sync_round(ShardedP2PCheckpointEngine, mt_trainers, mt_models, mt_gens, step=step))
            mt_2d_obs.append([_summarize_tensors(g_out) for g_out in g_res])
    finally:
        for e in [*mt_trainers, *mt_gens]:
            e.close()

    # Part C: Grouped 3D MoE Megatron HF-shard export with ETP=2 coalescing + EP=2 ownership
    full_grouped = {
        spec["name"]: _gen_tensor(spec["seed"], spec["shape"], spec["dtype"])
        for spec in cfg["megatron_grouped_moe_tensors"]
    }
    grp_trainers, grp_gens = _make_engines(num_trainers=2, num_generators=2, bucket_size=4096)
    for ep_rank, g in enumerate(grp_gens):
        g.set_rollout_layout(
            RolloutLayout(
                ep_size=2,
                ep_rank=ep_rank,
                local_experts={0: [ep_rank * 2, ep_rank * 2 + 1]},
            )
        )
    grp_models = [_FakeMegatronTrainer(full_grouped, r, 2, model_type="qwen3_moe", block=8) for r in range(2)]
    try:
        _t_res, g_res = asyncio.run(_run_sync_round(ShardedP2PCheckpointEngine, grp_trainers, grp_models, grp_gens, step=1))
        grouped_obs = [_summarize_tensors(g_out) for g_out in g_res]
    finally:
        for e in [*grp_trainers, *grp_gens]:
            e.close()

    return {
        "fsdp_moe": fsdp_obs,
        "megatron_2d": mt_2d_obs,
        "megatron_grouped_moe": grouped_obs,
    }


def scenario_write_failure_and_retry(cfg: dict[str, Any]) -> dict[str, Any]:
    from verl.checkpoint_engine import ShardedP2PCheckpointEngine
    from verl.plugin.platform.p2p import P2PEngine
    from verl.plugin.platform.p2p.backends.loopback import LoopbackEngine

    state = {"fail_writes": True, "quiesce_calls": 0, "write_calls": 0}

    class _FaultInjectingEngine(P2PEngine):
        def __init__(self, *, is_trainer: bool) -> None:
            super().__init__(role="target", device="cpu")
            self._inner = LoopbackEngine(role="target", device="cpu")
            self._is_trainer = is_trainer

        def register(self, tensor):
            return self._inner.register(tensor)

        def unregister(self, mem):
            self._inner.unregister(mem)

        def connect_info(self):
            return self._inner.connect_info()

        def add_peer(self, info):
            return self._inner.add_peer(info)

        def invalidate_peer(self, peer):
            self._inner.invalidate_peer(peer)

        async def read_ranges(self, mem, region, ranges):
            await self._inner.read_ranges(mem, region, ranges)

        async def write_ranges(self, mem, region, ranges):
            if self._is_trainer:
                state["write_calls"] += 1
                if state["fail_writes"]:
                    await asyncio.sleep(0.02)
                    raise RuntimeError("injected P2P WRITE failure")
            await self._inner.write_ranges(mem, region, ranges)

        def quiesce(self, timeout=60.0):
            if self._is_trainer:
                state["quiesce_calls"] += 1
            self._inner.quiesce(timeout)

        def close(self):
            self._inner.close()

    full = {
        spec["name"]: _gen_tensor(spec["seed"], spec["shape"], spec["dtype"])
        for spec in cfg["tensors"]
    }
    options = {"ack_timeout_s": 2.0, "notif_timeout_s": 2.0}
    trainers = [
        ShardedP2PCheckpointEngine(
            bucket_size=1024,
            is_master=True,
            device="cpu",
            p2p_backend="loopback",
            engine_factory=lambda: _FaultInjectingEngine(is_trainer=True),
            **options,
        )
    ]
    gens = [
        ShardedP2PCheckpointEngine(
            bucket_size=1024,
            is_master=False,
            device="cpu",
            p2p_backend="loopback",
            engine_factory=lambda: _FaultInjectingEngine(is_trainer=False),
            **options,
        )
    ]
    models = [_FakeFSDPTrainer(full, 0, 1)]
    obs: dict[str, Any] = {}

    async def _run_failed_round():
        metas = [t.prepare() for t in trainers] + [g.prepare() for g in gens]
        tkw, gkw = ShardedP2PCheckpointEngine.build_topology(1, 1, metas)
        trainers[0].init_process_group(**{k: v[0] for k, v in tkw.items()})
        gens[0].init_process_group(**{k: v[0] for k, v in gkw.items()})

        yielded: dict[str, torch.Tensor] = {}

        async def _recv():
            async for name, w in gens[0].receive_weights(global_steps=1):
                yielded[name] = w.clone()
            return yielded

        send_task = asyncio.create_task(trainers[0].send_weights(models[0], global_steps=1))
        recv_task = asyncio.create_task(_recv())
        try:
            send_exc_name = None
            send_exc_msg = ""
            try:
                await send_task
            except Exception as exc:
                send_exc_name = type(exc).__name__
                send_exc_msg = str(exc)
            # Give generator a short window to verify it did NOT receive a spurious ready notification.
            # Distinguish normal completion (premature ready) from fail-closed error propagation.
            await asyncio.sleep(0.15)
            recv_exc_name = None
            recv_exc_msg = ""
            if recv_task.done():
                if recv_task.cancelled():
                    recv_exc_name = "CancelledError"
                    recv_done_prematurely = False
                else:
                    recv_exc = recv_task.exception()
                    if recv_exc is not None:
                        recv_exc_name = type(recv_exc).__name__
                        recv_exc_msg = str(recv_exc)
                        recv_done_prematurely = False
                    else:
                        recv_done_prematurely = True
            else:
                recv_done_prematurely = False
            yielded_count = len(yielded)
            return {
                "send_exc": send_exc_name,
                "send_exc_msg": send_exc_msg,
                "recv_exc": recv_exc_name,
                "recv_exc_msg": recv_exc_msg,
                "recv_done_prematurely": recv_done_prematurely,
                "yielded_count_on_fail": yielded_count,
            }
        finally:
            if not recv_task.done():
                recv_task.cancel()
            await asyncio.gather(send_task, recv_task, return_exceptions=True)

    try:
        obs["first_attempt"] = asyncio.run(_run_failed_round())
        state["fail_writes"] = False
        _t_res, g_res = asyncio.run(_run_sync_round(ShardedP2PCheckpointEngine, trainers, models, gens, step=1))
        obs["retry_quiesce_calls"] = state["quiesce_calls"]
        obs["retry_tensors"] = _summarize_tensors(g_res[0])
    finally:
        for e in [*trainers, *gens]:
            e.close()
    return obs


def scenario_asymmetric_peer_and_device_staging(cfg: dict[str, Any]) -> dict[str, Any]:
    from verl.checkpoint_engine import ShardedP2PCheckpointEngine
    from verl.plugin.platform import platform_manager
    from verl.plugin.platform.p2p import P2PEngine
    from verl.plugin.platform.p2p.backends.loopback import LoopbackEngine
    from verl.workers.rollout.vllm.utils import bucketed_weight_transfer as bwt_mod

    class _EndpointOnlyEngine(P2PEngine):
        """Strict P2PEngine without any .name attribute."""

        def __init__(self, *, host_roce_only: bool = False, reject_fake_npu: bool = False) -> None:
            super().__init__(role="target", device="cpu")
            self._inner = LoopbackEngine(role="target", device="cpu")
            if host_roce_only:
                self._host_roce_only = True
            self._reject_fake_npu = reject_fake_npu

        def register(self, tensor):
            if self._reject_fake_npu and getattr(tensor, "_fake_npu_device", False):
                raise RuntimeError("HIXL Host RoCE mode does not support Device HBM registration")
            return self._inner.register(tensor)

        def unregister(self, mem):
            self._inner.unregister(mem)

        def connect_info(self):
            return self._inner.connect_info()

        def add_peer(self, info):
            return self._inner.add_peer(info)

        def invalidate_peer(self, peer):
            self._inner.invalidate_peer(peer)

        async def read_ranges(self, mem, region, ranges):
            await self._inner.read_ranges(mem, region, ranges)

        async def write_ranges(self, mem, region, ranges):
            await self._inner.write_ranges(mem, region, ranges)

        def quiesce(self, timeout=60.0):
            self._inner.quiesce(timeout)

        def close(self):
            self._inner.close()

    full = {
        spec["name"]: _gen_tensor(spec["seed"], spec["shape"], spec["dtype"])
        for spec in cfg["tensors"]
    }
    obs: dict[str, Any] = {}
    orig_platform = platform_manager._current_platform
    orig_zeros = torch.zeros

    def _safe_zeros(*args, **kwargs):
        if isinstance(kwargs.get("device"), str) and kwargs["device"].startswith("npu"):
            kwargs = {**kwargs, "device": "cpu"}
        return orig_zeros(*args, **kwargs)

    # Sub-check A: Endpoint-only P2PEngine (no .name) + device="npu" delegates to alloc_p2p_device
    dev_alloc_calls: list[int] = []
    host_alloc_calls: list[int] = []

    class _FakeNpuPlatform:
        device_name = "npu"
        vendor_name = "huawei"

        def __init__(self, available: bool) -> None:
            self._available = available

        def is_available(self) -> bool:
            return self._available

        def current_device(self) -> int:
            return 0

        def synchronize(self) -> None:
            pass

        def alloc_p2p_device(self, nbytes: int) -> torch.Tensor:
            dev_alloc_calls.append(nbytes)
            t = orig_zeros(nbytes, dtype=torch.uint8, device="cpu")
            t._fake_npu_device = True
            return t

        def alloc_pinned_host(self, nbytes: int) -> torch.Tensor:
            host_alloc_calls.append(nbytes)
            return orig_zeros(nbytes, dtype=torch.uint8, device="cpu")

    try:
        platform_manager._current_platform = _FakeNpuPlatform(available=False)
        trainers = [
            ShardedP2PCheckpointEngine(
                bucket_size=1024,
                is_master=True,
                device="npu",
                p2p_backend="loopback",
                engine_factory=lambda: _EndpointOnlyEngine(),
            )
        ]
        gens = [
            ShardedP2PCheckpointEngine(
                bucket_size=1024,
                is_master=False,
                device="npu",
                p2p_backend="loopback",
                engine_factory=lambda: _EndpointOnlyEngine(),
            )
        ]
        try:
            _t_res, g_res = asyncio.run(
                _run_sync_round(ShardedP2PCheckpointEngine, trainers, [_FakeFSDPTrainer(full, 0, 1)], gens, step=1)
            )
            obs["endpoint_only_tensors"] = _summarize_tensors(g_res[0])
            obs["endpoint_only_dev_alloc_calls"] = list(dev_alloc_calls)
        finally:
            for e in [*trainers, *gens]:
                e.close()

        # Sub-check B: device="auto" on Host-RoCE-only switches to alloc_pinned_host; explicit device="npu" raises
        dev_alloc_calls.clear()
        host_alloc_calls.clear()
        platform_manager._current_platform = _FakeNpuPlatform(available=True)
        torch.zeros = _safe_zeros  # type: ignore[assignment]
        t_auto = [
            ShardedP2PCheckpointEngine(
                bucket_size=1024,
                is_master=True,
                device="auto",
                p2p_backend="auto",
                engine_factory=lambda: _EndpointOnlyEngine(host_roce_only=True, reject_fake_npu=True),
            )
        ]
        g_auto = [
            ShardedP2PCheckpointEngine(
                bucket_size=1024,
                is_master=False,
                device="auto",
                p2p_backend="auto",
                engine_factory=lambda: _EndpointOnlyEngine(host_roce_only=True, reject_fake_npu=True),
            )
        ]
        try:
            _t_res, g_res = asyncio.run(
                _run_sync_round(ShardedP2PCheckpointEngine, t_auto, [_FakeFSDPTrainer(full, 0, 1)], g_auto, step=1)
            )
            obs["auto_host_roce_tensors"] = _summarize_tensors(g_res[0])
            obs["auto_host_roce_devices"] = [t_auto[0].device, g_auto[0].device]
            obs["auto_host_roce_dev_alloc_calls"] = list(dev_alloc_calls)
            obs["auto_host_roce_host_alloc_calls"] = list(host_alloc_calls)
        finally:
            for e in [*t_auto, *g_auto]:
                e.close()

        # Explicit device="npu" must fail rather than silently falling back to cpu
        dev_alloc_calls.clear()
        host_alloc_calls.clear()
        eng_explicit = ShardedP2PCheckpointEngine(
            bucket_size=1024,
            is_master=True,
            device="npu",
            p2p_backend="auto",
            engine_factory=lambda: _EndpointOnlyEngine(host_roce_only=True, reject_fake_npu=True),
        )
        try:
            try:
                eng_explicit.prepare()
                obs["explicit_npu_exc"] = None
            except Exception as exc:
                obs["explicit_npu_exc"] = type(exc).__name__
                obs["explicit_npu_msg"] = str(exc)
            obs["explicit_npu_device_after"] = eng_explicit.device
            obs["explicit_npu_host_alloc_calls"] = list(host_alloc_calls)
        finally:
            eng_explicit.close()
    finally:
        torch.zeros = orig_zeros  # type: ignore[assignment]
        platform_manager._current_platform = orig_platform

    # Sub-check C: BucketedWeightSender._direct_send_large_weight stages CPU tensor to accelerator in IPC mode
    moved_to_devices: list[str] = []
    reduced_marker: list[bool] = []

    class _FakeCpuWeight:
        def __init__(self) -> None:
            self.device = SimpleNamespace(type="cpu")
            self.shape = torch.Size([4, 4])
            self.dtype = torch.bfloat16
            self.staged = False

        def to(self, *args, **kwargs):
            dev = args[0] if args else kwargs.get("device", "")
            moved_to_devices.append(str(dev))
            out = _FakeCpuWeight()
            out.device = SimpleNamespace(type="cuda")
            out.staged = True
            return out

    orig_dev_name = bwt_mod.get_device_name
    orig_dev_id = bwt_mod.get_device_id
    orig_torch_dev = bwt_mod.get_torch_device
    orig_reduce = bwt_mod.reduce_tensor
    try:
        bwt_mod.get_device_name = lambda: "cuda"
        bwt_mod.get_device_id = lambda: 0
        bwt_mod.get_torch_device = lambda: SimpleNamespace(synchronize=lambda: None)

        def _fake_reduce(w):
            reduced_marker.append(bool(getattr(w, "staged", False)))
            return ("fake_rebuild", ())

        bwt_mod.reduce_tensor = _fake_reduce
        sender = object.__new__(bwt_mod.BucketedWeightSender)
        sender.use_shm = False
        sent_payloads: list[dict[str, Any]] = []
        sender._request = lambda payload: sent_payloads.append(payload)  # type: ignore[method-assign]
        sender._direct_send_large_weight("big.weight", _FakeCpuWeight())  # type: ignore[arg-type]
        obs["large_weight_ipc"] = {
            "moved_to_devices": moved_to_devices,
            "reduced_was_staged": reduced_marker,
            "sent_count": len(sent_payloads),
        }
    finally:
        bwt_mod.get_device_name = orig_dev_name
        bwt_mod.get_device_id = orig_dev_id
        bwt_mod.get_torch_device = orig_torch_dev
        bwt_mod.reduce_tensor = orig_reduce

    return obs


SCENARIO_RUNNERS = {
    "registry_and_guards": scenario_registry_and_guards,
    "multi_trainer_oversized": scenario_multi_trainer_oversized,
    "rank_local_tp2": scenario_rank_local_tp2,
    "moe_and_megatron_grouped": scenario_moe_and_megatron_grouped,
    "write_failure_and_retry": scenario_write_failure_and_retry,
    "asymmetric_peer_and_device_staging": scenario_asymmetric_peer_and_device_staging,
}


def main() -> int:
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    challenge_path = args.input
    output_path = args.output

    with open(challenge_path, "r", encoding="utf-8") as fh:
        challenge = json.load(fh)

    scenarios: dict[str, Any] = {}
    errors: dict[str, str] = {}
    timings: dict[str, float] = {}

    for name, runner in SCENARIO_RUNNERS.items():
        t0 = time.monotonic()
        try:
            scenarios[name] = runner(challenge.get("scenarios", {}).get(name, {}))
        except Exception:
            errors[name] = traceback.format_exc()
        timings[name] = round(time.monotonic() - t0, 4)

    payload = {
        "run_nonce": challenge["run_nonce"],
        "scenarios": scenarios,
        "errors": errors,
        "timings": timings,
    }
    tmp_path = f"{output_path}.tmp.{os.getpid()}"
    with open(tmp_path, "w", encoding="utf-8") as fh:
        json.dump(payload, fh)
    os.replace(tmp_path, output_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
