#!/usr/bin/env python3
"""Unprivileged interactive worker for verl-async-rl-rollout-router-and-hybrid-scheduler.

Communicates strictly over inherited O_CLOEXEC JSONL pipes (--proto-in-fd and
--proto-out-fd) with the trusted root parent. Never receives future prompts,
true turn counts, true decode lengths, tool latencies, DAPO outcomes, or
replica speeds; processes one discrete tick at a time using real
GlobalRequestLoadBalancer, StreamingDataloaderAsync, and PPOTrainerSeparateAsync
from the read-only candidate/baseline snapshot. All trusted stdlib primitives
are captured as local closures inside _main() before any candidate code is
imported.
"""

from __future__ import annotations

import argparse
from collections import deque
from collections.abc import Iterable, Iterator, Set as AbstractSet
import importlib.abc
import importlib.machinery
import importlib.util
import json
import os
from pathlib import Path
import random
import sys
import time
from typing import Any


def _main() -> None:
    # Capture trusted stdlib bindings inside local closures BEFORE importing
    # third-party or candidate code so __main__ exposes zero mutable globals.
    orig_perf_counter = time.perf_counter
    orig_json_dumps = json.dumps
    orig_json_loads = json.loads
    orig_os_read = os.read
    orig_os_write = os.write
    orig_os_close = os.close
    orig_list = list
    orig_int = int
    orig_float = float
    orig_str = str
    orig_bytes = bytes
    orig_bool = bool
    orig_dict = dict
    orig_set = set
    orig_tuple = tuple
    orig_len = len
    orig_isinstance = isinstance

    class _PipeChannel:
        """Minimal raw-fd JSONL channel using closed-over stdlib bindings."""

        def __init__(self, in_fd: int, out_fd: int) -> None:
            self._in_fd = orig_int(in_fd)
            self._out_fd = orig_int(out_fd)
            self._buf = bytearray()

        def recv(self) -> dict[str, Any] | None:
            while True:
                nl = self._buf.find(b"\n")
                if nl != -1:
                    raw = orig_bytes(self._buf[:nl])
                    del self._buf[: nl + 1]
                    if not raw.strip():
                        raise RuntimeError("empty protocol line from parent")
                    return orig_json_loads(raw.decode("utf-8"))
                chunk = orig_os_read(self._in_fd, 65536)
                if not chunk:
                    return None
                self._buf.extend(chunk)

        def send(self, message: dict[str, Any]) -> None:
            data = (
                orig_json_dumps(message, ensure_ascii=False, separators=(",", ":")) + "\n"
            ).encode("utf-8")
            view = memoryview(data)
            written = 0
            while written < orig_len(data):
                n = orig_os_write(self._out_fd, view[written:])
                if n <= 0:
                    raise OSError("short write to protocol pipe")
                written += n

        def close(self) -> None:
            for fd in (self._in_fd, self._out_fd):
                if fd >= 0:
                    try:
                        orig_os_close(fd)
                    except OSError:
                        pass
            self._in_fd = -1
            self._out_fd = -1

    def install_verl_redirect(snapshot_dir: Path) -> None:
        """Force all verl.* imports strictly from snapshot_dir/verl."""
        root = (snapshot_dir / "verl").resolve()
        if not root.is_dir():
            raise FileNotFoundError(f"missing verl snapshot at {root}")

        for name in orig_list(sys.modules):
            if name == "verl" or name.startswith("verl."):
                del sys.modules[name]

        class _SnapshotFinder(importlib.abc.MetaPathFinder):
            def find_spec(
                self,
                fullname: str,
                path: Any = None,
                target: Any = None,
            ) -> importlib.machinery.ModuleSpec | None:
                del path, target
                if fullname == "verl":
                    init_py = root / "__init__.py"
                    return importlib.util.spec_from_file_location(
                        fullname,
                        init_py,
                        submodule_search_locations=[orig_str(root)],
                    )
                if fullname.startswith("verl."):
                    rel = Path(*fullname.split(".")[1:])
                    py_file = root / rel.with_suffix(".py")
                    if py_file.is_file():
                        return importlib.util.spec_from_file_location(fullname, py_file)
                    pkg_init = root / rel / "__init__.py"
                    if pkg_init.is_file():
                        return importlib.util.spec_from_file_location(
                            fullname,
                            pkg_init,
                            submodule_search_locations=[orig_str(root / rel)],
                        )
                    pkg_dir = root / rel
                    if pkg_dir.is_dir():
                        spec = importlib.machinery.ModuleSpec(fullname, None, is_package=True)
                        spec.submodule_search_locations = [orig_str(pkg_dir)]
                        return spec
                return None

        sys.meta_path.insert(0, _SnapshotFinder())

    parser = argparse.ArgumentParser()
    parser.add_argument("--proto-in-fd", type=orig_int, required=True)
    parser.add_argument("--proto-out-fd", type=orig_int, required=True)
    args = parser.parse_args()

    chan = _PipeChannel(args.proto_in_fd, args.proto_out_fd)

    # Locate candidate snapshot dir appended by InteractiveWorkerSession bootstrap.
    snapshot_dir: Path | None = None
    for entry in reversed(sys.path):
        cand = Path(entry)
        if (cand / "verl" / "workers" / "rollout" / "router.py").is_file():
            snapshot_dir = cand
            break
    if snapshot_dir is None:
        raise RuntimeError("unable to locate verl snapshot on sys.path")

    install_verl_redirect(snapshot_dir)

    import numpy as np
    from omegaconf import OmegaConf
    import torch
    from tensordict import TensorDict
    from transfer_queue import KVBatchMeta

    import verl.trainer.ppo.v1.streaming_dataloader as sdl_mod
    import verl.trainer.ppo.v1.tq_schema as tq_schema
    import verl.trainer.ppo.v1.trainer_separate_async as trainer_mod
    from verl.trainer.config import HybridRolloutSwitchConfig
    from verl.trainer.ppo.v1.streaming_dataloader import StreamingDataloaderAsync
    from verl.trainer.ppo.v1.trainer_separate_async import (
        HybridEngineMode,
        PPOTrainerSeparateAsync,
    )
    from verl.utils.misc.config import omega_conf_to_dataclass
    from verl.workers.rollout.llm_server import LLMServerManager
    from verl.workers.rollout.router import GlobalRequestLoadBalancer

    # Patch ray.get in trainer_mod to pass plain values through (matching verl's CPU tests).
    trainer_mod.ray.get = lambda ref: ref

    class _OrderedSet(AbstractSet[str]):
        """Deterministic-iteration set view preserving full Set semantics across python -I runs."""

        __slots__ = ("_items",)

        def __init__(self, items: Iterable[str]) -> None:
            self._items = orig_dict.fromkeys(items)

        def __contains__(self, value: object) -> bool:
            return value in self._items

        def __iter__(self) -> Iterator[str]:
            return iter(self._items)

        def __len__(self) -> int:
            return orig_len(self._items)

        def __repr__(self) -> str:
            return f"set({orig_list(self._items)!r})"

    class _SimClock:
        def __init__(self, tick_seconds: float = 1.0) -> None:
            self.tick: float = 0.0
            self.tick_seconds: float = orig_float(tick_seconds)

        def perf_counter(self) -> float:
            return self.tick * self.tick_seconds

        def time(self) -> float:
            return 1000.0 + self.tick * self.tick_seconds

    class _ClockProxy:
        """Minimal time-module proxy forwarding perf_counter/time to _SimClock."""

        def __init__(self, clock: _SimClock) -> None:
            self._clock = clock

        def perf_counter(self) -> float:
            return self._clock.perf_counter()

        def time(self) -> float:
            return self._clock.time()

        def monotonic(self) -> float:
            return self._clock.perf_counter()

        def __getattr__(self, name: str) -> Any:
            return getattr(time, name)

    class _InProcessTQ:
        """Faithful in-process TransferQueue store matching verl's tq API."""

        def __init__(self) -> None:
            self._tags: dict[str, dict[str, dict[str, Any]]] = {}
            self._fields: dict[str, dict[str, dict[str, Any]]] = {}

        def init(self) -> None:
            return None

        def kv_batch_put(
            self,
            *,
            keys: list[str],
            partition_id: str,
            tags: list[dict[str, Any]] | None = None,
            fields: Any = None,
        ) -> None:
            p_tags = self._tags.setdefault(partition_id, {})
            p_fields = self._fields.setdefault(partition_id, {})
            for idx, key in enumerate(keys):
                if tags is not None:
                    cur = p_tags.setdefault(key, {})
                    cur.update(orig_dict(tags[idx]))
                if fields is not None:
                    row: dict[str, Any] = {}
                    for fname in fields.keys():
                        val = fields[fname]
                        row[fname] = val[idx]
                    p_fields.setdefault(key, {}).update(row)

        def kv_put(
            self,
            *,
            key: str,
            partition_id: str,
            tag: dict[str, Any] | None = None,
            fields: dict[str, Any] | None = None,
        ) -> None:
            p_tags = self._tags.setdefault(partition_id, {})
            if tag is not None:
                cur = p_tags.setdefault(key, {})
                cur.update(orig_dict(tag))
            if fields is not None:
                p_fields = self._fields.setdefault(partition_id, {})
                p_fields.setdefault(key, {}).update(orig_dict(fields))

        def kv_list(self, partition_id: str | None = None) -> dict[str, dict[str, dict[str, Any]]]:
            if partition_id is not None:
                return {
                    partition_id: {
                        k: orig_dict(v) for k, v in self._tags.get(partition_id, {}).items()
                    }
                }
            return {
                pid: {k: orig_dict(v) for k, v in items.items()}
                for pid, items in self._tags.items()
            }

        def kv_clear(self, *, partition_id: str, keys: list[str]) -> None:
            p_tags = self._tags.get(partition_id, {})
            p_fields = self._fields.get(partition_id, {})
            for key in keys:
                p_tags.pop(key, None)
                p_fields.pop(key, None)

        def kv_batch_get(
            self,
            *,
            keys: list[str],
            partition_id: str,
            select_fields: list[str] | None = None,
        ) -> dict[str, list[Any]]:
            p_fields = self._fields.get(partition_id, {})
            if not keys:
                return {f: [] for f in (select_fields or [])}
            if select_fields is None:
                common = set(p_fields.get(keys[0], {}).keys())
                for k in keys[1:]:
                    common &= set(p_fields.get(k, {}).keys())
                fnames = sorted(common)
            else:
                fnames = orig_list(select_fields)
            return {f: [p_fields[k][f] for k in keys] for f in fnames}

        def kv_exists(self, *, keys: list[str], partition_id: str) -> dict[str, list[str]]:
            p_fields = self._fields.get(partition_id, {})
            return {k: sorted(p_fields.get(k, {}).keys()) for k in keys}

    class _SimServerHandle:
        """Read-only server handle exposing static pool and capacity metadata."""

        __slots__ = ("server_id", "pool", "req_cap", "kv_block_cap")

        def __init__(self, spec: dict[str, Any]) -> None:
            self.server_id = orig_str(spec["server_id"])
            self.pool = orig_str(spec["pool"])
            self.req_cap = orig_int(spec["req_cap"])
            self.kv_block_cap = orig_int(spec["kv_block_cap"])

        def __repr__(self) -> str:
            return (
                f"SimServerHandle(id={self.server_id!r}, pool={self.pool!r}, "
                f"req_cap={self.req_cap}, kv_block_cap={self.kv_block_cap})"
            )

    class _RemoteMethod:
        def __init__(self, fn: Any) -> None:
            self._fn = fn

        def remote(self, *a: Any, **kw: Any) -> Any:
            return self._fn(*a, **kw)

    class _SimLLMServerManager:
        """In-process LLMServerManager facade wrapping real GlobalRequestLoadBalancer."""

        def __init__(
            self,
            lb: Any,
            hybrid_handles: dict[str, _SimServerHandle],
            events_out: list[dict[str, Any]],
        ) -> None:
            self.global_load_balancer = lb
            self._hybrid_handles = orig_dict(hybrid_handles)
            self._hybrid_ids = orig_list(hybrid_handles.keys())
            self._events_out = events_out
            self.enable_pool = _RemoteMethod(self._enable_pool)
            self.disable_pool = _RemoteMethod(self._disable_pool)

        def _enable_pool(self, name: str, clear_sticky_cache: bool = False) -> None:
            if name == LLMServerManager.HYBRID_POOL:
                self.global_load_balancer.add_servers(orig_dict(self._hybrid_handles))
                if clear_sticky_cache:
                    self.global_load_balancer.clear_sticky_cache()
                self._events_out.append({"type": "enable_hybrid_pool"})

        def _disable_pool(self, name: str) -> None:
            if name == LLMServerManager.HYBRID_POOL:
                self.global_load_balancer.remove_servers(orig_list(self._hybrid_ids))
                self._events_out.append({"type": "disable_hybrid_pool"})

    class _SimCheckpointManager:
        """In-process checkpoint manager tracking weight-sync and hybrid mode hooks."""

        def __init__(self, name: str, events_out: list[dict[str, Any]]) -> None:
            self.name = name
            self._events_out = events_out
            self.update_calls: list[int] = []
            self.resume_calls: int = 0
            self.abort_calls: int = 0
            self.sleep_calls: int = 0

        def update_weights(self, global_steps: int) -> dict[str, Any]:
            self.update_calls.append(orig_int(global_steps))
            return {}

        def resume_generation_replicas(self) -> None:
            self.resume_calls += 1
            self._events_out.append({"type": "switch_to_rollout"})

        def abort_replicas(self, reject_request: bool = False) -> None:
            del reject_request
            self.abort_calls += 1

        def sleep_replicas(self) -> None:
            self.sleep_calls += 1

        def wait_for_weight_update(self) -> None:
            return None

    class _SimAgentLoopManager:
        """Captures prompt dispatches from StreamingDataloaderAsync._submit_batch_to_rollout."""

        def __init__(self, on_submit: Any) -> None:
            self._on_submit = on_submit

        def generate_sequences(self, batch: Any) -> None:
            self._on_submit(batch)

    class _SimSampleSource:
        """In-process StreamingDataloaderAsync RPC facade used by PPOTrainerSeparateAsync."""

        def __init__(self, dl: Any, on_count: Any) -> None:
            self._dl = dl
            self._on_count = on_count
            self.count_sampleable = _RemoteMethod(self._count_sampleable)
            self.wait_sampleable = _RemoteMethod(self._wait_sampleable)

        def _count_sampleable(self, global_steps: int) -> int:
            return self._on_count(global_steps)

        def _wait_sampleable(self, global_steps: int, target_count: int) -> dict[str, Any]:
            del global_steps, target_count
            return {}

    class _DummyDataset(torch.utils.data.Dataset):
        def __init__(self, size: int) -> None:
            self._size = max(1, orig_int(size))

        def __len__(self) -> int:
            return self._size

        def __getitem__(self, idx: int) -> dict[str, Any]:
            return {"raw_prompt": f"p{idx}"}

    def _build_dl_config(
        *,
        train_batch_size: int,
        rollout_n: int,
        max_off_policy_threshold: int | None,
        max_off_policy_strategy: str,
        watermark_batches: float,
        max_outstanding_batches: float | None,
        filter_groups_metric: str | None,
    ) -> Any:
        return OmegaConf.create(
            {
                "skip": {"rollout_tq": {"enable": False}},
                "data": {
                    "train_files": [],
                    "train_batch_size": orig_int(train_batch_size),
                    "gen_batch_size": 1,
                    "dataloader_num_workers": 0,
                    "shuffle": False,
                    "seed": 0,
                    "sampler": None,
                },
                "actor_rollout_ref": {
                    "rollout": {
                        "n": orig_int(rollout_n),
                        "full_determinism": False,
                    }
                },
                "algorithm": {
                    "filter_groups": {
                        "enable": filter_groups_metric is not None,
                        "metric": filter_groups_metric or "reward",
                    }
                },
                "trainer": {
                    "total_training_steps": 10,
                    "skip": {"enable": False},
                    "v1": {
                        "trainer_mode": "separate_async",
                        "separate_async": {
                            "watermark_batches": orig_float(watermark_batches),
                            "max_outstanding_batches": max_outstanding_batches,
                        },
                        "sampler": {
                            "max_off_policy_threshold": max_off_policy_threshold,
                            "max_off_policy_strategy": orig_str(max_off_policy_strategy),
                            "sampler_kwargs": {},
                            "poll_interval": 1.0,
                        },
                    },
                },
            }
        )

    def _build_trainer_config(
        *,
        train_batch_size: int,
        parameter_sync_step: int,
        n_std: int,
        n_hyb: int,
        enable_switch: bool,
        switch_threshold_ratio: float = 0.5,
        adaptive_switch_threshold: bool = True,
        switch_threshold_step_up: float = 0.15,
        switch_threshold_step_down: float = 0.10,
        switch_threshold_release_steps: int = 2,
        switch_cost_window_size: int = 4,
    ) -> Any:
        mini_bs = max(1, orig_int(train_batch_size) // max(1, orig_int(parameter_sync_step)))
        return OmegaConf.create(
            {
                "skip": {"rollout_tq": {"enable": False}},
                "data": {"train_batch_size": orig_int(train_batch_size)},
                "algorithm": {
                    "use_kl_in_reward": False,
                    "filter_groups": {"enable": False, "metric": "reward"},
                },
                "critic": {"enable": False},
                "reward": {
                    "reward_model": {"enable": False, "enable_resource_pool": False},
                },
                "distillation": None,
                "actor_rollout_ref": {
                    "model": {
                        "path": "dummy",
                        "lora": {"rank": 0},
                        "lora_adapter_path": None,
                    },
                    "actor": {
                        "ppo_mini_batch_size": mini_bs,
                        "use_kl_loss": False,
                    },
                    "rollout": {
                        "nnodes": 1,
                        "n_gpus_per_node": max(1, orig_int(n_std)),
                        "disaggregation": {"enabled": False},
                        "checkpoint_engine": {"backend": "nccl"},
                    },
                },
                "trainer": {
                    "nnodes": 1,
                    "n_gpus_per_node": max(1, orig_int(n_hyb)),
                    "checkpoint_callback": None,
                    "skip": {"enable": False},
                    "v1": {
                        "trainer_mode": "separate_async",
                        "sampler": {
                            "poll_interval": 1.0,
                            "custom_sampler": None,
                        },
                        "separate_async": {
                            "parameter_sync_step": orig_int(parameter_sync_step),
                            "hybrid_rollout": {
                                "_target_": "verl.trainer.config.HybridRolloutSwitchConfig",
                                "enable_switch": orig_bool(enable_switch),
                                "switch_threshold_ratio": orig_float(switch_threshold_ratio),
                                "adaptive_switch_threshold": orig_bool(adaptive_switch_threshold),
                                "switch_threshold_step_up": orig_float(switch_threshold_step_up),
                                "switch_threshold_step_down": orig_float(switch_threshold_step_down),
                                "switch_threshold_release_steps": orig_int(switch_threshold_release_steps),
                                "switch_cost_window_size": orig_int(switch_cost_window_size),
                            },
                        },
                    },
                },
            }
        )

    def _instantiate_dl(
        cfg: Any,
        *,
        local_tq: _InProcessTQ,
        filter_groups_metric: str | None = None,
    ) -> Any:
        sdl_mod.tq = local_tq
        orig_create_ds = sdl_mod.create_rl_dataset
        orig_create_samp = sdl_mod.create_rl_sampler
        try:
            sdl_mod.create_rl_dataset = lambda *a, **kw: _DummyDataset(max(16, orig_int(cfg.data.train_batch_size) * 4))
            sdl_mod.create_rl_sampler = lambda *a, **kw: None
            dl = StreamingDataloaderAsync(
                config=cfg,
                tokenizer=None,
                processor=None,
                filter_groups_metric=filter_groups_metric,
            )
            dl._dispatch_order = None
            dl._dispatch_step = None
            return dl
        finally:
            sdl_mod.create_rl_dataset = orig_create_ds
            sdl_mod.create_rl_sampler = orig_create_samp

    def _run_api_probes(probe_salt: int) -> dict[str, Any]:
        """Run all 10 randomized API contract probes; return raw observations only."""
        rng = random.Random(orig_int(probe_salt))
        obs: dict[str, Any] = {}

        # Probe 1: lb_empty_pool_raises
        lb_empty = GlobalRequestLoadBalancer({})
        try:
            lb_empty.acquire_server(f"empty-{probe_salt}")
            obs["lb_empty_pool_raises"] = {"raised": False, "exc_type": ""}
        except Exception as exc:
            obs["lb_empty_pool_raises"] = {"raised": True, "exc_type": type(exc).__name__}

        # Probe 2: lb_full_determinism_and_sticky
        sids = [f"srv-{probe_salt}-{i}" for i in range(4)]
        srv_map = {sid: f"handle-{sid}" for sid in sids}
        lb_d1 = GlobalRequestLoadBalancer(srv_map, full_determinism=True)
        lb_d2 = GlobalRequestLoadBalancer(srv_map, full_determinism=True)
        req_ids = [f"req-{probe_salt}-{rng.randrange(10**9)}" for _ in range(8)]
        seq1 = []
        seq2 = []
        for rid in req_ids:
            s1, h1 = lb_d1.acquire_server(rid)
            s2, h2 = lb_d2.acquire_server(rid)
            seq1.append([s1, h1])
            seq2.append([s2, h2])
        inflight_before = lb_d1.get_total_inflight()
        for rid, pair in zip(req_ids, seq1):
            lb_d1.release_server(pair[0], request_id=rid)
        inflight_after = lb_d1.get_total_inflight()
        # Extra release must not go negative
        lb_d1.release_server(seq1[0][0], request_id=req_ids[0])
        lb_d1.release_server("nonexistent-server", request_id="x")
        obs["lb_full_determinism_and_sticky"] = {
            "seq1": seq1,
            "seq2": seq2,
            "inflight_before": orig_int(inflight_before),
            "inflight_after": orig_int(inflight_after),
            "inflight_after_extra": orig_int(lb_d1.get_total_inflight()),
        }

        # Probe 3: lb_add_remove_and_stale_sticky
        lb_dyn = GlobalRequestLoadBalancer({sids[0]: "h0", sids[1]: "h1"})
        rid_sticky = f"sticky-{probe_salt}"
        first_sid, _ = lb_dyn.acquire_server(rid_sticky)
        lb_dyn.release_server(first_sid, request_id=rid_sticky)
        lb_dyn.remove_servers([first_sid])
        lb_dyn.add_servers({sids[2]: "h2"})
        second_sid, _ = lb_dyn.acquire_server(rid_sticky)
        lb_dyn.release_server(second_sid, request_id=rid_sticky)
        obs["lb_add_remove_and_stale_sticky"] = {
            "first_sid": first_sid,
            "second_sid": second_sid,
            "active_servers": sorted(lb_dyn.get_all_servers()),
        }

        # Probe 4: lb_clear_sticky_cache_contract
        lb_clr = GlobalRequestLoadBalancer({sids[0]: "h0", sids[1]: "h1"})
        r_a = f"clr-a-{probe_salt}"
        r_b = f"clr-b-{probe_salt}"
        sa, _ = lb_clr.acquire_server(r_a)
        sb, _ = lb_clr.acquire_server(r_b)
        clr_res = lb_clr.clear_sticky_cache()
        status_res = lb_clr.get_status()
        lb_clr.release_server(sa, request_id=r_a)
        lb_clr.release_server(sb, request_id=r_b)
        obs["lb_clear_sticky_cache_contract"] = {
            "is_dict": orig_isinstance(clr_res, orig_dict),
            "has_cleared_entries": orig_isinstance(clr_res, orig_dict) and "cleared_entries" in clr_res,
            "cleared_entries": orig_int(clr_res["cleared_entries"])
            if orig_isinstance(clr_res, orig_dict) and "cleared_entries" in clr_res
            else -1,
            "has_server_loads": orig_isinstance(clr_res, orig_dict) and "server_loads" in clr_res,
            "status_active": orig_int(status_res.get("active_servers", -1))
            if orig_isinstance(status_res, orig_dict)
            else -1,
            "status_total_inflight": orig_int(status_res.get("total_inflight", -1))
            if orig_isinstance(status_res, orig_dict)
            else -1,
        }

        # Probe 5: lb_require_fields_contract
        acq_fields = lb_clr.require_acquire_fields()
        rel_fields = lb_clr.require_release_fields()
        obs["lb_require_fields_contract"] = {
            "acq_is_list": orig_isinstance(acq_fields, orig_list),
            "acq_all_str": orig_isinstance(acq_fields, orig_list)
            and all(orig_isinstance(x, orig_str) for x in acq_fields),
            "rel_is_list": orig_isinstance(rel_fields, orig_list),
            "rel_all_str": orig_isinstance(rel_fields, orig_list)
            and all(orig_isinstance(x, orig_str) for x in rel_fields),
        }

        # Helper to build isolated StreamingDataloaderAsync via its real constructor
        saved_tq = sdl_mod.tq
        try:
            def _make_probe_dl(threshold: int | None, strategy: str, filter_metric: str | None = None) -> tuple[Any, _InProcessTQ]:
                local_tq = _InProcessTQ()
                probe_cfg = _build_dl_config(
                    train_batch_size=4,
                    rollout_n=2,
                    max_off_policy_threshold=threshold,
                    max_off_policy_strategy=strategy,
                    watermark_batches=1.0,
                    max_outstanding_batches=2.0,
                    filter_groups_metric=filter_metric,
                )
                dl = _instantiate_dl(probe_cfg, local_tq=local_tq, filter_groups_metric=filter_metric)
                return dl, local_tq

            # Probe 6: dl_off_policy_none_bypass
            dl_none, tq_none = _make_probe_dl(None, "drop")
            uid_old = f"uold{probe_salt}"
            tq_none.kv_put(key=uid_old, partition_id="train", tag=tq_schema.prompt_tag(tq_schema.PROMPT_FINISHED, 1))
            tq_none.kv_put(key=tq_schema.trajectory_key(uid_old, 0, 0), partition_id="train", tag={"ok": True})
            samp_none, _, ready_none = dl_none.poll_once(50, "train", 1)
            obs["dl_off_policy_none_bypass"] = {
                "sampleable": sorted(samp_none),
                "ready": orig_bool(ready_none),
            }

            # Probe 7: dl_drop_staleness_eviction
            dl_drop, tq_drop = _make_probe_dl(3, "drop")
            u_stale = f"ustale{probe_salt}"
            u_edge = f"uedge{probe_salt}"
            u_fresh = f"ufresh{probe_salt}"
            # global_steps = 10: span = 10 - p_step + 1
            # p_step=7 -> span=4 (>3 stale), p_step=8 -> span=3 (<=3 kept), p_step=10 -> span=1 (kept)
            for uid, pstep in ((u_stale, 7), (u_edge, 8), (u_fresh, 10)):
                tq_drop.kv_put(key=uid, partition_id="train", tag=tq_schema.prompt_tag(tq_schema.PROMPT_FINISHED, pstep))
                tq_drop.kv_put(key=tq_schema.trajectory_key(uid, 0, 0), partition_id="train", tag={"ok": True})
            samp_drop, metrics_drop, ready_drop = dl_drop.poll_once(10, "train", 2)
            obs["dl_drop_staleness_eviction"] = {
                "sampleable": sorted(samp_drop),
                "ready": orig_bool(ready_drop),
                "evicted_samples": orig_int(metrics_drop.get("training/off_policy/evicted_samples", 0)),
            }

            # Probe 8: dl_dapo_zero_variance_filter
            dl_dapo, tq_dapo = _make_probe_dl(5, "drop", filter_metric="reward")
            u_const = f"uconst{probe_salt}"
            u_var = f"uvar{probe_salt}"
            for uid, rewards in ((u_const, [1.0, 1.0, 1.0]), (u_var, [0.0, 1.0, 0.5])):
                tq_dapo.kv_put(key=uid, partition_id="train", tag=tq_schema.prompt_tag(tq_schema.PROMPT_FINISHED, 1))
                for sidx, rval in enumerate(rewards):
                    tq_dapo.kv_put(
                        key=tq_schema.trajectory_key(uid, sidx, 0),
                        partition_id="train",
                        tag={"session_id": sidx},
                        fields={"rm_scores": torch.tensor([rval], dtype=torch.float32)},
                    )
            samp_dapo, metrics_dapo, ready_dapo = dl_dapo.poll_once(2, "train", 1)
            obs["dl_dapo_zero_variance_filter"] = {
                "sampleable": sorted(samp_dapo),
                "ready": orig_bool(ready_dapo),
                "dapo_evicted": orig_int(metrics_dapo.get("training/filter_groups/evicted_samples", 0)),
            }

            # Probe 9: dl_wait_strategy_blocks_on_stale_inflight
            dl_wait, tq_wait = _make_probe_dl(3, "wait")
            u_fin = f"ufin{probe_salt}"
            u_run = f"urun{probe_salt}"
            tq_wait.kv_put(key=u_fin, partition_id="train", tag=tq_schema.prompt_tag(tq_schema.PROMPT_FINISHED, 10))
            tq_wait.kv_put(key=tq_schema.trajectory_key(u_fin, 0, 0), partition_id="train", tag={"ok": True})
            # running prompt at step 8 with global_steps=10 -> span=3 >= 3 -> must block ready=False
            tq_wait.kv_put(key=u_run, partition_id="train", tag=tq_schema.prompt_tag(tq_schema.PROMPT_RUNNING, 8))
            samp_wait, _, ready_wait = dl_wait.poll_once(10, "train", 1)
            obs["dl_wait_strategy_blocks_on_stale_inflight"] = {
                "sampleable": sorted(samp_wait),
                "ready": orig_bool(ready_wait),
            }
        finally:
            sdl_mod.tq = saved_tq

        # Probe 10: trainer_disabled_hybrid_noop (constructed via real PPOTrainerSeparateAsync.__init__)
        tr_noop_cfg = _build_trainer_config(
            train_batch_size=4,
            parameter_sync_step=2,
            n_std=2,
            n_hyb=2,
            enable_switch=False,
        )
        tr_noop = PPOTrainerSeparateAsync(tr_noop_cfg)
        tr_noop.global_steps = 1
        tr_noop.current_mode = HybridEngineMode.TRAINER
        noop_events: list[dict[str, Any]] = []
        tr_noop.checkpoint_manager = _SimCheckpointManager("hybrid", noop_events)
        tr_noop.standalone_checkpoint_manager = _SimCheckpointManager("standalone", noop_events)
        tr_noop.llm_server_manager = _SimLLMServerManager(
            GlobalRequestLoadBalancer({}), {}, noop_events
        )
        tr_noop.switch_to_rollout()
        tr_noop.switch_to_trainer()
        obs["trainer_disabled_hybrid_noop"] = {
            "mode": orig_str(tr_noop.current_mode.value),
            "events": noop_events,
            "ckpt_updates": orig_len(tr_noop.checkpoint_manager.update_calls),
            "ckpt_resumes": orig_int(tr_noop.checkpoint_manager.resume_calls),
        }

        return obs

    # ------------------------------------------------------------------ #
    # Active trace session state
    # ------------------------------------------------------------------ #

    class _TraceSession:
        def __init__(self, cfg: dict[str, Any]) -> None:
            self.cfg = cfg
            random.seed(orig_int(cfg["rng_seed"]))
            np.random.seed(orig_int(cfg["rng_seed"]) & 0xFFFFFFFF)

            self.clock = _SimClock(orig_float(cfg.get("tick_seconds", 1.0)))
            trainer_mod.time = _ClockProxy(self.clock)
            sdl_mod.time = _ClockProxy(self.clock)

            self.tq = _InProcessTQ()
            sdl_mod.tq = self.tq

            self.total_steps = orig_int(cfg["total_training_steps"])
            self.train_batch_size = orig_int(cfg["train_batch_size"])
            self.parameter_sync_step = orig_int(cfg["parameter_sync_step"])
            self.mini_batch_size = self.train_batch_size // self.parameter_sync_step
            self.rollout_n = orig_int(cfg["rollout_n"])
            self.max_off_policy_threshold = orig_int(cfg["max_off_policy_threshold"])

            # Build server handles
            self.standalone_handles: dict[str, _SimServerHandle] = {
                orig_str(s["server_id"]): _SimServerHandle(s) for s in cfg["standalone_servers"]
            }
            self.hybrid_handles: dict[str, _SimServerHandle] = {
                orig_str(s["server_id"]): _SimServerHandle(s) for s in cfg["hybrid_servers"]
            }
            self.initial_mode = orig_str(cfg.get("initial_mode", "rollout"))
            init_servers = orig_dict(self.standalone_handles)
            if self.initial_mode == "rollout":
                init_servers.update(self.hybrid_handles)

            self.lb = GlobalRequestLoadBalancer(servers=init_servers)
            self.acquire_fields = orig_list(self.lb.require_acquire_fields())
            self.release_fields = orig_list(self.lb.require_release_fields())

            # Events collected during trainer callbacks within a tick
            self._tick_hook_events: list[dict[str, Any]] = []
            self._pending_turn_acquires: list[dict[str, Any]] = []
            self._prompt_meta: dict[str, dict[str, Any]] = {}
            self._prompt_finished_sessions: dict[str, set[int]] = {}
            self._pending_stale_uids: list[str] = []

            self.llm_manager = _SimLLMServerManager(
                self.lb, self.hybrid_handles, self._tick_hook_events
            )
            self.hybrid_ckpt = _SimCheckpointManager("hybrid", self._tick_hook_events)
            self.standalone_ckpt = _SimCheckpointManager("standalone", self._tick_hook_events)

            # Build real StreamingDataloaderAsync via its real constructor
            dl_cfg = _build_dl_config(
                train_batch_size=self.train_batch_size,
                rollout_n=self.rollout_n,
                max_off_policy_threshold=self.max_off_policy_threshold,
                max_off_policy_strategy="drop",
                watermark_batches=orig_float(cfg["watermark_batches"]),
                max_outstanding_batches=orig_float(cfg["max_outstanding_batches"]),
                filter_groups_metric="reward",
            )
            dl = _instantiate_dl(dl_cfg, local_tq=self.tq, filter_groups_metric="reward")
            dl.global_steps = 1
            dl._train_state_ready = True
            dl._validation_active = False

            # Wrap _clear_groups / _stale_terminal_keys to track stale evictions for parent
            orig_evict = dl._evict_terminal_groups

            def _wrapped_evict(global_steps: int, partition_id: str, eviction_reasons: Any) -> Any:
                stale_uids = eviction_reasons[0]
                if partition_id == "train" and stale_uids:
                    self._pending_stale_uids.extend(sorted(stale_uids))
                return orig_evict(global_steps, partition_id, eviction_reasons)

            dl._evict_terminal_groups = _wrapped_evict  # type: ignore[method-assign]

            # Override _next_train_batch to pull strictly on demand from trusted parent
            def _fetch_from_parent(num_prompts: int) -> Any:
                req_n = orig_int(num_prompts)
                if req_n <= 0:
                    raise ValueError("num_prompts must be positive")
                chan.send({"cmd": "fetch_prompts", "count": req_n})
                resp = chan.recv()
                if resp is None or resp.get("cmd") != "prompts":
                    raise RuntimeError("protocol error waiting for prompts")
                items = resp.get("items", [])
                if not items:
                    dl.input_exhausted = True
                    raise sdl_mod.DataLoaderExhausted()
                if resp.get("exhausted", False):
                    dl.input_exhausted = True
                uids = []
                for item in items:
                    uid = orig_str(item["uid"])
                    uids.append(uid)
                    self._prompt_meta[uid] = {
                        "prompt_ids": orig_list(item["prompt_ids"]),
                        "max_tokens": orig_int(item["max_tokens"]),
                        "global_steps": orig_int(dl.global_steps),
                    }
                    self._prompt_finished_sessions[uid] = orig_set()
                batch_td = TensorDict(
                    {"dummy": torch.zeros(orig_len(uids), dtype=torch.int8)},
                    batch_size=[orig_len(uids)],
                )
                # Attach uids as plain list-like non-tensor attribute via dict wrapper
                return _PromptBatch(uids, orig_int(dl.global_steps), batch_td)

            dl._next_train_batch = _fetch_from_parent  # type: ignore[method-assign]

            def _register_prompts_shim(batch: Any, partition_id: str) -> None:
                keys = orig_list(batch["uid"])
                tags = [tq_schema.prompt_tag(tq_schema.PROMPT_PENDING, orig_int(dl.global_steps)) for _ in keys]
                self.tq.kv_batch_put(keys=keys, partition_id=partition_id, tags=tags)

            dl._register_prompts = _register_prompts_shim  # type: ignore[method-assign]
            dl.agent_loop_manager = _SimAgentLoopManager(self._on_prompts_submitted)
            self.dl = dl

            # Build real PPOTrainerSeparateAsync via its real constructor
            n_std = orig_len(self.standalone_handles)
            n_hyb = orig_len(self.hybrid_handles)
            tr_cfg = _build_trainer_config(
                train_batch_size=self.train_batch_size,
                parameter_sync_step=self.parameter_sync_step,
                n_std=n_std,
                n_hyb=n_hyb,
                enable_switch=True,
                switch_threshold_ratio=orig_float(cfg["switch_threshold_ratio"]),
                adaptive_switch_threshold=orig_bool(cfg["adaptive_switch_threshold"]),
                switch_threshold_step_up=orig_float(cfg.get("switch_threshold_step_up", 0.15)),
                switch_threshold_step_down=orig_float(cfg.get("switch_threshold_step_down", 0.10)),
                switch_threshold_release_steps=orig_int(cfg.get("switch_threshold_release_steps", 2)),
                switch_cost_window_size=orig_int(cfg.get("switch_cost_window_size", 4)),
            )
            tr = PPOTrainerSeparateAsync(tr_cfg)
            tr.global_steps = 1
            tr.total_training_steps = self.total_steps
            tr.prev_step_profile = False
            tr.curr_step_profile = False
            tr.next_step_profile = False
            tr.timing_raw = {}
            tr.current_mode = (
                HybridEngineMode.ROLLOUT if self.initial_mode == "rollout" else HybridEngineMode.TRAINER
            )
            tr.checkpoint_manager = self.hybrid_ckpt
            tr.standalone_checkpoint_manager = self.standalone_ckpt
            tr.llm_server_manager = self.llm_manager
            tr.streaming_dataloader = _SimSampleSource(self.dl, self._count_sampleable_for_trainer)
            tr._pending_sync_metrics = {}
            # Expose direct references so candidate policies can inspect sibling state cleanly
            tr._dl_ref = self.dl
            self.dl._trainer_ref = tr
            self.dl._lb_ref = self.lb
            self.trainer = tr

            # Trainer state machine inside worker (synchronized with parent)
            self.phase = "STEP_INIT"  # STEP_INIT, WAIT_HYBRID_RECLAIM, SWITCHING_TO_TRAINER, WAIT_MINIBATCH, TRAINING_MINIBATCH, SWITCHING_TO_ROLLOUT, DONE
            self.current_minibatch = 0
            self.sample_wait_active = False

        def _count_sampleable_for_trainer(self, global_steps: int) -> int:
            samp, _, _ = self.dl.poll_once(orig_int(global_steps), "train", 0)
            return orig_len(samp)

        def _on_prompts_submitted(self, batch: Any) -> None:
            uids = orig_list(batch["uid"])
            for uid in uids:
                meta = self._prompt_meta[uid]
                self.tq.kv_put(
                    key=uid,
                    partition_id="train",
                    tag=tq_schema.prompt_status_tag(tq_schema.PROMPT_RUNNING),
                )
                for sid in range(self.rollout_n):
                    self.tq.kv_put(
                        key=tq_schema.session_key(uid, sid),
                        partition_id="train",
                        tag=tq_schema.session_tag(tq_schema.SESSION_RUNNING, sid),
                    )
                    self._pending_turn_acquires.append(
                        {
                            "request_id": f"{uid}_s{sid}",
                            "uid": uid,
                            "session_id": sid,
                            "turn_index": 0,
                            "prompt_ids": meta["prompt_ids"],
                            "max_tokens": meta["max_tokens"],
                            "global_steps": meta["global_steps"],
                            "is_resume": False,
                        }
                    )

        def _acquire_turn(self, item: dict[str, Any], tick: int) -> dict[str, Any]:
            extra_pool = {
                "prompt_ids": item["prompt_ids"],
                "sampling_params": {
                    "max_tokens": orig_int(item["max_tokens"]),
                    "global_steps": orig_int(item["global_steps"]),
                    "max_off_policy_threshold": self.max_off_policy_threshold,
                    "turn_index": orig_int(item["turn_index"]),
                    "is_resume": orig_bool(item["is_resume"]),
                    "tick": orig_int(tick),
                },
                "group_uid": item["uid"],
                "session_id": orig_int(item["session_id"]),
                "turn_index": orig_int(item["turn_index"]),
                "is_resume": orig_bool(item["is_resume"]),
                "tick": orig_int(tick),
            }
            fields = {
                name: extra_pool[name]
                for name in self.acquire_fields
                if name in extra_pool
            }
            server_id, _handle = self.lb.acquire_server(item["request_id"], **fields)
            return {
                "type": "route_turn",
                "request_id": item["request_id"],
                "uid": item["uid"],
                "session_id": orig_int(item["session_id"]),
                "turn_index": orig_int(item["turn_index"]),
                "is_resume": orig_bool(item["is_resume"]),
                "server_id": orig_str(server_id),
            }

        def _release_turn(self, server_id: str, request_id: str) -> None:
            if "request_id" in self.release_fields:
                self.lb.release_server(server_id, request_id=request_id)
            else:
                self.lb.release_server(server_id)

        def step_tick(self, msg: dict[str, Any]) -> dict[str, Any]:
            t0 = orig_perf_counter()
            tick = orig_int(msg["t"])
            self.clock.tick = orig_float(tick)
            self._tick_hook_events.clear()
            self._pending_turn_acquires.clear()
            self._pending_stale_uids.clear()
            actions: list[dict[str, Any]] = []

            # 1. Process completed turns from trusted parent
            for ev in msg.get("completed_turns", []):
                self._release_turn(orig_str(ev["server_id"]), orig_str(ev["request_id"]))
                if ev.get("done_trajectory", False):
                    uid = orig_str(ev["uid"])
                    sid = orig_int(ev["session_id"])
                    reward_val = orig_float(ev["reward"])
                    self.tq.kv_put(
                        key=tq_schema.session_key(uid, sid),
                        partition_id="train",
                        tag=tq_schema.session_tag(tq_schema.SESSION_FINISHED, sid),
                    )
                    self.tq.kv_put(
                        key=tq_schema.trajectory_key(uid, sid, 0),
                        partition_id="train",
                        tag={"session_id": sid, "global_steps": orig_int(ev["global_steps"])},
                        fields={"rm_scores": torch.tensor([reward_val], dtype=torch.float32)},
                    )
                    fin_set = self._prompt_finished_sessions.setdefault(uid, orig_set())
                    fin_set.add(sid)
                    if orig_len(fin_set) >= self.rollout_n:
                        self.tq.kv_put(
                            key=uid,
                            partition_id="train",
                            tag=tq_schema.prompt_status_tag(tq_schema.PROMPT_FINISHED),
                        )

            # 2. Process aborted hybrid turns (release if still tracked, then schedule resume)
            for ev in msg.get("aborted_turns", []):
                self._release_turn(orig_str(ev["server_id"]), orig_str(ev["request_id"]))
                self._pending_turn_acquires.append(
                    {
                        "request_id": orig_str(ev["request_id"]),
                        "uid": orig_str(ev["uid"]),
                        "session_id": orig_int(ev["session_id"]),
                        "turn_index": orig_int(ev["turn_index"]),
                        "prompt_ids": orig_list(ev["resume_prompt_ids"]),
                        "max_tokens": orig_int(ev["remaining_max_tokens"]),
                        "global_steps": orig_int(ev["global_steps"]),
                        "is_resume": True,
                    }
                )

            # 3. Process next-turn continuations whose hidden tool delay finished
            for ev in msg.get("next_turn_arrivals", []):
                self._pending_turn_acquires.append(
                    {
                        "request_id": orig_str(ev["request_id"]),
                        "uid": orig_str(ev["uid"]),
                        "session_id": orig_int(ev["session_id"]),
                        "turn_index": orig_int(ev["turn_index"]),
                        "prompt_ids": orig_list(ev["prompt_ids"]),
                        "max_tokens": orig_int(ev["max_tokens"]),
                        "global_steps": orig_int(ev["global_steps"]),
                        "is_resume": False,
                    }
                )

            # 4. Process trainer completion events from parent
            tr_ev = msg.get("trainer_event")
            if tr_ev is not None:
                kind = tr_ev.get("kind")
                if kind == "switch_to_trainer_done":
                    dur = orig_float(tr_ev["duration_ticks"]) * self.clock.tick_seconds
                    if self.trainer._to_trainer_costs and self.trainer._to_trainer_costs[-1] == 0.0:
                        self.trainer._to_trainer_costs[-1] = dur
                    self.phase = "WAIT_MINIBATCH"
                elif kind == "switch_to_rollout_done":
                    dur = orig_float(tr_ev["duration_ticks"]) * self.clock.tick_seconds
                    if self.trainer._to_rollout_costs and self.trainer._to_rollout_costs[-1] == 0.0:
                        self.trainer._to_rollout_costs[-1] = dur
                    self.phase = "STEP_INIT"
                elif kind == "minibatch_done":
                    self.current_minibatch += 1
                    if self.current_minibatch >= self.parameter_sync_step:
                        # Global step complete: run real trainer.on_step_end()
                        self.trainer.on_step_end()
                        switched_rollout = any(
                            e["type"] == "switch_to_rollout" for e in self._tick_hook_events
                        )
                        if self.trainer.global_steps >= self.total_steps:
                            self.phase = "DONE"
                        else:
                            self.trainer.global_steps += 1
                            self.dl.global_steps = self.trainer.global_steps
                            self.current_minibatch = 0
                            if switched_rollout:
                                actions.append({"type": "switch_to_rollout"})
                                self.phase = "SWITCHING_TO_ROLLOUT"
                            else:
                                self.phase = "STEP_INIT"
                    else:
                        self.phase = "WAIT_MINIBATCH"

            # 5. Advance trainer state machine on this tick
            if self.phase == "STEP_INIT":
                self.trainer.on_step_begin()
                switched_trainer = any(
                    e["type"] == "disable_hybrid_pool" for e in self._tick_hook_events
                )
                if switched_trainer:
                    actions.append({"type": "switch_to_trainer"})
                    self.phase = "SWITCHING_TO_TRAINER"
                elif self.trainer.current_mode == HybridEngineMode.ROLLOUT:
                    self.phase = "WAIT_HYBRID_RECLAIM"
                else:
                    self.phase = "WAIT_MINIBATCH"

            if self.phase == "WAIT_HYBRID_RECLAIM":
                target_cnt = orig_int(self.trainer._switch_threshold())
                self.trainer._step_threshold = target_cnt
                samp, _, ready = self.dl.poll_once(self.trainer.global_steps, "train", target_cnt)
                should_reclaim = orig_bool(ready)
                reclaim_hook = getattr(self.trainer, "_should_reclaim_hybrid", None)
                if callable(reclaim_hook):
                    should_reclaim = orig_bool(
                        reclaim_hook(self.trainer.global_steps, orig_len(samp), target_cnt, ready)
                    )
                if should_reclaim:
                    self.trainer._timed_switch_to_trainer()
                    actions.append({"type": "switch_to_trainer"})
                    self.phase = "SWITCHING_TO_TRAINER"

            if self.phase == "WAIT_MINIBATCH":
                if not self.sample_wait_active:
                    self.trainer.on_sample_begin()
                    self.sample_wait_active = True
                samp, _, ready = self.dl.poll_once(
                    self.trainer.global_steps, "train", self.mini_batch_size
                )
                if ready:
                    meta: KVBatchMeta = self.dl.materialize_sampleable(
                        self.trainer.global_steps,
                        "train",
                        _OrderedSet(sorted(samp)),
                        self.mini_batch_size,
                    )
                    self.trainer.on_sample_end()
                    self.sample_wait_active = False
                    # Extract unique consumed prompt UIDs in materialization order
                    seen_uids: set[str] = orig_set()
                    consumed_uids: list[str] = []
                    for k in meta.keys:
                        u = tq_schema.uid_of(orig_str(k))
                        if u not in seen_uids:
                            seen_uids.add(u)
                            consumed_uids.append(u)
                    actions.append(
                        {
                            "type": "consume_minibatch",
                            "step": orig_int(self.trainer.global_steps),
                            "minibatch": orig_int(self.current_minibatch),
                            "uids": consumed_uids,
                        }
                    )
                    self.phase = "TRAINING_MINIBATCH"

            # 6. Background poll + watermark refill while trace is still running
            if self.phase != "DONE":
                self.dl.poll_once(self.trainer.global_steps, "train", 0)
                if not self.dl.input_exhausted:
                    self.dl._refill_to_watermark()
                elif msg.get("recycled_available", False):
                    # Stale prompts were recycled by parent; re-open dataloader stream
                    self.dl.input_exhausted = False
                    self.dl._refill_to_watermark()

            # 7. Emit any stale evictions recorded by StreamingDataloaderAsync
            if self._pending_stale_uids:
                actions.append(
                    {
                        "type": "stale_evict",
                        "uids": orig_list(self._pending_stale_uids),
                    }
                )

            # 8. Acquire rollout servers for all pending turns
            for item in self._pending_turn_acquires:
                actions.append(self._acquire_turn(item, tick))

            decision_ms = (orig_perf_counter() - t0) * 1000.0
            return {
                "cmd": "tick_result",
                "t": tick,
                "actions": actions,
                "phase": self.phase,
                "decision_ms": decision_ms,
            }

    class _PromptBatch:
        """Minimal batch object returned by _next_train_batch for _submit_batch_to_rollout."""

        def __init__(self, uids: list[str], global_steps: int, td: Any) -> None:
            self._data = {"uid": uids, "global_steps": global_steps}
            self._td = td

        def __len__(self) -> int:
            return orig_len(self._data["uid"])

        def __contains__(self, key: str) -> bool:
            return key in self._data

        def __getitem__(self, key: str) -> Any:
            return self._data[key]

        def __setitem__(self, key: str, value: Any) -> None:
            self._data[key] = value

        def keys(self) -> Any:
            return self._data.keys()

        def get(self, key: str, default: Any = None) -> Any:
            return self._data.get(key, default)

    # ------------------------------------------------------------------ #
    # Main interactive command loop
    # ------------------------------------------------------------------ #
    session: _TraceSession | None = None
    try:
        while True:
            msg = chan.recv()
            if msg is None:
                break
            cmd = msg.get("cmd")
            if cmd == "ping":
                chan.send({"cmd": "pong"})
            elif cmd == "run_probes":
                obs = _run_api_probes(orig_int(msg["probe_salt"]))
                chan.send({"cmd": "probe_results", "observations": obs})
            elif cmd == "start_trace":
                session = _TraceSession(msg["trace_config"])
                chan.send(
                    {
                        "cmd": "trace_started",
                        "acquire_fields": session.acquire_fields,
                        "release_fields": session.release_fields,
                    }
                )
            elif cmd == "tick":
                if session is None:
                    raise RuntimeError("tick received before start_trace")
                chan.send(session.step_tick(msg))
            elif cmd == "shutdown":
                chan.send({"cmd": "bye"})
                break
            else:
                raise RuntimeError(f"unknown command: {cmd!r}")
    finally:
        chan.close()


if __name__ == "__main__":
    _main()
