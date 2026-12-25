#!/usr/bin/env python3
"""Unprivileged observation-only worker for torchtitan-dp-global-balancer.

Executes candidate code under uid=65534 and records raw observations to JSON.
All ground-truth expectations and pass/fail verdicts live in the root parent (grade.py).
"""

from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import os
from pathlib import Path
import struct
import sys
import tempfile
import threading
import time
from types import SimpleNamespace
from typing import Any

import grain.python as grain
import torch
import torch.distributed as dist
import torch.multiprocessing as mp


def _ensure_snapshot(snapshot_dir: str) -> None:
    if snapshot_dir not in sys.path:
        sys.path.append(snapshot_dir)


def _tensor_digest(t: torch.Tensor) -> str:
    arr = t.detach().contiguous().cpu()
    header = f"{arr.dtype}:{tuple(arr.shape)}:".encode("utf-8")
    return hashlib.sha256(header + arr.numpy().tobytes()).hexdigest()


def _build_row(dp_rank: int, idx: int, cost: float, seed: int) -> dict[str, Any]:
    # Deterministic heterogeneous-shape tensors and nested metadata.
    n_pix = (idx + 1) * 3
    pix_vals = [float((seed + 131 * dp_rank + 17 * idx + j) % 997) / 16.0 for j in range(n_pix)]
    pixels = torch.tensor(pix_vals, dtype=torch.float32).reshape(idx + 1, 3)

    n_mask = idx + 2
    mask_vals = [((seed + dp_rank + idx + j) % 2 == 0) for j in range(n_mask)]
    mask = torch.tensor(mask_vals, dtype=torch.bool)

    n_w = 2 * (idx + 1)
    w_vals = [int(seed * 7 + dp_rank * 1009 + idx * 37 + j) for j in range(n_w)]
    weights = torch.tensor(w_vals, dtype=torch.int64).reshape(2, idx + 1)

    return {
        "id": (dp_rank, idx),
        "cost": float(cost),
        "pixels": pixels,
        "mask": mask,
        "nested": {
            "meta": (dp_rank, idx),
            "weights": weights,
        },
    }


def _summarize_row(row: dict[str, Any]) -> dict[str, Any]:
    return {
        "id": [int(row["id"][0]), int(row["id"][1])],
        "cost": float(row["cost"]),
        "pixels_digest": _tensor_digest(row["pixels"]),
        "mask_digest": _tensor_digest(row["mask"]),
        "nested_meta": [int(row["nested"]["meta"][0]), int(row["nested"]["meta"][1])],
        "nested_weights_digest": _tensor_digest(row["nested"]["weights"]),
    }


def _row_cost(row: dict[str, Any]) -> float:
    return float(row["cost"])


def _global_rank(dp_rank: int, cp_rank: int, dp: int, cp: int, cp_outer: bool) -> int:
    return cp_rank * dp + dp_rank if cp_outer else dp_rank * cp + cp_rank


def _dist_mesh_rank(
    rank: int,
    snapshot_dir: str,
    dp: int,
    cp: int,
    cp_outer: bool,
    window_size: int,
    costs_matrix: list[list[float]],
    seed: int,
    resume_at: int,
    tmp_dir: str,
) -> None:
    _ensure_snapshot(snapshot_dir)
    from torchtitan.components.data.balancing import (
        GlobalBalancer,
        MicrobatchBalancingIterDataset,
    )

    dist.init_process_group(
        "gloo", init_method=f"file://{tmp_dir}/init", rank=rank, world_size=dp * cp
    )
    try:
        dp_rank, cp_rank = (rank % dp, rank // dp) if cp_outer else divmod(rank, cp)
        dp_ranks = [_global_rank(d, cp_rank, dp, cp, cp_outer) for d in range(dp)]
        balancer = GlobalBalancer.Config(window_size=window_size, cost_fn=_row_cost).build(
            dp_rank=dp_rank, dp_world_size=dp, dp_ranks=dp_ranks
        )
        num_rows = len(costs_matrix[dp_rank])
        rows = [
            _build_row(dp_rank, i, costs_matrix[dp_rank][i], seed)
            for i in range(num_rows)
        ]
        source = grain.MapDataset.source(rows).to_iter_dataset()
        ds = MicrobatchBalancingIterDataset(source, balancer=balancer)
        it = iter(ds)
        got: list[dict[str, Any]] = []
        if resume_at > 0:
            got.extend(itertools.islice(it, resume_at))
            state = it.get_state()
            it = iter(ds)
            it.set_state(state)
            got.extend(itertools.islice(it, num_rows - resume_at))
        else:
            got.extend(itertools.islice(it, num_rows))
        out = [_summarize_row(r) for r in got]
        Path(tmp_dir, f"rank_{rank}.json").write_text(json.dumps(out), encoding="utf-8")
    finally:
        dist.destroy_process_group()


def _run_mesh_scenario(
    worker_mod: Any,
    snapshot_dir: str,
    cfg: dict[str, Any],
    *,
    timeout_sec: float = 120.0,
) -> dict[str, Any]:
    dp = int(cfg["dp"])
    cp = int(cfg["cp"])
    cp_outer = bool(cfg["cp_outer"])
    window_size = int(cfg["window_size"])
    costs = cfg["costs"]
    seed = int(cfg["seed"])
    resume_at = int(cfg.get("resume_at", 0))
    world_size = dp * cp

    with tempfile.TemporaryDirectory(prefix="tt-mesh-") as tmp_dir:
        ctx = mp.start_processes(
            worker_mod._dist_mesh_rank,
            args=(snapshot_dir, dp, cp, cp_outer, window_size, costs, seed, resume_at, tmp_dir),
            nprocs=world_size,
            join=False,
            start_method="spawn",
        )
        deadline = time.monotonic() + timeout_sec
        timed_out = False
        error: str | None = None
        try:
            while not ctx.join(timeout=0.5):
                if time.monotonic() > deadline:
                    timed_out = True
                    for p in ctx.processes:
                        if p.is_alive():
                            p.kill()
                    for p in ctx.processes:
                        p.join(timeout=2.0)
                    break
        except Exception as exc:
            error = f"{type(exc).__name__}: {exc}"
        if timed_out or error is not None:
            return {"timed_out": timed_out, "error": error, "ranks": None}
        ranks_out = [
            json.loads(Path(tmp_dir, f"rank_{r}.json").read_text(encoding="utf-8"))
            for r in range(world_size)
        ]
        return {"timed_out": False, "error": None, "ranks": ranks_out}


def _make_blob_bytes(size: int, byte_seed: int) -> bytes:
    # Fast deterministic pattern for large payload verification.
    chunk = bytes(((byte_seed + i * 31) & 0xFF) for i in range(4096))
    reps, rem = divmod(size, len(chunk))
    return chunk * reps + chunk[:rem]


def _dist_mutual_swap_rank(
    rank: int,
    snapshot_dir: str,
    size0: int,
    seed0: int,
    size1: int,
    seed1: int,
    tmp_dir: str,
) -> None:
    _ensure_snapshot(snapshot_dir)
    from torchtitan.components.data.balancing import GlobalBalancer

    dist.init_process_group(
        "gloo", init_method=f"file://{tmp_dir}/init", rank=rank, world_size=2
    )
    try:
        balancer = GlobalBalancer.Config(window_size=2, cost_fn=_row_cost).build(
            dp_rank=rank, dp_world_size=2, dp_ranks=[0, 1]
        )
        if rank == 0:
            blob0a = torch.frombuffer(bytearray(_make_blob_bytes(size0, seed0)), dtype=torch.uint8)
            blob0b = torch.frombuffer(bytearray(_make_blob_bytes(size0 + 384, seed0 + 1)), dtype=torch.uint8)
            rows = [
                {"id": (0, 0), "cost": 100.0, "blob": blob0a},
                {"id": (0, 1), "cost": 90.0, "blob": blob0b},
            ]
        else:
            blob1a = torch.frombuffer(bytearray(_make_blob_bytes(size1, seed1)), dtype=torch.uint8)
            blob1b = torch.frombuffer(bytearray(_make_blob_bytes(size1 + 420, seed1 + 1)), dtype=torch.uint8)
            rows = [
                {"id": (1, 0), "cost": 2.0, "blob": blob1a},
                {"id": (1, 1), "cost": 1.0, "blob": blob1b},
            ]
        out_rows = balancer.balance(rows)
        summary = [
            {
                "id": [int(r["id"][0]), int(r["id"][1])],
                "cost": float(r["cost"]),
                "blob_len": int(r["blob"].numel()),
                "blob_digest": hashlib.sha256(r["blob"].contiguous().cpu().numpy().tobytes()).hexdigest(),
            }
            for r in out_rows
        ]
        Path(tmp_dir, f"swap_{rank}.json").write_text(json.dumps(summary), encoding="utf-8")
    finally:
        dist.destroy_process_group()


def _run_mutual_swap(worker_mod: Any, snapshot_dir: str, cfg: dict[str, Any]) -> dict[str, Any]:
    with tempfile.TemporaryDirectory(prefix="tt-swap-") as tmp_dir:
        ctx = mp.start_processes(
            worker_mod._dist_mutual_swap_rank,
            args=(
                snapshot_dir,
                int(cfg["size0"]),
                int(cfg["seed0"]),
                int(cfg["size1"]),
                int(cfg["seed1"]),
                tmp_dir,
            ),
            nprocs=2,
            join=False,
            start_method="spawn",
        )
        deadline = time.monotonic() + 60.0
        timed_out = False
        error: str | None = None
        try:
            while not ctx.join(timeout=0.2):
                if time.monotonic() > deadline:
                    timed_out = True
                    for p in ctx.processes:
                        if p.is_alive():
                            p.kill()
                    for p in ctx.processes:
                        p.join(timeout=2.0)
                    break
        except Exception as exc:
            error = f"{type(exc).__name__}: {exc}"
        if timed_out or error is not None:
            return {"timed_out": timed_out, "error": error, "ranks": None}
        ranks_out = [
            json.loads(Path(tmp_dir, f"swap_{r}.json").read_text(encoding="utf-8"))
            for r in range(2)
        ]
        return {"timed_out": False, "error": None, "ranks": ranks_out}


def _dist_close_unblock_rank(rank: int, snapshot_dir: str, tmp_dir: str) -> None:
    _ensure_snapshot(snapshot_dir)
    from torchtitan.components.data.balancing import GlobalBalancer

    dist.init_process_group(
        "gloo", init_method=f"file://{tmp_dir}/init", rank=rank, world_size=2
    )
    done_flag = Path(tmp_dir, "done.flag")
    try:
        balancer = GlobalBalancer.Config(window_size=2, cost_fn=_row_cost).build(
            dp_rank=rank, dp_world_size=2, dp_ranks=[0, 1]
        )
        if rank == 1:
            # Peer intentionally stalls and never calls balance().
            wait_deadline = time.monotonic() + 10.0
            while not done_flag.exists() and time.monotonic() < wait_deadline:
                time.sleep(0.05)
            return

        rows = [{"id": (0, 0), "cost": 10.0}, {"id": (0, 1), "cost": 5.0}]
        result: dict[str, Any] = {
            "timed_out": False,
            "exception_type": None,
            "exception_msg": None,
            "returned_value_is_none": True,
            "elapsed_sec": None,
        }

        def _call_balance() -> None:
            try:
                val = balancer.balance(rows)
                result["returned_value_is_none"] = val is None
            except BaseException as exc:
                result["exception_type"] = type(exc).__name__
                result["exception_msg"] = str(exc)

        t = threading.Thread(target=_call_balance, daemon=True)
        t.start()
        time.sleep(0.3)
        t0 = time.monotonic()
        balancer.close()
        t.join(timeout=5.0)
        result["elapsed_sec"] = time.monotonic() - t0
        if t.is_alive():
            result["timed_out"] = True
        Path(tmp_dir, "close_result.json").write_text(json.dumps(result), encoding="utf-8")
        done_flag.write_text("1", encoding="utf-8")
    finally:
        # Rank 0 may have an aborted/in-flight gloo collective; avoid hanging in destroy.
        if rank == 1:
            try:
                dist.destroy_process_group()
            except Exception:
                pass


def _run_close_unblock(worker_mod: Any, snapshot_dir: str) -> dict[str, Any]:
    with tempfile.TemporaryDirectory(prefix="tt-close-") as tmp_dir:
        ctx = mp.start_processes(
            worker_mod._dist_close_unblock_rank,
            args=(snapshot_dir, tmp_dir),
            nprocs=2,
            join=False,
            start_method="spawn",
        )
        deadline = time.monotonic() + 60.0
        result_path = Path(tmp_dir, "close_result.json")
        while time.monotonic() < deadline:
            if result_path.is_file():
                # Give rank 1 a moment to exit cleanly.
                time.sleep(0.2)
                break
            if all(not p.is_alive() for p in ctx.processes):
                break
            time.sleep(0.1)
        for p in ctx.processes:
            if p.is_alive():
                p.kill()
        for p in ctx.processes:
            p.join(timeout=2.0)
        if not result_path.is_file():
            return {"timed_out": True, "error": "close_result.json not produced"}
        return json.loads(result_path.read_text(encoding="utf-8"))


def _run_single_rank_and_validation(cfg: dict[str, Any]) -> dict[str, Any]:
    from torchtitan.components.data import GlobalBalancer as ExportedGlobalBalancer
    from torchtitan.components.data.balancing import (
        GlobalBalancer,
        LocalBalancer,
        MicrobatchBalancer,
    )

    obs: dict[str, Any] = {
        "exported_same_class": ExportedGlobalBalancer is GlobalBalancer,
        "is_subclass": issubclass(GlobalBalancer, MicrobatchBalancer),
        "dist_initialized": dist.is_initialized(),
    }

    # dp_world_size == 1 without dist initialized
    single_costs = cfg["single_costs"]
    single_seed = int(cfg["single_seed"])
    balancer = GlobalBalancer.Config(
        window_size=len(single_costs), cost_fn=_row_cost
    ).build(dp_rank=0, dp_world_size=1, dp_ranks=None)
    rows = [_build_row(0, i, c, single_seed) for i, c in enumerate(single_costs)]
    out = balancer.balance(rows)
    obs["single_rank_out"] = [_summarize_row(r) for r in out]

    # dp_world_size > 1 with dp_ranks=None must raise ValueError
    val_exc_type = None
    try:
        GlobalBalancer.Config(window_size=2, cost_fn=_row_cost).build(
            dp_rank=0, dp_world_size=2, dp_ranks=None
        )
    except BaseException as exc:
        val_exc_type = type(exc).__name__
    obs["missing_dp_ranks_exc"] = val_exc_type

    # LocalBalancer non-regression
    local_costs = cfg["local_costs"]
    local_seed = int(cfg["local_seed"])
    lbal = LocalBalancer.Config(
        window_size=len(local_costs), cost_fn=_row_cost
    ).build(dp_rank=0, dp_world_size=1)
    lrows = [_build_row(0, i, c, local_seed) for i, c in enumerate(local_costs)]
    lout = lbal.balance(lrows)
    obs["local_balancer_out"] = [_summarize_row(r) for r in lout]
    return obs


def _run_wiring_checks() -> dict[str, Any]:
    from dataclasses import dataclass
    import types
    from torchtitan.components.data.balancing import MicrobatchBalancer
    from torchtitan.components.data.collators import Collator
    from torchtitan.components.data.loader import GrainDataLoader

    if "torchtitan.components.validator" not in sys.modules:
        _val_stub = types.ModuleType("torchtitan.components.validator")
        class _ValidatorStub:
            class Config:
                pass
        _val_stub.BaseValidator = _ValidatorStub  # type: ignore[attr-defined]
        _val_stub.Validator = _ValidatorStub  # type: ignore[attr-defined]
        sys.modules["torchtitan.components.validator"] = _val_stub

    from torchtitan.trainer import Trainer

    events: list[str] = []
    captured_balancer_kwargs: dict[str, Any] = {}

    class _SpyBalancer(MicrobatchBalancer):
        @dataclass(kw_only=True, slots=True)
        class Config(MicrobatchBalancer.Config):
            pass

        def __init__(self, config: Config, **kwargs: Any) -> None:
            super().__init__(config, **kwargs)
            captured_balancer_kwargs.update(kwargs)

        def balance(self, rows: list[Any]) -> list[Any]:
            return rows

        def close(self) -> None:
            events.append("balancer.close")

    class _DummyCollator(Collator):
        @dataclass(kw_only=True, slots=True)
        class Config(Collator.Config):
            pass

        def __init__(self, config: Config, **kwargs: Any) -> None:
            del config, kwargs

        def __call__(self, rows: Any) -> Any:
            return rows[0]

    class _DummyDatasetConfig:
        def build(self, *, context: Any, dataset_iteration_policy: Any) -> Any:
            del context, dataset_iteration_policy
            return grain.MapDataset.source([{"x": i} for i in range(16)]).repeat()

    loader = GrainDataLoader(
        GrainDataLoader.Config(
            dataset=_DummyDatasetConfig(),  # type: ignore[arg-type]
            collator=_DummyCollator.Config(),
            balancer=_SpyBalancer.Config(window_size=2),
            repeat=True,
            num_prefetch_microbatches=1,
        ),
        dp_world_size=2,
        dp_rank=0,
        tokenizer=SimpleNamespace(),  # type: ignore[arg-type]
        max_context_length=16,
        num_tokens_per_microbatch=16,
        dp_ranks=[10, 20],
    )
    orig_iter_close = loader._iterator.close

    def _wrapped_iter_close() -> None:
        events.append("iterator.close")
        orig_iter_close()

    loader._iterator.close = _wrapped_iter_close  # type: ignore[method-assign]
    loader.close()

    # Probe Trainer.__init__ wiring for both dp_enabled=True and dp_enabled=False
    class _StopAfterDataloader(Exception):
        pass

    trainer_results: dict[str, Any] = {}
    orig_get_pg_ranks = torch.distributed.get_process_group_ranks
    try:
        for dp_enabled in (True, False):
            captured_dl_kwargs: dict[str, Any] = {}
            sentinel_group = object()

            def _fake_get_pg_ranks(group: Any) -> list[int]:
                if group is sentinel_group:
                    return [3, 7]
                raise AssertionError("unexpected process group")

            torch.distributed.get_process_group_ranks = _fake_get_pg_ranks  # type: ignore[assignment]

            class _FakeMesh:
                mesh_dim_names = ("dp",)

                def __init__(self) -> None:
                    self.mesh = torch.tensor([3, 7], dtype=torch.int64)

                @property
                def ndim(self) -> int:
                    return int(self.mesh.ndim)

                def _check_dim(self, mesh_dim: int | str | None) -> None:
                    if mesh_dim not in (None, 0, "dp"):
                        raise ValueError(f"Invalid mesh_dim: {mesh_dim!r}")

                def size(self, mesh_dim: int | str | None = None) -> int:
                    self._check_dim(mesh_dim)
                    return int(self.mesh.numel())

                def get_rank(self) -> int:
                    return int(self.mesh[0].item())

                def get_local_rank(self, mesh_dim: int | str | None = None) -> int:
                    self._check_dim(mesh_dim)
                    return 0

                def get_coordinate(self) -> list[int]:
                    return [0]

                def get_group(self, mesh_dim: int | str | None = None) -> Any:
                    self._check_dim(mesh_dim)
                    return sentinel_group

                def get_all_groups(self) -> list[Any]:
                    return [sentinel_group]

            class _FakePctx:
                def __init__(self) -> None:
                    self.dp_enabled = dp_enabled
                    self.pp_enabled = False

                def get_mesh(self, name: str) -> Any:
                    if name == "dp":
                        return _FakeMesh()
                    raise KeyError(name)

            class _FakeEngine:
                def __init__(self, *args: Any, **kwargs: Any) -> None:
                    del args, kwargs
                    self.parallelism_context = _FakePctx()
                    self.device_memory_monitor = None
                    self.has_quantization = False

            class _ProbeTrainer(Trainer):
                engine_cls = _FakeEngine  # type: ignore[assignment]

            def _dl_build(**kwargs: Any) -> Any:
                captured_dl_kwargs.update(kwargs)
                raise _StopAfterDataloader()

            cfg = SimpleNamespace(
                model=SimpleNamespace(max_context_length=16),
                override=SimpleNamespace(imports=[]),
                precision=None,
                dump_folder="/tmp",
                maybe_log=lambda: None,
                to_dict=lambda: {},
                metrics=SimpleNamespace(build=lambda **kw: SimpleNamespace(color="")),
                parallelism=SimpleNamespace(
                    pipeline_parallel_schedule=None, num_pp_microbatches=1
                ),
                training=SimpleNamespace(
                    num_tokens_per_microbatch_per_dp_rank=16,
                    num_tokens_per_train_step=-1,
                ),
                tokenizer=SimpleNamespace(build=lambda **kw: None),
                vision_processor=None,
                hf_assets_path="",
                dataloader=SimpleNamespace(max_num_documents=None, build=_dl_build),
            )
            try:
                _ProbeTrainer(cfg)  # type: ignore[arg-type]
            except _StopAfterDataloader:
                pass
            key = "dp_enabled" if dp_enabled else "dp_disabled"
            trainer_results[key] = {
                "has_dp_ranks_kwarg": "dp_ranks" in captured_dl_kwargs,
                "dp_ranks": captured_dl_kwargs.get("dp_ranks"),
                "dp_world_size": captured_dl_kwargs.get("dp_world_size"),
                "dp_rank": captured_dl_kwargs.get("dp_rank"),
            }
    finally:
        torch.distributed.get_process_group_ranks = orig_get_pg_ranks  # type: ignore[assignment]

    return {
        "loader_dp_ranks": list(captured_balancer_kwargs["dp_ranks"])
        if captured_balancer_kwargs.get("dp_ranks") is not None
        else None,
        "loader_close_events": events,
        "trainer": trainer_results,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    payload = json.loads(Path(args.input).read_text(encoding="utf-8"))
    snapshot_dir = str(payload["snapshot_dir"])
    _ensure_snapshot(snapshot_dir)

    worker_dir = str(Path(__file__).resolve().parent)
    if worker_dir not in sys.path:
        sys.path.insert(0, worker_dir)
    import worker as worker_mod

    observations: dict[str, Any] = {
        "run_nonce": payload["run_nonce"],
        "single_and_local": _run_single_rank_and_validation(payload["single_and_local"]),
        "mesh_dp4_cp2": _run_mesh_scenario(worker_mod, snapshot_dir, payload["mesh_dp4_cp2"]),
        "mesh_dp2_cp2_outer": _run_mesh_scenario(
            worker_mod, snapshot_dir, payload["mesh_dp2_cp2_outer"]
        ),
        "resume_continuous": _run_mesh_scenario(
            worker_mod, snapshot_dir, {**payload["resume_dp3_cp1"], "resume_at": 0}
        ),
        "resume_restored": _run_mesh_scenario(
            worker_mod, snapshot_dir, payload["resume_dp3_cp1"]
        ),
        "mutual_swap": _run_mutual_swap(worker_mod, snapshot_dir, payload["mutual_swap"]),
        "close_unblock": _run_close_unblock(worker_mod, snapshot_dir),
        "wiring": _run_wiring_checks(),
    }

    Path(args.output).write_text(
        json.dumps(observations, ensure_ascii=False), encoding="utf-8"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
