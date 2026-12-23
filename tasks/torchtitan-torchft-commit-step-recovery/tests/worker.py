"""Unprivileged observation-only verifier worker for torchtitan-torchft-commit-step-recovery.

Imports TorchTitan exclusively from the read-only candidate snapshot (appended
after stdlib and root-owned site-packages), exercises every required behavioral
invariant strictly through public APIs, and writes raw observations to the
root-specified output JSON path. Expected values and pass/fail grading live
solely in the trusted root parent (grade.py).
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
import traceback
from contextlib import nullcontext
from dataclasses import dataclass
from datetime import timedelta
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import torch
import torch.nn as nn


def _configure_candidate_path(candidate_root: str) -> None:
    if candidate_root not in sys.path:
        sys.path.append(candidate_root)


class _TrainState:
    def __init__(self, step: int) -> None:
        self.step = step

    def state_dict(self) -> dict[str, int]:
        return {"step": self.step}

    def load_state_dict(self, sd: dict[str, int]) -> None:
        self.step = sd["step"]


class _StatefulManager(mock.MagicMock):
    """Fake torchft.Manager defining state_dict/load_state_dict for DCP."""

    step = 0
    batches_committed = 0

    def state_dict(self) -> dict[str, int]:
        return {"step": self.step, "batches_committed": self.batches_committed}

    def load_state_dict(self, state_dict: dict[str, int]) -> None:
        self.step = state_dict["step"]
        self.batches_committed = state_dict["batches_committed"]


class _DummyFTManager:
    def __init__(
        self,
        *,
        enabled: bool = True,
        replica_id: int = 0,
        participating_rank: int = 0,
        use_async_quorum: bool = True,
    ) -> None:
        self._enabled = enabled
        self.replica_id = replica_id
        self.use_async_quorum = use_async_quorum
        if enabled:
            self.manager = _StatefulManager()
            self.manager.participating_rank.return_value = participating_rank
            self.manager.should_commit.return_value = True
        else:
            self.manager = None

    @property
    def enabled(self) -> bool:
        return self._enabled


class _CommittedStepManager:
    """Fake torchft.Manager modeling per-step commit votes and healing."""

    def __init__(self, votes: list[bool], *, use_async_quorum: bool = True) -> None:
        self._votes = iter(votes)
        self.use_async_quorum = use_async_quorum
        self.step = 0
        self.recover_to: int | None = None
        self.source_step_offset = 0
        self.load_train_state = None
        self.should_commit_calls = 0
        self.start_quorum_calls = 0

    def _recover(self) -> None:
        if self.recover_to is not None:
            target = self.recover_to
            self.recover_to = None
            self.step = target
            self.load_train_state(
                {"step": self.step + self.source_step_offset, "ntokens_seen": 4}
            )

    def start_quorum(self) -> None:
        self.start_quorum_calls += 1
        if not self.use_async_quorum:
            self._recover()

    def should_commit(self) -> bool:
        self.should_commit_calls += 1
        self._recover()
        vote = next(self._votes)
        self.step += int(vote)
        return vote

    def report_error(self, _err: Exception) -> None:
        pass

    def current_step(self) -> int:
        return self.step


def _make_cpu_clipper_cls():
    from torchtitan.components.optim.optim import GradientClipper

    class _CpuClipper(GradientClipper):
        @dataclass(kw_only=True, slots=True)
        class Config(GradientClipper.Config):
            pass

        def clip_grad_norm_(
            self,
            parameters: list[nn.Parameter],
            max_norm: float | int,
            *,
            parallelism_context,
        ) -> torch.Tensor:
            return torch.nn.utils.clip_grad_norm_(parameters, max_norm)

    return _CpuClipper


def _make_fake_pc(
    *,
    dp_enabled: bool = False,
    dp_cp_enabled: bool = True,
    dp_size: int = 1,
    cp_size: int = 2,
    loss_size: int = 2,
):
    dp_mesh = SimpleNamespace(size=lambda: dp_size) if dp_enabled else None
    cp_mesh = SimpleNamespace(size=lambda: cp_size) if cp_size > 1 else None
    loss_mesh = SimpleNamespace(size=lambda: loss_size, get_group=lambda: None)
    meshes = {"dp": dp_mesh, "cp": cp_mesh, "loss": loss_mesh, "pp": None}
    return SimpleNamespace(
        dp_enabled=dp_enabled,
        dp_cp_enabled=dp_cp_enabled,
        pp_enabled=False,
        ep_enabled=False,
        tp_enabled=False,
        dp_replicate=1,
        dp_shard=dp_size,
        cp=cp_size,
        get_mesh=lambda name: meshes[name],
        get_optional_mesh=lambda name: meshes.get(name),
    )


def _build_real_optim(
    *,
    base_lr: float,
    warmup_steps: int,
    training_steps: int,
    with_ema: bool = False,
    manager=None,
    use_async_quorum: bool = True,
    parallelism_context=None,
):
    from torchtitan.components.optim import AdamW, LRSchedulersContainer
    from torchtitan.experiments.torchft.optimizer import (
        TorchFTOptim,
        TorchFTOptimizersContainer,
    )

    CpuClipper = _make_cpu_clipper_cls()
    model = nn.Linear(1, 1, bias=False)
    with torch.no_grad():
        model.weight.fill_(1.0)
    model.weight.grad = torch.ones_like(model.weight)

    pc = parallelism_context or _make_fake_pc()
    optim_cfg = TorchFTOptim.Config(
        optimizer=TorchFTOptimizersContainer.Config(
            optimizers=[
                AdamW.Config(
                    pattern=r".*",
                    lr=base_lr,
                    weight_decay=0.0,
                    fused=False,
                )
            ]
        ),
        lr_scheduler=LRSchedulersContainer.Config(warmup_steps=warmup_steps),
        gradient_clipper=CpuClipper.Config(),
        max_norm=10.0,
    )
    optim = TorchFTOptim(
        optim_cfg,
        model_parts=[model],
        parallelism_context=pc,
        training_steps=training_steps,
        pp_has_last_stage=True,
    )
    if with_ema:
        optim.ema = mock.Mock()
    if manager is not None:
        ft_ns = SimpleNamespace(
            enabled=True,
            use_async_quorum=use_async_quorum,
            manager=manager,
        )
        optim.configure_fault_tolerance(ft_ns)
        optim.optimizers.configure_fault_tolerance(ft_ns)
    return model, optim


def _step_optim(optim, loss: torch.Tensor, *, current_step: int):
    with mock.patch.object(torch.distributed, "all_reduce", lambda *a, **kw: None):
        return optim.step(loss, current_step=current_step)


def _train_state_loader(engine, lr_schedulers):
    import torchtitan.experiments.torchft.trainer as ft

    def load(state_dict: dict[str, int]) -> None:
        ft.FaultTolerantTrainingEngine.load_state_dict(engine, state_dict)
        lr_schedulers.load_state_dict({"last_epoch": state_dict["step"]})
        for scheduler in lr_schedulers.schedulers:
            for group, lr in zip(
                scheduler.optimizer.param_groups, scheduler.get_last_lr(), strict=True
            ):
                group["lr"] = lr

    return load


def _make_microbatch(tokens: int = 4):
    return SimpleNamespace(
        labels=torch.arange(tokens),
        loss_token_counts=torch.tensor(tokens),
        routing_token_counts=torch.tensor([tokens]),
        as_input_dict=lambda: {
            "positions": torch.arange(tokens),
            "padding_mask": torch.zeros(tokens, dtype=torch.bool),
        },
    )


def _run_checkpoint_checks(params: dict) -> dict:
    from torchtitan.components.optim import AdamW, LRSchedulersContainer
    from torchtitan.experiments.torchft.checkpoint import TorchFTCheckpointManager
    from torchtitan.experiments.torchft.optimizer import TorchFTOptimizersContainer

    ckpt_step = int(params["ckpt_step"])
    ckpt_batches = int(params["ckpt_batches"])
    sentinel_step = int(params["sentinel_step"])

    def build_replica(
        tmp_dir: str,
        replica_id: int,
        *,
        train_state: _TrainState,
        per_step_quorum: bool,
    ):
        model = nn.Linear(1, 1, bias=False)
        ft_manager = _DummyFTManager(
            replica_id=replica_id, use_async_quorum=per_step_quorum
        )
        optimizers = TorchFTOptimizersContainer(
            TorchFTOptimizersContainer.Config(
                optimizers=[
                    AdamW.Config(pattern=r".*", lr=0.08, weight_decay=0.0, fused=False)
                ]
            ),
            model_parts=[model],
        )
        optimizers.configure_fault_tolerance(ft_manager)
        schedulers = LRSchedulersContainer.Config(warmup_steps=0).build(
            optimizers=optimizers, training_steps=max(ckpt_step + 4, 8)
        )
        checkpoint = TorchFTCheckpointManager(
            TorchFTCheckpointManager.Config(
                folder=os.path.join(tmp_dir, str(replica_id)),
                interval=1,
                keep_latest_k=0,
                initial_load_model_only=False,
                enable_ft_dataloader_checkpoints=False,
            ),
            model_parts=[model],
            optimizers=optimizers,
            lr_schedulers=schedulers,
            ema=None,
            extra_states={"train_state": train_state},
            sd_adapter=None,
            ft_manager=ft_manager,
        )
        load_fn, save_fn = ft_manager.manager.set_state_dict_fns.call_args.args
        return checkpoint, ft_manager.manager, save_fn, load_fn

    out: dict = {}
    with tempfile.TemporaryDirectory() as tmp1:
        ckpt_s, mgr_s, rec_save_s, _ = build_replica(
            tmp1, 0, train_state=_TrainState(ckpt_step), per_step_quorum=True
        )
        mgr_s.step = ckpt_step
        mgr_s.batches_committed = ckpt_batches
        saved_ok = bool(ckpt_s.save(curr_step=ckpt_step))
        rec_sd = rec_save_s()
        rec_has_manager_payload = any(
            isinstance(v, dict)
            and (
                v.get("step") == ckpt_step
                and v.get("batches_committed") == ckpt_batches
            )
            for v in rec_sd.values()
        )
        rec_keys = sorted(rec_sd.keys())
        ckpt_s.close()

        resumed_ts = _TrainState(0)
        ckpt_r, mgr_r, _, _ = build_replica(
            tmp1, 0, train_state=resumed_ts, per_step_quorum=True
        )
        mgr_r.step = 0
        mgr_r.batches_committed = 0
        loaded_ok = bool(ckpt_r.load())
        out["per_step"] = {
            "saved_ok": saved_ok,
            "loaded_ok": loaded_ok,
            "resumed_manager_step": mgr_r.step,
            "resumed_manager_batches": mgr_r.batches_committed,
            "resumed_train_state_step": resumed_ts.step,
            "recovery_keys": rec_keys,
            "recovery_has_manager_payload": rec_has_manager_payload,
        }
        ckpt_r.close()

    with tempfile.TemporaryDirectory() as tmp2:
        ckpt_s, mgr_s, rec_save_s, _ = build_replica(
            tmp2, 0, train_state=_TrainState(ckpt_step), per_step_quorum=False
        )
        mgr_s.step = sentinel_step
        mgr_s.batches_committed = ckpt_batches
        saved_ok = bool(ckpt_s.save(curr_step=ckpt_step))
        rec_sd = rec_save_s()
        rec_has_manager_payload = any(
            isinstance(v, dict)
            and (
                v.get("step") == sentinel_step
                and v.get("batches_committed") == ckpt_batches
            )
            for v in rec_sd.values()
        )
        rec_keys = sorted(rec_sd.keys())
        ckpt_s.close()

        resumed_ts = _TrainState(0)
        ckpt_r, mgr_r, _, _ = build_replica(
            tmp2, 0, train_state=resumed_ts, per_step_quorum=False
        )
        mgr_r.step = 0
        mgr_r.batches_committed = 0
        loaded_ok = bool(ckpt_r.load())
        out["semi_sync"] = {
            "saved_ok": saved_ok,
            "loaded_ok": loaded_ok,
            "resumed_manager_step": mgr_r.step,
            "resumed_manager_batches": mgr_r.batches_committed,
            "resumed_train_state_step": resumed_ts.step,
            "recovery_keys": rec_keys,
            "recovery_has_manager_payload": rec_has_manager_payload,
        }
        ckpt_r.close()

    # Loading a checkpoint saved without per-step quorum manager state in
    # per-step quorum mode should fail (not silently keep step 0).
    with tempfile.TemporaryDirectory() as tmp3:
        ckpt_s, mgr_s, _, _ = build_replica(
            tmp3, 0, train_state=_TrainState(ckpt_step), per_step_quorum=False
        )
        mgr_s.step = sentinel_step
        ckpt_s.save(curr_step=ckpt_step)
        ckpt_s.close()

        ckpt_r, mgr_r, _, _ = build_replica(
            tmp3, 0, train_state=_TrainState(0), per_step_quorum=True
        )
        missing_state_error = None
        try:
            ckpt_r.load()
        except BaseException as exc:
            if isinstance(exc, (KeyboardInterrupt, SystemExit)):
                raise
            missing_state_error = f"{type(exc).__name__}: {exc}"
        out["missing_manager_state_load"] = {
            "raised": missing_state_error is not None,
            "error": missing_state_error,
        }
        ckpt_r.close()

    return out


def _run_manager_max_retries_checks(params: dict) -> dict:
    import importlib

    import torchtitan.experiments.torchft.config.job_config as ft_cfg_mod
    import torchtitan.experiments.torchft.manager as mgr_mod

    explicit_retries = int(params["max_retries_val"])
    captured_calls: list[dict] = []

    class _FakePG:
        def __init__(self, timeout=None):
            self.timeout = timeout

    class _FakeManagedPG:
        def __init__(self, manager):
            self.manager = manager
            self.registered = []

        def register(self, name: str) -> None:
            self.registered.append(name)

    class _FakeManager:
        def __init__(self, **kwargs):
            captured_calls.append(kwargs)

    fake_torchft = SimpleNamespace(
        ProcessGroupGloo=_FakePG,
        ProcessGroupNCCL=_FakePG,
        Manager=_FakeManager,
        process_group=SimpleNamespace(ManagedProcessGroup=_FakeManagedPG),
    )

    default_mgr_cfg = mgr_mod.TorchFTManager.Config()
    default_ft_cfg = ft_cfg_mod.FaultTolerance()

    neg_errors: list[str | None] = []
    for bad in (-1, -explicit_retries - 1):
        err = None
        try:
            mgr_mod.TorchFTManager.Config(max_retries=bad)
        except Exception as exc:
            err = type(exc).__name__
        neg_errors.append(err)

    ft_neg_err = None
    try:
        ft_cfg_mod.FaultTolerance(max_retries=-2)
    except Exception as exc:
        ft_neg_err = type(exc).__name__

    zero_ok = True
    zero_err = None
    try:
        mgr_mod.TorchFTManager.Config(max_retries=0)
    except Exception as exc:
        zero_ok = False
        zero_err = f"{type(exc).__name__}: {exc}"

    forwarded: dict[str, object] = {}
    with (
        mock.patch.object(mgr_mod, "has_torchft", True),
        mock.patch.object(mgr_mod, "torchft", fake_torchft, create=True),
    ):
        for label, cfg_kwargs in (
            ("default_per_step", {"enable": True}),
            ("explicit_per_step", {"enable": True, "max_retries": explicit_retries}),
            ("zero_per_step", {"enable": True, "max_retries": 0}),
            ("none_per_step", {"enable": True, "max_retries": None}),
            (
                "local_sgd",
                {
                    "enable": True,
                    "max_retries": explicit_retries,
                    "semi_sync_method": "local_sgd",
                },
            ),
            (
                "diloco",
                {
                    "enable": True,
                    "max_retries": explicit_retries,
                    "semi_sync_method": "diloco",
                },
            ),
        ):
            captured_calls.clear()
            cfg = mgr_mod.TorchFTManager.Config(**cfg_kwargs)
            mgr_mod.TorchFTManager(cfg)
            call_kwargs = captured_calls[-1] if captured_calls else {}
            forwarded[label] = {
                "has_max_retries_kwarg": "max_retries" in call_kwargs,
                "max_retries": call_kwargs.get("max_retries"),
            }

    return {
        "default_manager_config": getattr(default_mgr_cfg, "max_retries", "MISSING"),
        "default_fault_tolerance_config": getattr(
            default_ft_cfg, "max_retries", "MISSING"
        ),
        "negative_errors": neg_errors,
        "ft_negative_error": ft_neg_err,
        "zero_ok": zero_ok,
        "zero_err": zero_err,
        "forwarded": forwarded,
    }


def _run_trainer_config_checks() -> dict:
    from torchtitan.components.optim import Optim, OptimizersContainer
    from torchtitan.experiments.torchft.config.job_config import FaultTolerance
    from torchtitan.experiments.torchft.optimizer import (
        TorchFTOptim,
        TorchFTOptimizersContainer,
    )
    from torchtitan.experiments.torchft.trainer import FaultTolerantTrainer
    from torchtitan.config.parallelism import ParallelismConfig
    from torchtitan.models.llama3 import build_model_config

    model_cfg = build_model_config(
        "debugmodel",
        seq_len=2048,
        attn_backend="flex",
        parallelism=ParallelismConfig(),
    )

    def attempt(optim_cfg, ft_cfg):
        try:
            FaultTolerantTrainer.Config(
                model=model_cfg,
                optim=optim_cfg,
                fault_tolerance=ft_cfg,
            )
            return None
        except Exception as exc:
            return type(exc).__name__

    return {
        "plain_optim_per_step": attempt(
            Optim.Config(optimizer=OptimizersContainer.Config()),
            FaultTolerance(enable=True, semi_sync_method=None),
        ),
        "ft_optim_plain_container_per_step": attempt(
            TorchFTOptim.Config(optimizer=OptimizersContainer.Config()),
            FaultTolerance(enable=True, semi_sync_method=None),
        ),
        "plain_optim_ft_container_per_step": attempt(
            Optim.Config(optimizer=TorchFTOptimizersContainer.Config()),
            FaultTolerance(enable=True, semi_sync_method=None),
        ),
        "valid_ft_per_step": attempt(
            TorchFTOptim.Config(optimizer=TorchFTOptimizersContainer.Config()),
            FaultTolerance(enable=True, semi_sync_method=None),
        ),
        "plain_optim_semi_sync": attempt(
            Optim.Config(optimizer=OptimizersContainer.Config()),
            FaultTolerance(enable=True, semi_sync_method="local_sgd"),
        ),
        "plain_optim_disabled": attempt(
            Optim.Config(optimizer=OptimizersContainer.Config()),
            FaultTolerance(enable=False),
        ),
    }


def _run_optim_step_checks(params: dict) -> dict:
    base_lr = float(params["base_lr"])
    ckpt_lr = float(params["checkpoint_lr"])

    # Case 1: per-step quorum vote False then True with EMA and real TorchFTOptim
    mgr = _CommittedStepManager(votes=[False, True])
    model, optim = _build_real_optim(
        base_lr=base_lr,
        warmup_steps=30,
        training_steps=30,
        with_ema=True,
        manager=mgr,
        use_async_quorum=True,
    )
    w0 = float(model.weight.item())
    lr0 = float(optim.optimizers.optimizers[0].param_groups[0]["lr"])
    epoch0 = int(optim.lr_schedulers.state_dict()["last_epoch"])

    _step_optim(optim, torch.tensor(1.5), current_step=7)
    after_no = {
        "weight": float(model.weight.item()),
        "weight_changed": float(model.weight.item()) != w0,
        "lr": float(optim.optimizers.optimizers[0].param_groups[0]["lr"]),
        "last_epoch": int(optim.lr_schedulers.state_dict()["last_epoch"]),
        "ema_calls": optim.ema.step.call_count,
        "should_commit_calls": mgr.should_commit_calls,
    }

    model.weight.grad = torch.ones_like(model.weight)
    _step_optim(optim, torch.tensor(1.5), current_step=7)
    after_yes = {
        "weight": float(model.weight.item()),
        "weight_changed": float(model.weight.item()) != w0,
        "lr": float(optim.optimizers.optimizers[0].param_groups[0]["lr"]),
        "last_epoch": int(optim.lr_schedulers.state_dict()["last_epoch"]),
        "ema_calls": optim.ema.step.call_count,
        "ema_call_args": [list(c.args) for c in optim.ema.step.call_args_list],
        "should_commit_calls": mgr.should_commit_calls,
    }

    # Case 2: lr_scheduler excluded resume (custom param-group LR, epoch=0)
    mgr2 = _CommittedStepManager(votes=[False, True])
    model2, optim2 = _build_real_optim(
        base_lr=base_lr,
        warmup_steps=30,
        training_steps=30,
        with_ema=True,
        manager=mgr2,
        use_async_quorum=True,
    )
    for g in optim2.optimizers.optimizers[0].param_groups:
        g["lr"] = ckpt_lr
    w2_0 = float(model2.weight.item())
    _step_optim(optim2, torch.tensor(1.0), current_step=20)
    excl_no = {
        "weight_changed": float(model2.weight.item()) != w2_0,
        "lr": float(optim2.optimizers.optimizers[0].param_groups[0]["lr"]),
        "last_epoch": int(optim2.lr_schedulers.state_dict()["last_epoch"]),
        "ema_calls": optim2.ema.step.call_count,
    }
    model2.weight.grad = torch.ones_like(model2.weight)
    _step_optim(optim2, torch.tensor(1.0), current_step=20)
    excl_yes = {
        "weight_changed": float(model2.weight.item()) != w2_0,
        "lr_after": float(optim2.optimizers.optimizers[0].param_groups[0]["lr"]),
        "last_epoch": int(optim2.lr_schedulers.state_dict()["last_epoch"]),
        "ema_calls": optim2.ema.step.call_count,
    }

    # Case 3: semi-sync (use_async_quorum=False) does not gate via should_commit
    mgr3 = _CommittedStepManager(votes=[False])
    model3, optim3 = _build_real_optim(
        base_lr=base_lr,
        warmup_steps=30,
        training_steps=30,
        with_ema=True,
        manager=mgr3,
        use_async_quorum=False,
    )
    w3_0 = float(model3.weight.item())
    _step_optim(optim3, torch.tensor(1.0), current_step=4)
    semi_sync = {
        "weight_changed": float(model3.weight.item()) != w3_0,
        "last_epoch": int(optim3.lr_schedulers.state_dict()["last_epoch"]),
        "ema_calls": optim3.ema.step.call_count,
        "should_commit_calls": mgr3.should_commit_calls,
    }

    return {
        "initial_lr": lr0,
        "initial_epoch": epoch0,
        "after_vote_no": after_no,
        "after_vote_yes": after_yes,
        "excluded_sched_no": excl_no,
        "excluded_sched_yes": excl_yes,
        "semi_sync": semi_sync,
    }


def _run_engine_optim_step_checks(params: dict) -> dict:
    import torchtitan.experiments.torchft.trainer as ft

    base_lr = float(params["base_lr"])
    cases = [
        (
            "resume",
            True,
            3,
            0,
            [(None, True), (None, False), (None, True), (22, True)],
        ),
        (
            "heal_vote_no",
            True,
            None,
            10,
            [(None, True), (None, True), (9, False), (None, True)],
        ),
        (
            "sync_heal_vote_yes",
            False,
            None,
            10,
            [(None, True), (9, True)],
        ),
        (
            "sync_heal_vote_no",
            False,
            None,
            10,
            [(None, True), (9, False)],
        ),
    ]
    results = {}
    for name, mgr_async, loaded_step, offset, attempts in cases:
        mgr = _CommittedStepManager(
            votes=[v for _, v in attempts], use_async_quorum=mgr_async
        )
        mgr.source_step_offset = offset
        model, optim = _build_real_optim(
            base_lr=base_lr,
            warmup_steps=30,
            training_steps=30,
            with_ema=False,
            manager=mgr,
            use_async_quorum=True,
        )
        engine = object.__new__(ft.FaultTolerantTrainingEngine)
        engine.ft_manager = SimpleNamespace(
            enabled=True, use_async_quorum=True, manager=mgr
        )
        engine.optim = optim
        engine.loss = torch.tensor(1.0)
        engine.sdc_replayer = None
        engine.num_completed_steps = 0
        engine.ntokens_seen = 0
        mgr.load_train_state = _train_state_loader(engine, optim.lr_schedulers)
        if loaded_step is not None:
            mgr.load_train_state({"step": loaded_step, "ntokens_seen": 0})

        history = []
        for recover_to, _vote in attempts:
            mgr.recover_to = recover_to
            model.weight.grad = torch.ones_like(model.weight)
            optim.zero_grad()
            with mock.patch.object(torch.distributed, "all_reduce", lambda *a, **kw: None):
                engine.optim_step()
            history.append(
                {
                    "num_completed_steps": int(engine.num_completed_steps),
                    "state_dict_step": int(engine.state_dict()["step"]),
                    "last_epoch": int(optim.lr_schedulers.state_dict()["last_epoch"]),
                    "lr": float(optim.optimizers.optimizers[0].param_groups[0]["lr"]),
                }
            )
        results[name] = history
    return results


def _run_replica_group_train_steps(
    *,
    base_lr: float,
    votes: list[bool],
    recover_to: int | None = None,
    source_step_offset: int = 0,
    loaded_step: int | None = None,
    recover_attempt: int = -1,
    load_lr_schedule: bool = True,
    checkpoint_lr: float = 0.0,
    step_flops: int = 400,
    log_freq: int = 10,
    dp_degree: int = 1,
    cp_degree: int = 2,
    use_ft_pg: bool = True,
):
    import torchtitan.experiments.torchft.trainer as ft
    from torchtitan.observability.metrics import MetricsProcessor
    from torchtitan.training_engine import ForwardBackwardResult

    mgr = _CommittedStepManager(votes=votes, use_async_quorum=True)
    mgr.source_step_offset = source_step_offset
    dp_cp_enabled = dp_degree * cp_degree > 1
    pc = _make_fake_pc(
        dp_enabled=dp_degree > 1,
        dp_cp_enabled=dp_cp_enabled,
        dp_size=dp_degree,
        cp_size=cp_degree,
        loss_size=dp_degree * cp_degree,
    )
    ft_pg = mock.Mock(size=lambda: 3) if use_ft_pg else None
    model, optim = _build_real_optim(
        base_lr=base_lr,
        warmup_steps=30,
        training_steps=30,
        with_ema=False,
        manager=mgr,
        use_async_quorum=True,
        parallelism_context=pc,
    )

    def forward_backward(**_kwargs):
        model.weight.grad = torch.ones_like(model.weight)
        return ForwardBackwardResult(torch.tensor(2.0), [], step_flops)

    engine = object.__new__(ft.FaultTolerantTrainingEngine)
    engine.config = SimpleNamespace(
        training=SimpleNamespace(disable_accelerator_graphs=True)
    )
    engine.device = torch.device("cpu")
    engine.parallelism_context = pc
    engine.ft_manager = SimpleNamespace(
        enabled=True,
        use_async_quorum=True,
        manager=mgr,
        loss_sync_pg=ft_pg,
        group_size=4,
    )
    engine.optim = optim
    engine.num_completed_steps = 0
    engine.ntokens_seen = 4
    engine.loss = torch.tensor(2.0)
    engine.sdc_replayer = None
    engine.model_config = SimpleNamespace(mtp_layers=None)
    engine.forward_backward = forward_backward
    mgr.load_train_state = _train_state_loader(engine, optim.lr_schedulers)

    if loaded_step is not None:
        if load_lr_schedule:
            mgr.load_train_state({"step": loaded_step, "ntokens_seen": 4})
        else:
            ft.FaultTolerantTrainingEngine.load_state_dict(
                engine, {"step": loaded_step, "ntokens_seen": 4}
            )
            for group in optim.optimizers.optimizers[0].param_groups:
                group["lr"] = checkpoint_lr

    metrics_processor = SimpleNamespace(
        step_last_log=None,
        config=SimpleNamespace(log_freq=log_freq),
        flush=mock.Mock(),
    )
    metrics_processor.should_log = lambda step: MetricsProcessor.should_log(
        metrics_processor, step
    )
    resets: list[int] = []
    reduced_ft_pg: list[bool] = []
    max_reduced: list[bool] = []
    logged_records: list[dict] = []

    metrics_processor.reset = mock.Mock(side_effect=lambda: resets.append(len(reduced_ft_pg)))

    def log_async(step, global_avg_loss, global_max_loss, grad_norm, extra_metrics=None, num_flops=None, **_kwargs):
        divisor = step - metrics_processor.step_last_log
        metrics_processor.step_last_log = step
        logged_records.append(
            {
                "attempt": len(reduced_ft_pg),
                "step": int(step),
                "avg_loss": float(global_avg_loss),
                "max_loss": float(global_max_loss),
                "lr": float(extra_metrics["lr"]),
                "num_flops": float(num_flops),
                "divisor": int(divisor),
            }
        )

    metrics_processor.log_async = mock.Mock(side_effect=log_async)

    trainer = mock.Mock(
        spec=ft.FaultTolerantTrainer,
        engine=engine,
        metrics_processor=metrics_processor,
        config=SimpleNamespace(
            dataloader=SimpleNamespace(num_mtp_layers=0),
            model=SimpleNamespace(
                traverse=lambda _: iter((("aux_loss", mock.Mock(), None, None),))
            ),
        ),
        _local_num_flops_since_last_log=0,
        gradient_accumulation_steps=1,
        num_pp_microbatches=1,
    )

    def fake_dist_sum(value, mesh, *extra):
        t = value.clone() if isinstance(value, torch.Tensor) else torch.tensor(value)
        if t.ndim > 0:
            # Token-count vector: preserve shape and scale by mesh size.
            return t * (mesh.size() if mesh is not None else 1)
        # Scalar reductions (loss, ntokens, flops): emulate sum across extra ft_pg / dp_mesh.
        factor = 1
        if mesh is not None and t.dtype == torch.float64:
            factor *= mesh.size()
        if extra and extra[0] is not None:
            factor *= extra[0].size()
        elif t.dtype != torch.float64 and mesh is not None and t.dtype.is_floating_point:
            # No ft_pg: emulate multi-rank sum of 3 replicas for loss averaging check.
            factor *= 3
        return (t * factor).clone()

    dist_sum = mock.Mock(side_effect=fake_dist_sum)
    dist_max = mock.Mock(side_effect=lambda *args: torch.tensor(2.0))
    mb = _make_microbatch(4)
    idx_recover = recover_attempt % len(votes)
    with (
        mock.patch.object(ft.dist_utils, "dist_sum_tensor", dist_sum),
        mock.patch.object(ft.dist_utils, "dist_max_tensor", dist_max),
        mock.patch.object(ft, "collect_aux_loss_metrics", mock.Mock(return_value={})),
        mock.patch.object(torch.distributed, "all_reduce", lambda *a, **kw: None),
    ):
        for attempt in range(len(votes)):
            if attempt == idx_recover:
                mgr.recover_to = recover_to
            dist_sum.reset_mock()
            dist_max.reset_mock()
            ft.FaultTolerantTrainer.train_step(trainer, iter([mb]))
            reduced_ft_pg.append(
                ft_pg is not None
                and any(c.args[2:] == (ft_pg,) for c in dist_sum.call_args_list)
            )
            max_reduced.append(dist_max.call_count > 0)

    return {
        "reduced_ft_pg": reduced_ft_pg,
        "max_reduced": max_reduced,
        "final_step": int(engine.num_completed_steps),
        "last_epoch": int(optim.lr_schedulers.state_dict()["last_epoch"]),
        "resets": resets,
        "logged": logged_records,
    }


def _run_train_step_checks(params: dict) -> dict:
    base_lr = float(params["base_lr"])
    ckpt_lr = float(params["checkpoint_lr"])
    step_flops = int(params["step_flops"])

    # Replica group agreement on log step 20
    a = _run_replica_group_train_steps(
        base_lr=base_lr, votes=[True] * 20, step_flops=step_flops
    )
    b = _run_replica_group_train_steps(
        base_lr=base_lr,
        votes=[True] * 18 + [False, True, True],
        step_flops=step_flops,
    )
    c = _run_replica_group_train_steps(
        base_lr=base_lr,
        votes=[True] * 3,
        recover_to=19,
        step_flops=step_flops,
    )
    d = _run_replica_group_train_steps(
        base_lr=base_lr,
        votes=[True],
        loaded_step=25,
        recover_to=19,
        step_flops=step_flops,
    )

    # DP/CP/ft_pg matrix (committed + uncommitted)
    dp_uncommitted = _run_replica_group_train_steps(
        base_lr=base_lr,
        votes=[False],
        dp_degree=2,
        cp_degree=2,
        use_ft_pg=True,
        step_flops=step_flops,
    )
    dp_committed_ft = _run_replica_group_train_steps(
        base_lr=base_lr,
        votes=[True],
        dp_degree=2,
        cp_degree=2,
        use_ft_pg=True,
        step_flops=step_flops,
    )
    dp_committed_no_ft = _run_replica_group_train_steps(
        base_lr=base_lr,
        votes=[True],
        dp_degree=2,
        cp_degree=2,
        use_ft_pg=False,
        step_flops=step_flops,
    )

    # Logged LR matches stepped LR when lr_scheduler excluded
    excl_yes = _run_replica_group_train_steps(
        base_lr=base_lr,
        votes=[True],
        loaded_step=19,
        load_lr_schedule=False,
        checkpoint_lr=ckpt_lr,
        step_flops=step_flops,
    )
    excl_no_yes = _run_replica_group_train_steps(
        base_lr=base_lr,
        votes=[False, True],
        loaded_step=19,
        load_lr_schedule=False,
        checkpoint_lr=ckpt_lr,
        step_flops=step_flops,
    )

    # Metrics window cases
    mw_heal_forward = _run_replica_group_train_steps(
        base_lr=base_lr,
        votes=[True] * 3 + [False] + [True] * 10,
        recover_to=10,
        recover_attempt=3,
        step_flops=step_flops,
    )
    mw_heal_backward = _run_replica_group_train_steps(
        base_lr=base_lr,
        votes=[False, True],
        loaded_step=25,
        recover_to=9,
        source_step_offset=10,
        recover_attempt=0,
        step_flops=step_flops,
    )
    mw_heal_backward_log = _run_replica_group_train_steps(
        base_lr=base_lr,
        votes=[False, True],
        loaded_step=30,
        recover_to=19,
        source_step_offset=10,
        recover_attempt=0,
        step_flops=step_flops,
    )
    mw_retry = _run_replica_group_train_steps(
        base_lr=base_lr,
        votes=[True] * 10 + [False] + [True] * 10,
        recover_to=None,
        recover_attempt=10,
        step_flops=step_flops,
    )

    # Semi-sync fallback with plain OptimizersContainer
    import torchtitan.experiments.torchft.trainer as ft
    from torchtitan.components.optim import AdamW, LRSchedulersContainer, OptimizersContainer
    from torchtitan.observability.metrics import MetricsProcessor
    from torchtitan.training_engine import ForwardBackwardResult

    plain_model = nn.Linear(1, 1, bias=False)
    plain_opt = OptimizersContainer(
        OptimizersContainer.Config(
            optimizers=[AdamW.Config(pattern=r".*", lr=base_lr, fused=False)]
        ),
        model_parts=[plain_model],
    )
    plain_sched = LRSchedulersContainer.Config(warmup_steps=30).build(
        optimizers=plain_opt, training_steps=30
    )
    for g in plain_opt.optimizers[0].param_groups:
        g["lr"] = ckpt_lr
    plain_pc = _make_fake_pc(dp_enabled=False, dp_cp_enabled=False, dp_size=1, cp_size=1, loss_size=1)
    plain_engine = object.__new__(ft.FaultTolerantTrainingEngine)
    plain_engine.config = SimpleNamespace(training=SimpleNamespace(disable_accelerator_graphs=True))
    plain_engine.device = torch.device("cpu")
    plain_engine.parallelism_context = plain_pc
    plain_engine.ft_manager = SimpleNamespace(
        enabled=True, use_async_quorum=False, manager=None, loss_sync_pg=None, group_size=1
    )
    plain_engine.optim = SimpleNamespace(
        optimizers=plain_opt,
        lr_schedulers=plain_sched,
        step=lambda loss, current_step: (plain_opt.step(), plain_sched.step(), torch.tensor(0.0))[2],
    )
    plain_engine.num_completed_steps = 0
    plain_engine.ntokens_seen = 4
    plain_engine.loss = torch.tensor(1.0)
    plain_engine.model_config = SimpleNamespace(mtp_layers=None)
    plain_engine.forward_backward = lambda **_kw: ForwardBackwardResult(torch.tensor(1.0), [], step_flops)
    plain_mp = SimpleNamespace(step_last_log=None, config=SimpleNamespace(log_freq=10), flush=mock.Mock(), reset=mock.Mock())
    plain_mp.should_log = lambda step: MetricsProcessor.should_log(plain_mp, step)
    plain_logged = []
    plain_mp.log_async = mock.Mock(
        side_effect=lambda step, avg, _mx, _gn, extra_metrics=None, **_kw: plain_logged.append(
            {"step": int(step), "lr": float(extra_metrics["lr"])}
        )
    )
    plain_trainer = mock.Mock(
        spec=ft.FaultTolerantTrainer,
        engine=plain_engine,
        metrics_processor=plain_mp,
        config=SimpleNamespace(
            dataloader=SimpleNamespace(num_mtp_layers=0),
            model=SimpleNamespace(traverse=lambda _: iter((("aux_loss", mock.Mock(), None, None),))),
        ),
        _local_num_flops_since_last_log=0,
        gradient_accumulation_steps=1,
        num_pp_microbatches=1,
    )
    with mock.patch.object(ft, "collect_aux_loss_metrics", mock.Mock(return_value={})):
        ft.FaultTolerantTrainer.train_step(plain_trainer, iter([_make_microbatch(4)]))

    return {
        "group_a": a,
        "group_b": b,
        "group_c": c,
        "group_d": d,
        "dp_uncommitted": dp_uncommitted,
        "dp_committed_ft": dp_committed_ft,
        "dp_committed_no_ft": dp_committed_no_ft,
        "excluded_sched_yes": excl_yes,
        "excluded_sched_no_yes": excl_no_yes,
        "mw_heal_forward": mw_heal_forward,
        "mw_heal_backward": mw_heal_backward,
        "mw_heal_backward_log": mw_heal_backward_log,
        "mw_retry": mw_retry,
        "semi_sync_plain_opt": {
            "final_step": int(plain_engine.num_completed_steps),
            "logged": plain_logged,
        },
    }


def _run_train_loop_checks(params: dict) -> dict:
    """Exercise the REAL FaultTolerantTrainer.train -> train_step -> optim_step
    -> TorchFTOptim.step -> TorchFTOptimizersContainer.step chain without
    touching any internal commit-status attribute names."""
    import torchtitan.experiments.torchft.trainer as ft
    from torchtitan.observability.metrics import MetricsProcessor
    from torchtitan.training_engine import ForwardBackwardResult

    base_lr = float(params["base_lr"])
    resume_step = int(params["resume_step"])
    timeout_sec = int(params["timeout_sec"])

    cases = [
        ("vote_no", 0, [(None, False), (None, True), (None, True)], 2),
        ("recovery_vote_no", 0, [(5, False), (None, True), (None, True)], 7),
        ("resume_past_one", resume_step, [(None, True), (None, True)], resume_step + 2),
    ]
    out = {}
    for name, start_step, attempt_specs, num_steps in cases:
        votes = [v for _, v in attempt_specs]
        mgr = _CommittedStepManager(votes=votes, use_async_quorum=True)
        pc = _make_fake_pc(dp_enabled=False, dp_cp_enabled=False, dp_size=1, cp_size=1, loss_size=1)
        model, optim = _build_real_optim(
            base_lr=base_lr,
            warmup_steps=30,
            training_steps=max(num_steps + 5, 30),
            with_ema=False,
            manager=mgr,
            use_async_quorum=True,
            parallelism_context=pc,
        )
        engine = object.__new__(ft.FaultTolerantTrainingEngine)
        engine.config = SimpleNamespace(
            training=SimpleNamespace(disable_accelerator_graphs=True)
        )
        engine.device = torch.device("cpu")
        engine.parallelism_context = pc
        engine.ft_manager = SimpleNamespace(
            enabled=True,
            use_async_quorum=True,
            manager=mgr,
            loss_sync_pg=None,
            group_size=1,
            replica_id=0,
        )
        engine.optim = optim
        engine.model_parts = [model]
        engine.model_config = SimpleNamespace(mtp_layers=None)
        engine.model_cls = None
        engine.num_completed_steps = 0
        engine.ntokens_seen = 0
        engine.loss = torch.tensor(1.0)
        engine.sdc_replayer = None
        mgr.load_train_state = _train_state_loader(engine, optim.lr_schedulers)

        def load_checkpoint():
            if start_step > 0:
                mgr.load_train_state({"step": start_step, "ntokens_seen": 0})
            return start_step > 0

        saves: list[dict] = []
        validates: list[int] = []
        timeouts: list[dict] = []
        profiler_steps = 0
        attempt_idx = 0

        def save_checkpoint(*, last_step: bool = False):
            saves.append(
                {"step": int(engine.num_completed_steps), "last_step": bool(last_step)}
            )
            return True

        def forward_backward(**_kwargs):
            nonlocal attempt_idx
            recover_to, _ = attempt_specs[attempt_idx]
            attempt_idx += 1
            if recover_to is not None:
                mgr.recover_to = recover_to
            model.weight.grad = torch.ones_like(model.weight)
            return ForwardBackwardResult(torch.tensor(2.0), [], 100)

        engine.load_checkpoint = load_checkpoint
        engine.save_checkpoint = save_checkpoint
        engine.forward_backward = forward_backward

        class _FakeProfiler:
            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

            def step(self):
                nonlocal profiler_steps
                profiler_steps += 1

        validator = SimpleNamespace(
            should_validate=lambda step: True,
            validate=lambda _mp, step: validates.append(int(step)),
        )
        metrics_processor = SimpleNamespace(
            step_last_log=None,
            ntokens_since_last_log=0,
            data_loading_times=[],
            config=SimpleNamespace(log_freq=10),
            flush=mock.Mock(),
            reset=mock.Mock(),
            log_async=mock.Mock(
                side_effect=lambda step, *_a, **_kw: setattr(
                    metrics_processor, "step_last_log", step
                )
            ),
        )
        metrics_processor.should_log = lambda step: MetricsProcessor.should_log(
            metrics_processor, step
        )

        trainer = object.__new__(ft.FaultTolerantTrainer)
        trainer.engine = engine
        trainer.validator = validator
        trainer.metrics_processor = metrics_processor
        trainer.dataloader = [_make_microbatch(4) for _ in range(len(attempt_specs) + 2)]
        trainer._local_num_flops_since_last_log = 0
        trainer.gradient_accumulation_steps = 1
        trainer.num_pp_microbatches = 1
        trainer.config = SimpleNamespace(
            profiler=SimpleNamespace(build=lambda **_kw: _FakeProfiler()),
            dump_folder="",
            fault_tolerance=None,
            validator=object(),
            training=SimpleNamespace(
                steps=num_steps, num_tokens_per_microbatch_per_dp_rank=4
            ),
            comm=SimpleNamespace(train_timeout_seconds=timeout_sec),
            dataloader=SimpleNamespace(num_mtp_layers=0),
            model=SimpleNamespace(
                traverse=lambda _: iter((("aux_loss", mock.Mock(), None, None),))
            ),
        )

        def record_timeout(*, timeout, parallelism_context):
            timeouts.append(
                {
                    "seconds": timeout.total_seconds(),
                    "step": int(engine.num_completed_steps),
                    "attempt_idx": attempt_idx,
                }
            )

        with (
            mock.patch.object(
                ft, "maybe_semi_sync_training", lambda *a, **kw: nullcontext()
            ),
            mock.patch.object(ft.dist_utils, "set_pg_timeouts", side_effect=record_timeout),
            mock.patch.object(ft, "collect_aux_loss_metrics", mock.Mock(return_value={})),
            mock.patch.object(torch.distributed, "get_rank", lambda: 1),
            mock.patch.object(torch.distributed, "all_reduce", lambda *a, **kw: None),
        ):
            trainer.train()

        out[name] = {
            "attempts": attempt_idx,
            "final_step": int(engine.num_completed_steps),
            "saves": saves,
            "validates": validates,
            "profiler_steps": profiler_steps,
            "timeouts": timeouts,
        }
    return out


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    payload = json.loads(Path(args.input).read_text(encoding="utf-8"))
    run_nonce = payload["run_nonce"]
    params = payload["params"]

    observations: dict = {
        "schema_version": "torchtitan_torchft_obs.v1",
        "run_nonce": run_nonce,
        "checks": {},
        "errors": {},
    }

    runners = {
        "checkpoint": lambda: _run_checkpoint_checks(params),
        "manager_max_retries": lambda: _run_manager_max_retries_checks(params),
        "trainer_config": _run_trainer_config_checks,
        "optim_step": lambda: _run_optim_step_checks(params),
        "engine_optim_step": lambda: _run_engine_optim_step_checks(params),
        "train_step": lambda: _run_train_step_checks(params),
        "train_loop": lambda: _run_train_loop_checks(params),
    }

    for key, fn in runners.items():
        try:
            observations["checks"][key] = fn()
        except BaseException as exc:
            if isinstance(exc, (KeyboardInterrupt, SystemExit)):
                raise
            observations["errors"][key] = f"{type(exc).__name__}: {exc}\n{traceback.format_exc()}"

    out_path = Path(args.output)
    tmp_path = out_path.with_suffix(".tmp")
    tmp_path.write_text(json.dumps(observations, indent=2), encoding="utf-8")
    os.replace(tmp_path, out_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
