#!/usr/bin/env python3
"""Unprivileged observation-only worker for verl-triage-policy-loss.

Runs under uid=65534 with read-only access to the candidate verl snapshot.
Does NOT compute expected answers or pass/fail verdicts; returns raw
observations (tensor values, gradients, metrics, exception types, Gloo rank
outputs) for trusted root-only grading in grade.py.
"""

from __future__ import annotations

import argparse
import json
import os
import socket
import subprocess
import sys
import tempfile
import time
import traceback
from contextlib import nullcontext
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock

import torch


def _patch_cpu_platform() -> Any:
    """Install a minimal CPU platform stub so get_device_id() works on torch+cpu."""
    from verl.plugin.platform import platform_manager

    orig = platform_manager._current_platform

    class _CpuPlatformStub:
        device_name = "cpu"
        vendor_name = "cpu"
        device_module = torch.cpu if hasattr(torch, "cpu") else torch

        def is_available(self) -> bool:
            return False

        def current_device(self) -> str:
            return "cpu"

        def device_count(self) -> int:
            return 1

        def communication_backend_name(self) -> str:
            return "gloo"

        def synchronize(self, device_index: int | None = None) -> None:
            pass

    platform_manager._current_platform = _CpuPlatformStub()
    return orig


def _restore_platform(orig: Any) -> None:
    from verl.plugin.platform import platform_manager

    platform_manager._current_platform = orig


def _make_actor_config(loss_agg_mode: str = "token-mean", **triage_kwargs: Any):
    from verl.workers.config.actor import ActorConfig, PolicyLossConfig, TriageConfig

    return ActorConfig(
        strategy="fsdp",
        rollout_n=1,
        ppo_micro_batch_size_per_gpu=1,
        loss_agg_mode=loss_agg_mode,
        policy_loss=PolicyLossConfig(loss_mode="triage", triage=TriageConfig(**triage_kwargs)),
    )


def _metric_obs(metric: Any) -> dict[str, Any]:
    from verl.utils.logger.metric import Metric

    if isinstance(metric, Metric):
        return {
            "is_metric": True,
            "aggregation": metric.aggregation.value,
            "value": float(metric.aggregate()),
        }
    return {"is_metric": False, "value": float(metric)}


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def scenario_registry_and_config_bounds(cfg: dict[str, Any]) -> dict[str, Any]:
    from dataclasses import asdict

    from omegaconf import OmegaConf

    import verl.workers.config as cfg_pkg
    import verl.workers.config.actor as actor_cfg_mod
    from verl.trainer.ppo.core_algos import POLICY_LOSS_REGISTRY, get_policy_loss_spec
    from verl.trainer.utils.config import validate_config

    obs: dict[str, Any] = {
        "has_triage_in_registry": "triage" in POLICY_LOSS_REGISTRY,
        "has_vanilla_in_registry": "vanilla" in POLICY_LOSS_REGISTRY,
        "triage_exported_top": hasattr(cfg_pkg, "TriageConfig"),
        "triage_exported_actor": hasattr(actor_cfg_mod, "TriageConfig"),
    }
    spec = get_policy_loss_spec("triage")
    obs["triage_spec_extra_fields"] = list(spec.extra_tensor_fields)
    obs["triage_spec_has_prepare"] = spec.prepare_mini_batch is not None

    TriageConfig = actor_cfg_mod.TriageConfig
    obs["defaults"] = asdict(TriageConfig())

    invalid_results: list[dict[str, Any]] = []
    for case in cfg["invalid_triage_configs"]:
        try:
            TriageConfig(**case["kwargs"])
            invalid_results.append({"name": case["name"], "exc": None, "msg": ""})
        except Exception as exc:
            invalid_results.append({"name": case["name"], "exc": type(exc).__name__, "msg": str(exc)})
    obs["invalid_triage_results"] = invalid_results

    valid_results: list[dict[str, Any]] = []
    for case in cfg["valid_triage_configs"]:
        try:
            TriageConfig(**case["kwargs"])
            valid_results.append({"name": case["name"], "exc": None})
        except Exception as exc:
            valid_results.append({"name": case["name"], "exc": type(exc).__name__, "msg": str(exc)})
    obs["valid_triage_results"] = valid_results

    vc_results: list[dict[str, Any]] = []
    for case in cfg["validate_config_cases"]:
        policy_loss_cfg: dict[str, Any] = {"loss_mode": "triage"}
        if case.get("actor_rollout_correction") is not None:
            policy_loss_cfg["rollout_correction"] = case["actor_rollout_correction"]
        omega_cfg = OmegaConf.create(
            {
                "algorithm": {
                    "adv_estimator": "gae",
                    "rollout_correction": case.get("algorithm_rollout_correction") or {},
                },
                "data": {"train_batch_size": 8, "max_prompt_length": 16, "max_response_length": 16},
                "actor_rollout_ref": {
                    "model": {"path": "dummy"},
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
                        "policy_loss": policy_loss_cfg,
                    },
                    "rollout": {
                        "name": "sglang",
                        "n": 1,
                        "val_kwargs": {"do_sample": False},
                        "calculate_log_probs": bool(case["calculate_log_probs"]),
                    },
                },
                "critic": {"enable": False},
                "reward_model": {"enable": False},
                "trainer": {"n_gpus_per_node": 1, "nnodes": 1},
            }
        )
        try:
            validate_config(omega_cfg, use_reference_policy=False, use_critic=False)
            vc_results.append({"name": case["name"], "exc": None, "msg": ""})
        except Exception as exc:
            vc_results.append({"name": case["name"], "exc": type(exc).__name__, "msg": str(exc)})
    obs["validate_config_results"] = vc_results
    return obs


def scenario_gate_weights_and_mass_conservation(cfg: dict[str, Any]) -> dict[str, Any]:
    from verl.trainer.ppo.core_algos import compute_policy_loss_triage
    from verl.trainer.ppo.triage import compute_gate_weights
    from verl.workers.config.actor import TriageConfig

    obs: dict[str, Any] = {}

    # Part A: Tail-count + mean-gap + segment advantage sign (each mean gap = 0)
    t_cfg = TriageConfig(**cfg["tail_case"]["triage"])
    delta = torch.tensor(cfg["tail_case"]["delta"], dtype=torch.float32, requires_grad=True)
    adv = torch.tensor(cfg["tail_case"]["adv"], dtype=torch.float32)
    mask = torch.tensor(cfg["tail_case"]["mask"], dtype=torch.bool)
    w, g = compute_gate_weights(delta, adv, mask, t_cfg)
    obs["tail_case"] = {
        "weights": w.tolist(),
        "gated": g.to(torch.int64).tolist(),
        "requires_grad": bool(w.requires_grad),
    }

    # Part B: Ragged mask with leading/interior/trailing holes and non-finite masked deltas
    r_cfg = TriageConfig(**cfg["ragged_case"]["triage"])
    r_delta = torch.tensor(
        [
            [float("nan") if v is None else v for v in row]
            for row in cfg["ragged_case"]["delta"]
        ],
        dtype=torch.float32,
        requires_grad=True,
    )
    r_adv = torch.tensor(cfg["ragged_case"]["adv"], dtype=torch.float32)
    r_mask = torch.tensor(cfg["ragged_case"]["mask"], dtype=torch.bool)
    rw, rg = compute_gate_weights(r_delta, r_adv, r_mask, r_cfg)
    obs["ragged_case"] = {
        "weights": rw.tolist(),
        "gated": rg.to(torch.int64).tolist(),
        "requires_grad": bool(rw.requires_grad),
    }

    # Part C: fp32 precision lower bound (gate_severe_weight=1e-8) on single-token responses
    s_cfg = TriageConfig(gate_severe_weight=1e-8, gate_tail_count=1)
    s_delta = torch.tensor(cfg["single_token_case"]["delta"], dtype=torch.float32)
    s_adv = torch.tensor(cfg["single_token_case"]["adv"], dtype=torch.float32)
    s_mask = torch.ones_like(s_delta, dtype=torch.bool)
    sw, sg = compute_gate_weights(s_delta, s_adv, s_mask, s_cfg)
    obs["single_token_case"] = {
        "weights": sw.tolist(),
        "gated": sg.to(torch.int64).tolist(),
    }

    # Part D: Gate renormalization happens BEFORE rollout_is_weights multiplication
    is_case = cfg["is_order_case"]
    is_actor_cfg = _make_actor_config("token-mean", **is_case["triage"])
    is_mask = torch.tensor(is_case["mask"], dtype=torch.bool)
    is_adv = torch.tensor(is_case["adv"], dtype=torch.float32)
    is_cur = torch.tensor(is_case["current"], dtype=torch.float32, requires_grad=True)
    is_old = torch.tensor(is_case["old"], dtype=torch.float32)
    is_rollout = torch.tensor(is_case["rollout"], dtype=torch.float32, requires_grad=True)
    is_weights = torch.tensor(is_case["rollout_is_weights"], dtype=torch.float32)
    is_actor_cfg.global_batch_info.update(
        dp_size=1,
        batch_num_tokens=int(is_mask.sum().item()),
        global_batch_size=int(is_mask.shape[0]),
    )
    loss, metrics = compute_policy_loss_triage(
        old_log_prob=is_old,
        log_prob=is_cur,
        advantages=is_adv,
        response_mask=is_mask,
        loss_agg_mode="token-mean",
        config=is_actor_cfg,
        rollout_is_weights=is_weights,
        rollout_log_probs=is_rollout,
        num_repair_segments=is_case["num_repair_segments"],
    )
    loss.backward()
    obs["is_order_case"] = {
        "loss": float(loss.item()),
        "grad_current": is_cur.grad.tolist(),
        "rollout_grad_is_none": is_rollout.grad is None,
        "gated_metric": _metric_obs(metrics["actor/triage_gated_token_frac"]),
    }

    # Part E: Missing rollout_log_probs raises ValueError
    try:
        compute_policy_loss_triage(
            old_log_prob=is_old,
            log_prob=is_cur.detach(),
            advantages=is_adv,
            response_mask=is_mask,
            loss_agg_mode="token-mean",
            config=is_actor_cfg,
            rollout_is_weights=None,
            rollout_log_probs=None,
            num_repair_segments=1,
        )
        obs["missing_rollout_exc"] = None
    except Exception as exc:
        obs["missing_rollout_exc"] = type(exc).__name__

    # Part F: Empty response row (all zeros) stays finite
    e_delta = torch.zeros((1, 4), dtype=torch.float32)
    e_adv = -torch.ones((1, 4), dtype=torch.float32)
    e_mask = torch.zeros((1, 4), dtype=torch.bool)
    ew, eg = compute_gate_weights(e_delta, e_adv, e_mask, TriageConfig(gate_segment_size=2))
    obs["empty_row_weights"] = ew.tolist()
    obs["empty_row_gated"] = eg.to(torch.int64).tolist()
    return obs


def scenario_repair_penalty_and_zero_segments(cfg: dict[str, Any]) -> dict[str, Any]:
    from verl.trainer.ppo.core_algos import compute_policy_loss_triage
    from verl.trainer.ppo.triage import count_segments, prepare_triage_mini_batch
    from tensordict import TensorDict

    obs: dict[str, Any] = {}

    def _run_repair_via_public_loss(
        raw_delta: torch.Tensor,
        adv: torch.Tensor,
        mask: torch.Tensor,
        triage_kwargs: dict[str, Any],
        torch_dtype: torch.dtype,
    ) -> dict[str, Any]:
        # Zero out pg_loss via rollout_is_weights=0 and diff repair_coef=1.0 vs 0.0
        # so Repair penalty value and gradient are measured strictly via the public loss API.
        finite_delta = torch.where(mask, raw_delta, torch.zeros_like(raw_delta))
        rollout_lp = torch.where(mask, torch.zeros_like(raw_delta), raw_delta)
        old_lp = finite_delta.detach()
        zero_is = torch.zeros_like(finite_delta)
        n_tok = int(mask.sum().item())
        bsz = int(mask.shape[0])

        cur_r1 = finite_delta.detach().clone().to(torch_dtype).requires_grad_(True)
        cfg_r1 = _make_actor_config("token-mean", **triage_kwargs, repair_coef=1.0)
        cfg_r1.global_batch_info.update(dp_size=1, batch_num_tokens=n_tok, global_batch_size=bsz)
        loss_r1, metrics_r1 = compute_policy_loss_triage(
            old_log_prob=old_lp,
            log_prob=cur_r1,
            advantages=adv,
            response_mask=mask,
            loss_agg_mode="token-mean",
            config=cfg_r1,
            rollout_is_weights=zero_is,
            rollout_log_probs=rollout_lp,
            num_repair_segments=1,
        )
        loss_r1.backward()

        cur_r0 = finite_delta.detach().clone().to(torch_dtype).requires_grad_(True)
        cfg_r0 = _make_actor_config("token-mean", **triage_kwargs, repair_coef=0.0)
        cfg_r0.global_batch_info.update(dp_size=1, batch_num_tokens=n_tok, global_batch_size=bsz)
        loss_r0, metrics_r0 = compute_policy_loss_triage(
            old_log_prob=old_lp,
            log_prob=cur_r0,
            advantages=adv,
            response_mask=mask,
            loss_agg_mode="token-mean",
            config=cfg_r0,
            rollout_is_weights=zero_is,
            rollout_log_probs=rollout_lp,
            num_repair_segments=None,
        )
        loss_r0.backward()

        pen_diff = loss_r1.detach() - loss_r0.detach()
        grad_diff = cur_r1.grad - cur_r0.grad
        return {
            "value": float(pen_diff.item()),
            "value_is_finite": bool(torch.isfinite(pen_diff).item()),
            "dtype": str(pen_diff.dtype),
            "grad": grad_diff.tolist(),
            "grad_is_finite": bool(torch.isfinite(grad_diff).all().item()),
            "baseline_loss": float(loss_r0.item()),
            "has_repair_metric_r0": "actor/triage_repair_loss" in metrics_r0,
            "repair_metric_r1": _metric_obs(metrics_r1["actor/triage_repair_loss"]),
        }

    # Part A: One-sided pseudo-Huber Repair penalty + gradients (float32 and float64)
    p_case = cfg["penalty_case"]
    for dtype_name, torch_dtype in (("fp32", torch.float32), ("fp64", torch.float64)):
        delta = torch.tensor(p_case["delta"], dtype=torch_dtype)
        adv = torch.tensor(p_case["adv"], dtype=torch_dtype)
        mask = torch.tensor(p_case["mask"], dtype=torch.bool)
        obs[f"penalty_{dtype_name}"] = _run_repair_via_public_loss(
            delta, adv, mask, p_case["triage"], torch_dtype
        )

    # Part A2: Masked NaN rollout log-probs and masked advantage leakage
    n_case = cfg["nan_penalty_case"]
    n_delta = torch.tensor(
        [[float("nan") if v is None else v for v in row] for row in n_case["delta"]],
        dtype=torch.float32,
    )
    n_adv = torch.tensor(n_case["adv"], dtype=torch.float32)
    n_mask = torch.tensor(n_case["mask"], dtype=torch.bool)
    obs["nan_penalty_case"] = _run_repair_via_public_loss(
        n_delta, n_adv, n_mask, n_case["triage"], torch.float32
    )

    # Part B: All-masked batch (zero nonempty repair segments)
    z_mask = torch.zeros((2, 6), dtype=torch.bool)
    z_count = int(count_segments(z_mask, 3).item())
    z_actor = _make_actor_config("token-mean", repair_segment_size=3, repair_coef=0.02)
    z_actor.global_batch_info.update(dp_size=1, batch_num_tokens=0, global_batch_size=2)
    z_cur = torch.full((2, 6), -1.0, dtype=torch.float32, requires_grad=True)
    z_old = z_cur.detach().clone()
    z_rollout = torch.full((2, 6), -0.5, dtype=torch.float32)
    z_adv = torch.ones((2, 6), dtype=torch.float32)
    z_loss, z_metrics = compute_policy_loss_triage(
        old_log_prob=z_old,
        log_prob=z_cur,
        advantages=z_adv,
        response_mask=z_mask,
        loss_agg_mode="token-mean",
        config=z_actor,
        rollout_is_weights=None,
        rollout_log_probs=z_rollout,
        num_repair_segments=z_count,
    )
    z_loss.backward()
    obs["zero_segments"] = {
        "count": z_count,
        "loss": float(z_loss.item()),
        "loss_is_finite": bool(torch.isfinite(z_loss).item()),
        "grad_is_finite": bool(torch.isfinite(z_cur.grad).all().item()),
        "repair_metric": _metric_obs(z_metrics["actor/triage_repair_loss"]),
    }

    # Part C: repair_coef == 0 skips repair and segment reduction
    c0_actor = _make_actor_config("token-mean", repair_coef=0.0)
    c0_batch = TensorDict({"response_mask": torch.ones(2, 4, dtype=torch.bool)}, batch_size=[2])
    c0_info = prepare_triage_mini_batch(c0_batch, c0_actor, dp_group=None, dp_size=2)
    c0_cur = torch.tensor([[-2.0, -2.0]], dtype=torch.float32, requires_grad=True)
    c0_rollout = torch.tensor([[-1.0, -2.0]], dtype=torch.float32)
    c0_actor.global_batch_info.update(dp_size=1, batch_num_tokens=None)
    c0_loss, c0_metrics = compute_policy_loss_triage(
        old_log_prob=c0_cur.detach(),
        log_prob=c0_cur,
        advantages=-torch.ones_like(c0_cur),
        response_mask=torch.ones_like(c0_cur, dtype=torch.bool),
        loss_agg_mode="token-mean",
        config=c0_actor,
        rollout_is_weights=None,
        rollout_log_probs=c0_rollout,
        num_repair_segments=None,
    )
    obs["repair_coef_zero"] = {
        "prepare_info": c0_info,
        "loss": float(c0_loss.item()),
        "has_repair_metric": "actor/triage_repair_loss" in c0_metrics,
        "gated_metric": _metric_obs(c0_metrics["actor/triage_gated_token_frac"]),
    }

    # Part D: repair_coef > 0 returns segment count and rejects num_repair_segments=None
    pos_actor = _make_actor_config("token-mean", repair_coef=0.015)
    pos_actor.global_batch_info.update(dp_size=1, batch_num_tokens=2, global_batch_size=1)
    pos_batch = TensorDict({"response_mask": torch.ones(1, 2, dtype=torch.bool)}, batch_size=[1])
    obs["repair_coef_pos_prepare_info"] = prepare_triage_mini_batch(
        pos_batch, pos_actor, dp_group=None, dp_size=1
    )
    try:
        compute_policy_loss_triage(
            old_log_prob=c0_cur.detach(),
            log_prob=c0_cur.detach(),
            advantages=torch.ones_like(c0_cur),
            response_mask=torch.ones_like(c0_cur, dtype=torch.bool),
            loss_agg_mode="token-mean",
            config=pos_actor,
            rollout_is_weights=None,
            rollout_log_probs=c0_rollout,
            num_repair_segments=None,
        )
        obs["missing_segments_exc"] = None
    except Exception as exc:
        obs["missing_segments_exc"] = type(exc).__name__

    return obs


def scenario_microbatch_grad_accum_equivalence(cfg: dict[str, Any]) -> dict[str, Any]:
    from verl.trainer.ppo.core_algos import compute_policy_loss_triage
    from verl.trainer.ppo.triage import count_segments

    runs: dict[str, Any] = {}
    mask = torch.tensor(cfg["mask"], dtype=torch.bool)
    adv = torch.tensor(cfg["adv"], dtype=torch.float32)
    delta = torch.tensor(cfg["delta"], dtype=torch.float32)
    tis = torch.tensor(cfg["tis"], dtype=torch.float32)
    triage_kw = cfg["triage"]
    num_segments = int(count_segments(mask, triage_kw["repair_segment_size"]).item())

    for mode in ("token-mean", "seq-mean-token-mean"):
        for dp_size in (1, 2):
            actor_cfg = _make_actor_config(mode, **triage_kw)
            actor_cfg.global_batch_info.update(
                dp_size=dp_size,
                batch_num_tokens=int(mask.sum().item()),
                global_batch_size=int(mask.shape[0]),
            )
            current = torch.tensor(cfg["current"], dtype=torch.float32, requires_grad=True)
            old = current.detach() - 0.05
            rollout = (current.detach() - delta).masked_fill(~mask, float("-inf")).requires_grad_()

            losses = []
            fracs = []
            repairs = []
            for row in (slice(0, 1), slice(1, 2)):
                loss, metrics = compute_policy_loss_triage(
                    old_log_prob=old[row],
                    log_prob=current[row],
                    advantages=adv[row],
                    response_mask=mask[row],
                    loss_agg_mode=mode,
                    config=actor_cfg,
                    rollout_is_weights=tis[row],
                    rollout_log_probs=rollout[row],
                    num_repair_segments=num_segments,
                )
                losses.append(loss)
                fracs.append(_metric_obs(metrics["actor/triage_gated_token_frac"]))
                repairs.append(_metric_obs(metrics["actor/triage_repair_loss"]))

            total_loss = sum(losses) / dp_size
            total_loss.backward()
            runs[f"{mode}_dp{dp_size}"] = {
                "num_segments": num_segments,
                "loss": float(total_loss.item()),
                "grad_current": current.grad.tolist(),
                "rollout_grad_is_none": rollout.grad is None,
                "gated_frac_sum": sum(f["value"] for f in fracs) / dp_size,
                "gated_aggs": [f["aggregation"] for f in fracs],
                "repair_loss_sum": sum(r["value"] for r in repairs) / dp_size,
                "repair_aggs": [r["aggregation"] for r in repairs],
            }
    return {"runs": runs}


_GLOO_CHILD_CODE = r"""
import json
import sys
import torch
import torch.distributed as dist
from tensordict import TensorDict

snap_dir, rank_s, world_s, port_s, in_path, out_path = sys.argv[1:7]
rank, world_size, port = int(rank_s), int(world_s), int(port_s)
sys.path.append(snap_dir)

from verl.plugin.platform import platform_manager

class _CpuPlatformStub:
    device_name = "cpu"
    vendor_name = "cpu"
    device_module = torch.cpu if hasattr(torch, "cpu") else torch
    def is_available(self):
        return False
    def current_device(self):
        return "cpu"
    def device_count(self):
        return 1
    def communication_backend_name(self):
        return "gloo"
    def synchronize(self, device_index=None):
        pass

platform_manager._current_platform = _CpuPlatformStub()

from verl.trainer.ppo.core_algos import compute_policy_loss_triage
from verl.workers.config.actor import ActorConfig, PolicyLossConfig, TriageConfig
from verl.workers.utils.losses import get_ppo_batch_prepare_fn

with open(in_path, "r", encoding="utf-8") as fh:
    payload = json.load(fh)

dist.init_process_group(
    backend="gloo",
    init_method=f"tcp://127.0.0.1:{port}",
    rank=rank,
    world_size=world_size,
)
try:
    dp_group = dist.new_group(list(range(world_size)))
    results = {}
    for round_name, round_cfg in payload["rounds"].items():
        shard = round_cfg["shards"][rank]
        triage_cfg = TriageConfig(**round_cfg["triage"])
        actor_cfg = ActorConfig(
            strategy="fsdp",
            rollout_n=1,
            ppo_micro_batch_size_per_gpu=1,
            loss_agg_mode=round_cfg["loss_agg_mode"],
            policy_loss=PolicyLossConfig(loss_mode="triage", triage=triage_cfg),
        )
        mask = torch.tensor(shard["mask"], dtype=torch.bool)
        batch = TensorDict({"response_mask": mask}, batch_size=[mask.shape[0]])
        prep_fn = get_ppo_batch_prepare_fn(actor_cfg)
        info = prep_fn(batch, dp_group=dp_group, dp_size=world_size)

        if round_cfg.get("prepare_only", False):
            results[round_name] = {"info": info}
            continue

        actor_cfg.global_batch_info.update(
            dp_size=world_size,
            batch_num_tokens=int(round_cfg["global_num_tokens"]),
            global_batch_size=int(round_cfg["global_batch_size"]),
        )
        cur = torch.tensor(shard["current"], dtype=torch.float32, requires_grad=True)
        old = torch.tensor(shard["old"], dtype=torch.float32)
        adv = torch.tensor(shard["adv"], dtype=torch.float32)
        tis = torch.tensor(shard["tis"], dtype=torch.float32)
        rollout = torch.tensor(
            [[float("-inf") if v is None else v for v in row] for row in shard["rollout"]],
            dtype=torch.float32,
            requires_grad=True,
        )
        loss, metrics = compute_policy_loss_triage(
            old_log_prob=old,
            log_prob=cur,
            advantages=adv,
            response_mask=mask,
            loss_agg_mode=round_cfg["loss_agg_mode"],
            config=actor_cfg,
            rollout_is_weights=tis,
            rollout_log_probs=rollout,
            **info,
        )
        loss.backward()
        loss_vec = loss.detach().clone().to(torch.float32)
        dist.all_reduce(loss_vec, op=dist.ReduceOp.SUM, group=dp_group)
        loss_avg = float((loss_vec / world_size).item())
        results[round_name] = {
            "info": info,
            "local_loss": float(loss.item()),
            "dp_avg_loss": loss_avg,
            "grad_current": (cur.grad / world_size).tolist(),
            "rollout_grad_is_none": rollout.grad is None,
            "repair_metric": float(metrics["actor/triage_repair_loss"].aggregate())
                if "actor/triage_repair_loss" in metrics else None,
            "gated_metric": float(metrics["actor/triage_gated_token_frac"].aggregate()),
        }
    with open(out_path, "w", encoding="utf-8") as fh:
        json.dump(results, fh)
finally:
    dist.destroy_process_group()
"""


def scenario_gloo_two_rank_all_reduce_equivalence(cfg: dict[str, Any]) -> dict[str, Any]:
    import verl

    # Resolve the snapshot root containing the candidate verl package.
    snap_dir = os.path.dirname(os.path.dirname(os.path.abspath(verl.__file__)))
    port = _free_port()
    with tempfile.TemporaryDirectory(prefix="triage-gloo-") as tmpdir:
        in_path = os.path.join(tmpdir, "input.json")
        with open(in_path, "w", encoding="utf-8") as fh:
            json.dump(cfg, fh)
        out_paths = [os.path.join(tmpdir, f"rank{r}.json") for r in (0, 1)]
        procs = []
        for r in (0, 1):
            proc = subprocess.Popen(
                [sys.executable, "-I", "-c", _GLOO_CHILD_CODE, snap_dir, str(r), "2", str(port), in_path, out_paths[r]],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
            )
            procs.append(proc)
        errs = []
        for r, proc in enumerate(procs):
            stdout, stderr = proc.communicate(timeout=60)
            if proc.returncode != 0:
                errs.append(f"rank{r} rc={proc.returncode} stderr={stderr[-800:]} stdout={stdout[-400:]}")
        if errs:
            raise RuntimeError("Gloo child failure: " + " | ".join(errs))
        rank_outputs = []
        for p in out_paths:
            with open(p, "r", encoding="utf-8") as fh:
                rank_outputs.append(json.load(fh))
    return {"ranks": rank_outputs}


def scenario_ppo_loss_and_worker_integration(cfg: dict[str, Any]) -> dict[str, Any]:
    from omegaconf import OmegaConf
    from tensordict import TensorDict

    from verl.utils.logger.metric import AggregationType, Metric
    from verl.utils.tensor import tensordict_utils as tu
    from verl.workers.config.actor import ActorConfig
    from verl.workers.engine_workers import TrainingWorker
    from verl.workers.utils.losses import get_ppo_batch_prepare_fn, ppo_loss

    obs: dict[str, Any] = {}

    # Part A: ppo_loss with explicit repair_coef=0
    data = TensorDict(
        {
            "prompts": torch.ones(1, 1, dtype=torch.long),
            "responses": torch.ones(1, 2, dtype=torch.long),
            "attention_mask": torch.ones(1, 3, dtype=torch.long),
            "response_mask": torch.ones(1, 2, dtype=torch.long),
            "advantages": torch.ones(1, 2),
            "old_log_probs": torch.full((1, 2), -2.0),
            "rollout_log_probs": torch.full((1, 2), -1.0),
        },
        batch_size=[1],
    )
    tu.assign_non_tensor(data, dp_size=1, batch_num_tokens=4, global_batch_size=2)
    output = {"log_probs": torch.full((3,), -2.0)}

    loss_c0, _ = ppo_loss(_make_actor_config(repair_coef=0.0), output, data)
    obs["ppo_loss_c0"] = float(loss_c0.item())

    try:
        ppo_loss(_make_actor_config(), output, data)
        obs["ppo_loss_missing_info_exc"] = None
    except Exception as exc:
        obs["ppo_loss_missing_info_exc"] = type(exc).__name__

    # Part B: custom config omitting the nested triage block falls back to defaults
    omitted_cfg = ActorConfig(
        strategy="fsdp",
        rollout_n=1,
        ppo_micro_batch_size_per_gpu=1,
        policy_loss=OmegaConf.create({"loss_mode": "triage"}),
    )
    prep_batch = TensorDict({"response_mask": torch.ones(2, 2)}, batch_size=[2])
    info = get_ppo_batch_prepare_fn(omitted_cfg)(prep_batch, dp_group=None, dp_size=1)
    tu.assign_non_tensor(data, loss_batch_info=info)
    loss_default, metrics_default = ppo_loss(omitted_cfg, output, data)
    obs["omitted_triage_block"] = {
        "info": info,
        "loss": float(loss_default.item()),
        "leaked_into_global_batch_info": "num_repair_segments" in omitted_cfg.global_batch_info,
        "repair_metric": _metric_obs(metrics_default["actor/triage_repair_loss"]),
        "gated_metric": _metric_obs(metrics_default["actor/triage_gated_token_frac"]),
    }

    # Part C: TrainingWorker.set_loss_fn / train_batch wiring and backward compatibility
    call_log: dict[str, Any] = {"prepare_calls": [], "seen_batch_info": None, "engine_called": False}
    sentinel_group = object()

    def _fake_train_batch(batch, loss_function):
        call_log["engine_called"] = loss_function is worker.loss_fn
        call_log["seen_batch_info"] = tu.get_non_tensor_data(batch, "loss_batch_info", None)
        return {}

    engine = SimpleNamespace(
        train_mode=lambda **kwargs: nullcontext(),
        eval_mode=lambda **kwargs: nullcontext(),
        train_batch=_fake_train_batch,
        infer_batch=lambda data, loss_function=None: {},
        is_mp_src_rank_with_outputs=lambda: False,
        get_data_parallel_rank=lambda: 0,
        get_data_parallel_size=lambda: 3,
        get_data_parallel_group=lambda: sentinel_group,
    )
    worker = SimpleNamespace(
        engine=engine,
        engine_config=SimpleNamespace(
            forward_only=False,
            use_dynamic_bsz=False,
            infer_max_token_len_per_gpu=128,
            infer_micro_batch_size_per_gpu=1,
            max_token_len_per_gpu=128,
            micro_batch_size_per_gpu=1,
            use_fused_kernels=False,
        ),
        model_config={},
        loss_fn=lambda: None,
        prepare_batch_fn=None,
        profiler=MagicMock(),
    )
    worker.profiler.check_enable.return_value = False

    def _prepare(batch, dp_group=None, dp_size=1):
        call_log["prepare_calls"].append({"dp_group_matches": dp_group is sentinel_group, "dp_size": dp_size})
        return {"count": int(cfg["worker_sentinel_count"])}

    tdata = TensorDict({}, batch_size=[2])
    tu.assign_non_tensor_data(tdata, "global_token_num", [4, 5])
    TrainingWorker.set_loss_fn(worker, worker.loss_fn, prepare_batch_fn=_prepare)
    TrainingWorker.train_batch(worker, tdata)
    TrainingWorker.set_loss_fn(worker, worker.loss_fn)
    obs["worker_hook"] = {
        "prepare_calls": call_log["prepare_calls"],
        "engine_called_with_loss_fn": call_log["engine_called"],
        "seen_batch_info": call_log["seen_batch_info"],
        "cleared_after_single_arg": worker.prepare_batch_fn is None,
    }

    # Part D: Metric.from_dict preserves explicit Metric instances
    m_sum = Metric(value=2.5, aggregation=AggregationType.SUM)
    wrapped = Metric.from_dict({"explicit": m_sum, "plain": 1.25}, aggregation=AggregationType.MEAN)
    obs["metric_from_dict"] = {
        "explicit_same_obj": wrapped["explicit"] is m_sum,
        "explicit_agg": wrapped["explicit"].aggregation.value,
        "explicit_val": float(wrapped["explicit"].aggregate()),
        "plain_is_metric": isinstance(wrapped["plain"], Metric),
        "plain_agg": wrapped["plain"].aggregation.value,
        "plain_val": float(wrapped["plain"].aggregate()),
    }
    return obs


def scenario_vanilla_regression(cfg: dict[str, Any]) -> dict[str, Any]:
    from verl.trainer.ppo.core_algos import compute_policy_loss_vanilla, get_policy_loss_spec
    from verl.workers.config.actor import ActorConfig, PolicyLossConfig
    from verl.workers.utils.losses import get_ppo_batch_prepare_fn

    v_cfg = ActorConfig(
        strategy="fsdp",
        rollout_n=1,
        ppo_micro_batch_size_per_gpu=1,
        loss_agg_mode="token-mean",
        policy_loss=PolicyLossConfig(loss_mode="vanilla"),
    )
    spec = get_policy_loss_spec("vanilla")
    mask = torch.tensor(cfg["mask"], dtype=torch.bool)
    v_cfg.global_batch_info.update(dp_size=1, batch_num_tokens=int(mask.sum().item()), global_batch_size=int(mask.shape[0]))
    cur = torch.tensor(cfg["current"], dtype=torch.float32, requires_grad=True)
    old = torch.tensor(cfg["old"], dtype=torch.float32)
    adv = torch.tensor(cfg["adv"], dtype=torch.float32)
    loss, metrics = compute_policy_loss_vanilla(old, cur, adv, mask, "token-mean", v_cfg, None)
    loss.backward()
    return {
        "extra_tensor_fields": list(spec.extra_tensor_fields),
        "has_prepare_mini_batch": spec.prepare_mini_batch is not None,
        "ppo_prepare_fn_is_none": get_ppo_batch_prepare_fn(v_cfg) is None,
        "loss": float(loss.item()),
        "grad": cur.grad.tolist(),
        "metric_keys": sorted(metrics.keys()),
    }


SCENARIO_RUNNERS = {
    "registry_and_config_bounds": scenario_registry_and_config_bounds,
    "gate_weights_and_mass_conservation": scenario_gate_weights_and_mass_conservation,
    "repair_penalty_and_zero_segments": scenario_repair_penalty_and_zero_segments,
    "microbatch_grad_accum_equivalence": scenario_microbatch_grad_accum_equivalence,
    "gloo_two_rank_all_reduce_equivalence": scenario_gloo_two_rank_all_reduce_equivalence,
    "ppo_loss_and_worker_integration": scenario_ppo_loss_and_worker_integration,
    "vanilla_regression": scenario_vanilla_regression,
}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    with open(args.input, "r", encoding="utf-8") as fh:
        challenge = json.load(fh)

    orig_platform = _patch_cpu_platform()
    scenarios: dict[str, Any] = {}
    errors: dict[str, str] = {}
    timings: dict[str, float] = {}
    try:
        for name, runner in SCENARIO_RUNNERS.items():
            t0 = time.monotonic()
            try:
                scenarios[name] = runner(challenge.get("scenarios", {}).get(name, {}))
            except Exception:
                errors[name] = traceback.format_exc()
            timings[name] = round(time.monotonic() - t0, 4)
    finally:
        _restore_platform(orig_platform)

    payload = {
        "run_nonce": challenge["run_nonce"],
        "scenarios": scenarios,
        "errors": errors,
        "timings": timings,
    }
    tmp_path = f"{args.output}.tmp.{os.getpid()}"
    with open(tmp_path, "w", encoding="utf-8") as fh:
        json.dump(payload, fh)
    os.replace(tmp_path, args.output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
