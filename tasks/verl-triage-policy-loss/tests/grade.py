#!/usr/bin/env python3
"""Trusted root-only verifier for verl-triage-policy-loss.

Copies the candidate verl package with copy_tree_nofollow, executes the
unprivileged observation worker (uid=65534), computes all reference TRIAGE
values, gradients, and pass/fail verdicts strictly in the root parent, and
atomically writes mode-0644 reward.txt + reward.json.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import pwd
import secrets
import shutil
import sys
import tempfile
import traceback
from pathlib import Path
from typing import Any

import torch

THIS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(THIS_DIR))
import verifier_lib  # noqa: E402


DEFAULT_TRIAGE = {
    "gate_segment_size": 64,
    "gate_mean_gap_threshold": -0.15,
    "gate_mean_gap_weight": 0.3,
    "gate_severe_gap_threshold": -0.45,
    "gate_severe_weight": 0.1,
    "gate_tail_gap_threshold": -1.5,
    "gate_tail_count": 2,
    "repair_segment_size": 128,
    "repair_gap_threshold": -0.03,
    "repair_huber_beta": 0.022360679775,
    "repair_coef": 0.015,
}


def _merge_triage(overrides: dict[str, Any] | None = None) -> dict[str, Any]:
    cfg = dict(DEFAULT_TRIAGE)
    if overrides:
        cfg.update(overrides)
    return cfg


def _ref_segment_ids(active: torch.Tensor, segment_size: int) -> tuple[torch.Tensor, int]:
    width = active.shape[-1]
    if width == 0:
        return torch.empty_like(active, dtype=torch.int64), 0
    num_segments = (width + segment_size - 1) // segment_size
    first_valid = active.to(torch.int64).argmax(dim=-1, keepdim=True)
    positions = torch.arange(width, device=active.device).unsqueeze(0)
    ids = (positions - first_valid).clamp_min(0) // segment_size
    return ids, num_segments


def _ref_segment_stats(delta: torch.Tensor, adv: torch.Tensor, active: torch.Tensor, seg_size: int):
    ids, num_seg = _ref_segment_ids(active, seg_size)
    dtype = torch.float64 if delta.dtype == torch.float64 else torch.float32
    bsz = delta.shape[0]
    gap = torch.where(active, delta.to(dtype), torch.zeros((), dtype=dtype))
    a = torch.where(active, adv.detach().to(dtype), torch.zeros((), dtype=dtype))
    counts = torch.zeros((bsz, num_seg), dtype=dtype).scatter_add_(1, ids, active.to(dtype))
    gap_sum = torch.zeros((bsz, num_seg), dtype=dtype).scatter_add_(1, ids, gap)
    adv_sum = torch.zeros((bsz, num_seg), dtype=dtype).scatter_add_(1, ids, a)
    mean_gap = gap_sum / counts.clamp_min(1)
    return ids, mean_gap, adv_sum, counts


def _ref_count_segments(mask: torch.Tensor, seg_size: int) -> int:
    active = mask > 0
    ids, num_seg = _ref_segment_ids(active, seg_size)
    counts = torch.zeros((mask.shape[0], num_seg), dtype=torch.float32).scatter_add_(1, ids, active.float())
    return int((counts > 0).sum().item())


def _ref_gate_weights(
    delta: torch.Tensor,
    adv: torch.Tensor,
    mask: torch.Tensor,
    triage: dict[str, Any],
) -> tuple[torch.Tensor, torch.Tensor]:
    active = mask > 0
    ids, mean_gap, adv_sum, _ = _ref_segment_stats(delta, adv, active, triage["gate_segment_size"])
    tail = active & (delta < triage["gate_tail_gap_threshold"])
    tail_count = torch.zeros_like(mean_gap, dtype=torch.float32).scatter_add_(1, ids, tail.float())
    mw = torch.where(mean_gap < triage["gate_mean_gap_threshold"], triage["gate_mean_gap_weight"], 1.0)
    mw = torch.where(mean_gap < triage["gate_severe_gap_threshold"], triage["gate_severe_weight"], mw)
    tf = (tail_count / triage["gate_tail_count"]).clamp(max=1.0)
    tw = (1.0 - tf) + triage["gate_severe_weight"] * tf
    sw = torch.where(adv_sum < 0, torch.minimum(mw, tw), 1.0)
    raw = torch.where(active & (delta < 0), sw.gather(1, ids), 1.0)
    mass = (raw * active).sum(dim=1, keepdim=True)
    scale = active.sum(dim=1, keepdim=True) / mass.clamp_min(triage["gate_severe_weight"])
    return torch.where(active, raw * scale, 1.0).detach(), raw < 1


def _ref_repair_penalty(
    delta: torch.Tensor,
    adv: torch.Tensor,
    mask: torch.Tensor,
    triage: dict[str, Any],
) -> torch.Tensor:
    _, mean_gap, adv_sum, _ = _ref_segment_stats(delta, adv, mask > 0, triage["repair_segment_size"])
    beta = triage["repair_huber_beta"]
    violation = torch.relu(triage["repair_gap_threshold"] - mean_gap)
    pen = beta**2 * (torch.sqrt(1.0 + (violation / beta).square()) - 1.0)
    return (pen * (adv_sum > 0)).sum()


def _ref_triage_full_batch(
    old: torch.Tensor,
    current: torch.Tensor,
    adv: torch.Tensor,
    mask: torch.Tensor,
    rollout: torch.Tensor,
    tis: torch.Tensor | None,
    triage: dict[str, Any],
    mode: str,
    num_segments: int,
    clip_ratio: float = 0.2,
) -> tuple[torch.Tensor, torch.Tensor, float, float]:
    delta = current - rollout.detach()
    weights, gated = _ref_gate_weights(delta, adv, mask, triage)
    if tis is not None:
        weights = weights * tis
    ratio = torch.exp(torch.clamp(current - old, -20.0, 20.0))
    pg1 = -adv * ratio
    pg2 = -adv * torch.clamp(ratio, 1.0 - clip_ratio, 1.0 + clip_ratio)
    pg_mat = torch.maximum(pg1, pg2) * weights
    active = mask > 0
    if mode == "token-mean":
        pg_loss = (pg_mat * active).sum() / active.sum().clamp_min(1)
    elif mode == "seq-mean-token-mean":
        seq_losses = (pg_mat * active).sum(dim=1) / active.sum(dim=1).clamp_min(1)
        pg_loss = seq_losses.mean()
    else:
        raise ValueError(f"unsupported mode: {mode}")
    gated_frac = float((gated.float() * active).sum().item() / max(int(active.sum().item()), 1))
    repair_term = _ref_repair_penalty(delta, adv, active, triage) / max(num_segments, 1)
    total = pg_loss + triage["repair_coef"] * repair_term
    grad = torch.autograd.grad(total, current)[0]
    return total.detach(), grad.detach(), gated_frac, float(repair_term.detach().item())


def _assert_close(actual: Any, expected: torch.Tensor, label: str, *, atol: float = 1e-5, rtol: float = 1e-4) -> list[str]:
    try:
        act_t = torch.tensor(actual, dtype=expected.dtype)
        torch.testing.assert_close(act_t, expected, atol=atol, rtol=rtol)
        return []
    except Exception as exc:
        return [f"{label}: {exc}"]


def _assert_scalar_close(actual: Any, expected: float, label: str, *, atol: float = 1e-5, rtol: float = 1e-4) -> list[str]:
    if not isinstance(actual, (int, float)) or not math.isfinite(actual):
        return [f"{label}: expected finite number, got {actual!r}"]
    if not math.isclose(float(actual), float(expected), rel_tol=rtol, abs_tol=atol):
        return [f"{label}: expected {expected}, got {actual}"]
    return []


def build_challenge() -> dict[str, Any]:
    jitter = (secrets.randbelow(200) - 100) * 1e-4  # subtle per-run randomization
    return {
        "scenarios": {
            "registry_and_config_bounds": {
                "invalid_triage_configs": [
                    {"name": "gate_segment_size_zero", "kwargs": {"gate_segment_size": 0}},
                    {"name": "repair_segment_size_neg", "kwargs": {"repair_segment_size": -4}},
                    {"name": "gate_tail_count_zero", "kwargs": {"gate_tail_count": 0}},
                    {
                        "name": "bad_gap_order",
                        "kwargs": {"gate_severe_gap_threshold": -0.1, "gate_mean_gap_threshold": -0.15},
                    },
                    {"name": "mean_gap_nonneg", "kwargs": {"gate_mean_gap_threshold": 0.0}},
                    {"name": "tail_gap_nonneg", "kwargs": {"gate_tail_gap_threshold": 0.0}},
                    {"name": "severe_weight_too_small", "kwargs": {"gate_severe_weight": 1e-9}},
                    {
                        "name": "severe_gt_mean_weight",
                        "kwargs": {"gate_severe_weight": 0.5, "gate_mean_gap_weight": 0.3},
                    },
                    {"name": "mean_weight_gt_one", "kwargs": {"gate_mean_gap_weight": 1.01}},
                    {"name": "repair_beta_zero", "kwargs": {"repair_huber_beta": 0.0}},
                    {"name": "repair_coef_neg", "kwargs": {"repair_coef": -0.001}},
                ],
                "valid_triage_configs": [
                    {"name": "defaults", "kwargs": {}},
                    {"name": "min_severe_weight", "kwargs": {"gate_severe_weight": 1e-8}},
                    {"name": "repair_off", "kwargs": {"repair_coef": 0.0}},
                    {"name": "unit_weights", "kwargs": {"gate_severe_weight": 1.0, "gate_mean_gap_weight": 1.0}},
                ],
                "validate_config_cases": [
                    {"name": "calc_false", "calculate_log_probs": False, "expect_exc": "ValueError"},
                    {"name": "calc_true", "calculate_log_probs": True, "expect_exc": None},
                    {
                        "name": "bypass_ok",
                        "calculate_log_probs": True,
                        "algorithm_rollout_correction": {"bypass_mode": True, "loss_type": "ppo_clip"},
                        "expect_exc": None,
                    },
                    {
                        "name": "bypass_bad_loss_type_algo",
                        "calculate_log_probs": True,
                        "algorithm_rollout_correction": {"bypass_mode": True, "loss_type": "reinforce"},
                        "expect_exc": "ValueError",
                    },
                    {
                        "name": "bypass_bad_rs_algo",
                        "calculate_log_probs": True,
                        "algorithm_rollout_correction": {"bypass_mode": True, "loss_type": "ppo_clip", "rollout_rs": "token_k1"},
                        "expect_exc": "ValueError",
                    },
                    {
                        "name": "bypass_bad_loss_type_actor",
                        "calculate_log_probs": True,
                        "algorithm_rollout_correction": {"bypass_mode": True, "loss_type": "ppo_clip"},
                        "actor_rollout_correction": {"loss_type": "reinforce"},
                        "expect_exc": "ValueError",
                    },
                ],
            },
            "gate_weights_and_mass_conservation": {
                "tail_case": {
                    "triage": {"gate_segment_size": 3},
                    "delta": [[-2.0, 1.0, 1.0, -2.0, -2.0, 4.0, -2.0, 1.0, 1.0]],
                    "adv": [[1.0, -1.0, -1.0, -1.0, -1.0, -1.0, -1.0, 1.0, 1.0]],
                    "mask": [[1, 1, 1, 1, 1, 1, 1, 1, 1]],
                },
                "ragged_case": {
                    "triage": {"gate_segment_size": 3},
                    "delta": [
                        [None, -0.5, None, -0.6, 0.2, -0.1, None, -2.0, 0.0],
                        [0.0, 0.0, -0.20, -0.05, None, -0.9, 0.1, -0.2, -0.2],
                    ],
                    "adv": [
                        [10.0, -1.0, 5.0, -1.0, -1.0, -1.0, 9.0, -1.0, -1.0],
                        [0.0, 0.0, -2.0, 0.5, -10.0, 1.0, 1.0, -1.0, 1.0],
                    ],
                    "mask": [
                        [0, 1, 0, 1, 1, 1, 0, 1, 1],
                        [0, 0, 1, 1, 0, 1, 1, 1, 1],
                    ],
                },
                "single_token_case": {
                    "delta": [[-1.0], [-2.0]],
                    "adv": [[-1.0], [-1.0]],
                },
                "is_order_case": {
                    "triage": {"gate_segment_size": 2, "repair_segment_size": 3},
                    "mask": [[0, 1, 1, 1, 1, 1, 1]],
                    "adv": [[-1.0, -1.0, -1.0, -1.0, -1.0, -1.0, -1.0]],
                    "current": [[-2.5, -2.6, -2.4, -2.7, -2.5, -2.3, -2.4]],
                    "old": [[-2.55, -2.58, -2.42, -2.68, -2.52, -2.31, -2.41]],
                    "rollout": [[-2.5, -2.2, -2.4, -1.5, -2.5, -2.2, -2.4]],
                    "rollout_is_weights": [[1.0, 0.4, 1.8, 0.6, 1.5, 0.9, 1.2]],
                    "num_repair_segments": 2,
                },
            },
            "repair_penalty_and_zero_segments": {
                "penalty_case": {
                    "triage": {"repair_segment_size": 3},
                    "delta": [
                        [-0.2 + jitter, 0.0, 0.05, 0.2, 0.3, 0.1],
                        [-0.5, -0.4, -0.3, -0.1, -0.2, -0.02],
                    ],
                    "adv": [
                        [1.0, 1.0, 1.0, 1.0, 1.0, 1.0],
                        [-1.0, -1.0, -1.0, 0.0, 0.0, 0.0],
                    ],
                    "mask": [
                        [1, 1, 1, 1, 1, 1],
                        [1, 1, 1, 1, 1, 1],
                    ],
                },
                "nan_penalty_case": {
                    "triage": {"repair_segment_size": 3},
                    "delta": [
                        [None, -0.2, 0.0, None, 0.05, 0.2, None],
                        [0.0, None, -0.5, -0.4, None, None, -0.3],
                    ],
                    "adv": [
                        [5.0, 1.0, 1.0, 5.0, 1.0, 1.0, 5.0],
                        [0.0, 5.0, -1.0, -1.0, 5.0, 5.0, -1.0],
                    ],
                    "mask": [
                        [0, 1, 1, 0, 1, 1, 0],
                        [0, 0, 1, 1, 0, 0, 1],
                    ],
                },
            },
            "microbatch_grad_accum_equivalence": {
                "triage": {"gate_segment_size": 2, "repair_segment_size": 3},
                "mask": [
                    [0, 1, 1, 1, 1, 1, 1],
                    [1, 0, 1, 0, 0, 0, 1],
                ],
                "adv": [
                    [-1.0, -1.0, -1.0, -1.0, -1.0, -1.0, -1.0],
                    [1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0],
                ],
                "delta": [
                    [0.0, -0.4, 0.0, -1.2, 0.0, -0.1, 0.0],
                    [-0.3, 0.0, 0.1, 0.0, 0.0, 0.0, 0.1],
                ],
                "current": [
                    [-3.0 + jitter] * 7,
                    [-2.8 - jitter] * 7,
                ],
                "tis": [
                    [0.5 + 0.075 * i for i in range(7)],
                    [0.5 + 0.075 * (i + 7) for i in range(7)],
                ],
            },
            "gloo_two_rank_all_reduce_equivalence": {
                "rounds": {
                    "asymmetric_active": {
                        "triage": {"gate_segment_size": 2, "repair_segment_size": 3},
                        "loss_agg_mode": "token-mean",
                        "global_num_tokens": 9,
                        "global_batch_size": 2,
                        "shards": [
                            {
                                "mask": [[0, 1, 1, 1, 1, 1, 1]],
                                "adv": [[-1.0] * 7],
                                "current": [[-3.0 + jitter] * 7],
                                "old": [[-3.05 + jitter] * 7],
                                "rollout": [[None, -2.6 + jitter, -3.0 + jitter, -1.8 + jitter, -3.0 + jitter, -2.9 + jitter, -3.0 + jitter]],
                                "tis": [[0.6, 0.7, 0.9, 1.1, 1.2, 1.3, 1.4]],
                            },
                            {
                                "mask": [[1, 0, 1, 0, 0, 0, 1]],
                                "adv": [[1.0] * 7],
                                "current": [[-2.9 + jitter] * 7],
                                "old": [[-2.95 + jitter] * 7],
                                "rollout": [[-2.6 + jitter, None, -3.0 + jitter, None, None, None, -3.0 + jitter]],
                                "tis": [[0.8, 1.0, 1.2, 1.0, 1.0, 1.0, 1.5]],
                            },
                        ],
                    },
                    "rank1_all_masked": {
                        "triage": {"gate_segment_size": 2, "repair_segment_size": 3},
                        "loss_agg_mode": "token-mean",
                        "global_num_tokens": 4,
                        "global_batch_size": 2,
                        "shards": [
                            {
                                "mask": [[1, 1, 0, 1, 1, 0]],
                                "adv": [[1.0] * 6],
                                "current": [[-2.5] * 6],
                                "old": [[-2.55] * 6],
                                "rollout": [[-2.2, -2.4, None, -2.4, -2.45, None]],
                                "tis": [[1.0] * 6],
                            },
                            {
                                "mask": [[0, 0, 0, 0, 0, 0]],
                                "adv": [[1.0] * 6],
                                "current": [[-2.5] * 6],
                                "old": [[-2.55] * 6],
                                "rollout": [[None] * 6],
                                "tis": [[1.0] * 6],
                            },
                        ],
                    },
                    "repair_disabled_no_collect": {
                        "triage": {"gate_segment_size": 2, "repair_segment_size": 3, "repair_coef": 0.0},
                        "loss_agg_mode": "token-mean",
                        "prepare_only": True,
                        "shards": [
                            {"mask": [[1, 1, 1, 1]]},
                            {"mask": [[1, 0, 1, 0]]},
                        ],
                    },
                },
            },
            "ppo_loss_and_worker_integration": {
                "worker_sentinel_count": 3 + secrets.randbelow(7),
            },
            "vanilla_regression": {
                "mask": [[1, 1, 1, 0], [0, 1, 1, 1]],
                "current": [[-1.0, -1.2, -0.8, -5.0], [-5.0, -0.9, -1.1, -1.3]],
                "old": [[-1.05, -1.15, -0.85, -5.0], [-5.0, -0.95, -1.05, -1.25]],
                "adv": [[1.0, -1.0, 0.5, 0.0], [0.0, 0.8, -0.4, 1.2]],
            },
        },
    }


def check_registry_and_config_bounds(obs: dict[str, Any], cfg: dict[str, Any]) -> list[str]:
    errs: list[str] = []
    for key in ("has_triage_in_registry", "has_vanilla_in_registry", "triage_exported_top", "triage_exported_actor"):
        if not obs.get(key):
            errs.append(f"expected {key}=True, got {obs.get(key)!r}")
    if obs.get("triage_spec_extra_fields") != ["rollout_log_probs"]:
        errs.append(f"expected triage extra_tensor_fields=['rollout_log_probs'], got {obs.get('triage_spec_extra_fields')}")
    if not obs.get("triage_spec_has_prepare"):
        errs.append("triage PolicyLossSpec must define prepare_mini_batch")
    actual_defaults = {k: v for k, v in (obs.get("defaults") or {}).items() if k != "_target_"}
    if actual_defaults != DEFAULT_TRIAGE:
        errs.append(f"TriageConfig defaults mismatch: expected {DEFAULT_TRIAGE}, got {obs.get('defaults')}")
    for res in obs.get("invalid_triage_results", []):
        if res.get("exc") != "ValueError":
            errs.append(f"invalid TriageConfig[{res.get('name')}]: expected ValueError, got {res}")
    if len(obs.get("invalid_triage_results", [])) != len(cfg["invalid_triage_configs"]):
        errs.append("missing invalid_triage_results entries")
    for res in obs.get("valid_triage_results", []):
        if res.get("exc") is not None:
            errs.append(f"valid TriageConfig[{res.get('name')}] rejected: {res}")
    expected_vc = {c["name"]: c["expect_exc"] for c in cfg["validate_config_cases"]}
    seen_vc = {r["name"]: r for r in obs.get("validate_config_results", [])}
    for name, exp_exc in expected_vc.items():
        if name not in seen_vc:
            errs.append(f"missing validate_config case {name}")
        elif seen_vc[name].get("exc") != exp_exc:
            errs.append(f"validate_config[{name}]: expected {exp_exc}, got {seen_vc[name]}")
    return errs


def check_gate_weights_and_mass_conservation(obs: dict[str, Any], cfg: dict[str, Any]) -> list[str]:
    errs: list[str] = []
    # Part A
    tc = cfg["tail_case"]
    t_cfg = _merge_triage(tc["triage"])
    exp_w, exp_g = _ref_gate_weights(
        torch.tensor(tc["delta"], dtype=torch.float32),
        torch.tensor(tc["adv"], dtype=torch.float32),
        torch.tensor(tc["mask"], dtype=torch.bool),
        t_cfg,
    )
    errs.extend(_assert_close(obs["tail_case"]["weights"], exp_w, "tail_case.weights"))
    errs.extend(_assert_close(obs["tail_case"]["gated"], exp_g.to(torch.int64), "tail_case.gated"))
    if obs["tail_case"]["requires_grad"]:
        errs.append("tail_case weights must be detached")

    # Part B
    rc = cfg["ragged_case"]
    r_cfg = _merge_triage(rc["triage"])
    r_delta = torch.tensor([[float("nan") if v is None else v for v in row] for row in rc["delta"]], dtype=torch.float32)
    exp_rw, exp_rg = _ref_gate_weights(
        r_delta,
        torch.tensor(rc["adv"], dtype=torch.float32),
        torch.tensor(rc["mask"], dtype=torch.bool),
        r_cfg,
    )
    errs.extend(_assert_close(obs["ragged_case"]["weights"], exp_rw, "ragged_case.weights"))
    errs.extend(_assert_close(obs["ragged_case"]["gated"], exp_rg.to(torch.int64), "ragged_case.gated"))
    if obs["ragged_case"]["requires_grad"]:
        errs.append("ragged_case weights must be detached")
    # Explicit mass conservation check per row
    r_mask_t = torch.tensor(rc["mask"], dtype=torch.bool)
    rw_t = torch.tensor(obs["ragged_case"]["weights"], dtype=torch.float32)
    for i in range(r_mask_t.shape[0]):
        mean_w = float((rw_t[i] * r_mask_t[i]).sum().item() / r_mask_t[i].sum().item())
        errs.extend(_assert_scalar_close(mean_w, 1.0, f"ragged_case.row{i}_mean_weight"))

    # Part C: fp32 precision boundary
    sc = cfg["single_token_case"]
    exp_sw = torch.ones((2, 1), dtype=torch.float32)
    errs.extend(_assert_close(obs["single_token_case"]["weights"], exp_sw, "single_token_case.weights"))

    # Part D: Gate renormalization BEFORE rollout_is_weights
    ic = cfg["is_order_case"]
    i_cfg = _merge_triage(ic["triage"])
    i_cur = torch.tensor(ic["current"], dtype=torch.float32, requires_grad=True)
    i_old = torch.tensor(ic["old"], dtype=torch.float32)
    i_adv = torch.tensor(ic["adv"], dtype=torch.float32)
    i_mask = torch.tensor(ic["mask"], dtype=torch.bool)
    i_rollout = torch.tensor(ic["rollout"], dtype=torch.float32)
    i_tis = torch.tensor(ic["rollout_is_weights"], dtype=torch.float32)
    exp_loss, exp_grad, exp_frac, _ = _ref_triage_full_batch(
        i_old, i_cur, i_adv, i_mask, i_rollout, i_tis, i_cfg, "token-mean", ic["num_repair_segments"]
    )
    errs.extend(_assert_scalar_close(obs["is_order_case"]["loss"], float(exp_loss.item()), "is_order_case.loss"))
    errs.extend(_assert_close(obs["is_order_case"]["grad_current"], exp_grad, "is_order_case.grad"))
    if not obs["is_order_case"]["rollout_grad_is_none"]:
        errs.append("rollout_log_probs must not receive gradients")
    gm = obs["is_order_case"]["gated_metric"]
    if not gm["is_metric"] or gm["aggregation"] != "sum":
        errs.append(f"triage_gated_token_frac must be Metric(SUM), got {gm}")
    errs.extend(_assert_scalar_close(gm["value"], exp_frac, "is_order_case.gated_frac"))

    if obs.get("missing_rollout_exc") != "ValueError":
        errs.append(f"missing rollout_log_probs should raise ValueError, got {obs.get('missing_rollout_exc')}")
    errs.extend(_assert_close(obs["empty_row_weights"], torch.ones((1, 4)), "empty_row_weights"))
    errs.extend(_assert_close(obs["empty_row_gated"], torch.zeros((1, 4), dtype=torch.int64), "empty_row_gated"))
    return errs


def check_repair_penalty_and_zero_segments(obs: dict[str, Any], cfg: dict[str, Any]) -> list[str]:
    errs: list[str] = []
    pc = cfg["penalty_case"]
    t_cfg = _merge_triage(pc["triage"])
    for tag, dt, tol in (("fp32", torch.float32, 1e-6), ("fp64", torch.float64, 1e-11)):
        delta = torch.tensor(pc["delta"], dtype=dt, requires_grad=True)
        adv = torch.tensor(pc["adv"], dtype=dt)
        mask = torch.tensor(pc["mask"], dtype=torch.bool)
        exp_pen = _ref_repair_penalty(delta, adv, mask, t_cfg)
        exp_grad = torch.autograd.grad(exp_pen, delta)[0]
        got = obs[f"penalty_{tag}"]
        if got["dtype"] != str(dt):
            errs.append(f"penalty_{tag} dtype mismatch: expected {dt}, got {got['dtype']}")
        if not got["value_is_finite"] or not got["grad_is_finite"]:
            errs.append(f"penalty_{tag} produced non-finite value/grad: {got}")
        errs.extend(_assert_scalar_close(got["value"], float(exp_pen.item()), f"penalty_{tag}.value", atol=tol, rtol=tol))
        errs.extend(_assert_close(got["grad"], exp_grad, f"penalty_{tag}.grad", atol=tol, rtol=tol))
        errs.extend(_assert_scalar_close(got["baseline_loss"], 0.0, f"penalty_{tag}.baseline_loss", atol=tol, rtol=tol))
        if got["has_repair_metric_r0"]:
            errs.append(f"penalty_{tag} repair_coef=0 must omit actor/triage_repair_loss")
        rm = got["repair_metric_r1"]
        if not rm["is_metric"] or rm["aggregation"] != "sum":
            errs.append(f"penalty_{tag} actor/triage_repair_loss must be Metric(SUM), got {rm}")
        errs.extend(
            _assert_scalar_close(rm["value"], float(exp_pen.item()), f"penalty_{tag}.repair_metric", atol=tol, rtol=tol)
        )

    nc = cfg["nan_penalty_case"]
    nt_cfg = _merge_triage(nc["triage"])
    n_delta = torch.tensor(
        [[float("nan") if v is None else v for v in row] for row in nc["delta"]],
        dtype=torch.float32,
        requires_grad=True,
    )
    n_adv = torch.tensor(nc["adv"], dtype=torch.float32)
    n_mask = torch.tensor(nc["mask"], dtype=torch.bool)
    exp_npen = _ref_repair_penalty(n_delta, n_adv, n_mask, nt_cfg)
    exp_ngrad = torch.autograd.grad(exp_npen, n_delta)[0]
    ngot = obs["nan_penalty_case"]
    if not ngot["value_is_finite"] or not ngot["grad_is_finite"]:
        errs.append(f"nan_penalty_case produced non-finite value/grad: {ngot}")
    errs.extend(_assert_scalar_close(ngot["value"], float(exp_npen.item()), "nan_penalty_case.value", atol=1e-6, rtol=1e-6))
    errs.extend(_assert_close(ngot["grad"], exp_ngrad, "nan_penalty_case.grad", atol=1e-6, rtol=1e-6))
    errs.extend(_assert_scalar_close(ngot["baseline_loss"], 0.0, "nan_penalty_case.baseline_loss", atol=1e-6, rtol=1e-6))
    if ngot["has_repair_metric_r0"]:
        errs.append("nan_penalty_case repair_coef=0 must omit actor/triage_repair_loss")
    nrm = ngot["repair_metric_r1"]
    if not nrm["is_metric"] or nrm["aggregation"] != "sum":
        errs.append(f"nan_penalty_case actor/triage_repair_loss must be Metric(SUM), got {nrm}")
    errs.extend(
        _assert_scalar_close(nrm["value"], float(exp_npen.item()), "nan_penalty_case.repair_metric", atol=1e-6, rtol=1e-6)
    )

    zs = obs["zero_segments"]
    if zs["count"] != 0 or not zs["loss_is_finite"] or not zs["grad_is_finite"]:
        errs.append(f"zero_segments stability failed: {zs}")
    errs.extend(_assert_scalar_close(zs["loss"], 0.0, "zero_segments.loss"))
    errs.extend(_assert_scalar_close(zs["repair_metric"]["value"], 0.0, "zero_segments.repair_loss"))

    c0 = obs["repair_coef_zero"]
    if c0["prepare_info"] != {}:
        errs.append(f"repair_coef=0 should return empty prepare dict, got {c0['prepare_info']}")
    if c0["has_repair_metric"]:
        errs.append("repair_coef=0 must omit actor/triage_repair_loss")
    if not c0["gated_metric"]["is_metric"] or c0["gated_metric"]["aggregation"] != "mean":
        errs.append(f"without batch_num_tokens gated_token_frac must be Metric(MEAN), got {c0['gated_metric']}")
    errs.extend(_assert_scalar_close(c0["gated_metric"]["value"], 0.5, "repair_coef_zero.gated_frac"))
    errs.extend(_assert_scalar_close(c0["loss"], 1.0, "repair_coef_zero.loss"))

    if obs.get("repair_coef_pos_prepare_info") != {"num_repair_segments": 1}:
        errs.append(
            f"repair_coef>0 should return {{'num_repair_segments': 1}}, got {obs.get('repair_coef_pos_prepare_info')}"
        )
    if obs.get("missing_segments_exc") != "ValueError":
        errs.append(f"missing num_repair_segments should raise ValueError, got {obs.get('missing_segments_exc')}")
    return errs


def check_microbatch_grad_accum_equivalence(obs: dict[str, Any], cfg: dict[str, Any]) -> list[str]:
    errs: list[str] = []
    mask = torch.tensor(cfg["mask"], dtype=torch.bool)
    adv = torch.tensor(cfg["adv"], dtype=torch.float32)
    delta = torch.tensor(cfg["delta"], dtype=torch.float32)
    tis = torch.tensor(cfg["tis"], dtype=torch.float32)
    t_cfg = _merge_triage(cfg["triage"])
    exp_segs = _ref_count_segments(mask, t_cfg["repair_segment_size"])

    for mode in ("token-mean", "seq-mean-token-mean"):
        for dp_size in (1, 2):
            key = f"{mode}_dp{dp_size}"
            got = obs["runs"][key]
            cur = torch.tensor(cfg["current"], dtype=torch.float32, requires_grad=True)
            old = cur.detach() - 0.05
            rollout = (cur.detach() - delta).masked_fill(~mask, float("-inf"))
            exp_loss, exp_grad, exp_frac, exp_rep = _ref_triage_full_batch(
                old, cur, adv, mask, rollout, tis, t_cfg, mode, exp_segs
            )
            if got["num_segments"] != exp_segs:
                errs.append(f"{key}: expected num_segments={exp_segs}, got {got['num_segments']}")
            errs.extend(_assert_scalar_close(got["loss"], float(exp_loss.item()), f"{key}.loss"))
            errs.extend(_assert_close(got["grad_current"], exp_grad, f"{key}.grad", atol=1e-6, rtol=1e-5))
            if not got["rollout_grad_is_none"]:
                errs.append(f"{key}: rollout_log_probs received gradient")
            errs.extend(_assert_scalar_close(got["gated_frac_sum"], exp_frac, f"{key}.gated_frac_sum"))
            errs.extend(_assert_scalar_close(got["repair_loss_sum"], exp_rep, f"{key}.repair_loss_sum"))
            if got["gated_aggs"] != ["sum", "sum"] or got["repair_aggs"] != ["sum", "sum"]:
                errs.append(f"{key}: expected SUM aggregations, got gated={got['gated_aggs']} repair={got['repair_aggs']}")
    return errs


def check_gloo_two_rank_all_reduce_equivalence(obs: dict[str, Any], cfg: dict[str, Any]) -> list[str]:
    errs: list[str] = []
    ranks = obs["ranks"]
    if len(ranks) != 2:
        return [f"expected 2 Gloo rank outputs, got {len(ranks)}"]

    for round_name, round_cfg in cfg["rounds"].items():
        r0 = ranks[0][round_name]
        r1 = ranks[1][round_name]
        if round_cfg.get("prepare_only", False):
            if r0["info"] != {} or r1["info"] != {}:
                errs.append(f"{round_name}: expected empty info on both ranks, got r0={r0['info']} r1={r1['info']}")
            continue

        t_cfg = _merge_triage(round_cfg["triage"])
        s0, s1 = round_cfg["shards"]
        full_mask = torch.cat([torch.tensor(s0["mask"], dtype=torch.bool), torch.tensor(s1["mask"], dtype=torch.bool)], dim=0)
        full_adv = torch.cat([torch.tensor(s0["adv"], dtype=torch.float32), torch.tensor(s1["adv"], dtype=torch.float32)], dim=0)
        full_cur = torch.cat([torch.tensor(s0["current"], dtype=torch.float32), torch.tensor(s1["current"], dtype=torch.float32)], dim=0).requires_grad_()
        full_old = torch.cat([torch.tensor(s0["old"], dtype=torch.float32), torch.tensor(s1["old"], dtype=torch.float32)], dim=0)
        full_roll = torch.cat(
            [
                torch.tensor([[float("-inf") if v is None else v for v in row] for row in s0["rollout"]], dtype=torch.float32),
                torch.tensor([[float("-inf") if v is None else v for v in row] for row in s1["rollout"]], dtype=torch.float32),
            ],
            dim=0,
        )
        full_tis = torch.cat([torch.tensor(s0["tis"], dtype=torch.float32), torch.tensor(s1["tis"], dtype=torch.float32)], dim=0)
        exp_segs = _ref_count_segments(full_mask, t_cfg["repair_segment_size"])

        if r0["info"] != {"num_repair_segments": exp_segs} or r1["info"] != {"num_repair_segments": exp_segs}:
            errs.append(f"{round_name}: expected all-reduced num_repair_segments={exp_segs}, got r0={r0['info']} r1={r1['info']}")

        exp_loss, exp_grad, exp_frac, exp_rep = _ref_triage_full_batch(
            full_old, full_cur, full_adv, full_mask, full_roll, full_tis, t_cfg, round_cfg["loss_agg_mode"], exp_segs
        )
        errs.extend(_assert_scalar_close(r0["dp_avg_loss"], float(exp_loss.item()), f"{round_name}.dp_avg_loss"))
        errs.extend(_assert_scalar_close(r1["dp_avg_loss"], float(exp_loss.item()), f"{round_name}.dp_avg_loss_r1"))
        errs.extend(_assert_close(r0["grad_current"], exp_grad[0:1], f"{round_name}.grad_r0", atol=1e-6, rtol=1e-5))
        errs.extend(_assert_close(r1["grad_current"], exp_grad[1:2], f"{round_name}.grad_r1", atol=1e-6, rtol=1e-5))
        if not (r0["rollout_grad_is_none"] and r1["rollout_grad_is_none"]):
            errs.append(f"{round_name}: rollout_log_probs received gradient")
        avg_frac = 0.5 * (r0["gated_metric"] + r1["gated_metric"])
        avg_rep = 0.5 * (r0["repair_metric"] + r1["repair_metric"])
        errs.extend(_assert_scalar_close(avg_frac, exp_frac, f"{round_name}.gated_frac"))
        errs.extend(_assert_scalar_close(avg_rep, exp_rep, f"{round_name}.repair_loss"))
    return errs


def check_ppo_loss_and_worker_integration(obs: dict[str, Any], cfg: dict[str, Any]) -> list[str]:
    errs: list[str] = []
    errs.extend(_assert_scalar_close(obs["ppo_loss_c0"], -0.5, "ppo_loss_c0"))
    if obs.get("ppo_loss_missing_info_exc") != "ValueError":
        errs.append(f"ppo_loss missing loss_batch_info should raise ValueError, got {obs.get('ppo_loss_missing_info_exc')}")
    ot = obs["omitted_triage_block"]
    if ot["info"] != {"num_repair_segments": 2}:
        errs.append(f"expected prepare info {{'num_repair_segments': 2}}, got {ot['info']}")
    if ot["leaked_into_global_batch_info"]:
        errs.append("num_repair_segments must not leak into config.global_batch_info")
    beta = DEFAULT_TRIAGE["repair_huber_beta"]
    exp_rep = beta**2 * (math.sqrt(1.0 + (0.97 / beta) ** 2) - 1.0) / 2.0
    errs.extend(_assert_scalar_close(ot["repair_metric"]["value"], exp_rep, "omitted.repair_metric"))
    if ot["repair_metric"]["aggregation"] != "sum" or ot["gated_metric"]["aggregation"] != "sum":
        errs.append(f"expected SUM aggregations for omitted triage metrics, got {ot}")
    errs.extend(_assert_scalar_close(ot["loss"], -0.5 + 0.015 * exp_rep, "omitted.loss"))

    wh = obs["worker_hook"]
    if wh["prepare_calls"] != [{"dp_group_matches": True, "dp_size": 3}]:
        errs.append(f"unexpected prepare_batch_fn calls: {wh['prepare_calls']}")
    if not wh["engine_called_with_loss_fn"]:
        errs.append("engine.train_batch was not called with worker.loss_fn")
    if wh["seen_batch_info"] != {"count": int(cfg["worker_sentinel_count"])}:
        errs.append(f"unexpected loss_batch_info in engine.train_batch: {wh['seen_batch_info']}")
    if not wh["cleared_after_single_arg"]:
        errs.append("set_loss_fn(fn) did not reset prepare_batch_fn to None")

    mf = obs["metric_from_dict"]
    if not (mf["explicit_same_obj"] and mf["explicit_agg"] == "sum" and mf["plain_is_metric"] and mf["plain_agg"] == "mean"):
        errs.append(f"Metric.from_dict contract violated: {mf}")
    errs.extend(_assert_scalar_close(mf["explicit_val"], 2.5, "metric_from_dict.explicit"))
    errs.extend(_assert_scalar_close(mf["plain_val"], 1.25, "metric_from_dict.plain"))
    return errs


def check_vanilla_regression(obs: dict[str, Any], cfg: dict[str, Any]) -> list[str]:
    errs: list[str] = []
    if obs["extra_tensor_fields"] != [] or obs["has_prepare_mini_batch"] or not obs["ppo_prepare_fn_is_none"]:
        errs.append(f"vanilla spec changed unexpectedly: {obs}")
    mask = torch.tensor(cfg["mask"], dtype=torch.bool)
    cur = torch.tensor(cfg["current"], dtype=torch.float32, requires_grad=True)
    old = torch.tensor(cfg["old"], dtype=torch.float32)
    adv = torch.tensor(cfg["adv"], dtype=torch.float32)
    ratio = torch.exp(cur - old)
    pg1 = -adv * ratio
    pg2 = -adv * torch.clamp(ratio, 0.8, 1.2)
    loss = (torch.maximum(pg1, pg2) * mask).sum() / mask.sum()
    grad = torch.autograd.grad(loss, cur)[0]
    errs.extend(_assert_scalar_close(obs["loss"], float(loss.item()), "vanilla.loss"))
    errs.extend(_assert_close(obs["grad"], grad, "vanilla.grad"))
    return errs


SCENARIO_CHECKERS = {
    "registry_and_config_bounds": check_registry_and_config_bounds,
    "gate_weights_and_mass_conservation": check_gate_weights_and_mass_conservation,
    "repair_penalty_and_zero_segments": check_repair_penalty_and_zero_segments,
    "microbatch_grad_accum_equivalence": check_microbatch_grad_accum_equivalence,
    "gloo_two_rank_all_reduce_equivalence": check_gloo_two_rank_all_reduce_equivalence,
    "ppo_loss_and_worker_integration": check_ppo_loss_and_worker_integration,
    "vanilla_regression": check_vanilla_regression,
}


def write_report(log_dir: Path, report: dict[str, Any]) -> None:
    report_path = log_dir / "verifier-report.json"
    tmp_path = log_dir / f".verifier-report.{os.getpid()}.tmp"
    with open(tmp_path, "w", encoding="utf-8") as fh:
        json.dump(report, fh, indent=2, sort_keys=True)
    os.chmod(tmp_path, 0o644)
    os.replace(tmp_path, report_path)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo", default="/workspace/verl")
    parser.add_argument("--log-dir", default="/logs/verifier")
    parser.add_argument("--agent-user", default="agent")
    args = parser.parse_args()

    repo = Path(args.repo)
    log_dir = Path(args.log_dir)
    reward_path = log_dir / "reward.txt"

    verifier_lib.sanitize_verifier_log_dir(log_dir)
    verifier_lib.write_reward_atomic(reward_path, 0, also_write_json=True)

    report: dict[str, Any] = {"reward": 0, "checks": {}, "errors": [], "timings": {}}
    reward = 0

    try:
        agent_uid = pwd.getpwnam(args.agent_user).pw_uid
        report["cleanup_start"] = verifier_lib.terminate_agent_processes(agent_uid, max_rounds=100)

        with (
            tempfile.TemporaryDirectory(prefix="verl-snap-") as raw_snap,
            tempfile.TemporaryDirectory(prefix="verl-worker-stage-") as raw_worker_stage,
        ):
            snap_root = Path(raw_snap)
            snap_root.chmod(0o755)
            snap_pkg = snap_root / "verl"
            copy_report = verifier_lib.copy_tree_nofollow(
                repo / "verl",
                snap_pkg,
                strict=False,
            )
            if copy_report["rejected_entries"]:
                raise RuntimeError(f"unsafe candidate files rejected in snapshot: {copy_report['rejected_entries']}")
            report["snapshot"] = {
                "files_copied": copy_report["files_copied"],
                "dirs_created": copy_report["dirs_created"],
                "rejected_entries": copy_report["rejected_entries"],
            }

            worker_stage = Path(raw_worker_stage)
            worker_stage.chmod(0o755)
            staged_worker = worker_stage / "worker.py"
            shutil.copyfile(THIS_DIR / "worker.py", staged_worker)
            os.chown(staged_worker, 0, 0)
            os.chmod(staged_worker, 0o444)

            challenge = build_challenge()
            worker_res = verifier_lib.run_unprivileged_observation_worker(
                staged_worker,
                snap_root,
                challenge,
                python_bin="/usr/local/bin/python3",
                timeout_sec=300,
                unpriv_uid=65534,
                unpriv_gid=65534,
                required_keys=("run_nonce", "scenarios", "errors", "timings"),
            )

            obs_root = worker_res["observations"]
            scenarios_obs = obs_root.get("scenarios")
            worker_errors = obs_root.get("errors")
            report["timings"] = obs_root.get("timings", {})
            if not isinstance(scenarios_obs, dict) or not isinstance(worker_errors, dict):
                raise RuntimeError("malformed worker observations payload")

            all_passed = True
            for name, checker in SCENARIO_CHECKERS.items():
                if name in worker_errors:
                    report["checks"][name] = {
                        "passed": False,
                        "errors": [f"worker exception: {worker_errors[name]}"],
                    }
                    all_passed = False
                    continue
                if name not in scenarios_obs or not isinstance(scenarios_obs[name], dict):
                    report["checks"][name] = {
                        "passed": False,
                        "errors": ["missing scenario observations"],
                    }
                    all_passed = False
                    continue
                errs = checker(scenarios_obs[name], challenge["scenarios"][name])
                passed = len(errs) == 0
                report["checks"][name] = {"passed": passed, "errors": errs}
                if not passed:
                    all_passed = False

            report["cleanup_end"] = verifier_lib.terminate_agent_processes(agent_uid, max_rounds=100)

            if all_passed and len(report["checks"]) == len(SCENARIO_CHECKERS):
                reward = 1

            for root_dir, dirs, _files in os.walk(snap_pkg, topdown=True):
                try:
                    os.chmod(root_dir, 0o700)
                except OSError:
                    pass
                for d in dirs:
                    try:
                        os.chmod(Path(root_dir) / d, 0o700)
                    except OSError:
                        pass
    except Exception:
        reward = 0
        report["errors"].append(traceback.format_exc())
    finally:
        report["reward"] = reward
        try:
            write_report(log_dir, report)
        except Exception:
            pass
        verifier_lib.write_reward_atomic(reward_path, reward, also_write_json=True)

    for name, info in sorted(report.get("checks", {}).items()):
        status = "PASS" if info["passed"] else "FAIL"
        print(f"[{status}] {name}" + ("" if info["passed"] else f": {info['errors']}"))
    if report.get("errors"):
        print("VERIFIER ERRORS:", report["errors"])
    print(f"FINAL REWARD: {reward}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
