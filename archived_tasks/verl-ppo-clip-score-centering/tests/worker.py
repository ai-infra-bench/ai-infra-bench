#!/usr/bin/env python3
"""Unprivileged observation-only worker for verl-ppo-clip-score-centering.

Runs as uid=65534 with candidate snapshot appended AFTER stdlib and root-owned
site-packages. Uses ONLY public/pre-existing verl interfaces + the public
loss_type="ppo_clip" / RolloutCorrectionConfig.bypass_ppo_clip_sc() contract —
NEVER imports any private helper introduced only by the oracle patch.

All pass/fail grading happens in the trusted root parent (grade.py).
"""

from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import traceback
from typing import Any

import torch
import torch.distributed as dist
from omegaconf import OmegaConf
from tensordict import TensorDict

import verl
from verl.trainer.config.algorithm import RolloutCorrectionConfig
from verl.trainer.ppo.core_algos import (
    compute_policy_loss_bypass_mode,
    compute_policy_loss_reinforce,
    compute_policy_loss_vanilla,
)
from verl.trainer.ppo.score_centering import (
    score_centering_logits_processor,
    score_centering_ppo_loss,
    topk_log_probs_from_logits,
)
from verl.trainer.utils.config import validate_config
from verl.utils.tensor import tensordict_utils as tu
from verl.utils.tensor.padding import left_right_2_no_padding, no_padding_2_padding
from verl.workers.config import ActorConfig, PolicyLossConfig
from verl.workers.engine.fsdp.utils.ulysses import set_ulysses_sequence_parallel_group
from verl.workers.utils.losses import ppo_loss


def _actor_config(rollout_correction: Any, strategy: str = "fsdp", **kwargs: Any) -> ActorConfig:
    loss_mode = kwargs.pop("loss_mode", "bypass_mode")
    config = ActorConfig(
        strategy=strategy,
        rollout_n=1,
        ppo_micro_batch_size_per_gpu=1,
        policy_loss=PolicyLossConfig(loss_mode=loss_mode, rollout_correction=rollout_correction),
        loss_agg_mode="token-mean",
        **kwargs,
    )
    config.global_batch_info.update(
        dp_size=1, batch_num_tokens=None, global_batch_size=None, loss_scale_factor=None
    )
    return config


def _single_token_packed_data(
    vocab: int,
    head_ids: torch.Tensor,
    head_log_probs: torch.Tensor,
    advantage: float,
    *,
    support_complete: bool | None = None,
) -> TensorDict:
    """Build a minimal packed (1-prompt, 1-response) batch where row 0 predicts response token 0."""
    k = head_ids.shape[-1]
    dummy_ids = torch.arange(k, dtype=torch.int32)
    dummy_lp = torch.full((k,), -math.log(k), dtype=torch.float32)
    full_ids = torch.stack([head_ids.to(torch.int32), dummy_ids], dim=0)
    full_lp = torch.stack([head_log_probs.to(torch.float32), dummy_lp], dim=0)

    data = TensorDict(
        {
            "prompts": torch.tensor([[0]], dtype=torch.long),
            "responses": torch.tensor([[1 % vocab]], dtype=torch.long),
            "input_ids": torch.tensor([[0, 1 % vocab]], dtype=torch.long),
            "attention_mask": torch.ones(1, 2, dtype=torch.long),
            "response_mask": torch.ones(1, 1, dtype=torch.long),
            "position_ids": torch.tensor([[0, 1]], dtype=torch.long),
            "advantages": torch.tensor([[advantage]], dtype=torch.float32),
        },
        batch_size=[1],
    )
    data = left_right_2_no_padding(data)
    cu = data["input_ids"].offsets()
    data["rollout_topk_ids"] = torch.nested.nested_tensor_from_jagged(full_ids, cu)
    data["rollout_topk_log_probs"] = torch.nested.nested_tensor_from_jagged(full_lp, cu)
    if support_complete is not None:
        receipt = torch.tensor([support_complete, False], dtype=torch.bool)
        data["rollout_support_complete"] = torch.nested.nested_tensor_from_jagged(receipt, cu)
    return data


def _build_packed_multi_seq(
    prompt_lens: list[int],
    response_lens: list[int],
    k: int,
    vocab: int,
    advantages: torch.Tensor,
    gen: torch.Generator,
    *,
    support_complete_rows: list[torch.Tensor] | None = None,
    head_ids_list: list[torch.Tensor] | None = None,
    head_lp_list: list[torch.Tensor] | None = None,
) -> TensorDict:
    max_p = max(prompt_lens)
    max_r = max(response_lens)
    bsz = len(prompt_lens)
    attn = torch.zeros(bsz, max_p + max_r, dtype=torch.long)
    for i, (p, r) in enumerate(zip(prompt_lens, response_lens, strict=True)):
        attn[i, max_p - p : max_p + r] = 1
    prompts = torch.randint(0, vocab, (bsz, max_p), generator=gen)
    responses = torch.randint(0, vocab, (bsz, max_r), generator=gen)
    data = TensorDict(
        {
            "prompts": prompts,
            "responses": responses,
            "input_ids": torch.cat([prompts, responses], dim=1),
            "attention_mask": attn,
            "response_mask": attn[:, max_p:],
            "position_ids": (attn.cumsum(-1) - 1).clamp_min(0),
            "advantages": advantages,
        },
        batch_size=[bsz],
    )
    data = left_right_2_no_padding(data)
    lengths = [p + r for p, r in zip(prompt_lens, response_lens, strict=True)]
    if head_ids_list is None or head_lp_list is None:
        head_ids_list = []
        head_lp_list = []
        for n in lengths:
            rows = torch.log_softmax(torch.randn(n, vocab, generator=gen) * 1.5, dim=-1)
            ids = torch.topk(rows, k=k, dim=-1).indices.to(torch.int32)
            lps = rows.gather(-1, ids.long())
            head_ids_list.append(ids)
            head_lp_list.append(lps)
    data["rollout_topk_ids"] = torch.nested.as_nested_tensor(head_ids_list, layout=torch.jagged)
    data["rollout_topk_log_probs"] = torch.nested.as_nested_tensor(head_lp_list, layout=torch.jagged)
    if support_complete_rows is not None:
        data["rollout_support_complete"] = torch.nested.as_nested_tensor(
            support_complete_rows, layout=torch.jagged
        )
    return data


def _target_fixed_mass(log_p: torch.Tensor, target_ratios: list[tuple[int, float]]) -> float:
    p = log_p.detach().exp()
    return sum(float(p[idx].item()) / ratio for idx, ratio in target_ratios)


def _make_log_q_with_exact_ratios(
    log_p: torch.Tensor,
    target_ratios: list[tuple[int, float]],
    gen: torch.Generator,
) -> torch.Tensor:
    """Construct valid normalized log_q where specified indices achieve exact target ratios p[i]/q[i]."""
    p = log_p.detach().exp()
    vocab = p.shape[0]
    fixed: dict[int, float] = {}
    fixed_mass = 0.0
    for idx, ratio in target_ratios:
        q_i = float(p[idx].item()) / ratio
        fixed[idx] = q_i
        fixed_mass += q_i
    assert fixed_mass < 0.95, f"fixed mass too large: {fixed_mass}"
    free_indices = [i for i in range(vocab) if i not in fixed]
    raw_free = torch.softmax(torch.randn(len(free_indices), generator=gen) * 0.5, dim=0)
    rem_mass = 1.0 - fixed_mass
    q = torch.empty(vocab, dtype=torch.float32)
    for idx, q_i in fixed.items():
        q[idx] = q_i
    for pos, idx in enumerate(free_indices):
        q[idx] = raw_free[pos] * rem_mass
    log_q = q.log()
    return log_q


def _eval_expected_grad(
    trainer_logits_1d: torch.Tensor,
    sampler_log_probs_1d: torch.Tensor,
    head_ids: torch.Tensor,
    head_log_probs: torch.Tensor,
    advantage: float,
    config: ActorConfig,
    *,
    support_complete: bool | None,
    in_support_mask: torch.Tensor | None = None,
) -> dict[str, float]:
    """Compute E_{y~q}[grad L] with and without score centering purely via public APIs."""
    vocab = trainer_logits_1d.shape[0]
    data = _single_token_packed_data(
        vocab, head_ids, head_log_probs, advantage, support_complete=support_complete
    )
    dummy_logits = torch.zeros(1, 1, vocab, dtype=torch.float32)

    def _run(centered: bool) -> tuple[torch.Tensor, torch.Tensor | None]:
        z = trainer_logits_1d.detach().clone().requires_grad_(True)
        student_logits = torch.cat([z.view(1, 1, vocab), dummy_logits], dim=1)
        log_p = topk_log_probs_from_logits(z.unsqueeze(0), torch.arange(vocab, dtype=torch.int32).unsqueeze(0)).squeeze(0)
        correction = None
        log_support_shift = torch.tensor(0.0)
        if centered:
            hook = score_centering_logits_processor(student_logits=student_logits, data=data, config=config)
            correction = hook["sc_correction"][0, 0]
            log_support_shift = hook["sc_log_support_mass"][0, 0]
        elif support_complete:
            # Even when uncentered in support mode, score the sampled token on the support distribution
            # so uncentered vs centered compare the exact same support-restricted policy gradient.
            assert in_support_mask is not None
            log_support_shift = log_p.masked_fill(~in_support_mask, float("-inf")).logsumexp(-1)

        eff_log_p = log_p - log_support_shift
        if in_support_mask is not None:
            mask = in_support_mask.view(vocab, 1)
            q_vec = torch.where(in_support_mask, sampler_log_probs_1d.exp(), torch.zeros(vocab))
            safe_old = torch.where(in_support_mask, sampler_log_probs_1d, torch.zeros(vocab))
            n_active = float(in_support_mask.sum().item())
        else:
            mask = torch.ones(vocab, 1, dtype=torch.bool)
            q_vec = sampler_log_probs_1d.exp()
            safe_old = sampler_log_probs_1d
            n_active = float(vocab)

        adv_col = (advantage * n_active * q_vec).view(vocab, 1)
        corr_col = correction.expand(vocab, 1) if correction is not None else None
        loss, _ = compute_policy_loss_bypass_mode(
            old_log_prob=safe_old.view(vocab, 1),
            log_prob=eff_log_p.view(vocab, 1),
            advantages=adv_col,
            response_mask=mask,
            loss_agg_mode="token-mean",
            config=config,
            sc_correction=corr_col,
        )
        grad = torch.autograd.grad(loss, z)[0]
        grad_sc = None
        if centered and correction is not None:
            z2 = trainer_logits_1d.detach().clone().requires_grad_(True)
            sl2 = torch.cat([z2.view(1, 1, vocab), dummy_logits], dim=1)
            hook2 = score_centering_logits_processor(student_logits=sl2, data=data, config=config)
            grad_sc = torch.autograd.grad(hook2["sc_correction"][0, 0], z2)[0]
        return grad.detach(), (grad_sc.detach() if grad_sc is not None else None)

    grad_uncentered, _ = _run(centered=False)
    grad_centered, grad_sc = _run(centered=True)

    # Independent autograd reference from compute_policy_loss_vanilla for grad_z(sc_correction).
    z_ref = trainer_logits_1d.detach().clone().requires_grad_(True)
    log_p_ref = topk_log_probs_from_logits(
        z_ref.unsqueeze(0), torch.arange(vocab, dtype=torch.int32).unsqueeze(0)
    ).squeeze(0)
    if support_complete and in_support_mask is not None:
        log_p_ref_eff = log_p_ref - log_p_ref.masked_fill(~in_support_mask, float("-inf")).logsumexp(-1)
        safe_old = torch.where(in_support_mask, sampler_log_probs_1d, torch.zeros(vocab))
        q_ref = torch.where(in_support_mask, sampler_log_probs_1d.exp(), torch.zeros(vocab))
        mask_ref = in_support_mask.view(vocab, 1)
    else:
        log_p_ref_eff = log_p_ref
        safe_old = sampler_log_probs_1d
        q_ref = sampler_log_probs_1d.exp()
        mask_ref = torch.ones(vocab, 1, dtype=torch.bool)
    lp_leaf = log_p_ref_eff.detach().clone().requires_grad_(True)
    vloss, _ = compute_policy_loss_vanilla(
        old_log_prob=safe_old.view(vocab, 1),
        log_prob=lp_leaf.view(vocab, 1),
        advantages=torch.full((vocab, 1), advantage),
        response_mask=mask_ref,
        loss_agg_mode="token-mean",
        config=config,
    )
    n_active = float(mask_ref.sum().item())
    w_vanilla = -torch.autograd.grad(vloss, lp_leaf)[0] * n_active / advantage
    if in_support_mask is not None:
        w_vanilla = torch.where(in_support_mask, w_vanilla, torch.zeros_like(w_vanilla))
    ref_sc_scalar = ((q_ref * w_vanilla).detach() * log_p_ref_eff).sum()
    grad_sc_ref = torch.autograd.grad(ref_sc_scalar, z_ref)[0].detach()

    return {
        "uncentered_max_abs": float(grad_uncentered.abs().max().item()),
        "centered_max_abs": float(grad_centered.abs().max().item()),
        "grad_sc_vs_ref_max_abs": float((grad_sc - grad_sc_ref).abs().max().item()) if grad_sc is not None else float("nan"),
        "grad_centered_finite": bool(torch.isfinite(grad_centered).all().item()),
    }


def scenario_p1_drift_cancellation(challenge: dict[str, Any]) -> dict[str, Any]:
    seed = int(challenge["seed_int"])
    gen = torch.Generator().manual_seed(seed + 101)
    clip_low = float(challenge["clip_low"])
    clip_high = float(challenge["clip_high"])
    clip_c = float(challenge["clip_c"])
    clip_sym = float(challenge["clip_sym"])
    adv_pos = float(challenge["adv_pos"])
    adv_neg = float(challenge["adv_neg"])

    rc_cfg = RolloutCorrectionConfig(
        bypass_mode=True, loss_type="ppo_clip", rollout_is=None, rollout_rs=None, score_centering=True
    )
    cfg_asym = _actor_config(
        rc_cfg,
        clip_ratio=clip_sym,
        clip_ratio_low=clip_low,
        clip_ratio_high=clip_high,
        clip_ratio_c=clip_c,
    )

    trials: dict[str, dict[str, float]] = {}

    # 1a. Full-vocab complete support with asymmetric tokens straddling every clip boundary.
    vocab = 8
    logits = torch.randn(vocab, generator=gen) * 0.6
    log_p = torch.log_softmax(logits, dim=-1)
    # Place tokens in:
    # - idx 0: (1 - clip_high, 1 - clip_low) -> clipped for A<0, kept for A>0; discriminates low vs high
    # - idx 1: (1 + clip_low, 1 + clip_high) -> kept for A>0, kept for A<0; discriminates low vs high
    # - idx 2: (1 + clip_high + 0.3, clip_c - 0.3) -> clipped for A>0, kept for A<0
    # - idx 3: > clip_c -> clipped for BOTH A>0 and A<0 (dual clip)
    # - idx 4: < 1 - clip_high -> clipped for A<0, kept for A>0
    r_mid_low = 1.0 - 0.5 * (clip_low + clip_high)
    r_mid_high = 1.0 + 0.5 * (clip_low + clip_high)
    r_between = min(clip_c - 0.35, 1.0 + clip_high + 0.45)
    r_above_c = clip_c + 0.8
    r_very_low = max(0.35, 1.0 - clip_high - 0.15)
    target_1ab = [(0, r_mid_low), (1, r_mid_high), (2, r_between), (3, r_above_c), (4, r_very_low)]
    for _ in range(64):
        logits = torch.randn(vocab, generator=gen) * 0.35
        log_p = torch.log_softmax(logits, dim=-1)
        log_p_supp_sub = torch.log_softmax(logits[:6], dim=-1)
        if _target_fixed_mass(log_p, target_1ab) < 0.85 and _target_fixed_mass(log_p_supp_sub, target_1ab) < 0.85:
            break
    log_q = _make_log_q_with_exact_ratios(log_p, target_1ab, gen)
    all_ids = torch.arange(vocab, dtype=torch.int32)
    for tag, adv in (("full_pos", adv_pos), ("full_neg", adv_neg)):
        trials[tag] = _eval_expected_grad(
            logits, log_q, all_ids, log_q, adv, cfg_asym, support_complete=True, in_support_mask=torch.ones(vocab, dtype=torch.bool)
        )

    # 1b. Partial truncated support (top-p style with -inf outside support, support_complete=True).
    in_supp = torch.tensor([True, True, True, True, True, True, False, False], dtype=torch.bool)
    log_q_supp_sub = _make_log_q_with_exact_ratios(log_p_supp_sub, target_1ab, gen)
    log_q_supp = torch.full((vocab,), float("-inf"), dtype=torch.float32)
    log_q_supp[:6] = log_q_supp_sub
    for tag, adv in (("partial_support_pos", adv_pos), ("partial_support_neg", adv_neg)):
        trials[tag] = _eval_expected_grad(
            logits,
            log_q_supp,
            all_ids,
            log_q_supp,
            adv,
            cfg_asym,
            support_complete=True,
            in_support_mask=in_supp,
        )

    # 1c. 1-token-tail trainer-tail proxy (support_complete=None, k = vocab - 1).
    # Tail token 0 has ratio in (1 + clip_high, clip_c) -> clipped for A>0, unclipped for A<0.
    vocab_t = 6
    target_1c = [(0, r_between), (1, r_mid_low), (2, r_mid_high), (3, r_above_c)]
    for _ in range(64):
        logits_t1 = torch.randn(vocab_t, generator=gen) * 0.35
        logits_t1[0] = logits_t1.max() + 0.2  # ensure substantial tail probability mass
        log_p_t1 = torch.log_softmax(logits_t1, dim=-1)
        if _target_fixed_mass(log_p_t1, target_1c) < 0.85:
            break
    log_q_t1 = _make_log_q_with_exact_ratios(log_p_t1, target_1c, gen)
    head_ids_t1 = torch.arange(1, vocab_t, dtype=torch.int32)
    for tag, adv in (("tail_between_pos", adv_pos), ("tail_between_neg", adv_neg)):
        trials[tag] = _eval_expected_grad(
            logits_t1,
            log_q_t1,
            head_ids_t1,
            log_q_t1[1:],
            adv,
            cfg_asym,
            support_complete=None,
        )

    # 1d. 1-token-tail where tail token 0 has ratio < 1 - clip_low -> unclipped for A>0, clipped for A<0.
    target_1d = [(0, r_very_low), (1, r_between), (2, r_above_c)]
    for _ in range(64):
        logits_t2 = torch.randn(vocab_t, generator=gen) * 0.35
        logits_t2[0] = logits_t2.min() - 0.1
        log_p_t2 = torch.log_softmax(logits_t2, dim=-1)
        if _target_fixed_mass(log_p_t2, target_1d) < 0.85:
            break
    log_q_t2 = _make_log_q_with_exact_ratios(log_p_t2, target_1d, gen)
    for tag, adv in (("tail_low_pos", adv_pos), ("tail_low_neg", adv_neg)):
        trials[tag] = _eval_expected_grad(
            logits_t2,
            log_q_t2,
            head_ids_t1,
            log_q_t2[1:],
            adv,
            cfg_asym,
            support_complete=None,
        )

    # 1e. Fallback when clip_ratio_low=None and clip_ratio_high=None must match explicit clip_ratio.
    cfg_unset = _actor_config(rc_cfg, clip_ratio=clip_sym, clip_ratio_low=None, clip_ratio_high=None, clip_ratio_c=clip_c)
    cfg_explicit = _actor_config(rc_cfg, clip_ratio=0.1, clip_ratio_low=clip_sym, clip_ratio_high=clip_sym, clip_ratio_c=clip_c)
    data_fb = _single_token_packed_data(vocab, all_ids, log_q, adv_pos, support_complete=True)
    sl_fb = torch.cat([logits.view(1, 1, vocab), torch.zeros(1, 1, vocab)], dim=1)
    out_unset = score_centering_logits_processor(student_logits=sl_fb, data=data_fb, config=cfg_unset)
    out_explicit = score_centering_logits_processor(student_logits=sl_fb, data=data_fb, config=cfg_explicit)
    fallback_diff = float((out_unset["sc_correction"] - out_explicit["sc_correction"]).abs().max().item())

    return {"trials": trials, "fallback_diff": fallback_diff}


def scenario_p2_boundary_fidelity(challenge: dict[str, Any]) -> dict[str, Any]:
    seed = int(challenge["seed_int"])
    gen = torch.Generator().manual_seed(seed + 202)
    rc_cfg = RolloutCorrectionConfig(
        bypass_mode=True, loss_type="ppo_clip", rollout_is=None, rollout_rs=None, score_centering=True
    )

    # 2a. Exact dual-clip tie: ratio[0] == clip_ratio_c bitwise in float32.
    vocab = 6
    all_ids = torch.arange(vocab, dtype=torch.int32)
    all_true = torch.ones(vocab, dtype=torch.bool)
    logits_tie = torch.randn(vocab, generator=gen) * 0.4
    logits_tie[0] = logits_tie.max() + 0.8  # p[0] ~ 0.35
    head_lp_tie = topk_log_probs_from_logits(logits_tie.unsqueeze(0), all_ids.unsqueeze(0)).squeeze(0)
    eff_lp_tie = head_lp_tie - head_lp_tie.logsumexp(-1)
    log_r_tie = float(challenge["tie_log_ratio"])
    log_q0 = float(eff_lp_tie[0].item()) - log_r_tie
    q0 = math.exp(log_q0)
    rem_probs = torch.softmax(torch.randn(vocab - 1, generator=gen) * 0.25, dim=0) * (1.0 - q0)
    log_q_tie = torch.empty(vocab, dtype=torch.float32)
    log_q_tie[0] = log_q0
    log_q_tie[1:] = rem_probs.log()
    # Compute clip_ratio_c from the EXACT float32 log difference so ratio[0] == clip_ratio_c holds bitwise.
    exact_clip_c = float((eff_lp_tie[0] - log_q_tie[0]).exp().item())
    cfg_tie = _actor_config(rc_cfg, clip_ratio_low=0.2, clip_ratio_high=0.2, clip_ratio_c=exact_clip_c)
    tie_neg = _eval_expected_grad(
        logits_tie, log_q_tie, all_ids, log_q_tie, -1.25, cfg_tie, support_complete=True, in_support_mask=all_true
    )
    tie_pos = _eval_expected_grad(
        logits_tie, log_q_tie, all_ids, log_q_tie, 1.25, cfg_tie, support_complete=True, in_support_mask=all_true
    )

    # 2b. Extreme log-ratio > +20 (clamped) alongside near-boundary unclamped log-ratio (~18.5 < 20).
    # Token 0 (> +20) must be zeroed by clamp while token 1 (~18.5) must remain active, ensuring
    # both the upper clamp is enforced AND candidates do not over-clamp below 20.
    logits_ext = torch.randn(vocab, generator=gen) * 0.3
    logits_ext[0] = logits_ext.max() + 0.7  # p[0] ~ 0.30
    logits_ext[1] = logits_ext[0] - 0.1     # p[1] ~ 0.27
    head_lp_ext = topk_log_probs_from_logits(logits_ext.unsqueeze(0), all_ids.unsqueeze(0)).squeeze(0)
    eff_lp_ext = head_lp_ext - head_lp_ext.logsumexp(-1)
    extreme_lr = float(challenge["extreme_log_ratio"])      # > 20.5
    unclamped_lr = float(challenge["unclamped_log_ratio"])  # in (18.2, 19.1)
    log_q0_ext = float(eff_lp_ext[0].item()) - extreme_lr
    log_q1_unc = float(eff_lp_ext[1].item()) - unclamped_lr
    q01_mass = math.exp(log_q0_ext) + math.exp(log_q1_unc)
    rem_ext = torch.softmax(torch.randn(vocab - 2, generator=gen) * 0.25, dim=0) * (1.0 - q01_mass)
    log_q_ext = torch.empty(vocab, dtype=torch.float32)
    log_q_ext[0] = log_q0_ext
    log_q_ext[1] = log_q1_unc
    log_q_ext[2:] = rem_ext.log()
    cfg_wide = _actor_config(rc_cfg, clip_ratio_low=1.0, clip_ratio_high=1e10, clip_ratio_c=1e10)
    clamp_pos = _eval_expected_grad(
        logits_ext, log_q_ext, all_ids, log_q_ext, 1.0, cfg_wide, support_complete=True, in_support_mask=all_true
    )
    clamp_neg = _eval_expected_grad(
        logits_ext, log_q_ext, all_ids, log_q_ext, -1.0, cfg_wide, support_complete=True, in_support_mask=all_true
    )

    return {
        "tie_neg": tie_neg,
        "tie_pos": tie_pos,
        "clamp_pos": clamp_pos,
        "clamp_neg": clamp_neg,
    }


def scenario_p3_unbiasedness_isolation_metrics(challenge: dict[str, Any]) -> dict[str, Any]:
    seed = int(challenge["seed_int"])
    gen = torch.Generator().manual_seed(seed + 303)
    vocab, k = 11, 5
    prompt_lens, response_lens = [2, 3], [2, 3]
    max_p, max_r = max(prompt_lens), max(response_lens)
    attn = torch.zeros(2, max_p + max_r, dtype=torch.long)
    for i, (p, r) in enumerate(zip(prompt_lens, response_lens, strict=True)):
        attn[i, max_p - p : max_p + r] = 1
    prompts = torch.randint(0, vocab, (2, max_p), generator=gen)
    responses = torch.randint(0, vocab, (2, max_r), generator=gen)
    advantages = torch.tensor([[1.3, -0.9, 0.4], [-1.7, 0.8, -0.6]], dtype=torch.float32)
    data = TensorDict(
        {
            "prompts": prompts,
            "responses": responses,
            "input_ids": torch.cat([prompts, responses], dim=1),
            "attention_mask": attn,
            "response_mask": attn[:, max_p:],
            "position_ids": (attn.cumsum(-1) - 1).clamp_min(0),
            "advantages": advantages,
        },
        batch_size=[2],
    )
    tu.assign_non_tensor(data, dp_size=1, batch_num_tokens=int(attn[:, max_p:].sum()), global_batch_size=2)
    data = left_right_2_no_padding(data)
    cu = data["input_ids"].offsets()
    nnz = int(cu[-1])
    logits = torch.randn(nnz, vocab, generator=gen)
    next_ids = torch.roll(data["input_ids"].values(), shifts=-1)
    log_probs = torch.log_softmax(logits, dim=-1).gather(-1, next_ids.unsqueeze(-1)).squeeze(-1)
    old_lp_nested = torch.nested.nested_tensor_from_jagged(log_probs.detach(), cu)
    data["old_log_probs"] = no_padding_2_padding(old_lp_nested, data)
    topk_ids = torch.topk(logits, k=k, dim=-1).indices.to(torch.int32)
    data["rollout_topk_ids"] = torch.nested.nested_tensor_from_jagged(topk_ids, cu)
    data["rollout_topk_log_probs"] = torch.nested.nested_tensor_from_jagged(
        topk_log_probs_from_logits(logits, topk_ids).detach(), cu
    )

    def _run_on_policy(sc: bool) -> tuple[torch.Tensor, torch.Tensor, dict[str, Any]]:
        rc = RolloutCorrectionConfig(
            bypass_mode=True, loss_type="ppo_clip", rollout_is=None, rollout_rs=None, score_centering=sc
        )
        cfg = _actor_config(rc, clip_ratio_low=0.18, clip_ratio_high=0.31, clip_ratio_c=4.0)
        z = logits.clone().requires_grad_(True)
        lp = torch.log_softmax(z, dim=-1).gather(-1, next_ids.unsqueeze(-1)).squeeze(-1)
        model_out = {"log_probs": torch.nested.nested_tensor_from_jagged(lp, cu)}
        if sc:
            hook = score_centering_ppo_loss(cfg, student_logits=z.unsqueeze(0), data=data)
            model_out.update(
                {key: torch.nested.nested_tensor_from_jagged(val.squeeze(0), cu) for key, val in hook.items()}
            )
        loss, metrics = score_centering_ppo_loss(cfg, model_output=model_out, data=data)
        loss.backward()
        return loss.detach(), z.grad.detach(), metrics

    loss_plain, grad_plain, _ = _run_on_policy(False)
    loss_sc, grad_sc, metrics_sc = _run_on_policy(True)

    # Off-policy metric + additive loss verification via ppo_loss.
    full_lp = [-torch.rand(4, generator=gen), -torch.rand(6, generator=gen)]
    full_sc = [torch.randn(4, generator=gen), torch.randn(6, generator=gen)]
    data_off = data.clone()
    resp_lp = no_padding_2_padding(torch.nested.as_nested_tensor(full_lp, layout=torch.jagged), data_off)
    resp_sc = no_padding_2_padding(torch.nested.as_nested_tensor(full_sc, layout=torch.jagged), data_off)
    log_ratio_small = 0.04
    data_off["old_log_probs"] = resp_lp - log_ratio_small
    rc_off = RolloutCorrectionConfig(
        bypass_mode=True, loss_type="ppo_clip", rollout_is=None, rollout_rs=None, score_centering=True
    )
    cfg_off = _actor_config(rc_off)
    model_out_off = {
        "log_probs": torch.nested.as_nested_tensor(full_lp, layout=torch.jagged),
        "sc_correction": torch.nested.as_nested_tensor(full_sc, layout=torch.jagged),
    }
    loss_off, metrics_off = ppo_loss(cfg_off, model_out_off, data_off)
    mask = attn[:, max_p:].bool()
    expected_off_loss = (-advantages * math.exp(log_ratio_small) + advantages * resp_sc)[mask].mean()
    expected_off_metric = resp_sc[mask].mean().item()

    # Decoupled vanilla isolation: compute_policy_loss_vanilla must reject sc_correction.
    vanilla_rejected_sc = False
    vanilla_exc_type = None
    try:
        compute_policy_loss_vanilla(
            torch.zeros(1, 2),
            torch.zeros(1, 2),
            torch.ones(1, 2),
            torch.ones(1, 2, dtype=torch.bool),
            "token-mean",
            cfg_off,
            sc_correction=torch.zeros(1, 2),
        )
    except TypeError as exc:
        vanilla_rejected_sc = "sc_correction" in str(exc)
        vanilla_exc_type = type(exc).__name__
    except Exception as exc:
        vanilla_exc_type = f"{type(exc).__name__}: {exc}"

    # Decoupled vanilla normal execution still untouched.
    cfg_decoupled = _actor_config(
        RolloutCorrectionConfig.disabled(),
        loss_mode="vanilla",
    )
    z_dec = torch.randn(2, 3, requires_grad=True, generator=gen)
    old_dec = z_dec.detach() - 0.1
    loss_dec, metrics_dec = compute_policy_loss_vanilla(
        old_dec, z_dec, advantages, mask, "token-mean", cfg_decoupled
    )
    grad_dec = torch.autograd.grad(loss_dec, z_dec)[0]

    return {
        "on_policy_loss_diff": float((loss_sc - loss_plain).abs().item()),
        "on_policy_grad_diff": float((grad_sc - grad_plain).abs().max().item()),
        "on_policy_sc_metric": float(metrics_sc["actor/sc_correction"].aggregate()),
        "on_policy_has_ppo_metrics": all(
            key in metrics_sc for key in ("actor/pg_clipfrac", "actor/ppo_kl", "actor/pg_clipfrac_lower")
        ),
        "off_policy_loss_diff": float((loss_off - expected_off_loss).abs().item()),
        "off_policy_metric_diff": abs(float(metrics_off["actor/sc_correction"].aggregate()) - expected_off_metric),
        "off_policy_has_ppo_metrics": all(
            key in metrics_off for key in ("actor/pg_clipfrac", "actor/ppo_kl", "actor/pg_clipfrac_lower")
        ),
        "vanilla_rejected_sc": vanilla_rejected_sc,
        "vanilla_exc_type": vanilla_exc_type,
        "decoupled_finite": bool(torch.isfinite(loss_dec).item() and torch.isfinite(grad_dec).all().item()),
        "decoupled_has_no_sc_metric": "actor/sc_correction" not in metrics_dec,
    }


def _run_sp_child(args: argparse.Namespace) -> None:
    dist.init_process_group(
        backend="gloo",
        init_method=f"file://{args.sp_rdzv}",
        rank=args.sp_rank,
        world_size=args.sp_world,
    )
    try:
        set_ulysses_sequence_parallel_group(dist.group.WORLD)
        payload = torch.load(args.sp_payload, weights_only=False)
        data = _build_packed_multi_seq(
            payload["prompt_lens"],
            payload["response_lens"],
            payload["k"],
            payload["vocab"],
            payload["advantages"],
            torch.Generator().manual_seed(0),
            head_ids_list=payload["head_ids_list"],
            head_lp_list=payload["head_lp_list"],
        )
        rc = RolloutCorrectionConfig(
            bypass_mode=True, loss_type="ppo_clip", rollout_is=None, rollout_rs=None, score_centering=True
        )
        cfg = _actor_config(
            rc,
            clip_ratio_low=payload["clip_low"],
            clip_ratio_high=payload["clip_high"],
            clip_ratio_c=payload["clip_c"],
        )
        results = {}
        for mode_name, bucket, full_logits in payload["cases"]:
            total_len = full_logits.shape[1]
            part = total_len // args.sp_world
            local_logits = full_logits[:, args.sp_rank * part : (args.sp_rank + 1) * part].clone().requires_grad_(True)
            out = score_centering_logits_processor(
                student_logits=local_logits,
                data=data,
                config=cfg,
                pad_to_length_bucket=bucket,
            )
            grad_w = payload["grad_weights"][mode_name][:, args.sp_rank * part : (args.sp_rank + 1) * part]
            (out["sc_correction"] * grad_w).sum().backward()
            results[mode_name] = {
                "sc_correction": out["sc_correction"].detach().cpu(),
                "sc_sampler_head_mass": out["sc_sampler_head_mass"].detach().cpu(),
                "sc_train_head_mass": out["sc_train_head_mass"].detach().cpu(),
                "grad": local_logits.grad.detach().cpu(),
            }
        torch.save(results, args.sp_out)
    finally:
        set_ulysses_sequence_parallel_group(None)
        dist.destroy_process_group()


def scenario_p4_packed_padding_ulysses(challenge: dict[str, Any]) -> dict[str, Any]:
    seed = int(challenge["seed_int"])
    gen = torch.Generator().manual_seed(seed + 404)
    prompt_lens = list(challenge["packed_prompt_lens"])
    response_lens = list(challenge["packed_response_lens"])
    vocab = 19
    k = 6
    max_r = max(response_lens)
    bsz = len(prompt_lens)
    # Mixed positive and negative advantages across every sequence.
    advantages = torch.zeros(bsz, max_r, dtype=torch.float32)
    for i, rlen in enumerate(response_lens):
        for r in range(rlen):
            sign = 1.0 if ((i + r + seed) % 2 == 0) else -1.0
            advantages[i, r] = sign * (0.4 + 0.3 * ((i * 3 + r) % 4))

    clip_low = float(challenge["clip_low"])
    clip_high = float(challenge["clip_high"])
    clip_c = float(challenge["clip_c"])

    lengths = [p + r for p, r in zip(prompt_lens, response_lens, strict=True)]
    total_nnz = sum(lengths)
    # Build explicit head_ids / head_lps so we can also serialize them to SP child processes cleanly.
    head_ids_list = []
    head_lp_list = []
    for n in lengths:
        rows = torch.log_softmax(torch.randn(n, vocab, generator=gen) * 1.4, dim=-1)
        ids = torch.topk(rows, k=k, dim=-1).indices.to(torch.int32)
        lps = rows.gather(-1, ids.long())
        head_ids_list.append(ids)
        head_lp_list.append(lps)

    data = _build_packed_multi_seq(
        prompt_lens, response_lens, k, vocab, advantages, gen,
        head_ids_list=head_ids_list, head_lp_list=head_lp_list,
    )
    rc = RolloutCorrectionConfig(
        bypass_mode=True, loss_type="ppo_clip", rollout_is=None, rollout_rs=None, score_centering=True
    )
    cfg = _actor_config(rc, clip_ratio_low=clip_low, clip_ratio_high=clip_high, clip_ratio_c=clip_c)

    # Eager packed call.
    logits_eager = torch.randn(1, total_nnz, vocab, generator=gen, requires_grad=True)
    out_eager = score_centering_logits_processor(student_logits=logits_eager, data=data, config=cfg)
    grad_w = torch.randn(1, total_nnz, generator=gen)
    (out_eager["sc_correction"] * grad_w).sum().backward()
    grad_eager = logits_eager.grad.detach().clone()

    # Precomputed topk (fused kernel) packed call.
    logits_fused = logits_eager.detach().clone().requires_grad_(True)
    precomp = topk_log_probs_from_logits(logits_fused.squeeze(0), data["rollout_topk_ids"].values()).unsqueeze(0)
    out_fused = score_centering_logits_processor(
        student_logits=None, student_topk_log_probs=precomp, data=data, config=cfg
    )
    (out_fused["sc_correction"] * grad_w).sum().backward()
    grad_fused = logits_fused.grad.detach().clone()

    # Flipped advantages must change response rows.
    data_flip = _build_packed_multi_seq(
        prompt_lens, response_lens, k, vocab, -advantages, gen,
        head_ids_list=head_ids_list, head_lp_list=head_lp_list,
    )
    out_flip = score_centering_logits_processor(student_logits=logits_eager.detach(), data=data_flip, config=cfg)

    # Compare every packed response row against an independent 1-seq dense reference!
    flat_ids = data["rollout_topk_ids"].values()
    flat_lps = data["rollout_topk_log_probs"].values()
    max_row_val_diff = 0.0
    max_row_grad_diff = 0.0
    min_flip_diff = float("inf")
    offset = 0
    for i, (p, r) in enumerate(zip(prompt_lens, response_lens, strict=True)):
        for tok_r in range(r):
            row_idx = offset + p - 1 + tok_r
            adv_val = float(advantages[i, tok_r].item())
            ref_data = _single_token_packed_data(
                vocab, flat_ids[row_idx], flat_lps[row_idx], adv_val, support_complete=None
            )
            z_single = logits_eager.detach()[0, row_idx].clone().requires_grad_(True)
            sl_single = torch.cat([z_single.view(1, 1, vocab), torch.zeros(1, 1, vocab)], dim=1)
            ref_out = score_centering_logits_processor(student_logits=sl_single, data=ref_data, config=cfg)
            (ref_out["sc_correction"][0, 0] * grad_w[0, row_idx]).backward()
            val_diff = float((out_eager["sc_correction"][0, row_idx] - ref_out["sc_correction"][0, 0]).abs().item())
            g_diff = float((grad_eager[0, row_idx] - z_single.grad).abs().max().item())
            f_diff = float((out_eager["sc_correction"][0, row_idx] - out_flip["sc_correction"][0, row_idx]).abs().item())
            max_row_val_diff = max(max_row_val_diff, val_diff)
            max_row_grad_diff = max(max_row_grad_diff, g_diff)
            min_flip_diff = min(min_flip_diff, f_diff)
        offset += p + r

    # Static length-bucket padding (bucket > total_nnz, even).
    bucket = total_nnz + (4 if total_nnz % 2 == 0 else 5)
    pad_logits = torch.cat([logits_eager.detach(), torch.randn(1, bucket - total_nnz, vocab, generator=gen)], dim=1)
    pad_logits_req = pad_logits.clone().requires_grad_(True)
    out_bucket = score_centering_logits_processor(
        student_logits=pad_logits_req, data=data, config=cfg, pad_to_length_bucket=bucket
    )
    bucket_val_diff = float((out_bucket["sc_correction"][:, :total_nnz] - out_eager["sc_correction"]).abs().max().item())
    bucket_finite = bool(torch.isfinite(out_bucket["sc_correction"]).all().item())
    bucket_shape_ok = list(out_bucket["sc_correction"].shape) == [1, bucket]

    # Real 2-rank CPU gloo Ulysses SP slicing parity (both with bucket padding and without bucket padding).
    sp_world = 2
    sp_len_nobucket = total_nnz + ((-total_nnz) % sp_world)
    nobucket_logits = torch.cat(
        [logits_eager.detach(), torch.randn(1, sp_len_nobucket - total_nnz, vocab, generator=gen)], dim=1
    )
    gw_bucket = torch.cat([grad_w, torch.zeros(1, bucket - total_nnz)], dim=1)
    gw_nobucket = torch.cat([grad_w, torch.zeros(1, sp_len_nobucket - total_nnz)], dim=1)

    snapshot_dir = str(Path(verl.__file__).resolve().parents[1])
    worker_path = str(Path(__file__).resolve())
    child_bootstrap = (
        "import runpy, sys\n"
        "worker_script, snapshot_dir = sys.argv[1], sys.argv[2]\n"
        "sys.path.append(snapshot_dir)\n"
        "sys.argv = [worker_script, *sys.argv[3:]]\n"
        "runpy.run_path(worker_script, run_name='__main__')\n"
    )

    with tempfile.TemporaryDirectory(prefix="sp-gloo-") as tmp_dir:
        tmp = Path(tmp_dir)
        rdzv = tmp / "rdzv"
        payload_path = tmp / "payload.pt"
        torch.save(
            {
                "prompt_lens": prompt_lens,
                "response_lens": response_lens,
                "k": k,
                "vocab": vocab,
                "advantages": advantages,
                "head_ids_list": head_ids_list,
                "head_lp_list": head_lp_list,
                "clip_low": clip_low,
                "clip_high": clip_high,
                "clip_c": clip_c,
                "cases": [
                    ("bucket", bucket, pad_logits),
                    ("nobucket", None, nobucket_logits),
                ],
                "grad_weights": {
                    "bucket": gw_bucket,
                    "nobucket": gw_nobucket,
                },
            },
            payload_path,
        )
        child_env = dict(os.environ)
        child_env["GLOO_SOCKET_IFNAME"] = "lo"
        child_env["MASTER_ADDR"] = "127.0.0.1"
        procs = []
        for rank in range(sp_world):
            out_pt = tmp / f"rank{rank}.pt"
            cmd = [
                sys.executable,
                "-I",
                "-c",
                child_bootstrap,
                worker_path,
                snapshot_dir,
                "--sp-child",
                "--sp-rank",
                str(rank),
                "--sp-world",
                str(sp_world),
                "--sp-rdzv",
                str(rdzv),
                "--sp-payload",
                str(payload_path),
                "--sp-out",
                str(out_pt),
            ]
            procs.append(
                subprocess.Popen(cmd, env=child_env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
            )
        for rank, proc in enumerate(procs):
            stdout, stderr = proc.communicate(timeout=120)
            if proc.returncode != 0:
                raise RuntimeError(f"SP child rank {rank} failed rc={proc.returncode}: {stderr[-800:]}")
        rank_outs = [torch.load(tmp / f"rank{r}.pt", weights_only=False) for r in range(sp_world)]

    sp_metrics: dict[str, dict[str, Any]] = {}
    for mode_name in ("bucket", "nobucket"):
        cat_sc = torch.cat([r[mode_name]["sc_correction"] for r in rank_outs], dim=1)
        cat_grad = torch.cat([r[mode_name]["grad"] for r in rank_outs], dim=1)
        sp_metrics[mode_name] = {
            "val_diff": float((cat_sc[:, :total_nnz] - out_eager["sc_correction"]).abs().max().item()),
            "grad_diff": float((cat_grad[:, :total_nnz] - grad_eager).abs().max().item()),
            "finite": bool(torch.isfinite(cat_sc).all().item() and torch.isfinite(cat_grad).all().item()),
        }

    return {
        "max_row_val_diff": max_row_val_diff,
        "max_row_grad_diff": max_row_grad_diff,
        "min_flip_diff": min_flip_diff,
        "fused_val_diff": float((out_fused["sc_correction"] - out_eager["sc_correction"]).abs().max().item()),
        "fused_grad_diff": float((grad_fused - grad_eager).abs().max().item()),
        "bucket_val_diff": bucket_val_diff,
        "bucket_finite": bucket_finite,
        "bucket_shape_ok": bucket_shape_ok,
        "sp_metrics": sp_metrics,
    }


def _trainer_dict_config(
    algorithm_rc: dict[str, Any] | None = None,
    actor_rc: dict[str, Any] | None = None,
    *,
    loss_mode: str = "bypass_mode",
    actor_strategy: str = "fsdp",
) -> Any:
    base_rc = {
        "bypass_mode": True,
        "loss_type": "ppo_clip",
        "rollout_is": None,
        "rollout_is_threshold": 2.0,
        "rollout_rs": None,
        "rollout_rs_threshold": None,
        "rollout_is_batch_normalize": False,
        "score_centering": True,
    }
    alg = {**base_rc, **(algorithm_rc or {})}
    act = {**base_rc, **(actor_rc or {})}
    cfg = {
        "trainer": {"n_gpus_per_node": 1, "nnodes": 1},
        "data": {"train_batch_size": 8},
        "algorithm": {"rollout_correction": alg, "use_kl_in_reward": False},
        "actor_rollout_ref": {
            "model": {"lora": {"rank": 0}},
            "actor": {
                "_target_": "verl.workers.config.ActorConfig",
                "strategy": actor_strategy,
                "rollout_n": 1,
                "use_dynamic_bsz": True,
                "use_kl_loss": False,
                "policy_loss": {
                    "loss_mode": loss_mode,
                    "rollout_correction": act,
                },
            },
            "rollout": {
                "name": "vllm",
                "topk_log_probs": 64,
                "temperature": 1.0,
                "val_kwargs": {"do_sample": False},
            },
        },
        "distillation": {"enabled": False},
    }
    return OmegaConf.create(cfg)


def scenario_p5_config_validation(_challenge: dict[str, Any]) -> dict[str, Any]:
    obs: dict[str, Any] = {}

    # 5a. Preset bypass_ppo_clip_sc().
    has_preset = hasattr(RolloutCorrectionConfig, "bypass_ppo_clip_sc")
    obs["has_preset"] = has_preset
    if has_preset:
        p = RolloutCorrectionConfig.bypass_ppo_clip_sc()
        obs["preset_fields"] = {
            "score_centering": p.score_centering,
            "bypass_mode": p.bypass_mode,
            "loss_type": p.loss_type,
            "rollout_is": p.rollout_is,
            "rollout_rs": p.rollout_rs,
            "rollout_is_batch_normalize": p.rollout_is_batch_normalize,
        }

    # 5b. Direct valid dataclass construction.
    direct_valid = False
    try:
        cfg = RolloutCorrectionConfig(
            bypass_mode=True, loss_type="ppo_clip", rollout_is=None, rollout_rs=None, score_centering=True
        )
        direct_valid = bool(cfg.score_centering and cfg.bypass_mode and cfg.loss_type == "ppo_clip")
    except Exception as exc:
        obs["direct_valid_err"] = f"{type(exc).__name__}: {exc}"
    obs["direct_valid"] = direct_valid

    # 5c. YAML default compatibility.
    yaml_path = Path(verl.__file__).resolve().parent / "trainer" / "config" / "algorithm" / "rollout_correction.yaml"
    yaml_ok = False
    try:
        yaml_cfg = OmegaConf.load(yaml_path)
        merged = OmegaConf.merge(yaml_cfg, {"bypass_mode": True, "score_centering": True})
        rc_from_yaml = RolloutCorrectionConfig(**OmegaConf.to_container(merged))
        yaml_ok = bool(
            rc_from_yaml.score_centering
            and rc_from_yaml.bypass_mode
            and rc_from_yaml.loss_type == "ppo_clip"
            and rc_from_yaml.rollout_is is None
            and rc_from_yaml.rollout_rs is None
        )
    except Exception as exc:
        obs["yaml_err"] = f"{type(exc).__name__}: {exc}"
    obs["yaml_ok"] = yaml_ok

    # 5d. Invalid dataclass configurations must all raise ValueError.
    invalid_dc_cases = {
        "decoupled_ppo_clip": dict(bypass_mode=False, loss_type="ppo_clip", rollout_is=None),
        "decoupled_reinforce": dict(bypass_mode=False, loss_type="reinforce", rollout_is=None),
        "ppo_clip_with_rs": dict(bypass_mode=True, loss_type="ppo_clip", rollout_is=None, rollout_rs="token_k1"),
        "reinforce_with_rs": dict(bypass_mode=True, loss_type="reinforce", rollout_is=None, rollout_rs="token_k1"),
        "reinforce_token_with_seq_rs": dict(
            bypass_mode=True, loss_type="reinforce", rollout_is="token", rollout_rs="seq_max_k2"
        ),
        "unknown_loss_type": dict(bypass_mode=True, loss_type="ppo_clp", rollout_is=None),
        "sequence_is": dict(bypass_mode=True, loss_type="reinforce", rollout_is="sequence"),
        "batch_norm_is": dict(
            bypass_mode=True, loss_type="reinforce", rollout_is="token", rollout_is_batch_normalize=True
        ),
    }
    dc_results: dict[str, str] = {}
    for name, kwargs in invalid_dc_cases.items():
        try:
            RolloutCorrectionConfig(score_centering=True, **kwargs)
            dc_results[name] = "ACCEPTED"
        except ValueError:
            dc_results[name] = "ValueError"
        except Exception as exc:
            dc_results[name] = f"{type(exc).__name__}: {exc}"
    obs["invalid_dataclass"] = dc_results

    # 5e. Public validate_config cross-side validation matrix.
    trainer_valid: dict[str, str] = {}
    for name, cfg in (
        ("valid_ppo_clip", _trainer_dict_config()),
        (
            "valid_reinforce",
            _trainer_dict_config(
                algorithm_rc={"loss_type": "reinforce", "rollout_is": "token"},
                actor_rc={"loss_type": "reinforce", "rollout_is": "token"},
            ),
        ),
    ):
        try:
            validate_config(cfg, use_reference_policy=False, use_critic=False)
            trainer_valid[name] = "OK"
        except Exception as exc:
            trainer_valid[name] = f"{type(exc).__name__}: {exc}"
    obs["trainer_valid"] = trainer_valid

    trainer_invalid_cases = {
        "vanilla_loss_mode": _trainer_dict_config(loss_mode="vanilla"),
        "algorithm_side_rs": _trainer_dict_config(
            algorithm_rc={"rollout_rs": "token_k2", "rollout_rs_threshold": 0.01}
        ),
        "invalid_loss_type_both": _trainer_dict_config(
            algorithm_rc={"loss_type": "ppo_clp"}, actor_rc={"loss_type": "ppo_clp"}
        ),
        "mismatched_loss_type": _trainer_dict_config(
            algorithm_rc={"loss_type": "ppo_clip"}, actor_rc={"loss_type": "reinforce"}
        ),
        "mismatched_sc_flag": _trainer_dict_config(actor_rc={"score_centering": False}),
        "mismatched_threshold": _trainer_dict_config(actor_rc={"rollout_is_threshold": 3.5}),
    }
    trainer_invalid: dict[str, str] = {}
    for name, cfg in trainer_invalid_cases.items():
        try:
            validate_config(cfg, use_reference_policy=False, use_critic=False)
            trainer_invalid[name] = "ACCEPTED"
        except ValueError:
            trainer_invalid[name] = "ValueError"
        except Exception as exc:
            trainer_invalid[name] = f"{type(exc).__name__}: {exc}"
    obs["trainer_invalid"] = trainer_invalid

    return obs


def scenario_p6_reinforce_non_regression(challenge: dict[str, Any]) -> dict[str, Any]:
    seed = int(challenge["seed_int"])
    gen = torch.Generator().manual_seed(seed + 606)
    vocab, k = 9, 5

    # 6a. REINFORCE logits processor must still work WITHOUT advantages in data!
    lengths = [3, 4]
    ids_list = []
    lp_list = []
    for n in lengths:
        rows = torch.log_softmax(torch.randn(n, vocab, generator=gen), dim=-1)
        ids = torch.topk(rows, k=k, dim=-1).indices.to(torch.int32)
        ids_list.append(ids)
        lp_list.append(rows.gather(-1, ids.long()))
    data_no_adv = TensorDict(
        {
            "rollout_topk_ids": torch.nested.as_nested_tensor(ids_list, layout=torch.jagged),
            "rollout_topk_log_probs": torch.nested.as_nested_tensor(lp_list, layout=torch.jagged),
        },
        batch_size=[2],
    )
    logits = torch.randn(1, sum(lengths), vocab, generator=gen, requires_grad=True)
    cfg_pg = _actor_config(RolloutCorrectionConfig.bypass_pg_token_tis_sc(threshold=2.0))
    out_pg = score_centering_logits_processor(student_logits=logits, data=data_no_adv, config=cfg_pg)
    no_adv_ok = (
        list(out_pg["sc_correction"].shape) == [1, sum(lengths)]
        and bool(out_pg["sc_correction"].requires_grad)
        and bool(torch.isfinite(out_pg["sc_correction"]).all().item())
    )

    # 6b. REINFORCE drift cancellation (full vocab) for bypass_pg_sc, TIS, and IcePop.
    target_6b = [(0, 4.5), (1, 0.25)]
    for _ in range(64):
        z_rf = torch.randn(vocab, generator=gen) * 0.35
        z_rf[0] = z_rf.max() + 0.5
        log_p_rf = torch.log_softmax(z_rf, dim=-1)
        if _target_fixed_mass(log_p_rf, target_6b) < 0.85:
            break
    log_q_rf = _make_log_q_with_exact_ratios(log_p_rf, target_6b, gen)
    all_ids = torch.arange(vocab, dtype=torch.int32)
    all_true = torch.ones(vocab, dtype=torch.bool)
    rf_trials: dict[str, dict[str, float]] = {}
    for name, rc in (
        ("pg_sc", RolloutCorrectionConfig.bypass_pg_sc()),
        ("pg_tis_sc", RolloutCorrectionConfig.bypass_pg_token_tis_sc(threshold=2.0)),
        ("pg_icepop_sc", RolloutCorrectionConfig.bypass_pg_token_icepop_sc(threshold=3.0, threshold_lower=0.5)),
    ):
        cfg_rf = _actor_config(rc)
        # Note: pass data WITHOUT advantages to also verify REINFORCE never reads advantages.
        data_rf = _single_token_packed_data(vocab, all_ids, log_q_rf, 1.0, support_complete=True)
        del data_rf["advantages"]

        def _rf_grad(centered: bool) -> torch.Tensor:
            z = z_rf.detach().clone().requires_grad_(True)
            sl = torch.cat([z.view(1, 1, vocab), torch.zeros(1, 1, vocab)], dim=1)
            lp = torch.log_softmax(z, dim=-1)
            corr = None
            if centered:
                hook = score_centering_logits_processor(student_logits=sl, data=data_rf, config=cfg_rf)
                corr = hook["sc_correction"][0, 0].expand(vocab, 1)
            q_vec = log_q_rf.exp()
            loss, _ = compute_policy_loss_bypass_mode(
                old_log_prob=log_q_rf.view(vocab, 1),
                log_prob=lp.view(vocab, 1),
                advantages=(1.5 * vocab * q_vec).view(vocab, 1),
                response_mask=all_true.view(vocab, 1),
                loss_agg_mode="token-mean",
                config=cfg_rf,
                sc_correction=corr,
            )
            return torch.autograd.grad(loss, z)[0].detach()

        g_unc = _rf_grad(False)
        g_cen = _rf_grad(True)
        rf_trials[name] = {
            "uncentered_max_abs": float(g_unc.abs().max().item()),
            "centered_max_abs": float(g_cen.abs().max().item()),
        }

    # 6c. Direct compute_policy_loss_reinforce non-regression.
    lp_r = torch.randn(2, 4, generator=gen, requires_grad=True)
    old_r = lp_r.detach() + 0.1
    adv_r = torch.randn(2, 4, generator=gen)
    mask_r = torch.ones(2, 4, dtype=torch.bool)
    corr_r = torch.randn(2, 4, generator=gen, requires_grad=True)
    cfg_r = _actor_config(RolloutCorrectionConfig.bypass_pg_sc())
    loss_sc_r, metrics_r = compute_policy_loss_reinforce(
        old_r, lp_r, adv_r, mask_r, "token-mean", cfg_r, sc_correction=corr_r
    )
    loss_pl_r, _ = compute_policy_loss_reinforce(old_r, lp_r, adv_r, mask_r, "token-mean", cfg_r)
    reinforce_loss_diff = float((loss_sc_r - (loss_pl_r + (adv_r * corr_r).mean())).abs().item())
    reinforce_metric_diff = abs(float(metrics_r["actor/sc_correction"]) - float(corr_r.mean().item()))

    return {
        "no_adv_ok": no_adv_ok,
        "rf_trials": rf_trials,
        "reinforce_loss_diff": reinforce_loss_diff,
        "reinforce_metric_diff": reinforce_metric_diff,
    }


SCENARIOS = {
    "p1_drift_cancellation": scenario_p1_drift_cancellation,
    "p2_boundary_fidelity": scenario_p2_boundary_fidelity,
    "p3_unbiasedness_isolation_metrics": scenario_p3_unbiasedness_isolation_metrics,
    "p4_packed_padding_ulysses": scenario_p4_packed_padding_ulysses,
    "p5_config_validation": scenario_p5_config_validation,
    "p6_reinforce_non_regression": scenario_p6_reinforce_non_regression,
}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--sp-child", action="store_true")
    parser.add_argument("--sp-rank", type=int)
    parser.add_argument("--sp-world", type=int)
    parser.add_argument("--sp-rdzv", type=str)
    parser.add_argument("--sp-payload", type=str)
    parser.add_argument("--sp-out", type=str)
    args = parser.parse_args(argv)

    if args.sp_child:
        _run_sp_child(args)
        return 0

    if not args.input or not args.output:
        raise SystemExit("--input and --output are required")

    challenge = json.loads(args.input.read_text(encoding="utf-8"))
    run_nonce = challenge["run_nonce"]
    scenarios_obs: dict[str, Any] = {}
    errors: dict[str, str] = {}
    timings: dict[str, float] = {}

    for name, fn in SCENARIOS.items():
        t0 = time.monotonic()
        try:
            scenarios_obs[name] = fn(challenge)
        except Exception:
            errors[name] = traceback.format_exc()
        timings[name] = round(time.monotonic() - t0, 4)

    payload = {
        "run_nonce": run_nonce,
        "scenarios": scenarios_obs,
        "errors": errors,
        "timings": timings,
    }
    args.output.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
