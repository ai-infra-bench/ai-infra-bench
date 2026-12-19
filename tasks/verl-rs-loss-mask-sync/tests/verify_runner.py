#!/usr/bin/env python3
"""Trusted root-side verifier orchestrator for verl-rs-loss-mask-sync.

Security boundaries:
- Never imports candidate code from /workspace/verl or /trusted/candidate_snapshot.
- Generates fresh randomized inputs per run via secrets.SystemRandom().
- Executes behavioral_worker.py via verl_verifier_lib.run_unprivileged_observation_worker
  (uid=65534, env -i, python3 -I -S, candidate snapshot appended AFTER stdlib & site-packages).
- Computes ALL expected values and pass/fail verdicts in the trusted root parent.
- Records BOTH raw_case_results and suite_gated_results for full diagnostic granularity.
- Publishes binary 0/1 reward atomically via verl_verifier_lib.write_reward_atomic.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
import secrets
import sys
from typing import Any

STAGING_DIR = Path("/trusted/staging")
SNAPSHOT_DIR = Path("/trusted/candidate_snapshot")
WORKER_SCRIPT = STAGING_DIR / "behavioral_worker.py"
LOG_DIR = Path("/logs/verifier")
SUITE_TIMEOUT_SEC = 180

sys.path.insert(0, str(STAGING_DIR))
import verl_verifier_lib as verifier_lib

SUITES: tuple[tuple[str, tuple[str, ...]], ...] = (
    (
        "tq_suite",
        (
            "rs_sync_equal_len_random",
            "rs_sync_variable_len_jagged_random",
            "rs_sync_overwrite_semantics_preexisting_mask",
            "rs_e2e_engine_denominator_and_fully_rejected",
            "non_rs_preserves_loss_mask_random",
        ),
    ),
    (
        "agg_suite",
        (
            "agg_zero_python_scalar",
            "agg_zero_tensor_and_fx_trace",
            "agg_zero_none_denom",
            "agg_positive_dp_size_and_validation",
            "agg_other_modes_preserved",
        ),
    ),
)

EXPECTED_CASES = tuple(cid for _, cids in SUITES for cid in cids)
RS_ACTIVE_CFG = {"bypass_mode": False, "rollout_rs": "token_k1", "rollout_rs_threshold": "0.5_2"}


def _close(a: float | None, b: float, *, tol: float = 1e-4) -> bool:
    return a is not None and math.isfinite(a) and math.isclose(a, b, rel_tol=tol, abs_tol=tol)


def _matrix_close(actual: list[list[float]], expected: list[list[float]], *, tol: float = 1e-4) -> bool:
    if len(actual) != len(expected):
        return False
    for row_a, row_e in zip(actual, expected, strict=True):
        if len(row_a) != len(row_e):
            return False
        for va, ve in zip(row_a, row_e, strict=True):
            if not _close(va, ve, tol=tol):
                return False
    return True


def _vec_close(actual: list[float], expected: list[float], *, tol: float = 1e-4) -> bool:
    if len(actual) != len(expected):
        return False
    return all(_close(va, ve, tol=tol) for va, ve in zip(actual, expected, strict=True))


def _rand_float(rng: secrets.SystemRandom, lo: float = -4.0, hi: float = 4.0) -> float:
    return round(rng.uniform(lo, hi), 3)


def _build_rs_sample(
    rng: secrets.SystemRandom,
    *,
    init_resp_mask: list[int],
    init_loss_mask: list[int],
    keep_flags: list[int],
    reward_last: float | None = None,
    include_rollout_lp: bool = True,
    include_prompt_resp: bool = False,
    uid: str = "g0",
) -> tuple[dict[str, Any], list[int]]:
    length = len(init_resp_mask)
    rollout_lp = [round(rng.uniform(-5.0, -2.5), 3) for _ in range(length)]
    # ratio = exp(old_lp - rollout_lp). Inside (0.5, 2.0) => diff ~ [-0.2, 0.2]; rejected => diff +3.0 (ratio ~ 20.1).
    old_lp = [
        round(rlp + rng.uniform(-0.15, 0.15), 3) if k else round(rlp + 3.0, 3)
        for rlp, k in zip(rollout_lp, keep_flags, strict=True)
    ]
    rm_scores = [0.0] * length
    rm_scores[-1] = reward_last if reward_last is not None else round(rng.uniform(0.2, 2.0), 3)

    expected_post_rs = [rm * k for rm, k in zip(init_resp_mask, keep_flags, strict=True)]
    sample: dict[str, Any] = {
        "uid": uid,
        "response_mask": list(init_resp_mask),
        "loss_mask": list(init_loss_mask),
        "old_log_probs": old_lp,
        "rm_scores": rm_scores,
        "rollout_log_probs": rollout_lp if include_rollout_lp else None,
    }
    if include_prompt_resp:
        sample["prompts"] = [101]
        sample["responses"] = [200 + idx for idx in range(length)]
    return sample, expected_post_rs


def build_tq_suite_inputs_and_refs(rng: secrets.SystemRandom) -> tuple[dict[str, Any], dict[str, Any]]:
    inputs: dict[str, Any] = {}
    refs: dict[str, Any] = {}

    # 1. rs_sync_equal_len_random
    seq_len = rng.randint(3, 5)
    n_seqs = 3
    samples_1, exp_vals_1, offsets_1 = [], [], [0]
    for s_idx in range(n_seqs):
        # Guarantee at least one kept and one rejected token across the batch
        if s_idx == 0:
            keeps = [1] + [rng.choice([0, 1]) for _ in range(seq_len - 1)]
        elif s_idx == 1:
            keeps = [0] + [rng.choice([0, 1]) for _ in range(seq_len - 1)]
        else:
            keeps = [rng.choice([0, 1]) for _ in range(seq_len)]
        init_rm = [1] * seq_len
        sample, post = _build_rs_sample(rng, init_resp_mask=init_rm, init_loss_mask=list(init_rm), keep_flags=keeps)
        samples_1.append(sample)
        exp_vals_1.extend(post)
        offsets_1.append(offsets_1[-1] + seq_len)
    inputs["rs_sync_equal_len_random"] = {"rollout_correction": RS_ACTIVE_CFG, "samples": samples_1}
    refs["rs_sync_equal_len_random"] = {"expected_values": exp_vals_1, "expected_offsets": offsets_1}

    # 2. rs_sync_variable_len_jagged_random (strictly distinct jagged lengths!)
    jagged_lens = [1, 2, 4, 5]
    rng.shuffle(jagged_lens)
    samples_2, exp_vals_2, offsets_2 = [], [], [0]
    for idx, length in enumerate(jagged_lens):
        init_rm = [1] * length
        if length >= 3:
            init_rm[-1] = rng.choice([0, 1])
        keeps = [1 if (idx % 2 == 0 and pos == 0) else rng.choice([0, 1]) for pos in range(length)]
        if idx == 1:
            keeps = [0] * length  # ensure at least one fully rejected ragged sequence
        sample, post = _build_rs_sample(rng, init_resp_mask=init_rm, init_loss_mask=list(init_rm), keep_flags=keeps)
        samples_2.append(sample)
        exp_vals_2.extend(post)
        offsets_2.append(offsets_2[-1] + length)
    inputs["rs_sync_variable_len_jagged_random"] = {"rollout_correction": RS_ACTIVE_CFG, "samples": samples_2}
    refs["rs_sync_variable_len_jagged_random"] = {"expected_values": exp_vals_2, "expected_offsets": offsets_2}

    # 3. rs_sync_overwrite_semantics_preexisting_mask (P1-3: initial loss_mask != initial response_mask!)
    # Kept positions explicitly have initial loss_mask == 0 while initial response_mask == 1.
    # Overwrite semantics sets loss_mask == post-RS response_mask (1 at those positions);
    # intersection (loss_mask * response_mask) would leave 0 and FAIL this case!
    ow_lens = [3, 4]
    samples_3, exp_vals_3, offsets_3 = [], [], [0]
    for length in ow_lens:
        init_rm = [1] * length
        init_lm = [0] + [rng.choice([0, 1]) for _ in range(length - 2)] + [0]
        keeps = [1, 0] + [rng.choice([0, 1]) for _ in range(length - 2)]
        sample, post = _build_rs_sample(rng, init_resp_mask=init_rm, init_loss_mask=init_lm, keep_flags=keeps)
        samples_3.append(sample)
        exp_vals_3.extend(post)
        offsets_3.append(offsets_3[-1] + length)
    inputs["rs_sync_overwrite_semantics_preexisting_mask"] = {"rollout_correction": RS_ACTIVE_CFG, "samples": samples_3}
    refs["rs_sync_overwrite_semantics_preexisting_mask"] = {"expected_values": exp_vals_3, "expected_offsets": offsets_3}

    # 4. rs_e2e_engine_denominator_and_fully_rejected (P1-4 REAL engine path!)
    def _build_e2e_scenario(*, fully_rejected: bool) -> tuple[dict[str, Any], dict[str, Any]]:
        lens = [2, 3, 2]
        rewards = [round(rng.uniform(0.5, 1.5), 3), round(rng.uniform(-1.5, -0.5), 3), round(rng.uniform(1.6, 2.5), 3)]
        mean_r = sum(rewards) / len(rewards)
        samples_e2e = []
        deltas_e2e = []
        exp_lm_vals: list[int] = []
        exp_offsets = [0]
        exp_adv_vals: list[float] = []
        exp_grad: list[float] = []
        masked_pg_terms: list[float] = []

        for s_idx, (length, rew) in enumerate(zip(lens, rewards, strict=True)):
            if fully_rejected:
                keeps = [0] * length
            else:
                if s_idx == 0:
                    keeps = [1, 0]
                elif s_idx == 1:
                    keeps = [1, 0, 1]
                else:
                    keeps = [0, 0]
            init_rm = [1] * length
            sample, post = _build_rs_sample(
                rng,
                init_resp_mask=init_rm,
                init_loss_mask=list(init_rm),
                keep_flags=keeps,
                reward_last=rew,
                include_prompt_resp=True,
                uid="e2e_grp",
            )
            deltas = [round(rng.uniform(-0.08, 0.08), 3) for _ in range(length)]
            samples_e2e.append(sample)
            deltas_e2e.append(deltas)
            exp_lm_vals.extend(post)
            exp_offsets.append(exp_offsets[-1] + length)

            adv_val = rew - mean_r
            for p_mask, delta in zip(post, deltas, strict=True):
                exp_adv_vals.append(adv_val if p_mask else 0.0)
                if p_mask:
                    masked_pg_terms.append(-adv_val * math.exp(delta))

        kept_total = sum(exp_lm_vals)
        denom = max(kept_total, 1)
        exp_pg_loss = sum(masked_pg_terms) / denom if kept_total > 0 else 0.0

        for s_idx, (length, rew) in enumerate(zip(lens, rewards, strict=True)):
            adv_val = rew - mean_r
            post = exp_lm_vals[exp_offsets[s_idx] : exp_offsets[s_idx + 1]]
            deltas = deltas_e2e[s_idx]
            for p_mask, delta in zip(post, deltas, strict=True):
                if p_mask and kept_total > 0:
                    exp_grad.append((-adv_val * math.exp(delta)) / denom)
                else:
                    exp_grad.append(0.0)
            exp_grad.append(0.0)  # trailing unshifted token

        return (
            {
                "rollout_correction": RS_ACTIVE_CFG,
                "samples": samples_e2e,
                "log_prob_deltas": deltas_e2e,
            },
            {
                "expected_lm_values": exp_lm_vals,
                "expected_offsets": exp_offsets,
                "expected_batch_num_tokens": kept_total,
                "expected_pg_loss": exp_pg_loss,
                "expected_grad": exp_grad,
            },
        )

    partial_in, partial_ref = _build_e2e_scenario(fully_rejected=False)
    full_in, full_ref = _build_e2e_scenario(fully_rejected=True)
    inputs["rs_e2e_engine_denominator_and_fully_rejected"] = {"partial": partial_in, "fully_rejected": full_in}
    refs["rs_e2e_engine_denominator_and_fully_rejected"] = {"partial": partial_ref, "fully_rejected": full_ref}

    # 5. non_rs_preserves_loss_mask_random (all 3 inactive RS modes with random initial loss_mask != response_mask)
    inactive_defs = [
        ("rc_none", None, True),
        ("bypass_true", {**RS_ACTIVE_CFG, "bypass_mode": True}, True),
        ("no_rollout_log_probs", RS_ACTIVE_CFG, False),
    ]
    non_rs_inputs: dict[str, Any] = {}
    non_rs_refs: dict[str, Any] = {}
    for label, rc_cfg, has_rlp in inactive_defs:
        lens_nr = [3, 2, 4]
        s_list, exp_rm, exp_lm, offs = [], [], [], [0]
        for length in lens_nr:
            init_rm = [1] * length
            init_lm = [rng.choice([0, 1]) for _ in range(length)]
            if all(v == 1 for v in init_lm):
                init_lm[0] = 0
            keeps = [0] * length  # would wipe out mask if RS mistakenly fired!
            sample, _ = _build_rs_sample(
                rng,
                init_resp_mask=init_rm,
                init_loss_mask=init_lm,
                keep_flags=keeps,
                include_rollout_lp=has_rlp,
            )
            s_list.append(sample)
            exp_rm.extend(init_rm)
            exp_lm.extend(init_lm)
            offs.append(offs[-1] + length)
        non_rs_inputs[label] = {"rollout_correction": rc_cfg, "samples": s_list}
        non_rs_refs[label] = {"expected_rm": exp_rm, "expected_lm": exp_lm, "expected_offsets": offs}

    inputs["non_rs_preserves_loss_mask_random"] = {"scenarios": non_rs_inputs}
    refs["non_rs_preserves_loss_mask_random"] = {"scenarios": non_rs_refs}

    return inputs, refs


def build_agg_suite_inputs_and_refs(rng: secrets.SystemRandom) -> tuple[dict[str, Any], dict[str, Any]]:
    inputs: dict[str, Any] = {}
    refs: dict[str, Any] = {}

    def _rand_mat(rows: int, cols: int) -> list[list[float]]:
        return [[_rand_float(rng, -5.0, 5.0) for _ in range(cols)] for _ in range(rows)]

    # 6. agg_zero_python_scalar
    mat6 = _rand_mat(2, 4)
    zmask6 = [[0.0] * 4 for _ in range(2)]
    dp6 = rng.randint(2, 5)
    inputs["agg_zero_python_scalar"] = {"loss_mat": mat6, "zero_mask": zmask6, "dp_size": dp6}
    refs["agg_zero_python_scalar"] = {"expected_grad": [[0.0] * 4 for _ in range(2)]}

    # 7. agg_zero_tensor_and_fx_trace
    mat7 = _rand_mat(2, 3)
    zmask7 = [[0.0] * 3 for _ in range(2)]
    dp7 = rng.randint(2, 5)
    pos_mat7 = _rand_mat(2, 3)
    pos_mask7 = [[1.0, 0.0, 1.0], [0.0, 1.0, 0.0]]
    pos_bnt7 = float(rng.randint(2, 6))
    pos_sum7 = sum(v * m for row_v, row_m in zip(pos_mat7, pos_mask7) for v, m in zip(row_v, row_m))
    inputs["agg_zero_tensor_and_fx_trace"] = {
        "loss_mat": mat7,
        "zero_mask": zmask7,
        "dp_size": dp7,
        "trace_pos_mat": pos_mat7,
        "trace_pos_mask": pos_mask7,
        "trace_pos_bnt": pos_bnt7,
    }
    refs["agg_zero_tensor_and_fx_trace"] = {
        "expected_grad": [[0.0] * 3 for _ in range(2)],
        "expected_traced_pos": pos_sum7 / pos_bnt7,
    }

    # 8. agg_zero_none_denom
    mat8 = _rand_mat(3, 3)
    zmask8 = [[0.0] * 3 for _ in range(3)]
    inputs["agg_zero_none_denom"] = {"loss_mat": mat8, "zero_mask": zmask8}
    refs["agg_zero_none_denom"] = {"expected_grad": [[0.0] * 3 for _ in range(3)]}

    # 9. agg_positive_dp_size_and_validation
    mat9 = _rand_mat(2, 4)
    mask9 = [[1.0, 1.0, 0.0, 1.0], [0.0, 1.0, 0.0, 0.0]]
    mask9_sum = 4.0
    bnt_scalar = rng.randint(3, 9)
    dp9 = rng.randint(2, 5)
    bnt_dp = rng.randint(5, 12)
    masked_sum9 = sum(v * m for rv, rm in zip(mat9, mask9) for v, m in zip(rv, rm))
    # A global count can exceed the local loss tensor's floating-point range.
    wide_count = rng.randint(65536, 70000)
    wide_loss = float(rng.randint(512, 1024))
    inputs["agg_positive_dp_size_and_validation"] = {
        "loss_mat": mat9,
        "loss_mask": mask9,
        "bnt_scalar": bnt_scalar,
        "dp_size": dp9,
        "bnt_dp": bnt_dp,
        "wide_count": wide_count,
        "wide_loss_mat": [[wide_loss, 12.0]],
        "wide_mask": [[1.0, 0.0]],
    }
    refs["agg_positive_dp_size_and_validation"] = {
        "expected_scalar_loss": masked_sum9 / bnt_scalar,
        "expected_scalar_grad": [[m / bnt_scalar for m in row] for row in mask9],
        "expected_none_loss": masked_sum9 / mask9_sum,
        "expected_dp_loss": (masked_sum9 / bnt_dp) * dp9,
        "expected_dp_grad": [[(m / bnt_dp) * dp9 for m in row] for row in mask9],
        "expected_wide_loss": wide_loss / wide_count * dp9,
        "expected_wide_grad": [[dp9 / wide_count, 0.0]],
    }

    # 10. agg_other_modes_preserved
    mat10 = _rand_mat(2, 3)
    mask10 = [[1.0, 0.0, 1.0], [1.0, 1.0, 0.0]]
    dp10 = rng.randint(2, 4)
    row_sums = [sum(v * m for v, m in zip(rv, rm)) for rv, rm in zip(mat10, mask10)]
    row_counts = [sum(rm) for rm in mask10]
    inputs["agg_other_modes_preserved"] = {"loss_mat": mat10, "loss_mask": mask10, "dp_size": dp10}
    refs["agg_other_modes_preserved"] = {
        "expected_token_sum": sum(row_sums) * dp10,
        "expected_seq_mean_token_sum": sum(row_sums) / len(row_sums),
        "expected_seq_mean_token_mean": sum(s / c for s, c in zip(row_sums, row_counts)) / len(row_sums),
    }

    return inputs, refs


def _grade_tq_case(cid: str, case_entry: dict[str, Any], ref: dict[str, Any]) -> tuple[bool, str]:
    if not isinstance(case_entry, dict) or not case_entry.get("ok"):
        return False, case_entry.get("error", "worker error") if isinstance(case_entry, dict) else "missing case record"
    obs = case_entry.get("obs") or {}

    if cid in (
        "rs_sync_equal_len_random",
        "rs_sync_variable_len_jagged_random",
        "rs_sync_overwrite_semantics_preexisting_mask",
    ):
        if not (obs.get("rm_is_nested") is True and obs.get("lm_is_nested") is True):
            return False, "response_mask and loss_mask must remain nested tensors"
        if obs.get("rm_values") != ref["expected_values"]:
            return False, f"rm_values mismatch: {obs.get('rm_values')} != {ref['expected_values']}"
        if obs.get("rm_offsets") != ref["expected_offsets"]:
            return False, f"rm_offsets mismatch: {obs.get('rm_offsets')} != {ref['expected_offsets']}"
        if obs.get("lm_values") != ref["expected_values"]:
            return False, f"lm_values mismatch: {obs.get('lm_values')} != {ref['expected_values']}"
        if obs.get("lm_offsets") != ref["expected_offsets"]:
            return False, f"lm_offsets mismatch: {obs.get('lm_offsets')} != {ref['expected_offsets']}"
        return True, "ok"

    if cid == "rs_e2e_engine_denominator_and_fully_rejected":
        for sub_key in ("partial", "fully_rejected"):
            sub_obs = obs.get(sub_key) or {}
            sub_ref = ref[sub_key]
            if sub_obs.get("lm_values") != sub_ref["expected_lm_values"]:
                return False, f"{sub_key}: lm_values mismatch {sub_obs.get('lm_values')} != {sub_ref['expected_lm_values']}"
            if sub_obs.get("lm_offsets") != sub_ref["expected_offsets"]:
                return False, f"{sub_key}: lm_offsets mismatch {sub_obs.get('lm_offsets')} != {sub_ref['expected_offsets']}"
            if sub_obs.get("engine_batch_num_tokens") != sub_ref["expected_batch_num_tokens"]:
                return False, (
                    f"{sub_key}: engine batch_num_tokens={sub_obs.get('engine_batch_num_tokens')} "
                    f"!= expected {sub_ref['expected_batch_num_tokens']}"
                )
            if not sub_obs.get("pg_loss_is_finite"):
                return False, f"{sub_key}: non-finite pg_loss"
            if not _close(sub_obs.get("pg_loss"), sub_ref["expected_pg_loss"], tol=1e-3):
                return False, f"{sub_key}: pg_loss={sub_obs.get('pg_loss')} != expected {sub_ref['expected_pg_loss']}"
            if not sub_obs.get("grad_is_finite"):
                return False, f"{sub_key}: non-finite grad"
            if not _vec_close(sub_obs.get("grad", []), sub_ref["expected_grad"], tol=1e-3):
                return False, f"{sub_key}: grad mismatch"
        return True, "ok"

    if cid == "non_rs_preserves_loss_mask_random":
        scenarios_obs = obs.get("scenarios") or {}
        for label, s_ref in ref["scenarios"].items():
            s_obs = scenarios_obs.get(label)
            if not isinstance(s_obs, dict):
                return False, f"missing inactive scenario {label}"
            if not s_obs.get("lm_is_nested"):
                return False, f"{label}: loss_mask is not nested"
            if s_obs.get("rm_values") != s_ref["expected_rm"]:
                return False, f"{label}: rm_values changed unexpectedly"
            if s_obs.get("lm_values") != s_ref["expected_lm"]:
                return False, f"{label}: loss_mask overwritten ({s_obs.get('lm_values')} != {s_ref['expected_lm']})"
            if s_obs.get("lm_offsets") != s_ref["expected_offsets"]:
                return False, f"{label}: loss_mask offsets changed"
        return True, "ok"

    return False, f"unknown tq case {cid}"


def _check_zero_obs(entry: dict[str, Any], exp_grad: list[list[float]], label: str) -> tuple[bool, str]:
    if not isinstance(entry, dict):
        return False, f"{label}: missing observation"
    if not entry.get("loss_is_finite") or not _close(entry.get("loss"), 0.0, tol=1e-6):
        return False, f"{label}: expected finite 0.0 loss, got finite={entry.get('loss_is_finite')} val={entry.get('loss')}"
    if not entry.get("grad_is_finite") or not _matrix_close(entry.get("grad", []), exp_grad, tol=1e-6):
        return False, f"{label}: expected finite zero grad"
    return True, "ok"


def _grade_agg_case(cid: str, case_entry: dict[str, Any], ref: dict[str, Any]) -> tuple[bool, str]:
    if not isinstance(case_entry, dict) or not case_entry.get("ok"):
        return False, case_entry.get("error", "worker error") if isinstance(case_entry, dict) else "missing case record"
    obs = case_entry.get("obs") or {}

    if cid == "agg_zero_python_scalar":
        for key in ("int_zero_dp1", "float_zero_dp1", "int_zero_dpN"):
            ok, msg = _check_zero_obs(obs.get(key), ref["expected_grad"], key)
            if not ok:
                return False, msg
        return True, "ok"

    if cid == "agg_zero_tensor_and_fx_trace":
        for key in ("tensor_int_zero", "tensor_float_zero"):
            ok, msg = _check_zero_obs(obs.get(key), ref["expected_grad"], key)
            if not ok:
                return False, msg
        if not obs.get("fx_traced_pos_is_finite") or not _close(
            obs.get("fx_traced_pos"), ref["expected_traced_pos"], tol=1e-4
        ):
            return False, f"fx_traced_pos mismatch: {obs.get('fx_traced_pos')} != {ref['expected_traced_pos']}"
        if not obs.get("fx_traced_zero_is_finite") or not _close(obs.get("fx_traced_zero"), 0.0, tol=1e-6):
            return False, f"fx_traced_zero mismatch: {obs.get('fx_traced_zero')}"
        return True, "ok"

    if cid == "agg_zero_none_denom":
        return _check_zero_obs(obs, ref["expected_grad"], "none_denom")

    if cid == "agg_positive_dp_size_and_validation":
        for key, exp_l, exp_g in (
            ("scalar", ref["expected_scalar_loss"], ref["expected_scalar_grad"]),
            ("tensor", ref["expected_scalar_loss"], ref["expected_scalar_grad"]),
            ("dp_scaled", ref["expected_dp_loss"], ref["expected_dp_grad"]),
        ):
            sub = obs.get(key) or {}
            if not sub.get("loss_is_finite") or not _close(sub.get("loss"), exp_l, tol=1e-4):
                return False, f"{key}: loss={sub.get('loss')} != expected {exp_l}"
            if not sub.get("grad_is_finite") or not _matrix_close(sub.get("grad", []), exp_g, tol=1e-4):
                return False, f"{key}: grad mismatch"
        for key in ("wide_python_count", "wide_tensor_count"):
            sub = obs.get(key) or {}
            if not sub.get("loss_is_finite") or not _close(sub.get("loss"), ref["expected_wide_loss"]):
                return False, f"{key}: loss={sub.get('loss')} != expected {ref['expected_wide_loss']}"
            if not sub.get("grad_is_finite") or not _matrix_close(
                sub.get("grad", []), ref["expected_wide_grad"], tol=3e-7
            ):
                return False, f"{key}: grad mismatch"
        none_sub = obs.get("none_dp1") or {}
        if not none_sub.get("loss_is_finite") or not _close(none_sub.get("loss"), ref["expected_none_loss"], tol=1e-4):
            return False, f"none_dp1: loss={none_sub.get('loss')} != expected {ref['expected_none_loss']}"
        if obs.get("dp_none_raised_value_error") is not True:
            return False, "expected ValueError when dp_size > 1 and batch_num_tokens is None"
        return True, "ok"

    if cid == "agg_other_modes_preserved":
        for obs_k, ref_k in (
            ("token_sum", "expected_token_sum"),
            ("seq_mean_token_sum", "expected_seq_mean_token_sum"),
            ("seq_mean_token_mean", "expected_seq_mean_token_mean"),
        ):
            if not _close(obs.get(obs_k), ref[ref_k], tol=1e-4):
                return False, f"{obs_k}: {obs.get(obs_k)} != expected {ref[ref_k]}"
        return True, "ok"

    return False, f"unknown agg case {cid}"


def run_suite(
    suite_name: str,
    case_ids: tuple[str, ...],
    suite_inputs: dict[str, Any],
    suite_refs: dict[str, Any],
) -> tuple[dict[str, dict[str, Any]], dict[str, dict[str, Any]], str | None]:
    raw_results: dict[str, dict[str, Any]] = {}
    gated_results: dict[str, dict[str, Any]] = {}
    suite_error: str | None = None

    try:
        worker_res = verifier_lib.run_unprivileged_observation_worker(
            WORKER_SCRIPT,
            SNAPSHOT_DIR,
            {"suite": suite_name, "cases": suite_inputs},
            python_bin="/usr/local/bin/python3",
            timeout_sec=SUITE_TIMEOUT_SEC,
            extra_env={
                "RAY_DISABLE_IMPORT_WARNING": "1",
                "RAY_USAGE_STATS_ENABLED": "0",
                "OMP_NUM_THREADS": "2",
                "OPENBLAS_NUM_THREADS": "2",
                "MKL_NUM_THREADS": "2",
            },
            required_keys=("run_nonce", "suite", "cases"),
        )
        obs_payload = worker_res["observations"]
        if obs_payload.get("suite") != suite_name or not isinstance(obs_payload.get("cases"), dict):
            raise RuntimeError("malformed observation suite payload")
        cases_map = obs_payload["cases"]
        suite_ok = set(case_ids) <= set(cases_map.keys())
        if not suite_ok:
            suite_error = f"missing case observations: {sorted(set(case_ids) - set(cases_map.keys()))}"
    except BaseException as exc:
        suite_error = f"{type(exc).__name__}: {exc}"
        cases_map = {}
        suite_ok = False

    grader = _grade_tq_case if suite_name == "tq_suite" else _grade_agg_case
    for cid in case_ids:
        entry = cases_map.get(cid)
        if entry is None:
            passed_raw = False
            reason_raw = suite_error or "missing case observation"
            elapsed = 0.0
        else:
            passed_raw, reason_raw = grader(cid, entry, suite_refs[cid])
            elapsed = float(entry.get("elapsed_sec", 0.0)) if isinstance(entry, dict) else 0.0

        raw_results[cid] = {
            "case_id": cid,
            "suite": suite_name,
            "passed": passed_raw,
            "reason": reason_raw,
            "elapsed_sec": elapsed,
        }
        passed_gated = bool(suite_ok and suite_error is None and passed_raw)
        gated_results[cid] = {
            "case_id": cid,
            "suite": suite_name,
            "passed": passed_gated,
            "reason": "ok" if passed_gated else (reason_raw if not passed_raw else (suite_error or "suite_gate_failed")),
            "elapsed_sec": elapsed,
        }

    return raw_results, gated_results, suite_error


def main() -> int:
    rng = secrets.SystemRandom()
    tq_inputs, tq_refs = build_tq_suite_inputs_and_refs(rng)
    agg_inputs, agg_refs = build_agg_suite_inputs_and_refs(rng)

    raw_case_results: dict[str, dict[str, Any]] = {}
    suite_gated_results: dict[str, dict[str, Any]] = {}
    suite_errors: dict[str, str | None] = {}

    for suite_name, case_ids in SUITES:
        s_in, s_ref = (tq_inputs, tq_refs) if suite_name == "tq_suite" else (agg_inputs, agg_refs)
        raw_res, gated_res, s_err = run_suite(suite_name, case_ids, s_in, s_ref)
        suite_errors[suite_name] = s_err
        raw_case_results.update(raw_res)
        suite_gated_results.update(gated_res)

    for cid in EXPECTED_CASES:
        rec = raw_case_results[cid]
        gated = suite_gated_results[cid]
        tag = "PASS" if gated["passed"] else "FAIL"
        print(
            f"[{tag}] {cid} ({rec['elapsed_sec']}s): raw={rec['passed']} gated={gated['passed']} ({gated['reason']})",
            flush=True,
        )

    passed_ids = [cid for cid in EXPECTED_CASES if suite_gated_results[cid]["passed"]]
    all_passed = len(passed_ids) == len(EXPECTED_CASES) and all(
        raw_case_results[cid]["passed"] and suite_gated_results[cid]["passed"] for cid in EXPECTED_CASES
    )
    reward = 1 if all_passed else 0

    summary = {
        "schema_version": "verl_verifier_summary.v2",
        "expected_cases": list(EXPECTED_CASES),
        "passed_cases": passed_ids,
        "all_passed": all_passed,
        "reward": reward,
        "suite_errors": suite_errors,
        "raw_case_results": raw_case_results,
        "suite_gated_results": suite_gated_results,
    }
    summary_text = json.dumps(summary, indent=2) + "\n"
    for name in ("verifier-summary.json", "manifest.json"):
        output = LOG_DIR / name
        output.unlink(missing_ok=True)
        output.write_text(summary_text, encoding="utf-8")
    verifier_lib.write_reward_atomic(LOG_DIR / "reward.txt", reward)

    print(f"SUMMARY: passed {len(passed_ids)}/{len(EXPECTED_CASES)} cases, reward={reward}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
