#!/usr/bin/env python3
"""Unprivileged observation-only verification worker for verl-rs-loss-mask-sync.

Executed via templates/python-harbor-nonroot/verifier_lib.py under:
  setpriv --reuid=65534 --regid=65534 --clear-groups --no-new-privs
  env -i ... python3 -I -S

The bootstrap appends `/trusted/candidate_snapshot` AFTER stdlib and root-owned
site-packages so candidate files cannot shadow top-level dependencies (torch,
ray, omegaconf, transfer_queue, etc.).

This worker computes ZERO pass/fail verdicts and ZERO reference expectations.
It runs candidate functions on parent-supplied randomized inputs and returns
only raw numeric observations to the result pipe.
"""

from __future__ import annotations

import argparse
from contextlib import nullcontext
import functools
import json
import math
import os
from pathlib import Path
import sys
import time
import traceback
from typing import Any
from unittest.mock import patch
import uuid

import torch
from verl.trainer.ppo.core_algos import agg_loss


def _float_safe(val: float) -> float | None:
    if not math.isfinite(val):
        return None
    return float(val)


def _tensor_list_safe(tensor: torch.Tensor) -> tuple[bool, list]:
    is_fin = bool(torch.isfinite(tensor).all().item())
    if not is_fin:
        return False, []
    return True, tensor.detach().cpu().tolist()


def _rollout_sample(spec: dict[str, Any]) -> dict[str, Any]:
    sample: dict[str, Any] = {
        "uid": spec.get("uid", "u0"),
        "response_mask": torch.tensor(spec["response_mask"], dtype=torch.int64),
        "loss_mask": torch.tensor(spec["loss_mask"], dtype=torch.int64),
        "old_log_probs": torch.tensor(spec["old_log_probs"], dtype=torch.float32),
        "rm_scores": torch.tensor(spec["rm_scores"], dtype=torch.float32),
    }
    if spec.get("rollout_log_probs") is not None:
        sample["rollout_log_probs"] = torch.tensor(spec["rollout_log_probs"], dtype=torch.float32)
    if spec.get("prompts") is not None:
        sample["prompts"] = torch.tensor(spec["prompts"], dtype=torch.int64)
    if spec.get("responses") is not None:
        sample["responses"] = torch.tensor(spec["responses"], dtype=torch.int64)
    return sample


def _make_trainer_factory():
    from omegaconf import OmegaConf
    from verl.trainer.ppo.v1.trainer_base import PPOTrainer

    class _StubTrainer(PPOTrainer):
        def on_step_end(self):
            pass

        def on_sample_end(self):
            pass

    def _make_trainer(rollout_correction: Any, norm_adv_by_std: bool = True):
        trainer = _StubTrainer.__new__(_StubTrainer)
        trainer.config = OmegaConf.create(
            {
                "algorithm": {
                    "adv_estimator": "grpo",
                    "gamma": 1.0,
                    "lam": 1.0,
                    "use_kl_in_reward": False,
                    "norm_adv_by_std_in_grpo": norm_adv_by_std,
                    "rollout_correction": rollout_correction,
                },
                "actor_rollout_ref": {"rollout": {"n": 1}},
            }
        )
        trainer.use_critic = False
        return trainer

    return _make_trainer


def _run_tq_mask_case(
    tq,
    KVBatchMeta,
    list_of_dict_to_tensordict,
    make_trainer,
    case_input: dict[str, Any],
) -> dict[str, Any]:
    pid = f"part-{uuid.uuid4().hex}"
    samples = case_input["samples"]
    keys = [f"u0_{idx}_0" for idx in range(len(samples))]
    fields = list_of_dict_to_tensordict([_rollout_sample(s) for s in samples])
    tq.kv_batch_put(keys=keys, partition_id=pid, fields=fields)

    trainer = make_trainer(
        case_input["rollout_correction"],
        norm_adv_by_std=case_input.get("norm_adv_by_std", True),
    )
    batch = KVBatchMeta(keys=keys, partition_id=pid, tags=[{} for _ in samples])
    trainer._compute_advantage(batch, {})

    data = tq.kv_batch_get(keys=keys, partition_id=pid, select_fields=["response_mask", "loss_mask"])
    rm, lm = data["response_mask"], data["loss_mask"]
    return {
        "rm_is_nested": bool(rm.is_nested),
        "lm_is_nested": bool(lm.is_nested),
        "rm_values": rm.values().detach().cpu().tolist() if rm.is_nested else rm.detach().cpu().tolist(),
        "rm_offsets": rm.offsets().detach().cpu().tolist() if rm.is_nested else None,
        "lm_values": lm.values().detach().cpu().tolist() if lm.is_nested else lm.detach().cpu().tolist(),
        "lm_offsets": lm.offsets().detach().cpu().tolist() if lm.is_nested else None,
    }


def _run_e2e_engine_scenario(
    tq,
    KVBatchMeta,
    list_of_dict_to_tensordict,
    make_trainer,
    scenario: dict[str, Any],
) -> dict[str, Any]:
    """Run real PPOTrainer._compute_advantage -> TransferQueue -> FSDPEngine.forward_backward_batch -> ppo_loss."""
    from omegaconf import OmegaConf
    import verl.utils.tensor.tensordict_utils as tu
    from verl.workers.engine.fsdp import transformer_impl as fsdp_mod
    from verl.workers.engine.fsdp.transformer_impl import FSDPEngine
    from verl.workers.utils.losses import ppo_loss

    pid = f"part-{uuid.uuid4().hex}"
    samples = scenario["samples"]
    keys = [f"e2e_{idx}_0" for idx in range(len(samples))]
    fields = list_of_dict_to_tensordict([_rollout_sample(s) for s in samples])
    tq.kv_batch_put(keys=keys, partition_id=pid, fields=fields)

    trainer = make_trainer(scenario["rollout_correction"], norm_adv_by_std=False)
    batch = KVBatchMeta(keys=keys, partition_id=pid, tags=[{} for _ in samples])
    trainer._compute_advantage(batch, {})

    data = tq.kv_batch_get(
        keys=keys,
        partition_id=pid,
        select_fields=[
            "prompts",
            "responses",
            "response_mask",
            "loss_mask",
            "old_log_probs",
            "advantages",
        ],
    )
    tu.assign_non_tensor(data, global_batch_size=len(samples))

    # Build flat model log_probs tensor (prompt + response tokens per sample) with requires_grad=True.
    flat_lp_vals: list[float] = []
    for sample, deltas in zip(samples, scenario["log_prob_deltas"], strict=True):
        # no_padding_2_padding left-shifts by 1 token: response j is read at offset (seq_offset - resp_len - 1 + j),
        # so positions [0 .. resp_len-1] hold the shifted response log_probs and position [resp_len] is trailing.
        shifted = [float(olp) + float(d) for olp, d in zip(sample["old_log_probs"], deltas, strict=True)]
        flat_lp_vals.extend(shifted)
        flat_lp_vals.append(0.0)

    leaf_log_probs = torch.tensor(flat_lp_vals, dtype=torch.float32, requires_grad=True)

    actor_cfg = OmegaConf.create(
        {
            "clip_ratio": 0.2,
            "clip_ratio_low": 0.2,
            "clip_ratio_high": 0.2,
            "clip_ratio_c": 3.0,
            "loss_agg_mode": "token-mean",
            "loss_scale_factor": None,
            "entropy_coeff": 0.0,
            "use_kl_loss": False,
            "policy_loss": {"loss_mode": "vanilla"},
            "global_batch_info": {},
        }
    )

    captured: dict[str, Any] = {}

    class _CpuFSDPEngineStub(FSDPEngine):
        def __init__(self):
            self.ulysses_sequence_parallel_size = 1
            self.scaler = None

        def get_data_parallel_group(self):
            return None

        def get_data_parallel_size(self):
            return 1

        def _gradient_sync_context(self, is_last_micro_batch: bool):
            return nullcontext()

        def forward_step(self, micro_batch, loss_function, forward_only):
            captured["engine_batch_num_tokens"] = micro_batch["batch_num_tokens"]
            loss, metrics = loss_function(model_output={"log_probs": leaf_log_probs}, data=micro_batch)
            captured["pg_loss_is_finite"] = bool(torch.isfinite(loss).item())
            captured["pg_loss"] = _float_safe(loss.item())
            return loss, {"metrics": metrics}

    engine = _CpuFSDPEngineStub()
    loss_fn = functools.partial(ppo_loss, config=actor_cfg)

    with (
        patch.object(fsdp_mod, "get_device_id", return_value="cpu"),
        patch.object(torch.distributed, "all_reduce", side_effect=lambda tensor, **kw: None),
        patch.object(fsdp_mod, "prepare_micro_batches", side_effect=lambda data, **kw: ([data], [list(range(len(samples)))])),
        patch.object(fsdp_mod, "postprocess_batch_func", side_effect=lambda output_lst, indices, data: output_lst),
    ):
        engine.forward_backward_batch(data=data, loss_function=loss_fn, forward_only=False)

    grad_fin, grad_list = _tensor_list_safe(leaf_log_probs.grad) if leaf_log_probs.grad is not None else (False, [])
    rm = data["response_mask"]
    lm = data["loss_mask"]
    adv = data["advantages"]
    return {
        "rm_values": rm.values().detach().cpu().tolist() if rm.is_nested else rm.detach().cpu().tolist(),
        "lm_values": lm.values().detach().cpu().tolist() if lm.is_nested else lm.detach().cpu().tolist(),
        "lm_offsets": lm.offsets().detach().cpu().tolist() if lm.is_nested else None,
        "adv_values": adv.values().detach().cpu().tolist() if adv.is_nested else adv.detach().cpu().tolist(),
        "engine_batch_num_tokens": captured.get("engine_batch_num_tokens"),
        "pg_loss_is_finite": captured.get("pg_loss_is_finite"),
        "pg_loss": captured.get("pg_loss"),
        "grad_is_finite": grad_fin,
        "grad": grad_list,
    }


def run_tq_suite(payload: dict[str, Any]) -> dict[str, Any]:
    import ray
    import transfer_queue as tq
    from transfer_queue import KVBatchMeta
    from verl.utils.tensor.tensordict_utils import list_of_dict_to_tensordict

    make_trainer = _make_trainer_factory()
    num_cpus = min(4, max(2, os.cpu_count() or 2))
    if not ray.is_initialized():
        ray.init(
            include_dashboard=False,
            num_cpus=num_cpus,
            object_store_memory=128 * 1024 * 1024,
            logging_level="ERROR",
            ignore_reinit_error=True,
        )
    tq.init()
    cases_obs: dict[str, Any] = {}
    inputs = payload["cases"]
    try:
        for cid in (
            "rs_sync_equal_len_random",
            "rs_sync_variable_len_jagged_random",
            "rs_sync_overwrite_semantics_preexisting_mask",
        ):
            t0 = time.monotonic()
            try:
                obs = _run_tq_mask_case(tq, KVBatchMeta, list_of_dict_to_tensordict, make_trainer, inputs[cid])
                cases_obs[cid] = {"ok": True, "elapsed_sec": round(time.monotonic() - t0, 3), "obs": obs}
            except BaseException as exc:
                cases_obs[cid] = {
                    "ok": False,
                    "elapsed_sec": round(time.monotonic() - t0, 3),
                    "error": f"{type(exc).__name__}: {exc}",
                    "traceback": traceback.format_exc()[-1500:],
                }

        # Real E2E engine denominator + fully rejected batch case
        t0 = time.monotonic()
        try:
            e2e_in = inputs["rs_e2e_engine_denominator_and_fully_rejected"]
            obs_partial = _run_e2e_engine_scenario(
                tq, KVBatchMeta, list_of_dict_to_tensordict, make_trainer, e2e_in["partial"]
            )
            obs_full = _run_e2e_engine_scenario(
                tq, KVBatchMeta, list_of_dict_to_tensordict, make_trainer, e2e_in["fully_rejected"]
            )
            cases_obs["rs_e2e_engine_denominator_and_fully_rejected"] = {
                "ok": True,
                "elapsed_sec": round(time.monotonic() - t0, 3),
                "obs": {"partial": obs_partial, "fully_rejected": obs_full},
            }
        except BaseException as exc:
            cases_obs["rs_e2e_engine_denominator_and_fully_rejected"] = {
                "ok": False,
                "elapsed_sec": round(time.monotonic() - t0, 3),
                "error": f"{type(exc).__name__}: {exc}",
                "traceback": traceback.format_exc()[-1500:],
            }

        # Inactive RS preservation across 3 modes
        t0 = time.monotonic()
        try:
            sub_obs = {}
            for sub_name, sub_spec in inputs["non_rs_preserves_loss_mask_random"]["scenarios"].items():
                sub_obs[sub_name] = _run_tq_mask_case(
                    tq, KVBatchMeta, list_of_dict_to_tensordict, make_trainer, sub_spec
                )
            cases_obs["non_rs_preserves_loss_mask_random"] = {
                "ok": True,
                "elapsed_sec": round(time.monotonic() - t0, 3),
                "obs": {"scenarios": sub_obs},
            }
        except BaseException as exc:
            cases_obs["non_rs_preserves_loss_mask_random"] = {
                "ok": False,
                "elapsed_sec": round(time.monotonic() - t0, 3),
                "error": f"{type(exc).__name__}: {exc}",
                "traceback": traceback.format_exc()[-1500:],
            }
    finally:
        try:
            tq.close()
        finally:
            ray.shutdown()

    return cases_obs


def _eval_agg_with_grad(
    loss_mat_vals: list[list[float]],
    mask_vals: list[list[float]],
    *,
    loss_agg_mode: str = "token-mean",
    batch_num_tokens: Any = None,
    dp_size: int = 1,
    dtype: torch.dtype = torch.float32,
) -> dict[str, Any]:
    loss_mat = torch.tensor(loss_mat_vals, dtype=dtype, requires_grad=True)
    loss_mask = torch.tensor(mask_vals, dtype=dtype)
    kwargs: dict[str, Any] = {"loss_agg_mode": loss_agg_mode, "dp_size": dp_size}
    if batch_num_tokens is not None:
        kwargs["batch_num_tokens"] = batch_num_tokens
    loss = agg_loss(loss_mat, loss_mask, **kwargs)
    loss_fin = bool(torch.isfinite(loss).item())
    loss_val = _float_safe(loss.item())
    loss.backward()
    grad_fin, grad_list = _tensor_list_safe(loss_mat.grad)
    return {
        "loss_is_finite": loss_fin,
        "loss": loss_val,
        "grad_is_finite": grad_fin,
        "grad": grad_list,
    }


def run_agg_suite(payload: dict[str, Any]) -> dict[str, Any]:
    cases_obs: dict[str, Any] = {}
    inputs = payload["cases"]

    # Case 6: agg_zero_python_scalar
    t0 = time.monotonic()
    try:
        spec = inputs["agg_zero_python_scalar"]
        obs = {
            "int_zero_dp1": _eval_agg_with_grad(spec["loss_mat"], spec["zero_mask"], batch_num_tokens=0, dp_size=1),
            "float_zero_dp1": _eval_agg_with_grad(spec["loss_mat"], spec["zero_mask"], batch_num_tokens=0.0, dp_size=1),
            "int_zero_dpN": _eval_agg_with_grad(
                spec["loss_mat"], spec["zero_mask"], batch_num_tokens=0, dp_size=spec["dp_size"]
            ),
        }
        cases_obs["agg_zero_python_scalar"] = {"ok": True, "elapsed_sec": round(time.monotonic() - t0, 3), "obs": obs}
    except BaseException as exc:
        cases_obs["agg_zero_python_scalar"] = {
            "ok": False,
            "elapsed_sec": round(time.monotonic() - t0, 3),
            "error": f"{type(exc).__name__}: {exc}",
        }

    # Case 7: agg_zero_tensor_and_fx_trace
    t0 = time.monotonic()
    try:
        from torch.fx.experimental.proxy_tensor import make_fx

        spec = inputs["agg_zero_tensor_and_fx_trace"]
        obs_t_int = _eval_agg_with_grad(
            spec["loss_mat"], spec["zero_mask"], batch_num_tokens=torch.tensor(0, dtype=torch.int64), dp_size=1
        )
        obs_t_float = _eval_agg_with_grad(
            spec["loss_mat"],
            spec["zero_mask"],
            batch_num_tokens=torch.tensor(0.0, dtype=torch.float32),
            dp_size=spec["dp_size"],
        )

        def traced_fn(lm_mat, lmask, bnt):
            return agg_loss(lm_mat, lmask, loss_agg_mode="token-mean", batch_num_tokens=bnt)

        pos_mat = torch.tensor(spec["trace_pos_mat"], dtype=torch.float32)
        pos_mask = torch.tensor(spec["trace_pos_mask"], dtype=torch.float32)
        pos_bnt = torch.tensor(float(spec["trace_pos_bnt"]), dtype=torch.float32)
        gm = make_fx(traced_fn)(pos_mat, pos_mask, pos_bnt)
        traced_pos = gm(pos_mat, pos_mask, pos_bnt)
        traced_zero = gm(pos_mat, torch.zeros_like(pos_mask), torch.tensor(0.0, dtype=torch.float32))
        cases_obs["agg_zero_tensor_and_fx_trace"] = {
            "ok": True,
            "elapsed_sec": round(time.monotonic() - t0, 3),
            "obs": {
                "tensor_int_zero": obs_t_int,
                "tensor_float_zero": obs_t_float,
                "fx_traced_pos_is_finite": bool(torch.isfinite(traced_pos).item()),
                "fx_traced_pos": _float_safe(traced_pos.item()),
                "fx_traced_zero_is_finite": bool(torch.isfinite(traced_zero).item()),
                "fx_traced_zero": _float_safe(traced_zero.item()),
            },
        }
    except BaseException as exc:
        cases_obs["agg_zero_tensor_and_fx_trace"] = {
            "ok": False,
            "elapsed_sec": round(time.monotonic() - t0, 3),
            "error": f"{type(exc).__name__}: {exc}",
        }

    # Case 8: agg_zero_none_denom
    t0 = time.monotonic()
    try:
        spec = inputs["agg_zero_none_denom"]
        obs = _eval_agg_with_grad(spec["loss_mat"], spec["zero_mask"], batch_num_tokens=None, dp_size=1)
        cases_obs["agg_zero_none_denom"] = {"ok": True, "elapsed_sec": round(time.monotonic() - t0, 3), "obs": obs}
    except BaseException as exc:
        cases_obs["agg_zero_none_denom"] = {
            "ok": False,
            "elapsed_sec": round(time.monotonic() - t0, 3),
            "error": f"{type(exc).__name__}: {exc}",
        }

    # Case 9: agg_positive_dp_size_and_validation
    t0 = time.monotonic()
    try:
        spec = inputs["agg_positive_dp_size_and_validation"]
        obs_scalar = _eval_agg_with_grad(
            spec["loss_mat"], spec["loss_mask"], batch_num_tokens=spec["bnt_scalar"], dp_size=1
        )
        obs_tensor = _eval_agg_with_grad(
            spec["loss_mat"],
            spec["loss_mask"],
            batch_num_tokens=torch.tensor(spec["bnt_scalar"], dtype=torch.float32),
            dp_size=1,
        )
        obs_none = _eval_agg_with_grad(spec["loss_mat"], spec["loss_mask"], batch_num_tokens=None, dp_size=1)
        obs_dp = _eval_agg_with_grad(
            spec["loss_mat"], spec["loss_mask"], batch_num_tokens=spec["bnt_dp"], dp_size=spec["dp_size"]
        )
        wide_count = spec["wide_count"]
        wide_count_obs = {
            label: _eval_agg_with_grad(
                spec["wide_loss_mat"],
                spec["wide_mask"],
                batch_num_tokens=count,
                dp_size=spec["dp_size"],
                dtype=torch.float16,
            )
            for label, count in (
                ("wide_python_count", wide_count),
                ("wide_tensor_count", torch.tensor(wide_count, dtype=torch.int64)),
            )
        }
        dp_none_raised_value_error = False
        try:
            agg_loss(
                torch.tensor(spec["loss_mat"], dtype=torch.float32),
                torch.tensor(spec["loss_mask"], dtype=torch.float32),
                loss_agg_mode="token-mean",
                dp_size=spec["dp_size"],
            )
        except ValueError:
            dp_none_raised_value_error = True

        cases_obs["agg_positive_dp_size_and_validation"] = {
            "ok": True,
            "elapsed_sec": round(time.monotonic() - t0, 3),
            "obs": {
                "scalar": obs_scalar,
                "tensor": obs_tensor,
                "none_dp1": obs_none,
                "dp_scaled": obs_dp,
                **wide_count_obs,
                "dp_none_raised_value_error": dp_none_raised_value_error,
            },
        }
    except BaseException as exc:
        cases_obs["agg_positive_dp_size_and_validation"] = {
            "ok": False,
            "elapsed_sec": round(time.monotonic() - t0, 3),
            "error": f"{type(exc).__name__}: {exc}",
        }

    # Case 10: agg_other_modes_preserved
    t0 = time.monotonic()
    try:
        spec = inputs["agg_other_modes_preserved"]
        mat = torch.tensor(spec["loss_mat"], dtype=torch.float32)
        mask = torch.tensor(spec["loss_mask"], dtype=torch.float32)
        cases_obs["agg_other_modes_preserved"] = {
            "ok": True,
            "elapsed_sec": round(time.monotonic() - t0, 3),
            "obs": {
                "token_sum": _float_safe(agg_loss(mat, mask, loss_agg_mode="token-sum", dp_size=spec["dp_size"]).item()),
                "seq_mean_token_sum": _float_safe(agg_loss(mat, mask, loss_agg_mode="seq-mean-token-sum").item()),
                "seq_mean_token_mean": _float_safe(agg_loss(mat, mask, loss_agg_mode="seq-mean-token-mean").item()),
            },
        }
    except BaseException as exc:
        cases_obs["agg_other_modes_preserved"] = {
            "ok": False,
            "elapsed_sec": round(time.monotonic() - t0, 3),
            "error": f"{type(exc).__name__}: {exc}",
        }

    return cases_obs


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True)
    parser.add_argument("--output-fd", required=True, type=int)
    args = parser.parse_args()

    payload = json.loads(Path(args.input).read_text(encoding="utf-8"))
    suite_name = payload["suite"]
    if suite_name == "tq_suite":
        cases_obs = run_tq_suite(payload)
    elif suite_name == "agg_suite":
        cases_obs = run_agg_suite(payload)
    else:
        raise ValueError(f"unknown suite: {suite_name!r}")

    out = {
        "run_nonce": payload["run_nonce"],
        "suite": suite_name,
        "cases": cases_obs,
    }
    with os.fdopen(args.output_fd, "w", encoding="utf-8") as pipe:
        json.dump(out, pipe, allow_nan=False)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
