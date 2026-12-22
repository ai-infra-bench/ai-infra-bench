#!/usr/bin/env python3
"""Trusted root-only verifier for verl-sharded-p2p-checkpoint-engine.

Copies the candidate verl package with copy_tree_nofollow, executes the
unprivileged observation worker (uid=65534), computes all expected values
and pass/fail checks strictly in the root parent, and atomically writes
mode-0644 reward.txt + reward.json.
"""

from __future__ import annotations

import argparse
import hashlib
import json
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


def _sha256_tensor(t: torch.Tensor) -> str:
    raw = t.detach().contiguous().cpu().view(-1).view(torch.uint8).numpy().tobytes()
    return hashlib.sha256(raw).hexdigest()


def _gen_tensor(seed: int, shape: list[int], dtype_str: str) -> torch.Tensor:
    g = torch.Generator(device="cpu")
    g.manual_seed(int(seed))
    dtype = getattr(torch, dtype_str.removeprefix("torch."))
    return torch.randn(shape, generator=g, dtype=torch.float32).to(dtype)


def _tensor_summary(t: torch.Tensor) -> dict[str, Any]:
    return {
        "shape": list(t.shape),
        "dtype": str(t.dtype),
        "sha256": _sha256_tensor(t),
    }


def _check_tensor_map(
    actual: dict[str, Any],
    expected: dict[str, torch.Tensor],
    prefix: str,
) -> list[str]:
    errs: list[str] = []
    if not isinstance(actual, dict):
        return [f"{prefix}: expected dict, got {type(actual).__name__}"]
    exp_keys = set(expected.keys())
    act_keys = set(actual.keys())
    if act_keys != exp_keys:
        missing = sorted(exp_keys - act_keys)
        extra = sorted(act_keys - exp_keys)
        errs.append(f"{prefix}: key mismatch missing={missing} extra={extra}")
        return errs
    for k, exp_t in sorted(expected.items()):
        exp_sum = _tensor_summary(exp_t)
        act_sum = actual[k]
        if act_sum != exp_sum:
            errs.append(f"{prefix}[{k}]: expected {exp_sum}, got {act_sum}")
    return errs


def build_challenge() -> dict[str, Any]:
    def _seed() -> int:
        return secrets.randbelow(1_000_000) + 1

    return {
        "run_nonce": secrets.token_hex(16),
        "scenarios": {
            "registry_and_guards": {},
            "multi_trainer_oversized": {
                "bucket_size": 1024,
                "tensors": [
                    {"name": "model.embed_tokens.weight", "shape": [32, 32], "dtype": "float32", "seed": _seed()},
                    {"name": "model.layers.0.input_layernorm.weight", "shape": [32], "dtype": "bfloat16", "seed": _seed()},
                    {"name": "model.layers.0.mlp.up_proj.weight", "shape": [16, 24], "dtype": "bfloat16", "seed": _seed()},
                    {"name": "lm_head.weight", "shape": [20, 32], "dtype": "bfloat16", "seed": _seed()},
                ],
            },
            "rank_local_tp2": {
                "bucket_size": 2048,
                "tensors": [
                    {"name": "model.layers.0.self_attn.q_proj.weight", "shape": [32, 32], "dtype": "bfloat16", "seed": _seed()},
                    {"name": "model.layers.0.self_attn.o_proj.weight", "shape": [32, 32], "dtype": "bfloat16", "seed": _seed()},
                    {"name": "model.layers.0.input_layernorm.weight", "shape": [32], "dtype": "bfloat16", "seed": _seed()},
                ],
            },
            "moe_and_megatron_grouped": {
                "fsdp_moe_tensors": [
                    {"name": "model.layers.0.input_layernorm.weight", "shape": [8], "dtype": "bfloat16", "seed": _seed()},
                    {"name": "model.layers.0.mlp.experts.gate_up_proj", "shape": [4, 16, 8], "dtype": "bfloat16", "seed": _seed()},
                    {"name": "model.layers.0.mlp.experts.down_proj", "shape": [4, 8, 8], "dtype": "bfloat16", "seed": _seed()},
                ],
                "megatron_2d_tensors": [
                    {"name": "model.layers.0.mlp.gate_proj.weight", "shape": [16, 16], "dtype": "bfloat16", "seed": _seed()},
                    {"name": "model.layers.0.input_layernorm.weight", "shape": [16], "dtype": "bfloat16", "seed": _seed()},
                ],
                "megatron_grouped_moe_tensors": [
                    {"name": "model.layers.0.input_layernorm.weight", "shape": [16], "dtype": "bfloat16", "seed": _seed()},
                    {"name": "model.layers.0.mlp.experts.gate_up_proj", "shape": [4, 16, 8], "dtype": "bfloat16", "seed": _seed()},
                    {"name": "model.layers.0.mlp.experts.down_proj", "shape": [4, 8, 8], "dtype": "bfloat16", "seed": _seed()},
                ],
            },
            "write_failure_and_retry": {
                "tensors": [
                    {"name": "model.layers.0.w", "shape": [16, 16], "dtype": "bfloat16", "seed": _seed()},
                ],
            },
            "asymmetric_peer_and_device_staging": {
                "tensors": [
                    {"name": "model.layers.0.w", "shape": [16, 16], "dtype": "bfloat16", "seed": _seed()},
                ],
            },
        },
    }


def check_registry_and_guards(obs: dict[str, Any], _cfg: dict[str, Any]) -> list[str]:
    errs: list[str] = []
    if not obs.get("has_sharded_p2p_in_registry"):
        errs.append("sharded_p2p missing from CheckpointEngineRegistry")
    if obs.get("has_sharded_nixl_in_registry"):
        errs.append("legacy sharded_nixl must be removed from CheckpointEngineRegistry")
    if not obs.get("exported_class_matches_registry"):
        errs.append("ShardedP2PCheckpointEngine export does not match registry entry")
    if not obs.get("layout_module_importable"):
        errs.append(f"sharded_p2p_layout not importable: {obs.get('layout_import_error')}")
    if not obs.get("layout_exports_build_bucket_layout"):
        errs.append("sharded_p2p_layout must export build_bucket_layout in __all__")
    if obs.get("lora_guard_exc") != "NotImplementedError":
        errs.append(
            f"validate_config should raise NotImplementedError for sharded_p2p+LoRA, "
            f"got {obs.get('lora_guard_exc')} ({obs.get('lora_guard_setup_error') or obs.get('lora_guard_msg')})"
        )
    return errs


def check_multi_trainer_oversized(obs: dict[str, Any], cfg: dict[str, Any]) -> list[str]:
    errs: list[str] = []
    expected = {
        spec["name"]: _gen_tensor(spec["seed"], spec["shape"], spec["dtype"]).to(torch.bfloat16)
        for spec in cfg["tensors"]
    }
    steps = obs.get("steps", [])
    if len(steps) != 3:
        return [f"expected 3 steps, got {len(steps)}"]
    meta_bytes = []
    for entry in steps:
        step = entry.get("step")
        if not entry.get("non_master_is_none"):
            errs.append(f"step {step}: non-master trainer should return None metrics")
        metrics = entry.get("master_metrics")
        if not isinstance(metrics, dict) or "checkpoint_engine/metadata_bytes" not in metrics:
            errs.append(f"step {step}: missing master metadata_bytes metric")
        else:
            meta_bytes.append(float(metrics["checkpoint_engine/metadata_bytes"]))
        gens = entry.get("generators", [])
        if len(gens) != 3:
            errs.append(f"step {step}: expected 3 generators, got {len(gens)}")
            continue
        for gi, g_out in enumerate(gens):
            errs.extend(_check_tensor_map(g_out, expected, f"step{step}.gen{gi}"))
    if len(meta_bytes) == 3 and not (meta_bytes[2] < meta_bytes[0]):
        errs.append(f"steady-state caching failed: step3 metadata_bytes={meta_bytes[2]} >= step1={meta_bytes[0]}")
    return errs


def check_rank_local_tp2(obs: dict[str, Any], cfg: dict[str, Any]) -> list[str]:
    errs: list[str] = []
    full = {
        spec["name"]: _gen_tensor(spec["seed"], spec["shape"], spec["dtype"])
        for spec in cfg["tensors"]
    }
    runs = obs.get("runs", {})
    for key in ("t1", "t2"):
        step_results = runs.get(key, [])
        if len(step_results) != 2:
            errs.append(f"{key}: expected 2 steps, got {len(step_results)}")
            continue
        for entry in step_results:
            step = entry.get("step")
            if entry.get("rank_local_metric") != 1.0:
                errs.append(f"{key}.step{step}: expected checkpoint_engine/rank_local == 1.0, got {entry.get('rank_local_metric')}")
            gens = entry.get("generators", [])
            if len(gens) != 2:
                errs.append(f"{key}.step{step}: expected 2 generators, got {len(gens)}")
                continue
            for tp_rank, g_out in enumerate(gens):
                exp = {
                    "model.layers.0.self_attn.q_proj.weight": full["model.layers.0.self_attn.q_proj.weight"][
                        tp_rank * 16 : (tp_rank + 1) * 16, :
                    ],
                    "model.layers.0.self_attn.o_proj.weight": full["model.layers.0.self_attn.o_proj.weight"][
                        :, tp_rank * 16 : (tp_rank + 1) * 16
                    ],
                    "model.layers.0.input_layernorm.weight": full["model.layers.0.input_layernorm.weight"],
                }
                errs.extend(_check_tensor_map(g_out, exp, f"{key}.step{step}.tp{tp_rank}"))
    return errs


def _expected_moe_for_ep(full: dict[str, torch.Tensor], ep_rank: int) -> dict[str, torch.Tensor]:
    gate_up = full["model.layers.0.mlp.experts.gate_up_proj"]  # [4, 16, 8]
    down = full["model.layers.0.mlp.experts.down_proj"]  # [4, 8, 8]
    exp: dict[str, torch.Tensor] = {
        "model.layers.0.input_layernorm.weight": full["model.layers.0.input_layernorm.weight"],
    }
    for e_idx in (ep_rank * 2, ep_rank * 2 + 1):
        exp[f"model.layers.0.mlp.experts.{e_idx}.gate_proj.weight"] = gate_up[e_idx, :8, :]
        exp[f"model.layers.0.mlp.experts.{e_idx}.up_proj.weight"] = gate_up[e_idx, 8:, :]
        exp[f"model.layers.0.mlp.experts.{e_idx}.down_proj.weight"] = down[e_idx, :, :]
    return exp


def check_moe_and_megatron_grouped(obs: dict[str, Any], cfg: dict[str, Any]) -> list[str]:
    errs: list[str] = []
    # Part A: FSDP fused MoE
    full_fsdp = {
        spec["name"]: _gen_tensor(spec["seed"], spec["shape"], spec["dtype"])
        for spec in cfg["fsdp_moe_tensors"]
    }
    fsdp_obs = obs.get("fsdp_moe", [])
    if len(fsdp_obs) != 2:
        errs.append(f"fsdp_moe: expected 2 generators, got {len(fsdp_obs)}")
    else:
        for ep_rank, g_out in enumerate(fsdp_obs):
            errs.extend(_check_tensor_map(g_out, _expected_moe_for_ep(full_fsdp, ep_rank), f"fsdp_moe.ep{ep_rank}"))

    # Part B: Megatron 2D HF-shard export
    full_mt = {
        spec["name"]: _gen_tensor(spec["seed"], spec["shape"], spec["dtype"])
        for spec in cfg["megatron_2d_tensors"]
    }
    mt_2d_obs = obs.get("megatron_2d", [])
    if len(mt_2d_obs) != 2:
        errs.append(f"megatron_2d: expected 2 steps, got {len(mt_2d_obs)}")
    else:
        for s_idx, gens in enumerate(mt_2d_obs, start=1):
            if len(gens) != 2:
                errs.append(f"megatron_2d.step{s_idx}: expected 2 generators, got {len(gens)}")
                continue
            for gi, g_out in enumerate(gens):
                errs.extend(_check_tensor_map(g_out, full_mt, f"megatron_2d.step{s_idx}.gen{gi}"))

    # Part C: Megatron grouped 3D MoE HF-shard export + ETP=2 coalescing + EP=2 ownership
    full_grp = {
        spec["name"]: _gen_tensor(spec["seed"], spec["shape"], spec["dtype"])
        for spec in cfg["megatron_grouped_moe_tensors"]
    }
    grp_obs = obs.get("megatron_grouped_moe", [])
    if len(grp_obs) != 2:
        errs.append(f"megatron_grouped_moe: expected 2 generators, got {len(grp_obs)}")
    else:
        for ep_rank, g_out in enumerate(grp_obs):
            errs.extend(
                _check_tensor_map(g_out, _expected_moe_for_ep(full_grp, ep_rank), f"megatron_grouped_moe.ep{ep_rank}")
            )
    return errs


def check_write_failure_and_retry(obs: dict[str, Any], cfg: dict[str, Any]) -> list[str]:
    errs: list[str] = []
    expected = {
        spec["name"]: _gen_tensor(spec["seed"], spec["shape"], spec["dtype"])
        for spec in cfg["tensors"]
    }
    first = obs.get("first_attempt", {})
    if first.get("send_exc") != "RuntimeError" or "injected P2P WRITE failure" not in str(first.get("send_exc_msg", "")):
        errs.append(f"expected RuntimeError on injected write failure, got {first}")
    if first.get("recv_done_prematurely") or first.get("yielded_count_on_fail", 0) != 0:
        errs.append(
            f"generator received premature ready notification after failed WRITE: "
            f"done={first.get('recv_done_prematurely')} yielded={first.get('yielded_count_on_fail')}"
        )
    if int(obs.get("retry_quiesce_calls", 0)) < 1:
        errs.append(f"expected p2p.quiesce() to be invoked before retry, got {obs.get('retry_quiesce_calls')}")
    errs.extend(_check_tensor_map(obs.get("retry_tensors", {}), expected, "retry"))
    return errs


def check_asymmetric_peer_and_device_staging(obs: dict[str, Any], cfg: dict[str, Any]) -> list[str]:
    errs: list[str] = []
    expected = {
        spec["name"]: _gen_tensor(spec["seed"], spec["shape"], spec["dtype"])
        for spec in cfg["tensors"]
    }
    errs.extend(_check_tensor_map(obs.get("endpoint_only_tensors", {}), expected, "endpoint_only"))
    if obs.get("endpoint_only_dev_alloc_calls") != [1024, 1024, 1024, 1024]:
        errs.append(f"expected 4 alloc_p2p_device(1024) calls, got {obs.get('endpoint_only_dev_alloc_calls')}")

    errs.extend(_check_tensor_map(obs.get("auto_host_roce_tensors", {}), expected, "auto_host_roce"))
    if obs.get("auto_host_roce_devices") != ["cpu", "cpu"]:
        errs.append(f"expected device='auto' to switch to ['cpu', 'cpu'], got {obs.get('auto_host_roce_devices')}")
    if obs.get("auto_host_roce_dev_alloc_calls") != []:
        errs.append(f"expected no device alloc on Host-RoCE-only auto, got {obs.get('auto_host_roce_dev_alloc_calls')}")
    if obs.get("auto_host_roce_host_alloc_calls") != [1024, 1024, 1024, 1024]:
        errs.append(f"expected 4 alloc_pinned_host(1024) calls, got {obs.get('auto_host_roce_host_alloc_calls')}")

    if obs.get("explicit_npu_exc") != "RuntimeError":
        errs.append(f"explicit device='npu' must raise RuntimeError on Host-RoCE-only, got {obs.get('explicit_npu_exc')}")
    if obs.get("explicit_npu_device_after") != "npu":
        errs.append(f"explicit device='npu' was mutated to {obs.get('explicit_npu_device_after')!r}")
    if obs.get("explicit_npu_host_alloc_calls") != []:
        errs.append(f"explicit device='npu' must not call alloc_pinned_host, got {obs.get('explicit_npu_host_alloc_calls')}")

    ipc = obs.get("large_weight_ipc", {})
    if ipc.get("moved_to_devices") != ["cuda:0"] or ipc.get("reduced_was_staged") != [True] or ipc.get("sent_count") != 1:
        errs.append(f"BucketedWeightSender._direct_send_large_weight failed to stage CPU weight to accelerator: {ipc}")
    return errs


SCENARIO_CHECKERS = {
    "registry_and_guards": check_registry_and_guards,
    "multi_trainer_oversized": check_multi_trainer_oversized,
    "rank_local_tp2": check_rank_local_tp2,
    "moe_and_megatron_grouped": check_moe_and_megatron_grouped,
    "write_failure_and_retry": check_write_failure_and_retry,
    "asymmetric_peer_and_device_staging": check_asymmetric_peer_and_device_staging,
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
