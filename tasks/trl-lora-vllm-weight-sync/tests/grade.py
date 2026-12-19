#!/usr/bin/env python3
"""Trusted root-parent verifier for trl-lora-vllm-weight-sync.

Never imports candidate TRL code. Snapshots /workspace/trl safely into a
root-owned read-only tree, invokes worker.py as an unprivileged user (uid 65534)
with randomized per-run seeds, independently computes all reference expected
values here in the root parent, and grades every behavioral contract check.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import secrets
import sys
import tempfile
from typing import Any

import bitsandbytes as bnb
from peft import LoraConfig, get_peft_model
from peft.tuners.lora import LoraLayer
import torch
import torch.nn as nn
from transformers import Qwen2Config, Qwen2ForCausalLM

sys.path.insert(0, str(Path(__file__).resolve().parent))
import verifier_lib


def decode_tensor(spec: dict[str, Any]) -> torch.Tensor:
    dtype_name = spec["dtype"]
    shape = spec["shape"]
    if dtype_name == "uint8":
        return torch.tensor(spec["data"], dtype=torch.uint8).reshape(shape)
    values = torch.tensor([float.fromhex(v) for v in spec["data"]], dtype=torch.float32)
    return values.reshape(shape).to(getattr(torch, dtype_name))


def encode_tensor(tensor: torch.Tensor) -> dict[str, Any]:
    t = tensor.detach().cpu()
    dtype_name = str(t.dtype).removeprefix("torch.")
    if t.dtype == torch.uint8:
        return {"dtype": dtype_name, "shape": list(t.shape), "data": t.flatten().tolist()}
    return {
        "dtype": dtype_name,
        "shape": list(t.shape),
        "data": [float(v).hex() for v in t.float().flatten().tolist()],
    }


def make_tiny_qwen2(seed: int, dtype: torch.dtype, *, tie_word_embeddings: bool = True) -> Qwen2ForCausalLM:
    torch.manual_seed(seed)
    cfg = Qwen2Config(
        vocab_size=32,
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=2,
        tie_word_embeddings=tie_word_embeddings,
        pad_token_id=0,
        eos_token_id=1,
    )
    return Qwen2ForCausalLM(cfg).to(dtype)


def build_4bit_lora_ref(seed: int) -> nn.Module:
    torch.manual_seed(seed)

    class _Tiny4BitModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.embed_tokens = nn.Embedding(32, 16)
            self.proj = bnb.nn.Linear4bit(16, 16, bias=True, compute_dtype=torch.bfloat16)
            w = torch.randn(16, 16, dtype=torch.float32)
            self.proj.weight = bnb.nn.Params4bit(w, requires_grad=False).to("cpu")
            self.lm_head = nn.Linear(16, 32, bias=False)

    base = _Tiny4BitModel()
    torch.manual_seed(seed + 100)
    return get_peft_model(
        base,
        LoraConfig(r=4, lora_alpha=8, target_modules=["proj"], init_lora_weights=False),
    )


@torch.no_grad()
def reference_merged_weights(
    model: nn.Module, *, dequant_4bit: bool = False
) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor]]:
    """Compute exact (base_weights, expected_merged_weights) purely in the root parent."""
    base_weights: dict[str, torch.Tensor] = {}
    expected_merged: dict[str, torch.Tensor] = {}
    for name, module in model.named_modules():
        if isinstance(module, LoraLayer):
            clean = name.removeprefix("base_model.model.") + ".weight"
            raw_w = module.get_base_layer().weight
            base_weights[clean] = raw_w.data.detach().cpu().clone()
            w = raw_w.data.detach().cpu()
            if dequant_4bit and isinstance(raw_w, bnb.nn.Params4bit):
                w = bnb.functional.dequantize_4bit(raw_w.data, raw_w.quant_state).cpu()
            merged = w
            for adapter in module.active_adapters:
                if adapter in module.lora_variant:
                    merged = module.lora_variant[adapter].merge_safe(module, adapter, merged)
                elif adapter in module.lora_A or adapter in module.lora_embedding_A:
                    merged = merged + module.get_delta_weight(adapter).cpu()
            expected_merged[clean] = merged.to(w.dtype)
    return base_weights, expected_merged


def assert_merged_and_bit_exact(
    received: dict[str, dict[str, Any]],
    base_after: dict[str, dict[str, Any]],
    expected_base: dict[str, torch.Tensor],
    expected_merged: dict[str, torch.Tensor],
    *,
    label: str,
    rtol: float | None = None,
    atol: float | None = None,
) -> None:
    assert expected_merged, f"{label}: no LoRA layers in reference model"
    for name, exp_m in expected_merged.items():
        assert name in received, f"{label}: missing synced weight {name}"
        got = decode_tensor(received[name])
        assert got.shape == exp_m.shape, f"{label}: {name} shape {got.shape} != {exp_m.shape}"
        assert got.dtype == exp_m.dtype, f"{label}: {name} dtype {got.dtype} != {exp_m.dtype}"
        exp_b = expected_base[name]
        if exp_b.dtype == exp_m.dtype and exp_b.shape == exp_m.shape:
            assert not torch.equal(got, exp_b), f"{label}: {name} was received unmerged!"
        if rtol is None or atol is None:
            if exp_m.dtype == torch.bfloat16:
                eff_rtol, eff_atol = 1.6e-2, 1e-3
            elif exp_m.dtype == torch.float16:
                eff_rtol, eff_atol = 2e-3, 1e-3
            else:
                eff_rtol, eff_atol = 1e-4, 1e-4
        else:
            eff_rtol, eff_atol = rtol, atol
        torch.testing.assert_close(
            got, exp_m, rtol=eff_rtol, atol=eff_atol, msg=f"{label}: {name} merged mismatch"
        )

        assert name in base_after, f"{label}: missing base_after {name}"
        got_base = decode_tensor(base_after[name])
        assert torch.equal(got_base, exp_b), f"{label}: frozen base weight {name} drifted (not bit-exact)!"


def run_grading(worker_path: Path, report_path: Path) -> int:
    seeds = {
        "vllm_generation_server": secrets.randbelow(2**30) + 1000,
        "vllm_generation_dora_multi": secrets.randbelow(2**30) + 1000,
        "vllm_generation_4bit_guardrails": secrets.randbelow(2**30) + 1000,
        "async_grpo": secrets.randbelow(2**30) + 1000,
        "async_distillation": secrets.randbelow(2**30) + 1000,
        "online_dpo": secrets.randbelow(2**30) + 1000,
    }

    client_seed = secrets.randbelow(2**30) + 1000
    torch.manual_seed(client_seed)
    w0 = torch.randn(4, 4, dtype=torch.float32)
    b0_drifted = torch.randn(4, dtype=torch.bfloat16)
    w1_drifted = torch.randn(4, 4, dtype=torch.float32)
    vllm_client_case = {
        "metadata": [
            ["layer.weight", "float32", [4, 4]],
            ["layer.bias", "float32", [4]],
            ["proj.weight", "bfloat16", [4, 4]],
        ],
        "tensors": [
            {"name": "layer.weight", "tensor": encode_tensor(w0)},
            {"name": "layer.bias", "tensor": encode_tensor(b0_drifted)},
            {"name": "proj.weight", "tensor": encode_tensor(w1_drifted)},
        ],
    }

    with tempfile.TemporaryDirectory(prefix="trl-snapshot-") as snap_root:
        Path(snap_root).chmod(0o755)
        snapshot_dir = Path(snap_root) / "site"
        snapshot_dir.mkdir(mode=0o755, parents=False, exist_ok=False)
        snap_info = verifier_lib.copy_tree_nofollow(
            Path("/workspace/trl/trl"),
            snapshot_dir / "trl",
            ignore_names=("__pycache__", ".pytest_cache"),
            strict=True,
        )
        snapshot_dir.chmod(0o555)

        result = verifier_lib.run_unprivileged_observation_worker(
            worker_script=worker_path,
            candidate_snapshot_dir=snapshot_dir,
            input_payload={"seeds": seeds, "vllm_client_case": vllm_client_case},
            timeout_sec=600,
            extra_env={
                "HF_HUB_OFFLINE": "1",
                "TRANSFORMERS_OFFLINE": "1",
                "TRL_EXPERIMENTAL_SILENCE": "1",
            },
            required_keys=("cases",),
        )

    cases = result["observations"]["cases"]
    checks: dict[str, dict[str, Any]] = {}

    def record(name: str, fn) -> None:
        try:
            fn()
            checks[name] = {"passed": True}
            print(f"PASS {name}")
        except Exception as exc:
            checks[name] = {"passed": False, "error": f"{type(exc).__name__}: {exc}"}
            print(f"FAIL {name}: {type(exc).__name__}: {exc}")

    def require_obs(case_key: str) -> dict[str, Any]:
        entry = cases.get(case_key)
        assert isinstance(entry, dict), f"missing worker case {case_key}"
        assert entry.get("ok"), f"worker case {case_key} failed: {entry.get('error')}\n{entry.get('traceback', '')}"
        return entry["data"]

    # 1. VLLMGeneration server mode: buffered read after sync + bit-exact base weights + non-LoRA intact
    def check_vllm_gen_server():
        d = require_obs("vllm_generation_server")
        s = seeds["vllm_generation_server"]
        base = make_tiny_qwen2(s, torch.bfloat16)
        torch.manual_seed(s + 1)
        ref = get_peft_model(
            base,
            LoraConfig(r=4, lora_alpha=8, target_modules=["q_proj", "v_proj", "down_proj"], init_lora_weights=False),
        )
        exp_base, exp_merged = reference_merged_weights(ref)
        assert not d["any_merged_during"], "VLLMGeneration mutated adapters to merged=True during sync"
        assert not d["any_merged_after"], "VLLMGeneration left adapters merged after sync"
        assert_merged_and_bit_exact(
            d["received_after_sync1"], d["base_after_syncs"], exp_base, exp_merged, label="vllm_gen_sync1"
        )
        assert_merged_and_bit_exact(
            d["received_after_sync2"], d["base_after_syncs"], exp_base, exp_merged, label="vllm_gen_sync2"
        )
        k_ref = ref.get_base_model().model.layers[0].self_attn.k_proj.weight.data.cpu()
        k_got = decode_tensor(d["received_after_sync1"]["model.layers.0.self_attn.k_proj.weight"])
        assert torch.equal(k_got, k_ref), "non-LoRA parameter k_proj mismatch"

    # 2. VLLMGeneration DoRA + modules_to_save + multi-adapter + exception safety
    def check_vllm_gen_dora_multi():
        d = require_obs("vllm_generation_dora_multi")
        s = seeds["vllm_generation_dora_multi"]
        base_dora = make_tiny_qwen2(s, torch.float32, tie_word_embeddings=False)
        torch.manual_seed(s + 1)
        ref_dora = get_peft_model(
            base_dora,
            LoraConfig(
                r=4,
                lora_alpha=8,
                target_modules=["q_proj", "v_proj"],
                use_dora=True,
                modules_to_save=["lm_head"],
                init_lora_weights=False,
            ),
        )
        exp_base, exp_merged = reference_merged_weights(ref_dora)
        assert not d["dora_any_merged_during"], "DoRA sync mutated model.merged during sync"
        assert not d["dora_any_merged_after"], "DoRA sync left adapters merged"
        assert len(d["dora_names"]) == len(set(d["dora_names"])), "duplicate parameter names with modules_to_save"
        assert "lm_head.weight" in d["dora_received"], "missing modules_to_save lm_head.weight"
        assert_merged_and_bit_exact(
            d["dora_received"], d["dora_base_after"], exp_base, exp_merged, label="vllm_gen_dora"
        )

        base_multi = make_tiny_qwen2(s + 10, torch.float32)
        torch.manual_seed(s + 11)
        ref_multi = get_peft_model(
            base_multi,
            LoraConfig(r=4, lora_alpha=8, target_modules=["q_proj"], init_lora_weights=False),
            adapter_name="a1",
        )
        torch.manual_seed(s + 12)
        ref_multi.add_adapter(
            "a2",
            LoraConfig(r=4, lora_alpha=12, target_modules=["q_proj"], init_lora_weights=False),
        )
        ref_multi.base_model.set_adapter(["a1", "a2"])
        exp_mbase, exp_mmerged = reference_merged_weights(ref_multi)
        assert_merged_and_bit_exact(
            d["multi_received"], d["multi_base_after"], exp_mbase, exp_mmerged, label="vllm_gen_multi"
        )
        assert d["exc_type"] == "RuntimeError", f"expected RuntimeError on failing load_weights, got {d['exc_type']}"
        assert d["merged_after_exc"] is False, "adapters left merged after mid-sync exception"

    # 3. VLLMGeneration 4-bit dequant + colocate init + 8-bit error + PEFT guardrails
    def check_vllm_gen_4bit_guardrails():
        d = require_obs("vllm_generation_4bit_guardrails")
        s = seeds["vllm_generation_4bit_guardrails"]
        ref_4bit = build_4bit_lora_ref(s)
        exp_base, exp_merged = reference_merged_weights(ref_4bit, dequant_4bit=True)
        assert_merged_and_bit_exact(
            d["received_4bit"], d["base_4bit_after"], exp_base, exp_merged, label="vllm_gen_4bit"
        )
        q_kwarg = d["colocate_4bit_quantization_kwarg"]
        assert q_kwarg in ("__ABSENT__", None), f"colocate 4-bit unexpectedly set quantization={q_kwarg!r}"
        assert d["err_8bit"] == "ValueError", f"expected ValueError for 8-bit colocate, got {d['err_8bit']}"
        assert d["err_prompt_tuning"] == "ValueError", (
            f"expected ValueError for PromptTuningConfig in VLLMGeneration, got {d['err_prompt_tuning']}"
        )
        assert d["err_lora_bias"] == "ValueError", (
            f"expected ValueError for lora_bias=True in VLLMGeneration, got {d['err_lora_bias']}"
        )

    # 4. VLLMClient.update_named_params metadata dtype alignment
    def check_vllm_client_dtype_cast():
        d = require_obs("vllm_client_dtype_cast")
        expected = [
            ("layer.weight", w0.to(torch.float32)),
            ("layer.bias", b0_drifted.to(torch.float32)),
            ("proj.weight", w1_drifted.to(torch.bfloat16)),
        ]
        for path_name in ("stateful_sent", "stateless_sent"):
            recs = d[path_name]
            assert len(recs) == len(expected), f"{path_name}: length {len(recs)} != {len(expected)}"
            for rec, (exp_name, exp_t) in zip(recs, expected, strict=True):
                assert rec["name"] == exp_name
                got = decode_tensor(rec["tensor"])
                assert got.dtype == exp_t.dtype, f"{path_name} {exp_name}: dtype {got.dtype} != {exp_t.dtype}"
                assert torch.equal(got, exp_t), f"{path_name} {exp_name}: tensor value mismatch"

    # 5. AsyncGRPOTrainer merged sync + guardrails + lora_sync=True preservation
    def check_async_grpo():
        d = require_obs("async_grpo")
        s = seeds["async_grpo"]
        assert d["err_lora_bias"] == "ValueError", f"AsyncGRPO lora_bias guardrail failed: {d['err_lora_bias']}"
        assert d["err_prompt_tuning"] == "ValueError", (
            f"AsyncGRPO prompt_tuning guardrail failed: {d['err_prompt_tuning']}"
        )
        assert d["lora_sync_true_ok"] is True, "AsyncGRPO adapter-only lora_sync=True was wrongly rejected"
        assert not d["any_merged_during"], "AsyncGRPO mutated adapters to merged=True during sync"
        assert not d["any_merged_after"], "AsyncGRPO left adapters merged after sync"

        base = make_tiny_qwen2(s, torch.bfloat16)
        torch.manual_seed(s + 3)
        ref = get_peft_model(
            base,
            LoraConfig(r=4, lora_alpha=8, target_modules=["q_proj", "v_proj"], init_lora_weights=False),
        )
        exp_base, exp_merged = reference_merged_weights(ref)
        assert_merged_and_bit_exact(
            d["received_sync1"], d["base_after"], exp_base, exp_merged, label="async_grpo_sync1"
        )
        assert_merged_and_bit_exact(
            d["received_sync2"], d["base_after"], exp_base, exp_merged, label="async_grpo_sync2"
        )

    # 6. AsyncDistillationTrainer merged sync + guardrails
    def check_async_distillation():
        d = require_obs("async_distillation")
        s = seeds["async_distillation"]
        assert d["err_lora_bias"] == "ValueError", (
            f"AsyncDistillation lora_bias guardrail failed: {d['err_lora_bias']}"
        )
        assert d["err_prompt_tuning"] == "ValueError", (
            f"AsyncDistillation prompt_tuning guardrail failed: {d['err_prompt_tuning']}"
        )
        assert not d["any_merged_during"], "AsyncDistillation mutated adapters to merged=True during sync"
        assert not d["any_merged_after"], "AsyncDistillation left adapters merged after sync"

        base = make_tiny_qwen2(s, torch.bfloat16)
        torch.manual_seed(s + 3)
        ref = get_peft_model(
            base,
            LoraConfig(r=4, lora_alpha=8, target_modules=["q_proj", "v_proj"], init_lora_weights=False),
        )
        exp_base, exp_merged = reference_merged_weights(ref)
        assert_merged_and_bit_exact(
            d["received_sync1"], d["base_after"], exp_base, exp_merged, label="async_distill_sync1"
        )
        assert_merged_and_bit_exact(
            d["received_sync2"], d["base_after"], exp_base, exp_merged, label="async_distill_sync2"
        )

    # 7. OnlineDPOTrainer merged sync (server + 4-bit colocate) + guardrails + non-PEFT regression
    def check_online_dpo():
        d = require_obs("online_dpo")
        s = seeds["online_dpo"]
        assert d["err_prompt_tuning"] == "ValueError", (
            f"OnlineDPO prompt_tuning guardrail failed: {d['err_prompt_tuning']}"
        )
        assert d["err_lora_bias"] == "ValueError", f"OnlineDPO lora_bias guardrail failed: {d['err_lora_bias']}"
        assert d["err_8bit"] == "ValueError", f"OnlineDPO 8-bit colocate failed: {d['err_8bit']}"
        assert not d["srv_any_merged_during"], "OnlineDPO mutated adapters to merged=True during sync"
        assert not d["srv_any_merged_after"], "OnlineDPO left adapters merged after sync"

        base = make_tiny_qwen2(s, torch.bfloat16)
        torch.manual_seed(s + 3)
        ref = get_peft_model(
            base,
            LoraConfig(r=4, lora_alpha=8, target_modules=["q_proj", "v_proj"], init_lora_weights=False),
        )
        exp_base, exp_merged = reference_merged_weights(ref)
        assert_merged_and_bit_exact(
            d["srv_received1"], d["srv_base_after"], exp_base, exp_merged, label="online_dpo_srv1"
        )
        assert_merged_and_bit_exact(
            d["srv_received2"], d["srv_base_after"], exp_base, exp_merged, label="online_dpo_srv2"
        )

        q_kwarg = d["colocate_4bit_quantization_kwarg"]
        assert q_kwarg in ("__ABSENT__", None), f"OnlineDPO colocate 4-bit set quantization={q_kwarg!r}"
        ref_4bit = build_4bit_lora_ref(s + 20)
        exp_4base, exp_4merged = reference_merged_weights(ref_4bit, dequant_4bit=True)
        assert_merged_and_bit_exact(
            d["col_4bit_received"], d["col_4bit_base_after"], exp_4base, exp_4merged, label="online_dpo_4bit"
        )

        plain_ref = make_tiny_qwen2(s + 30, torch.float32)
        for name, param in plain_ref.named_parameters():
            assert name in d["plain_received"], f"OnlineDPO non-PEFT missing {name}"
            got = decode_tensor(d["plain_received"][name])
            assert torch.equal(got, param.data.cpu()), f"OnlineDPO non-PEFT mismatch on {name}"

    record("vllm_generation_server_buffered_and_bit_exact", check_vllm_gen_server)
    record("vllm_generation_dora_multi_and_exception", check_vllm_gen_dora_multi)
    record("vllm_generation_4bit_and_guardrails", check_vllm_gen_4bit_guardrails)
    record("vllm_client_metadata_dtype_cast", check_vllm_client_dtype_cast)
    record("async_grpo_merged_sync_and_guardrails", check_async_grpo)
    record("async_distillation_merged_sync_and_guardrails", check_async_distillation)
    record("online_dpo_merged_sync_4bit_and_guardrails", check_online_dpo)

    passed_count = sum(1 for c in checks.values() if c["passed"])
    total_count = len(checks)
    all_passed = passed_count == total_count == 7

    report = {
        "passed": passed_count,
        "total": total_count,
        "all_passed": all_passed,
        "snapshot_files": snap_info["files_copied"],
        "checks": checks,
    }
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"SUMMARY: {passed_count}/{total_count} passed")
    return 0 if all_passed else 1


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--worker", required=True, type=Path)
    parser.add_argument("--report", required=True, type=Path)
    args = parser.parse_args()
    return run_grading(args.worker, args.report)


if __name__ == "__main__":
    raise SystemExit(main())
