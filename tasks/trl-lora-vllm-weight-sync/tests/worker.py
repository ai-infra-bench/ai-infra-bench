#!/usr/bin/env python3
"""Unprivileged observation-only worker for trl-lora-vllm-weight-sync.

Runs candidate TRL code under uid 65534 with an isolated Python environment and
read-only candidate snapshot. Emits raw observations only; all expected values
and pass/fail verdicts are computed in the trusted root parent (grade.py).
"""

from __future__ import annotations

import argparse
from contextlib import ExitStack
import importlib
import json
import os
from pathlib import Path
import tempfile
from types import SimpleNamespace
from typing import Any
from unittest.mock import patch

import bitsandbytes as bnb
from datasets import Dataset
from peft import LoraConfig, PromptTuningConfig, TaskType, get_peft_model
from peft.tuners.lora import LoraLayer
from peft.tuners.tuners_utils import BaseTunerLayer
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace
import torch
import torch.nn as nn
from transformers import PreTrainedTokenizerFast, Qwen2Config, Qwen2ForCausalLM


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


def make_offline_tokenizer() -> PreTrainedTokenizerFast:
    vocab = {"<pad>": 0, "<eos>": 1, "<unk>": 2, "hello": 3, "world": 4, "test": 5, "ai": 6, "rl": 7}
    tok = Tokenizer(WordLevel(vocab=vocab, unk_token="<unk>"))
    tok.pre_tokenizer = Whitespace()
    fast = PreTrainedTokenizerFast(
        tokenizer_object=tok,
        pad_token="<pad>",
        eos_token="<eos>",
        unk_token="<unk>",
    )
    return fast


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
    model = Qwen2ForCausalLM(cfg).to(dtype)
    model.config._name_or_path = "tiny-offline-qwen2"
    model.name_or_path = "tiny-offline-qwen2"
    return model


def snapshot_base_weights(model: nn.Module) -> dict[str, dict[str, Any]]:
    out = {}
    for name, module in model.named_modules():
        if isinstance(module, LoraLayer):
            w = module.get_base_layer().weight
            clean_name = name.removeprefix("base_model.model.") + ".weight"
            out[clean_name] = encode_tensor(w.data)
    return out


def any_adapter_merged(model: nn.Module) -> bool:
    return any(isinstance(m, BaseTunerLayer) and bool(m.merged) for m in model.modules())


class _FakeAccelerator:
    def __init__(self, device: str = "cpu"):
        self.device = torch.device(device)
        self.is_main_process = True
        self.process_index = 0
        self.local_process_index = 0
        self.num_processes = 1
        self.state = SimpleNamespace(fsdp_plugin=None, deepspeed_plugin=None)
        self.distributed_type = "NO"

    def wait_for_everyone(self):
        return None

    def unwrap_model(self, model, *args, **kwargs):
        return model


def _build_4bit_lora_model(seed: int) -> nn.Module:
    """Build a small model with a real bitsandbytes Linear4bit + LoraLayer on CPU."""
    torch.manual_seed(seed)

    class _Tiny4BitModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.config = Qwen2Config(
                vocab_size=32,
                hidden_size=16,
                intermediate_size=32,
                num_hidden_layers=1,
                num_attention_heads=2,
                num_key_value_heads=2,
                tie_word_embeddings=False,
                pad_token_id=0,
                eos_token_id=1,
            )
            self.config._name_or_path = "tiny-4bit-model"
            self.name_or_path = "tiny-4bit-model"
            self.generation_config = SimpleNamespace(pad_token_id=0, eos_token_id=1)
            self.embed_tokens = nn.Embedding(32, 16)
            self.proj = bnb.nn.Linear4bit(16, 16, bias=True, compute_dtype=torch.bfloat16)
            w = torch.randn(16, 16, dtype=torch.float32)
            self.proj.weight = bnb.nn.Params4bit(w, requires_grad=False).to("cpu")
            self.lm_head = nn.Linear(16, 32, bias=False)

        def get_input_embeddings(self):
            return self.embed_tokens

        def get_output_embeddings(self):
            return self.lm_head

        def forward(self, input_ids=None, **kwargs):
            return self.lm_head(self.proj(self.embed_tokens(input_ids)))

    base = _Tiny4BitModel()
    torch.manual_seed(seed + 100)
    peft_model = get_peft_model(
        base,
        LoraConfig(r=4, lora_alpha=8, target_modules=["proj"], init_lora_weights=False),
    )
    peft_model.name_or_path = "tiny-4bit-model"
    return peft_model


def _build_8bit_model(seed: int) -> nn.Module:
    torch.manual_seed(seed)

    class _Tiny8BitModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.config = Qwen2Config(
                vocab_size=32,
                hidden_size=16,
                intermediate_size=32,
                num_hidden_layers=1,
                num_attention_heads=2,
                num_key_value_heads=2,
                tie_word_embeddings=False,
                pad_token_id=0,
                eos_token_id=1,
            )
            self.config._name_or_path = "tiny-8bit-model"
            self.name_or_path = "tiny-8bit-model"
            self.generation_config = SimpleNamespace(pad_token_id=0, eos_token_id=1)
            self.embed_tokens = nn.Embedding(32, 16)
            self.proj = bnb.nn.Linear8bitLt(16, 16, bias=False)
            self.lm_head = nn.Linear(16, 32, bias=False)

        def get_input_embeddings(self):
            return self.embed_tokens

        def get_output_embeddings(self):
            return self.lm_head

    return _Tiny8BitModel()


def observe_vllm_generation_server(seed: int) -> dict[str, Any]:
    vllm_gen_mod = importlib.import_module("trl.generation.vllm_generation")
    VLLMGeneration = vllm_gen_mod.VLLMGeneration

    base = make_tiny_qwen2(seed, torch.bfloat16)
    torch.manual_seed(seed + 1)
    model = get_peft_model(
        base,
        LoraConfig(r=4, lora_alpha=8, target_modules=["q_proj", "v_proj", "down_proj"], init_lora_weights=False),
    )
    tokenizer = make_offline_tokenizer()
    accel = _FakeAccelerator()

    buffered_refs: list[tuple[str, torch.Tensor]] = []
    merged_during_iter: list[bool] = []
    metadata_seen: list[Any] = []

    class _BufferedVLLMClient:
        def __init__(self, *args, **kwargs):
            pass

        def init_communicator(self, device=None):
            pass

        def update_named_params(self, metadata, named_params):
            metadata_seen.append(metadata)
            buffered_refs.clear()
            for name, tensor in named_params:
                merged_during_iter.append(any_adapter_merged(model))
                # Mimic vLLM's packer: hold tensor reference WITHOUT cloning until sync_weights returns.
                buffered_refs.append((name, tensor))

        def reset_prefix_cache(self):
            pass

    with ExitStack() as stack:
        stack.enter_context(patch.object(vllm_gen_mod, "is_vllm_available", lambda *a, **k: True))
        stack.enter_context(patch.object(vllm_gen_mod, "VLLMClient", _BufferedVLLMClient))
        stack.enter_context(patch("torch.accelerator.current_accelerator", lambda: SimpleNamespace(type="cpu")))
        if hasattr(torch.cpu, "current_device"):
            pass
        gen = VLLMGeneration(model, accel, tokenizer, mode="server", server_host="localhost")

        # Run two syncs to catch both buffered last-chunk unmerge (#8003) and repeated base-weight drift (#7423).
        gen.sync_weights()
        # Read buffered references strictly AFTER sync_weights returns!
        received_after_sync1 = {name: encode_tensor(t) for name, t in buffered_refs}
        gen.sync_weights()
        received_after_sync2 = {name: encode_tensor(t) for name, t in buffered_refs}

    return {
        "received_after_sync1": received_after_sync1,
        "received_after_sync2": received_after_sync2,
        "base_after_syncs": snapshot_base_weights(model),
        "any_merged_during": any(merged_during_iter),
        "any_merged_after": any_adapter_merged(model),
        "metadata_count": len(metadata_seen),
    }


def observe_vllm_generation_dora_multi_and_exception(seed: int) -> dict[str, Any]:
    vllm_gen_mod = importlib.import_module("trl.generation.vllm_generation")
    VLLMGeneration = vllm_gen_mod.VLLMGeneration

    tokenizer = make_offline_tokenizer()
    accel = _FakeAccelerator()

    # 1. DoRA + modules_to_save in colocate mode with buffered load_weights
    base_dora = make_tiny_qwen2(seed, torch.float32, tie_word_embeddings=False)
    torch.manual_seed(seed + 1)
    model_dora = get_peft_model(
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

    buffered_colocate: list[tuple[str, torch.Tensor]] = []
    merged_during_dora: list[bool] = []

    class _StubLLM:
        def __init__(self, **kwargs):
            self.init_kwargs = kwargs
            self.llm_engine = SimpleNamespace(
                model_executor=SimpleNamespace(
                    driver_worker=SimpleNamespace(
                        model_runner=SimpleNamespace(
                            model=SimpleNamespace(load_weights=self._load_weights)
                        )
                    )
                )
            )

        def _load_weights(self, items):
            for name, tensor in items:
                merged_during_dora.append(any_adapter_merged(model_dora))
                buffered_colocate.append((name, tensor))

        def sleep(self, level=2):
            pass

        def wake_up(self, tags=None):
            pass

        def reset_prefix_cache(self):
            pass

    with ExitStack() as stack:
        stack.enter_context(patch.object(vllm_gen_mod, "is_vllm_available", lambda *a, **k: True))
        stack.enter_context(patch.object(vllm_gen_mod, "LLM", _StubLLM, create=True))
        stack.enter_context(patch.object(vllm_gen_mod, "ensure_master_addr_port", lambda: None))
        gen_dora = VLLMGeneration(model_dora, accel, tokenizer, mode="colocate")
        gen_dora.sync_weights()
        dora_received = {name: encode_tensor(t) for name, t in buffered_colocate}
        dora_names = [name for name, _ in buffered_colocate]

    # 2. Multiple active adapters
    base_multi = make_tiny_qwen2(seed + 10, torch.float32)
    torch.manual_seed(seed + 11)
    model_multi = get_peft_model(
        base_multi,
        LoraConfig(r=4, lora_alpha=8, target_modules=["q_proj"], init_lora_weights=False),
        adapter_name="a1",
    )
    torch.manual_seed(seed + 12)
    model_multi.add_adapter(
        "a2",
        LoraConfig(r=4, lora_alpha=12, target_modules=["q_proj"], init_lora_weights=False),
    )
    model_multi.base_model.set_adapter(["a1", "a2"])

    buffered_multi: list[tuple[str, torch.Tensor]] = []

    class _StubLLMMulti(_StubLLM):
        def _load_weights(self, items):
            for name, tensor in items:
                buffered_multi.append((name, tensor))

    with ExitStack() as stack:
        stack.enter_context(patch.object(vllm_gen_mod, "is_vllm_available", lambda *a, **k: True))
        stack.enter_context(patch.object(vllm_gen_mod, "LLM", _StubLLMMulti, create=True))
        stack.enter_context(patch.object(vllm_gen_mod, "ensure_master_addr_port", lambda: None))
        gen_multi = VLLMGeneration(model_multi, accel, tokenizer, mode="colocate")
        gen_multi.sync_weights()
        multi_received = {name: encode_tensor(t) for name, t in buffered_multi}

    # 3. Exception mid-sync must leave adapters unmerged and base weights bit-exact
    class _RaisingLLM(_StubLLM):
        def _load_weights(self, items):
            raise RuntimeError("simulated transfer failure")

    merged_after_exc = None
    exc_type = None
    with ExitStack() as stack:
        stack.enter_context(patch.object(vllm_gen_mod, "is_vllm_available", lambda *a, **k: True))
        stack.enter_context(patch.object(vllm_gen_mod, "LLM", _RaisingLLM, create=True))
        stack.enter_context(patch.object(vllm_gen_mod, "ensure_master_addr_port", lambda: None))
        gen_exc = VLLMGeneration(model_multi, accel, tokenizer, mode="colocate")
        try:
            gen_exc.sync_weights()
        except Exception as e:
            exc_type = type(e).__name__
        merged_after_exc = any_adapter_merged(model_multi)

    return {
        "dora_received": dora_received,
        "dora_names": dora_names,
        "dora_base_after": snapshot_base_weights(model_dora),
        "dora_any_merged_during": any(merged_during_dora),
        "dora_any_merged_after": any_adapter_merged(model_dora),
        "multi_received": multi_received,
        "multi_base_after": snapshot_base_weights(model_multi),
        "exc_type": exc_type,
        "merged_after_exc": merged_after_exc,
    }


def observe_vllm_generation_4bit_and_guardrails(seed: int) -> dict[str, Any]:
    vllm_gen_mod = importlib.import_module("trl.generation.vllm_generation")
    VLLMGeneration = vllm_gen_mod.VLLMGeneration

    tokenizer = make_offline_tokenizer()
    accel = _FakeAccelerator()

    # 1. 4-bit LoRA server sync + colocate init kwargs
    model_4bit = _build_4bit_lora_model(seed)
    buffered_4bit: list[tuple[str, torch.Tensor]] = []
    captured_llm_kwargs: dict[str, Any] = {}

    class _BufferedVLLMClient:
        def __init__(self, *args, **kwargs):
            pass

        def init_communicator(self, device=None):
            pass

        def update_named_params(self, metadata, named_params):
            buffered_4bit.clear()
            for name, tensor in named_params:
                buffered_4bit.append((name, tensor))

        def reset_prefix_cache(self):
            pass

    class _CapturingLLM:
        def __init__(self, **kwargs):
            captured_llm_kwargs.update(kwargs)

        def sleep(self, level=2):
            pass

    with ExitStack() as stack:
        stack.enter_context(patch.object(vllm_gen_mod, "is_vllm_available", lambda *a, **k: True))
        stack.enter_context(patch.object(vllm_gen_mod, "VLLMClient", _BufferedVLLMClient))
        stack.enter_context(patch.object(vllm_gen_mod, "LLM", _CapturingLLM, create=True))
        stack.enter_context(patch.object(vllm_gen_mod, "ensure_master_addr_port", lambda: None))
        stack.enter_context(patch("torch.accelerator.current_accelerator", lambda: SimpleNamespace(type="cpu")))
        gen_srv = VLLMGeneration(model_4bit, accel, tokenizer, mode="server", server_host="localhost")
        gen_srv.sync_weights()
        received_4bit = {name: encode_tensor(t) for name, t in buffered_4bit}

        VLLMGeneration(model_4bit, accel, tokenizer, mode="colocate")

        # 8-bit must still raise ValueError in colocate mode
        model_8bit = _build_8bit_model(seed + 5)
        err_8bit = None
        try:
            VLLMGeneration(model_8bit, accel, tokenizer, mode="colocate")
        except Exception as e:
            err_8bit = type(e).__name__

        # Unsupported PEFT guardrails
        err_prompt_tuning = None
        try:
            m_pt = get_peft_model(
                make_tiny_qwen2(seed + 6, torch.float32),
                PromptTuningConfig(task_type=TaskType.CAUSAL_LM, num_virtual_tokens=4),
            )
            VLLMGeneration(m_pt, accel, tokenizer, mode="server", server_host="localhost")
        except Exception as e:
            err_prompt_tuning = type(e).__name__

        err_lora_bias = None
        try:
            m_lb = get_peft_model(
                make_tiny_qwen2(seed + 7, torch.float32),
                LoraConfig(r=4, lora_alpha=8, target_modules=["q_proj"], lora_bias=True),
            )
            VLLMGeneration(m_lb, accel, tokenizer, mode="server", server_host="localhost")
        except Exception as e:
            err_lora_bias = type(e).__name__

    return {
        "received_4bit": received_4bit,
        "base_4bit_after": snapshot_base_weights(model_4bit),
        "colocate_4bit_quantization_kwarg": captured_llm_kwargs.get("quantization", "__ABSENT__"),
        "err_8bit": err_8bit,
        "err_prompt_tuning": err_prompt_tuning,
        "err_lora_bias": err_lora_bias,
    }


def observe_vllm_client_dtype_cast(payload: dict[str, Any]) -> dict[str, Any]:
    vllm_client_mod = importlib.import_module("trl.generation.vllm_client")
    VLLMClient = vllm_client_mod.VLLMClient

    client = object.__new__(VLLMClient)
    client.base_url = "http://localhost:8000"
    client._updating_weights = True
    client.communicator = object()
    client._post = lambda *a, **k: SimpleNamespace(status_code=200)
    client._start_weight_update = lambda: None
    client._finish_weight_update = lambda: None

    metadata = payload["metadata"]
    stream_items = [(item["name"], decode_tensor(item["tensor"])) for item in payload["tensors"]]

    sent_records: list[dict[str, Any]] = []

    def _fake_broadcast_producer(iterator, group=None, src=0, post_iter_func=None):
        for item in iterator:
            name = item[0]
            tensor = post_iter_func(item) if post_iter_func is not None else item[1]
            sent_records.append({"name": name, "tensor": encode_tensor(tensor)})

    class _FakeNCCLArgs:
        def __init__(self, **kwargs):
            self.kwargs = kwargs

    class _FakeNCCLEngine:
        @staticmethod
        def trainer_send_weights(iterator, trainer_args=None):
            for name, tensor in iterator:
                sent_records.append({"name": name, "tensor": encode_tensor(tensor)})

    with ExitStack() as stack:
        stack.enter_context(patch.object(vllm_client_mod, "_HAS_STATEFUL_TRAINER_ENGINE", True))
        stack.enter_context(
            patch.object(vllm_client_mod, "packed_nccl_broadcast_producer", _fake_broadcast_producer, create=True)
        )
        client.update_named_params(metadata, iter(stream_items))
        stateful_sent = list(sent_records)

    sent_records.clear()
    with ExitStack() as stack:
        stack.enter_context(patch.object(vllm_client_mod, "_HAS_STATEFUL_TRAINER_ENGINE", False))
        stack.enter_context(
            patch.object(vllm_client_mod, "NCCLWeightTransferEngine", _FakeNCCLEngine, create=True)
        )
        stack.enter_context(
            patch.object(vllm_client_mod, "NCCLTrainerSendWeightsArgs", _FakeNCCLArgs, create=True)
        )
        client.update_named_params(metadata, iter(stream_items))
        stateless_sent = list(sent_records)

    return {"stateful_sent": stateful_sent, "stateless_sent": stateless_sent}


def observe_async_grpo(seed: int) -> dict[str, Any]:
    mod = importlib.import_module("trl.trainer.async_grpo_trainer")
    cfg_mod = importlib.import_module("trl.trainer.async_grpo_config")
    AsyncGRPOTrainer = mod.AsyncGRPOTrainer
    AsyncGRPOConfig = cfg_mod.AsyncGRPOConfig

    tokenizer = make_offline_tokenizer()
    dataset = Dataset.from_dict({"prompt": ["hello world", "test ai", "rl test", "hello ai"]})
    reward_fn = lambda completions, **kw: [1.0 for _ in completions]

    class _StubAsyncClient:
        def __init__(self, *args, **kwargs):
            pass

    class _StubRolloutWorker:
        def __init__(self, *args, **kwargs):
            self.rollout_buffer = SimpleNamespace()

        def update_model_version(self, version):
            pass

        def wait_until_paused(self):
            pass

        def resume(self):
            pass

    buffered_refs: list[tuple[str, torch.Tensor]] = []
    merged_during: list[bool] = []
    current_model_holder: list[nn.Module] = []

    class _BufferedWeightTransfer:
        def __init__(self, *args, **kwargs):
            pass

        def pause(self):
            pass

        def resume(self):
            pass

        def send_weights(self, iterator):
            buffered_refs.clear()
            for name, tensor in iterator:
                if current_model_holder:
                    merged_during.append(any_adapter_merged(current_model_holder[0]))
                buffered_refs.append((name, tensor))

    with tempfile.TemporaryDirectory() as tmpdir:
        args = AsyncGRPOConfig(
            output_dir=tmpdir,
            per_device_train_batch_size=2,
            num_generations=2,
            max_completion_length=8,
            report_to="none",
            use_cpu=True,
        )

        with ExitStack() as stack:
            stack.enter_context(patch.object(mod, "AsyncVLLMClient", _StubAsyncClient))
            stack.enter_context(patch.object(mod, "AsyncRolloutWorker", _StubRolloutWorker))
            stack.enter_context(patch.object(mod, "WeightTransferClient", _BufferedWeightTransfer))
            stack.enter_context(patch.object(mod, "get_peak_flops_per_device", lambda *a, **k: None))
            stack.enter_context(patch.object(AsyncGRPOTrainer, "_init_lora_sync", lambda self, m: False))

            # Guardrail: lora_bias=True under merged sync raises ValueError
            err_lora_bias = None
            try:
                AsyncGRPOTrainer(
                    model=make_tiny_qwen2(seed + 1, torch.float32),
                    reward_funcs=reward_fn,
                    args=args,
                    train_dataset=dataset,
                    processing_class=tokenizer,
                    peft_config=LoraConfig(r=4, lora_alpha=8, target_modules=["q_proj"], lora_bias=True),
                )
            except Exception as e:
                err_lora_bias = type(e).__name__

            # Guardrail: PromptTuningConfig under merged sync raises ValueError
            err_prompt_tuning = None
            try:
                AsyncGRPOTrainer(
                    model=make_tiny_qwen2(seed + 2, torch.float32),
                    reward_funcs=reward_fn,
                    args=args,
                    train_dataset=dataset,
                    processing_class=tokenizer,
                    peft_config=PromptTuningConfig(task_type=TaskType.CAUSAL_LM, num_virtual_tokens=4),
                )
            except Exception as e:
                err_prompt_tuning = type(e).__name__

            # Merged sync on bfloat16 LoRA model with buffered read AFTER _sync_weight returns
            base_m = make_tiny_qwen2(seed, torch.bfloat16)
            torch.manual_seed(seed + 3)
            peft_m = get_peft_model(
                base_m,
                LoraConfig(r=4, lora_alpha=8, target_modules=["q_proj", "v_proj"], init_lora_weights=False),
            )
            trainer = AsyncGRPOTrainer(
                model=peft_m,
                reward_funcs=reward_fn,
                args=args,
                train_dataset=dataset,
                processing_class=tokenizer,
            )
            current_model_holder.append(trainer.model)
            trainer._sync_weight()
            received_sync1 = {name: encode_tensor(t) for name, t in buffered_refs}
            trainer._sync_weight()
            received_sync2 = {name: encode_tensor(t) for name, t in buffered_refs}
            base_after = snapshot_base_weights(trainer.model)
            merged_after = any_adapter_merged(trainer.model)

        # Adapter-only sync (lora_sync=True) must NOT be blocked by merged-sync guardrail
        lora_sync_true_ok = False
        with ExitStack() as stack:
            stack.enter_context(patch.object(mod, "AsyncVLLMClient", _StubAsyncClient))
            stack.enter_context(patch.object(mod, "AsyncRolloutWorker", _StubRolloutWorker))
            stack.enter_context(patch.object(mod, "WeightTransferClient", _BufferedWeightTransfer))
            stack.enter_context(patch.object(mod, "get_peak_flops_per_device", lambda *a, **k: None))
            stack.enter_context(patch.object(AsyncGRPOTrainer, "_init_lora_sync", lambda self, m: True))
            t_adapter = AsyncGRPOTrainer(
                model=make_tiny_qwen2(seed + 4, torch.float32),
                reward_funcs=reward_fn,
                args=args,
                train_dataset=dataset,
                processing_class=tokenizer,
                peft_config=LoraConfig(r=4, lora_alpha=8, target_modules=["q_proj"], lora_bias=True),
            )
            lora_sync_true_ok = bool(t_adapter._lora_sync)

    return {
        "err_lora_bias": err_lora_bias,
        "err_prompt_tuning": err_prompt_tuning,
        "lora_sync_true_ok": lora_sync_true_ok,
        "received_sync1": received_sync1,
        "received_sync2": received_sync2,
        "base_after": base_after,
        "any_merged_during": any(merged_during),
        "any_merged_after": merged_after,
    }


def observe_async_distillation(seed: int) -> dict[str, Any]:
    mod = importlib.import_module("trl.experimental.async_distillation.async_distillation_trainer")
    cfg_mod = importlib.import_module("trl.experimental.async_distillation.async_distillation_config")
    AsyncDistillationTrainer = mod.AsyncDistillationTrainer
    AsyncDistillationConfig = cfg_mod.AsyncDistillationConfig

    tokenizer = make_offline_tokenizer()
    dataset = Dataset.from_dict({"prompt": ["hello world", "test ai", "rl test", "hello ai"]})

    class _StubClient:
        def __init__(self, *args, **kwargs):
            pass

    class _StubRolloutWorker:
        def __init__(self, *args, **kwargs):
            self.rollout_buffer = SimpleNamespace()

        def update_model_version(self, version):
            pass

        def wait_until_paused(self):
            pass

        def resume(self):
            pass

    buffered_refs: list[tuple[str, torch.Tensor]] = []
    merged_during: list[bool] = []
    current_model_holder: list[nn.Module] = []

    class _BufferedWeightTransfer:
        def __init__(self, *args, **kwargs):
            pass

        def pause(self):
            pass

        def resume(self):
            pass

        def send_weights(self, iterator):
            buffered_refs.clear()
            for name, tensor in iterator:
                if current_model_holder:
                    merged_during.append(any_adapter_merged(current_model_holder[0]))
                buffered_refs.append((name, tensor))

    with tempfile.TemporaryDirectory() as tmpdir:
        args = AsyncDistillationConfig(
            output_dir=tmpdir,
            per_device_train_batch_size=2,
            max_completion_length=8,
            report_to="none",
            use_cpu=True,
        )

        with ExitStack() as stack:
            stack.enter_context(patch.object(mod, "VLLMClient", _StubClient))
            stack.enter_context(patch.object(mod, "AsyncRolloutWorker", _StubRolloutWorker))
            stack.enter_context(patch.object(mod, "WeightTransferClient", _BufferedWeightTransfer))
            if hasattr(mod, "get_peak_flops_per_device"):
                stack.enter_context(patch.object(mod, "get_peak_flops_per_device", lambda *a, **k: None))
            stack.enter_context(patch.object(Qwen2ForCausalLM, "set_attn_implementation", lambda self, *a, **k: None))
            stack.enter_context(patch.object(AsyncDistillationTrainer, "_init_lora_sync", lambda self, m: False))

            err_lora_bias = None
            try:
                AsyncDistillationTrainer(
                    model=make_tiny_qwen2(seed + 1, torch.float32),
                    args=args,
                    train_dataset=dataset,
                    processing_class=tokenizer,
                    peft_config=LoraConfig(r=4, lora_alpha=8, target_modules=["q_proj"], lora_bias=True),
                )
            except Exception as e:
                err_lora_bias = type(e).__name__

            err_prompt_tuning = None
            try:
                AsyncDistillationTrainer(
                    model=make_tiny_qwen2(seed + 2, torch.float32),
                    args=args,
                    train_dataset=dataset,
                    processing_class=tokenizer,
                    peft_config=PromptTuningConfig(task_type=TaskType.CAUSAL_LM, num_virtual_tokens=4),
                )
            except Exception as e:
                err_prompt_tuning = type(e).__name__

            base_m = make_tiny_qwen2(seed, torch.bfloat16)
            torch.manual_seed(seed + 3)
            peft_m = get_peft_model(
                base_m,
                LoraConfig(r=4, lora_alpha=8, target_modules=["q_proj", "v_proj"], init_lora_weights=False),
            )
            trainer = AsyncDistillationTrainer(
                model=peft_m,
                args=args,
                train_dataset=dataset,
                processing_class=tokenizer,
            )
            current_model_holder.append(trainer.model)
            trainer._sync_weight()
            received_sync1 = {name: encode_tensor(t) for name, t in buffered_refs}
            trainer._sync_weight()
            received_sync2 = {name: encode_tensor(t) for name, t in buffered_refs}
            base_after = snapshot_base_weights(trainer.model)
            merged_after = any_adapter_merged(trainer.model)

    return {
        "err_lora_bias": err_lora_bias,
        "err_prompt_tuning": err_prompt_tuning,
        "received_sync1": received_sync1,
        "received_sync2": received_sync2,
        "base_after": base_after,
        "any_merged_during": any(merged_during),
        "any_merged_after": merged_after,
    }


def observe_online_dpo(seed: int) -> dict[str, Any]:
    mod = importlib.import_module("trl.experimental.online_dpo.online_dpo_trainer")
    cfg_mod = importlib.import_module("trl.experimental.online_dpo.online_dpo_config")
    OnlineDPOTrainer = mod.OnlineDPOTrainer
    OnlineDPOConfig = cfg_mod.OnlineDPOConfig

    tokenizer = make_offline_tokenizer()
    dataset = Dataset.from_dict({"prompt": ["hello world", "test ai", "rl test", "hello ai"]})
    reward_fn = lambda prompts, completions, **kw: [0.0 for _ in completions]

    buffered_srv: list[tuple[str, torch.Tensor]] = []
    buffered_col: list[tuple[str, torch.Tensor]] = []
    merged_during_srv: list[bool] = []
    captured_colocate_4bit_kwargs: dict[str, Any] = {}
    active_model: list[nn.Module] = []

    class _BufferedVLLMClient:
        def __init__(self, *args, **kwargs):
            pass

        def init_communicator(self, device=None):
            pass

        def update_named_param(self, name, weight):
            if active_model:
                merged_during_srv.append(any_adapter_merged(active_model[0]))
            buffered_srv.append((name, weight))

        def reset_prefix_cache(self):
            pass

    class _StubLLM:
        def __init__(self, **kwargs):
            captured_colocate_4bit_kwargs.clear()
            captured_colocate_4bit_kwargs.update(kwargs)
            self.llm_engine = SimpleNamespace(
                model_executor=SimpleNamespace(
                    driver_worker=SimpleNamespace(
                        model_runner=SimpleNamespace(
                            model=SimpleNamespace(load_weights=self._load_weights)
                        )
                    )
                )
            )

        def _load_weights(self, items):
            for name, weight in items:
                buffered_col.append((name, weight))

        def sleep(self, level=2):
            pass

        def wake_up(self):
            pass

        def reset_prefix_cache(self):
            pass

    with tempfile.TemporaryDirectory() as tmpdir:
        args_srv = OnlineDPOConfig(
            output_dir=tmpdir,
            per_device_train_batch_size=2,
            gradient_checkpointing=False,
            report_to="none",
            use_vllm=True,
            vllm_mode="server",
            use_cpu=True,
        )
        args_col = OnlineDPOConfig(
            output_dir=tmpdir,
            per_device_train_batch_size=2,
            gradient_checkpointing=False,
            report_to="none",
            use_vllm=True,
            vllm_mode="colocate",
            use_cpu=True,
        )

        with ExitStack() as stack:
            stack.enter_context(patch.object(mod, "is_vllm_available", lambda *a, **k: True))
            stack.enter_context(patch.object(mod, "VLLMClient", _BufferedVLLMClient, create=True))
            stack.enter_context(patch.object(mod, "LLM", _StubLLM, create=True))
            stack.enter_context(
                patch.object(mod, "SamplingParams", lambda **kw: SimpleNamespace(**kw), create=True)
            )
            stack.enter_context(patch.object(mod, "ensure_master_addr_port", lambda: None))
            stack.enter_context(patch("torch.accelerator.current_accelerator", lambda: SimpleNamespace(type="cpu")))

            # Guardrails
            err_prompt_tuning = None
            try:
                OnlineDPOTrainer(
                    model=make_tiny_qwen2(seed + 1, torch.float32),
                    reward_funcs=reward_fn,
                    args=args_srv,
                    train_dataset=dataset,
                    processing_class=tokenizer,
                    peft_config=PromptTuningConfig(task_type=TaskType.CAUSAL_LM, num_virtual_tokens=4),
                )
            except Exception as e:
                err_prompt_tuning = type(e).__name__

            err_lora_bias = None
            try:
                OnlineDPOTrainer(
                    model=make_tiny_qwen2(seed + 2, torch.float32),
                    reward_funcs=reward_fn,
                    args=args_srv,
                    train_dataset=dataset,
                    processing_class=tokenizer,
                    peft_config=LoraConfig(r=4, lora_alpha=8, target_modules=["q_proj"], lora_bias=True),
                )
            except Exception as e:
                err_lora_bias = type(e).__name__

            # Server mode bfloat16 LoRA buffered sync
            base_m = make_tiny_qwen2(seed, torch.bfloat16)
            torch.manual_seed(seed + 3)
            peft_m = get_peft_model(
                base_m,
                LoraConfig(r=4, lora_alpha=8, target_modules=["q_proj", "v_proj"], init_lora_weights=False),
            )
            trainer_srv = OnlineDPOTrainer(
                model=peft_m,
                reward_funcs=reward_fn,
                args=args_srv,
                train_dataset=dataset,
                processing_class=tokenizer,
            )
            active_model.append(trainer_srv.model)
            buffered_srv.clear()
            trainer_srv._move_model_to_vllm_inner()
            srv_received1 = {name: encode_tensor(t) for name, t in buffered_srv}
            buffered_srv.clear()
            trainer_srv._move_model_to_vllm_inner()
            srv_received2 = {name: encode_tensor(t) for name, t in buffered_srv}
            srv_base_after = snapshot_base_weights(trainer_srv.model)
            srv_merged_after = any_adapter_merged(trainer_srv.model)

            # Colocate 4-bit LoRA init + sync
            model_4bit = _build_4bit_lora_model(seed + 20)
            trainer_col = OnlineDPOTrainer(
                model=model_4bit,
                reward_funcs=reward_fn,
                args=args_col,
                train_dataset=dataset,
                processing_class=tokenizer,
            )
            colocate_4bit_quant = captured_colocate_4bit_kwargs.get("quantization", "__ABSENT__")
            buffered_col.clear()
            trainer_col._move_model_to_vllm_inner()
            col_4bit_received = {name: encode_tensor(t) for name, t in buffered_col}
            col_4bit_base_after = snapshot_base_weights(trainer_col.model)

            # 8-bit colocate must still raise ValueError
            err_8bit = None
            try:
                OnlineDPOTrainer(
                    model=_build_8bit_model(seed + 25),
                    reward_funcs=reward_fn,
                    args=args_col,
                    train_dataset=dataset,
                    processing_class=tokenizer,
                )
            except Exception as e:
                err_8bit = type(e).__name__

            # Non-PEFT regression check
            non_peft_model = make_tiny_qwen2(seed + 30, torch.float32)
            trainer_plain = OnlineDPOTrainer(
                model=non_peft_model,
                reward_funcs=reward_fn,
                args=args_srv,
                train_dataset=dataset,
                processing_class=tokenizer,
            )
            buffered_srv.clear()
            trainer_plain._move_model_to_vllm_inner()
            plain_received = {name: encode_tensor(t) for name, t in buffered_srv}

    return {
        "err_prompt_tuning": err_prompt_tuning,
        "err_lora_bias": err_lora_bias,
        "err_8bit": err_8bit,
        "srv_received1": srv_received1,
        "srv_received2": srv_received2,
        "srv_base_after": srv_base_after,
        "srv_any_merged_during": any(merged_during_srv),
        "srv_any_merged_after": srv_merged_after,
        "colocate_4bit_quantization_kwarg": colocate_4bit_quant,
        "col_4bit_received": col_4bit_received,
        "col_4bit_base_after": col_4bit_base_after,
        "plain_received": plain_received,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    payload = json.loads(Path(args.input).read_text(encoding="utf-8"))
    seeds = payload["seeds"]
    obs: dict[str, Any] = {"run_nonce": payload["run_nonce"], "cases": {}}

    runners = {
        "vllm_generation_server": lambda: observe_vllm_generation_server(seeds["vllm_generation_server"]),
        "vllm_generation_dora_multi": lambda: observe_vllm_generation_dora_multi_and_exception(
            seeds["vllm_generation_dora_multi"]
        ),
        "vllm_generation_4bit_guardrails": lambda: observe_vllm_generation_4bit_and_guardrails(
            seeds["vllm_generation_4bit_guardrails"]
        ),
        "vllm_client_dtype_cast": lambda: observe_vllm_client_dtype_cast(payload["vllm_client_case"]),
        "async_grpo": lambda: observe_async_grpo(seeds["async_grpo"]),
        "async_distillation": lambda: observe_async_distillation(seeds["async_distillation"]),
        "online_dpo": lambda: observe_online_dpo(seeds["online_dpo"]),
    }

    for case_name, fn in runners.items():
        saved_env = {k: os.environ.get(k) for k in ("RANK", "LOCAL_RANK", "WORLD_SIZE", "MASTER_ADDR", "MASTER_PORT")}
        try:
            obs["cases"][case_name] = {"ok": True, "data": fn()}
        except Exception as exc:
            import traceback

            obs["cases"][case_name] = {
                "ok": False,
                "error": f"{type(exc).__name__}: {exc}",
                "traceback": traceback.format_exc()[-2000:],
            }
        finally:
            for k, v in saved_env.items():
                if v is None:
                    os.environ.pop(k, None)
                else:
                    os.environ[k] = v

    out_path = Path(args.output)
    fd = os.open(out_path, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o644)
    with os.fdopen(fd, "w", encoding="utf-8") as handle:
        json.dump(obs, handle)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
