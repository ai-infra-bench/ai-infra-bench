#!/usr/bin/env python3
"""Deterministically synthesize a compact Qwen2ForCausalLM SafeTensors checkpoint and tokenizer."""
from __future__ import annotations

from pathlib import Path
import torch
from safetensors.torch import save_file
from tokenizers import Tokenizer, models, pre_tokenizers
from transformers import PreTrainedTokenizerFast, Qwen2Config


def main() -> None:
    out_dir = Path("/opt/models/qwen2-serving-tiny")
    out_dir.mkdir(parents=True, exist_ok=True)

    vocab_size = 4096
    vocab: dict[str, int] = {
        "<|endoftext|>": 0,
        "<|im_start|>": 1,
        "<|im_end|>": 2,
    }
    base_chars = [chr(c) for c in range(32, 127)] + ["\n", "\t"]
    for ch in base_chars:
        if ch not in vocab:
            vocab[ch] = len(vocab)

    domain_words = [
        "system", "user", "assistant", "request", "response", "context", "document",
        "summary", "analysis", "service", "latency", "throughput", "memory", "cache",
        "prefix", "token", "stream", "batch", "worker", "queue", "scheduler", "block",
        "server", "client", "timeout", "cancel", "abort", "metric", "trace", "profile",
        "incident", "triage", "cluster", "replica", "node", "shard", "layer", "weight",
        "model", "engine", "runtime", "kernel", "graph", "decode", "prefill", "chunk",
        "the", "and", "for", "with", "from", "that", "this", "into", "over", "under",
        "data", "json", "http", "port", "host", "path", "code", "test", "load", "rate",
    ]
    for i in range(vocab_size - len(vocab)):
        tok = domain_words[i] if i < len(domain_words) else f"w{i:04d}"
        while tok in vocab:
            tok = f"t{len(vocab)}"
        vocab[tok] = len(vocab)

    tokenizer_obj = Tokenizer(models.WordLevel(vocab=vocab, unk_token="<|endoftext|>"))
    tokenizer_obj.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    fast_tok = PreTrainedTokenizerFast(
        tokenizer_object=tokenizer_obj,
        bos_token="<|endoftext|>",
        eos_token="<|endoftext|>",
        pad_token="<|endoftext|>",
        unk_token="<|endoftext|>",
    )
    fast_tok.save_pretrained(str(out_dir))

    cfg = Qwen2Config(
        vocab_size=vocab_size,
        hidden_size=768,
        intermediate_size=2048,
        num_hidden_layers=12,
        num_attention_heads=12,
        num_key_value_heads=4,
        max_position_embeddings=8192,
        rms_norm_eps=1e-6,
        rope_theta=10000.0,
        tie_word_embeddings=True,
        torch_dtype="bfloat16",
        bos_token_id=0,
        eos_token_id=0,
        architectures=["Qwen2ForCausalLM"],
    )
    cfg.save_pretrained(str(out_dir))

    gen = torch.Generator(device="cpu").manual_seed(20260223)
    std = 0.02
    state: dict[str, torch.Tensor] = {}
    state["model.embed_tokens.weight"] = (
        torch.randn((cfg.vocab_size, cfg.hidden_size), generator=gen, dtype=torch.float32) * std
    ).to(torch.bfloat16)

    head_dim = cfg.hidden_size // cfg.num_attention_heads
    kv_dim = cfg.num_key_value_heads * head_dim

    for idx in range(cfg.num_hidden_layers):
        prefix = f"model.layers.{idx}"
        state[f"{prefix}.input_layernorm.weight"] = torch.ones(cfg.hidden_size, dtype=torch.bfloat16)
        state[f"{prefix}.post_attention_layernorm.weight"] = torch.ones(cfg.hidden_size, dtype=torch.bfloat16)
        state[f"{prefix}.self_attn.q_proj.weight"] = (
            torch.randn((cfg.hidden_size, cfg.hidden_size), generator=gen) * std
        ).to(torch.bfloat16)
        state[f"{prefix}.self_attn.q_proj.bias"] = torch.zeros(cfg.hidden_size, dtype=torch.bfloat16)
        state[f"{prefix}.self_attn.k_proj.weight"] = (
            torch.randn((kv_dim, cfg.hidden_size), generator=gen) * std
        ).to(torch.bfloat16)
        state[f"{prefix}.self_attn.k_proj.bias"] = torch.zeros(kv_dim, dtype=torch.bfloat16)
        state[f"{prefix}.self_attn.v_proj.weight"] = (
            torch.randn((kv_dim, cfg.hidden_size), generator=gen) * std
        ).to(torch.bfloat16)
        state[f"{prefix}.self_attn.v_proj.bias"] = torch.zeros(kv_dim, dtype=torch.bfloat16)
        state[f"{prefix}.self_attn.o_proj.weight"] = (
            torch.randn((cfg.hidden_size, cfg.hidden_size), generator=gen) * std
        ).to(torch.bfloat16)
        state[f"{prefix}.mlp.gate_proj.weight"] = (
            torch.randn((cfg.intermediate_size, cfg.hidden_size), generator=gen) * std
        ).to(torch.bfloat16)
        state[f"{prefix}.mlp.up_proj.weight"] = (
            torch.randn((cfg.intermediate_size, cfg.hidden_size), generator=gen) * std
        ).to(torch.bfloat16)
        state[f"{prefix}.mlp.down_proj.weight"] = (
            torch.randn((cfg.hidden_size, cfg.intermediate_size), generator=gen) * std
        ).to(torch.bfloat16)

    state["model.norm.weight"] = torch.ones(cfg.hidden_size, dtype=torch.bfloat16)
    save_file(state, str(out_dir / "model.safetensors"))
    size_mb = (out_dir / "model.safetensors").stat().st_size / 1e6
    print(f"Built checkpoint at {out_dir} ({size_mb:.1f} MB)")


if __name__ == "__main__":
    main()
