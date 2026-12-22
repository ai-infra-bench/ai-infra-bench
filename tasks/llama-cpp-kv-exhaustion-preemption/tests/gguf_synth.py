#!/usr/bin/env python3
"""Offline deterministic pure-Python GGUF v3 generator for tiny Llama and Jamba models."""

from __future__ import annotations

import math
from pathlib import Path
import random
import struct
from typing import Any

GGUF_MAGIC = b"GGUF"
GGUF_VERSION = 3
GGUF_ALIGNMENT = 32

GGUF_TYPE_UINT32 = 4
GGUF_TYPE_INT32 = 5
GGUF_TYPE_FLOAT32 = 6
GGUF_TYPE_BOOL = 7
GGUF_TYPE_STRING = 8
GGUF_TYPE_ARRAY = 9

GGML_TYPE_F32 = 0


def _pack_string(text: str) -> bytes:
    raw = text.encode("utf-8")
    return struct.pack("<Q", len(raw)) + raw


def _pack_kv(key: str, vtype: int, value: Any) -> bytes:
    out = _pack_string(key) + struct.pack("<I", vtype)
    if vtype == GGUF_TYPE_UINT32:
        out += struct.pack("<I", value)
    elif vtype == GGUF_TYPE_INT32:
        out += struct.pack("<i", value)
    elif vtype == GGUF_TYPE_FLOAT32:
        out += struct.pack("<f", value)
    elif vtype == GGUF_TYPE_BOOL:
        out += struct.pack("<B", 1 if value else 0)
    elif vtype == GGUF_TYPE_STRING:
        out += _pack_string(value)
    elif vtype == GGUF_TYPE_ARRAY:
        elem_type, items = value
        out += struct.pack("<IQ", elem_type, len(items))
        if elem_type == GGUF_TYPE_UINT32:
            out += struct.pack(f"<{len(items)}I", *items)
        elif elem_type == GGUF_TYPE_INT32:
            out += struct.pack(f"<{len(items)}i", *items)
        elif elem_type == GGUF_TYPE_FLOAT32:
            out += struct.pack(f"<{len(items)}f", *items)
        elif elem_type == GGUF_TYPE_STRING:
            for s in items:
                out += _pack_string(s)
        else:
            raise ValueError(f"Unsupported array elem type: {elem_type}")
    else:
        raise ValueError(f"Unsupported GGUF value type: {vtype}")
    return out


def _align(offset: int, alignment: int = GGUF_ALIGNMENT) -> int:
    rem = offset % alignment
    return offset if rem == 0 else offset + (alignment - rem)


def _rand_f32(rng: random.Random, count: int, std: float = 0.08, mean: float = 0.0) -> bytes:
    vals = [rng.gauss(mean, std) for _ in range(count)]
    return struct.pack(f"<{count}f", *vals)


def _const_f32(count: int, value: float) -> bytes:
    return struct.pack(f"<{count}f", *([value] * count))


def _write_gguf(path: Path, kvs: list[tuple[str, int, Any]], tensors: list[tuple[str, list[int], bytes]]) -> None:
    header = GGUF_MAGIC + struct.pack("<IQQ", GGUF_VERSION, len(tensors), len(kvs))
    meta_buf = bytearray()
    for key, vtype, value in kvs:
        meta_buf += _pack_kv(key, vtype, value)

    tensor_info_buf = bytearray()
    data_offset = 0
    aligned_chunks: list[bytes] = []
    for name, dims, raw in tensors:
        expected_bytes = math.prod(dims) * 4
        if len(raw) != expected_bytes:
            raise ValueError(f"Tensor {name} size mismatch: {len(raw)} != {expected_bytes}")
        tensor_info_buf += _pack_string(name)
        tensor_info_buf += struct.pack("<I", len(dims))
        for d in dims:
            tensor_info_buf += struct.pack("<Q", d)
        tensor_info_buf += struct.pack("<IQ", GGML_TYPE_F32, data_offset)
        padded_len = _align(len(raw))
        aligned_chunks.append(raw + b"\x00" * (padded_len - len(raw)))
        data_offset += padded_len

    prefix = bytes(header) + bytes(meta_buf) + bytes(tensor_info_buf)
    pad = _align(len(prefix)) - len(prefix)

    with path.open("wb") as f:
        f.write(prefix)
        if pad:
            f.write(b"\x00" * pad)
        for chunk in aligned_chunks:
            f.write(chunk)


def _common_tokenizer_kvs(n_vocab: int) -> list[tuple[str, int, Any]]:
    tokens = ["<unk>", "<s>", "</s>"] + [f"tok{i}" for i in range(3, n_vocab)]
    scores = [0.0] * n_vocab
    token_types = [2, 3, 3] + [1] * (n_vocab - 3)
    return [
        ("tokenizer.ggml.model", GGUF_TYPE_STRING, "llama"),
        ("tokenizer.ggml.tokens", GGUF_TYPE_ARRAY, (GGUF_TYPE_STRING, tokens)),
        ("tokenizer.ggml.scores", GGUF_TYPE_ARRAY, (GGUF_TYPE_FLOAT32, scores)),
        ("tokenizer.ggml.token_type", GGUF_TYPE_ARRAY, (GGUF_TYPE_INT32, token_types)),
        ("tokenizer.ggml.bos_token_id", GGUF_TYPE_UINT32, 1),
        ("tokenizer.ggml.eos_token_id", GGUF_TYPE_UINT32, 2),
        ("tokenizer.ggml.unknown_token_id", GGUF_TYPE_UINT32, 0),
        ("tokenizer.ggml.add_bos_token", GGUF_TYPE_BOOL, False),
    ]


def write_tiny_llama(path: Path, seed: int = 12345) -> None:
    rng = random.Random(seed)
    n_vocab = 512
    n_embd = 64
    n_ff = 128
    n_layer = 2
    n_head = 4
    n_head_kv = 2
    n_embd_head = n_embd // n_head
    n_embd_gqa = n_embd_head * n_head_kv

    kvs: list[tuple[str, int, Any]] = [
        ("general.architecture", GGUF_TYPE_STRING, "llama"),
        ("general.name", GGUF_TYPE_STRING, "tiny-llama-synth"),
        ("general.file_type", GGUF_TYPE_UINT32, 0),
        ("llama.context_length", GGUF_TYPE_UINT32, 2048),
        ("llama.embedding_length", GGUF_TYPE_UINT32, n_embd),
        ("llama.block_count", GGUF_TYPE_UINT32, n_layer),
        ("llama.feed_forward_length", GGUF_TYPE_UINT32, n_ff),
        ("llama.attention.head_count", GGUF_TYPE_UINT32, n_head),
        ("llama.attention.head_count_kv", GGUF_TYPE_UINT32, n_head_kv),
        ("llama.attention.layer_norm_rms_epsilon", GGUF_TYPE_FLOAT32, 1e-5),
        ("llama.rope.dimension_count", GGUF_TYPE_UINT32, n_embd_head),
        ("llama.rope.freq_base", GGUF_TYPE_FLOAT32, 10000.0),
        ("llama.vocab_size", GGUF_TYPE_UINT32, n_vocab),
    ] + _common_tokenizer_kvs(n_vocab)

    tensors: list[tuple[str, list[int], bytes]] = [
        ("token_embd.weight", [n_embd, n_vocab], _rand_f32(rng, n_embd * n_vocab, 0.15)),
        ("output_norm.weight", [n_embd], _const_f32(n_embd, 1.0)),
        ("output.weight", [n_embd, n_vocab], _rand_f32(rng, n_embd * n_vocab, 0.15)),
    ]
    for i in range(n_layer):
        tensors.extend([
            (f"blk.{i}.attn_norm.weight", [n_embd], _const_f32(n_embd, 1.0)),
            (f"blk.{i}.attn_q.weight", [n_embd, n_embd], _rand_f32(rng, n_embd * n_embd)),
            (f"blk.{i}.attn_k.weight", [n_embd, n_embd_gqa], _rand_f32(rng, n_embd * n_embd_gqa)),
            (f"blk.{i}.attn_v.weight", [n_embd, n_embd_gqa], _rand_f32(rng, n_embd * n_embd_gqa)),
            (f"blk.{i}.attn_output.weight", [n_embd, n_embd], _rand_f32(rng, n_embd * n_embd)),
            (f"blk.{i}.ffn_norm.weight", [n_embd], _const_f32(n_embd, 1.0)),
            (f"blk.{i}.ffn_gate.weight", [n_embd, n_ff], _rand_f32(rng, n_embd * n_ff)),
            (f"blk.{i}.ffn_down.weight", [n_ff, n_embd], _rand_f32(rng, n_ff * n_embd)),
            (f"blk.{i}.ffn_up.weight", [n_embd, n_ff], _rand_f32(rng, n_embd * n_ff)),
        ])

    _write_gguf(path, kvs, tensors)


def write_tiny_jamba(path: Path, seed: int = 54321) -> None:
    """2-layer hybrid model: layer 0 Mamba recurrent, layer 1 GQA attention."""
    rng = random.Random(seed)
    n_vocab = 512
    n_embd = 64
    n_ff = 128
    n_layer = 2
    n_head = 4
    n_head_kv_arr = [0, 2]
    n_embd_head = n_embd // n_head
    n_embd_gqa = n_embd_head * 2
    d_conv = 4
    d_inner = 2 * n_embd
    d_state = 16
    dt_rank = 8

    kvs: list[tuple[str, int, Any]] = [
        ("general.architecture", GGUF_TYPE_STRING, "jamba"),
        ("general.name", GGUF_TYPE_STRING, "tiny-jamba-synth"),
        ("general.file_type", GGUF_TYPE_UINT32, 0),
        ("jamba.context_length", GGUF_TYPE_UINT32, 2048),
        ("jamba.embedding_length", GGUF_TYPE_UINT32, n_embd),
        ("jamba.block_count", GGUF_TYPE_UINT32, n_layer),
        ("jamba.feed_forward_length", GGUF_TYPE_UINT32, n_ff),
        ("jamba.attention.head_count", GGUF_TYPE_UINT32, n_head),
        ("jamba.attention.head_count_kv", GGUF_TYPE_ARRAY, (GGUF_TYPE_UINT32, n_head_kv_arr)),
        ("jamba.attention.layer_norm_rms_epsilon", GGUF_TYPE_FLOAT32, 1e-5),
        ("jamba.ssm.conv_kernel", GGUF_TYPE_UINT32, d_conv),
        ("jamba.ssm.inner_size", GGUF_TYPE_UINT32, d_inner),
        ("jamba.ssm.state_size", GGUF_TYPE_UINT32, d_state),
        ("jamba.ssm.time_step_rank", GGUF_TYPE_UINT32, dt_rank),
        ("jamba.vocab_size", GGUF_TYPE_UINT32, n_vocab),
    ] + _common_tokenizer_kvs(n_vocab)

    tensors: list[tuple[str, list[int], bytes]] = [
        ("token_embd.weight", [n_embd, n_vocab], _rand_f32(rng, n_embd * n_vocab, 0.15)),
        ("output_norm.weight", [n_embd], _const_f32(n_embd, 1.0)),
        ("output.weight", [n_embd, n_vocab], _rand_f32(rng, n_embd * n_vocab, 0.15)),
        # Layer 0: Mamba
        ("blk.0.attn_norm.weight", [n_embd], _const_f32(n_embd, 1.0)),
        ("blk.0.ssm_in.weight", [n_embd, 2 * d_inner], _rand_f32(rng, n_embd * 2 * d_inner, 0.05)),
        ("blk.0.ssm_conv1d.weight", [d_conv, d_inner], _rand_f32(rng, d_conv * d_inner, 0.05)),
        ("blk.0.ssm_conv1d.bias", [d_inner], _const_f32(d_inner, 0.0)),
        ("blk.0.ssm_x.weight", [d_inner, dt_rank + 2 * d_state], _rand_f32(rng, d_inner * (dt_rank + 2 * d_state), 0.05)),
        ("blk.0.ssm_dt_norm.weight", [dt_rank], _const_f32(dt_rank, 1.0)),
        ("blk.0.ssm_dt.weight", [dt_rank, d_inner], _rand_f32(rng, dt_rank * d_inner, 0.05)),
        ("blk.0.ssm_dt.bias", [d_inner], _const_f32(d_inner, -1.0)),
        ("blk.0.ssm_b_norm.weight", [d_state], _const_f32(d_state, 1.0)),
        ("blk.0.ssm_c_norm.weight", [d_state], _const_f32(d_state, 1.0)),
        ("blk.0.ssm_a", [d_state, d_inner], _const_f32(d_state * d_inner, -0.5)),
        ("blk.0.ssm_d", [d_inner], _const_f32(d_inner, 1.0)),
        ("blk.0.ssm_out.weight", [d_inner, n_embd], _rand_f32(rng, d_inner * n_embd, 0.05)),
        ("blk.0.ffn_norm.weight", [n_embd], _const_f32(n_embd, 1.0)),
        ("blk.0.ffn_gate.weight", [n_embd, n_ff], _rand_f32(rng, n_embd * n_ff, 0.05)),
        ("blk.0.ffn_down.weight", [n_ff, n_embd], _rand_f32(rng, n_ff * n_embd, 0.05)),
        ("blk.0.ffn_up.weight", [n_embd, n_ff], _rand_f32(rng, n_embd * n_ff, 0.05)),
        # Layer 1: Attention
        ("blk.1.attn_norm.weight", [n_embd], _const_f32(n_embd, 1.0)),
        ("blk.1.attn_q.weight", [n_embd, n_embd], _rand_f32(rng, n_embd * n_embd, 0.05)),
        ("blk.1.attn_k.weight", [n_embd, n_embd_gqa], _rand_f32(rng, n_embd * n_embd_gqa, 0.05)),
        ("blk.1.attn_v.weight", [n_embd, n_embd_gqa], _rand_f32(rng, n_embd * n_embd_gqa, 0.05)),
        ("blk.1.attn_output.weight", [n_embd, n_embd], _rand_f32(rng, n_embd * n_embd, 0.05)),
        ("blk.1.ffn_norm.weight", [n_embd], _const_f32(n_embd, 1.0)),
        ("blk.1.ffn_gate.weight", [n_embd, n_ff], _rand_f32(rng, n_embd * n_ff, 0.05)),
        ("blk.1.ffn_down.weight", [n_ff, n_embd], _rand_f32(rng, n_ff * n_embd, 0.05)),
        ("blk.1.ffn_up.weight", [n_embd, n_ff], _rand_f32(rng, n_embd * n_ff, 0.05)),
    ]

    _write_gguf(path, kvs, tensors)
