#!/usr/bin/env python3
"""Trusted root-parent verifier for vllm-mooncake-eagle-mamba-partial-tail.

Never imports candidate vLLM code. Safely snapshots /workspace/vllm/vllm into
a root-owned read-only directory, runs worker.py as uid=65534 with randomized
hashes, IDs, and KV tensor bytes, computes all expected boundaries, keys,
bytes, TP ownership, and BlockPool ref_cnt transitions strictly here in the
trusted root parent, and publishes an atomic Mode B continuous [0, 1] float
reward and deterministic rubric breakdown.
"""

from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import pwd
import secrets
import shutil
import sys
import tempfile
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))
import float_reward
import verifier_lib


HARD_GATE_CHECK = "non_regression_suite"
MILESTONE_SPEC: tuple[tuple[str, float, tuple[str, ...]], ...] = (
    (
        "eagle_tail_roundtrip",
        0.25,
        ("e2e_eagle_mamba_partial_tail_roundtrip", "sub_block_short_prompt_eagle_mamba"),
    ),
    (
        "chunked_exact_once_tail",
        0.20,
        ("chunked_prefill_delayed_eagle_proof", "exact_once_tail_across_decode_saves"),
    ),
    (
        "async_block_pool_pinning",
        0.25,
        ("async_block_pool_pinning_finished_tail", "async_block_pool_pinning_normal_save"),
    ),
    (
        "junction_and_preemption",
        0.15,
        ("shared_prefix_junction_isolation", "preemption_resume_prompt_vs_prefill_end"),
    ),
    (
        "tp_dcp_core_alignment",
        0.15,
        ("multi_rank_tp_cdiv_and_dcp2_smaller_mamba", "core_alignment_propagation_and_scheduler_parity"),
    ),
)


def _cdiv(a: int, b: int) -> int:
    return (a + b - 1) // b


def _checkpoint_position(num_prompt_tokens: int, hash_block_size: int, use_eagle: bool) -> int:
    if num_prompt_tokens <= 0:
        return 0
    aligned = ((num_prompt_tokens - 1) // hash_block_size) * hash_block_size
    if use_eagle:
        return max(0, aligned - hash_block_size)
    return aligned


def _rand_hashes(n: int, nbytes: int = 8) -> list[str]:
    seen: set[str] = set()
    out: list[str] = []
    while len(out) < n:
        h = secrets.token_hex(nbytes)
        if h not in seen:
            seen.add(h)
            out.append(h)
    return out


def _rand_blocks_hex(block_ids: list[int], block_bytes: int) -> dict[str, str]:
    out: dict[str, str] = {}
    for bid in block_ids:
        if bid == 0:
            continue
        out[str(bid)] = secrets.token_bytes(block_bytes).hex()
    return out


def _rand_id(prefix: str) -> str:
    return f"{prefix}-{secrets.token_hex(4)}"


def _key_pairs(entries: list[dict[str, Any]]) -> set[tuple[int | None, str | None]]:
    return {(e["group_id"], e["hash_hex"]) for e in entries}


def _find_payload(payloads: dict[str, list[str]], group_id: int, hash_hex: str) -> str | None:
    suffix = f"@group:{group_id}@{hash_hex.lower()}"
    for k, chunks in payloads.items():
        if k.endswith(suffix):
            return "".join(chunks)
    return None


def _build_roundtrip_cfg(
    *,
    prefix: str,
    full_bs: int,
    mamba_bs: int,
    hash_bs: int,
    prompt_tokens: int,
    use_eagle: bool,
    block_bytes: int = 64,
    num_blocks: int = 48,
) -> dict[str, Any]:
    n_fa = _cdiv(prompt_tokens, full_bs)
    n_mamba = _cdiv(prompt_tokens, mamba_bs)
    prod_fa_ids = list(range(1, n_fa + 1))
    prod_mamba_ids = list(range(1, n_mamba + 1))
    cow_blk = n_mamba + 5
    recv_fa_ids = list(range(n_fa + 10, 2 * n_fa + 10))
    recv_mamba_ids = list(range(n_mamba + 12, 2 * n_mamba + 12))
    boundary = _checkpoint_position(prompt_tokens, hash_bs, use_eagle)
    n_hashes = max(1, prompt_tokens // hash_bs)
    return {
        "model_name": _rand_id(f"m-{prefix}"),
        "req_id": _rand_id(prefix),
        "full_bs": full_bs,
        "mamba_bs": mamba_bs,
        "hash_bs": hash_bs,
        "prompt_tokens": prompt_tokens,
        "use_eagle": use_eagle,
        "block_bytes": block_bytes,
        "num_blocks": num_blocks,
        "prod_fa_ids": prod_fa_ids,
        "prod_mamba_ids": prod_mamba_ids,
        "cow_blk": cow_blk,
        "recv_fa_ids": recv_fa_ids,
        "recv_mamba_ids": recv_mamba_ids,
        "boundary": boundary,
        "hashes": _rand_hashes(n_hashes),
        "fa_blocks_hex": _rand_blocks_hex(prod_fa_ids, block_bytes),
        "mamba_blocks_hex": _rand_blocks_hex(prod_mamba_ids + [cow_blk], block_bytes),
    }


def _build_params() -> dict[str, Any]:
    block_bytes = 64

    # 1. E2E EAGLE Mamba partial tail roundtrip (full=4, full=16) + proof peek past max_length
    s1_full4 = _build_roundtrip_cfg(
        prefix="e2e-f4", full_bs=4, mamba_bs=16, hash_bs=4, prompt_tokens=49, use_eagle=True
    )
    s1_full16 = _build_roundtrip_cfg(
        prefix="e2e-f16", full_bs=16, mamba_bs=16, hash_bs=4, prompt_tokens=49, use_eagle=True
    )
    s1_peek = {
        "model_name": _rand_id("m-peek"),
        "full_bs": 16,
        "mamba_bs": 32,
        "hash_bs": 8,
        "max_length": 511,
        "hashes": _rand_hashes(512 // 8, nbytes=16),
    }

    # 2. Sub-block prompt shorter than one LCM block (< 16)
    s2_eagle = _build_roundtrip_cfg(
        prefix="sb-eagle", full_bs=16, mamba_bs=16, hash_bs=4, prompt_tokens=13, use_eagle=True
    )
    s2_non_eagle = _build_roundtrip_cfg(
        prefix="sb-ne", full_bs=16, mamba_bs=16, hash_bs=4, prompt_tokens=13, use_eagle=False
    )

    # 3. Chunked prefill delayed EAGLE proof (8 -> 13)
    s3_fa_ids = [1, 2, 3, 4]
    s3_mamba_ids = [1]
    s3_cow = 7
    s3 = {
        "model_name": _rand_id("m-chunk"),
        "req_id": _rand_id("chunk"),
        "hash_bs": 4,
        "block_bytes": block_bytes,
        "num_blocks": 16,
        "fa_ids": s3_fa_ids,
        "mamba_ids": s3_mamba_ids,
        "cow_blk": s3_cow,
        "hashes": _rand_hashes(3),
        "fa_blocks_hex": _rand_blocks_hex(s3_fa_ids, block_bytes),
        "mamba_blocks_hex": _rand_blocks_hex(s3_mamba_ids + [s3_cow], block_bytes),
    }

    # 4. Exact-once tail across decode saves (save_decode_cache=True, 44 -> 45 -> 48)
    s4_fa_ids = [1, 2, 3]
    s4 = {
        "model_name": _rand_id("m-once"),
        "req_id": _rand_id("once"),
        "hash_bs": 4,
        "block_bytes": block_bytes,
        "num_blocks": 64,
        "fa_ids": s4_fa_ids,
        "mamba_ids": [50],
        "hashes": _rand_hashes(12),
        "fa_blocks_hex": _rand_blocks_hex(s4_fa_ids, block_bytes),
    }

    # 5A. Async BlockPool pinning on register_finished_partial_tail (world_size=2)
    s5a_subcases: list[dict[str, Any]] = []
    for attn_bs in (4, 8, 16):
        for use_eagle in (False, True):
            prompt_tokens = 49 if use_eagle else 45
            boundary = _checkpoint_position(prompt_tokens, 4, use_eagle)
            attn_ids = list(range(1, _cdiv(prompt_tokens, attn_bs) + 1))
            s5a_subcases.append(
                {
                    "label": f"bs{attn_bs}_eagle{int(use_eagle)}",
                    "model_name": _rand_id("m-pin-t"),
                    "req_id": _rand_id("pin-t"),
                    "attention_block_size": attn_bs,
                    "use_eagle": use_eagle,
                    "num_workers": 2,
                    "prompt_tokens": prompt_tokens,
                    "boundary": boundary,
                    "block_bytes": block_bytes,
                    "attention_ids": attn_ids,
                    "cow_blk": 50,
                    "hashes": _rand_hashes(prompt_tokens // 4),
                }
            )

    # 5B. Async BlockPool pinning on normal save with NULL_BLOCK_ID=0
    s5b_fa_ids = [1, 0, 2]
    s5b_mamba_ids = [0, 5, 6]
    s5b = {
        "model_name": _rand_id("m-pin-n"),
        "req_id": _rand_id("pin-n"),
        "num_workers": 2,
        "block_bytes": block_bytes,
        "fa_ids": s5b_fa_ids,
        "mamba_ids": s5b_mamba_ids,
        "cow_blk": 5,
        "hashes": _rand_hashes(12),
        "fa_blocks_hex": _rand_blocks_hex([1, 2], block_bytes),
        "mamba_blocks_hex": _rand_blocks_hex([5, 6], block_bytes),
    }

    # 6. Shared-prefix junction isolation (prompt=75, junction=40, checkpoint=68, proof=72)
    s6_fa_ids = list(range(1, 20))
    s6_mamba_ids = [20, 21, 22, 23, 24]
    s6_cow_j = 27
    s6_cow_t = 28
    s6 = {
        "model_name": _rand_id("m-junc"),
        "req_id": _rand_id("junc"),
        "num_blocks": 40,
        "block_bytes": block_bytes,
        "fa_ids": s6_fa_ids,
        "mamba_ids": s6_mamba_ids,
        "cow_junction": s6_cow_j,
        "cow_tail": s6_cow_t,
        "hashes": _rand_hashes(18),
        "fa_blocks_hex": _rand_blocks_hex(s6_fa_ids, block_bytes),
        "mamba_blocks_hex": _rand_blocks_hex(s6_mamba_ids + [s6_cow_j, s6_cow_t], block_bytes),
    }

    # 7. Preemption resume (num_prompt_tokens=13 vs prefill_end_tokens=37)
    s7_fa_ids = [1, 2, 3]
    s7_mamba_ids = [10, 11, 12]
    s7_c16, s7_c32, s7_c48 = 17, 18, 19
    s7 = {
        "model_name": _rand_id("m-resume"),
        "req_id": _rand_id("resume"),
        "num_blocks": 32,
        "block_bytes": block_bytes,
        "prompt_tokens": 13,
        "prefill_end_tokens": 37,
        "fa_ids": s7_fa_ids,
        "mamba_ids": s7_mamba_ids,
        "cow16": s7_c16,
        "cow32": s7_c32,
        "cow48": s7_c48,
        "hashes": _rand_hashes(12),
        "fa_blocks_hex": _rand_blocks_hex(s7_fa_ids, block_bytes),
        "mamba_blocks_hex": _rand_blocks_hex(s7_mamba_ids + [s7_c16, s7_c32, s7_c48], block_bytes),
    }

    # 8. Multi-rank TP cdiv sharding + DCP2 smaller Mamba + lagging _saved_offset
    s8_non_mult = {
        "model_name": _rand_id("m-tp-nm"),
        "req_id": _rand_id("tp-nm"),
        "num_blocks": 32,
        "block_bytes": block_bytes,
        "full_bs": 16,
        "mamba_bs": 8,
        "prompt_tokens": 45,
        "boundary": 44,
        "fa_ids": [1, 2, 3],
        "mamba_ids": [10, 11, 12, 13, 14, 15],
        "cow_blk": 20,
        "hashes": _rand_hashes(11),
        "fa_blocks_hex": _rand_blocks_hex([1, 2, 3], block_bytes),
        "mamba_blocks_hex": _rand_blocks_hex([10, 11, 12, 13, 14, 15, 20], block_bytes),
    }
    s8_lt_block = {
        "model_name": _rand_id("m-tp-lt"),
        "req_id": _rand_id("tp-lt"),
        "num_blocks": 32,
        "block_bytes": block_bytes,
        "full_bs": 16,
        "mamba_bs": 16,
        "prompt_tokens": 13,
        "boundary": 12,
        "fa_ids": [1],
        "mamba_ids": [10],
        "cow_blk": 15,
        "hashes": _rand_hashes(3),
        "fa_blocks_hex": _rand_blocks_hex([1], block_bytes),
        "mamba_blocks_hex": _rand_blocks_hex([10, 15], block_bytes),
    }
    s8_lag = {
        "model_name": _rand_id("m-lag"),
        "req_id": _rand_id("lag"),
        "num_blocks": 64,
        "block_bytes": block_bytes,
        "fa_ids": list(range(1, 14)),
        "cow_tail": 50,
        "hashes": _rand_hashes(12),
        "fa_blocks_hex": _rand_blocks_hex(list(range(1, 14)), block_bytes),
        "mamba_blocks_hex": _rand_blocks_hex([50], block_bytes),
    }

    # 9. Core alignment propagation & scheduler parity
    s9 = {"model_name": _rand_id("m-core")}

    # 10. Non-regression suite
    s10_pure_full_ids = [1, 2, 3, 4]
    s10_pure_recv_ids = [8, 9, 10, 11]
    s10_em_fa_ids = [1, 2, 3, 4]
    s10 = {
        "non_eagle_hybrid": _build_roundtrip_cfg(
            prefix="nr-ne", full_bs=4, mamba_bs=16, hash_bs=4, prompt_tokens=12, use_eagle=False
        ),
        "pure_full": {
            "model_name": _rand_id("m-nr-fa"),
            "req_id": _rand_id("nr-fa"),
            "num_blocks": 16,
            "block_bytes": block_bytes,
            "fa_ids": s10_pure_full_ids,
            "recv_fa_ids": s10_pure_recv_ids,
            "hashes": _rand_hashes(4),
            "fa_blocks_hex": _rand_blocks_hex(s10_pure_full_ids, block_bytes),
        },
        "swa_full": {
            "model_name": _rand_id("m-nr-swa"),
            "req_id": _rand_id("nr-swa"),
            "block_bytes": block_bytes,
            "hashes": _rand_hashes(4),
        },
        "scratch": {
            "model_name": _rand_id("m-nr-scr"),
            "req_id": _rand_id("nr-scr"),
            "block_bytes": block_bytes,
            "hashes": _rand_hashes(3, nbytes=8),
        },
        "eagle_mamba_only": {
            "model_name": _rand_id("m-nr-em"),
            "req_id": _rand_id("nr-em"),
            "block_bytes": block_bytes,
            "fa_ids": s10_em_fa_ids,
            "mamba_ids": [10, 11, 12, 13],
            "cow_blk": 50,
            "hashes": _rand_hashes(12),
            "fa_blocks_hex": _rand_blocks_hex(s10_em_fa_ids, block_bytes),
            "mamba_blocks_hex": _rand_blocks_hex([10, 11, 12, 13, 50], block_bytes),
        },
    }

    return {
        "e2e_eagle_mamba_partial_tail_roundtrip": {
            "full4": s1_full4,
            "full16": s1_full16,
            "peek": s1_peek,
        },
        "sub_block_short_prompt_eagle_mamba": {
            "eagle": s2_eagle,
            "non_eagle": s2_non_eagle,
        },
        "chunked_prefill_delayed_eagle_proof": s3,
        "exact_once_tail_across_decode_saves": s4,
        "async_block_pool_pinning_finished_tail": {"subcases": s5a_subcases},
        "async_block_pool_pinning_normal_save": s5b,
        "shared_prefix_junction_isolation": s6,
        "preemption_resume_prompt_vs_prefill_end": s7,
        "multi_rank_tp_cdiv_and_dcp2_smaller_mamba": {
            "non_multiple": s8_non_mult,
            "lt_block": s8_lt_block,
            "lag": s8_lag,
        },
        "core_alignment_propagation_and_scheduler_parity": s9,
        "non_regression_suite": s10,
    }


def _check_roundtrip(d: dict[str, Any], cfg: dict[str, Any], label: str) -> None:
    expected_hit = cfg["boundary"]
    assert d["lookup_hit_length"] == expected_hit, (
        f"{label}: expected hit_length={expected_hit}, got {d['lookup_hit_length']}"
    )
    assert d["job_count"] >= 1, f"{label}: expected at least 1 save job"

    full_bs = cfg["full_bs"]
    mamba_bs = cfg["mamba_bs"]
    n_fa_loaded = _cdiv(expected_hit, full_bs)
    for idx in range(n_fa_loaded):
        prod_bid = str(cfg["prod_fa_ids"][idx])
        exp_hex = cfg["fa_blocks_hex"][prod_bid]
        got_hex = d["restored_fa"].get(str(idx))
        assert got_hex == exp_hex, f"{label}: FA block {idx} byte mismatch after restore"

    # Mamba tail slot must contain the CoW block bytes, NOT decoy block-table bytes.
    mamba_tail_idx = _cdiv(expected_hit, mamba_bs) - 1
    exp_cow_hex = cfg["mamba_blocks_hex"][str(cfg["cow_blk"])]
    got_mamba_hex = d["restored_mamba"].get(str(mamba_tail_idx))
    assert got_mamba_hex == exp_cow_hex, (
        f"{label}: Mamba tail slot {mamba_tail_idx} did not restore exact CoW bytes"
    )

    # Confirm the expected proof hash was actually persisted for FA.
    hash_bs = cfg["hash_bs"]
    proof_end = expected_hit + (hash_bs if cfg["use_eagle"] else 0)
    proof_hash = cfg["hashes"][proof_end // hash_bs - 1]
    stored = _key_pairs(d["stored_keys"])
    assert (0, proof_hash) in stored, f"{label}: missing FA proof key ending at {proof_end}"
    mamba_hash = cfg["hashes"][expected_hit // hash_bs - 1]
    assert (1, mamba_hash) in stored, f"{label}: missing Mamba key ending at {expected_hit}"


def _grade(observations: dict[str, Any], params: dict[str, Any]) -> dict[str, dict[str, Any]]:
    cases = observations["cases"]
    checks: dict[str, dict[str, Any]] = {}

    def require(name: str) -> dict[str, Any]:
        entry = cases.get(name)
        assert isinstance(entry, dict), f"missing worker case {name}"
        assert entry.get("ok"), (
            f"worker case {name} failed: {entry.get('error')}\n{entry.get('traceback', '')}"
        )
        return entry["data"]

    def run_check(name: str, fn) -> None:
        try:
            fn()
            checks[name] = {"passed": True}
            print(f"PASS {name}")
        except Exception as exc:
            checks[name] = {"passed": False, "error": f"{type(exc).__name__}: {exc}"}
            print(f"FAIL {name}: {type(exc).__name__}: {exc}")

    def check_1() -> None:
        d = require("e2e_eagle_mamba_partial_tail_roundtrip")
        p = params["e2e_eagle_mamba_partial_tail_roundtrip"]
        _check_roundtrip(d["full4"], p["full4"], "e2e_full4")
        _check_roundtrip(d["full16"], p["full16"], "e2e_full16")
        exp_peek = 512 - p["peek"]["hash_bs"]
        assert d["peek_hit_length"] == exp_peek, (
            f"EAGLE proof peek clamped to max_length={p['peek']['max_length']}: "
            f"expected {exp_peek}, got {d['peek_hit_length']}"
        )

    def check_2() -> None:
        d = require("sub_block_short_prompt_eagle_mamba")
        p = params["sub_block_short_prompt_eagle_mamba"]
        _check_roundtrip(d["eagle"], p["eagle"], "sub_block_eagle")
        _check_roundtrip(d["non_eagle"], p["non_eagle"], "sub_block_non_eagle")

    def check_3() -> None:
        d = require("chunked_prefill_delayed_eagle_proof")
        hs = params["chunked_prefill_delayed_eagle_proof"]["hashes"]
        s1 = _key_pairs(d["step1_store_keys"])
        assert (1, hs[1]) in s1, "step 1 missing Mamba checkpoint key at token 8"
        assert (0, hs[2]) not in s1, "step 1 prematurely stored FA proof key at token 12"
        assert d["lookup_after_step1"] == 0, (
            f"step 1 lookup expected 0 before proof computed, got {d['lookup_after_step1']}"
        )
        s2_puts = _key_pairs(d["step2_put_keys"])
        s2_exists = _key_pairs(d["step2_exists_keys"])
        assert (0, hs[2]) in s2_puts, "step 2 missing FA proof key at token 12"
        assert (1, hs[1]) not in s2_puts and (1, hs[1]) not in s2_exists, (
            "step 2 re-emitted already-stored Mamba key at token 8"
        )
        assert d["lookup_after_step2"] == 8, (
            f"step 2 lookup expected 8, got {d['lookup_after_step2']}"
        )
        exp_fa_proof = params["chunked_prefill_delayed_eagle_proof"]["fa_blocks_hex"]["3"]
        got_fa_proof = _find_payload(d["put_payloads"], 0, hs[2])
        assert got_fa_proof == exp_fa_proof, "step 2 FA proof block payload mismatch"

    def check_4() -> None:
        d = require("exact_once_tail_across_decode_saves")
        hs = params["exact_once_tail_across_decode_saves"]["hashes"]
        tail_key = (0, hs[10])
        s1_puts = _key_pairs(d["step1_put_keys"])
        s2_puts = _key_pairs(d["step2_put_keys"])
        s2_exists = _key_pairs(d["step2_exists_keys"])
        s3_puts = _key_pairs(d["step3_put_keys"])
        s3_exists = _key_pairs(d["step3_exists_keys"])

        in_s1 = tail_key in s1_puts
        in_s2 = tail_key in s2_puts
        assert in_s1 or in_s2, (
            "neither step 1 (boundary reached) nor step 2 (prompt completion) "
            "emitted tail key at 44"
        )
        assert not (in_s1 and (in_s2 or tail_key in s2_exists)), (
            "step 2 re-emitted partial-tail key at 44 after step 1 emission"
        )
        s1_tail_count = sum(
            1 for e in d["step1_put_keys"] if (e["group_id"], e["hash_hex"]) == tail_key
        )
        s2_tail_count = sum(
            1 for e in d["step2_put_keys"] if (e["group_id"], e["hash_hex"]) == tail_key
        )
        assert s1_tail_count + s2_tail_count == 1, (
            f"expected exactly 1 tail put at 44 across steps 1-2, "
            f"got step1={s1_tail_count}, step2={s2_tail_count}"
        )
        assert (0, hs[11]) in s3_puts, "step 3 (decode) did not emit normal block key at 48"
        assert tail_key not in s3_puts and tail_key not in s3_exists, (
            "step 3 re-emitted partial-tail key at 44 after prompt completion"
        )

    def check_5a() -> None:
        d = require("async_block_pool_pinning_finished_tail")
        p_subs = {s["label"]: s for s in params["async_block_pool_pinning_finished_tail"]["subcases"]}
        assert len(d["subcases"]) == len(p_subs)
        for obs in d["subcases"]:
            lbl = obs["label"]
            sub = p_subs[lbl]
            bs = sub["attention_block_size"]
            use_eagle = sub["use_eagle"]
            boundary = sub["boundary"]
            proof_end = boundary + (4 if use_eagle else 0)
            floor_lcm = (boundary // 16) * 16
            attn_ids = sub["attention_ids"]
            cow_blk = sub["cow_blk"]
            expected_fa = set(attn_ids[floor_lcm // bs : _cdiv(proof_end, bs)])
            expected_pinned = expected_fa | {cow_blk}

            assert obs["delay_free"] is False, f"{lbl}: expected delay_free=False"
            assert obs["null_ref_after_free"] == 0, f"{lbl}: NULL_BLOCK_ID=0 was pinned"
            assert obs["pending_after_free"] is True, f"{lbl}: has_pending_push_work must be True"
            assert obs["job_count"] == 1, f"{lbl}: expected 1 finished-tail job"

            for bid_s, rc in obs["refs_after_free"].items():
                bid = int(bid_s)
                exp_rc = 1 if bid in expected_pinned else 0
                assert rc == exp_rc, f"{lbl}: after free block {bid} ref_cnt={rc}, expected {exp_rc}"

            # Check emitted keys match [floor_lcm, proof_end) + Mamba boundary.
            hs = sub["hashes"]
            exp_keys: set[tuple[int | None, str | None]] = {(1, hs[boundary // 4 - 1])}
            for idx in range(floor_lcm // bs, _cdiv(proof_end, bs)):
                end_tok = min((idx + 1) * bs, proof_end)
                exp_keys.add((0, hs[end_tok // 4 - 1]))
            got_keys = _key_pairs(obs["emitted_keys"])
            assert got_keys == exp_keys, f"{lbl}: emitted keys {got_keys} != expected {exp_keys}"

            # Multi-worker ack transitions: 1st ack keeps pinned, final ack releases all.
            acks = obs["refs_after_acks"]
            assert len(acks) == sub["num_workers"]
            for ack in acks[:-1]:
                assert ack["has_pending"] is True, f"{lbl}: premature has_pending=False on ack {ack['ack_num']}"
                for bid in expected_pinned:
                    assert ack["refs"][str(bid)] == 1, (
                        f"{lbl}: block {bid} unpinned prematurely on ack {ack['ack_num']}"
                    )
            final = acks[-1]
            assert final["has_pending"] is False, f"{lbl}: has_pending stayed True after final ack"
            for bid_s, rc in final["refs"].items():
                assert rc == 0, f"{lbl}: block {bid_s} leaked ref_cnt={rc} after final ack"

    def check_5b() -> None:
        d = require("async_block_pool_pinning_normal_save")
        p = params["async_block_pool_pinning_normal_save"]
        assert d["null_ref_after_free"] == d["null_ref_before"], (
            f"NULL_BLOCK_ID=0 ref_cnt changed: {d['null_ref_before']} -> {d['null_ref_after_free']}"
        )
        assert d["pending_after_free"] is True, "has_pending_push_work must be True after free"
        assert d["job_count"] == 1, f"expected 1 normal save job, got {d['job_count']}"
        # Blocks 1, 2 (non-null FA) and 5 (handed-off Mamba boundary) must stay pinned.
        # Block 6 (unhanded Mamba block) must NOT be pinned.
        for bid, exp_rc in ((1, 1), (2, 1), (5, 1), (6, 0)):
            got = d["refs_after_free"][str(bid)]
            assert got == exp_rc, f"normal save after free block {bid}: ref_cnt={got}, expected {exp_rc}"
        # Ensure null block was never written for any group.
        zero_hex = (b"\x00" * p["block_bytes"]).hex()
        for k, chunks in d["put_payloads"].items():
            assert "".join(chunks) != zero_hex, f"null/zero block bytes written under key {k}"
        acks = d["refs_after_acks"]
        assert acks[0]["has_pending"] is True
        for bid in (1, 2, 5):
            assert acks[0]["refs"][str(bid)] == 1, f"block {bid} released after 1st of 2 acks"
        assert acks[-1]["has_pending"] is False
        for bid_s, rc in acks[-1]["refs"].items():
            assert rc == 0, f"block {bid_s} leaked ref_cnt={rc} after final ack"

    def check_6() -> None:
        d = require("shared_prefix_junction_isolation")
        p = params["shared_prefix_junction_isolation"]
        hs = p["hashes"]
        j_puts = _key_pairs(d["junction_put_keys"])
        j_exists = _key_pairs(d["junction_exists_keys"])
        # Junction handoff at 40 (!= prompt checkpoint 68) writes ONLY Mamba key at 40.
        assert j_puts == {(1, hs[9])}, f"junction step expected only Mamba hs[9], got {j_puts}"
        assert j_exists == {(1, hs[9])}, f"junction step queried unexpected keys: {j_exists}"
        exp_j_bytes = p["mamba_blocks_hex"][str(p["cow_junction"])]
        assert _find_payload(d["junction_payloads"], 1, hs[9]) == exp_j_bytes, (
            "junction Mamba payload mismatch"
        )
        # Final step writes FA tail [64, 72) -> hs[16] (68), hs[17] (72) + Mamba hs[16] (68).
        f_puts = _key_pairs(d["final_put_keys"])
        for exp in ((0, hs[16]), (0, hs[17]), (1, hs[16])):
            assert exp in f_puts, f"final step missing expected key {exp}"
        exp_t_bytes = p["mamba_blocks_hex"][str(p["cow_tail"])]
        assert _find_payload(d["final_payloads"], 1, hs[16]) == exp_t_bytes, (
            "final Mamba CoW payload mismatch"
        )
        assert d["lookup_final"] == 68, f"expected final lookup hit 68, got {d['lookup_final']}"

    def check_7() -> None:
        d = require("preemption_resume_prompt_vs_prefill_end")
        p = params["preemption_resume_prompt_vs_prefill_end"]
        hs = p["hashes"]
        stored = _key_pairs(d["stored_keys"])
        # Mamba offloads <= prefill_end_tokens (37) accepted; > 37 dropped.
        assert (1, hs[3]) in stored, "offload at 16 (<=37) was wrongly dropped"
        assert (1, hs[7]) in stored, "offload at 32 (<=37) was wrongly dropped"
        assert (1, hs[11]) not in stored, "offload at 48 (>37) was wrongly accepted"
        assert _find_payload(d["put_payloads"], 1, hs[3]) == p["mamba_blocks_hex"][str(p["cow16"])]
        assert _find_payload(d["put_payloads"], 1, hs[7]) == p["mamba_blocks_hex"][str(p["cow32"])]
        # Prompt partial-tail boundary anchored to num_prompt_tokens=13 (checkpoint 12 -> hs[2]),
        # NOT prefill_end_tokens=37 (checkpoint 36 -> hs[8]).
        assert (0, hs[2]) in stored, "FA partial-tail key anchored to prompt=13 (hs[2]) missing"
        assert (0, hs[8]) not in stored, "FA partial-tail wrongly shifted to prefill_end_tokens=37 (hs[8])"
        # Normal save reaches past num_prompt_tokens=13 up to floor_to_lcm(37)=32 (hs[3], hs[7]).
        assert (0, hs[3]) in stored and (0, hs[7]) in stored, (
            "normal save did not reach resumed prefill_end_tokens=37 (32)"
        )

    def check_8() -> None:
        d = require("multi_rank_tp_cdiv_and_dcp2_smaller_mamba")
        p = params["multi_rank_tp_cdiv_and_dcp2_smaller_mamba"]

        # Sub-case A: boundary=44, mamba_bs=8, put_step=[1,2].
        # cdiv(44, 8) - 1 = 5 -> 5 % 2 = 1 -> (tp_rank + 1) % 2 == 1 -> tp_rank=0 owns Mamba.
        nm = d["dcp2_boundary_44_mamba_8"]
        hs_nm = p["non_multiple"]["hashes"]
        r0_nm = _key_pairs(nm["0"]["put_keys"])
        r1_nm = _key_pairs(nm["1"]["put_keys"])
        assert r0_nm == {(0, hs_nm[10]), (1, hs_nm[10])}, f"tp_rank=0 wrong keys for 44/8: {r0_nm}"
        assert r1_nm == {(0, hs_nm[10])}, f"tp_rank=1 wrong keys for 44/8: {r1_nm}"
        exp_cow_nm = p["non_multiple"]["mamba_blocks_hex"][str(p["non_multiple"]["cow_blk"])]
        assert _find_payload(nm["0"]["put_payloads"], 1, hs_nm[10]) == exp_cow_nm

        # Sub-case B: boundary=12 < mamba_bs=16, put_step=[1,2].
        # cdiv(12, 16) - 1 = 0 -> 0 % 2 = 0 -> (tp_rank + 1) % 2 == 0 -> tp_rank=1 owns Mamba.
        lt = d["boundary_lt_block_size"]
        hs_lt = p["lt_block"]["hashes"]
        r0_lt = _key_pairs(lt["0"]["put_keys"])
        r1_lt = _key_pairs(lt["1"]["put_keys"])
        assert r0_lt == {(0, hs_lt[2])}, f"tp_rank=0 wrong keys for 12/16: {r0_lt}"
        assert r1_lt == {(0, hs_lt[2]), (1, hs_lt[2])}, f"tp_rank=1 wrong keys for 12/16: {r1_lt}"
        exp_cow_lt = p["lt_block"]["mamba_blocks_hex"][str(p["lt_block"]["cow_blk"])]
        assert _find_payload(lt["1"]["put_payloads"], 1, hs_lt[2]) == exp_cow_lt

        # Sub-case C: lagging _saved_offset (0 vs 32) covers only LCM gap [32, 48).
        hs_lag = p["lag"]["hashes"]
        exp_lag = {(0, hs_lag[i]) for i in range(8, 12)} | {(1, hs_lag[10])}
        for s_off in ("0", "32"):
            got = _key_pairs(d["lagging_saved_offset"][s_off]["put_keys"])
            assert got == exp_lag, f"saved_offset={s_off}: expected LCM gap keys {exp_lag}, got {got}"

    def check_9() -> None:
        d = require("core_alignment_propagation_and_scheduler_parity")
        cp = d["core_propagation"]
        assert cp["distinct_objects"] is True, "scheduler_kv_cache_config aliased worker config"
        assert cp["worker_hash_block_size"] == 4, f"unexpected worker hash_block_size={cp['worker_hash_block_size']}"
        assert cp["scheduler_hash_block_size"] == cp["worker_hash_block_size"], (
            f"scheduler hash_block_size={cp['scheduler_hash_block_size']} != worker {cp['worker_hash_block_size']}"
        )
        assert cp["worker_cache_hit_alignment_tokens"] == 4, (
            f"unexpected worker cache_hit_alignment_tokens={cp['worker_cache_hit_alignment_tokens']}"
        )
        assert cp["scheduler_cache_hit_alignment_tokens"] == cp["worker_cache_hit_alignment_tokens"], (
            f"scheduler cache_hit_alignment_tokens={cp['scheduler_cache_hit_alignment_tokens']} != "
            f"worker {cp['worker_cache_hit_alignment_tokens']}"
        )
        par = d["scheduler_parity"]
        for key, exp in (("8", True), ("32", False), ("None", False)):
            assert par[key]["scheduler_enable_partial_hash_hits"] is exp, (
                f"alignment={key}: scheduler.enable_partial_hash_hits="
                f"{par[key]['scheduler_enable_partial_hash_hits']}, expected {exp}"
            )
            assert par[key]["worker_enable_partial_hash_hits"] is exp, (
                f"alignment={key}: worker.coord.enable_partial_hash_hits="
                f"{par[key]['worker_enable_partial_hash_hits']}, expected {exp}"
            )

    def check_10() -> None:
        d = require("non_regression_suite")
        p = params["non_regression_suite"]
        # (a) Non-EAGLE hybrid
        _check_roundtrip(d["non_eagle_hybrid"], p["non_eagle_hybrid"], "nr_non_eagle_hybrid")
        # (b) Pure Full-Attention
        pf = d["pure_full"]
        assert pf["hit_65"] == 64 and pf["hit_64"] == 48, f"pure_full hits mismatch: {pf}"
        for idx, bid in enumerate(p["pure_full"]["fa_ids"]):
            assert pf["restored_fa"][str(idx)] == p["pure_full"]["fa_blocks_hex"][str(bid)], (
                f"pure_full FA block {idx} byte mismatch"
            )
        # (c) SWA + Full
        sw = d["swa_full"]
        assert (
            sw["hit_65_before"] == 64
            and sw["hit_64_before"] == 48
            and sw["hit_65_after"] == 64
            and sw["hit_64_after"] == 0
        ), f"swa_full hits mismatch: {sw}"
        # (d) Non-shareable scratch group
        sc = d["scratch"]
        assert sc["num_token_dbs"] == 2, f"scratch num_token_dbs={sc['num_token_dbs']} != 2"
        assert sc["enable_partial_hash_hits"] is True
        assert sc["hit_13"] == 8, f"scratch hit_13={sc['hit_13']} != 8"
        assert sc["has_group2_key"] is False, "scratch group 2 leaked into store"
        # (e) EAGLE flag only on Mamba group
        em = d["eagle_mamba_only"]
        hs_em = p["eagle_mamba_only"]["hashes"]
        em_keys = _key_pairs(em["tail_put_keys"])
        assert (0, hs_em[10]) in em_keys, f"eagle_mamba_only missing FA tail key at 44: {em_keys}"
        assert (1, hs_em[10]) in em_keys, f"eagle_mamba_only missing Mamba key at 44: {em_keys}"
        assert em["lookup_hit_49"] == 44, (
            f"eagle_mamba_only lookup(49) expected 44, got {em['lookup_hit_49']}"
        )

    run_check("e2e_eagle_mamba_partial_tail_roundtrip", check_1)
    run_check("sub_block_short_prompt_eagle_mamba", check_2)
    run_check("chunked_prefill_delayed_eagle_proof", check_3)
    run_check("exact_once_tail_across_decode_saves", check_4)
    run_check("async_block_pool_pinning_finished_tail", check_5a)
    run_check("async_block_pool_pinning_normal_save", check_5b)
    run_check("shared_prefix_junction_isolation", check_6)
    run_check("preemption_resume_prompt_vs_prefill_end", check_7)
    run_check("multi_rank_tp_cdiv_and_dcp2_smaller_mamba", check_8)
    run_check("core_alignment_propagation_and_scheduler_parity", check_9)
    run_check("non_regression_suite", check_10)
    return checks


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", required=True, type=Path)
    parser.add_argument("--worker", required=True, type=Path)
    parser.add_argument("--report", required=True, type=Path)
    parser.add_argument("--output", type=Path, default=Path("/logs/verifier"))
    parser.add_argument("--agent-user", default="agent")
    args = parser.parse_args(argv)

    verifier_lib.sanitize_verifier_log_dir(args.output)
    reward_path = args.output / "reward.txt"
    float_reward.write_float_reward_atomic(
        reward_path, 0.0, also_write_json=True, rubric=None
    )

    agent_uid = pwd.getpwnam(args.agent_user).pw_uid
    verifier_lib.terminate_agent_processes(agent_uid, max_rounds=100)

    snap_tmp = Path(tempfile.mkdtemp(prefix="vllm-snap-"))
    try:
        os.chmod(snap_tmp, 0o755)
        snap_info = verifier_lib.copy_tree_nofollow(
            args.repo / "vllm",
            snap_tmp / "vllm",
            strict=True,
        )
        os.chmod(snap_tmp, 0o555)
        print(
            f"snapshot: files={snap_info['files_copied']} dirs={snap_info['dirs_created']}"
        )

        params = _build_params()
        run_res = verifier_lib.run_unprivileged_observation_worker(
            worker_script=args.worker,
            candidate_snapshot_dir=snap_tmp,
            input_payload={"params": params},
            python_bin="/usr/local/bin/python3",
            timeout_sec=900,
            unpriv_uid=65534,
            unpriv_gid=65534,
            extra_env={
                "HF_HUB_OFFLINE": "1",
                "TRANSFORMERS_OFFLINE": "1",
                "VLLM_TARGET_DEVICE": "cpu",
            },
            required_keys=("run_nonce", "cases"),
        )
        verifier_lib.terminate_agent_processes(agent_uid, max_rounds=100)

        observations = run_res["observations"]
        if observations.get("run_nonce") != run_res["run_nonce"]:
            raise RuntimeError("worker observation run_nonce mismatch")
        cases_obs = observations.get("cases")
        expected_case_names = set(params.keys())
        if not isinstance(cases_obs, dict):
            raise RuntimeError("worker observations['cases'] must be a mapping")
        missing_cases = sorted(
            name
            for name in expected_case_names
            if not isinstance(cases_obs.get(name), dict)
        )
        if missing_cases:
            raise RuntimeError(
                f"worker observations missing case records: {missing_cases}"
            )

        checks = _grade(observations, params)
        passed_count = sum(1 for c in checks.values() if c["passed"])
        total_count = len(checks)
        all_passed = passed_count == total_count == 11
        hard_gate_passed = (
            total_count == len(expected_case_names) == 11
            and bool(checks.get(HARD_GATE_CHECK, {}).get("passed"))
        )

        if not hard_gate_passed:
            rubric: dict[str, float] | None = None
            score = 0.0
        else:
            rubric = {
                milestone_name: (
                    weight
                    if all(checks[check_name]["passed"] for check_name in req_checks)
                    else 0.0
                )
                for milestone_name, weight, req_checks in MILESTONE_SPEC
            }
            score = round(sum(rubric.values()), 6)

        score = float_reward.validate_float_reward(score)
        report = {
            "passed": passed_count,
            "total": total_count,
            "all_passed": all_passed,
            "hard_gate_passed": hard_gate_passed,
            "score": score,
            "rubric": rubric,
            "snapshot_files": snap_info["files_copied"],
            "checks": checks,
        }
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

        published_score = float_reward.write_float_reward_atomic(
            reward_path,
            score,
            also_write_json=True,
            rubric=rubric,
        )
        print(
            f"SUMMARY: {passed_count}/{total_count} passed | "
            f"hard_gate={hard_gate_passed} | score={published_score}"
        )
        return 0
    except Exception as exc:
        print(f"VERIFIER ERROR: {type(exc).__name__}: {exc}", file=sys.stderr)
        float_reward.write_float_reward_atomic(
            reward_path, 0.0, also_write_json=True, rubric=None
        )
        return 1
    finally:
        for root, dirs, files in os.walk(snap_tmp, topdown=True):
            try:
                os.chmod(root, 0o700)
            except OSError:
                pass
            for d in dirs:
                try:
                    os.chmod(Path(root) / d, 0o700)
                except OSError:
                    pass
            for f in files:
                try:
                    os.chmod(Path(root) / f, 0o600)
                except OSError:
                    pass
        shutil.rmtree(snap_tmp, ignore_errors=True)


if __name__ == "__main__":
    raise SystemExit(main())
