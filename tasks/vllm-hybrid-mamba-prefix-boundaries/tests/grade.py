#!/usr/bin/env python3
"""Trusted root-parent verifier for vllm-hybrid-mamba-prefix-boundaries.

Never imports candidate vLLM code. Safely snapshots /workspace/vllm/vllm into
a root-owned read-only directory, runs worker.py as uid=65534 with randomized
prompt token IDs and request IDs, verifies all expected boundaries and retention
invariants strictly here in the trusted root parent, and publishes an atomic
binary 0/1 reward.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import pwd
import secrets
import shutil
import sys
import tempfile
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))
import verifier_lib


def _rand_id(prefix: str) -> str:
    return f"{prefix}-{secrets.token_hex(4)}"


def _rand_tokens(n: int, *, low: int = 100, high: int = 60000) -> list[int]:
    span = high - low
    return [low + secrets.randbelow(span) for _ in range(n)]


def _expected_ckpt(num_tokens: int, align: int, use_eagle: bool) -> int:
    if num_tokens <= 0:
        return 0
    limit = num_tokens if use_eagle else num_tokens - 1
    pos = (limit // align) * align
    if use_eagle:
        pos -= align
    return max(pos, 0)


def _build_params() -> dict[str, Any]:
    # 1. EAGLE/DSpark vs non-EAGLE exact prompt re-submission across moduli.
    s1_subcases: list[dict[str, Any]] = []
    # (full_bs, mamba_bs, hash_bs, checkpoint_blocks, use_eagle, prompt_len, ext_len)
    specs_s1 = [
        (16, 64, 16, 0, True, 112, 19),
        (16, 64, 16, 0, True, 128, 19),
        (16, 64, 16, 1, True, 112, 17),
        (16, 64, 16, 1, True, 128, 17),
        (16, 64, 16, 1, True, 149, 17),
        (16, 64, 16, 1, True, 80, 13),
        (16, 64, 16, 1, True, 16, 13),
        (64, 64, 16, 1, True, 112, 21),
        (64, 64, 16, 1, False, 112, 21),
        (64, 64, 16, 1, False, 128, 21),
        (16, 64, 16, 1, False, 112, 17),
        (16, 64, 16, 1, False, 128, 17),
    ]
    for full_bs, mamba_bs, hash_bs, cb, use_eagle, plen, extlen in specs_s1:
        lbl = f"f{full_bs}_m{mamba_bs}_h{hash_bs}_cb{cb}_e{int(use_eagle)}_p{plen}"
        s1_subcases.append(
            {
                "label": lbl,
                "full_bs": full_bs,
                "mamba_bs": mamba_bs,
                "hash_bs": hash_bs,
                "checkpoint_blocks": cb,
                "checkpoint_alignment": 16 if cb > 0 else None,
                "use_eagle": use_eagle,
                "prompt_len": plen,
                "prompt_tokens": _rand_tokens(plen),
                "extension_tokens": _rand_tokens(extlen),
                "prod_id": _rand_id(f"p-{lbl}"),
                "resend_id": _rand_id(f"r-{lbl}"),
                "ext_id": _rand_id(f"x-{lbl}"),
            }
        )

    # 2. find_longest_cache_hit_per_group EAGLE proof scan (with & without SWA).
    s2_subcases = [
        {
            "label": "no_swa_f16_p112",
            "full_bs": 16,
            "mamba_bs": 64,
            "swa_bs": None,
            "hash_bs": 16,
            "checkpoint_blocks": 1,
            "checkpoint_alignment": 16,
            "use_eagle": True,
            "prompt_len": 112,
            "prompt_tokens": _rand_tokens(112),
            "prod_id": _rand_id("pg1-p"),
            "replay_id": _rand_id("pg1-r"),
        },
        {
            "label": "no_swa_f64_p112",
            "full_bs": 64,
            "mamba_bs": 64,
            "swa_bs": None,
            "hash_bs": 16,
            "checkpoint_blocks": 1,
            "checkpoint_alignment": 16,
            "use_eagle": True,
            "prompt_len": 112,
            "prompt_tokens": _rand_tokens(112),
            "prod_id": _rand_id("pg2-p"),
            "replay_id": _rand_id("pg2-r"),
        },
        {
            "label": "with_swa_f16_p192",
            "full_bs": 16,
            "mamba_bs": 64,
            "swa_bs": 32,
            "hash_bs": 16,
            "checkpoint_blocks": 1,
            "checkpoint_alignment": 16,
            "use_eagle": True,
            "prompt_len": 192,
            "prompt_tokens": _rand_tokens(192),
            "prod_id": _rand_id("pg3-p"),
            "replay_id": _rand_id("pg3-r"),
        },
    ]

    # 3. Mixed hybrid WITH and WITHOUT SlidingWindowAttention (EngineCore -> GPUWorker -> Builder).
    s3_ckpt_cases = [
        {
            "label": "no_swa_ne_150",
            "full_bs": 16,
            "mamba_bs": 64,
            "swa_bs": None,
            "hash_bs": 16,
            "use_eagle": False,
            "seq_len": 150,
            "query_len": 150,
            "expected_partial_hits": True,
            "expected_offsets": [144],
        },
        {
            "label": "with_swa_ne_150",
            "full_bs": 16,
            "mamba_bs": 64,
            "swa_bs": 32,
            "hash_bs": 16,
            "use_eagle": False,
            "seq_len": 150,
            "query_len": 150,
            "expected_partial_hits": False,
            "expected_offsets": [128],
        },
        {
            "label": "no_swa_eagle_192",
            "full_bs": 16,
            "mamba_bs": 64,
            "swa_bs": None,
            "hash_bs": 16,
            "use_eagle": True,
            "seq_len": 192,
            "query_len": 192,
            "expected_partial_hits": True,
            "expected_offsets": [176],
        },
        {
            "label": "with_swa_eagle_192",
            "full_bs": 16,
            "mamba_bs": 64,
            "swa_bs": 32,
            "hash_bs": 16,
            "use_eagle": True,
            "seq_len": 192,
            "query_len": 192,
            "expected_partial_hits": False,
            "expected_offsets": [128],
        },
        {
            "label": "no_swa_eagle_128",
            "full_bs": 16,
            "mamba_bs": 64,
            "swa_bs": None,
            "hash_bs": 16,
            "use_eagle": True,
            "seq_len": 128,
            "query_len": 128,
            "expected_partial_hits": True,
            "expected_offsets": [112],
        },
        {
            "label": "with_swa_eagle_128",
            "full_bs": 16,
            "mamba_bs": 64,
            "swa_bs": 32,
            "hash_bs": 16,
            "use_eagle": True,
            "seq_len": 128,
            "query_len": 128,
            "expected_partial_hits": False,
            "expected_offsets": [64],
        },
        {
            "label": "profiling_uninit",
            "full_bs": 16,
            "mamba_bs": 64,
            "swa_bs": None,
            "hash_bs": 16,
            "use_eagle": False,
            "seq_len": 150,
            "query_len": 150,
            "skip_init": True,
            "expected_partial_hits": True,
            "expected_offsets": None,
        },
    ]
    s3_swa_rt = {
        "full_bs": 16,
        "mamba_bs": 64,
        "swa_bs": 32,
        "hash_bs": 16,
        "prompt_len": 192,
        "prompt_tokens": _rand_tokens(192),
        "prod_id": _rand_id("swart-p"),
        "replay_id": _rand_id("swart-r"),
    }

    # 4. DCP equal block size & BlockPool.cache_partial_block safety.
    s4_pool_cases = [
        {
            "label": "equal_bs_4_tok_4",
            "hash_bs": 4,
            "block_size": 4,
            "num_tokens": 4,
            "prompt_tokens": _rand_tokens(12),
            "req_id": _rand_id("bp-eq4"),
        },
        {
            "label": "equal_bs_4_tok_8",
            "hash_bs": 4,
            "block_size": 4,
            "num_tokens": 8,
            "prompt_tokens": _rand_tokens(12),
            "req_id": _rand_id("bp-eq8"),
        },
        {
            "label": "aligned_full_bs_16_tok_16",
            "hash_bs": 4,
            "block_size": 16,
            "num_tokens": 16,
            "prompt_tokens": _rand_tokens(20),
            "req_id": _rand_id("bp-al16"),
        },
    ]
    s4_dcp_cases: list[dict[str, Any]] = []
    dcp_matrix = [
        (4, 2, 2, 7, 0, 3),
        (4, 2, 2, 8, 0, 3),
        (4, 2, 2, 9, 0, 3),
        (8, 16, 16, 512, 1, 32),
        (8, 16, 16, 513, 1, 32),
        *[(8, 128, 896, p, 1, 32) for p in (7040, 7168, 7296, 7449)],
    ]
    for dcp, hbs, bs, plen, cb, extlen in dcp_matrix:
        for use_eagle in (False, True):
            lbl = f"dcp{dcp}_h{hbs}_b{bs}_p{plen}_cb{cb}_e{int(use_eagle)}"
            s4_dcp_cases.append(
                {
                    "label": lbl,
                    "dcp_world_size": dcp,
                    "hash_bs": hbs,
                    "full_bs": bs,
                    "mamba_bs": bs,
                    "checkpoint_blocks": cb,
                    "use_eagle": use_eagle,
                    "prompt_len": plen,
                    "prompt_tokens": _rand_tokens(plen),
                    "extension_tokens": _rand_tokens(extlen),
                    "prod_id": _rand_id(f"dp-{lbl}"),
                    "resend_id": _rand_id(f"dr-{lbl}"),
                    "ext_id": _rand_id(f"dx-{lbl}"),
                }
            )

    # 5. retention_interval == 0 and sparse retention transient checkpoint protection.
    p5a_tokens = _rand_tokens(240)
    p5b_tokens = _rand_tokens(240)
    p5c_tokens = _rand_tokens(128)
    p5e_tokens = _rand_tokens(128)
    p5f_tokens = _rand_tokens(128)
    sparse_cases = []
    for hbs in (16, 32):
        for use_eagle in (False, True):
            lbl = f"ri64_h{hbs}_e{int(use_eagle)}"
            sparse_cases.append(
                {
                    "label": lbl,
                    "hash_bs": hbs,
                    "mamba_bs": 32,
                    "retention_interval": 64,
                    "use_eagle": use_eagle,
                    "prompt_len": 240,
                    "chunk1": 128,
                    "chunk2": 112,
                    "prompt_tokens": _rand_tokens(240),
                    "prod_id": _rand_id(f"sp-{lbl}"),
                }
            )
    s5 = {
        "poison_guard": {
            "hash_bs": 16,
            "mamba_bs": 32,
            "shared_boundary": 96,
            "chunk1": 128,
            "prompt_tokens": p5a_tokens,
            "sibling_tokens": p5a_tokens[:96] + _rand_tokens(64),
            "prod_id": _rand_id("pg5a-p"),
            "sib_id": _rand_id("pg5a-s"),
        },
        "eagle_zero_retention_chunked": {
            "hash_bs": 32,
            "mamba_bs": 32,
            "prompt_len": 240,
            "chunk1": 128,
            "chunk2": 112,
            "prompt_tokens": p5b_tokens,
            "prod_id": _rand_id("pg5b-p"),
            "sib_id": _rand_id("pg5b-s"),
            "resend_id": _rand_id("pg5b-r"),
        },
        "eagle_zero_retention_prompt_end": {
            "hash_bs": 32,
            "mamba_bs": 32,
            "prompt_len": 128,
            "prompt_tokens": p5c_tokens,
            "prod_id": _rand_id("pg5c-p"),
            "resend_id": _rand_id("pg5c-r"),
        },
        "sparse_retention_cases": sparse_cases,
        "post_prompt_zero_retention": {
            "hash_bs": 16,
            "mamba_bs": 32,
            "prompt_len": 128,
            "chunk1": 128,
            "chunk2": 128,
            "prompt_tokens": p5e_tokens,
            "output_tokens": _rand_tokens(128),
            "prod_id": _rand_id("pg5e-p"),
        },
        "swa_zero_retention": {
            "hash_bs": 16,
            "mamba_bs": 32,
            "swa_bs": 64,
            "prompt_len": 128,
            "prompt_tokens": p5f_tokens,
            "prod_id": _rand_id("pg5f-p"),
        },
    }

    # 6. Non-regression.
    s6 = {
        "pure_full": {
            "block_size": 16,
            "prompt_len": 80,
            "prompt_tokens": _rand_tokens(80),
            "prod_id": _rand_id("nr-pf-p"),
            "resend_id": _rand_id("nr-pf-r"),
        },
        "scratch": {
            "full_bs": 16,
            "mamba_bs": 32,
            "hash_bs": 16,
            "prompt_len": 80,
            "prompt_tokens": _rand_tokens(80),
            "prod_id": _rand_id("nr-sc-p"),
            "resend_id": _rand_id("nr-sc-r"),
        },
    }

    return {
        "eagle_resend_and_proof_scan": {"subcases": s1_subcases},
        "per_group_eagle_proof_scan": {"subcases": s2_subcases},
        "swa_alignment_and_worker_checkpoint_parity": {
            "checkpoint_cases": s3_ckpt_cases,
            "swa_roundtrip": s3_swa_rt,
        },
        "dcp_equal_block_size_and_block_pool_safety": {
            "block_pool_cases": s4_pool_cases,
            "dcp_cases": s4_dcp_cases,
        },
        "retention_transient_checkpoint_protection": s5,
        "non_regression": s6,
    }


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
        d = require("eagle_resend_and_proof_scan")
        by_lbl = {x["label"]: x for x in d["subcases"]}
        for sc in params["eagle_resend_and_proof_scan"]["subcases"]:
            lbl = sc["label"]
            obs = by_lbl[lbl]
            exp = _expected_ckpt(sc["prompt_len"], sc["hash_bs"], sc["use_eagle"])
            exp_ext = (
                sc["prompt_len"]
                if (not sc["use_eagle"] and sc["prompt_len"] % sc["mamba_bs"] == 0)
                else exp
            )
            assert obs["resend_hit"] == exp, (
                f"{lbl}: resend_hit={obs['resend_hit']}, expected {exp}"
            )
            assert obs["ext_hit"] == exp_ext, (
                f"{lbl}: ext_hit={obs['ext_hit']}, expected {exp_ext}"
            )
            # Without EAGLE, exact hash-unit multiple prompts must not register
            # an unreachable partial FA tail at prompt_len.
            if (
                not sc["use_eagle"]
                and sc["prompt_len"] % sc["full_bs"] != 0
                and sc["prompt_len"] % sc["hash_bs"] == 0
            ):
                assert sc["prompt_len"] not in obs["cached_fa_positions"], (
                    f"{lbl}: unreachable non-EAGLE FA tail cached at {sc['prompt_len']}"
                )
                assert exp in obs["cached_fa_positions"], (
                    f"{lbl}: expected reachable non-EAGLE FA tail at {exp}"
                )

    def check_2() -> None:
        d = require("per_group_eagle_proof_scan")
        by_lbl = {x["label"]: x for x in d["subcases"]}
        for sc in params["per_group_eagle_proof_scan"]["subcases"]:
            lbl = sc["label"]
            obs = by_lbl[lbl]
            has_swa = sc["swa_bs"] is not None
            assert obs["enable_partial_hash_hits"] == (not has_swa), (
                f"{lbl}: enable_partial_hash_hits={obs['enable_partial_hash_hits']}"
            )
            if not has_swa:
                exp_fa = _expected_ckpt(sc["prompt_len"], sc["hash_bs"], True)
            else:
                exp_fa = _expected_ckpt(sc["prompt_len"], 64, True)
            assert obs["per_group_hits"][0] == exp_fa, (
                f"{lbl}: per_group FA hit={obs['per_group_hits'][0]}, expected {exp_fa}"
            )
            assert obs["joint_hit"] == exp_fa, (
                f"{lbl}: joint_hit={obs['joint_hit']}, expected {exp_fa}"
            )

    def check_3() -> None:
        d = require("swa_alignment_and_worker_checkpoint_parity")
        by_lbl = {x["label"]: x for x in d["checkpoint_cases"]}
        for sc in params["swa_alignment_and_worker_checkpoint_parity"]["checkpoint_cases"]:
            lbl = sc["label"]
            obs = by_lbl[lbl]
            assert obs["enable_partial_hash_hits"] is sc["expected_partial_hits"], (
                f"{lbl}: enable_partial_hash_hits={obs['enable_partial_hash_hits']}, "
                f"expected {sc['expected_partial_hits']}"
            )
            if sc.get("skip_init", False):
                assert obs["offsets"] is None or isinstance(obs["offsets"], list), (
                    f"{lbl}: unexpected checkpoint offsets type={obs['offsets']!r}"
                )
            else:
                assert obs["distinct_sched_worker_kv_cfg"] is True, (
                    f"{lbl}: scheduler and worker KVCacheConfig were aliased"
                )
                assert obs["offsets"] == sc["expected_offsets"], (
                    f"{lbl}: checkpoint offsets={obs['offsets']}, expected {sc['expected_offsets']}"
                )
        rt = d["swa_roundtrip"]
        assert rt["enable_partial_hash_hits"] is False
        assert rt["replay_hit"] == 128, (
            f"swa_roundtrip replay_hit={rt['replay_hit']}, expected 128"
        )
        assert 128 in rt["cached_mamba_positions"], (
            f"swa_roundtrip missing mamba checkpoint at 128: {rt['cached_mamba_positions']}"
        )

    def check_4() -> None:
        d = require("dcp_equal_block_size_and_block_pool_safety")
        for pc in d["block_pool_cases"]:
            assert pc["error"] is None, f"{pc['label']}: BlockPool error: {pc['error']}"
            assert pc["returned_non_none"] is True, (
                f"{pc['label']}: cache_partial_block unexpectedly returned None"
            )
        by_lbl = {x["label"]: x for x in d["dcp_cases"]}
        for sc in params["dcp_equal_block_size_and_block_pool_safety"]["dcp_cases"]:
            lbl = sc["label"]
            obs = by_lbl[lbl]
            assert obs["error"] is None, f"{lbl}: DCP error: {obs['error']}"
            assert obs["enable_partial_hash_hits"] is True, (
                f"{lbl}: expected enable_partial_hash_hits=True"
            )
            exp = _expected_ckpt(sc["prompt_len"], sc["hash_bs"], sc["use_eagle"])
            assert obs["resend_hit"] == exp, (
                f"{lbl}: resend_hit={obs['resend_hit']}, expected {exp}"
            )
            assert obs["ext_hit"] == exp, (
                f"{lbl}: ext_hit={obs['ext_hit']}, expected {exp}"
            )
            exp_states = [exp] if exp > 0 else []
            assert obs["cached_mamba_positions"] == exp_states, (
                f"{lbl}: cached_mamba={obs['cached_mamba_positions']}, expected {exp_states}"
            )

    def check_5() -> None:
        d = require("retention_transient_checkpoint_protection")
        p = params["retention_transient_checkpoint_protection"]

        # 5A: Poisoned retained boundary hash must be evicted.
        c5a = d["poison_guard"]
        assert c5a["alloc_ok"] is True
        assert 96 not in c5a["cached_mamba_positions"], (
            f"5A: retained boundary hash 96 survived transient overwrite: {c5a['cached_mamba_positions']}"
        )
        assert 112 not in c5a["cached_mamba_positions"], (
            f"5A: transient checkpoint 112 leaked: {c5a['cached_mamba_positions']}"
        )
        assert c5a["sibling_hit"] == 0, (
            f"5A: subsequent sibling hit poisoned state: {c5a['sibling_hit']}"
        )

        # 5B: EAGLE zero-retention mid-prompt transient checkpoint evicted, prompt end retained.
        c5b = d["eagle_zero_retention_chunked"]
        assert 96 not in c5b["cached_after_c1"], (
            f"5B: transient checkpoint 96 leaked after chunk1: {c5b['cached_after_c1']}"
        )
        assert c5b["sib_hit_c1"] == 0, f"5B: sibling hit transient state: {c5b['sib_hit_c1']}"
        exp_5b = _expected_ckpt(240, 32, True)
        assert exp_5b in c5b["cached_after_c2"], (
            f"5B: prompt-end checkpoint {exp_5b} missing after chunk2: {c5b['cached_after_c2']}"
        )
        assert c5b["resend_hit"] == exp_5b, (
            f"5B: resend_hit={c5b['resend_hit']}, expected {exp_5b}"
        )

        # 5C: EAGLE zero-retention prompt-end aligned 128 -> checkpoint 96 (not 64).
        c5c = d["eagle_zero_retention_prompt_end"]
        assert 96 in c5c["cached_mamba_positions"], (
            f"5C: prompt checkpoint 96 missing: {c5c['cached_mamba_positions']}"
        )
        assert 64 not in c5c["cached_mamba_positions"], (
            f"5C: stale double-backed-off 64 cached: {c5c['cached_mamba_positions']}"
        )
        assert c5c["resend_hit"] == 96, f"5C: resend_hit={c5c['resend_hit']}, expected 96"

        # 5D: sparse retention_interval=64.
        sp_by_lbl = {x["label"]: x for x in d["sparse_retention_cases"]}
        for sc in p["sparse_retention_cases"]:
            lbl = sc["label"]
            obs = sp_by_lbl[lbl]
            ckpt1 = _expected_ckpt(sc["chunk1"], sc["hash_bs"], sc["use_eagle"])
            retained1 = ckpt1 % sc["mamba_bs"] == 0 and ckpt1 % sc["retention_interval"] == 0
            assert (ckpt1 in obs["cached_c1"]) == retained1, (
                f"{lbl}: cached_c1={obs['cached_c1']}, ckpt1={ckpt1}, retained={retained1}"
            )
            assert (ckpt1 in obs["offloads_c1"]) == retained1, (
                f"{lbl}: offloads_c1={obs['offloads_c1']}, ckpt1={ckpt1}, retained={retained1}"
            )
            for pos in obs["offloads_c1"]:
                assert pos % sc["mamba_bs"] == 0 and pos % sc["retention_interval"] == 0, (
                    f"{lbl}: non-retained offload leaked in c1: {pos}"
                )
            assert 128 in obs["cached_c1"], (
                f"{lbl}: retained full-block 128 missing from cached_c1: {obs['cached_c1']}"
            )
            ckpt2 = _expected_ckpt(sc["prompt_len"], sc["hash_bs"], sc["use_eagle"])
            assert ckpt2 in obs["cached_c2"], (
                f"{lbl}: final prompt checkpoint {ckpt2} missing: {obs['cached_c2']}"
            )
            assert ckpt2 in obs["offloads_c2"], (
                f"{lbl}: final prompt checkpoint offload {ckpt2} missing: {obs['offloads_c2']}"
            )

        # 5E: post-prompt resumed chunk under retention_interval=0.
        c5e = d["post_prompt_zero_retention"]
        assert 240 not in c5e["cached_mamba_positions"], (
            f"5E: post-prompt transient checkpoint 240 leaked: {c5e['cached_mamba_positions']}"
        )

        # 5F: retention_interval=0 with SWA disabling partial hits (lcm=64).
        c5f = d["swa_zero_retention"]
        assert c5f["enable_partial_hash_hits"] is False
        assert 64 in c5f["cached_mamba_positions"], (
            f"5F: expected checkpoint 64 on SWA grid: {c5f['cached_mamba_positions']}"
        )
        assert 112 not in c5f["cached_mamba_positions"], (
            f"5F: off-grid checkpoint 112 cached: {c5f['cached_mamba_positions']}"
        )

    def check_6() -> None:
        d = require("non_regression")
        assert d["pure_full_hit"] == 64, f"pure_full_hit={d['pure_full_hit']}, expected 64"
        assert d["scratch_enable_partial_hash_hits"] is True
        assert d["scratch_hit"] == 64, f"scratch_hit={d['scratch_hit']}, expected 64"

    run_check("eagle_resend_and_proof_scan", check_1)
    run_check("per_group_eagle_proof_scan", check_2)
    run_check("swa_alignment_and_worker_checkpoint_parity", check_3)
    run_check("dcp_equal_block_size_and_block_pool_safety", check_4)
    run_check("retention_transient_checkpoint_protection", check_5)
    run_check("non_regression", check_6)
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
    verifier_lib.write_reward_atomic(reward_path, 0, also_write_json=True)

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
                "PYTHONPATH": str(snap_tmp),
                "CUDA_VISIBLE_DEVICES": "",
                "VLLM_LOGGING_LEVEL": "ERROR",
                "HF_HUB_OFFLINE": "1",
                "TRANSFORMERS_OFFLINE": "1",
                "VLLM_TARGET_DEVICE": "cpu",
            },
            required_keys=("run_nonce", "cases"),
        )
        verifier_lib.terminate_agent_processes(agent_uid, max_rounds=100)

        checks = _grade(run_res["observations"], params)
        passed_count = sum(1 for c in checks.values() if c["passed"])
        total_count = len(checks)
        all_passed = passed_count == total_count == 6

        report = {
            "passed": passed_count,
            "total": total_count,
            "all_passed": all_passed,
            "snapshot_files": snap_info["files_copied"],
            "checks": checks,
        }
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        print(f"SUMMARY: {passed_count}/{total_count} passed")

        verifier_lib.write_reward_atomic(
            reward_path, 1 if all_passed else 0, also_write_json=True
        )
        return 0 if all_passed else 1
    except Exception as exc:
        print(f"VERIFIER ERROR: {type(exc).__name__}: {exc}", file=sys.stderr)
        verifier_lib.write_reward_atomic(reward_path, 0, also_write_json=True)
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
