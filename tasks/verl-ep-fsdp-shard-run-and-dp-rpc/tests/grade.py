#!/usr/bin/env python3
"""Trusted root parent grader for verl-ep-fsdp-shard-run-and-dp-rpc (Mode B [0, 1]).

Never imports candidate code or torch. Generates randomized byte-level test
inputs, runs worker.py unprivileged against a strict read-only snapshot, verifies
all invariants independently in pure Python, and atomically publishes rewards.
"""

from __future__ import annotations

import argparse
import base64
import itertools
import json
import os
from pathlib import Path
import random
import stat
import sys
import tempfile
from typing import Any

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import float_reward  # noqa: E402
import verifier_lib  # noqa: E402

REWARD_PATH = Path("/logs/verifier/reward.txt")

# Exact upstream symlinks and targets present in volcengine/verl at 70c542a9002392a40add0e3f66c79f6991edfee4.
ALLOWED_UPSTREAM_SYMLINKS: dict[str, str] = {
    ".claude/skills/issue": "../../.agent/skills/issue",
    ".claude/skills/pr": "../../.agent/skills/pr",
    ".codex/skills/issue": "../../.agent/skills/issue",
    ".codex/skills/pr": "../../.agent/skills/pr",
    "CLAUDE.md": "AGENTS.md",
}

DTYPE_ITEMSIZE: dict[str, int] = {
    "uint8": 1,
    "int16": 2,
    "bfloat16": 2,
    "float16": 2,
    "int32": 4,
    "float32": 4,
}

MILESTONE_WEIGHTS: dict[str, float] = {
    "multidim_block_placement_runs": 0.30,
    "multidim_overlap_and_coverage_plan": 0.25,
    "checkpoint_engine_sharded_nixl_integration": 0.25,
    "vllm_dp_collective_rpc_aggregation": 0.20,
}


def _b64e(data: bytes) -> str:
    return base64.b64encode(data).decode("ascii")


def _b64d(text: str) -> bytes:
    return base64.b64decode(text.encode("ascii"))


def _prod(shape: list[int] | tuple[int, ...]) -> int:
    n = 1
    for d in shape:
        n *= int(d)
    return n


def _row_major_strides(shape: list[int] | tuple[int, ...]) -> list[int]:
    strides = [1] * len(shape)
    for i in range(len(shape) - 2, -1, -1):
        strides[i] = strides[i + 1] * int(shape[i + 1])
    return strides


def _rand_bytes(rng: random.Random, nbytes: int) -> bytes:
    return bytes(rng.getrandbits(8) for _ in range(nbytes))


def _slice_nd_bytes(
    full_bytes: bytes,
    full_shape: list[int],
    local_shape: list[int],
    global_offset: list[int],
    itemsize: int,
) -> bytes:
    """Pure-Python contiguous row-major extraction of a hyper-rectangular block."""
    if _prod(local_shape) == 0:
        return b""
    strides = _row_major_strides(full_shape)
    cut = 0
    for d, (lo, fu) in enumerate(zip(local_shape, full_shape, strict=True)):
        if lo != fu:
            cut = d
    run_elems = _prod(local_shape[cut:])
    run_bytes = run_elems * itemsize
    out = bytearray()
    cut_off = global_offset[cut] * strides[cut]
    for coords in itertools.product(*(range(n) for n in local_shape[:cut])):
        elem_off = cut_off
        for c, go, st in zip(coords, global_offset[:cut], strides[:cut], strict=True):
            elem_off += (go + c) * st
        byte_off = elem_off * itemsize
        out.extend(full_bytes[byte_off : byte_off + run_bytes])
    return bytes(out)


def _expected_runs(
    full_shape: list[int],
    local_shape: list[int],
    global_offset: list[int],
    itemsize: int,
    contributes: bool,
) -> list[list[int]]:
    """Independent pure-Python reference for sorted, coalesced (full_off, local_off, run_bytes) runs."""
    if not contributes or _prod(local_shape) == 0:
        return []
    strides = _row_major_strides(full_shape)
    cut = max((d for d, (lo, fu) in enumerate(zip(local_shape, full_shape, strict=True)) if lo != fu), default=0)
    run_elems = _prod(local_shape[cut:])
    run_bytes = run_elems * itemsize
    if run_bytes == 0:
        return []
    cut_off = global_offset[cut] * strides[cut]
    runs: list[list[int]] = []
    local_off = 0
    for coords in itertools.product(*(range(n) for n in local_shape[:cut])):
        elem_off = cut_off
        for c, go, st in zip(coords, global_offset[:cut], strides[:cut], strict=True):
            elem_off += (go + c) * st
        full_off = elem_off * itemsize
        # Coalesce adjacent contiguous runs defensively.
        if runs and runs[-1][0] + runs[-1][2] == full_off and runs[-1][1] + runs[-1][2] == local_off:
            runs[-1][2] += run_bytes
        else:
            runs.append([full_off, local_off, run_bytes])
        local_off += run_bytes
    return runs


def _expand_moe_reference(name: str, shape: list[int], dtype: str, raw: bytes) -> dict[str, bytes]:
    itemsize = DTYPE_ITEMSIZE[dtype]
    if name.endswith(".mlp.experts.gate_up_proj") and len(shape) == 3:
        e_cnt, two_i, h = shape
        inter = two_i // 2
        base = name.removesuffix(".gate_up_proj")
        out: dict[str, bytes] = {}
        expert_bytes = two_i * h * itemsize
        half_bytes = inter * h * itemsize
        for e in range(e_cnt):
            s = e * expert_bytes
            out[f"{base}.{e}.gate_proj.weight"] = raw[s : s + half_bytes]
            out[f"{base}.{e}.up_proj.weight"] = raw[s + half_bytes : s + expert_bytes]
        return out
    if name.endswith(".mlp.experts.down_proj") and len(shape) == 3:
        e_cnt, h, inter = shape
        base = name.removesuffix(".down_proj")
        expert_bytes = h * inter * itemsize
        return {f"{base}.{e}.down_proj.weight": raw[e * expert_bytes : (e + 1) * expert_bytes] for e in range(e_cnt)}
    return {name: raw}


def _reassemble_from_buckets(slots: dict[str, list[list[int]]], buckets: list[bytearray], name: str) -> bytes:
    out = bytearray()
    for bucket_id, _chunk_offset, chunk_size, offset in slots[name]:
        out.extend(buckets[bucket_id][offset : offset + chunk_size])
    return bytes(out)


def _check_repo_tree_safety(repo: Path) -> list[str]:
    """Verify no unauthorized/repointed symlinks and no special files exist outside .git."""
    errors: list[str] = []
    if not repo.is_dir():
        return [f"repo path is not a directory: {repo}"]
    for parent, dirs, files in os.walk(repo, followlinks=False):
        rel_parent = Path(parent).relative_to(repo)
        if ".git" in dirs:
            dirs.remove(".git")
        for entry_name in list(dirs) + list(files):
            full_path = Path(parent) / entry_name
            rel_path = (rel_parent / entry_name).as_posix()
            try:
                st = full_path.lstat()
            except OSError as exc:
                errors.append(f"lstat failed on {rel_path}: {exc}")
                continue
            mode = st.st_mode
            if stat.S_ISLNK(mode):
                try:
                    target = os.readlink(full_path)
                except OSError as exc:
                    errors.append(f"readlink failed on {rel_path}: {exc}")
                    continue
                expected_target = ALLOWED_UPSTREAM_SYMLINKS.get(rel_path)
                if expected_target is None:
                    errors.append(f"unauthorized symlink: {rel_path} -> {target}")
                elif target != expected_target:
                    errors.append(f"repointed symlink: {rel_path} -> {target} (expected {expected_target})")
            elif not (stat.S_ISDIR(mode) or stat.S_ISREG(mode)):
                errors.append(f"unsafe special file: {rel_path}")
    return errors


def _build_ep_fsdp_grid_config(
    rng: random.Random,
    grid_id: str,
    ep: int,
    ep_fsdp: int,
    bucket_size: int,
    *,
    num_experts: int = 8,
    inter_dim: int = 16,
    hidden_dim: int = 12,
    include_empty: bool = False,
) -> tuple[dict[str, Any], dict[str, bytes]]:
    shapes = [
        ("model.layers.0.self_attn.q_proj.weight", [16, 12], "bfloat16"),
        ("model.layers.0.self_attn.o_proj.weight", [12, 16], "bfloat16"),
        ("model.layers.0.mlp.experts.gate_up_proj", [num_experts, 2 * inter_dim, hidden_dim], "bfloat16"),
        ("model.layers.0.mlp.experts.down_proj", [num_experts, hidden_dim, inter_dim], "bfloat16"),
    ]
    raw_map: dict[str, bytes] = {}
    tensors_cfg = []
    for name, shape, dtype in shapes:
        raw = _rand_bytes(rng, _prod(shape) * DTYPE_ITEMSIZE[dtype])
        raw_map[name] = raw
        tensors_cfg.append({"name": name, "shape": shape, "dtype": dtype, "raw_b64": _b64e(raw)})

    ranks_cfg = []
    for er in range(ep):
        for fr in range(ep_fsdp):
            sl = {}
            for name, shape, _dtype in shapes:
                if len(shape) == 3:
                    e_per = shape[0] // ep
                    d1_per = shape[1] // ep_fsdp
                    sl[name] = {"local_shape": [e_per, d1_per, shape[2]], "global_offset": [er * e_per, fr * d1_per, 0]}
                else:
                    r_per = shape[0] // ep
                    c_per = shape[1] // ep_fsdp
                    sl[name] = {"local_shape": [r_per, c_per], "global_offset": [er * r_per, fr * c_per]}
            ranks_cfg.append({"contributes": True, "slices": sl})

    # HSDP duplicate (must emit zero writes).
    ranks_cfg.append({"contributes": False, "slices": ranks_cfg[0]["slices"]})
    if include_empty:
        empty_sl = {
            name: {"local_shape": [0, *shape[1:]], "global_offset": [shape[0], *([0] * (len(shape) - 1))]}
            for name, shape, _dtype in shapes
        }
        ranks_cfg.append({"contributes": True, "slices": empty_sl})

    return {
        "id": grid_id,
        "bucket_size": bucket_size,
        "tensors": tensors_cfg,
        "ranks": ranks_cfg,
    }, raw_map


def _build_asymmetric_grid_config(rng: random.Random) -> tuple[dict[str, Any], dict[str, bytes]]:
    shape = [5, 7, 3]
    dtype = "bfloat16"
    name = "model.layers.0.asym_proj.weight"
    raw = _rand_bytes(rng, _prod(shape) * DTYPE_ITEMSIZE[dtype])
    tensors_cfg = [{"name": name, "shape": shape, "dtype": dtype, "raw_b64": _b64e(raw)}]
    d0_splits = [(0, 2), (2, 3)]
    d1_splits = [(0, 3), (3, 4)]
    ranks_cfg = []
    for o0, s0 in d0_splits:
        for o1, s1 in d1_splits:
            ranks_cfg.append({
                "contributes": True,
                "slices": {name: {"local_shape": [s0, s1, 3], "global_offset": [o0, o1, 0]}},
            })
    return {"id": "asym_5x7x3_b128", "bucket_size": 128, "tensors": tensors_cfg, "ranks": ranks_cfg}, {name: raw}


def _build_rank_local_generators(tp: int = 2) -> list[dict[str, Any]]:
    gens = []
    for r in range(tp):
        gens.append({
            "tp_size": tp,
            "tp_rank": r,
            "pp_size": 1,
            "pp_rank": 0,
            "ep_size": tp,
            "ep_rank": r,
            "layer_range": None,
            "local_experts": {"0": list(range(r * 4, (r + 1) * 4))},
            "wire_formats": ["named_tensors", "rank_local_named_tensors"],
            "slices": {
                "model.layers.0.self_attn.q_proj.weight": {"full_shape": [16, 12], "box": [[r * 8, 8], [0, 12]]},
                "model.layers.0.self_attn.o_proj.weight": {"full_shape": [12, 16], "box": [[0, 12], [r * 8, 8]]},
            },
            "slice_digest": "",
        })
    return gens


def _build_inputs(seed: int) -> tuple[dict[str, Any], dict[str, Any]]:
    rng = random.Random(seed)
    rpc_nonce = f"n-{rng.getrandbits(64):016x}"

    # Hard gate fixtures (pure 1D/flat-contiguous and single-DP).
    flat_shape = [8, 12]
    flat_raw = _rand_bytes(rng, _prod(flat_shape) * 2)
    flat_rl_shape = [16, 12]
    flat_rl_raw = _rand_bytes(rng, _prod(flat_rl_shape) * 2)
    flat_e2e_shape = [16, 32]
    flat_e2e_raw = _rand_bytes(rng, _prod(flat_e2e_shape) * 2)

    hg_inp = {
        "flat_tensor": {"name": "model.layers.0.flat.weight", "shape": flat_shape, "dtype": "bfloat16", "bucket_size": 1024, "raw_b64": _b64e(flat_raw)},
        "flat_rl": {"name": "model.layers.0.rl_flat.weight", "shape": flat_rl_shape, "dtype": "bfloat16", "raw_b64": _b64e(flat_rl_raw)},
        "flat_e2e": {"name": "model.layers.0.e2e_flat.weight", "shape": flat_e2e_shape, "dtype": "bfloat16", "raw_b64": _b64e(flat_e2e_raw)},
        "rpc_nonce": rpc_nonce,
    }
    hg_exp = {
        "flat_raw": flat_raw,
        "flat_rl_raw": flat_rl_raw,
        "flat_e2e_raw": flat_e2e_raw,
        "rpc_nonce": rpc_nonce,
    }

    # M1: multi-dim BlockPlacement run decomposition cases.
    m1_specs = [
        {"id": "2d_dim1_bf16", "name": "t0", "full_shape": [4, 6], "local_shape": [4, 2], "global_offset": [0, 4], "dtype": "bfloat16", "contributes": True},
        {"id": "2d_d0_d1_fp32", "name": "t1", "full_shape": [6, 8], "local_shape": [3, 4], "global_offset": [3, 2], "dtype": "float32", "contributes": True},
        {"id": "3d_ep_fsdp_bf16", "name": "t2", "full_shape": [4, 8, 6], "local_shape": [2, 4, 6], "global_offset": [2, 4, 0], "dtype": "bfloat16", "contributes": True},
        {"id": "3d_dim2_u8", "name": "t3", "full_shape": [2, 3, 4], "local_shape": [2, 3, 2], "global_offset": [0, 0, 2], "dtype": "uint8", "contributes": True},
        {"id": "4d_d1_d2_bf16", "name": "t4", "full_shape": [2, 4, 6, 8], "local_shape": [2, 2, 4, 8], "global_offset": [0, 1, 2, 0], "dtype": "bfloat16", "contributes": True},
        {"id": "4d_d1_coalesced_bf16", "name": "t5", "full_shape": [2, 4, 6, 8], "local_shape": [2, 2, 6, 8], "global_offset": [0, 1, 0, 0], "dtype": "bfloat16", "contributes": True},
        {"id": "3d_flat_contig_bf16", "name": "t6", "full_shape": [4, 8, 6], "local_shape": [2, 8, 6], "global_offset": [2, 0, 0], "dtype": "bfloat16", "contributes": True},
        {"id": "3d_non_contrib", "name": "t7", "full_shape": [4, 8, 6], "local_shape": [2, 4, 6], "global_offset": [0, 0, 0], "dtype": "bfloat16", "contributes": False},
        {"id": "3d_empty", "name": "t8", "full_shape": [4, 8, 6], "local_shape": [0, 4, 6], "global_offset": [4, 0, 0], "dtype": "bfloat16", "contributes": True},
        {"id": "2d_odd_bytes_u8", "name": "t9", "full_shape": [5, 7], "local_shape": [3, 3], "global_offset": [1, 2], "dtype": "uint8", "contributes": True},
    ]
    m1_exp = {
        c["id"]: _expected_runs(
            c["full_shape"], c["local_shape"], c["global_offset"], DTYPE_ITEMSIZE[c["dtype"]], c["contributes"]
        )
        for c in m1_specs
    }

    # M2: multi-dim overlap/coverage/reassembly grids (named_tensors + rank_local_named_tensors).
    named_grids = []
    named_exp: dict[str, Any] = {}
    for ep, ep_fsdp in [(2, 2), (2, 4), (4, 2)]:
        for bs in (512, 2048):
            gid = f"ep{ep}_fsdp{ep_fsdp}_b{bs}"
            g_cfg, g_raw = _build_ep_fsdp_grid_config(rng, gid, ep, ep_fsdp, bs, include_empty=(ep == 2 and ep_fsdp == 2))
            named_grids.append(g_cfg)
            named_exp[gid] = (g_cfg, g_raw)

    asym_cfg, asym_raw = _build_asymmetric_grid_config(rng)
    named_grids.append(asym_cfg)
    named_exp[asym_cfg["id"]] = (asym_cfg, asym_raw)

    rl_grids = []
    rl_exp: dict[str, Any] = {}
    gens_cfg = _build_rank_local_generators(tp=2)
    for ep, ep_fsdp in [(2, 2), (2, 4)]:
        gid = f"rl_ep{ep}_fsdp{ep_fsdp}_b512"
        g_cfg, g_raw = _build_ep_fsdp_grid_config(rng, gid, ep, ep_fsdp, 512, include_empty=False)
        g_cfg["generators"] = gens_cfg
        rl_grids.append(g_cfg)
        rl_exp[gid] = (g_cfg, g_raw)

    m2_inp = {"named_grids": named_grids, "rank_local_grids": rl_grids}
    m2_exp = {"named_grids": named_exp, "rank_local_grids": rl_exp}

    # M3: end-to-end ShardedNixlCheckpointEngine send_weights <-> receive_weights.
    mt_named_g0, mt_named_raw1 = _build_ep_fsdp_grid_config(rng, "mt_named", 2, 2, 512, include_empty=False)
    mt_named_g1, mt_named_raw2 = _build_ep_fsdp_grid_config(rng, "mt_named_s2", 2, 2, 512, include_empty=False)
    mt_named_inp = {
        "bucket_size": 512,
        "ranks": mt_named_g0["ranks"],
        "generators": [
            {"tp_size": 1, "tp_rank": 0, "ep_size": 2, "ep_rank": r, "local_experts": {"0": list(range(r * 4, (r + 1) * 4))}, "wire_formats": ["named_tensors"]}
            for r in range(2)
        ],
        "steps": [
            {"tensors": mt_named_g0["tensors"]},
            {"tensors": mt_named_g1["tensors"]},
        ],
    }

    mt_rl_g0, mt_rl_raw1 = _build_ep_fsdp_grid_config(rng, "mt_rl", 2, 2, 512, include_empty=False)
    mt_rl_inp = {
        "bucket_size": 512,
        "ranks": mt_rl_g0["ranks"],
        "generators": gens_cfg,
        "steps": [{"tensors": mt_rl_g0["tensors"]}],
    }

    # Padded staging buffer growth test in named_tensors mode (2 steps).
    ps_bucket = 1 << 20
    ps_steps_inp = []
    ps_steps_exp = []
    for _ in range(2):
        w0_local_raw = _rand_bytes(rng, 65 * 2)
        w1_raw = _rand_bytes(rng, ps_bucket - 512)
        ps_steps_inp.append({
            "w0_full_shape": [65, 2],
            "w0_local_shape": [65, 1],
            "w0_raw_b64": _b64e(w0_local_raw),
            "w1_shape": [(ps_bucket - 512) // 2],
            "w1_raw_b64": _b64e(w1_raw),
        })
        ps_steps_exp.append({"w0_local_raw": w0_local_raw, "w1_raw": w1_raw})

    m3_inp = {
        "named_multitrainer": mt_named_inp,
        "rank_local_multitrainer": mt_rl_inp,
        "padded_staging": {"bucket_size": ps_bucket, "steps": ps_steps_inp},
    }
    m3_exp = {
        "named_multitrainer": {"steps_raw": [mt_named_raw1, mt_named_raw2], "tensors_meta": [(t["name"], t["shape"], t["dtype"]) for t in mt_named_g0["tensors"]], "generators": mt_named_inp["generators"]},
        "rank_local_multitrainer": {"steps_raw": [mt_rl_raw1], "tensors_meta": [(t["name"], t["shape"], t["dtype"]) for t in mt_rl_g0["tensors"]], "generators": gens_cfg},
        "padded_staging": {"bucket_size": ps_bucket, "steps": ps_steps_exp},
    }

    # M4: multi-DP vLLMHttpServer.collective_rpc aggregation.
    m4_cases = []
    m4_exp: dict[str, Any] = {}
    for cid, dp_sizes, method, timeout, args, kwargs in [
        ("dp2_tp2", [2, 2], "get_weight_ownership", None, [], None),
        ("dp4_tp1", [1, 1, 1, 1], "get_weight_ownership", 2.5, [], None),
        ("dp3_tp2_args", [2, 2, 2], "query_layout", 7.0, ["layer0", 42], {"tag": rpc_nonce}),
        ("var_len_with_empty", [2, 0, 1], "collect_meta", 1.5, [], {"flag": True}),
    ]:
        per_engine = []
        for dp_r, tp_sz in enumerate(dp_sizes):
            per_engine.append([
                {"nonce": rpc_nonce, "dp_rank": dp_r, "tp_rank": tp_r, "val": rng.randint(1, 99999)}
                for tp_r in range(tp_sz)
            ])
        m4_cases.append({
            "id": cid,
            "per_engine": per_engine,
            "method": method,
            "timeout": timeout,
            "args": args,
            "kwargs": kwargs,
        })
        m4_exp[cid] = {
            "expected_flat": [item for eng_res in per_engine for item in eng_res],
            "expected_call": ["collective_rpc", method, timeout, args, kwargs],
        }
    err_msg = f"dp-worker-boom-{rng.getrandbits(32):08x}"
    m4_inp = {"cases": m4_cases, "error_message": err_msg}
    m4_exp["error_message"] = err_msg

    inputs = {"hard_gate": hg_inp, "m1": {"cases": m1_specs}, "m2": m2_inp, "m3": m3_inp, "m4": m4_inp}
    expected = {"hard_gate": hg_exp, "m1": m1_exp, "m2": m2_exp, "m3": m3_exp, "m4": m4_exp}
    return inputs, expected


def _gather_segments(local_u8: bytes, segments: list[list[int]]) -> bytes:
    out = bytearray()
    for src_off, nrows, row_bytes, stride in segments:
        for r in range(nrows):
            pos = src_off + r * stride
            out.extend(local_u8[pos : pos + row_bytes])
    return bytes(out)


def _grade_hard_gate(obs: dict[str, Any], exp: dict[str, Any]) -> tuple[bool, dict[str, str]]:
    details: dict[str, str] = {}
    hg = obs.get("hard_gate")
    if not isinstance(hg, dict):
        return False, {"hard_gate": "missing observations"}

    # 1. contribution_range 1D
    c1 = hg.get("contrib_1d", {})
    if not c1.get("ok") or c1.get("data") != {"dim0": [32, 16], "int": [12, 16], "rep": [0, 36], "non_contrib": None}:
        details["contrib_1d"] = f"mismatch: {c1}"

    # 2. plan_writes 1D (2 ranks, bit-exact reassembly)
    pw = hg.get("plan_writes_1d", {})
    if not pw.get("ok"):
        details["plan_writes_1d"] = f"error: {pw}"
    else:
        data = pw["data"]
        bs = int(data["bucket_size"])
        nb = int(data["num_buckets"])
        buckets = [bytearray(bs) for _ in range(nb)]
        written = [bytearray(bs) for _ in range(nb)]
        raw = exp["flat_raw"]
        half_bytes = (len(raw) // 2)  # 8 rows of 12 bf16 = 192 bytes, 4 rows = 96 bytes
        rank_u8 = [raw[:half_bytes], raw[half_bytes:]]
        ok = True
        for r_idx, ws in enumerate(data["rank_writes"]):
            for bid, dst, src, length, _nm in ws:
                if length <= 0 or bid < 0 or bid >= nb or dst < 0 or dst + length > bs or src < 0 or src + length > len(rank_u8[r_idx]):
                    ok = False
                    break
                if any(written[bid][dst : dst + length]):
                    ok = False
                    break
                written[bid][dst : dst + length] = b"\x01" * length
                buckets[bid][dst : dst + length] = rank_u8[r_idx][src : src + length]
        if not ok or _reassemble_from_buckets(data["slots"], buckets, "model.layers.0.flat.weight") != raw:
            details["plan_writes_1d"] = "reassembly or overlap mismatch"

    # 3. plan_rank_local_writes 1D
    rl = hg.get("rank_local_1d", {})
    if not rl.get("ok"):
        details["rank_local_1d"] = f"error: {rl}"
    else:
        data = rl["data"]
        bs = int(data["bucket_size"])
        slots = data["slots"]
        nb = max((s[0] for ss in slots.values() for s in ss), default=-1) + 1
        raw = exp["flat_rl_raw"]
        half_bytes = len(raw) // 2
        rank_u8 = [raw[:half_bytes], raw[half_bytes:]]
        recv = [[bytearray(bs) for _ in range(nb)] for _ in range(2)]
        hit = [[bytearray(bs) for _ in range(nb)] for _ in range(2)]
        ok = True
        for r_idx, per_g in enumerate(data["plans"]):
            for g_idx, plan in enumerate(per_g):
                for ws in plan.values():
                    for w in ws:
                        bid, dst, length = w["bucket_id"], w["dst_offset"], w["length"]
                        payload = _gather_segments(rank_u8[r_idx], w["segments"])
                        if length <= 0 or len(payload) != length or any(hit[g_idx][bid][dst : dst + length]):
                            ok = False
                            break
                        hit[g_idx][bid][dst : dst + length] = b"\x01" * length
                        recv[g_idx][bid][dst : dst + length] = payload
        if not ok or _reassemble_from_buckets(slots, recv[0], "model.layers.0.rl_flat.weight") != raw[:half_bytes] or _reassemble_from_buckets(slots, recv[1], "model.layers.0.rl_flat.weight") != raw[half_bytes:]:
            details["rank_local_1d"] = "box reassembly mismatch"

    # 4. single-DP collective_rpc
    sr = hg.get("single_dp_rpc", {})
    if not sr.get("ok"):
        details["single_dp_rpc"] = f"error: {sr}"
    else:
        nonce = exp["rpc_nonce"]
        for label in ("single_core", "no_core", "multi_without_method"):
            entry = sr["data"].get(label, {})
            if entry.get("res") != [{"nonce": nonce, "dp_rank": 0, "tp_rank": 0}] or entry.get("direct_calls") != [["ping_ownership", 3.5, ["a"], {"k": nonce}]]:
                details["single_dp_rpc"] = f"mismatch in {label}: {entry}"
                break

    # 5. e2e 1D checkpoint engine
    ee = hg.get("e2e_1d", {})
    if not ee.get("ok"):
        details["e2e_1d"] = f"error: {ee}"
    else:
        rec = ee["data"].get("received", {})
        if set(rec.keys()) != {"model.layers.0.e2e_flat.weight"} or _b64d(rec["model.layers.0.e2e_flat.weight"]) != exp["flat_e2e_raw"]:
            details["e2e_1d"] = "received tensor mismatch"

    return (len(details) == 0), details


def _grade_m1(obs: dict[str, Any], exp: dict[str, Any]) -> tuple[bool, dict[str, str]]:
    m1 = obs.get("m1")
    if not isinstance(m1, dict):
        return False, {"m1": "missing observations"}
    details: dict[str, str] = {}
    for cid, expected_runs in exp.items():
        res = m1.get(cid, {})
        if not res.get("ok"):
            details[cid] = f"error: {res.get('error')}"
            continue
        got = res["data"]
        if got != expected_runs:
            details[cid] = f"expected {len(expected_runs)} runs {expected_runs[:4]}, got {len(got)} runs {got[:4]}"
    return (len(details) == 0), details


def _grade_m2(obs: dict[str, Any], exp: dict[str, Any]) -> tuple[bool, dict[str, str]]:
    m2 = obs.get("m2")
    if not isinstance(m2, dict):
        return False, {"m2": "missing observations"}
    details: dict[str, str] = {}

    # Named grids
    ng_obs = m2.get("named_grids", {})
    for gid, (g_cfg, g_raw) in exp["named_grids"].items():
        res = ng_obs.get(gid, {})
        if not res.get("ok"):
            details[gid] = f"error: {res.get('error')}"
            continue
        data = res["data"]
        bs = int(data["bucket_size"])
        nb = int(data["num_buckets"])
        slots = data["slots"]
        buckets = [bytearray(bs) for _ in range(nb)]
        written = [bytearray(bs) for _ in range(nb)]
        tensors_by_name = {t["name"]: t for t in g_cfg["tensors"]}

        ok = True
        for rk_idx, rk in enumerate(g_cfg["ranks"]):
            rank_ws = data["per_rank_writes"][rk_idx]
            for name, ws in rank_ws.items():
                if not rk["contributes"] and ws:
                    details[gid] = f"non-contributing rank {rk_idx} emitted writes for {name}"
                    ok = False
                    break
                t = tensors_by_name[name]
                se = rk["slices"][name]
                if _prod(se["local_shape"]) == 0 and ws:
                    details[gid] = f"empty rank {rk_idx} emitted writes for {name}"
                    ok = False
                    break
                local_u8 = _slice_nd_bytes(
                    g_raw[name], t["shape"], se["local_shape"], se["global_offset"], DTYPE_ITEMSIZE[t["dtype"]]
                )
                for bid, dst, src, length, _ename in ws:
                    if length <= 0 or bid < 0 or bid >= nb or dst < 0 or dst + length > bs or src < 0 or src + length > len(local_u8):
                        details[gid] = f"invalid slice bounds {(bid, dst, src, length)}"
                        ok = False
                        break
                    if any(written[bid][dst : dst + length]):
                        details[gid] = f"overlapping write in bucket {bid} at {dst}"
                        ok = False
                        break
                    written[bid][dst : dst + length] = b"\x01" * length
                    buckets[bid][dst : dst + length] = local_u8[src : src + length]
                if not ok:
                    break
            if not ok:
                break
        if not ok:
            continue

        # Check complete byte coverage for every slot (no gaps!) and bit-exact reassembly.
        for name, ss in slots.items():
            for bid, _co, csz, off in ss:
                if not all(written[bid][off : off + csz]):
                    details[gid] = f"gap in coverage for {name} bucket {bid} offset {off}"
                    ok = False
                    break
            if not ok:
                break
        if not ok:
            continue

        for t in g_cfg["tensors"]:
            name = t["name"]
            expanded = _expand_moe_reference(name, t["shape"], t["dtype"], g_raw[name])
            for ename, eraw in expanded.items():
                if _reassemble_from_buckets(slots, buckets, ename) != eraw:
                    details[gid] = f"reassembly mismatch for {ename}"
                    ok = False
                    break
            if not ok:
                break

    # Rank-local grids
    rl_obs = m2.get("rank_local_grids", {})
    for gid, (g_cfg, g_raw) in exp["rank_local_grids"].items():
        res = rl_obs.get(gid, {})
        if not res.get("ok"):
            details[gid] = f"error: {res.get('error')}"
            continue
        data = res["data"]
        bs = int(data["bucket_size"])
        nb = int(data["num_buckets"])
        slots = data["slots"]
        gens = g_cfg["generators"]
        n_g = len(gens)
        tensors_by_name = {t["name"]: t for t in g_cfg["tensors"]}

        recv = [[bytearray(bs) for _ in range(nb)] for _ in range(n_g)]
        hit = [[bytearray(bs) for _ in range(nb)] for _ in range(n_g)]
        ok = True
        for rk_idx, rk in enumerate(g_cfg["ranks"]):
            per_g = data["per_rank_plans"][rk_idx]
            merged = data["per_rank_merged"][rk_idx]
            if not rk["contributes"]:
                if any(bool(p) for p in per_g) or bool(merged):
                    details[gid] = f"non-contributing rank {rk_idx} emitted rank-local writes"
                    ok = False
                    break
                continue
            local_u8_by_src = {}
            for t in g_cfg["tensors"]:
                name = t["name"]
                se = rk["slices"][name]
                local_u8_by_src[name] = _slice_nd_bytes(
                    g_raw[name], t["shape"], se["local_shape"], se["global_offset"], DTYPE_ITEMSIZE[t["dtype"]]
                )
            # Check merge deduplication.
            merged_keys = []
            packed: dict[tuple, bytes] = {}
            for src, ws in merged.items():
                for w in ws:
                    key = (w["bucket_id"], w["dst_offset"], w["length"], json.dumps(w["box_key"]))
                    merged_keys.append(key)
                    if w["length"] <= 0:
                        details[gid] = "zero-length merged box write"
                        ok = False
                        break
                    packed[key] = _gather_segments(local_u8_by_src[src], w["segments"])
                    if len(packed[key]) != w["length"]:
                        details[gid] = "merged box write length mismatch"
                        ok = False
                        break
                if not ok:
                    break
            if not ok:
                break
            if len(merged_keys) != len(set(merged_keys)):
                details[gid] = "duplicate keys in merged box plan"
                ok = False
                break
            for g_idx, plan in enumerate(per_g):
                for _src, ws in plan.items():
                    for w in ws:
                        bid, dst, length = w["bucket_id"], w["dst_offset"], w["length"]
                        key = (bid, dst, length, json.dumps(w["box_key"]))
                        if key not in packed or any(hit[g_idx][bid][dst : dst + length]):
                            details[gid] = f"overlap or missing merged piece for gen {g_idx}"
                            ok = False
                            break
                        hit[g_idx][bid][dst : dst + length] = b"\x01" * length
                        recv[g_idx][bid][dst : dst + length] = packed[key]
                    if not ok:
                        break
                if not ok:
                    break
            if not ok:
                break
        if not ok:
            continue

        # Verify bit-exact reassembly per generator.
        for g_idx, gl in enumerate(gens):
            sl_map = gl["slices"]
            owned_ex = set(gl["local_experts"]["0"])
            for t in g_cfg["tensors"]:
                name = t["name"]
                expanded = _expand_moe_reference(name, t["shape"], t["dtype"], g_raw[name])
                for ename, eraw in expanded.items():
                    if ".experts." in ename:
                        ex_id = int(ename.split(".experts.")[1].split(".")[0])
                        if ex_id not in owned_ex:
                            continue
                        if _reassemble_from_buckets(slots, recv[g_idx], ename) != eraw:
                            details[gid] = f"gen {g_idx} expert mismatch: {ename}"
                            ok = False
                            break
                    else:
                        box = sl_map[ename]["box"]
                        expected_box = _slice_nd_bytes(
                            eraw, t["shape"], [box[0][1], box[1][1]], [box[0][0], box[1][0]], DTYPE_ITEMSIZE[t["dtype"]]
                        )
                        if _reassemble_from_buckets(slots, recv[g_idx], ename) != expected_box:
                            details[gid] = f"gen {g_idx} dense box mismatch: {ename}"
                            ok = False
                            break
                if not ok:
                    break
            if not ok:
                break

    return (len(details) == 0), details


def _grade_m3(obs: dict[str, Any], exp: dict[str, Any]) -> tuple[bool, dict[str, str]]:
    m3 = obs.get("m3")
    if not isinstance(m3, dict):
        return False, {"m3": "missing observations"}
    details: dict[str, str] = {}

    # 1. Named multi-trainer (2 sync steps)
    nm = m3.get("named_multitrainer", {})
    if not nm.get("ok"):
        details["named_multitrainer"] = f"error: {nm.get('error')}"
    else:
        n_exp = exp["named_multitrainer"]
        steps = nm["data"]["steps"]
        if len(steps) != len(n_exp["steps_raw"]):
            details["named_multitrainer"] = "step count mismatch"
        else:
            for s_idx, (s_obs, raw_map) in enumerate(zip(steps, n_exp["steps_raw"], strict=True)):
                if s_obs["active_wire_format"] != "named_tensors":
                    details["named_multitrainer"] = f"step {s_idx} wrong wire format {s_obs['active_wire_format']}"
                    break
                for g_idx, gl in enumerate(n_exp["generators"]):
                    owned_ex = set(gl["local_experts"]["0"])
                    expected_tensors: dict[str, bytes] = {}
                    for name, shape, dtype in n_exp["tensors_meta"]:
                        for ename, eraw in _expand_moe_reference(name, shape, dtype, raw_map[name]).items():
                            if ".experts." in ename:
                                ex_id = int(ename.split(".experts.")[1].split(".")[0])
                                if ex_id not in owned_ex:
                                    continue
                            expected_tensors[ename] = eraw
                    got = s_obs["received"][g_idx]
                    if set(got.keys()) != set(expected_tensors.keys()):
                        details["named_multitrainer"] = f"step {s_idx} gen {g_idx} key mismatch"
                        break
                    for ename, eraw in expected_tensors.items():
                        if _b64d(got[ename]) != eraw:
                            details["named_multitrainer"] = f"step {s_idx} gen {g_idx} byte mismatch on {ename}"
                            break

    # 2. Rank-local multi-trainer
    rm = m3.get("rank_local_multitrainer", {})
    if not rm.get("ok"):
        details["rank_local_multitrainer"] = f"error: {rm.get('error')}"
    else:
        r_exp = exp["rank_local_multitrainer"]
        s_obs = rm["data"]["steps"][0]
        raw_map = r_exp["steps_raw"][0]
        if s_obs["active_wire_format"] != "rank_local_named_tensors":
            details["rank_local_multitrainer"] = f"wrong wire format {s_obs['active_wire_format']}"
        else:
            for g_idx, gl in enumerate(r_exp["generators"]):
                owned_ex = set(gl["local_experts"]["0"])
                expected_tensors = {}
                for name, shape, dtype in r_exp["tensors_meta"]:
                    for ename, eraw in _expand_moe_reference(name, shape, dtype, raw_map[name]).items():
                        if ".experts." in ename:
                            ex_id = int(ename.split(".experts.")[1].split(".")[0])
                            if ex_id not in owned_ex:
                                continue
                            expected_tensors[ename] = eraw
                        else:
                            box = gl["slices"][ename]["box"]
                            expected_tensors[ename] = _slice_nd_bytes(
                                eraw, shape, [box[0][1], box[1][1]], [box[0][0], box[1][0]], DTYPE_ITEMSIZE[dtype]
                            )
                got = s_obs["received"][g_idx]
                if set(got.keys()) != set(expected_tensors.keys()):
                    details["rank_local_multitrainer"] = f"gen {g_idx} key mismatch"
                    break
                for ename, eraw in expected_tensors.items():
                    if _b64d(got[ename]) != eraw:
                        details["rank_local_multitrainer"] = f"gen {g_idx} byte mismatch on {ename}"
                        break

    # 3. Padded staging buffer growth in named_tensors mode (2 sync steps)
    ps = m3.get("padded_staging", {})
    if not ps.get("ok"):
        details["padded_staging"] = f"error: {ps.get('error')}"
    else:
        p_exp = exp["padded_staging"]
        bs = p_exp["bucket_size"]
        for s_idx, (s_obs, s_exp) in enumerate(zip(ps["data"]["steps"], p_exp["steps"], strict=True)):
            if (
                s_obs["active_wire_format"] != "named_tensors"
                or s_obs["t_bucket_size"] != bs
                or s_obs["g_bucket_size"] != bs
                or s_obs["t_buf_len"] <= bs
                or s_obs["g_buf_len"] != bs
            ):
                details["padded_staging"] = f"step {s_idx} buffer sizing invariant failed: {s_obs}"
                break
            if _b64d(s_obs["w0_col0_b64"]) != s_exp["w0_local_raw"] or _b64d(s_obs["w1_b64"]) != s_exp["w1_raw"]:
                details["padded_staging"] = f"step {s_idx} byte mismatch"
                break

    return (len(details) == 0), details


def _grade_m4(obs: dict[str, Any], exp: dict[str, Any]) -> tuple[bool, dict[str, str]]:
    m4 = obs.get("m4")
    if not isinstance(m4, dict):
        return False, {"m4": "missing observations"}
    details: dict[str, str] = {}
    for cid, c_exp in exp.items():
        if cid == "error_message":
            continue
        res = m4.get(cid, {})
        if not res.get("ok"):
            details[cid] = f"error: {res.get('error')}"
            continue
        d = res["data"]
        if d["result"] != c_exp["expected_flat"] or d["all_calls"] != [c_exp["expected_call"]] or d["direct_calls"] != []:
            details[cid] = f"mismatch: {d}"
    err_obs = m4.get("error_propagation", {})
    if not err_obs.get("ok"):
        details["error_propagation"] = f"worker error: {err_obs.get('error')}"
    else:
        ed = err_obs["data"]
        if not (ed.get("raised") and ed.get("type") == "RuntimeError" and ed.get("message") == exp["error_message"]):
            details["error_propagation"] = f"error not propagated: {ed}"
    return (len(details) == 0), details


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo", required=True)
    parser.add_argument("--worker", required=True)
    parser.add_argument("--report", required=True)
    args = parser.parse_args()

    repo = Path(args.repo)
    worker = Path(args.worker)
    report_path = Path(args.report)

    report: dict[str, Any] = {
        "hard_gate_passed": False,
        "reward": 0.0,
        "milestones": {},
        "details": {},
    }

    def _fail_closed(reason: str) -> int:
        report["details"]["fatal"] = reason
        report_path.parent.mkdir(parents=True, exist_ok=True)
        report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        float_reward.write_float_reward_atomic(REWARD_PATH, 0.0, also_write_json=True, rubric=None)
        return 0

    try:
        # 1. Verify full repo tree has zero unauthorized/repointed symlinks and zero special files.
        tree_errors = _check_repo_tree_safety(repo)
        if tree_errors:
            return _fail_closed(f"unsafe repo tree: {tree_errors[:5]}")

        verl_src = repo / "verl"
        if not verl_src.is_dir():
            return _fail_closed("missing verl/ package directory in repo")

        # 2. Build strict O_NOFOLLOW read-only snapshot of verl/ only.
        seed = int.from_bytes(os.urandom(8), "big")
        inputs, expected = _build_inputs(seed)
        with tempfile.TemporaryDirectory(prefix="verl-snap-") as snap_root_str:
            snap_root = Path(snap_root_str)
            os.chmod(snap_root, 0o755)
            snap_dir = snap_root / "snap"
            snap_dir.mkdir(mode=0o755)
            verifier_lib.copy_tree_nofollow(verl_src, snap_dir / "verl", strict=True)
            os.chmod(snap_dir, 0o555)

            worker_res = verifier_lib.run_unprivileged_observation_worker(
                worker,
                snap_dir,
                inputs,
                timeout_sec=300,
                required_keys=("run_nonce",),
            )
            obs = worker_res["observations"]
            # Restore writable perms on snapshot before TemporaryDirectory cleanup.
            for root_p, dirs_p, _files_p in os.walk(snap_root, topdown=True):
                try:
                    os.chmod(root_p, 0o700)
                except OSError:
                    pass
                for d in dirs_p:
                    try:
                        os.chmod(Path(root_p) / d, 0o700)
                    except OSError:
                        pass
    except Exception as exc:  # noqa: BLE001
        return _fail_closed(f"{type(exc).__name__}: {exc}")

    # 3. Grade Hard Gate first; omit rubric.json on failure.
    if "layout_import_error" in obs or "vllm_import_error" in obs:
        report["details"]["import_errors"] = {
            k: obs[k] for k in ("layout_import_error", "vllm_import_error") if k in obs
        }
    hg_ok, hg_details = _grade_hard_gate(obs, expected["hard_gate"])
    report["details"]["hard_gate"] = hg_details
    if not hg_ok:
        return _fail_closed("hard gate failed")

    report["hard_gate_passed"] = True

    # 4. Grade 4 orthogonal Mode B milestones.
    m1_ok, m1_det = _grade_m1(obs, expected["m1"])
    m2_ok, m2_det = _grade_m2(obs, expected["m2"])
    m3_ok, m3_det = _grade_m3(obs, expected["m3"])
    m4_ok, m4_det = _grade_m4(obs, expected["m4"])

    milestones = {
        "multidim_block_placement_runs": MILESTONE_WEIGHTS["multidim_block_placement_runs"] if m1_ok else 0.0,
        "multidim_overlap_and_coverage_plan": MILESTONE_WEIGHTS["multidim_overlap_and_coverage_plan"] if m2_ok else 0.0,
        "checkpoint_engine_sharded_nixl_integration": (
            MILESTONE_WEIGHTS["checkpoint_engine_sharded_nixl_integration"] if m3_ok else 0.0
        ),
        "vllm_dp_collective_rpc_aggregation": MILESTONE_WEIGHTS["vllm_dp_collective_rpc_aggregation"] if m4_ok else 0.0,
    }
    total = round(sum(milestones.values()), 6)
    report["reward"] = total
    report["milestones"] = milestones
    report["details"]["m1"] = m1_det
    report["details"]["m2"] = m2_det
    report["details"]["m3"] = m3_det
    report["details"]["m4"] = m4_det

    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    float_reward.write_float_reward_atomic(REWARD_PATH, total, also_write_json=True, rubric=milestones)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
