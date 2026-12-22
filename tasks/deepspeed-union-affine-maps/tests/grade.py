#!/usr/bin/env python3
"""Trusted root-side verifier for deepspeed-union-affine-maps.

NEVER imports candidate code. Snapshots /workspace/DeepSpeed safely via
O_NOFOLLOW, executes worker.py under uid=65534 with randomized inputs,
computes all ground-truth expectations in the trusted root parent, and
publishes atomic dual rewards (reward.txt + reward.json).
"""

from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import os
from pathlib import Path
import pwd
import secrets
import socket
import sys
import tempfile
from typing import Any

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import verifier_lib

UPSTREAM_ALLOWED_SYMLINKS = {"accelerator", "ops/csrc", "ops/op_builder"}
SCALABILITY_MAX_SEC = 12.0


def _product(shape: list[int] | tuple[int, ...]) -> int:
    out = 1
    for dim in shape:
        out *= int(dim)
    return out


def _row_major_strides(shape: tuple[int, ...]) -> tuple[int, ...]:
    if not shape:
        return ()
    strides = [1] * len(shape)
    for axis in range(len(shape) - 2, -1, -1):
        strides[axis] = strides[axis + 1] * shape[axis + 1]
    return tuple(strides)


def _coordinate(offset: int, strides: tuple[int, ...], shape: tuple[int, ...]) -> tuple[int, ...] | None:
    if not shape:
        return () if offset == 0 else None
    coords = []
    rest = offset
    for stride, size in zip(strides, shape):
        pos, rem = divmod(rest, stride)
        if pos >= size:
            return None
        coords.append(pos)
        rest = rem
    return tuple(coords) if rest == 0 else None


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _split_sizes(total: int, ways: int, rng: secrets.SystemRandom) -> list[int]:
    if ways == 1:
        return [total]
    cuts = sorted(rng.sample(range(1, total), ways - 1))
    pts = [0, *cuts, total]
    return [pts[i + 1] - pts[i] for i in range(ways)]


def _full_tensor(shape: tuple[int, ...], seed: int) -> torch.Tensor:
    gen = torch.Generator(device="cpu")
    gen.manual_seed(int(seed))
    numel = _product(shape)
    base = torch.arange(numel, dtype=torch.float32) * 0.25 + 1.0
    noise = torch.randn(numel, generator=gen, dtype=torch.float32) * 0.01
    return (base + noise).reshape(shape).contiguous()


def _tensor_digest(t: torch.Tensor) -> str:
    return hashlib.sha256(t.detach().cpu().contiguous().numpy().tobytes()).hexdigest()


def _expected_layout_info(spec: dict[str, Any], full: torch.Tensor) -> tuple[dict[int, set[int]], dict[int, tuple[list[int], str]], dict[int, float]]:
    """Compute trusted ground-truth per-offset holders, per-location extract digests, and scales."""
    shape = tuple(spec["shape"])
    numel = _product(shape)
    kind = spec["kind"]
    holders: dict[int, set[int]] = {}
    extracts: dict[int, tuple[list[int], str]] = {}
    scales: dict[int, float] = {}

    if kind == "zero3":
        partitions = int(spec["partitions"])
        first_loc = int(spec["first_location"])
        part_size = -(-numel // partitions)
        flat = full.reshape(-1)
        for i in range(partitions):
            loc = first_loc + i
            lo = i * part_size
            hi = min(lo + part_size, numel)
            for off in range(lo, hi):
                holders.setdefault(off, set()).add(loc)
            # zero_storage_affine_map pads each partition to part_size if needed,
            # wait: check actual shard_shapes from zero_storage_affine_map?
            # We verify union.extract == orig.extract AND verify non-padding elements via rebuild/plan.
            scales[loc] = 1.0
        return holders, extracts, scales

    if kind == "surviving_split":
        axis = int(spec["axis"])
        sizes = [int(x) for x in spec["sizes"]]
        survivors = [int(x) for x in spec["survivors"]]
        first_loc = int(spec["first_location"])
        scale = float(spec.get("scale", 1.0))
        strides = _row_major_strides(shape)
        starts = []
        acc = 0
        for s in sizes:
            starts.append(acc)
            acc += s
        for r in survivors:
            loc = first_loc + r
            scales[loc] = scale
            slices = [slice(None)] * len(shape)
            slices[axis] = slice(starts[r], starts[r] + sizes[r])
            sub = (full[tuple(slices)] * scale).contiguous()
            extracts[loc] = (list(sub.shape), _tensor_digest(sub))
            ranges = [range(d) for d in shape]
            ranges[axis] = range(starts[r], starts[r] + sizes[r])
            for coord in itertools.product(*ranges):
                off = sum(c * st for c, st in zip(coord, strides))
                holders.setdefault(off, set()).add(loc)
        return holders, extracts, scales

    if kind == "intra_heterogeneous":
        rows, cols = shape
        split_row = int(spec["split_row"])
        loc_whole = int(spec["loc_whole"])
        loc_halves = int(spec["loc_halves"])
        for off in range(numel):
            holders[off] = {loc_whole, loc_halves}
        extracts[loc_whole] = ([rows, cols], _tensor_digest(full))
        swapped = torch.cat([full[split_row:, :], full[:split_row, :]], dim=0).contiguous()
        extracts[loc_halves] = ([rows, cols], _tensor_digest(swapped))
        scales[loc_whole] = 1.0
        scales[loc_halves] = 1.0
        return holders, extracts, scales

    if kind == "scalar_0d":
        loc = int(spec["location"])
        scale = float(spec.get("scale", 1.0))
        holders[0] = {loc}
        extracts[loc] = ([], _tensor_digest((full * scale).reshape(())))
        scales[loc] = scale
        return holders, extracts, scales

    raise ValueError(f"unknown layout kind: {kind}")


def _expected_target_digests(tspec: dict[str, Any], full: torch.Tensor) -> dict[int, str]:
    shape = tuple(full.shape)
    if tspec["kind"] == "replicated":
        d = _tensor_digest(full)
        return {r: d for r in range(int(tspec["world_size"]))}
    if tspec["kind"] == "split":
        axis = int(tspec["axis"])
        sizes = [int(x) for x in tspec["sizes"]]
        out = {}
        start = 0
        for r, sz in enumerate(sizes):
            slices = [slice(None)] * len(shape)
            slices[axis] = slice(start, start + sz)
            out[r] = _tensor_digest(full[tuple(slices)].contiguous())
            start += sz
        return out
    raise ValueError(f"unknown target kind: {tspec['kind']}")


def _boxes_overlap(b1: tuple[tuple[int, ...], tuple[int, ...]], b2: tuple[tuple[int, ...], tuple[int, ...]]) -> bool:
    o1, e1 = b1
    o2, e2 = b2
    if not o1 and not o2:
        return True
    for l1, s1, l2, s2 in zip(o1, e1, o2, e2):
        if max(l1, l2) >= min(l1 + s1, l2 + s2):
            return False
    return True


def _check_union_observation(
    case: dict[str, Any],
    obs: dict[str, Any],
    failures: list[str],
) -> None:
    name = case["name"]
    if not obs.get("ok"):
        failures.append(f"{name}: worker error: {obs.get('error')}")
        return

    shape = tuple(case["shape"])
    if tuple(obs["logical_shape"]) != shape:
        failures.append(f"{name}: logical_shape mismatch {obs['logical_shape']} != {list(shape)}")
        return

    full = _full_tensor(shape, case["seed"])
    numel = _product(shape)
    strides = _row_major_strides(shape)

    # Compute trusted ground-truth holders, extract digests, and scales across all input layouts.
    expected_holders: dict[int, set[int]] = {off: set() for off in range(numel)}
    expected_extracts: dict[int, tuple[list[int], str]] = {}
    expected_scales: dict[int, float] = {}
    for lspec in case["layouts"]:
        h_map, ex_map, sc_map = _expected_layout_info(lspec, full)
        for off, locs in h_map.items():
            expected_holders[off].update(locs)
        expected_extracts.update(ex_map)
        expected_scales.update(sc_map)

    # 1. Check per-offset holder union matches ground truth exactly.
    obs_holders = {int(k): set(v) for k, v in obs["holders"].items()}
    for off in range(numel):
        if obs_holders.get(off, set()) != expected_holders[off]:
            failures.append(
                f"{name}: holder mismatch at offset {off}: got {sorted(obs_holders.get(off, set()))}, "
                f"expected {sorted(expected_holders[off])}"
            )
            return

    # 2. Check extract bit-identity: union.extract(full, loc) == orig.extract(full, loc) AND matches root ground truth.
    for loc_str, orig_info in obs["orig_extract_digests"].items():
        got_info = obs["extract_digests"].get(loc_str)
        if got_info != orig_info:
            failures.append(f"{name}: extract mismatch vs orig at loc {loc_str}: {got_info} != {orig_info}")
            return
        loc = int(loc_str)
        if loc in expected_extracts:
            exp_shape, exp_sha = expected_extracts[loc]
            if got_info["shape"] != exp_shape or got_info["sha256"] != exp_sha:
                failures.append(f"{name}: extract mismatch vs root ground truth at loc {loc}")
                return

    # 3. Check rebuild bit-identity when enabled.
    if case.get("check_rebuild", True):
        if obs.get("rebuild_digest", {}).get("sha256") != _tensor_digest(full):
            failures.append(f"{name}: union.rebuild() digest mismatch vs full tensor")
            return

    # 4. Check geometric refinement invariant (P5):
    #    - every non-empty piece is an axis-aligned LogicalBox within logical_shape
    #    - unique LogicalBoxes across the entire union map are pairwise disjoint (i.e. equal-or-disjoint)
    #    - every piece's locations == exact union of holders for all elements in its box
    #    - every piece's scale == its layout's original scale
    unique_boxes: dict[tuple[tuple[int, ...], tuple[int, ...]], set[int]] = {}
    for rank_str, pieces in obs["pieces"].items():
        rank = int(rank_str)
        exp_scale = expected_scales.get(rank, 1.0)
        for p in pieces:
            p_shape = tuple(p["shape"])
            if _product(p_shape) == 0:
                continue
            if abs(float(p["scale"]) - exp_scale) > 1e-12:
                failures.append(f"{name}: rank {rank} scale drift {p['scale']} != {exp_scale}")
                return
            p_src_strides = tuple(p["source_strides"])
            if len(p_shape) != len(shape) or any(
                sz > 1 and st != exp_st for sz, st, exp_st in zip(p_shape, p_src_strides, strides)
            ):
                failures.append(f"{name}: rank {rank} piece has non-axis-aligned source_strides {p_src_strides}")
                return
            origin = _coordinate(int(p["source_offset"]), strides, shape)
            if origin is None or any(o + s > b for o, s, b in zip(origin, p_shape, shape)):
                failures.append(f"{name}: rank {rank} piece box out of bounds: offset={p['source_offset']} shape={p_shape}")
                return
            box = (origin, p_shape)
            p_locs = set(p["locations"])
            if rank not in p_locs:
                failures.append(f"{name}: rank {rank} missing from its own piece locations {sorted(p_locs)}")
                return
            if box in unique_boxes:
                if unique_boxes[box] != p_locs:
                    failures.append(
                        f"{name}: box {box} has inconsistent locations {sorted(p_locs)} vs {sorted(unique_boxes[box])}"
                    )
                    return
            else:
                unique_boxes[box] = p_locs

            # Check homogeneity: every element in box has expected_holders == p_locs
            if not shape:
                if expected_holders[0] != p_locs:
                    failures.append(f"{name}: scalar holder mismatch {sorted(p_locs)} != {sorted(expected_holders[0])}")
                    return
            else:
                ranges = [range(o, o + s) for o, s in zip(origin, p_shape)]
                for coord in itertools.product(*ranges):
                    off = sum(c * st for c, st in zip(coord, strides))
                    if expected_holders[off] != p_locs:
                        failures.append(
                            f"{name}: piece box {box} on rank {rank} lists locations {sorted(p_locs)}, "
                            f"but offset {off} is held by {sorted(expected_holders[off])}"
                        )
                        return

    box_list = list(unique_boxes.keys())
    for i in range(len(box_list)):
        for j in range(i + 1, len(box_list)):
            if _boxes_overlap(box_list[i], box_list[j]):
                failures.append(f"{name}: overlapping distinct LogicalBoxes {box_list[i]} and {box_list[j]}")
                return

    # 5. Check plan_transfer outputs (default + custom highest-holder selector) against root ground truth.
    if case.get("targets"):
        plans_obs = obs.get("plans", [])
        if len(plans_obs) != len(case["targets"]):
            failures.append(f"{name}: plan count mismatch")
            return
        for idx, (tspec, pobs) in enumerate(zip(case["targets"], plans_obs)):
            exp_digests = _expected_target_digests(tspec, full)
            for mode in ("default_target_digests", "highest_target_digests"):
                got_map = pobs.get(mode, {})
                for r, exp_sha in exp_digests.items():
                    if got_map.get(str(r), {}).get("sha256") != exp_sha:
                        failures.append(f"{name}: target[{idx}] {mode} rank {r} sha256 mismatch")
                        return
            # Verify custom replica selector actually used a higher holder when multi-holder regions exist.
            if case.get("expect_distinct_selectors"):
                if set(pobs["default_source_ranks"]) == set(pobs["highest_source_ranks"]):
                    failures.append(
                        f"{name}: target[{idx}] default and highest replica_selector picked identical ranks "
                        f"{pobs['default_source_ranks']}"
                    )
                    return


def _build_payload(rng: secrets.SystemRandom) -> dict[str, Any]:
    # Suite 1: Randomized 2-layout & 3-layout cross-layout cases
    cross_cases = []

    # 1a: 2D ZeRO-3 mid-row cuts x surviving TP row shards
    r1, c1 = rng.randint(5, 8), rng.randint(4, 7)
    row_sizes = _split_sizes(r1, 2, rng)
    cross_cases.append({
        "name": "zero3_x_tp_row_2d",
        "shape": [r1, c1],
        "seed": rng.randint(1, 100000),
        "layouts": [
            {"kind": "zero3", "shape": [r1, c1], "partitions": rng.choice([3, 5, 7]), "first_location": 100},
            {"kind": "surviving_split", "shape": [r1, c1], "axis": 0, "sizes": row_sizes, "survivors": [0], "first_location": 0},
        ],
        "targets": [
            {"kind": "split", "axis": 0, "sizes": _split_sizes(r1, 2, rng)},
            {"kind": "split", "axis": 1, "sizes": _split_sizes(c1, 2, rng)},
        ],
        "expect_distinct_selectors": True,
    })

    # 1b: 2D ZeRO-3 mid-row cuts x surviving TP column shards
    r2, c2 = rng.randint(6, 9), rng.randint(4, 7)
    col_sizes = _split_sizes(c2, 3, rng)
    cross_cases.append({
        "name": "zero3_x_tp_col_2d",
        "shape": [r2, c2],
        "seed": rng.randint(1, 100000),
        "layouts": [
            {"kind": "zero3", "shape": [r2, c2], "partitions": rng.choice([3, 5, 7]), "first_location": 100},
            {"kind": "surviving_split", "shape": [r2, c2], "axis": 1, "sizes": col_sizes, "survivors": [0, 2], "first_location": 0},
        ],
        "targets": [
            {"kind": "split", "axis": 0, "sizes": _split_sizes(r2, 2, rng)},
            {"kind": "split", "axis": 1, "sizes": _split_sizes(c2, 2, rng)},
        ],
        "expect_distinct_selectors": True,
    })

    # 1c: 3D tensor ZeRO-3 x surviving axis-1 shard
    d0, d1, d2 = rng.randint(2, 3), rng.randint(4, 6), rng.randint(2, 4)
    d1_sizes = _split_sizes(d1, 2, rng)
    cross_cases.append({
        "name": "zero3_x_tp_3d",
        "shape": [d0, d1, d2],
        "seed": rng.randint(1, 100000),
        "layouts": [
            {"kind": "zero3", "shape": [d0, d1, d2], "partitions": rng.choice([3, 5]), "first_location": 200},
            {"kind": "surviving_split", "shape": [d0, d1, d2], "axis": 1, "sizes": d1_sizes, "survivors": [1], "first_location": 10},
        ],
        "targets": [
            {"kind": "split", "axis": 2, "sizes": _split_sizes(d2, 2, rng)},
        ],
        "expect_distinct_selectors": True,
    })

    # 1d: 3-layout union in 3 distinct permutations (order independence)
    r3, c3 = rng.randint(6, 9), rng.randint(4, 6)
    seed3 = rng.randint(1, 100000)
    three_layouts = [
        {"kind": "zero3", "shape": [r3, c3], "partitions": 5, "first_location": 100},
        {"kind": "surviving_split", "shape": [r3, c3], "axis": 0, "sizes": _split_sizes(r3, 2, rng), "survivors": [1], "first_location": 0},
        {"kind": "surviving_split", "shape": [r3, c3], "axis": 1, "sizes": _split_sizes(c3, 3, rng), "survivors": [0, 2], "first_location": 20},
    ]
    perms = list(itertools.permutations(range(3)))
    rng.shuffle(perms)
    tgt3 = {"kind": "split", "axis": 1, "sizes": _split_sizes(c3, 2, rng)}
    for p_idx, perm in enumerate(perms[:3]):
        cross_cases.append({
            "name": f"three_layouts_perm_{p_idx}",
            "shape": [r3, c3],
            "seed": seed3,
            "layouts": [three_layouts[i] for i in perm],
            "targets": [tgt3],
            "expect_distinct_selectors": True,
        })

    # Suite 2: Edge cases (single-map, intra-layout heterogeneous replicas, 0-D scalar, non-unit scale)
    r_het, c_het = rng.randint(6, 8), rng.randint(4, 6)
    edge_cases = [
        {
            "name": "single_map",
            "shape": [r1, c1],
            "seed": rng.randint(1, 100000),
            "layouts": [
                {"kind": "zero3", "shape": [r1, c1], "partitions": 3, "first_location": 50},
            ],
            "targets": [{"kind": "split", "axis": 1, "sizes": _split_sizes(c1, 2, rng)}],
        },
        {
            "name": "intra_layout_heterogeneous",
            "shape": [r_het, c_het],
            "seed": rng.randint(1, 100000),
            "layouts": [
                {"kind": "intra_heterogeneous", "shape": [r_het, c_het], "split_row": r_het // 2, "loc_whole": 0, "loc_halves": 1},
                {"kind": "zero3", "shape": [r_het, c_het], "partitions": 4, "first_location": 100},
            ],
            "targets": [{"kind": "split", "axis": 1, "sizes": _split_sizes(c_het, 2, rng)}],
            "expect_distinct_selectors": True,
        },
        {
            "name": "scalar_0d",
            "shape": [],
            "seed": rng.randint(1, 100000),
            "layouts": [
                {"kind": "scalar_0d", "shape": [], "location": 2},
                {"kind": "scalar_0d", "shape": [], "location": 17},
            ],
            "targets": [{"kind": "replicated", "world_size": 2}],
            "expect_distinct_selectors": True,
        },
        {
            "name": "non_unit_scale",
            "shape": [6, 4],
            "seed": rng.randint(1, 100000),
            "check_rebuild": False,
            "layouts": [
                {"kind": "surviving_split", "shape": [6, 4], "axis": 0, "sizes": [3, 3], "survivors": [0, 1], "first_location": 0, "scale": 0.25},
                {"kind": "surviving_split", "shape": [6, 4], "axis": 1, "sizes": [2, 2], "survivors": [0, 1], "first_location": 10, "scale": 2.5},
            ],
            "targets": [],
        },
    ]

    # Suite 3: Scalability stress gate (512-partition ZeRO-3 x 64-shard TP on (512, 256))
    scalability = {
        "rows": 512,
        "cols": 256,
        "partitions": 512,
        "tp_shards": 64,
    }

    # Suite 4: Multi-rank CPU gloo execute_transfer (world_size=2 and world_size=4)
    distributed_cases = [
        {
            "name": "gloo_ws2",
            "world_size": 2,
            "rows": rng.randint(6, 10),
            "cols": rng.randint(6, 10),
            "seed": rng.randint(1, 100000),
            "master_port": _free_port(),
        },
        {
            "name": "gloo_ws4",
            "world_size": 4,
            "rows": rng.randint(8, 12),
            "cols": rng.randint(8, 12),
            "seed": rng.randint(1, 100000),
            "master_port": _free_port(),
        },
    ]

    return {
        "cross_layout_cases": cross_cases,
        "edge_cases": edge_cases,
        "scalability": scalability,
        "distributed_cases": distributed_cases,
    }


def _snapshot_candidate(repo: Path, snapshot_root: Path) -> None:
    ds_dst = snapshot_root / "deepspeed"
    info = verifier_lib.copy_tree_nofollow(repo / "deepspeed", ds_dst, strict=False)
    unexpected = [
        entry for entry in info["rejected_entries"]
        if entry["path"] not in UPSTREAM_ALLOWED_SYMLINKS or entry["reason"] != "symlink"
    ]
    if unexpected:
        raise ValueError(f"rejected unsafe candidate entries in deepspeed/: {unexpected}")

    # Copy the two upstream symlinked packages safely with O_NOFOLLOW (strict=True).
    os.chmod(ds_dst, 0o755)
    os.chmod(ds_dst / "ops", 0o755)
    try:
        verifier_lib.copy_tree_nofollow(repo / "accelerator", ds_dst / "accelerator", strict=True)
        verifier_lib.copy_tree_nofollow(repo / "op_builder", ds_dst / "ops" / "op_builder", strict=True)
    finally:
        os.chmod(ds_dst / "ops", 0o555)
        os.chmod(ds_dst, 0o555)


def _grade(payload: dict[str, Any], obs: dict[str, Any]) -> list[str]:
    failures: list[str] = []
    if "import_error" in obs:
        failures.append(f"import failed: {obs['import_error']}")
        return failures

    # Suite 1
    cross_obs = obs.get("cross_layout", [])
    if len(cross_obs) != len(payload["cross_layout_cases"]):
        failures.append("cross_layout case count mismatch")
    else:
        for case, cobs in zip(payload["cross_layout_cases"], cross_obs):
            _check_union_observation(case, cobs, failures)

    # Suite 2: edge cases
    edge_obs = obs.get("edge_cases", [])
    if len(edge_obs) != len(payload["edge_cases"]):
        failures.append("edge_cases count mismatch")
    else:
        for case, eobs in zip(payload["edge_cases"], edge_obs):
            _check_union_observation(case, eobs, failures)

    # Suite 2: error contract
    errs = obs.get("errors", {})
    err_checks = [
        ("empty_input", "is_value_error"),
        ("duplicate_locations", "is_invalid_map_error"),
        ("shape_mismatch", "is_invalid_map_error"),
        ("transposed_piece", "is_unsupported_layout_error"),
        ("row_wrapping_piece", "is_unsupported_layout_error"),
    ]
    for err_name, flag in err_checks:
        rec = errs.get(err_name, {})
        if not rec.get("raised") or not rec.get(flag):
            failures.append(f"error[{err_name}]: expected {flag}=True, got {rec}")

    # Suite 3: scalability stress gate
    sc = obs.get("scalability", {})
    if not sc.get("ok"):
        failures.append(f"scalability failed: {sc.get('error')}")
    else:
        elapsed = float(sc.get("elapsed_sec", 999.0))
        if elapsed > SCALABILITY_MAX_SEC:
            failures.append(f"scalability timeout: {elapsed:.2f}s > {SCALABILITY_MAX_SEC:.1f}s")
        expected_locs = payload["scalability"]["partitions"] + payload["scalability"]["tp_shards"]
        if sc.get("num_locations") != expected_locs:
            failures.append(f"scalability num_locations {sc.get('num_locations')} != {expected_locs}")
        for loc_str, sinfo in sc.get("sampled", {}).items():
            if sinfo.get("holder_counts") != [2] or not sinfo.get("all_include_self"):
                failures.append(f"scalability sampled loc {loc_str} invalid: {sinfo}")

    # Suite 4: distributed gloo execute_transfer
    dist_obs = obs.get("distributed", [])
    if len(dist_obs) != len(payload["distributed_cases"]):
        failures.append("distributed case count mismatch")
    else:
        for spec, dobs in zip(payload["distributed_cases"], dist_obs):
            name = spec["name"]
            if not dobs.get("ok"):
                failures.append(f"{name}: {dobs.get('error')}")
                continue
            ws = int(spec["world_size"])
            rows, cols = int(spec["rows"]), int(spec["cols"])
            full = _full_tensor((rows, cols), spec["seed"])
            col_sizes = [cols // ws + (1 if i < cols % ws else 0) for i in range(ws)]
            exp_targets = _expected_target_digests({"kind": "split", "axis": 1, "sizes": col_sizes}, full)
            ranks = dobs.get("ranks", {})
            for r in range(ws):
                robs = ranks.get(str(r), {})
                if not robs.get("ok"):
                    failures.append(f"{name} rank {r} failed: {robs.get('error')}")
                    continue
                if 0 not in robs.get("source_ranks_used", []):
                    failures.append(f"{name} rank {r}: surviving TP shard (loc 0) not used in plan")
                for loc_str, got_info in robs.get("target_digests", {}).items():
                    exp_sha = exp_targets[int(loc_str)]
                    if got_info.get("sha256") != exp_sha:
                        failures.append(f"{name} rank {r} target loc {loc_str} sha256 mismatch")

    return failures


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo", required=True, type=Path)
    parser.add_argument("--worker", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()

    out_dir: Path = args.output
    reward_txt = out_dir / "reward.txt"
    agent_uid = pwd.getpwnam("agent").pw_uid

    try:
        verifier_lib.sanitize_verifier_log_dir(out_dir)
        verifier_lib.write_reward_atomic(reward_txt, 0, also_write_json=True)
        verifier_lib.terminate_agent_processes(agent_uid, max_rounds=100)

        rng = secrets.SystemRandom()
        payload = _build_payload(rng)

        with tempfile.TemporaryDirectory(prefix="ds-affine-verifier-") as raw_tmp:
            tmp_dir = Path(raw_tmp)
            os.chmod(tmp_dir, 0o755)
            snap_dir = tmp_dir / "snapshot"
            snap_dir.mkdir(mode=0o755)
            _snapshot_candidate(args.repo, snap_dir)

            worker_res = verifier_lib.run_unprivileged_observation_worker(
                args.worker,
                snap_dir,
                payload,
                timeout_sec=300,
                extra_env={
                    "DS_ACCELERATOR": "cpu",
                    "DS_BUILD_OPS": "0",
                    "GLOO_SOCKET_IFNAME": "lo",
                    "MASTER_ADDR": "127.0.0.1",
                    "OMP_NUM_THREADS": "1",
                    "MKL_NUM_THREADS": "1",
                },
                required_keys=("run_nonce",),
            )

        verifier_lib.terminate_agent_processes(agent_uid, max_rounds=100)
        failures = _grade(payload, worker_res["observations"])
        summary = {"passed": not failures, "failure_count": len(failures), "failures": failures[:20]}
        print(json.dumps(summary, indent=2), flush=True)
        verifier_lib.write_reward_atomic(reward_txt, 1 if not failures else 0, also_write_json=True)
        return 0
    except Exception as exc:
        print(f"VERIFIER_ERROR: {type(exc).__name__}: {exc}", file=sys.stderr, flush=True)
        verifier_lib.write_reward_atomic(reward_txt, 0, also_write_json=True)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
