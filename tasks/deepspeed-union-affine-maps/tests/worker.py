#!/usr/bin/env python3
"""Unprivileged observation-only worker for deepspeed-union-affine-maps.

Runs under uid=65534 with candidate code loaded strictly from a read-only
root-owned snapshot. Computes zero verdicts; returns only raw observations
to the trusted root grader.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import time
import traceback
from typing import Any

import torch
import torch.multiprocessing as mp


def _product(shape: list[int] | tuple[int, ...]) -> int:
    out = 1
    for dim in shape:
        out *= int(dim)
    return out


def _tensor_digest(t: torch.Tensor) -> dict[str, Any]:
    contig = t.detach().cpu().contiguous()
    raw = contig.numpy().tobytes()
    return {
        "shape": list(contig.shape),
        "dtype": str(contig.dtype),
        "sha256": hashlib.sha256(raw).hexdigest(),
    }


def _full_tensor(shape: list[int] | tuple[int, ...], seed: int) -> torch.Tensor:
    gen = torch.Generator(device="cpu")
    gen.manual_seed(int(seed))
    numel = _product(shape)
    # Distinct deterministic float32 values per element so any permutation/offset bug changes bits.
    base = torch.arange(numel, dtype=torch.float32) * 0.25 + 1.0
    noise = torch.randn(numel, generator=gen, dtype=torch.float32) * 0.01
    return (base + noise).reshape(tuple(shape)).contiguous()


def _serialize_piece(piece: Any) -> dict[str, Any]:
    return {
        "shape": list(piece.shape),
        "source_offset": int(piece.source_offset),
        "source_strides": list(piece.source_strides),
        "dest_offset": int(piece.dest_offset),
        "dest_strides": list(piece.dest_strides),
        "locations": sorted(int(loc) for loc in piece.locations),
        "scale": float(piece.scale),
    }


def _apply_plan(plan: Any, target_map: Any, source_shards: dict[int, torch.Tensor]) -> dict[int, torch.Tensor]:
    out = {
        rank: torch.full(shape, float("nan"), dtype=torch.float32)
        for rank, shape in target_map.shard_shapes.items()
    }
    flat_src = {rank: buf.reshape(-1) for rank, buf in source_shards.items()}
    flat_dst = {rank: buf.reshape(-1) for rank, buf in out.items()}
    for seg in plan.segments:
        src_view = torch.as_strided(
            flat_src[seg.source_rank],
            size=seg.shape,
            stride=seg.source_strides,
            storage_offset=seg.source_offset,
        )
        dst_view = torch.as_strided(
            flat_dst[seg.target_rank],
            size=seg.shape,
            stride=seg.target_strides,
            storage_offset=seg.target_offset,
        )
        dst_view.copy_(src_view)
    return out


def _build_layout(spec: dict[str, Any], ds_api: dict[str, Any]) -> Any:
    AffinePiece = ds_api["AffinePiece"]
    ParamAffineMap = ds_api["ParamAffineMap"]
    replicated_map = ds_api["replicated_map"]
    contiguous_split_map = ds_api["contiguous_split_map"]
    nest_affine_maps = ds_api["nest_affine_maps"]
    zero_storage_affine_map = ds_api["zero_storage_affine_map"]

    kind = spec["kind"]
    shape = tuple(spec["shape"])

    if kind == "zero3":
        partitions = int(spec["partitions"])
        first_loc = int(spec["first_location"])
        numel = _product(shape)
        locations = list(range(first_loc, first_loc + partitions))
        part_size = -(-numel // partitions)
        return nest_affine_maps(
            replicated_map(shape, 1),
            {0: zero_storage_affine_map(numel, locations, part_size)},
        )

    if kind == "surviving_split":
        axis = int(spec["axis"])
        sizes = [int(x) for x in spec["sizes"]]
        survivors = [int(x) for x in spec["survivors"]]
        first_loc = int(spec["first_location"])
        scale = float(spec.get("scale", 1.0))
        base = contiguous_split_map(shape, sizes, axis)
        moved = {r: first_loc + r for r in survivors}
        shard_shapes = {moved[r]: base.shard_shapes[r] for r in survivors}
        pieces_by_rank = {}
        for r in survivors:
            pieces_by_rank[moved[r]] = [
                AffinePiece(
                    p.shape,
                    p.source_offset,
                    p.source_strides,
                    p.dest_offset,
                    p.dest_strides,
                    {moved[h] for h in p.locations},
                    scale=scale,
                )
                for p in base.pieces_by_rank[r]
            ]
        return ParamAffineMap(shape, shard_shapes, pieces_by_rank)

    if kind == "intra_heterogeneous":
        rows, cols = shape
        split_row = int(spec["split_row"])
        loc_whole = int(spec["loc_whole"])
        loc_halves = int(spec["loc_halves"])
        holders = {loc_whole, loc_halves}
        return ParamAffineMap(
            (rows, cols),
            {loc_whole: (rows, cols), loc_halves: (rows, cols)},
            {
                loc_whole: [AffinePiece((rows, cols), 0, (cols, 1), 0, (cols, 1), holders)],
                loc_halves: [
                    AffinePiece((split_row, cols), 0, (cols, 1), (rows - split_row) * cols, (cols, 1), holders),
                    AffinePiece((rows - split_row, cols), split_row * cols, (cols, 1), 0, (cols, 1), holders),
                ],
            },
        )

    if kind == "scalar_0d":
        loc = int(spec["location"])
        scale = float(spec.get("scale", 1.0))
        return ParamAffineMap((), {loc: ()}, {loc: [AffinePiece((), 0, (), 0, (), {loc}, scale=scale)]})

    raise ValueError(f"unknown layout kind: {kind}")


def _observe_union_case(case: dict[str, Any], ds_api: dict[str, Any]) -> dict[str, Any]:
    union_affine_maps = ds_api["union_affine_maps"]
    contiguous_split_map = ds_api["contiguous_split_map"]
    replicated_map = ds_api["replicated_map"]
    PlanBudget = ds_api["PlanBudget"]
    plan_transfer = ds_api["plan_transfer"]

    shape = tuple(case["shape"])
    full = _full_tensor(shape, case["seed"])
    layouts = [_build_layout(lspec, ds_api) for lspec in case["layouts"]]
    union = union_affine_maps(layouts)
    union.validate()

    holders_map = {str(off): sorted(int(r) for r in ranks) for off, ranks in union.holders().items()}
    pieces_obs = {
        str(rank): [_serialize_piece(p) for p in pieces]
        for rank, pieces in union.pieces_by_rank.items()
    }
    extract_digests = {
        str(loc): _tensor_digest(union.extract(full, loc))
        for loc in sorted(union.shard_shapes)
    }
    orig_extract_digests = {}
    for layout in layouts:
        for loc in sorted(layout.shard_shapes):
            orig_extract_digests[str(loc)] = _tensor_digest(layout.extract(full, loc))

    result: dict[str, Any] = {
        "ok": True,
        "logical_shape": list(union.logical_shape),
        "shard_shapes": {str(k): list(v) for k, v in union.shard_shapes.items()},
        "pieces": pieces_obs,
        "holders": holders_map,
        "extract_digests": extract_digests,
        "orig_extract_digests": orig_extract_digests,
    }

    if case.get("check_rebuild", True):
        shards = {loc: union.extract(full, loc).contiguous() for loc in union.shard_shapes}
        result["rebuild_digest"] = _tensor_digest(union.rebuild(shards))

    if case.get("targets"):
        shards = {loc: union.extract(full, loc).contiguous() for loc in union.shard_shapes}
        budget = PlanBudget(max_pieces_per_map=1 << 16, max_pair_checks=1 << 20, max_merge_checks=1 << 20)
        plans_obs = []
        for tspec in case["targets"]:
            if tspec["kind"] == "split":
                target = contiguous_split_map(shape, [int(x) for x in tspec["sizes"]], int(tspec["axis"]))
            elif tspec["kind"] == "replicated":
                target = replicated_map(shape, int(tspec["world_size"]))
            else:
                raise ValueError(f"unknown target kind: {tspec['kind']}")

            plan_default = plan_transfer(target, union, budget)
            produced_default = _apply_plan(plan_default, target, shards)

            # Custom selector chooses the highest holder location (opposite of default lowest).
            plan_highest = plan_transfer(
                target,
                union,
                budget,
                replica_selector=lambda req: max(c.source_rank for c in req.candidates),
            )
            produced_highest = _apply_plan(plan_highest, target, shards)

            plans_obs.append({
                "default_source_ranks": sorted({int(s.source_rank) for s in plan_default.segments}),
                "default_target_digests": {
                    str(r): _tensor_digest(produced_default[r]) for r in sorted(target.shard_shapes)
                },
                "highest_source_ranks": sorted({int(s.source_rank) for s in plan_highest.segments}),
                "highest_target_digests": {
                    str(r): _tensor_digest(produced_highest[r]) for r in sorted(target.shard_shapes)
                },
                "expected_target_digests": {
                    str(r): _tensor_digest(target.extract(full, r)) for r in sorted(target.shard_shapes)
                },
            })
        result["plans"] = plans_obs

    return result


def _observe_errors(ds_api: dict[str, Any]) -> dict[str, Any]:
    AffinePiece = ds_api["AffinePiece"]
    ParamAffineMap = ds_api["ParamAffineMap"]
    contiguous_split_map = ds_api["contiguous_split_map"]
    union_affine_maps = ds_api["union_affine_maps"]
    InvalidMapError = ds_api["InvalidMapError"]
    UnsupportedLayoutError = ds_api["UnsupportedLayoutError"]

    shard = contiguous_split_map((4, 6), [2, 2], 0)
    other_shape_base = contiguous_split_map((6, 4), [3, 3], 0)
    other_shape = ParamAffineMap(
        (6, 4),
        {10: other_shape_base.shard_shapes[0]},
        {
            10: [
                AffinePiece(
                    p.shape, p.source_offset, p.source_strides, p.dest_offset, p.dest_strides, {10}
                )
                for p in other_shape_base.pieces_by_rank[0]
            ]
        },
    )
    transposed = ParamAffineMap(
        (4, 6),
        {20: (6, 4)},
        {20: [AffinePiece((6, 4), 0, (1, 6), 0, (4, 1), {20})]},
    )
    wrapping = ParamAffineMap(
        (4, 6),
        {30: (24,)},
        {
            30: [
                AffinePiece((1, 8), 0, (6, 1), 0, (8, 1), {30}),
                AffinePiece((1, 16), 8, (6, 1), 8, (16, 1), {30}),
            ]
        },
    )

    cases = {
        "empty_input": lambda: union_affine_maps([]),
        "duplicate_locations": lambda: union_affine_maps([shard, contiguous_split_map((4, 6), [3, 3], 1)]),
        "shape_mismatch": lambda: union_affine_maps([shard, other_shape]),
        "transposed_piece": lambda: union_affine_maps([shard, transposed]),
        "row_wrapping_piece": lambda: union_affine_maps([shard, wrapping]),
    }
    obs: dict[str, Any] = {}
    for name, fn in cases.items():
        try:
            fn()
            obs[name] = {"raised": False}
        except Exception as exc:
            obs[name] = {
                "raised": True,
                "type": type(exc).__name__,
                "is_value_error": isinstance(exc, ValueError),
                "is_invalid_map_error": isinstance(exc, InvalidMapError),
                "is_unsupported_layout_error": isinstance(exc, UnsupportedLayoutError),
                "message": str(exc)[:300],
            }
    return obs


def _observe_scalability(spec: dict[str, Any], ds_api: dict[str, Any]) -> dict[str, Any]:
    union_affine_maps = ds_api["union_affine_maps"]
    rows = int(spec["rows"])
    cols = int(spec["cols"])
    partitions = int(spec["partitions"])
    tp_shards = int(spec["tp_shards"])

    zero = _build_layout(
        {"kind": "zero3", "shape": [rows, cols], "partitions": partitions, "first_location": 1000},
        ds_api,
    )
    col_sizes = [cols // tp_shards + (1 if i < cols % tp_shards else 0) for i in range(tp_shards)]
    tp = _build_layout(
        {
            "kind": "surviving_split",
            "shape": [rows, cols],
            "axis": 1,
            "sizes": col_sizes,
            "survivors": list(range(tp_shards)),
            "first_location": 0,
        },
        ds_api,
    )

    t0 = time.perf_counter()
    union = union_affine_maps([zero, tp])
    elapsed = time.perf_counter() - t0
    union.validate()

    total_pieces = sum(len(ps) for ps in union.pieces_by_rank.values())
    # Sample deterministic locations from both layouts to verify piece holder counts & shapes.
    sample_locs = [0, tp_shards - 1, 1000, 1000 + partitions - 1]
    sampled = {}
    for loc in sample_locs:
        ps = union.pieces_by_rank[loc]
        sampled[str(loc)] = {
            "count": len(ps),
            "total_numel": sum(p.numel for p in ps),
            "holder_counts": sorted({len(p.locations) for p in ps if p.numel}),
            "all_include_self": all(loc in p.locations for p in ps if p.numel),
        }

    return {
        "ok": True,
        "elapsed_sec": elapsed,
        "total_pieces": total_pieces,
        "num_locations": len(union.shard_shapes),
        "sampled": sampled,
    }


def _gloo_rank_main(rank: int, world_size: int, spec: dict[str, Any], master_port: int, out_dir: str, snapshot_dir: str) -> None:
    import sys
    if snapshot_dir and snapshot_dir not in sys.path:
        sys.path.append(snapshot_dir)
    os.environ["RANK"] = str(rank)
    os.environ["WORLD_SIZE"] = str(world_size)
    os.environ["LOCAL_RANK"] = "0"
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(master_port)
    os.environ["GLOO_SOCKET_IFNAME"] = "lo"
    os.environ["DS_ACCELERATOR"] = "cpu"
    os.environ["DS_BUILD_OPS"] = "0"

    import deepspeed.comm as dist
    import deepspeed.ops
    for _k in list(deepspeed.ops.__compatible_ops__):
        if "shm" in _k.lower():
            deepspeed.ops.__compatible_ops__[_k] = False
    from deepspeed.checkpoint.affine import (
        ParamAffineMap,
        contiguous_split_map,
        nest_affine_maps,
        replicated_map,
        union_affine_maps,
    )
    from deepspeed.checkpoint.affine_transfer import PlanBudget, plan_transfer
    from deepspeed.checkpoint.affine_transfer_executor import TransferEndpoints, execute_transfer
    from deepspeed.checkpoint.zero_affine import zero_storage_affine_map

    dist.init_distributed(dist_backend="gloo", init_method="env://")
    try:
        rows = int(spec["rows"])
        cols = int(spec["cols"])
        seed = int(spec["seed"])
        numel = rows * cols
        zero_locs = [100 + i for i in range(world_size)]
        zero = nest_affine_maps(
            replicated_map((rows, cols), 1),
            {0: zero_storage_affine_map(numel, zero_locs, -(-numel // world_size))},
        )
        # Rank 0 also holds surviving row shard 0 of a tensor-parallel copy under location 0.
        row_sizes = [rows // 2, rows - rows // 2]
        tp_layout = contiguous_split_map((rows, cols), row_sizes, 0)
        surviving = ParamAffineMap(
            (rows, cols),
            {0: tp_layout.shard_shapes[0]},
            {0: tp_layout.pieces_by_rank[0]},
        )
        source = union_affine_maps([zero, surviving])

        col_sizes = [cols // world_size + (1 if i < cols % world_size else 0) for i in range(world_size)]
        target = contiguous_split_map((rows, cols), col_sizes, 1)

        # Process 0 serves BOTH location 0 (surviving TP shard) and location 100 (ZeRO-3 partition 0).
        src_endpoints = {0: 0}
        for i, zloc in enumerate(zero_locs):
            src_endpoints[zloc] = i
        # Permute target assignment so data actually crosses ranks.
        tgt_endpoints = {i: (i + 1) % world_size for i in range(world_size)}
        endpoints = TransferEndpoints(source=src_endpoints, target=tgt_endpoints)

        dtype = torch.float32
        full = _full_tensor((rows, cols), seed)
        source_buffers = {
            loc: source.extract(full, loc).contiguous()
            for loc, proc in endpoints.source.items()
            if proc == rank
        }
        target_buffers = {
            loc: torch.full(target.shard_shapes[loc], float("nan"), dtype=dtype)
            for loc, proc in endpoints.target.items()
            if proc == rank
        }

        plan = plan_transfer(target, source, PlanBudget(max_pieces_per_map=1 << 16))
        stats = execute_transfer(plan, source_buffers, target_buffers, endpoints, dtype)

        rank_obs = {
            "ok": True,
            "rank": rank,
            "source_ranks_used": sorted({int(s.source_rank) for s in plan.segments}),
            "target_digests": {str(loc): _tensor_digest(buf) for loc, buf in sorted(target_buffers.items())},
            "expected_target_digests": {
                str(loc): _tensor_digest(target.extract(full, loc))
                for loc in sorted(target_buffers)
            },
            "stats": {
                "segments": int(stats.segments),
                "sent_bytes": int(stats.sent_bytes),
                "received_bytes": int(stats.received_bytes),
                "local_copy_bytes": int(stats.local_copy_bytes),
            },
        }
        Path(out_dir, f"rank_{rank}.json").write_text(json.dumps(rank_obs), encoding="utf-8")
    except Exception as exc:
        Path(out_dir, f"rank_{rank}.json").write_text(
            json.dumps({"ok": False, "rank": rank, "error": f"{type(exc).__name__}: {exc}", "tb": traceback.format_exc()}),
            encoding="utf-8",
        )
        raise
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


def _observe_distributed(specs: list[dict[str, Any]], work_dir: Path, snapshot_dir: str) -> list[dict[str, Any]]:
    results = []
    for idx, spec in enumerate(specs):
        world_size = int(spec["world_size"])
        master_port = int(spec["master_port"])
        case_dir = work_dir / f"gloo_case_{idx}_ws{world_size}"
        case_dir.mkdir(parents=True, exist_ok=True)
        try:
            mp.spawn(
                _gloo_rank_main,
                args=(world_size, spec, master_port, str(case_dir), snapshot_dir),
                nprocs=world_size,
                join=True,
            )
            ranks_obs = {}
            for r in range(world_size):
                p = case_dir / f"rank_{r}.json"
                ranks_obs[str(r)] = json.loads(p.read_text(encoding="utf-8"))
            results.append({"name": spec["name"], "ok": True, "world_size": world_size, "ranks": ranks_obs})
        except Exception as exc:
            results.append({
                "name": spec["name"],
                "ok": False,
                "world_size": world_size,
                "error": f"{type(exc).__name__}: {exc}",
                "traceback": traceback.format_exc()[-1500:],
            })
    return results


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    payload = json.loads(Path(args.input).read_text(encoding="utf-8"))
    out_path = Path(args.output)
    work_dir = out_path.parent

    observations: dict[str, Any] = {"run_nonce": payload["run_nonce"]}

    try:
        from deepspeed.checkpoint.affine import (
            AffinePiece,
            ParamAffineMap,
            contiguous_split_map,
            nest_affine_maps,
            replicated_map,
            union_affine_maps,
        )
        from deepspeed.checkpoint.affine_transfer import (
            InvalidMapError,
            PlanBudget,
            UnsupportedLayoutError,
            plan_transfer,
        )
        from deepspeed.checkpoint.zero_affine import zero_storage_affine_map
    except Exception as exc:
        observations["import_error"] = f"{type(exc).__name__}: {exc}"
        observations["import_traceback"] = traceback.format_exc()[-2000:]
        out_path.write_text(json.dumps(observations), encoding="utf-8")
        return 0

    ds_api = {
        "AffinePiece": AffinePiece,
        "ParamAffineMap": ParamAffineMap,
        "contiguous_split_map": contiguous_split_map,
        "nest_affine_maps": nest_affine_maps,
        "replicated_map": replicated_map,
        "union_affine_maps": union_affine_maps,
        "InvalidMapError": InvalidMapError,
        "PlanBudget": PlanBudget,
        "UnsupportedLayoutError": UnsupportedLayoutError,
        "plan_transfer": plan_transfer,
        "zero_storage_affine_map": zero_storage_affine_map,
    }

    # Suite 1: cross-layout randomized cases
    cross_obs = []
    for case in payload["cross_layout_cases"]:
        try:
            res = _observe_union_case(case, ds_api)
            res["name"] = case["name"]
            cross_obs.append(res)
        except Exception as exc:
            cross_obs.append({
                "name": case["name"],
                "ok": False,
                "error": f"{type(exc).__name__}: {exc}",
                "traceback": traceback.format_exc()[-1500:],
            })
    observations["cross_layout"] = cross_obs

    # Suite 2: edge cases & error contract
    edge_obs = []
    for case in payload["edge_cases"]:
        try:
            res = _observe_union_case(case, ds_api)
            res["name"] = case["name"]
            edge_obs.append(res)
        except Exception as exc:
            edge_obs.append({
                "name": case["name"],
                "ok": False,
                "error": f"{type(exc).__name__}: {exc}",
                "traceback": traceback.format_exc()[-1500:],
            })
    observations["edge_cases"] = edge_obs
    observations["errors"] = _observe_errors(ds_api)

    # Suite 3: scalability stress gate
    try:
        observations["scalability"] = _observe_scalability(payload["scalability"], ds_api)
    except Exception as exc:
        observations["scalability"] = {
            "ok": False,
            "error": f"{type(exc).__name__}: {exc}",
            "traceback": traceback.format_exc()[-1500:],
        }

    # Suite 4: distributed multi-rank gloo execute_transfer
    import sys as _sys
    snapshot_dir = _sys.path[-1] if _sys.path else ""
    observations["distributed"] = _observe_distributed(payload["distributed_cases"], work_dir, snapshot_dir)

    out_path.write_text(json.dumps(observations), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
