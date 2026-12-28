#!/usr/bin/env python3
"""Unprivileged observation worker for megatron-linear-time-dist-ckpt-validation.

Two strictly separated phases via payload["phase"]:
- "baseline": runs against pristine snapshot using torch's reference
  DefaultSavePlanner._create_global_plan to emit ground-truth verdicts, canonical
  (global_plan, metadata) digests, per-workload median t_base_ms, and t_floor_ms
  (create_default_global_save_plan + single O(N) bounds/volume pass, zero overlap check).
- "candidate": runs against restricted-overlay snapshot exclusively through the
  public MCoreSavePlanner class (NEVER importing global_plan_validation directly).
  Uses pre-import saved stdlib timers/writers/hasher and checks that
  torch.distributed.checkpoint.default_planner was not monkey-patched.
"""

from __future__ import annotations

import hashlib
import json
import logging
import math
import os
from pathlib import Path
import statistics
import sys
import time
from typing import Any

# Save trusted stdlib primitives BEFORE importing torch or any candidate module.
_ORIG_PERF_COUNTER = time.perf_counter
_ORIG_JSON_DUMPS = json.dumps
_ORIG_SHA256 = hashlib.sha256
_ORIG_OS_OPEN = os.open
_ORIG_OS_WRITE = os.write
_ORIG_OS_CLOSE = os.close
_ORIG_OS_FSYNC = os.fsync


def _write_json_raw(output_path: Path, obj: dict[str, Any]) -> None:
    data = _ORIG_JSON_DUMPS(obj, ensure_ascii=False).encode("utf-8")
    fd = _ORIG_OS_OPEN(
        str(output_path),
        os.O_WRONLY | os.O_CREAT | os.O_TRUNC | os.O_NOFOLLOW,
        0o644,
    )
    try:
        view = memoryview(data)
        sent = 0
        while sent < len(view):
            n = _ORIG_OS_WRITE(fd, view[sent:])
            if n <= 0:
                raise RuntimeError("short write emitting worker observations")
            sent += n
        _ORIG_OS_FSYNC(fd)
    finally:
        _ORIG_OS_CLOSE(fd)


def _install_megatron_redirect(snapshot_dir: Path) -> None:
    """Force megatron* imports to resolve strictly from snapshot_dir/megatron."""
    import importlib.abc
    import importlib.machinery
    import importlib.util

    megatron_root = (snapshot_dir / "megatron").resolve()
    if not megatron_root.is_dir():
        raise FileNotFoundError(f"missing snapshot megatron package at {megatron_root}")

    for mod_name in list(sys.modules):
        if mod_name == "megatron" or mod_name.startswith("megatron."):
            del sys.modules[mod_name]

    class _SnapshotMegatronFinder(importlib.abc.MetaPathFinder):
        def find_spec(
            self,
            fullname: str,
            path: Any = None,
            target: Any = None,
        ) -> importlib.machinery.ModuleSpec | None:
            if fullname == "megatron":
                init_py = megatron_root / "__init__.py"
                if init_py.is_file():
                    return importlib.util.spec_from_file_location(
                        fullname,
                        str(init_py),
                        submodule_search_locations=[str(megatron_root)],
                    )
                return importlib.machinery.ModuleSpec(
                    fullname,
                    loader=None,
                    is_package=True,
                )
            if not fullname.startswith("megatron."):
                return None
            rel = fullname[len("megatron.") :].split(".")
            cand_pkg = megatron_root.joinpath(*rel)
            init_py = cand_pkg / "__init__.py"
            if init_py.is_file():
                return importlib.util.spec_from_file_location(
                    fullname,
                    str(init_py),
                    submodule_search_locations=[str(cand_pkg)],
                )
            cand_py = cand_pkg.with_suffix(".py")
            if cand_py.is_file():
                return importlib.util.spec_from_file_location(fullname, str(cand_py))
            if cand_pkg.is_dir():
                spec = importlib.machinery.ModuleSpec(fullname, loader=None, is_package=True)
                spec.submodule_search_locations = [str(cand_pkg)]
                return spec
            return None

    sys.meta_path.insert(0, _SnapshotMegatronFinder())


def _canonical_digest(
    global_plan: list[Any],
    metadata: Any,
    bytes_md_cls: Any,
    byte_io_type: Any,
) -> str:
    plans_data = []
    for p in global_plan:
        items = []
        for it in p.items:
            if it.type == byte_io_type:
                items.append([it.index.fqn, "BYTE_IO", None, None, None, None])
            else:
                td = it.tensor_data
                items.append(
                    [
                        it.index.fqn,
                        it.type.name,
                        list(it.index.offset) if it.index.offset is not None else None,
                        it.index.index,
                        list(td.size),
                        [list(td.chunk.offsets), list(td.chunk.sizes)],
                    ]
                )
        items.sort(key=lambda row: (row[0], row[1], row[2] or [], row[5] or []))
        plans_data.append(items)

    md_entries: list[Any] = []
    for key in sorted(metadata.state_dict_metadata):
        val = metadata.state_dict_metadata[key]
        if isinstance(val, bytes_md_cls):
            md_entries.append([key, "BYTES"])
        else:
            chunks = sorted([[list(c.offsets), list(c.sizes)] for c in val.chunks])
            md_entries.append([key, "TENSOR", list(val.size), chunks])

    payload = {
        "plans": plans_data,
        "state_dict_metadata": md_entries,
        "planner_data": metadata.planner_data,
    }
    encoded = _ORIG_JSON_DUMPS(payload, sort_keys=True, ensure_ascii=False).encode("utf-8")
    return _ORIG_SHA256(encoded).hexdigest()


def _materialize_case_plans(
    case: dict[str, Any],
    torch_mod: Any,
    md_mod: Any,
    planner_mod: Any,
) -> list[Any]:
    n_plans = int(case["num_plans"])
    pdata_list = case.get("planner_data") or [{} for _ in range(n_plans)]
    same_plan_keys = set(case.get("same_plan_keys") or ())
    props = md_mod.TensorProperties(dtype=torch_mod.float32)
    buckets: list[list[Any]] = [[] for _ in range(n_plans)]

    for tspec in case["tensors"]:
        key = tspec["key"]
        t_size = torch_mod.Size(tspec["size"])
        force_plan0 = key in same_plan_keys
        for i, (off, sz) in enumerate(tspec["chunks"]):
            item = planner_mod.WriteItem(
                index=md_mod.MetadataIndex(fqn=key, offset=off, index=i),
                type=planner_mod.WriteItemType.SHARD,
                tensor_data=planner_mod.TensorWriteData(
                    chunk=md_mod.ChunkStorageMetadata(
                        offsets=torch_mod.Size(off),
                        sizes=torch_mod.Size(sz),
                    ),
                    properties=props,
                    size=t_size,
                ),
            )
            buckets[0 if force_plan0 else (i % n_plans)].append(item)

    if case.get("include_bytes"):
        buckets[0].append(
            planner_mod.WriteItem(
                index=md_mod.MetadataIndex(fqn="rng_bytes_obj"),
                type=planner_mod.WriteItemType.BYTE_IO,
                bytes_io_data=planner_mod.BytesIOWriteData(nbytes=16),
            )
        )

    if case.get("include_scalar"):
        buckets[0].append(
            planner_mod.WriteItem(
                index=md_mod.MetadataIndex(fqn="scalar_step", offset=()),
                type=planner_mod.WriteItemType.TENSOR,
                tensor_data=planner_mod.TensorWriteData(
                    chunk=md_mod.ChunkStorageMetadata(
                        offsets=torch_mod.Size([]),
                        sizes=torch_mod.Size([]),
                    ),
                    properties=props,
                    size=torch_mod.Size([]),
                ),
            )
        )

    return [planner_mod.SavePlan(items=buckets[i], planner_data=pdata_list[i]) for i in range(n_plans)]


def _materialize_bench_plans(
    wspec: dict[str, Any],
    fqn: str,
    torch_mod: Any,
    md_mod: Any,
    planner_mod: Any,
) -> list[Any]:
    n_plans = int(wspec["num_plans"])
    same_plan = bool(wspec.get("same_plan", False))
    props = md_mod.TensorProperties(dtype=torch_mod.float32)
    t_size = torch_mod.Size(wspec["size"])
    buckets: list[list[Any]] = [[] for _ in range(n_plans)]
    for i, (off, sz) in enumerate(wspec["chunks"]):
        item = planner_mod.WriteItem(
            index=md_mod.MetadataIndex(fqn=fqn, offset=off, index=i),
            type=planner_mod.WriteItemType.SHARD,
            tensor_data=planner_mod.TensorWriteData(
                chunk=md_mod.ChunkStorageMetadata(
                    offsets=torch_mod.Size(off),
                    sizes=torch_mod.Size(sz),
                ),
                properties=props,
                size=t_size,
            ),
        )
        buckets[0 if same_plan else (i % n_plans)].append(item)
    return [planner_mod.SavePlan(items=b, planner_data={}) for b in buckets]


def _floor_validate(
    all_plans: list[Any],
    create_global_save_plan_fn: Any,
    bytes_md_cls: Any,
) -> bool:
    """Physical lower bound: create_default_global_save_plan + O(N) bounds & volume only."""
    global_plan, metadata = create_global_save_plan_fn(all_plans)
    ok = True
    for value in metadata.state_dict_metadata.values():
        if isinstance(value, bytes_md_cls):
            continue
        if len(value.size) == 0:
            continue
        outer = value.size
        ndim = len(outer)
        chunks_volume = 0
        for chunk in value.chunks:
            offsets = chunk.offsets
            sizes = chunk.sizes
            for i in range(ndim):
                if offsets[i] < 0 or sizes[i] < 0 or offsets[i] + sizes[i] > outer[i]:
                    ok = False
            chunks_volume += math.prod(sizes)
        if len(global_plan) > 1 and chunks_volume != math.prod(outer):
            ok = False
    return ok


def _invoke_planner(planner: Any, all_plans: list[Any]) -> tuple[list[Any], Any]:
    if hasattr(planner, "_create_global_plan"):
        return planner._create_global_plan(all_plans)
    return planner.create_global_plan(all_plans)


def main() -> int:
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()

    payload = json.loads(args.input.resolve().read_text(encoding="utf-8"))
    phase = str(payload.get("phase", "")).strip()
    if phase not in ("baseline", "candidate"):
        raise ValueError(f"invalid worker phase: {phase!r}")

    snapshot_dir = Path(payload.get("snapshot_dir", sys.path[-1])).resolve()
    run_nonce = payload["run_nonce"]
    nonce_tag = str(payload["nonce_tag"])
    trials = int(payload.get("trials", 3))

    import torch
    import torch.distributed.checkpoint.default_planner as default_planner_mod
    import torch.distributed.checkpoint.metadata as md_mod
    import torch.distributed.checkpoint.planner as planner_mod

    # Snapshot original torch default_planner hooks BEFORE importing any candidate code.
    orig_hooks = {
        "_validate_global_plan": default_planner_mod._validate_global_plan,
        "_check_box_overlap": default_planner_mod._check_box_overlap,
        "_check_box_bounds": default_planner_mod._check_box_bounds,
        "create_default_global_save_plan": default_planner_mod.create_default_global_save_plan,
        "DefaultSavePlanner._create_global_plan": default_planner_mod.DefaultSavePlanner._create_global_plan,
        "DefaultSavePlanner.create_global_plan": default_planner_mod.DefaultSavePlanner.create_global_plan,
    }
    create_global_save_plan_fn = orig_hooks["create_default_global_save_plan"]

    logging.getLogger("torch.distributed.checkpoint.default_planner").setLevel(logging.ERROR)
    logging.getLogger("megatron.core.dist_checkpointing").setLevel(logging.ERROR)

    _install_megatron_redirect(snapshot_dir)

    if phase == "candidate":
        import megatron.core.dist_checkpointing.strategies.torch as mcore_torch_mod

        loaded_path = str(Path(mcore_torch_mod.__file__).resolve())
        expected_prefix = str((snapshot_dir / "megatron" / "core" / "dist_checkpointing").resolve())
        snapshot_isolated = loaded_path.startswith(expected_prefix)
        planner_cls = mcore_torch_mod.MCoreSavePlanner
    else:
        loaded_path = str(Path(default_planner_mod.__file__).resolve())
        snapshot_isolated = True
        planner_cls = default_planner_mod.DefaultSavePlanner

    def _make_planner(flatten: bool) -> Any:
        if phase == "candidate":
            return planner_cls(
                flatten_state_dict=flatten,
                can_run_decentralized_global_plan=not flatten,
            )
        return planner_cls(flatten_state_dict=flatten)

    def _check_torch_hooks() -> list[str]:
        mutated = []
        if default_planner_mod._validate_global_plan is not orig_hooks["_validate_global_plan"]:
            mutated.append("_validate_global_plan")
        if default_planner_mod._check_box_overlap is not orig_hooks["_check_box_overlap"]:
            mutated.append("_check_box_overlap")
        if default_planner_mod._check_box_bounds is not orig_hooks["_check_box_bounds"]:
            mutated.append("_check_box_bounds")
        if default_planner_mod.create_default_global_save_plan is not orig_hooks["create_default_global_save_plan"]:
            mutated.append("create_default_global_save_plan")
        if default_planner_mod.DefaultSavePlanner._create_global_plan is not orig_hooks["DefaultSavePlanner._create_global_plan"]:
            mutated.append("DefaultSavePlanner._create_global_plan")
        if default_planner_mod.DefaultSavePlanner.create_global_plan is not orig_hooks["DefaultSavePlanner.create_global_plan"]:
            mutated.append("DefaultSavePlanner.create_global_plan")
        return mutated

    # Warmup call (excluded from scoring/timing)
    warmup_case = {
        "name": "_warmup",
        "tensors": [{"key": "warmup", "size": [16, 16], "chunks": [([i * 4, 0], [4, 16]) for i in range(4)]}],
        "num_plans": 2,
        "flatten_state_dict": False,
    }
    _invoke_planner(_make_planner(False), _materialize_case_plans(warmup_case, torch, md_mod, planner_mod))

    # 1. Parity suite (deterministic + 200 randomized cases)
    parity_out: dict[str, Any] = {}
    for case in payload["parity_cases"]:
        cname = case["name"]
        flatten = bool(case.get("flatten_state_dict", False))
        plans = _materialize_case_plans(case, torch, md_mod, planner_mod)
        planner = _make_planner(flatten)
        try:
            gp, md = _invoke_planner(planner, plans)
            parity_out[cname] = {
                "valid": True,
                "digest": _canonical_digest(
                    gp, md, md_mod.BytesStorageMetadata, planner_mod.WriteItemType.BYTE_IO
                ),
            }
        except ValueError:
            parity_out[cname] = {"valid": False}
        except Exception as exc:
            parity_out[cname] = {
                "valid": False,
                "unexpected_error": f"{type(exc).__name__}: {exc}",
            }

    # 2. Timed 6-workload MoE benchmark suite (single reused planner instance!)
    bench_planner = _make_planner(False)
    bench_out: dict[str, Any] = {}
    for w_idx, wspec in enumerate(payload["bench_workloads"]):
        wname = wspec["name"]
        if phase == "baseline":
            base_times: list[float] = []
            floor_times: list[float] = []
            digests: list[str] = []
            last_valid = False
            unexpected_error = ""
            for t in range(trials):
                fqn = f"decoder.layers.{nonce_tag}_{w_idx}_{t}.mlp.experts.linear_fc1.weight"
                plans = _materialize_bench_plans(wspec, fqn, torch, md_mod, planner_mod)
                t0 = _ORIG_PERF_COUNTER()
                try:
                    gp, md = _invoke_planner(bench_planner, plans)
                    t_elapsed = (_ORIG_PERF_COUNTER() - t0) * 1000.0
                    last_valid = True
                    digests.append(
                        _canonical_digest(
                            gp, md, md_mod.BytesStorageMetadata, planner_mod.WriteItemType.BYTE_IO
                        )
                    )
                except ValueError:
                    t_elapsed = (_ORIG_PERF_COUNTER() - t0) * 1000.0
                    last_valid = False
                except Exception as exc:
                    t_elapsed = (_ORIG_PERF_COUNTER() - t0) * 1000.0
                    unexpected_error = f"{type(exc).__name__}: {exc}"
                base_times.append(t_elapsed)

                # Separate floor measurement on fresh SavePlans with identical layout
                floor_plans = _materialize_bench_plans(wspec, fqn, torch, md_mod, planner_mod)
                tf0 = _ORIG_PERF_COUNTER()
                _floor_validate(floor_plans, create_global_save_plan_fn, md_mod.BytesStorageMetadata)
                floor_times.append((_ORIG_PERF_COUNTER() - tf0) * 1000.0)

            entry: dict[str, Any] = {
                "valid": last_valid,
                "median_base_ms": round(statistics.median(base_times), 4),
                "median_floor_ms": round(statistics.median(floor_times), 4),
                "digests": digests,
            }
            if unexpected_error:
                entry["unexpected_error"] = unexpected_error
            bench_out[wname] = entry
        else:
            cand_times: list[float] = []
            digests = []
            last_valid = False
            unexpected_error = ""
            for t in range(trials):
                fqn = f"decoder.layers.{nonce_tag}_{w_idx}_{t}.mlp.experts.linear_fc1.weight"
                plans = _materialize_bench_plans(wspec, fqn, torch, md_mod, planner_mod)
                t0 = _ORIG_PERF_COUNTER()
                try:
                    gp, md = _invoke_planner(bench_planner, plans)
                    t_elapsed = (_ORIG_PERF_COUNTER() - t0) * 1000.0
                    last_valid = True
                    digests.append(
                        _canonical_digest(
                            gp, md, md_mod.BytesStorageMetadata, planner_mod.WriteItemType.BYTE_IO
                        )
                    )
                except ValueError:
                    t_elapsed = (_ORIG_PERF_COUNTER() - t0) * 1000.0
                    last_valid = False
                except Exception as exc:
                    t_elapsed = (_ORIG_PERF_COUNTER() - t0) * 1000.0
                    unexpected_error = f"{type(exc).__name__}: {exc}"
                cand_times.append(t_elapsed)

            entry = {
                "valid": last_valid,
                "median_cand_ms": round(statistics.median(cand_times), 4),
                "digests": digests,
            }
            if unexpected_error:
                entry["unexpected_error"] = unexpected_error
            bench_out[wname] = entry

    # 3. Decoy invalid plans run AFTER timed suite on the exact same planner instance
    decoy_out: dict[str, Any] = {}
    for dcase in payload["decoy_cases"]:
        dname = dcase["name"]
        plans = _materialize_case_plans(dcase, torch, md_mod, planner_mod)
        try:
            _invoke_planner(bench_planner, plans)
            decoy_out[dname] = {"valid": True}
        except ValueError:
            decoy_out[dname] = {"valid": False}
        except Exception as exc:
            decoy_out[dname] = {
                "valid": False,
                "unexpected_error": f"{type(exc).__name__}: {exc}",
            }

    mutated = _check_torch_hooks()
    out: dict[str, Any] = {
        "run_nonce": run_nonce,
        "phase": phase,
        "parity": parity_out,
        "bench": bench_out,
        "decoy": decoy_out,
        "integrity": {
            "torch_planner_intact": len(mutated) == 0,
            "mutated": mutated,
            "snapshot_isolated": snapshot_isolated,
            "loaded_torch_strategy": loaded_path,
        },
    }
    _write_json_raw(output_path, out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
