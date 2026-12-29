#!/usr/bin/env python3
"""Unprivileged observation-only worker for AsyncGRPO tree packing verification.

Runs under uid=65534 with `setpriv --no-new-privs`, `env -i`, and `python3 -I`,
communicating exclusively over the parent-owned O_CLOEXEC pipe descriptor.
Contains zero expected values or grading logic.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
import gc
import hashlib
import json
import math
from pathlib import Path
import sys
import time
from typing import Any

# Pre-bind stdlib, NumPy, PyTorch, Accelerate, and pipe primitives BEFORE any candidate import.
from accelerate import PartialState
import numpy as np
import torch

_SCRIPT_DIR = Path(__file__).resolve().parent
if str(_SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPT_DIR))

import verifier_pipe
import workload_gen

_PERF_COUNTER = time.perf_counter
_SHA256 = hashlib.sha256
_TORCH_TENSOR = torch.Tensor
_TORCH_UINT8 = torch.uint8
_TORCH_STRIDED = torch.strided
_TENSOR_DETACH = torch.Tensor.detach
_TENSOR_CPU = torch.Tensor.cpu
_TENSOR_CONTIGUOUS = torch.Tensor.contiguous
_TENSOR_RESHAPE = torch.Tensor.reshape
_TENSOR_VIEW = torch.Tensor.view
_TENSOR_NUMPY = torch.Tensor.numpy
_WRITE_OBS_FD = verifier_pipe.write_observation_fd
_JSON_DUMPS = json.dumps


def _digest_tensor(key: str, tensor: Any) -> dict[str, Any]:
    """Verify tensor is an exact eager CPU torch.Tensor and hash its raw bytes."""
    if type(tensor) is not _TORCH_TENSOR:
        raise TypeError(f"key {key!r}: expected exact torch.Tensor, got {type(tensor)!r}")
    if tensor.device.type != "cpu":
        raise ValueError(f"key {key!r}: expected CPU tensor, got device={tensor.device}")
    if tensor.is_meta:
        raise ValueError(f"key {key!r}: meta tensors are forbidden")
    if tensor.layout != _TORCH_STRIDED:
        raise ValueError(f"key {key!r}: expected strided tensor, got layout={tensor.layout}")
    shape = list(tensor.shape)
    dtype_str = str(tensor.dtype)
    if tensor.numel() == 0:
        raw_bytes = b""
    else:
        flat = _TENSOR_RESHAPE(_TENSOR_CONTIGUOUS(_TENSOR_CPU(_TENSOR_DETACH(tensor))), (-1,))
        raw_bytes = _TENSOR_NUMPY(_TENSOR_VIEW(flat, _TORCH_UINT8)).tobytes()
    return {
        "shape": shape,
        "dtype": dtype_str,
        "sha256": _SHA256(raw_bytes).hexdigest(),
    }


def _digest_batch(batch: Any) -> dict[str, Any]:
    if not isinstance(batch, dict):
        raise TypeError(f"expected dict batch, got {type(batch)!r}")
    return {str(k): _digest_tensor(str(k), v) for k, v in sorted(batch.items())}


def _normalize_metric_value(val: Any) -> Any:
    if isinstance(val, tuple):
        return [_normalize_metric_value(x) for x in val]
    if isinstance(val, list):
        return [_normalize_metric_value(x) for x in val]
    if isinstance(val, bool):
        raise TypeError("unexpected bool metric value")
    if isinstance(val, (int, np.integer)):
        return int(val)
    if isinstance(val, (float, np.floating)):
        fval = float(val)
        if math.isnan(fval):
            return "NaN"
        if math.isinf(fval):
            return "+Inf" if fval > 0 else "-Inf"
        return round(fval, 12)
    return repr(val)


def _digest_metrics(metrics: dict[str, list[Any]]) -> dict[str, Any]:
    normalized = {str(k): _normalize_metric_value(v) for k, v in sorted(metrics.items())}
    encoded = _JSON_DUMPS(normalized, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return {
        "keys": sorted(normalized.keys()),
        "sha256": _SHA256(encoded).hexdigest(),
    }


def _run_edge_cases(
    tree_row_cls: Any,
    batcher_cls: Any,
    collator_cls: Any,
    seed: int,
) -> dict[str, Any]:
    cases = workload_gen.build_edge_cases(seed)

    # 1. Fork trie probes: fits, cost, load, trained, token count, pack
    fork_row = tree_row_cls()
    for s in cases["fork_samples"]:
        fork_row.add(s)
    probe_results: dict[str, Any] = {}
    for pname, psample in cases["probe_samples"]:
        probe_results[pname] = {
            "cost": int(fork_row.cost(psample)),
            "fits_tight": bool(fork_row.fits(psample, len(fork_row.tokens) + 1)),
            "fits_wide": bool(fork_row.fits(psample, 64)),
        }
    fork_pack_digest = _digest_batch(fork_row.pack())

    # 2. Mixed edge row: duplicates, strict prefix, strict extension, disjoint roots, shared overwrites
    mixed_row = tree_row_cls()
    add_deltas: list[dict[str, int]] = []
    for s in cases["mixed_samples"]:
        pre_load = int(mixed_row.load)
        pred_cost = int(mixed_row.cost(s))
        mixed_row.add(s)
        add_deltas.append({
            "pred_cost": pred_cost,
            "actual_delta": int(mixed_row.load) - pre_load,
            "tokens": int(len(mixed_row.tokens)),
            "trained": int(mixed_row.trained),
        })
    mixed_pack_digest = _digest_batch(mixed_row.pack())

    # 3. Planner stress: oversize drop + lookahead=1
    reads = 0

    def _counted_stream(src: list[dict[str, Any]]):
        nonlocal reads
        for item in src:
            reads += 1
            yield item

    os_metrics: dict[str, list[Any]] = defaultdict(list)
    os_batcher = batcher_cls(_counted_stream(cases["oversize_stream"]), 2, 14, os_metrics)
    os_iter = iter(os_batcher)
    first_mb = next(os_iter)
    first_reads = reads
    os_mbs = [first_mb, *list(os_iter)]
    os_col_metrics: dict[str, list[Any]] = defaultdict(list)
    os_collator = collator_cls(pad_token_id=0, num_processes=2, metrics=os_col_metrics, token_budget=14)
    os_batches = [_digest_batch(os_collator([rows])) for rows in os_mbs]

    # 4. Identical samples closure via trained-token budget
    id_metrics: dict[str, list[Any]] = defaultdict(list)
    id_batcher = batcher_cls(iter(cases["identical_stream"]), 2, 16, id_metrics)
    id_mbs = list(id_batcher)
    id_col_metrics: dict[str, list[Any]] = defaultdict(list)
    id_collator = collator_cls(pad_token_id=0, num_processes=2, metrics=id_col_metrics, token_budget=16)
    id_batches = [_digest_batch(id_collator([rows])) for rows in id_mbs]

    # 5. Anti-memoization mutated-buffer pair (separate fresh rows AND same-shape mutated tensors)
    memo_row_a = tree_row_cls()
    for s in cases["memo_a"]:
        memo_row_a.add(s)
    memo_digest_a = _digest_batch(memo_row_a.pack())

    memo_row_b = tree_row_cls()
    for s in cases["memo_b"]:
        memo_row_b.add(s)
    memo_digest_b = _digest_batch(memo_row_b.pack())

    # Also test in-place mutation of the same numpy array object across two fresh TreeRow instances
    shared_arr = cases["memo_a"][0]["input_ids"].copy()
    mut_sample = {**cases["memo_a"][0], "input_ids": shared_arr}
    mut_row_1 = tree_row_cls()
    mut_row_1.add(mut_sample)
    mut_digest_1 = _digest_batch(mut_row_1.pack())
    shared_arr[:] = shared_arr + 29
    mut_row_2 = tree_row_cls()
    mut_row_2.add(mut_sample)
    mut_digest_2 = _digest_batch(mut_row_2.pack())

    return {
        "fork_tokens": int(len(fork_row.tokens)),
        "fork_load": int(fork_row.load),
        "fork_trained": int(fork_row.trained),
        "fork_probes": probe_results,
        "fork_pack": fork_pack_digest,
        "mixed_add_deltas": add_deltas,
        "mixed_pack": mixed_pack_digest,
        "oversize_first_reads": int(first_reads),
        "oversize_first_mb_count": int(sum(len(r.samples) for r in first_mb)),
        "oversize_batcher_metrics": _digest_metrics(os_metrics),
        "oversize_collator_metrics": _digest_metrics(os_col_metrics),
        "oversize_groups_trained": sorted(int(g) for g in os_collator.groups_trained),
        "oversize_batches": os_batches,
        "identical_mb_count": int(len(id_mbs)),
        "identical_collator_metrics": _digest_metrics(id_col_metrics),
        "identical_batches": id_batches,
        "memo_a": memo_digest_a,
        "memo_b": memo_digest_b,
        "mut_1": mut_digest_1,
        "mut_2": mut_digest_2,
    }


def _run_timed_suite(
    tree_row_cls: Any,
    batcher_cls: Any,
    collator_cls: Any,
    workloads: list[dict[str, Any]],
    warmup_rounds: int,
    timed_rounds: int,
) -> list[dict[str, Any]]:
    """Run warmup + timed rounds, verifying & digesting the exact batches returned in every timed round."""
    results: list[dict[str, Any]] = []
    total_rounds = warmup_rounds + timed_rounds

    for r in range(total_rounds):
        gc.collect()
        is_timed = r >= warmup_rounds
        round_workload_timings: dict[str, float] = {}
        round_batch_digests: dict[str, Any] = {}
        round_total_sec = 0.0

        for wl in workloads:
            wname = wl["name"]
            samples = wl["samples"]
            num_processes = int(wl["num_processes"])
            token_budget = int(wl["token_budget"])
            pad_token_id = int(wl["pad_token_id"])

            batcher_metrics: dict[str, list[Any]] = defaultdict(list)
            collator_metrics: dict[str, list[Any]] = defaultdict(list)
            collator = collator_cls(
                pad_token_id=pad_token_id,
                num_processes=num_processes,
                metrics=collator_metrics,
                token_budget=token_budget,
            )

            # Timed region: exact planning + packing only (zero hashing or serialization inside).
            t0 = _PERF_COUNTER()
            batcher = batcher_cls(iter(samples), num_processes, token_budget, batcher_metrics)
            emitted_batches = [collator([rows]) for rows in batcher]
            t1 = _PERF_COUNTER()

            elapsed = float(t1 - t0)
            if not is_timed:
                # Still enforce exact eager torch.Tensor types during warmup
                for batch in emitted_batches:
                    for k, v in batch.items():
                        if type(v) is not _TORCH_TENSOR:
                            raise TypeError(f"warmup {wname} key {k!r}: got {type(v)!r}")
                continue

            round_workload_timings[wname] = elapsed
            round_total_sec += elapsed

            # Digest the EXACT batch tensors returned from the timed window (blocks stage-split cheating).
            round_batch_digests[wname] = {
                "num_batches": len(emitted_batches),
                "batches": [_digest_batch(b) for b in emitted_batches],
                "groups_trained": sorted(int(g) for g in collator.groups_trained),
                "batcher_metrics": _digest_metrics(batcher_metrics),
                "collator_metrics": _digest_metrics(collator_metrics),
            }

        if is_timed:
            results.append({
                "round_idx": r - warmup_rounds,
                "elapsed_sec": round_total_sec,
                "workload_timings": round_workload_timings,
                "workload_digests": round_batch_digests,
            })

    return results


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--output-fd", required=True, type=int)
    args = parser.parse_args()

    worker_t0 = _PERF_COUNTER()
    inp = json.loads(args.input.read_text(encoding="utf-8"))
    run_nonce = str(inp["run_nonce"])
    mode = str(inp["mode"])
    seed = int(inp["seed"])
    warmup_rounds = int(inp["warmup_rounds"])
    timed_rounds = int(inp["timed_rounds"])

    # Limit PyTorch intra-op threads to 1 for deterministic single-threaded CPU timing
    torch.set_num_threads(1)
    # Initialize Accelerate state so TokenBudgetBatcher's oversize-drop logger works cleanly
    PartialState()

    if mode == "baseline":
        import baseline_tree_batcher as impl
    elif mode == "candidate":
        from trl.trainer import async_grpo_trainer as impl
    else:
        raise ValueError(f"unsupported worker mode: {mode!r}")

    tree_row_cls = impl.TreeRow
    batcher_cls = impl.TokenBudgetBatcher
    collator_cls = impl.DataCollatorForRollout

    edge_obs = _run_edge_cases(tree_row_cls, batcher_cls, collator_cls, seed)
    workloads = workload_gen.build_benchmark_workloads(seed)
    timed_obs = _run_timed_suite(
        tree_row_cls,
        batcher_cls,
        collator_cls,
        workloads,
        warmup_rounds=warmup_rounds,
        timed_rounds=timed_rounds,
    )
    worker_wall_sec = float(_PERF_COUNTER() - worker_t0)

    payload = {
        "run_nonce": run_nonce,
        "mode": mode,
        "edge_observations": edge_obs,
        "timed_rounds": timed_obs,
        "worker_wall_sec": worker_wall_sec,
    }
    _WRITE_OBS_FD(args.output_fd, payload)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
