#!/usr/bin/env python3
"""Unprivileged observation-only synchronous pipe worker for AsyncGRPO verification.

Security properties:
- Runs as uid=65534 under `setpriv --no-new-privs`, `env -i`, and `python3 -I`.
- Communicates exclusively over parent-owned O_CLOEXEC command and result pipes.
- Contains ZERO timing logic, ZERO clocks, ZERO expected values, and ZERO grading logic.
- All scored timing happens strictly inside the trusted root parent (`grade.py`),
  measuring wall time from dispatching each fresh per-round cryptographic seed to
  receiving the complete verified tensor digests back over the O_CLOEXEC pipe.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
import gc
import hashlib
import json
import math
import os
from pathlib import Path
import sys
from typing import Any

# Pre-import root-owned dependencies symmetrically in both baseline and candidate workers.
from accelerate import PartialState
import datasets  # noqa: F401
import numpy as np
import torch
import transformers  # noqa: F401

_SCRIPT_DIR = Path(__file__).resolve().parent
if str(_SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPT_DIR))

import workload_gen as _workload_gen_mod


def _make_runtime():
    """Capture all trusted primitives inside a private closure before candidate import."""
    sha256 = hashlib.sha256
    torch_tensor = torch.Tensor
    torch_uint8 = torch.uint8
    torch_strided = torch.strided
    tensor_detach = torch.Tensor.detach
    tensor_cpu = torch.Tensor.cpu
    tensor_contiguous = torch.Tensor.contiguous
    tensor_reshape = torch.Tensor.reshape
    tensor_view = torch.Tensor.view
    tensor_numpy = torch.Tensor.numpy
    json_dumps = json.dumps
    json_loads = json.loads
    build_single_workload = _workload_gen_mod.build_single_workload
    build_edge_cases = _workload_gen_mod.build_edge_cases

    def digest_tensor(key: str, tensor: Any) -> dict[str, Any]:
        if type(tensor) is not torch_tensor:
            raise TypeError(f"key {key!r}: expected exact torch.Tensor, got {type(tensor)!r}")
        if tensor.device.type != "cpu":
            raise ValueError(f"key {key!r}: expected CPU tensor, got device={tensor.device}")
        if tensor.is_meta:
            raise ValueError(f"key {key!r}: meta tensors are forbidden")
        if tensor.layout != torch_strided:
            raise ValueError(f"key {key!r}: expected strided tensor, got layout={tensor.layout}")
        shape = list(tensor.shape)
        dtype_str = str(tensor.dtype)
        if tensor.numel() == 0:
            digest_hex = sha256(b"").hexdigest()
        else:
            flat = tensor_reshape(tensor_contiguous(tensor_cpu(tensor_detach(tensor))), (-1,))
            view = memoryview(tensor_numpy(tensor_view(flat, torch_uint8)))
            digest_hex = sha256(view).hexdigest()
        return {
            "shape": shape,
            "dtype": dtype_str,
            "digest": digest_hex,
        }

    def digest_batch(batch: Any) -> dict[str, Any]:
        if not isinstance(batch, dict):
            raise TypeError(f"expected dict batch, got {type(batch)!r}")
        return {str(k): digest_tensor(str(k), v) for k, v in sorted(batch.items())}

    def normalize_metric(val: Any) -> Any:
        if isinstance(val, (tuple, list)):
            return [normalize_metric(x) for x in val]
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

    def digest_metrics(metrics: dict[str, list[Any]]) -> dict[str, Any]:
        normalized = {str(k): normalize_metric(v) for k, v in sorted(metrics.items())}
        encoded = json_dumps(normalized, sort_keys=True, separators=(",", ":")).encode("utf-8")
        return {
            "keys": sorted(normalized.keys()),
            "digest": sha256(encoded).hexdigest(),
        }

    def run_edge_cases(tree_row_cls: Any, batcher_cls: Any, collator_cls: Any, seed: int) -> dict[str, Any]:
        cases = build_edge_cases(seed)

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
        fork_pack_digest = digest_batch(fork_row.pack())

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
        mixed_pack_digest = digest_batch(mixed_row.pack())

        reads = 0

        def counted_stream(src: list[dict[str, Any]]):
            nonlocal reads
            for item in src:
                reads += 1
                yield item

        os_metrics: dict[str, list[Any]] = defaultdict(list)
        os_batcher = batcher_cls(counted_stream(cases["oversize_stream"]), 2, 14, os_metrics)
        os_iter = iter(os_batcher)
        first_mb = next(os_iter)
        first_reads = reads
        os_mbs = [first_mb, *list(os_iter)]
        os_col_metrics: dict[str, list[Any]] = defaultdict(list)
        os_collator = collator_cls(pad_token_id=0, num_processes=2, metrics=os_col_metrics, token_budget=14)
        os_batches = [digest_batch(os_collator([rows])) for rows in os_mbs]

        id_metrics: dict[str, list[Any]] = defaultdict(list)
        id_batcher = batcher_cls(iter(cases["identical_stream"]), 2, 16, id_metrics)
        id_mbs = list(id_batcher)
        id_col_metrics: dict[str, list[Any]] = defaultdict(list)
        id_collator = collator_cls(pad_token_id=0, num_processes=2, metrics=id_col_metrics, token_budget=16)
        id_batches = [digest_batch(id_collator([rows])) for rows in id_mbs]

        memo_row_a = tree_row_cls()
        for s in cases["memo_a"]:
            memo_row_a.add(s)
        memo_digest_a = digest_batch(memo_row_a.pack())

        memo_row_b = tree_row_cls()
        for s in cases["memo_b"]:
            memo_row_b.add(s)
        memo_digest_b = digest_batch(memo_row_b.pack())

        shared_arr = cases["memo_a"][0]["input_ids"].copy()
        mut_sample = {**cases["memo_a"][0], "input_ids": shared_arr}
        mut_row_1 = tree_row_cls()
        mut_row_1.add(mut_sample)
        mut_digest_1 = digest_batch(mut_row_1.pack())
        shared_arr[:] = shared_arr + 29
        mut_row_2 = tree_row_cls()
        mut_row_2.add(mut_sample)
        mut_digest_2 = digest_batch(mut_row_2.pack())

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
            "oversize_batcher_metrics": digest_metrics(os_metrics),
            "oversize_collator_metrics": digest_metrics(os_col_metrics),
            "oversize_groups_trained": sorted(int(g) for g in os_collator.groups_trained),
            "oversize_batches": os_batches,
            "identical_mb_count": int(len(id_mbs)),
            "identical_collator_metrics": digest_metrics(id_col_metrics),
            "identical_batches": id_batches,
            "memo_a": memo_digest_a,
            "memo_b": memo_digest_b,
            "mut_1": mut_digest_1,
            "mut_2": mut_digest_2,
        }

    def run_workload(
        tree_row_cls: Any,
        batcher_cls: Any,
        collator_cls: Any,
        workload_name: str,
        seed: int,
    ) -> dict[str, Any]:
        del tree_row_cls
        wl = build_single_workload(workload_name, seed)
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
        batcher = batcher_cls(iter(samples), num_processes, token_budget, batcher_metrics)
        emitted_batches = [collator([rows]) for rows in batcher]

        return {
            "num_batches": len(emitted_batches),
            "batches": [digest_batch(b) for b in emitted_batches],
            "groups_trained": sorted(int(g) for g in collator.groups_trained),
            "batcher_metrics": digest_metrics(batcher_metrics),
            "collator_metrics": digest_metrics(collator_metrics),
        }

    return json_dumps, json_loads, run_edge_cases, run_workload


def _write_frame(obs_file: Any, payload: dict[str, Any], json_dumps: Any) -> None:
    line = json_dumps(payload, ensure_ascii=False, separators=(",", ":")) + "\n"
    obs_file.write(line.encode("utf-8"))
    obs_file.flush()


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", required=True, choices=("baseline", "candidate"))
    parser.add_argument("--session-nonce", required=True)
    parser.add_argument("--cmd-fd", required=True, type=int)
    parser.add_argument("--obs-fd", required=True, type=int)
    args = parser.parse_args()

    json_dumps, json_loads, run_edge_cases, run_workload = _make_runtime()
    # Remove workload_gen from sys.modules and module globals before importing candidate code.
    sys.modules.pop("workload_gen", None)
    globals().pop("_workload_gen_mod", None)

    torch.set_num_threads(1)
    PartialState()

    if args.mode == "baseline":
        import baseline_tree_batcher as impl
    else:
        from trl.trainer import async_grpo_trainer as impl

    tree_row_cls = impl.TreeRow
    batcher_cls = impl.TokenBudgetBatcher
    collator_cls = impl.DataCollatorForRollout

    with os.fdopen(args.cmd_fd, "rb", buffering=0) as cmd_in, os.fdopen(args.obs_fd, "wb", buffering=0) as obs_out:
        _write_frame(obs_out, {"event": "ready", "session_nonce": args.session_nonce}, json_dumps)

        # Read newline-delimited JSON commands synchronously from the parent's O_CLOEXEC pipe.
        buf = b""
        while True:
            while b"\n" not in buf:
                chunk = cmd_in.read(65536)
                if not chunk:
                    return 0
                buf += chunk
            raw_line, buf = buf.split(b"\n", 1)
            if not raw_line:
                continue
            req = json_loads(raw_line.decode("utf-8"))
            cmd = req.get("cmd")
            step_nonce = str(req.get("step_nonce", ""))

            if cmd == "quit":
                _write_frame(obs_out, {"event": "bye", "step_nonce": step_nonce}, json_dumps)
                return 0
            if cmd == "edge":
                edge_obs = run_edge_cases(tree_row_cls, batcher_cls, collator_cls, int(req["seed"]))
                _write_frame(
                    obs_out,
                    {"event": "edge_done", "step_nonce": step_nonce, "edge_observations": edge_obs},
                    json_dumps,
                )
                gc.collect()
            elif cmd == "workload":
                wl_digest = run_workload(
                    tree_row_cls,
                    batcher_cls,
                    collator_cls,
                    str(req["workload"]),
                    int(req["seed"]),
                )
                _write_frame(
                    obs_out,
                    {"event": "workload_done", "step_nonce": step_nonce, "workload_digest": wl_digest},
                    json_dumps,
                )
            else:
                raise ValueError(f"unsupported worker command: {cmd!r}")


if __name__ == "__main__":
    raise SystemExit(main())
