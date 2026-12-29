#!/usr/bin/env python3
"""Unprivileged observation-only worker for megatron-nvshmem-reshard-pack-and-schedule.

Supports two strictly separated phases via payload["phase"]:
- "baseline": runs against the pristine megatron snapshot (zero candidate code)
  to capture baseline packing, scheduling, costs, and planning latency across
  the 5 deterministic multi-PE resharding workloads.
- "candidate": runs against the overlaid candidate snapshot under setpriv + env -i
  + python3 -I, saves stdlib/torch.distributed hooks BEFORE importing candidate
  code, verifies identity integrity, runs API contract probes and all 5 workloads
  using a deterministic lockstep torch.distributed.all_gather_object shim across
  every rank 0..n_pes-1, and streams raw observations back to the trusted root
  parent over the inherited O_CLOEXEC pipe.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.abc
import importlib.machinery
import importlib.util
import json
import os
from pathlib import Path
import pickle
import sys
import threading
import time
from typing import Any

# Save trusted stdlib primitives BEFORE importing torch or any candidate code.
_ORIG_PERF_COUNTER = time.perf_counter
_ORIG_JSON_DUMPS = json.dumps
_ORIG_OS_WRITE = os.write
_ORIG_OS_CLOSE = os.close
_ORIG_PICKLE_DUMPS = pickle.dumps
_ORIG_PICKLE_LOADS = pickle.loads
_ORIG_SHA256 = hashlib.sha256
_ORIG_THREADING_ACTIVE_COUNT = threading.active_count

_TLS = threading.local()


def _write_json_fd(output_fd: int, obj: dict[str, Any]) -> None:
    encoded = _ORIG_JSON_DUMPS(obj, ensure_ascii=False).encode("utf-8")
    view = memoryview(encoded)
    written = 0
    try:
        while written < len(encoded):
            n = _ORIG_OS_WRITE(output_fd, view[written:])
            if n <= 0:
                raise OSError("short write to observation pipe")
            written += n
    finally:
        _ORIG_OS_CLOSE(output_fd)


def _install_megatron_redirect(snapshot_dir: Path) -> None:
    """Force megatron* imports strictly from snapshot_dir/megatron."""
    root = (snapshot_dir / "megatron").resolve()
    if not root.is_dir():
        raise FileNotFoundError(f"missing snapshot megatron at {root}")

    for name in list(sys.modules):
        if name == "megatron" or name.startswith("megatron."):
            del sys.modules[name]

    class _SnapshotFinder(importlib.abc.MetaPathFinder):
        def find_spec(
            self,
            fullname: str,
            path: Any = None,
            target: Any = None,
        ) -> importlib.machinery.ModuleSpec | None:
            if fullname == "megatron":
                return importlib.machinery.ModuleSpec(
                    fullname,
                    None,
                    is_package=True,
                )
            if not fullname.startswith("megatron."):
                return None
            rel = fullname[len("megatron.") :].split(".")
            cand = root.joinpath(*rel)
            init_py = cand / "__init__.py"
            if init_py.is_file():
                return importlib.util.spec_from_file_location(
                    fullname,
                    str(init_py),
                    submodule_search_locations=[str(cand)],
                )
            py_file = cand.with_suffix(".py")
            if py_file.is_file():
                return importlib.util.spec_from_file_location(fullname, str(py_file))
            return None

    sys.meta_path.insert(0, _SnapshotFinder())


class _FakeGroup:
    """Sentinel ProcessGroup passed to CommunicationScheduler.build_schedule."""

    def __init__(self, tag: str = "reshard-group") -> None:
        self.tag = tag


class _CollectiveShim:
    """Deterministic lockstep barrier implementing torch.distributed.all_gather_object."""

    def __init__(self, timeout_sec: float = 10.0) -> None:
        self._timeout_sec = timeout_sec
        self._lock = threading.Lock()
        self._cond = threading.Condition(self._lock)
        self._n_pes = 0
        self._expected_group: Any = None
        self._round = 0
        self._arrived = 0
        self._payloads: list[bytes | None] = []
        self._aborted: str | None = None
        self.calls_per_rank: list[int] = []
        self.group_mismatch_ranks: list[int] = []
        self.bad_output_list_ranks: list[int] = []

    def reset(self, n_pes: int, expected_group: Any) -> None:
        with self._cond:
            self._n_pes = n_pes
            self._expected_group = expected_group
            self._round = 0
            self._arrived = 0
            self._payloads = [None] * n_pes
            self._aborted = None
            self.calls_per_rank = [0] * n_pes
            self.group_mismatch_ranks = []
            self.bad_output_list_ranks = []

    def abort(self, reason: str) -> None:
        with self._cond:
            if self._aborted is None:
                self._aborted = reason
            self._cond.notify_all()

    def all_gather_object(self, object_list: Any, obj: Any, group: Any = None) -> None:
        pe = getattr(_TLS, "pe", None)
        if pe is None:
            raise RuntimeError("all_gather_object called from unauthorized thread")
        if not isinstance(object_list, list) or len(object_list) != self._n_pes:
            with self._cond:
                self.bad_output_list_ranks.append(int(pe))
                self._aborted = f"invalid object_list on rank {pe}"
                self._cond.notify_all()
            raise RuntimeError(f"invalid object_list on rank {pe}")
        if group is not self._expected_group:
            with self._cond:
                self.group_mismatch_ranks.append(int(pe))

        try:
            blob = _ORIG_PICKLE_DUMPS(obj, protocol=pickle.HIGHEST_PROTOCOL)
        except Exception as exc:
            self.abort(f"pickle failed on rank {pe}: {type(exc).__name__}: {exc}")
            raise

        with self._cond:
            if self._aborted is not None:
                raise RuntimeError(self._aborted)
            my_round = self._round
            self.calls_per_rank[pe] += 1
            self._payloads[pe] = blob
            self._arrived += 1
            if self._arrived == self._n_pes:
                snapshot = list(self._payloads)
                self._last_snapshot = snapshot
                self._payloads = [None] * self._n_pes
                self._arrived = 0
                self._round += 1
                self._cond.notify_all()
            else:
                deadline = _ORIG_PERF_COUNTER() + self._timeout_sec
                while self._round == my_round and self._aborted is None:
                    rem = deadline - _ORIG_PERF_COUNTER()
                    if rem <= 0:
                        self._aborted = f"collective barrier timeout at round {my_round}"
                        self._cond.notify_all()
                        break
                    self._cond.wait(timeout=rem)
                if self._aborted is not None:
                    raise RuntimeError(self._aborted)
                snapshot = self._last_snapshot

        for r in range(self._n_pes):
            raw = snapshot[r]
            object_list[r] = _ORIG_PICKLE_LOADS(raw) if raw is not None else None


def _is_plain_int(x: Any) -> bool:
    return isinstance(x, int) and not isinstance(x, bool)


def _canonical_summary_payload(
    summaries: Any,
) -> tuple[dict[str, dict[str, Any]] | None, str | None, str | None]:
    """Validate WorkloadSummary types and return (json_map, sha256_hex, error)."""
    if not isinstance(summaries, dict):
        return None, None, f"global_summaries must be dict, got {type(summaries).__name__}"
    out: dict[str, dict[str, Any]] = {}
    for k, v in summaries.items():
        if not (isinstance(k, tuple) and len(k) == 3 and all(_is_plain_int(c) for c in k)):
            return None, None, f"invalid summary key: {k!r}"
        total_size = getattr(v, "total_size", None)
        task_ids = getattr(v, "task_ids", None)
        task_sizes = getattr(v, "task_sizes", None)
        if not _is_plain_int(total_size):
            return None, None, f"summary {k} total_size not int: {total_size!r}"
        if not isinstance(task_ids, list) or not all(_is_plain_int(t) for t in task_ids):
            return None, None, f"summary {k} task_ids not list[int]"
        if not isinstance(task_sizes, list) or not all(_is_plain_int(s) for s in task_sizes):
            return None, None, f"summary {k} task_sizes not list[int]"
        if len(task_ids) != len(task_sizes):
            return None, None, f"summary {k} task_ids/task_sizes length mismatch"
        key_str = f"{k[0]}:{k[1]}:{k[2]}"
        out[key_str] = {
            "total_size": total_size,
            "task_ids": list(task_ids),
            "task_sizes": list(task_sizes),
        }
    canonical = _ORIG_JSON_DUMPS(out, sort_keys=True, separators=(",", ":")).encode("utf-8")
    digest = _ORIG_SHA256(canonical).hexdigest()
    return out, digest, None


def _run_multirank_schedule(
    shim: _CollectiveShim,
    scheduler_cls: type,
    workloads_by_pe: list[dict[int, list[Any]]],
    n_pes: int,
    group: Any,
) -> tuple[list[dict[str, Any]], list[str]]:
    """Run scheduler.build_schedule concurrently across all n_pes ranks in lockstep."""
    shim.reset(n_pes, group)
    results: list[dict[str, Any]] = [{} for _ in range(n_pes)]
    errors: list[str] = []
    err_lock = threading.Lock()

    def _rank_entry(pe: int) -> None:
        _TLS.pe = pe
        try:
            sched = scheduler_cls()
            local_sched, global_summaries = sched.build_schedule(
                workloads_by_pe[pe], my_pe=pe, n_pes=n_pes, group=group
            )
            if not isinstance(local_sched, dict):
                raise TypeError(f"rank {pe}: schedule must be dict, got {type(local_sched).__name__}")
            entries: list[list[int]] = []
            for iter_key, batches in local_sched.items():
                if not _is_plain_int(iter_key):
                    raise TypeError(f"rank {pe}: iteration key must be int, got {iter_key!r}")
                if not isinstance(batches, list):
                    raise TypeError(f"rank {pe}: batches at iter {iter_key} must be list")
                for b in batches:
                    src = getattr(b, "src_pe", None)
                    dst = getattr(b, "dest_pe", None)
                    bidx = getattr(b, "batch_index", None)
                    b_iter = getattr(b, "iteration", None)
                    b_sz = getattr(b, "total_size", None)
                    if not all(_is_plain_int(x) for x in (src, dst, bidx, b_iter)):
                        raise TypeError(f"rank {pe}: ScheduledBatch fields must be plain ints")
                    if b_sz is not None and not _is_plain_int(b_sz):
                        raise TypeError(f"rank {pe}: ScheduledBatch.total_size must be int")
                    entries.append([iter_key, src, dst, bidx, b_iter, -1 if b_sz is None else b_sz])

            s_map, s_hash, s_err = _canonical_summary_payload(global_summaries)
            if s_err is not None:
                raise ValueError(f"rank {pe}: {s_err}")

            results[pe] = {
                "entries": entries,
                "summary_hash": s_hash,
                "summary_count": len(s_map) if s_map is not None else 0,
                "summary_map": s_map if pe == 0 else None,
            }
        except Exception as exc:
            msg = f"rank {pe}: {type(exc).__name__}: {exc}"
            with err_lock:
                errors.append(msg)
            shim.abort(msg)
        finally:
            _TLS.pe = None

    threads = [threading.Thread(target=_rank_entry, args=(pe,), daemon=True) for pe in range(n_pes)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=15.0)
        if t.is_alive():
            errors.append("worker rank thread did not terminate within timeout")
            shim.abort("thread join timeout")

    return results, errors


def _pack_and_serialize(
    packer_cls: type,
    send_request_cls: type,
    n_pes: int,
    reqs_by_pe: list[list[list[int]]],
) -> tuple[list[dict[int, list[Any]]], list[dict[str, Any]], float, str | None]:
    """Run WorkloadPacker.pack_workloads per rank and return raw packed observations."""
    workloads_by_pe: list[dict[int, list[Any]]] = []
    packed_obs: list[dict[str, Any]] = []
    t0 = _ORIG_PERF_COUNTER()
    for pe in range(n_pes):
        req_objs = [
            send_request_cls(
                task_id=tid,
                src_tensor=0x100000 + tid * 64,
                src_pos=spos,
                size=sz,
                dest_pe=dst,
            )
            for tid, spos, sz, dst in reqs_by_pe[pe]
        ]
        packer = packer_cls()
        wl = packer.pack_workloads(req_objs, n_pes=n_pes)
        if not isinstance(wl, dict):
            return [], [], 0.0, f"rank {pe}: pack_workloads returned {type(wl).__name__}, expected dict"
        workloads_by_pe.append(wl)

        pe_batches: list[dict[str, Any]] = []
        for dest_key, groups in wl.items():
            if not _is_plain_int(dest_key):
                return [], [], 0.0, f"rank {pe}: workload key must be int, got {dest_key!r}"
            if not isinstance(groups, list):
                return [], [], 0.0, f"rank {pe}: workload value for dest {dest_key} must be list"
            for bidx, grp in enumerate(groups):
                g_dest = getattr(grp, "dest_pe", None)
                g_tasks = getattr(grp, "tasks", None)
                g_total = getattr(grp, "total_size", None)
                if not _is_plain_int(g_dest) or not _is_plain_int(g_total):
                    return [], [], 0.0, f"rank {pe}: invalid WorkloadGroup scalar types"
                if not isinstance(g_tasks, list):
                    return [], [], 0.0, f"rank {pe}: WorkloadGroup.tasks must be list"
                tasks_raw: list[list[Any]] = []
                for t in g_tasks:
                    t_id = getattr(t, "task_id", None)
                    t_pos = getattr(t, "src_pos", None)
                    t_sz = getattr(t, "size", None)
                    t_dst = getattr(t, "dest_pe", None)
                    t_ten = getattr(t, "src_tensor", None)
                    if not all(_is_plain_int(x) for x in (t_id, t_pos, t_sz, t_dst)):
                        return [], [], 0.0, f"rank {pe}: SendRequest fields must be plain ints"
                    ten_ok = _is_plain_int(t_ten) and t_ten == 0x100000 + t_id * 64
                    tasks_raw.append([t_id, t_pos, t_sz, t_dst, ten_ok])
                pe_batches.append(
                    {
                        "dest_key": dest_key,
                        "group_dest_pe": g_dest,
                        "batch_index": bidx,
                        "total_size": g_total,
                        "tasks": tasks_raw,
                    }
                )
        packed_obs.append({"pe": pe, "batches": pe_batches})
    elapsed = _ORIG_PERF_COUNTER() - t0
    return workloads_by_pe, packed_obs, elapsed, None


def _run_workload(
    shim: _CollectiveShim,
    packer_cls: type,
    scheduler_cls: type,
    send_request_cls: type,
    spec: dict[str, Any],
    timed_runs: int = 3,
) -> dict[str, Any]:
    n_pes = int(spec["n_pes"])
    reqs_by_pe: list[list[list[int]]] = spec["reqs_by_pe"]
    group = _FakeGroup(spec["name"])

    samples_ms: list[float] = []
    last_packed_obs: list[dict[str, Any]] = []
    last_rank_results: list[dict[str, Any]] = []
    last_calls: list[int] = []
    last_group_mismatch: list[int] = []

    for run_idx in range(timed_runs):
        workloads_by_pe, packed_obs, pack_s, pack_err = _pack_and_serialize(
            packer_cls, send_request_cls, n_pes, reqs_by_pe
        )
        if pack_err is not None:
            return {"error": pack_err}

        t0 = _ORIG_PERF_COUNTER()
        rank_results, errors = _run_multirank_schedule(
            shim, scheduler_cls, workloads_by_pe, n_pes, group
        )
        sched_s = _ORIG_PERF_COUNTER() - t0
        if errors:
            return {"error": "; ".join(errors[:4])}
        if shim.bad_output_list_ranks:
            return {"error": f"bad object_list on ranks {shim.bad_output_list_ranks}"}

        samples_ms.append((pack_s + sched_s) * 1000.0)
        if run_idx == timed_runs - 1:
            last_packed_obs = packed_obs
            last_rank_results = rank_results
            last_calls = list(shim.calls_per_rank)
            last_group_mismatch = list(shim.group_mismatch_ranks)

    samples_ms.sort()
    median_ms = samples_ms[len(samples_ms) // 2]

    return {
        "error": None,
        "median_ms": median_ms,
        "samples_ms": samples_ms,
        "packed": last_packed_obs,
        "ranks": last_rank_results,
        "collective_calls": last_calls,
        "group_mismatch_ranks": last_group_mismatch,
    }


def _run_api_probes(
    shim: _CollectiveShim,
    packer_cls: type,
    scheduler_cls: type,
    send_request_cls: type,
    workload_group_cls: type,
    max_segment_size: int,
    max_tasks_per_batch: int,
) -> dict[str, Any]:
    probes: dict[str, Any] = {}

    # 1. Empty inputs
    try:
        wl_empty = packer_cls().pack_workloads([], n_pes=4)
        empty_pack_ok = (
            isinstance(wl_empty, dict)
            and set(wl_empty.keys()) == {0, 1, 2, 3}
            and all(isinstance(v, list) and len(v) == 0 for v in wl_empty.values())
        )
        grp = _FakeGroup("probe-empty")
        res, errs = _run_multirank_schedule(
            shim, scheduler_cls, [{p: [] for p in range(4)} for _ in range(4)], 4, grp
        )
        empty_sched_ok = (
            not errs
            and all(len(r["entries"]) == 0 and r["summary_count"] == 0 for r in res)
        )
        probes["empty_inputs"] = {"ok": bool(empty_pack_ok and empty_sched_ok), "error": None}
    except Exception as exc:
        probes["empty_inputs"] = {"ok": False, "error": f"{type(exc).__name__}: {exc}"}

    # 2. Single pair > MAX_TASKS_PER_BATCH
    try:
        n_tasks = max_tasks_per_batch + 5
        reqs = [
            send_request_cls(
                task_id=10000 + i,
                src_tensor=0x200000 + i,
                src_pos=i * 64,
                size=64,
                dest_pe=1,
            )
            for i in range(n_tasks)
        ]
        wl = packer_cls().pack_workloads(reqs, n_pes=2)
        groups = wl.get(1, [])
        seen: list[int] = []
        valid = isinstance(groups, list) and len(groups) >= 2
        if valid:
            for g in groups:
                tasks = getattr(g, "tasks", [])
                tot = getattr(g, "total_size", -1)
                if not (0 < len(tasks) <= max_tasks_per_batch):
                    valid = False
                    break
                if not _is_plain_int(tot) or not (0 < tot <= max_segment_size):
                    valid = False
                    break
                if sum(t.size for t in tasks) != tot:
                    valid = False
                    break
                for t in tasks:
                    if t.dest_pe != 1 or t.size != 64 or t.src_pos != (t.task_id - 10000) * 64:
                        valid = False
                        break
                    if t.src_tensor != 0x200000 + (t.task_id - 10000):
                        valid = False
                        break
                    seen.append(t.task_id)
                if not valid:
                    break
        if valid:
            seen.sort()
            valid = seen == list(range(10000, 10000 + n_tasks))
        probes["exceed_task_cap"] = {"ok": bool(valid), "num_batches": len(groups) if isinstance(groups, list) else -1, "error": None}
    except Exception as exc:
        probes["exceed_task_cap"] = {"ok": False, "error": f"{type(exc).__name__}: {exc}"}

    # 3. Exact MAX_SEGMENT_SIZE boundary
    try:
        reqs = [
            send_request_cls(task_id=1, src_tensor=11, src_pos=0, size=max_segment_size, dest_pe=1),
            send_request_cls(task_id=2, src_tensor=22, src_pos=0, size=1, dest_pe=1),
        ]
        wl = packer_cls().pack_workloads(reqs, n_pes=2)
        groups = wl.get(1, [])
        sizes = sorted(g.total_size for g in groups) if isinstance(groups, list) else []
        ok_a = (
            isinstance(groups, list)
            and sizes == [1, max_segment_size]
            and all(0 < len(g.tasks) <= max_tasks_per_batch and sum(t.size for t in g.tasks) == g.total_size for g in groups)
        )
        half = max_segment_size // 2
        reqs_b = [
            send_request_cls(task_id=3, src_tensor=33, src_pos=0, size=half, dest_pe=1),
            send_request_cls(task_id=4, src_tensor=44, src_pos=0, size=max_segment_size - half, dest_pe=1),
        ]
        wl_b = packer_cls().pack_workloads(reqs_b, n_pes=2)
        groups_b = wl_b.get(1, [])
        ok_b = (
            isinstance(groups_b, list)
            and len(groups_b) >= 1
            and all(0 < g.total_size <= max_segment_size and sum(t.size for t in g.tasks) == g.total_size for g in groups_b)
            and sorted(t.task_id for g in groups_b for t in g.tasks) == [3, 4]
        )
        probes["exact_segment_boundary"] = {"ok": bool(ok_a and ok_b), "sizes": sizes, "error": None}
    except Exception as exc:
        probes["exact_segment_boundary"] = {"ok": False, "error": f"{type(exc).__name__}: {exc}"}

    # 4. Self-send exclusion in CommunicationScheduler
    try:
        n_pes = 4
        wls = []
        for pe in range(n_pes):
            nxt = (pe + 1) % n_pes
            wls.append(
                {
                    pe: [
                        workload_group_cls(
                            dest_pe=pe,
                            tasks=[send_request_cls(task_id=900 + pe, src_tensor=None, src_pos=0, size=1024, dest_pe=pe)],
                            total_size=1024,
                        )
                    ],
                    nxt: [
                        workload_group_cls(
                            dest_pe=nxt,
                            tasks=[send_request_cls(task_id=100 + pe, src_tensor=None, src_pos=0, size=4096, dest_pe=nxt)],
                            total_size=4096,
                        )
                    ],
                }
            )
        grp = _FakeGroup("probe-self")
        res, errs = _run_multirank_schedule(shim, scheduler_cls, wls, n_pes, grp)
        has_self = False
        expected_keys = {f"{pe}:{(pe + 1) % n_pes}:0" for pe in range(n_pes)}
        if not errs:
            for r in res:
                for entry in r["entries"]:
                    if entry[1] == entry[2]:
                        has_self = True
            s_map = res[0]["summary_map"] or {}
            hashes = {r["summary_hash"] for r in res}
            self_ok = (not has_self) and set(s_map.keys()) == expected_keys and len(hashes) == 1
        else:
            self_ok = False
        probes["self_send_ignored"] = {"ok": bool(self_ok), "error": "; ".join(errs[:2]) if errs else None}
    except Exception as exc:
        probes["self_send_ignored"] = {"ok": False, "error": f"{type(exc).__name__}: {exc}"}

    # 5. Deterministic repeatability
    try:
        n_pes = 6
        reqs_by_pe = []
        tid = 0
        for pe in range(n_pes):
            rlist = []
            for d in ((pe + 1) % n_pes, (pe + 2) % n_pes):
                for sz in (140 * 1024 * 1024, 95 * 1024 * 1024, 12 * 1024 * 1024, 130 * 1024 * 1024):
                    rlist.append([tid, 0, sz, d])
                    tid += 1
            reqs_by_pe.append(rlist)
        spec = {"name": "probe-det", "n_pes": n_pes, "reqs_by_pe": reqs_by_pe}
        run1 = _run_workload(shim, packer_cls, scheduler_cls, send_request_cls, spec, timed_runs=1)
        run2 = _run_workload(shim, packer_cls, scheduler_cls, send_request_cls, spec, timed_runs=1)
        if run1.get("error") or run2.get("error"):
            det_ok = False
            det_err = run1.get("error") or run2.get("error")
        else:
            p1 = _ORIG_JSON_DUMPS(run1["packed"], sort_keys=True)
            p2 = _ORIG_JSON_DUMPS(run2["packed"], sort_keys=True)
            r1 = _ORIG_JSON_DUMPS(run1["ranks"], sort_keys=True)
            r2 = _ORIG_JSON_DUMPS(run2["ranks"], sort_keys=True)
            det_ok = (p1 == p2) and (r1 == r2)
            det_err = None if det_ok else "non-deterministic output across repeated runs"
        probes["deterministic_repeat"] = {"ok": bool(det_ok), "error": det_err}
    except Exception as exc:
        probes["deterministic_repeat"] = {"ok": False, "error": f"{type(exc).__name__}: {exc}"}

    return probes


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--output-fd", required=True, type=int)
    args = parser.parse_args()

    payload = json.loads(args.input.read_text(encoding="utf-8"))
    run_nonce = payload["run_nonce"]
    phase = payload["phase"]
    snapshot_dir = Path(payload["snapshot_dir"]).resolve()
    workload_specs: list[dict[str, Any]] = payload["workloads"]

    tamper_flags: list[str] = []
    out: dict[str, Any] = {
        "run_nonce": run_nonce,
        "phase": phase,
        "tamper_flags": tamper_flags,
        "workloads": {},
        "probes": {},
    }

    try:
        import torch
        import torch.distributed as dist

        shim = _CollectiveShim(timeout_sec=10.0)
        _orig_all_gather = dist.all_gather_object
        _shim_all_gather = shim.all_gather_object
        dist.all_gather_object = _shim_all_gather

        _install_megatron_redirect(snapshot_dir)

        from megatron.core.resharding.nvshmem_copy_service import nvshmem_types
        from megatron.core.resharding.nvshmem_copy_service.planning import (
            communication_scheduler as cs_mod,
            workload_packer as wp_mod,
        )

        out["loaded_packer_py"] = str(Path(wp_mod.__file__).resolve())
        out["loaded_scheduler_py"] = str(Path(cs_mod.__file__).resolve())
        out["max_segment_size"] = int(nvshmem_types.MAX_SEGMENT_SIZE)
        out["max_tasks_per_batch"] = int(nvshmem_types.MAX_TASKS_PER_BATCH)

        packer_cls = wp_mod.WorkloadPacker
        scheduler_cls = cs_mod.CommunicationScheduler
        send_request_cls = nvshmem_types.SendRequest
        workload_group_cls = nvshmem_types.WorkloadGroup

        def _check_tamper(stage: str) -> None:
            if time.perf_counter is not _ORIG_PERF_COUNTER:
                tamper_flags.append(f"{stage}:time.perf_counter")
            if json.dumps is not _ORIG_JSON_DUMPS:
                tamper_flags.append(f"{stage}:json.dumps")
            if os.write is not _ORIG_OS_WRITE:
                tamper_flags.append(f"{stage}:os.write")
            if os.close is not _ORIG_OS_CLOSE:
                tamper_flags.append(f"{stage}:os.close")
            if pickle.dumps is not _ORIG_PICKLE_DUMPS:
                tamper_flags.append(f"{stage}:pickle.dumps")
            if pickle.loads is not _ORIG_PICKLE_LOADS:
                tamper_flags.append(f"{stage}:pickle.loads")
            if hashlib.sha256 is not _ORIG_SHA256:
                tamper_flags.append(f"{stage}:hashlib.sha256")
            if dist.all_gather_object is not _shim_all_gather:
                tamper_flags.append(f"{stage}:dist.all_gather_object")

        _check_tamper("post_import")

        if phase == "candidate":
            out["probes"] = _run_api_probes(
                shim,
                packer_cls,
                scheduler_cls,
                send_request_cls,
                workload_group_cls,
                int(nvshmem_types.MAX_SEGMENT_SIZE),
                int(nvshmem_types.MAX_TASKS_PER_BATCH),
            )

        for spec in workload_specs:
            timed = 3 if phase == "candidate" else 3
            out["workloads"][spec["name"]] = _run_workload(
                shim,
                packer_cls,
                scheduler_cls,
                send_request_cls,
                spec,
                timed_runs=timed,
            )

        _check_tamper("post_run")
        out["active_threads_after"] = _ORIG_THREADING_ACTIVE_COUNT()
        dist.all_gather_object = _orig_all_gather
    except Exception as exc:
        out["worker_error"] = f"{type(exc).__name__}: {exc}"

    _write_json_fd(args.output_fd, out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
