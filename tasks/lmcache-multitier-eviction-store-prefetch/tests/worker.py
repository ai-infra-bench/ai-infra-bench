#!/usr/bin/env python3
"""Observation-only interactive unprivileged worker for lmcache-multitier-eviction-store-prefetch.

Runs inside an isolated unprivileged process (uid=65534, env -i, python3 -I) with
the read-only candidate snapshot appended to sys.path. Communicates strictly via
dedicated step-by-step JSONL pipe file descriptors (--proto-in-fd / --proto-out-fd)
with stdout redirected to stderr before candidate code is imported.

Never receives future requests, never computes scores or pass/fail verdicts, and
never writes files. Drives the candidate's real LMCache default policies:
- CreateEvictionPolicy(EvictionConfig(eviction_policy="LRU"))
- create_store_policy("default", [])
- create_prefetch_policy("default")
and returns raw policy decisions per step to the trusted root parent (grade.py).
"""

from __future__ import annotations

import argparse
import json
import os
import time
from typing import Any

import torch

from lmcache.lmcache_native import Bitmap
from lmcache.v1.distributed.api import (
    FULL_ATTENTION_WINDOW_CHUNKS,
    GroupedObjectKeys,
    MemoryLayoutDesc,
    ObjectKey,
)
from lmcache.v1.distributed.config import (
    EvictionConfig,
    L1ManagerConfig,
    L1MemoryManagerConfig,
)
from lmcache.v1.distributed.eviction_policy.factory import CreateEvictionPolicy
from lmcache.v1.distributed.eviction_policy.lru import LRUEvictionPolicy
from lmcache.v1.distributed.internal_api import EvictionAction, EvictionDestination
from lmcache.v1.distributed.l2_adapters.mock_l2_adapter import MockL2AdapterConfig
from lmcache.v1.distributed.storage_controllers.prefetch_policy import (
    PrefetchPlan,
    create_prefetch_policy,
)
from lmcache.v1.distributed.storage_controllers.store_policy import (
    create_store_policy,
)
from lmcache.v1.distributed.storage_controllers.utils import (
    Bitmap2D,
    L1ManagerDescriptor,
    L2AdapterDescriptor,
    MapState,
)

_CHUNK_BYTES = 16 * 1024 * 1024  # 16 MiB per KV chunk
_GIB = 1 << 30
_DUMMY_LAYOUT = MemoryLayoutDesc(shapes=[torch.Size([1, 1])], dtypes=[torch.float16])
_MODEL_NAME = "lmc-bench-model"
_KV_RANK = 0


def _make_key(hex_hash: str) -> ObjectKey:
    return ObjectKey(
        chunk_hash=bytes.fromhex(hex_hash),
        model_name=_MODEL_NAME,
        kv_rank=_KV_RANK,
    )


def _key_hex(key: ObjectKey) -> str:
    return key.chunk_hash.hex()


def _make_l1_desc(cap_chunks: int) -> L1ManagerDescriptor:
    size_bytes = max(4096, int(cap_chunks) * _CHUNK_BYTES)
    cfg = L1ManagerConfig(
        memory_config=L1MemoryManagerConfig(
            size_in_bytes=size_bytes,
            use_lazy=False,
            shm_name="",
        )
    )
    return L1ManagerDescriptor(index=0, config=cfg)


def _make_l2_descs(adapters_spec: list[dict[str, Any]]) -> dict[int, L2AdapterDescriptor]:
    descs: dict[int, L2AdapterDescriptor] = {}
    for spec in adapters_spec:
        idx = int(spec["index"])
        cap_chunks = max(1, int(spec["capacity"]))
        bw_gbps = float(spec["bandwidth_gbps"])
        max_size_gb = max(1e-3, (cap_chunks * _CHUNK_BYTES) / _GIB)
        cfg = MockL2AdapterConfig(max_size_gb=max_size_gb, mock_bandwidth_gb=bw_gbps)
        descs[idx] = L2AdapterDescriptor(index=idx, config=cfg)
    return descs


def _build_bitmap(length: int, flags: list[bool]) -> Bitmap:
    bm = Bitmap(length)
    for i, present in enumerate(flags):
        if present:
            bm.set(i)
    return bm


def _serialize_plan_map(plan_map: MapState) -> dict[str, list[int]]:
    out: dict[str, list[int]] = {}
    for idx, grid in plan_map.items():
        if len(grid) > 0:
            out[str(int(idx))] = [int(i) for i in grid[0].get_indices_list()]
    return out


class _TierSession:
    def __init__(self, msg: dict[str, Any]) -> None:
        self.trace_id = str(msg["trace_id"])
        self.c_l1 = int(msg["c_l1"])
        self.l1_desc = _make_l1_desc(self.c_l1)
        self.l1_descs = {0: self.l1_desc}
        self.l2_descs = _make_l2_descs(list(msg["adapters"]))
        self.l2_desc_list = [self.l2_descs[i] for i in sorted(self.l2_descs)]

        self.eviction_policy = CreateEvictionPolicy(
            EvictionConfig(eviction_policy="LRU")
        )
        self.eviction_policy.register_eviction_destination(EvictionDestination.DISCARD)
        self.store_policy = create_store_policy("default", [])
        self.prefetch_policy = create_prefetch_policy("default")

        self._step_locked_keys: set[ObjectKey] = set()
        self._last_miss_keys: list[ObjectKey] = []
        self._last_l2_planned: dict[int, list[ObjectKey]] = {}
        self._last_step_ms = 0.0

    def lookup_and_store(self, msg: dict[str, Any]) -> dict[str, Any]:
        step = int(msg["step"])
        key_hexes: list[str] = list(msg["keys"])
        l1_present: list[bool] = list(msg["l1_present"])
        l2_present_raw: dict[str, list[bool]] = dict(msg["l2_present"])

        keys = [_make_key(h) for h in key_hexes]
        n = len(keys)
        self._step_locked_keys = set(keys)

        t0 = time.perf_counter()

        l1_locked = MapState()
        if any(l1_present):
            l1_locked[0] = Bitmap2D([_build_bitmap(n, l1_present)])

        l2_locked = MapState()
        for idx_str, flags in l2_present_raw.items():
            if any(flags):
                l2_locked[int(idx_str)] = Bitmap2D([_build_bitmap(n, list(flags))])

        key_groups = [
            GroupedObjectKeys(
                keys=keys,
                object_group_id=0,
                layout_desc=_DUMMY_LAYOUT,
                sliding_window_size=FULL_ATTENTION_WINDOW_CHUNKS,
            )
        ]

        plan = self.prefetch_policy.plan_load(
            key_groups,
            l1_locked,
            l2_locked,
            self.l1_descs,
            self.l2_descs,
            "prefix",
        )
        if not isinstance(plan, PrefetchPlan):
            raise TypeError(f"plan_load returned {type(plan).__name__}, expected PrefetchPlan")

        l1_plan_ser = _serialize_plan_map(plan.l1_planned_keys)
        l2_plan_ser = _serialize_plan_map(plan.l2_planned_keys)

        l1_hit_indices: set[int] = set()
        for idxs in l1_plan_ser.values():
            l1_hit_indices.update(idxs)
        l1_hit_keys = [keys[i] for i in sorted(l1_hit_indices) if 0 <= i < n]

        l2_hit_indices: set[int] = set()
        l2_retain_flags: dict[str, list[Any]] = {}
        retained_l2_keys: list[ObjectKey] = []
        self._last_l2_planned = {}
        for idx_str, idxs in l2_plan_ser.items():
            ad_idx = int(idx_str)
            loaded = [keys[i] for i in idxs if 0 <= i < n]
            self._last_l2_planned[ad_idx] = loaded
            l2_hit_indices.update(idxs)
            ad_desc = self.l2_descs.get(ad_idx)
            if loaded and ad_desc is not None:
                flags = self.prefetch_policy.plan_l1_retention(
                    list(loaded), self.l1_desc, ad_desc
                )
                l2_retain_flags[idx_str] = list(flags) if isinstance(flags, list) else flags
                if isinstance(flags, list) and len(flags) == len(loaded):
                    for k, keep in zip(loaded, flags):
                        if keep is True:
                            retained_l2_keys.append(k)
            elif loaded:
                l2_retain_flags[idx_str] = []

        # Deduplicate while preserving order.
        miss_keys: list[ObjectKey] = []
        seen_miss: set[ObjectKey] = set()
        for i, k in enumerate(keys):
            if i not in l1_hit_indices and i not in l2_hit_indices and k not in seen_miss:
                seen_miss.add(k)
                miss_keys.append(k)
        self._last_miss_keys = miss_keys

        # Notify eviction policy of L1 accesses and newly created L1 keys.
        if l1_hit_keys:
            self.eviction_policy.on_keys_touched(l1_hit_keys)
        new_l1_keys = list(retained_l2_keys) + list(miss_keys)
        if new_l1_keys:
            self.eviction_policy.on_keys_created(new_l1_keys)

        # Ask store policy which L2 adapters should receive newly created miss keys.
        raw_targets = self.store_policy.select_store_targets(
            list(miss_keys), list(self.l2_desc_list)
        )
        t1 = time.perf_counter()
        self._last_step_ms = (t1 - t0) * 1000.0

        targets_ser: Any
        if isinstance(raw_targets, dict):
            targets_ser = {}
            for k, v in raw_targets.items():
                sk = str(k) if type(k) is int else f"__bad_key__:{k!r}"
                if isinstance(v, list):
                    targets_ser[sk] = [
                        _key_hex(item) if isinstance(item, ObjectKey) else f"__bad_item__:{item!r}"
                        for item in v
                    ]
                else:
                    targets_ser[sk] = None
        else:
            targets_ser = None

        return {
            "event": "lookup_done",
            "step": step,
            "l1_planned": l1_plan_ser,
            "l2_planned": l2_plan_ser,
            "l1_retain_flags": l2_retain_flags,
            "store_targets": targets_ser,
        }

    def post_store_and_evict(self, msg: dict[str, Any]) -> dict[str, Any]:
        step = int(msg["step"])
        stored_raw: dict[str, list[str]] = dict(msg["stored_by_adapter"])
        l1_used = int(msg["l1_used"])
        l1_cap = int(msg["l1_capacity"])

        t0 = time.perf_counter()
        deletions_set: set[ObjectKey] = set()
        deletions_list: list[ObjectKey] = []
        bad_deletion = False
        for idx_str, hex_list in stored_raw.items():
            ad_idx = int(idx_str)
            stored_keys = [_make_key(h) for h in hex_list]
            if not stored_keys:
                continue
            dels = self.store_policy.select_l1_deletions(
                stored_keys, self.l2_descs[ad_idx]
            )
            if not isinstance(dels, list):
                bad_deletion = True
                continue
            for item in dels:
                if not isinstance(item, ObjectKey):
                    bad_deletion = True
                    continue
                if item not in deletions_set:
                    deletions_set.add(item)
                    deletions_list.append(item)

        # Evict via L1 EvictionPolicy if projected L1 occupancy exceeds capacity.
        evict_keys: list[str] = []
        evict_dests: list[str] = []
        evict_seen: set[ObjectKey] = set()
        projected = l1_used - len(deletions_set)

        if projected > l1_cap:
            def _eligible(k: ObjectKey) -> bool:
                return (
                    k not in self._step_locked_keys
                    and k not in deletions_set
                    and k not in evict_seen
                )

            for _ in range(8):
                needed = projected - len(evict_seen) - l1_cap
                if needed <= 0:
                    break
                cur_tracked = max(1, projected - len(evict_seen))
                ratio = min(1.0, needed / cur_tracked)
                actions = self.eviction_policy.get_eviction_actions(
                    ratio, key_eligible_filter=_eligible
                )
                if not isinstance(actions, list) or not actions:
                    break
                progressed = False
                for act in actions:
                    if not isinstance(act, EvictionAction):
                        evict_dests.append(f"__bad_action__:{type(act).__name__}")
                        continue
                    dest_val = (
                        act.destination.name
                        if isinstance(act.destination, EvictionDestination)
                        else f"__bad_dest__:{act.destination!r}"
                    )
                    if not isinstance(act.keys, list):
                        evict_dests.append("__bad_keys__")
                        continue
                    for k in act.keys:
                        if not isinstance(k, ObjectKey):
                            evict_keys.append(f"__bad_key__:{k!r}")
                            evict_dests.append(dest_val)
                            continue
                        if k not in evict_seen:
                            evict_seen.add(k)
                            evict_keys.append(_key_hex(k))
                            evict_dests.append(dest_val)
                            progressed = True
                if not progressed:
                    break

        t1 = time.perf_counter()
        step_ms = self._last_step_ms + (t1 - t0) * 1000.0
        self._step_locked_keys = set()

        return {
            "event": "evict_done",
            "step": step,
            "step_ms": float(step_ms),
            "bad_deletion": bad_deletion,
            "l1_deletions": [_key_hex(k) for k in deletions_list],
            "evict_keys": evict_keys,
            "evict_dests": evict_dests,
        }

    def ack_removed(self, msg: dict[str, Any]) -> dict[str, Any]:
        removed_hexes: list[str] = list(msg.get("removed_l1", []))
        if removed_hexes:
            self.eviction_policy.on_keys_removed([_make_key(h) for h in removed_hexes])
        return {"event": "ack_done"}


def _run_contract_probes(probe_cfg: dict[str, Any]) -> dict[str, Any]:
    """Run policy-agnostic API contract probes and return raw observations."""
    salt = int(probe_cfg["salt"])
    mk = lambda i: ObjectKey(
        chunk_hash=((salt * 1009 + i) & 0xFFFFFFFF).to_bytes(4, "big"),
        model_name=_MODEL_NAME,
        kv_rank=0,
    )
    out: dict[str, Any] = {}

    # 1. LRUEvictionPolicy probes
    ev = CreateEvictionPolicy(EvictionConfig(eviction_policy="LRU"))
    out["ev_is_lru_or_subclass"] = isinstance(ev, LRUEvictionPolicy)
    ev.register_eviction_destination(EvictionDestination.DISCARD)
    ev.on_keys_created([])
    ev.on_keys_touched([])
    ev.on_keys_removed([])
    out["ev_empty_actions"] = ev.get_eviction_actions(0.5) == []

    keys = [mk(i) for i in range(6)]
    ev.on_keys_created(keys)
    out["ev_ratio_zero_empty"] = ev.get_eviction_actions(0.0) == []
    out["ev_tracked_after_create"] = (
        int(ev.get_num_tracked_keys()) if hasattr(ev, "get_num_tracked_keys") else -1
    )

    locked = set(keys[:4])
    filtered_actions = ev.get_eviction_actions(
        0.5, key_eligible_filter=lambda k: k not in locked
    )
    filtered_keys: list[ObjectKey] = []
    valid_dest = True
    for act in filtered_actions:
        if not isinstance(act, EvictionAction) or not isinstance(
            act.destination, EvictionDestination
        ):
            valid_dest = False
            continue
        filtered_keys.extend(act.keys)
    out["ev_valid_action_types"] = valid_dest
    out["ev_filter_respected"] = all(k not in locked for k in filtered_keys)
    out["ev_keys_subset_tracked"] = all(k in keys for k in filtered_keys)

    ev.on_keys_removed(keys[:2])
    out["ev_tracked_after_remove"] = (
        int(ev.get_num_tracked_keys()) if hasattr(ev, "get_num_tracked_keys") else -1
    )

    # capture()/restore() contract probe
    cap_ok = False
    cap_err = ""
    try:
        state = ev.capture()
        if not isinstance(state, dict):
            cap_err = f"capture returned {type(state).__name__}, expected dict/Mapping"
        else:
            json.dumps(state)
            ev2 = CreateEvictionPolicy(EvictionConfig(eviction_policy="LRU"))
            ev2.register_eviction_destination(EvictionDestination.DISCARD)
            ev2.restore(state)
            if state:
                c1 = ev.get_num_tracked_keys()
                c2 = ev2.get_num_tracked_keys()
                if c1 != c2:
                    cap_err = f"restore count mismatch: {c2} != {c1}"
                else:
                    cand1 = ev.get_eviction_candidates(c1)
                    cand2 = ev2.get_eviction_candidates(c2)
                    if cand1 != cand2:
                        cap_err = "restore ordering mismatch"
                    else:
                        cap_ok = True
            else:
                cap_ok = True
    except Exception as exc:
        cap_err = f"{type(exc).__name__}: {exc}"
    out["ev_capture_restore_ok"] = cap_ok
    out["ev_capture_restore_err"] = cap_err

    # 2. DefaultStorePolicy probes
    sp = create_store_policy("default", [])
    adapters = list(_make_l2_descs([
        {"index": 0, "capacity": 16, "bandwidth_gbps": 40.0},
        {"index": 1, "capacity": 64, "bandwidth_gbps": 8.0},
    ]).values())
    sp_keys = [mk(100 + i) for i in range(4)]
    orig_len = len(sp_keys)
    empty_ad_res = sp.select_store_targets(sp_keys, [])
    empty_k_res = sp.select_store_targets([], adapters)
    t_res = sp.select_store_targets(sp_keys, adapters)
    valid_ad_idxs = {ad.index for ad in adapters}
    sp_key_set = set(sp_keys)
    sp_targets_ok = (
        isinstance(empty_ad_res, dict)
        and empty_ad_res == {}
        and isinstance(empty_k_res, dict)
        and all(k in valid_ad_idxs and v == [] for k, v in empty_k_res.items())
        and isinstance(t_res, dict)
        and all(
            k in valid_ad_idxs
            and isinstance(v, list)
            and all(isinstance(x, ObjectKey) and x in sp_key_set for x in v)
            for k, v in t_res.items()
        )
    )
    if sp_targets_ok:
        for v in t_res.values():
            v.append(mk(9999))
        sp_targets_ok = len(sp_keys) == orig_len
    d_empty = sp.select_l1_deletions([], adapters[0])
    d_res = sp.select_l1_deletions(sp_keys, adapters[0])
    sp_del_ok = (
        isinstance(d_empty, list)
        and d_empty == []
        and isinstance(d_res, list)
        and all(isinstance(x, ObjectKey) and x in sp_key_set for x in d_res)
    )
    out["sp_targets_ok"] = sp_targets_ok
    out["sp_deletions_ok"] = sp_del_ok

    # 3. DefaultPrefetchPolicy probes
    pp = create_prefetch_policy("default")
    l1_desc = _make_l1_desc(16)
    l2_descs = {ad.index: ad for ad in adapters}
    empty_plan = pp.plan_load([], MapState(), MapState(), {0: l1_desc}, l2_descs, "prefix")
    pp_empty_ok = (
        isinstance(empty_plan, PrefetchPlan)
        and len(list(empty_plan.l1_planned_keys.items())) == 0
        and len(list(empty_plan.l2_planned_keys.items())) == 0
    )

    pkeys = [mk(200 + i) for i in range(4)]
    kg = [
        GroupedObjectKeys(
            keys=pkeys,
            object_group_id=0,
            layout_desc=_DUMMY_LAYOUT,
            sliding_window_size=FULL_ATTENTION_WINDOW_CHUNKS,
        )
    ]
    l1_s = MapState()
    l1_s[0] = Bitmap2D([_build_bitmap(4, [True, False, True, False])])
    l2_s = MapState()
    l2_s[0] = Bitmap2D([_build_bitmap(4, [False, True, True, False])])
    l2_s[1] = Bitmap2D([_build_bitmap(4, [True, True, False, True])])

    prefix_plan = pp.plan_load(kg, l1_s, l2_s, {0: l1_desc}, l2_descs, "prefix")
    full_plan = pp.plan_load(kg, l1_s, l2_s, {0: l1_desc}, l2_descs, "full")
    wc_plan = pp.plan_load(kg, l1_s, l2_s, {0: l1_desc}, l2_descs, "whole_chunk")

    def _plan_legal(pl: Any, mode: str) -> bool:
        if not isinstance(pl, PrefetchPlan):
            return False
        seen: set[int] = set()
        l1_m = _serialize_plan_map(pl.l1_planned_keys)
        l2_m = _serialize_plan_map(pl.l2_planned_keys)
        for idx_s, idxs in l1_m.items():
            if idx_s != "0":
                return False
            for i in idxs:
                if i not in (0, 2) or i in seen:
                    return False
                seen.add(i)
        for idx_s, idxs in l2_m.items():
            ad_i = int(idx_s)
            allowed = {1, 2} if ad_i == 0 else ({0, 1, 3} if ad_i == 1 else set())
            for i in idxs:
                if i not in allowed or i in seen:
                    return False
                seen.add(i)
        if mode == "prefix":
            # Contiguous prefix from index 0 only.
            if seen and sorted(seen) != list(range(len(seen))):
                return False
        return True

    pp_plans_ok = (
        _plan_legal(prefix_plan, "prefix")
        and _plan_legal(full_plan, "full")
        and _plan_legal(wc_plan, "whole_chunk")
    )

    ret_empty = pp.plan_l1_retention([], l1_desc, adapters[0])
    ret_nonempty = pp.plan_l1_retention(pkeys, l1_desc, adapters[0])
    pp_ret_ok = (
        isinstance(ret_empty, list)
        and len(ret_empty) == 0
        and isinstance(ret_nonempty, list)
        and len(ret_nonempty) == len(pkeys)
        and all(type(flag) is bool for flag in ret_nonempty)
    )
    out["pp_empty_ok"] = pp_empty_ok
    out["pp_plans_ok"] = pp_plans_ok
    out["pp_retention_ok"] = pp_ret_ok
    return out


def _send_jsonl(fd: int, obj: dict[str, Any]) -> None:
    data = (json.dumps(obj, ensure_ascii=False, separators=(",", ":")) + "\n").encode(
        "utf-8"
    )
    view = memoryview(data)
    written = 0
    while written < len(data):
        n = os.write(fd, view[written:])
        if n <= 0:
            raise BrokenPipeError("protocol output fd closed")
        written += n


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--proto-in-fd", required=True, type=int)
    parser.add_argument("--proto-out-fd", required=True, type=int)
    args = parser.parse_args()

    in_stream = os.fdopen(args.proto_in_fd, "rb")
    out_fd = args.proto_out_fd

    # Signal readiness only after candidate imports succeed.
    _send_jsonl(out_fd, {"event": "ready"})

    session: _TierSession | None = None
    while True:
        raw_line = in_stream.readline()
        if not raw_line:
            break
        msg = json.loads(raw_line.decode("utf-8"))
        op = msg.get("op")
        if op == "start_trace":
            session = _TierSession(msg)
            _send_jsonl(out_fd, {"event": "trace_started", "trace_id": session.trace_id})
        elif op == "lookup_and_store":
            if session is None:
                raise RuntimeError("lookup_and_store received with no active trace")
            _send_jsonl(out_fd, session.lookup_and_store(msg))
        elif op == "post_store_and_evict":
            if session is None:
                raise RuntimeError("post_store_and_evict received with no active trace")
            _send_jsonl(out_fd, session.post_store_and_evict(msg))
        elif op == "ack_removed":
            if session is None:
                raise RuntimeError("ack_removed received with no active trace")
            _send_jsonl(out_fd, session.ack_removed(msg))
        elif op == "end_trace":
            session = None
            _send_jsonl(out_fd, {"event": "trace_ended"})
        elif op == "run_probes":
            probes = _run_contract_probes(dict(msg["probe_cfg"]))
            _send_jsonl(out_fd, {"event": "probes_done", "probes": probes})
        elif op == "shutdown":
            _send_jsonl(out_fd, {"event": "bye"})
            break
        else:
            raise RuntimeError(f"unknown protocol op: {op!r}")

    try:
        in_stream.close()
    except OSError:
        pass
    try:
        os.close(out_fd)
    except OSError:
        pass
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
