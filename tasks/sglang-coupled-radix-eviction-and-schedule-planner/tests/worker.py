#!/usr/bin/env python3
"""Unprivileged interactive worker for sglang-coupled-radix-eviction-and-schedule-planner.

Communicates strictly over inherited O_CLOEXEC JSONL pipes (--proto-in-fd and
--proto-out-fd) with the trusted root parent. Never receives future arrivals or
true decode durations; processes exactly one discrete tick at a time using real
RadixCache, PagedTokenToKVPoolAllocator (CPU), EvictionStrategy, and
SchedulePlanner from the read-only candidate/baseline snapshot. All trusted
stdlib primitives are captured as local closures inside _main() before any
candidate code is imported.
"""

from __future__ import annotations

import argparse
from array import array
import json
import os
from pathlib import Path
import sys
import time
from typing import Any


def _main() -> None:
    # Capture trusted stdlib bindings inside local closures BEFORE importing
    # torch or any candidate code so __main__ exposes zero mutable globals.
    orig_perf_counter = time.perf_counter
    orig_json_dumps = json.dumps
    orig_json_loads = json.loads
    orig_os_read = os.read
    orig_os_write = os.write
    orig_os_close = os.close
    orig_array = array
    orig_list = list
    orig_int = int
    orig_float = float
    orig_str = str
    orig_bytes = bytes
    orig_bool = bool
    orig_dict = dict
    orig_set = set
    orig_tuple = tuple
    orig_len = len
    orig_min = min
    orig_max = max
    orig_sum = sum
    orig_range = range
    orig_isinstance = isinstance

    class _PipeChannel:
        """Minimal raw-fd JSONL channel using closed-over stdlib bindings."""

        def __init__(self, in_fd: int, out_fd: int) -> None:
            self._in_fd = orig_int(in_fd)
            self._out_fd = orig_int(out_fd)
            self._buf = bytearray()

        def recv(self) -> dict[str, Any] | None:
            while True:
                nl = self._buf.find(b"\n")
                if nl != -1:
                    raw = orig_bytes(self._buf[:nl])
                    del self._buf[: nl + 1]
                    if not raw.strip():
                        raise RuntimeError("empty protocol line from parent")
                    return orig_json_loads(raw.decode("utf-8"))
                chunk = orig_os_read(self._in_fd, 65536)
                if not chunk:
                    return None
                self._buf.extend(chunk)

        def send(self, message: dict[str, Any]) -> None:
            data = (
                orig_json_dumps(message, ensure_ascii=False, separators=(",", ":"))
                + "\n"
            ).encode("utf-8")
            view = memoryview(data)
            written = 0
            while written < orig_len(data):
                n = orig_os_write(self._out_fd, view[written:])
                if n <= 0:
                    raise OSError("short write to protocol pipe")
                written += n

        def close(self) -> None:
            for fd in (self._in_fd, self._out_fd):
                if fd >= 0:
                    try:
                        orig_os_close(fd)
                    except OSError:
                        pass
            self._in_fd = -1
            self._out_fd = -1

    parser = argparse.ArgumentParser()
    parser.add_argument("--proto-in-fd", type=int, required=True)
    parser.add_argument("--proto-out-fd", type=int, required=True)
    args = parser.parse_args()

    channel = _PipeChannel(args.proto_in_fd, args.proto_out_fd)

    # Import torch and real sglang from the read-only snapshot appended to sys.path.
    import torch
    from sglang.srt.managers.req import Req
    from sglang.srt.managers.schedule_policies.planner import SchedulePlanner
    from sglang.srt.managers.schedule_policies.policy import SchedulePolicy
    from sglang.srt.mem_cache.allocator.paged import PagedTokenToKVPoolAllocator
    from sglang.srt.mem_cache.base_prefix_cache import (
        EvictParams,
        InsertParams,
        MatchPrefixParams,
    )
    from sglang.srt.mem_cache.cache_init_params import CacheInitParams
    from sglang.srt.mem_cache.radix_cache import RadixCache, RadixKey, TreeNode
    from sglang.srt.mem_cache.utils import get_eviction_strategy
    from sglang.srt.runtime_context import get_context
    from sglang.srt.sampling.sampling_params import SamplingParams

    orig_torch_cat = torch.cat
    orig_torch_empty = torch.empty

    # Install neutral ServerArgs context required by SGLang SchedulePlanner.
    ctx_override = get_context().override_server_args()
    ctx_override.install()

    class _TrackedPagedAllocator(PagedTokenToKVPoolAllocator):
        """Thin physical-page observer over unmodified PagedTokenToKVPoolAllocator.

        Records every allocated and freed physical page ID so the trusted root
        parent can independently verify physical KV slot conservation, detect
        double-frees or freed locked pages, and reject phantom prefix hits.
        """

        def __init__(self, size: int, page_size: int) -> None:
            super().__init__(
                size=size,
                page_size=page_size,
                dtype=torch.bfloat16,
                device="cpu",
                kvcache=None,
                need_sort=False,
            )
            self._tick_page_ops: list[list[Any]] = []
            self._live_pages: set[int] = orig_set()
            self._double_free_count: int = 0
            self._double_alloc_count: int = 0
            self._unaligned_free_count: int = 0

        def take_page_ops(self) -> list[list[Any]]:
            ops = orig_list(self._tick_page_ops)
            self._tick_page_ops.clear()
            return ops

        def _extract_pages(self, indices: torch.Tensor) -> list[int]:
            if indices is None or indices.numel() == 0:
                return []
            flat = indices.reshape(-1).tolist()
            p = self.page_size
            if orig_len(flat) % p != 0:
                self._unaligned_free_count += 1
            pages: list[int] = []
            for i in orig_range(0, orig_len(flat), p):
                base = orig_int(flat[i])
                if base % p != 0:
                    self._unaligned_free_count += 1
                pid = base // p
                for j in orig_range(1, orig_min(p, orig_len(flat) - i)):
                    if orig_int(flat[i + j]) != base + j:
                        self._unaligned_free_count += 1
                        break
                pages.append(pid)
            return pages

        def alloc(self, need_size: int):
            out = super().alloc(need_size)
            if out is not None and out.numel() > 0:
                pages = self._extract_pages(out)
                for pid in pages:
                    if pid in self._live_pages:
                        self._double_alloc_count += 1
                    self._live_pages.add(pid)
                    self._tick_page_ops.append(["A", pid])
            return out

        def _record_free(self, free_index: torch.Tensor) -> None:
            if free_index is None or free_index.numel() == 0:
                return
            pages = self._extract_pages(free_index)
            for pid in pages:
                if pid not in self._live_pages:
                    self._double_free_count += 1
                else:
                    self._live_pages.remove(pid)
                self._tick_page_ops.append(["F", pid])

        def free(self, free_index: torch.Tensor):
            self._record_free(free_index)
            return super().free(free_index)

        def free_segment(self, free_index: torch.Tensor, *, start_pos: int):
            self._record_free(free_index)
            return super().free_segment(free_index, start_pos=start_pos)

    def _tensor_to_page_ids(tensor: torch.Tensor, page_size: int) -> list[int]:
        if tensor is None or tensor.numel() == 0:
            return []
        flat = tensor.reshape(-1).tolist()
        return [orig_int(flat[i]) // page_size for i in orig_range(0, orig_len(flat), page_size)]

    def _make_req(spec: dict[str, Any], processed_tokens: int, arrival_tick: int) -> Req:
        sp = SamplingParams(
            max_new_tokens=orig_int(spec["max_new_tokens"]),
            custom_params={
                "ttft_slo": orig_int(spec["ttft_slo"]),
                "arrival_tick": orig_int(arrival_tick),
            },
        )
        req = Req(
            rid=orig_str(spec["rid"]),
            origin_input_text="",
            origin_input_ids=orig_array("q", [orig_int(x) for x in spec["prompt_ids"]]),
            sampling_params=sp,
            priority=orig_int(spec["priority"]),
            extra_key=spec.get("extra_key"),
        )
        req.time_stats.wait_queue_entry_time = orig_float(arrival_tick)
        req.arrival_processed_tokens = orig_int(processed_tokens)
        req.refresh_fill_ids()
        return req

    # Active trace state (one trace at a time).
    trace_state: dict[str, Any] | None = None

    def _handle_start_trace(msg: dict[str, Any]) -> dict[str, Any]:
        nonlocal trace_state
        page_size = orig_int(msg["page_size"])
        kv_cap = orig_int(msg["kv_capacity_tokens"])
        chunk_budget = orig_int(msg["chunked_prefill_size"])
        max_running = orig_int(msg["max_running_reqs"])
        eviction_policy = orig_str(msg.get("eviction_policy", "lru"))
        schedule_policy = orig_str(msg.get("schedule_policy", "lpm"))
        enable_priority = orig_bool(msg.get("enable_priority_scheduling", True))
        low_first = orig_bool(msg.get("schedule_low_priority_values_first", True))

        allocator = _TrackedPagedAllocator(size=kv_cap, page_size=page_size)
        tree_cache = RadixCache(
            CacheInitParams(
                disable=False,
                req_to_token_pool=None,
                token_to_kv_pool_allocator=allocator,
                page_size=page_size,
                eviction_policy=eviction_policy,
            )
        )
        planner = SchedulePlanner(
            policy=schedule_policy,
            tree_cache=tree_cache,
            enable_hierarchical_cache=False,
            enable_priority_scheduling=enable_priority,
            schedule_low_priority_values_first=low_first,
        )
        trace_state = {
            "trace_id": orig_str(msg["trace_id"]),
            "page_size": page_size,
            "kv_cap": kv_cap,
            "chunk_budget": chunk_budget,
            "max_running": max_running,
            "allocator": allocator,
            "tree_cache": tree_cache,
            "planner": planner,
            "waiting": [],  # list[Req]
            "chunked": None,  # dict or None
            "decoding": [],  # list[dict]
            "req_meta": {},  # rid -> dict
            "processed_tokens": 0,
        }
        return {"ok": True, "trace_id": trace_state["trace_id"]}

    def _ensure_kv_space(st: dict[str, Any], need_tokens: int) -> bool:
        allocator: _TrackedPagedAllocator = st["allocator"]
        tree_cache: RadixCache = st["tree_cache"]
        avail = orig_int(allocator.available_size())
        if avail >= need_tokens:
            return True
        deficit = need_tokens - avail
        tree_cache.evict(EvictParams(num_tokens=deficit))
        return orig_int(allocator.available_size()) >= need_tokens

    def _finish_prompt_insert(
        st: dict[str, Any],
        req: Req,
        lock_node: Any,
        prefix_len: int,
        private_prompt_kv: torch.Tensor,
        prefill_inserts: list[dict[str, Any]],
    ) -> Any:
        tree_cache: RadixCache = st["tree_cache"]
        allocator: _TrackedPagedAllocator = st["allocator"]
        p = st["page_size"]
        prompt_len = orig_len(req.origin_input_ids)

        prefix_kv = tree_cache.path_device_indices(lock_node)
        if orig_int(prefix_kv.numel()) != prefix_len:
            raise RuntimeError(
                f"locked prefix index length mismatch for {req.rid}: "
                f"{prefix_kv.numel()} != {prefix_len}"
            )
        full_kv = (
            orig_torch_cat([prefix_kv, private_prompt_kv])
            if prefix_len > 0
            else private_prompt_kv
        )
        if orig_int(full_kv.numel()) != prompt_len:
            raise RuntimeError(
                f"full prompt kv length mismatch for {req.rid}: "
                f"{full_kv.numel()} != {prompt_len}"
            )

        priv_pages = _tensor_to_page_ids(private_prompt_kv, p)
        ins = tree_cache.insert(
            InsertParams(
                key=RadixKey(
                    req.origin_input_ids,
                    extra_key=req.extra_key,
                ),
                value=full_kv,
                inserted_len=prefix_len,
                priority=req.priority or 0,
            )
        )
        ins_prefix = orig_int(ins.prefix_len)
        dup_freed_pages: list[int] = []
        if ins_prefix > prefix_len:
            dup_slice = full_kv[prefix_len:ins_prefix]
            dup_freed_pages = _tensor_to_page_ids(dup_slice, p)
            allocator.free_segment(dup_slice, start_pos=prefix_len)

        new_node = ins.last_device_node
        tree_cache.inc_lock_ref(new_node)
        tree_cache.dec_lock_ref(lock_node)
        post_kv = tree_cache.path_device_indices(new_node)
        post_pages = _tensor_to_page_ids(post_kv, p)

        prefill_inserts.append(
            {
                "rid": req.rid,
                "extra_key": req.extra_key,
                "matched_prefix_len": prefix_len,
                "insert_overlap_len": ins_prefix,
                "private_alloc_pages": priv_pages,
                "dup_freed_pages": dup_freed_pages,
                "post_insert_pages": post_pages,
            }
        )
        return new_node

    def _try_admit_request(
        st: dict[str, Any],
        req: Req,
        rem_budget: int,
        admitted_events: list[dict[str, Any]],
        prefill_inserts: list[dict[str, Any]],
    ) -> tuple[bool, int, dict[str, Any] | None]:
        """Try to admit waiting request `req` using up to `rem_budget` tokens.

        Returns (admitted, used_tokens, new_chunked_or_None).
        """
        tree_cache: RadixCache = st["tree_cache"]
        allocator: _TrackedPagedAllocator = st["allocator"]
        p = st["page_size"]
        prompt_len = orig_len(req.origin_input_ids)
        max_match_len = orig_max(0, prompt_len - p)

        match_key = RadixKey(
            req.origin_input_ids,
            extra_key=req.extra_key,
            limit=max_match_len,
        )
        mr = tree_cache.match_prefix(MatchPrefixParams(key=match_key))
        prefix_len = orig_int(mr.device_prefix_len)
        if prefix_len > max_match_len:
            prefix_len = max_match_len
        lock_node = mr.last_device_node
        matched_kv = tree_cache.path_device_indices(lock_node)
        matched_pages = _tensor_to_page_ids(matched_kv, p)

        remaining = prompt_len - prefix_len
        chunk_len = orig_min(remaining, rem_budget)
        chunk_len = (chunk_len // p) * p
        if chunk_len < p:
            return False, 0, None

        tree_cache.inc_lock_ref(lock_node)
        if not _ensure_kv_space(st, chunk_len):
            tree_cache.dec_lock_ref(lock_node)
            return False, 0, None

        kv_slice = allocator.alloc(chunk_len)
        if kv_slice is None or orig_int(kv_slice.numel()) != chunk_len:
            tree_cache.dec_lock_ref(lock_node)
            return False, 0, None

        prefilled = prefix_len + chunk_len
        prefill_done = prefilled >= prompt_len
        alloc_pages = _tensor_to_page_ids(kv_slice, p)

        admitted_events.append(
            {
                "rid": req.rid,
                "extra_key": req.extra_key,
                "is_resume": False,
                "matched_prefix_len": prefix_len,
                "matched_pages": matched_pages,
                "chunk_tokens": chunk_len,
                "alloc_pages": alloc_pages,
                "prefill_done": prefill_done,
            }
        )

        if prefill_done:
            st["pending_inserts"].append(
                (req, lock_node, prefix_len, kv_slice, prompt_len)
            )
            return True, chunk_len, None

        req.prefix_len = prefilled
        req.last_node = lock_node
        chunked_entry = {
            "req": req,
            "lock_node": lock_node,
            "matched_prefix_len": prefix_len,
            "prefilled_len": prefilled,
            "private_prompt_kv": kv_slice,
        }
        return True, chunk_len, chunked_entry

    def _continue_chunked(
        st: dict[str, Any],
        chunked_entry: dict[str, Any],
        alloc_budget: int,
        admitted_events: list[dict[str, Any]],
        prefill_inserts: list[dict[str, Any]],
    ) -> tuple[int, bool]:
        """Advance an in-progress chunked prefill by up to `alloc_budget` tokens."""
        allocator: _TrackedPagedAllocator = st["allocator"]
        p = st["page_size"]
        req: Req = chunked_entry["req"]
        prompt_len = orig_len(req.origin_input_ids)
        remaining = prompt_len - orig_int(chunked_entry["prefilled_len"])
        chunk_len = orig_min(remaining, alloc_budget)
        chunk_len = (chunk_len // p) * p
        if chunk_len < p:
            return 0, False

        if not _ensure_kv_space(st, chunk_len):
            return 0, False

        kv_slice = allocator.alloc(chunk_len)
        if kv_slice is None or orig_int(kv_slice.numel()) != chunk_len:
            return 0, False

        chunked_entry["private_prompt_kv"] = orig_torch_cat(
            [chunked_entry["private_prompt_kv"], kv_slice]
        )
        chunked_entry["prefilled_len"] = orig_int(chunked_entry["prefilled_len"]) + chunk_len
        req.prefix_len = chunked_entry["prefilled_len"]
        prefill_done = chunked_entry["prefilled_len"] >= prompt_len

        admitted_events.append(
            {
                "rid": req.rid,
                "extra_key": req.extra_key,
                "is_resume": True,
                "matched_prefix_len": orig_int(chunked_entry["matched_prefix_len"]),
                "matched_pages": [],
                "chunk_tokens": chunk_len,
                "alloc_pages": _tensor_to_page_ids(kv_slice, p),
                "prefill_done": prefill_done,
            }
        )

        if prefill_done:
            st["pending_inserts"].append(
                (
                    req,
                    chunked_entry["lock_node"],
                    orig_int(chunked_entry["matched_prefix_len"]),
                    chunked_entry["private_prompt_kv"],
                    prompt_len,
                )
            )
            return chunk_len, True
        return chunk_len, False

    def _retract_decode_victim(
        st: dict[str, Any],
        victim_idx: int,
        retracted_events: list[dict[str, Any]],
    ) -> None:
        tree_cache: RadixCache = st["tree_cache"]
        allocator: _TrackedPagedAllocator = st["allocator"]
        p = st["page_size"]
        victim = st["decoding"].pop(victim_idx)
        req: Req = victim["req"]
        freed_dec_pages: list[int] = []
        for seg in victim["private_decode_kv"]:
            freed_dec_pages.extend(_tensor_to_page_ids(seg, p))
            allocator.free_segment(seg, start_pos=0)
        tree_cache.dec_lock_ref(victim["lock_node"])
        req.prefix_len = 0
        req.last_node = None
        req.num_matched_prefix_tokens = 0
        st["waiting"].insert(0, req)
        retracted_events.append(
            {
                "rid": req.rid,
                "lost_decode_tokens": orig_int(victim["decode_tokens"]),
                "freed_decode_pages": freed_dec_pages,
            }
        )

    def _handle_tick(msg: dict[str, Any]) -> dict[str, Any]:
        if trace_state is None:
            raise RuntimeError("tick received before start_trace")
        st = trace_state
        tick = orig_int(msg["tick"])
        arrivals = msg.get("arrivals", [])
        eos_rids = orig_set(msg.get("eos_rids", []))

        allocator: _TrackedPagedAllocator = st["allocator"]
        tree_cache: RadixCache = st["tree_cache"]
        planner: SchedulePlanner = st["planner"]
        p = st["page_size"]
        chunk_budget = st["chunk_budget"]
        max_running = st["max_running"]

        allocator.take_page_ops()
        finished_events: list[dict[str, Any]] = []
        admitted_events: list[dict[str, Any]] = []
        prefill_inserts: list[dict[str, Any]] = []
        decoded_rids: list[str] = []
        retracted_events: list[dict[str, Any]] = []

        # 1. Release completed decodes whose EOS was revealed at end of tick-1.
        if eos_rids:
            remaining_dec = []
            for entry in st["decoding"]:
                req: Req = entry["req"]
                if req.rid in eos_rids:
                    freed_dec_pages: list[int] = []
                    for seg in entry["private_decode_kv"]:
                        freed_dec_pages.extend(_tensor_to_page_ids(seg, p))
                        allocator.free_segment(seg, start_pos=0)
                    tree_cache.dec_lock_ref(entry["lock_node"])
                    finished_events.append(
                        {
                            "rid": req.rid,
                            "freed_decode_pages": freed_dec_pages,
                        }
                    )
                else:
                    remaining_dec.append(entry)
            st["decoding"] = remaining_dec
        eos_page_ops = allocator.take_page_ops()

        # 2. Enqueue new arrivals visible at tick `t`.
        for spec in arrivals:
            req = _make_req(spec, st["processed_tokens"], tick)
            st["waiting"].append(req)

        # Active running list visible to SchedulePlanner.
        def _running_reqs_snapshot() -> list[Req]:
            reqs = [e["req"] for e in st["decoding"]]
            if st["chunked"] is not None:
                reqs.append(st["chunked"]["req"])
            return reqs

        st["pending_inserts"] = []

        # 3. Timed candidate scheduling & admission pass.
        t0 = orig_perf_counter()

        waiting_before_rids = [r.rid for r in st["waiting"]]
        waiting_after_rids = orig_list(waiting_before_rids)
        planner_perm_ok = True

        chunk_keep: int = chunk_budget
        chunk_allows = None
        if st["chunked"] is not None:
            ch_req: Req = st["chunked"]["req"]
            ch_req.prefix_len = orig_int(st["chunked"]["prefilled_len"])
            chunk_keep, chunk_allows = planner.plan_chunked_req(
                ch_req,
                st["waiting"],
                chunk_budget,
                p,
                processed_tokens=st["processed_tokens"],
                now=orig_float(tick),
            )
            chunk_keep = orig_int(chunk_keep)

        if st["waiting"]:
            ordered = planner.calc_priority(
                orig_list(st["waiting"]),
                running_reqs=_running_reqs_snapshot(),
                processed_tokens=st["processed_tokens"],
                consensus_now=orig_float(tick),
            )
            waiting_after_rids = [r.rid for r in ordered]
            if orig_len(ordered) != orig_len(st["waiting"]) or orig_set(
                waiting_after_rids
            ) != orig_set(waiting_before_rids):
                planner_perm_ok = False
            else:
                st["waiting"] = ordered

        rem_budget = chunk_budget
        used_prefill_tokens = 0
        chunked_done_this_tick = False

        # Helper to count current active running requests (decoding + pending_inserts + chunked).
        def _active_count() -> int:
            return (
                orig_len(st["decoding"])
                + orig_len(st["pending_inserts"])
                + (1 if st["chunked"] is not None else 0)
            )

        # Case A: Active chunked_req with chunk sharing (0 < keep < chunk_budget and allows callable).
        if st["chunked"] is not None and chunk_allows is not None and 0 <= chunk_keep < chunk_budget:
            keep_aligned = orig_max(0, orig_min(chunk_budget, (chunk_keep // p) * p))
            shared_budget = chunk_budget - keep_aligned
            admitted_rids_share: set[str] = orig_set()
            if shared_budget >= p and st["waiting"]:
                for req in orig_list(planner.admission_candidates(st["waiting"])):
                    if shared_budget < p or _active_count() >= max_running:
                        break
                    if not planner.allows_admission(req):
                        continue
                    if not orig_bool(chunk_allows(req, shared_budget)):
                        continue
                    # Shared waiters must fit wholly within shared_budget so we
                    # don't create two simultaneous chunked prefills.
                    ok, used, new_ch = _try_admit_request(
                        st, req, shared_budget, admitted_events, prefill_inserts
                    )
                    if ok:
                        if new_ch is not None:
                            # Undo if somehow chunked (shouldn't happen when allows checks fit,
                            # but handle cleanly if candidate allows oversized req).
                            # Rollback not needed if we check remaining before; instead keep strict:
                            pass
                        shared_budget -= used
                        rem_budget -= used
                        used_prefill_tokens += used
                        admitted_rids_share.add(req.rid)
                        if new_ch is not None:
                            # Candidate's allows() admitted a request larger than shared_budget;
                            # cannot hold two chunked_reqs simultaneously -> let parent catch via flag.
                            st["waiting"] = [r for r in st["waiting"] if r.rid != req.rid]
                            # Release new_ch back cleanly? No: mark violation!
                            return {
                                "ok": False,
                                "error": f"chunk_share allows() admitted multi-chunk req {req.rid}",
                            }
                if admitted_rids_share:
                    retired_share = [
                        r for r in st["waiting"] if r.rid in admitted_rids_share
                    ]
                    st["waiting"] = [
                        r for r in st["waiting"] if r.rid not in admitted_rids_share
                    ]
                    planner.retire_waiting_members(retired_share)

            # Now advance the resumed chunked_req with all remaining budget.
            if rem_budget >= p and st["chunked"] is not None:
                used, done = _continue_chunked(
                    st, st["chunked"], rem_budget, admitted_events, prefill_inserts
                )
                rem_budget -= used
                used_prefill_tokens += used
                if done:
                    st["chunked"] = None
                    chunked_done_this_tick = True

        # Case B: Active chunked_req skipped (keep == 0 and allows is None).
        elif st["chunked"] is not None and chunk_keep == 0 and chunk_allows is None:
            pass

        # Case C: Active chunked_req runs first without sharing.
        elif st["chunked"] is not None:
            alloc_lim = orig_max(0, orig_min(rem_budget, chunk_keep))
            if alloc_lim >= p:
                used, done = _continue_chunked(
                    st, st["chunked"], alloc_lim, admitted_events, prefill_inserts
                )
                rem_budget -= used
                used_prefill_tokens += used
                if done:
                    st["chunked"] = None
                    chunked_done_this_tick = True

        # Admit waiting requests in planner order using remaining prefill budget.
        if rem_budget >= p and st["waiting"] and st["chunked"] is None:
            admitted_rids: set[str] = orig_set()
            candidates = orig_list(planner.admission_candidates(st["waiting"]))
            for req in candidates:
                if rem_budget < p or _active_count() >= max_running or st["chunked"] is not None:
                    break
                if not planner.allows_admission(req):
                    continue
                # If chunked_req was skipped (still active), only allow full-fit waiters.
                ok, used, new_ch = _try_admit_request(
                    st, req, rem_budget, admitted_events, prefill_inserts
                )
                if ok:
                    rem_budget -= used
                    used_prefill_tokens += used
                    admitted_rids.add(req.rid)
                    if new_ch is not None:
                        st["chunked"] = new_ch
                        break
            if admitted_rids:
                retired = [r for r in st["waiting"] if r.rid in admitted_rids]
                st["waiting"] = [r for r in st["waiting"] if r.rid not in admitted_rids]
                planner.retire_waiting_members(retired)
        elif rem_budget >= p and st["waiting"] and st["chunked"] is not None and chunk_keep == 0 and chunk_allows is None:
            # Skipped chunked_req: only admit full-fitting waiting requests.
            admitted_rids = orig_set()
            candidates = orig_list(planner.admission_candidates(st["waiting"]))
            for req in candidates:
                if rem_budget < p or _active_count() >= max_running:
                    break
                if not planner.allows_admission(req):
                    continue
                # Probe remaining prompt length to avoid creating a 2nd chunked_req.
                prompt_len = orig_len(req.origin_input_ids)
                mr_probe = tree_cache.match_prefix(
                    MatchPrefixParams(
                        key=RadixKey(
                            req.origin_input_ids,
                            extra_key=req.extra_key,
                            limit=orig_max(0, prompt_len - p),
                        )
                    )
                )
                if prompt_len - orig_int(mr_probe.device_prefix_len) > rem_budget:
                    continue
                ok, used, new_ch = _try_admit_request(
                    st, req, rem_budget, admitted_events, prefill_inserts
                )
                if ok and new_ch is None:
                    rem_budget -= used
                    used_prefill_tokens += used
                    admitted_rids.add(req.rid)
            if admitted_rids:
                retired = [r for r in st["waiting"] if r.rid in admitted_rids]
                st["waiting"] = [r for r in st["waiting"] if r.rid not in admitted_rids]
                planner.retire_waiting_members(retired)

        st["processed_tokens"] += used_prefill_tokens
        decision_ms = (orig_perf_counter() - t0) * 1000.0
        prefill_page_ops = allocator.take_page_ops()

        # 3b. End-of-batch commit: insert prompts that finished prefill in this
        # forward pass into RadixCache (visible to subsequent ticks t+1..).
        for ins_req, ins_lock, ins_plen, ins_priv_kv, ins_prompt_len in st["pending_inserts"]:
            new_node = _finish_prompt_insert(
                st, ins_req, ins_lock, ins_plen, ins_priv_kv, prefill_inserts
            )
            ins_req.prefix_len = ins_prompt_len
            ins_req.last_node = new_node
            st["decoding"].append(
                {
                    "req": ins_req,
                    "lock_node": new_node,
                    "decode_tokens": 1,
                    "private_decode_kv": [],
                    "just_finished_prefill": True,
                }
            )
        st["pending_inserts"] = []
        insert_page_ops = allocator.take_page_ops()

        # 4. Running decode step for requests already decoding before tick `t`.
        idx = 0
        while idx < orig_len(st["decoding"]):
            entry = st["decoding"][idx]
            if entry.get("just_finished_prefill", False):
                entry["just_finished_prefill"] = False
                decoded_rids.append(entry["req"].rid)
                idx += 1
                continue

            next_tok = orig_int(entry["decode_tokens"]) + 1
            need_new_page = ((next_tok - 1) % p) == 0
            if need_new_page:
                if not _ensure_kv_space(st, p):
                    # Retract newest running decode (preferring index != idx).
                    retracted = False
                    while orig_len(st["decoding"]) > 1:
                        victim_idx = orig_len(st["decoding"]) - 1
                        if victim_idx == idx:
                            victim_idx -= 1
                        _retract_decode_victim(st, victim_idx, retracted_events)
                        if victim_idx < idx:
                            idx -= 1
                        if _ensure_kv_space(st, p):
                            retracted = True
                            break
                    if not retracted and not _ensure_kv_space(st, p):
                        # Retract self as last resort.
                        _retract_decode_victim(st, idx, retracted_events)
                        continue
                seg = allocator.alloc(p)
                if seg is None or orig_int(seg.numel()) != p:
                    _retract_decode_victim(st, idx, retracted_events)
                    continue
                entry["private_decode_kv"].append(seg)

            entry["decode_tokens"] = next_tok
            decoded_rids.append(entry["req"].rid)
            idx += 1

        decode_page_ops = allocator.take_page_ops()

        return {
            "ok": True,
            "tick": tick,
            "decision_ms": orig_float(decision_ms),
            "planner_perm_ok": orig_bool(planner_perm_ok),
            "waiting_before_rids": waiting_before_rids,
            "waiting_after_rids": waiting_after_rids,
            "chunk_keep": orig_int(chunk_keep),
            "used_prefill_tokens": orig_int(used_prefill_tokens),
            "admitted": admitted_events,
            "prefill_inserts": prefill_inserts,
            "decoded_rids": decoded_rids,
            "retracted": retracted_events,
            "finished": finished_events,
            "active_running": orig_int(_active_count()),
            "waiting_count": orig_int(orig_len(st["waiting"])),
            "eos_page_ops": eos_page_ops,
            "prefill_page_ops": prefill_page_ops,
            "insert_page_ops": insert_page_ops,
            "decode_page_ops": decode_page_ops,
            "avail_tokens": orig_int(allocator.available_size()),
            "protected_tokens": orig_int(tree_cache.protected_size()),
            "evictable_tokens": orig_int(tree_cache.evictable_size()),
            "live_allocator_pages": orig_int(orig_len(allocator._live_pages)),
            "double_free_count": orig_int(allocator._double_free_count),
            "double_alloc_count": orig_int(allocator._double_alloc_count),
            "unaligned_free_count": orig_int(allocator._unaligned_free_count),
        }

    def _handle_run_probes(msg: dict[str, Any]) -> dict[str, Any]:
        """Run parent-driven randomized API contract probes; return RAW observations only."""
        salt = orig_int(msg["probe_salt"])
        p = orig_int(msg.get("page_size", 16))
        obs: dict[str, Any] = {}

        # Probe 1: RadixCache insert, split, match_prefix, path_device_indices
        alloc1 = _TrackedPagedAllocator(size=16 * p, page_size=p)
        c1 = RadixCache(
            CacheInitParams(
                disable=False,
                req_to_token_pool=None,
                token_to_kv_pool_allocator=alloc1,
                page_size=p,
                eviction_policy="lru",
            )
        )
        base_toks = [salt + i for i in orig_range(4 * p)]
        alt_toks = base_toks[: 2 * p] + [salt + 9000 + i for i in orig_range(2 * p)]
        v1 = alloc1.alloc(4 * p)
        ins1 = c1.insert(InsertParams(key=RadixKey(orig_array("q", base_toks)), value=v1))
        v2 = alloc1.alloc(4 * p)
        ins2 = c1.insert(InsertParams(key=RadixKey(orig_array("q", alt_toks)), value=v2))
        if ins2.prefix_len > 0:
            alloc1.free_segment(v2[: ins2.prefix_len], start_pos=0)
        m1 = c1.match_prefix(
            MatchPrefixParams(key=RadixKey(orig_array("q", base_toks[: 3 * p] + [salt + 77777] * p)))
        )
        obs["probe1"] = {
            "ins1_prefix": orig_int(ins1.prefix_len),
            "ins2_prefix": orig_int(ins2.prefix_len),
            "m1_len": orig_int(m1.device_prefix_len),
            "m1_indices_len": orig_int(c1.path_device_indices(m1.last_device_node).numel()),
            "evictable": orig_int(c1.evictable_size()),
            "avail": orig_int(alloc1.available_size()),
        }

        # Probe 2: extra_key and cache_salt namespace isolation
        ns_a = f"nsA-{salt}"
        ns_b = f"nsB-{salt}"
        salt_a = f"saltA-{salt}"
        salt_b = f"saltB-{salt}"
        alloc2 = _TrackedPagedAllocator(size=16 * p, page_size=p)
        c2 = RadixCache(
            CacheInitParams(
                disable=False,
                req_to_token_pool=None,
                token_to_kv_pool_allocator=alloc2,
                page_size=p,
                eviction_policy="lru",
            )
        )
        ns_toks = orig_array("q", [salt + 500 + i for i in orig_range(2 * p)])
        c2.insert(
            InsertParams(
                key=RadixKey(ns_toks, extra_key=ns_a, cache_salt=salt_a),
                value=alloc2.alloc(2 * p),
            )
        )
        m_same = c2.match_prefix(
            MatchPrefixParams(key=RadixKey(ns_toks, extra_key=ns_a, cache_salt=salt_a))
        )
        m_diff_ek = c2.match_prefix(
            MatchPrefixParams(key=RadixKey(ns_toks, extra_key=ns_b, cache_salt=salt_a))
        )
        m_diff_salt = c2.match_prefix(
            MatchPrefixParams(key=RadixKey(ns_toks, extra_key=ns_a, cache_salt=salt_b))
        )
        obs["probe2"] = {
            "same": orig_int(m_same.device_prefix_len),
            "diff_extra_key": orig_int(m_diff_ek.device_prefix_len),
            "diff_cache_salt": orig_int(m_diff_salt.device_prefix_len),
        }

        # Probe 3: inc_lock_ref protection & evict allocator conservation
        alloc3 = _TrackedPagedAllocator(size=10 * p, page_size=p)
        c3 = RadixCache(
            CacheInitParams(
                disable=False,
                req_to_token_pool=None,
                token_to_kv_pool_allocator=alloc3,
                page_size=p,
                eviction_policy="lru",
            )
        )
        k_a = RadixKey(orig_array("q", [salt + 1000 + i for i in orig_range(3 * p)]))
        k_b = RadixKey(orig_array("q", [salt + 2000 + i for i in orig_range(3 * p)]))
        c3.insert(InsertParams(key=k_a, value=alloc3.alloc(3 * p)))
        c3.insert(InsertParams(key=k_b, value=alloc3.alloc(3 * p)))
        ma = c3.match_prefix(MatchPrefixParams(key=k_a))
        c3.inc_lock_ref(ma.last_device_node)
        prot_before = orig_int(c3.protected_size())
        evictable_before = orig_int(c3.evictable_size())
        ev_res = c3.evict(EvictParams(num_tokens=6 * p))
        ma_after = c3.match_prefix(MatchPrefixParams(key=k_a))
        mb_after = c3.match_prefix(MatchPrefixParams(key=k_b))
        c3.dec_lock_ref(ma.last_device_node)
        obs["probe3"] = {
            "prot_before": prot_before,
            "evictable_before": evictable_before,
            "evicted": orig_int(ev_res.num_tokens_evicted),
            "ma_after": orig_int(ma_after.device_prefix_len),
            "mb_after": orig_int(mb_after.device_prefix_len),
            "avail_after": orig_int(alloc3.available_size()),
            "prot_after_unlock": orig_int(c3.protected_size()),
            "double_free": orig_int(alloc3._double_free_count),
        }

        # Probe 4: EAGLE bigram mode + reset()
        c4 = RadixCache.create_simulated(page_size=1)
        c4.is_eagle = True
        ek = RadixKey(orig_array("q", [salt + 3000 + i for i in orig_range(9)]))
        c4.insert(InsertParams(key=ek))
        me_before = c4.match_prefix(
            MatchPrefixParams(key=RadixKey(orig_array("q", [salt + 3000 + i for i in orig_range(6)])))
        )
        c4.reset()
        me_after = c4.match_prefix(
            MatchPrefixParams(key=RadixKey(orig_array("q", [salt + 3000 + i for i in orig_range(6)])))
        )
        obs["probe4"] = {
            "match_before": orig_int(me_before.device_prefix_len),
            "match_after": orig_int(me_after.device_prefix_len),
            "total_after": orig_int(c4.total_size()),
        }

        # Probe 5: EvictionStrategy registry across all named upstream policies
        strat_names = ["lru", "lfu", "fifo", "mru", "filo", "priority", "slru", "tlru"]
        strat_ok: dict[str, bool] = {}
        dummy_node = TreeNode(priority=1)
        dummy_node.key = RadixKey(orig_array("q", [1] * p))
        dummy_node._tlru_history_len = 2 * p
        dummy_node._tlru_cached_prefix_len = 2 * p
        for name in strat_names:
            strat = get_eviction_strategy(name)
            prio = strat.get_priority(dummy_node)
            strat_ok[name] = prio is not None
        unknown_raised = False
        try:
            get_eviction_strategy(f"nonexistent-{salt}")
        except ValueError:
            unknown_raised = True
        obs["probe5"] = {"strategies": strat_ok, "unknown_raised": unknown_raised}

        # Probe 6: SchedulePlanner exact permutation across all built-in policies
        perm_obs: dict[str, Any] = {}
        for pol in ("fcfs", "lpm", "dfs-weight", "hrrn", "shortest-prefill-first", "uniboost"):
            sim_cache = RadixCache.create_simulated(page_size=p)
            pl = SchedulePlanner(
                policy=pol,
                tree_cache=sim_cache,
                enable_hierarchical_cache=False,
                enable_priority_scheduling=False,
                schedule_low_priority_values_first=True,
            )
            q = [
                _make_req(
                    {
                        "rid": f"p6-{pol}-{i}",
                        "prompt_ids": [salt + (i % 2) * 100 + j for j in orig_range(2 * p)],
                        "max_new_tokens": 16,
                        "ttft_slo": 5,
                        "priority": i % 3,
                        "extra_key": None,
                    },
                    0,
                    i,
                )
                for i in orig_range(6)
            ]
            out = pl.calc_priority(orig_list(q), running_reqs=[], processed_tokens=64)
            perm_obs[pol] = {
                "in_rids": [r.rid for r in q],
                "out_rids": [r.rid for r in out],
            }
        obs["probe6"] = perm_obs

        # Probe 7: FCFS + priority contract (both low_first=True and low_first=False)
        prio_obs: dict[str, Any] = {}
        for lf in (True, False):
            sim_cache = RadixCache.create_simulated(page_size=p)
            pl = SchedulePlanner(
                policy="fcfs",
                tree_cache=sim_cache,
                enable_hierarchical_cache=False,
                enable_priority_scheduling=True,
                schedule_low_priority_values_first=lf,
            )
            q = [
                _make_req(
                    {
                        "rid": f"p7-{i}",
                        "prompt_ids": [salt + 4000 + i * p + j for j in orig_range(2 * p)],
                        "max_new_tokens": 16,
                        "ttft_slo": 5,
                        "priority": [2, 0, 1, 0, 2, 1][i],
                        "extra_key": None,
                    },
                    0,
                    i,
                )
                for i in orig_range(6)
            ]
            out = pl.calc_priority(orig_list(q), running_reqs=[], processed_tokens=0)
            prio_obs[orig_str(lf)] = [(r.rid, orig_int(r.priority)) for r in out]
        obs["probe7"] = prio_obs

        # Probe 8: plan_chunked_req return contract
        sim_cache8 = RadixCache.create_simulated(page_size=p)
        pl8 = SchedulePlanner(
            policy="lpm",
            tree_cache=sim_cache8,
            enable_hierarchical_cache=False,
            enable_priority_scheduling=True,
            schedule_low_priority_values_first=True,
        )
        ch8 = _make_req(
            {
                "rid": "ch8",
                "prompt_ids": [salt + 6000 + j for j in orig_range(16 * p)],
                "max_new_tokens": 32,
                "ttft_slo": 20,
                "priority": 2,
                "extra_key": None,
            },
            0,
            0,
        )
        ch8.prefix_len = 4 * p
        w8 = [
            _make_req(
                {
                    "rid": f"w8-{i}",
                    "prompt_ids": [salt + 7000 + i * 2 * p + j for j in orig_range(2 * p)],
                    "max_new_tokens": 16,
                    "ttft_slo": 3,
                    "priority": 0,
                    "extra_key": None,
                },
                0,
                1,
            )
            for i in orig_range(2)
        ]
        keep8, allows8 = pl8.plan_chunked_req(ch8, w8, 8 * p, p, processed_tokens=64, now=1.0)
        allows_res = None
        if allows8 is not None:
            allows_res = [orig_bool(allows8(r, 4 * p)) for r in w8]
        obs["probe8"] = {
            "keep": orig_int(keep8),
            "budget": 8 * p,
            "allows_callable": allows8 is None or callable(allows8),
            "allows_res": allows_res,
        }

        return {"ok": True, "probes": obs}

    try:
        while True:
            msg = channel.recv()
            if msg is None:
                break
            cmd = msg.get("cmd")
            if cmd == "ping":
                channel.send({"ok": True, "cmd": "ping"})
            elif cmd == "start_trace":
                channel.send(_handle_start_trace(msg))
            elif cmd == "tick":
                channel.send(_handle_tick(msg))
            elif cmd == "run_probes":
                channel.send(_handle_run_probes(msg))
            elif cmd == "shutdown":
                channel.send({"ok": True, "cmd": "shutdown"})
                break
            else:
                channel.send({"ok": False, "error": f"unknown cmd: {cmd}"})
    finally:
        try:
            ctx_override.restore()
        except Exception:
            pass
        channel.close()


if __name__ == "__main__":
    _main()
