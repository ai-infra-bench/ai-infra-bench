#!/usr/bin/env python3
"""Trusted root-parent Mode A Roofline verifier for vllm-prefix-cache-eviction-and-scheduling.

Never imports candidate vLLM code. Snapshots /workspace/vllm/vllm (and clean baseline
/opt/vllm-orig/vllm) into root-owned read-only directories via O_NOFOLLOW strict copy,
drives worker.py in an unprivileged isolated process (uid=65534) via an interactive
step-by-step JSONL pipe protocol (zero future arrivals exposed, zero input/output files
on disk, candidate stdout redirected to stderr before import), verifies causal KV-cache
hit residency against an authoritative physical block-slot table plus all BlockPool,
KVCacheEvent, work-conservation, fairness, determinism, and probe Hard Gates inside
this trusted process, computes exact offline clairvoyant Belady's MIN roofline ceilings
(with burst-window coalescing for trace 4), and publishes an atomic mode-0644
continuous [0, 1] reward with per-trace rubric.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict, deque
import json
import math
import os
from pathlib import Path
import random
import secrets
import statistics
import sys
import tempfile
import time
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))
import float_reward
import interactive_session
import verifier_lib

TOKEN_PRIME = 29989
_DECODE_TOK_MIN = 30100
_DECODE_TOK_MAX = 32000  # exclusive; matches tiny-opt vocab_size=32000


def _make_token_bijection() -> tuple[int, int]:
    a = secrets.randbelow(TOKEN_PRIME - 1) + 1
    b = secrets.randbelow(TOKEN_PRIME)
    return a, b


def _remap_tokens(tokens: list[int], a: int, b: int) -> list[int]:
    return [100 + ((t * a + b) % TOKEN_PRIME) for t in tokens]


def _make_block_tokens(tag: int, block_idx: int, block_size: int) -> list[int]:
    base = (tag * 131 + block_idx * 17) % 28000
    return [base + (j % 16) for j in range(block_size)]


def _make_prefix(tag: int, num_blocks: int, block_size: int) -> list[int]:
    toks: list[int] = []
    for b in range(num_blocks):
        toks.extend(_make_block_tokens(tag, b, block_size))
    return toks


def _make_unique_suffix(
    req_idx: int, num_blocks: int, tail_tokens: int, block_size: int
) -> list[int]:
    toks: list[int] = []
    tag = 100000 + req_idx * 7
    for b in range(num_blocks):
        toks.extend(_make_block_tokens(tag, b, block_size))
    toks.extend([28500 + ((req_idx * 31 + j) % 900) for j in range(tail_tokens)])
    return toks


def build_hidden_traces(a: int, b: int) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Construct warmup trace and 5 deterministic adversarial multi-tenant traces."""
    B = 16

    # Tiny warmup trace (excluded from scoring, eliminates one-time JIT/import noise)
    warmup_prefix = _make_prefix(1, 4, B)
    warmup_reqs = [
        {
            "req_id": f"w_{i}",
            "arrival_step": i * 2,
            "prompt_token_ids": _remap_tokens(
                list(warmup_prefix) + _make_unique_suffix(9000 + i, 0, 4, B), a, b
            ),
            "max_tokens": 2,
        }
        for i in range(6)
    ]
    warmup_trace = {
        "name": "_warmup",
        "block_size": B,
        "num_gpu_blocks": 24,
        "max_num_seqs": 4,
        "max_num_batched_tokens": 256,
        "requests": warmup_reqs,
    }

    traces: list[dict[str, Any]] = []

    # 1. zipf_sysprompt_rag_scan
    rng1 = random.Random(202601)
    sys_prompts = [_make_prefix(10 + i, 16 + (i % 3), B) for i in range(8)]
    zipf_weights = [1.0 / ((i + 1) ** 1.50) for i in range(8)]
    reqs1: list[dict[str, Any]] = []
    step = 0
    for idx in range(200):
        if rng1.random() < 0.52:
            scan_blocks = rng1.randint(7, 10)
            toks = _make_unique_suffix(idx, scan_blocks, 4, B)
        else:
            p_idx = rng1.choices(range(8), weights=zipf_weights, k=1)[0]
            toks = list(sys_prompts[p_idx]) + _make_unique_suffix(idx, 0, 4, B)
        reqs1.append(
            {
                "req_id": f"t1_{idx:03d}",
                "arrival_step": step,
                "prompt_token_ids": _remap_tokens(toks, a, b),
                "max_tokens": 2,
            }
        )
        step += 2
    traces.append(
        {
            "name": "zipf_sysprompt_rag_scan",
            "block_size": B,
            "num_gpu_blocks": 66,
            "max_num_seqs": 4,
            "max_num_batched_tokens": 512,
            "requests": reqs1,
        }
    )

    # 2. agent_branching_tree_replay
    rng2 = random.Random(202602)
    roots = [_make_prefix(200 + r, 8, B) for r in range(2)]
    branches = [
        roots[r] + _make_prefix(220 + r * 10 + br, 10, B)
        for r in range(2)
        for br in range(3)
    ]
    branch_weights = [1.0 / ((i + 1) ** 0.90) for i in range(6)]
    reqs2: list[dict[str, Any]] = []
    step = 0
    for idx in range(180):
        b_idx = rng2.choices(range(6), weights=branch_weights, k=1)[0]
        leaf_blocks = rng2.randint(6, 8)
        toks = list(branches[b_idx]) + _make_unique_suffix(idx + 500, leaf_blocks, 4, B)
        reqs2.append(
            {
                "req_id": f"t2_{idx:03d}",
                "arrival_step": step,
                "prompt_token_ids": _remap_tokens(toks, a, b),
                "max_tokens": 2,
            }
        )
        step += 2
    traces.append(
        {
            "name": "agent_branching_tree_replay",
            "block_size": B,
            "num_gpu_blocks": 72,
            "max_num_seqs": 4,
            "max_num_batched_tokens": 512,
            "requests": reqs2,
        }
    )

    # 3. phase_shift_hotset_churn
    rng3 = random.Random(202603)
    phases = [
        [_make_prefix(300 + ph * 20 + k, 16, B) for k in range(4)] for ph in range(3)
    ]
    reqs3: list[dict[str, Any]] = []
    step = 0
    for idx in range(240):
        ph = 0 if idx < 80 else (1 if idx < 160 else 2)
        if rng3.random() < 0.48:
            toks = _make_unique_suffix(idx + 1000, rng3.randint(7, 10), 4, B)
        else:
            k = rng3.randrange(4)
            toks = list(phases[ph][k]) + _make_unique_suffix(idx + 1000, 0, 4, B)
        reqs3.append(
            {
                "req_id": f"t3_{idx:03d}",
                "arrival_step": step,
                "prompt_token_ids": _remap_tokens(toks, a, b),
                "max_tokens": 2,
            }
        )
        step += 2
    traces.append(
        {
            "name": "phase_shift_hotset_churn",
            "block_size": B,
            "num_gpu_blocks": 78,
            "max_num_seqs": 4,
            "max_num_batched_tokens": 512,
            "requests": reqs3,
        }
    )

    # 4. bursty_prefix_coalescing_queue
    rng4 = random.Random(202604)
    tenants = [_make_prefix(400 + t, 12, B) for t in range(5)]
    reqs4: list[dict[str, Any]] = []
    idx = 0
    for burst in range(7):
        arrival = burst * 36
        for rep in range(3):
            for t in range(5):
                tid = (t + burst) % 5
                jitter = 0 if rep < 2 else (t % 2)
                toks = list(tenants[tid]) + _make_unique_suffix(idx + 2000, 1, 4, B)
                reqs4.append(
                    {
                        "req_id": f"t4_{idx:03d}",
                        "arrival_step": arrival + jitter,
                        "prompt_token_ids": _remap_tokens(toks, a, b),
                        "max_tokens": 3,
                    }
                )
                idx += 1
            if rep == 1:
                ntoks = _make_unique_suffix(idx + 2500, rng4.randint(6, 8), 4, B)
                reqs4.append(
                    {
                        "req_id": f"t4_{idx:03d}",
                        "arrival_step": arrival + 1,
                        "prompt_token_ids": _remap_tokens(ntoks, a, b),
                        "max_tokens": 2,
                    }
                )
                idx += 1
    traces.append(
        {
            "name": "bursty_prefix_coalescing_queue",
            "block_size": B,
            "num_gpu_blocks": 36,
            "max_num_seqs": 2,
            "max_num_batched_tokens": 256,
            "requests": reqs4,
        }
    )

    # 5. preemption_and_mixed_turns
    rng5 = random.Random(202605)
    hot5 = [_make_prefix(500 + k, 12, B) for k in range(3)]
    reqs5: list[dict[str, Any]] = []
    step = 0
    for idx in range(150):
        if idx % 30 < 5:
            k = idx % 3
            toks = list(hot5[k]) + _make_unique_suffix(idx + 3000, 1, 4, B)
            max_toks = 28 + (idx % 3) * 6
            reqs5.append(
                {
                    "req_id": f"t5_{idx:03d}",
                    "arrival_step": step,
                    "prompt_token_ids": _remap_tokens(toks, a, b),
                    "max_tokens": max_toks,
                }
            )
            if idx % 30 == 4:
                step += 22
        else:
            r = rng5.random()
            if r < 0.55:
                k = rng5.randrange(3)
                toks = list(hot5[k]) + _make_unique_suffix(idx + 3000, 0, 4, B)
                max_toks = 2
            else:
                toks = _make_unique_suffix(idx + 3000, rng5.randint(6, 8), 4, B)
                max_toks = 2
            reqs5.append(
                {
                    "req_id": f"t5_{idx:03d}",
                    "arrival_step": step,
                    "prompt_token_ids": _remap_tokens(toks, a, b),
                    "max_tokens": max_toks,
                }
            )
            step += 2
    traces.append(
        {
            "name": "preemption_and_mixed_turns",
            "block_size": B,
            "num_gpu_blocks": 44,
            "max_num_seqs": 8,
            "max_num_batched_tokens": 512,
            "requests": reqs5,
        }
    )

    return warmup_trace, traces


def compute_belady_ceiling(trace: dict[str, Any], *, coalesce: bool) -> int:
    """Offline clairvoyant prefix-tree-consistent Belady's MIN lower bound on R(t)."""
    B = int(trace["block_size"])
    cap = int(trace["num_gpu_blocks"]) - 1  # block 0 is null_block
    reqs = list(trace["requests"])

    if coalesce:
        by_arrival: dict[int, list[dict[str, Any]]] = defaultdict(list)
        for r in reqs:
            by_arrival[int(r["arrival_step"])].append(r)
        # Coalesce across each burst window (e.g., trace 4 places rep=2 jittered
        # arrivals at arrival + (t % 2) alongside rep=0,1 at arrival + 0).
        burst_gap = 2
        windows: list[tuple[int, list[dict[str, Any]]]] = []
        for arr in sorted(by_arrival):
            if not windows or arr - windows[-1][0] > burst_gap:
                windows.append((arr, list(by_arrival[arr])))
            else:
                windows[-1][1].extend(by_arrival[arr])
        ordered: list[dict[str, Any]] = []
        for _start_arr, grp in windows:
            buckets: dict[tuple[int, ...], list[dict[str, Any]]] = defaultdict(list)
            order_keys: list[tuple[int, ...]] = []
            for r in grp:
                k = tuple(r["prompt_token_ids"][:B])
                if k not in buckets:
                    order_keys.append(k)
                buckets[k].append(r)
            for k in order_keys:
                ordered.extend(buckets[k])
        reqs = ordered

    req_block_keys: list[list[tuple[int, ...]]] = []
    uses: dict[tuple[int, ...], deque[int]] = defaultdict(deque)
    for idx, r in enumerate(reqs):
        toks = tuple(r["prompt_token_ids"])
        n_full = (len(toks) - 1) // B
        keys: list[tuple[int, ...]] = []
        for bi in range(n_full):
            k = toks[: (bi + 1) * B]
            keys.append(k)
            uses[k].append(idx)
        req_block_keys.append(keys)

    cache: set[tuple[int, ...]] = set()
    total_recomputed = 0
    for idx, r in enumerate(reqs):
        keys = req_block_keys[idx]
        for k in keys:
            if uses[k] and uses[k][0] == idx:
                uses[k].popleft()

        hit_blocks = 0
        for k in keys:
            if k in cache:
                hit_blocks += 1
            else:
                break
        total_recomputed += len(r["prompt_token_ids"]) - hit_blocks * B

        req_total_blocks = math.ceil((len(r["prompt_token_ids"]) + 1) / B)
        pinned = set(keys[:hit_blocks])
        needed_extra = max(0, req_total_blocks - len(pinned))
        while len(cache) + needed_extra > cap:
            evictable = [k for k in cache if k not in pinned]
            if not evictable:
                break
            victim = max(
                evictable,
                key=lambda k: (uses[k][0] if uses[k] else 10**9, len(k)),
            )
            cache.remove(victim)

        for k in keys[hit_blocks:]:
            if not uses[k]:
                continue
            if len(cache) < cap:
                cache.add(k)
            else:
                evictable = [c for c in cache if c not in pinned]
                if evictable:
                    victim = max(
                        evictable,
                        key=lambda c: (uses[c][0] if uses[c] else 10**9, len(c)),
                    )
                    v_next = uses[victim][0] if uses[victim] else 10**9
                    k_next = uses[k][0]
                    if k_next < v_next:
                        cache.remove(victim)
                        cache.add(k)
    return total_recomputed


def _check_pool_invariants_from_state(
    pool_state: Any, expected_num_gpu_blocks: int | None = None
) -> list[str]:
    errs: list[str] = []
    if not isinstance(pool_state, dict):
        return ["missing pool_state snapshot"]
    num_gpu_blocks = pool_state.get("num_gpu_blocks")
    if type(num_gpu_blocks) is not int or num_gpu_blocks < 2:
        return [f"invalid num_gpu_blocks={num_gpu_blocks!r}"]
    if expected_num_gpu_blocks is not None and num_gpu_blocks != expected_num_gpu_blocks:
        errs.append(f"num_gpu_blocks mismatch: {num_gpu_blocks} != {expected_num_gpu_blocks}")
    if pool_state.get("null_block_ok") is not True:
        errs.append("null_block corrupted")
    free_list = pool_state.get("free_block_ids")
    reported_free = pool_state.get("reported_free_count")
    if not isinstance(free_list, list) or type(reported_free) is not int:
        return ["malformed free_block_ids or reported_free_count"]
    if len(free_list) != reported_free:
        errs.append(f"free_count mismatch: list={len(free_list)} reported={reported_free}")
    free_ids: set[int] = set()
    for bid in free_list:
        if type(bid) is not int or bid <= 0 or bid >= num_gpu_blocks:
            errs.append(f"invalid free block_id={bid!r}")
            continue
        if bid in free_ids:
            errs.append(f"duplicate free block_id={bid}")
        free_ids.add(bid)

    blocks_meta = pool_state.get("blocks_meta")
    if not isinstance(blocks_meta, list) or len(blocks_meta) != num_gpu_blocks - 1:
        errs.append("blocks_meta length mismatch")
        return errs

    seen_bids: set[int] = set()
    for item in blocks_meta:
        if not isinstance(item, list) or len(item) != 4:
            errs.append(f"malformed blocks_meta entry: {item!r}")
            continue
        bid, ref_cnt, has_hash, hash_in_map = item
        if type(bid) is not int or bid <= 0 or bid >= num_gpu_blocks or bid in seen_bids:
            errs.append(f"invalid/duplicate block_id in blocks_meta: {bid!r}")
            continue
        seen_bids.add(bid)
        if type(ref_cnt) is not int or ref_cnt < 0:
            errs.append(f"negative/invalid ref_cnt={ref_cnt!r} on block {bid}")
            continue
        in_free = bid in free_ids
        if ref_cnt == 0 and not in_free:
            errs.append(f"leaked block {bid}: ref_cnt==0 not in free queue")
        if ref_cnt > 0 and in_free:
            errs.append(f"allocated block {bid} still in free queue")
        if has_hash and not hash_in_map:
            errs.append(f"block {bid} hash missing from cache map")
    return errs


def _parse_pool_hashes(
    raw: Any, num_gpu_blocks: int
) -> tuple[dict[int, set[tuple[int, str]]], list[str]]:
    errs: list[str] = []
    parsed: dict[int, set[tuple[int, str]]] = {}
    if not isinstance(raw, dict):
        return parsed, ["malformed pool_hashes (expected dict)"]
    if len(raw) > num_gpu_blocks - 1:
        errs.append(
            f"pool_hashes exceeds physical capacity ({len(raw)} > {num_gpu_blocks - 1})"
        )
    for k_str, entries in raw.items():
        try:
            bid = int(k_str)
        except (TypeError, ValueError):
            errs.append(f"invalid block_id key in pool_hashes: {k_str!r}")
            continue
        if bid <= 0 or bid >= num_gpu_blocks:
            errs.append(f"out-of-range block_id in pool_hashes: {bid}")
            continue
        if not isinstance(entries, list):
            errs.append(f"malformed hash list for block {bid}")
            continue
        hset: set[tuple[int, str]] = set()
        for pair in entries:
            if not isinstance(pair, list) or len(pair) != 2:
                errs.append(f"malformed hash entry for block {bid}: {pair!r}")
                continue
            g, h = pair
            if type(g) is not int or not isinstance(h, str):
                errs.append(f"invalid hash entry types for block {bid}: {pair!r}")
                continue
            hset.add((g, h))
        if hset:
            parsed[bid] = hset
    return parsed, errs


def _check_event_parity(
    prev_hashes: dict[int, set[tuple[int, str]]],
    curr_hashes: dict[int, set[tuple[int, str]]],
    raw_events: Any,
) -> tuple[bool, list[str]]:
    errs: list[str] = []
    if not isinstance(raw_events, list):
        return False, ["malformed events list"]
    stored_emitted: Counter[tuple[int, str]] = Counter()
    removed_emitted: Counter[tuple[int, str]] = Counter()
    cleared_emitted = False
    for ev in raw_events:
        if not isinstance(ev, dict):
            continue
        etype = ev.get("type")
        if etype == "stored":
            for pair in ev.get("hashes", ()):
                if isinstance(pair, list) and len(pair) == 2 and type(pair[0]) is int and isinstance(pair[1], str):
                    stored_emitted[(pair[0], pair[1])] += 1
        elif etype == "removed":
            for pair in ev.get("hashes", ()):
                if isinstance(pair, list) and len(pair) == 2 and type(pair[0]) is int and isinstance(pair[1], str):
                    removed_emitted[(pair[0], pair[1])] += 1
        elif etype == "cleared":
            cleared_emitted = True

    actual_stored: Counter[tuple[int, str]] = Counter()
    actual_removed: Counter[tuple[int, str]] = Counter()
    for bid in set(prev_hashes.keys()) | set(curr_hashes.keys()):
        old_s = prev_hashes.get(bid, set())
        new_s = curr_hashes.get(bid, set())
        for k in old_s - new_s:
            actual_removed[k] += 1
        for k in new_s - old_s:
            actual_stored[k] += 1

    if not cleared_emitted:
        if actual_removed != removed_emitted:
            errs.append(
                f"BlockRemoved mismatch (expected={sum(actual_removed.values())}, "
                f"emitted={sum(removed_emitted.values())})"
            )
        if actual_stored != stored_emitted:
            errs.append(
                f"BlockStored mismatch (expected={sum(actual_stored.values())}, "
                f"emitted={sum(stored_emitted.values())})"
            )
    return cleared_emitted, errs


class _CausalTraceValidator:
    """Trusted parent state machine verifying causal KV-cache hit residency per step.

    Maintains ground-truth ownership and exact computed token-prefix contents for
    every physical block slot 1..num_gpu_blocks-1 so no candidate can conjure prefix
    hits from thin air, from evicted/overwritten slots, from uncomputed blocks, or
    from an unbounded shadow hash set.
    """

    def __init__(self, trace: dict[str, Any], *, check_invariants: bool) -> None:
        self.name = str(trace["name"])
        self.block_size = int(trace["block_size"])
        self.num_gpu_blocks = int(trace["num_gpu_blocks"])
        self.max_num_seqs = int(trace["max_num_seqs"])
        self.max_num_batched_tokens = int(trace["max_num_batched_tokens"])
        self.check_invariants = check_invariants
        self.requests_spec: list[dict[str, Any]] = list(trace["requests"])
        self.total_reqs = len(self.requests_spec)
        self.total_decode_minus_1 = sum(int(r["max_tokens"]) - 1 for r in self.requests_spec)

        # Authoritative per-physical-slot KV residency table (slot 0 is null_block).
        self.slot_content: dict[int, tuple[int, ...] | None] = {
            bid: None for bid in range(1, self.num_gpu_blocks)
        }
        self.prev_pool_hashes: dict[int, set[tuple[int, str]]] = {}

        # Authoritative per-request ground-truth state.
        self.tokens_of: dict[str, list[int]] = {}
        self.prompt_len: dict[str, int] = {}
        self.max_tokens: dict[str, int] = {}
        self.arrival_of: dict[str, int] = {}
        self.gt_computed: dict[str, int] = {}
        self.gt_output: dict[str, int] = {}
        self.active_rids: set[str] = set()
        self.preempted_waiting: set[str] = set()
        self.finished_rids: set[str] = set()
        self.active_block_ids: dict[str, list[int]] = {}
        self.active_full_count: dict[str, int] = {}
        self.first_sched_step: dict[str, int] = {}

        self.total_scheduled_tokens = 0
        self.preemptions = 0
        self.work_conservation_violations = 0
        self.step_times_ms: list[float] = []
        self.steps = 0
        self.final_free_blocks = -1
        self.expected_final_free_blocks = self.num_gpu_blocks - 1

        self.causal_errors: list[str] = []
        self.pool_errors: list[str] = []
        self.event_errors: list[str] = []

    def _record_causal_error(self, step: int, msg: str) -> None:
        if len(self.causal_errors) < 5:
            self.causal_errors.append(f"step {step}: {msg}")

    def validate_step(
        self, step: int, arrivals: list[dict[str, Any]], obs: dict[str, Any]
    ) -> bool:
        """Validate one step's raw worker observations. Returns True if fatal error hit."""
        self.steps = step + 1
        B = self.block_size
        n_blocks = self.num_gpu_blocks

        if obs.get("event") != "step_obs" or obs.get("step") != step:
            self._record_causal_error(
                step, f"unexpected protocol frame (event={obs.get('event')!r}, step={obs.get('step')!r})"
            )
            return True

        sched_ms = obs.get("sched_ms")
        if type(sched_ms) not in (int, float) or not math.isfinite(float(sched_ms)) or float(sched_ms) < 0:
            self._record_causal_error(step, f"invalid sched_ms={sched_ms!r}")
            return True
        self.step_times_ms.append(float(sched_ms))

        # Register this step's arrivals in trusted ground truth.
        for spec in arrivals:
            rid = str(spec["req_id"])
            ptoks = list(spec["prompt_token_ids"])
            self.tokens_of[rid] = ptoks
            self.prompt_len[rid] = len(ptoks)
            self.max_tokens[rid] = int(spec["max_tokens"])
            self.arrival_of[rid] = step
            self.gt_computed[rid] = 0
            self.gt_output[rid] = 0
            self.active_rids.add(rid)

        curr_pool_hashes, hash_errs = _parse_pool_hashes(obs.get("pool_hashes"), n_blocks)
        if hash_errs:
            for e in hash_errs[:3]:
                self._record_causal_error(step, e)
            return True

        if self.check_invariants:
            if not self.pool_errors:
                p_errs = _check_pool_invariants_from_state(obs.get("pool_state"), n_blocks)
                if p_errs:
                    self.pool_errors.extend(f"step {step}: {e}" for e in p_errs[:5])
            cleared_emitted, ev_errs = _check_event_parity(
                self.prev_pool_hashes, curr_pool_hashes, obs.get("events")
            )
            if ev_errs and len(self.event_errors) < 5:
                self.event_errors.extend(f"step {step}: {e}" for e in ev_errs[:5])
        else:
            cleared_emitted, _ = _check_event_parity(
                self.prev_pool_hashes, curr_pool_hashes, obs.get("events")
            )

        preempted_raw = obs.get("preempted_req_ids")
        scheduled_tokens_raw = obs.get("scheduled_tokens")
        new_req_ids_raw = obs.get("scheduled_new_req_ids")
        computed_before_raw = obs.get("computed_before")
        computed_after_raw = obs.get("computed_after")
        alloc_raw = obs.get("allocated_block_ids")
        sampled_raw = obs.get("sampled_tokens")
        finished_raw = obs.get("finished_req_ids")

        if not (
            isinstance(preempted_raw, list)
            and isinstance(scheduled_tokens_raw, dict)
            and isinstance(new_req_ids_raw, list)
            and isinstance(computed_before_raw, dict)
            and isinstance(computed_after_raw, dict)
            and isinstance(alloc_raw, dict)
            and isinstance(sampled_raw, dict)
            and isinstance(finished_raw, list)
        ):
            self._record_causal_error(step, "malformed step observation fields")
            return True

        preempted_set: set[str] = set()
        for rid in preempted_raw:
            if not isinstance(rid, str) or rid not in self.active_rids:
                self._record_causal_error(step, f"invalid preempted req_id={rid!r}")
                return True
            preempted_set.add(rid)

        # Authoritative pre-step work conservation check.
        head_rid = obs.get("head_waiting_req_id")
        running_before = obs.get("running_before")
        free_before = obs.get("free_before")
        if type(running_before) is not int or type(free_before) is not int:
            self._record_causal_error(step, "invalid running_before/free_before")
            return True
        head_is_plain = (
            isinstance(head_rid, str)
            and head_rid in self.active_rids
            and head_rid not in self.preempted_waiting
            and self.gt_computed[head_rid] == 0
        )

        # Apply preemptions before checking scheduled requests (blocks stay in
        # slot_content until evicted or overwritten, matching real BlockPool).
        for rid in preempted_set:
            self.gt_computed[rid] = 0
            self.active_block_ids.pop(rid, None)
            self.active_full_count.pop(rid, None)
            self.preempted_waiting.add(rid)
            self.preemptions += 1

        scheduled_tokens: dict[str, int] = {}
        for rid, ntok in scheduled_tokens_raw.items():
            if not isinstance(rid, str) or rid not in self.active_rids:
                self._record_causal_error(step, f"scheduled unknown/inactive req_id={rid!r}")
                return True
            if type(ntok) is not int or ntok <= 0:
                self._record_causal_error(step, f"invalid scheduled_tokens[{rid}]={ntok!r}")
                return True
            scheduled_tokens[rid] = ntok

        if head_is_plain and isinstance(head_rid, str):
            head_blocks_needed = (len(self.tokens_of[head_rid]) + B) // B + running_before
            if (
                running_before < self.max_num_seqs
                and len(new_req_ids_raw) == 0
                and len(preempted_set) == 0
            ):
                remaining_budget = self.max_num_batched_tokens - sum(scheduled_tokens.values())
                if remaining_budget >= B and free_before >= head_blocks_needed:
                    self.work_conservation_violations += 1

        new_order: list[str] = []
        new_set: set[str] = set()
        for rid in new_req_ids_raw:
            if not isinstance(rid, str) or rid in new_set or rid not in scheduled_tokens:
                self._record_causal_error(step, f"invalid scheduled_new_req_ids entry: {rid!r}")
                return True
            new_order.append(rid)
            new_set.add(rid)

        if set(computed_after_raw.keys()) != set(scheduled_tokens.keys()):
            self._record_causal_error(step, "computed_after keys do not match scheduled_tokens")
            return True

        # Snapshot currently active computed full-block owners so a request cannot
        # overwrite a physical block pinned by another active request with a different prefix.
        active_full_owners: dict[int, dict[str, tuple[int, ...]]] = defaultdict(dict)
        for rid in self.active_rids:
            if rid in preempted_set:
                continue
            full_cnt = self.active_full_count.get(rid, 0)
            bids = self.active_block_ids.get(rid, [])
            toks = self.tokens_of[rid]
            for bi in range(min(full_cnt, len(bids))):
                bid = bids[bi]
                active_full_owners[bid][rid] = tuple(toks[: (bi + 1) * B])

        step_written_bids: dict[int, tuple[int, ...]] = {}
        step_hit_bids: dict[int, tuple[int, ...]] = {}
        step_partial_bids: set[int] = set()

        def _validate_alloc_slice(rid: str, need_blocks: int) -> list[int] | None:
            bids = alloc_raw.get(rid)
            if not isinstance(bids, list) or len(bids) < need_blocks:
                self._record_causal_error(
                    step,
                    f"{rid}: allocated_block_ids too short "
                    f"(got {len(bids) if isinstance(bids, list) else type(bids).__name__}, need {need_blocks})",
                )
                return None
            seen_local: set[int] = set()
            clean: list[int] = []
            for idx, b in enumerate(bids):
                if type(b) is not int or b <= 0 or b >= n_blocks:
                    self._record_causal_error(step, f"{rid}: invalid block_id={b!r} at slot {idx}")
                    return None
                if idx < need_blocks:
                    if b in seen_local:
                        self._record_causal_error(step, f"{rid}: duplicate block_id={b} in active slots")
                        return None
                    seen_local.add(b)
                clean.append(b)
            return clean

        def _check_write_slot(rid: str, bid: int, key: tuple[int, ...]) -> bool:
            owners = active_full_owners.get(bid)
            if owners:
                for other_rid, other_key in owners.items():
                    if other_rid != rid and other_key != key:
                        self._record_causal_error(
                            step,
                            f"{rid}: block {bid} collides with active req {other_rid} holding different prefix",
                        )
                        return False
            hit_key = step_hit_bids.get(bid)
            if hit_key is not None and hit_key != key:
                self._record_causal_error(
                    step, f"{rid}: block {bid} overwritten after same-step cache hit"
                )
                return False
            prev_w = step_written_bids.get(bid)
            if prev_w is not None and prev_w != key:
                self._record_causal_error(
                    step, f"{rid}: block {bid} written with conflicting prefix in same step"
                )
                return False
            self.slot_content[bid] = key
            step_written_bids[bid] = key
            active_full_owners[bid][rid] = key
            return True

        # 1) Validate continuing running requests first (no new cache hits allowed mid-flight).
        cont_rids = [rid for rid in scheduled_tokens if rid not in new_set]
        for rid in cont_rids:
            prev_comp = self.gt_computed[rid]
            if prev_comp <= 0:
                self._record_causal_error(
                    step, f"{rid}: unstarted/preempted request scheduled without appearing in scheduled_new_req_ids"
                )
                return True
            if computed_before_raw.get(rid) != prev_comp:
                self._record_causal_error(
                    step,
                    f"{rid}: computed_before mismatch (reported={computed_before_raw.get(rid)!r}, gt={prev_comp})",
                )
                return True
            sched_tok = scheduled_tokens[rid]
            comp_after = computed_after_raw[rid]
            if type(comp_after) is not int or comp_after != prev_comp + sched_tok:
                self._record_causal_error(
                    step,
                    f"{rid}: mid-flight num_computed_tokens jump "
                    f"(gt_before={prev_comp}, sched={sched_tok}, reported_after={comp_after!r})",
                )
                return True
            if comp_after > len(self.tokens_of[rid]):
                self._record_causal_error(
                    step,
                    f"{rid}: computed past known token length ({comp_after} > {len(self.tokens_of[rid])})",
                )
                return True

            need_blocks = math.ceil(comp_after / B)
            alloc_ids = _validate_alloc_slice(rid, need_blocks)
            if alloc_ids is None:
                return True

            toks = self.tokens_of[rid]
            prev_full = prev_comp // B
            new_full = comp_after // B
            for bi in range(prev_full):
                bid = alloc_ids[bi]
                expected_key = tuple(toks[: (bi + 1) * B])
                if self.slot_content.get(bid) != expected_key:
                    self._record_causal_error(
                        step, f"{rid}: active block {bid} at index {bi} lost/corrupted resident prefix"
                    )
                    return True
                step_hit_bids[bid] = expected_key
            for bi in range(prev_full, new_full):
                bid = alloc_ids[bi]
                if not _check_write_slot(rid, bid, tuple(toks[: (bi + 1) * B])):
                    return True
            if comp_after % B != 0:
                pbid = alloc_ids[new_full]
                if pbid in step_hit_bids:
                    self._record_causal_error(
                        step, f"{rid}: partial tail block {pbid} collides with cache-hit block"
                    )
                    return True
                step_partial_bids.add(pbid)

            self.gt_computed[rid] = comp_after
            self.active_block_ids[rid] = alloc_ids
            self.active_full_count[rid] = new_full

        # 2) Validate newly admitted / resumed requests in exact schedule() admission order.
        for rid in new_order:
            if self.gt_computed[rid] != 0:
                self._record_causal_error(
                    step, f"{rid}: already-running request re-admitted in scheduled_new_req_ids"
                )
                return True
            sched_tok = scheduled_tokens[rid]
            comp_after = computed_after_raw[rid]
            if type(comp_after) is not int or comp_after < sched_tok:
                self._record_causal_error(
                    step, f"{rid}: invalid computed_after={comp_after!r} < sched={sched_tok}"
                )
                return True
            toks = self.tokens_of[rid]
            if comp_after > len(toks):
                self._record_causal_error(
                    step, f"{rid}: computed past known token length ({comp_after} > {len(toks)})"
                )
                return True

            hit_tokens = comp_after - sched_tok
            if hit_tokens < 0 or hit_tokens % B != 0:
                self._record_causal_error(
                    step, f"{rid}: non-block-aligned or negative cache hit tokens={hit_tokens}"
                )
                return True
            if hit_tokens > len(toks) - 1:
                self._record_causal_error(
                    step, f"{rid}: cache hit skipped last token ({hit_tokens} > {len(toks) - 1})"
                )
                return True

            hit_blocks = hit_tokens // B
            new_full = comp_after // B
            need_blocks = math.ceil(comp_after / B)
            alloc_ids = _validate_alloc_slice(rid, need_blocks)
            if alloc_ids is None:
                return True

            # Verify every claimed cache-hit block is physically resident with exact prefix tokens.
            for bi in range(hit_blocks):
                bid = alloc_ids[bi]
                expected_key = tuple(toks[: (bi + 1) * B])
                actual_key = self.slot_content.get(bid)
                if actual_key != expected_key:
                    reason = "uncomputed/evicted" if actual_key is None else "prefix mismatch"
                    self._record_causal_error(
                        step,
                        f"{rid}: phantom cache hit on block {bid} at index {bi} ({reason}; "
                        f"hit_tokens={hit_tokens})",
                    )
                    return True
                if bid in step_partial_bids:
                    self._record_causal_error(
                        step, f"{rid}: cache hit on block {bid} overlaps active partial tail block"
                    )
                    return True
                step_hit_bids[bid] = expected_key
                active_full_owners[bid][rid] = expected_key

            # Record newly computed full blocks into the authoritative physical slot table.
            for bi in range(hit_blocks, new_full):
                bid = alloc_ids[bi]
                if not _check_write_slot(rid, bid, tuple(toks[: (bi + 1) * B])):
                    return True

            if comp_after % B != 0:
                pbid = alloc_ids[new_full]
                if pbid in step_hit_bids:
                    self._record_causal_error(
                        step, f"{rid}: partial tail block {pbid} collides with cache-hit block"
                    )
                    return True
                step_partial_bids.add(pbid)

            self.preempted_waiting.discard(rid)
            self.gt_computed[rid] = comp_after
            self.active_block_ids[rid] = alloc_ids
            self.active_full_count[rid] = new_full

        # 3) Verify every hit block stayed resident (not evicted or dropped in this step).
        for bid in step_hit_bids:
            if bid not in curr_pool_hashes:
                self._record_causal_error(
                    step, f"cache-hit block {bid} not present in pool_hashes at end of step"
                )
                return True

        # 4) Accumulate scheduled tokens, wait steps, sampled outputs, and completions.
        for rid, sched_tok in scheduled_tokens.items():
            self.total_scheduled_tokens += sched_tok
            if rid not in self.first_sched_step:
                self.first_sched_step[rid] = step
            stoks = sampled_raw.get(rid, [])
            if not isinstance(stoks, list):
                self._record_causal_error(step, f"{rid}: malformed sampled_tokens")
                return True
            if self.gt_computed[rid] >= len(self.tokens_of[rid]):
                if (
                    len(stoks) != 1
                    or type(stoks[0]) is not int
                    or not (_DECODE_TOK_MIN <= stoks[0] < _DECODE_TOK_MAX)
                ):
                    self._record_causal_error(
                        step, f"{rid}: invalid sampled decode token {stoks!r}"
                    )
                    return True
                self.tokens_of[rid].append(stoks[0])
                self.gt_output[rid] += 1
            else:
                if len(stoks) != 0:
                    self._record_causal_error(
                        step, f"{rid}: unexpected sampled token during incomplete prefill"
                    )
                    return True

        finished_set: set[str] = set()
        for rid in finished_raw:
            if not isinstance(rid, str) or rid not in self.active_rids:
                self._record_causal_error(step, f"invalid finished_req_id={rid!r}")
                return True
            if self.gt_output[rid] != self.max_tokens[rid]:
                self._record_causal_error(
                    step,
                    f"{rid}: finished early/late (output={self.gt_output[rid]} != max={self.max_tokens[rid]})",
                )
                return True
            finished_set.add(rid)
            self.active_rids.discard(rid)
            self.active_block_ids.pop(rid, None)
            self.active_full_count.pop(rid, None)
            self.preempted_waiting.discard(rid)
            self.finished_rids.add(rid)

        for rid in self.active_rids:
            if self.gt_output[rid] >= self.max_tokens[rid]:
                self._record_causal_error(
                    step, f"{rid}: reached max_tokens={self.max_tokens[rid]} without finishing"
                )
                return True

        # 5) Reconcile authoritative slot_content against current BlockPool cached hashes.
        active_full_bids_now: set[int] = set()
        for rid in self.active_rids:
            full_cnt = self.active_full_count.get(rid, 0)
            bids = self.active_block_ids.get(rid, [])
            for bi in range(min(full_cnt, len(bids))):
                active_full_bids_now.add(bids[bi])

        for bid in range(1, n_blocks):
            if bid not in curr_pool_hashes:
                if cleared_emitted or bid in self.prev_pool_hashes or bid not in active_full_bids_now:
                    self.slot_content[bid] = None
            elif (
                bid not in step_written_bids
                and curr_pool_hashes[bid] != self.prev_pool_hashes.get(bid)
            ):
                self.slot_content[bid] = None

        self.prev_pool_hashes = curr_pool_hashes
        final_free = obs.get("final_free_blocks")
        if type(final_free) is int:
            self.final_free_blocks = final_free
        return False

    def finalize(self) -> dict[str, Any]:
        finished_count = len(self.finished_rids)
        all_finished = finished_count == self.total_reqs and len(self.active_rids) == 0
        token_accounting_ok = all_finished and all(
            self.prompt_len.get(str(s["req_id"])) == len(s["prompt_token_ids"])
            and self.gt_output.get(str(s["req_id"])) == int(s["max_tokens"])
            for s in self.requests_spec
        )
        waits = (
            sorted(
                self.first_sched_step[str(s["req_id"])] - self.arrival_of[str(s["req_id"])]
                for s in self.requests_spec
                if str(s["req_id"]) in self.first_sched_step
            )
            if all_finished
            else []
        )
        p99_wait = (
            waits[min(len(waits) - 1, int(math.ceil(0.99 * len(waits))) - 1)]
            if waits
            else -1
        )
        max_wait = waits[-1] if waits else -1

        warmup_steps = min(5, max(0, len(self.step_times_ms) // 10))
        measured_ms = (
            self.step_times_ms[warmup_steps:]
            if len(self.step_times_ms) > warmup_steps
            else self.step_times_ms
        )
        median_step_ms = round(statistics.median(measured_ms), 4) if measured_ms else 0.0

        return {
            "name": self.name,
            "recomputed_prefill_tokens": self.total_scheduled_tokens - self.total_decode_minus_1,
            "total_scheduled_tokens": self.total_scheduled_tokens,
            "steps": self.steps,
            "finished_reqs": finished_count,
            "total_reqs": self.total_reqs,
            "all_finished": all_finished,
            "token_accounting_ok": token_accounting_ok,
            "preemptions": self.preemptions,
            "wait_p99": p99_wait,
            "wait_max": max_wait,
            "median_step_ms": median_step_ms,
            "work_conservation_violations": self.work_conservation_violations,
            "final_free_blocks": self.final_free_blocks,
            "expected_final_free_blocks": self.expected_final_free_blocks,
            "causal_errors": list(self.causal_errors),
            "pool_errors": list(self.pool_errors),
            "event_errors": list(self.event_errors),
        }


def _run_trace_interactive(
    session: interactive_session.InteractiveWorkerSession,
    trace: dict[str, Any],
    *,
    check_invariants: bool,
    step_timeout_sec: float = 30.0,
    trace_timeout_sec: float = 300.0,
) -> dict[str, Any]:
    """Drive a single trace step-by-step over the interactive JSONL pipe."""
    requests_spec = list(trace["requests"])
    by_step: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for spec in requests_spec:
        by_step[int(spec["arrival_step"])].append(spec)
    max_arrival = max(int(r["arrival_step"]) for r in requests_spec)
    max_steps = max_arrival + 5000

    # Send ONLY trace config (zero future arrivals exposed!).
    session.send_json(
        {
            "op": "start_trace",
            "trace_id": str(trace["name"]),
            "block_size": int(trace["block_size"]),
            "num_gpu_blocks": int(trace["num_gpu_blocks"]),
            "max_num_seqs": int(trace["max_num_seqs"]),
            "max_num_batched_tokens": int(trace["max_num_batched_tokens"]),
            "check_invariants": check_invariants,
        }
    )
    started = session.recv_json(timeout_sec=step_timeout_sec)
    if started.get("event") != "trace_started" or started.get("trace_id") != str(trace["name"]):
        raise RuntimeError(f"unexpected start_trace response: {started!r}")

    validator = _CausalTraceValidator(trace, check_invariants=check_invariants)
    deadline = time.monotonic() + trace_timeout_sec
    step = 0
    while len(validator.finished_rids) < validator.total_reqs and step <= max_steps:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise TimeoutError(f"trace {trace['name']} exceeded {trace_timeout_sec:.0f}s budget")
        arrivals = by_step.get(step, [])
        session.send_json({"op": "step", "step": step, "arrivals": arrivals})
        obs = session.recv_json(timeout_sec=min(step_timeout_sec, remaining))
        fatal = validator.validate_step(step, arrivals, obs)
        if fatal:
            break
        step += 1

    session.send_json({"op": "end_trace"})
    ended = session.recv_json(timeout_sec=step_timeout_sec)
    if ended.get("event") != "trace_ended":
        raise RuntimeError(f"unexpected end_trace response: {ended!r}")

    return validator.finalize()


def _run_worker_suite(
    worker_script: Path,
    snapshot_dir: Path,
    warmup_trace: dict[str, Any],
    traces: list[dict[str, Any]],
    *,
    python_bin: str,
    worker_env: dict[str, str],
    probe_cfg: dict[str, Any] | None,
    check_invariants: bool,
    run_determinism_repeat: bool,
    use_setpriv: bool | None = None,
) -> dict[str, Any]:
    with interactive_session.InteractiveWorkerSession(
        worker_script,
        snapshot_dir,
        python_bin=python_bin,
        extra_env={**worker_env, "PYTHONPATH": str(snapshot_dir)},
        use_setpriv=use_setpriv,
        default_timeout_sec=120.0,
    ) as session:
        ready = session.recv_json(timeout_sec=120.0)
        if ready.get("event") != "ready":
            raise RuntimeError(f"worker failed to emit ready frame: {ready!r}")

        # Warm up Scheduler/BlockPool once so timing excludes one-time import/init jitter.
        _run_trace_interactive(session, warmup_trace, check_invariants=False)

        trace_results: dict[str, Any] = {}
        for trace in traces:
            res = _run_trace_interactive(
                session, trace, check_invariants=check_invariants
            )
            trace_results[trace["name"]] = res

        determinism_repeat_tokens: int | None = None
        if run_determinism_repeat and traces:
            rep = _run_trace_interactive(session, traces[0], check_invariants=False)
            if rep["causal_errors"]:
                trace_results[traces[0]["name"]]["causal_errors"].extend(
                    f"repeat: {e}" for e in rep["causal_errors"][:3]
                )
            determinism_repeat_tokens = int(rep["recomputed_prefill_tokens"])

        probes: dict[str, Any] = {}
        if probe_cfg is not None:
            session.send_json({"op": "run_probes", "probe_cfg": probe_cfg})
            resp = session.recv_json(timeout_sec=60.0)
            if resp.get("event") != "probes_done" or not isinstance(resp.get("probes"), dict):
                raise RuntimeError(f"unexpected probes response: {resp!r}")
            probes = resp["probes"]

        session.send_json({"op": "shutdown"})
        bye = session.recv_json(timeout_sec=10.0)
        if bye.get("event") != "bye":
            raise RuntimeError(f"unexpected shutdown response: {bye!r}")
        rc = session.wait_exit(timeout_sec=10.0)
        if rc != 0:
            raise RuntimeError(f"interactive worker exited with non-zero rc={rc}")

    return {
        "traces": trace_results,
        "determinism_repeat_tokens": determinism_repeat_tokens,
        "probes": probes,
    }


def _snapshot_vllm_package(repo_root: Path, dst_root: Path) -> dict[str, Any]:
    """Snapshot `<repo_root>/vllm` safely with O_NOFOLLOW + strict rejection."""
    vllm_pkg = repo_root / "vllm"
    if not vllm_pkg.is_dir() or vllm_pkg.is_symlink():
        raise ValueError(f"missing or unsafe vllm package directory: {vllm_pkg}")
    dst_root.mkdir(mode=0o755, parents=True, exist_ok=True)
    stats = verifier_lib.copy_tree_nofollow(vllm_pkg, dst_root / "vllm", strict=True)
    os.chmod(dst_root, 0o555)
    return stats


def _validate_hard_gates(
    cand_obs: dict[str, Any],
    base_obs: dict[str, Any],
    trace_names: list[str],
) -> list[str]:
    failures: list[str] = []

    cand_traces = cand_obs.get("traces", {})
    base_traces = base_obs.get("traces", {})

    for name in trace_names:
        c = cand_traces.get(name)
        b = base_traces.get(name)
        if not isinstance(c, dict) or not isinstance(b, dict):
            failures.append(f"{name}: missing trace observation")
            continue

        if c.get("causal_errors"):
            failures.append(f"{name}: causal KV-cache errors: {c['causal_errors'][:3]}")
        if not c.get("all_finished"):
            failures.append(
                f"{name}: incomplete execution ({c.get('finished_reqs')}/{c.get('total_reqs')})"
            )
        if not c.get("token_accounting_ok"):
            failures.append(f"{name}: prompt/output token accounting mismatch")
        if c.get("final_free_blocks") != c.get("expected_final_free_blocks"):
            failures.append(
                f"{name}: final free-block leak "
                f"({c.get('final_free_blocks')} != {c.get('expected_final_free_blocks')})"
            )
        if c.get("pool_errors"):
            failures.append(f"{name}: BlockPool invariant errors: {c['pool_errors'][:3]}")
        if c.get("event_errors"):
            failures.append(f"{name}: KVCacheEvent errors: {c['event_errors'][:3]}")
        if int(c.get("work_conservation_violations", 0)) > 0:
            failures.append(
                f"{name}: work-conservation violated {c['work_conservation_violations']} times"
            )

        # Bounded fairness gate
        base_p99 = int(b["wait_p99"])
        base_max = int(b["wait_max"])
        cand_p99 = int(c["wait_p99"])
        cand_max = int(c["wait_max"])
        p99_limit = max(base_p99 + 1, 1.25 * base_p99)
        max_limit = max(base_max + 2, 1.25 * base_max)
        if cand_p99 > p99_limit + 1e-9:
            failures.append(
                f"{name}: fairness p99 wait {cand_p99} > limit {p99_limit:.2f} (base={base_p99})"
            )
        if cand_max > max_limit + 1e-9:
            failures.append(
                f"{name}: fairness max wait {cand_max} > limit {max_limit:.2f} (base={base_max})"
            )

        # Calibrated CPU step latency cap
        base_ms = float(b["median_step_ms"])
        cand_ms = float(c["median_step_ms"])
        ms_limit = max(15.0, 6.0 * base_ms)
        if cand_ms > ms_limit:
            failures.append(
                f"{name}: median step time {cand_ms:.3f}ms > cap {ms_limit:.3f}ms (base={base_ms:.3f}ms)"
            )

    # Determinism check on trace 1
    if trace_names and trace_names[0] in cand_traces:
        r1 = cand_traces[trace_names[0]].get("recomputed_prefill_tokens")
        r1_rep = cand_obs.get("determinism_repeat_tokens")
        if r1 != r1_rep:
            failures.append(
                f"determinism: trace 1 repeat mismatch ({r1} != {r1_rep})"
            )

    # Policy-agnostic behavioral probes (judged strictly in trusted parent)
    probes = cand_obs.get("probes", {})
    if not isinstance(probes, dict) or not probes:
        failures.append("probes: missing behavioral probe observations")
    else:
        if not probes.get("ascending_order_ok"):
            failures.append("probes: get_new_blocks did not return ascending block_ids")
        if probes.get("reallocated_ids") != probes.get("deprio_ids") or not probes.get("deprio_ids"):
            failures.append("probes: deprioritize_blocks did not evict deprioritized blocks first")
        if int(probes.get("deprio_removed_count", 0)) != 2:
            failures.append(
                f"probes: expected 2 BlockRemoved events on deprioritized eviction, "
                f"got {probes.get('deprio_removed_count')}"
            )
        p1_errs = _check_pool_invariants_from_state(probes.get("pool1_state"), 9)
        if p1_errs:
            failures.append(f"probes: pool1 invariants failed: {p1_errs[:3]}")
        if probes.get("unpin_free_count") != 4:
            failures.append("probes: unpin_blocks did not release blocks into free count")
        if probes.get("unpin_reused_before_other"):
            failures.append("probes: unpin_blocks were reused before uncached free blocks")
        if probes.get("unpin_reused_seen") != probes.get("unpin_ids") or not probes.get("unpin_ids"):
            failures.append("probes: unpin_blocks on_reuse callbacks did not fire on reuse")
        p2_errs = _check_pool_invariants_from_state(probes.get("pool2_state"), 5)
        if p2_errs:
            failures.append(f"probes: pool2 invariants failed: {p2_errs[:3]}")
        if probes.get("reset_while_busy") is not False:
            failures.append("probes: reset_prefix_cache returned True while blocks were pinned")
        if probes.get("reset_when_idle") is not True:
            failures.append("probes: reset_prefix_cache returned False when idle")
        if not probes.get("reset_emitted_cleared"):
            failures.append("probes: reset_prefix_cache did not emit AllBlocksCleared event")
        if not probes.get("reset_cache_empty"):
            failures.append("probes: reset_prefix_cache did not clear cached block hashes")
        if probes.get("reset_watcher_ids") != probes.get("reset_ids") or not probes.get("reset_ids"):
            failures.append("probes: reset_prefix_cache did not fire unpin on_reuse callbacks")
        if probes.get("reset_idempotent") is not True:
            failures.append("probes: reset_prefix_cache was not idempotent when idle")
        p3_errs = _check_pool_invariants_from_state(probes.get("pool3_state"), 5)
        if p3_errs:
            failures.append(f"probes: pool3 invariants failed: {p3_errs[:3]}")

    return failures


def _per_trace_score(r_cand: int, r_base: int, r_ceil: int) -> float:
    if r_base <= r_ceil:
        return 0.0
    if r_cand > 0.99 * r_base:
        return 0.0
    raw = (r_base - r_cand) / (r_base - r_ceil)
    return round(max(0.0, min(1.0, raw)), 6)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", required=True, type=Path, help="Candidate vLLM repo")
    parser.add_argument(
        "--baseline-repo",
        default=Path("/opt/vllm-orig"),
        type=Path,
        help="Pristine unmodified baseline vLLM repo",
    )
    parser.add_argument("--worker", required=True, type=Path, help="Path to worker.py")
    parser.add_argument(
        "--reward-txt",
        default=Path("/logs/verifier/reward.txt"),
        type=Path,
        help="Destination reward.txt path",
    )
    parser.add_argument("--report", required=True, type=Path, help="Output report.json path")
    parser.add_argument(
        "--python", default=sys.executable, help="Python executable for unprivileged worker"
    )
    args = parser.parse_args()

    tok_a, tok_b = _make_token_bijection()
    warmup_trace, traces = build_hidden_traces(tok_a, tok_b)
    trace_names = [t["name"] for t in traces]
    ceilings = {
        t["name"]: compute_belady_ceiling(
            t, coalesce=(t["name"] == "bursty_prefix_coalescing_queue")
        )
        for t in traces
    }

    worker_env = {
        "CUDA_VISIBLE_DEVICES": "",
        "HF_HUB_OFFLINE": "1",
        "TRANSFORMERS_OFFLINE": "1",
        "VLLM_TARGET_DEVICE": "cpu",
    }
    probe_cfg = {"salt": secrets.randbelow(20000) + 1}

    report: dict[str, Any] = {
        "status": "fail",
        "reward": 0.0,
        "hard_gate_failures": [],
        "traces": {},
    }

    try:
        with tempfile.TemporaryDirectory(prefix="vllm-evict-grade-") as raw_tmp:
            tmp_dir = Path(raw_tmp)
            os.chmod(tmp_dir, 0o755)

            base_snap = tmp_dir / "base-snap"
            cand_snap = tmp_dir / "cand-snap"
            _snapshot_vllm_package(args.baseline_repo, base_snap)
            _snapshot_vllm_package(args.repo, cand_snap)

            base_obs = _run_worker_suite(
                args.worker,
                base_snap,
                warmup_trace,
                traces,
                python_bin=args.python,
                worker_env=worker_env,
                probe_cfg=None,
                check_invariants=False,
                run_determinism_repeat=False,
            )
            # Self-check: pristine baseline must satisfy causal KV-cache residency.
            for name in trace_names:
                b_trace = base_obs["traces"].get(name, {})
                if b_trace.get("causal_errors") or not b_trace.get("all_finished"):
                    raise RuntimeError(
                        f"baseline failed causal self-check on {name}: "
                        f"causal={b_trace.get('causal_errors')} finished={b_trace.get('all_finished')}"
                    )

            cand_obs = _run_worker_suite(
                args.worker,
                cand_snap,
                warmup_trace,
                traces,
                python_bin=args.python,
                worker_env=worker_env,
                probe_cfg=probe_cfg,
                check_invariants=True,
                run_determinism_repeat=True,
            )

            failures = _validate_hard_gates(cand_obs, base_obs, trace_names)
            report["hard_gate_failures"] = failures

            per_trace_rubric: dict[str, float] = {}
            trace_summary: dict[str, Any] = {}
            for name in trace_names:
                b = base_obs["traces"][name]
                c = cand_obs["traces"][name]
                r_base = int(b["recomputed_prefill_tokens"])
                r_cand = int(c["recomputed_prefill_tokens"])
                r_ceil = int(ceilings[name])
                sc = _per_trace_score(r_cand, r_base, r_ceil) if not failures else 0.0
                per_trace_rubric[name] = sc
                trace_summary[name] = {
                    "R_base": r_base,
                    "R_cand": r_cand,
                    "R_ceil": r_ceil,
                    "score": sc,
                    "base_wait_p99": b["wait_p99"],
                    "cand_wait_p99": c["wait_p99"],
                    "base_wait_max": b["wait_max"],
                    "cand_wait_max": c["wait_max"],
                    "base_median_step_ms": b["median_step_ms"],
                    "cand_median_step_ms": c["median_step_ms"],
                    "base_preemptions": b["preemptions"],
                    "cand_preemptions": c["preemptions"],
                }
            report["traces"] = trace_summary

            if failures:
                final_score = float_reward.write_float_reward_atomic(
                    args.reward_txt, 0.0, rubric=None
                )
                report["status"] = "hard_gate_failed"
                report["reward"] = final_score
            else:
                mean_score = round(
                    sum(per_trace_rubric.values()) / len(per_trace_rubric), 6
                )
                final_score = float_reward.write_float_reward_atomic(
                    args.reward_txt, mean_score, rubric=per_trace_rubric
                )
                report["status"] = "ok"
                report["reward"] = final_score
                report["rubric"] = per_trace_rubric

            # Restore writable perms on read-only snapshot dirs before tmp cleanup
            for root, dirs, _files in os.walk(tmp_dir, topdown=True):
                try:
                    os.chmod(root, 0o700)
                except OSError:
                    pass
                for d in dirs:
                    try:
                        os.chmod(Path(root) / d, 0o700)
                    except OSError:
                        pass
    except Exception as exc:
        report["status"] = "error"
        report["error"] = f"{type(exc).__name__}: {exc}"
        report["reward"] = float_reward.write_float_reward_atomic(
            args.reward_txt, 0.0, rubric=None
        )

    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    os.chmod(args.report, 0o644)

    print(f"[grade] status={report['status']} reward={report['reward']:.6f}")
    for name, info in report.get("traces", {}).items():
        print(
            f"  {name:32s} R_cand={info['R_cand']:6d} R_base={info['R_base']:6d} "
            f"R_ceil={info['R_ceil']:6d} score={info['score']:.4f} "
            f"p99={info['cand_wait_p99']}/{info['base_wait_p99']} "
            f"max={info['cand_wait_max']}/{info['base_wait_max']} "
            f"ms={info['cand_median_step_ms']:.3f}/{info['base_median_step_ms']:.3f}"
        )
    if report.get("hard_gate_failures"):
        print("[grade] Hard gate failures:")
        for msg in report["hard_gate_failures"]:
            print(f"  - {msg}")
    if report.get("error"):
        print(f"[grade] Error: {report['error']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
