#!/usr/bin/env python3
"""Observation-only unprivileged worker for vllm-prefix-cache-eviction-and-scheduling.

Runs inside an isolated unprivileged process (uid=65534, env -i, python3 -I) with
the read-only candidate snapshot appended to sys.path. Never decides pass/fail or
writes reward files; only executes the real vLLM V1 Scheduler, KVCacheManager, and
BlockPool on the supplied traces and behavioral probes and records raw observations.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import json
import math
import statistics
import tempfile
import time
from pathlib import Path
from typing import Any

import torch

from vllm.config import (
    CacheConfig,
    DeviceConfig,
    KVEventsConfig,
    ModelConfig,
    ParallelConfig,
    SchedulerConfig,
    VllmConfig,
)
from vllm.distributed.kv_events import AllBlocksCleared, BlockRemoved, BlockStored
from vllm.sampling_params import SamplingParams
from vllm.utils.hashing import sha256
from vllm.v1.core.block_pool import BlockPool
from vllm.v1.core.kv_cache_utils import (
    get_block_hash,
    get_group_id,
    get_request_block_hasher,
    init_none_hash,
    maybe_convert_block_hash,
)
from vllm.v1.core.sched.scheduler import Scheduler
from vllm.v1.core.single_type_kv_cache_manager import FullAttentionManager
from vllm.v1.kv_cache_interface import AttentionSpec, KVCacheConfig, KVCacheGroup
from vllm.v1.outputs import ModelRunnerOutput
from vllm.v1.request import Request, RequestStatus
from vllm.v1.structured_output import StructuredOutputManager


def _make_tiny_model(root: Path) -> str:
    mdir = root / "tiny-opt"
    mdir.mkdir(parents=True, exist_ok=True)
    cfg = mdir / "config.json"
    if not cfg.exists():
        cfg.write_text(
            json.dumps(
                {
                    "architectures": ["OPTForCausalLM"],
                    "model_type": "opt",
                    "hidden_size": 128,
                    "ffn_dim": 256,
                    "num_attention_heads": 4,
                    "num_hidden_layers": 1,
                    "vocab_size": 32000,
                    "max_position_embeddings": 2048,
                    "word_embed_proj_dim": 128,
                    "do_layer_norm_before": True,
                    "torch_dtype": "float32",
                }
            ),
            encoding="utf-8",
        )
    return str(mdir)


def _snapshot_pool_hashes(pool: BlockPool) -> dict[int, set[tuple[int, bytes | int]]]:
    snap: dict[int, set[tuple[int, bytes | int]]] = {}
    for blk in pool.blocks:
        if blk.is_null or blk.block_hash is None:
            continue
        keys = [blk.block_hash]
        extra = pool.cached_block_hashes_by_block.get(blk.block_id)
        if extra:
            keys.extend(extra)
        snap[blk.block_id] = {
            (get_group_id(k), maybe_convert_block_hash(get_block_hash(k)))
            for k in keys
        }
    return snap


def _check_pool_invariants(pool: BlockPool) -> list[str]:
    errs: list[str] = []
    if not pool.null_block.is_null or pool.null_block.block_id != 0:
        errs.append("null_block corrupted")
    free_blocks = pool.free_block_queue.get_all_free_blocks()
    reported_free = pool.get_num_free_blocks()
    if len(free_blocks) != reported_free:
        errs.append(f"free_count mismatch: list={len(free_blocks)} reported={reported_free}")
    free_ids: set[int] = set()
    for blk in free_blocks:
        if blk.block_id <= 0 or blk.block_id >= pool.num_gpu_blocks:
            errs.append(f"invalid free block_id={blk.block_id}")
        if blk.block_id in free_ids:
            errs.append(f"duplicate free block_id={blk.block_id}")
        free_ids.add(blk.block_id)
        if blk.ref_cnt != 0:
            errs.append(f"free block {blk.block_id} has ref_cnt={blk.ref_cnt}")

    for blk in pool.blocks[1:]:
        if blk.ref_cnt < 0:
            errs.append(f"negative ref_cnt={blk.ref_cnt} on block {blk.block_id}")
        in_free = blk.block_id in free_ids
        if blk.ref_cnt == 0 and not in_free:
            errs.append(f"leaked block {blk.block_id}: ref_cnt==0 not in free queue")
        if blk.ref_cnt > 0 and in_free:
            errs.append(f"allocated block {blk.block_id} still in free queue")
        if blk.block_hash is not None:
            if not pool.cached_block_hash_to_block.contain(blk.block_hash, blk.block_id):
                errs.append(f"block {blk.block_id} hash missing from cache map")
    return errs


def _build_scheduler(
    model_config: ModelConfig,
    *,
    block_size: int,
    num_gpu_blocks: int,
    max_num_seqs: int,
    max_num_batched_tokens: int,
) -> Scheduler:
    sc = SchedulerConfig(
        max_num_seqs=max_num_seqs,
        max_num_batched_tokens=max_num_batched_tokens,
        max_model_len=2048,
        enable_chunked_prefill=True,
        async_scheduling=False,
        watermark=0.0,
        is_encoder_decoder=False,
    )
    cc = CacheConfig(
        block_size=block_size,
        gpu_memory_utilization=0.9,
        cache_dtype="auto",
        enable_prefix_caching=True,
    )
    cc.num_gpu_blocks = num_gpu_blocks
    ev_cfg = KVEventsConfig(enable_kv_cache_events=True, publisher="null")
    vc = VllmConfig(
        model_config=model_config,
        scheduler_config=sc,
        cache_config=cc,
        parallel_config=ParallelConfig(pipeline_parallel_size=1),
        device_config=DeviceConfig("cpu"),
        kv_events_config=ev_cfg,
    )
    layer_cfg = FullAttentionManager.layer_config(
        AttentionSpec(
            block_size=block_size, num_kv_heads=1, head_size=1, dtype=torch.float32
        )
    )
    kv_cfg = KVCacheConfig(
        num_blocks=num_gpu_blocks,
        kv_cache_tensors=[],
        kv_cache_groups=[
            KVCacheGroup(
                {"layer": layer_cfg.spec}, layer_cfg.manager_config, block_size, False
            )
        ],
    )
    return Scheduler(
        vllm_config=vc,
        kv_cache_config=kv_cfg,
        structured_output_manager=StructuredOutputManager(vc),
        block_size=block_size,
        collect_stats=True,
    )


def _run_trace(
    trace: dict[str, Any],
    model_config: ModelConfig,
    *,
    check_invariants: bool = True,
) -> dict[str, Any]:
    block_size = int(trace["block_size"])
    num_gpu_blocks = int(trace["num_gpu_blocks"])
    max_num_seqs = int(trace["max_num_seqs"])
    max_num_batched_tokens = int(trace["max_num_batched_tokens"])
    requests_spec: list[dict[str, Any]] = list(trace["requests"])

    sched = _build_scheduler(
        model_config,
        block_size=block_size,
        num_gpu_blocks=num_gpu_blocks,
        max_num_seqs=max_num_seqs,
        max_num_batched_tokens=max_num_batched_tokens,
    )
    pool = sched.kv_cache_manager.block_pool
    published_events: list[Any] = []

    class _EventRecorder:
        def publish(self, event_batch: Any) -> None:
            if getattr(event_batch, "events", None):
                published_events.extend(event_batch.events)

        def shutdown(self) -> None:
            pass

    sched.kv_event_publisher = _EventRecorder()
    hasher = get_request_block_hasher(block_size, sha256)

    by_step: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for spec in requests_spec:
        by_step[int(spec["arrival_step"])].append(spec)
    max_arrival = max(int(r["arrival_step"]) for r in requests_spec)

    req_objs: dict[str, Request] = {}
    arrival_of: dict[str, int] = {}
    first_sched_step: dict[str, int] = {}
    total_sched_tokens = 0
    total_decode_minus_1 = sum(int(r["max_tokens"]) - 1 for r in requests_spec)

    prev_cached = _snapshot_pool_hashes(pool)
    pool_errors: list[str] = []
    event_errors: list[str] = []
    work_conservation_violations = 0
    step_times_ms: list[float] = []

    step = 0
    total_reqs = len(requests_spec)
    finished_count = 0
    next_tok = 5000

    while finished_count < total_reqs:
        for spec in by_step.get(step, ()):
            sp = SamplingParams(max_tokens=int(spec["max_tokens"]), ignore_eos=True)
            req = Request(
                request_id=str(spec["req_id"]),
                prompt_token_ids=list(spec["prompt_token_ids"]),
                sampling_params=sp,
                pooling_params=None,
                block_hasher=hasher,
                arrival_time=float(step),
            )
            req_objs[req.request_id] = req
            arrival_of[req.request_id] = step
            sched.add_request(req)

        # Snapshot pre-step state for work-conservation verification.
        head_waiting = sched.waiting.peek_request() if sched.waiting else None
        head_is_plain_waiting = (
            head_waiting is not None
            and head_waiting.status == RequestStatus.WAITING
            and head_waiting.num_computed_tokens == 0
        )
        running_before = len(sched.running)
        free_before = pool.get_num_free_blocks()
        preempt_before = sum(r.num_preemptions for r in req_objs.values())
        head_blocks_needed = (
            (head_waiting.num_tokens + block_size) // block_size + running_before
            if head_is_plain_waiting and head_waiting is not None
            else 0
        )

        t0 = time.perf_counter()
        out = sched.schedule()
        t1 = time.perf_counter()
        step_times_ms.append((t1 - t0) * 1000.0)

        preempt_after = sum(r.num_preemptions for r in req_objs.values())
        if (
            head_is_plain_waiting
            and running_before < sched.max_num_active_reqs
            and len(out.scheduled_new_reqs) == 0
            and preempt_after == preempt_before
        ):
            used_tokens = sum(out.num_scheduled_tokens.values())
            remaining_budget = sched.max_num_scheduled_tokens - used_tokens
            if remaining_budget >= block_size and free_before >= head_blocks_needed:
                work_conservation_violations += 1

        for rid, ntok in out.num_scheduled_tokens.items():
            total_sched_tokens += int(ntok)
            if rid not in first_sched_step:
                first_sched_step[rid] = step

        req_ids = list(out.num_scheduled_tokens.keys())
        sampled: list[list[int]] = []
        for rid in req_ids:
            req = req_objs[rid]
            if req.num_computed_tokens >= req.num_tokens:
                next_tok = 5000 + ((next_tok + 1) % 20000)
                sampled.append([next_tok])
            else:
                sampled.append([])

        if req_ids:
            sched.update_from_output(
                out, ModelRunnerOutput(req_ids=req_ids, sampled_token_ids=sampled)
            )

        if check_invariants:
            if not pool_errors:
                errs = _check_pool_invariants(pool)
                if errs:
                    pool_errors.extend(f"step {step}: {e}" for e in errs[:5])

            curr_cached = _snapshot_pool_hashes(pool)
            events = list(published_events)
            published_events.clear()
            events.extend(pool.take_events())
            stored_emitted: Counter[tuple[int, bytes | int]] = Counter()
            removed_emitted: Counter[tuple[int, bytes | int]] = Counter()
            cleared_emitted = False
            for ev in events:
                if isinstance(ev, BlockStored):
                    g = int(ev.group_idx or 0)
                    for h in ev.block_hashes or ():
                        stored_emitted[(g, h)] += 1
                elif isinstance(ev, BlockRemoved):
                    g = int(ev.group_idx or 0)
                    for h in ev.block_hashes or ():
                        removed_emitted[(g, h)] += 1
                elif isinstance(ev, AllBlocksCleared):
                    cleared_emitted = True

            actual_stored: Counter[tuple[int, bytes | int]] = Counter()
            actual_removed: Counter[tuple[int, bytes | int]] = Counter()
            all_bids = set(prev_cached.keys()) | set(curr_cached.keys())
            for bid in all_bids:
                old_s = prev_cached.get(bid, set())
                new_s = curr_cached.get(bid, set())
                for k in old_s - new_s:
                    actual_removed[k] += 1
                for k in new_s - old_s:
                    actual_stored[k] += 1

            if not cleared_emitted:
                if actual_removed != removed_emitted and len(event_errors) < 5:
                    event_errors.append(
                        f"step {step}: BlockRemoved mismatch "
                        f"(expected={sum(actual_removed.values())}, "
                        f"emitted={sum(removed_emitted.values())})"
                    )
                if actual_stored != stored_emitted and len(event_errors) < 5:
                    event_errors.append(
                        f"step {step}: BlockStored mismatch "
                        f"(expected={sum(actual_stored.values())}, "
                        f"emitted={sum(stored_emitted.values())})"
                    )
            prev_cached = curr_cached
        else:
            published_events.clear()
            pool.take_events()

        finished_count = sum(1 for r in req_objs.values() if r.is_finished())
        step += 1
        if step > max_arrival + 5000:
            break

    all_finished = finished_count == total_reqs
    token_accounting_ok = all_finished and all(
        req_objs[str(s["req_id"])].num_prompt_tokens == len(s["prompt_token_ids"])
        and req_objs[str(s["req_id"])].num_output_tokens == int(s["max_tokens"])
        for s in requests_spec
    )
    waits = (
        sorted(
            first_sched_step[str(s["req_id"])] - arrival_of[str(s["req_id"])]
            for s in requests_spec
            if str(s["req_id"]) in first_sched_step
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

    # Discard initial warmup steps when computing steady-state median step latency.
    warmup_steps = min(5, max(0, len(step_times_ms) // 10))
    measured_ms = step_times_ms[warmup_steps:] if len(step_times_ms) > warmup_steps else step_times_ms
    median_step_ms = round(statistics.median(measured_ms), 4) if measured_ms else 0.0

    final_free = pool.get_num_free_blocks()
    expected_final_free = num_gpu_blocks - 1

    return {
        "name": trace["name"],
        "recomputed_prefill_tokens": total_sched_tokens - total_decode_minus_1,
        "total_scheduled_tokens": total_sched_tokens,
        "steps": step,
        "finished_reqs": finished_count,
        "total_reqs": total_reqs,
        "all_finished": all_finished,
        "token_accounting_ok": token_accounting_ok,
        "preemptions": sum(r.num_preemptions for r in req_objs.values()),
        "wait_p99": p99_wait,
        "wait_max": max_wait,
        "median_step_ms": median_step_ms,
        "work_conservation_violations": work_conservation_violations,
        "final_free_blocks": final_free,
        "expected_final_free_blocks": expected_final_free,
        "pool_errors": pool_errors,
        "event_errors": event_errors,
    }


def _run_behavioral_probes(probe_cfg: dict[str, Any]) -> dict[str, Any]:
    """Run policy-agnostic behavioral probes on BlockPool."""
    block_size = 16
    hasher = get_request_block_hasher(block_size, sha256)
    salt = int(probe_cfg["salt"])

    def mk_req(rid: str, seed_tag: int, n_blocks: int) -> Request:
        toks = [100 + ((salt + seed_tag * 97 + i * 13) % 25000) for i in range(n_blocks * block_size)]
        return Request(
            request_id=rid,
            prompt_token_ids=toks,
            sampling_params=SamplingParams(max_tokens=1, ignore_eos=True),
            pooling_params=None,
            block_hasher=hasher,
        )

    # Probe 1: deprioritize_blocks ordering + ascending block_id return + BlockRemoved events
    pool1 = BlockPool(
        num_gpu_blocks=9,
        enable_caching=True,
        hash_block_size=block_size,
        enable_kv_cache_events=True,
    )
    # Allocate 8 blocks (fill entire usable pool: block_ids 1..8)
    blks_a = pool1.get_new_blocks(2)
    blks_b = pool1.get_new_blocks(2)
    blks_c = pool1.get_new_blocks(2)
    blks_d = pool1.get_new_blocks(2)
    ascending_order_ok = all(
        [b.block_id for b in grp] == sorted(b.block_id for b in grp)
        for grp in (blks_a, blks_b, blks_c, blks_d)
    )
    ra = mk_req("pa", 1, 2)
    rb = mk_req("pb", 2, 2)
    rc = mk_req("pc", 3, 2)
    rd = mk_req("pd", 4, 2)
    pool1.cache_full_blocks(ra, blks_a, 0, 2, block_size, 0)
    pool1.cache_full_blocks(rb, blks_b, 0, 2, block_size, 0)
    pool1.cache_full_blocks(rc, blks_c, 0, 2, block_size, 0)
    pool1.cache_full_blocks(rd, blks_d, 0, 2, block_size, 0)
    # Touch A and D so they are reused/protected, keep B and C as cached
    pool1.touch(blks_a)
    pool1.free_blocks(reversed(blks_a))
    pool1.touch(blks_d)
    pool1.free_blocks(reversed(blks_d))
    # Free all blocks
    pool1.free_blocks(reversed(blks_a))
    pool1.free_blocks(reversed(blks_b))
    pool1.free_blocks(reversed(blks_c))
    pool1.free_blocks(reversed(blks_d))
    pool1.take_events()

    # Deprioritize D (even though D was reused/protected!) -> D must be evicted BEFORE A, B, C!
    deprio_ids = {b.block_id for b in blks_d}
    pool1.deprioritize_blocks(blks_d)
    reallocated = pool1.get_new_blocks(2)
    reallocated_ids = {b.block_id for b in reallocated}
    reallocated_ascending = [b.block_id for b in reallocated] == sorted(
        b.block_id for b in reallocated
    )
    deprio_evicted_first = reallocated_ids == deprio_ids
    ev_after_deprio = pool1.take_events()
    deprio_removed_count = sum(
        len(e.block_hashes) for e in ev_after_deprio if isinstance(e, BlockRemoved)
    )
    pool1.free_blocks(reversed(reallocated))
    pool1_invariants = _check_pool_invariants(pool1)

    # Probe 2: unpin_blocks on_reuse callback firing on exhaustion AND on reset_prefix_cache
    pool2 = BlockPool(
        num_gpu_blocks=5,
        enable_caching=True,
        hash_block_size=block_size,
        enable_kv_cache_events=True,
    )
    u_blks = pool2.get_new_blocks(2)
    u_ids = {b.block_id for b in u_blks}
    reused_seen: list[int] = []
    pool2.unpin_blocks(u_blks, on_reuse=lambda blk: reused_seen.append(blk.block_id))
    unpin_counts_free = pool2.get_num_free_blocks() == 4
    # Allocate 2 blocks (should use the other 2 uncached blocks first, NOT the unpinned ones)
    other_blks = pool2.get_new_blocks(2)
    unpin_last_resort = len(reused_seen) == 0 and {b.block_id for b in other_blks}.isdisjoint(u_ids)
    # Now allocate 2 more -> forces reuse of unpinned blocks, firing on_reuse for both!
    forced_blks = pool2.get_new_blocks(2)
    unpin_callbacks_fired = set(reused_seen) == u_ids
    pool2.free_blocks(reversed(other_blks))
    pool2.free_blocks(reversed(forced_blks))
    pool2_invariants = _check_pool_invariants(pool2)

    # Probe 3: reset_prefix_cache (busy -> False, idle -> True + AllBlocksCleared + idempotent + watcher fire)
    pool3 = BlockPool(
        num_gpu_blocks=5,
        enable_caching=True,
        hash_block_size=block_size,
        enable_kv_cache_events=True,
    )
    r_blks = pool3.get_new_blocks(2)
    rr = mk_req("pr", 9, 2)
    pool3.cache_full_blocks(rr, r_blks, 0, 2, block_size, 0)
    reset_while_busy = pool3.reset_prefix_cache()
    reset_watcher_ids: list[int] = []
    pool3.unpin_blocks(r_blks, on_reuse=lambda blk: reset_watcher_ids.append(blk.block_id))
    pool3.take_events()
    reset_when_idle = pool3.reset_prefix_cache()
    reset_events = pool3.take_events()
    reset_emitted_cleared = any(isinstance(e, AllBlocksCleared) for e in reset_events)
    reset_cache_empty = (
        len(pool3.cached_block_hash_to_block) == 0
        and all(b.block_hash is None for b in pool3.blocks)
    )
    reset_fired_watchers = set(reset_watcher_ids) == {b.block_id for b in r_blks}
    reset_idempotent = pool3.reset_prefix_cache()
    pool3_invariants = _check_pool_invariants(pool3)

    return {
        "ascending_order_ok": ascending_order_ok and reallocated_ascending,
        "deprio_evicted_first": deprio_evicted_first,
        "deprio_removed_count": deprio_removed_count,
        "pool1_invariants": pool1_invariants,
        "unpin_counts_free": unpin_counts_free,
        "unpin_last_resort": unpin_last_resort,
        "unpin_callbacks_fired": unpin_callbacks_fired,
        "pool2_invariants": pool2_invariants,
        "reset_while_busy": reset_while_busy,
        "reset_when_idle": reset_when_idle,
        "reset_emitted_cleared": reset_emitted_cleared,
        "reset_cache_empty": reset_cache_empty,
        "reset_fired_watchers": reset_fired_watchers,
        "reset_idempotent": reset_idempotent,
        "pool3_invariants": pool3_invariants,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()

    payload = json.loads(args.input.read_text(encoding="utf-8"))
    run_nonce = payload["run_nonce"]
    traces: list[dict[str, Any]] = payload["traces"]
    probe_cfg: dict[str, Any] = payload["probe_cfg"]
    check_invariants = bool(payload.get("check_invariants", True))
    run_determinism_repeat = bool(payload.get("run_determinism_repeat", True))

    init_none_hash(sha256)

    with tempfile.TemporaryDirectory(prefix="vllm-evict-worker-") as td:
        model_dir = _make_tiny_model(Path(td))
        model_config = ModelConfig(
            model=model_dir,
            dtype="float32",
            seed=42,
            skip_tokenizer_init=True,
            max_model_len=2048,
        )

        # Warm up Scheduler/BlockPool once so timing excludes one-time import/init jitter.
        _run_trace(payload["warmup_trace"], model_config, check_invariants=False)

        trace_results: dict[str, Any] = {}
        for trace in traces:
            res = _run_trace(trace, model_config, check_invariants=check_invariants)
            trace_results[trace["name"]] = res

        determinism_repeat_tokens: int | None = None
        if run_determinism_repeat and traces:
            rep = _run_trace(traces[0], model_config, check_invariants=False)
            determinism_repeat_tokens = int(rep["recomputed_prefill_tokens"])

        probes = _run_behavioral_probes(probe_cfg) if check_invariants else {}

    out_payload = {
        "run_nonce": run_nonce,
        "traces": trace_results,
        "determinism_repeat_tokens": determinism_repeat_tokens,
        "probes": probes,
    }
    args.output.write_text(json.dumps(out_payload, ensure_ascii=False), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
