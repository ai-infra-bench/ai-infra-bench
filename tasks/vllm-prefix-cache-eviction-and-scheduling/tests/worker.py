#!/usr/bin/env python3
"""Observation-only interactive unprivileged worker for vllm-prefix-cache-eviction-and-scheduling.

Runs inside an isolated unprivileged process (uid=65534, env -i, python3 -I) with
the read-only candidate snapshot appended to sys.path. Communicates strictly via
dedicated step-by-step JSONL pipe file descriptors (--proto-in-fd / --proto-out-fd)
with stdout redirected to stderr before candidate code is imported.

Never receives future arrivals, never decides pass/fail, never checks invariants,
and never writes reward or input/output files. Only executes the real vLLM V1
Scheduler, KVCacheManager, and BlockPool on each step's supplied arrivals and
reports raw per-step observations back to the trusted root parent (grade.py).
"""

from __future__ import annotations

import argparse
import json
import os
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

_DECODE_TOK_BASE = 30100
_DECODE_TOK_MOD = 1800  # stays in [30100, 31899] < vocab_size=32000 and disjoint from prompt [100, 30088]


def _serialize_hash(h: Any) -> str:
    if isinstance(h, (bytes, bytearray, memoryview)):
        return bytes(h).hex()
    return str(h)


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


def _snapshot_pool_hashes(pool: BlockPool) -> dict[str, list[list[Any]]]:
    snap: dict[str, list[list[Any]]] = {}
    for blk in pool.blocks:
        if blk.is_null or blk.block_hash is None:
            continue
        keys = [blk.block_hash]
        extra = pool.cached_block_hashes_by_block.get(blk.block_id)
        if extra:
            keys.extend(extra)
        serialized = [
            [int(get_group_id(k)), _serialize_hash(maybe_convert_block_hash(get_block_hash(k)))]
            for k in keys
        ]
        snap[str(int(blk.block_id))] = serialized
    return snap


def _snapshot_pool_raw_state(pool: BlockPool) -> dict[str, Any]:
    free_ids = [int(b.block_id) for b in pool.free_block_queue.get_all_free_blocks()]
    blocks_meta: list[list[Any]] = []
    for blk in pool.blocks[1:]:
        has_hash = blk.block_hash is not None
        hash_in_map = (
            bool(pool.cached_block_hash_to_block.contain(blk.block_hash, blk.block_id))
            if has_hash
            else False
        )
        blocks_meta.append([int(blk.block_id), int(blk.ref_cnt), bool(has_hash), hash_in_map])
    return {
        "num_gpu_blocks": int(pool.num_gpu_blocks),
        "null_block_ok": bool(pool.null_block.is_null and pool.null_block.block_id == 0),
        "free_block_ids": free_ids,
        "reported_free_count": int(pool.get_num_free_blocks()),
        "blocks_meta": blocks_meta,
    }


def _serialize_events(events: list[Any]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for ev in events:
        if isinstance(ev, BlockStored):
            g = int(ev.group_idx or 0)
            hashes = [[g, _serialize_hash(h)] for h in (ev.block_hashes or ())]
            out.append({"type": "stored", "hashes": hashes})
        elif isinstance(ev, BlockRemoved):
            g = int(ev.group_idx or 0)
            hashes = [[g, _serialize_hash(h)] for h in (ev.block_hashes or ())]
            out.append({"type": "removed", "hashes": hashes})
        elif isinstance(ev, AllBlocksCleared):
            out.append({"type": "cleared"})
    return out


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


class _EventRecorder:
    def __init__(self) -> None:
        self.events: list[Any] = []

    def publish(self, event_batch: Any) -> None:
        if getattr(event_batch, "events", None):
            self.events.extend(event_batch.events)

    def shutdown(self) -> None:
        pass


class _TraceSession:
    def __init__(
        self,
        model_config: ModelConfig,
        *,
        trace_id: str,
        block_size: int,
        num_gpu_blocks: int,
        max_num_seqs: int,
        max_num_batched_tokens: int,
        check_invariants: bool,
    ) -> None:
        self.trace_id = trace_id
        self.block_size = block_size
        self.num_gpu_blocks = num_gpu_blocks
        self.check_invariants = check_invariants
        self.sched = _build_scheduler(
            model_config,
            block_size=block_size,
            num_gpu_blocks=num_gpu_blocks,
            max_num_seqs=max_num_seqs,
            max_num_batched_tokens=max_num_batched_tokens,
        )
        self.pool = self.sched.kv_cache_manager.block_pool
        self.event_recorder = _EventRecorder()
        self.sched.kv_event_publisher = self.event_recorder
        self.hasher = get_request_block_hasher(block_size, sha256)
        self.req_objs: dict[str, Request] = {}
        self.active_rids: set[str] = set()
        self.next_tok_offset = 0

    def run_step(self, step: int, arrivals: list[dict[str, Any]]) -> dict[str, Any]:
        for spec in arrivals:
            rid = str(spec["req_id"])
            sp = SamplingParams(max_tokens=int(spec["max_tokens"]), ignore_eos=True)
            req = Request(
                request_id=rid,
                prompt_token_ids=list(spec["prompt_token_ids"]),
                sampling_params=sp,
                pooling_params=None,
                block_hasher=self.hasher,
                arrival_time=float(step),
            )
            self.req_objs[rid] = req
            self.active_rids.add(rid)
            self.sched.add_request(req)

        # Raw pre-step observations (used by trusted grade.py for work conservation & causality).
        head_waiting = self.sched.waiting.peek_request() if self.sched.waiting else None
        head_waiting_req_id = (
            str(head_waiting.request_id) if head_waiting is not None else None
        )
        head_waiting_is_plain = bool(
            head_waiting is not None
            and head_waiting.status == RequestStatus.WAITING
            and head_waiting.num_computed_tokens == 0
        )
        running_before = len(self.sched.running)
        free_before = int(self.pool.get_num_free_blocks())
        computed_before = {
            rid: int(self.req_objs[rid].num_computed_tokens) for rid in self.active_rids
        }
        preempt_before = {
            rid: int(self.req_objs[rid].num_preemptions) for rid in self.active_rids
        }

        t0 = time.perf_counter()
        out = self.sched.schedule()
        t1 = time.perf_counter()
        sched_ms = (t1 - t0) * 1000.0

        # Raw post-schedule observations (captured BEFORE update_from_output frees finished reqs).
        scheduled_tokens = {
            str(rid): int(ntok) for rid, ntok in out.num_scheduled_tokens.items()
        }
        scheduled_new_req_ids = [str(nr.req_id) for nr in out.scheduled_new_reqs]
        scheduled_cached_req_ids = [
            str(rid) for rid in out.scheduled_cached_reqs.req_ids
        ]
        preempted_req_ids = [
            rid
            for rid, cnt_b in preempt_before.items()
            if int(self.req_objs[rid].num_preemptions) > cnt_b
        ]
        computed_after = {
            rid: int(self.req_objs[rid].num_computed_tokens)
            for rid in scheduled_tokens
            if rid in self.req_objs
        }

        allocated_block_ids: dict[str, list[int]] = {}
        block_query_rids = self.active_rids | set(scheduled_tokens.keys())
        for rid in block_query_rids:
            if rid not in self.req_objs:
                continue
            groups = self.sched.kv_cache_manager.get_block_ids(rid)
            g0 = list(groups[0]) if groups else []
            if g0 or rid in scheduled_tokens:
                allocated_block_ids[rid] = [int(b) for b in g0]

        req_ids = list(scheduled_tokens.keys())
        sampled_map: dict[str, list[int]] = {}
        sampled_list: list[list[int]] = []
        for rid in req_ids:
            req = self.req_objs[rid]
            if req.num_computed_tokens >= req.num_tokens:
                self.next_tok_offset = (self.next_tok_offset + 1) % _DECODE_TOK_MOD
                tok = _DECODE_TOK_BASE + self.next_tok_offset
                sampled_map[rid] = [tok]
                sampled_list.append([tok])
            else:
                sampled_map[rid] = []
                sampled_list.append([])

        if req_ids:
            self.sched.update_from_output(
                out, ModelRunnerOutput(req_ids=req_ids, sampled_token_ids=sampled_list)
            )

        finished_req_ids: list[str] = []
        for rid in list(self.active_rids):
            if self.req_objs[rid].is_finished():
                finished_req_ids.append(rid)
                self.active_rids.discard(rid)

        events_raw = list(self.event_recorder.events)
        self.event_recorder.events.clear()
        events_raw.extend(self.pool.take_events())

        pool_hashes = _snapshot_pool_hashes(self.pool)
        events_json = _serialize_events(events_raw)
        pool_state = _snapshot_pool_raw_state(self.pool) if self.check_invariants else None

        return {
            "event": "step_obs",
            "step": int(step),
            "sched_ms": float(sched_ms),
            "head_waiting_req_id": head_waiting_req_id,
            "head_waiting_is_plain": head_waiting_is_plain,
            "running_before": int(running_before),
            "free_before": free_before,
            "computed_before": computed_before,
            "scheduled_tokens": scheduled_tokens,
            "scheduled_new_req_ids": scheduled_new_req_ids,
            "scheduled_cached_req_ids": scheduled_cached_req_ids,
            "preempted_req_ids": preempted_req_ids,
            "computed_after": computed_after,
            "allocated_block_ids": allocated_block_ids,
            "sampled_tokens": sampled_map,
            "finished_req_ids": finished_req_ids,
            "pool_hashes": pool_hashes,
            "events": events_json,
            "pool_state": pool_state,
            "final_free_blocks": int(self.pool.get_num_free_blocks()),
            "all_active_count": len(self.active_rids),
        }


def _run_behavioral_probes(probe_cfg: dict[str, Any]) -> dict[str, Any]:
    """Run policy-agnostic behavioral probes on BlockPool and return raw observations."""
    block_size = 16
    hasher = get_request_block_hasher(block_size, sha256)
    salt = int(probe_cfg["salt"])

    def mk_req(rid: str, seed_tag: int, n_blocks: int) -> Request:
        toks = [
            100 + ((salt + seed_tag * 97 + i * 13) % 25000)
            for i in range(n_blocks * block_size)
        ]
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
    pool1.touch(blks_a)
    pool1.free_blocks(reversed(blks_a))
    pool1.touch(blks_d)
    pool1.free_blocks(reversed(blks_d))
    pool1.free_blocks(reversed(blks_a))
    pool1.free_blocks(reversed(blks_b))
    pool1.free_blocks(reversed(blks_c))
    pool1.free_blocks(reversed(blks_d))
    pool1.take_events()

    deprio_ids = sorted(b.block_id for b in blks_d)
    pool1.deprioritize_blocks(blks_d)
    reallocated = pool1.get_new_blocks(2)
    reallocated_ids = sorted(b.block_id for b in reallocated)
    reallocated_ascending = [b.block_id for b in reallocated] == reallocated_ids
    ev_after_deprio = pool1.take_events()
    deprio_removed_count = sum(
        len(e.block_hashes) for e in ev_after_deprio if isinstance(e, BlockRemoved)
    )
    pool1.free_blocks(reversed(reallocated))
    pool1_state = _snapshot_pool_raw_state(pool1)

    # Probe 2: unpin_blocks on_reuse callback firing on exhaustion AND last-resort ordering
    pool2 = BlockPool(
        num_gpu_blocks=5,
        enable_caching=True,
        hash_block_size=block_size,
        enable_kv_cache_events=True,
    )
    u_blks = pool2.get_new_blocks(2)
    u_ids = sorted(b.block_id for b in u_blks)
    reused_seen: list[int] = []
    pool2.unpin_blocks(u_blks, on_reuse=lambda blk: reused_seen.append(blk.block_id))
    unpin_free_count = int(pool2.get_num_free_blocks())
    other_blks = pool2.get_new_blocks(2)
    unpin_reused_before_other = len(reused_seen) > 0 or not {
        b.block_id for b in other_blks
    }.isdisjoint(set(u_ids))
    forced_blks = pool2.get_new_blocks(2)
    reused_seen_sorted = sorted(reused_seen)
    pool2.free_blocks(reversed(other_blks))
    pool2.free_blocks(reversed(forced_blks))
    pool2_state = _snapshot_pool_raw_state(pool2)

    # Probe 3: reset_prefix_cache
    pool3 = BlockPool(
        num_gpu_blocks=5,
        enable_caching=True,
        hash_block_size=block_size,
        enable_kv_cache_events=True,
    )
    r_blks = pool3.get_new_blocks(2)
    r_ids = sorted(b.block_id for b in r_blks)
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
    reset_watcher_ids_sorted = sorted(reset_watcher_ids)
    reset_idempotent = pool3.reset_prefix_cache()
    pool3_state = _snapshot_pool_raw_state(pool3)

    return {
        "ascending_order_ok": bool(ascending_order_ok and reallocated_ascending),
        "deprio_ids": deprio_ids,
        "reallocated_ids": reallocated_ids,
        "deprio_removed_count": int(deprio_removed_count),
        "pool1_state": pool1_state,
        "unpin_free_count": unpin_free_count,
        "unpin_reused_before_other": bool(unpin_reused_before_other),
        "unpin_ids": u_ids,
        "unpin_reused_seen": reused_seen_sorted,
        "pool2_state": pool2_state,
        "reset_while_busy": reset_while_busy,
        "reset_when_idle": reset_when_idle,
        "reset_emitted_cleared": bool(reset_emitted_cleared),
        "reset_cache_empty": bool(reset_cache_empty),
        "reset_ids": r_ids,
        "reset_watcher_ids": reset_watcher_ids_sorted,
        "reset_idempotent": reset_idempotent,
        "pool3_state": pool3_state,
    }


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

        # Signal readiness only after candidate imports and ModelConfig succeed.
        _send_jsonl(out_fd, {"event": "ready"})

        session: _TraceSession | None = None
        while True:
            raw_line = in_stream.readline()
            if not raw_line:
                break
            msg = json.loads(raw_line.decode("utf-8"))
            op = msg.get("op")

            if op == "start_trace":
                session = _TraceSession(
                    model_config,
                    trace_id=str(msg["trace_id"]),
                    block_size=int(msg["block_size"]),
                    num_gpu_blocks=int(msg["num_gpu_blocks"]),
                    max_num_seqs=int(msg["max_num_seqs"]),
                    max_num_batched_tokens=int(msg["max_num_batched_tokens"]),
                    check_invariants=bool(msg.get("check_invariants", True)),
                )
                _send_jsonl(out_fd, {"event": "trace_started", "trace_id": session.trace_id})
            elif op == "step":
                if session is None:
                    raise RuntimeError("step received with no active trace")
                obs = session.run_step(int(msg["step"]), list(msg.get("arrivals", [])))
                _send_jsonl(out_fd, obs)
            elif op == "end_trace":
                session = None
                _send_jsonl(out_fd, {"event": "trace_ended"})
            elif op == "run_probes":
                probes = _run_behavioral_probes(dict(msg["probe_cfg"]))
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
