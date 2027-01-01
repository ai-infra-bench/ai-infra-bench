#!/usr/bin/env python3
"""Observation-only 2-phase interactive worker for vllm-coupled-chunked-prefill-lora-slo-scheduler.

Runs inside an isolated unprivileged process (uid=65534, env -i, python3 -I) with
the read-only candidate snapshot appended to sys.path. Communicates strictly via
dedicated step-by-step JSONL pipe file descriptors (--proto-in-fd / --proto-out-fd)
with stdout redirected to stderr before candidate code is imported.

Anti-clairvoyance protocol per step:
  1. Parent sends {"op": "step", "step": t, "arrivals": [...]} containing NO output_len.
  2. Worker adds arrivals to real vLLM V1 Scheduler, executes out = sched.schedule(),
     and sends {"event": "scheduled", ...} with exact scheduled tokens, active LoRA IDs,
     and preempted request IDs.
  3. Parent validates all causal/resource invariants and replies
     {"op": "step_output", "sampled_tokens": {req_id: [tok] | []}} (emitting EOS only
     when a request reaches its hidden output_len).
  4. Worker calls sched.update_from_output(out, ModelRunnerOutput(...)) and sends
     {"event": "step_done", ...} with finished_req_ids and free block count.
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
    LoRAConfig,
    ModelConfig,
    ParallelConfig,
    SchedulerConfig,
    VllmConfig,
)
from vllm.lora.request import LoRARequest
from vllm.sampling_params import SamplingParams
from vllm.v1.core.sched.scheduler import Scheduler
from vllm.v1.core.single_type_kv_cache_manager import FullAttentionManager
from vllm.v1.kv_cache_interface import AttentionSpec, KVCacheConfig, KVCacheGroup
from vllm.v1.outputs import ModelRunnerOutput
from vllm.v1.request import Request
from vllm.v1.structured_output import StructuredOutputManager

_EOS_TOKEN_ID = 31999
_HIDDEN_MAX_TOKENS = 512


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


def _build_scheduler(
    model_config: ModelConfig,
    *,
    block_size: int,
    num_gpu_blocks: int,
    max_num_seqs: int,
    max_num_batched_tokens: int,
    max_loras: int | None,
    policy: str = "fcfs",
) -> Scheduler:
    sc = SchedulerConfig(
        max_num_seqs=max_num_seqs,
        max_num_batched_tokens=max_num_batched_tokens,
        max_model_len=2048,
        enable_chunked_prefill=True,
        async_scheduling=False,
        watermark=0.0,
        is_encoder_decoder=False,
        policy=policy,
    )
    cc = CacheConfig(
        block_size=block_size,
        gpu_memory_utilization=0.9,
        cache_dtype="auto",
        enable_prefix_caching=False,
    )
    cc.num_gpu_blocks = num_gpu_blocks
    lc = LoRAConfig(max_loras=max_loras, max_lora_rank=16) if max_loras else None
    vc = VllmConfig(
        model_config=model_config,
        scheduler_config=sc,
        cache_config=cc,
        lora_config=lc,
        parallel_config=ParallelConfig(pipeline_parallel_size=1),
        device_config=DeviceConfig("cpu"),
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
        max_loras: int | None,
        policy: str,
    ) -> None:
        self.trace_id = trace_id
        self.block_size = block_size
        self.num_gpu_blocks = num_gpu_blocks
        self.sched = _build_scheduler(
            model_config,
            block_size=block_size,
            num_gpu_blocks=num_gpu_blocks,
            max_num_seqs=max_num_seqs,
            max_num_batched_tokens=max_num_batched_tokens,
            max_loras=max_loras,
            policy=policy,
        )
        self.pool = self.sched.kv_cache_manager.block_pool
        self.req_objs: dict[str, Request] = {}
        self.active_rids: set[str] = set()
        self._last_out: Any = None
        self._last_req_ids: list[str] = []

    def begin_step(self, step: int, arrivals: list[dict[str, Any]]) -> dict[str, Any]:
        for spec in arrivals:
            rid = str(spec["req_id"])
            lora_id = int(spec.get("lora_int_id", 0))
            lora_req = (
                LoRARequest(f"adapter_{lora_id}", lora_id, f"/tmp/lora_{lora_id}")
                if lora_id > 0
                else None
            )
            sp = SamplingParams(
                max_tokens=_HIDDEN_MAX_TOKENS,
                ignore_eos=False,
                stop_token_ids=[_EOS_TOKEN_ID],
            )
            req = Request(
                request_id=rid,
                prompt_token_ids=list(spec["prompt_token_ids"]),
                sampling_params=sp,
                pooling_params=None,
                lora_request=lora_req,
                priority=int(spec.get("priority", 0)),
                arrival_time=float(step),
            )
            self.req_objs[rid] = req
            self.active_rids.add(rid)
            self.sched.add_request(req)

        preempt_before = {
            rid: int(self.req_objs[rid].num_preemptions) for rid in self.active_rids
        }
        waiting_before = len(self.sched.waiting)
        running_before = len(self.sched.running)

        t0 = time.perf_counter()
        out = self.sched.schedule()
        t1 = time.perf_counter()
        sched_ms = (t1 - t0) * 1000.0

        self._last_out = out
        scheduled_tokens = {
            str(rid): int(ntok) for rid, ntok in out.num_scheduled_tokens.items()
        }
        self._last_req_ids = list(scheduled_tokens.keys())

        scheduled_loras: dict[str, int] = {}
        for rid in scheduled_tokens:
            req = self.req_objs.get(rid)
            if req is not None and req.lora_request is not None:
                scheduled_loras[rid] = int(req.lora_request.lora_int_id)
            else:
                scheduled_loras[rid] = 0

        preempted_req_ids = [
            rid
            for rid, cnt_b in preempt_before.items()
            if int(self.req_objs[rid].num_preemptions) > cnt_b
        ]
        scheduled_new_req_ids = [str(nr.req_id) for nr in out.scheduled_new_reqs]
        scheduled_cached_req_ids = [
            str(rid) for rid in out.scheduled_cached_reqs.req_ids
        ]

        return {
            "event": "scheduled",
            "step": int(step),
            "sched_ms": float(sched_ms),
            "waiting_before": int(waiting_before),
            "running_before": int(running_before),
            "running_after": int(len(self.sched.running)),
            "scheduled_tokens": scheduled_tokens,
            "scheduled_loras": scheduled_loras,
            "preempted_req_ids": preempted_req_ids,
            "scheduled_new_req_ids": scheduled_new_req_ids,
            "scheduled_cached_req_ids": scheduled_cached_req_ids,
        }

    def finish_step(self, step: int, sampled_tokens: dict[str, list[int]]) -> dict[str, Any]:
        req_ids = self._last_req_ids
        if req_ids:
            sampled_list = [list(sampled_tokens.get(rid, [])) for rid in req_ids]
            self.sched.update_from_output(
                self._last_out,
                ModelRunnerOutput(req_ids=req_ids, sampled_token_ids=sampled_list),
            )
        finished_req_ids: list[str] = []
        for rid in list(self.active_rids):
            if self.req_objs[rid].is_finished():
                finished_req_ids.append(rid)
                self.active_rids.discard(rid)
        return {
            "event": "step_done",
            "step": int(step),
            "finished_req_ids": sorted(finished_req_ids),
            "final_free_blocks": int(self.pool.get_num_free_blocks()),
            "remaining_active": len(self.active_rids),
        }


def _make_prompt(seed: int, length: int) -> list[int]:
    return [100 + ((seed * 97 + i * 13) % 28000) for i in range(length)]


def _run_contract_probes(model_config: ModelConfig, salt: int) -> dict[str, Any]:
    """Execute policy-agnostic Scheduler contract probes and return raw observations."""
    obs: dict[str, Any] = {}

    # Probe 1: plain non-LoRA FCFS ordering & completion
    s1 = _build_scheduler(
        model_config,
        block_size=16,
        num_gpu_blocks=64,
        max_num_seqs=1,
        max_num_batched_tokens=256,
        max_loras=None,
        policy="fcfs",
    )
    r1a = Request(
        f"p1a_{salt}", _make_prompt(salt + 1, 32),
        SamplingParams(max_tokens=16, ignore_eos=False, stop_token_ids=[_EOS_TOKEN_ID]),
        None, arrival_time=0.0,
    )
    r1b = Request(
        f"p1b_{salt}", _make_prompt(salt + 2, 32),
        SamplingParams(max_tokens=16, ignore_eos=False, stop_token_ids=[_EOS_TOKEN_ID]),
        None, arrival_time=0.1,
    )
    s1.add_request(r1a)
    s1.add_request(r1b)
    first_out = s1.schedule()
    p1_first_id = next(iter(first_out.num_scheduled_tokens.keys()), None)
    p1_first_toks = first_out.num_scheduled_tokens.get(p1_first_id, 0) if p1_first_id else 0
    if p1_first_id:
        s1.update_from_output(
            first_out, ModelRunnerOutput(req_ids=[p1_first_id], sampled_token_ids=[[_EOS_TOKEN_ID]])
        )
    second_out = s1.schedule()
    p1_second_id = next(iter(second_out.num_scheduled_tokens.keys()), None)
    if p1_second_id:
        s1.update_from_output(
            second_out, ModelRunnerOutput(req_ids=[p1_second_id], sampled_token_ids=[[_EOS_TOKEN_ID]])
        )
    obs["fcfs"] = {
        "first_is_a": p1_first_id == r1a.request_id,
        "first_toks": int(p1_first_toks),
        "second_is_b": p1_second_id == r1b.request_id,
        "both_finished": bool(r1a.is_finished() and r1b.is_finished()),
        "free_blocks_ok": int(s1.kv_cache_manager.block_pool.get_num_free_blocks()) == 63,
    }

    # Probe 2: plain non-LoRA PRIORITY ordering & completion
    s2 = _build_scheduler(
        model_config,
        block_size=16,
        num_gpu_blocks=64,
        max_num_seqs=1,
        max_num_batched_tokens=256,
        max_loras=None,
        policy="priority",
    )
    r2_low = Request(
        f"p2_low_{salt}", _make_prompt(salt + 3, 32),
        SamplingParams(max_tokens=16, ignore_eos=False, stop_token_ids=[_EOS_TOKEN_ID]),
        None, priority=5, arrival_time=0.0,
    )
    r2_high = Request(
        f"p2_high_{salt}", _make_prompt(salt + 4, 32),
        SamplingParams(max_tokens=16, ignore_eos=False, stop_token_ids=[_EOS_TOKEN_ID]),
        None, priority=-2, arrival_time=0.1,
    )
    s2.add_request(r2_low)
    s2.add_request(r2_high)
    p2_order: list[str] = []
    for _ in range(4):
        out = s2.schedule()
        if not out.num_scheduled_tokens:
            break
        rid = next(iter(out.num_scheduled_tokens.keys()))
        p2_order.append(rid)
        s2.update_from_output(
            out, ModelRunnerOutput(req_ids=[rid], sampled_token_ids=[[_EOS_TOKEN_ID]])
        )
    obs["priority"] = {
        "order_ok": p2_order == [r2_high.request_id, r2_low.request_id],
        "both_finished": bool(r2_low.is_finished() and r2_high.is_finished()),
        "free_blocks_ok": int(s2.kv_cache_manager.block_pool.get_num_free_blocks()) == 63,
    }

    # Probe 3: single long request chunked prefill completion
    s3 = _build_scheduler(
        model_config,
        block_size=16,
        num_gpu_blocks=64,
        max_num_seqs=2,
        max_num_batched_tokens=256,
        max_loras=None,
        policy="fcfs",
    )
    r3 = Request(
        f"p3_chunk_{salt}", _make_prompt(salt + 5, 600),
        SamplingParams(max_tokens=16, ignore_eos=False, stop_token_ids=[_EOS_TOKEN_ID]),
        None, arrival_time=0.0,
    )
    s3.add_request(r3)
    p3_steps = 0
    p3_toks = 0
    p3_gen = 0
    while not r3.is_finished() and p3_steps < 20:
        out = s3.schedule()
        nt = out.num_scheduled_tokens.get(r3.request_id, 0)
        if nt <= 0:
            break
        p3_toks += nt
        p3_steps += 1
        if r3.num_computed_tokens >= r3.num_tokens:
            p3_gen += 1
            tok = [_EOS_TOKEN_ID] if p3_gen >= 2 else [30100 + p3_gen]
            s3.update_from_output(out, ModelRunnerOutput(req_ids=[r3.request_id], sampled_token_ids=[tok]))
        else:
            s3.update_from_output(out, ModelRunnerOutput(req_ids=[r3.request_id], sampled_token_ids=[[]]))
    obs["chunked_prefill"] = {
        "finished": bool(r3.is_finished()),
        "steps": int(p3_steps),
        "total_tokens": int(p3_toks),
        "generated": int(p3_gen),
        "free_blocks_ok": int(s3.kv_cache_manager.block_pool.get_num_free_blocks()) == 63,
    }

    # Probe 4: preemption & resume integrity under tight KV blocks
    # 16 usable blocks (17 total - 1 null). Two 128-tok requests = 8 blocks each = 16 blocks total.
    # Decoding forces allocation of block 9 for r4a, triggering preemption of r4b!
    s4 = _build_scheduler(
        model_config,
        block_size=16,
        num_gpu_blocks=17,
        max_num_seqs=2,
        max_num_batched_tokens=256,
        max_loras=None,
        policy="fcfs",
    )
    r4a = Request(
        f"p4a_{salt}", _make_prompt(salt + 6, 128),
        SamplingParams(max_tokens=16, ignore_eos=False, stop_token_ids=[_EOS_TOKEN_ID]),
        None, arrival_time=0.0,
    )
    r4b = Request(
        f"p4b_{salt}", _make_prompt(salt + 7, 128),
        SamplingParams(max_tokens=16, ignore_eos=False, stop_token_ids=[_EOS_TOKEN_ID]),
        None, arrival_time=0.1,
    )
    s4.add_request(r4a)
    s4.add_request(r4b)
    p4_gen = {r4a.request_id: 0, r4b.request_id: 0}
    p4_steps = 0
    while (not r4a.is_finished() or not r4b.is_finished()) and p4_steps < 50:
        out = s4.schedule()
        rids = list(out.num_scheduled_tokens.keys())
        if not rids:
            break
        sampled_list = []
        for rid in rids:
            req = r4a if rid == r4a.request_id else r4b
            if req.num_computed_tokens >= req.num_tokens:
                p4_gen[rid] += 1
                tok = [_EOS_TOKEN_ID] if p4_gen[rid] >= 3 else [30200 + p4_gen[rid]]
                sampled_list.append(tok)
            else:
                sampled_list.append([])
        s4.update_from_output(out, ModelRunnerOutput(req_ids=rids, sampled_token_ids=sampled_list))
        p4_steps += 1
    obs["preemption_resume"] = {
        "both_finished": bool(r4a.is_finished() and r4b.is_finished()),
        "total_preemptions": int(r4a.num_preemptions + r4b.num_preemptions),
        "gen_counts_ok": p4_gen[r4a.request_id] == 3 and p4_gen[r4b.request_id] == 3,
        "free_blocks_ok": int(s4.kv_cache_manager.block_pool.get_num_free_blocks()) == 16,
    }

    return obs


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--proto-in-fd", required=True, type=int)
    parser.add_argument("--proto-out-fd", required=True, type=int)
    args = parser.parse_args()

    in_stream = os.fdopen(args.proto_in_fd, "rb")
    out_fd = args.proto_out_fd

    with tempfile.TemporaryDirectory(prefix="vllm-lora-worker-") as td:
        model_dir = _make_tiny_model(Path(td))
        model_config = ModelConfig(
            model=model_dir,
            dtype="float32",
            seed=42,
            skip_tokenizer_init=True,
            max_model_len=2048,
        )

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
                    max_loras=(int(msg["max_loras"]) if msg.get("max_loras") else None),
                    policy=str(msg.get("policy", "fcfs")),
                )
                _send_jsonl(out_fd, {"event": "trace_started", "trace_id": session.trace_id})
            elif op == "step":
                if session is None:
                    raise RuntimeError("step received with no active trace")
                obs = session.begin_step(int(msg["step"]), list(msg.get("arrivals", [])))
                _send_jsonl(out_fd, obs)
            elif op == "step_output":
                if session is None:
                    raise RuntimeError("step_output received with no active trace")
                obs = session.finish_step(int(msg["step"]), dict(msg.get("sampled_tokens", {})))
                _send_jsonl(out_fd, obs)
            elif op == "end_trace":
                session = None
                _send_jsonl(out_fd, {"event": "trace_ended"})
            elif op == "run_probes":
                probes = _run_contract_probes(model_config, int(msg.get("salt", 1)))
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
