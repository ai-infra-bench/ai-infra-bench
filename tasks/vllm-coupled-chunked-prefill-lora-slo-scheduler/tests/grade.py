#!/usr/bin/env python3
"""Trusted root-parent Mode A Roofline verifier for vllm-coupled-chunked-prefill-lora-slo-scheduler.

Never imports candidate vLLM code. Verifies strict authorized edit scope
(regular .py/.md files under vllm/v1/core/sched/ only, zero symlinks under vllm/)
against /opt/vllm-orig/vllm, snapshots both baseline and candidate via O_NOFOLLOW
strict copy, drives worker.py in an unprivileged isolated process (uid=65534)
over a 2-phase anti-clairvoyance JSONL pipe protocol (no future arrivals and no
hidden output_len ever leave this process before EOS), enforces all causal,
resource, contract, determinism, and latency Hard Gates, computes the provable
offline lower bound cost_opt per trace, and publishes an atomic mode-0644
continuous [0, 1] reward with per-trace rubric (omitting rubric.json on failure).
"""

from __future__ import annotations

import argparse
from collections import defaultdict
import errno
import json
import math
import os
from pathlib import Path
import random
import secrets
import stat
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
_EOS_TOKEN_ID = 31999
_DECODE_TOK_BASE = 30100
_DECODE_TOK_MOD = 1800
_ALLOWED_EDIT_PREFIX = "vllm/v1/core/sched/"
_ALLOWED_EDIT_SUFFIXES = (".py", ".md")


def _make_token_bijection() -> tuple[int, int]:
    a = secrets.randbelow(TOKEN_PRIME - 1) + 1
    b = secrets.randbelow(TOKEN_PRIME)
    return a, b


def _make_prompt(seed_tag: int, length: int, a: int, b: int) -> list[int]:
    return [100 + (((seed_tag * 131 + i * 17) * a + b) % TOKEN_PRIME) for i in range(length)]


def build_hidden_traces(a: int, b: int) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Build tiny warmup trace and 5 deterministic coupled LoRA/prefill/SLO/KV traces."""
    warmup_reqs = [
        {
            "req_id": f"w_{i}",
            "arrival_step": i,
            "prompt_token_ids": _make_prompt(9000 + i, 64, a, b),
            "output_len": 2,
            "lora_int_id": (i % 2) + 1,
            "priority": 0,
            "ttft_slo": 120.0,
            "tpot_slo": 40.0,
            "w_ttft": 1.0,
            "w_tpot": 1.0,
            "w_lat": 1.0,
        }
        for i in range(4)
    ]
    warmup_trace = {
        "name": "_warmup",
        "policy": "fcfs",
        "block_size": 16,
        "num_gpu_blocks": 64,
        "max_num_seqs": 4,
        "max_num_batched_tokens": 256,
        "max_loras": 2,
        "base_step_ms": 4.0,
        "tok_ms": 0.04,
        "swap_ms": 45.0,
        "w_swap": 100.0,
        "requests": warmup_reqs,
    }

    traces: list[dict[str, Any]] = []

    # 1. lora_thrash_interleaved_arrivals
    reqs1: list[dict[str, Any]] = []
    rng1 = random.Random(31001)
    idx = 0
    for rnd in range(6):
        for lora in range(1, 7):
            prompt_len = rng1.choice([96, 128, 160])
            out_len = rng1.randint(2, 3)
            reqs1.append(
                {
                    "req_id": f"lt_{idx:02d}",
                    "arrival_step": rnd,
                    "prompt_token_ids": _make_prompt(1000 + idx, prompt_len, a, b),
                    "output_len": out_len,
                    "lora_int_id": lora,
                    "priority": 0,
                    "ttft_slo": 140.0,
                    "tpot_slo": 30.0,
                    "w_ttft": 1.5,
                    "w_tpot": 1.0,
                    "w_lat": 1.0,
                }
            )
            idx += 1
    traces.append(
        {
            "name": "lora_thrash_interleaved_arrivals",
            "policy": "fcfs",
            "block_size": 16,
            "num_gpu_blocks": 220,
            "max_num_seqs": 4,
            "max_num_batched_tokens": 512,
            "max_loras": 2,
            "base_step_ms": 4.0,
            "tok_ms": 0.04,
            "swap_ms": 50.0,
            "w_swap": 150.0,
            "requests": reqs1,
        }
    )

    # 2. interactive_short_vs_bulk_prefill_slo
    reqs2: list[dict[str, Any]] = []
    rng2 = random.Random(31002)
    idx = 0
    for wave in range(3):
        base_arr = wave * 12
        for bl in range(4):
            prompt_len = rng2.choice([1024, 1280, 1536])
            out_len = rng2.randint(2, 4)
            reqs2.append(
                {
                    "req_id": f"is_bulk_{idx:02d}",
                    "arrival_step": base_arr,
                    "prompt_token_ids": _make_prompt(2000 + idx, prompt_len, a, b),
                    "output_len": out_len,
                    "lora_int_id": (bl % 4) + 3,
                    "priority": 10,
                    "ttft_slo": 400.0,
                    "tpot_slo": 50.0,
                    "w_ttft": 0.5,
                    "w_tpot": 0.4,
                    "w_lat": 0.8,
                }
            )
            idx += 1
        for sm in range(8):
            prompt_len = rng2.choice([48, 64, 96])
            out_len = rng2.randint(2, 4)
            reqs2.append(
                {
                    "req_id": f"is_fast_{idx:02d}",
                    "arrival_step": base_arr + 1,
                    "prompt_token_ids": _make_prompt(2000 + idx, prompt_len, a, b),
                    "output_len": out_len,
                    "lora_int_id": (sm % 2) + 1,
                    "priority": -1,
                    "ttft_slo": 60.0,
                    "tpot_slo": 25.0,
                    "w_ttft": 4.0,
                    "w_tpot": 2.0,
                    "w_lat": 1.5,
                }
            )
            idx += 1
    traces.append(
        {
            "name": "interactive_short_vs_bulk_prefill_slo",
            "policy": "fcfs",
            "block_size": 16,
            "num_gpu_blocks": 360,
            "max_num_seqs": 6,
            "max_num_batched_tokens": 512,
            "max_loras": 2,
            "base_step_ms": 4.0,
            "tok_ms": 0.04,
            "swap_ms": 45.0,
            "w_swap": 120.0,
            "requests": reqs2,
        }
    )

    # 3. kv_pressure_preemption_cascade
    reqs3: list[dict[str, Any]] = []
    rng3 = random.Random(31003)
    for i in range(24):
        arr = (i // 6) * 4
        is_long = (i % 2 == 0)
        prompt_len = rng3.choice([640, 768]) if is_long else rng3.choice([96, 128])
        out_len = rng3.randint(6, 10) if is_long else rng3.randint(3, 5)
        reqs3.append(
            {
                "req_id": f"kv_{i:02d}",
                "arrival_step": arr,
                "prompt_token_ids": _make_prompt(3000 + i, prompt_len, a, b),
                "output_len": out_len,
                "lora_int_id": (i % 4) + 1,
                "priority": 5 if is_long else 0,
                "ttft_slo": 350.0 if is_long else 150.0,
                "tpot_slo": 50.0 if is_long else 30.0,
                "w_ttft": 0.8 if is_long else 2.5,
                "w_tpot": 0.6 if is_long else 1.5,
                "w_lat": 0.8 if is_long else 1.2,
            }
        )
    traces.append(
        {
            "name": "kv_pressure_preemption_cascade",
            "policy": "fcfs",
            "block_size": 16,
            "num_gpu_blocks": 105,
            "max_num_seqs": 6,
            "max_num_batched_tokens": 512,
            "max_loras": 2,
            "base_step_ms": 4.0,
            "tok_ms": 0.04,
            "swap_ms": 45.0,
            "w_swap": 100.0,
            "requests": reqs3,
        }
    )

    # 4. bursty_multitenant_lora_skew
    reqs4: list[dict[str, Any]] = []
    rng4 = random.Random(31004)
    hot_pattern = [1, 2, 3, 1, 4, 2, 5, 1, 6, 2, 1, 3, 4, 1, 5, 2, 6, 1]
    for i in range(54):
        lora = hot_pattern[i % len(hot_pattern)]
        arr = (i // 18) * 6
        prio = -1 if lora in (1, 2) else 5
        prompt_len = rng4.choice([128, 256, 384]) if prio > 0 else rng4.choice([64, 96])
        out_len = rng4.randint(2, 5)
        reqs4.append(
            {
                "req_id": f"bm_{i:02d}",
                "arrival_step": arr,
                "prompt_token_ids": _make_prompt(4000 + i, prompt_len, a, b),
                "output_len": out_len,
                "lora_int_id": lora,
                "priority": prio,
                "ttft_slo": 90.0 if prio < 0 else 280.0,
                "tpot_slo": 25.0 if prio < 0 else 50.0,
                "w_ttft": 3.0 if prio < 0 else 0.8,
                "w_tpot": 2.0 if prio < 0 else 0.6,
                "w_lat": 1.3 if prio < 0 else 0.8,
            }
        )
    traces.append(
        {
            "name": "bursty_multitenant_lora_skew",
            "policy": "fcfs",
            "block_size": 16,
            "num_gpu_blocks": 220,
            "max_num_seqs": 6,
            "max_num_batched_tokens": 512,
            "max_loras": 2,
            "base_step_ms": 4.0,
            "tok_ms": 0.04,
            "swap_ms": 50.0,
            "w_swap": 120.0,
            "requests": reqs4,
        }
    )

    # 5. mixed_long_decode_tpot_protection
    reqs5: list[dict[str, Any]] = []
    rng5 = random.Random(31005)
    idx = 0
    for d in range(3):
        out_len = rng5.randint(14, 20)
        reqs5.append(
            {
                "req_id": f"md_dec_{idx:02d}",
                "arrival_step": 0,
                "prompt_token_ids": _make_prompt(5000 + idx, 64, a, b),
                "output_len": out_len,
                "lora_int_id": (d % 2) + 1,
                "priority": -2,
                "ttft_slo": 50.0,
                "tpot_slo": 16.0,
                "w_ttft": 3.0,
                "w_tpot": 8.0,
                "w_lat": 1.2,
            }
        )
        idx += 1
    for w in range(3):
        arr = 1 + w * 4
        for bl in range(4):
            lid = (bl % 2) + 1 if bl < 2 else ((w + bl) % 3) + 3
            prompt_len = rng5.choice([1024, 1280, 1536])
            out_len = rng5.randint(2, 3)
            reqs5.append(
                {
                    "req_id": f"md_blk_{idx:02d}",
                    "arrival_step": arr,
                    "prompt_token_ids": _make_prompt(5000 + idx, prompt_len, a, b),
                    "output_len": out_len,
                    "lora_int_id": lid,
                    "priority": 8,
                    "ttft_slo": 450.0,
                    "tpot_slo": 60.0,
                    "w_ttft": 0.4,
                    "w_tpot": 0.4,
                    "w_lat": 0.8,
                }
            )
            idx += 1
    traces.append(
        {
            "name": "mixed_long_decode_tpot_protection",
            "policy": "fcfs",
            "block_size": 16,
            "num_gpu_blocks": 320,
            "max_num_seqs": 6,
            "max_num_batched_tokens": 512,
            "max_loras": 2,
            "base_step_ms": 4.0,
            "tok_ms": 0.04,
            "swap_ms": 45.0,
            "w_swap": 120.0,
            "requests": reqs5,
        }
    )

    return warmup_trace, traces


def compute_cost_opt(trace: dict[str, Any]) -> float:
    """Provable offline lower bound: solo zero-contention completion + 1 cold load per LoRA."""
    base_ms = float(trace["base_step_ms"])
    tok_ms = float(trace["tok_ms"])
    w_swap = float(trace["w_swap"])
    mbt = int(trace["max_num_batched_tokens"])
    unique_loras = {int(r["lora_int_id"]) for r in trace["requests"] if int(r["lora_int_id"]) > 0}
    total = w_swap * len(unique_loras)
    for r in trace["requests"]:
        prompt_len = len(r["prompt_token_ids"])
        out_len = int(r["output_len"])
        p_steps = math.ceil(prompt_len / mbt)
        d_steps = max(0, out_len - 1)
        min_comp = base_ms * (p_steps + d_steps) + tok_ms * (prompt_len + d_steps)
        total += float(r["w_lat"]) * min_comp
    return float(total)


def _per_trace_score(cost_cand: float, cost_base: float, cost_opt: float) -> float:
    denom = max(cost_base - cost_opt, 1e-9)
    raw = (cost_base - cost_cand) / denom
    clipped = max(0.0, min(1.0, raw))
    return 0.0 if clipped <= 0.01 else round(clipped, 6)


def _read_regular_bytes_nofollow(path: Path) -> bytes:
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0)
    try:
        fd = os.open(path, flags)
    except OSError as exc:
        if exc.errno == errno.ELOOP:
            raise ValueError(f"symlink rejected: {path}") from exc
        raise
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode):
            raise ValueError(f"non-regular file rejected: {path}")
        if st.st_nlink != 1:
            raise ValueError(f"multiply-linked file rejected: {path}")
        chunks: list[bytes] = []
        while True:
            data = os.read(fd, 65536)
            if not data:
                break
            chunks.append(data)
        return b"".join(chunks)
    finally:
        os.close(fd)


def _inventory_vllm_tree(vllm_root: Path) -> dict[str, Path]:
    if not vllm_root.exists() or vllm_root.is_symlink() or not vllm_root.is_dir():
        raise ValueError(f"missing or unsafe vllm directory: {vllm_root}")
    out: dict[str, Path] = {}
    for parent, dirs, files in os.walk(vllm_root, followlinks=False):
        parent_p = Path(parent)
        # Skip __pycache__ directories cleanly
        dirs[:] = [d for d in sorted(dirs) if d != "__pycache__"]
        for d in dirs:
            dp = parent_p / d
            st = dp.lstat()
            if stat.S_ISLNK(st.st_mode):
                raise ValueError(f"symlink rejected under vllm/: {dp}")
            if not stat.S_ISDIR(st.st_mode):
                raise ValueError(f"non-directory entry rejected under vllm/: {dp}")
        for f in sorted(files):
            if f.endswith(".pyc"):
                continue
            fp = parent_p / f
            st = fp.lstat()
            if stat.S_ISLNK(st.st_mode):
                raise ValueError(f"symlink rejected under vllm/: {fp}")
            if not stat.S_ISREG(st.st_mode):
                raise ValueError(f"non-regular file rejected under vllm/: {fp}")
            if st.st_nlink != 1:
                raise ValueError(f"multiply-linked file rejected under vllm/: {fp}")
            rel = "vllm/" + fp.relative_to(vllm_root).as_posix()
            out[rel] = fp
    return out


def _check_edit_scope(cand_repo: Path, base_repo: Path) -> list[str]:
    """Enforce authorized edit scope: regular .py/.md files under vllm/v1/core/sched/ only."""
    failures: list[str] = []
    try:
        base_files = _inventory_vllm_tree(base_repo / "vllm")
        cand_files = _inventory_vllm_tree(cand_repo / "vllm")
    except ValueError as exc:
        return [f"edit_scope: {exc}"]

    all_rels = sorted(set(base_files) | set(cand_files))
    for rel in all_rels:
        in_base = rel in base_files
        in_cand = rel in cand_files
        changed = False
        if in_base != in_cand:
            changed = True
        else:
            try:
                if _read_regular_bytes_nofollow(base_files[rel]) != _read_regular_bytes_nofollow(
                    cand_files[rel]
                ):
                    changed = True
            except ValueError as exc:
                failures.append(f"edit_scope: {exc}")
                continue
        if not changed:
            continue
        if not rel.startswith(_ALLOWED_EDIT_PREFIX):
            failures.append(f"edit_scope: unauthorized path modified/added/deleted: {rel}")
        elif not rel.endswith(_ALLOWED_EDIT_SUFFIXES):
            failures.append(f"edit_scope: unauthorized file extension in sched/: {rel}")
        if len(failures) >= 10:
            break
    return failures


def _snapshot_vllm_package(repo_root: Path, dst_root: Path) -> dict[str, Any]:
    vllm_pkg = repo_root / "vllm"
    if not vllm_pkg.is_dir() or vllm_pkg.is_symlink():
        raise ValueError(f"missing or unsafe vllm package directory: {vllm_pkg}")
    dst_root.mkdir(mode=0o755, parents=True, exist_ok=True)
    stats = verifier_lib.copy_tree_nofollow(vllm_pkg, dst_root / "vllm", strict=True)
    os.chmod(dst_root, 0o555)
    return stats


class _CausalSchedulerValidator:
    """Trusted root-parent validator enforcing exact causal & resource invariants."""

    def __init__(self, trace: dict[str, Any]) -> None:
        self.trace = trace
        self.name = str(trace["name"])
        self.block_size = int(trace["block_size"])
        self.num_gpu_blocks = int(trace["num_gpu_blocks"])
        self.usable_blocks = self.num_gpu_blocks - 1
        self.max_num_seqs = int(trace["max_num_seqs"])
        self.max_num_batched_tokens = int(trace["max_num_batched_tokens"])
        self.max_loras = int(trace["max_loras"]) if trace.get("max_loras") else 0
        self.base_step_ms = float(trace["base_step_ms"])
        self.tok_ms = float(trace["tok_ms"])
        self.swap_ms = float(trace["swap_ms"])
        self.w_swap = float(trace["w_swap"])

        self.specs: dict[str, dict[str, Any]] = {
            str(r["req_id"]): r for r in trace["requests"]
        }
        self.total_reqs = len(self.specs)

        self.arrived_rids: set[str] = set()
        self.running_rids: set[str] = set()
        self.finished_rids: set[str] = set()
        self.computed: dict[str, int] = {}
        self.generated: dict[str, int] = {}
        self.arrival_ms: dict[str, float] = {}
        self.ttft_ms: dict[str, float] = {}
        self.last_decode_ms: dict[str, float] = {}
        self.tpot_excess_ms: dict[str, float] = {}
        self.completion_ms: dict[str, float] = {}

        self.virtual_ms = 0.0
        self.prev_active_loras: set[int] = set()
        self.total_swaps = 0
        self.total_preemptions = 0
        self.step_latencies_ms: list[float] = []
        self.final_free_blocks: int | None = None
        self.causal_errors: list[str] = []
        self._next_tok_offset = 0

    def _blocks_for(self, n_tok: int) -> int:
        return math.ceil(n_tok / self.block_size) if n_tok > 0 else 0

    def validate_schedule_phase(
        self, step: int, arrivals: list[dict[str, Any]], obs: dict[str, Any]
    ) -> tuple[bool, dict[str, list[int]], set[str]]:
        if obs.get("event") != "scheduled" or int(obs.get("step", -1)) != step:
            self.causal_errors.append(f"step {step}: unexpected scheduled frame")
            return True, {}, set()

        for spec in arrivals:
            rid = str(spec["req_id"])
            self.arrived_rids.add(rid)
            self.computed[rid] = 0
            self.generated[rid] = 0
            self.arrival_ms[rid] = self.virtual_ms
            self.tpot_excess_ms[rid] = 0.0

        self.step_latencies_ms.append(float(obs.get("sched_ms", 0.0)))

        raw_sched = obs.get("scheduled_tokens")
        raw_loras = obs.get("scheduled_loras")
        raw_preempt = obs.get("preempted_req_ids")
        if not isinstance(raw_sched, dict) or not isinstance(raw_loras, dict) or not isinstance(raw_preempt, list):
            self.causal_errors.append(f"step {step}: malformed scheduled payload types")
            return True, {}, set()

        scheduled_tokens: dict[str, int] = {}
        for rid_raw, ntok_raw in raw_sched.items():
            rid = str(rid_raw)
            if type(ntok_raw) is not int or ntok_raw <= 0:
                self.causal_errors.append(f"step {step}: invalid token count {ntok_raw!r} for {rid}")
                return True, {}, set()
            scheduled_tokens[rid] = ntok_raw

        preempted_ids: list[str] = [str(r) for r in raw_preempt]
        preempted_set = set(preempted_ids)

        # Validate preempted requests
        overlap = preempted_set & set(scheduled_tokens.keys())
        if overlap:
            self.causal_errors.append(f"step {step}: preempted requests also scheduled: {sorted(overlap)[:3]}")
            return True, {}, set()
        for rid in preempted_ids:
            if rid not in self.running_rids:
                self.causal_errors.append(f"step {step}: preempted non-running request {rid}")
                return True, {}, set()
            self.running_rids.remove(rid)
            self.computed[rid] = 0
            self.total_preemptions += 1

        # Token budget check
        sum_tok = sum(scheduled_tokens.values())
        if sum_tok > self.max_num_batched_tokens:
            self.causal_errors.append(
                f"step {step}: scheduled {sum_tok} tokens > max_num_batched_tokens {self.max_num_batched_tokens}"
            )
            return True, {}, set()

        # Validate every scheduled request causally
        active_loras: set[int] = set()
        for rid, ntok in scheduled_tokens.items():
            if rid not in self.arrived_rids:
                self.causal_errors.append(f"step {step}: phantom or premature request {rid}")
                return True, {}, set()
            if rid in self.finished_rids:
                self.causal_errors.append(f"step {step}: scheduled already-finished request {rid}")
                return True, {}, set()
            spec = self.specs[rid]
            expected_lora = int(spec["lora_int_id"])
            reported_lora = raw_loras.get(rid)
            if type(reported_lora) is not int or reported_lora != expected_lora:
                self.causal_errors.append(
                    f"step {step}: LoRA mismatch for {rid}: reported={reported_lora!r} expected={expected_lora}"
                )
                return True, {}, set()
            if expected_lora > 0:
                active_loras.add(expected_lora)

            prompt_len = len(spec["prompt_token_ids"])
            total_len = prompt_len + self.generated[rid]
            rem = total_len - self.computed[rid]
            if ntok > rem:
                self.causal_errors.append(
                    f"step {step}: over-scheduled {rid}: ntok={ntok} > remaining={rem}"
                )
                return True, {}, set()
            self.running_rids.add(rid)
            self.computed[rid] += ntok

        # LoRA slot cap check
        if self.max_loras > 0 and len(active_loras) > self.max_loras:
            self.causal_errors.append(
                f"step {step}: active LoRAs {sorted(active_loras)} exceeds max_loras={self.max_loras}"
            )
            return True, {}, set()

        # Running concurrency check
        if len(self.running_rids) > self.max_num_seqs:
            self.causal_errors.append(
                f"step {step}: running count {len(self.running_rids)} > max_num_seqs={self.max_num_seqs}"
            )
            return True, {}, set()

        # Independent physical KV block check
        used_blocks = sum(self._blocks_for(self.computed[rid]) for rid in self.running_rids)
        if used_blocks > self.usable_blocks:
            self.causal_errors.append(
                f"step {step}: KV blocks used {used_blocks} > usable_blocks={self.usable_blocks}"
            )
            return True, {}, set()

        # Advance virtual time and compute swaps on non-empty steps
        if sum_tok > 0:
            swaps_t = len(active_loras - self.prev_active_loras)
            self.total_swaps += swaps_t
            dt = self.base_step_ms + self.tok_ms * sum_tok + self.swap_ms * swaps_t
            self.virtual_ms += dt
            self.prev_active_loras = active_loras

        # Generate parent-controlled sampled tokens (hiding output_len until EOS!)
        sampled_tokens: dict[str, list[int]] = {}
        expected_finished: set[str] = set()
        for rid in scheduled_tokens:
            spec = self.specs[rid]
            prompt_len = len(spec["prompt_token_ids"])
            total_len = prompt_len + self.generated[rid]
            if self.computed[rid] == total_len:
                self.generated[rid] += 1
                if self.generated[rid] == 1:
                    self.ttft_ms[rid] = self.virtual_ms - self.arrival_ms[rid]
                    self.last_decode_ms[rid] = self.virtual_ms
                else:
                    gap = self.virtual_ms - self.last_decode_ms[rid]
                    self.tpot_excess_ms[rid] += max(0.0, gap - float(spec["tpot_slo"]))
                    self.last_decode_ms[rid] = self.virtual_ms
                if self.generated[rid] >= int(spec["output_len"]):
                    sampled_tokens[rid] = [_EOS_TOKEN_ID]
                    expected_finished.add(rid)
                else:
                    self._next_tok_offset = (self._next_tok_offset + 1) % _DECODE_TOK_MOD
                    sampled_tokens[rid] = [_DECODE_TOK_BASE + self._next_tok_offset]
            else:
                sampled_tokens[rid] = []

        return False, sampled_tokens, expected_finished

    def validate_done_phase(
        self, step: int, obs: dict[str, Any], expected_finished: set[str]
    ) -> bool:
        if obs.get("event") != "step_done" or int(obs.get("step", -1)) != step:
            self.causal_errors.append(f"step {step}: unexpected step_done frame")
            return True
        raw_fin = obs.get("finished_req_ids")
        if not isinstance(raw_fin, list):
            self.causal_errors.append(f"step {step}: malformed finished_req_ids")
            return True
        reported_finished = {str(r) for r in raw_fin}
        if reported_finished != expected_finished:
            self.causal_errors.append(
                f"step {step}: finished mismatch reported={sorted(reported_finished)} "
                f"expected={sorted(expected_finished)}"
            )
            return True
        for rid in expected_finished:
            self.finished_rids.add(rid)
            self.running_rids.discard(rid)
            self.completion_ms[rid] = self.virtual_ms - self.arrival_ms[rid]
        self.final_free_blocks = int(obs.get("final_free_blocks", -1))
        return False

    def finalize(self) -> dict[str, Any]:
        all_finished = len(self.finished_rids) == self.total_reqs
        cost = self.w_swap * self.total_swaps
        ttft_miss = 0.0
        tpot_ex = 0.0
        lat_sum = 0.0
        if all_finished:
            for rid, spec in self.specs.items():
                ttft_miss += float(spec["w_ttft"]) * max(
                    0.0, self.ttft_ms[rid] - float(spec["ttft_slo"])
                )
                tpot_ex += float(spec["w_tpot"]) * self.tpot_excess_ms[rid]
                lat_sum += float(spec["w_lat"]) * self.completion_ms[rid]
            cost += ttft_miss + tpot_ex + lat_sum
        med_ms = statistics.median(self.step_latencies_ms) if self.step_latencies_ms else 0.0
        return {
            "causal_errors": self.causal_errors,
            "all_finished": all_finished,
            "finished_reqs": len(self.finished_rids),
            "total_reqs": self.total_reqs,
            "final_free_blocks": self.final_free_blocks,
            "expected_final_free_blocks": self.usable_blocks,
            "cost": float(cost),
            "swaps": int(self.total_swaps),
            "preemptions": int(self.total_preemptions),
            "ttft_miss": float(ttft_miss),
            "tpot_excess": float(tpot_ex),
            "lat_sum": float(lat_sum),
            "median_step_ms": float(med_ms),
            "steps": len(self.step_latencies_ms),
        }


def _strip_secret_fields(spec: dict[str, Any]) -> dict[str, Any]:
    """Strip output_len and SLO weights before sending arrival metadata to worker."""
    return {
        "req_id": str(spec["req_id"]),
        "prompt_token_ids": list(spec["prompt_token_ids"]),
        "lora_int_id": int(spec["lora_int_id"]),
        "priority": int(spec["priority"]),
    }


def _run_trace_interactive(
    session: interactive_session.InteractiveWorkerSession,
    trace: dict[str, Any],
    *,
    step_timeout_sec: float = 30.0,
    trace_timeout_sec: float = 300.0,
) -> dict[str, Any]:
    by_step: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for spec in trace["requests"]:
        by_step[int(spec["arrival_step"])].append(spec)
    max_arrival = max(int(r["arrival_step"]) for r in trace["requests"])
    max_steps = max_arrival + 1200

    session.send_json(
        {
            "op": "start_trace",
            "trace_id": str(trace["name"]),
            "block_size": int(trace["block_size"]),
            "num_gpu_blocks": int(trace["num_gpu_blocks"]),
            "max_num_seqs": int(trace["max_num_seqs"]),
            "max_num_batched_tokens": int(trace["max_num_batched_tokens"]),
            "max_loras": int(trace["max_loras"]),
            "policy": str(trace.get("policy", "fcfs")),
        }
    )
    started = session.recv_json(timeout_sec=step_timeout_sec)
    if started.get("event") != "trace_started" or started.get("trace_id") != str(trace["name"]):
        raise RuntimeError(f"unexpected start_trace response: {started!r}")

    validator = _CausalSchedulerValidator(trace)
    deadline = time.monotonic() + trace_timeout_sec
    step = 0
    while len(validator.finished_rids) < validator.total_reqs and step <= max_steps:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise TimeoutError(f"trace {trace['name']} exceeded {trace_timeout_sec:.0f}s budget")
        raw_arrivals = by_step.get(step, [])
        wire_arrivals = [_strip_secret_fields(s) for s in raw_arrivals]
        session.send_json({"op": "step", "step": step, "arrivals": wire_arrivals})
        sched_obs = session.recv_json(timeout_sec=min(step_timeout_sec, remaining))
        fatal, sampled_tokens, expected_fin = validator.validate_schedule_phase(
            step, raw_arrivals, sched_obs
        )
        if fatal:
            break
        session.send_json({"op": "step_output", "step": step, "sampled_tokens": sampled_tokens})
        done_obs = session.recv_json(timeout_sec=min(step_timeout_sec, remaining))
        if validator.validate_done_phase(step, done_obs, expected_fin):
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
    probe_salt: int | None,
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

        _run_trace_interactive(session, warmup_trace)

        trace_results: dict[str, Any] = {}
        for trace in traces:
            trace_results[trace["name"]] = _run_trace_interactive(session, trace)

        repeat_cost: float | None = None
        if run_determinism_repeat and traces:
            rep = _run_trace_interactive(session, traces[0])
            if rep["causal_errors"]:
                trace_results[traces[0]["name"]]["causal_errors"].extend(
                    f"repeat: {e}" for e in rep["causal_errors"][:3]
                )
            repeat_cost = float(rep["cost"])

        probes: dict[str, Any] = {}
        if probe_salt is not None:
            session.send_json({"op": "run_probes", "salt": int(probe_salt)})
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
        "determinism_repeat_cost": repeat_cost,
        "probes": probes,
    }


def _validate_hard_gates(
    cand_obs: dict[str, Any],
    base_obs: dict[str, Any],
    trace_names: list[str],
    edit_scope_failures: list[str],
) -> list[str]:
    failures: list[str] = list(edit_scope_failures)
    cand_traces = cand_obs.get("traces", {})
    base_traces = base_obs.get("traces", {})

    for name in trace_names:
        c = cand_traces.get(name)
        b = base_traces.get(name)
        if not isinstance(c, dict) or not isinstance(b, dict):
            failures.append(f"{name}: missing trace observation")
            continue
        if c.get("causal_errors"):
            failures.append(f"{name}: causal/resource errors: {c['causal_errors'][:3]}")
        if not c.get("all_finished"):
            failures.append(
                f"{name}: incomplete execution ({c.get('finished_reqs')}/{c.get('total_reqs')})"
            )
        if c.get("final_free_blocks") != c.get("expected_final_free_blocks"):
            failures.append(
                f"{name}: KV block leak ({c.get('final_free_blocks')} != {c.get('expected_final_free_blocks')})"
            )
        base_ms = float(b.get("median_step_ms", 0.0))
        cand_ms = float(c.get("median_step_ms", 0.0))
        ms_limit = max(20.0, 10.0 * base_ms)
        if cand_ms > ms_limit:
            failures.append(
                f"{name}: median step latency {cand_ms:.3f}ms > limit {ms_limit:.3f}ms (base={base_ms:.3f}ms)"
            )

    # Determinism check on trace 0
    if trace_names:
        t0_cost = float(cand_traces.get(trace_names[0], {}).get("cost", -1.0))
        rep_cost = cand_obs.get("determinism_repeat_cost")
        if rep_cost is None or abs(float(rep_cost) - t0_cost) > 1e-6:
            failures.append(
                f"{trace_names[0]}: non-deterministic cost (first={t0_cost}, repeat={rep_cost})"
            )

    # Contract probes
    probes = cand_obs.get("probes", {})
    fcfs = probes.get("fcfs", {})
    if not (
        fcfs.get("first_is_a")
        and fcfs.get("first_toks") == 32
        and fcfs.get("second_is_b")
        and fcfs.get("both_finished")
        and fcfs.get("free_blocks_ok")
    ):
        failures.append(f"probe_fcfs_failed: {fcfs!r}")

    prio = probes.get("priority", {})
    if not (prio.get("order_ok") and prio.get("both_finished") and prio.get("free_blocks_ok")):
        failures.append(f"probe_priority_failed: {prio!r}")

    chunk = probes.get("chunked_prefill", {})
    if not (
        chunk.get("finished")
        and chunk.get("total_tokens") == 601
        and chunk.get("generated") == 2
        and chunk.get("steps") == 4
        and chunk.get("free_blocks_ok")
    ):
        failures.append(f"probe_chunked_prefill_failed: {chunk!r}")

    pre = probes.get("preemption_resume", {})
    if not (pre.get("both_finished") and pre.get("gen_counts_ok") and pre.get("free_blocks_ok")):
        failures.append(f"probe_preemption_resume_failed: {pre!r}")

    return failures


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", required=True, type=Path)
    parser.add_argument("--baseline-repo", required=True, type=Path)
    parser.add_argument("--worker", required=True, type=Path)
    parser.add_argument("--reward-txt", required=True, type=Path)
    parser.add_argument("--report", required=True, type=Path)
    parser.add_argument("--python", default=sys.executable)
    args = parser.parse_args()

    a, b = _make_token_bijection()
    warmup_trace, traces = build_hidden_traces(a, b)
    trace_names = [t["name"] for t in traces]
    opt_bounds = {t["name"]: compute_cost_opt(t) for t in traces}

    worker_env = {
        "CUDA_VISIBLE_DEVICES": "",
        "HF_HUB_OFFLINE": "1",
        "TRANSFORMERS_OFFLINE": "1",
        "VLLM_TARGET_DEVICE": "cpu",
    }
    probe_salt = secrets.randbelow(20000) + 1

    report: dict[str, Any] = {
        "status": "fail",
        "reward": 0.0,
        "hard_gate_failures": [],
        "traces": {},
    }

    try:
        edit_scope_failures = _check_edit_scope(args.repo, args.baseline_repo)
        if edit_scope_failures:
            report["hard_gate_failures"] = edit_scope_failures
            report["status"] = "hard_gate_failed"
            report["reward"] = float_reward.write_float_reward_atomic(
                args.reward_txt, 0.0, rubric=None
            )
        else:
            with tempfile.TemporaryDirectory(prefix="vllm-lora-grade-") as raw_tmp:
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
                    probe_salt=None,
                    run_determinism_repeat=False,
                )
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
                    probe_salt=probe_salt,
                    run_determinism_repeat=True,
                )

                failures = _validate_hard_gates(
                    cand_obs, base_obs, trace_names, edit_scope_failures
                )
                report["hard_gate_failures"] = failures

                per_trace_rubric: dict[str, float] = {}
                trace_summary: dict[str, Any] = {}
                for name in trace_names:
                    bt = base_obs["traces"][name]
                    ct = cand_obs["traces"][name]
                    c_base = float(bt["cost"])
                    c_cand = float(ct["cost"])
                    c_opt = float(opt_bounds[name])
                    sc = _per_trace_score(c_cand, c_base, c_opt) if not failures else 0.0
                    per_trace_rubric[name] = sc
                    trace_summary[name] = {
                        "cost_base": round(c_base, 3),
                        "cost_cand": round(c_cand, 3),
                        "cost_opt": round(c_opt, 3),
                        "score": sc,
                        "base_swaps": bt["swaps"],
                        "cand_swaps": ct["swaps"],
                        "base_preemptions": bt["preemptions"],
                        "cand_preemptions": ct["preemptions"],
                        "base_median_step_ms": bt["median_step_ms"],
                        "cand_median_step_ms": ct["median_step_ms"],
                        "base_ttft_miss": round(bt["ttft_miss"], 2),
                        "cand_ttft_miss": round(ct["ttft_miss"], 2),
                        "base_tpot_excess": round(bt["tpot_excess"], 2),
                        "cand_tpot_excess": round(ct["tpot_excess"], 2),
                    }
                report["traces"] = trace_summary

                if failures:
                    report["status"] = "hard_gate_failed"
                    report["reward"] = float_reward.write_float_reward_atomic(
                        args.reward_txt, 0.0, rubric=None
                    )
                else:
                    mean_score = round(
                        sum(per_trace_rubric.values()) / len(per_trace_rubric), 6
                    )
                    report["status"] = "ok"
                    report["reward"] = float_reward.write_float_reward_atomic(
                        args.reward_txt, mean_score, rubric=per_trace_rubric
                    )
                    report["rubric"] = per_trace_rubric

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
            f"  {name:38s} cost={info['cost_cand']:9.1f} base={info['cost_base']:9.1f} "
            f"opt={info['cost_opt']:8.1f} score={info['score']:.4f} "
            f"swaps={info['cand_swaps']}/{info['base_swaps']} "
            f"pre={info['cand_preemptions']}/{info['base_preemptions']} "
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
