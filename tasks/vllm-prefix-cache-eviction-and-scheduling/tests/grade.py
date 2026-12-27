#!/usr/bin/env python3
"""Trusted root-parent Mode A Roofline verifier for vllm-prefix-cache-eviction-and-scheduling.

Never imports candidate vLLM code. Snapshots /workspace/vllm/vllm (and clean baseline
/opt/vllm-orig/vllm) into root-owned read-only directories via O_NOFOLLOW strict copy,
executes worker.py in an unprivileged isolated process (uid=65534) with randomized
run_nonce and a per-run bijective token-ID map, computes exact offline clairvoyant
Belady's MIN roofline ceilings and all Hard Gate invariants in this trusted process,
and publishes an atomic mode-0644 continuous [0, 1] reward with per-trace rubric.
"""

from __future__ import annotations

import argparse
from collections import defaultdict, deque
import json
import math
import os
from pathlib import Path
import random
import secrets
import sys
import tempfile
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))
import float_reward
import verifier_lib

TOKEN_PRIME = 29989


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
        ordered: list[dict[str, Any]] = []
        for arr in sorted(by_arrival):
            grp = by_arrival[arr]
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


def _snapshot_vllm_package(repo_root: Path, dst_root: Path) -> dict[str, Any]:
    """Snapshot `<repo_root>/vllm` safely with O_NOFOLLOW + strict rejection."""
    vllm_pkg = repo_root / "vllm"
    if not vllm_pkg.is_dir() or vllm_pkg.is_symlink():
        raise ValueError(f"missing or unsafe vllm package directory: {vllm_pkg}")
    dst_root.mkdir(mode=0o755, parents=True, exist_ok=True)
    # Reject any symlink or special entry directly in repo_root/vllm/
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

    # Policy-agnostic behavioral probes
    probes = cand_obs.get("probes", {})
    if not isinstance(probes, dict) or not probes:
        failures.append("probes: missing behavioral probe observations")
    else:
        if not probes.get("ascending_order_ok"):
            failures.append("probes: get_new_blocks did not return ascending block_ids")
        if not probes.get("deprio_evicted_first"):
            failures.append("probes: deprioritize_blocks did not evict deprioritized blocks first")
        if int(probes.get("deprio_removed_count", 0)) != 2:
            failures.append(
                f"probes: expected 2 BlockRemoved events on deprioritized eviction, "
                f"got {probes.get('deprio_removed_count')}"
            )
        if probes.get("pool1_invariants"):
            failures.append(f"probes: pool1 invariants failed: {probes['pool1_invariants'][:3]}")
        if not probes.get("unpin_counts_free"):
            failures.append("probes: unpin_blocks did not release blocks into free count")
        if not probes.get("unpin_last_resort"):
            failures.append("probes: unpin_blocks were reused before uncached free blocks")
        if not probes.get("unpin_callbacks_fired"):
            failures.append("probes: unpin_blocks on_reuse callbacks did not fire on reuse")
        if probes.get("pool2_invariants"):
            failures.append(f"probes: pool2 invariants failed: {probes['pool2_invariants'][:3]}")
        if probes.get("reset_while_busy") is not False:
            failures.append("probes: reset_prefix_cache returned True while blocks were pinned")
        if probes.get("reset_when_idle") is not True:
            failures.append("probes: reset_prefix_cache returned False when idle")
        if not probes.get("reset_emitted_cleared"):
            failures.append("probes: reset_prefix_cache did not emit AllBlocksCleared event")
        if not probes.get("reset_cache_empty"):
            failures.append("probes: reset_prefix_cache did not clear cached block hashes")
        if not probes.get("reset_fired_watchers"):
            failures.append("probes: reset_prefix_cache did not fire unpin on_reuse callbacks")
        if probes.get("reset_idempotent") is not True:
            failures.append("probes: reset_prefix_cache was not idempotent when idle")
        if probes.get("pool3_invariants"):
            failures.append(f"probes: pool3 invariants failed: {probes['pool3_invariants'][:3]}")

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

            base_payload = {
                "warmup_trace": warmup_trace,
                "traces": traces,
                "probe_cfg": probe_cfg,
                "check_invariants": False,
                "run_determinism_repeat": False,
            }
            cand_payload = {
                "warmup_trace": warmup_trace,
                "traces": traces,
                "probe_cfg": probe_cfg,
                "check_invariants": True,
                "run_determinism_repeat": True,
            }

            base_run = verifier_lib.run_unprivileged_observation_worker(
                args.worker,
                base_snap,
                base_payload,
                python_bin=args.python,
                timeout_sec=300,
                extra_env={**worker_env, "PYTHONPATH": str(base_snap)},
                required_keys=("run_nonce", "traces"),
            )
            cand_run = verifier_lib.run_unprivileged_observation_worker(
                args.worker,
                cand_snap,
                cand_payload,
                python_bin=args.python,
                timeout_sec=300,
                extra_env={**worker_env, "PYTHONPATH": str(cand_snap)},
                required_keys=("run_nonce", "traces", "determinism_repeat_tokens", "probes"),
            )
            base_obs = base_run["observations"]
            cand_obs = cand_run["observations"]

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
