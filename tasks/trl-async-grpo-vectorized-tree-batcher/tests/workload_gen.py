#!/usr/bin/env python3
"""Fast dynamic per-round randomized rollout workload generator for AsyncGRPO tree packing.

Every invocation with a fresh cryptographic seed produces brand-new Python objects,
token IDs, log-probabilities, advantages, sampler arrays, sampling-mask candidates,
and metrics while keeping workload topology invariant across runs.
"""

from __future__ import annotations

from typing import Any

import numpy as np

# Shared read-only empty list placeholder keeps per-round sample generation fast (~30ms)
# without changing TreeRow/DataCollatorForRollout semantics.
_EMPTY_MASK: list[int] = []

WORKLOAD_NAMES: tuple[str, ...] = (
    "math_group_rollouts",
    "multiturn_chat_trees",
    "deep_wide_agent_trees",
)


def make_sample(
    tokens: np.ndarray,
    completion_mask: np.ndarray,
    *,
    rng: np.random.Generator,
    advantage: float,
    group_id: int,
    num_logprobs: int = 0,
    with_sampling_mask: bool = False,
    sampling_mask_stride: int = 16,
    metrics: dict[str, float] | None = None,
) -> dict[str, Any]:
    n = len(tokens)
    input_ids = np.asarray(tokens, dtype=np.int64)
    mask = np.asarray(completion_mask, dtype=np.int64)
    old_log_probs = np.zeros(n, dtype=np.float32)
    trained_idx = np.flatnonzero(mask)
    n_trained = len(trained_idx)
    if n_trained > 0:
        old_log_probs[trained_idx] = (
            rng.random(n_trained, dtype=np.float32) * np.float32(-4.95) - np.float32(0.05)
        )

    sampling_mask: list[list[int]] = [_EMPTY_MASK] * n
    if with_sampling_mask and n_trained > 0:
        step = max(1, int(sampling_mask_stride))
        for idx_pos, p in enumerate(trained_idx[::step].tolist()):
            k = 1 + (idx_pos & 3)
            base_tok = int(input_ids[p])
            sampling_mask[p] = [base_tok + j for j in range(k)]

    if num_logprobs > 0:
        sampler_ids = np.full((n, num_logprobs), -1, dtype=np.int64)
        sampler_log_probs = np.full((n, num_logprobs), -np.inf, dtype=np.float32)
        if n_trained > 0:
            sampler_ids[trained_idx] = rng.integers(
                1, 50000, size=(n_trained, num_logprobs), dtype=np.int64
            )
            sampler_log_probs[trained_idx] = (
                rng.random((n_trained, num_logprobs), dtype=np.float32) * np.float32(-5.99)
                - np.float32(0.01)
            )
    else:
        sampler_ids = np.empty((n, 0), dtype=np.int64)
        sampler_log_probs = np.empty((n, 0), dtype=np.float32)

    return {
        "input_ids": input_ids,
        "completion_mask": mask,
        "old_log_probs": old_log_probs,
        "sampling_mask": sampling_mask,
        "sampler_ids": sampler_ids,
        "sampler_log_probs": sampler_log_probs,
        "advantage": float(advantage),
        "group_id": int(group_id),
        "metrics": dict(metrics) if metrics is not None else {"reward": float(rng.uniform(-1.0, 1.0))},
    }


def _distinct_token(rng: np.random.Generator, avoid: int, lo: int = 100, hi: int = 40000) -> int:
    tok = int(rng.integers(lo, hi))
    return tok if tok != avoid else (tok + 1 if tok + 1 < hi else lo)


def _build_math_group_rollouts(rng: np.random.Generator) -> dict[str, Any]:
    """Math reasoning rollouts: 1.5K-3.2K tokens, shared system+problem prefixes and mid-derivation forks."""
    samples: list[dict[str, Any]] = []
    system_prefix = rng.integers(100, 30000, size=256, dtype=np.int64)
    prompt_lens = [800, 1000, 1200, 900, 1100, 1300, 850, 1050, 1250, 950, 1150, 1350]
    base_comp_lens = [700, 900, 1100, 800, 1000, 1200, 750, 950, 1150, 850, 1050, 1250]
    for g, (prompt_len, base_len) in enumerate(zip(prompt_lens, base_comp_lens, strict=True)):
        prompt = np.concatenate([system_prefix, rng.integers(100, 30000, size=prompt_len, dtype=np.int64)])
        base_reasoning = rng.integers(100, 30000, size=base_len, dtype=np.int64)
        for r in range(6):
            if r == 0:
                comp = base_reasoning
            elif r == 1:
                fork = base_len // 3
                tail = rng.integers(100, 30000, size=600, dtype=np.int64)
                tail[0] = _distinct_token(rng, int(base_reasoning[fork]), 100, 30000)
                comp = np.concatenate([base_reasoning[:fork], tail])
            elif r == 2:
                fork = (2 * base_len) // 3
                tail = rng.integers(100, 30000, size=500, dtype=np.int64)
                tail[0] = _distinct_token(rng, int(base_reasoning[fork]), 100, 30000)
                comp = np.concatenate([base_reasoning[:fork], tail])
            elif r == 3:
                comp = base_reasoning.copy()
            else:
                comp = rng.integers(100, 30000, size=750 + 100 * (r - 4), dtype=np.int64)
                comp[0] = _distinct_token(rng, int(base_reasoning[0]), 100, 30000)
            tokens = np.concatenate([prompt, comp])
            mask = np.zeros(len(tokens), dtype=np.int64)
            mask[len(prompt) :] = 1
            samples.append(
                make_sample(
                    tokens,
                    mask,
                    rng=rng,
                    advantage=float(rng.uniform(-2.0, 2.0)),
                    group_id=g,
                    num_logprobs=4 if (g % 2 == 0) else 2,
                    with_sampling_mask=(g % 3 == 0),
                    sampling_mask_stride=16,
                    metrics={"reward": float(rng.uniform(0.0, 1.0)), "math/len": float(len(comp))},
                )
            )
    return {
        "name": "math_group_rollouts",
        "num_processes": 4,
        "token_budget": 16384,
        "pad_token_id": 0,
        "samples": samples,
    }


def _build_multiturn_chat_trees(rng: np.random.Generator) -> dict[str, Any]:
    """Multi-turn tool-use chat trees: 3.5K-5.5K tokens with interleaved masked tool outputs and assistant turns."""
    samples: list[dict[str, Any]] = []
    shared_sys = rng.integers(100, 40000, size=512, dtype=np.int64)
    n_groups = 6
    for g in range(n_groups):
        user_p = rng.integers(100, 40000, size=600 + 40 * g, dtype=np.int64)
        turn1_a = rng.integers(100, 40000, size=500, dtype=np.int64)
        turn1_tool = rng.integers(100, 40000, size=800, dtype=np.int64)
        turn2_a = rng.integers(100, 40000, size=600, dtype=np.int64)
        turn2_tool = rng.integers(100, 40000, size=800, dtype=np.int64)

        base_prefix = np.concatenate([shared_sys, user_p, turn1_a, turn1_tool])
        base_mask = np.concatenate([
            np.zeros(len(shared_sys) + len(user_p), dtype=np.int64),
            np.ones(len(turn1_a), dtype=np.int64),
            np.zeros(len(turn1_tool), dtype=np.int64),
        ])
        for b in range(8):
            if b < 4:
                t3 = rng.integers(100, 40000, size=700 + 120 * b, dtype=np.int64)
                t3[0] = 40010 + b
                tokens = np.concatenate([base_prefix, turn2_a, turn2_tool, t3])
                mask = np.concatenate([
                    base_mask,
                    np.ones(len(turn2_a), dtype=np.int64),
                    np.zeros(len(turn2_tool), dtype=np.int64),
                    np.ones(len(t3), dtype=np.int64),
                ])
            else:
                t2_alt = rng.integers(100, 40000, size=650, dtype=np.int64)
                t2_alt[0] = 40100 + b
                t2_obs = rng.integers(100, 40000, size=500, dtype=np.int64)
                t3_alt = rng.integers(100, 40000, size=550 + 80 * (b - 4), dtype=np.int64)
                tokens = np.concatenate([base_prefix, t2_alt, t2_obs, t3_alt])
                mask = np.concatenate([
                    base_mask,
                    np.ones(len(t2_alt), dtype=np.int64),
                    np.zeros(len(t2_obs), dtype=np.int64),
                    np.ones(len(t3_alt), dtype=np.int64),
                ])
            metrics: dict[str, float] = {"reward": float(rng.uniform(-1.0, 1.0))}
            if b % 2 == 0:
                metrics["tools/calls"] = float(2 + (b % 3))
            samples.append(
                make_sample(
                    tokens,
                    mask,
                    rng=rng,
                    advantage=float(rng.uniform(-1.5, 1.5)),
                    group_id=100 + g,
                    num_logprobs=2 if (b % 2 == 0) else 0,
                    with_sampling_mask=(b % 4 == 0),
                    sampling_mask_stride=16,
                    metrics=metrics,
                )
            )
    return {
        "name": "multiturn_chat_trees",
        "num_processes": 4,
        "token_budget": 16384,
        "pad_token_id": 0,
        "samples": samples,
    }


def _build_deep_wide_agent_trees(rng: np.random.Generator) -> dict[str, Any]:
    """Deep & wide branching agent rollout trees: 8.4K-10.8K tokens per trace, multi-level forks."""
    samples: list[dict[str, Any]] = []
    n_groups = 4
    for g in range(n_groups):
        root_ctx = rng.integers(100, 50000, size=3000 + 200 * g, dtype=np.int64)
        for l1 in range(3):
            b1 = rng.integers(100, 50000, size=1800, dtype=np.int64)
            b1[0] = 51000 + l1
            for l2 in range(3):
                b2 = rng.integers(100, 50000, size=1800, dtype=np.int64)
                b2[0] = 52000 + l2
                b3 = rng.integers(100, 50000, size=2000 + 300 * l2, dtype=np.int64)
                tokens = np.concatenate([root_ctx, b1, b2, b3])
                mask = np.zeros(len(tokens), dtype=np.int64)
                p0 = len(root_ctx)
                mask[p0 : p0 + len(b1) // 2] = 1
                p1 = p0 + len(b1)
                mask[p1 : p1 + len(b2) // 2] = 1
                p2 = p1 + len(b2)
                mask[p2:] = 1
                samples.append(
                    make_sample(
                        tokens,
                        mask,
                        rng=rng,
                        advantage=float(rng.uniform(-2.0, 2.0)),
                        group_id=200 + g,
                        num_logprobs=0,
                        with_sampling_mask=(l2 == 0),
                        sampling_mask_stride=16,
                        metrics={"reward": float(rng.uniform(0.0, 1.0))},
                    )
                )
    return {
        "name": "deep_wide_agent_trees",
        "num_processes": 4,
        "token_budget": 16384,
        "pad_token_id": 0,
        "samples": samples,
    }


def build_single_workload(workload_name: str, seed: int) -> dict[str, Any]:
    """Build one fresh randomized workload from a per-round cryptographic seed."""
    rng = np.random.default_rng(seed)
    if workload_name == "math_group_rollouts":
        return _build_math_group_rollouts(rng)
    if workload_name == "multiturn_chat_trees":
        return _build_multiturn_chat_trees(rng)
    if workload_name == "deep_wide_agent_trees":
        return _build_deep_wide_agent_trees(rng)
    raise ValueError(f"unknown workload_name: {workload_name!r}")


def build_edge_cases(seed: int) -> dict[str, Any]:
    """Build randomized edge-case & anti-memoization scenarios."""
    rng = np.random.default_rng(seed ^ 0x5A5A_1234_ABCD)
    base = int(rng.integers(1000, 9000))
    t = [base + i * 17 for i in range(1, 20)]

    forks = [
        [t[0], t[1], t[2], t[3], t[4]],
        [t[0], t[1], t[2], t[5], t[6]],
        [t[0], t[1], t[2], t[5], t[7]],
    ]
    fork_samples = [
        make_sample(
            np.array(seq, dtype=np.int64),
            np.array([0] + [1] * (len(seq) - 1), dtype=np.int64),
            rng=rng,
            advantage=float(idx - 1.0),
            group_id=0,
            num_logprobs=3,
            with_sampling_mask=True,
            sampling_mask_stride=1,
        )
        for idx, seq in enumerate(forks)
    ]
    probes = [
        ("copy", [t[0], t[1], t[2], t[3], t[4]]),
        ("copy_of_fork", [t[0], t[1], t[2], t[5], t[7]]),
        ("strict_prefix", [t[0], t[1], t[2]]),
        ("strict_extension", [t[0], t[1], t[2], t[3], t[4], t[8]]),
        ("fork_off_fork", [t[0], t[1], t[2], t[5], t[9]]),
        ("first_token_only", [t[0], t[10]]),
        ("new_root", [t[11], t[1], t[2]]),
        ("single_token", [t[0]]),
    ]
    probe_samples = [
        (
            name,
            make_sample(
                np.array(seq, dtype=np.int64),
                np.array([0] + [1] * max(0, len(seq) - 1), dtype=np.int64),
                rng=rng,
                advantage=0.25,
                group_id=0,
            ),
        )
        for name, seq in probes
    ]

    mixed_seqs = [
        [t[0], t[1], t[2], t[3], t[4]],
        [t[0], t[1], t[2], t[3], t[4]],
        [t[0], t[1], t[2]],
        [t[0], t[1], t[2], t[3], t[4], t[12], t[13]],
        [t[14], t[15], t[16]],
        [t[14], t[15], t[17], t[18]],
        [t[0], t[1], t[2], t[5], t[6]],
        [t[0], t[1], t[2], t[5], t[6], t[9]],
    ]
    mixed_samples = []
    for idx, seq in enumerate(mixed_seqs):
        mask = np.zeros(len(seq), dtype=np.int64)
        if len(seq) > 1:
            mask[1:] = 1
        s = make_sample(
            np.array(seq, dtype=np.int64),
            mask,
            rng=rng,
            advantage=float((idx % 5) - 2.0),
            group_id=idx % 2,
            num_logprobs=(idx % 3),
            with_sampling_mask=True,
            sampling_mask_stride=1,
        )
        if len(seq) >= 3:
            s["sampling_mask"][2] = [base + 500 + idx, base + 600 + idx]
        mixed_samples.append(s)

    oversize_stream = []
    for i in range(6):
        seq = rng.integers(100, 9000, size=8, dtype=np.int64)
        mask = np.array([0, 0, 0, 0, 1, 1, 1, 1], dtype=np.int64)
        oversize_stream.append(make_sample(seq, mask, rng=rng, advantage=0.5, group_id=i // 2))
    big_seq = rng.integers(100, 9000, size=20, dtype=np.int64)
    oversize_stream.insert(
        2,
        make_sample(big_seq, np.ones(20, dtype=np.int64), rng=rng, advantage=1.0, group_id=99),
    )
    for i in range(6):
        seq = rng.integers(100, 9000, size=10, dtype=np.int64)
        mask = np.array([0] * 5 + [1] * 5, dtype=np.int64)
        oversize_stream.append(make_sample(seq, mask, rng=rng, advantage=-0.5, group_id=10 + i))

    ident_seq = rng.integers(100, 9000, size=10, dtype=np.int64)
    ident_mask = np.array([0] * 6 + [1] * 4, dtype=np.int64)
    identical_stream = [
        make_sample(ident_seq, ident_mask, rng=rng, advantage=0.1 * i, group_id=0)
        for i in range(30)
    ]

    memo_len = 64
    memo_prefix = rng.integers(100, 20000, size=24, dtype=np.int64)
    memo_a = [
        make_sample(
            np.concatenate([memo_prefix, rng.integers(100, 20000, size=memo_len - 24, dtype=np.int64)]),
            np.array([0] * 24 + [1] * (memo_len - 24), dtype=np.int64),
            rng=rng,
            advantage=1.0 if i == 0 else -1.0,
            group_id=7,
            num_logprobs=2,
            with_sampling_mask=True,
            sampling_mask_stride=1,
        )
        for i in range(3)
    ]
    memo_b = [
        {
            **s,
            "input_ids": (s["input_ids"] + np.int64(13)).copy(),
            "old_log_probs": (s["old_log_probs"] - np.float32(0.25)).copy(),
            "advantage": float(s["advantage"] + 0.5),
            "sampling_mask": [[v + 7 for v in lst] for lst in s["sampling_mask"]],
        }
        for s in memo_a
    ]

    return {
        "fork_samples": fork_samples,
        "probe_samples": probe_samples,
        "mixed_samples": mixed_samples,
        "oversize_stream": oversize_stream,
        "identical_stream": identical_stream,
        "memo_a": memo_a,
        "memo_b": memo_b,
    }
