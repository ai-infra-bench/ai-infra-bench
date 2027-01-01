#!/usr/bin/env python3
"""Trusted root-parent continuous roofline verifier for verl-async-rl-rollout-router-and-hybrid-scheduler.

Pure stdlib trusted parent (never imports torch, numpy, ray, or candidate code):
1. Scans the full candidate repo tree with os.walk(followlinks=False), allowing only
   the exact 5 unmodified upstream symlinks from verl-project/verl@21dd82aba4d5.
2. Builds two root-owned read-only snapshots from pristine /opt/verl-orig:
   - baseline snapshot: pristine verl tree (zero candidate code)
   - candidate snapshot: pristine verl tree overlaid ONLY with regular .py or .md
     files under verl/trainer/ppo/v1/ and regular verl/workers/rollout/router.py.
   Rejects edits, additions, deletions, symlinks, or special files anywhere else in verl/.
3. Runs two strictly separated interactive O_CLOEXEC pipe worker sessions (baseline first,
   then candidate) streaming prompts on-demand and causal completion events strictly one
   discrete tick at a time. True turn counts, per-turn decode lengths, tool latencies,
   DAPO zero-variance outcomes, dynamic replica speeds, and trainer step durations remain
   strictly inside the trusted parent until causally realized.
4. Drives all 10 API contract probes from parent-supplied randomized inputs and asserts raw
   observations inside the trusted parent, authoritatively enforces all physical replica
   capacities, active-server validity, freshness (max_off_policy_threshold), non-DAPO
   validity, full completion within max_ticks, worker decision latency, and parent-measured
   per-tick RTT, computes a provable offline lower bound cost_opt <= cost(pi), and publishes
   atomic mode-0644 reward.txt, reward.json, and rubric.json (omitting rubric.json on
   hard-gate 0.0).
"""

from __future__ import annotations

import argparse
from collections import OrderedDict, deque
import hashlib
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
from interactive_session import InteractiveWorkerSession
import verifier_lib

V1_TRAINER_PREFIX = "trainer/ppo/v1/"
ROUTER_REL_PATH = "workers/rollout/router.py"

# Exact symlinks present in verl-project/verl at commit 21dd82aba4d537e808c5baf2353fe844c471fbdc.
UPSTREAM_SYMLINKS: dict[str, str] = {
    ".claude/skills/issue": "../../.agent/skills/issue",
    ".claude/skills/pr": "../../.agent/skills/pr",
    ".codex/skills/issue": "../../.agent/skills/issue",
    ".codex/skills/pr": "../../.agent/skills/pr",
    "CLAUDE.md": "AGENTS.md",
}

TOKENS_PER_BLOCK = 16


def _is_allowed_relpath(rel_posix: str) -> bool:
    if rel_posix == ROUTER_REL_PATH:
        return True
    if rel_posix.startswith(V1_TRAINER_PREFIX):
        return rel_posix.endswith(".py") or rel_posix.endswith(".md")
    return False


def _read_regular_nofollow(path: Path) -> bytes:
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0)
    fd = os.open(path, flags)
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode):
            raise RuntimeError(f"non-regular file rejected: {path}")
        if st.st_nlink != 1:
            raise RuntimeError(f"multiply-linked file rejected: {path}")
        chunks: list[bytes] = []
        while True:
            buf = os.read(fd, 65536)
            if not buf:
                break
            chunks.append(buf)
        return b"".join(chunks)
    finally:
        os.close(fd)


def _write_regular_file(path: Path, data: bytes, mode: int = 0o644) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0)
    fd = os.open(path, flags, mode)
    try:
        view = memoryview(data)
        written = 0
        while written < len(data):
            n = os.write(fd, view[written:])
            if n <= 0:
                raise OSError(f"short write: {path}")
            written += n
    finally:
        os.close(fd)


def _validate_full_repo_symlinks(repo: Path) -> None:
    """Reject any symlink or special file outside exact UPSTREAM_SYMLINKS."""
    for root, dirs, files in os.walk(repo, followlinks=False):
        root_path = Path(root)
        kept_dirs: list[str] = []
        for d in dirs:
            if d in (".git", "__pycache__"):
                continue
            p = root_path / d
            rel = p.relative_to(repo).as_posix()
            mode = p.lstat().st_mode
            if stat.S_ISLNK(mode):
                target = os.readlink(p)
                if UPSTREAM_SYMLINKS.get(rel) != target:
                    raise RuntimeError(f"unauthorized directory symlink: {rel} -> {target}")
                continue
            if not stat.S_ISDIR(mode):
                raise RuntimeError(f"unsupported directory entry: {rel}")
            kept_dirs.append(d)
        dirs[:] = kept_dirs

        for f in files:
            p = root_path / f
            rel = p.relative_to(repo).as_posix()
            mode = p.lstat().st_mode
            if stat.S_ISLNK(mode):
                target = os.readlink(p)
                if UPSTREAM_SYMLINKS.get(rel) != target:
                    raise RuntimeError(f"unauthorized symlink: {rel} -> {target}")
                continue
            if not stat.S_ISREG(mode):
                raise RuntimeError(f"unsupported non-regular file: {rel}")


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(_read_regular_nofollow(path)).hexdigest()


def _collect_verl_tree(verl_dir: Path) -> tuple[dict[str, Path], dict[str, str]]:
    """Return (regular_files, symlinks) relative to verl_dir."""
    files_map: dict[str, Path] = {}
    symlinks_map: dict[str, str] = {}
    for root, dirs, files in os.walk(verl_dir, followlinks=False):
        root_path = Path(root)
        kept_dirs: list[str] = []
        for d in dirs:
            if d == "__pycache__":
                continue
            p = root_path / d
            rel = p.relative_to(verl_dir).as_posix()
            mode = p.lstat().st_mode
            if stat.S_ISLNK(mode):
                symlinks_map[rel] = os.readlink(p)
                continue
            if not stat.S_ISDIR(mode):
                raise RuntimeError(f"non-dir entry in verl/: {rel}")
            kept_dirs.append(d)
        dirs[:] = kept_dirs
        for f in files:
            if f.endswith(".pyc"):
                continue
            p = root_path / f
            rel = p.relative_to(verl_dir).as_posix()
            mode = p.lstat().st_mode
            if stat.S_ISLNK(mode):
                symlinks_map[rel] = os.readlink(p)
                continue
            if not stat.S_ISREG(mode):
                raise RuntimeError(f"non-regular file in verl/: {rel}")
            files_map[rel] = p
    return files_map, symlinks_map


def _build_snapshots(repo: Path, baseline_repo: Path, staging: Path) -> tuple[Path, Path]:
    """Validate strict edit allowlist and build root-owned read-only snapshots."""
    _validate_full_repo_symlinks(repo)

    orig_verl = baseline_repo / "verl"
    cand_verl = repo / "verl"
    if not orig_verl.is_dir() or not cand_verl.is_dir():
        raise RuntimeError("missing verl/ directory in repo or baseline_repo")

    orig_files, orig_links = _collect_verl_tree(orig_verl)
    cand_files, cand_links = _collect_verl_tree(cand_verl)

    if cand_links != orig_links:
        raise RuntimeError(f"symlink mismatch inside verl/: {cand_links!r} != {orig_links!r}")

    # Verify strict edit scope outside allowlist
    for rel, orig_path in orig_files.items():
        if _is_allowed_relpath(rel):
            continue
        cand_path = cand_files.get(rel)
        if cand_path is None:
            raise RuntimeError(f"forbidden deletion outside allowlist: verl/{rel}")
        if _sha256_file(cand_path) != _sha256_file(orig_path):
            raise RuntimeError(f"forbidden modification outside allowlist: verl/{rel}")

    for rel in cand_files:
        if not _is_allowed_relpath(rel) and rel not in orig_files:
            raise RuntimeError(f"forbidden addition outside allowlist: verl/{rel}")

    base_snap = staging / "base_snap"
    cand_snap = staging / "cand_snap"
    (base_snap / "verl").mkdir(parents=True)
    (cand_snap / "verl").mkdir(parents=True)

    for rel, orig_path in orig_files.items():
        data = _read_regular_nofollow(orig_path)
        _write_regular_file(base_snap / "verl" / rel, data, mode=0o644)
        if not _is_allowed_relpath(rel):
            _write_regular_file(cand_snap / "verl" / rel, data, mode=0o644)

    for rel, cand_path in cand_files.items():
        if _is_allowed_relpath(rel):
            data = _read_regular_nofollow(cand_path)
            _write_regular_file(cand_snap / "verl" / rel, data, mode=0o644)

    for snap in (base_snap, cand_snap):
        for root, dirs, files in os.walk(snap, followlinks=False):
            os.chmod(root, 0o555)
            for d in dirs:
                os.chmod(Path(root) / d, 0o555)
            for f in files:
                os.chmod(Path(root) / f, 0o444)

    return base_snap, cand_snap


# --------------------------------------------------------------------------- #
# Deterministic 5-trace hidden benchmark suite (with per-run salt)
# --------------------------------------------------------------------------- #


def _make_prompt_tokens(
    cluster_id: int,
    shared_blocks: int,
    unique_blocks: int,
    prompt_idx: int,
    hash_salt: int,
) -> list[int]:
    """Build deterministic tokenized prompt_ids with salted shared-prefix blocks."""
    tokens: list[int] = []
    for b in range(shared_blocks):
        base_tok = ((hash_salt ^ (cluster_id * 1315423911) ^ (b * 2654435761)) & 0xFFFFF) + 100
        tokens.extend([base_tok + i for i in range(TOKENS_PER_BLOCK)])
    for b in range(unique_blocks):
        base_tok = (
            (hash_salt ^ (prompt_idx * 97531) ^ (b * 1000003) ^ 0x5A5A5A) & 0xFFFFF
        ) + 2_000_000
        tokens.extend([base_tok + i for i in range(TOKENS_PER_BLOCK)])
    return tokens


def _make_continuation_tokens(
    base_prompt_ids: list[int],
    turn_idx: int,
    gen_len: int,
    tool_blocks: int,
    uid_num: int,
    sid: int,
    hash_salt: int,
) -> list[int]:
    """Extend prompt_ids with generated + tool-output tokens for multi-turn continuation."""
    out = list(base_prompt_ids)
    # Round generated prefix extension to block boundary + tool blocks
    gen_pad = max(TOKENS_PER_BLOCK, ((gen_len + TOKENS_PER_BLOCK - 1) // TOKENS_PER_BLOCK) * TOKENS_PER_BLOCK)
    seed_base = ((hash_salt ^ (uid_num * 31337) ^ (sid * 7919) ^ (turn_idx * 104729)) & 0xFFFFF) + 5_000_000
    for i in range(gen_pad + tool_blocks * TOKENS_PER_BLOCK):
        out.append(seed_base + i)
    return out


def _generate_hidden_traces(run_salt: int) -> list[dict[str, Any]]:
    """Construct five feasible, non-overloaded, salted hidden online traces."""
    traces: list[dict[str, Any]] = []

    def _build_trace(
        *,
        idx: int,
        name: str,
        seed: int,
        total_steps: int,
        train_batch_size: int,
        parameter_sync_step: int,
        rollout_n: int,
        max_off_policy_threshold: int,
        watermark_batches: float,
        max_outstanding_batches: float,
        switch_threshold_ratio: float,
        standalone_specs: list[dict[str, Any]],
        hybrid_specs: list[dict[str, Any]],
        c_to_roll: int,
        c_to_train: int,
        c_prefill: float,
        prefix_discount: float,
        w_stale: float,
        w_abort: float,
        minibatch_durations: list[int],
        prompts: list[dict[str, Any]],
        speed_schedule: dict[str, list[tuple[int, float]]],
        max_ticks: int,
    ) -> dict[str, Any]:
        return {
            "opaque_name": f"trace_{idx}_{run_salt & 0xFFFF:04x}",
            "name": name,
            "rng_seed": seed,
            "total_training_steps": total_steps,
            "train_batch_size": train_batch_size,
            "parameter_sync_step": parameter_sync_step,
            "rollout_n": rollout_n,
            "max_off_policy_threshold": max_off_policy_threshold,
            "watermark_batches": watermark_batches,
            "max_outstanding_batches": max_outstanding_batches,
            "switch_threshold_ratio": switch_threshold_ratio,
            "adaptive_switch_threshold": True,
            "switch_threshold_step_up": 0.15,
            "switch_threshold_step_down": 0.10,
            "switch_threshold_release_steps": 2,
            "switch_cost_window_size": 4,
            "standalone_servers": standalone_specs,
            "hybrid_servers": hybrid_specs,
            "c_to_roll": c_to_roll,
            "c_to_train": c_to_train,
            "c_prefill": c_prefill,
            "prefix_discount": prefix_discount,
            "w_stale": w_stale,
            "w_abort": w_abort,
            "minibatch_durations": minibatch_durations,
            "prompts": prompts,
            "speed_schedule": speed_schedule,
            "max_ticks": max_ticks,
            "initial_mode": "rollout",
            "tick_seconds": 1.0,
        }

    # ------------------------------------------------------------------ #
    # Trace 1: straggler_skew_and_prefix_clusters
    # Mid-trace 3-4x straggler replica slowdown + strong shared-prefix GRPO clusters (G=6).
    # Upstream sticky + blind least-inflight piles multi-turn onto stragglers & loses prefix hits.
    # ------------------------------------------------------------------ #
    rng1 = random.Random(10101)
    S1, B1, P1, G1 = 10, 6, 3, 6
    n_valid1, n_dapo1 = S1 * B1, 10
    dapo_pos1 = set(rng1.sample(range(n_valid1 + n_dapo1 - 1), n_dapo1))
    prompts1: list[dict[str, Any]] = []
    for p_idx in range(n_valid1 + n_dapo1):
        is_dapo = p_idx in dapo_pos1
        cluster = p_idx % 9
        shared_b = 24 if not is_dapo else 6
        uniq_b = 4 if not is_dapo else 2
        p_ids = _make_prompt_tokens(cluster, shared_b, uniq_b, p_idx, run_salt ^ 0x1111)
        siblings = []
        for s in range(G1):
            turns = 3 if (not is_dapo and (p_idx + s) % 3 == 0) else 1
            t_list = []
            cur_prompt = p_ids
            for k in range(turns):
                dec_len = rng1.randint(24, 52) if not is_dapo else rng1.randint(12, 22)
                tool_d = rng1.randint(1, 2) if k < turns - 1 else 0
                t_list.append(
                    {
                        "prompt_ids": cur_prompt,
                        "decode_tokens": dec_len,
                        "tool_delay": tool_d,
                    }
                )
                if k < turns - 1:
                    cur_prompt = _make_continuation_tokens(cur_prompt, k, dec_len, 4, p_idx, s, run_salt ^ 0x1111)
            rew = 1.0 if is_dapo else (1.0 if s % 2 == 0 else 0.0)
            siblings.append({"turns": t_list, "reward": rew})
        prompts1.append(
            {
                "uid": f"p{p_idx}x{(run_salt + p_idx * 17) & 0xFFFF:04x}",
                "prompt_ids": p_ids,
                "max_tokens": 128,
                "is_dapo": is_dapo,
                "siblings": siblings,
            }
        )
    traces.append(
        _build_trace(
            idx=0,
            name="straggler_skew_and_prefix_clusters",
            seed=10101,
            total_steps=S1,
            train_batch_size=B1,
            parameter_sync_step=P1,
            rollout_n=G1,
            max_off_policy_threshold=4,
            watermark_batches=1.5,
            max_outstanding_batches=2.5,
            switch_threshold_ratio=0.5,
            standalone_specs=[
                {"server_id": "std-0", "pool": "standalone", "req_cap": 5, "kv_block_cap": 240, "lru_blocks": 96},
                {"server_id": "std-1", "pool": "standalone", "req_cap": 5, "kv_block_cap": 240, "lru_blocks": 96},
                {"server_id": "std-2", "pool": "standalone", "req_cap": 5, "kv_block_cap": 240, "lru_blocks": 96},
            ],
            hybrid_specs=[
                {"server_id": "hyb-0", "pool": "hybrid", "req_cap": 5, "kv_block_cap": 240, "lru_blocks": 96},
                {"server_id": "hyb-1", "pool": "hybrid", "req_cap": 5, "kv_block_cap": 240, "lru_blocks": 96},
            ],
            c_to_roll=3,
            c_to_train=3,
            c_prefill=0.95,
            prefix_discount=0.88,
            w_stale=0.0018,
            w_abort=0.012,
            minibatch_durations=[4] * (S1 * P1),
            prompts=prompts1,
            speed_schedule={
                "std-0": [(0, 46.0), (25, 10.0), (135, 46.0)],
                "std-1": [(0, 46.0), (105, 10.0), (210, 46.0)],
                "std-2": [(0, 50.0)],
                "hyb-0": [(0, 48.0)],
                "hyb-1": [(0, 48.0)],
            },
            max_ticks=900,
        )
    )

    # ------------------------------------------------------------------ #
    # Trace 2: dapo_yield_collapse_and_hybrid_burst
    # Hidden DAPO zero-variance rate spikes from 10% -> 60% -> 10% mid-run with fast trainer.
    # Static watermark starves trainer during collapse & over-dispatches when yield recovers.
    # ------------------------------------------------------------------ #
    rng2 = random.Random(20202)
    S2, B2, P2, G2 = 12, 6, 3, 4
    n_valid2 = S2 * B2
    prompts2: list[dict[str, Any]] = []
    valid_seen = 0
    p_idx = 0
    while valid_seen < n_valid2:
        # DAPO rate regime: early 10%, middle 68%, late 10%
        if valid_seen < 16:
            dapo_prob = 0.10
        elif valid_seen < 56:
            dapo_prob = 0.68
        else:
            dapo_prob = 0.10
        is_dapo = (valid_seen < n_valid2 - 1) and (rng2.random() < dapo_prob)
        cluster = p_idx % 8
        shared_b = 18 if not is_dapo else 2
        uniq_b = 4 if not is_dapo else 1
        p_ids = _make_prompt_tokens(cluster, shared_b, uniq_b, p_idx, run_salt ^ 0x2222)
        siblings = []
        for s in range(G2):
            dec_len = rng2.randint(28, 62) if not is_dapo else rng2.randint(3, 5)
            rew = 1.0 if is_dapo else (1.0 if s == 0 else 0.0)
            siblings.append(
                {
                    "turns": [{"prompt_ids": p_ids, "decode_tokens": dec_len, "tool_delay": 0}],
                    "reward": rew,
                }
            )
        prompts2.append(
            {
                "uid": f"q{p_idx}x{(run_salt + p_idx * 31) & 0xFFFF:04x}",
                "prompt_ids": p_ids,
                "max_tokens": 128,
                "is_dapo": is_dapo,
                "siblings": siblings,
            }
        )
        if not is_dapo:
            valid_seen += 1
        p_idx += 1
    traces.append(
        _build_trace(
            idx=1,
            name="dapo_yield_collapse_and_hybrid_burst",
            seed=20202,
            total_steps=S2,
            train_batch_size=B2,
            parameter_sync_step=P2,
            rollout_n=G2,
            max_off_policy_threshold=3,
            watermark_batches=0.84,
            max_outstanding_batches=3.0,
            switch_threshold_ratio=0.33,
            standalone_specs=[
                {"server_id": "std-0", "pool": "standalone", "req_cap": 4, "kv_block_cap": 180, "lru_blocks": 80},
                {"server_id": "std-1", "pool": "standalone", "req_cap": 4, "kv_block_cap": 180, "lru_blocks": 80},
            ],
            hybrid_specs=[
                {"server_id": "hyb-0", "pool": "hybrid", "req_cap": 5, "kv_block_cap": 200, "lru_blocks": 80},
                {"server_id": "hyb-1", "pool": "hybrid", "req_cap": 5, "kv_block_cap": 200, "lru_blocks": 80},
                {"server_id": "hyb-2", "pool": "hybrid", "req_cap": 5, "kv_block_cap": 200, "lru_blocks": 80},
            ],
            c_to_roll=2,
            c_to_train=2,
            c_prefill=0.80,
            prefix_discount=0.80,
            w_stale=0.0020,
            w_abort=0.012,
            minibatch_durations=[3] * (S2 * P2),
            prompts=prompts2,
            speed_schedule={
                "std-0": [(0, 22.0)],
                "std-1": [(0, 22.0)],
                "hyb-0": [(0, 48.0)],
                "hyb-1": [(0, 48.0)],
                "hyb-2": [(0, 48.0)],
            },
            max_ticks=900,
        )
    )

    # ------------------------------------------------------------------ #
    # Trace 3: hybrid_abort_storm_and_heavy_tail_multiturn
    # Multi-turn agent tool loops (1..4 turns, long prompts) + high hybrid switch/abort cost.
    # Upstream clear_sticky_cache + naive hybrid switching triggers massive partial-rollout aborts.
    # ------------------------------------------------------------------ #
    rng3 = random.Random(30303)
    S3, B3, P3, G3 = 10, 6, 3, 4
    n_valid3, n_dapo3 = S3 * B3, 8
    dapo_pos3 = set(rng3.sample(range(n_valid3 + n_dapo3 - 1), n_dapo3))
    prompts3: list[dict[str, Any]] = []
    for p_idx in range(n_valid3 + n_dapo3):
        is_dapo = p_idx in dapo_pos3
        cluster = p_idx % 8
        shared_b = 20 if not is_dapo else 6
        uniq_b = 6 if not is_dapo else 2
        p_ids = _make_prompt_tokens(cluster, shared_b, uniq_b, p_idx, run_salt ^ 0x3333)
        siblings = []
        for s in range(G3):
            if is_dapo:
                turns = 1
            elif (p_idx % 4 == 0) and (s < 2):
                turns = 4
            elif (p_idx + s) % 2 == 0:
                turns = 2
            else:
                turns = 1
            t_list = []
            cur_prompt = p_ids
            for k in range(turns):
                dec_len = rng3.randint(32, 68) if not is_dapo else rng3.randint(12, 20)
                tool_d = rng3.randint(1, 2) if k < turns - 1 else 0
                t_list.append(
                    {
                        "prompt_ids": cur_prompt,
                        "decode_tokens": dec_len,
                        "tool_delay": tool_d,
                    }
                )
                if k < turns - 1:
                    cur_prompt = _make_continuation_tokens(cur_prompt, k, dec_len, 5, p_idx, s, run_salt ^ 0x3333)
            rew = 0.0 if is_dapo else (1.0 if s % 2 == 0 else 0.25)
            siblings.append({"turns": t_list, "reward": rew})
        prompts3.append(
            {
                "uid": f"m{p_idx}x{(run_salt + p_idx * 43) & 0xFFFF:04x}",
                "prompt_ids": p_ids,
                "max_tokens": 160,
                "is_dapo": is_dapo,
                "siblings": siblings,
            }
        )
    traces.append(
        _build_trace(
            idx=2,
            name="hybrid_abort_storm_and_heavy_tail_multiturn",
            seed=30303,
            total_steps=S3,
            train_batch_size=B3,
            parameter_sync_step=P3,
            rollout_n=G3,
            max_off_policy_threshold=4,
            watermark_batches=2.0,
            max_outstanding_batches=3.0,
            switch_threshold_ratio=0.5,
            standalone_specs=[
                {"server_id": "std-0", "pool": "standalone", "req_cap": 5, "kv_block_cap": 300, "lru_blocks": 100},
                {"server_id": "std-1", "pool": "standalone", "req_cap": 5, "kv_block_cap": 300, "lru_blocks": 100},
            ],
            hybrid_specs=[
                {"server_id": "hyb-0", "pool": "hybrid", "req_cap": 5, "kv_block_cap": 300, "lru_blocks": 100},
                {"server_id": "hyb-1", "pool": "hybrid", "req_cap": 5, "kv_block_cap": 300, "lru_blocks": 100},
                {"server_id": "hyb-2", "pool": "hybrid", "req_cap": 5, "kv_block_cap": 300, "lru_blocks": 100},
            ],
            c_to_roll=6,
            c_to_train=6,
            c_prefill=0.95,
            prefix_discount=0.84,
            w_stale=0.0018,
            w_abort=0.025,
            minibatch_durations=[5] * (S3 * P3),
            prompts=prompts3,
            speed_schedule={
                "std-0": [(0, 38.0)],
                "std-1": [(0, 38.0)],
                "hyb-0": [(0, 48.0)],
                "hyb-1": [(0, 48.0)],
                "hyb-2": [(0, 48.0)],
            },
            max_ticks=1000,
        )
    )

    # ------------------------------------------------------------------ #
    # Trace 4: tight_staleness_backpressure_and_slow_trainer_shift
    # Tight max_off_policy_threshold=2 with alternating fast/slow trainer phases.
    # Static upstream watermark=3.0 / max_outstanding=5.0 floods TQ and causes stale cascades.
    # ------------------------------------------------------------------ #
    rng4 = random.Random(40404)
    S4, B4, P4, G4 = 12, 6, 3, 4
    n_valid4, n_dapo4 = S4 * B4, 10
    dapo_pos4 = set(rng4.sample(range(n_valid4 + n_dapo4 - 1), n_dapo4))
    prompts4: list[dict[str, Any]] = []
    for p_idx in range(n_valid4 + n_dapo4):
        is_dapo = p_idx in dapo_pos4
        cluster = p_idx % 3
        shared_b = 14 if not is_dapo else 6
        uniq_b = 4 if not is_dapo else 2
        p_ids = _make_prompt_tokens(cluster, shared_b, uniq_b, p_idx, run_salt ^ 0x4444)
        siblings = []
        for s in range(G4):
            dec_len = rng4.randint(24, 54) if not is_dapo else rng4.randint(10, 18)
            rew = 1.0 if is_dapo else (1.0 if s < 2 else 0.0)
            siblings.append(
                {
                    "turns": [{"prompt_ids": p_ids, "decode_tokens": dec_len, "tool_delay": 0}],
                    "reward": rew,
                }
            )
        prompts4.append(
            {
                "uid": f"t{p_idx}x{(run_salt + p_idx * 59) & 0xFFFF:04x}",
                "prompt_ids": p_ids,
                "max_tokens": 128,
                "is_dapo": is_dapo,
                "siblings": siblings,
            }
        )
    # Alternating fast (2 ticks) and slow (8 ticks) trainer steps
    mb_durs4: list[int] = []
    for st in range(S4):
        d = 2 if (st // 3) % 2 == 0 else 8
        mb_durs4.extend([d] * P4)
    traces.append(
        _build_trace(
            idx=3,
            name="tight_staleness_backpressure_and_slow_trainer_shift",
            seed=40404,
            total_steps=S4,
            train_batch_size=B4,
            parameter_sync_step=P4,
            rollout_n=G4,
            max_off_policy_threshold=2,
            watermark_batches=3.0,
            max_outstanding_batches=5.0,
            switch_threshold_ratio=0.67,
            standalone_specs=[
                {"server_id": "std-0", "pool": "standalone", "req_cap": 6, "kv_block_cap": 240, "lru_blocks": 160},
                {"server_id": "std-1", "pool": "standalone", "req_cap": 6, "kv_block_cap": 240, "lru_blocks": 160},
                {"server_id": "std-2", "pool": "standalone", "req_cap": 6, "kv_block_cap": 240, "lru_blocks": 160},
            ],
            hybrid_specs=[
                {"server_id": "hyb-0", "pool": "hybrid", "req_cap": 6, "kv_block_cap": 240, "lru_blocks": 160},
                {"server_id": "hyb-1", "pool": "hybrid", "req_cap": 6, "kv_block_cap": 240, "lru_blocks": 160},
            ],
            c_to_roll=4,
            c_to_train=4,
            c_prefill=0.80,
            prefix_discount=0.78,
            w_stale=0.0028,
            w_abort=0.010,
            minibatch_durations=mb_durs4,
            prompts=prompts4,
            speed_schedule={
                "std-0": [(0, 44.0)],
                "std-1": [(0, 44.0)],
                "std-2": [(0, 44.0)],
                "hyb-0": [(0, 46.0)],
                "hyb-1": [(0, 46.0)],
            },
            max_ticks=1000,
        )
    )

    # ------------------------------------------------------------------ #
    # Trace 5: coupled_kv_pressure_multiturn_mixed_regime
    # All 4 dynamics coupled: tight KV blocks, drifting straggler, multi-turn tail,
    # shifting DAPO yield, tight staleness=3, and meaningful hybrid switch/abort cost.
    # ------------------------------------------------------------------ #
    rng5 = random.Random(50505)
    S5, B5, P5, G5 = 12, 6, 3, 4
    n_valid5 = S5 * B5
    prompts5: list[dict[str, Any]] = []
    valid_seen5 = 0
    p_idx5 = 0
    while valid_seen5 < n_valid5:
        dapo_prob = 0.45 if 20 <= valid_seen5 < 46 else 0.12
        is_dapo = (valid_seen5 < n_valid5 - 1) and (rng5.random() < dapo_prob)
        cluster = p_idx5 % 9
        shared_b = 20 if not is_dapo else 6
        uniq_b = 5 if not is_dapo else 2
        p_ids = _make_prompt_tokens(cluster, shared_b, uniq_b, p_idx5, run_salt ^ 0x5555)
        siblings = []
        for s in range(G5):
            turns = 3 if (not is_dapo and p_idx5 % 5 == 0 and s < 2) else (2 if not is_dapo and (p_idx5 + s) % 3 == 0 else 1)
            t_list = []
            cur_prompt = p_ids
            for k in range(turns):
                dec_len = rng5.randint(28, 60) if not is_dapo else rng5.randint(10, 18)
                tool_d = rng5.randint(1, 2) if k < turns - 1 else 0
                t_list.append(
                    {
                        "prompt_ids": cur_prompt,
                        "decode_tokens": dec_len,
                        "tool_delay": tool_d,
                    }
                )
                if k < turns - 1:
                    cur_prompt = _make_continuation_tokens(cur_prompt, k, dec_len, 4, p_idx5, s, run_salt ^ 0x5555)
            rew = 1.0 if is_dapo else (1.0 if s == 0 else 0.0)
            siblings.append({"turns": t_list, "reward": rew})
        prompts5.append(
            {
                "uid": f"c{p_idx5}x{(run_salt + p_idx5 * 71) & 0xFFFF:04x}",
                "prompt_ids": p_ids,
                "max_tokens": 160,
                "is_dapo": is_dapo,
                "siblings": siblings,
            }
        )
        if not is_dapo:
            valid_seen5 += 1
        p_idx5 += 1
    mb_durs5: list[int] = []
    for st in range(S5):
        d = 3 if st < 6 else 5
        mb_durs5.extend([d] * P5)
    traces.append(
        _build_trace(
            idx=4,
            name="coupled_kv_pressure_multiturn_mixed_regime",
            seed=50505,
            total_steps=S5,
            train_batch_size=B5,
            parameter_sync_step=P5,
            rollout_n=G5,
            max_off_policy_threshold=3,
            watermark_batches=1.5,
            max_outstanding_batches=3.0,
            switch_threshold_ratio=0.67,
            standalone_specs=[
                {"server_id": "std-0", "pool": "standalone", "req_cap": 5, "kv_block_cap": 100, "lru_blocks": 96},
                {"server_id": "std-1", "pool": "standalone", "req_cap": 5, "kv_block_cap": 100, "lru_blocks": 96},
                {"server_id": "std-2", "pool": "standalone", "req_cap": 5, "kv_block_cap": 100, "lru_blocks": 96},
            ],
            hybrid_specs=[
                {"server_id": "hyb-0", "pool": "hybrid", "req_cap": 5, "kv_block_cap": 100, "lru_blocks": 96},
                {"server_id": "hyb-1", "pool": "hybrid", "req_cap": 5, "kv_block_cap": 100, "lru_blocks": 96},
            ],
            c_to_roll=4,
            c_to_train=4,
            c_prefill=0.90,
            prefix_discount=0.84,
            w_stale=0.0020,
            w_abort=0.016,
            minibatch_durations=mb_durs5,
            prompts=prompts5,
            speed_schedule={
                "std-0": [(0, 48.0), (40, 10.0), (160, 46.0)],
                "std-1": [(0, 48.0), (120, 11.0), (240, 46.0)],
                "std-2": [(0, 50.0)],
                "hyb-0": [(0, 48.0)],
                "hyb-1": [(0, 48.0)],
            },
            max_ticks=1200,
        )
    )

    return traces


# --------------------------------------------------------------------------- #
# Authoritative Replica Physics & Provable Offline Lower Bound
# --------------------------------------------------------------------------- #


def _prompt_blocks(token_ids: list[int]) -> tuple[tuple[int, ...], ...]:
    n_blocks = len(token_ids) // TOKENS_PER_BLOCK
    return tuple(
        tuple(token_ids[i * TOKENS_PER_BLOCK : (i + 1) * TOKENS_PER_BLOCK])
        for i in range(n_blocks)
    )


def _speed_at(schedule: list[tuple[int, float]], tick: int) -> float:
    speed = schedule[0][1]
    for t_start, val in schedule:
        if tick >= t_start:
            speed = val
        else:
            break
    return speed


class _ReplicaState:
    def __init__(self, spec: dict[str, Any], schedule: list[tuple[int, float]]) -> None:
        self.server_id = str(spec["server_id"])
        self.pool = str(spec["pool"])
        self.req_cap = int(spec["req_cap"])
        self.kv_block_cap = int(spec["kv_block_cap"])
        self.lru_blocks = int(spec["lru_blocks"])
        self.schedule = schedule
        self.active: list[dict[str, Any]] = []
        self.queue: deque[dict[str, Any]] = deque()
        # Per-replica LRU prefix cache mapping prefix-block chain hash -> None
        self.prefix_lru: OrderedDict[tuple[int, tuple[int, ...]], None] = OrderedDict()

    def kv_used(self) -> int:
        return sum(int(job["kv_blocks"]) for job in self.active)

    def admit_from_queue(self, c_prefill: float, prefix_discount: float) -> None:
        while self.queue and len(self.active) < self.req_cap:
            nxt = self.queue[0]
            need_kv = int(nxt["kv_blocks"])
            if self.active and self.kv_used() + need_kv > self.kv_block_cap:
                break
            job = self.queue.popleft()
            blocks = _prompt_blocks(job["prompt_ids"])
            matched_blocks = 0
            for pos, blk in enumerate(blocks):
                key = (pos, blk)
                if key in self.prefix_lru:
                    self.prefix_lru.move_to_end(key)
                    matched_blocks += 1
                else:
                    break
            # Insert all prompt blocks into LRU cache
            for pos, blk in enumerate(blocks):
                key = (pos, blk)
                self.prefix_lru[key] = None
                self.prefix_lru.move_to_end(key)
            while len(self.prefix_lru) > self.lru_blocks:
                self.prefix_lru.popitem(last=False)

            prompt_toks = len(job["prompt_ids"])
            cached_toks = matched_blocks * TOKENS_PER_BLOCK
            eff_prefill = (prompt_toks - cached_toks) + (1.0 - prefix_discount) * cached_toks
            prefill_work = c_prefill * eff_prefill
            if job.get("is_resume", False):
                job["reprefill_work"] = prefill_work
            job["total_work"] = prefill_work + float(job["remaining_decode"])
            job["prefill_work"] = prefill_work
            job["work_done"] = 0.0
            self.active.append(job)


def _compute_cost_opt(trace: dict[str, Any]) -> float:
    """Provable offline lower bound cost_opt <= cost(pi) for EVERY feasible schedule pi.

    Proof:
    1. Mandatory valid work W_V_min: Every valid prompt g in V (|V| = S * B) MUST complete
       fresh at least once (stale evictions recycle g; DAPO prompts are excluded from V so
       the bound holds even if a clairvoyant policy parked DAPO prompts). For every turn
       (g, i, k) with g in V, cached prefix blocks cannot exceed the longest contiguous
       prefix shared with ANY other turn in the entire epoch; moreover, for every prefix
       chain (pos, block) occurring exclusively in V (never in any DAPO prompt), at least
       one turn in V suffers a cold prefill surcharge c_prefill * alpha * TOKENS_PER_BLOCK.
    2. Hybrid/Standalone GPU work conservation before last mini-batch: All S * B valid groups
       must finish BEFORE the final mini-batch (duration T_last) begins at tick T - T_last.
       During [0, T - T_last), earlier training mini-batches occupy T_train - T_last ticks,
       so Hybrid GPUs can serve rollouts for at most (T - T_last) - (T_train - T_last) =
       T - T_train ticks inside [0, T - T_last). On each tick t, replica r delivers at most
       req_cap_r * v_r(t) work. Thus the smallest T >= T_train satisfying
         sum_{t=0}^{T - T_last - 1} V_std(t) + max_{|A| = T - T_train, A subset [0, T - T_last)} sum_{t in A} V_hyb(t) >= W_V_min
       is a provable lower bound T_wc <= T_total(pi).
    3. First-minibatch causal solo critical path: Mini-batch (1, 0) requires b = B / P valid
       groups to finish before training can begin. Even at max instantaneous replica speed
       across the entire cluster with optimistic prefix hits and zero queuing, the b-th
       smallest solo completion time among valid prompts in V gives t_first_min, so
       T_total(pi) >= t_first_min + T_train.
    4. Since W_stale(pi) >= 0 and W_abort(pi) >= 0, cost_opt = max(t_first_min + T_train, T_wc) <= cost(pi).
    """
    c_prefill = float(trace["c_prefill"])
    alpha = float(trace["prefix_discount"])
    mb_durs = [int(d) for d in trace["minibatch_durations"]]
    t_train = sum(mb_durs)
    t_last = mb_durs[-1]
    mini_batch_size = int(trace["train_batch_size"]) // int(trace["parameter_sync_step"])

    # Count prefix-block occurrences across ALL turns (valid + DAPO)
    chain_counts_all: dict[tuple[int, tuple[int, ...]], int] = {}
    chain_in_dapo: set[tuple[int, tuple[int, ...]]] = set()
    chain_in_valid: set[tuple[int, tuple[int, ...]]] = set()

    for p in trace["prompts"]:
        is_dapo = bool(p["is_dapo"])
        for sib in p["siblings"]:
            for turn in sib["turns"]:
                blocks = _prompt_blocks(turn["prompt_ids"])
                for pos, blk in enumerate(blocks):
                    key = (pos, blk)
                    chain_counts_all[key] = chain_counts_all.get(key, 0) + 1
                    if is_dapo:
                        chain_in_dapo.add(key)
                    else:
                        chain_in_valid.add(key)

    # Max cluster single-replica speed across all ticks for solo critical-path bound
    all_speeds = [
        val for sched in trace["speed_schedule"].values() for (_t, val) in sched
    ]
    v_max_global = max(all_speeds)

    w_v_min = 0.0
    solo_valid_times: list[int] = []

    for p in trace["prompts"]:
        if p["is_dapo"]:
            continue
        group_solo = 0
        for sib in p["siblings"]:
            sib_solo = 0
            for turn in sib["turns"]:
                blocks = _prompt_blocks(turn["prompt_ids"])
                max_match_blocks = 0
                for pos, blk in enumerate(blocks):
                    if chain_counts_all[(pos, blk)] >= 2:
                        max_match_blocks += 1
                    else:
                        break
                prompt_toks = len(turn["prompt_ids"])
                cached_toks = max_match_blocks * TOKENS_PER_BLOCK
                eff_prefill = (prompt_toks - cached_toks) + (1.0 - alpha) * cached_toks
                turn_w_min = c_prefill * eff_prefill + float(turn["decode_tokens"])
                w_v_min += turn_w_min
                sib_solo += max(1, math.ceil(turn_w_min / v_max_global)) + int(turn["tool_delay"])
            if sib_solo > group_solo:
                group_solo = sib_solo
        solo_valid_times.append(group_solo)

    # Cold-prefill surcharge: every prefix chain appearing ONLY in valid prompts (>=2 times)
    # must incur at least 1 cold prefill miss across the entire run.
    exclusive_valid_shared = {
        k for k in (chain_in_valid - chain_in_dapo) if chain_counts_all[k] >= 2
    }
    w_v_min += len(exclusive_valid_shared) * c_prefill * alpha * TOKENS_PER_BLOCK

    solo_valid_times.sort()
    t_first_min = solo_valid_times[mini_batch_size - 1]
    t_cp = t_first_min + t_train

    # Compute exact aggregate work-conservation bound T_wc
    std_specs = trace["standalone_servers"]
    hyb_specs = trace["hybrid_servers"]
    scheds = trace["speed_schedule"]

    def _v_std(tick: int) -> float:
        return sum(int(s["req_cap"]) * _speed_at(scheds[s["server_id"]], tick) for s in std_specs)

    def _v_hyb(tick: int) -> float:
        return sum(int(s["req_cap"]) * _speed_at(scheds[s["server_id"]], tick) for s in hyb_specs)

    # Precompute cumulative standalone capacity and hybrid capacity list
    t_cap = max(int(trace["max_ticks"]) + 50, t_train + 50)
    std_prefix = [0.0] * (t_cap + 1)
    hyb_vals = [0.0] * t_cap
    for t in range(t_cap):
        std_prefix[t + 1] = std_prefix[t] + _v_std(t)
        hyb_vals[t] = _v_hyb(t)

    # Find smallest T >= t_train satisfying work conservation
    t_wc = t_train
    while t_wc < t_cap:
        end_roll = t_wc - t_last
        hyb_ticks = t_wc - t_train
        std_cap = std_prefix[max(0, end_roll)]
        if hyb_ticks > 0 and end_roll > 0:
            top_hyb = sorted(hyb_vals[:end_roll], reverse=True)[:hyb_ticks]
            hyb_cap = sum(top_hyb)
        else:
            hyb_cap = 0.0
        if std_cap + hyb_cap >= w_v_min - 1e-9:
            break
        t_wc += 1

    return float(max(t_cp, t_wc))


# --------------------------------------------------------------------------- #
# Authoritative Probe Validator
# --------------------------------------------------------------------------- #


def _assert_probes(obs: dict[str, Any], probe_salt: int) -> None:
    expected_keys = {
        "lb_empty_pool_raises",
        "lb_full_determinism_and_sticky",
        "lb_add_remove_and_stale_sticky",
        "lb_clear_sticky_cache_contract",
        "lb_require_fields_contract",
        "dl_off_policy_none_bypass",
        "dl_drop_staleness_eviction",
        "dl_dapo_zero_variance_filter",
        "dl_wait_strategy_blocks_on_stale_inflight",
        "trainer_disabled_hybrid_noop",
    }
    if set(obs.keys()) != expected_keys:
        raise RuntimeError(f"probe key mismatch: got {sorted(obs.keys())}")

    p1 = obs["lb_empty_pool_raises"]
    if not (p1.get("raised") is True and p1.get("exc_type") == "RuntimeError"):
        raise RuntimeError(f"probe lb_empty_pool_raises failed: {p1}")

    p2 = obs["lb_full_determinism_and_sticky"]
    if p2.get("seq1") != p2.get("seq2") or len(p2.get("seq1", [])) != 8:
        raise RuntimeError(f"probe lb_full_determinism_and_sticky non-deterministic: {p2}")
    if (
        p2.get("inflight_before") != 8
        or p2.get("inflight_after") != 0
        or p2.get("inflight_after_extra") != 0
    ):
        raise RuntimeError(f"probe lb_full_determinism_and_sticky inflight mismatch: {p2}")

    p3 = obs["lb_add_remove_and_stale_sticky"]
    if p3.get("second_sid") == p3.get("first_sid"):
        raise RuntimeError(f"probe lb_add_remove_and_stale_sticky routed to removed server: {p3}")
    if p3.get("second_sid") not in p3.get("active_servers", []):
        raise RuntimeError(f"probe lb_add_remove_and_stale_sticky routed outside active pool: {p3}")
    if len(p3.get("active_servers", [])) != 2:
        raise RuntimeError(f"probe lb_add_remove_and_stale_sticky active count mismatch: {p3}")

    p4 = obs["lb_clear_sticky_cache_contract"]
    if not (
        p4.get("is_dict") is True
        and p4.get("has_cleared_entries") is True
        and p4.get("cleared_entries", -1) >= 0
        and p4.get("has_server_loads") is True
        and p4.get("status_active") == 2
        and p4.get("status_total_inflight") == 2
    ):
        raise RuntimeError(f"probe lb_clear_sticky_cache_contract failed: {p4}")

    p5 = obs["lb_require_fields_contract"]
    if not all(p5.get(k) is True for k in ("acq_is_list", "acq_all_str", "rel_is_list", "rel_all_str")):
        raise RuntimeError(f"probe lb_require_fields_contract failed: {p5}")

    p6 = obs["dl_off_policy_none_bypass"]
    if p6.get("sampleable") != [f"uold{probe_salt}"] or p6.get("ready") is not True:
        raise RuntimeError(f"probe dl_off_policy_none_bypass failed: {p6}")

    p7 = obs["dl_drop_staleness_eviction"]
    expected_kept = sorted([f"uedge{probe_salt}", f"ufresh{probe_salt}"])
    if p7.get("sampleable") != expected_kept or p7.get("ready") is not True or p7.get("evicted_samples") != 1:
        raise RuntimeError(f"probe dl_drop_staleness_eviction failed: {p7}")

    p8 = obs["dl_dapo_zero_variance_filter"]
    if p8.get("sampleable") != [f"uvar{probe_salt}"] or p8.get("ready") is not True or p8.get("dapo_evicted") != 1:
        raise RuntimeError(f"probe dl_dapo_zero_variance_filter failed: {p8}")

    p9 = obs["dl_wait_strategy_blocks_on_stale_inflight"]
    if p9.get("sampleable") != [f"ufin{probe_salt}"] or p9.get("ready") is not False:
        raise RuntimeError(f"probe dl_wait_strategy_blocks_on_stale_inflight failed: {p9}")

    p10 = obs["trainer_disabled_hybrid_noop"]
    if (
        p10.get("mode") != "trainer"
        or p10.get("events") != []
        or p10.get("ckpt_updates") != 0
        or p10.get("ckpt_resumes") != 0
    ):
        raise RuntimeError(f"probe trainer_disabled_hybrid_noop failed: {p10}")


# --------------------------------------------------------------------------- #
# Authoritative Online Causal Simulation Driver
# --------------------------------------------------------------------------- #


def _run_trace(session: InteractiveWorkerSession, trace: dict[str, Any]) -> dict[str, Any]:
    """Drive one trace strictly tick-by-tick over the O_CLOEXEC pipe."""
    public_cfg = {
        "trace_name": trace["opaque_name"],
        "rng_seed": trace["rng_seed"],
        "total_training_steps": trace["total_training_steps"],
        "train_batch_size": trace["train_batch_size"],
        "parameter_sync_step": trace["parameter_sync_step"],
        "rollout_n": trace["rollout_n"],
        "max_off_policy_threshold": trace["max_off_policy_threshold"],
        "watermark_batches": trace["watermark_batches"],
        "max_outstanding_batches": trace["max_outstanding_batches"],
        "switch_threshold_ratio": trace["switch_threshold_ratio"],
        "adaptive_switch_threshold": trace["adaptive_switch_threshold"],
        "switch_threshold_step_up": trace["switch_threshold_step_up"],
        "switch_threshold_step_down": trace["switch_threshold_step_down"],
        "switch_threshold_release_steps": trace["switch_threshold_release_steps"],
        "switch_cost_window_size": trace["switch_cost_window_size"],
        "standalone_servers": [
            {
                "server_id": s["server_id"],
                "pool": s["pool"],
                "req_cap": s["req_cap"],
                "kv_block_cap": s["kv_block_cap"],
            }
            for s in trace["standalone_servers"]
        ],
        "hybrid_servers": [
            {
                "server_id": s["server_id"],
                "pool": s["pool"],
                "req_cap": s["req_cap"],
                "kv_block_cap": s["kv_block_cap"],
            }
            for s in trace["hybrid_servers"]
        ],
        "initial_mode": trace["initial_mode"],
        "tick_seconds": trace["tick_seconds"],
    }
    session.send_json({"cmd": "start_trace", "trace_config": public_cfg})
    ack = session.recv_json(timeout_sec=30.0)
    if ack.get("cmd") != "trace_started":
        raise RuntimeError(f"unexpected start_trace ack: {ack}")

    # Build authoritative parent state
    replicas: dict[str, _ReplicaState] = {}
    std_ids: set[str] = set()
    hyb_ids: set[str] = set()
    for s in trace["standalone_servers"]:
        sid = str(s["server_id"])
        replicas[sid] = _ReplicaState(s, trace["speed_schedule"][sid])
        std_ids.add(sid)
    for s in trace["hybrid_servers"]:
        sid = str(s["server_id"])
        replicas[sid] = _ReplicaState(s, trace["speed_schedule"][sid])
        hyb_ids.add(sid)

    c_to_roll = int(trace["c_to_roll"])
    c_to_train = int(trace["c_to_train"])
    c_prefill = float(trace["c_prefill"])
    prefix_discount = float(trace["prefix_discount"])
    w_stale = float(trace["w_stale"])
    w_abort = float(trace["w_abort"])
    total_steps = int(trace["total_training_steps"])
    param_sync = int(trace["parameter_sync_step"])
    mini_batch_size = int(trace["train_batch_size"]) // param_sync
    rollout_n = int(trace["rollout_n"])
    max_stale = int(trace["max_off_policy_threshold"])
    mb_durs = list(trace["minibatch_durations"])

    # Prompt stream: queue of (base_prompt_dict, attempt_index)
    prompt_queue: deque[tuple[dict[str, Any], int]] = deque(
        (p, 0) for p in trace["prompts"]
    )
    active_prompts: dict[str, dict[str, Any]] = {}  # live_uid -> state
    consumed_base_uids: set[str] = set()
    # Tool continuations waiting for tool_delay: tick_ready -> list[dict]
    tool_wait_by_tick: dict[int, list[dict[str, Any]]] = {}

    hybrid_state = "ACTIVE" if trace["initial_mode"] == "rollout" else "INACTIVE"
    # ACTIVE, WAKING (until wake_ready_tick), INACTIVE
    wake_ready_tick = 0
    trainer_busy_until = -1
    trainer_busy_kind: str | None = None  # "switch_to_trainer", "switch_to_rollout", "minibatch"
    trainer_busy_dur = 0
    current_step = 1
    current_mb_idx = 0
    completed_mbs = 0
    total_mbs = total_steps * param_sync

    stale_work_total = 0.0
    abort_work_total = 0.0
    stale_evictions_count = 0
    abort_count = 0
    hybrid_switches_count = 0

    worker_decision_ms: list[float] = []
    parent_rtt_ms: list[float] = []

    pending_completed_turns: list[dict[str, Any]] = []
    pending_aborted_turns: list[dict[str, Any]] = []

    finish_tick: int | None = None
    max_ticks = int(trace["max_ticks"])

    for t in range(max_ticks + 1):
        # 1. Check trainer timer completions at start of tick t
        trainer_event: dict[str, Any] | None = None
        if trainer_busy_kind is not None and t >= trainer_busy_until:
            kind = trainer_busy_kind
            dur = trainer_busy_dur
            trainer_busy_kind = None
            if kind == "switch_to_rollout":
                hybrid_state = "ACTIVE"
                trainer_event = {"kind": "switch_to_rollout_done", "duration_ticks": dur}
            elif kind == "switch_to_trainer":
                hybrid_state = "INACTIVE"
                trainer_event = {"kind": "switch_to_trainer_done", "duration_ticks": dur}
            elif kind == "minibatch":
                completed_mbs += 1
                current_mb_idx += 1
                if current_mb_idx >= param_sync:
                    current_mb_idx = 0
                    if completed_mbs < total_mbs:
                        current_step += 1
                trainer_event = {"kind": "minibatch_done"}
                if completed_mbs >= total_mbs:
                    finish_tick = t

        # 2. Collect next-turn tool arrivals ready at tick t
        next_turn_arrivals = tool_wait_by_tick.pop(t, [])

        # 3. Send tick message to worker and handle any on-demand fetch_prompts RPCs
        tick_msg = {
            "cmd": "tick",
            "t": t,
            "completed_turns": pending_completed_turns,
            "aborted_turns": pending_aborted_turns,
            "next_turn_arrivals": next_turn_arrivals,
            "trainer_event": trainer_event,
            "recycled_available": len(prompt_queue) > 0,
        }
        pending_completed_turns = []
        pending_aborted_turns = []

        rtt_t0 = time.perf_counter()
        session.send_json(tick_msg)
        while True:
            resp = session.recv_json(timeout_sec=30.0)
            rcmd = resp.get("cmd")
            if rcmd == "fetch_prompts":
                req_cnt = int(resp.get("count", 0))
                if req_cnt <= 0 or req_cnt > 128:
                    raise RuntimeError(f"invalid fetch_prompts count: {req_cnt}")
                sent_items: list[dict[str, Any]] = []
                for _ in range(req_cnt):
                    if not prompt_queue:
                        break
                    base_p, attempt = prompt_queue.popleft()
                    live_uid = base_p["uid"] if attempt == 0 else f"{base_p['uid']}r{attempt}"
                    active_prompts[live_uid] = {
                        "base_prompt": base_p,
                        "attempt": attempt,
                        "dispatch_step": current_step,
                        "finished_sessions": set(),
                        "rollout_work": 0.0,
                        "consumed": False,
                        "evicted": False,
                        "sessions_state": {
                            s: {
                                "turn_index": 0,
                                "done": False,
                                "in_flight": False,
                            }
                            for s in range(rollout_n)
                        },
                    }
                    sent_items.append(
                        {
                            "uid": live_uid,
                            "prompt_ids": base_p["prompt_ids"],
                            "max_tokens": base_p["max_tokens"],
                        }
                    )
                session.send_json(
                    {
                        "cmd": "prompts",
                        "items": sent_items,
                        "exhausted": len(prompt_queue) == 0,
                    }
                )
            elif rcmd == "tick_result":
                break
            else:
                raise RuntimeError(f"unexpected worker message during tick {t}: {resp}")
        rtt_ms = (time.perf_counter() - rtt_t0) * 1000.0
        parent_rtt_ms.append(rtt_ms)
        worker_decision_ms.append(float(resp["decision_ms"]))

        # 4. Validate and execute worker actions authoritatively
        for act in resp.get("actions", []):
            atype = act.get("type")
            if atype == "switch_to_rollout":
                if hybrid_state != "INACTIVE" or trainer_busy_kind is not None:
                    raise RuntimeError(
                        f"illegal switch_to_rollout at tick {t}: hybrid={hybrid_state}, busy={trainer_busy_kind}"
                    )
                hybrid_switches_count += 1
                hybrid_state = "WAKING"
                wake_ready_tick = t + c_to_roll
                trainer_busy_kind = "switch_to_rollout"
                trainer_busy_until = t + c_to_roll
                trainer_busy_dur = c_to_roll

            elif atype == "switch_to_trainer":
                if hybrid_state == "INACTIVE" or trainer_busy_kind is not None:
                    raise RuntimeError(
                        f"illegal switch_to_trainer at tick {t}: hybrid={hybrid_state}, busy={trainer_busy_kind}"
                    )
                hybrid_state = "INACTIVE"
                trainer_busy_kind = "switch_to_trainer"
                trainer_busy_until = t + c_to_train
                trainer_busy_dur = c_to_train
                # Abort ALL active and queued turns on hybrid replicas!
                for h_id in sorted(hyb_ids):
                    rep = replicas[h_id]
                    to_abort = list(rep.active) + list(rep.queue)
                    rep.active.clear()
                    rep.queue.clear()
                    for job in to_abort:
                        abort_count += 1
                        # Compute generated tokens so far
                        if job.get("work_done", 0.0) > job.get("prefill_work", 0.0):
                            dec_done = int(
                                min(
                                    job["remaining_decode"] - 1,
                                    math.floor(job["work_done"] - job["prefill_work"]),
                                )
                            )
                        else:
                            dec_done = 0
                        dec_done = max(0, dec_done)
                        rem_dec = max(1, int(job["remaining_decode"]) - dec_done)
                        # Build resumed prompt_ids = old prompt_ids + partial generated tokens
                        if dec_done > 0:
                            ext_base = ((job["session_id"] * 1009 + job["turn_index"] * 37) & 0xFFFF) + 9_000_000
                            resume_prompt = list(job["prompt_ids"]) + [
                                ext_base + i for i in range(dec_done)
                            ]
                        else:
                            resume_prompt = list(job["prompt_ids"])
                        # Keep partial job spec in parent for exact resume verification
                        pstate = active_prompts[job["uid"]]
                        pstate["sessions_state"][job["session_id"]]["resume_job"] = {
                            "prompt_ids": resume_prompt,
                            "remaining_decode": rem_dec,
                            "tool_delay": job["tool_delay"],
                            "turn_index": job["turn_index"],
                            "max_tokens": rem_dec,
                        }
                        pstate["sessions_state"][job["session_id"]]["in_flight"] = False
                        pending_aborted_turns.append(
                            {
                                "request_id": job["request_id"],
                                "uid": job["uid"],
                                "session_id": job["session_id"],
                                "turn_index": job["turn_index"],
                                "resume_prompt_ids": resume_prompt,
                                "remaining_max_tokens": rem_dec,
                                "global_steps": pstate["dispatch_step"],
                                "server_id": h_id,
                            }
                        )

            elif atype == "consume_minibatch":
                if hybrid_state != "INACTIVE" or trainer_busy_kind is not None:
                    raise RuntimeError(
                        f"illegal consume_minibatch while hybrid={hybrid_state} or busy={trainer_busy_kind} at tick {t}"
                    )
                step_num = int(act["step"])
                uids = act.get("uids", [])
                if step_num != current_step:
                    raise RuntimeError(f"minibatch step mismatch: got {step_num}, expected {current_step}")
                if len(uids) != mini_batch_size or len(set(uids)) != mini_batch_size:
                    raise RuntimeError(f"invalid minibatch uids count/duplicates: {uids}")
                for u in uids:
                    if u not in active_prompts:
                        raise RuntimeError(f"consumed unknown prompt uid: {u}")
                    ps = active_prompts[u]
                    if ps["consumed"] or ps["evicted"]:
                        raise RuntimeError(f"double-consumed or evicted prompt uid: {u}")
                    if len(ps["finished_sessions"]) < rollout_n:
                        raise RuntimeError(f"consumed unfinished prompt uid: {u}")
                    if ps["base_prompt"]["is_dapo"]:
                        raise RuntimeError(f"consumed DAPO zero-variance prompt uid: {u}")
                    span = current_step - int(ps["dispatch_step"]) + 1
                    if span > max_stale:
                        raise RuntimeError(
                            f"consumed stale prompt uid={u}: span={span} > max_off_policy_threshold={max_stale}"
                        )
                    base_uid = ps["base_prompt"]["uid"]
                    if base_uid in consumed_base_uids:
                        raise RuntimeError(f"base prompt {base_uid} consumed twice!")
                    consumed_base_uids.add(base_uid)
                    ps["consumed"] = True

                dur = mb_durs[completed_mbs]
                trainer_busy_kind = "minibatch"
                trainer_busy_until = t + dur
                trainer_busy_dur = dur

            elif atype == "tq_evict":
                for u in act.get("uids", []):
                    if u not in active_prompts:
                        raise RuntimeError(f"tq_evict unknown uid: {u}")
                    ps = active_prompts[u]
                    if ps["evicted"] or ps["consumed"]:
                        continue
                    if len(ps["finished_sessions"]) < rollout_n:
                        raise RuntimeError(f"tq_evict on unfinished prompt: {u}")
                    span = current_step - int(ps["dispatch_step"]) + 1
                    if span > max_stale:
                        ps["evicted"] = True
                        stale_evictions_count += 1
                        stale_work_total += float(ps["rollout_work"])
                        # Recycle stale-evicted prompts so hard prompts cannot be skipped
                        prompt_queue.append((ps["base_prompt"], int(ps["attempt"]) + 1))
                    elif ps["base_prompt"]["is_dapo"]:
                        # Valid DAPO zero-variance eviction (no stale penalty, no recycle)
                        ps["evicted"] = True
                    else:
                        raise RuntimeError(
                            f"tq_evict on fresh non-DAPO prompt uid={u}: span={span} <= {max_stale}"
                        )

            elif atype == "route_turn":
                sid_srv = str(act["server_id"])
                uid = str(act["uid"])
                session_id = int(act["session_id"])
                turn_index = int(act["turn_index"])
                is_resume = bool(act.get("is_resume", False))
                req_id = str(act["request_id"])

                if sid_srv not in replicas:
                    raise RuntimeError(f"routed to nonexistent server: {sid_srv}")
                if sid_srv in hyb_ids and hybrid_state == "INACTIVE":
                    raise RuntimeError(f"routed to inactive/removed hybrid server {sid_srv} at tick {t}")
                if uid not in active_prompts:
                    raise RuntimeError(f"routed unknown prompt uid: {uid}")
                ps = active_prompts[uid]
                sstate = ps["sessions_state"][session_id]
                if sstate["done"] or sstate["in_flight"]:
                    raise RuntimeError(f"duplicate/invalid route for {uid} s={session_id}")

                sib_spec = ps["base_prompt"]["siblings"][session_id]
                if is_resume:
                    rjob = sstate.pop("resume_job", None)
                    if rjob is None:
                        raise RuntimeError(f"unexpected resume route for {uid} s={session_id}")
                    prompt_ids = rjob["prompt_ids"]
                    rem_dec = int(rjob["remaining_decode"])
                    tool_d = int(rjob["tool_delay"])
                else:
                    if turn_index != int(sstate["turn_index"]) or turn_index >= len(sib_spec["turns"]):
                        raise RuntimeError(f"turn_index mismatch for {uid} s={session_id}: {turn_index}")
                    tspec = sib_spec["turns"][turn_index]
                    prompt_ids = tspec["prompt_ids"]
                    rem_dec = int(tspec["decode_tokens"])
                    tool_d = int(tspec["tool_delay"])

                kv_blocks = max(1, (len(prompt_ids) + rem_dec + TOKENS_PER_BLOCK - 1) // TOKENS_PER_BLOCK)
                sstate["in_flight"] = True
                replicas[sid_srv].queue.append(
                    {
                        "request_id": req_id,
                        "uid": uid,
                        "session_id": session_id,
                        "turn_index": turn_index,
                        "prompt_ids": prompt_ids,
                        "remaining_decode": rem_dec,
                        "tool_delay": tool_d,
                        "kv_blocks": kv_blocks,
                        "is_resume": is_resume,
                    }
                )
            else:
                raise RuntimeError(f"unknown worker action type: {atype!r}")

        if finish_tick is not None:
            break

        # 5. Advance replica physics by 1 tick (active replicas only!)
        for srv_id, rep in replicas.items():
            if srv_id in hyb_ids and hybrid_state != "ACTIVE":
                continue
            rep.admit_from_queue(c_prefill, prefix_discount)
            speed = _speed_at(rep.schedule, t)
            still_active: list[dict[str, Any]] = []
            for job in rep.active:
                if job.get("is_resume", False) and not job.get("abort_accounted", False):
                    abort_work_total += float(job.get("reprefill_work", 0.0))
                    job["abort_accounted"] = True
                job["work_done"] += speed
                if job["work_done"] >= job["total_work"] - 1e-9:
                    uid = job["uid"]
                    sid = int(job["session_id"])
                    tidx = int(job["turn_index"])
                    ps = active_prompts[uid]
                    ps["rollout_work"] += float(job["total_work"])
                    sib_spec = ps["base_prompt"]["siblings"][sid]
                    sstate = ps["sessions_state"][sid]
                    sstate["in_flight"] = False
                    next_tidx = tidx + 1
                    if next_tidx >= len(sib_spec["turns"]):
                        sstate["done"] = True
                        ps["finished_sessions"].add(sid)
                        pending_completed_turns.append(
                            {
                                "request_id": job["request_id"],
                                "server_id": srv_id,
                                "uid": uid,
                                "session_id": sid,
                                "turn_index": tidx,
                                "done_trajectory": True,
                                "reward": float(sib_spec["reward"]),
                                "global_steps": int(ps["dispatch_step"]),
                            }
                        )
                    else:
                        sstate["turn_index"] = next_tidx
                        pending_completed_turns.append(
                            {
                                "request_id": job["request_id"],
                                "server_id": srv_id,
                                "uid": uid,
                                "session_id": sid,
                                "turn_index": tidx,
                                "done_trajectory": False,
                                "reward": 0.0,
                                "global_steps": int(ps["dispatch_step"]),
                            }
                        )
                        next_tspec = sib_spec["turns"][next_tidx]
                        ready_t = t + 1 + int(job["tool_delay"])
                        tool_wait_by_tick.setdefault(ready_t, []).append(
                            {
                                "request_id": job["request_id"],
                                "uid": uid,
                                "session_id": sid,
                                "turn_index": next_tidx,
                                "prompt_ids": next_tspec["prompt_ids"],
                                "max_tokens": int(ps["base_prompt"]["max_tokens"]),
                                "global_steps": int(ps["dispatch_step"]),
                            }
                        )
                else:
                    still_active.append(job)
            rep.active = still_active

    if finish_tick is None or completed_mbs != total_mbs:
        raise RuntimeError(
            f"trace {trace['name']} failed to complete all {total_mbs} minibatches within {max_ticks} ticks "
            f"(completed={completed_mbs})"
        )

    total_cost = float(finish_tick) + w_stale * stale_work_total + w_abort * abort_work_total
    return {
        "name": trace["name"],
        "finish_tick": finish_tick,
        "stale_work": stale_work_total,
        "abort_work": abort_work_total,
        "stale_evictions": stale_evictions_count,
        "abort_count": abort_count,
        "hybrid_switches": hybrid_switches_count,
        "cost": total_cost,
        "median_decision_ms": statistics.median(worker_decision_ms) if worker_decision_ms else 0.0,
        "median_rtt_ms": statistics.median(parent_rtt_ms) if parent_rtt_ms else 0.0,
    }


def _reap_unpriv_worker_uid() -> None:
    """Convergently reap any leftover UID 65534 worker descendants on Linux root runs."""
    if os.geteuid() == 0 and Path("/proc").is_dir():
        verifier_lib.terminate_agent_processes(65534, max_rounds=50)


def _run_session(
    worker_script: Path,
    snapshot_dir: Path,
    traces: list[dict[str, Any]],
    *,
    run_probes: bool,
    python_bin: str = sys.executable,
    use_setpriv: bool | None = None,
) -> dict[str, Any]:
    try:
        with InteractiveWorkerSession(
            worker_script,
            snapshot_dir,
            python_bin=python_bin,
            extra_env={"PYTHONHASHSEED": "0"},
            use_setpriv=use_setpriv,
            default_timeout_sec=120.0,
        ) as session:
            session.send_json({"cmd": "ping"})
            pong = session.recv_json(timeout_sec=30.0)
            if pong.get("cmd") != "pong":
                raise RuntimeError(f"worker handshake failed: {pong}")

            if run_probes:
                probe_salt = secrets.randbits(31) | 1
                session.send_json({"cmd": "run_probes", "probe_salt": probe_salt})
                p_resp = session.recv_json(timeout_sec=60.0)
                if p_resp.get("cmd") != "probe_results":
                    raise RuntimeError(f"unexpected probe response: {p_resp}")
                _assert_probes(p_resp["observations"], probe_salt)

            trace_results: dict[str, dict[str, Any]] = {}
            for tr in traces:
                trace_results[tr["name"]] = _run_trace(session, tr)

            session.send_json({"cmd": "shutdown"})
            bye = session.recv_json(timeout_sec=15.0)
            if bye.get("cmd") != "bye":
                raise RuntimeError(f"unexpected shutdown response: {bye}")
            rc = session.wait_exit(timeout_sec=10.0)
            if rc != 0:
                raise RuntimeError(f"worker exited with non-zero rc={rc}")
    finally:
        _reap_unpriv_worker_uid()

    return {"traces": trace_results}


def _fail_closed(reward_txt: Path, report_path: Path, reason: str) -> None:
    float_reward.write_float_reward_atomic(reward_txt, 0.0, rubric=None)
    payload = {"reward": 0.0, "status": "hard_gate_failed", "reason": reason}
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    os.chmod(report_path, 0o644)
    print(f"[FAIL-CLOSED] {reason}", file=sys.stderr)


def _hw_baseline_probe(iterations: int = 40000) -> float:
    """Deterministic parent-owned CPU micro-probe returning elapsed seconds."""
    payload = b"verl-async-hw-drift-probe-v1"
    t0 = time.perf_counter()
    digest = payload
    for _ in range(iterations):
        digest = hashlib.sha256(digest).digest()
    elapsed = time.perf_counter() - t0
    if len(digest) != 32:
        raise RuntimeError("hw drift probe digest mismatch")
    return max(elapsed, 1e-9)


def _compute_drift_ratio(probe_pre: float, probe_post: float) -> float:
    """Symmetric dual-sided baseline hardware drift ratio."""
    lo = min(probe_pre, probe_post)
    hi = max(probe_pre, probe_post)
    return (hi - lo) / lo


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo", type=Path, required=True)
    parser.add_argument("--baseline-repo", type=Path, required=True)
    parser.add_argument("--worker", type=Path, required=True)
    parser.add_argument("--reward-txt", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--python-bin", type=str, default=sys.executable)
    parser.add_argument("--no-setpriv", action="store_true")
    parser.add_argument("--fixed-salt", type=int, default=None)
    args = parser.parse_args()

    reward_txt = args.reward_txt.resolve()
    report_path = args.report.resolve()
    use_setpriv = False if args.no_setpriv else None

    run_salt = int(args.fixed_salt) if args.fixed_salt is not None else (secrets.randbits(31) | 1)
    traces = _generate_hidden_traces(run_salt)
    opt_costs = {tr["name"]: _compute_cost_opt(tr) for tr in traces}

    staging_obj = tempfile.TemporaryDirectory(prefix="verl-async-grade-")
    staging = Path(staging_obj.name)
    os.chmod(staging, 0o755)
    try:
        try:
            base_snap, cand_snap = _build_snapshots(
                args.repo.resolve(),
                args.baseline_repo.resolve(),
                staging,
            )
        except Exception as exc:
            _fail_closed(reward_txt, report_path, f"snapshot/scope gate failed: {exc}")
            return 0

        # Symmetric pre/post baseline hardware drift probe (diagnostic only; score is discrete cost)
        max_drift = 0.50
        probe_pre = _hw_baseline_probe()

        try:
            base_res = _run_session(
                args.worker.resolve(),
                base_snap,
                traces,
                run_probes=False,
                python_bin=args.python_bin,
                use_setpriv=use_setpriv,
            )
        except Exception as exc:
            _fail_closed(reward_txt, report_path, f"baseline session failed: {exc}")
            return 0

        try:
            cand_res = _run_session(
                args.worker.resolve(),
                cand_snap,
                traces,
                run_probes=True,
                python_bin=args.python_bin,
                use_setpriv=use_setpriv,
            )
        except Exception as exc:
            _fail_closed(reward_txt, report_path, f"candidate session failed: {exc}")
            return 0

        probe_post = _hw_baseline_probe()
        drift_ratio = _compute_drift_ratio(probe_pre, probe_post)
        if drift_ratio > max_drift:
            print(
                f"[grade] WARN hw_drift ratio={drift_ratio:.3f} > max_drift={max_drift:.2f} "
                f"(pre={probe_pre:.4f}s post={probe_post:.4f}s)",
                file=sys.stderr,
                flush=True,
            )

        # Authoritatively validate latency gates and provable lower-bound consistency
        rubric_traces: dict[str, float] = {}
        trace_details: dict[str, Any] = {}
        scores: list[float] = []

        for tr in traces:
            tname = tr["name"]
            b = base_res["traces"][tname]
            c = cand_res["traces"][tname]
            c_opt = opt_costs[tname]
            c_base = float(b["cost"])
            c_cand = float(c["cost"])

            # Verify lower bound soundness on BOTH baseline and candidate
            if c_opt > c_base + 1e-6 or c_opt > c_cand + 1e-6:
                _fail_closed(
                    reward_txt,
                    report_path,
                    f"lower-bound invariant violated on {tname}: opt={c_opt:.3f}, base={c_base:.3f}, cand={c_cand:.3f}",
                )
                return 0

            # Latency gate: median worker decision_ms AND parent RTT <= max(15.0 ms, 10x baseline)
            dec_limit = max(15.0, 10.0 * float(b["median_decision_ms"]))
            rtt_limit = max(15.0, 10.0 * float(b["median_rtt_ms"]))
            if float(c["median_decision_ms"]) > dec_limit:
                _fail_closed(
                    reward_txt,
                    report_path,
                    f"decision latency gate failed on {tname}: {c['median_decision_ms']:.3f}ms > {dec_limit:.3f}ms",
                )
                return 0
            if float(c["median_rtt_ms"]) > rtt_limit:
                _fail_closed(
                    reward_txt,
                    report_path,
                    f"parent RTT latency gate failed on {tname}: {c['median_rtt_ms']:.3f}ms > {rtt_limit:.3f}ms",
                )
                return 0

            denom = max(c_base - c_opt, 1e-9)
            raw_score = (c_base - c_cand) / denom
            clipped = max(0.0, min(1.0, raw_score))
            if clipped <= 0.01:
                clipped = 0.0
            scores.append(clipped)
            rubric_traces[tname] = clipped
            trace_details[tname] = {
                "cost_opt": round(c_opt, 4),
                "cost_base": round(c_base, 4),
                "cost_cand": round(c_cand, 4),
                "score": round(clipped, 6),
                "base": b,
                "cand": c,
            }

        final_reward = round(
            (sum(math.sqrt(s) for s in scores) / len(scores)) ** 2,
            6,
        )
        rubric = {"traces": rubric_traces}
        float_reward.write_float_reward_atomic(reward_txt, final_reward, rubric=rubric)
        report = {
            "reward": final_reward,
            "run_salt": run_salt,
            "status": "ok",
            "rubric": rubric,
            "traces": trace_details,
            "hw_drift": {
                "probe_pre_sec": round(probe_pre, 6),
                "probe_post_sec": round(probe_post, 6),
                "drift_ratio": round(drift_ratio, 6),
                "max_drift": max_drift,
                "exceeded": drift_ratio > max_drift,
            },
        }
        report_path.parent.mkdir(parents=True, exist_ok=True)
        report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        os.chmod(report_path, 0o644)
        print(f"FINAL_REWARD={final_reward:.6f}")
        for tname, td in trace_details.items():
            print(
                f"  {tname:52s} opt={td['cost_opt']:7.2f} base={td['cost_base']:7.2f} "
                f"cand={td['cost_cand']:7.2f} score={td['score']:.4f} "
                f"(base_t={td['base']['finish_tick']}, stale={td['base']['stale_evictions']}, abort={td['base']['abort_count']} | "
                f"cand_t={td['cand']['finish_tick']}, stale={td['cand']['stale_evictions']}, abort={td['cand']['abort_count']})"
            )
        return 0
    finally:
        for root, dirs, _files in os.walk(staging, topdown=True):
            try:
                os.chmod(root, 0o700)
            except OSError:
                pass
            for d in dirs:
                try:
                    os.chmod(Path(root) / d, 0o700)
                except OSError:
                    pass
        staging_obj.cleanup()


if __name__ == "__main__":
    raise SystemExit(main())
