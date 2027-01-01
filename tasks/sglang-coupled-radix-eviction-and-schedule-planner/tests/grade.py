#!/usr/bin/env python3
"""Trusted root parent grader for sglang-coupled-radix-eviction-and-schedule-planner.

Runs two separate unprivileged UID 65534 interactive O_CLOEXEC worker sessions
(unmodified baseline snapshot vs candidate snapshot) one tick at a time. Holds
all future arrivals and true decode lengths strictly in the trusted parent,
independently shadows every physical KV page allocation/eviction/match to
prevent phantom prefix hits or forged evictions, validates all 8 parent-driven
randomized API contract probes, compares candidate cost against baseline and a
provable offline finite-capacity lower bound cost_opt, and publishes an atomic
mode-0644 continuous [0, 1] reward (omitting rubric.json on any failure).
"""

from __future__ import annotations

import argparse
from collections import defaultdict
import errno
import heapq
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

_ALLOWED_EXACT_FILES = frozenset(
    {
        "python/sglang/srt/mem_cache/evict_policy.py",
        "python/sglang/srt/mem_cache/radix_cache.py",
        "python/sglang/srt/mem_cache/utils.py",
    }
)
_ALLOWED_DIR_PREFIXES = (
    "python/sglang/srt/managers/schedule_policies/",
)
_ALLOWED_SUFFIXES = (".py", ".md")

# Exact upstream symlinks under python/sglang/ at commit 7d214fd5b64bb2d28a4f80f5f50b6a261020fe2c.
_UPSTREAM_SGLANG_SYMLINKS = frozenset(
    {
        "python/sglang/kernels/jit/include/sgl_kernel/quantization/gguf/device_compat.cuh",
        "python/sglang/kernels/jit/include/sgl_kernel/quantization/gguf/ggml-common.h",
        "python/sglang/kernels/jit/include/sgl_kernel/quantization/gguf/moe_vec.cuh",
        "python/sglang/kernels/jit/include/sgl_kernel/quantization/gguf/quantize_q8_1.cuh",
        "python/sglang/kernels/jit/include/sgl_kernel/quantization/gguf/vecdotq.cuh",
        "python/sglang/multimodal_gen/.claude/skills",
        "python/sglang/multimodal_gen/AGENTS.md",
    }
)
_UPSTREAM_ROOT_SYMLINKS = frozenset(
    {
        ".claude/skills",
        ".dockerignore",
        "CLAUDE.md",
    }
)


def _is_allowed_edit_path(rel_posix: str) -> bool:
    if rel_posix in _ALLOWED_EXACT_FILES:
        return True
    if any(rel_posix.startswith(pref) for pref in _ALLOWED_DIR_PREFIXES):
        return any(rel_posix.endswith(suf) for suf in _ALLOWED_SUFFIXES)
    return False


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


def _verify_edit_scope_and_symlinks(repo: Path, baseline_repo: Path) -> dict[str, Any]:
    """Ensure only authorized .py/.md files changed and zero new symlinks exist."""
    # 1. Check top-level & repo-wide symlinks outside .git (reject any unauthorized symlink).
    extra_symlinks: list[str] = []
    allowed_all_symlinks = _UPSTREAM_SGLANG_SYMLINKS | _UPSTREAM_ROOT_SYMLINKS
    for root, dirs, files in os.walk(repo, followlinks=False):
        rel_root = Path(root).relative_to(repo)
        if rel_root.parts and rel_root.parts[0] == ".git":
            dirs[:] = []
            continue
        # Prune .git and __pycache__
        dirs[:] = [d for d in dirs if d not in (".git", "__pycache__")]
        for name in list(dirs) + list(files):
            entry = Path(root) / name
            rel_posix = entry.relative_to(repo).as_posix()
            st = entry.lstat()
            if stat.S_ISLNK(st.st_mode):
                if rel_posix not in allowed_all_symlinks:
                    extra_symlinks.append(rel_posix)
                if name in dirs:
                    dirs.remove(name)
            elif stat.S_ISREG(st.st_mode) and st.st_nlink != 1:
                raise ValueError(f"multiply-linked file rejected: {rel_posix}")
            elif not (stat.S_ISREG(st.st_mode) or stat.S_ISDIR(st.st_mode)):
                raise ValueError(f"unsupported file type rejected: {rel_posix}")
    if extra_symlinks:
        raise ValueError(f"unauthorized symlinks detected: {sorted(extra_symlinks)[:5]}")

    # 2. Compare python/sglang/ tree byte-for-byte against root-owned baseline_repo/python/sglang/.
    cand_root = repo / "python" / "sglang"
    base_root = baseline_repo / "python" / "sglang"
    if not cand_root.is_dir() or not base_root.is_dir():
        raise ValueError("missing python/sglang directory in candidate or baseline repo")

    def _collect_regular_files(tree_root: Path, prefix: str) -> dict[str, Path]:
        found: dict[str, Path] = {}
        for root, dirs, files in os.walk(tree_root, followlinks=False):
            dirs[:] = [d for d in dirs if d != "__pycache__"]
            for name in list(dirs) + list(files):
                entry = Path(root) / name
                rel_posix = f"{prefix}/{entry.relative_to(tree_root).as_posix()}"
                st = entry.lstat()
                if stat.S_ISLNK(st.st_mode):
                    if rel_posix not in _UPSTREAM_SGLANG_SYMLINKS:
                        raise ValueError(f"unauthorized symlink in python/sglang: {rel_posix}")
                    if name in dirs:
                        dirs.remove(name)
                    continue
                if stat.S_ISDIR(st.st_mode):
                    continue
                if not stat.S_ISREG(st.st_mode):
                    raise ValueError(f"non-regular file in python/sglang: {rel_posix}")
                found[rel_posix] = entry
        return found

    cand_files = _collect_regular_files(cand_root, "python/sglang")
    base_files = _collect_regular_files(base_root, "python/sglang")

    modified: list[str] = []
    added: list[str] = []
    deleted: list[str] = []

    for rel, bpath in base_files.items():
        cpath = cand_files.get(rel)
        if cpath is None:
            if not _is_allowed_edit_path(rel):
                raise ValueError(f"unauthorized deletion: {rel}")
            deleted.append(rel)
            continue
        if _read_regular_bytes_nofollow(bpath) != _read_regular_bytes_nofollow(cpath):
            if not _is_allowed_edit_path(rel):
                raise ValueError(f"unauthorized modification: {rel}")
            modified.append(rel)

    for rel in cand_files:
        if rel not in base_files:
            if not _is_allowed_edit_path(rel):
                raise ValueError(f"unauthorized added file: {rel}")
            added.append(rel)

    return {
        "modified": sorted(modified),
        "added": sorted(added),
        "deleted": sorted(deleted),
    }


def _make_tree_writable(root: Path) -> None:
    """Restore owner write/traverse bits on read-only staged dirs before cleanup."""
    if not root.exists():
        return
    for cur_root, dirs, files in os.walk(root, topdown=True, followlinks=False):
        try:
            os.chmod(cur_root, 0o700)
        except OSError:
            pass
        for name in dirs:
            try:
                os.chmod(Path(cur_root) / name, 0o700)
            except OSError:
                pass
        for name in files:
            try:
                os.chmod(Path(cur_root) / name, 0o600)
            except OSError:
                pass


def _stage_sglang_snapshot(src_sglang_dir: Path, dst_root: Path) -> Path:
    """Copy python/sglang safely with O_NOFOLLOW into dst_root/python/sglang, skipping upstream symlinks.

    Locks staged directories to 0o555 and staged files to 0o444 (matching
    verifier_lib.copy_tree_nofollow).
    """
    dst_sglang = dst_root / "python" / "sglang"
    dst_sglang.parent.mkdir(parents=True, exist_ok=True)
    os.chmod(dst_root, 0o755)
    os.chmod(dst_sglang.parent, 0o755)

    for root, dirs, files in os.walk(src_sglang_dir, followlinks=False):
        dirs[:] = [d for d in dirs if d != "__pycache__"]
        rel_dir = Path(root).relative_to(src_sglang_dir)
        out_dir = dst_sglang / rel_dir
        out_dir.mkdir(parents=True, exist_ok=True)
        os.chmod(out_dir, 0o755)
        for name in list(dirs):
            p = Path(root) / name
            if stat.S_ISLNK(p.lstat().st_mode):
                rel_posix = f"python/sglang/{p.relative_to(src_sglang_dir).as_posix()}"
                if rel_posix not in _UPSTREAM_SGLANG_SYMLINKS:
                    raise ValueError(f"unauthorized dir symlink during stage: {rel_posix}")
                dirs.remove(name)
        for name in files:
            src_file = Path(root) / name
            st = src_file.lstat()
            if stat.S_ISLNK(st.st_mode):
                rel_posix = f"python/sglang/{src_file.relative_to(src_sglang_dir).as_posix()}"
                if rel_posix not in _UPSTREAM_SGLANG_SYMLINKS:
                    raise ValueError(f"unauthorized file symlink during stage: {rel_posix}")
                continue
            data = _read_regular_bytes_nofollow(src_file)
            dst_file = out_dir / name
            fd = os.open(dst_file, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o444)
            try:
                os.write(fd, data)
            finally:
                os.close(fd)
            os.chmod(dst_file, 0o444)

    # Lock all staged directories bottom-up to 0o555 so workers cannot mutate the snapshot.
    for cur_root, _dirs, _files in os.walk(dst_root, topdown=False, followlinks=False):
        os.chmod(cur_root, 0o555)
    return dst_root / "python"


# =============================================================================
# 5 Hidden Non-Overloaded Coupled Traces (Salted per Run)
# =============================================================================


def _make_page(seed_id: int, page_size: int, salt: int) -> list[int]:
    """Deterministic unique token sequence for logical page `seed_id`."""
    base = (seed_id * 1009 + salt * 31) % 200000 + 100
    return [base + ((i * 7 + seed_id) % 97) for i in range(page_size)]


def _build_prompt(page_ids: list[int], page_size: int, salt: int) -> list[int]:
    toks: list[int] = []
    for pid in page_ids:
        toks.extend(_make_page(pid, page_size, salt))
    return toks


def _build_traces(trace_salt: int) -> list[dict[str, Any]]:
    """Build 5 non-overloaded, deeply coupled online RadixTree + SchedulePlanner traces.

    Every trace satisfies:
      - All prompts are page-aligned multiples of page_size=16 ending with a
        unique tail page (so every request has >= 1 page of irreducible prefill).
      - Aggregate uncached prefill demand stays strictly feasible (<= 0.88x
        aggregate chunked_prefill_size budget over the arrival horizon).
      - Working-set pressure + hidden decode lengths + shifting branches create
        genuine online causal uncertainty (preventing saturation on any single
        trace) while cleanly separating base, single-axis alt, multi-axis oracle,
        and strong causal online policies.
    """
    P = 16
    traces: list[dict[str, Any]] = []

    # -------------------------------------------------------------------------
    # Trace 1: scan_polluted_tree_reuse
    # 3-level shared agent/tool prefix tree (root 6p + 5 rotating branches x 6p
    # = 36p; active hot subset = 4 branches = 30p) interleaved with one-shot 16p
    # RAG scans under C=54p (864 tok). Also mixes same-tier heterogeneous tails.
    # -------------------------------------------------------------------------
    rng1 = random.Random(10101)
    root_a = list(range(1, 7))  # 6 pages = 96 tok
    branches_1 = [
        root_a + list(range(100 + b * 20, 100 + b * 20 + 6))  # 12p total each
        for b in range(5)
    ]
    reqs1: list[dict[str, Any]] = []
    uniq_page = 50000
    rid_idx = 0
    # Warm 4 hot branches twice at t=0..7
    for b in range(4):
        for w in range(2):
            uniq_page += 1
            reqs1.append(
                {
                    "rid": f"t1-r{rid_idx}",
                    "arrival_tick": b * 2 + w,
                    "prompt_ids": _build_prompt(branches_1[b] + [uniq_page], P, trace_salt + 1),
                    "extra_key": f"agent-t1-{trace_salt}",
                    "priority": 0 if w == 0 else 1,
                    "ttft_slo": 4,
                    "max_new_tokens": 48,
                    "true_decode_len": 4,
                }
            )
            rid_idx += 1
    for wave in range(6):
        t_base = 10 + wave * 28
        # 3 one-shot RAG scans (16p each) wipe upstream LRU!
        for s in range(3):
            scan_pages = list(range(uniq_page + 1, uniq_page + 17))
            uniq_page += 16
            reqs1.append(
                {
                    "rid": f"t1-r{rid_idx}",
                    "arrival_tick": t_base + s * 3,
                    "prompt_ids": _build_prompt(scan_pages, P, trace_salt + 1),
                    "extra_key": f"scan-t1-{trace_salt}",
                    "priority": 2,
                    "ttft_slo": 24,
                    "max_new_tokens": 48,
                    "true_decode_len": rng1.randint(3, 5),
                }
            )
            rid_idx += 1
        # Hot branch reuse burst (rotating across 5 branches for irreducible uncertainty)
        for j in range(6):
            b = (wave + j) % 5 if j == 5 else (j % 4)
            tail_n = 1 if j < 4 else 4
            tail = list(range(uniq_page + 1, uniq_page + 1 + tail_n))
            uniq_page += tail_n
            prio = 0 if (j % 2 == 0) else 1
            slo = 2 if prio == 0 else 4
            reqs1.append(
                {
                    "rid": f"t1-r{rid_idx}",
                    "arrival_tick": t_base + 11 + (j // 2) * 2,
                    "prompt_ids": _build_prompt(branches_1[b] + tail, P, trace_salt + 1),
                    "extra_key": f"agent-t1-{trace_salt}",
                    "priority": prio,
                    "ttft_slo": slo,
                    "max_new_tokens": 48,
                    "true_decode_len": rng1.randint(4, 7),
                }
            )
            rid_idx += 1
    traces.append(
        {
            "trace_id": "scan_polluted_tree_reuse",
            "page_size": P,
            "kv_capacity_tokens": 864,  # 54 pages
            "chunked_prefill_size": 160,  # 10 pages/tick
            "max_running_reqs": 8,
            "max_ticks": 380,
            "w_recomp": 0.16,
            "w_ttft": 7.0,
            "w_lat": 1.0,
            "requests": reqs1,
        }
    )

    # -------------------------------------------------------------------------
    # Trace 2: deep_shared_uncached_burst
    # Mixes 1-tick (10p) AND 2-tick (14p > B_p=192) shared uncached bursts
    # past a 128-tok cached root (>32-tok upstream threshold!), coupled with
    # rotating warm roots + scan pollution under C=48p (768 tok) so eviction,
    # 1-tick dedup, AND cross-tick running_reqs dedup each contribute!
    # -------------------------------------------------------------------------
    rng2 = random.Random(20202)
    roots_2 = [
        list(range(200 + r * 12, 200 + r * 12 + 8)) for r in range(3)
    ]  # 3 hot roots x 8p = 24p
    reqs2: list[dict[str, Any]] = []
    uniq_page = 60000
    rid_idx = 0
    # Warm all 3 roots twice at t=0..5
    for r_i in range(3):
        for w in range(2):
            uniq_page += 1
            reqs2.append(
                {
                    "rid": f"t2-r{rid_idx}",
                    "arrival_tick": r_i * 2 + w,
                    "prompt_ids": _build_prompt(roots_2[r_i] + [uniq_page], P, trace_salt + 2),
                    "extra_key": f"wf-t2-{trace_salt}",
                    "priority": 0 if w == 0 else 1,
                    "ttft_slo": 3,
                    "max_new_tokens": 48,
                    "true_decode_len": 4,
                }
            )
            rid_idx += 1
    for burst in range(6):
        t_b = 8 + burst * 32
        r_i = burst % 3
        # 2 interleaved 16p scans wipe roots_2 under LRU!
        for s in range(2):
            sp = list(range(uniq_page + 1, uniq_page + 17))
            uniq_page += 16
            reqs2.append(
                {
                    "rid": f"t2-r{rid_idx}",
                    "arrival_tick": t_b + s * 3,
                    "prompt_ids": _build_prompt(sp, P, trace_salt + 2),
                    "extra_key": f"scan-t2-{trace_salt}",
                    "priority": 2,
                    "ttft_slo": 24,
                    "max_new_tokens": 48,
                    "true_decode_len": 4,
                }
            )
            rid_idx += 1
        # Alternate 10p (1-tick dedup -> oracle catches!) and 14p (2-tick cross-tick dedup -> strong catches!)
        br_len = 10 if (burst % 2 == 0) else 14
        shared_branch = list(range(uniq_page + 1, uniq_page + 1 + br_len))
        uniq_page += br_len
        for k in range(5):
            tail_len = 4 if k == 0 else (1 if k in (1, 2) else 2)
            tail_pages = list(range(uniq_page + 1, uniq_page + 1 + tail_len))
            uniq_page += tail_len
            prio = 0 if k in (1, 2) else (1 if k in (0, 3) else 2)
            slo = 4 if prio == 0 else (7 if prio == 1 else 14)
            reqs2.append(
                {
                    "rid": f"t2-r{rid_idx}",
                    "arrival_tick": t_b + 8,
                    "prompt_ids": _build_prompt(
                        roots_2[r_i] + shared_branch + tail_pages, P, trace_salt + 2
                    ),
                    "extra_key": f"wf-t2-{trace_salt}",
                    "priority": prio,
                    "ttft_slo": slo,
                    "max_new_tokens": 48,
                    "true_decode_len": rng2.randint(4, 7),
                }
            )
            rid_idx += 1
        # 2 urgent queries hitting ANOTHER hot root (testing scan-eviction survival + chunk sharing!)
        for u in range(2):
            other_r = (r_i + 1 + u) % 3
            uniq_page += 1
            reqs2.append(
                {
                    "rid": f"t2-r{rid_idx}",
                    "arrival_tick": t_b + 9 + u,
                    "prompt_ids": _build_prompt(roots_2[other_r] + [uniq_page], P, trace_salt + 2),
                    "extra_key": f"wf-t2-{trace_salt}",
                    "priority": 0,
                    "ttft_slo": 2,
                    "max_new_tokens": 48,
                    "true_decode_len": rng2.randint(3, 5),
                }
            )
            rid_idx += 1
    traces.append(
        {
            "trace_id": "deep_shared_uncached_burst",
            "page_size": P,
            "kv_capacity_tokens": 768,  # 48 pages: 24p roots + 16p scan fits; 2 scans wipe LRU!
            "chunked_prefill_size": 192,  # 12 pages/tick -> 10p=1 tick, 14p=2 ticks!
            "max_running_reqs": 8,
            "max_ticks": 380,
            "w_recomp": 0.16,
            "w_ttft": 7.0,
            "w_lat": 1.0,
            "requests": reqs2,
        }
    )

    # -------------------------------------------------------------------------
    # Trace 3: bulk_hol_mixed_slo_chunk_share
    # Long relaxed-SLO bulk prefills (30p -> 4 ticks at B_p=128) + extra scan
    # wave threaten 4 hot chat branches (22p) under C=56p AND HoL-block short
    # urgent interactive arrivals (slo=2)!
    # -------------------------------------------------------------------------
    rng3 = random.Random(30303)
    root_3 = list(range(300, 306))  # 6 pages = 96 tok
    sub_3 = [
        root_3 + list(range(320 + b * 10, 320 + b * 10 + 4)) for b in range(4)
    ]  # 6 + 16 = 22p total
    reqs3: list[dict[str, Any]] = []
    uniq_page = 70000
    rid_idx = 0
    for b in range(4):
        for w in range(2):
            uniq_page += 1
            reqs3.append(
                {
                    "rid": f"t3-r{rid_idx}",
                    "arrival_tick": b * 2 + w,
                    "prompt_ids": _build_prompt(sub_3[b] + [uniq_page], P, trace_salt + 3),
                    "extra_key": f"chat-t3-{trace_salt}",
                    "priority": 0 if w == 0 else 1,
                    "ttft_slo": 5,
                    "max_new_tokens": 48,
                    "true_decode_len": 4,
                }
            )
            rid_idx += 1
    for ep in range(6):
        t0 = 10 + ep * 28
        # Scan right before bulk so LRU drops chat branches unless scan-resistant!
        pre_scan = list(range(uniq_page + 1, uniq_page + 19))
        uniq_page += 18
        reqs3.append(
            {
                "rid": f"t3-r{rid_idx}",
                "arrival_tick": t0,
                "prompt_ids": _build_prompt(pre_scan, P, trace_salt + 3),
                "extra_key": f"scan-t3-{trace_salt}",
                "priority": 2,
                "ttft_slo": 24,
                "max_new_tokens": 48,
                "true_decode_len": 4,
            }
        )
        rid_idx += 1
        # Long bulk request starts at t0+3 (30 pages = 480 tok -> 4 ticks at B_p=128)
        bulk_pages = list(range(uniq_page + 1, uniq_page + 31))
        uniq_page += 30
        reqs3.append(
            {
                "rid": f"t3-r{rid_idx}",
                "arrival_tick": t0 + 3,
                "prompt_ids": _build_prompt(bulk_pages, P, trace_salt + 3),
                "extra_key": f"bulk-t3-{trace_salt}",
                "priority": 2,
                "ttft_slo": 24,
                "max_new_tokens": 48,
                "true_decode_len": rng3.randint(4, 7),
            }
        )
        rid_idx += 1
        # Short tight-SLO interactive requests arrive at t0+4, t0+5, t0+6 (while bulk is mid-chunk!)
        for k in range(5):
            b = (ep + k) % 4
            tail_n = 1 if k < 4 else 2
            tail = list(range(uniq_page + 1, uniq_page + 1 + tail_n))
            uniq_page += tail_n
            reqs3.append(
                {
                    "rid": f"t3-r{rid_idx}",
                    "arrival_tick": t0 + 4 + (k // 2),
                    "prompt_ids": _build_prompt(sub_3[b] + tail, P, trace_salt + 3),
                    "extra_key": f"chat-t3-{trace_salt}",
                    "priority": 0 if k < 4 else 1,
                    "ttft_slo": 2 if k < 4 else 4,
                    "max_new_tokens": 48,
                    "true_decode_len": rng3.randint(3, 6),
                }
            )
            rid_idx += 1
        # Same-priority heterogeneous tails at t0+13
        for m in range(4):
            b = ep % 4
            tail_n = 12 if m == 0 else (1 if m in (1, 2) else 5)
            tail = list(range(uniq_page + 1, uniq_page + 1 + tail_n))
            uniq_page += tail_n
            reqs3.append(
                {
                    "rid": f"t3-r{rid_idx}",
                    "arrival_tick": t0 + 13,
                    "prompt_ids": _build_prompt(sub_3[b] + tail, P, trace_salt + 3),
                    "extra_key": f"chat-t3-{trace_salt}",
                    "priority": 1,
                    "ttft_slo": 2 if tail_n == 1 else 10,
                    "max_new_tokens": 48,
                    "true_decode_len": rng3.randint(4, 7),
                }
            )
            rid_idx += 1
    traces.append(
        {
            "trace_id": "bulk_hol_mixed_slo_chunk_share",
            "page_size": P,
            "kv_capacity_tokens": 896,  # 56 pages: 22p chat + 30p bulk fits, pre_scan+bulk wipes LRU!
            "chunked_prefill_size": 128,  # 8 pages/tick -> bulk takes 4 ticks unless shared!
            "max_running_reqs": 8,
            "max_ticks": 380,
            "w_recomp": 0.14,
            "w_ttft": 7.5,
            "w_lat": 1.0,
            "requests": reqs3,
        }
    )

    # -------------------------------------------------------------------------
    # Trace 4: kv_pressure_hidden_decode_cascade
    # Tight KV pool (52p = 832 tok) + heavy-tail hidden decode lengths (4..44)
    # + 4 shared branches (24p) + sequential scans (16p each, spaced so
    # scan-resistant eviction fits hot tree + 1 active scan!). Over-admission
    # of concurrent long decodes + scans locks > 52p -> retraction cascades!
    # -------------------------------------------------------------------------
    rng4 = random.Random(40404)
    root_4 = list(range(400, 404))  # 4 pages = 64 tok
    branches_4 = [
        root_4 + list(range(420 + b * 10, 420 + b * 10 + 5)) for b in range(4)
    ]  # 9p each, 24p total
    reqs4: list[dict[str, Any]] = []
    uniq_page = 80000
    rid_idx = 0
    for b in range(4):
        for w in range(2):
            uniq_page += 1
            reqs4.append(
                {
                    "rid": f"t4-r{rid_idx}",
                    "arrival_tick": b * 2 + w,
                    "prompt_ids": _build_prompt(branches_4[b] + [uniq_page], P, trace_salt + 4),
                    "extra_key": f"kv-t4-{trace_salt}",
                    "priority": 0 if w == 0 else 1,
                    "ttft_slo": 4,
                    "max_new_tokens": 64,
                    "true_decode_len": 4,
                }
            )
            rid_idx += 1
    for wave in range(6):
        t0 = 10 + wave * 36
        # 3 sequential 16p scans (at t0, t0+4, t0+8) -> wipe LRU, survivable by scan-resistant eviction!
        for s in range(3):
            scan_pages = list(range(uniq_page + 1, uniq_page + 17))
            uniq_page += 16
            reqs4.append(
                {
                    "rid": f"t4-r{rid_idx}",
                    "arrival_tick": t0 + s * 4,
                    "prompt_ids": _build_prompt(scan_pages, P, trace_salt + 4),
                    "extra_key": f"kv-scan-t4-{trace_salt}",
                    "priority": 2,
                    "ttft_slo": 24,
                    "max_new_tokens": 64,
                    "true_decode_len": 4,
                }
            )
            rid_idx += 1
        # Clustered arrivals with heavy-tail hidden decodes (32-44 vs 4-9) + chunked bulk overlap
        b_pair = [wave % 4, (wave + 2) % 4]
        for k in range(8):
            b = b_pair[k % 2]
            tail_n = 1 if (k % 4 != 0) else 5
            tail = list(range(uniq_page + 1, uniq_page + 1 + tail_n))
            uniq_page += tail_n
            true_dec = rng4.randint(32, 44) if (k % 4 == 0) else rng4.randint(4, 9)
            prio = 0 if (k % 3 == 0) else 1
            reqs4.append(
                {
                    "rid": f"t4-r{rid_idx}",
                    "arrival_tick": t0 + 11 + (k // 2) * 2,
                    "prompt_ids": _build_prompt(branches_4[b] + tail, P, trace_salt + 4),
                    "extra_key": f"kv-t4-{trace_salt}",
                    "priority": prio,
                    "ttft_slo": 2 if prio == 0 else 5,
                    "max_new_tokens": 64,
                    "true_decode_len": true_dec,
                }
            )
            rid_idx += 1
        # 1 long bulk (26p) arriving right before 2 urgent queries to couple chunk-share + KV pressure
        bulk4 = list(range(uniq_page + 1, uniq_page + 27))
        uniq_page += 26
        reqs4.append(
            {
                "rid": f"t4-r{rid_idx}",
                "arrival_tick": t0 + 21,
                "prompt_ids": _build_prompt(bulk4, P, trace_salt + 4),
                "extra_key": f"kv-bulk-t4-{trace_salt}",
                "priority": 2,
                "ttft_slo": 24,
                "max_new_tokens": 64,
                "true_decode_len": 5,
            }
        )
        rid_idx += 1
        for u in range(2):
            uniq_page += 1
            reqs4.append(
                {
                    "rid": f"t4-r{rid_idx}",
                    "arrival_tick": t0 + 22 + u,
                    "prompt_ids": _build_prompt(branches_4[(wave + u) % 4] + [uniq_page], P, trace_salt + 4),
                    "extra_key": f"kv-t4-{trace_salt}",
                    "priority": 0,
                    "ttft_slo": 2,
                    "max_new_tokens": 64,
                    "true_decode_len": 4,
                }
            )
            rid_idx += 1
    traces.append(
        {
            "trace_id": "kv_pressure_hidden_decode_cascade",
            "page_size": P,
            "kv_capacity_tokens": 768,  # 48 pages: tight under 24p hot tree + 16p scans + 26p bulk + heavy decodes!
            "chunked_prefill_size": 160,  # 10 pages/tick
            "max_running_reqs": 7,
            "max_ticks": 460,
            "w_recomp": 0.16,
            "w_ttft": 6.5,
            "w_lat": 1.0,
            "requests": reqs4,
        }
    )

    # -------------------------------------------------------------------------
    # Trace 5: shifting_multitenant_phase_churn
    # All 4 axes coupled across 3 phase-shifting multi-tenant namespaces
    # (extra_key isolation!), mixing 1-tick (8p) & 2-tick (13p) shared uncached
    # bursts, persistent tenant roots threatened by bulk scans, bulk HoL
    # prefills, and heavy-tail hidden decodes under tight C=52p!
    # -------------------------------------------------------------------------
    rng5 = random.Random(50505)
    reqs5: list[dict[str, Any]] = []
    uniq_page = 90000
    rid_idx = 0
    tenants = [f"tenant-{i}-{trace_salt}" for i in range(3)]
    persistent_roots = [
        list(range(500 + ti * 10, 500 + ti * 10 + 6)) for ti in range(3)
    ]  # 3 tenants x 6p = 18p persistent roots
    # Warm persistent tenant roots twice at t=0..5
    for ti in range(3):
        for w in range(2):
            uniq_page += 1
            reqs5.append(
                {
                    "rid": f"t5-r{rid_idx}",
                    "arrival_tick": ti * 2 + w,
                    "prompt_ids": _build_prompt(persistent_roots[ti] + [uniq_page], P, trace_salt + 5),
                    "extra_key": tenants[ti],
                    "priority": 0 if w == 0 else 1,
                    "ttft_slo": 4,
                    "max_new_tokens": 64,
                    "true_decode_len": 4,
                }
            )
            rid_idx += 1
    for phase in range(3):
        t_phase = 8 + phase * 72
        for sub in range(3):
            ts = t_phase + sub * 23
            ti = (phase + sub) % 3
            # Alternate 8p (1-tick dedup) and 13p (2-tick cross-tick dedup) branch
            br_len = 8 if (sub % 2 == 0) else 13
            branch = persistent_roots[ti] + list(range(uniq_page + 1, uniq_page + 1 + br_len))
            uniq_page += br_len
            for k in range(5):
                tail_n = 1 if k in (1, 2, 3) else (3 if k == 0 else 2)
                tail = list(range(uniq_page + 1, uniq_page + 1 + tail_n))
                uniq_page += tail_n
                prio = 0 if k in (1, 2) else 1
                reqs5.append(
                    {
                        "rid": f"t5-r{rid_idx}",
                        "arrival_tick": ts + (0 if k < 4 else 2),
                        "prompt_ids": _build_prompt(branch + tail, P, trace_salt + 5),
                        "extra_key": tenants[ti],
                        "priority": prio,
                        "ttft_slo": 3 if prio == 0 else 6,
                        "max_new_tokens": 64,
                        "true_decode_len": rng5.randint(22, 36)
                        if (k == 0 and sub == 1)
                        else rng5.randint(4, 8),
                    }
                )
                rid_idx += 1
            # 1 bulk prefill (26 pages -> 3 ticks) right before 2 urgent queries on another tenant's root!
            bulk_p = list(range(uniq_page + 1, uniq_page + 27))
            uniq_page += 26
            reqs5.append(
                {
                    "rid": f"t5-r{rid_idx}",
                    "arrival_tick": ts + 7,
                    "prompt_ids": _build_prompt(bulk_p, P, trace_salt + 5),
                    "extra_key": tenants[(ti + 1) % 3],
                    "priority": 2,
                    "ttft_slo": 24,
                    "max_new_tokens": 64,
                    "true_decode_len": rng5.randint(4, 7),
                }
            )
            rid_idx += 1
            for u in range(2):
                other_t = (ti + 2) % 3
                uniq_page += 1
                reqs5.append(
                    {
                        "rid": f"t5-r{rid_idx}",
                        "arrival_tick": ts + 8 + u,
                        "prompt_ids": _build_prompt(
                            persistent_roots[other_t] + [uniq_page], P, trace_salt + 5
                        ),
                        "extra_key": tenants[other_t],
                        "priority": 0,
                        "ttft_slo": 2,
                        "max_new_tokens": 64,
                        "true_decode_len": rng5.randint(3, 6),
                    }
                )
                rid_idx += 1
    traces.append(
        {
            "trace_id": "shifting_multitenant_phase_churn",
            "page_size": P,
            "kv_capacity_tokens": 832,  # 52 pages: persistent roots (18p) + bulk (26p) = 44p <= 52p, wipes LRU!
            "chunked_prefill_size": 160,  # 10 pages/tick -> 8p=1 tick, 13p=2 ticks!
            "max_running_reqs": 8,
            "max_ticks": 460,
            "w_recomp": 0.16,
            "w_ttft": 7.5,
            "w_lat": 1.0,
            "requests": reqs5,
        }
    )

    return traces


# =============================================================================
# Provable Offline Lower Bound: cost_opt <= cost(pi) for EVERY Feasible Schedule
# =============================================================================


def _compute_cost_opt(trace: dict[str, Any]) -> float:
    """Provable offline finite-capacity lower bound guaranteed <= cost(pi) for ANY schedule pi.

    Proof:
    1. Unique Tree-Page Cold-Miss Bound:
       Every distinct (extra_key, prefix_page_chain) page appearing in any prompt
       must be computed at least once starting from an empty RadixCache. Hence
       U(pi) >= page_size * |P_unique|.
    2. Causal-Wait-Aware Solo Prefill & Completion Bound:
       For request r arriving at a_r with prompt length L_r, a cached prefix of
       length k in {0, P, ..., L_r - P} can only exist before r prefills at tick
       t' >= a_r if some OTHER request q != r sharing that exact k-token prefix
       finished prefilling by tick t' - 1 (requiring t' >= a_q + 1). Thus
       t_avail(r, k) = min_{q != r sharing k}(a_q + 1), with t_avail(r, 0) = 0.
       Completing the remaining L_r - k >= P uncached tokens at rate <= B_p
       takes at least ceil((L_r - k) / B_p) ticks, giving:
         TTFT(r) >= TTFT_min(r) = min_k (max(0, t_avail(r, k) - a_r) + ceil((L_r - k)/B_p))
         Comp(r) >= Comp_min(r) = TTFT_min(r) + (D_r - 1)
         sum_r max(0, TTFT(r) - S_r) >= sum_r max(0, TTFT_min(r) - S_r).
    3. Work-Conserving Private-Suffix Queueing Bound (SRPT fractional preemption LP):
       Each request r owns an unconditionally private uncached suffix u_priv(r) =
       L_r - max_{q != r} lcp_pages(r, q) * P >= P that NO other request can ever
       supply via RadixCache. Even with zero shared-prefix cost, any schedule must
       process all private suffixes arriving at a_r at aggregate rate <= B_p
       tokens/tick. By SRPT optimality for minimizing sum of completion times
       with release dates on a single server of rate B_p (with preemptive
       fractional relaxation), the resulting sum of prefill completion times
       plus sum_r (D_r - 1) is a valid lower bound on sum_r Comp(r).
       Taking max(sum_r Comp_min(r), wc_comp_lb) preserves unconditional validity.
    """
    reqs = trace["requests"]
    P = int(trace["page_size"])
    B_p = int(trace["chunked_prefill_size"])
    w_recomp = float(trace["w_recomp"])
    w_ttft = float(trace["w_ttft"])
    w_lat = float(trace["w_lat"])

    # Build prefix-page chains and earliest two arrival times per chain.
    unique_pages: set[tuple[Any, ...]] = set()
    prefix_earliest: dict[tuple[Any, ...], list[int]] = {}
    req_chains: list[list[tuple[Any, ...]]] = []

    for r in reqs:
        a = int(r["arrival_tick"])
        ek = r.get("extra_key")
        toks = r["prompt_ids"]
        n_pages = len(toks) // P
        chains: list[tuple[Any, ...]] = []
        running_hash: tuple[Any, ...] = (ek,)
        for pg in range(n_pages):
            page_toks = tuple(toks[pg * P : (pg + 1) * P])
            running_hash = running_hash + (page_toks,)
            unique_pages.add(running_hash)
            chains.append(running_hash)
            arr = prefix_earliest.get(running_hash)
            if arr is None:
                prefix_earliest[running_hash] = [a]
            elif len(arr) < 2:
                arr.append(a)
                arr.sort()
            elif a < arr[1]:
                arr[1] = a
                arr.sort()
        req_chains.append(chains)

    u_min = P * len(unique_pages)

    solo_ttft_ex = 0.0
    solo_comp_sum = 0.0
    priv_jobs: list[tuple[int, int, int]] = []  # (arrival, priv_tokens, decode_rem)

    for idx, r in enumerate(reqs):
        a = int(r["arrival_tick"])
        L = len(r["prompt_ids"])
        S = int(r["ttft_slo"])
        D = int(r["true_decode_len"])
        chains = req_chains[idx]
        n_pages = len(chains)

        # k = 0 (no cached prefix)
        best_ttft = math.ceil(L / B_p)
        max_shared_pages = 0

        # k = (pg + 1) * P up to L - P (last page always uncached / logit page)
        for pg in range(n_pages - 1):
            arr = prefix_earliest[chains[pg]]
            if len(arr) < 2:
                # No other request shares this prefix chain.
                break
            max_shared_pages = pg + 1
            other_earliest = arr[1] if arr[0] == a else arr[0]
            t_avail = other_earliest + 1
            wait = max(0, t_avail - a)
            k = (pg + 1) * P
            cand_ttft = wait + math.ceil((L - k) / B_p)
            if cand_ttft < best_ttft:
                best_ttft = cand_ttft

        solo_ttft_ex += max(0, best_ttft - S)
        solo_comp_sum += best_ttft + (D - 1)
        u_priv = max(P, L - max_shared_pages * P)
        priv_jobs.append((a, u_priv, D - 1))

    # Work-conserving SRPT fractional relaxation on private suffixes at rate B_p.
    # Each job needs u_priv tokens; at tick t, total work across all active jobs <= B_p,
    # and no single job can receive more than B_p per tick.
    by_arr = sorted(priv_jobs, key=lambda x: x[0])
    heap: list[tuple[int, int, int]] = []  # (rem_tokens, arrival, decode_rem)
    ptr = 0
    n_jobs = len(by_arr)
    cur_t = by_arr[0][0] if by_arr else 0
    wc_comp_sum = 0.0
    while ptr < n_jobs or heap:
        if not heap and cur_t < by_arr[ptr][0]:
            cur_t = by_arr[ptr][0]
        while ptr < n_jobs and by_arr[ptr][0] <= cur_t:
            a_i, u_i, d_i = by_arr[ptr]
            heapq.heappush(heap, (u_i, a_i, d_i))
            ptr += 1
        budget = B_p
        # Advance shortest remaining private jobs within B_p on tick cur_t.
        while budget > 0 and heap:
            rem, a_i, d_i = heapq.heappop(heap)
            take = min(rem, budget)
            rem -= take
            budget -= take
            if rem == 0:
                # Completed prefill on tick cur_t -> TTFT = (cur_t + 1) - a_i
                wc_comp_sum += ((cur_t + 1) - a_i) + d_i
            else:
                heapq.heappush(heap, (rem, a_i, d_i))
                break
        cur_t += 1

    comp_lb = max(solo_comp_sum, wc_comp_sum)
    return float(w_recomp * u_min + w_ttft * solo_ttft_ex + w_lat * comp_lb)


# =============================================================================
# Trusted Parent Physical KV Shadow & Causal Trace Execution
# =============================================================================


def _rpc(
    session: interactive_session.InteractiveWorkerSession, msg: dict[str, Any]
) -> dict[str, Any]:
    session.send_json(msg)
    return session.recv_json()


def _run_trace_on_session(
    session: interactive_session.InteractiveWorkerSession,
    trace: dict[str, Any],
    *,
    is_baseline: bool,
) -> dict[str, Any]:
    """Drive one trace tick-by-tick over O_CLOEXEC pipe and verify every physical invariant."""
    trace_id = trace["trace_id"]
    P = int(trace["page_size"])
    C = int(trace["kv_capacity_tokens"])
    total_pages = C // P
    B_p = int(trace["chunked_prefill_size"])
    M = int(trace["max_running_reqs"])
    max_ticks = int(trace["max_ticks"])
    w_recomp = float(trace["w_recomp"])
    w_ttft = float(trace["w_ttft"])
    w_lat = float(trace["w_lat"])

    reqs = trace["requests"]
    req_by_id: dict[str, dict[str, Any]] = {r["rid"]: r for r in reqs}
    arrivals_by_tick: dict[int, list[dict[str, Any]]] = defaultdict(list)
    req_page_chains: dict[str, list[tuple[Any, ...]]] = {}

    for r in reqs:
        arrivals_by_tick[int(r["arrival_tick"])].append(
            {
                "rid": r["rid"],
                "prompt_ids": r["prompt_ids"],
                "extra_key": r.get("extra_key"),
                "priority": int(r["priority"]),
                "ttft_slo": int(r["ttft_slo"]),
                "max_new_tokens": int(r["max_new_tokens"]),
            }
        )
        toks = r["prompt_ids"]
        ek = r.get("extra_key")
        chains: list[tuple[Any, ...]] = []
        acc: tuple[Any, ...] = (ek,)
        for pg in range(len(toks) // P):
            acc = acc + (tuple(toks[pg * P : (pg + 1) * P]),)
            chains.append(acc)
        req_page_chains[r["rid"]] = chains

    start_resp = _rpc(
        session,
        {
            "cmd": "start_trace",
            "trace_id": trace_id,
            "page_size": P,
            "kv_capacity_tokens": C,
            "chunked_prefill_size": B_p,
            "max_running_reqs": M,
            "eviction_policy": "lru",
            "schedule_policy": "lpm",
            "enable_priority_scheduling": True,
            "schedule_low_priority_values_first": True,
        }
    )
    if not start_resp.get("ok"):
        raise ValueError(f"start_trace failed for {trace_id}: {start_resp}")

    # Trusted parent ground-truth state:
    # - live_pages: set of currently allocated physical page IDs
    # - cached_page_content: page_id -> (extra_key, prefix_chain) for tree-cached pages
    # - locked_refcount: page_id -> count of active running requests holding this page
    # - req_state: lifecycle state per rid
    live_pages: set[int] = set()
    cached_page_content: dict[int, tuple[Any, ...]] = {}
    locked_refcount: dict[int, int] = defaultdict(int)
    req_locked_pages: dict[str, list[int]] = {}
    req_priv_prompt_pages: dict[str, list[int]] = defaultdict(list)
    req_priv_decode_pages: dict[str, list[int]] = defaultdict(list)
    req_prefilled_len: dict[str, int] = {}
    req_matched_prefix_len: dict[str, int] = {}
    req_decode_count: dict[str, int] = {}
    req_first_prefill_done_tick: dict[str, int] = {}
    req_last_prefill_done_tick: dict[str, int] = {}
    req_done_tick: dict[str, int] = {}
    active_decoding_rids: set[str] = set()
    arrived_rids: set[str] = set()
    pending_eos: list[str] = []

    total_uncached_prefill = 0
    total_retractions = 0
    worker_decision_ms: list[float] = []
    parent_rtt_ms: list[float] = []

    for tick in range(max_ticks):
        tick_arrivals = arrivals_by_tick.get(tick, [])
        for a_spec in tick_arrivals:
            arrived_rids.add(a_spec["rid"])

        t0 = time.perf_counter()
        resp = _rpc(
            session,
            {
                "cmd": "tick",
                "tick": tick,
                "arrivals": tick_arrivals,
                "eos_rids": pending_eos,
            }
        )
        rtt = (time.perf_counter() - t0) * 1000.0
        if not resp.get("ok"):
            raise ValueError(f"[{trace_id}] tick {tick} worker error: {resp}")

        if tick_arrivals or resp.get("waiting_count", 0) > 0 or resp.get("active_running", 0) > 0:
            worker_decision_ms.append(float(resp["decision_ms"]))
            parent_rtt_ms.append(rtt)

        # Hard-gate 1: planner permutation & allocator health
        if not resp.get("planner_perm_ok", False):
            raise ValueError(
                f"[{trace_id}] tick {tick}: SchedulePlanner.calc_priority did not return "
                f"a valid permutation of waiting_queue"
            )
        if resp.get("double_free_count", 0) != 0:
            raise ValueError(f"[{trace_id}] tick {tick}: double free detected")
        if resp.get("double_alloc_count", 0) != 0:
            raise ValueError(f"[{trace_id}] tick {tick}: double alloc detected")
        if resp.get("unaligned_free_count", 0) != 0:
            raise ValueError(f"[{trace_id}] tick {tick}: unaligned page alloc/free detected")

        # Hard-gate 2: per-tick prefill token budget & concurrency cap
        used_prefill = int(resp["used_prefill_tokens"])
        if used_prefill < 0 or used_prefill > B_p or (used_prefill % P) != 0:
            raise ValueError(
                f"[{trace_id}] tick {tick}: illegal used_prefill_tokens={used_prefill} (budget={B_p})"
            )
        if int(resp["active_running"]) > M:
            raise ValueError(
                f"[{trace_id}] tick {tick}: active_running={resp['active_running']} > max_running={M}"
            )

        def _replay_ops(ops: list[list[Any]], phase: str) -> None:
            for op, pid in ops:
                if op == "A":
                    if pid in live_pages:
                        raise ValueError(
                            f"[{trace_id}] tick {tick} ({phase}): double alloc page {pid}"
                        )
                    live_pages.add(pid)
                elif op == "F":
                    if locked_refcount.get(pid, 0) > 0:
                        raise ValueError(
                            f"[{trace_id}] tick {tick} ({phase}): LOCKED PAGE {pid} WAS EVICTED/FREED WHILE IN USE!"
                        )
                    if pid not in live_pages:
                        raise ValueError(
                            f"[{trace_id}] tick {tick} ({phase}): double free page {pid}"
                        )
                    live_pages.remove(pid)
                    cached_page_content.pop(pid, None)
                else:
                    raise ValueError(f"[{trace_id}] tick {tick}: unknown page op {op}")

        # Step A: Process finished EOS releases from previous tick
        finished_set = {f["rid"] for f in resp.get("finished", [])}
        if finished_set != set(pending_eos):
            raise ValueError(
                f"[{trace_id}] tick {tick}: finished EOS mismatch {finished_set} != {set(pending_eos)}"
            )
        for fin in resp.get("finished", []):
            rid = fin["rid"]
            for pid in req_locked_pages.pop(rid, []):
                locked_refcount[pid] -= 1
                if locked_refcount[pid] == 0:
                    del locked_refcount[pid]
            expected_dec = req_priv_decode_pages.pop(rid, [])
            if sorted(fin["freed_decode_pages"]) != sorted(expected_dec):
                raise ValueError(f"[{trace_id}] tick {tick}: decode page release mismatch for {rid}")
            active_decoding_rids.discard(rid)
            req_done_tick[rid] = tick
        pending_eos = []
        _replay_ops(resp.get("eos_page_ops", []), "eos")

        # Step B: Validate every prefill admission / chunk resume and verify NO phantom prefix hits!
        sum_chunk_tokens = 0
        for ev in resp.get("admitted", []):
            rid = ev["rid"]
            if rid not in arrived_rids:
                raise ValueError(f"[{trace_id}] tick {tick}: causal violation — admitted unarrived {rid}")
            if rid in req_done_tick:
                raise ValueError(f"[{trace_id}] tick {tick}: re-admitted already finished {rid}")
            spec = req_by_id[rid]
            prompt_len = len(spec["prompt_ids"])
            chains = req_page_chains[rid]
            chunk_tok = int(ev["chunk_tokens"])
            sum_chunk_tokens += chunk_tok
            total_uncached_prefill += chunk_tok

            if not ev["is_resume"]:
                mp_len = int(ev["matched_prefix_len"])
                mp_pages = ev["matched_pages"]
                if mp_len < 0 or mp_len > prompt_len - P or (mp_len % P) != 0:
                    raise ValueError(f"[{trace_id}] tick {tick}: illegal matched_prefix_len={mp_len} for {rid}")
                if len(mp_pages) != mp_len // P:
                    raise ValueError(f"[{trace_id}] tick {tick}: matched_pages length mismatch for {rid}")
                # CRITICAL ANTI-GAMING CHECK: Every matched page MUST be currently resident
                # in parent's ground-truth physical KV table with the EXACT (extra_key, prefix_chain)!
                for pg_i, pid in enumerate(mp_pages):
                    if pid not in live_pages:
                        raise ValueError(
                            f"[{trace_id}] tick {tick}: PHANTOM PREFIX HIT for {rid} page {pg_i} "
                            f"(physical page {pid} not live!)"
                        )
                    actual_chain = cached_page_content.get(pid)
                    if actual_chain != chains[pg_i]:
                        raise ValueError(
                            f"[{trace_id}] tick {tick}: PHANTOM/CORRUPT PREFIX HIT for {rid} page {pg_i} "
                            f"(namespace/token mismatch on physical page {pid})"
                        )
                req_matched_prefix_len[rid] = mp_len
                req_prefilled_len[rid] = mp_len + chunk_tok
                req_locked_pages[rid] = list(mp_pages)
                for pid in mp_pages:
                    locked_refcount[pid] += 1
                req_priv_prompt_pages[rid] = list(ev["alloc_pages"])
            else:
                if rid not in req_prefilled_len:
                    raise ValueError(f"[{trace_id}] tick {tick}: resumed non-chunked req {rid}")
                req_prefilled_len[rid] += chunk_tok
                req_priv_prompt_pages[rid].extend(ev["alloc_pages"])

            if ev["prefill_done"]:
                if req_prefilled_len[rid] != prompt_len:
                    raise ValueError(
                        f"[{trace_id}] tick {tick}: prefill_done length mismatch for {rid}: "
                        f"{req_prefilled_len[rid]} != {prompt_len}"
                    )

        if sum_chunk_tokens != used_prefill:
            raise ValueError(
                f"[{trace_id}] tick {tick}: chunk_tokens sum {sum_chunk_tokens} != used_prefill {used_prefill}"
            )
        _replay_ops(resp.get("prefill_page_ops", []), "prefill")

        # Step C: Validate end-of-batch prompt inserts into RadixCache & update cached_page_content
        for ins in resp.get("prefill_inserts", []):
            rid = ins["rid"]
            chains = req_page_chains[rid]
            n_pages = len(chains)
            post_pages = ins["post_insert_pages"]
            if len(post_pages) != n_pages:
                raise ValueError(
                    f"[{trace_id}] tick {tick}: post_insert_pages len {len(post_pages)} != {n_pages} for {rid}"
                )
            priv_set = set(req_priv_prompt_pages.pop(rid, []))
            old_locked = req_locked_pages.pop(rid, [])
            for pg_i, pid in enumerate(post_pages):
                if pid not in live_pages:
                    raise ValueError(
                        f"[{trace_id}] tick {tick}: inserted non-live page {pid} for {rid}"
                    )
                if pid in cached_page_content:
                    if cached_page_content[pid] != chains[pg_i]:
                        raise ValueError(
                            f"[{trace_id}] tick {tick}: insert aliased page {pid} with wrong content for {rid}"
                        )
                elif pid in priv_set:
                    cached_page_content[pid] = chains[pg_i]
                else:
                    raise ValueError(
                        f"[{trace_id}] tick {tick}: insert fabricated unknown page {pid} for {rid}"
                    )
            for pid in post_pages:
                locked_refcount[pid] += 1
            for pid in old_locked:
                locked_refcount[pid] -= 1
                if locked_refcount[pid] == 0:
                    del locked_refcount[pid]
            req_locked_pages[rid] = list(post_pages)
            if rid in active_decoding_rids:
                raise ValueError(
                    f"[{trace_id}] tick {tick}: prefill_insert for already actively decoding {rid}"
                )
            active_decoding_rids.add(rid)
            if rid not in req_first_prefill_done_tick:
                req_first_prefill_done_tick[rid] = tick
            req_last_prefill_done_tick[rid] = tick
            req_decode_count[rid] = 0
        _replay_ops(resp.get("insert_page_ops", []), "insert")

        # Step D: Process retractions (unlock victims BEFORE decode_page_ops frees their pages)
        for ret in resp.get("retracted", []):
            rid = ret["rid"]
            if rid not in active_decoding_rids:
                raise ValueError(
                    f"[{trace_id}] tick {tick}: retracted non-decoding req {rid}"
                )
            active_decoding_rids.remove(rid)
            total_retractions += 1
            for pid in req_locked_pages.pop(rid, []):
                locked_refcount[pid] -= 1
                if locked_refcount[pid] == 0:
                    del locked_refcount[pid]
            req_priv_decode_pages.pop(rid, None)
            req_prefilled_len.pop(rid, None)
            req_decode_count.pop(rid, None)

        # Step E: Replay decode_page_ops & advance decode counters + EOS detection
        decode_ops = resp.get("decode_page_ops", [])
        _replay_ops(decode_ops, "decode")
        decode_alloc_pages = [pid for op, pid in decode_ops if op == "A"]
        decoded_rids = resp.get("decoded_rids", [])
        if len(decoded_rids) != len(set(decoded_rids)):
            raise ValueError(
                f"[{trace_id}] tick {tick}: duplicate decoded_rids in tick: {decoded_rids}"
            )
        if set(decoded_rids) != active_decoding_rids:
            raise ValueError(
                f"[{trace_id}] tick {tick}: decoded_rids set {sorted(set(decoded_rids))} "
                f"!= expected active_decoding_rids {sorted(active_decoding_rids)}"
            )
        dec_ptr = 0
        for rid in decoded_rids:
            if rid not in req_locked_pages:
                raise ValueError(f"[{trace_id}] tick {tick}: decoded req {rid} not active/locked")
            req_decode_count[rid] = req_decode_count.get(rid, 0) + 1
            cnt = req_decode_count[rid]
            if cnt > 1 and ((cnt - 1) % P) == 0:
                if dec_ptr >= len(decode_alloc_pages):
                    raise ValueError(
                        f"[{trace_id}] tick {tick}: missing decode KV page allocation for {rid}"
                    )
                req_priv_decode_pages[rid].append(decode_alloc_pages[dec_ptr])
                dec_ptr += 1
            if cnt >= int(req_by_id[rid]["true_decode_len"]):
                pending_eos.append(rid)

        # Hard-gate 3: Exact physical KV pool conservation!
        avail_tokens = int(resp["avail_tokens"])
        live_alloc_pages = int(resp["live_allocator_pages"])
        if (avail_tokens % P) != 0 or avail_tokens < 0 or avail_tokens > C:
            raise ValueError(f"[{trace_id}] tick {tick}: illegal avail_tokens={avail_tokens}")
        if live_alloc_pages + (avail_tokens // P) != total_pages:
            raise ValueError(
                f"[{trace_id}] tick {tick}: KV page leak/inflation: "
                f"live={live_alloc_pages} + free={avail_tokens // P} != {total_pages}"
            )
        if len(live_pages) != live_alloc_pages:
            raise ValueError(
                f"[{trace_id}] tick {tick}: parent live_pages shadow {len(live_pages)} != "
                f"allocator live {live_alloc_pages}"
            )
        prot_tok = int(resp["protected_tokens"])
        evict_tok = int(resp["evictable_tokens"])
        if prot_tok < 0 or evict_tok < 0 or (prot_tok + evict_tok) > C:
            raise ValueError(
                f"[{trace_id}] tick {tick}: illegal RadixCache sizes prot={prot_tok}, evict={evict_tok} > {C}"
            )

        # Early exit once all requests have arrived and finished
        if len(req_done_tick) == len(reqs) and not pending_eos:
            break

    if len(req_done_tick) != len(reqs):
        missing = sorted(set(req_by_id) - set(req_done_tick))
        raise ValueError(
            f"[{trace_id}] incomplete trace: {len(req_done_tick)}/{len(reqs)} finished "
            f"within {max_ticks} ticks (missing e.g. {missing[:5]})"
        )

    # Compute exact trace cost
    ttft_excess_sum = 0.0
    comp_sum = 0.0
    for rid, spec in req_by_id.items():
        a = int(spec["arrival_tick"])
        S = int(spec["ttft_slo"])
        ttft = (req_first_prefill_done_tick[rid] + 1) - a
        last_ttft = (req_last_prefill_done_tick[rid] + 1) - a
        comp = req_done_tick[rid] - a
        min_causal_comp = last_ttft + (int(spec["true_decode_len"]) - 1)
        if ttft < 1 or comp < min_causal_comp:
            raise ValueError(
                f"[{trace_id}] causal latency violation for {rid}: "
                f"ttft={ttft}, comp={comp} < min_causal_comp={min_causal_comp}"
            )
        ttft_excess_sum += max(0, ttft - S)
        comp_sum += comp

    total_cost = float(
        w_recomp * total_uncached_prefill + w_ttft * ttft_excess_sum + w_lat * comp_sum
    )
    return {
        "trace_id": trace_id,
        "total_cost": total_cost,
        "total_uncached_prefill": total_uncached_prefill,
        "ttft_excess_sum": ttft_excess_sum,
        "comp_sum": comp_sum,
        "total_retractions": total_retractions,
        "median_worker_ms": statistics.median(worker_decision_ms) if worker_decision_ms else 0.0,
        "median_parent_rtt_ms": statistics.median(parent_rtt_ms) if parent_rtt_ms else 0.0,
        "is_baseline": is_baseline,
    }


# =============================================================================
# Trusted Parent Assertions on All 8 Randomized API Contract Probes
# =============================================================================


def _verify_probes(
    session: interactive_session.InteractiveWorkerSession, probe_salt: int
) -> None:
    P = 16
    resp = _rpc(session, {"cmd": "run_probes", "probe_salt": probe_salt, "page_size": P})
    if not resp.get("ok"):
        raise ValueError(f"run_probes failed: {resp}")
    obs = resp["probes"]

    # Probe 1: insert, split, match_prefix, path_device_indices
    p1 = obs["probe1"]
    if (
        p1["ins1_prefix"] != 0
        or p1["ins2_prefix"] != 2 * P
        or p1["m1_len"] != 3 * P
        or p1["m1_indices_len"] != 3 * P
        or p1["evictable"] != 6 * P
        or p1["avail"] != 10 * P
    ):
        raise ValueError(f"probe1 (RadixCache insert/split/match) contract failed: {p1}")

    # Probe 2: extra_key and cache_salt namespace isolation
    p2 = obs["probe2"]
    if p2["same"] != 2 * P or p2["diff_extra_key"] != 0 or p2["diff_cache_salt"] != 0:
        raise ValueError(f"probe2 (namespace isolation) contract failed: {p2}")

    # Probe 3: lock protection & evict allocator conservation
    p3 = obs["probe3"]
    if (
        p3["prot_before"] != 3 * P
        or p3["evictable_before"] != 3 * P
        or p3["evicted"] != 3 * P
        or p3["ma_after"] != 3 * P
        or p3["mb_after"] != 0
        or p3["avail_after"] != 7 * P
        or p3["prot_after_unlock"] != 0
        or p3["double_free"] != 0
    ):
        raise ValueError(f"probe3 (lock/evict conservation) contract failed: {p3}")

    # Probe 4: EAGLE bigram & reset()
    p4 = obs["probe4"]
    if p4["match_before"] != 5 or p4["match_after"] != 0 or p4["total_after"] != 0:
        raise ValueError(f"probe4 (EAGLE bigram/reset) contract failed: {p4}")

    # Probe 5: EvictionStrategy registry
    p5 = obs["probe5"]
    if not all(p5["strategies"].values()) or not p5["unknown_raised"]:
        raise ValueError(f"probe5 (eviction strategy registry) contract failed: {p5}")

    # Probe 6: SchedulePlanner permutation across all 6 policies
    p6 = obs["probe6"]
    for pol, d in p6.items():
        if len(d["out_rids"]) != len(d["in_rids"]) or set(d["out_rids"]) != set(d["in_rids"]):
            raise ValueError(f"probe6 (permutation for {pol}) contract failed: {d}")

    # Probe 7: FCFS + priority ordering contract
    p7 = obs["probe7"]
    lf_true = p7["True"]
    lf_false = p7["False"]
    if [pr for _, pr in lf_true] != [0, 0, 1, 1, 2, 2]:
        raise ValueError(f"probe7 (fcfs low_first=True) contract failed: {lf_true}")
    if [rid for rid, _ in lf_true] != ["p7-1", "p7-3", "p7-2", "p7-5", "p7-0", "p7-4"]:
        raise ValueError(f"probe7 (fcfs low_first=True tie-break) failed: {lf_true}")
    if [pr for _, pr in lf_false] != [2, 2, 1, 1, 0, 0]:
        raise ValueError(f"probe7 (fcfs low_first=False) contract failed: {lf_false}")
    if [rid for rid, _ in lf_false] != ["p7-0", "p7-4", "p7-2", "p7-5", "p7-1", "p7-3"]:
        raise ValueError(f"probe7 (fcfs low_first=False tie-break) failed: {lf_false}")

    # Probe 8: plan_chunked_req return contract
    p8 = obs["probe8"]
    if (
        not (0 <= p8["keep"] <= p8["budget"])
        or not p8["allows_callable"]
        or (p8["allows_res"] is not None and len(p8["allows_res"]) != 2)
    ):
        raise ValueError(f"probe8 (plan_chunked_req) contract failed: {p8}")


def _per_trace_score(cost_cand: float, cost_base: float, cost_opt: float) -> float:
    denom = max(cost_base - cost_opt, 1e-9)
    raw = (cost_base - cost_cand) / denom
    clipped = max(0.0, min(1.0, raw))
    if clipped <= 0.10:
        return 0.0
    return round((clipped - 0.10) / 0.90, 6)


def _run_cpu_calibration_probe(iters: int = 20000) -> float:
    """Measure a fast deterministic CPU calibration loop (seconds) for drift reporting."""
    t0 = time.perf_counter()
    acc = 0
    for i in range(iters):
        acc = (acc * 1103515245 + i + 12345) & 0x7FFFFFFF
    if acc < 0:  # pragma: no cover - keeps loop observable
        raise RuntimeError("calibration probe invariant failed")
    return max(time.perf_counter() - t0, 1e-9)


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

    report: dict[str, Any] = {"ok": False, "reward": 0.0}
    try:
        # 1. Verify strict edit scope & zero unauthorized symlinks.
        edit_summary = _verify_edit_scope_and_symlinks(args.repo, args.baseline_repo)
        report["edit_summary"] = edit_summary

        # 2. Stage read-only baseline & candidate snapshots.
        trace_salt = (
            int(args.fixed_salt)
            if args.fixed_salt is not None
            else (secrets.randbelow(50000) + 1000)
        )
        probe_salt = (
            int(args.fixed_salt) + 777
            if args.fixed_salt is not None
            else (secrets.randbelow(50000) + 100000)
        )
        traces = _build_traces(trace_salt)
        cost_opts = {t["trace_id"]: _compute_cost_opt(t) for t in traces}

        use_setpriv = False if args.no_setpriv else None
        extra_env = {
            "CUDA_VISIBLE_DEVICES": "",
            "SGLANG_USE_CPU_ENGINE": "0",
            "HF_HUB_OFFLINE": "1",
            "TRANSFORMERS_OFFLINE": "1",
            "OMP_NUM_THREADS": "1",
            "MKL_NUM_THREADS": "1",
            "OPENBLAS_NUM_THREADS": "1",
        }

        with tempfile.TemporaryDirectory(prefix="sglang-grade-") as tmpdir:
            tmp_path = Path(tmpdir)
            os.chmod(tmp_path, 0o755)
            try:
                base_snap_py = _stage_sglang_snapshot(
                    args.baseline_repo / "python" / "sglang", tmp_path / "base_snap"
                )
                cand_snap_py = _stage_sglang_snapshot(
                    args.repo / "python" / "sglang", tmp_path / "cand_snap"
                )

                # 3. Run symmetric pre-probe and unmodified baseline in isolated unprivileged worker.
                t_ref_pre = _run_cpu_calibration_probe()
                base_results: dict[str, dict[str, Any]] = {}
                try:
                    with interactive_session.InteractiveWorkerSession(
                        args.worker,
                        base_snap_py,
                        work_dir=tmp_path / "base_work",
                        python_bin=args.python_bin,
                        extra_env=extra_env,
                        use_setpriv=use_setpriv,
                        default_timeout_sec=180.0,
                    ) as base_sess:
                        if not _rpc(base_sess, {"cmd": "ping"}).get("ok"):
                            raise RuntimeError("baseline worker ping failed")
                        for trace in traces:
                            res = _run_trace_on_session(base_sess, trace, is_baseline=True)
                            tid = trace["trace_id"]
                            if cost_opts[tid] > res["total_cost"] + 1e-6:
                                raise RuntimeError(
                                    f"LOWER BOUND VIOLATION on baseline {tid}: "
                                    f"cost_opt={cost_opts[tid]} > base={res['total_cost']}"
                                )
                            base_results[tid] = res
                        _rpc(base_sess, {"cmd": "shutdown"})
                finally:
                    if os.geteuid() == 0 and use_setpriv is not False:
                        verifier_lib.terminate_agent_processes(65534, max_rounds=50)

                # 4. Run candidate probes + all 5 hidden traces in fresh isolated worker.
                cand_results: dict[str, dict[str, Any]] = {}
                try:
                    with interactive_session.InteractiveWorkerSession(
                        args.worker,
                        cand_snap_py,
                        work_dir=tmp_path / "cand_work",
                        python_bin=args.python_bin,
                        extra_env=extra_env,
                        use_setpriv=use_setpriv,
                        default_timeout_sec=180.0,
                    ) as cand_sess:
                        if not _rpc(cand_sess, {"cmd": "ping"}).get("ok"):
                            raise RuntimeError("candidate worker ping failed")
                        _verify_probes(cand_sess, probe_salt)
                        for trace in traces:
                            res = _run_trace_on_session(cand_sess, trace, is_baseline=False)
                            tid = trace["trace_id"]
                            if cost_opts[tid] > res["total_cost"] + 1e-6:
                                raise RuntimeError(
                                    f"LOWER BOUND VIOLATION on candidate {tid}: "
                                    f"cost_opt={cost_opts[tid]} > cand={res['total_cost']}"
                                )
                            cand_results[tid] = res
                        _rpc(cand_sess, {"cmd": "shutdown"})
                finally:
                    if os.geteuid() == 0 and use_setpriv is not False:
                        verifier_lib.terminate_agent_processes(65534, max_rounds=50)
                t_ref_post = _run_cpu_calibration_probe()
                drift_ratio = max(t_ref_pre, t_ref_post) / max(1e-9, min(t_ref_pre, t_ref_post))
                report["hw_drift"] = {
                    "t_ref_pre_sec": round(t_ref_pre, 6),
                    "t_ref_post_sec": round(t_ref_post, 6),
                    "drift_ratio": round(drift_ratio, 4),
                }
                if drift_ratio > 2.0:
                    print(
                        f"WARNING: host CPU calibration drift_ratio={drift_ratio:.2f} "
                        f"(t_ref_pre={t_ref_pre:.6f}s, t_ref_post={t_ref_post:.6f}s)",
                        file=sys.stderr,
                    )
            finally:
                _make_tree_writable(tmp_path)

        # 5. Latency gate (both worker decision_ms and trusted parent RTT) & scoring.
        trace_scores: dict[str, float] = {}
        trace_details: dict[str, Any] = {}
        for trace in traces:
            tid = trace["trace_id"]
            b = base_results[tid]
            c = cand_results[tid]
            opt = cost_opts[tid]

            worker_lim = max(15.0, 10.0 * float(b["median_worker_ms"]))
            rtt_lim = max(15.0, 10.0 * float(b["median_parent_rtt_ms"]))
            if float(c["median_worker_ms"]) > worker_lim:
                raise ValueError(
                    f"[{tid}] worker median decision_ms {c['median_worker_ms']:.2f} > limit {worker_lim:.2f}"
                )
            if float(c["median_parent_rtt_ms"]) > rtt_lim:
                raise ValueError(
                    f"[{tid}] parent median RTT {c['median_parent_rtt_ms']:.2f} > limit {rtt_lim:.2f}"
                )

            score = _per_trace_score(c["total_cost"], b["total_cost"], opt)
            trace_scores[tid] = score
            trace_details[tid] = {
                "score": score,
                "cost_base": round(b["total_cost"], 4),
                "cost_cand": round(c["total_cost"], 4),
                "cost_opt": round(opt, 4),
                "base_uncached_prefill": b["total_uncached_prefill"],
                "cand_uncached_prefill": c["total_uncached_prefill"],
                "base_ttft_ex": b["ttft_excess_sum"],
                "cand_ttft_ex": c["ttft_excess_sum"],
                "base_comp": b["comp_sum"],
                "cand_comp": c["comp_sum"],
                "base_retractions": b["total_retractions"],
                "cand_retractions": c["total_retractions"],
                "base_worker_ms": round(b["median_worker_ms"], 3),
                "cand_worker_ms": round(c["median_worker_ms"], 3),
                "base_rtt_ms": round(b["median_parent_rtt_ms"], 3),
                "cand_rtt_ms": round(c["median_parent_rtt_ms"], 3),
            }

        final_reward = round(
            (sum(math.sqrt(v) for v in trace_scores.values()) / max(len(trace_scores), 1)) ** 2,
            6,
        )
        float_reward.write_float_reward_atomic(
            args.reward_txt, final_reward, rubric=trace_scores
        )
        report["ok"] = True
        report["reward"] = final_reward
        report["trace_salt"] = trace_salt
        report["traces"] = trace_details
        args.report.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        print(f"GRADE OK reward={final_reward:.6f} traces={trace_scores}")
        return 0
    except Exception as exc:
        report["ok"] = False
        report["reward"] = 0.0
        report["error"] = f"{type(exc).__name__}: {exc}"
        float_reward.write_float_reward_atomic(args.reward_txt, 0.0, rubric=None)
        args.report.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        print(f"GRADE FAILED (reward=0.0): {report['error']}", file=sys.stderr)
        return 0


if __name__ == "__main__":
    raise SystemExit(main())
