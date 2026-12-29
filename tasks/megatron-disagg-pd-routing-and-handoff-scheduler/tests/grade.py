#!/usr/bin/env python3
"""Trusted root-parent Mode A Roofline verifier for megatron-disagg-pd-routing-and-handoff-scheduler.

Pure stdlib trusted parent (never imports torch, numpy, or candidate code):
1. Scans the full candidate repo tree with os.walk(followlinks=False), allowing only
   the exact 6 unmodified upstream symlinks from NVIDIA/Megatron-LM@83295310.
2. Builds two root-owned read-only snapshots from pristine /opt/megatron-orig:
   - baseline snapshot: pristine megatron tree (zero candidate code)
   - candidate snapshot: pristine megatron tree overlaid ONLY with regular .py or .md
     files under megatron/core/inference/disaggregation/ and megatron/core/inference/routing.py.
   Rejects edits, additions, deletions, symlinks, or special files anywhere else in megatron/.
3. Runs two strictly separated interactive O_CLOEXEC pipe worker sessions (baseline first,
   then candidate) streaming arrivals strictly one discrete tick at a time. True decode_steps
   and future arrivals remain strictly inside the trusted parent until decode_done occurs.
4. Authoritatively validates every physical capacity constraint, causal ordering invariant,
   prefill-hold-until-decode-admit rule, contract probe, and median tick decision latency,
   computes provable offline lower bound cost_opt, and publishes atomic mode-0644 reward.txt,
   reward.json, and rubric.json (omitting rubric.json on hard-gate 0.0).
"""

from __future__ import annotations

import argparse
from collections import OrderedDict
import hashlib
import json
import math
import os
from pathlib import Path
import random
import secrets
import shutil
import stat
import statistics
import sys
import tempfile
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))
import float_reward
from interactive_session import InteractiveWorkerSession

DISAGG_REL_PREFIX = "core/inference/disaggregation/"
ROUTING_REL_PATH = "core/inference/routing.py"

# Exact symlinks present in NVIDIA/Megatron-LM at commit 83295310e312d20d9954710f7aa4762d75cebf40.
UPSTREAM_SYMLINKS: dict[str, str] = {
    "CLAUDE.md": "AGENTS.md",
    ".agents/skills": "../skills",
    ".claude/skills": "../skills",
    "examples/post_training/modelopt/conf/nvidia/NVIDIA-Nemotron-Nano-9B-v2-Base.sh": (
        "NVIDIA-Nemotron-Nano-9B-v2.sh"
    ),
    (
        "tests/functional_tests/test_cases/moe/"
        "gpt_dynamic_inference_tp4_etp1_pp1_ep8_16B_routing_replay_async_sched/"
        "golden_values_dev_dgx_h100.json"
    ): "../gpt_dynamic_inference_tp4_etp1_pp1_ep8_16B_logitsmatch_zmq/golden_values_dev_dgx_h100.json",
    "megatron/core/models/hybrid/CLAUDE.md": "AGENTS.md",
}

EXPECTED_PROBES: tuple[str, ...] = (
    "select_engine_empty_pool",
    "select_engine_tie_break_and_no_mutation",
    "select_engine_no_affinity_avail_frac",
    "scheduler_register_and_remove",
    "scheduler_can_ever_fit",
    "scheduler_negative_slot_cost",
    "scheduler_release_accounting",
    "scheduler_duplicate_reservation",
)


def _is_allowed_relpath(rel_posix: str) -> bool:
    if rel_posix == ROUTING_REL_PATH:
        return True
    if rel_posix.startswith(DISAGG_REL_PREFIX):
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


def _collect_megatron_tree(megatron_dir: Path) -> tuple[dict[str, Path], dict[str, str]]:
    """Return (regular_files, symlinks) relative to megatron_dir."""
    files_map: dict[str, Path] = {}
    symlinks_map: dict[str, str] = {}
    for root, dirs, files in os.walk(megatron_dir, followlinks=False):
        root_path = Path(root)
        kept_dirs: list[str] = []
        for d in dirs:
            if d == "__pycache__":
                continue
            p = root_path / d
            rel = p.relative_to(megatron_dir).as_posix()
            mode = p.lstat().st_mode
            if stat.S_ISLNK(mode):
                symlinks_map[rel] = os.readlink(p)
                continue
            if not stat.S_ISDIR(mode):
                raise RuntimeError(f"non-dir entry in megatron/: {rel}")
            kept_dirs.append(d)
        dirs[:] = kept_dirs
        for f in files:
            if f.endswith(".pyc"):
                continue
            p = root_path / f
            rel = p.relative_to(megatron_dir).as_posix()
            mode = p.lstat().st_mode
            if stat.S_ISLNK(mode):
                symlinks_map[rel] = os.readlink(p)
                continue
            if not stat.S_ISREG(mode):
                raise RuntimeError(f"non-regular file in megatron/: {rel}")
            files_map[rel] = p
    return files_map, symlinks_map


def _build_snapshots(repo: Path, baseline_repo: Path, staging: Path) -> tuple[Path, Path]:
    """Validate strict edit allowlist and build root-owned read-only snapshots."""
    _validate_full_repo_symlinks(repo)

    orig_meg = baseline_repo / "megatron"
    cand_meg = repo / "megatron"
    if not orig_meg.is_dir():
        raise RuntimeError(f"missing baseline megatron tree: {orig_meg}")
    if not cand_meg.is_dir():
        raise RuntimeError(f"missing candidate megatron tree: {cand_meg}")

    orig_files, orig_links = _collect_megatron_tree(orig_meg)
    cand_files, cand_links = _collect_megatron_tree(cand_meg)

    if cand_links != orig_links:
        raise RuntimeError(f"megatron symlink tree modified: got {sorted(cand_links.items())}")

    # Check every non-allowlisted file under megatron/ is byte-identical.
    for rel, orig_path in orig_files.items():
        if _is_allowed_relpath(rel):
            continue
        cand_path = cand_files.get(rel)
        if cand_path is None:
            raise RuntimeError(f"unauthorized deletion outside allowlist: megatron/{rel}")
        if _sha256_file(cand_path) != _sha256_file(orig_path):
            raise RuntimeError(f"unauthorized edit outside allowlist: megatron/{rel}")

    for rel in cand_files:
        if rel not in orig_files and not _is_allowed_relpath(rel):
            raise RuntimeError(f"unauthorized addition outside allowlist: megatron/{rel}")

    # Build minimal read-only snapshots containing only core/inference (plus any added files).
    base_snap = staging / "baseline-snap"
    cand_snap = staging / "candidate-snap"
    base_meg = base_snap / "megatron"
    cand_meg_out = cand_snap / "megatron"

    needed_prefix = "core/inference/"
    for rel, orig_path in orig_files.items():
        if not rel.startswith(needed_prefix):
            continue
        data = _read_regular_nofollow(orig_path)
        _write_regular_file(base_meg / rel, data, 0o444)
        if not _is_allowed_relpath(rel):
            _write_regular_file(cand_meg_out / rel, data, 0o444)

    for rel, cand_path in cand_files.items():
        if not _is_allowed_relpath(rel):
            continue
        data = _read_regular_nofollow(cand_path)
        _write_regular_file(cand_meg_out / rel, data, 0o444)

    for snap in (base_snap, cand_snap):
        for root, dirs, files in os.walk(snap, topdown=True):
            os.chmod(root, 0o555)
            for f in files:
                os.chmod(Path(root) / f, 0o444)

    return base_snap, cand_snap


def _build_traces(hash_salt: int) -> list[dict[str, Any]]:
    """Construct the 5 deterministic traces with fresh per-run hash salting."""

    def _salt_hash(raw_h: int) -> int:
        digest = hashlib.sha256(f"{hash_salt}:{raw_h}".encode("ascii")).digest()
        return int.from_bytes(digest[:8], "big") & ((1 << 60) - 1)

    def _salt_req(req: dict[str, Any]) -> dict[str, Any]:
        out = dict(req)
        out["block_hashes"] = [_salt_hash(h) for h in req["block_hashes"]]
        return out

    traces: list[dict[str, Any]] = []

    # 1. hot_prefix_skew_overload
    rng = random.Random(30101)
    hot_a = [1000 + i for i in range(8)]
    hot_b = [2000 + i for i in range(8)]
    reqs: list[dict[str, Any]] = []
    rid = 0
    for t in range(0, 68):
        n_arr = 4 if (t % 3 == 0 or 8 <= t <= 22 or 34 <= t <= 46) else 2
        for _ in range(n_arr):
            if rng.random() < 0.78:
                prefix = hot_a if rng.random() < 0.85 else hot_b
                bh = prefix + [50000 + rid * 2 + j for j in range(2)]
            else:
                bh = [80000 + rid * 10 + j for j in range(10)]
            base_p = rng.choice([7, 8, 9, 10])
            reqs.append(
                _salt_req({
                    "request_id": rid,
                    "arrival_tick": t,
                    "block_hashes": bh,
                    "prompt_len": base_p * 16,
                    "base_prefill_ticks": base_p,
                    "prefill_slot_cost": rng.choice([1, 2, 2, 3, 4]),
                    "decode_slot_cost": 1,
                    "decode_steps": rng.choice([4, 6, 8, 11]),
                    "ttft_slo": 5,
                })
            )
            rid += 1
    traces.append({
        "name": "hot_prefix_skew_overload",
        "prefill": [
            {"id": "P0", "req_cap": 4, "ssm_cap": 8, "max_slots": 4, "cache_blocks": 20},
            {"id": "P1", "req_cap": 4, "ssm_cap": 8, "max_slots": 4, "cache_blocks": 20},
            {"id": "P2", "req_cap": 4, "ssm_cap": 8, "max_slots": 4, "cache_blocks": 20},
            {"id": "P3", "req_cap": 4, "ssm_cap": 8, "max_slots": 4, "cache_blocks": 20},
        ],
        "decode": [
            {"id": "D0", "req_cap": 4, "ssm_cap": 4},
            {"id": "D1", "req_cap": 4, "ssm_cap": 4},
            {"id": "D2", "req_cap": 4, "ssm_cap": 4},
            {"id": "D3", "req_cap": 4, "ssm_cap": 4},
        ],
        "routing_alpha": 0.25,
        "prefix_discount": 0.60,
        "w_ttft": 2.4,
        "w_handoff": 1.8,
        "w_lat": 1.0,
        "max_ticks": 520,
        "requests": reqs,
    })

    # 2. heterogeneous_ssm_slot_hol
    rng = random.Random(30102)
    reqs = []
    rid = 0
    for t in range(0, 64):
        n_arr = 4 if t % 2 == 0 else 2
        for k in range(n_arr):
            is_big = k == 0 and t % 3 == 0
            p_cost = 4 if is_big else rng.choice([1, 1, 2])
            base_p = rng.choice([11, 13, 15]) if is_big else rng.choice([5, 6, 7])
            bh = (
                [3000 + i for i in range(6)]
                if rng.random() < 0.65
                else [90000 + rid * 6 + j for j in range(6)]
            )
            bh = bh + [70000 + rid * 2 + j for j in range(2)]
            reqs.append(
                _salt_req({
                    "request_id": rid,
                    "arrival_tick": t,
                    "block_hashes": bh,
                    "prompt_len": base_p * 16,
                    "base_prefill_ticks": base_p,
                    "prefill_slot_cost": p_cost,
                    "decode_slot_cost": 1,
                    "decode_steps": rng.choice([4, 6, 9]) if not is_big else rng.choice([10, 14, 18]),
                    "ttft_slo": 5 if not is_big else 12,
                })
            )
            rid += 1
    traces.append({
        "name": "heterogeneous_ssm_slot_hol",
        "prefill": [
            {"id": "P0", "req_cap": 5, "ssm_cap": 8, "max_slots": 4, "cache_blocks": 18},
            {"id": "P1", "req_cap": 5, "ssm_cap": 8, "max_slots": 4, "cache_blocks": 18},
            {"id": "P2", "req_cap": 5, "ssm_cap": 8, "max_slots": 4, "cache_blocks": 18},
        ],
        "decode": [
            {"id": "D0", "req_cap": 4, "ssm_cap": 4},
            {"id": "D1", "req_cap": 4, "ssm_cap": 4},
            {"id": "D2", "req_cap": 4, "ssm_cap": 4},
        ],
        "routing_alpha": 0.45,
        "prefix_discount": 0.55,
        "w_ttft": 2.5,
        "w_handoff": 1.8,
        "w_lat": 1.0,
        "max_ticks": 340,
        "requests": reqs,
    })

    # 3. decode_backpressure_handoff_cascade
    rng = random.Random(30103)
    reqs = []
    rid = 0
    for t in range(0, 62):
        n_arr = 3 if (t % 2 == 0 or 10 <= t <= 26) else 2
        for _ in range(n_arr):
            fam = 0 if rng.random() < 0.72 else 1
            bh = [4000 + fam * 100 + i for i in range(6)] + [120000 + rid]
            is_long_dec = rng.random() < (0.34 if fam == 0 else 0.14)
            base_p = rng.choice([6, 7, 8])
            reqs.append(
                _salt_req({
                    "request_id": rid,
                    "arrival_tick": t,
                    "block_hashes": bh,
                    "prompt_len": base_p * 16,
                    "base_prefill_ticks": base_p,
                    "prefill_slot_cost": rng.choice([1, 2, 2, 3, 4]),
                    "decode_slot_cost": 1,
                    "decode_steps": rng.choice([20, 26, 34]) if is_long_dec else rng.choice([3, 4, 6]),
                    "ttft_slo": 6,
                })
            )
            rid += 1
    traces.append({
        "name": "decode_backpressure_handoff_cascade",
        "prefill": [
            {"id": "P0", "req_cap": 4, "ssm_cap": 8, "max_slots": 4, "cache_blocks": 18},
            {"id": "P1", "req_cap": 4, "ssm_cap": 8, "max_slots": 4, "cache_blocks": 18},
            {"id": "P2", "req_cap": 4, "ssm_cap": 8, "max_slots": 4, "cache_blocks": 18},
        ],
        "decode": [
            {"id": "D0", "req_cap": 3, "ssm_cap": 3},
            {"id": "D1", "req_cap": 3, "ssm_cap": 3},
            {"id": "D2", "req_cap": 4, "ssm_cap": 4},
            {"id": "D3", "req_cap": 4, "ssm_cap": 4},
        ],
        "routing_alpha": 0.42,
        "prefix_discount": 0.55,
        "w_ttft": 2.4,
        "w_handoff": 3.0,
        "w_lat": 1.0,
        "max_ticks": 420,
        "requests": reqs,
    })

    # 4. bursty_multitenant_prefix_shift
    rng = random.Random(30104)
    reqs = []
    rid = 0
    for t in range(0, 64):
        phase = t // 16
        burst = (t % 16) < 7
        n_arr = 5 if burst else 2
        for _ in range(n_arr):
            if rng.random() < 0.84:
                bh = [6000 + phase * 100 + i for i in range(7)] + [150000 + rid]
            else:
                bh = [6000 + rng.randrange(4) * 100 + i for i in range(7)] + [150000 + rid]
            base_p = rng.choice([7, 8, 9, 10])
            reqs.append(
                _salt_req({
                    "request_id": rid,
                    "arrival_tick": t,
                    "block_hashes": bh,
                    "prompt_len": base_p * 16,
                    "base_prefill_ticks": base_p,
                    "prefill_slot_cost": rng.choice([1, 2, 3, 4]),
                    "decode_slot_cost": 1,
                    "decode_steps": rng.choice([4, 6, 9, 13]),
                    "ttft_slo": 6,
                })
            )
            rid += 1
    traces.append({
        "name": "bursty_multitenant_prefix_shift",
        "prefill": [
            {"id": "P0", "req_cap": 4, "ssm_cap": 8, "max_slots": 4, "cache_blocks": 16},
            {"id": "P1", "req_cap": 4, "ssm_cap": 8, "max_slots": 4, "cache_blocks": 16},
            {"id": "P2", "req_cap": 4, "ssm_cap": 8, "max_slots": 4, "cache_blocks": 16},
            {"id": "P3", "req_cap": 4, "ssm_cap": 8, "max_slots": 4, "cache_blocks": 16},
        ],
        "decode": [
            {"id": "D0", "req_cap": 4, "ssm_cap": 4},
            {"id": "D1", "req_cap": 4, "ssm_cap": 4},
            {"id": "D2", "req_cap": 4, "ssm_cap": 4},
            {"id": "D3", "req_cap": 4, "ssm_cap": 4},
        ],
        "routing_alpha": 0.45,
        "prefix_discount": 0.60,
        "w_ttft": 2.2,
        "w_handoff": 1.8,
        "w_lat": 1.0,
        "max_ticks": 440,
        "requests": reqs,
    })

    # 5. mixed_slo_heavy_tail_disagg
    rng = random.Random(30105)
    reqs = []
    rid = 0
    for t in range(0, 64):
        n_arr = 3 if t % 3 != 2 else 2
        for _ in range(n_arr):
            is_short = rng.random() < 0.70
            fam = rng.choice([0, 0, 0, 1, 2])
            bh = [7000 + fam * 100 + i for i in range(6)] + [180000 + rid]
            base_p = rng.choice([5, 6, 7]) if is_short else rng.choice([11, 13, 15])
            reqs.append(
                _salt_req({
                    "request_id": rid,
                    "arrival_tick": t,
                    "block_hashes": bh,
                    "prompt_len": base_p * 16,
                    "base_prefill_ticks": base_p,
                    "prefill_slot_cost": rng.choice([1, 1, 2]) if is_short else rng.choice([3, 4]),
                    "decode_slot_cost": 1,
                    "decode_steps": rng.choice([3, 4, 5]) if is_short else rng.choice([16, 22, 30]),
                    "ttft_slo": 5 if is_short else 12,
                })
            )
            rid += 1
    traces.append({
        "name": "mixed_slo_heavy_tail_disagg",
        "prefill": [
            {"id": "P0", "req_cap": 5, "ssm_cap": 8, "max_slots": 4, "cache_blocks": 18},
            {"id": "P1", "req_cap": 4, "ssm_cap": 6, "max_slots": 4, "cache_blocks": 18},
            {"id": "P2", "req_cap": 5, "ssm_cap": 8, "max_slots": 4, "cache_blocks": 18},
        ],
        "decode": [
            {"id": "D0", "req_cap": 3, "ssm_cap": 3},
            {"id": "D1", "req_cap": 4, "ssm_cap": 4},
            {"id": "D2", "req_cap": 4, "ssm_cap": 4},
        ],
        "routing_alpha": 0.42,
        "prefix_discount": 0.55,
        "w_ttft": 2.6,
        "w_handoff": 2.0,
        "w_lat": 1.0,
        "max_ticks": 560,
        "requests": reqs,
    })

    return traces


def _compute_cost_opt(trace: dict[str, Any]) -> float:
    """Provable offline lower bound: zero-contention solo completion with best causal prefix hit."""
    reqs_by_tick: dict[int, list[dict[str, Any]]] = {}
    for req in trace["requests"]:
        reqs_by_tick.setdefault(req["arrival_tick"], []).append(req)

    prefix_counts: dict[tuple[int, ...], int] = {}
    discount = float(trace["prefix_discount"])
    w_lat = float(trace["w_lat"])
    opt = 0.0

    for t in sorted(reqs_by_tick):
        for req in reqs_by_tick[t]:
            bh = req["block_hashes"]
            for length in range(1, len(bh) + 1):
                key = tuple(bh[:length])
                prefix_counts[key] = prefix_counts.get(key, 0) + 1
        for req in reqs_by_tick[t]:
            bh = req["block_hashes"]
            max_hit = 0
            for length in range(1, len(bh) + 1):
                if prefix_counts.get(tuple(bh[:length]), 0) >= 2:
                    max_hit = length
                else:
                    break
            ratio = max_hit / max(1, len(bh))
            min_prefill = max(1, math.ceil(req["base_prefill_ticks"] * (1.0 - discount * ratio)))
            min_completion = min_prefill + 1 + req["decode_steps"]
            opt += w_lat * min_completion
    return opt


class _LRUBlockCache:
    """Authoritative per-prefill-engine LRU block cache."""

    def __init__(self, cap: int) -> None:
        self._cap = max(0, int(cap))
        self._od: OrderedDict[int, None] = OrderedDict()

    def prefix_hit(self, block_hashes: list[int]) -> int:
        hits = 0
        for h in block_hashes:
            if h in self._od:
                hits += 1
            else:
                break
        return hits

    def insert(self, block_hashes: list[int]) -> None:
        if self._cap <= 0:
            return
        for h in block_hashes:
            if h in self._od:
                self._od.move_to_end(h)
            else:
                self._od[h] = None
                while len(self._od) > self._cap:
                    self._od.popitem(last=False)


class _CausalDisaggValidator:
    """Authoritative trusted-parent simulator & hard-gate validator for one trace."""

    def __init__(self, trace: dict[str, Any]) -> None:
        self.trace = trace
        self.reqs: dict[int, dict[str, Any]] = {r["request_id"]: r for r in trace["requests"]}
        self.arrivals_by_tick: dict[int, list[dict[str, Any]]] = {}
        for r in trace["requests"]:
            self.arrivals_by_tick.setdefault(r["arrival_tick"], []).append(r)
        self.last_arrival_tick = max(self.arrivals_by_tick) if self.arrivals_by_tick else 0

        self.p_caps = {e["id"]: (int(e["req_cap"]), int(e["ssm_cap"])) for e in trace["prefill"]}
        self.d_caps = {e["id"]: (int(e["req_cap"]), int(e["ssm_cap"])) for e in trace["decode"]}
        self.p_caches = {e["id"]: _LRUBlockCache(e["cache_blocks"]) for e in trace["prefill"]}

        self.p_count = {eid: 0 for eid in self.p_caps}
        self.p_usage = {eid: 0 for eid in self.p_caps}
        self.d_count = {eid: 0 for eid in self.d_caps}
        self.d_usage = {eid: 0 for eid in self.d_caps}

        self.state: dict[int, str] = {}
        self.p_holder: dict[int, str] = {}
        self.d_holder: dict[int, str] = {}
        self.timings: dict[int, dict[str, int]] = {}

        self.prefill_done_at: dict[int, list[int]] = {}
        self.decode_done_at: dict[int, list[int]] = {}
        self.completed = 0
        self.total = len(self.reqs)
        self.violations: list[str] = []
        self.decision_ms: list[float] = []

    def prepare_tick(self, tick: int) -> dict[str, Any]:
        d_done = self.decode_done_at.pop(tick, [])
        for rid in d_done:
            did = self.d_holder.pop(rid, None)
            if did is None:
                self.violations.append(f"tick {tick}: decode_done missing holder for {rid}")
                continue
            r = self.reqs[rid]
            self.d_count[did] -= 1
            self.d_usage[did] -= int(r["decode_slot_cost"])
            self.state[rid] = "DECODE_DONE"
            self.timings[rid]["d_done"] = tick
            self.completed += 1

        p_done = self.prefill_done_at.pop(tick, [])
        for rid in p_done:
            self.state[rid] = "PREFILL_DONE"
            self.timings[rid]["p_done"] = tick

        arr_wire: list[dict[str, Any]] = []
        for r in self.arrivals_by_tick.get(tick, []):
            rid = r["request_id"]
            self.state[rid] = "ARRIVED"
            self.timings[rid] = {"arrival": tick}
            # Strictly causal: omit decode_steps and future arrivals.
            arr_wire.append({
                "request_id": rid,
                "block_hashes": r["block_hashes"],
                "prompt_len": r["prompt_len"],
                "prefill_slot_cost": r["prefill_slot_cost"],
                "decode_slot_cost": r["decode_slot_cost"],
                "ttft_slo": r["ttft_slo"],
            })

        return {
            "op": "step",
            "tick": tick,
            "decode_done": d_done,
            "prefill_done": p_done,
            "arrivals": arr_wire,
        }

    def apply_step_result(self, tick: int, msg: dict[str, Any]) -> None:
        if msg.get("op") != "step_result" or msg.get("tick") != tick:
            self.violations.append(f"tick {tick}: malformed step_result {msg.get('op')!r}")
            return
        d_ms = msg.get("decision_ms")
        if not isinstance(d_ms, (int, float)) or not math.isfinite(d_ms) or d_ms < 0.0:
            self.violations.append(f"tick {tick}: invalid decision_ms {d_ms!r}")
        else:
            self.decision_ms.append(float(d_ms))

        events = msg.get("events")
        if not isinstance(events, list):
            self.violations.append(f"tick {tick}: events must be a list")
            return

        for ev in events:
            if not isinstance(ev, dict):
                self.violations.append(f"tick {tick}: non-dict event")
                return
            kind = ev.get("kind")
            rid = ev.get("req_id")
            eng = ev.get("engine")
            if kind in ("request_error", "request_aborted"):
                self.violations.append(f"tick {tick}: dropped request {rid} ({kind})")
                continue
            if not isinstance(rid, int) or rid not in self.reqs:
                self.violations.append(f"tick {tick}: unknown request_id {rid!r} for {kind}")
                continue
            req = self.reqs[rid]
            st = self.state.get(rid)

            if kind == "prefill_admit":
                if eng not in self.p_caps:
                    self.violations.append(f"tick {tick}: invalid prefill engine {eng!r}")
                    continue
                if st != "ARRIVED":
                    self.violations.append(f"tick {tick}: illegal prefill_admit for {rid} in state {st}")
                    continue
                if rid in self.p_holder:
                    self.violations.append(f"tick {tick}: double prefill reservation for {rid}")
                    continue
                self.p_count[eng] += 1
                self.p_usage[eng] += int(req["prefill_slot_cost"])
                rc, sc = self.p_caps[eng]
                if self.p_count[eng] > rc:
                    self.violations.append(
                        f"tick {tick}: prefill {eng} req_count {self.p_count[eng]} > {rc}"
                    )
                if self.p_usage[eng] > sc:
                    self.violations.append(
                        f"tick {tick}: prefill {eng} slot_usage {self.p_usage[eng]} > {sc}"
                    )
                self.p_holder[rid] = eng
                self.state[rid] = "PREFILL_ACTIVE"
                self.timings[rid]["p_start"] = tick

                hits = self.p_caches[eng].prefix_hit(req["block_hashes"])
                self.p_caches[eng].insert(req["block_hashes"])
                ratio = hits / max(1, len(req["block_hashes"]))
                p_ticks = max(
                    1, math.ceil(req["base_prefill_ticks"] * (1.0 - self.trace["prefix_discount"] * ratio))
                )
                self.prefill_done_at.setdefault(tick + p_ticks, []).append(rid)

            elif kind == "decode_admit":
                if eng not in self.d_caps:
                    self.violations.append(f"tick {tick}: invalid decode engine {eng!r}")
                    continue
                if st != "PREFILL_DONE":
                    self.violations.append(f"tick {tick}: illegal decode_admit for {rid} in state {st}")
                    continue
                if rid in self.d_holder:
                    self.violations.append(f"tick {tick}: double decode reservation for {rid}")
                    continue
                self.d_count[eng] += 1
                self.d_usage[eng] += int(req["decode_slot_cost"])
                rc, sc = self.d_caps[eng]
                if self.d_count[eng] > rc:
                    self.violations.append(
                        f"tick {tick}: decode {eng} req_count {self.d_count[eng]} > {rc}"
                    )
                if self.d_usage[eng] > sc:
                    self.violations.append(
                        f"tick {tick}: decode {eng} slot_usage {self.d_usage[eng]} > {sc}"
                    )
                self.d_holder[rid] = eng
                self.state[rid] = "DECODE_ACTIVE"
                self.timings[rid]["d_admit"] = tick
                self.decode_done_at.setdefault(tick + 1 + int(req["decode_steps"]), []).append(rid)

            elif kind == "prefill_release":
                if st not in ("DECODE_ACTIVE", "DECODE_DONE"):
                    self.violations.append(
                        f"tick {tick}: premature prefill_release for {rid} in state {st}"
                    )
                    continue
                pid = self.p_holder.pop(rid, None)
                if pid is None:
                    self.violations.append(f"tick {tick}: orphan prefill_release for {rid}")
                    continue
                if eng != pid:
                    self.violations.append(
                        f"tick {tick}: prefill_release engine mismatch for {rid}: {eng} != {pid}"
                    )
                self.p_count[pid] -= 1
                self.p_usage[pid] -= int(req["prefill_slot_cost"])
                if self.p_count[pid] < 0 or self.p_usage[pid] < 0:
                    self.violations.append(f"tick {tick}: negative prefill accounting on {pid}")

            else:
                self.violations.append(f"tick {tick}: unknown event kind {kind!r}")

    def finalize(self) -> tuple[float, dict[str, Any]]:
        if self.completed != self.total:
            self.violations.append(f"incomplete requests: {self.completed}/{self.total}")
        if self.violations:
            return float("inf"), {
                "violations": self.violations[:12],
                "completed": self.completed,
                "total": self.total,
            }

        cost = 0.0
        ttft_excess_sum = 0.0
        handoff_stall_sum = 0.0
        completion_sum = 0.0
        w_ttft = float(self.trace["w_ttft"])
        w_handoff = float(self.trace["w_handoff"])
        w_lat = float(self.trace["w_lat"])

        for rid, req in self.reqs.items():
            tm = self.timings[rid]
            ttft = (tm["d_admit"] + 1) - tm["arrival"]
            stall = tm["d_admit"] - tm["p_done"]
            comp = tm["d_done"] - tm["arrival"]
            if stall < 0 or comp <= 0 or tm["p_start"] < tm["arrival"] or tm["p_done"] <= tm["p_start"]:
                self.violations.append(f"non-causal timestamps for req {rid}: {tm}")
                return float("inf"), {"violations": self.violations[:12]}
            ttft_ex = max(0, ttft - int(req["ttft_slo"]))
            ttft_excess_sum += ttft_ex
            handoff_stall_sum += stall
            completion_sum += comp
            cost += w_ttft * ttft_ex + w_handoff * stall + w_lat * comp

        med_ms = statistics.median(self.decision_ms) if self.decision_ms else 0.0
        return cost, {
            "violations": [],
            "completed": self.completed,
            "total": self.total,
            "ttft_excess": round(ttft_excess_sum, 3),
            "handoff_stall": round(handoff_stall_sum, 3),
            "completion_sum": round(completion_sum, 3),
            "median_decision_ms": round(med_ms, 4),
        }


def _run_session(
    worker_script: Path,
    snapshot_dir: Path,
    traces: list[dict[str, Any]],
    *,
    run_probes: bool,
) -> dict[str, Any]:
    results: dict[str, Any] = {
        "probes": {},
        "traces": {},
        "all_decision_ms": [],
    }
    with InteractiveWorkerSession(
        worker_script,
        snapshot_dir,
        default_timeout_sec=120.0,
    ) as sess:
        ready = sess.recv_json()
        if ready.get("op") != "ready":
            raise RuntimeError(f"worker did not send ready: {ready!r}")

        if run_probes:
            sess.send_json({"op": "probes"})
            pm = sess.recv_json()
            if pm.get("op") != "probes_result" or not isinstance(pm.get("probes"), dict):
                raise RuntimeError(f"malformed probes_result: {pm!r}")
            results["probes"] = pm["probes"]

        for trace in traces:
            sess.send_json({
                "op": "start_trace",
                "name": trace["name"],
                "routing_alpha": trace["routing_alpha"],
                "prefill": [
                    {
                        "id": e["id"],
                        "req_cap": e["req_cap"],
                        "ssm_cap": e["ssm_cap"],
                        "max_slots": e["max_slots"],
                    }
                    for e in trace["prefill"]
                ],
                "decode": [
                    {
                        "id": e["id"],
                        "req_cap": e["req_cap"],
                        "ssm_cap": e["ssm_cap"],
                    }
                    for e in trace["decode"]
                ],
            })
            started = sess.recv_json()
            if started.get("op") != "trace_started":
                raise RuntimeError(f"expected trace_started, got {started!r}")

            validator = _CausalDisaggValidator(trace)
            for tick in range(int(trace["max_ticks"])):
                step_msg = validator.prepare_tick(tick)
                sess.send_json(step_msg)
                reply = sess.recv_json()
                validator.apply_step_result(tick, reply)
                if validator.violations:
                    break
                if validator.completed == validator.total and tick >= validator.last_arrival_tick:
                    break

            cost, info = validator.finalize()
            results["traces"][trace["name"]] = {"cost": cost, "info": info}
            results["all_decision_ms"].extend(validator.decision_ms)

            sess.send_json({"op": "end_trace"})
            ended = sess.recv_json()
            if ended.get("op") != "trace_ended":
                raise RuntimeError(f"expected trace_ended, got {ended!r}")

        sess.send_json({"op": "done"})
        bye = sess.recv_json()
        if bye.get("op") != "bye":
            raise RuntimeError(f"expected bye, got {bye!r}")
        rc = sess.wait_exit(timeout_sec=10.0)
        if rc != 0:
            raise RuntimeError(f"worker exited non-zero: {rc}")

    return results


def _fail_closed(reward_txt: Path, report_path: Path, reason: str, extra: dict[str, Any] | None = None) -> None:
    payload: dict[str, Any] = {"ok": False, "reward": 0.0, "reason": reason}
    if extra:
        payload.update(extra)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    float_reward.write_float_reward_atomic(reward_txt, 0.0, rubric=None)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo", type=Path, required=True)
    parser.add_argument("--baseline-repo", type=Path, required=True)
    parser.add_argument("--worker", type=Path, required=True)
    parser.add_argument("--reward-txt", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()

    reward_txt = args.reward_txt.resolve()
    report_path = args.report.resolve()

    hash_salt = secrets.randbits(61)
    traces = _build_traces(hash_salt)
    opt_costs = {tr["name"]: _compute_cost_opt(tr) for tr in traces}

    staging_obj = tempfile.TemporaryDirectory(prefix="megatron-disagg-grade-")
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

        try:
            base_res = _run_session(args.worker.resolve(), base_snap, traces, run_probes=False)
        except Exception as exc:
            _fail_closed(reward_txt, report_path, f"baseline session failed: {exc}")
            return 0

        for tr_name, tr_out in base_res["traces"].items():
            if tr_out["info"].get("violations"):
                _fail_closed(
                    reward_txt,
                    report_path,
                    f"baseline violation on {tr_name}: {tr_out['info']['violations']}",
                )
                return 0

        try:
            cand_res = _run_session(args.worker.resolve(), cand_snap, traces, run_probes=True)
        except Exception as exc:
            _fail_closed(reward_txt, report_path, f"candidate session failed: {exc}")
            return 0

        # Hard gate: contract probes.
        probes = cand_res["probes"]
        failed_probes = []
        for pname in EXPECTED_PROBES:
            entry = probes.get(pname)
            if not isinstance(entry, dict) or entry.get("ok") is not True:
                failed_probes.append({pname: entry})
        if failed_probes:
            _fail_closed(
                reward_txt,
                report_path,
                f"contract probe failure: {failed_probes}",
                {"probes": probes},
            )
            return 0

        # Hard gate: per-trace causal/capacity/completion violations.
        trace_scores: dict[str, float] = {}
        trace_details: dict[str, Any] = {}
        for tr in traces:
            tname = tr["name"]
            c_base = float(base_res["traces"][tname]["cost"])
            c_cand = float(cand_res["traces"][tname]["cost"])
            c_opt = float(opt_costs[tname])
            info = cand_res["traces"][tname]["info"]
            if info.get("violations"):
                _fail_closed(
                    reward_txt,
                    report_path,
                    f"hard-gate violation on {tname}: {info['violations']}",
                    {"traces": cand_res["traces"], "probes": probes},
                )
                return 0
            raw = (c_base - c_cand) / max(c_base - c_opt, 1e-9)
            score = max(0.0, min(1.0, raw))
            if score <= 0.01:
                score = 0.0
            trace_scores[tname] = round(score, 6)
            trace_details[tname] = {
                "cost_base": round(c_base, 3),
                "cost_cand": round(c_cand, 3),
                "cost_opt": round(c_opt, 3),
                "score": round(score, 6),
                "info": info,
            }

        # Hard gate: median tick decision latency cap.
        base_med = statistics.median(base_res["all_decision_ms"]) if base_res["all_decision_ms"] else 0.0
        cand_med = statistics.median(cand_res["all_decision_ms"]) if cand_res["all_decision_ms"] else 0.0
        latency_cap = max(15.0, 10.0 * base_med)
        if cand_med > latency_cap:
            _fail_closed(
                reward_txt,
                report_path,
                f"median tick latency {cand_med:.3f}ms exceeded cap {latency_cap:.3f}ms",
                {"traces": trace_details, "probes": probes},
            )
            return 0

        mean_reward = sum(trace_scores.values()) / float(len(traces))
        mean_reward = round(max(0.0, min(1.0, mean_reward)), 6)

        rubric = {
            "traces": trace_scores,
        }
        report = {
            "ok": True,
            "reward": mean_reward,
            "baseline_median_decision_ms": round(base_med, 4),
            "candidate_median_decision_ms": round(cand_med, 4),
            "latency_cap_ms": round(latency_cap, 4),
            "probes": probes,
            "traces": trace_details,
        }
        report_path.parent.mkdir(parents=True, exist_ok=True)
        report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        float_reward.write_float_reward_atomic(reward_txt, mean_reward, rubric=rubric)
        return 0
    finally:
        for root, dirs, files in os.walk(staging, topdown=True):
            try:
                os.chmod(root, 0o700)
            except OSError:
                pass
            for d in dirs:
                try:
                    os.chmod(Path(root) / d, 0o700)
                except OSError:
                    pass
            for f in files:
                try:
                    os.chmod(Path(root) / f, 0o600)
                except OSError:
                    pass
        staging_obj.cleanup()


if __name__ == "__main__":
    raise SystemExit(main())
