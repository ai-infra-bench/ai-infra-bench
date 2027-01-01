#!/usr/bin/env python3
"""Trusted root-parent Mode A Roofline verifier for lmcache-multitier-eviction-store-prefetch.

Never imports candidate LMCache code. Verifies the exact 5 unmodified upstream
symlinks and restricts edits to lmcache/v1/distributed/eviction_policy/ and
lmcache/v1/distributed/storage_controllers/ relative to /opt/lmcache-orig.
Snapshots /workspace/LMCache/lmcache into a root-owned read-only directory via
O_NOFOLLOW copy, drives worker.py in an unprivileged isolated process (uid=65534)
over step-by-step O_CLOEXEC JSONL pipes (zero future requests exposed), validates
every prefetch, retention, store, L1-deletion, and eviction decision causally
against authoritative physical tier state inside _CausalTierValidator, computes
exact provable Belady's MIN multi-tier offline lower bounds, and publishes an
atomic mode-0644 continuous [0, 1] reward (omitting rubric.json on any hard
gate failure).
"""

from __future__ import annotations

import argparse
from collections import OrderedDict, defaultdict, deque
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
import interactive_session
import verifier_lib

# Exact 5 unmodified upstream symlinks in LMCache/LMCache@7296a2692f911b12722648ee504164ffcac5e8ec.
_ALLOWED_UPSTREAM_SYMLINKS: dict[str, str] = {
    ".agents/skills": "../.claude/skills",
    "CLAUDE.md": "AGENTS.md",
    "docs/design/tools/transfer_channel_benchmark/README.md": (
        "../../../../lmcache/tools/transfer_channel_benchmark/README.md"
    ),
    "docs/design/usage_telemetry/README.md": (
        "../../../lmcache/usage_telemetry/README.md"
    ),
    "lmcache/v1/distributed/bitmap_ops/README.md": (
        "../../../../docs/design/v1/distributed/bitmap_ops/README.md"
    ),
}
_ALLOWED_LMCACHE_SYMLINK_REL = "v1/distributed/bitmap_ops/README.md"
_ALLOWED_EDIT_PREFIXES = (
    "v1/distributed/eviction_policy/",
    "v1/distributed/storage_controllers/",
)
_ALLOWED_EDIT_SUFFIXES = (".py", ".md")
_IGNORE_DIRS = {".git", "__pycache__", ".pytest_cache"}
_VALID_EVICTION_DESTS = {"DISCARD", "L2_CACHE"}
_NOISE_DEADZONE = 0.01


def _hash_chunk(raw_id: str, salt: bytes) -> str:
    return hashlib.sha256(salt + b":" + raw_id.encode("ascii")).digest()[:8].hex()


def build_hidden_traces(salt: bytes) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Construct warmup trace and 5 deterministic multi-tier KV hierarchy traces."""
    h = lambda raw_id: _hash_chunk(raw_id, salt)

    warmup_trace = {
        "name": "_warmup",
        "c_l1": 12,
        "adapters": [
            {"index": 0, "capacity": 16, "bandwidth_gbps": 40.0, "write_budget": 4, "read_cost": 1.0, "write_cost": 0.2},
            {"index": 1, "capacity": 32, "bandwidth_gbps": 8.0, "write_budget": 8, "read_cost": 4.0, "write_cost": 0.1},
        ],
        "miss_cost": 12.0,
        "requests": [[h(f"w_p_{i % 2}_{j}") for j in range(4)] for i in range(6)],
    }

    traces: list[dict[str, Any]] = []

    # 1. scan_storm_vs_hot_prompts
    # Hot reusable system prefixes alternating with long one-shot RAG scans under
    # tight L1 and tight fast-L2 write budget.
    rng1 = random.Random(300101)
    hot1 = [[h(f"t1_h{p}_{j}") for j in range(5)] for p in range(6)]
    w1 = [1.0 / ((p + 1) ** 1.35) for p in range(6)]
    reqs1: list[list[str]] = []
    for i in range(220):
        if rng1.random() < 0.54:
            scan_len = rng1.randint(7, 11)
            reqs1.append([h(f"t1_s{i}_{j}") for j in range(scan_len)])
        else:
            p = rng1.choices(range(6), weights=w1, k=1)[0]
            reqs1.append(list(hot1[p]) + [h(f"t1_u{i}")])
    traces.append(
        {
            "name": "scan_storm_vs_hot_prompts",
            "c_l1": 22,
            "adapters": [
                {"index": 0, "capacity": 32, "bandwidth_gbps": 40.0, "write_budget": 5, "read_cost": 1.0, "write_cost": 0.25},
                {"index": 1, "capacity": 80, "bandwidth_gbps": 8.0, "write_budget": 10, "read_cost": 4.0, "write_cost": 0.10},
            ],
            "miss_cost": 12.0,
            "requests": reqs1,
        }
    )

    # 2. multiturn_agent_prefix_trees
    # Branching multi-turn agent prefix trees: root chunks reused ~40-100x, branch
    # chunks reused ~10-30x, long leaf suffixes used 1x.
    rng2 = random.Random(300202)
    roots2 = [[h(f"t2_r{r}_{j}") for j in range(4)] for r in range(2)]
    branches2 = [
        roots2[r] + [h(f"t2_b{r}_{b}_{j}") for j in range(4)]
        for r in range(2)
        for b in range(3)
    ]
    w2 = [1.0 / ((i + 1) ** 0.95) for i in range(6)]
    reqs2: list[list[str]] = []
    for i in range(200):
        bi = rng2.choices(range(6), weights=w2, k=1)[0]
        leaf_len = rng2.randint(5, 9)
        reqs2.append(list(branches2[bi]) + [h(f"t2_l{i}_{j}") for j in range(leaf_len)])
    traces.append(
        {
            "name": "multiturn_agent_prefix_trees",
            "c_l1": 24,
            "adapters": [
                {"index": 0, "capacity": 36, "bandwidth_gbps": 40.0, "write_budget": 6, "read_cost": 1.0, "write_cost": 0.25},
                {"index": 1, "capacity": 96, "bandwidth_gbps": 8.0, "write_budget": 12, "read_cost": 4.0, "write_cost": 0.10},
            ],
            "miss_cost": 12.0,
            "requests": reqs2,
        }
    )

    # 3. heterogeneous_nvme_vs_remote
    # Small fast NVMe (c_fast=1.0, tight B_fast=4) + large slow remote (c_slow=4.0,
    # B_slow=12). Blind broadcast burns B_fast on cold/scan chunks and thrashes NVMe.
    rng3 = random.Random(300303)
    hot3 = [[h(f"t3_h{p}_{j}") for j in range(4)] for p in range(6)]   # 24 chunks hot
    warm3 = [[h(f"t3_w{p}_{j}") for j in range(4)] for p in range(10)] # 40 chunks warm
    reqs3: list[list[str]] = []
    for i in range(260):
        u = rng3.random()
        if u < 0.36:
            p = rng3.randrange(6)
            reqs3.append(list(hot3[p]) + [h(f"t3_hu{i}")])
        elif u < 0.64:
            p = rng3.randrange(10)
            reqs3.append(list(warm3[p]) + [h(f"t3_wu{i}")])
        else:
            reqs3.append([h(f"t3_s{i}_{j}") for j in range(rng3.randint(6, 9))])
    traces.append(
        {
            "name": "heterogeneous_nvme_vs_remote",
            "c_l1": 18,
            "adapters": [
                {"index": 0, "capacity": 28, "bandwidth_gbps": 40.0, "write_budget": 4, "read_cost": 1.0, "write_cost": 0.30},
                {"index": 1, "capacity": 110, "bandwidth_gbps": 8.0, "write_budget": 12, "read_cost": 4.0, "write_cost": 0.10},
            ],
            "miss_cost": 12.0,
            "requests": reqs3,
        }
    )

    # 4. phase_shift_multitenant
    # 3 distinct working-set phases (punishes static un-aged LFU; rewards adaptive
    # recency + frequency / ghost history).
    rng4 = random.Random(300404)
    phases4 = [
        [[h(f"t4_p{ph}_t{t}_{j}") for j in range(5)] for t in range(4)]
        for ph in range(3)
    ]
    reqs4: list[list[str]] = []
    for i in range(240):
        ph = 0 if i < 80 else (1 if i < 160 else 2)
        if rng4.random() < 0.45:
            reqs4.append([h(f"t4_s{i}_{j}") for j in range(rng4.randint(6, 9))])
        else:
            t = rng4.randrange(4)
            reqs4.append(list(phases4[ph][t]) + [h(f"t4_u{i}")])
    traces.append(
        {
            "name": "phase_shift_multitenant",
            "c_l1": 18,
            "adapters": [
                {"index": 0, "capacity": 24, "bandwidth_gbps": 40.0, "write_budget": 5, "read_cost": 1.0, "write_cost": 0.25},
                {"index": 1, "capacity": 80, "bandwidth_gbps": 8.0, "write_budget": 10, "read_cost": 4.0, "write_cost": 0.10},
            ],
            "miss_cost": 12.0,
            "requests": reqs4,
        }
    )

    # 5. prefetch_promotion_pressure
    # Heavy L2 hits under very tight L1: retaining every prefetched cold/warm chunk
    # evicts super-hot L1 prefixes.
    rng5 = random.Random(300505)
    super_hot5 = [[h(f"t5_sh{p}_{j}") for j in range(4)] for p in range(3)]  # 12 chunks
    warm5 = [[h(f"t5_wm{p}_{j}") for j in range(4)] for p in range(8)]        # 32 chunks
    reqs5: list[list[str]] = []
    for i in range(260):
        u = rng5.random()
        if u < 0.42:
            p = rng5.randrange(3)
            reqs5.append(list(super_hot5[p]) + [h(f"t5_su{i}")])
        elif u < 0.82:
            p = rng5.randrange(8)
            reqs5.append(list(warm5[p]) + [h(f"t5_wu{i}")])
        else:
            reqs5.append([h(f"t5_s{i}_{j}") for j in range(rng5.randint(5, 8))])
    traces.append(
        {
            "name": "prefetch_promotion_pressure",
            "c_l1": 14,
            "adapters": [
                {"index": 0, "capacity": 36, "bandwidth_gbps": 40.0, "write_budget": 6, "read_cost": 1.0, "write_cost": 0.25},
                {"index": 1, "capacity": 96, "bandwidth_gbps": 8.0, "write_budget": 12, "read_cost": 4.0, "write_cost": 0.10},
            ],
            "miss_cost": 12.0,
            "requests": reqs5,
        }
    )

    return warmup_trace, traces


def _belady_min_misses(requests: list[list[str]], capacity: int) -> int:
    """Exact Belady's MIN miss count (with bypass) over a flat chunk access stream."""
    stream = [k for req in requests for k in req]
    uses: dict[str, deque[int]] = defaultdict(deque)
    for pos, k in enumerate(stream):
        uses[k].append(pos)

    cache: set[str] = set()
    misses = 0
    for pos, k in enumerate(stream):
        if uses[k] and uses[k][0] == pos:
            uses[k].popleft()
        if k in cache:
            continue
        misses += 1
        if not uses[k]:
            # Never used again: optimal offline policy bypasses cache completely.
            continue
        next_k = uses[k][0]
        if len(cache) < capacity:
            cache.add(k)
        elif capacity > 0:
            victim = max(cache, key=lambda c: uses[c][0] if uses[c] else 10**12)
            next_v = uses[victim][0] if uses[victim] else 10**12
            if next_k < next_v:
                cache.remove(victim)
                cache.add(k)
    return misses


def compute_clairvoyant_lower_bound(trace: dict[str, Any]) -> float:
    """Provable multi-tier offline lower bound using stacked Belady's MIN.

    Because any feasible policy satisfies:
        cost_read = M_L1 * c_fast + M_fast * (c_slow - c_fast) + M_slow * (c_miss - c_slow)
    with 0 < c_fast < c_slow < c_miss, and M_tier >= Belady_MIN(cap_tier) even
    ignoring write budgets, write costs, and prefix dependencies, this bound is
    strictly <= every feasible online or offline policy's total cost.
    """
    reqs: list[list[str]] = trace["requests"]
    c_l1 = int(trace["c_l1"])
    adapters = sorted(trace["adapters"], key=lambda a: float(a["read_cost"]))
    c_fast = float(adapters[0]["read_cost"])
    c_slow = float(adapters[1]["read_cost"])
    c_miss = float(trace["miss_cost"])
    cap_fast = c_l1 + int(adapters[0]["capacity"])
    cap_slow = cap_fast + int(adapters[1]["capacity"])

    m_l1 = _belady_min_misses(reqs, c_l1)
    m_fast = _belady_min_misses(reqs, cap_fast)
    m_slow = _belady_min_misses(reqs, cap_slow)
    return (
        m_l1 * c_fast
        + m_fast * (c_slow - c_fast)
        + m_slow * (c_miss - c_slow)
    )


def _check_symlinks_and_special_files(repo_root: Path) -> list[str]:
    """Allow only the 5 exact unmodified upstream symlinks; reject everything else."""
    errs: list[str] = []
    for parent, dirs, files in os.walk(repo_root, topdown=True, followlinks=False):
        rel_parent = Path(parent).relative_to(repo_root)
        # Skip ignored metadata dirs (but still inspect symlinks to them).
        kept_dirs: list[str] = []
        for d in sorted(dirs):
            if d in _IGNORE_DIRS:
                full = Path(parent) / d
                if full.is_symlink():
                    rel = (rel_parent / d).as_posix()
                    errs.append(f"unexpected symlink at ignored dir name: {rel}")
                continue
            full = Path(parent) / d
            if full.is_symlink():
                rel = (rel_parent / d).as_posix()
                target = os.readlink(full)
                if _ALLOWED_UPSTREAM_SYMLINKS.get(rel) != target:
                    errs.append(f"disallowed symlink: {rel} -> {target!r}")
                continue
            kept_dirs.append(d)
        dirs[:] = kept_dirs

        for f in sorted(files):
            full = Path(parent) / f
            rel = (rel_parent / f).as_posix()
            try:
                lst = full.lstat()
            except OSError as exc:
                errs.append(f"lstat failed for {rel}: {exc}")
                continue
            mode = lst.st_mode
            if stat.S_ISLNK(mode):
                target = os.readlink(full)
                if _ALLOWED_UPSTREAM_SYMLINKS.get(rel) != target:
                    errs.append(f"disallowed symlink: {rel} -> {target!r}")
            elif not stat.S_ISREG(mode):
                errs.append(f"unsupported non-regular file: {rel}")
    return errs


def _file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            chunk = fh.read(1024 * 1024)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def _verify_edit_scope(cand_repo: Path, base_repo: Path) -> list[str]:
    """Ensure candidate only added/modified/deleted .py/.md files in allowed dirs."""
    errs: list[str] = []
    cand_lmc = cand_repo / "lmcache"
    base_lmc = base_repo / "lmcache"

    def _collect_regular(root: Path) -> dict[str, Path]:
        out: dict[str, Path] = {}
        for parent, dirs, files in os.walk(root, topdown=True, followlinks=False):
            dirs[:] = [d for d in sorted(dirs) if d not in _IGNORE_DIRS]
            for f in sorted(files):
                full = Path(parent) / f
                lst = full.lstat()
                if stat.S_ISREG(lst.st_mode):
                    rel = full.relative_to(root).as_posix()
                    out[rel] = full
        return out

    cand_files = _collect_regular(cand_lmc)
    base_files = _collect_regular(base_lmc)
    all_rels = sorted(set(cand_files) | set(base_files))
    for rel in all_rels:
        in_c = rel in cand_files
        in_b = rel in base_files
        if in_c and in_b:
            if (
                cand_files[rel].stat().st_size == base_files[rel].stat().st_size
                and _file_sha256(cand_files[rel]) == _file_sha256(base_files[rel])
            ):
                continue
        allowed_dir = any(rel.startswith(p) for p in _ALLOWED_EDIT_PREFIXES)
        allowed_ext = rel.endswith(_ALLOWED_EDIT_SUFFIXES)
        if not (allowed_dir and allowed_ext):
            kind = "modified" if (in_c and in_b) else ("added" if in_c else "deleted")
            errs.append(f"unauthorized {kind} file outside allowed scope: lmcache/{rel}")
            if len(errs) >= 10:
                break
    return errs


def _snapshot_lmcache_package(repo_root: Path, dst_root: Path) -> dict[str, Any]:
    """Snapshot <repo_root>/lmcache safely with O_NOFOLLOW while allowlisting README symlink."""
    pkg = repo_root / "lmcache"
    if not pkg.is_dir() or pkg.is_symlink():
        raise ValueError(f"missing or unsafe lmcache package directory: {pkg}")
    dst_root.mkdir(mode=0o755, parents=True, exist_ok=True)
    stats = verifier_lib.copy_tree_nofollow(pkg, dst_root / "lmcache", strict=False)
    for entry in stats["rejected_entries"]:
        if (
            entry.get("path") == _ALLOWED_LMCACHE_SYMLINK_REL
            and entry.get("reason") == "symlink"
        ):
            continue
        raise ValueError(f"rejected unsafe candidate entry: {entry!r}")
    os.chmod(dst_root, 0o555)
    return stats


class _CausalTierValidator:
    """Trusted parent physical state machine and causal decision validator."""

    def __init__(self, trace: dict[str, Any]) -> None:
        self.name = str(trace["name"])
        self.c_l1 = int(trace["c_l1"])
        self.adapters: dict[int, dict[str, Any]] = {
            int(a["index"]): dict(a) for a in trace["adapters"]
        }
        self.miss_cost = float(trace["miss_cost"])
        self.requests: list[list[str]] = [list(r) for r in trace["requests"]]

        self.l1: set[str] = set()
        self.l2: dict[int, OrderedDict[str, None]] = {
            idx: OrderedDict() for idx in self.adapters
        }
        self.total_cost = 0.0
        self.read_cost = 0.0
        self.write_cost = 0.0
        self.l1_hits = 0
        self.l2_hits: dict[int, int] = {idx: 0 for idx in self.adapters}
        self.misses = 0
        self.writes: dict[int, int] = {idx: 0 for idx in self.adapters}
        self.step_times_ms: list[float] = []
        self.causal_errors: list[str] = []

    def _fail(self, step: int, msg: str) -> None:
        if len(self.causal_errors) < 5:
            self.causal_errors.append(f"step {step}: {msg}")

    def _touch_l2(self, ad_idx: int, key: str) -> None:
        lru = self.l2[ad_idx]
        if key in lru:
            lru.move_to_end(key)

    def _insert_l2(self, ad_idx: int, key: str) -> None:
        cap = int(self.adapters[ad_idx]["capacity"])
        lru = self.l2[ad_idx]
        if key in lru:
            lru.move_to_end(key)
            return
        while len(lru) >= cap:
            lru.popitem(last=False)
        lru[key] = None

    def run_interactive(
        self,
        session: interactive_session.InteractiveWorkerSession,
        *,
        step_timeout_sec: float = 30.0,
    ) -> dict[str, Any]:
        # Send ONLY trace config (zero future requests exposed!).
        session.send_json(
            {
                "op": "start_trace",
                "trace_id": self.name,
                "c_l1": self.c_l1,
                "adapters": [
                    {
                        "index": idx,
                        "capacity": int(a["capacity"]),
                        "bandwidth_gbps": float(a["bandwidth_gbps"]),
                    }
                    for idx, a in sorted(self.adapters.items())
                ],
            }
        )
        started = session.recv_json(timeout_sec=step_timeout_sec)
        if started.get("event") != "trace_started" or started.get("trace_id") != self.name:
            raise RuntimeError(f"unexpected start_trace response: {started!r}")

        for step, req_keys in enumerate(self.requests):
            n = len(req_keys)
            req_key_set = set(req_keys)
            l1_present = [k in self.l1 for k in req_keys]
            l2_present = {
                str(idx): [k in self.l2[idx] for k in req_keys]
                for idx in sorted(self.adapters)
            }

            session.send_json(
                {
                    "op": "lookup_and_store",
                    "step": step,
                    "keys": req_keys,
                    "l1_present": l1_present,
                    "l2_present": l2_present,
                }
            )
            r1 = session.recv_json(timeout_sec=step_timeout_sec)
            if r1.get("event") != "lookup_done" or r1.get("step") != step:
                self._fail(step, f"unexpected lookup_done frame: {r1.get('event')!r}")
                break

            l1_plan_raw = r1.get("l1_planned")
            l2_plan_raw = r1.get("l2_planned")
            ret_flags_raw = r1.get("l1_retain_flags")
            targets_raw = r1.get("store_targets")
            if not (
                isinstance(l1_plan_raw, dict)
                and isinstance(l2_plan_raw, dict)
                and isinstance(ret_flags_raw, dict)
                and isinstance(targets_raw, dict)
            ):
                self._fail(step, "malformed lookup_done fields")
                break

            # Validate PrefetchPlan causally against parent residency.
            planned_pos: set[int] = set()
            l1_hit_pos: set[int] = set()
            bad = False
            for idx_str, pos_list in l1_plan_raw.items():
                if idx_str != "0" or not isinstance(pos_list, list):
                    self._fail(step, f"invalid l1_planned entry: {idx_str!r}")
                    bad = True
                    break
                for pos in pos_list:
                    if type(pos) is not int or not (0 <= pos < n):
                        self._fail(step, f"out-of-range l1 planned pos={pos!r}")
                        bad = True
                        break
                    if not l1_present[pos]:
                        self._fail(step, f"phantom L1 hit at pos={pos}")
                        bad = True
                        break
                    if pos in planned_pos:
                        self._fail(step, f"duplicate planned cell at pos={pos}")
                        bad = True
                        break
                    planned_pos.add(pos)
                    l1_hit_pos.add(pos)
                if bad:
                    break
            if bad:
                break

            l2_hit_pos: dict[int, list[int]] = {}
            retained_from_l2: set[str] = set()
            for idx_str, pos_list in l2_plan_raw.items():
                try:
                    ad_idx = int(idx_str)
                except ValueError:
                    ad_idx = -1
                if ad_idx not in self.adapters or not isinstance(pos_list, list):
                    self._fail(step, f"invalid l2_planned adapter={idx_str!r}")
                    bad = True
                    break
                seen_local: list[int] = []
                for pos in pos_list:
                    if type(pos) is not int or not (0 <= pos < n):
                        self._fail(step, f"out-of-range l2 planned pos={pos!r}")
                        bad = True
                        break
                    if not l2_present[str(ad_idx)][pos]:
                        self._fail(step, f"phantom L2 hit on adapter {ad_idx} pos={pos}")
                        bad = True
                        break
                    if pos in planned_pos:
                        self._fail(step, f"duplicate planned cell at pos={pos}")
                        bad = True
                        break
                    planned_pos.add(pos)
                    seen_local.append(pos)
                if bad:
                    break
                l2_hit_pos[ad_idx] = seen_local

                # Validate plan_l1_retention exact length & strict bool elements.
                if seen_local:
                    flags = ret_flags_raw.get(str(ad_idx))
                    if (
                        not isinstance(flags, list)
                        or len(flags) != len(seen_local)
                        or any(type(f) is not bool for f in flags)
                    ):
                        self._fail(
                            step,
                            f"invalid plan_l1_retention for adapter {ad_idx}: "
                            f"expected {len(seen_local)} bools",
                        )
                        bad = True
                        break
                    for pos, keep in zip(seen_local, flags):
                        if keep:
                            retained_from_l2.add(req_keys[pos])
            if bad:
                break

            # Prefix legality check: planned positions must form a contiguous prefix [0..k).
            if planned_pos and sorted(planned_pos) != list(range(len(planned_pos))):
                self._fail(step, f"non-prefix plan_load positions: {sorted(planned_pos)}")
                break

            # Account read costs & update L2 LRU recency.
            all_l2_pos: set[int] = set()
            for pos in l1_hit_pos:
                self.l1_hits += 1
            for ad_idx, plist in l2_hit_pos.items():
                rcost = float(self.adapters[ad_idx]["read_cost"])
                for pos in plist:
                    all_l2_pos.add(pos)
                    self.l2_hits[ad_idx] += 1
                    self.read_cost += rcost
                    self._touch_l2(ad_idx, req_keys[pos])

            miss_keys_ordered: list[str] = []
            seen_miss: set[str] = set()
            for pos, k in enumerate(req_keys):
                if pos not in l1_hit_pos and pos not in all_l2_pos:
                    self.misses += 1
                    self.read_cost += self.miss_cost
                    if k not in seen_miss:
                        seen_miss.add(k)
                        miss_keys_ordered.append(k)
            miss_key_set = set(miss_keys_ordered)

            # Validate store_targets causally: valid adapter indices & keys only in miss_keys.
            stored_by_adapter: dict[str, list[str]] = {}
            for idx_str, klist in targets_raw.items():
                try:
                    ad_idx = int(idx_str)
                except ValueError:
                    ad_idx = -1
                if ad_idx not in self.adapters or not isinstance(klist, list):
                    self._fail(step, f"invalid store_targets adapter={idx_str!r}")
                    bad = True
                    break
                budget = int(self.adapters[ad_idx]["write_budget"])
                wcost = float(self.adapters[ad_idx]["write_cost"])
                accepted: list[str] = []
                seen_ad: set[str] = set()
                for k in klist:
                    if not isinstance(k, str) or k not in miss_key_set:
                        self._fail(step, f"store_targets references invalid/non-L1 key: {k!r}")
                        bad = True
                        break
                    if k in seen_ad:
                        continue
                    seen_ad.add(k)
                    if len(accepted) < budget:
                        self._insert_l2(ad_idx, k)
                        accepted.append(k)
                        self.writes[ad_idx] += 1
                        self.write_cost += wcost
                if bad:
                    break
                if accepted:
                    stored_by_adapter[str(ad_idx)] = accepted
            if bad:
                break

            # Physically admit retained L2 loads + newly computed miss keys into L1.
            for k in retained_from_l2:
                self.l1.add(k)
            for k in miss_keys_ordered:
                self.l1.add(k)

            # Sub-call 2: select_l1_deletions + L1 eviction to meet strict C_L1 capacity.
            session.send_json(
                {
                    "op": "post_store_and_evict",
                    "step": step,
                    "stored_by_adapter": stored_by_adapter,
                    "l1_used": len(self.l1),
                    "l1_capacity": self.c_l1,
                }
            )
            r2 = session.recv_json(timeout_sec=step_timeout_sec)
            if r2.get("event") != "evict_done" or r2.get("step") != step:
                self._fail(step, f"unexpected evict_done frame: {r2.get('event')!r}")
                break

            step_ms = r2.get("step_ms")
            if type(step_ms) not in (int, float) or not math.isfinite(float(step_ms)) or float(step_ms) < 0:
                self._fail(step, f"invalid step_ms={step_ms!r}")
                break
            self.step_times_ms.append(float(step_ms))

            if r2.get("bad_deletion"):
                self._fail(step, "invalid select_l1_deletions return value")
                break

            allowed_del_keys: set[str] = set()
            for ks in stored_by_adapter.values():
                allowed_del_keys.update(ks)

            l1_dels = r2.get("l1_deletions")
            ev_keys = r2.get("evict_keys")
            ev_dests = r2.get("evict_dests")
            if not (
                isinstance(l1_dels, list)
                and isinstance(ev_keys, list)
                and isinstance(ev_dests, list)
                and len(ev_keys) == len(ev_dests)
            ):
                self._fail(step, "malformed evict_done fields")
                break

            confirmed_removed: list[str] = []
            removed_set: set[str] = set()

            for k in l1_dels:
                if not isinstance(k, str) or k not in allowed_del_keys or k not in self.l1:
                    self._fail(step, f"illegal select_l1_deletions key: {k!r}")
                    bad = True
                    break
                if k not in removed_set:
                    self.l1.discard(k)
                    removed_set.add(k)
                    confirmed_removed.append(k)
            if bad:
                break

            for k, d in zip(ev_keys, ev_dests):
                if not isinstance(d, str) or d not in _VALID_EVICTION_DESTS:
                    self._fail(step, f"invalid EvictionDestination: {d!r}")
                    bad = True
                    break
                if not isinstance(k, str) or k not in self.l1:
                    self._fail(step, f"evicted non-resident L1 key: {k!r}")
                    bad = True
                    break
                if k in req_key_set:
                    self._fail(step, f"evicted active read-locked key: {k!r}")
                    bad = True
                    break
                if k not in removed_set:
                    self.l1.discard(k)
                    removed_set.add(k)
                    confirmed_removed.append(k)
            if bad:
                break

            if len(self.l1) > self.c_l1:
                self._fail(
                    step,
                    f"L1 capacity exceeded after eviction: {len(self.l1)} > {self.c_l1}",
                )
                break

            session.send_json({"op": "ack_removed", "removed_l1": confirmed_removed})
            ack = session.recv_json(timeout_sec=step_timeout_sec)
            if ack.get("event") != "ack_done":
                self._fail(step, f"unexpected ack_done frame: {ack!r}")
                break

        self.total_cost = self.read_cost + self.write_cost

        session.send_json({"op": "end_trace"})
        ended = session.recv_json(timeout_sec=step_timeout_sec)
        if ended.get("event") != "trace_ended":
            raise RuntimeError(f"unexpected end_trace response: {ended!r}")

        warmup = min(5, max(0, len(self.step_times_ms) // 10))
        measured = self.step_times_ms[warmup:] if len(self.step_times_ms) > warmup else self.step_times_ms
        median_ms = round(statistics.median(measured), 4) if measured else 0.0

        return {
            "name": self.name,
            "total_cost": round(self.total_cost, 4),
            "read_cost": round(self.read_cost, 4),
            "write_cost": round(self.write_cost, 4),
            "l1_hits": self.l1_hits,
            "l2_hits": dict(self.l2_hits),
            "misses": self.misses,
            "writes": dict(self.writes),
            "median_step_ms": median_ms,
            "causal_errors": list(self.causal_errors),
        }


def _run_worker_suite(
    worker_script: Path,
    snapshot_dir: Path,
    warmup_trace: dict[str, Any],
    traces: list[dict[str, Any]],
    *,
    python_bin: str,
    probe_cfg: dict[str, Any] | None,
    use_setpriv: bool | None = None,
) -> dict[str, Any]:
    with interactive_session.InteractiveWorkerSession(
        worker_script,
        snapshot_dir,
        python_bin=python_bin,
        extra_env={"OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1"},
        use_setpriv=use_setpriv,
        default_timeout_sec=120.0,
    ) as session:
        ready = session.recv_json(timeout_sec=120.0)
        if ready.get("event") != "ready":
            raise RuntimeError(f"worker failed to emit ready frame: {ready!r}")

        _CausalTierValidator(warmup_trace).run_interactive(session)

        trace_results: dict[str, Any] = {}
        for trace in traces:
            trace_results[trace["name"]] = _CausalTierValidator(trace).run_interactive(session)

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

    return {"traces": trace_results, "probes": probes}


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
            failures.append(f"{name}: causal errors: {c['causal_errors'][:3]}")
        base_ms = float(b["median_step_ms"])
        cand_ms = float(c["median_step_ms"])
        ms_limit = max(10.0, 8.0 * base_ms)
        if cand_ms > ms_limit:
            failures.append(
                f"{name}: median step time {cand_ms:.3f}ms > cap {ms_limit:.3f}ms (base={base_ms:.3f}ms)"
            )

    probes = cand_obs.get("probes", {})
    if not isinstance(probes, dict) or not probes:
        failures.append("probes: missing contract probe observations")
    else:
        for flag, msg in (
            ("ev_is_lru_or_subclass", "CreateEvictionPolicy('LRU') must return LRUEvictionPolicy instance/subclass"),
            ("ev_empty_actions", "empty eviction policy must return []"),
            ("ev_ratio_zero_empty", "expected_ratio=0.0 must return []"),
            ("ev_valid_action_types", "get_eviction_actions must return valid EvictionAction with EvictionDestination"),
            ("ev_filter_respected", "get_eviction_actions violated key_eligible_filter"),
            ("ev_keys_subset_tracked", "get_eviction_actions returned untracked keys"),
            ("ev_capture_restore_ok", f"capture()/restore() contract failed: {probes.get('ev_capture_restore_err', '')}"),
            ("sp_targets_ok", "DefaultStorePolicy.select_store_targets contract failed"),
            ("sp_deletions_ok", "DefaultStorePolicy.select_l1_deletions contract failed"),
            ("pp_empty_ok", "DefaultPrefetchPolicy.plan_load empty input contract failed"),
            ("pp_plans_ok", "DefaultPrefetchPolicy.plan_load mode/legality contract failed"),
            ("pp_retention_ok", "DefaultPrefetchPolicy.plan_l1_retention contract failed"),
        ):
            if not probes.get(flag):
                failures.append(f"probes: {msg}")
        if probes.get("ev_tracked_after_create") != 6:
            failures.append(
                f"probes: expected 6 tracked keys after create, got {probes.get('ev_tracked_after_create')}"
            )
        if probes.get("ev_tracked_after_remove") != 4:
            failures.append(
                f"probes: expected 4 tracked keys after remove, got {probes.get('ev_tracked_after_remove')}"
            )
    return failures


def _per_trace_score(cost_cand: float, cost_base: float, cost_opt: float) -> float:
    denom = max(cost_base - cost_opt, 1e-9)
    raw = (cost_base - cost_cand) / denom
    if raw <= _NOISE_DEADZONE:
        return 0.0
    return round(max(0.0, min(1.0, raw)), 6)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", required=True, type=Path, help="Candidate LMCache repo")
    parser.add_argument(
        "--baseline-repo",
        default=Path("/opt/lmcache-orig"),
        type=Path,
        help="Pristine unmodified baseline LMCache repo",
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
    parser.add_argument(
        "--no-setpriv", action="store_true", help="Disable setpriv for unprivileged local testing"
    )
    args = parser.parse_args()

    salt = secrets.token_bytes(16)
    warmup_trace, traces = build_hidden_traces(salt)
    trace_names = [t["name"] for t in traces]
    opt_bounds = {t["name"]: compute_clairvoyant_lower_bound(t) for t in traces}
    probe_cfg = {"salt": secrets.randbelow(100000) + 1}

    report: dict[str, Any] = {
        "status": "fail",
        "reward": 0.0,
        "hard_gate_failures": [],
        "traces": {},
    }

    try:
        # 1. Symlink & special-file allowlist check + edit-scope integrity check.
        sym_errs = _check_symlinks_and_special_files(args.repo)
        scope_errs = (
            _verify_edit_scope(args.repo, args.baseline_repo) if not sym_errs else []
        )
        integrity_errs = sym_errs + scope_errs
        if integrity_errs:
            report["status"] = "hard_gate_failed"
            report["hard_gate_failures"] = integrity_errs[:10]
            report["reward"] = float_reward.write_float_reward_atomic(
                args.reward_txt, 0.0, rubric=None
            )
        else:
            use_setpriv = False if args.no_setpriv else None
            with tempfile.TemporaryDirectory(prefix="lmc-multitier-grade-") as raw_tmp:
                tmp_dir = Path(raw_tmp)
                os.chmod(tmp_dir, 0o755)

                base_snap = tmp_dir / "base-snap"
                cand_snap = tmp_dir / "cand-snap"
                _snapshot_lmcache_package(args.baseline_repo, base_snap)
                _snapshot_lmcache_package(args.repo, cand_snap)

                try:
                    base_obs = _run_worker_suite(
                        args.worker,
                        base_snap,
                        warmup_trace,
                        traces,
                        python_bin=args.python,
                        probe_cfg=None,
                        use_setpriv=use_setpriv,
                    )
                    for name in trace_names:
                        bt = base_obs["traces"].get(name, {})
                        if bt.get("causal_errors"):
                            raise RuntimeError(
                                f"baseline failed causal self-check on {name}: {bt['causal_errors']}"
                            )

                    cand_obs = _run_worker_suite(
                        args.worker,
                        cand_snap,
                        warmup_trace,
                        traces,
                        python_bin=args.python,
                        probe_cfg=probe_cfg,
                        use_setpriv=use_setpriv,
                    )

                    failures = _validate_hard_gates(cand_obs, base_obs, trace_names)
                    report["hard_gate_failures"] = failures

                    per_trace_rubric: dict[str, float] = {}
                    trace_summary: dict[str, Any] = {}
                    for name in trace_names:
                        b = base_obs["traces"][name]
                        c = cand_obs["traces"][name]
                        c_base = float(b["total_cost"])
                        c_cand = float(c["total_cost"])
                        c_opt = float(opt_bounds[name])
                        sc = _per_trace_score(c_cand, c_base, c_opt) if not failures else 0.0
                        per_trace_rubric[name] = sc
                        trace_summary[name] = {
                            "cost_base": round(c_base, 2),
                            "cost_cand": round(c_cand, 2),
                            "cost_opt": round(c_opt, 2),
                            "score": sc,
                            "base_l1_hits": b["l1_hits"],
                            "cand_l1_hits": c["l1_hits"],
                            "base_l2_hits": b["l2_hits"],
                            "cand_l2_hits": c["l2_hits"],
                            "base_misses": b["misses"],
                            "cand_misses": c["misses"],
                            "base_writes": b["writes"],
                            "cand_writes": c["writes"],
                            "base_median_step_ms": b["median_step_ms"],
                            "cand_median_step_ms": c["median_step_ms"],
                        }
                    report["traces"] = trace_summary

                    if failures:
                        report["reward"] = float_reward.write_float_reward_atomic(
                            args.reward_txt, 0.0, rubric=None
                        )
                        report["status"] = "hard_gate_failed"
                    else:
                        mean_score = round(
                            sum(per_trace_rubric.values()) / len(per_trace_rubric), 6
                        )
                        report["reward"] = float_reward.write_float_reward_atomic(
                            args.reward_txt, mean_score, rubric=per_trace_rubric
                        )
                        report["status"] = "ok"
                        report["rubric"] = per_trace_rubric
                finally:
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
            f"  {name:32s} cand={info['cost_cand']:8.2f} base={info['cost_base']:8.2f} "
            f"opt={info['cost_opt']:8.2f} score={info['score']:.4f} "
            f"L1={info['cand_l1_hits']}/{info['base_l1_hits']} "
            f"L2={info['cand_l2_hits']} M={info['cand_misses']}/{info['base_misses']} "
            f"W={info['cand_writes']}"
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
