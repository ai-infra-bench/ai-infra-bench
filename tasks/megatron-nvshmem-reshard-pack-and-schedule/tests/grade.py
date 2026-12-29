#!/usr/bin/env python3
"""Trusted root-parent Mode A Roofline verifier for megatron-nvshmem-reshard-pack-and-schedule.

Pure stdlib trusted parent (never imports torch, numpy, or candidate code):
1. Scans candidate repo with full-tree os.walk(followlinks=False) rejecting planted
   symlinks and special files (allowing only exact unchanged upstream symlinks).
2. Builds two root-owned read-only snapshots from pristine /opt/megatron-orig:
   - baseline snapshot: pristine megatron tree (zero candidate code)
   - candidate snapshot: pristine tree overlaid ONLY with regular .py or .md files
     under megatron/core/resharding/nvshmem_copy_service/planning/.
   Rejects edits/additions/deletions/symlinks anywhere else inside megatron/.
3. Runs two strictly separated unprivileged worker phases over O_CLOEXEC pipes:
   - baseline: evaluates unmodified upstream WorkloadPacker and CommunicationScheduler
     across the 5 deterministic multi-PE resharding workloads.
   - candidate: runs API contract probes and the 5 workloads across every rank
     0..n_pes-1 using a deterministic lockstep torch.distributed.all_gather_object shim.
4. Verifies every hard gate independently from raw observations and publishes atomic
   mode-0644 reward.txt, reward.json, and rubric.json (omitting rubric.json on hard-gate 0.0).
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
import json
import math
import os
from pathlib import Path
import random
import stat
import sys
import tempfile
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))
import float_reward
import verifier_pipe

MIB = 1024 * 1024
MAX_SEGMENT_SIZE = 256 * 1024 * 1024
MAX_TASKS_PER_BATCH = 10000

PLANNING_REL_PREFIX = "core/resharding/nvshmem_copy_service/planning/"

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
    "empty_inputs",
    "exceed_task_cap",
    "exact_segment_boundary",
    "self_send_ignored",
    "deterministic_repeat",
)


def _build_workloads() -> list[dict[str, Any]]:
    """Construct the 5 deterministic multi-PE resharding workloads."""
    workloads: list[dict[str, Any]] = []

    def _pack_spec(
        name: str,
        n_pes: int,
        barrier_bytes: int,
        reqs_by_pe: list[list[list[int]]],
    ) -> dict[str, Any]:
        return {
            "name": name,
            "n_pes": n_pes,
            "barrier_bytes": barrier_bytes,
            "reqs_by_pe": reqs_by_pe,
        }

    # 1. moe_skewed_expert_reshard (12 PEs, barrier=32 MiB)
    rng = random.Random(1001)
    n_pes = 12
    reqs: list[list[list[int]]] = [[] for _ in range(n_pes)]
    tid = 0
    for src in range(n_pes):
        h = src % 3
        if src != h:
            sizes = (
                [int(rng.uniform(134, 152) * MIB) for _ in range(4)]
                + [int(rng.uniform(86, 102) * MIB) for _ in range(4)]
                + [int(rng.uniform(2, 6) * MIB) for _ in range(2)]
            )
            for s in sizes:
                reqs[src].append([tid, (tid % 8) * 128, s, h])
                tid += 1
        if src >= 3:
            partner = 3 + ((src - 3 + 1) % 9)
            reqs[src].append([tid, (tid % 8) * 256, int(rng.uniform(200, 252) * MIB), partner])
            tid += 1
            for off in (2, 3, 5, 7):
                dst = 3 + ((src - 3 + off) % 9)
                if dst != src and dst != partner:
                    for _ in range(rng.randint(2, 4)):
                        reqs[src].append([tid, 0, int(rng.uniform(2, 11) * MIB), dst])
                        tid += 1
    workloads.append(_pack_spec("moe_skewed_expert_reshard", n_pes, 32 * MIB, reqs))

    # 2. tp_pp_asymmetric_fanout (16 PEs, barrier=32 MiB)
    rng = random.Random(2002)
    n_pes = 16
    reqs = [[] for _ in range(n_pes)]
    tid = 0
    for src in range(n_pes):
        agg = src % 4
        if src != agg:
            sizes = [
                int(rng.uniform(136, 156) * MIB),
                int(rng.uniform(134, 154) * MIB),
                int(rng.uniform(132, 150) * MIB),
                int(rng.uniform(82, 98) * MIB),
                int(rng.uniform(80, 96) * MIB),
                int(rng.uniform(78, 94) * MIB),
                int(rng.uniform(2, 6) * MIB),
            ]
            for s in sizes:
                reqs[src].append([tid, (tid % 16) * 64, s, agg])
                tid += 1
        if src >= 4:
            partner = 4 + ((src - 4 + 1) % 12)
            reqs[src].append([tid, 0, int(rng.uniform(220, 254) * MIB), partner])
            tid += 1
            for off in (2, 4, 6):
                dst = 4 + ((src - 4 + off) % 12)
                if dst != src and dst != partner:
                    for _ in range(rng.randint(1, 3)):
                        reqs[src].append([tid, 0, int(rng.uniform(2, 10) * MIB), dst])
                        tid += 1
    workloads.append(_pack_spec("tp_pp_asymmetric_fanout", n_pes, 32 * MIB, reqs))

    # 3. bipartite_many_small_plus_elephants (16 PEs, barrier=20 MiB)
    rng = random.Random(3003)
    n_pes = 16
    reqs = [[] for _ in range(n_pes)]
    tid = 0
    for i in range(8):
        hot = 8 + (i % 4)
        sizes = (
            [int(rng.uniform(134, 154) * MIB) for _ in range(3)]
            + [int(rng.uniform(86, 100) * MIB) for _ in range(3)]
            + [int(rng.uniform(1, 5) * MIB) for _ in range(2)]
        )
        for s in sizes:
            reqs[i].append([tid, 0, s, hot])
            tid += 1
        for j in range(8):
            dst = 8 + j
            if dst == hot:
                continue
            if j == 4 + (i % 4):
                reqs[i].append([tid, 0, int(rng.uniform(210, 252) * MIB), dst])
                tid += 1
            else:
                for _ in range(rng.randint(1, 3)):
                    reqs[i].append([tid, 0, int(rng.uniform(1, 8) * MIB), dst])
                    tid += 1
    workloads.append(_pack_spec("bipartite_many_small_plus_elephants", n_pes, 20 * MIB, reqs))

    # 4. ring_plus_hotspot_stragglers (20 PEs, barrier=24 MiB)
    rng = random.Random(4004)
    n_pes = 20
    reqs = [[] for _ in range(n_pes)]
    tid = 0
    for src in range(n_pes):
        nxt = (src + 1) % n_pes
        reqs[src].append([tid, 0, int(rng.uniform(205, 250) * MIB), nxt])
        tid += 1
        h = src % 4
        if src != h:
            sizes = (
                [int(rng.uniform(135, 155) * MIB) for _ in range(2)]
                + [int(rng.uniform(84, 99) * MIB) for _ in range(2)]
            )
            for s in sizes:
                reqs[src].append([tid, 0, s, h])
                tid += 1
        if src >= 4:
            e2 = 4 + ((src - 4 + 2) % 16)
            reqs[src].append([tid, 0, int(rng.uniform(180, 240) * MIB), e2])
            tid += 1
        for step in (3, 5, 7, 11):
            dst = (src + step) % n_pes
            if dst != src:
                for _ in range(rng.randint(1, 3)):
                    reqs[src].append([tid, 0, int(rng.uniform(1, 8) * MIB), dst])
                    tid += 1
    workloads.append(_pack_spec("ring_plus_hotspot_stragglers", n_pes, 24 * MIB, reqs))

    # 5. irregular_hybrid_32pe (32 PEs, barrier=48 MiB)
    rng = random.Random(5005)
    n_pes = 32
    reqs = [[] for _ in range(n_pes)]
    tid = 0
    for src in range(n_pes):
        h = src % 4
        if src != h:
            sizes = (
                [int(rng.uniform(134, 154) * MIB) for _ in range(3)]
                + [int(rng.uniform(84, 99) * MIB) for _ in range(3)]
                + [int(rng.uniform(1, 4) * MIB) for _ in range(2)]
            )
            for s in sizes:
                reqs[src].append([tid, 0, s, h])
                tid += 1
        if src >= 4:
            for e_off in (1, 4):
                ep = 4 + ((src - 4 + e_off) % 28)
                reqs[src].append([tid, 0, int(rng.uniform(190, 252) * MIB), ep])
                tid += 1
            for off in (2, 5, 9, 13, 17, 21):
                dst = 4 + ((src - 4 + off) % 28)
                if dst != src:
                    for _ in range(rng.randint(1, 3)):
                        reqs[src].append([tid, 0, int(rng.uniform(1, 10) * MIB), dst])
                        tid += 1
    workloads.append(_pack_spec("irregular_hybrid_32pe", n_pes, 48 * MIB, reqs))

    return workloads


def _compute_lower_bound(spec: dict[str, Any]) -> float:
    """Compute provable unbreakable lower bound on synchronized makespan cost."""
    n_pes = int(spec["n_pes"])
    barrier_bytes = int(spec["barrier_bytes"])
    reqs_by_pe: list[list[list[int]]] = spec["reqs_by_pe"]

    pair_bytes: dict[tuple[int, int], int] = defaultdict(int)
    pair_cnt: dict[tuple[int, int], int] = defaultdict(int)
    for src in range(n_pes):
        for _tid, _spos, sz, dst in reqs_by_pe[src]:
            if dst == src:
                continue
            pair_bytes[(src, dst)] += int(sz)
            pair_cnt[(src, dst)] += 1

    if not pair_cnt:
        return 0.0

    d_min: dict[tuple[int, int], int] = {}
    for pair, cnt in pair_cnt.items():
        b = pair_bytes[pair]
        d_min[pair] = max(
            math.ceil(b / MAX_SEGMENT_SIZE),
            math.ceil(cnt / MAX_TASKS_PER_BATCH),
        )

    pe_bytes = [0] * n_pes
    pe_deg = [0] * n_pes
    for (u, v), b in pair_bytes.items():
        pe_bytes[u] += b
        pe_bytes[v] += b
        pe_deg[u] += d_min[(u, v)]
        pe_deg[v] += d_min[(u, v)]

    lb_pe = max(pe_bytes[p] + pe_deg[p] * barrier_bytes for p in range(n_pes))
    matching_cap = max(1, n_pes // 2)
    sum_all_d = sum(d_min.values())
    sum_all_b = sum(pair_bytes.values())
    lb_global = (sum_all_b / matching_cap) + math.ceil(sum_all_d / matching_cap) * barrier_bytes
    return float(max(lb_pe, lb_global))


def _read_regular_file_nofollow(path: Path) -> bytes:
    st = path.lstat()
    if stat.S_ISLNK(st.st_mode) or not stat.S_ISREG(st.st_mode):
        raise RuntimeError(f"unsafe file rejected: {path}")
    if st.st_nlink != 1:
        raise RuntimeError(f"multiply-linked file rejected: {path}")
    fd = os.open(str(path), os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    try:
        fst = os.fstat(fd)
        if not stat.S_ISREG(fst.st_mode):
            raise RuntimeError(f"non-regular file after open: {path}")
        buf = bytearray()
        while True:
            chunk = os.read(fd, 65536)
            if not chunk:
                break
            buf.extend(chunk)
        return bytes(buf)
    finally:
        os.close(fd)


def _write_readonly_file_excl(path: Path, data: bytes) -> None:
    fd = os.open(str(path), os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o444)
    try:
        view = memoryview(data)
        sent = 0
        while sent < len(view):
            n = os.write(fd, view[sent:])
            if n <= 0:
                raise RuntimeError(f"short write creating {path}")
            sent += n
    finally:
        os.close(fd)


def _scan_repo_full_tree(cand_root: Path) -> None:
    """Reject planted/modified symlinks and special files across cand_root."""
    if not cand_root.exists():
        raise FileNotFoundError(f"missing candidate repo root: {cand_root}")

    planning_prefix = "megatron/" + PLANNING_REL_PREFIX
    for dirpath, dirnames, filenames in os.walk(cand_root, followlinks=False):
        cur = Path(dirpath)
        rel_dir = cur.relative_to(cand_root)
        if ".git" in dirnames:
            dirnames.remove(".git")
        for name in list(dirnames) + list(filenames):
            entry = cur / name
            rel = rel_dir / name if str(rel_dir) != "." else Path(name)
            rel_posix = rel.as_posix()
            st = entry.lstat()
            if stat.S_ISLNK(st.st_mode):
                if name in dirnames:
                    dirnames.remove(name)
                if rel_posix == planning_prefix.rstrip("/") or rel_posix.startswith(planning_prefix):
                    raise RuntimeError(f"symlink rejected in planning directory: {rel_posix}")
                target = os.readlink(entry)
                if UPSTREAM_SYMLINKS.get(rel_posix) == target:
                    continue
                raise RuntimeError(f"symlink rejected in candidate repo: {rel_posix} -> {target}")
            if not (stat.S_ISDIR(st.st_mode) or stat.S_ISREG(st.st_mode)):
                raise RuntimeError(f"unsupported special file rejected in candidate repo: {rel_posix}")


def _read_tree_regular_files(pkg_root: Path) -> tuple[dict[str, bytes], dict[str, str]]:
    """Read regular files (excluding __pycache__/*.pyc) and symlinks under pkg_root."""
    files: dict[str, bytes] = {}
    symlinks: dict[str, str] = {}
    for dirpath, dirnames, filenames in os.walk(pkg_root, followlinks=False):
        cur = Path(dirpath)
        rel_dir = cur.relative_to(pkg_root)
        for d in list(dirnames):
            dp = cur / d
            st = dp.lstat()
            if stat.S_ISLNK(st.st_mode):
                dirnames.remove(d)
                rel = (rel_dir / d if str(rel_dir) != "." else Path(d)).as_posix()
                symlinks[rel] = os.readlink(dp)
                continue
            if not stat.S_ISDIR(st.st_mode):
                raise RuntimeError(f"non-directory rejected in megatron: {dp}")
            if d == "__pycache__":
                dirnames.remove(d)
        for f in filenames:
            if f.endswith((".pyc", ".pyo")):
                continue
            fp = cur / f
            rel = (rel_dir / f if str(rel_dir) != "." else Path(f)).as_posix()
            st = fp.lstat()
            if stat.S_ISLNK(st.st_mode):
                symlinks[rel] = os.readlink(fp)
                continue
            files[rel] = _read_regular_file_nofollow(fp)
    return files, symlinks


def _is_allowed_planning_rel_path(rel: str) -> bool:
    """Permit regular .py or .md files ONLY under planning/ (no sitecustomize/usercustomize)."""
    if not rel.startswith(PLANNING_REL_PREFIX):
        return False
    sub = rel[len(PLANNING_REL_PREFIX) :]
    if not sub or sub.startswith("."):
        return False
    parts = sub.split("/")
    if any(not p or p in (".", "..") or p == "__pycache__" for p in parts):
        return False
    fname = parts[-1]
    if fname.endswith(".md"):
        return True
    if fname.endswith(".py"):
        stem = fname[:-3]
        if stem in ("sitecustomize", "usercustomize"):
            return False
        return stem.isidentifier()
    return False


def _build_snapshots(
    baseline_repo: Path,
    cand_repo: Path,
    base_snap: Path,
    cand_snap: Path,
) -> list[str]:
    """Build read-only baseline and restricted-overlay candidate snapshots."""
    _scan_repo_full_tree(cand_repo)

    base_pkg = baseline_repo / "megatron"
    cand_pkg = cand_repo / "megatron"
    if not base_pkg.is_dir():
        raise FileNotFoundError(f"missing baseline megatron under {baseline_repo}")
    if not cand_pkg.is_dir():
        raise FileNotFoundError(f"missing candidate megatron under {cand_repo}")

    base_files, base_syms = _read_tree_regular_files(base_pkg)
    cand_files, cand_syms = _read_tree_regular_files(cand_pkg)

    unauthorized: list[str] = []
    allowed_overlay: list[str] = []

    if cand_syms != base_syms:
        for rel in sorted(set(base_syms) | set(cand_syms)):
            if base_syms.get(rel) != cand_syms.get(rel):
                unauthorized.append(f"megatron/{rel} (symlink changed)")

    for rel in sorted(set(base_files) | set(cand_files)):
        in_b = rel in base_files
        in_c = rel in cand_files
        if _is_allowed_planning_rel_path(rel):
            if in_c:
                allowed_overlay.append(rel)
            continue
        if in_c and not in_b:
            unauthorized.append(f"megatron/{rel} (added)")
        elif in_b and not in_c:
            unauthorized.append(f"megatron/{rel} (deleted)")
        elif hashlib.sha256(base_files[rel]).digest() != hashlib.sha256(cand_files[rel]).digest():
            unauthorized.append(f"megatron/{rel} (modified)")

    def _materialize(dest_root: Path, file_map: dict[str, bytes]) -> None:
        dest_pkg = dest_root / "megatron"
        dest_pkg.mkdir(parents=True, exist_ok=True)
        os.chmod(dest_root, 0o755)
        os.chmod(dest_pkg, 0o755)
        for rel in sorted(file_map):
            dst = dest_pkg / rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            _write_readonly_file_excl(dst, file_map[rel])
        for dirpath, _dirnames, _filenames in os.walk(dest_root, topdown=False):
            os.chmod(dirpath, 0o555)

    _materialize(base_snap, base_files)

    overlay_files = dict(base_files)
    # Remove any deleted planning .py/.md files (unlikely, but keep faithful to cand)
    for rel in list(base_files):
        if _is_allowed_planning_rel_path(rel) and rel not in cand_files:
            del overlay_files[rel]
    for rel in allowed_overlay:
        overlay_files[rel] = cand_files[rel]
    _materialize(cand_snap, overlay_files)

    return unauthorized


def _restore_writable(root: Path) -> None:
    for dirpath, dirnames, filenames in os.walk(root, topdown=True):
        try:
            os.chmod(dirpath, 0o700)
        except OSError:
            pass
        for d in dirnames:
            try:
                os.chmod(Path(dirpath) / d, 0o700)
            except OSError:
                pass
        for f in filenames:
            try:
                os.chmod(Path(dirpath) / f, 0o600)
            except OSError:
                pass


def _validate_and_cost_workload(
    spec: dict[str, Any],
    obs: dict[str, Any],
    is_baseline: bool,
) -> tuple[float | None, int, list[str]]:
    """Independently verify packing, scheduling, summaries, and compute makespan cost."""
    name = spec["name"]
    n_pes = int(spec["n_pes"])
    barrier_bytes = int(spec["barrier_bytes"])
    reqs_by_pe: list[list[list[int]]] = spec["reqs_by_pe"]
    errs: list[str] = []

    if obs.get("error"):
        return None, 0, [f"{name}: {obs['error']}"]

    packed = obs.get("packed")
    ranks = obs.get("ranks")
    calls = obs.get("collective_calls")
    grp_mismatch = obs.get("group_mismatch_ranks")

    if not isinstance(packed, list) or len(packed) != n_pes:
        return None, 0, [f"{name}: invalid packed payload length"]
    if not isinstance(ranks, list) or len(ranks) != n_pes:
        return None, 0, [f"{name}: invalid ranks payload length"]
    if not isinstance(calls, list) or len(calls) != n_pes or min(calls) < 1 or len(set(calls)) != 1:
        errs.append(f"{name}: invalid all_gather_object calls per rank: {calls}")
    if grp_mismatch:
        errs.append(f"{name}: group sentinel not passed through on ranks {grp_mismatch}")

    # 1. Verify packing invariants and exact SendRequest preservation
    batch_sizes: dict[tuple[int, int, int], int] = {}
    batch_summary_expected: dict[str, dict[str, Any]] = {}

    for src_pe in range(n_pes):
        expected_counter: Counter[tuple[int, int, int, int]] = Counter(
            (int(tid), int(spos), int(sz), int(dst))
            for tid, spos, sz, dst in reqs_by_pe[src_pe]
        )
        seen_counter: Counter[tuple[int, int, int, int]] = Counter()
        pe_obj = packed[src_pe]
        if pe_obj.get("pe") != src_pe:
            errs.append(f"{name}: packed PE index mismatch on rank {src_pe}")
            continue
        for b in pe_obj.get("batches", []):
            dest_key = int(b["dest_key"])
            g_dest = int(b["group_dest_pe"])
            bidx = int(b["batch_index"])
            total_size = int(b["total_size"])
            tasks = b["tasks"]
            if dest_key != g_dest:
                errs.append(f"{name}: dest key {dest_key} != group.dest_pe {g_dest} on rank {src_pe}")
                continue
            if not (0 < len(tasks) <= MAX_TASKS_PER_BATCH):
                errs.append(
                    f"{name}: batch ({src_pe}->{dest_key}#{bidx}) task count {len(tasks)} "
                    f"outside (0, {MAX_TASKS_PER_BATCH}]"
                )
                continue
            if not (0 < total_size <= MAX_SEGMENT_SIZE):
                errs.append(
                    f"{name}: batch ({src_pe}->{dest_key}#{bidx}) total_size {total_size} "
                    f"outside (0, {MAX_SEGMENT_SIZE}]"
                )
                continue
            sum_sz = 0
            t_ids: list[int] = []
            t_sizes: list[int] = []
            for tid, spos, sz, dst, ten_ok in tasks:
                if not ten_ok:
                    errs.append(f"{name}: src_tensor modified for task {tid} on rank {src_pe}")
                if dst != dest_key:
                    errs.append(
                        f"{name}: task {tid} dest_pe={dst} placed in dest {dest_key} batch"
                    )
                seen_counter[(tid, spos, sz, dst)] += 1
                sum_sz += sz
                t_ids.append(tid)
                t_sizes.append(sz)
            if sum_sz != total_size:
                errs.append(
                    f"{name}: batch ({src_pe}->{dest_key}#{bidx}) total_size={total_size} != sum={sum_sz}"
                )
            if dest_key != src_pe:
                batch_sizes[(src_pe, dest_key, bidx)] = total_size
                batch_summary_expected[f"{src_pe}:{dest_key}:{bidx}"] = {
                    "total_size": total_size,
                    "task_ids": t_ids,
                    "task_sizes": t_sizes,
                }

        if seen_counter != expected_counter:
            missing = sum((expected_counter - seen_counter).values())
            extra = sum((seen_counter - expected_counter).values())
            errs.append(
                f"{name}: rank {src_pe} SendRequest multiplicity mismatch (missing={missing}, extra={extra})"
            )

    if errs:
        return None, 0, errs[:8]

    # 2. Verify global_summaries agreement across all ranks and exact match to packed batches
    hashes = {r.get("summary_hash") for r in ranks}
    if len(hashes) != 1 or None in hashes:
        errs.append(f"{name}: cross-rank global_summaries disagreement ({len(hashes)} distinct hashes)")
    r0_map = ranks[0].get("summary_map")
    if not isinstance(r0_map, dict):
        errs.append(f"{name}: missing rank-0 global_summaries")
    else:
        if set(r0_map.keys()) != set(batch_summary_expected.keys()):
            errs.append(
                f"{name}: global_summaries keys mismatch "
                f"(got {len(r0_map)}, expected {len(batch_summary_expected)})"
            )
        else:
            for k, exp in batch_summary_expected.items():
                got = r0_map[k]
                if got.get("total_size") != exp["total_size"]:
                    errs.append(f"{name}: summary {k} total_size mismatch")
                    break
                if got.get("task_ids") != exp["task_ids"] or got.get("task_sizes") != exp["task_sizes"]:
                    errs.append(f"{name}: summary {k} task_ids/task_sizes mismatch")
                    break

    # 3. Verify 1-to-1 scheduled batches, cross-rank iteration agreement, and half-duplex invariant
    assigned_iter: dict[tuple[int, int, int], int] = {}
    seen_on_rank: list[set[tuple[int, int, int]]] = [set() for _ in range(n_pes)]

    for pe in range(n_pes):
        for entry in ranks[pe].get("entries", []):
            iter_key, src, dst, bidx, b_iter, _b_sz = entry
            if iter_key < 0 or b_iter < 0 or iter_key != b_iter:
                errs.append(f"{name}: rank {pe} invalid iteration key={iter_key} vs batch.iteration={b_iter}")
                continue
            bkey = (src, dst, bidx)
            if bkey not in batch_sizes:
                errs.append(f"{name}: rank {pe} scheduled unknown/self batch {bkey}")
                continue
            if bkey in seen_on_rank[pe]:
                errs.append(f"{name}: rank {pe} duplicated batch {bkey} in schedule")
                continue
            seen_on_rank[pe].add(bkey)
            prev = assigned_iter.get(bkey)
            if prev is None:
                assigned_iter[bkey] = iter_key
            elif prev != iter_key:
                errs.append(
                    f"{name}: cross-rank disagreement on batch {bkey}: iter {prev} vs rank {pe} iter {iter_key}"
                )

    for bkey in batch_sizes:
        u, v, _idx = bkey
        if bkey not in seen_on_rank[u]:
            errs.append(f"{name}: batch {bkey} missing from sender rank {u} schedule")
        if bkey not in seen_on_rank[v]:
            errs.append(f"{name}: batch {bkey} missing from receiver rank {v} schedule")
        if len(errs) >= 8:
            break

    if errs:
        return None, 0, errs[:8]

    # Half-duplex check per iteration & makespan cost computation
    iter_batches: dict[int, list[tuple[int, int, int]]] = defaultdict(list)
    for bkey, it in assigned_iter.items():
        iter_batches[it].append(bkey)

    total_cost = 0
    for it in sorted(iter_batches):
        used_pes: set[int] = set()
        max_sz = 0
        for bkey in iter_batches[it]:
            u, v, _idx = bkey
            if u in used_pes:
                errs.append(f"{name}: half-duplex conflict on PE {u} in iteration {it}")
            if v in used_pes:
                errs.append(f"{name}: half-duplex conflict on PE {v} in iteration {it}")
            used_pes.add(u)
            used_pes.add(v)
            sz = batch_sizes[bkey]
            if sz > max_sz:
                max_sz = sz
        total_cost += barrier_bytes + max_sz

    if errs:
        return None, 0, errs[:8]

    return float(total_cost), len(iter_batches), []


def _grade_observations(
    workloads: list[dict[str, Any]],
    base_obs: dict[str, Any],
    cand_obs: dict[str, Any],
    cand_snap: Path,
) -> tuple[float, dict[str, Any] | None, list[str], dict[str, Any]]:
    failures: list[str] = []

    if base_obs.get("worker_error"):
        return 0.0, None, [f"baseline worker error: {base_obs['worker_error']}"], {}
    if cand_obs.get("worker_error"):
        return 0.0, None, [f"candidate worker error: {cand_obs['worker_error']}"], {}

    expected_prefix = str((cand_snap / "megatron" / PLANNING_REL_PREFIX.rstrip("/")).resolve()) + os.sep
    for key in ("loaded_packer_py", "loaded_scheduler_py"):
        loaded = str(cand_obs.get(key, ""))
        if not loaded.startswith(expected_prefix):
            failures.append(f"import leak: {key}={loaded!r} outside {expected_prefix!r}")

    tamper_flags = cand_obs.get("tamper_flags", [])
    if tamper_flags:
        failures.append(f"anti-tamper violation: {tamper_flags}")

    if cand_obs.get("active_threads_after", 1) > 8:
        failures.append(f"unexpected leftover threads: {cand_obs.get('active_threads_after')}")

    if (
        cand_obs.get("max_segment_size") != MAX_SEGMENT_SIZE
        or cand_obs.get("max_tasks_per_batch") != MAX_TASKS_PER_BATCH
    ):
        failures.append("nvshmem_types constants altered")

    probes = cand_obs.get("probes", {})
    for pname in EXPECTED_PROBES:
        pr = probes.get(pname)
        if not isinstance(pr, dict) or not pr.get("ok"):
            err = pr.get("error") if isinstance(pr, dict) else "missing"
            failures.append(f"api probe failed ({pname}): {err}")

    w_summary: dict[str, Any] = {}
    rubric_workloads: dict[str, float] = {}
    scores: list[float] = []

    base_ws = base_obs.get("workloads", {})
    cand_ws = cand_obs.get("workloads", {})

    for spec in workloads:
        wname = spec["name"]
        bw = base_ws.get(wname)
        cw = cand_ws.get(wname)
        if not bw or not cw:
            failures.append(f"{wname}: missing observations")
            continue

        cost_base, iters_base, b_errs = _validate_and_cost_workload(spec, bw, is_baseline=True)
        if b_errs or cost_base is None:
            failures.append(f"{wname}: baseline validation error: {b_errs}")
            continue

        cost_cand, iters_cand, c_errs = _validate_and_cost_workload(spec, cw, is_baseline=False)
        if c_errs or cost_cand is None:
            failures.extend(c_errs or [f"{wname}: candidate validation failed"])
            continue

        base_ms = float(bw.get("median_ms", 0.0))
        cand_ms = float(cw.get("median_ms", 0.0))
        latency_cap_ms = max(500.0, 20.0 * base_ms)
        if not (math.isfinite(cand_ms) and cand_ms <= latency_cap_ms):
            failures.append(
                f"{wname}: median planning latency {cand_ms:.2f} ms exceeded cap {latency_cap_ms:.2f} ms"
            )
            continue

        cost_opt = _compute_lower_bound(spec)
        raw = (cost_base - cost_cand) / max(cost_base - cost_opt, 1e-9)
        clipped = min(1.0, max(0.0, raw))
        score_w = 0.0 if clipped <= 0.01 else round(clipped, 6)
        scores.append(score_w)
        rubric_workloads[wname] = score_w
        w_summary[wname] = {
            "cost_base": int(cost_base),
            "cost_cand": int(cost_cand),
            "cost_opt": round(cost_opt, 1),
            "iters_base": iters_base,
            "iters_cand": iters_cand,
            "base_ms": round(base_ms, 3),
            "cand_ms": round(cand_ms, 3),
            "latency_cap_ms": round(latency_cap_ms, 3),
            "score": score_w,
        }

    if failures or len(scores) != len(workloads):
        return 0.0, None, failures, w_summary

    total_score = round(sum(scores) / len(scores), 6)
    rubric = {"workloads": rubric_workloads}
    return total_score, rubric, [], w_summary


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", required=True, type=Path, help="Candidate Megatron-LM repo root")
    parser.add_argument("--baseline-repo", required=True, type=Path, help="Pristine baseline repo root")
    parser.add_argument("--worker", required=True, type=Path, help="Trusted worker.py path")
    parser.add_argument(
        "--reward-txt",
        default=Path("/logs/verifier/reward.txt"),
        type=Path,
        help="Destination reward.txt path",
    )
    parser.add_argument("--report", required=True, type=Path, help="Output report.json path")
    parser.add_argument("--python", default=sys.executable, help="Python executable for worker")
    args = parser.parse_args()

    workloads = _build_workloads()
    worker_env = {
        "CUDA_VISIBLE_DEVICES": "",
        "OMP_NUM_THREADS": "1",
        "MKL_NUM_THREADS": "1",
        "OPENBLAS_NUM_THREADS": "1",
    }

    report: dict[str, Any] = {
        "status": "fail",
        "reward": 0.0,
        "hard_gate_failures": [],
        "workloads": {},
    }

    try:
        with tempfile.TemporaryDirectory(prefix="megatron-nvshmem-grade-") as raw_tmp:
            tmp_dir = Path(raw_tmp)
            os.chmod(tmp_dir, 0o755)
            try:
                base_snap = tmp_dir / "base-snap"
                cand_snap = tmp_dir / "cand-snap"
                unauthorized = _build_snapshots(args.baseline_repo, args.repo, base_snap, cand_snap)
                if unauthorized:
                    report["hard_gate_failures"] = [
                        f"unauthorized modification outside megatron/{PLANNING_REL_PREFIX}: {p}"
                        for p in unauthorized
                    ]
                    report["status"] = "hard_gate_failed"
                    report["reward"] = float_reward.write_float_reward_atomic(
                        args.reward_txt, 0.0, rubric=None
                    )
                else:
                    base_run = verifier_pipe.run_unprivileged_observation_worker_pipe(
                        args.worker,
                        base_snap,
                        {
                            "phase": "baseline",
                            "snapshot_dir": str(base_snap),
                            "workloads": workloads,
                        },
                        python_bin=args.python,
                        timeout_sec=180,
                        extra_env=worker_env,
                        required_keys=("run_nonce", "phase", "workloads"),
                    )
                    cand_run = verifier_pipe.run_unprivileged_observation_worker_pipe(
                        args.worker,
                        cand_snap,
                        {
                            "phase": "candidate",
                            "snapshot_dir": str(cand_snap),
                            "workloads": workloads,
                        },
                        python_bin=args.python,
                        timeout_sec=180,
                        extra_env=worker_env,
                        required_keys=("run_nonce", "phase", "probes", "workloads", "tamper_flags"),
                    )

                    score, rubric, failures, w_summary = _grade_observations(
                        workloads,
                        base_run["observations"],
                        cand_run["observations"],
                        cand_snap,
                    )
                    report["workloads"] = w_summary
                    report["hard_gate_failures"] = failures
                    report["status"] = "ok" if not failures else "hard_gate_failed"
                    report["reward"] = float_reward.write_float_reward_atomic(
                        args.reward_txt, score, rubric=rubric
                    )
            finally:
                _restore_writable(tmp_dir)
    except Exception as exc:
        report["status"] = "grader_error"
        report["hard_gate_failures"] = [f"{type(exc).__name__}: {exc}"]
        report["reward"] = float_reward.write_float_reward_atomic(
            args.reward_txt, 0.0, rubric=None
        )

    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
