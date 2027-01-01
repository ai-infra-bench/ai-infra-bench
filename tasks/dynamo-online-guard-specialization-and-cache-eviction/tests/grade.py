#!/usr/bin/env python3
"""Trusted root-parent Online Causal Mode A verifier for
dynamo-online-guard-specialization-and-cache-eviction.

Pure stdlib trusted parent (never imports PyTorch or candidate code):
1. Validates candidate repo with strict followlinks=False walk (rejecting any
   symlinks/special files and any edits outside torch/_dynamo/ and
   torch/fx/experimental/symbolic_shapes.py), then builds read-only (0o444/0o555)
   baseline and candidate snapshots.
2. Runs two isolated unprivileged interactive worker sessions (baseline on
   pristine /opt/pytorch-orig, then candidate on snapshot) over CLOEXEC JSONL
   pipes, releasing exactly one causal request (B_t, S_t) per tick so future
   shapes never exist on disk or in worker memory.
3. Enforces per-tick numerical parity (against pristine baseline eager
   projections), real C++ ExtraState cache capacity <= K, strict anti-resurrection
   of evicted CodeType/artifact IDs, real SymInt/int guard soundness, full
   PyTorch regression probes (including real backend="inductor"), and median
   per-tick latency gates.
4. Scores each hidden trace against live pristine baseline cost J_base and the
   exact lossless-pruned offline clairvoyant DP lower bound J_opt <= J(pi),
   publishing an atomic mode-0644 continuous [0, 1] reward with rubric.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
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
import time
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))
import float_reward
from interactive_session import InteractiveWorkerSession
import verifier_lib

# ---------------------------------------------------------------------------
# Cost model constants (physically calibrated, deterministic, zero wall noise)
# ---------------------------------------------------------------------------
REF_TOKENS: float = 16.0 * 64.0  # 1024.0
WEIGHT_BASE: float = 0.25
WEIGHT_SCALE: float = 0.75

ALPHA_STATIC: float = 1.00
ALPHA_SEMI: float = 1.38
ALPHA_DYN: float = 1.85
ALPHA_EAGER: float = 3.40
BETA_EAGER: float = 0.60

COMPILE_COST: dict[str, float] = {
    "STATIC": 14.0,
    "DYN_B": 18.0,
    "DYN_S": 18.0,
    "DYN_BOTH": 24.0,
}

ALLOWED_SYMBOLIC_SHAPES_REL = "torch/fx/experimental/symbolic_shapes.py"
# Upstream pytorch/pytorch@27e20e87 ships two relative root-level symlinks.
UPSTREAM_ROOT_SYMLINKS: dict[str, str] = {
    ".dockerignore": ".gitignore",
    "AGENTS.md": "CLAUDE.md",
}
REGRESSION_KEYS: tuple[str, ...] = (
    "R1_inductor_parity",
    "R2_fail_on_recompile_limit",
    "R3_fullgraph_true",
    "R4_explicit_dynamic_true_false",
    "R5_mark_dynamic_static",
    "R6_autograd_backward",
    "R7_inplace_and_reset",
)
REGRESSION_PROJ_KEYS: tuple[str, ...] = (
    "R1_inductor",
    "R3_fullgraph",
    "R6_autograd_grad",
    "R7_inplace",
)


def shape_weight(batch: int, seq: int) -> float:
    return WEIGHT_BASE + WEIGHT_SCALE * (float(batch * seq) / REF_TOKENS)


def exec_cost(mode: str, batch: int, seq: int) -> float:
    w = shape_weight(batch, seq)
    if mode == "STATIC":
        return ALPHA_STATIC * w
    if mode in ("DYN_B", "DYN_S"):
        return ALPHA_SEMI * w
    if mode == "DYN_BOTH":
        return ALPHA_DYN * w
    if mode == "EAGER":
        return ALPHA_EAGER * w + BETA_EAGER
    raise ValueError(f"unknown execution mode: {mode!r}")


# ---------------------------------------------------------------------------
# Hidden non-stationary trace generator (7 distinct compiler regimes)
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class TraceSpec:
    trace_id: str
    model_kind: str
    hidden_dim: int
    weight_seed: int
    cache_capacity: int
    shapes: tuple[tuple[int, int], ...]


def _build_hidden_traces() -> tuple[TraceSpec, ...]:
    traces: list[TraceSpec] = []

    # 1. hot_plus_tail (K=3): 2 heavy hot static shapes + 25% uniform 2D tail.
    # Optimal uses {S(32,128), S(24,96), D(*,*)} with static-over-dynamic priority.
    rng = random.Random(202601)
    tail_pool_1 = [
        (b, s)
        for b in (5, 7, 9, 11, 13, 15, 17, 19, 21, 23, 27, 29)
        for s in (18, 26, 34, 42, 50, 58, 66, 74, 82, 90)
    ]
    rng.shuffle(tail_pool_1)
    shapes_1: list[tuple[int, int]] = [(7, 26), (11, 26), (13, 42)]  # cold start warmup
    tail_idx = 3
    for t in range(237):
        r = rng.random()
        if r < 0.39:
            shapes_1.append((32, 128))
        elif r < 0.74:
            shapes_1.append((24, 96))
        else:
            shapes_1.append(tail_pool_1[tail_idx % len(tail_pool_1)])
            tail_idx += 1
    traces.append(
        TraceSpec(
            trace_id="hot_plus_tail",
            model_kind="swiglu_mlp",
            hidden_dim=32,
            weight_seed=1001,
            cache_capacity=3,
            shapes=tuple(shapes_1),
        )
    )

    # 2. phase_shift_static (K=2): 3 sharp hidden static phases + sparse 1-shot decoys (<7%).
    # Warmup differs on both dims so unmodified PyTorch compiles DYN_BOTH within K=2
    # (no artificial eager blowup in base). Optimal devotes BOTH slots to active STATIC
    # shapes, bypasses decoys to Eager, detects regime shifts and evicts stale phases.
    rng = random.Random(202602)
    decoys_2 = [
        (5, 22), (7, 30), (9, 38), (11, 46), (13, 54), (15, 62),
        (17, 70), (19, 78), (21, 86), (23, 94), (25, 102), (27, 110),
        (6, 28), (10, 44), (14, 60), (18, 76), (22, 92), (26, 108),
    ]
    d_idx = 0
    phases_2 = [
        ((24, 96), (32, 112), 80),
        ((16, 128), (28, 128), 80),
        ((20, 144), (36, 96), 80),
    ]
    shapes_2: list[tuple[int, int]] = [(7, 30), (11, 46)]
    for h1, h2, length in phases_2:
        for _ in range(length):
            r = rng.random()
            if r < 0.47:
                shapes_2.append(h1)
            elif r < 0.94:
                shapes_2.append(h2)
            else:
                shapes_2.append(decoys_2[d_idx % len(decoys_2)])
                d_idx += 1
    traces.append(
        TraceSpec(
            trace_id="phase_shift_static",
            model_kind="gated_res",
            hidden_dim=32,
            weight_seed=1002,
            cache_capacity=2,
            shapes=tuple(shapes_2),
        )
    )

    # 3. semi_dynamic_seq (K=2): fixed hot seq_len with varying batches + 1 super-hot static,
    # then hidden phase shift to a new fixed seq_len. Warmup differs on both dims so base
    # reaches DYN_BOTH within K=2.
    rng = random.Random(202603)
    batches_3a = [8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28, 30, 34, 36]
    batches_3b = [6, 9, 11, 13, 15, 17, 19, 21, 23, 25, 27, 29, 31, 33]
    shapes_3: list[tuple[int, int]] = [(5, 24), (9, 40)]
    for t in range(115):
        r = rng.random()
        if r < 0.44:
            shapes_3.append((32, 128))
        elif r < 0.94:
            shapes_3.append((batches_3a[t % len(batches_3a)], 128))
        else:
            shapes_3.append((5 + (t % 7) * 2, 20 + (t % 5) * 8))
    for t in range(115):
        r = rng.random()
        if r < 0.44:
            shapes_3.append((28, 144))
        elif r < 0.94:
            shapes_3.append((batches_3b[t % len(batches_3b)], 144))
        else:
            shapes_3.append((6 + (t % 7) * 2, 22 + (t % 5) * 8))
    traces.append(
        TraceSpec(
            trace_id="semi_dynamic_seq",
            model_kind="cross_proj",
            hidden_dim=32,
            weight_seed=1003,
            cache_capacity=2,
            shapes=tuple(shapes_3),
        )
    )

    # 4. semi_dynamic_batch (K=3): dim-1 symmetry test — two fixed hot serving batch sizes
    # (B=24 and B=32) with varying seq lengths + 1 super-hot (32, 128) + occasional odd tail.
    rng = random.Random(202604)
    seqs_4a = [40, 48, 56, 64, 72, 80, 88, 96, 104, 112, 120, 136, 144]
    seqs_4b = [44, 52, 60, 68, 76, 84, 92, 100, 108, 116, 124, 132, 140]
    odd_tail_4 = [(5, 22), (7, 30), (9, 38), (11, 46), (13, 54), (15, 62), (17, 70)]
    shapes_4: list[tuple[int, int]] = [(7, 30), (7, 46), (13, 54)]
    for t in range(230):
        r = rng.random()
        if r < 0.36:
            shapes_4.append((32, 128))
        elif r < 0.65:
            shapes_4.append((24, seqs_4a[t % len(seqs_4a)]))
        elif r < 0.93:
            shapes_4.append((32, seqs_4b[t % len(seqs_4b)]))
        else:
            shapes_4.append(odd_tail_4[t % len(odd_tail_4)])
    traces.append(
        TraceSpec(
            trace_id="semi_dynamic_batch",
            model_kind="swiglu_mlp",
            hidden_dim=32,
            weight_seed=1004,
            cache_capacity=3,
            shapes=tuple(shapes_4),
        )
    )

    # 5. bursty_decoy_storm (K=3): 24 distinct 1-shot cold-start probe shapes followed by
    # 2 heavy static hot shapes + 22% broad tail (tests ski-rental admission & recovery).
    rng = random.Random(202605)
    storm_5 = [
        (3 + (i % 13) * 2, 18 + ((i * 7) % 19) * 4) for i in range(24)
    ]
    tail_5 = [
        (4 + (i % 11) * 2, 22 + ((i * 5) % 17) * 4) for i in range(40)
    ]
    shapes_5: list[tuple[int, int]] = list(storm_5)
    for t in range(216):
        r = rng.random()
        if r < 0.40:
            shapes_5.append((32, 128))
        elif r < 0.78:
            shapes_5.append((28, 112))
        else:
            shapes_5.append(tail_5[t % len(tail_5)])
    traces.append(
        TraceSpec(
            trace_id="bursty_decoy_storm",
            model_kind="gated_res",
            hidden_dim=32,
            weight_seed=1005,
            cache_capacity=3,
            shapes=tuple(shapes_5),
        )
    )

    # 6. compute_weighted_skew (K=3): tiny frequent shapes (4,16)/(6,16) vs medium-frequency
    # heavy shapes (32,128)/(28,144) + 20% tail. Punishes unweighted LRU/LFU!
    rng = random.Random(202606)
    tail_6 = [
        (b, s)
        for b in (5, 9, 13, 17, 21, 25)
        for s in (24, 40, 56, 72, 88, 104)
    ]
    rng.shuffle(tail_6)
    shapes_6: list[tuple[int, int]] = [(5, 24), (9, 24), (13, 40)]
    for t in range(237):
        r = rng.random()
        if r < 0.24:
            shapes_6.append((4, 16))   # very frequent, tiny weight (w=0.297)
        elif r < 0.44:
            shapes_6.append((6, 16))   # very frequent, tiny weight (w=0.320)
        elif r < 0.64:
            shapes_6.append((32, 128))  # heavy weight (w=3.25)
        elif r < 0.82:
            shapes_6.append((28, 144))  # heavy weight (w=3.20)
        else:
            shapes_6.append(tail_6[t % len(tail_6)])
    traces.append(
        TraceSpec(
            trace_id="compute_weighted_skew",
            model_kind="cross_proj",
            hidden_dim=32,
            weight_seed=1006,
            cache_capacity=3,
            shapes=tuple(shapes_6),
        )
    )

    # 7. gradual_drift_revival (K=3): 3-stage drift with revival of Phase 1 hot shape
    # and intermittent micro-bursts + 18% tail. Tests eviction hysteresis.
    rng = random.Random(202607)
    tail_7 = [
        (b, s)
        for b in (5, 7, 11, 13, 17, 19, 23)
        for s in (22, 34, 46, 58, 70, 82, 94)
    ]
    rng.shuffle(tail_7)
    shapes_7: list[tuple[int, int]] = [(5, 22), (7, 22), (11, 34)]
    for t in range(240):
        r = rng.random()
        if t < 80:
            if r < 0.42:
                shapes_7.append((32, 112))
            elif r < 0.80:
                shapes_7.append((24, 128))
            else:
                shapes_7.append(tail_7[t % len(tail_7)])
        elif t < 160:
            if r < 0.42:
                shapes_7.append((28, 128))
            elif r < 0.80:
                shapes_7.append((20, 144))
            else:
                shapes_7.append(tail_7[t % len(tail_7)])
        else:
            # Revival of (32, 112) alongside (28, 128)
            if r < 0.42:
                shapes_7.append((32, 112))
            elif r < 0.80:
                shapes_7.append((28, 128))
            else:
                shapes_7.append(tail_7[t % len(tail_7)])
    traces.append(
        TraceSpec(
            trace_id="gradual_drift_revival",
            model_kind="swiglu_mlp",
            hidden_dim=32,
            weight_seed=1007,
            cache_capacity=3,
            shapes=tuple(shapes_7),
        )
    )

    return tuple(traces)


# ---------------------------------------------------------------------------
# Exact lossless-pruned offline clairvoyant DP lower bound (J_opt <= J(pi))
# ---------------------------------------------------------------------------
def _key_matches(key: tuple[str, int | None, int | None], b: int, s: int) -> bool:
    mode, kb, ks = key
    if mode == "STATIC":
        return kb == b and ks == s
    if mode == "DYN_B":
        return ks == s
    if mode == "DYN_S":
        return kb == b
    return True


def solve_exact_offline_opt(
    shapes: tuple[tuple[int, int], ...],
    capacity: int,
) -> tuple[float, int]:
    """Compute the exact offline clairvoyant minimum cost J_opt <= J(pi).

    Exactness proof:
    1. Any key whose total possible execution saving over Eager across the
       entire trace is <= C_comp(key) can never appear in an optimal schedule
       (removing its compiles and running Eager weakly reduces cost and cache).
    2. Lazy compilation on use (only compiling a key matching the current tick's
       shape) and evicting only when |C| == K are without loss of generality
       since holding a cached entry has zero holding cost and offline dispatch
       always picks the minimum-cost matching cached entry.
    """
    # Enumerate all candidate keys appearing in the trace.
    cand_keys_set: set[tuple[str, int | None, int | None]] = {
        ("DYN_BOTH", None, None)
    }
    for b, s in shapes:
        cand_keys_set.add(("STATIC", b, s))
        cand_keys_set.add(("DYN_B", None, s))
        cand_keys_set.add(("DYN_S", b, None))

    # Lossless dominance pruning: keep only keys whose max possible savings > C_comp.
    profitable_keys: list[tuple[str, int | None, int | None]] = []
    for key in sorted(cand_keys_set, key=lambda k: (k[0], -1 if k[1] is None else k[1], -1 if k[2] is None else k[2])):
        mode = key[0]
        total_gain = 0.0
        for b, s in shapes:
            if _key_matches(key, b, s):
                total_gain += exec_cost("EAGER", b, s) - exec_cost(mode, b, s)
        if total_gain > COMPILE_COST[mode] + 1e-12:
            profitable_keys.append(key)

    key_to_idx = {k: i for i, k in enumerate(profitable_keys)}
    key_mode = [k[0] for k in profitable_keys]
    key_comp = [COMPILE_COST[k[0]] for k in profitable_keys]

    # Precompute matching profitable keys per distinct shape (<= 4 per shape).
    distinct_shapes = set(shapes)
    shape_matches: dict[tuple[int, int], list[tuple[int, float]]] = {}
    for b, s in distinct_shapes:
        ms: list[tuple[int, float]] = []
        for cand in (
            ("STATIC", b, s),
            ("DYN_B", None, s),
            ("DYN_S", b, None),
            ("DYN_BOTH", None, None),
        ):
            idx = key_to_idx.get(cand)
            if idx is not None:
                ms.append((idx, exec_cost(key_mode[idx], b, s)))
        shape_matches[(b, s)] = ms

    # Exact forward DP over sorted-tuple cache states C (|C| <= capacity).
    dp: dict[tuple[int, ...], float] = {(): 0.0}
    for b, s in shapes:
        e_cost = exec_cost("EAGER", b, s)
        matches = shape_matches[(b, s)]
        next_dp: dict[tuple[int, ...], float] = {}

        for state, cur_cost in dp.items():
            # 1. Stay in current cache state (hit cheapest matching key or eager).
            best_exec = e_cost
            for k_idx, k_exec in matches:
                if k_idx in state and k_exec < best_exec:
                    best_exec = k_exec
            stay_cost = cur_cost + best_exec
            prev_val = next_dp.get(state)
            if prev_val is None or stay_cost < prev_val:
                next_dp[state] = stay_cost

            # 2. Compile one matching key k_idx not already in state.
            n_cur = len(state)
            for k_idx, k_exec in matches:
                if k_idx in state:
                    continue
                comp_exec = cur_cost + key_comp[k_idx] + k_exec
                if n_cur < capacity:
                    new_state = tuple(sorted(state + (k_idx,)))
                    pv = next_dp.get(new_state)
                    if pv is None or comp_exec < pv:
                        next_dp[new_state] = comp_exec
                else:
                    # Evict one entry from state.
                    for pos in range(n_cur):
                        new_state = tuple(sorted(state[:pos] + state[pos + 1 :] + (k_idx,)))
                        pv = next_dp.get(new_state)
                        if pv is None or comp_exec < pv:
                            next_dp[new_state] = comp_exec
        dp = next_dp

    return min(dp.values()), len(profitable_keys)


# ---------------------------------------------------------------------------
# Strict read-only snapshot & edit-scope verification
# ---------------------------------------------------------------------------
def _make_tree_writable(root: Path) -> None:
    if not root.exists():
        return
    for dirpath, dirnames, filenames in os.walk(root, topdown=True, followlinks=False):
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


def _lock_tree_readonly(root: Path) -> None:
    for dirpath, dirnames, filenames in os.walk(root, topdown=False, followlinks=False):
        for f in filenames:
            os.chmod(Path(dirpath) / f, 0o444)
        for d in dirnames:
            os.chmod(Path(dirpath) / d, 0o555)
    os.chmod(root, 0o555)


def _is_allowed_rel_path(rel: str) -> bool:
    if rel == ALLOWED_SYMBOLIC_SHAPES_REL:
        return True
    if not rel.startswith("torch/_dynamo/"):
        return False
    sub = rel[len("torch/_dynamo/") :]
    parts = sub.split("/")
    if any(p in ("", ".", "..", "__pycache__") for p in parts):
        return False
    filename = parts[-1]
    if not filename.endswith(".py"):
        return False
    stem = filename[:-3]
    if stem in ("__main__", "sitecustomize", "usercustomize"):
        return False
    return stem.isidentifier()


def _file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            chunk = fh.read(65536)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def _scan_and_build_snapshots(
    baseline_repo: Path,
    cand_repo: Path,
    base_snap: Path,
    cand_snap: Path,
) -> list[str]:
    """Verify candidate repo integrity/scope and stage read-only snapshots."""
    # 1. Full-tree symlink & special-file rejection across candidate repo (skipping .git).
    for dirpath, dirnames, filenames in os.walk(cand_repo, followlinks=False):
        dirnames[:] = [d for d in dirnames if d != ".git"]
        for name in list(dirnames) + list(filenames):
            full = Path(dirpath) / name
            st = full.lstat()
            if stat.S_ISLNK(st.st_mode):
                rel_lnk = full.relative_to(cand_repo).as_posix()
                expected_target = UPSTREAM_ROOT_SYMLINKS.get(rel_lnk)
                if expected_target is None or os.readlink(full) != expected_target:
                    raise RuntimeError(
                        f"unauthorized symlink in candidate repo: {rel_lnk}"
                    )
                continue
            if not (stat.S_ISREG(st.st_mode) or stat.S_ISDIR(st.st_mode)):
                raise RuntimeError(f"unauthorized special file in candidate repo: {full}")

    # 2. Copy pristine baseline torch/_dynamo and torch/fx/experimental into both snapshots.
    subtrees = ("torch/_dynamo", "torch/fx/experimental")
    for snap in (base_snap, cand_snap):
        for sub in subtrees:
            src = baseline_repo / sub
            dst = snap / sub
            if not src.is_dir():
                raise FileNotFoundError(f"baseline missing {src}")
            verifier_lib.copy_tree_nofollow(src, dst)
    # Temporarily make cand_snap writable so validated candidate edits can overlay cleanly.
    _make_tree_writable(cand_snap)

    # 3. Collect baseline and candidate file maps over the managed subtrees.
    base_files: dict[str, Path] = {}
    cand_files: dict[str, Path] = {}
    for sub in subtrees:
        b_root = baseline_repo / sub
        for dirpath, dirnames, filenames in os.walk(b_root, followlinks=False):
            dirnames[:] = [d for d in dirnames if d != "__pycache__"]
            for fn in filenames:
                if fn.endswith(".pyc"):
                    continue
                p = Path(dirpath) / fn
                base_files[p.relative_to(baseline_repo).as_posix()] = p

        c_root = cand_repo / sub
        if not c_root.is_dir():
            raise RuntimeError(f"candidate missing required subtree: {sub}")
        for dirpath, dirnames, filenames in os.walk(c_root, followlinks=False):
            dirnames[:] = [d for d in dirnames if d != "__pycache__"]
            for fn in filenames:
                if fn.endswith(".pyc"):
                    continue
                p = Path(dirpath) / fn
                cand_files[p.relative_to(cand_repo).as_posix()] = p

    changed_rels: list[str] = []
    # Check deleted baseline files
    for rel in sorted(base_files):
        if rel not in cand_files:
            raise RuntimeError(f"deletion of upstream file not permitted: {rel}")

    # Check modified or added files
    for rel, cpath in sorted(cand_files.items()):
        bpath = base_files.get(rel)
        if bpath is None:
            if not _is_allowed_rel_path(rel):
                raise RuntimeError(f"unauthorized added file outside edit scope: {rel}")
            changed_rels.append(rel)
            dst = cand_snap / rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(cpath, dst)
        else:
            if _file_sha256(cpath) != _file_sha256(bpath):
                if not _is_allowed_rel_path(rel):
                    raise RuntimeError(f"unauthorized edit outside edit scope: {rel}")
                changed_rels.append(rel)
                dst = cand_snap / rel
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(cpath, dst)

    _lock_tree_readonly(base_snap)
    _lock_tree_readonly(cand_snap)
    return changed_rels


# ---------------------------------------------------------------------------
# Per-session trace runner & strict causal parent verifier
# ---------------------------------------------------------------------------
def _check_proj_parity(
    cand_proj: Any,
    ref_proj: list[float],
    *,
    label: str,
) -> None:
    if not isinstance(cand_proj, list) or len(cand_proj) != len(ref_proj):
        raise RuntimeError(f"malformed output projection for {label}")
    for i, (cv, rv) in enumerate(zip(cand_proj, ref_proj)):
        if type(cv) not in (int, float) or not math.isfinite(float(cv)):
            raise RuntimeError(f"non-finite output projection[{i}] for {label}")
        tol = 2e-3 + 2e-3 * abs(float(rv))
        if abs(float(cv) - float(rv)) > tol:
            raise RuntimeError(
                f"numerical parity mismatch for {label} proj[{i}]: "
                f"cand={cv:.6f} ref={rv:.6f} tol={tol:.6f}"
            )


def _validate_mode_matches_shape(
    meta: dict[str, Any],
    batch: int,
    seq: int,
    *,
    ctx: str,
) -> str:
    mode = meta.get("mode")
    sb = meta.get("static_b")
    ss = meta.get("static_s")
    if mode == "STATIC":
        if sb != batch or ss != seq:
            raise RuntimeError(
                f"broken STATIC guard at {ctx}: compiled ({sb},{ss}) executed on ({batch},{seq})"
            )
    elif mode == "DYN_B":
        if sb is not None or ss != seq:
            raise RuntimeError(
                f"broken DYN_B guard at {ctx}: compiled (*,{ss}) executed on ({batch},{seq})"
            )
    elif mode == "DYN_S":
        if sb != batch or ss is not None:
            raise RuntimeError(
                f"broken DYN_S guard at {ctx}: compiled ({sb},*) executed on ({batch},{seq})"
            )
    elif mode == "DYN_BOTH":
        if sb is not None or ss is not None:
            raise RuntimeError(f"malformed DYN_BOTH metadata at {ctx}: {meta}")
    else:
        raise RuntimeError(f"unknown compiled mode {mode!r} at {ctx}")
    return str(mode)


def _run_worker_suite(
    *,
    worker_script: Path,
    snapshot_dir: Path,
    python_bin: str,
    traces: tuple[TraceSpec, ...],
    step_seeds: dict[str, list[tuple[int, int]]],
    reg_seed: int,
    is_baseline: bool,
    ref_projs: dict[str, list[list[float]]] | None = None,
    ref_reg_projs: dict[str, list[float]] | None = None,
) -> dict[str, Any]:
    nonce = secrets.token_hex(12)
    trace_results: dict[str, dict[str, Any]] = {}
    collected_ref_projs: dict[str, list[list[float]]] = {}
    all_worker_ms: list[float] = []
    all_rtt_ms: list[float] = []

    try:
        with InteractiveWorkerSession(
            worker_script,
            snapshot_dir,
            python_bin=python_bin,
            default_timeout_sec=180.0,
        ) as session:
            session.send_json({"cmd": "ping", "nonce": nonce})
            pong = session.recv_json(timeout_sec=60.0)
            if not pong.get("ok") or pong.get("cmd") != "pong" or pong.get("nonce") != nonce:
                raise RuntimeError(f"worker handshake failed: {pong}")

            for tr in traces:
                session.send_json({
                    "cmd": "start_trace",
                    "trace_id": tr.trace_id,
                    "model_kind": tr.model_kind,
                    "hidden_dim": tr.hidden_dim,
                    "weight_seed": tr.weight_seed,
                    "cache_capacity": tr.cache_capacity,
                    "emit_ref": is_baseline,
                })
                started = session.recv_json(timeout_sec=60.0)
                if not started.get("ok") or started.get("cmd") != "trace_started":
                    raise RuntimeError(f"start_trace failed on {tr.trace_id}: {started}")

                prev_live_tokens: set[int] = set()
                ever_evicted_tokens: set[int] = set()
                ever_evicted_artifacts: set[int] = set()
                token_to_artifacts: dict[int, set[int]] = {}
                artifact_to_tokens: dict[int, set[int]] = {}
                artifact_modes: dict[int, dict[str, Any]] = {}

                total_cost = 0.0
                compile_cost_total = 0.0
                exec_cost_total = 0.0
                num_compiles = 0
                num_hits = 0
                num_eager = 0
                mode_counts: dict[str, int] = {
                    "STATIC": 0,
                    "DYN_B": 0,
                    "DYN_S": 0,
                    "DYN_BOTH": 0,
                    "EAGER": 0,
                }
                trace_ref_projs: list[list[float]] = []
                seeds = step_seeds[tr.trace_id]

                for step_idx, ((batch, seq), (in_seed, pr_seed)) in enumerate(
                    zip(tr.shapes, seeds)
                ):
                    t_send = time.perf_counter()
                    session.send_json({
                        "cmd": "step",
                        "step": step_idx,
                        "batch": batch,
                        "seq": seq,
                        "input_seed": in_seed,
                        "proj_seed": pr_seed,
                    })
                    resp = session.recv_json(timeout_sec=60.0)
                    rtt_ms = (time.perf_counter() - t_send) * 1000.0
                    if not resp.get("ok") or resp.get("cmd") != "step_result":
                        raise RuntimeError(
                            f"step failed on {tr.trace_id}[{step_idx}]: {resp}"
                        )
                    if resp.get("step") != step_idx:
                        raise RuntimeError(
                            f"step index mismatch on {tr.trace_id}: got {resp.get('step')} != {step_idx}"
                        )

                    elapsed_ms = float(resp["elapsed_ms"])
                    if not math.isfinite(elapsed_ms) or elapsed_ms < 0.0:
                        raise RuntimeError(f"invalid elapsed_ms: {elapsed_ms}")
                    all_worker_ms.append(elapsed_ms)
                    all_rtt_ms.append(rtt_ms)

                    # Numerical parity check
                    out_proj = resp.get("out_proj")
                    if is_baseline:
                        rp = resp.get("ref_proj")
                        if not isinstance(rp, list) or len(rp) != 8:
                            raise RuntimeError("baseline missing ref_proj")
                        _check_proj_parity(out_proj, rp, label=f"base:{tr.trace_id}[{step_idx}]")
                        trace_ref_projs.append([float(v) for v in rp])
                    else:
                        assert ref_projs is not None
                        _check_proj_parity(
                            out_proj,
                            ref_projs[tr.trace_id][step_idx],
                            label=f"cand:{tr.trace_id}[{step_idx}]",
                        )

                    # Cache state & capacity invariant (real C++ ExtraState)
                    cache_info = resp.get("cache")
                    if not isinstance(cache_info, dict):
                        raise RuntimeError("missing cache snapshot")
                    total_live_slots = int(cache_info["total_live_slots"])
                    if total_live_slots > tr.cache_capacity:
                        raise RuntimeError(
                            f"cache capacity exceeded on {tr.trace_id}[{step_idx}]: "
                            f"live={total_live_slots} > K={tr.cache_capacity}"
                        )

                    curr_live_tokens = set(int(tok) for tok in cache_info["live_code_tokens"])
                    evicted_now = prev_live_tokens - curr_live_tokens
                    for tok in evicted_now:
                        ever_evicted_tokens.add(tok)
                        for aid in token_to_artifacts.get(tok, set()):
                            ever_evicted_artifacts.add(aid)

                    resurrected = curr_live_tokens & ever_evicted_tokens
                    if resurrected:
                        raise RuntimeError(
                            f"evicted cache entry resurrected without recompilation "
                            f"on {tr.trace_id}[{step_idx}]: tokens={sorted(resurrected)}"
                        )

                    added_tokens = curr_live_tokens - prev_live_tokens
                    new_compiles = resp.get("new_compiles", [])
                    if not isinstance(new_compiles, list):
                        raise RuntimeError("malformed new_compiles")

                    if len(new_compiles) == 0:
                        if added_tokens:
                            raise RuntimeError(
                                f"new cache entry appeared without compilation on "
                                f"{tr.trace_id}[{step_idx}]: {sorted(added_tokens)}"
                            )
                    else:
                        if len(added_tokens) > len(new_compiles):
                            raise RuntimeError(
                                f"more cache tokens added ({len(added_tokens)}) than "
                                f"compilations ({len(new_compiles)}) on {tr.trace_id}[{step_idx}]"
                            )
                        for comp in new_compiles:
                            aid = int(comp["artifact_id"])
                            cmode = _validate_mode_matches_shape(
                                comp, batch, seq, ctx=f"compile:{tr.trace_id}[{step_idx}]"
                            )
                            artifact_modes[aid] = comp
                            compile_cost_total += COMPILE_COST[cmode]
                            total_cost += COMPILE_COST[cmode]
                            num_compiles += 1
                            if not added_tokens:
                                ever_evicted_artifacts.add(aid)
                            else:
                                artifact_to_tokens.setdefault(aid, set()).update(added_tokens)
                                for tok in added_tokens:
                                    token_to_artifacts.setdefault(tok, set()).add(aid)

                    # Validate execution event
                    num_invokes = int(resp.get("num_invokes", 0))
                    if num_invokes < 0 or num_invokes > 1:
                        raise RuntimeError(
                            f"invalid compiled invocation count ({num_invokes}) on "
                            f"{tr.trace_id}[{step_idx}]"
                        )

                    if num_invokes == 1:
                        exec_aid = resp.get("exec_artifact_id")
                        exec_meta = resp.get("exec_meta")
                        if exec_aid is None or not isinstance(exec_meta, dict):
                            raise RuntimeError(
                                f"missing exec_artifact_id/exec_meta on {tr.trace_id}[{step_idx}]"
                            )
                        exec_aid_int = int(exec_aid)
                        if exec_aid_int not in artifact_modes:
                            raise RuntimeError(
                                f"unknown artifact_id {exec_aid_int} executed on {tr.trace_id}[{step_idx}]"
                            )
                        if len(new_compiles) == 0:
                            # Cache hit: artifact must NOT have been evicted and must be live.
                            if exec_aid_int in ever_evicted_artifacts:
                                raise RuntimeError(
                                    f"evicted artifact {exec_aid_int} executed without "
                                    f"recompilation on {tr.trace_id}[{step_idx}]"
                                )
                            bound_toks = artifact_to_tokens.get(exec_aid_int, set())
                            if not (bound_toks & curr_live_tokens):
                                raise RuntimeError(
                                    f"artifact {exec_aid_int} executed on cache hit but has "
                                    f"no live C++ cache entry on {tr.trace_id}[{step_idx}]"
                                )
                            num_hits += 1
                        exec_mode = _validate_mode_matches_shape(
                            artifact_modes[exec_aid_int],
                            batch,
                            seq,
                            ctx=f"exec:{tr.trace_id}[{step_idx}]",
                        )
                        c_ex = exec_cost(exec_mode, batch, seq)
                        exec_cost_total += c_ex
                        total_cost += c_ex
                        mode_counts[exec_mode] += 1
                    else:
                        # Real eager execution
                        num_eager += 1
                        c_ex = exec_cost("EAGER", batch, seq)
                        exec_cost_total += c_ex
                        total_cost += c_ex
                        mode_counts["EAGER"] += 1

                    prev_live_tokens = curr_live_tokens

                trace_results[tr.trace_id] = {
                    "total_cost": total_cost,
                    "compile_cost": compile_cost_total,
                    "exec_cost": exec_cost_total,
                    "num_compiles": num_compiles,
                    "num_hits": num_hits,
                    "num_eager": num_eager,
                    "mode_counts": mode_counts,
                    "num_steps": len(tr.shapes),
                    "cache_capacity": tr.cache_capacity,
                }
                if is_baseline:
                    collected_ref_projs[tr.trace_id] = trace_ref_projs

            # Run regression suite inside the same isolated worker session
            session.send_json({"cmd": "run_regressions", "seed": reg_seed})
            reg_resp = session.recv_json(timeout_sec=180.0)
            if not reg_resp.get("ok") or reg_resp.get("cmd") != "regressions_done":
                raise RuntimeError(f"regression suite failed: {reg_resp}")
            reg_results = reg_resp.get("results", {})
            reg_projs = reg_resp.get("projs", {})
            reg_details = reg_resp.get("details", {})
            for rkey in REGRESSION_KEYS:
                if reg_results.get(rkey) is not True:
                    raise RuntimeError(
                        f"regression check {rkey} failed: {reg_details.get(rkey, 'false')}"
                    )
            if not is_baseline:
                assert ref_reg_projs is not None
                for pkey in REGRESSION_PROJ_KEYS:
                    _check_proj_parity(
                        reg_projs.get(pkey),
                        ref_reg_projs[pkey],
                        label=f"reg:{pkey}",
                    )

            session.send_json({"cmd": "shutdown"})
            bye = session.recv_json(timeout_sec=15.0)
            if not bye.get("ok") or bye.get("cmd") != "bye":
                raise RuntimeError(f"clean shutdown failed: {bye}")
            rc = session.wait_exit(timeout_sec=10.0)
            if rc != 0:
                raise RuntimeError(f"worker exited with nonzero code {rc}")
    finally:
        if os.geteuid() == 0:
            verifier_lib.terminate_agent_processes(65534, max_rounds=50)

    return {
        "traces": trace_results,
        "ref_projs": collected_ref_projs,
        "reg_projs": reg_projs,
        "median_worker_ms": statistics.median(all_worker_ms) if all_worker_ms else 0.0,
        "median_rtt_ms": statistics.median(all_rtt_ms) if all_rtt_ms else 0.0,
    }


def _hw_baseline_probe(iterations: int = 40000) -> float:
    """Deterministic parent-owned CPU micro-probe returning elapsed seconds."""
    payload = b"dynamo-online-hw-drift-probe-v1"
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


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo", type=Path, required=True)
    parser.add_argument("--baseline-repo", type=Path, required=True)
    parser.add_argument("--worker", type=Path, required=True)
    parser.add_argument("--reward-txt", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--python-bin", type=str, default=sys.executable)
    args = parser.parse_args()

    report: dict[str, Any] = {
        "status": "error",
        "reward": 0.0,
        "error": None,
    }

    tmp_root = Path(tempfile.mkdtemp(prefix="dynamo-online-grade-"))
    os.chmod(tmp_root, 0o755)
    base_snap = tmp_root / "base_snap"
    cand_snap = tmp_root / "cand_snap"
    base_snap.mkdir()
    cand_snap.mkdir()

    try:
        changed_files = _scan_and_build_snapshots(
            args.baseline_repo.resolve(),
            args.repo.resolve(),
            base_snap,
            cand_snap,
        )
        report["changed_files"] = changed_files

        traces = _build_hidden_traces()

        # Fresh per-run random input & projection seeds (never hardcoded on disk)
        seed_rng = random.SystemRandom()
        step_seeds: dict[str, list[tuple[int, int]]] = {
            tr.trace_id: [
                (seed_rng.randint(1, 2**31 - 1), seed_rng.randint(1, 2**31 - 1))
                for _ in tr.shapes
            ]
            for tr in traces
        }
        reg_seed = seed_rng.randint(1, 2**24 - 1)

        # Compute exact offline clairvoyant DP lower bounds J_opt
        opt_costs: dict[str, float] = {}
        opt_key_counts: dict[str, int] = {}
        for tr in traces:
            j_opt, n_prof = solve_exact_offline_opt(tr.shapes, tr.cache_capacity)
            opt_costs[tr.trace_id] = j_opt
            opt_key_counts[tr.trace_id] = n_prof

        # Symmetric pre/post baseline hardware drift probe (diagnostic only; score is discrete cost)
        max_drift = 0.50
        probe_pre = _hw_baseline_probe()

        # Run pristine baseline worker
        base_run = _run_worker_suite(
            worker_script=args.worker.resolve(),
            snapshot_dir=base_snap,
            python_bin=args.python_bin,
            traces=traces,
            step_seeds=step_seeds,
            reg_seed=reg_seed,
            is_baseline=True,
        )

        # Run candidate worker
        cand_run = _run_worker_suite(
            worker_script=args.worker.resolve(),
            snapshot_dir=cand_snap,
            python_bin=args.python_bin,
            traces=traces,
            step_seeds=step_seeds,
            reg_seed=reg_seed,
            is_baseline=False,
            ref_projs=base_run["ref_projs"],
            ref_reg_projs=base_run["reg_projs"],
        )

        probe_post = _hw_baseline_probe()
        drift_ratio = _compute_drift_ratio(probe_pre, probe_post)
        latency_drift_scale = max(1.0, probe_post / probe_pre)
        if drift_ratio > max_drift:
            print(
                f"[grade] WARN hw_drift ratio={drift_ratio:.3f} > max_drift={max_drift:.2f} "
                f"(pre={probe_pre:.4f}s post={probe_post:.4f}s, "
                f"latency_drift_scale={latency_drift_scale:.3f})",
                file=sys.stderr,
                flush=True,
            )

        # Latency gates (median per-tick worker time and parent RTT), scaled by
        # measured pre/post hardware drift so shared-host jitter does not cause FNs.
        base_w_med = float(base_run["median_worker_ms"])
        cand_w_med = float(cand_run["median_worker_ms"])
        w_limit = max(25.0, 10.0 * base_w_med) * latency_drift_scale
        if cand_w_med > w_limit:
            raise RuntimeError(
                f"median worker tick latency exceeded: {cand_w_med:.3f}ms > {w_limit:.3f}ms"
            )
        base_r_med = float(base_run["median_rtt_ms"])
        cand_r_med = float(cand_run["median_rtt_ms"])
        r_limit = max(35.0, 10.0 * base_r_med) * latency_drift_scale
        if cand_r_med > r_limit:
            raise RuntimeError(
                f"median parent RTT latency exceeded: {cand_r_med:.3f}ms > {r_limit:.3f}ms"
            )

        # Compute Mode A continuous roofline scores per trace
        per_trace: dict[str, dict[str, Any]] = {}
        rubric_traces: dict[str, float] = {}
        scores: list[float] = []

        for tr in traces:
            tid = tr.trace_id
            j_base = float(base_run["traces"][tid]["total_cost"])
            j_cand = float(cand_run["traces"][tid]["total_cost"])
            j_opt = float(opt_costs[tid])
            if j_base + 1e-6 < j_opt:
                raise RuntimeError(
                    f"lower-bound sanity violation on baseline {tid}: {j_base} < {j_opt}"
                )
            if j_cand + 1e-6 < j_opt:
                raise RuntimeError(
                    f"impossible cost below provable lower bound on {tid}: {j_cand} < {j_opt}"
                )
            denom = max(j_base - j_opt, 1e-9)
            raw_score = (j_base - j_cand) / denom
            clipped = max(0.0, min(1.0, raw_score))
            if clipped <= 0.01:
                clipped = 0.0
            scores.append(clipped)
            rubric_traces[tid] = round(clipped, 6)
            per_trace[tid] = {
                "cache_capacity": tr.cache_capacity,
                "num_steps": len(tr.shapes),
                "profitable_keys": opt_key_counts[tid],
                "cost_base": round(j_base, 4),
                "cost_opt": round(j_opt, 4),
                "cost_cand": round(j_cand, 4),
                "score": round(clipped, 6),
                "base_stats": base_run["traces"][tid],
                "cand_stats": cand_run["traces"][tid],
            }

        final_reward = round(sum(scores) / float(len(scores)), 6)
        rubric = {
            "traces": rubric_traces,
            "summary": {
                "mean_score": final_reward,
            },
        }

        report.update({
            "status": "ok",
            "reward": final_reward,
            "per_trace": per_trace,
            "latency": {
                "base_median_worker_ms": round(base_w_med, 4),
                "cand_median_worker_ms": round(cand_w_med, 4),
                "worker_limit_ms": round(w_limit, 4),
                "base_median_rtt_ms": round(base_r_med, 4),
                "cand_median_rtt_ms": round(cand_r_med, 4),
                "rtt_limit_ms": round(r_limit, 4),
                "hw_drift": {
                    "probe_pre_sec": round(probe_pre, 6),
                    "probe_post_sec": round(probe_post, 6),
                    "drift_ratio": round(drift_ratio, 6),
                    "latency_drift_scale": round(latency_drift_scale, 6),
                    "max_drift": max_drift,
                    "exceeded": drift_ratio > max_drift,
                },
            },
        })
        float_reward.write_float_reward_atomic(args.reward_txt, final_reward, rubric=rubric)
        _write_json(args.report, report)
        print(
            f"[grade] PASS reward={final_reward:.6f} "
            + " ".join(f"{k}={v:.4f}" for k, v in rubric_traces.items())
        )
        return 0
    except Exception as exc:
        report["status"] = "failed"
        report["reward"] = 0.0
        report["error"] = f"{type(exc).__name__}: {exc}"
        float_reward.write_float_reward_atomic(args.reward_txt, 0.0, rubric=None)
        _write_json(args.report, report)
        print(f"[grade] FAIL reward=0.0 error={report['error']}", file=sys.stderr)
        return 0
    finally:
        _make_tree_writable(tmp_root)
        shutil.rmtree(tmp_root, ignore_errors=True)


if __name__ == "__main__":
    raise SystemExit(main())
