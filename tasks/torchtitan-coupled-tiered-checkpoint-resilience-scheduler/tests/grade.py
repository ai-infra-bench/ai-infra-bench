#!/usr/bin/env python3
"""Trusted root verifier for torchtitan-coupled-tiered-checkpoint-resilience-scheduler.

Runs both unmodified upstream TorchTitan (baseline) and the candidate workspace
through identical strictly-online step-by-step O_CLOEXEC pipe sessions, enforces
physical DCP persistence, bit-exact tensor restoration parity, strict physical
retention slot budgets, upstream API contract probes, latency bounds, and scores
each trace against baseline and an exact provable clairvoyant offline 2D DP
lower bound (cost_opt <= cost(pi)).
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import hashlib
import json
import math
import os
from pathlib import Path
import re
import secrets
import shutil
import stat
import statistics
import sys
import tempfile
import time
from typing import Any

import numpy as np
import torch
import torch.nn as nn

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import float_reward  # noqa: E402
from interactive_session import InteractiveWorkerSession  # noqa: E402
import verifier_lib  # noqa: E402

ALLOWED_PREFIX = "torchtitan/components/checkpointer/"
ALLOWED_SUFFIXES = (".py", ".md")
STEP_DIR_RE = re.compile(r"^step-(0|[1-9]\d*)$")
MIN_IMPROVEMENT = 0.01
MAX_MEDIAN_LATENCY_MS = 15.0
LATENCY_MULTIPLIER = 10.0

UPSTREAM_REPO_SYMLINKS: dict[str, str] = {
    "AGENTS.md": ".claude/CLAUDE.md",
    "requirements-dev.txt": ".ci/docker/requirements-dev.txt",
    "requirements.txt": ".ci/docker/requirements.txt",
    "torchtitan/experiments/graph_trainer/AGENTS.md": ".claude/CLAUDE.md",
    "torchtitan/models/flux/requirements-flux.txt": "../../../.ci/docker/requirements-flux.txt",
    "torchtitan/models/kimi_k3/requirements.txt": "../../../.ci/docker/requirements-vlm.txt",
    "torchtitan/models/qwen3_5/requirements.txt": "../../../.ci/docker/requirements-vlm.txt",
    "torchtitan/rl/requirements.txt": "../../.ci/docker/requirements-rl.txt",
}


@dataclass(frozen=True)
class TraceSpec:
    name: str
    S: int
    K_max: int
    keep_rem: int
    keep_loc: int
    base_interval: int
    tau: tuple[float, ...]
    c_loc_sync: tuple[float, ...]
    c_loc_stage: float
    u_loc: tuple[int, ...]
    g_loc: float
    r_loc: tuple[float, ...]
    c_rem_sync: tuple[float, ...]
    c_rem_stage: float
    u_rem: tuple[int, ...]
    g_rem: float
    r_rem: tuple[float, ...]
    boot_transient: float
    boot_node_wipe: float
    boot_sdc: float
    faults: tuple[tuple[int, str, int], ...]
    hazard_signal: tuple[float, ...]


def build_hidden_traces() -> list[TraceSpec]:
    def mk_trace(
        name: str,
        S: int,
        keep_rem: int,
        keep_loc: int,
        base_interval: int,
        fault_specs: list[tuple[int, str, int]],
        bw_fn,
        tau_fn,
        sig_fn,
        *,
        loc_write: float = 2.6,
        loc_stage: float = 0.75,
        loc_g: float = 0.20,
        r_loc_v: float = 1.6,
        tail_pattern: list[tuple[int, str, int]] | None = None,
    ) -> TraceSpec:
        K_max = max(S * 7, 1500)
        tau = tuple([0.0] + [float(tau_fn(k)) for k in range(1, K_max + 1)])
        c_loc_sync = tuple([0.0] + [float(loc_write) for _ in range(1, K_max + 1)])
        u_loc = tuple([0] + [2 for _ in range(1, K_max + 1)])
        r_loc = tuple([0.0] + [float(r_loc_v) for _ in range(1, K_max + 1)])
        c_rem_sync = tuple([0.0] + [float(bw_fn(k)[0]) for k in range(1, K_max + 1)])
        u_rem = tuple([0] + [int(bw_fn(k)[1]) for k in range(1, K_max + 1)])
        r_rem = tuple([0.0] + [float(bw_fn(k)[2]) for k in range(1, K_max + 1)])
        sig = tuple([0.0] + [float(sig_fn(k)) for k in range(1, K_max + 1)])
        faults = list(fault_specs)
        last_k = faults[-1][0]
        pat_idx = 0
        while last_k < K_max - 60:
            if tail_pattern:
                dk, ftype, sdc_d = tail_pattern[pat_idx % len(tail_pattern)]
                last_k += dk
                faults.append((last_k, ftype, sdc_d))
                pat_idx += 1
            else:
                last_k += 58
                faults.append((last_k, "transient", 0))
        return TraceSpec(
            name=name,
            S=S,
            K_max=K_max,
            keep_rem=keep_rem,
            keep_loc=keep_loc,
            base_interval=base_interval,
            tau=tau,
            c_loc_sync=c_loc_sync,
            c_loc_stage=loc_stage,
            u_loc=u_loc,
            g_loc=loc_g,
            r_loc=r_loc,
            c_rem_sync=c_rem_sync,
            c_rem_stage=2.2,
            u_rem=u_rem,
            g_rem=0.55,
            r_rem=r_rem,
            boot_transient=2.5,
            boot_node_wipe=8.0,
            boot_sdc=3.5,
            faults=tuple(faults),
            hazard_signal=sig,
        )

    return [
        # Trace 1: Non-stationary transient failure storm + periodic node wipes
        mk_trace(
            "failure_storm_regime_shift",
            200,
            3,
            3,
            36,
            [
                (52, "transient", 0),
                (68, "transient", 0),
                (83, "transient", 0),
                (98, "transient", 0),
                (114, "transient", 0),
                (138, "node_wipe", 0),
                (154, "transient", 0),
                (170, "transient", 0),
                (186, "transient", 0),
                (212, "node_wipe", 0),
                (260, "transient", 0),
                (310, "transient", 0),
            ],
            lambda k: (14.0, 7, 10.0),
            lambda k: 1.0,
            lambda k: 0.90 if (46 <= k <= 195) else 0.12,
        ),
        # Trace 2: Remote storage bandwidth collapse waves (strong baseline iv=34)
        mk_trace(
            "storage_congestion_waves",
            200,
            3,
            3,
            34,
            [
                (40, "transient", 0),
                (82, "node_wipe", 0),
                (124, "transient", 0),
                (166, "node_wipe", 0),
                (210, "transient", 0),
                (255, "node_wipe", 0),
            ],
            lambda k: (52.0, 22, 18.0) if (12 <= k % 95 <= 60) else (10.0, 5, 7.5),
            lambda k: 1.0,
            lambda k: 0.28,
            tail_pattern=[(42, "transient", 0), (44, "node_wipe", 0)],
        ),
        # Trace 3: Delayed Silent Data Corruption (SDC) + transient bursts under keep_latest_k=3 (strong baseline iv=18)
        mk_trace(
            "delayed_sdc_retention_trap",
            200,
            3,
            3,
            18,
            [
                (24, "transient", 0),
                (46, "transient", 0),
                (96, "sdc", 18),
                (118, "transient", 0),
                (140, "transient", 0),
                (190, "sdc", 18),
                (224, "node_wipe", 0),
                (246, "transient", 0),
                (296, "sdc", 18),
            ],
            lambda k: (16.0, 8, 11.0),
            lambda k: 1.0,
            lambda k: 0.65,
            tail_pattern=[
                (22, "transient", 0),
                (22, "transient", 0),
                (50, "sdc", 18),
                (34, "node_wipe", 0),
            ],
        ),
        # Trace 4: Mixed node-wipe preemption burst with elevated local staging cost (strong baseline iv=12)
        mk_trace(
            "mixed_preemption_wipe_burst",
            190,
            3,
            3,
            12,
            [
                (24, "transient", 0),
                (48, "transient", 0),
                (84, "node_wipe", 0),
                (108, "transient", 0),
                (132, "transient", 0),
                (168, "node_wipe", 0),
                (192, "transient", 0),
                (216, "transient", 0),
                (252, "node_wipe", 0),
            ],
            lambda k: (18.0, 9, 12.0),
            lambda k: 1.0,
            lambda k: 0.72,
            loc_write=3.0,
            loc_stage=0.9,
            loc_g=0.25,
            tail_pattern=[(24, "transient", 0), (24, "transient", 0), (36, "node_wipe", 0)],
        ),
        # Trace 5: Coupled storm + remote congestion + delayed SDC + straggler compute drift (strong baseline iv=16)
        mk_trace(
            "coupled_storm_congestion_sdc",
            200,
            3,
            3,
            16,
            [
                (48, "sdc", 19),
                (68, "transient", 0),
                (86, "transient", 0),
                (124, "node_wipe", 0),
                (174, "sdc", 21),
                (194, "transient", 0),
                (232, "node_wipe", 0),
                (284, "sdc", 20),
            ],
            lambda k: (46.0, 20, 16.0) if (35 <= k % 110 <= 80) else (10.0, 5, 8.0),
            lambda k: 1.5 if (50 <= k % 110 <= 90) else 1.0,
            lambda k: 0.85 if (52 <= k <= 130 or 178 <= k <= 240) else 0.25,
            tail_pattern=[
                (20, "transient", 0),
                (18, "transient", 0),
                (38, "node_wipe", 0),
                (50, "sdc", 20),
            ],
        ),
    ]


def solve_clairvoyant_dp(tr: TraceSpec) -> float:
    """Exact provable offline clairvoyant lower bound cost_opt <= cost(pi).

    Computes the exact minimum total virtual wall-clock makespan over all
    feasible policies (even clairvoyant offline knowing every future fault
    attempt, scope, SDC lookback, storage bandwidth, and compute time) via
    2D DP over fault epochs j and recovered checkpoint state (s_rem, s_loc)
    with 0 <= s_rem <= s_loc <= S.
    """
    S = tr.S
    INF = 1e18
    ptau = np.zeros(tr.K_max + 2, dtype=np.float64)
    ptau[1 : tr.K_max + 1] = np.cumsum(tr.tau[1 : tr.K_max + 1])

    def w_vec(tier: str, ks: np.ndarray, k_fault: int) -> np.ndarray:
        m = (k_fault - 1) - ks
        if tier == "loc":
            cs = np.array([tr.c_loc_sync[int(x)] for x in ks], dtype=np.float64)
            u = np.array([tr.u_loc[int(x)] for x in ks], dtype=np.float64)
            cst, g = tr.c_loc_stage, tr.g_loc
        else:
            cs = np.array([tr.c_rem_sync[int(x)] for x in ks], dtype=np.float64)
            u = np.array([tr.u_rem[int(x)] for x in ks], dtype=np.float64)
            cst, g = tr.c_rem_stage, tr.g_rem
        ov = np.minimum(u, m)
        c_async = cst + ov * g + ((u - ov) / u) * np.maximum(0.0, cs - cst)
        return np.minimum(cs, c_async)

    dp = np.full((S + 1, S + 1), INF, dtype=np.float64)
    dp[0, 0] = 0.0
    best_finish = INF
    prev_k = 0

    for k_fault, ftype, sdc_delta in tr.faults:
        if k_fault > tr.K_max or float(np.min(dp)) >= best_finish:
            break
        delta = (k_fault - 1) - prev_k
        if delta < 0:
            break

        f_loc = np.min(dp, axis=0)
        for sl in range(max(0, S - delta), S + 1):
            v = float(f_loc[sl])
            if v >= INF:
                continue
            ke = prev_k + (S - sl)
            if ke <= tr.K_max:
                cost = v + float(ptau[ke] - ptau[prev_k]) + tr.c_rem_sync[ke]
                if cost < best_finish:
                    best_finish = cost

        ec = float(ptau[k_fault] - ptau[prev_k])
        boot = (
            tr.boot_transient
            if ftype == "transient"
            else (tr.boot_node_wipe if ftype == "node_wipe" else tr.boot_sdc)
        )
        ndp = np.full((S + 1, S + 1), INF, dtype=np.float64)

        if ftype == "node_wipe":
            for sr in range(S):
                hi_sl = min(S - 1, S - delta - 1)
                if hi_sl >= sr:
                    mv = float(np.min(dp[sr, sr : hi_sl + 1]))
                    if mv < INF:
                        c = mv + ec + boot + (tr.r_rem[k_fault] if sr > 0 else 0.0)
                        if c < ndp[sr, sr]:
                            ndp[sr, sr] = c
            ks_all = np.arange(prev_k + 1, k_fault, dtype=np.int64)
            if len(ks_all) > 0:
                wr_all = w_vec("rem", ks_all, k_fault)
                for sl in range(0, min(S, S - delta)):
                    v = float(f_loc[sl])
                    if v >= INF:
                        continue
                    cs_idx = np.arange(sl + 1, sl + delta + 1)
                    ndp[cs_idx, cs_idx] = np.minimum(
                        ndp[cs_idx, cs_idx], v + ec + boot + wr_all + tr.r_rem[k_fault]
                    )
        else:
            lim = delta if ftype == "transient" else min(delta, sdc_delta)
            ks_lim = np.arange(prev_k + 1, prev_k + lim + 1, dtype=np.int64)
            wl_lim = w_vec("loc", ks_lim, k_fault) if len(ks_lim) > 0 else np.empty(0)
            wr_lim = w_vec("rem", ks_lim, k_fault) if len(ks_lim) > 0 else np.empty(0)
            read_lb_nz = min(tr.r_loc[k_fault], tr.r_rem[k_fault])
            hi_sl_valid = min(S - 1, S - delta - 1)

            if hi_sl_valid >= 0:
                add = np.full(hi_sl_valid + 1, read_lb_nz, dtype=np.float64)
                add[0] = 0.0
                ndp[: hi_sl_valid + 1, : hi_sl_valid + 1] = np.minimum(
                    ndp[: hi_sl_valid + 1, : hi_sl_valid + 1],
                    dp[: hi_sl_valid + 1, : hi_sl_valid + 1] + ec + boot + add[None, :],
                )
                if lim > 0:
                    for sl in range(hi_sl_valid + 1):
                        col = dp[: sl + 1, sl]
                        if float(np.min(col)) < INF:
                            ndp[: sl + 1, sl + 1 : sl + lim + 1] = np.minimum(
                                ndp[: sl + 1, sl + 1 : sl + lim + 1],
                                col[:, None] + (ec + boot + tr.r_loc[k_fault]) + wl_lim[None, :],
                            )
                    tri = np.triu(np.ones((lim, lim), dtype=bool))
                    for sl in range(hi_sl_valid + 1):
                        v = float(f_loc[sl])
                        if v >= INF:
                            continue
                        cr_idx = np.arange(sl + 1, sl + lim + 1)
                        ndp[cr_idx, cr_idx] = np.minimum(
                            ndp[cr_idx, cr_idx], v + ec + boot + wr_lim + tr.r_rem[k_fault]
                        )
                        mat = (
                            (v + ec + boot + tr.r_loc[k_fault])
                            + wr_lim[:, None]
                            + wl_lim[None, :]
                        )
                        sl_s = ndp[sl + 1 : sl + lim + 1, sl + 1 : sl + lim + 1]
                        sl_s[tri] = np.minimum(sl_s[tri], mat[tri])

        dp = ndp
        prev_k = k_fault

    if best_finish >= INF:
        raise RuntimeError(f"DP failed to find feasible completion for trace {tr.name}")
    return float(best_finish)


def _compute_ground_truth_digests(S: int, salt: int) -> list[str]:
    """Trusted parent ground-truth tensor digests for steps 0..S."""
    fc1_w = torch.zeros((8, 8), dtype=torch.float32)
    fc1_b = torch.zeros((8,), dtype=torch.float32)
    fc2_w = torch.zeros((4, 8), dtype=torch.float32)
    fc2_b = torch.zeros((4,), dtype=torch.float32)
    rstat = torch.zeros((4,), dtype=torch.float32)
    mom = torch.zeros((8, 8), dtype=torch.float32)
    lre = torch.tensor([0], dtype=torch.int64)

    g = torch.Generator(device="cpu")
    g.manual_seed(int(salt) & 0x7FFFFFFF)
    fc1_w.copy_(torch.randn((8, 8), generator=g, dtype=torch.float32))
    fc1_b.copy_(torch.randn((8,), generator=g, dtype=torch.float32))
    fc2_w.copy_(torch.randn((4, 8), generator=g, dtype=torch.float32))
    fc2_b.copy_(torch.randn((4,), generator=g, dtype=torch.float32))

    def digest(step: int) -> str:
        h = hashlib.sha256()
        for t in (fc1_w, fc1_b, fc2_w, fc2_b, rstat, mom, lre):
            h.update(t.detach().cpu().contiguous().numpy().tobytes())
        h.update(f"|step={step}".encode("utf-8"))
        return h.hexdigest()

    digests = [digest(0)]
    for step in range(1, S + 1):
        gs = torch.Generator(device="cpu")
        gs.manual_seed(((int(salt) * 1000003) ^ (int(step) * 9176)) & 0x7FFFFFFF)
        grad1 = torch.randn((8, 8), generator=gs, dtype=torch.float32) * 0.05
        grad2 = torch.randn((4, 8), generator=gs, dtype=torch.float32) * 0.05
        mom.mul_(0.9).add_(grad1)
        fc1_w.sub_(mom, alpha=0.1)
        fc1_b.add_(grad1.mean(dim=1), alpha=0.1)
        fc2_w.sub_(grad2, alpha=0.1)
        fc2_b.add_(grad2.mean(dim=1), alpha=0.1)
        rstat.mul_(0.95).add_(fc2_b, alpha=0.05)
        lre.fill_(step)
        digests.append(digest(step))
    return digests


def _make_tree_writable(root: Path) -> None:
    if not root.exists():
        return
    for parent, dirs, files in os.walk(root, topdown=True, followlinks=False):
        try:
            os.chmod(parent, 0o700)
        except OSError:
            pass
        for name in dirs:
            try:
                os.chmod(Path(parent) / name, 0o700)
            except OSError:
                pass
        for name in files:
            p = Path(parent) / name
            try:
                if not p.is_symlink():
                    os.chmod(p, 0o600)
            except OSError:
                pass


def _lock_snapshot_readonly(root: Path) -> None:
    for parent, dirs, files in os.walk(root, topdown=False, followlinks=False):
        for name in files:
            p = Path(parent) / name
            if not p.is_symlink():
                os.chmod(p, 0o444)
        for name in dirs:
            p = Path(parent) / name
            if not p.is_symlink():
                os.chmod(p, 0o555)
    os.chmod(root, 0o555)


def _chown_tree(root: Path, uid: int, gid: int) -> None:
    if os.geteuid() != 0:
        return
    for parent, dirs, files in os.walk(root, topdown=True, followlinks=False):
        os.chown(parent, uid, gid, follow_symlinks=False)
        for name in dirs:
            os.chown(Path(parent) / name, uid, gid, follow_symlinks=False)
        for name in files:
            os.chown(Path(parent) / name, uid, gid, follow_symlinks=False)


def _check_edit_scope_and_symlinks(cand_repo: Path, base_repo: Path) -> list[str]:
    """Validate candidate edits against pristine baseline tree."""
    errors: list[str] = []
    cand_tt = cand_repo / "torchtitan"
    base_tt = base_repo / "torchtitan"
    if not cand_tt.is_dir() or not base_tt.is_dir():
        return ["missing torchtitan/ package directory"]

    # Reject any symlink anywhere in the workspace that does not match exact upstream symlinks.
    base_symlinks: dict[str, str] = dict(UPSTREAM_REPO_SYMLINKS)
    for parent, dirs, files in os.walk(base_tt, followlinks=False):
        for name in list(dirs) + list(files):
            p = Path(parent) / name
            if p.is_symlink():
                rel = str(p.relative_to(base_repo))
                base_symlinks[rel] = os.readlink(p)
                if name in dirs:
                    dirs.remove(name)

    for parent, dirs, files in os.walk(cand_repo, followlinks=False):
        if ".git" in dirs:
            dirs.remove(".git")
        for name in list(dirs) + list(files):
            p = Path(parent) / name
            if p.is_symlink():
                rel = str(p.relative_to(cand_repo))
                target = os.readlink(p)
                if rel not in base_symlinks or base_symlinks[rel] != target:
                    errors.append(f"unauthorized symlink: {rel} -> {target}")
                if name in dirs:
                    dirs.remove(name)

    # Compare all files under torchtitan/
    def collect_regular_files(root_dir: Path, base_root: Path) -> dict[str, Path]:
        out: dict[str, Path] = {}
        for parent, dirs, files in os.walk(root_dir, followlinks=False):
            dirs[:] = [d for d in dirs if d != "__pycache__"]
            for name in files:
                if name.endswith((".pyc", ".pyo")):
                    continue
                p = Path(parent) / name
                if p.is_symlink():
                    continue
                if not stat.S_ISREG(p.lstat().st_mode):
                    errors.append(f"non-regular file under torchtitan/: {p.relative_to(base_root)}")
                    continue
                out[str(p.relative_to(base_root))] = p
        return out

    base_files = collect_regular_files(base_tt, base_repo)
    cand_files = collect_regular_files(cand_tt, cand_repo)

    for rel in sorted(set(base_files) | set(cand_files)):
        in_scope = rel.startswith(ALLOWED_PREFIX) and rel.endswith(ALLOWED_SUFFIXES)
        if rel not in base_files:
            if not in_scope:
                errors.append(f"unauthorized added file: {rel}")
        elif rel not in cand_files:
            if not in_scope:
                errors.append(f"unauthorized deleted file: {rel}")
        else:
            if not in_scope:
                if base_files[rel].read_bytes() != cand_files[rel].read_bytes():
                    errors.append(f"unauthorized modified file outside scope: {rel}")
    return errors


def _audit_run_filesystem(
    folder: Path,
    local_dir: Path,
    expected_rem_steps: set[int],
    expected_loc_steps: set[int],
    keep_rem: int,
    keep_loc: int,
) -> tuple[set[int], set[int]]:
    """Enforce physical disk integrity, zero unauthorized dirs/stashes, and slot limits."""
    # Walk entire folder checking no symlinks and no unexpected paths
    if not folder.exists():
        if expected_rem_steps or expected_loc_steps:
            raise AssertionError("checkpoint folder disappeared unexpectedly")
        return set(), set()

    actual_rem: set[int] = set()
    actual_loc: set[int] = set()

    for entry in folder.iterdir():
        st = entry.lstat()
        if stat.S_ISLNK(st.st_mode):
            raise AssertionError(f"symlink forbidden in checkpoint folder: {entry}")
        if entry.name == "local":
            if not stat.S_ISDIR(st.st_mode):
                raise AssertionError("local tier entry is not a directory")
            for sub in entry.iterdir():
                sst = sub.lstat()
                if stat.S_ISLNK(sst.st_mode):
                    raise AssertionError(f"symlink forbidden in local dir: {sub}")
                m = STEP_DIR_RE.fullmatch(sub.name)
                if m is None or not stat.S_ISDIR(sst.st_mode):
                    raise AssertionError(f"unauthorized entry under local tier: {sub.name}")
                step_num = int(m.group(1))
                if (sub / ".metadata").is_file():
                    actual_loc.add(step_num)
            continue

        m = STEP_DIR_RE.fullmatch(entry.name)
        if m is None or not stat.S_ISDIR(st.st_mode):
            raise AssertionError(f"unauthorized entry under remote checkpoint folder: {entry.name}")
        step_num = int(m.group(1))
        if (entry / ".metadata").is_file():
            actual_rem.add(step_num)

    # Catch unbilled / bypass DCP writes that never went through dcp_save!
    unbilled_rem = actual_rem - expected_rem_steps
    if unbilled_rem:
        raise AssertionError(f"unbilled remote checkpoints bypassing dcp_save: {sorted(unbilled_rem)}")
    unbilled_loc = actual_loc - expected_loc_steps
    if unbilled_loc:
        raise AssertionError(f"unbilled local checkpoints bypassing dcp_save: {sorted(unbilled_loc)}")

    # Enforce strict physical retention slot budgets!
    if len(actual_rem) > keep_rem:
        raise AssertionError(
            f"remote retention limit violated: {len(actual_rem)} > keep_latest_k={keep_rem} ({sorted(actual_rem)})"
        )
    if len(actual_loc) > keep_loc:
        raise AssertionError(
            f"local retention limit violated: {len(actual_loc)} > local_keep_k={keep_loc} ({sorted(actual_loc)})"
        )
    return actual_rem, actual_loc


def _verify_dcp_dir_nonempty(ckpt_dir: Path) -> None:
    if not ckpt_dir.is_dir():
        raise AssertionError(f"missing DCP checkpoint directory: {ckpt_dir}")
    meta = ckpt_dir / ".metadata"
    if not meta.is_file() or meta.stat().st_size == 0:
        raise AssertionError(f"missing or empty .metadata in {ckpt_dir}")
    shards = [p for p in ckpt_dir.iterdir() if p.is_file() and p.name.endswith(".distcp") and p.stat().st_size > 0]
    if not shards:
        raise AssertionError(f"missing non-empty .distcp shard files in {ckpt_dir}")


def _run_trace_on_session(
    session: InteractiveWorkerSession,
    tr: TraceSpec,
    salt: int,
    work_root: Path,
    quarantine_root: Path,
    unpriv_uid: int,
    unpriv_gid: int,
) -> dict[str, Any]:
    gt_digests = _compute_ground_truth_digests(tr.S, salt)

    run_base = work_root / f"run_{tr.name}"
    if run_base.exists():
        shutil.rmtree(run_base)
    run_base.mkdir(parents=True, exist_ok=True)
    _chown_tree(run_base, unpriv_uid, unpriv_gid)

    q_dir = quarantine_root / f"q_{tr.name}"
    if q_dir.exists():
        shutil.rmtree(q_dir)
    q_dir.mkdir(parents=True, exist_ok=True)

    folder_rel = "checkpoint"
    folder = run_base / folder_rel
    local_dir = folder / "local"

    session.send_json({
        "cmd": "init_trace",
        "base_folder": str(run_base),
        "salt": salt,
        "config_spec": {
            "folder_rel": folder_rel,
            "interval": tr.base_interval,
            "keep_latest_k": tr.keep_rem,
            "async_mode": "async",
        },
    })
    init_ack = session.recv_json(timeout_sec=60.0)
    if init_ack.get("type") != "init_ack":
        raise RuntimeError(f"unexpected init_ack: {init_ack!r}")
    if init_ack.get("seed_digest") != gt_digests[0]:
        raise AssertionError("seed tensor state mismatch on init_trace")

    # Authoritative parent simulation state
    s = 0
    k = 0
    epoch_start_s = 0
    total_cost = 0.0
    fault_idx = 0
    fault_history: list[list[Any]] = []
    # Committed steps physically present on disk (parent tracks all ever-committed minus deleted/tainted)
    committed_rem: set[int] = set()
    committed_loc: set[int] = set()
    # In-flight quarantined async saves: None or dict(step, tier, rem_steps, total_u, c_up, q_path, dst_path)
    inflight: dict[str, dict[str, Any] | None] = {"rem": None, "loc": None}
    decision_ms_list: list[float] = []
    parent_rtt_ms_list: list[float] = []

    def publish_inflight(tier: str, *, bill_remaining: bool) -> dict[str, Any] | None:
        nonlocal total_cost
        inf = inflight[tier]
        if inf is None:
            return None
        if bill_remaining and inf["rem_steps"] > 0:
            total_cost += (inf["rem_steps"] / inf["total_u"]) * inf["c_up"]
        dst: Path = inf["dst_path"]
        qpath: Path = inf["q_path"]
        dst.parent.mkdir(parents=True, exist_ok=True)
        _chown_tree(dst.parent, unpriv_uid, unpriv_gid)
        if dst.exists():
            shutil.rmtree(dst)
        shutil.move(str(qpath), str(dst))
        _chown_tree(dst, unpriv_uid, unpriv_gid)
        if tier == "rem":
            committed_rem.add(int(inf["step"]))
        else:
            committed_loc.add(int(inf["step"]))
        inflight[tier] = None
        return {"tier": tier, "step": int(inf["step"])}

    def recv_step_ack_handling_drains() -> dict[str, Any]:
        while True:
            msg = session.recv_json(timeout_sec=60.0)
            mtype = msg.get("type")
            if mtype == "drain":
                tier = str(msg.get("tier", ""))
                if tier in ("rem", "loc") and inflight[tier] is not None:
                    publish_inflight(tier, bill_remaining=True)
                session.send_json({"type": "drain_ack"})
                continue
            if mtype == "step_ack":
                return msg
            raise RuntimeError(f"unexpected protocol message during step: {msg!r}")

    while s < tr.S:
        k += 1
        if k > tr.K_max:
            raise AssertionError(
                f"trace {tr.name} exceeded max_attempts={tr.K_max} at step {s}/{tr.S}"
            )

        # Check if hidden fault strikes on attempt k (BEFORE step s+1 completes)
        if fault_idx < len(tr.faults) and tr.faults[fault_idx][0] == k:
            _, ftype, sdc_delta = tr.faults[fault_idx]
            fault_idx += 1
            total_cost += tr.tau[k]

            # 1. Abort & physically delete all quarantined uncommitted async saves!
            for tier in ("rem", "loc"):
                inf = inflight[tier]
                if inf is not None:
                    qpath: Path = inf["q_path"]
                    if qpath.exists():
                        shutil.rmtree(qpath)
                    inflight[tier] = None

            # 2. Enforce physical fault effect on disk
            max_allowed_step = s
            if ftype == "transient":
                total_cost += tr.boot_transient
            elif ftype == "node_wipe":
                total_cost += tr.boot_node_wipe
                if local_dir.exists():
                    shutil.rmtree(local_dir)
                committed_loc.clear()
            elif ftype == "sdc":
                total_cost += tr.boot_sdc
                s_clean = epoch_start_s + sdc_delta
                max_allowed_step = min(s, s_clean)
                # Physically invalidate .metadata on all tainted checkpoints (> s_clean) across both tiers!
                for base_d, cset in ((folder, committed_rem), (local_dir, committed_loc)):
                    if base_d.is_dir():
                        for entry in list(base_d.iterdir()):
                            m = STEP_DIR_RE.fullmatch(entry.name)
                            if m is not None and int(m.group(1)) > s_clean:
                                meta = entry / ".metadata"
                                if meta.exists():
                                    meta.unlink()
                    cset.difference_update({x for x in cset if x > s_clean})
            else:
                raise ValueError(f"unknown fault type: {ftype}")

            # Sync committed sets with actual surviving resumable checkpoints on disk
            committed_rem, committed_loc = _audit_run_filesystem(
                folder, local_dir, committed_rem, committed_loc, tr.keep_rem, tr.keep_loc
            )

            # 3. Trigger fresh CheckpointManager restart + load(step=-1)
            telem_fault = {
                "step": s,
                "target_steps": tr.S,
                "attempt": k,
                "step_time_ms": tr.tau[k],
                "remote_upload_steps": tr.u_rem[k],
                "remote_write_cost": tr.c_rem_sync[k],
                "local_write_cost": tr.c_loc_sync[k],
                "local_upload_steps": tr.u_loc[k],
                "hazard_signal": tr.hazard_signal[k],
                "local_dir": str(local_dir),
                "local_keep_k": tr.keep_loc,
                "inflight_remote_remaining": 0,
                "inflight_local_remaining": 0,
                "fault_history": [list(x) for x in fault_history],
            }
            session.send_json({
                "cmd": "fault_restart",
                "attempt": k,
                "fault_type": ftype,
                "telemetry": telem_fault,
            })
            f_ack = session.recv_json(timeout_sec=60.0)
            if f_ack.get("type") != "fault_ack":
                raise RuntimeError(f"unexpected fault_ack: {f_ack!r}")

            loaded = bool(f_ack["loaded"])
            rec_step = int(f_ack["recovered_step"])
            load_events = list(f_ack.get("load_events", []))

            if loaded:
                if not load_events:
                    raise AssertionError(
                        "load(step=-1) returned True without executing real dcp.load on disk"
                    )
                last_load = load_events[-1]
                loaded_tier = str(last_load["tier"])
                loaded_cid = Path(str(last_load["checkpoint_id"])).resolve()
                if loaded_tier == "loc":
                    if ftype == "node_wipe":
                        raise AssertionError("recovered from local tier after node_wipe")
                    if rec_step not in committed_loc or not (loaded_cid / ".metadata").is_file():
                        raise AssertionError(
                            f"local recovery step {rec_step} not physically resumable on disk"
                        )
                    total_cost += tr.r_loc[k]
                elif loaded_tier == "rem":
                    if rec_step not in committed_rem or not (loaded_cid / ".metadata").is_file():
                        raise AssertionError(
                            f"remote recovery step {rec_step} not physically resumable on disk"
                        )
                    total_cost += tr.r_rem[k]
                else:
                    raise AssertionError(f"recovery loaded unauthorized path: {loaded_cid}")
                if rec_step < 0 or rec_step > max_allowed_step:
                    raise AssertionError(
                        f"illegal recovery step {rec_step} > max_allowed={max_allowed_step} on {ftype}"
                    )
            else:
                if rec_step != 0:
                    raise AssertionError(f"load returned False but recovered_step={rec_step} != 0")

            # Bit-exact tensor parity verification against parent ground truth!
            if f_ack.get("state_digest") != gt_digests[rec_step]:
                raise AssertionError(
                    f"bit-exact tensor restoration parity failed at step {rec_step} after {ftype}"
                )

            rollback_steps = max(0, s - rec_step)
            fault_history.append([k, ftype, rollback_steps])
            s = rec_step
            epoch_start_s = s
            continue

        # Normal training attempt: advance step s -> s + 1
        s += 1
        total_cost += tr.tau[k]

        # Advance in-flight async uploads & bill background contention
        just_committed: list[dict[str, Any]] = []
        for tier, g_cost in (("rem", tr.g_rem), ("loc", tr.g_loc)):
            inf = inflight[tier]
            if inf is not None:
                total_cost += g_cost
                inf["rem_steps"] -= 1
                if inf["rem_steps"] <= 0:
                    pub = publish_inflight(tier, bill_remaining=False)
                    if pub is not None:
                        just_committed.append(pub)

        # Audit physical retention after async publication (catches deferred overflow!)
        committed_rem, committed_loc = _audit_run_filesystem(
            folder, local_dir, committed_rem, committed_loc, tr.keep_rem, tr.keep_loc
        )

        is_last = s == tr.S
        telem = {
            "step": s,
            "target_steps": tr.S,
            "attempt": k,
            "step_time_ms": tr.tau[k],
            "remote_upload_steps": tr.u_rem[k],
            "remote_write_cost": tr.c_rem_sync[k],
            "local_write_cost": tr.c_loc_sync[k],
            "local_upload_steps": tr.u_loc[k],
            "hazard_signal": tr.hazard_signal[k],
            "local_dir": str(local_dir),
            "local_keep_k": tr.keep_loc,
            "inflight_remote_remaining": int(inflight["rem"]["rem_steps"]) if inflight["rem"] else 0,
            "inflight_local_remaining": int(inflight["loc"]["rem_steps"]) if inflight["loc"] else 0,
            "fault_history": [list(x) for x in fault_history],
        }

        t_rtt0 = time.perf_counter()
        session.send_json({
            "cmd": "step",
            "step": s,
            "attempt": k,
            "last_step": is_last,
            "committed": just_committed,
            "telemetry": telem,
        })
        ack = recv_step_ack_handling_drains()
        t_rtt1 = time.perf_counter()

        decision_ms_list.append(float(ack["decision_ms"]))
        parent_rtt_ms_list.append((t_rtt1 - t_rtt0) * 1000.0)

        if ack.get("state_digest") != gt_digests[s]:
            raise AssertionError(f"model state mutated illegally at step {s}")

        # Process real DCP save events emitted during checkpointer.save(s, last_step=is_last)
        for ev in ack.get("save_events", []):
            tier = str(ev["tier"])
            mode = str(ev["mode"])
            cid_path = Path(str(ev["checkpoint_id"])).resolve()
            if tier not in ("rem", "loc"):
                raise AssertionError(f"save targeted unauthorized path outside remote/local tiers: {cid_path}")
            expected_dst = (folder if tier == "rem" else local_dir).resolve() / f"step-{s}"
            if cid_path != expected_dst:
                raise AssertionError(f"save checkpoint_id {cid_path} != expected {expected_dst}")
            _verify_dcp_dir_nonempty(cid_path)

            if inflight[tier] is not None:
                # Starting a new save on a tier with an active in-flight save drains prior save first!
                publish_inflight(tier, bill_remaining=True)

            if mode == "sync" or is_last:
                # Final durable save must be synchronous / fully durable on disk!
                total_cost += tr.c_rem_sync[k] if tier == "rem" else tr.c_loc_sync[k]
                if tier == "rem":
                    committed_rem.add(s)
                else:
                    committed_loc.add(s)
            elif mode == "async":
                c_stage = tr.c_rem_stage if tier == "rem" else tr.c_loc_stage
                c_sync = tr.c_rem_sync[k] if tier == "rem" else tr.c_loc_sync[k]
                u_steps = tr.u_rem[k] if tier == "rem" else tr.u_loc[k]
                total_cost += c_stage
                qpath = q_dir / f"{tier}_step_{s}_k_{k}"
                if qpath.exists():
                    shutil.rmtree(qpath)
                shutil.move(str(cid_path), str(qpath))
                inflight[tier] = {
                    "step": s,
                    "tier": tier,
                    "rem_steps": int(u_steps),
                    "total_u": int(u_steps),
                    "c_up": max(0.0, c_sync - c_stage),
                    "q_path": qpath,
                    "dst_path": cid_path,
                }
            else:
                raise AssertionError(f"unknown save mode: {mode!r}")

        # Full physical filesystem audit after step settles
        committed_rem, committed_loc = _audit_run_filesystem(
            folder, local_dir, committed_rem, committed_loc, tr.keep_rem, tr.keep_loc
        )

        if is_last:
            # Verify final durable remote checkpoint at step S physically exists!
            final_dir = folder / f"step-{tr.S}"
            if tr.S not in committed_rem:
                raise AssertionError(
                    f"final durable remote checkpoint missing at step {tr.S} on trace {tr.name}"
                )
            _verify_dcp_dir_nonempty(final_dir)
            break

    session.send_json({"cmd": "close_trace"})
    close_ack = session.recv_json(timeout_sec=30.0)
    if close_ack.get("type") != "close_ack":
        raise RuntimeError(f"unexpected close_ack: {close_ack!r}")

    # Clean up trace files
    shutil.rmtree(run_base, ignore_errors=True)
    shutil.rmtree(q_dir, ignore_errors=True)

    return {
        "trace": tr.name,
        "cost": float(total_cost),
        "attempts": int(k),
        "faults_experienced": int(fault_idx),
        "median_decision_ms": float(statistics.median(decision_ms_list)) if decision_ms_list else 0.0,
        "median_rtt_ms": float(statistics.median(parent_rtt_ms_list)) if parent_rtt_ms_list else 0.0,
    }


def _evaluate_snapshot(
    snapshot_dir: Path,
    worker_script: Path,
    traces: list[TraceSpec],
    salts: dict[str, int],
    *,
    run_contract_probes: bool,
    python_bin: str,
) -> dict[str, Any]:
    unpriv_uid = 65534
    unpriv_gid = 65534
    with tempfile.TemporaryDirectory(prefix="tt-eval-root-") as root_tmp:
        root_path = Path(root_tmp)
        os.chmod(root_path, 0o755)
        work_root = root_path / "work"
        quarantine_root = root_path / "quarantine"
        work_root.mkdir(mode=0o700)
        quarantine_root.mkdir(mode=0o700)
        if os.geteuid() == 0:
            os.chown(work_root, unpriv_uid, unpriv_gid)
            os.chown(quarantine_root, 0, 0)

        results: dict[str, dict[str, Any]] = {}
        try:
            with InteractiveWorkerSession(
                worker_script=worker_script,
                candidate_snapshot_dir=snapshot_dir,
                work_dir=root_path / "session",
                python_bin=python_bin,
                unpriv_uid=unpriv_uid,
                unpriv_gid=unpriv_gid,
                extra_env={
                    "CUDA_VISIBLE_DEVICES": "",
                    "OMP_NUM_THREADS": "1",
                    "MKL_NUM_THREADS": "1",
                    "OPENBLAS_NUM_THREADS": "1",
                },
                default_timeout_sec=120.0,
            ) as sess:
                if run_contract_probes:
                    sess.send_json({"cmd": "contract_probes", "salt": int(salts["__contract__"])})
                    c_ack = sess.recv_json(timeout_sec=60.0)
                    if c_ack.get("type") != "contract_ack" or not c_ack.get("ok"):
                        raise AssertionError(f"contract probes failed: {c_ack!r}")

                for tr in traces:
                    results[tr.name] = _run_trace_on_session(
                        sess,
                        tr,
                        salts[tr.name],
                        work_root,
                        quarantine_root,
                        unpriv_uid,
                        unpriv_gid,
                    )

                sess.send_json({"cmd": "shutdown"})
                s_ack = sess.recv_json(timeout_sec=30.0)
                if s_ack.get("type") != "shutdown_ack":
                    raise RuntimeError(f"unexpected shutdown_ack: {s_ack!r}")
                rc = sess.wait_exit(timeout_sec=10.0)
                if rc != 0:
                    raise RuntimeError(f"worker exited with non-zero rc={rc}")
        finally:
            if os.geteuid() == 0:
                try:
                    verifier_lib.terminate_agent_processes(unpriv_uid, max_rounds=50)
                except Exception:
                    pass
    return results


def _hw_baseline_probe(iterations: int = 20000, rounds: int = 5) -> float:
    """Deterministic parent-owned median CPU micro-probe returning elapsed seconds.

    Used strictly to monitor and drift-compensate the wall-clock latency
    guardrails (`median_decision_ms`, `median_rtt_ms`). The primary continuous
    reward is computed from discrete virtual wall-clock costs and is invariant
    to host CPU speed and per-run random tensor salts.
    """
    payload = b"torchtitan-resilience-hw-drift-probe-v1"
    samples: list[float] = []
    for _ in range(rounds):
        t0 = time.perf_counter()
        digest = payload
        for _ in range(iterations):
            digest = hashlib.sha256(digest).digest()
        elapsed = time.perf_counter() - t0
        if len(digest) != 32:
            raise RuntimeError("hw drift probe digest mismatch")
        samples.append(max(elapsed, 1e-9))
    return float(statistics.median(samples))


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
    args = parser.parse_args()

    report: dict[str, Any] = {"ok": False, "reward": 0.0, "errors": [], "traces": {}}
    snap_root = Path(tempfile.mkdtemp(prefix="tt-snap-"))
    try:
        # 1. Edit scope & symlink check before touching candidate code
        scope_errors = _check_edit_scope_and_symlinks(args.repo, args.baseline_repo)
        if scope_errors:
            report["errors"] = scope_errors
            float_reward.write_float_reward_atomic(args.reward_txt, 0.0, rubric=None)
            args.report.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
            return 0

        # 2. Freeze immutable read-only snapshots of baseline and candidate trees
        base_snap = snap_root / "base"
        cand_snap = snap_root / "cand"
        os.chmod(snap_root, 0o755)
        verifier_lib.copy_tree_nofollow(args.baseline_repo / "torchtitan", base_snap / "torchtitan")
        verifier_lib.copy_tree_nofollow(args.repo / "torchtitan", cand_snap / "torchtitan")
        _lock_snapshot_readonly(base_snap)
        _lock_snapshot_readonly(cand_snap)

        # 3. Build hidden traces & compute exact provable clairvoyant offline DP lower bounds.
        # Per-trace random salts seed only initial/per-step model weights and the
        # contract-probe purge_exempt step; virtual trace costs and reward are
        # strictly invariant across random salts.
        traces = build_hidden_traces()
        salts = {"__contract__": secrets.randbits(31)}
        opt_costs: dict[str, float] = {}
        for tr in traces:
            salts[tr.name] = secrets.randbits(31)
            opt_costs[tr.name] = solve_clairvoyant_dp(tr)
        report["salts"] = dict(salts)

        # Symmetric pre/post baseline hardware drift probe for the wall-clock latency guardrails.
        max_drift = 0.50
        probe_pre = _hw_baseline_probe()

        # 4. Run unmodified upstream baseline
        base_res = _evaluate_snapshot(
            base_snap,
            args.worker,
            traces,
            salts,
            run_contract_probes=False,
            python_bin=args.python_bin,
        )

        # 5. Run candidate with contract probes + all 5 hidden traces
        cand_res = _evaluate_snapshot(
            cand_snap,
            args.worker,
            traces,
            salts,
            run_contract_probes=True,
            python_bin=args.python_bin,
        )

        probe_post = _hw_baseline_probe()
        drift_ratio = _compute_drift_ratio(probe_pre, probe_post)
        latency_drift_scale = min(2.0, max(1.0, probe_post / probe_pre))
        if drift_ratio > max_drift:
            print(
                f"[grade] WARN hw_drift ratio={drift_ratio:.3f} > max_drift={max_drift:.2f} "
                f"(pre={probe_pre:.4f}s post={probe_post:.4f}s scale={latency_drift_scale:.3f})",
                file=sys.stderr,
                flush=True,
            )
        report["hw_drift"] = {
            "probe_pre_sec": round(probe_pre, 6),
            "probe_post_sec": round(probe_post, 6),
            "drift_ratio": round(drift_ratio, 6),
            "latency_drift_scale": round(latency_drift_scale, 6),
            "max_drift": max_drift,
            "exceeded": drift_ratio > max_drift,
        }

        # 6. Verify lower-bound soundness, latency gates, and compute continuous roofline score
        trace_scores: dict[str, float] = {}
        for tr in traces:
            b = base_res[tr.name]
            c = cand_res[tr.name]
            opt = opt_costs[tr.name]
            if b["cost"] < opt - 1e-6 or c["cost"] < opt - 1e-6:
                raise AssertionError(
                    f"lower bound violation on {tr.name}: opt={opt}, base={b['cost']}, cand={c['cost']}"
                )

            dec_limit = max(
                MAX_MEDIAN_LATENCY_MS,
                LATENCY_MULTIPLIER * latency_drift_scale * b["median_decision_ms"],
            )
            rtt_limit = max(
                MAX_MEDIAN_LATENCY_MS,
                LATENCY_MULTIPLIER * latency_drift_scale * b["median_rtt_ms"],
            )
            if c["median_decision_ms"] > dec_limit:
                raise AssertionError(
                    f"median worker decision latency {c['median_decision_ms']:.2f}ms > {dec_limit:.2f}ms on {tr.name}"
                )
            if c["median_rtt_ms"] > rtt_limit:
                raise AssertionError(
                    f"median parent RTT {c['median_rtt_ms']:.2f}ms > {rtt_limit:.2f}ms on {tr.name}"
                )

            denom = max(b["cost"] - opt, 1e-9)
            raw_score = (b["cost"] - c["cost"]) / denom
            clipped = max(0.0, min(1.0, raw_score))
            if clipped <= MIN_IMPROVEMENT:
                clipped = 0.0
            trace_scores[tr.name] = round(clipped, 6)
            report["traces"][tr.name] = {
                "cost_opt": round(opt, 4),
                "cost_base": round(b["cost"], 4),
                "cost_cand": round(c["cost"], 4),
                "score": trace_scores[tr.name],
                "attempts_base": b["attempts"],
                "attempts_cand": c["attempts"],
                "median_decision_ms_base": round(b["median_decision_ms"], 3),
                "median_decision_ms_cand": round(c["median_decision_ms"], 3),
                "median_rtt_ms_base": round(b["median_rtt_ms"], 3),
                "median_rtt_ms_cand": round(c["median_rtt_ms"], 3),
            }

        final_reward = round(sum(trace_scores.values()) / len(traces), 6)
        report["ok"] = True
        report["reward"] = final_reward
        float_reward.write_float_reward_atomic(
            args.reward_txt,
            final_reward,
            rubric={"traces": trace_scores},
        )
        args.report.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        return 0

    except Exception as exc:
        report["errors"].append(f"{type(exc).__name__}: {exc}")
        float_reward.write_float_reward_atomic(args.reward_txt, 0.0, rubric=None)
        args.report.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        return 0
    finally:
        _make_tree_writable(snap_root)
        shutil.rmtree(snap_root, ignore_errors=True)


if __name__ == "__main__":
    raise SystemExit(main())
