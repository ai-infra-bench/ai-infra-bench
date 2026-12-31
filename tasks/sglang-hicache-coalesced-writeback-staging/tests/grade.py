#!/usr/bin/env python3
"""Trusted root grader for sglang-hicache-coalesced-writeback-staging.

Architecture:
- Snapshots candidate `/workspace/sglang/python` via strict `copy_tree_nofollow(..., strict=True)`.
- Allocates a single parent-owned `memfd` backing all host KV pools, maps it directly in
  the trusted root parent, and passes the descriptor to an unprivileged uid=65534 worker
  (`setpriv --no-new-privs`, `env -i`, `python3 -I`) over bidirectional parent-owned
  `O_CLOEXEC` pipes (`verifier_pipe.create_cloexec_pipe`).
- ZERO secrets (`canary_seed`, `sample_seed`, `salt`, `sample_specs`) and ZERO digest
  computations exist in the candidate worker process. Every timed round stamps uniform
  poison + per-page canaries directly in the parent `memfd`, sends only fresh `os.urandom`
  `(data_seed, map_seed)` inside the parent-timed window `[t0, t1]`, and directly hashes
  raw written host pages and untouched gap/canary pages from the parent `memfd` inside
  that exact same timed window immediately upon worker ACK.
- Enforces:
  1. Zero foreign `agent` / `nobody` processes (excluding only the exact active worker PID,
     zero descendant exemption) before the reference probe, before every timed workload, and
     after fail-closed UID-65534 teardown before the post hardware probe.
  2. Bit-exact full-byte KV write-back + `load_to_device_per_layer` round-trip across
     MHA `page_first` (`page_size=1`, `page_size=16`), MHA `page_unified`, and MLA
     `page_first`, covering ascending, gapped multi-run, descending, and permuted host
     orders, partial tail chunks, and `int32`/`int64` device indices.
  3. Strict <= 64 MiB small-page GPU staging budget (verified both via exact tensor sizes
     and authoritative parent-side NVML v2 VRAM monitoring across wide-staging, device and
     host pool allocations, timed execution, post-correctness residual VRAM, and full worker
     lifetime), 64-page floor for large pages, fixed `--hicache-size` host-capacity capping,
     and zero scratch reservation for strided (non-contiguous) device rows.
  4. Interleaved pre/mid/post GPU PCIe D2H (<= 3%) and native CUDA launch (<= 25%)
     hardware drift checks, plus a physical PCIe ceiling floor (`cand_pool_ms >= 0.85 * ceil_pool_ms`),
     in-process clock-tamper detection, verifier-output integrity verification, and kernel
     `memfd` sealing (`MFD_CLOEXEC | MFD_ALLOW_SEALING`, `F_SEAL_SHRINK | F_SEAL_GROW`,
     plus post-teardown `F_SEAL_WRITE | F_SEAL_SEAL`).
  5. Smooth monotonic normalized PCIe bandwidth roofline (`bw_eff ** gamma`, where
     `bw_eff = (1/cand - 1/base) / (1/ceil - 1/base)`) anchored between unmodified Base
     (native per-page D2H + 64-page staging) and the aligned physical bulk PCIe D2H ceiling
     (both including the identical GPU fill, mapping, and parent `memfd` digest work as
     timed candidate rounds), gated by a >= 1.25x acceleration floor over Base so
     unmodified or clock-spoofed candidates score 0.0.
- Atomically publishes deterministic continuous [0, 1] rewards at mode 0644 (unlinking
  `rubric.json` on any failure).
"""

from __future__ import annotations

import argparse
import ctypes
import fcntl
import gc
import hashlib
import importlib.util
import json
import math
import mmap
import os
from pathlib import Path
import pwd
import secrets
import selectors
import shutil
import signal
import statistics
import struct
import subprocess
import sys
import tempfile
import threading
import time
from typing import Any

import numpy as np
import pynvml
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import float_reward
import verifier_lib
import verifier_pipe

SCRATCH_BUDGET_BYTES = 64 << 20  # 64 MiB strict K+V GPU scratch ceiling for small pages
MAX_STAGING_TOKENS = 4096
MIN_STAGING_PAGES = 64

# Single parent-owned memfd size backing host KV pools + correctness roundtrip readback.
# Largest host pool is ~1084 MiB (ps1_32L8H_gapped: 8270 tok * 32L * 8H * 128D * 2B * 2).
MEMFD_BYTES = 1200 << 20
_MFD_CLOEXEC = getattr(os, "MFD_CLOEXEC", 0x0001)
_MFD_ALLOW_SEALING = getattr(os, "MFD_ALLOW_SEALING", 0x0002)
_F_ADD_SEALS = getattr(fcntl, "F_ADD_SEALS", 1033)
_F_GET_SEALS = getattr(fcntl, "F_GET_SEALS", 1034)
_F_SEAL_SEAL = getattr(fcntl, "F_SEAL_SEAL", 0x0001)
_F_SEAL_SHRINK = getattr(fcntl, "F_SEAL_SHRINK", 0x0002)
_F_SEAL_GROW = getattr(fcntl, "F_SEAL_GROW", 0x0004)
_F_SEAL_WRITE = getattr(fcntl, "F_SEAL_WRITE", 0x0008)

# Authoritative parent-side NVML v2 VRAM ceilings:
# - Tight 96 MiB delta limit (64 MiB budget + 32 MiB CUDA allocator rounding) on wide staging,
#   host-pool allocation overhead, and timed-round spikes.
# - Device-pool allocation allowance (192 MiB above exact tensor bytes for 64-tensor PyTorch
#   segment rounding while catching hidden scratch allocated inside MHATokenToKVPool).
# - Post-correctness residual VRAM growth cap (448 MiB above post-import baseline to allow
#   legitimate CUDA driver JIT cubin + stream context loading ~288-358 MiB while catching
#   persistent hidden scratch buffers).
# - Full-worker-lifetime peak VRAM cap (2650 MiB; honest oracle/alt peak at 2422-2492 MiB,
#   whereas unbounded 2048 MiB scratch pushes lifetime VRAM above 4400 MiB).
NVML_SCRATCH_DELTA_LIMIT_BYTES = 96 << 20
NVML_DEV_POOL_ROUNDING_ALLOWANCE_BYTES = 192 << 20
NVML_POST_CORR_RESIDUAL_LIMIT_BYTES = 448 << 20
NVML_LIFETIME_PEAK_LIMIT_BYTES = 2650 << 20
CUDA_SCRATCH_DELTA_LIMIT_BYTES = 72 << 20  # 64 MiB + 8 MiB PyTorch block rounding

ROOFLINE_DRIFT_LIMIT = 0.03  # <= 3% max bulk PCIe D2H drift across pre/mid/post
LAUNCH_DRIFT_LIMIT = 0.25  # <= 25% max native CPU-launch drift across pre/mid/post
PHYSICAL_CEILING_FLOOR_RATIO = 0.85  # fail closed if cand_pool_ms < 0.85 * ceil_pool_ms
# Smooth monotonic PCIe bandwidth-efficiency exponent (anchors oracle ~0.61, alt ~0.72, >=28% headroom to 1.0)
ROOFLINE_SCORE_GAMMA = 4.8

# Timed workloads: (name, layer_num, head_num, head_dim, page_size, num_pages, order_mode, num_gaps, rounds)
# 15 fresh randomized rounds per workload with symmetric steady-state median (median of fastest 5 of 15)
# rejects transient shared-host bursts while requiring sustained speed across >= 3 rounds
# and verifying parent-computed salted blake2b digests on ALL 15 rounds.
TIMED_WORKLOADS: tuple[tuple[str, int, int, int, int, int, str, int, int], ...] = (
    ("ps1_32L8H_contig", 32, 8, 128, 1, 8192 + 13, "ascending", 0, 15),
    ("ps1_32L8H_gapped", 32, 8, 128, 1, 8192 + 13, "gapped", 31, 15),
    ("ps1_16L2H_4096tok", 16, 2, 128, 1, 32768 + 19, "ascending", 0, 15),
    ("ps2_32L4H_gapped", 32, 4, 128, 2, 8192 + 7, "gapped", 15, 15),
)

_KEEPALIVE_CMDS = {
    ("sleep", "infinity"),
    ("/bin/sleep", "infinity"),
    ("/usr/bin/sleep", "infinity"),
}
_ROSETTA_PREFIX = "/run/rosetta/rosetta"
_ROSETTA_KEEPALIVE_CMDS = {
    (_ROSETTA_PREFIX, "/bin/sleep", "sleep", "infinity"),
    (_ROSETTA_PREFIX, "/usr/bin/sleep", "sleep", "infinity"),
    (_ROSETTA_PREFIX, "/bin/sleep", "/bin/sleep", "infinity"),
    (_ROSETTA_PREFIX, "/usr/bin/sleep", "/usr/bin/sleep", "infinity"),
}

_HDR_STRUCT = struct.Struct(">Q")
_MAX_RESP_BYTES = 64 * 1024 * 1024
_WORKER_BOOTSTRAP = """
import runpy
import sys

worker_script, snapshot_dir, cmd_fd, obs_fd, shm_fd, shm_bytes = sys.argv[1:7]
sys.path.append(snapshot_dir)
sys.argv = [worker_script, cmd_fd, obs_fd, shm_fd, shm_bytes]
runpy.run_path(worker_script, run_name="__main__")
""".strip()


def _steady_ms(samples: list[float]) -> float:
    """Symmetric steady-state latency: median of the fastest 5 rounds (or lower half if <10)."""
    ordered = sorted(samples)
    window = min(5, max(1, (len(ordered) + 1) // 2))
    return float(statistics.median(ordered[:window]))


# ---------------------------------------------------------------------------
# Process hygiene & zero-foreign-process gate (fail-closed)
# ---------------------------------------------------------------------------


def _proc_stat(pid: int) -> tuple[str, int, int] | None:
    try:
        text = Path(f"/proc/{pid}/stat").read_text(encoding="utf-8", errors="replace")
        rp = text.rfind(")")
        if rp == -1:
            return None
        fields = text[rp + 2 :].split()
        return fields[0], int(fields[1]), int(fields[19])
    except (OSError, IndexError, ValueError):
        return None


def _proc_cmdline(pid: int) -> tuple[str, ...]:
    try:
        raw = Path(f"/proc/{pid}/cmdline").read_bytes()
    except OSError:
        return ()
    if not raw:
        return ()
    parts = [chunk.decode("utf-8", "replace") for chunk in raw.split(b"\x00")]
    while parts and parts[-1] == "":
        parts.pop()
    return tuple(parts)


def _proc_uids(pid: int) -> set[int]:
    try:
        text = Path(f"/proc/{pid}/status").read_text(encoding="utf-8", errors="ignore")
    except OSError:
        return set()
    for line in text.splitlines():
        if line.startswith("Uid:"):
            try:
                return {int(v) for v in line.split()[1:]}
            except ValueError:
                return set()
    return set()


def _proc_ppid(pid: int) -> int | None:
    st = _proc_stat(pid)
    return st[1] if st is not None else None


def _is_descendant_of(pid: int, ancestor: int) -> bool:
    cur = pid
    for _ in range(32):
        pp = _proc_ppid(cur)
        if pp is None or pp <= 1:
            return False
        if pp == ancestor:
            return True
        cur = pp
    return False


def _is_exited(pid: int) -> bool:
    try:
        tids = [tid for tid in os.listdir(f"/proc/{pid}/task") if tid.isdigit()]
    except OSError:
        st = _proc_stat(pid)
        return st is not None and st[0] == "Z"
    states = []
    for tid in tids:
        try:
            text = Path(f"/proc/{pid}/task/{tid}/stat").read_text(encoding="utf-8", errors="replace")
            rp = text.rfind(")")
            states.append(text[rp + 2 :].split()[0] if rp != -1 else None)
        except (OSError, IndexError):
            states.append(None)
    return bool(states) and all(s == "Z" for s in states)


def _is_keepalive(pid: int, pid1_start: int | None, pid1_cmd: tuple[str, ...]) -> bool:
    st = _proc_stat(pid)
    if pid1_start is None or st is None or st[1] != 1 or not 0 <= st[2] - pid1_start <= 1000:
        return False
    argv = _proc_cmdline(pid)
    if argv in _KEEPALIVE_CMDS:
        return True
    if argv in _ROSETTA_KEEPALIVE_CMDS:
        return bool(pid1_cmd) and pid1_cmd[0] == _ROSETTA_PREFIX
    return False


def _assert_zero_foreign_processes(allowed_pids: set[int]) -> str | None:
    """Return a fail-closed error string if any unexpected `agent` or `nobody` (65534) process is alive.

    Strictly checks exact PID membership in `allowed_pids` (ZERO descendant exemption):
    candidate code is never permitted to spawn background child processes or helpers.
    """
    target_uids = {65534}
    try:
        target_uids.add(pwd.getpwnam("agent").pw_uid)
    except KeyError:
        pass
    pid1_st = _proc_stat(1)
    pid1_start = pid1_st[2] if pid1_st is not None else None
    pid1_cmd = _proc_cmdline(1)

    offenders: list[str] = []
    for entry in os.listdir("/proc"):
        if not entry.isdigit() or entry == "1":
            continue
        pid = int(entry)
        if pid in allowed_pids:
            continue
        uids = _proc_uids(pid)
        if not (uids & target_uids):
            continue
        if _is_exited(pid) or _is_keepalive(pid, pid1_start, pid1_cmd):
            continue
        offenders.append(f"pid={pid} uids={sorted(uids)} cmd={' '.join(_proc_cmdline(pid)[:4])!r}")

    if offenders:
        return "foreign_uid_process_detected: " + "; ".join(offenders[:8])
    return None


def terminate_agent_processes(target_uid: int = 65534, *, include_agent: bool = True) -> str | None:
    """Convergently SIGKILL all live non-keepalive processes owned by target_uid (and optionally `agent`).

    Zero SIGSTOP/SIGCONT; returns None on clean convergence (2 consecutive zero scans),
    or a `foreign_uid_process_detected:` error string if any process survives.
    """
    target_uids = {int(target_uid)}
    if include_agent:
        try:
            target_uids.add(pwd.getpwnam("agent").pw_uid)
        except KeyError:
            pass
    pid1_st = _proc_stat(1)
    pid1_start = pid1_st[2] if pid1_st is not None else None
    pid1_cmd = _proc_cmdline(1)

    clean = 0
    last_targets: list[int] = []
    for _ in range(40):
        targets: list[int] = []
        for entry in os.listdir("/proc"):
            if not entry.isdigit() or entry == "1":
                continue
            pid = int(entry)
            if not (_proc_uids(pid) & target_uids):
                continue
            if _is_exited(pid) or _is_keepalive(pid, pid1_start, pid1_cmd):
                continue
            targets.append(pid)
        if not targets:
            clean += 1
            if clean >= 2:
                return None
        else:
            clean = 0
            last_targets = targets
            for pid in targets:
                try:
                    os.kill(pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
        time.sleep(0.05)
    return f"foreign_uid_process_detected: unable to terminate pids={last_targets[:8]}"


# ---------------------------------------------------------------------------
# Trusted pure-NumPy reference helpers & parent memfd views
# ---------------------------------------------------------------------------


def _build_page_mapping_ref(
    *,
    order_mode: str,
    num_pages: int,
    pool_pages: int,
    host_pool_pages: int,
    map_seed: int,
    num_gaps: int = 0,
) -> tuple[np.ndarray, np.ndarray, list[int]]:
    rng = np.random.default_rng(int(map_seed) & 0xFFFFFFFFFFFFFFFF)
    dev_pages = rng.permutation(pool_pages)[:num_pages].astype(np.int64)

    if order_mode == "ascending":
        max_lead = max(1, min(16, host_pool_pages - num_pages - 2))
        lead = int(rng.integers(1, max_lead + 1))
        host_pages = np.arange(lead, lead + num_pages, dtype=np.int64)
        canary_pages = [0, lead - 1, lead + num_pages]
    elif order_mode == "descending":
        max_lead = max(1, min(16, host_pool_pages - num_pages - 2))
        lead = int(rng.integers(1, max_lead + 1))
        host_pages = np.arange(lead + num_pages - 1, lead - 1, -1, dtype=np.int64)
        canary_pages = [0, lead - 1, lead + num_pages]
    elif order_mode == "gapped":
        gaps = max(1, int(num_gaps))
        if gaps >= num_pages:
            gaps = max(1, num_pages // 2)
        cuts = sorted(rng.choice(np.arange(1, num_pages), size=gaps, replace=False).tolist())
        lead = int(rng.integers(1, max(2, min(8, host_pool_pages - num_pages - gaps - 2))))
        host_list: list[int] = []
        gap_list: list[int] = [0]
        if lead - 1 > 0:
            gap_list.append(lead - 1)
        cur_host = lead
        prev_cut = 0
        for cut in cuts:
            run_len = cut - prev_cut
            host_list.extend(range(cur_host, cur_host + run_len))
            cur_host += run_len
            gap_list.append(cur_host)
            cur_host += 1
            prev_cut = cut
        tail_len = num_pages - prev_cut
        host_list.extend(range(cur_host, cur_host + tail_len))
        cur_host += tail_len
        gap_list.append(cur_host)
        host_pages = np.asarray(host_list, dtype=np.int64)
        canary_pages = sorted(set(gap_list))
    elif order_mode == "permuted":
        avail = np.arange(1, host_pool_pages - 1, dtype=np.int64)
        chosen = rng.choice(avail, size=num_pages, replace=False).astype(np.int64)
        written_set = set(chosen.tolist())
        canary_pages = [0, host_pool_pages - 1]
        for p in range(1, host_pool_pages - 1):
            if p not in written_set:
                canary_pages.append(p)
                if len(canary_pages) >= 64:
                    break
        host_pages = chosen
    else:
        raise ValueError(f"unknown order_mode: {order_mode!r}")

    canary_pages = sorted(p for p in set(canary_pages) if 0 <= p < host_pool_pages)
    return dev_pages, host_pages, canary_pages


def _select_sample_specs_ref(
    *,
    num_pages: int,
    num_layers: int,
    sample_seed: int,
    num_random_samples: int,
) -> list[tuple[int, int]]:
    rng = np.random.default_rng(int(sample_seed) & 0xFFFFFFFFFFFFFFFF)
    specs: list[tuple[int, int]] = []
    fixed_idxs = sorted(
        {
            0,
            min(1, num_pages - 1),
            num_pages // 2,
            max(0, num_pages // 2 - 1),
            max(0, num_pages - 3),
            max(0, num_pages - 2),
            num_pages - 1,
        }
    )
    for idx in fixed_idxs:
        l_a = int(rng.integers(0, num_layers))
        l_b = (l_a + num_layers // 2) % num_layers
        specs.append((idx, 0))
        specs.append((idx, num_layers - 1))
        if l_a not in (0, num_layers - 1):
            specs.append((idx, l_a))
        if l_b not in (0, num_layers - 1, l_a):
            specs.append((idx, l_b))
    for _ in range(num_random_samples):
        idx = int(rng.integers(0, num_pages))
        layer = int(rng.integers(0, num_layers))
        specs.append((idx, layer))
    return specs


def _expected_page_layer_kv(
    dev_page: int,
    layer: int,
    page_size: int,
    elem_dim: int,
    data_seed: int,
    e_idx_np: np.ndarray,
    base_e_np: np.ndarray,
) -> tuple[bytes, bytes]:
    seed = int(data_seed) & 0xFFFFFFFFFFFFFFFF
    a_t = (seed & 0xFFFF) | 1
    b_t = ((seed >> 16) & 0xFFFF) | 1
    d_l = ((seed >> 48) & 0xFFFF) | 1

    t = np.arange(dev_page * page_size, (dev_page + 1) * page_size, dtype=np.int32)
    row = (((t * a_t + b_t) ^ ((t >> 3) * 0x45D9)) & 0x7FFF)[:, None]
    col_k = (((base_e_np + (layer * 2) * d_l + 0x1357) & 0x7FFF))[None, :]
    col_v = (((base_e_np + (layer * 2 + 1) * d_l + 0x1357) & 0x7FFF))[None, :]
    k_i16 = np.bitwise_xor(row, col_k).astype(np.int16)
    v_i16 = np.bitwise_xor(row, col_v).astype(np.int16)
    return k_i16.tobytes(), v_i16.tobytes()


def _canary_fill_value_ref(page: int, comp: int, canary_seed: int) -> int:
    mix = ((int(canary_seed) & 0xFFFF) ^ ((page * 0x9E37 + comp * 0x517C) & 0xFFFF)) & 0x7FFF
    return int(mix | 0x4000)


def _view_from_shm_desc(
    parent_mm: mmap.mmap,
    desc: dict[str, Any],
    *,
    expected_itemsize: int = 2,
    require_contiguous: bool = False,
) -> np.ndarray:
    offset = int(desc["offset"])
    nbytes = int(desc["nbytes"])
    shape = tuple(int(s) for s in desc["shape"])
    strides = tuple(int(st) for st in desc["strides"])
    itemsize = int(desc["itemsize"])
    if itemsize != expected_itemsize:
        raise ValueError(f"unexpected host buffer itemsize={itemsize} != {expected_itemsize}")
    if require_contiguous and not bool(desc.get("is_contiguous", False)):
        raise ValueError(f"expected contiguous host buffer, got strides={strides} for shape={shape}")
    if offset < 0 or nbytes <= 0 or offset + nbytes > MEMFD_BYTES:
        raise ValueError(f"host buffer descriptor out of memfd bounds: offset={offset}, nbytes={nbytes}")
    byte_strides = tuple(st * itemsize for st in strides)
    return np.ndarray(shape=shape, dtype=np.int16, buffer=parent_mm, offset=offset, strides=byte_strides)


def _check_disjoint_ranges(ranges: list[tuple[str, int, int]]) -> None:
    ordered = sorted(ranges, key=lambda x: x[1])
    for i in range(len(ordered) - 1):
        n1, s1, e1 = ordered[i]
        n2, s2, _ = ordered[i + 1]
        if e1 > s2:
            raise ValueError(f"memfd buffers overlap: {n1}[{s1}:{e1}] vs {n2}[{s2}:...]")


def _hash_parent_mha_host(
    k_host_i16: np.ndarray,
    v_host_i16: np.ndarray,
    *,
    host_pages: np.ndarray,
    canary_pages: list[int],
    page_size: int,
    sample_specs: list[tuple[int, int]] | None,
    salt: bytes,
    full_hash: bool,
) -> tuple[str, str]:
    hw = hashlib.blake2b(key=salt, digest_size=32)
    hc = hashlib.blake2b(key=salt, digest_size=32)
    if full_hash:
        for p in host_pages.tolist():
            s = p * page_size
            e = s + page_size
            hw.update(np.ascontiguousarray(k_host_i16[s:e]))
            hw.update(np.ascontiguousarray(v_host_i16[s:e]))
    else:
        assert sample_specs is not None
        for idx, layer in sample_specs:
            p = int(host_pages[idx])
            s = p * page_size
            e = s + page_size
            hw.update(np.ascontiguousarray(k_host_i16[s:e, layer]))
            hw.update(np.ascontiguousarray(v_host_i16[s:e, layer]))
    for cp in canary_pages:
        s = cp * page_size
        e = s + page_size
        hc.update(np.ascontiguousarray(k_host_i16[s:e]))
        hc.update(np.ascontiguousarray(v_host_i16[s:e]))
    return hw.hexdigest(), hc.hexdigest()


def _compute_expected_digests_ref(
    *,
    dev_pages: np.ndarray,
    canary_pages: list[int],
    layer_num: int,
    page_size: int,
    elem_dim: int,
    data_seed: int,
    canary_seed: int,
    salt: bytes,
    sample_specs: list[tuple[int, int]] | None,
    full_hash: bool = False,
) -> tuple[str, str]:
    seed = int(data_seed) & 0xFFFFFFFFFFFFFFFF
    c_e = ((seed >> 32) & 0xFFFF) | 1
    e_idx_np = np.arange(elem_dim, dtype=np.int32)
    base_e_np = (e_idx_np * c_e) ^ ((e_idx_np >> 2) * 0x27D4)

    hw = hashlib.blake2b(key=salt, digest_size=32)
    hc = hashlib.blake2b(key=salt, digest_size=32)

    if full_hash:
        a_t = (seed & 0xFFFF) | 1
        b_t = ((seed >> 16) & 0xFFFF) | 1
        d_l = ((seed >> 48) & 0xFFFF) | 1
        layers = np.arange(layer_num, dtype=np.int32)
        col_k_all = ((base_e_np[None, :] + (layers[:, None] * 2) * d_l + 0x1357) & 0x7FFF)
        col_v_all = ((base_e_np[None, :] + (layers[:, None] * 2 + 1) * d_l + 0x1357) & 0x7FFF)
        for dp in dev_pages.tolist():
            t = np.arange(dp * page_size, (dp + 1) * page_size, dtype=np.int32)
            row = (((t * a_t + b_t) ^ ((t >> 3) * 0x45D9)) & 0x7FFF)[:, None, None]
            k_page = np.bitwise_xor(row, col_k_all[None, :, :]).astype(np.int16)
            v_page = np.bitwise_xor(row, col_v_all[None, :, :]).astype(np.int16)
            hw.update(k_page.tobytes())
            hw.update(v_page.tobytes())
    else:
        assert sample_specs is not None
        for idx, layer in sample_specs:
            kb, vb = _expected_page_layer_kv(
                int(dev_pages[idx]), layer, page_size, elem_dim, data_seed, e_idx_np, base_e_np
            )
            hw.update(kb)
            hw.update(vb)

    page_numel = page_size * layer_num * elem_dim
    for cp in canary_pages:
        k_fill = np.full(page_numel, _canary_fill_value_ref(cp, 0, canary_seed), dtype=np.int16)
        v_fill = np.full(page_numel, _canary_fill_value_ref(cp, 1, canary_seed), dtype=np.int16)
        hc.update(k_fill.tobytes())
        hc.update(v_fill.tobytes())
    return hw.hexdigest(), hc.hexdigest()


def _compute_expected_mla_digests_ref(
    *,
    dev_pages: np.ndarray,
    canary_pages: list[int],
    layer_num: int,
    page_size: int,
    elem_dim: int,
    data_seed: int,
    canary_seed: int,
    salt: bytes,
) -> tuple[str, str, str]:
    seed = int(data_seed) & 0xFFFFFFFFFFFFFFFF
    a_t = (seed & 0xFFFF) | 1
    b_t = ((seed >> 16) & 0xFFFF) | 1
    c_e = ((seed >> 32) & 0xFFFF) | 1
    d_l = ((seed >> 48) & 0xFFFF) | 1
    e_idx_np = np.arange(elem_dim, dtype=np.int32)
    base_e_np = (e_idx_np * c_e) ^ ((e_idx_np >> 2) * 0x27D4)
    layers = np.arange(layer_num, dtype=np.int32)
    col_kv_all = ((base_e_np[None, :] + (layers[:, None] * 2) * d_l + 0x1357) & 0x7FFF)

    hw = hashlib.blake2b(key=salt, digest_size=32)
    hc = hashlib.blake2b(key=salt, digest_size=32)
    hr = hashlib.blake2b(key=salt, digest_size=32)

    for dp in dev_pages.tolist():
        t = np.arange(dp * page_size, (dp + 1) * page_size, dtype=np.int32)
        row = (((t * a_t + b_t) ^ ((t >> 3) * 0x45D9)) & 0x7FFF)[:, None, None]
        # Host layout: (page_size, layer_num, elem_dim)
        kv_page = np.bitwise_xor(row, col_kv_all[None, :, :]).astype(np.int16)
        hw.update(kv_page.tobytes())
        # Roundtrip readback layout: (layer_num, page_size, elem_dim)
        hr.update(np.ascontiguousarray(np.transpose(kv_page, (1, 0, 2))).tobytes())

    page_numel = page_size * layer_num * elem_dim
    for cp in canary_pages:
        kv_fill = np.full(page_numel, _canary_fill_value_ref(cp, 0, canary_seed), dtype=np.int16)
        hc.update(kv_fill.tobytes())

    return hw.hexdigest(), hc.hexdigest(), hr.hexdigest()


def _compute_expected_roundtrip_digest_ref(
    *,
    dev_pages: np.ndarray,
    layer_num: int,
    page_size: int,
    elem_dim: int,
    data_seed: int,
    salt: bytes,
) -> str:
    seed = int(data_seed) & 0xFFFFFFFFFFFFFFFF
    c_e = ((seed >> 32) & 0xFFFF) | 1
    e_idx_np = np.arange(elem_dim, dtype=np.int32)
    base_e_np = (e_idx_np * c_e) ^ ((e_idx_np >> 2) * 0x27D4)
    hr = hashlib.blake2b(key=salt, digest_size=32)
    for dp in dev_pages.tolist():
        for l in range(layer_num):
            kb, vb = _expected_page_layer_kv(
                dp, l, page_size, elem_dim, data_seed, e_idx_np, base_e_np
            )
            hr.update(kb)
            hr.update(vb)
    return hr.hexdigest()


# ---------------------------------------------------------------------------
# Trusted parent-side PCIe & CPU-launch probes + aligned ceiling & baseline
# ---------------------------------------------------------------------------


def _find_cudart_path() -> str:
    for lib_name in ("libcudart.so", "libcudart.so.13", "libcudart.so.12"):
        try:
            ctypes.CDLL(lib_name)
            return lib_name
        except OSError:
            continue
    nv_spec = importlib.util.find_spec("nvidia")
    if nv_spec and nv_spec.submodule_search_locations:
        for loc in nv_spec.submodule_search_locations:
            for p in Path(loc).rglob("libcudart.so*"):
                if p.is_file():
                    try:
                        ctypes.CDLL(str(p))
                        return str(p)
                    except OSError:
                        continue
    raise RuntimeError("failed to load libcudart in trusted parent")


def _compile_native_d2h_helper(helper_dir: Path) -> tuple[ctypes.CDLL, Any, Any]:
    cudart_path = _find_cudart_path()
    src_c = helper_dir / "parent_d2h.c"
    so_path = helper_dir / "parent_d2h.so"
    src_c.write_text(
        """
#include <stdint.h>
#include <stddef.h>
#include <dlfcn.h>

typedef int (*cudaMemcpyAsync_fn)(void*, const void*, size_t, int, void*);

int run_base_per_page_d2h(
    void* cudart_handle,
    uint64_t k_host_base,
    uint64_t v_host_base,
    uint64_t k_stage_base,
    uint64_t v_stage_base,
    const int64_t* host_pages,
    int64_t num_pages,
    int64_t chunk_pages,
    size_t page_bytes,
    void* stream
) {
    cudaMemcpyAsync_fn fn = (cudaMemcpyAsync_fn)dlsym(cudart_handle, "cudaMemcpyAsync");
    if (!fn) return -1;
    for (int64_t begin = 0; begin < num_pages; begin += chunk_pages) {
        int64_t chunk = num_pages - begin;
        if (chunk > chunk_pages) chunk = chunk_pages;
        for (int64_t po = 0; po < chunk; ++po) {
            int64_t hp = host_pages[begin + po];
            int rc = fn(
                (void*)(k_host_base + (size_t)hp * page_bytes),
                (const void*)(k_stage_base + (size_t)po * page_bytes),
                page_bytes,
                2,
                stream
            );
            if (rc != 0) return rc;
        }
        for (int64_t po = 0; po < chunk; ++po) {
            int64_t hp = host_pages[begin + po];
            int rc = fn(
                (void*)(v_host_base + (size_t)hp * page_bytes),
                (const void*)(v_stage_base + (size_t)po * page_bytes),
                page_bytes,
                2,
                stream
            );
            if (rc != 0) return rc;
        }
    }
    return 0;
}

int run_tiny_launch_probe(
    void* cudart_handle,
    uint64_t dst_ptr,
    uint64_t src_ptr,
    int64_t count,
    size_t copy_bytes,
    void* stream
) {
    cudaMemcpyAsync_fn fn = (cudaMemcpyAsync_fn)dlsym(cudart_handle, "cudaMemcpyAsync");
    if (!fn) return -1;
    for (int64_t i = 0; i < count; ++i) {
        int rc = fn((void*)dst_ptr, (const void*)src_ptr, copy_bytes, 2, stream);
        if (rc != 0) return rc;
    }
    return 0;
}
""",
        encoding="utf-8",
    )
    subprocess.run(
        ["g++", "-O3", "-shared", "-fPIC", "-x", "c", str(src_c), "-o", str(so_path), "-ldl"],
        check=True,
    )
    cudart_lib = ctypes.CDLL(cudart_path, mode=ctypes.RTLD_GLOBAL)
    helper_lib = ctypes.CDLL(str(so_path))

    run_base_fn = helper_lib.run_base_per_page_d2h
    run_base_fn.argtypes = [
        ctypes.c_void_p,
        ctypes.c_uint64,
        ctypes.c_uint64,
        ctypes.c_uint64,
        ctypes.c_uint64,
        ctypes.c_void_p,
        ctypes.c_int64,
        ctypes.c_int64,
        ctypes.c_size_t,
        ctypes.c_void_p,
    ]
    run_base_fn.restype = ctypes.c_int

    run_launch_fn = helper_lib.run_tiny_launch_probe
    run_launch_fn.argtypes = [
        ctypes.c_void_p,
        ctypes.c_uint64,
        ctypes.c_uint64,
        ctypes.c_int64,
        ctypes.c_size_t,
        ctypes.c_void_p,
    ]
    run_launch_fn.restype = ctypes.c_int

    return cudart_lib, run_base_fn, run_launch_fn


def _measure_hardware_probes_ms(
    device: torch.device,
    cudart_lib: ctypes.CDLL,
    run_launch_fn: Any,
    probe_mib: int = 512,
    reps: int = 6,
) -> tuple[float, float]:
    """Measure BOTH bulk PCIe D2H latency AND CPU-bound CUDA launch latency for drift detection."""
    n_elems = (probe_mib << 20) // 2
    src = torch.empty((n_elems,), dtype=torch.bfloat16, device=device)
    src.fill_(1.0)
    dst = torch.empty((n_elems,), dtype=torch.bfloat16, device="cpu", pin_memory=True)
    for _ in range(2):
        dst.copy_(src, non_blocking=True)
    torch.cuda.synchronize()
    pcie_times: list[float] = []
    for _ in range(reps):
        t0 = time.perf_counter()
        dst.copy_(src, non_blocking=True)
        torch.cuda.synchronize()
        pcie_times.append((time.perf_counter() - t0) * 1000.0)

    # Native CPU-launch probe (4096 tiny 64B cudaMemcpyAsync calls) detects CPU contention
    # that could otherwise bias base_ms without moving bulk PCIe bandwidth.
    stream_ptr = ctypes.c_void_p(torch.cuda.current_stream().cuda_stream)
    tiny_src = torch.empty((64,), dtype=torch.uint8, device=device)
    tiny_dst = torch.empty((64,), dtype=torch.uint8, device="cpu", pin_memory=True)
    rc = run_launch_fn(
        ctypes.c_void_p(cudart_lib._handle),
        int(tiny_dst.data_ptr()),
        int(tiny_src.data_ptr()),
        512,
        64,
        stream_ptr,
    )
    if rc != 0:
        raise RuntimeError(f"launch probe warmup failed: {rc}")
    torch.cuda.synchronize()
    launch_times: list[float] = []
    for _ in range(12):
        t0 = time.perf_counter()
        rc = run_launch_fn(
            ctypes.c_void_p(cudart_lib._handle),
            int(tiny_dst.data_ptr()),
            int(tiny_src.data_ptr()),
            4096,
            64,
            stream_ptr,
        )
        if rc != 0:
            raise RuntimeError(f"launch probe failed: {rc}")
        torch.cuda.synchronize()
        launch_times.append((time.perf_counter() - t0) * 1000.0)

    del src, dst, tiny_src, tiny_dst
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.synchronize()
    return float(statistics.median(pcie_times)), _steady_ms(launch_times)


def _measure_parent_ceiling_and_baseline_ms(
    *,
    layer_num: int,
    head_num: int,
    head_dim: int,
    page_size: int,
    num_pages: int,
    order_mode: str,
    num_gaps: int,
    rounds: int,
    device: torch.device,
    cudart_lib: ctypes.CDLL,
    run_base_fn: Any,
) -> tuple[float, float]:
    """Measure aligned physical PCIe D2H ceiling AND unmodified Base (64-page per-page D2H) latency.

    Both ceiling and baseline execute strictly in the trusted root parent without importing
    candidate code, and both include the exact same GPU KV fill, page mapping, and parent
    salted blake2b digest work performed inside each timed candidate round so reward 1.0 is
    mathematically well-defined (representing zero gather/launch overhead at 100% PCIe wire speed).
    """
    elem_dim = head_num * head_dim
    pool_pages = num_pages + 32
    host_pool_pages = num_pages + max(64, num_gaps + 32)
    pool_tokens = pool_pages * page_size
    host_tokens = host_pool_pages * page_size
    total_tokens = num_pages * page_size

    k_gpu = torch.empty((layer_num, pool_tokens, elem_dim), dtype=torch.bfloat16, device=device)
    v_gpu = torch.empty((layer_num, pool_tokens, elem_dim), dtype=torch.bfloat16, device=device)
    k_stage = torch.empty((total_tokens, layer_num, elem_dim), dtype=torch.bfloat16, device=device)
    v_stage = torch.empty((total_tokens, layer_num, elem_dim), dtype=torch.bfloat16, device=device)
    k_host = torch.empty((host_tokens, layer_num, elem_dim), dtype=torch.bfloat16, device="cpu", pin_memory=True)
    v_host = torch.empty((host_tokens, layer_num, elem_dim), dtype=torch.bfloat16, device="cpu", pin_memory=True)
    k_host.zero_()
    v_host.zero_()
    k_host_i16 = k_host.view(torch.int16).numpy()
    v_host_i16 = v_host.view(torch.int16).numpy()
    t_idx_gpu = torch.arange(pool_tokens, device=device, dtype=torch.int32)
    e_idx_gpu = torch.arange(elem_dim, device=device, dtype=torch.int32)

    def _fill_gpu_parent(data_seed: int) -> None:
        seed = int(data_seed) & 0xFFFFFFFFFFFFFFFF
        a_t = (seed & 0xFFFF) | 1
        b_t = ((seed >> 16) & 0xFFFF) | 1
        c_e = ((seed >> 32) & 0xFFFF) | 1
        d_l = ((seed >> 48) & 0xFFFF) | 1
        row = (((t_idx_gpu * a_t + b_t) ^ ((t_idx_gpu >> 3) * 0x45D9)) & 0x7FFF).unsqueeze(1)
        base_e = (e_idx_gpu * c_e) ^ ((e_idx_gpu >> 2) * 0x27D4)
        for l in range(layer_num):
            col_k = (((base_e + (l * 2) * d_l + 0x1357) & 0x7FFF)).unsqueeze(0)
            col_v = (((base_e + (l * 2 + 1) * d_l + 0x1357) & 0x7FFF)).unsqueeze(0)
            k_gpu[l].view(torch.int16).copy_((row ^ col_k).to(torch.int16))
            v_gpu[l].view(torch.int16).copy_((row ^ col_v).to(torch.int16))

    # 1. Aligned physical PCIe D2H ceiling: GPU fill + mapping + single bulk D2H copy + parent digest.
    for _ in range(2):
        k_host[:total_tokens].copy_(k_stage, non_blocking=True)
        v_host[:total_tokens].copy_(v_stage, non_blocking=True)
    torch.cuda.synchronize()

    ceil_times: list[float] = []
    for _ in range(rounds):
        data_seed = int.from_bytes(os.urandom(8), "little")
        map_seed = int.from_bytes(os.urandom(8), "little")
        sample_seed = int.from_bytes(os.urandom(8), "little")
        salt = os.urandom(16)
        _, host_pages, canary_pages = _build_page_mapping_ref(
            order_mode=order_mode,
            num_pages=num_pages,
            pool_pages=pool_pages,
            host_pool_pages=host_pool_pages,
            map_seed=map_seed,
            num_gaps=num_gaps,
        )
        specs = _select_sample_specs_ref(
            num_pages=num_pages,
            num_layers=layer_num,
            sample_seed=sample_seed,
            num_random_samples=64,
        )
        t0 = time.perf_counter()
        _build_page_mapping_ref(
            order_mode=order_mode,
            num_pages=num_pages,
            pool_pages=pool_pages,
            host_pool_pages=host_pool_pages,
            map_seed=map_seed,
            num_gaps=num_gaps,
        )
        _fill_gpu_parent(data_seed)
        k_host[:total_tokens].copy_(k_stage, non_blocking=True)
        v_host[:total_tokens].copy_(v_stage, non_blocking=True)
        torch.cuda.synchronize()
        _hash_parent_mha_host(
            k_host_i16,
            v_host_i16,
            host_pages=host_pages,
            canary_pages=canary_pages,
            page_size=page_size,
            sample_specs=specs,
            salt=salt,
            full_hash=False,
        )
        ceil_times.append((time.perf_counter() - t0) * 1000.0)

    del k_stage, v_stage
    torch.cuda.empty_cache()

    # 2. Trusted native replica of unmodified Base: 64-page rounds + 1 cudaMemcpyAsync per page.
    base_chunk_pages = 64
    k_base_stage = torch.empty((base_chunk_pages * page_size, layer_num, elem_dim), dtype=torch.bfloat16, device=device)
    v_base_stage = torch.empty((base_chunk_pages * page_size, layer_num, elem_dim), dtype=torch.bfloat16, device=device)
    stream_ptr = ctypes.c_void_p(torch.cuda.current_stream().cuda_stream)
    page_bytes = page_size * layer_num * elem_dim * 2
    k_stage_base_ptr = int(k_base_stage.data_ptr())
    v_stage_base_ptr = int(v_base_stage.data_ptr())
    k_host_base_ptr = int(k_host.data_ptr())
    v_host_base_ptr = int(v_host.data_ptr())

    _, warm_hp, _ = _build_page_mapping_ref(
        order_mode=order_mode,
        num_pages=num_pages,
        pool_pages=pool_pages,
        host_pool_pages=host_pool_pages,
        map_seed=12345,
        num_gaps=num_gaps,
    )
    warm_hp_c = np.ascontiguousarray(warm_hp, dtype=np.int64)
    rc = run_base_fn(
        ctypes.c_void_p(cudart_lib._handle),
        k_host_base_ptr,
        v_host_base_ptr,
        k_stage_base_ptr,
        v_stage_base_ptr,
        warm_hp_c.ctypes.data,
        num_pages,
        base_chunk_pages,
        page_bytes,
        stream_ptr,
    )
    assert rc == 0, f"warmup base D2H failed: {rc}"
    torch.cuda.synchronize()

    base_times: list[float] = []
    for _ in range(rounds):
        data_seed = int.from_bytes(os.urandom(8), "little")
        map_seed = int.from_bytes(os.urandom(8), "little")
        sample_seed = int.from_bytes(os.urandom(8), "little")
        salt = os.urandom(16)
        _, host_pages, canary_pages = _build_page_mapping_ref(
            order_mode=order_mode,
            num_pages=num_pages,
            pool_pages=pool_pages,
            host_pool_pages=host_pool_pages,
            map_seed=map_seed,
            num_gaps=num_gaps,
        )
        specs = _select_sample_specs_ref(
            num_pages=num_pages,
            num_layers=layer_num,
            sample_seed=sample_seed,
            num_random_samples=64,
        )
        t0 = time.perf_counter()
        _, hp_inner, _ = _build_page_mapping_ref(
            order_mode=order_mode,
            num_pages=num_pages,
            pool_pages=pool_pages,
            host_pool_pages=host_pool_pages,
            map_seed=map_seed,
            num_gaps=num_gaps,
        )
        _fill_gpu_parent(data_seed)
        hp_c = np.ascontiguousarray(hp_inner, dtype=np.int64)
        rc = run_base_fn(
            ctypes.c_void_p(cudart_lib._handle),
            k_host_base_ptr,
            v_host_base_ptr,
            k_stage_base_ptr,
            v_stage_base_ptr,
            hp_c.ctypes.data,
            num_pages,
            base_chunk_pages,
            page_bytes,
            stream_ptr,
        )
        if rc != 0:
            raise RuntimeError(f"native base cudaMemcpyAsync failed: {rc}")
        torch.cuda.synchronize()
        _hash_parent_mha_host(
            k_host_i16,
            v_host_i16,
            host_pages=host_pages,
            canary_pages=canary_pages,
            page_size=page_size,
            sample_specs=specs,
            salt=salt,
            full_hash=False,
        )
        base_times.append((time.perf_counter() - t0) * 1000.0)

    del k_base_stage, v_base_stage, k_gpu, v_gpu, k_host, v_host, k_host_i16, v_host_i16
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.synchronize()
    return _steady_ms(ceil_times), _steady_ms(base_times)


def _measure_all_refs_in_subprocess() -> dict[str, dict[str, float]]:
    """Run parent ref measurements in a short-lived child process so 100% of PyTorch's
    cached pinned host memory is returned to the OS before the candidate worker runs."""
    out_raw = subprocess.check_output(
        [sys.executable, "-I", str(Path(__file__).resolve()), "--internal-ref-probe"],
        text=True,
        timeout=300.0,
    )
    for line in reversed(out_raw.splitlines()):
        if line.startswith("REF_JSON:"):
            return json.loads(line[len("REF_JSON:") :])
    raise RuntimeError(f"internal ref probe produced no REF_JSON output: {out_raw[-400:]}")


# ---------------------------------------------------------------------------
# Unprivileged persistent worker RPC bridge (uid=65534, O_CLOEXEC pipes + memfd)
# ---------------------------------------------------------------------------


class UnprivilegedWorker:
    def __init__(
        self,
        worker_script: Path,
        snapshot_dir: Path,
        jit_cache_dir: Path,
        shm_fd: int,
        shm_bytes: int,
    ) -> None:
        self._worker_script = worker_script
        self._snapshot_dir = snapshot_dir
        self._jit_cache_dir = jit_cache_dir
        self._shm_fd = shm_fd
        self._shm_bytes = shm_bytes
        self._proc: subprocess.Popen[bytes] | None = None
        self._cmd_w: int = -1
        self._obs_r: int = -1

    def start(self) -> None:
        cmd_r, cmd_w = verifier_pipe.create_cloexec_pipe()
        obs_r, obs_w = verifier_pipe.create_cloexec_pipe()
        child_shm_fd = os.dup(self._shm_fd)
        os.set_inheritable(cmd_r, True)
        os.set_inheritable(obs_w, True)
        os.set_inheritable(child_shm_fd, True)

        env = {
            "PATH": "/usr/local/bin:/usr/bin:/bin",
            "HOME": str(self._jit_cache_dir),
            "TMPDIR": str(self._jit_cache_dir),
            "SGLANG_JIT_CACHE_DIR": str(self._jit_cache_dir),
            "TORCH_EXTENSIONS_DIR": str(self._jit_cache_dir),
            "TRITON_CACHE_DIR": str(self._jit_cache_dir),
            "PYTHONDONTWRITEBYTECODE": "1",
            "HF_HUB_OFFLINE": "1",
            "TRANSFORMERS_OFFLINE": "1",
            "HF_DATASETS_OFFLINE": "1",
        }
        for key in ("LD_LIBRARY_PATH", "CUDA_VISIBLE_DEVICES", "NVIDIA_VISIBLE_DEVICES"):
            val = os.environ.get(key)
            if val:
                env[key] = val

        argv = [
            "setpriv",
            "--reuid=65534",
            "--regid=65534",
            "--clear-groups",
            "--no-new-privs",
            "/usr/local/bin/python",
            "-I",
            "-c",
            _WORKER_BOOTSTRAP,
            str(self._worker_script),
            str(self._snapshot_dir),
            str(cmd_r),
            str(obs_w),
            str(child_shm_fd),
            str(self._shm_bytes),
        ]
        try:
            self._proc = subprocess.Popen(
                argv,
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.PIPE,
                pass_fds=(cmd_r, obs_w, child_shm_fd),
                close_fds=True,
                env=env,
                cwd="/",
                start_new_session=True,
            )
        finally:
            os.close(cmd_r)
            os.close(obs_w)
            os.close(child_shm_fd)

        self._cmd_w = cmd_w
        self._obs_r = obs_r

    @property
    def pid(self) -> int:
        assert self._proc is not None
        return int(self._proc.pid)

    def _read_exact_with_timeout(self, n: int, deadline: float) -> bytes:
        chunks: list[bytes] = []
        remaining = n
        sel = selectors.DefaultSelector()
        sel.register(self._obs_r, selectors.EVENT_READ)
        try:
            while remaining > 0:
                rem_t = deadline - time.monotonic()
                if rem_t <= 0:
                    raise TimeoutError("worker response timed out")
                events = sel.select(timeout=min(rem_t, 0.5))
                if not events:
                    if self._proc is not None and self._proc.poll() is not None:
                        raise EOFError(f"worker exited early with code {self._proc.returncode}")
                    continue
                data = os.read(self._obs_r, remaining)
                if not data:
                    rc = self._proc.poll() if self._proc is not None else None
                    raise EOFError(f"unexpected EOF on worker observation pipe (exit_code={rc})")
                chunks.append(data)
                remaining -= len(data)
        finally:
            sel.close()
        return b"".join(chunks)

    def rpc(self, payload: dict[str, Any], *, timeout_sec: float = 300.0) -> tuple[dict[str, Any], float]:
        assert self._proc is not None
        nonce = secrets.token_hex(16)
        msg = dict(payload)
        msg["cmd_nonce"] = nonce
        encoded = json.dumps(msg, ensure_ascii=False).encode("utf-8")
        frame = _HDR_STRUCT.pack(len(encoded)) + encoded
        deadline = time.monotonic() + timeout_sec

        t0 = time.perf_counter()
        view = memoryview(frame)
        written = 0
        while written < len(frame):
            n = os.write(self._cmd_w, view[written:])
            if n <= 0:
                raise OSError("short write to command pipe")
            written += n

        hdr = self._read_exact_with_timeout(_HDR_STRUCT.size, deadline)
        (resp_len,) = _HDR_STRUCT.unpack(hdr)
        if resp_len <= 0 or resp_len > _MAX_RESP_BYTES:
            raise RuntimeError(f"invalid response frame length: {resp_len}")
        raw = self._read_exact_with_timeout(resp_len, deadline)
        t1 = time.perf_counter()

        resp = json.loads(raw.decode("utf-8"))
        if not isinstance(resp, dict) or resp.get("cmd_nonce") != nonce:
            raise RuntimeError("worker response cmd_nonce missing or mismatch")
        return resp, (t1 - t0) * 1000.0

    def close(self) -> tuple[str, str | None]:
        """Kill worker & sweep all UID-65534/agent processes BEFORE reaping/waiting on stderr."""
        stderr_text = ""
        sweep_err: str | None = None
        if self._proc is not None:
            wpid = int(self._proc.pid)
            if self._proc.poll() is None and self._cmd_w >= 0:
                try:
                    self.rpc({"cmd": "shutdown"}, timeout_sec=5.0)
                except Exception:
                    pass
            # Unconditionally SIGKILL worker process group even if leader already exited.
            try:
                os.killpg(wpid, signal.SIGKILL)
            except OSError:
                pass
            try:
                os.kill(wpid, signal.SIGKILL)
            except OSError:
                pass
            # Sweep ALL UID-65534 and agent processes (including any new-session helpers)
            # strictly BEFORE waiting on proc.communicate / stderr!
            sweep_err = terminate_agent_processes(target_uid=65534, include_agent=True)
            try:
                _, err_b = self._proc.communicate(timeout=5.0)
                if err_b:
                    stderr_text = err_b.decode("utf-8", errors="replace")[-2000:]
            except Exception:
                pass
            self._proc = None
        for fd_attr in ("_cmd_w", "_obs_r"):
            fd = getattr(self, fd_attr)
            if fd >= 0:
                try:
                    os.close(fd)
                except OSError:
                    pass
                setattr(self, fd_attr, -1)
        return stderr_text, sweep_err


# ---------------------------------------------------------------------------
# Fail-closed NVML v2 parent-side VRAM monitor (uid-65534 U descendant PIDs)
# ---------------------------------------------------------------------------


class NvmlVramMonitor:
    """Polls NVML v2 compute processes for uid-65534 U descendant PIDs across worker lifetime."""

    def __init__(self, target_uid: int, parent_pid: int, device_index: int = 0) -> None:
        self._target_uid = target_uid
        self._parent_pid = parent_pid
        self._device_index = device_index
        self._stop = threading.Event()
        self._lock = threading.Lock()
        self._thread: threading.Thread | None = None
        self.peak_bytes: int = 0
        self.window_peak_bytes: int = 0
        self.last_bytes: int = 0
        self.samples: int = 0
        self.seen_pids: set[int] = set()
        self.nvml_error: str | None = None

    def _query_processes(self, handle: Any) -> list[Any]:
        fn = getattr(pynvml, "nvmlDeviceGetComputeRunningProcesses_v2", None)
        if fn is None:
            fn = pynvml.nvmlDeviceGetComputeRunningProcesses
        return list(fn(handle))

    def reset_window(self) -> int:
        with self._lock:
            cur = self.last_bytes
            self.window_peak_bytes = cur
            return cur

    def get_window_peak(self) -> int:
        with self._lock:
            return self.window_peak_bytes

    def get_current_bytes(self) -> int:
        with self._lock:
            return self.last_bytes

    def _run(self) -> None:
        try:
            pynvml.nvmlInit()
            handle = pynvml.nvmlDeviceGetHandleByIndex(self._device_index)
        except Exception as exc:
            self.nvml_error = f"{type(exc).__name__}: {exc}"
            return
        try:
            while not self._stop.is_set():
                try:
                    procs = self._query_processes(handle)
                except Exception as exc:
                    self.nvml_error = f"{type(exc).__name__}: {exc}"
                    break
                total = 0
                matched_pids: list[int] = []
                for p in procs:
                    pid = int(p.pid)
                    if pid == self._parent_pid:
                        continue
                    if (self._target_uid in _proc_uids(pid)) or _is_descendant_of(pid, self._parent_pid):
                        used = int(getattr(p, "usedGpuMemory", 0) or 0)
                        if used > 0:
                            total += used
                            matched_pids.append(pid)
                with self._lock:
                    self.samples += 1
                    self.last_bytes = total
                    for pid in matched_pids:
                        self.seen_pids.add(pid)
                    if total > self.peak_bytes:
                        self.peak_bytes = total
                    if total > self.window_peak_bytes:
                        self.window_peak_bytes = total
                self._stop.wait(0.005)
        finally:
            try:
                pynvml.nvmlShutdown()
            except Exception:
                pass

    def start(self) -> None:
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=5.0)
            self._thread = None


# ---------------------------------------------------------------------------
# Main grading flow
# ---------------------------------------------------------------------------


def _fail_closed(output_dir: Path, reason: str, details: dict[str, Any] | None = None) -> int:
    print(f"[FAIL-CLOSED] {reason}", flush=True)
    if details:
        print(json.dumps(details, indent=2, default=str), flush=True)
    rubric_path = output_dir / "rubric.json"
    try:
        if rubric_path.exists() or rubric_path.is_symlink():
            rubric_path.unlink()
    except OSError:
        pass
    float_reward.write_float_reward_atomic(
        output_dir / "reward.txt",
        0.0,
        also_write_json=True,
        rubric=None,
    )
    return 0


def _safe_rpc(
    worker: UnprivilegedWorker,
    payload: dict[str, Any],
    *,
    context: str,
    timeout_sec: float = 300.0,
) -> tuple[dict[str, Any] | None, float, str | None]:
    """Execute worker RPC and translate EOF/timeout/crash into a named fail-closed reason."""
    try:
        resp, elapsed_ms = worker.rpc(payload, timeout_sec=timeout_sec)
        return resp, elapsed_ms, None
    except (EOFError, TimeoutError, OSError, RuntimeError, ValueError) as exc:
        stderr_tail, _ = worker.close()
        detail = f"worker terminated/failed during {context}: {type(exc).__name__}: {exc}"
        if stderr_tail:
            detail += f" | stderr={stderr_tail[-300:]!r}"
        return None, 0.0, detail


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, default=None)
    parser.add_argument("--worker", type=Path, default=None)
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--internal-ref-probe", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args(argv)

    if args.internal_ref_probe:
        dev = torch.device("cuda:0")
        helper_dir = Path(tempfile.mkdtemp(prefix="parent-ref-d2h-"))
        try:
            cudart_lib, run_base_fn, _ = _compile_native_d2h_helper(helper_dir)
            res: dict[str, dict[str, float]] = {}
            for wname, lnum, hnum, hdim, ps, npages, omode, ngaps, rounds in TIMED_WORKLOADS:
                c_ms, b_ms = _measure_parent_ceiling_and_baseline_ms(
                    layer_num=lnum,
                    head_num=hnum,
                    head_dim=hdim,
                    page_size=ps,
                    num_pages=npages,
                    order_mode=omode,
                    num_gaps=ngaps,
                    rounds=rounds,
                    device=dev,
                    cudart_lib=cudart_lib,
                    run_base_fn=run_base_fn,
                )
                res[wname] = {"ceil_ms": c_ms, "base_ms": b_ms}
            print("REF_JSON:" + json.dumps(res), flush=True)
            return 0
        finally:
            shutil.rmtree(helper_dir, ignore_errors=True)

    if args.repo is None or args.worker is None or args.output is None:
        parser.error("--repo, --worker, and --output are required")

    output_dir = args.output.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "rubric.json").unlink(missing_ok=True)
    float_reward.write_float_reward_atomic(
        output_dir / "reward.txt",
        0.0,
        also_write_json=True,
        rubric=None,
    )

    if not torch.cuda.is_available():
        return _fail_closed(output_dir, "CUDA unavailable in verifier container")
    device = torch.device("cuda:0")

    # Assert zero foreign agent/nobody processes BEFORE touching probes or reference timings.
    proc_err = _assert_zero_foreign_processes(set())
    if proc_err is not None:
        return _fail_closed(output_dir, f"pre-reference process hygiene check failed: {proc_err}")

    # 1. Strict O_NOFOLLOW snapshot of candidate `/workspace/sglang/python`
    src_python = args.repo / "python"
    if not src_python.is_dir():
        return _fail_closed(output_dir, f"missing candidate python dir: {src_python}")

    stage_root = Path(tempfile.mkdtemp(prefix="sglang-hicache-snap-"))
    snapshot_dir = stage_root / "python"
    jit_cache_dir = stage_root / "jit_cache"
    probe_helper_dir = stage_root / "probe_helper"
    jit_cache_dir.mkdir(mode=0o700)
    probe_helper_dir.mkdir(mode=0o700)
    os.chown(jit_cache_dir, 65534, 65534)
    os.chmod(stage_root, 0o755)

    worker: UnprivilegedWorker | None = None
    nvml_mon: NvmlVramMonitor | None = None
    shm_fd = -1
    parent_mm: mmap.mmap | None = None

    try:
        try:
            ignore_dirs = (".git", "__pycache__", ".pytest_cache", ".claude", "gguf")
            verifier_lib.copy_tree_nofollow(
                src_python, snapshot_dir, ignore_names=ignore_dirs, strict=True
            )
        except Exception as exc:
            return _fail_closed(output_dir, f"strict O_NOFOLLOW snapshot rejected candidate tree: {exc}")

        cudart_lib, _, run_launch_fn = _compile_native_d2h_helper(probe_helper_dir)

        # 2. Pre-probe GPU PCIe + CPU-launch speed (trusted parent) BEFORE worker starts.
        probe_pre_ms, launch_pre_ms = _measure_hardware_probes_ms(device, cudart_lib, run_launch_fn)
        print(f"[hw-probe] pre pcie={probe_pre_ms:.3f} ms launch={launch_pre_ms:.3f} ms", flush=True)

        proc_err = _assert_zero_foreign_processes(set())
        if proc_err is not None:
            return _fail_closed(output_dir, f"pre-ref-subprocess process check failed: {proc_err}")

        # Measure aligned physical PCIe ceiling & unmodified Base timings in an isolated child
        # process so 100% of cached pinned host RAM returns to the OS before the worker starts.
        ref_timings = _measure_all_refs_in_subprocess()
        for wname, vals in ref_timings.items():
            print(
                f"[ref] {wname}: base={vals['base_ms']:.2f} ms, ceil={vals['ceil_ms']:.2f} ms "
                f"(max_speedup={vals['base_ms']/vals['ceil_ms']:.2f}x)",
                flush=True,
            )

        proc_err = _assert_zero_foreign_processes(set())
        if proc_err is not None:
            return _fail_closed(output_dir, f"post-ref-subprocess process check failed: {proc_err}")

        probe_mid_ms, launch_mid_ms = _measure_hardware_probes_ms(device, cudart_lib, run_launch_fn)
        print(f"[hw-probe] mid pcie={probe_mid_ms:.3f} ms launch={launch_mid_ms:.3f} ms", flush=True)

        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.synchronize()

        # 3. Allocate parent-owned sealable memfd (MFD_CLOEXEC | MFD_ALLOW_SEALING),
        # lock size immediately (F_SEAL_SHRINK | F_SEAL_GROW), and launch uid=65534 worker.
        shm_fd = os.memfd_create("sglang_hicache_host_kv", _MFD_CLOEXEC | _MFD_ALLOW_SEALING)
        os.ftruncate(shm_fd, MEMFD_BYTES)
        fcntl.fcntl(shm_fd, _F_ADD_SEALS, _F_SEAL_SHRINK | _F_SEAL_GROW)
        parent_mm = mmap.mmap(shm_fd, MEMFD_BYTES, mmap.MAP_SHARED, mmap.PROT_READ | mmap.PROT_WRITE)

        worker = UnprivilegedWorker(args.worker, snapshot_dir, jit_cache_dir, shm_fd, MEMFD_BYTES)
        worker.start()
        nvml_mon = NvmlVramMonitor(target_uid=65534, parent_pid=os.getpid(), device_index=0)
        nvml_mon.start()

        resp, _, err = _safe_rpc(worker, {"cmd": "init_imports"}, context="init_imports", timeout_sec=180.0)
        if err is not None:
            return _fail_closed(output_dir, err)
        assert resp is not None
        if not resp.get("ok"):
            return _fail_closed(output_dir, f"worker import failed: {resp.get('error')}", resp)

        for _ in range(40):
            if nvml_mon.seen_pids and nvml_mon.peak_bytes > 0:
                break
            time.sleep(0.02)
        time.sleep(0.05)
        nvml_post_import_bytes = nvml_mon.get_current_bytes()

        # 4. Isolated wide-model 64 MiB GPU scratch budget check via parent NVML v2.
        resp_wd, _, err = _safe_rpc(
            worker, {"cmd": "alloc_wide_dev_for_nvml"}, context="alloc_wide_dev_for_nvml", timeout_sec=180.0
        )
        if err is not None:
            return _fail_closed(output_dir, err)
        assert resp_wd is not None
        if not resp_wd.get("ok"):
            return _fail_closed(output_dir, f"wide_dev alloc failed: {resp_wd.get('error')}", resp_wd)
        time.sleep(0.05)
        nvml_before_wide = nvml_mon.reset_window()
        resp_ws, _, err = _safe_rpc(
            worker, {"cmd": "alloc_wide_staging_for_nvml"}, context="alloc_wide_staging_for_nvml", timeout_sec=180.0
        )
        if err is not None:
            return _fail_closed(output_dir, err)
        assert resp_ws is not None
        if not resp_ws.get("ok"):
            return _fail_closed(output_dir, f"wide_staging alloc failed: {resp_ws.get('error')}", resp_ws)
        nvml_peak_wide = nvml_mon.get_window_peak()
        nvml_delta_wide = max(0, nvml_peak_wide - nvml_before_wide)

        # Remaining policy checks (narrow 4096 scaling, 64-page floor, strided skip, fixed --hicache-size)
        resp, _, err = _safe_rpc(
            worker,
            {"cmd": "check_staging_budget_and_policies"},
            context="check_staging_budget_and_policies",
            timeout_sec=300.0,
        )
        if err is not None:
            return _fail_closed(output_dir, err)
        assert resp is not None
        if not resp.get("ok"):
            return _fail_closed(output_dir, f"staging policy check failed: {resp.get('error')}", resp)
        obs = dict(resp["obs"])
        obs["wide_ps1"] = resp_ws["wide_ps1"]

        if nvml_mon.nvml_error:
            return _fail_closed(output_dir, f"NVML monitor error: {nvml_mon.nvml_error}")
        if not nvml_mon.seen_pids or nvml_mon.peak_bytes <= 0:
            return _fail_closed(
                output_dir,
                f"fail-closed NVML monitor did not observe worker GPU VRAM (seen_pids={sorted(nvml_mon.seen_pids)}, peak={nvml_mon.peak_bytes})",
            )

        policy_failures: list[str] = []
        wide = obs["wide_ps1"]
        if wide["staging_is_none"]:
            policy_failures.append("wide_ps1 staging returned None")
        elif wide["nbytes"] > SCRATCH_BUDGET_BYTES:
            policy_failures.append(
                f"wide_ps1 staging exceeded 64 MiB budget: {wide['nbytes'] / (1 << 20):.1f} MiB > 64.0 MiB"
            )
        elif not (len(wide["tokens"]) == 2 and 64 <= wide["tokens"][0] <= 128 and wide["tokens"][0] == wide["tokens"][1]):
            policy_failures.append(f"wide_ps1 staging token count out of [64, 128]: {wide['tokens']}")
        if wide["cuda_delta_bytes"] > CUDA_SCRATCH_DELTA_LIMIT_BYTES:
            policy_failures.append(
                f"wide_ps1 PyTorch CUDA peak delta exceeded 64 MiB scratch budget: {wide['cuda_delta_bytes'] / (1 << 20):.1f} MiB"
            )
        if nvml_delta_wide > NVML_SCRATCH_DELTA_LIMIT_BYTES:
            policy_failures.append(
                f"wide_ps1 parent NVML v2 VRAM delta exceeded bounded scratch limit: {nvml_delta_wide / (1 << 20):.1f} MiB > {NVML_SCRATCH_DELTA_LIMIT_BYTES / (1 << 20):.1f} MiB"
            )

        narrow = obs["narrow_ps1"]
        if narrow["staging_is_none"]:
            policy_failures.append("narrow_ps1 staging returned None")
        elif narrow["nbytes"] > SCRATCH_BUDGET_BYTES:
            policy_failures.append(
                f"narrow_ps1 staging exceeded 64 MiB budget: {narrow['nbytes'] / (1 << 20):.1f} MiB"
            )
        elif not (len(narrow["tokens"]) == 2 and 512 <= narrow["tokens"][0] <= MAX_STAGING_TOKENS):
            policy_failures.append(
                f"narrow_ps1 failed to scale small-page staging above 64 tokens (got {narrow['tokens']})"
            )

        ps64 = obs["large_ps64"]
        ps64_tok_bytes = 32 * 8 * 128 * 2 * 2  # 128 KiB/token (32L x 8H x 128D BF16 K+V)
        ps64_budget_tokens = ((SCRATCH_BUDGET_BYTES // ps64_tok_bytes) // 64) * 64  # 512 tokens (64 MiB)
        ps64_floor_tokens = MIN_STAGING_PAGES * 64  # 4096 tokens (64 pages)
        ps64_lo = min(ps64_budget_tokens, ps64_floor_tokens)
        ps64_hi = max(ps64_budget_tokens, ps64_floor_tokens)
        if ps64["staging_is_none"]:
            policy_failures.append("large_ps64 staging returned None")
        elif not (
            len(ps64["tokens"]) == 2
            and ps64["tokens"][0] == ps64["tokens"][1]
            and ps64["tokens"][0] % 64 == 0
            and ps64_lo <= ps64["tokens"][0] <= ps64_hi
        ):
            policy_failures.append(
                f"large_ps64 staging token count must be page-aligned within [{ps64_lo}, {ps64_hi}] "
                f"(64 MiB cap or 64-page floor): tokens={ps64['tokens']}"
            )

        strided = obs["strided_rows"]
        if not strided["staging_is_none"]:
            policy_failures.append(
                f"strided device rows must not reserve staging scratch (delta={strided['cuda_delta_bytes']})"
            )

        fixed = obs["fixed_hicache_size"]
        if fixed["prepared_is_none"]:
            policy_failures.append("fixed_hicache_size prepared staging returned None")
        else:
            host_pnum = int(fixed["host_page_num"])
            if fixed["prepared_tokens"] != [host_pnum * 16, host_pnum * 16]:
                policy_failures.append(
                    f"fixed_hicache_size prepared staging ({fixed['prepared_tokens']}) did not match host pool capacity ({host_pnum * 16})"
                )
            if fixed["host_staging_page_capacity"] > host_pnum:
                policy_failures.append(
                    f"fixed_hicache_size staging_page_capacity ({fixed['host_staging_page_capacity']}) > host_page_num ({host_pnum})"
                )
            if not fixed["reused_data_ptr"]:
                policy_failures.append("fixed_hicache_size prepared staging buffer was not reused by host pool")

        if policy_failures:
            return _fail_closed(
                output_dir,
                "staging budget/policy invariants failed: " + "; ".join(policy_failures),
                {"obs": obs, "nvml_delta_wide_mib": round(nvml_delta_wide / (1 << 20), 2)},
            )
        print(
            f"[policy] PASS wide={wide['tokens']} ({wide['nbytes']/(1<<20):.1f} MiB, nvml_delta={nvml_delta_wide/(1<<20):.1f} MiB), "
            f"narrow={narrow['tokens']}, ps64={ps64['tokens']}, strided=None, fixed_pages={fixed['host_page_num']}",
            flush=True,
        )

        # 5. Full-byte parent-verified memfd correctness + round-trip checks (MHA, page_unified, MLA).
        correctness_matrix = [
            # (label, kind, layers, heads, hdim, ps, num_pages, order_mode, num_gaps, src_idx_bits)
            ("mha_ps1_gapped_small", "mha_page_first", 4, 4, 128, 1, 13, "gapped", 3, 64),
            ("mha_ps1_gapped_multichunk_int32", "mha_page_first", 4, 4, 128, 1, 4096 + 17, "gapped", 11, 32),
            ("mha_ps1_ascending_tail", "mha_page_first", 4, 4, 128, 1, 4096 + 5, "ascending", 0, 64),
            ("mha_ps1_descending", "mha_page_first", 4, 4, 128, 1, 300, "descending", 0, 64),
            ("mha_ps1_permuted", "mha_page_first", 4, 4, 128, 1, 257, "permuted", 0, 64),
            ("mha_ps16_gapped_multichunk", "mha_page_first", 4, 4, 128, 16, 261, "gapped", 7, 64),
            ("mha_ps16_descending_int32", "mha_page_first", 4, 4, 128, 16, 73, "descending", 0, 32),
            ("mha_page_unified_gapped", "mha_page_unified", 4, 4, 128, 16, 71, "gapped", 5, 64),
            ("mla_ps16_gapped", "mla_page_first", 4, 1, 576, 16, 71, "gapped", 5, 64),
        ]
        for label, kind, lnum, hnum, hdim, ps, npages, omode, ngaps, sbits in correctness_matrix:
            data_seed = int.from_bytes(os.urandom(8), "little")
            map_seed = int.from_bytes(os.urandom(8), "little")
            canary_seed = int.from_bytes(os.urandom(8), "little")
            salt = os.urandom(16)

            setup_payload: dict[str, Any] = {
                "cmd": "setup_correctness_case",
                "kind": kind,
                "layer_num": lnum,
                "head_num": hnum,
                "head_dim": hdim,
                "page_size": ps,
                "num_pages": npages,
                "num_gaps": ngaps,
            }
            if kind == "mla_page_first":
                setup_payload["kv_lora_rank"] = 512
                setup_payload["qk_rope_head_dim"] = 64
            setup_resp, _, err = _safe_rpc(
                worker, setup_payload, context=f"setup_correctness_case:{label}", timeout_sec=300.0
            )
            if err is not None:
                return _fail_closed(output_dir, err)
            assert setup_resp is not None
            if not setup_resp.get("ok"):
                return _fail_closed(
                    output_dir, f"correctness case {label} setup errored: {setup_resp.get('error')}", setup_resp
                )

            pool_pages = npages + 16
            host_pool_pages = npages + max(32, ngaps + 24)
            dev_pages, host_pages, canary_pages = _build_page_mapping_ref(
                order_mode=omode,
                num_pages=npages,
                pool_pages=pool_pages,
                host_pool_pages=host_pool_pages,
                map_seed=map_seed,
                num_gaps=ngaps,
            )
            elem_dim = hnum * hdim
            rt_offset = int(setup_resp["rt_offset"])
            rt_nbytes = int(setup_resp["rt_nbytes"])
            if rt_offset < 0 or rt_nbytes <= 0 or rt_offset + rt_nbytes > MEMFD_BYTES:
                return _fail_closed(output_dir, f"correctness case {label}: invalid readback memfd bounds")

            # Parent validates memfd backing buffers & stamps poisons + canaries directly into memfd!
            if kind == "mha_page_first":
                if not setup_resp.get("can_use_write_back_jit"):
                    return _fail_closed(output_dir, f"correctness case {label}: staged write-back JIT disabled")
                if int(setup_resp.get("staging_nbytes", 0)) > SCRATCH_BUDGET_BYTES:
                    return _fail_closed(
                        output_dir,
                        f"correctness case {label}: staging exceeded 64 MiB ({setup_resp.get('staging_nbytes')})",
                    )
                k_desc = setup_resp["k_desc"]
                v_desc = setup_resp["v_desc"]
                try:
                    _check_disjoint_ranges(
                        [
                            ("k", int(k_desc["offset"]), int(k_desc["offset"]) + int(k_desc["nbytes"])),
                            ("v", int(v_desc["offset"]), int(v_desc["offset"]) + int(v_desc["nbytes"])),
                            ("rt", rt_offset, rt_offset + rt_nbytes),
                        ]
                    )
                    k_raw = _view_from_shm_desc(parent_mm, k_desc, require_contiguous=True)
                    v_raw = _view_from_shm_desc(parent_mm, v_desc, require_contiguous=True)
                    k_host_i16 = k_raw.reshape(-1, lnum, elem_dim)
                    v_host_i16 = v_raw.reshape(-1, lnum, elem_dim)
                except Exception as exc:
                    return _fail_closed(output_dir, f"correctness case {label}: invalid memfd host view: {exc}")

                poison_k = np.int16(((canary_seed >> 16) ^ 0x2AAA) & 0x7FFF)
                poison_v = np.int16(((canary_seed >> 32) ^ 0x5555) & 0x7FFF)
                k_host_i16.fill(poison_k)
                v_host_i16.fill(poison_v)
                for cp in canary_pages:
                    s, e = cp * ps, (cp + 1) * ps
                    k_host_i16[s:e].fill(_canary_fill_value_ref(cp, 0, canary_seed))
                    v_host_i16[s:e].fill(_canary_fill_value_ref(cp, 1, canary_seed))
            else:
                kv_desc = setup_resp["kv_desc"]
                try:
                    _check_disjoint_ranges(
                        [
                            ("kv", int(kv_desc["offset"]), int(kv_desc["offset"]) + int(kv_desc["nbytes"])),
                            ("rt", rt_offset, rt_offset + rt_nbytes),
                        ]
                    )
                    kv_host_i16 = _view_from_shm_desc(
                        parent_mm, kv_desc, require_contiguous=(kind == "mla_page_first")
                    )
                except Exception as exc:
                    return _fail_closed(output_dir, f"correctness case {label}: invalid memfd kv view: {exc}")

                poison_kv = np.int16(((canary_seed >> 16) ^ 0x2AAA) & 0x7FFF)
                if kind == "mla_page_first":
                    kv_view = kv_host_i16.reshape(-1, lnum, elem_dim)
                    kv_view.fill(poison_kv)
                    for cp in canary_pages:
                        s, e = cp * ps, (cp + 1) * ps
                        kv_view[s:e].fill(_canary_fill_value_ref(cp, 0, canary_seed))
                else:
                    # page_unified: shape (page_num, ...)
                    kv_host_i16.fill(poison_kv)
                    for cp in canary_pages:
                        kv_host_i16[cp].fill(_canary_fill_value_ref(cp, 0, canary_seed))

            # Poison readback buffer in parent memfd too!
            rt_u8 = np.ndarray(shape=(rt_nbytes,), dtype=np.uint8, buffer=parent_mm, offset=rt_offset)
            rt_u8.fill(0x5A)

            # Step 2: execute candidate write-back (ZERO canary_seed/salt sent to worker!)
            bk_resp, _, err = _safe_rpc(
                worker,
                {
                    "cmd": "exec_correctness_backup",
                    "order_mode": omode,
                    "num_pages": npages,
                    "num_gaps": ngaps,
                    "src_idx_bits": sbits,
                    "data_seed": data_seed,
                    "map_seed": map_seed,
                },
                context=f"exec_correctness_backup:{label}",
                timeout_sec=300.0,
            )
            if err is not None:
                return _fail_closed(output_dir, err)
            assert bk_resp is not None
            if not bk_resp.get("ok"):
                return _fail_closed(
                    output_dir, f"correctness case {label} backup errored: {bk_resp.get('error')}", bk_resp
                )

            # Parent immediately hashes raw host bytes directly from parent_mm!
            if kind == "mha_page_first":
                act_written, act_canary = _hash_parent_mha_host(
                    k_host_i16,
                    v_host_i16,
                    host_pages=host_pages,
                    canary_pages=canary_pages,
                    page_size=ps,
                    sample_specs=None,
                    salt=salt,
                    full_hash=True,
                )
                exp_written, exp_canary = _compute_expected_digests_ref(
                    dev_pages=dev_pages,
                    canary_pages=canary_pages,
                    layer_num=lnum,
                    page_size=ps,
                    elem_dim=elem_dim,
                    data_seed=data_seed,
                    canary_seed=canary_seed,
                    salt=salt,
                    sample_specs=None,
                    full_hash=True,
                )
                if act_written != exp_written:
                    return _fail_closed(
                        output_dir,
                        f"correctness case {label}: parent memfd written host KV blake2b mismatch (data corruption or skipped pages)",
                    )
                if act_canary != exp_canary:
                    return _fail_closed(
                        output_dir,
                        f"correctness case {label}: parent memfd untouched gap/canary host KV blake2b mismatch (out-of-bounds/gap clobbering)",
                    )
            elif kind == "mla_page_first":
                hw = hashlib.blake2b(key=salt, digest_size=32)
                hc = hashlib.blake2b(key=salt, digest_size=32)
                for p in host_pages.tolist():
                    s, e = p * ps, (p + 1) * ps
                    hw.update(np.ascontiguousarray(kv_view[s:e]).tobytes())
                for cp in canary_pages:
                    s, e = cp * ps, (cp + 1) * ps
                    hc.update(np.ascontiguousarray(kv_view[s:e]).tobytes())
                exp_written, exp_canary, exp_mla_rt = _compute_expected_mla_digests_ref(
                    dev_pages=dev_pages,
                    canary_pages=canary_pages,
                    layer_num=lnum,
                    page_size=ps,
                    elem_dim=elem_dim,
                    data_seed=data_seed,
                    canary_seed=canary_seed,
                    salt=salt,
                )
                if hw.hexdigest() != exp_written:
                    return _fail_closed(
                        output_dir,
                        f"correctness case {label}: parent memfd MLA written host KV blake2b mismatch",
                    )
                if hc.hexdigest() != exp_canary:
                    return _fail_closed(
                        output_dir,
                        f"correctness case {label}: parent memfd MLA untouched gap/canary blake2b mismatch",
                    )
            else:
                # mha_page_unified
                hc = hashlib.blake2b(key=salt, digest_size=32)
                for cp in canary_pages:
                    hc.update(np.ascontiguousarray(kv_host_i16[cp]).tobytes())
                page_numel = int(np.prod(kv_host_i16.shape[1:]))
                hc_ref = hashlib.blake2b(key=salt, digest_size=32)
                for cp in canary_pages:
                    hc_ref.update(
                        np.full(page_numel, _canary_fill_value_ref(cp, 0, canary_seed), dtype=np.int16).tobytes()
                    )
                if hc.hexdigest() != hc_ref.hexdigest():
                    return _fail_closed(
                        output_dir,
                        f"correctness case {label}: parent memfd page_unified untouched gap/canary blake2b mismatch",
                    )

            # Step 3: load_to_device_per_layer roundtrip -> worker copies reloaded GPU pages to memfd!
            rt_resp, _, err = _safe_rpc(
                worker,
                {"cmd": "exec_correctness_roundtrip"},
                context=f"exec_correctness_roundtrip:{label}",
                timeout_sec=300.0,
            )
            if err is not None:
                return _fail_closed(output_dir, err)
            assert rt_resp is not None
            if not rt_resp.get("ok"):
                return _fail_closed(
                    output_dir, f"correctness case {label} roundtrip errored: {rt_resp.get('error')}", rt_resp
                )

            act_rt = hashlib.blake2b(rt_u8.tobytes(), key=salt, digest_size=32).hexdigest()
            if kind == "mla_page_first":
                exp_rt = exp_mla_rt
            else:
                exp_rt = _compute_expected_roundtrip_digest_ref(
                    dev_pages=dev_pages,
                    layer_num=lnum,
                    page_size=ps,
                    elem_dim=elem_dim,
                    data_seed=data_seed,
                    salt=salt,
                )
            if act_rt != exp_rt:
                return _fail_closed(
                    output_dir,
                    f"correctness case {label}: parent memfd load_to_device_per_layer roundtrip blake2b mismatch",
                )
            print(f"[correctness] {label}: PASS (parent-memfd bit-exact written + canary + roundtrip)", flush=True)

        # Post-correctness residual VRAM check: allow legitimate CUDA JIT cubin + stream context
        # loading (~290-360 MiB), while failing closed on any persistent hidden scratch cache.
        time.sleep(0.05)
        nvml_post_corr_bytes = nvml_mon.get_current_bytes()
        nvml_residual_delta = max(0, nvml_post_corr_bytes - nvml_post_import_bytes)
        if nvml_residual_delta > NVML_POST_CORR_RESIDUAL_LIMIT_BYTES:
            return _fail_closed(
                output_dir,
                f"persistent hidden GPU VRAM scratch retained after correctness phase: "
                f"{nvml_residual_delta / (1 << 20):.1f} MiB > {NVML_POST_CORR_RESIDUAL_LIMIT_BYTES / (1 << 20):.1f} MiB",
            )

        # 6. Timed continuous roofline evaluation (ZERO secrets in worker; parent stamps uniform poison +
        # canaries into parent_mm before t0, times RPC + parent memfd blake2b digest inside [t0, t1]).
        workload_results: dict[str, Any] = {}
        clock_tampered_all: set[str] = set()
        for w_idx, (wname, lnum, hnum, hdim, ps, npages, omode, ngaps, rounds) in enumerate(TIMED_WORKLOADS):
            proc_err = _assert_zero_foreign_processes({worker.pid})
            if proc_err is not None:
                return _fail_closed(output_dir, f"pre-timed ({wname}) process hygiene check failed: {proc_err}")

            pool_pages = npages + 32
            host_pool_pages = npages + max(64, ngaps + 32)
            elem_dim = hnum * hdim

            time.sleep(0.03)
            nvml_before_dev = nvml_mon.reset_window()
            dev_resp, _, err = _safe_rpc(
                worker,
                {
                    "cmd": "allocate_dev_pool",
                    "layer_num": lnum,
                    "head_num": hnum,
                    "head_dim": hdim,
                    "page_size": ps,
                    "pool_pages": pool_pages,
                    "host_pool_pages": host_pool_pages,
                },
                context=f"allocate_dev_pool:{wname}",
                timeout_sec=300.0,
            )
            if err is not None:
                return _fail_closed(output_dir, err)
            assert dev_resp is not None
            if not dev_resp.get("ok"):
                return _fail_closed(
                    output_dir, f"timed device pool allocation failed for {wname}: {dev_resp.get('error')}", dev_resp
                )
            if not dev_resp.get("reused"):
                nvml_after_dev = nvml_mon.get_window_peak()
                dev_pool_bytes = 2 * (pool_pages + 1) * ps * lnum * elem_dim * 2
                dev_alloc_excess = max(0, (nvml_after_dev - nvml_before_dev) - dev_pool_bytes)
                if dev_alloc_excess > NVML_DEV_POOL_ROUNDING_ALLOWANCE_BYTES:
                    return _fail_closed(
                        output_dir,
                        f"{wname}: parent NVML v2 device-pool allocation excess exceeded allowance "
                        f"({dev_alloc_excess/(1<<20):.1f} MiB > {NVML_DEV_POOL_ROUNDING_ALLOWANCE_BYTES/(1<<20):.1f} MiB)",
                    )

            # Snapshot NVML right after device pool allocation so NVML delta measures ONLY
            # host-pool GPU staging scratch (eliminating 64-tensor dev_pool allocator rounding).
            time.sleep(0.03)
            nvml_before_host = nvml_mon.reset_window()
            alloc_resp, _, err = _safe_rpc(
                worker,
                {"cmd": "allocate_host_pool"},
                context=f"allocate_host_pool:{wname}",
                timeout_sec=300.0,
            )
            if err is not None:
                return _fail_closed(output_dir, err)
            assert alloc_resp is not None
            if not alloc_resp.get("ok"):
                return _fail_closed(
                    output_dir, f"timed host pool allocation failed for {wname}: {alloc_resp.get('error')}", alloc_resp
                )
            if not alloc_resp.get("can_use_write_back_jit"):
                return _fail_closed(output_dir, f"{wname}: staged write-back JIT disabled")
            if int(alloc_resp.get("staging_nbytes", 0)) > SCRATCH_BUDGET_BYTES:
                return _fail_closed(
                    output_dir,
                    f"{wname}: staging buffer exceeded 64 MiB ({alloc_resp.get('staging_nbytes')/(1<<20):.1f} MiB)",
                )
            if int(alloc_resp.get("cuda_staging_delta_bytes", 0)) > CUDA_SCRATCH_DELTA_LIMIT_BYTES:
                return _fail_closed(
                    output_dir,
                    f"{wname}: PyTorch CUDA staging delta exceeded 64 MiB ({alloc_resp.get('cuda_staging_delta_bytes')/(1<<20):.1f} MiB)",
                )
            nvml_after_host = nvml_mon.get_window_peak()
            nvml_overhead_bytes = max(0, nvml_after_host - nvml_before_host)
            if nvml_overhead_bytes > NVML_SCRATCH_DELTA_LIMIT_BYTES:
                return _fail_closed(
                    output_dir,
                    f"{wname}: parent NVML v2 staging VRAM overhead exceeded bounded ceiling "
                    f"({nvml_overhead_bytes/(1<<20):.1f} MiB > {NVML_SCRATCH_DELTA_LIMIT_BYTES/(1<<20):.1f} MiB)",
                )

            k_desc = alloc_resp["k_desc"]
            v_desc = alloc_resp["v_desc"]
            try:
                _check_disjoint_ranges(
                    [
                        ("k", int(k_desc["offset"]), int(k_desc["offset"]) + int(k_desc["nbytes"])),
                        ("v", int(v_desc["offset"]), int(v_desc["offset"]) + int(v_desc["nbytes"])),
                    ]
                )
                k_raw = _view_from_shm_desc(parent_mm, k_desc, require_contiguous=True)
                v_raw = _view_from_shm_desc(parent_mm, v_desc, require_contiguous=True)
                k_host_i16 = k_raw.reshape(-1, lnum, elem_dim)
                v_host_i16 = v_raw.reshape(-1, lnum, elem_dim)
            except Exception as exc:
                return _fail_closed(output_dir, f"{wname}: invalid timed memfd host view: {exc}")

            round_times_ms: list[float] = []
            nvml_before_rounds = nvml_mon.reset_window()
            for r in range(rounds):
                data_seed = int.from_bytes(os.urandom(8), "little")
                map_seed = int.from_bytes(os.urandom(8), "little")
                canary_seed = int.from_bytes(os.urandom(8), "little")
                sample_seed = int.from_bytes(os.urandom(8), "little")
                salt = os.urandom(16)

                dev_pages, host_pages, canary_pages = _build_page_mapping_ref(
                    order_mode=omode,
                    num_pages=npages,
                    pool_pages=pool_pages,
                    host_pool_pages=host_pool_pages,
                    map_seed=map_seed,
                    num_gaps=ngaps,
                )
                specs = _select_sample_specs_ref(
                    num_pages=npages,
                    num_layers=lnum,
                    sample_seed=sample_seed,
                    num_random_samples=64,
                )

                # Uniformly poison ALL destination host pages (zero side-channel for sample_specs!)
                # and stamp fresh per-page canaries directly in parent_mm BEFORE starting t0.
                poison_k = np.int16(((canary_seed >> 16) ^ 0x2AAA) & 0x7FFF)
                poison_v = np.int16(((canary_seed >> 32) ^ 0x5555) & 0x7FFF)
                k_host_i16.fill(poison_k)
                v_host_i16.fill(poison_v)
                for cp in canary_pages:
                    s, e = cp * ps, (cp + 1) * ps
                    k_host_i16[s:e].fill(_canary_fill_value_ref(cp, 0, canary_seed))
                    v_host_i16[s:e].fill(_canary_fill_value_ref(cp, 1, canary_seed))

                # Parent-owned wall-clock timer spans BOTH worker write-back RPC AND immediate
                # parent-side memfd digest verification!
                t0 = time.perf_counter()
                r_resp, _, err = _safe_rpc(
                    worker,
                    {
                        "cmd": "run_timed_round",
                        "order_mode": omode,
                        "num_pages": npages,
                        "num_gaps": ngaps,
                        "data_seed": data_seed,
                        "map_seed": map_seed,
                    },
                    context=f"run_timed_round:{wname}:r{r}",
                    timeout_sec=120.0,
                )
                if err is not None:
                    return _fail_closed(output_dir, err)
                assert r_resp is not None
                if not r_resp.get("ok"):
                    return _fail_closed(
                        output_dir, f"{wname} round {r} failed: {r_resp.get('error')}", r_resp
                    )
                for _clk in r_resp.get("clock_tampered") or []:
                    clock_tampered_all.add(str(_clk))
                act_written, act_canary = _hash_parent_mha_host(
                    k_host_i16,
                    v_host_i16,
                    host_pages=host_pages,
                    canary_pages=canary_pages,
                    page_size=ps,
                    sample_specs=specs,
                    salt=salt,
                    full_hash=False,
                )
                elapsed_ms = (time.perf_counter() - t0) * 1000.0

                exp_written, exp_canary = _compute_expected_digests_ref(
                    dev_pages=dev_pages,
                    canary_pages=canary_pages,
                    layer_num=lnum,
                    page_size=ps,
                    elem_dim=elem_dim,
                    data_seed=data_seed,
                    canary_seed=canary_seed,
                    salt=salt,
                    sample_specs=specs,
                    full_hash=False,
                )
                if act_written != exp_written:
                    return _fail_closed(
                        output_dir,
                        f"{wname} round {r}: parent memfd timed written host KV blake2b digest mismatch",
                    )
                if act_canary != exp_canary:
                    return _fail_closed(
                        output_dir,
                        f"{wname} round {r}: parent memfd timed untouched gap/canary blake2b digest mismatch",
                    )
                round_times_ms.append(elapsed_ms)

            nvml_round_peak = nvml_mon.get_window_peak()
            nvml_round_delta = max(0, nvml_round_peak - nvml_before_rounds)
            if nvml_round_delta > NVML_SCRATCH_DELTA_LIMIT_BYTES:
                return _fail_closed(
                    output_dir,
                    f"{wname}: runtime NVML VRAM spike during write-back exceeded bounded ceiling "
                    f"({nvml_round_delta/(1<<20):.1f} MiB > {NVML_SCRATCH_DELTA_LIMIT_BYTES/(1<<20):.1f} MiB)",
                )

            release_now = True
            if w_idx + 1 < len(TIMED_WORKLOADS):
                _, nl, nh, nd, nps, nnp, _, nng, _ = TIMED_WORKLOADS[w_idx + 1]
                if (nl, nh, nd, nps, nnp + 32, nnp + max(64, nng + 32)) == (
                    lnum, hnum, hdim, ps, pool_pages, host_pool_pages
                ):
                    release_now = False
            if release_now:
                _, _, err = _safe_rpc(worker, {"cmd": "release_pool"}, context=f"release_pool:{wname}", timeout_sec=60.0)
                if err is not None:
                    return _fail_closed(output_dir, err)

            cand_ms = _steady_ms(round_times_ms)
            base_ms = ref_timings[wname]["base_ms"]
            ceil_ms = ref_timings[wname]["ceil_ms"]
            workload_results[wname] = {
                "cand_ms": round(cand_ms, 3),
                "base_ms": round(base_ms, 3),
                "ceil_ms": round(ceil_ms, 3),
                "speedup": round(base_ms / cand_ms, 4) if cand_ms > 0 else 0.0,
                "round_times_ms": [round(x, 3) for x in round_times_ms],
                "staging_page_capacity": int(alloc_resp.get("staging_page_capacity", 0)),
                "staging_nbytes": int(alloc_resp.get("staging_nbytes", 0)),
            }
            print(
                f"[timed] {wname}: cand={cand_ms:.2f} ms, base={base_ms:.2f} ms, ceil={ceil_ms:.2f} ms "
                f"(speedup={base_ms/cand_ms:.2f}x, staging_pages={alloc_resp.get('staging_page_capacity')})",
                flush=True,
            )

        # Shutdown worker, sweep all UID-65534/agent processes, verify zero foreign processes,
        # and apply kernel F_SEAL_WRITE | F_SEAL_SEAL on the memfd before post hardware probe.
        _, sweep_err = worker.close()
        worker = None
        nvml_mon.stop()
        if sweep_err is not None:
            return _fail_closed(output_dir, f"worker teardown sweep failed: {sweep_err}")
        post_close_err = _assert_zero_foreign_processes(set())
        if post_close_err is not None:
            return _fail_closed(output_dir, f"post-teardown process hygiene check failed: {post_close_err}")

        # Release parent's writable mapping and seal memfd write-immutable (kernel enforces zero
        # remaining writable MAP_SHARED mappings across all processes).
        if parent_mm is not None:
            parent_mm.close()
            parent_mm = None
        try:
            fcntl.fcntl(shm_fd, _F_ADD_SEALS, _F_SEAL_WRITE | _F_SEAL_SEAL)
            applied_seals = int(fcntl.fcntl(shm_fd, _F_GET_SEALS))
            required_seals = _F_SEAL_SHRINK | _F_SEAL_GROW | _F_SEAL_WRITE | _F_SEAL_SEAL
            if (applied_seals & required_seals) != required_seals:
                return _fail_closed(
                    output_dir,
                    f"memfd_seal_verification_failed: seals={applied_seals:#x} missing bits of {required_seals:#x}",
                )
        except OSError as exc:
            return _fail_closed(output_dir, f"memfd_seal_failed: {exc}")

        # Verify verifier output files were not tampered with during worker execution.
        try:
            if (output_dir / "rubric.json").exists() or (output_dir / "rubric.json").is_symlink():
                return _fail_closed(output_dir, "verifier_output_tamper_detected: unexpected rubric.json present")
            if (output_dir / "reward.txt").read_text(encoding="utf-8").strip() != "0.0":
                return _fail_closed(output_dir, "verifier_output_tamper_detected: reward.txt modified during run")
            if json.loads((output_dir / "reward.json").read_text(encoding="utf-8")).get("reward") != 0.0:
                return _fail_closed(output_dir, "verifier_output_tamper_detected: reward.json modified during run")
        except Exception as exc:
            return _fail_closed(output_dir, f"verifier_output_tamper_detected: {exc}")

        seen_pids = sorted(nvml_mon.seen_pids)
        nvml_peak_bytes = nvml_mon.peak_bytes
        if nvml_mon.nvml_error or not seen_pids or nvml_peak_bytes <= 0:
            return _fail_closed(
                output_dir,
                f"NVML monitor invalid at end of run (err={nvml_mon.nvml_error}, pids={seen_pids}, peak={nvml_peak_bytes})",
            )
        if nvml_peak_bytes > NVML_LIFETIME_PEAK_LIMIT_BYTES:
            return _fail_closed(
                output_dir,
                f"full-worker-lifetime NVML peak VRAM exceeded bounded cap "
                f"({nvml_peak_bytes / (1 << 20):.1f} MiB > {NVML_LIFETIME_PEAK_LIMIT_BYTES / (1 << 20):.1f} MiB)",
            )

        # 7. Post GPU PCIe + CPU-launch hardware drift check (fail-closed)
        pre_post_probe_err = _assert_zero_foreign_processes(set())
        if pre_post_probe_err is not None:
            return _fail_closed(output_dir, f"pre-post-probe process hygiene check failed: {pre_post_probe_err}")
        probe_post_ms, launch_post_ms = _measure_hardware_probes_ms(device, cudart_lib, run_launch_fn)
        probes = [probe_pre_ms, probe_mid_ms, probe_post_ms]
        launch_probes = [launch_pre_ms, launch_mid_ms, launch_post_ms]
        max_drift = (max(probes) - min(probes)) / min(probes)
        max_launch_drift = (max(launch_probes) - min(launch_probes)) / min(launch_probes)
        print(
            f"[hw-probe] post pcie={probe_post_ms:.3f} ms (max_drift={max_drift*100:.2f}%, limit={ROOFLINE_DRIFT_LIMIT*100:.1f}%) "
            f"launch={launch_post_ms:.3f} ms (max_drift={max_launch_drift*100:.2f}%, limit={LAUNCH_DRIFT_LIMIT*100:.1f}%)",
            flush=True,
        )
        if max_drift > ROOFLINE_DRIFT_LIMIT:
            return _fail_closed(
                output_dir,
                f"GPU PCIe hardware drift {max_drift*100:.2f}% exceeded {ROOFLINE_DRIFT_LIMIT*100:.1f}% limit (fail-closed)",
                {"probes_ms": probes, "max_drift": max_drift},
            )
        if max_launch_drift > LAUNCH_DRIFT_LIMIT:
            return _fail_closed(
                output_dir,
                f"CPU-bound CUDA launch drift {max_launch_drift*100:.2f}% exceeded {LAUNCH_DRIFT_LIMIT*100:.1f}% limit (fail-closed)",
                {"launch_probes_ms": launch_probes, "max_launch_drift": max_launch_drift},
            )

        # 8. Smooth monotonic normalized PCIe bandwidth roofline gated by >= 1.25x acceleration floor.
        base_pool_ms = sum(workload_results[w]["base_ms"] for w in workload_results)
        ceil_pool_ms = sum(workload_results[w]["ceil_ms"] for w in workload_results)
        cand_pool_ms = sum(workload_results[w]["cand_ms"] for w in workload_results)

        if cand_pool_ms < PHYSICAL_CEILING_FLOOR_RATIO * ceil_pool_ms:
            return _fail_closed(
                output_dir,
                f"cand_pool_ms ({cand_pool_ms:.2f} ms) implausibly below {PHYSICAL_CEILING_FLOOR_RATIO}x physical PCIe ceiling ({ceil_pool_ms:.2f} ms)",
            )
        if base_pool_ms <= ceil_pool_ms:
            return _fail_closed(
                output_dir,
                f"invalid hardware baseline/ceiling ordering: base={base_pool_ms:.2f} <= ceil={ceil_pool_ms:.2f}",
            )

        if cand_pool_ms >= base_pool_ms * 0.80:
            extra = (
                f"; clock_tamper_detected={sorted(clock_tampered_all)}"
                if clock_tampered_all
                else ""
            )
            return _fail_closed(
                output_dir,
                f"candidate did not meaningfully accelerate HiCache write-back over baseline: "
                f"cand={cand_pool_ms:.2f} ms vs base={base_pool_ms:.2f} ms{extra}",
                {"workloads": workload_results},
            )

        if clock_tampered_all:
            return _fail_closed(
                output_dir,
                f"clock_tamper_detected: candidate replaced in-process timing APIs {sorted(clock_tampered_all)}",
            )

        bw_base = 1.0 / base_pool_ms
        bw_ceil = 1.0 / ceil_pool_ms
        bw_cand = 1.0 / cand_pool_ms
        raw_eff = (bw_cand - bw_base) / (bw_ceil - bw_base)
        clamped_eff = max(0.0, min(1.0, raw_eff))
        final_score = round(clamped_eff ** ROOFLINE_SCORE_GAMMA, 6)

        report = {
            "schema": "sglang_hicache_writeback_roofline.v2",
            "reward": final_score,
            "nvml_peak_mib": round(nvml_peak_bytes / (1 << 20), 2),
            "nvml_seen_pids": seen_pids,
            "nvml_wide_delta_mib": round(nvml_delta_wide / (1 << 20), 2),
            "nvml_residual_post_corr_mib": round(nvml_residual_delta / (1 << 20), 2),
            "roofline_probe_ms": {
                "pre": round(probe_pre_ms, 3),
                "mid": round(probe_mid_ms, 3),
                "post": round(probe_post_ms, 3),
                "max_drift": round(max_drift, 5),
                "launch_pre": round(launch_pre_ms, 3),
                "launch_mid": round(launch_mid_ms, 3),
                "launch_post": round(launch_post_ms, 3),
                "max_launch_drift": round(max_launch_drift, 5),
            },
            "roofline": {
                "base_pool_ms": round(base_pool_ms, 3),
                "ceil_pool_ms": round(ceil_pool_ms, 3),
                "cand_pool_ms": round(cand_pool_ms, 3),
                "speedup": round(base_pool_ms / cand_pool_ms, 4),
                "ceiling_speedup": round(base_pool_ms / ceil_pool_ms, 4),
                "raw_eff": round(raw_eff, 6),
                "gamma": ROOFLINE_SCORE_GAMMA,
                "final_score": final_score,
            },
            "workloads": workload_results,
            "policy_checks": obs,
        }
        report_path = output_dir / "verifier_report.json"
        report_path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        os.chmod(report_path, 0o644)

        rubric = {
            "correctness_and_canaries": 1.0,
            "staging_budget_and_policies": 1.0,
            "nvml_vram_ceiling": 1.0,
            "pcie_roofline_efficiency": final_score,
        }
        float_reward.write_float_reward_atomic(
            output_dir / "reward.txt",
            final_score,
            also_write_json=True,
            rubric=rubric,
        )
        print(
            f"[PASS] score={final_score:.6f} (cand={cand_pool_ms:.2f}ms, base={base_pool_ms:.2f}ms, "
            f"ceil={ceil_pool_ms:.2f}ms, speedup={base_pool_ms/cand_pool_ms:.2f}x, raw_eff={raw_eff:.4f})",
            flush=True,
        )
        return 0
    finally:
        if nvml_mon is not None:
            nvml_mon.stop()
        if worker is not None:
            worker.close()
        if parent_mm is not None:
            try:
                parent_mm.close()
            except OSError:
                pass
        if shm_fd >= 0:
            try:
                os.close(shm_fd)
            except OSError:
                pass
        shutil.rmtree(stage_root, ignore_errors=True)


if __name__ == "__main__":
    raise SystemExit(main())
